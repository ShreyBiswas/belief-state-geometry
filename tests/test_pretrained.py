import dataclasses
import gc
import hashlib
import shutil
import types
from collections import namedtuple

import numpy as np
import pytest
import torch

from belief_state_geometry import models
from belief_state_geometry.masking import hide_nothing
from belief_state_geometry.models import (
    ADAPTER_WEIGHTS,
    ADAPTERS_VARIABLE,
    DEVICE_VARIABLE,
    MODELS,
    SCRATCH_VARIABLE,
    Adapter,
    DiskActivations,
    Model,
    ModelEntry,
    TokenLayout,
    each_model,
    load_model,
)
from belief_state_geometry.processes import mess3

transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")
pretrained = pytest.importorskip("belief_state_geometry.pretrained")
tiny = pytest.importorskip("tests.tiny")

LAYERS = ("layer_0", "layer_1", "layer_2", "final_norm")
STRINGS = np.random.default_rng(0).integers(0, 3, (5, 8)).astype(np.int8)
HIDDEN_AT = [0, 3, 7, 2, 5]  # one hidden symbol per string
# attention, layout, (reads, dropped) with one hidden symbol, (reads, dropped) with nothing hidden
LAYOUTS = {
    "causal": ("causal", tiny.CAUSAL, (5, 0), (45, 0)),
    "causal-no-start": ("causal", tiny.CAUSAL_NO_START, (4, 1), (40, 5)),
    "bidirectional": ("bidirectional", tiny.BIDIRECTIONAL, (5, 0), (40, 5)),
}
Usage = namedtuple("Usage", "total used free")


@pytest.fixture(autouse=True)
def scratch(tmp_path, monkeypatch):
    """Activations of every test go to a folder of its own."""
    folder = tmp_path / "scratch"
    folder.mkdir()
    monkeypatch.setenv(SCRATCH_VARIABLE, str(folder))
    return folder


def one_hidden():
    hidden = np.zeros(STRINGS.shape, dtype=bool)
    hidden[np.arange(5), HIDDEN_AT] = True
    return hidden


def wrapped(attention, layout, process=None, network=None):
    """A PretrainedModel of a tiny network; one trained on a process holds an adapter."""
    if network is None:
        network = tiny.network(attention, lora=process is not None)
    return pretrained.PretrainedModel(
        tiny.entry("tiny-test", attention, layout, process), network
    ), network


def given_ids(network, run):
    """The token ids the network is given while run() runs, batch by batch."""
    seen = []
    handle = network.get_input_embeddings().register_forward_pre_hook(
        lambda module, args: seen.append(args[0].clone())
    )
    try:
        run()
    finally:
        handle.remove()
    return torch.cat(seen).numpy()


def hidden_states(network, ids):
    with torch.no_grad():
        return network(
            input_ids=torch.tensor(ids), output_hidden_states=True, use_cache=False
        ).hidden_states


def at(tensor, positions, shift=0):
    """The rows of a (strings, columns, ...) tensor at each position's string and symbol + shift."""
    return tensor[torch.tensor(positions.string), torch.tensor(positions.symbol + shift)].numpy()


def no_hooks_left(network):
    return all(
        not (module._forward_pre_hooks or module._forward_hooks) for module in network.modules()
    )


def test_the_constants_and_the_model():
    assert pretrained.MODULES == {
        "llada": ("model.transformer.blocks", "model.transformer.ln_f", "model.transformer.ff_out"),
        "llama": ("model.layers", "model.norm", "lm_head"),
        "qwen2": ("model.layers", "model.norm", "lm_head"),
    }
    assert (pretrained.MAPS_PER_BLOCK, pretrained.BATCH_SIZE) == (7, 16)
    assert sum(parameter.numel() for parameter in tiny.network("causal").parameters()) == 5_552
    network = tiny.network("causal", lora=True).train()
    model, _ = wrapped("causal", tiny.CAUSAL, mess3, network=network)
    assert (model.name, model.attention, model.process.name, model.layout) == (
        "tiny-test",
        "causal",
        "mess3",
        tiny.CAUSAL,
    )
    assert (model.layers, model.revision, model.batch_size) == (LAYERS, "0" * 40, 16)
    assert not network.training  # put in eval mode


def test_adapted_modules():
    assert pretrained.adapted_modules(tiny.network("causal")) == []
    names = pretrained.adapted_modules(tiny.network("causal", lora=True))
    assert len(names) == 14 and names == sorted(names)  # seven maps in each of the two blocks
    assert names[0] == "base_model.model.model.layers.0.mlp.down_proj"


@pytest.mark.parametrize("spelling", LAYOUTS)
def test_where_each_layout_is_read(spelling):
    attention, layout, one, nothing = LAYOUTS[spelling]
    model, network = wrapped(attention, layout)
    for hidden, (reads, dropped) in ((one_hidden(), one), (hide_nothing(STRINGS), nothing)):
        activations, positions = model.activations(STRINGS, hidden)
        assert isinstance(activations, DiskActivations) and activations.layers == LAYERS
        assert (len(positions), positions.dropped, positions.strings) == (reads, dropped, 5)
        assert all(activations[i].shape == (reads, 16) for i in range(4))


def test_the_ids_the_network_is_given():
    causal, network = wrapped("causal", tiny.CAUSAL)
    ids = given_ids(network, lambda: causal.activations(STRINGS, one_hidden()))
    # the start token, then each symbol as it is
    assert ids.shape == (5, 9) and (ids[:, 0] == 9).all()
    assert np.array_equal(ids[:, 1:], STRINGS)
    bidirectional, network = wrapped("bidirectional", tiny.BIDIRECTIONAL)
    ids = given_ids(network, lambda: bidirectional.activations(STRINGS, one_hidden()))
    # no start token; the mask token at each hidden symbol
    assert np.array_equal(ids, np.where(one_hidden(), 10, STRINGS))


@pytest.mark.parametrize("spelling", LAYOUTS)
def test_the_activations_are_the_stream_at_each_read_column(spelling):
    attention, layout, _, _ = LAYOUTS[spelling]
    model, network = wrapped(attention, layout)
    offset = int(layout.start_token is not None)
    for hidden in (one_hidden(), hide_nothing(STRINGS)):
        activations, positions = model.activations(STRINGS, hidden)
        ids = given_ids(network, lambda: model.activations(STRINGS, hidden))
        # what the network returns: the input of each block, then the final norm
        states = hidden_states(network, ids)
        # a causal model reads before a hidden symbol
        shift = offset - int(attention == "causal" and hidden.any())
        for index in (0, 1):
            assert np.array_equal(activations[index], at(states[index], positions, shift))
        assert np.array_equal(activations[3], at(states[2], positions, shift))
        # layer_2 is the stream leaving the last block, which the final norm takes
        assert not np.array_equal(activations[2], activations[3])
        with torch.no_grad():
            normed = network.model.norm(torch.tensor(activations[2])).numpy()
        np.testing.assert_allclose(normed, activations[3], rtol=0, atol=1e-6)


def test_causal_attention_looks_back_and_bidirectional_both_ways():
    changed = STRINGS.copy()
    changed[:, 5] = (changed[:, 5] + 1) % 3
    for attention, layout, symbols in (
        ("causal", tiny.CAUSAL, 6),
        ("bidirectional", tiny.BIDIRECTIONAL, 5),
    ):
        model, _ = wrapped(attention, layout)
        first, positions = model.activations(STRINGS, hide_nothing(STRINGS))
        second, _ = model.activations(changed, hide_nothing(changed))
        earlier = positions.symbol < 5
        assert earlier.sum() == 5 * symbols  # symbols -1 .. 4 with a start token, 0 .. 4 without
        same = [np.array_equal(first[index][earlier], second[index][earlier]) for index in range(4)]
        # the embeddings hold their own column; after them, only a bidirectional model sees symbol 5
        assert same == ([True] * 4 if attention == "causal" else [True, False, False, False])


def test_log_probabilities_on_a_float32_network():
    for attention, layout, hidden in (
        ("causal", tiny.CAUSAL, hide_nothing(STRINGS)),
        ("bidirectional", tiny.BIDIRECTIONAL, one_hidden()),
    ):
        model, network = wrapped(attention, layout)
        log_probabilities, positions = model.log_probabilities(STRINGS, hidden)
        assert log_probabilities.dtype == np.float64 and log_probabilities.shape == (
            len(positions),
            3,
        )
        # read to predict symbols 0 .. 7, or each hidden one
        assert len(positions) == (40 if attention == "causal" else 5)
        ids = given_ids(network, lambda: model.log_probabilities(STRINGS, hidden))
        with torch.no_grad():
            logits = network(input_ids=torch.tensor(ids), use_cache=False).logits
        # the column of each symbol: one before it after the start token, or the hidden symbol's own
        expected = at(torch.log_softmax(logits.double(), dim=-1), positions)[:, [0, 1, 2]]
        np.testing.assert_allclose(log_probabilities, expected, rtol=0, atol=1e-6)
        sums = np.exp(log_probabilities).sum(axis=1)
        assert (sums < 1).all() and (sums > 0).all()  # over every row of the head, not renormalised


def test_a_zero_add_is_no_add_on_a_float32_network():
    model, _ = wrapped("bidirectional", tiny.BIDIRECTIONAL)
    alone, positions = model.log_probabilities(STRINGS, one_hidden())
    for layer in LAYERS:
        zero, _ = model.log_probabilities(
            STRINGS, one_hidden(), add=(layer, np.zeros((5, 16), dtype=np.float32))
        )
        assert np.array_equal(zero, alone)
        moved, _ = model.log_probabilities(
            STRINGS, one_hidden(), add=(layer, np.ones((5, 16), dtype=np.float32))
        )
        assert np.abs(moved - alone).max() > 0.01  # 0.09 to 0.14 here


@pytest.mark.parametrize("spelling", ["bidirectional", "causal-no-start"])
def test_an_add_at_final_norm_reaches_the_logits_in_float32(spelling):
    attention, layout, (reads, _), _ = LAYOUTS[spelling]
    model, network = wrapped(attention, layout)
    model.batch_size = 2  # the vectors of each batch are its own rows
    activations, positions = model.activations(STRINGS, one_hidden())
    rows = np.asarray(activations[3])  # one hidden symbol: the same positions as log_probabilities
    vectors = np.random.default_rng(1).normal(size=(reads, 16)).astype(np.float32)
    log_probabilities, again = model.log_probabilities(
        STRINGS, one_hidden(), add=("final_norm", vectors)
    )
    assert np.array_equal(again.string, positions.string) and np.array_equal(
        again.symbol, positions.symbol
    )
    head = network.lm_head.weight.detach().float()
    expected = torch.log_softmax((torch.tensor(rows + vectors) @ head.T).double(), dim=-1)[
        :, [0, 1, 2]
    ].numpy()
    # float32 rounding; a vector not added moves them by 0.1
    np.testing.assert_allclose(log_probabilities, expected, rtol=0, atol=1e-6)


def test_an_add_below_the_final_norm_lands_at_the_read_column_only():
    model, network = wrapped("causal", tiny.CAUSAL)
    model.batch_size = 2  # the vectors of each batch are its own rows
    # a different one for each string
    vectors = np.random.default_rng(4).normal(size=(5, 16)).astype(np.float32)
    found, positions = model.log_probabilities(STRINGS, one_hidden(), add=("layer_1", vectors))
    ids = torch.tensor(np.c_[np.full(5, 9), STRINGS])
    # one before each hidden symbol, after the start token
    rows, columns = torch.tensor(positions.string), torch.tensor(positions.symbol)

    def add_at_the_read_column(module, args):  # the stream entering block 1
        stream = args[0].clone()
        stream[rows, columns] += torch.tensor(vectors)
        return (stream, *args[1:])

    handle = network.model.layers[1].register_forward_pre_hook(add_at_the_read_column)
    try:
        with torch.no_grad():
            logits = network(input_ids=ids, use_cache=False).logits
    finally:
        handle.remove()
    expected = at(torch.log_softmax(logits.double(), dim=-1), positions)[:, [0, 1, 2]]
    # float32 rounding; added at column 0 the values move by 0.21, at every column by 1.2e-3
    np.testing.assert_allclose(found, expected, rtol=0, atol=1e-6)


def test_the_logits_are_taken_a_few_rows_at_a_time(monkeypatch):
    assert pretrained.LOGIT_CHUNK_ROWS == 256
    model, _ = wrapped("causal", tiny.CAUSAL)
    hidden = hide_nothing(STRINGS)
    whole, _ = model.log_probabilities(STRINGS, hidden)  # 40 rows in one batch: one chunk
    sizes, log_softmax = [], torch.log_softmax

    def recording(logits, *arguments, **options):
        sizes.append(len(logits))
        return log_softmax(logits, *arguments, **options)

    monkeypatch.setattr(torch, "log_softmax", recording)
    monkeypatch.setattr(pretrained, "LOGIT_CHUNK_ROWS", 7)
    chunked, _ = model.log_probabilities(STRINGS, hidden)
    assert sizes == [7, 7, 7, 7, 7, 5]  # the batch's 40 rows, 7 at a time
    # equal bit for bit when measured
    np.testing.assert_allclose(chunked, whole, rtol=0, atol=1e-12)


def test_the_bfloat16_path_keeps_a_small_edit_linear():
    network = tiny.network("causal", bf16=True)
    with torch.no_grad():
        network.lm_head.weight *= 30  # logits of a trained model's size
    model, _ = wrapped("causal", tiny.CAUSAL, network=network)
    hidden = one_hidden()
    direction = np.random.default_rng(2).normal(size=16)
    direction /= np.linalg.norm(direction)

    def change(size, at):
        zero = model.log_probabilities(
            STRINGS, hidden, add=(at, np.zeros((5, 16), dtype=np.float32))
        )[0]
        edited = model.log_probabilities(
            STRINGS, hidden, add=(at, np.tile(size * direction, (5, 1)).astype(np.float32))
        )[0]
        return np.abs(edited - zero).sum()

    assert change(0.02, "final_norm") / change(0.01, "final_norm") == pytest.approx(2, rel=0.01)
    # the same edits added in bfloat16 and read from the network's own bfloat16 logits
    ids = torch.tensor(np.c_[np.full(5, 9), STRINGS])
    # one before each hidden symbol, after the start token
    rows, columns = torch.arange(5), torch.tensor(HIDDEN_AT)

    def in_bfloat16(size):
        def edit(module, args, output):
            output[rows, columns] += torch.tensor(size * direction, dtype=torch.bfloat16)

        handle = network.model.norm.register_forward_hook(edit)
        with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
            edited = network(input_ids=ids).logits[rows, columns, :3].double()
        handle.remove()
        with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
            plain = network(input_ids=ids).logits[rows, columns, :3].double()
        return (edited - plain).abs().sum().item()

    assert abs(in_bfloat16(0.02) / in_bfloat16(0.01) - 2) > 0.1


def test_an_edit_below_the_final_norm_on_a_bfloat16_base_with_a_float32_adapter():
    # as a GPU load makes it: the base in bfloat16, then the adapter put on, in float32
    network = tiny.with_lora(tiny.network("causal", bf16=True), tiny.SEVEN_MAPS, seed=0)
    adapter = {p.dtype for name, p in network.named_parameters() if "lora_" in name}
    base = {p.dtype for name, p in network.named_parameters() if "lora_" not in name}
    assert (adapter, base) == ({torch.float32}, {torch.bfloat16})
    model, _ = wrapped("causal", tiny.CAUSAL, mess3, network=network)
    hidden = one_hidden()
    alone, _ = model.log_probabilities(STRINGS, hidden)
    activations, _ = model.activations(STRINGS, hidden)  # the positions log_probabilities reads
    direction = np.random.default_rng(2).normal(size=(5, 16))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    for index, layer in enumerate(("layer_0", "layer_1")):
        zero, _ = model.log_probabilities(
            STRINGS, hidden, add=(layer, np.zeros((5, 16), dtype=np.float32))
        )
        # a fifth of the length of each row's stream there
        size = 0.2 * np.linalg.norm(activations[index], axis=1, keepdims=True)
        small, _ = model.log_probabilities(
            STRINGS, hidden, add=(layer, (size * direction).astype(np.float32))
        )
        assert np.isfinite(zero).all() and np.isfinite(small).all()
        # measured: the small edit moves them by 1.9e-2 at layer_0 and 2.8e-2 at layer_1
        assert np.abs(small - zero).max() > 0.01
        # the zero edit leaves them where they were but for the bfloat16 rounding of the path
        # the network takes once its stream is float32: measured 1.5e-3 and 6.5e-4
        assert np.abs(zero - alone).max() < 0.005


def test_inference_mode_and_autocast():
    for bf16 in (False, True):
        model, network = wrapped("causal", tiny.CAUSAL, network=tiny.network("causal", bf16=bf16))
        seen = []
        handle = network.model.layers[1].register_forward_pre_hook(
            lambda module, args: seen.append(
                (torch.is_inference_mode_enabled(), torch.is_autocast_enabled("cpu"))
            )
        )
        model.activations(STRINGS, hide_nothing(STRINGS))
        model.log_probabilities(STRINGS, hide_nothing(STRINGS))
        handle.remove()
        assert seen == [(True, bf16)] * 2  # autocast exactly when the weights are bfloat16
        activations, _ = model.activations(STRINGS, hide_nothing(STRINGS))
        assert activations[0].dtype == np.float32


def test_strings_run_sixteen_at_a_time_and_a_batch_with_no_position_is_skipped():
    model, network = wrapped("bidirectional", tiny.BIDIRECTIONAL)
    strings = np.random.default_rng(3).integers(0, 3, (40, 8)).astype(np.int8)
    calls = []
    network.register_forward_pre_hook(
        lambda module, args, kwargs: calls.append(kwargs["input_ids"].shape[0]), with_kwargs=True
    )
    whole, _ = model.activations(strings, hide_nothing(strings))
    assert calls == [16, 16, 8]
    hidden = np.zeros(strings.shape, dtype=bool)
    hidden[:10, 4] = True  # no position in the strings of the second and third batch
    calls.clear()
    activations, positions = model.activations(strings, hidden)
    assert calls == [16] and len(positions) == 10


def test_the_activations_live_on_disk_until_dropped(scratch):
    model, _ = wrapped("causal", tiny.CAUSAL)
    activations, _ = model.activations(STRINGS, hide_nothing(STRINGS))
    [folder] = scratch.iterdir()
    assert folder == activations.folder and len(list(folder.iterdir())) == 4  # one file per layer
    assert not activations[0].flags.writeable
    del activations
    gc.collect()
    assert list(scratch.iterdir()) == []


def test_too_little_room_is_refused_before_the_forward_pass(scratch, monkeypatch):
    model, network = wrapped("causal", tiny.CAUSAL)
    calls = []
    network.register_forward_pre_hook(lambda module, args: calls.append(1))
    # the margin alone
    monkeypatch.setattr(shutil, "disk_usage", lambda path: Usage(10**12, 0, 2**30))
    with pytest.raises(OSError, match=SCRATCH_VARIABLE):
        model.activations(STRINGS, hide_nothing(STRINGS))
    assert calls == [] and list(scratch.iterdir()) == []


def test_a_forward_pass_that_raises_half_way_leaves_no_files_and_no_hooks(scratch):
    model, network = wrapped("bidirectional", tiny.BIDIRECTIONAL)
    model.batch_size = 2
    calls = []

    def fail_on_the_second_batch(module, args):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("the second batch failed")

    handle = network.model.layers[1].register_forward_pre_hook(fail_on_the_second_batch)
    with pytest.raises(RuntimeError, match="second batch"):
        model.activations(STRINGS, hide_nothing(STRINGS))
    handle.remove()
    gc.collect()
    assert list(scratch.iterdir()) == [] and no_hooks_left(network)
    model.activations(STRINGS, hide_nothing(STRINGS))
    assert no_hooks_left(network)


def test_the_files_go_as_the_exception_leaves_a_forward_pass_that_raises(scratch):
    model, network = wrapped("bidirectional", tiny.BIDIRECTIONAL)
    model.batch_size = 2
    raised = []

    def fail_on_the_second_batch(module, args):
        if len(raised) == 1:
            raised.append(RuntimeError("the second batch failed"))
            raise raised[-1]
        raised.append(None)

    handle = network.model.layers[1].register_forward_pre_hook(fail_on_the_second_batch)
    try:
        with pytest.raises(RuntimeError) as caught:
            model.activations(STRINGS, hide_nothing(STRINGS))
        # the traceback still holds the method's frame, and with it the activations: their files
        # are gone all the same, with no collection
        assert caught.value is raised[1]  # the network's own exception, not one from the removal
        assert list(scratch.iterdir()) == []
    finally:
        handle.remove()


def test_a_network_with_an_adapter():
    tuned, network = wrapped("causal", tiny.CAUSAL, mess3)
    base, _ = wrapped("causal", tiny.CAUSAL)
    hidden = hide_nothing(STRINGS)
    activations, positions = tuned.activations(STRINGS, hidden)
    ids = given_ids(network, lambda: tuned.activations(STRINGS, hidden))
    states = hidden_states(network, ids)
    assert np.array_equal(activations[1], at(states[1], positions, 1))
    # the drawn lora_B weights change what the network computes
    assert (
        np.abs(
            tuned.log_probabilities(STRINGS, hidden)[0] - base.log_probabilities(STRINGS, hidden)[0]
        ).max()
        > 1e-3
    )


def test_the_stand_in_with_llada_names():
    for blocks, width in ((2, 16), (3, 8)):  # nothing is fixed to a number of blocks or a width
        network = tiny.llada_like(blocks=blocks, width=width)
        model, _ = wrapped("bidirectional", tiny.BIDIRECTIONAL, network=network)
        assert model.layers == tuple(f"layer_{k}" for k in range(blocks + 1)) + ("final_norm",)
        activations, positions = model.activations(STRINGS, one_hidden())
        with torch.no_grad():
            output = network(
                input_ids=torch.tensor(np.where(one_hidden(), 10, STRINGS), dtype=torch.int64),
                output_hidden_states=True,
            )
        for index in range(blocks):
            assert np.array_equal(activations[index], at(output.hidden_states[index], positions))
        assert np.array_equal(activations[blocks + 1], at(output.hidden_states[blocks], positions))
        expected = at(torch.log_softmax(output.logits.double(), dim=-1), positions)[:, [0, 1, 2]]
        np.testing.assert_allclose(
            model.log_probabilities(STRINGS, one_hidden())[0], expected, rtol=0, atol=1e-6
        )
    # the full path keeps the head out of the adapter: it is named as each block's last map is
    targets = (
        r"(.*\.)?transformer\.blocks\.\d+\.(q_proj|k_proj|v_proj|attn_out|ff_proj|up_proj|ff_out)"
    )
    adapted = tiny.with_lora(tiny.llada_like(), targets, seed=0)
    names = pretrained.adapted_modules(adapted)
    assert len(names) == 14 and not any(name.endswith("transformer.ff_out") for name in names)
    model, _ = wrapped("bidirectional", tiny.BIDIRECTIONAL, mess3, network=adapted)
    assert model.layers == LAYERS and model.process.name == "mess3"


def test_refusals():
    network = tiny.network("causal")
    network.config.model_type = "mistral"
    with pytest.raises(ValueError, match="llada, llama, qwen2"):
        wrapped("causal", tiny.CAUSAL, network=network)
    with pytest.raises(ValueError, match="token 11"):  # the head has 11 rows: tokens 0 .. 10
        wrapped("causal", TokenLayout((0, 1, 2), start_token=11, mask_token=None))
    with pytest.raises(ValueError, match="holds none"):  # the entry names an adapter
        wrapped("causal", tiny.CAUSAL, mess3, network=tiny.network("causal"))
    with pytest.raises(ValueError, match="names none"):  # the network holds one
        wrapped("causal", tiny.CAUSAL, network=tiny.network("causal", lora=True))
    with pytest.raises(
        ValueError, match="12 modules hold the adapter, not 7 in each of the 2 blocks"
    ):
        wrapped(
            "causal",
            tiny.CAUSAL,
            mess3,
            network=tiny.with_lora(tiny.network("causal"), tiny.SEVEN_MAPS[:6], seed=0),
        )
    network = tiny.network("causal")
    network.lm_head = torch.nn.Linear(16, 11, bias=True)
    with pytest.raises(ValueError, match="bias"):
        wrapped("causal", tiny.CAUSAL, network=network)
    model, _ = wrapped("bidirectional", tiny.BIDIRECTIONAL)
    hidden = one_hidden()
    for add in (
        ("layer_3", np.zeros((5, 16), np.float32)),
        ("final_norm", np.zeros((5, 16))),
        ("final_norm", np.zeros((4, 16), np.float32)),
        ("final_norm", [[0.0] * 16] * 5),
    ):
        with pytest.raises(ValueError):
            model.log_probabilities(STRINGS, hidden, add=add)
    causal, _ = wrapped("causal", tiny.CAUSAL)
    two = hidden.copy()
    two[0, 6] = True
    with pytest.raises(ValueError, match="one hidden symbol per string"):  # read_plan's refusal
        causal.activations(STRINGS, two)
    model.release()
    model.release()
    for read in (
        lambda: model.activations(STRINGS, hidden),
        lambda: model.log_probabilities(STRINGS, hidden),
    ):
        with pytest.raises(
            RuntimeError, match="^tiny-test has been released; load it again to read it$"
        ):
            read()


def test_a_configuration_that_scales_the_logits_is_refused():
    network = tiny.network("causal")
    network.config.scale_logits = True  # an option of LLaDA's configuration
    with pytest.raises(
        ValueError, match="scale_logits.*the final norm's rows times the output head's weights"
    ):
        wrapped("causal", tiny.CAUSAL, network=network)
    network.config.scale_logits = False  # as in the configuration of LLaDA-8B-Base
    model, _ = wrapped("causal", tiny.CAUSAL, network=network)
    assert model.layers == LAYERS


def test_register_enters_a_tiny_model_in_the_table_for_the_test(tmp_path, monkeypatch):
    monkeypatch.setenv(ADAPTERS_VARIABLE, str(tmp_path))
    monkeypatch.setenv(DEVICE_VARIABLE, "cpu")
    tiny.register(monkeypatch, "tiny-bidirectional-base", "bidirectional", tiny.BIDIRECTIONAL)
    tiny.register(monkeypatch, "tiny-causal-mess3", "causal", tiny.CAUSAL, mess3, seed=1)
    names = ["tiny-bidirectional-base", "small-masked", "tiny-causal-mess3"]
    loaded = [
        (model.name, type(model).__name__, model.process and model.process.name)
        for model in each_model(default=[], names=names)
    ]
    assert loaded == [
        ("tiny-bidirectional-base", "PretrainedModel", None),
        ("small-masked", "SmallModel", "mess3"),
        ("tiny-causal-mess3", "PretrainedModel", "mess3"),
    ]
    assert models.MODELS["tiny-causal-mess3"].adapter.folder == "tiny-causal-mess3"
    # any other name is checked as before
    with pytest.raises(FileNotFoundError, match="llada-mess3"):
        models.check_loadable("llada-mess3")


class NothingLoads:
    """Stands in for AutoModelForCausalLM in a test where nothing may be loaded."""

    @staticmethod
    def from_pretrained(*arguments, **options):
        raise AssertionError("a network was loaded")


def saved(tmp_path, monkeypatch):
    """A tiny causal base and its adapter, saved as a hub folder and an adapter folder are, and an
    entry for them in MODELS; the adapters are looked for where they were saved."""
    base, adapters = tmp_path / "base", tmp_path / "adapters"
    tiny.network("causal").save_pretrained(base)
    tiny.network("causal", lora=True).save_pretrained(
        adapters / "tiny-causal-mess3", save_embedding_layers=False
    )
    sha256 = hashlib.sha256(
        (adapters / "tiny-causal-mess3" / ADAPTER_WEIGHTS).read_bytes()
    ).hexdigest()
    entry = ModelEntry(
        "tiny-causal-mess3",
        "pretrained",
        str(base),
        "0" * 40,
        "causal",
        mess3,
        tiny.CAUSAL,
        Adapter("tiny-causal-mess3", sha256),
    )
    monkeypatch.setitem(MODELS, entry.name, entry)
    monkeypatch.setenv(ADAPTERS_VARIABLE, str(adapters))
    monkeypatch.setenv(DEVICE_VARIABLE, "cpu")
    return entry, adapters / "tiny-causal-mess3"


def test_load_model_loads_a_saved_base_and_its_adapter(tmp_path, monkeypatch):
    entry, folder = saved(tmp_path, monkeypatch)
    assert sorted(path.name for path in folder.iterdir()) == [
        "README.md",
        "adapter_config.json",
        "adapter_model.safetensors",
    ]
    model = load_model(entry.name)
    assert isinstance(model, pretrained.PretrainedModel) and isinstance(model, Model)
    assert (model.name, model.attention, model.process.name, model.layers, model.revision) == (
        entry.name,
        "causal",
        "mess3",
        LAYERS,
        "0" * 40,
    )
    # held as an adapter, not merged into the weights
    assert len(pretrained.adapted_modules(model._network)) == 14
    hidden = hide_nothing(STRINGS)
    loaded = model.log_probabilities(STRINGS, hidden)[0]
    in_memory, _ = wrapped("causal", tiny.CAUSAL, mess3)
    # loaded, the network attends by sdpa, and in memory eagerly: 2e-8 apart in logits
    np.testing.assert_allclose(
        loaded, in_memory.log_probabilities(STRINGS, hidden)[0], rtol=0, atol=1e-5
    )
    base_entry = dataclasses.replace(entry, name="tiny-causal-base", process=None, adapter=None)
    base = pretrained.load_pretrained(base_entry, None, "cpu")
    assert pretrained.adapted_modules(base._network) == []
    # the adapter was read
    assert np.abs(loaded - base.log_probabilities(STRINGS, hidden)[0]).max() > 1e-3
    model.release()
    with pytest.raises(RuntimeError, match="tiny-causal-mess3 has been released"):
        model.log_probabilities(STRINGS, hidden)


def test_a_changed_adapter_file_is_refused_before_anything_is_loaded(tmp_path, monkeypatch):
    entry, folder = saved(tmp_path, monkeypatch)
    data = bytearray((folder / ADAPTER_WEIGHTS).read_bytes())
    data[-1] ^= 1
    (folder / ADAPTER_WEIGHTS).write_bytes(bytes(data))
    monkeypatch.setattr(pretrained, "AutoModelForCausalLM", NothingLoads)
    with pytest.raises(
        ValueError, match=f"the entry for tiny-causal-mess3 expects {entry.adapter.sha256}$"
    ):
        load_model(entry.name)


def test_without_a_gpu_nothing_is_read(monkeypatch):
    monkeypatch.delenv(DEVICE_VARIABLE, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(pretrained, "AutoModelForCausalLM", NothingLoads)
    for name in ("llada-base", "llama-mess3", "qwen-base"):
        with pytest.raises(
            RuntimeError, match=f"^{name} is a pretrained model and needs a GPU; torch finds none$"
        ):
            load_model(name)


def test_load_network_pins_the_commit_and_sets_the_precision(monkeypatch):
    asked = []

    class Network:
        def __init__(self, model_type):
            self.config = types.SimpleNamespace(model_type=model_type, use_cache=True)
            self.steps = []

        def to(self, device):
            self.steps.append(device)
            return self

        def eval(self):
            self.steps.append("eval")
            return self

    class Loader:
        @staticmethod
        def from_pretrained(source, **options):
            asked.append((source, options))
            return Network("llada" if source == "GSAI-ML/LLaDA-8B-Base" else "llama")

    monkeypatch.setattr(pretrained, "AutoModelForCausalLM", Loader)
    # the base only: the adapter is load_pretrained's
    llada = pretrained.load_network(MODELS["llada-mess3"], "cpu")
    llama = pretrained.load_network(MODELS["llama-base"], "cuda")
    assert asked == [
        (
            "GSAI-ML/LLaDA-8B-Base",
            {
                "revision": "0f2787f2d87eac5eed8a087d5ecd24277e6255b2",
                "torch_dtype": torch.float32,
                "trust_remote_code": True,
                "low_cpu_mem_usage": True,
            },
        ),
        (
            "meta-llama/Meta-Llama-3-8B",
            {
                "revision": "8cde5ca8380496c9a6cc7ef3a8b46a0372a1d920",
                "torch_dtype": torch.bfloat16,
                "trust_remote_code": False,
                "low_cpu_mem_usage": True,
            },
        ),
    ]
    assert (llada.steps, llama.steps) == (["cpu", "eval"], ["cuda", "eval"])
    # LLaDA's own code is left with its configuration's setting
    assert (llada.config.use_cache, llama.config.use_cache) == (True, False)
    assert pretrained.REMOTE_CODE == frozenset({"GSAI-ML/LLaDA-8B-Base"})
