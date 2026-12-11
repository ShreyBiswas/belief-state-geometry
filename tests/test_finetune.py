import dataclasses
import hashlib
import json
import runpy
import sys
import types

import numpy as np
import pytest
import torch

from belief_state_geometry.masking import hide_nothing
from belief_state_geometry.models import (
    ADAPTERS_VARIABLE,
    DEVICE_VARIABLE,
    MODELS,
    Adapter,
    ModelEntry,
    load_model,
)
from belief_state_geometry.processes import mess3
from belief_state_geometry.training import next_token_loss
from tests.scripts import EXPERIMENTS, load_script

transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")
pretrained = pytest.importorskip("belief_state_geometry.pretrained")
tiny = pytest.importorskip("tests.tiny")
finetune = load_script("finetune")

SEVEN = ("down_proj", "gate_proj", "k_proj", "o_proj", "q_proj", "up_proj", "v_proj")
LLADA = r"(.*\.)?transformer\.blocks\.\d+\.(q_proj|k_proj|v_proj|attn_out|ff_proj|up_proj|ff_out)"
SMALL = {"batch_size": 4, "length": 8}  # sizes for a few steps of a tiny model


def frozen(model):
    """Every parameter of the model that is not the adapter's, in order."""
    return [
        parameter.detach().clone()
        for name, parameter in model.named_parameters()
        if "lora_" not in name
    ]


def lora(model):
    return {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
        if "lora_" in name
    }


def test_the_recipe():
    assert (finetune.RANK, finetune.ALPHA, finetune.DROPOUT) == (16, 32, 0.0)
    assert finetune.SEVEN_MAPS == SEVEN
    assert finetune.TARGETS == {"llama": SEVEN, "qwen2": SEVEN, "llada": LLADA}
    assert finetune.LEARNING_RATES == (1e-4, 3e-4)
    assert (finetune.SELECTION_WINDOW, finetune.STEPS, finetune.BATCH_SIZE, finetune.LENGTH) == (
        500,
        3_000,
        64,
        64,
    )
    assert (finetune.CLIP, finetune.FLOOR, finetune.ADAPTER_SEED, finetune.STRING_SEED) == (
        1.0,
        1e-3,
        20260814,
        101,
    )
    assert finetune.OUT == EXPERIMENTS.parent / "trained"


def test_the_adapter_of_a_causal_model():
    network = tiny.network("causal")
    ids = torch.tensor([[9, 0, 1, 2, 0, 0]])
    with torch.no_grad():
        logits = network(input_ids=ids).logits
    base = frozen(network)
    model = finetune.add_adapter(network)
    adapted = pretrained.adapted_modules(model)
    assert len(adapted) == 14 and {name.rsplit(".", 1)[1] for name in adapted} == set(SEVEN)
    assert [model.get_submodule(name).scaling for name in adapted] == [{"default": 2.0}] * 14
    trainable = {
        name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad
    }
    assert len(trainable) == 28 and all("lora_" in name for name in trainable)
    # rank 16: 16 x (inputs + outputs) per map; per block 4 x 16 x 32 + 3 x 16 x 48
    assert sum(parameter.numel() for parameter in trainable.values()) == 8_704
    assert all(torch.equal(a, b) for a, b in zip(base, frozen(model), strict=True))
    with torch.no_grad():  # every lora_B starts at 0, so the network is unchanged
        assert torch.equal(model(input_ids=ids).logits, logits)
    torch.manual_seed(1)
    torch.rand(3)  # whatever the generator held before, the adapter starts the same
    again = finetune.add_adapter(tiny.network("causal"))
    first, second = lora(model), lora(again)
    assert first.keys() == second.keys() and all(
        torch.equal(first[name], second[name]) for name in first
    )


def test_the_adapter_of_llada_leaves_its_output_head_alone():
    model = finetune.add_adapter(tiny.llada_like(blocks=3))
    adapted = pretrained.adapted_modules(model)
    assert len(adapted) == 21 and not any(name.endswith("transformer.ff_out") for name in adapted)
    # the seven names alone adapt the output head too, which is named as each block's last map
    config = peft.LoraConfig(
        r=4,
        target_modules=["q_proj", "k_proj", "v_proj", "attn_out", "ff_proj", "up_proj", "ff_out"],
    )
    assert (
        len(pretrained.adapted_modules(peft.get_peft_model(tiny.llada_like(blocks=3), config)))
        == 22
    )


def test_add_adapter_refusals(monkeypatch):
    network = tiny.network("causal")
    network.config.model_type = "gpt2"
    with pytest.raises(ValueError, match="no adapter targets are known for a model of type 'gpt2'"):
        finetune.add_adapter(network)
    monkeypatch.setitem(finetune.TARGETS, "llama", ("q_proj",))
    with pytest.raises(
        ValueError, match="^2 modules hold the adapter, not 7 in each of the 2 blocks$"
    ):
        finetune.add_adapter(tiny.network("causal"))
    monkeypatch.setitem(finetune.TARGETS, "llama", SEVEN)
    wrap = peft.get_peft_model

    def unfrozen(network, config):
        model = wrap(network, config)
        model.get_base_model().lm_head.weight.requires_grad_(True)
        return model

    monkeypatch.setattr(finetune, "get_peft_model", unfrozen)
    with pytest.raises(
        ValueError, match="only the adapter may be trained, but these are too: .*lm_head.weight$"
    ):
        finetune.add_adapter(tiny.network("causal"))


def test_select_learning_rate():
    curves = {3e-4: np.array([5.0, 1.0, 1.0]), 1e-4: np.array([0.0, 2.0, 2.0])}
    assert finetune.select_learning_rate(curves, window=2) == 3e-4  # 1.0 against 2.0
    assert finetune.select_learning_rate(curves, window=3) == 1e-4  # 7/3 against 4/3
    # a tie
    assert finetune.select_learning_rate({3e-4: np.ones(4), 1e-4: np.ones(4)}, window=4) == 1e-4
    with pytest.raises(ValueError, match="no curve"):
        finetune.select_learning_rate({}, window=1)
    with pytest.raises(ValueError, match="has 3 steps, fewer than the window of 4"):
        finetune.select_learning_rate(curves, window=4)
    with pytest.raises(ValueError, match="fewer than the window of 500"):  # the default window
        finetune.select_learning_rate({1e-4: np.ones(499)})


def test_fine_tune_trains_by_the_recipe(monkeypatch):
    calls = []

    def recorded(forward, parameters, process, layout, attention, **options):
        logits = forward(torch.zeros((2, 5), dtype=torch.int64))
        calls.append(
            (
                logits.dtype,
                process.name,
                layout,
                attention,
                options.pop("report") is not None,
                options,
            )
        )
        # three times higher at 3e-4, so 1e-4 is kept
        return np.arange(options["steps"], 0, -1.0) * options["learning_rate"]

    monkeypatch.setattr(finetune, "train", recorded)
    sizes = {"steps": 4, "batch_size": 8, "length": 16}
    for network, layout, attention, floor in (
        (tiny.network("causal"), tiny.CAUSAL, "causal", 0.0),
        (tiny.llada_like(), tiny.BIDIRECTIONAL, "bidirectional", 1e-3),
        (tiny.network("causal", bf16=True), tiny.CAUSAL, "causal", 0.0),
    ):
        calls.clear()
        kept, curves = finetune.fine_tune(
            finetune.add_adapter(network),
            mess3(),
            layout,
            attention,
            learning_rates=(1e-4, 3e-4),
            window=2,
            **sizes,
        )
        assert kept == 1e-4 and list(curves) == [1e-4, 3e-4]
        common = sizes | {"seed": 101, "clip": 1.0, "floor": floor}
        # autocast on bfloat16 weights only
        dtype = torch.bfloat16 if network.dtype == torch.bfloat16 else torch.float32
        assert calls == [
            (dtype, "mess3", layout, attention, True, common | {"learning_rate": rate})
            for rate in (1e-4, 3e-4)
        ]


def test_fine_tune_trains_each_rate_from_the_same_start():
    network = tiny.network("causal")
    base = frozen(network)
    model = finetune.add_adapter(network)
    kept, curves = finetune.fine_tune(
        model,
        mess3(),
        tiny.CAUSAL,
        "causal",
        learning_rates=(3e-2, 1e-3),
        steps=3,
        window=2,
        **SMALL,
    )
    assert list(curves) == [3e-2, 1e-3] and all(
        curve.dtype == np.float64 and curve.shape == (3,) for curve in curves.values()
    )
    assert curves[1e-3][0] == curves[3e-2][0]  # the same start and the same strings
    assert curves[1e-3][1] != curves[3e-2][1]
    assert kept == finetune.select_learning_rate(curves, 2) and not model.training
    # the first rate trained is kept, so the model holds its adapter only if fine_tune puts it
    # back after the last rate has trained
    assert kept == 3e-2
    assert all(torch.equal(a, b) for a, b in zip(base, frozen(model), strict=True))
    # the second rate started from the initial adapter, not from where the first left it: a run
    # of each rate alone gives the same losses
    held, ends = lora(model), {}
    for rate in (3e-2, 1e-3):
        alone = finetune.add_adapter(tiny.network("causal"))
        _, single = finetune.fine_tune(
            alone,
            mess3(),
            tiny.CAUSAL,
            "causal",
            learning_rates=(rate,),
            steps=3,
            window=2,
            **SMALL,
        )
        assert np.array_equal(single[rate], curves[rate])
        ends[rate] = lora(alone)
    # the model holds the kept rate's final adapter in all 28 tensors (A and B of 14 maps), and
    # none of the other rate's
    assert held.keys() == ends[3e-2].keys() == ends[1e-3].keys() and len(held) == 28
    assert all(torch.equal(held[name], ends[3e-2][name]) for name in held)
    assert not any(torch.equal(held[name], ends[1e-3][name]) for name in held)


def test_a_few_steps_lower_the_loss_on_a_fixed_batch():
    model = finetune.add_adapter(tiny.network("causal"))
    fixed = mess3().sample(64, 16, seed=99)

    def loss():
        with torch.no_grad():
            return float(
                next_token_loss(lambda tokens: model(input_ids=tokens).logits, fixed, tiny.CAUSAL)
            )

    before = loss()
    finetune.fine_tune(
        model,
        mess3(),
        tiny.CAUSAL,
        "causal",
        learning_rates=(1e-2,),
        steps=8,
        batch_size=16,
        length=16,
        window=4,
    )
    assert loss() < before - 0.1  # 2.428 to 2.236 when this test was written


def saved_base(tmp_path, monkeypatch):
    """A tiny causal base saved as a hub folder, with a fine-tuned row for it in MODELS."""
    tiny.network("causal").save_pretrained(tmp_path / "base")
    entry = ModelEntry(
        "tiny-causal-mess3",
        "pretrained",
        str(tmp_path / "base"),
        "0" * 40,
        "causal",
        mess3,
        tiny.CAUSAL,
        Adapter("tiny-causal-mess3", "0" * 64),
    )
    monkeypatch.setitem(MODELS, entry.name, entry)
    monkeypatch.setenv(DEVICE_VARIABLE, "cpu")
    return entry


def test_run_writes_an_adapter_the_loader_reads(tmp_path, monkeypatch, capsys):
    entry = saved_base(tmp_path, monkeypatch)
    out = tmp_path / "trained"
    folder = finetune.run(entry.name, learning_rates=(1e-3, 3e-3), steps=3, out=out)
    assert folder == out / entry.name
    assert sorted(path.name for path in folder.iterdir()) == [
        "README.md",
        "adapter_config.json",
        "adapter_model.safetensors",
    ]
    record = json.loads((out / f"{entry.name}.json").read_text())
    assert set(record) == {
        "name",
        "source",
        "revision",
        "process",
        "attention",
        "layout",
        "rank",
        "alpha",
        "dropout",
        "targets",
        "learning_rates",
        "window",
        "window_means",
        "learning_rate",
        "steps",
        "batch_size",
        "length",
        "clip",
        "floor",
        "adapter_seed",
        "string_seed",
        "sha256",
        "bytes",
        "versions",
        "code_version",
        "seconds",
        "losses",
    }
    expected = {
        "name": entry.name,
        "source": entry.source,
        "revision": "0" * 40,
        "process": "mess3",
        "attention": "causal",
        "rank": 16,
        "alpha": 32,
        "dropout": 0.0,
        "targets": list(SEVEN),
        "learning_rates": [1e-3, 3e-3],
        "window": 3,
        "steps": 3,
        "batch_size": 64,
        "length": 64,
        "clip": 1.0,
        "floor": 0.0,
        "adapter_seed": 20260814,
        "string_seed": 101,
    }
    assert {key: record[key] for key in expected} == expected
    assert record["layout"] == {
        "symbol_tokens": [0, 1, 2],
        "start_token": 9,
        "mask_token": None,
        "trained_columns": None,
    }
    assert (
        set(record["versions"]) == {"torch", "transformers", "peft"}
        and record["versions"]["peft"] == peft.__version__
    )
    losses = {float(rate): np.array(curve) for rate, curve in record["losses"].items()}
    assert set(losses) == {1e-3, 3e-3} and all(len(curve) == 3 for curve in losses.values())
    assert record["learning_rate"] == finetune.select_learning_rate(losses, 3)
    assert record["window_means"] == {
        rate: pytest.approx(np.mean(curve)) for rate, curve in record["losses"].items()
    }
    weights = folder / "adapter_model.safetensors"
    sha256 = hashlib.sha256(weights.read_bytes()).hexdigest()
    assert (record["sha256"], record["bytes"]) == (sha256, weights.stat().st_size)
    assert f"adapter sha256 {sha256}" in capsys.readouterr().out
    # trained/ is laid out as the loader looks for adapters: point the variable at it
    monkeypatch.setitem(
        MODELS, entry.name, dataclasses.replace(entry, adapter=Adapter(entry.name, sha256))
    )
    monkeypatch.setenv(ADAPTERS_VARIABLE, str(out))
    model = load_model(entry.name)
    assert len(pretrained.adapted_modules(model._network)) == 14
    strings = mess3().sample(4, 16, seed=0)
    tuned = model.log_probabilities(strings, hide_nothing(strings))[0]
    plain = pretrained.load_pretrained(
        dataclasses.replace(entry, name="tiny-causal-base", process=None, adapter=None), None, "cpu"
    )
    # trained
    assert np.abs(tuned - plain.log_probabilities(strings, hide_nothing(strings))[0]).max() > 1e-4
    with pytest.raises(ValueError, match="exists, and finetune.py never overwrites a file"):
        finetune.run(entry.name, learning_rates=(1e-3,), steps=3, out=out)


def test_run_prepares_llada_with_its_own_checkpointing(tmp_path, monkeypatch):
    network, calls = tiny.llada_like(), []
    network.model.set_activation_checkpointing = calls.append  # stands in for LLaDA's own method
    # as LLaDA's configuration module has
    strategies = types.SimpleNamespace(whole_layer="whole layer")
    monkeypatch.setattr(tiny, "ActivationCheckpointingStrategy", strategies, raising=False)
    monkeypatch.setattr(pretrained, "load_network", lambda entry, device: network)
    entry = tiny.entry("tiny-llada-mess3", "bidirectional", tiny.BIDIRECTIONAL, mess3)
    monkeypatch.setitem(MODELS, entry.name, entry)
    monkeypatch.setenv(DEVICE_VARIABLE, "cpu")
    folder = finetune.run(entry.name, learning_rates=(1e-3,), steps=2, out=tmp_path)
    assert calls == ["whole layer"]  # and not the gradient checkpointing of transformers
    record = json.loads((tmp_path / f"{entry.name}.json").read_text())
    assert (record["targets"], record["floor"], record["attention"]) == (
        LLADA,
        1e-3,
        "bidirectional",
    )
    config = json.loads((folder / "adapter_config.json").read_text())
    assert (config["target_modules"], config["r"], config["lora_alpha"]) == (LLADA, 16, 32)


def test_run_refuses_before_anything_is_loaded(tmp_path, monkeypatch):
    def nothing_loads(entry, device):
        raise AssertionError("a network was loaded")

    monkeypatch.setattr(pretrained, "load_network", nothing_loads)
    with pytest.raises(SystemExit, match="^unknown model names: no-such-model;"):
        finetune.run("no-such-model", out=tmp_path)
    with pytest.raises(SystemExit, match="^llama-base has no adapter"):
        finetune.run("llama-base", out=tmp_path)
    for rates in ((), (1e-4, 1e-4), (0.0,)):
        with pytest.raises(ValueError, match="one or more different rates above 0"):
            finetune.run("llama-mess3", learning_rates=rates, out=tmp_path)
    with pytest.raises(ValueError, match="steps must be at least 1, not 0"):
        finetune.run("llama-mess3", steps=0, out=tmp_path)
    for made in (tmp_path / "llama-mess3.json", tmp_path / "llama-mess3"):
        made.mkdir()
        with pytest.raises(ValueError, match=f"^{made} exists"):
            finetune.run("llama-mess3", out=tmp_path)
        made.rmdir()
    monkeypatch.delenv(DEVICE_VARIABLE, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(
        RuntimeError, match="^llama-mess3 is a pretrained model and needs a GPU; torch finds none$"
    ):
        finetune.run("llama-mess3", out=tmp_path)
    assert not any(tmp_path.iterdir())


def test_the_command_line_reaches_run(monkeypatch):
    def nothing_loads(entry, device):
        raise AssertionError("a network was loaded")

    monkeypatch.setattr(pretrained, "load_network", nothing_loads)
    script = str(EXPERIMENTS / "finetune.py")
    monkeypatch.setattr(sys, "argv", ["finetune.py", "llama-base"])
    with pytest.raises(SystemExit, match="^llama-base has no adapter"):
        runpy.run_path(script, run_name="__main__")
    monkeypatch.setattr(sys, "argv", ["finetune.py", "--steps", "0", "llama-mess3"])
    with pytest.raises(ValueError, match="steps must be at least 1, not 0"):
        runpy.run_path(script, run_name="__main__")
    monkeypatch.setattr(sys, "argv", ["finetune.py", "--learning-rate", "-1", "llama-mess3"])
    with pytest.raises(ValueError, match=r"not \(-1.0,\)"):  # one rate, given alone
        runpy.run_path(script, run_name="__main__")
