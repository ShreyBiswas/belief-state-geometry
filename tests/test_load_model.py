import dataclasses
import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

from belief_state_geometry import models
from belief_state_geometry.beliefs import next_symbol_probabilities, symbol_posteriors
from belief_state_geometry.masking import hide_nothing, hide_scattered
from belief_state_geometry.models import (
    ADAPTER_CONFIG,
    ADAPTER_WEIGHTS,
    ADAPTERS,
    ADAPTERS_VARIABLE,
    CHECKPOINTS,
    DEVICE_VARIABLE,
    MODELS,
    SCRATCH_VARIABLE,
    Adapter,
    CommandLine,
    TokenLayout,
    adapter_folder,
    adapters_root,
    check_loadable,
    command_line,
    each_model,
    load_model,
    model_names,
    pretrained_device,
)
from belief_state_geometry.processes import zero_one_random

ROOT = Path(models.__file__).resolve().parents[1]

MASKED = TokenLayout((0, 1, 2), start_token=3, mask_token=4)
NEXT_TOKEN = TokenLayout((0, 1, 2), start_token=3, mask_token=None, trained_columns=64)
MASKED_TWO = TokenLayout((0, 1), start_token=2, mask_token=3)
NEXT_TOKEN_TWO = TokenLayout((0, 1), start_token=2, mask_token=None, trained_columns=64)
# name: attention, layout, sha256 of checkpoints/<name>.safetensors, process, bytes; in table order
TABLE = {
    "small-masked": (
        "bidirectional",
        MASKED,
        "2784d4b1c7d9f3bdc8dfb8ea5ca45ff3071bdb81507c71e6e37118573410dd6d",
        "mess3",
        623_160,
    ),
    "small-next-token": (
        "causal",
        NEXT_TOKEN,
        "acc8ad74b542e1ac00add97976571ca18b8fa1a4aa7a48ccb87563b302dec557",
        "mess3",
        623_160,
    ),
    "small-masked-seed-1": (
        "bidirectional",
        MASKED,
        "73ed42f7a2bf6e460406367daaa372dadb9d0b6a2c7337e32f0f79b7c3b1c4e9",
        "mess3",
        623_160,
    ),
    "small-next-token-seed-1": (
        "causal",
        NEXT_TOKEN,
        "bb1125dca1a6f6b2b26c022394f73cf60474b7822be371ce13cbb7cf34a5b6ae",
        "mess3",
        623_160,
    ),
    "small-next-token-zero-one-random": (
        "causal",
        NEXT_TOKEN_TWO,
        "03f4366ccdcb83dd77a7ac03979cef3129c26dd05ae5b438be01a55abf4e1bd8",
        "zero_one_random",
        622_648,
    ),
    "small-masked-zero-one-random": (
        "bidirectional",
        MASKED_TWO,
        "011e873507c053bbbd95343ad5054f001cf18c9f5a60a0bafe38b0738eae79cd",
        "zero_one_random",
        622_648,
    ),
    "small-next-token-random-random-xor": (
        "causal",
        NEXT_TOKEN_TWO,
        "e4eb0897397fca664b7273f81e0239bcf69b7ac167133522a2b735b4c24ed0f8",
        "random_random_xor",
        622_648,
    ),
    "small-masked-random-random-xor": (
        "bidirectional",
        MASKED_TWO,
        "06622659cd37db659a0b342af313e13e70d7fc2d931b6e36cdba34379f22b319",
        "random_random_xor",
        622_648,
    ),
    "small-masked-random-random-xor-seed-1": (
        "bidirectional",
        MASKED_TWO,
        "5ce535a20a58f4f6a05c7e9275e2fe6a5dbf156d604fe0eb3ec9a2ab01bbe7cd",
        "random_random_xor",
        622_648,
    ),
    "small-masked-random-random-xor-lr-0.003": (
        "bidirectional",
        MASKED_TWO,
        "2e8cd24d970e07e5ec6cebfa3747d10743ae0918c56491a79a9cbdeb65ad4cc7",
        "random_random_xor",
        622_648,
    ),
    "small-masked-untrained": (
        "bidirectional",
        MASKED,
        "2c7c7fbe59ea23aa9197dc68010eba6629f58d3c5640086a04a84f0b05e429ee",
        "mess3",
        623_160,
    ),
    "small-masked-untrained-seed-1": (
        "bidirectional",
        MASKED,
        "54b21dd59f0b9c0e10d29c1c4f9511d75055e052a2a22f9e083f43a6a1c2c4be",
        "mess3",
        623_160,
    ),
}
TWO_SYMBOLS = [name for name, row in TABLE.items() if row[3] != "mess3"]
# the three masked random_random_xor models predict an approximately uniform distribution and
# learn no belief
UNIFORM = {
    "small-masked-random-random-xor",
    "small-masked-random-random-xor-seed-1",
    "small-masked-random-random-xor-lr-0.003",
}
LLADA = ("GSAI-ML/LLaDA-8B-Base", "0f2787f2d87eac5eed8a087d5ecd24277e6255b2")
LLAMA = ("meta-llama/Meta-Llama-3-8B", "8cde5ca8380496c9a6cc7ef3a8b46a0372a1d920")
QWEN = ("Qwen/Qwen2.5-7B", "d149729398750b98c0af14eb82c78cfe92750796")
# " stone", " river", " cloud", then " glass", " door", " lamp", in each model's vocabulary
LLADA_1 = TokenLayout((11979, 13750, 10333), start_token=None, mask_token=126336)
LLADA_2 = TokenLayout((7966, 6377, 28651), start_token=None, mask_token=126336)
LLADA_TWO = TokenLayout((11979, 13750), start_token=None, mask_token=126336)
LLAMA_1 = TokenLayout((9998, 15140, 9624), start_token=128000, mask_token=None)
LLAMA_2 = TokenLayout((9168, 6134, 29062), start_token=128000, mask_token=None)
LLAMA_TWO = TokenLayout((9998, 15140), start_token=128000, mask_token=None)
QWEN_1 = TokenLayout((9798, 14796, 9437), start_token=None, mask_token=None)
# name: base, attention, layout, process, (sha256, bytes) of the adapter weights; table order
PRETRAINED = {
    "llada-base": (LLADA, "bidirectional", LLADA_1, None, None),
    "llama-base": (LLAMA, "causal", LLAMA_1, None, None),
    "qwen-base": (QWEN, "causal", QWEN_1, None, None),
    "llada-base-assignment-2": (LLADA, "bidirectional", LLADA_2, None, None),
    "llama-base-assignment-2": (LLAMA, "causal", LLAMA_2, None, None),
    "llada-mess3": (
        LLADA,
        "bidirectional",
        LLADA_1,
        "mess3",
        ("f9d127d560cdc3d2bb57af523adf0428f28fc479e679e448bc43ed97be6f1a51", 167_834_088),
    ),
    "llama-mess3": (
        LLAMA,
        "causal",
        LLAMA_1,
        "mess3",
        ("6157365cf09793b12c393763ccd674fbf1d57be21145f1ab0e9534ef67986417", 167_832_240),
    ),
    "qwen-mess3": (
        QWEN,
        "causal",
        QWEN_1,
        "mess3",
        ("f56192de9285f4fdd64d500eb6d4dd11cdff611dd7fac9bb695cc0fecd6547af", 161_533_192),
    ),
    "llada-mess3-assignment-2": (
        LLADA,
        "bidirectional",
        LLADA_2,
        "mess3",
        ("4bac7476e373e96a346f7ea9d6913e9d99fe6620b4fd96a58874dd8fe7ed3cc9", 167_834_088),
    ),
    "llama-mess3-assignment-2": (
        LLAMA,
        "causal",
        LLAMA_2,
        "mess3",
        ("2ce6394b7de301630c227bca6126312f879e9c2aec6483ffe55882072b4f6b7d", 167_832_240),
    ),
    "llada-zero-one-random": (
        LLADA,
        "bidirectional",
        LLADA_TWO,
        "zero_one_random",
        ("45076cbbf50343763ab91dffc9ecd6cab3dda54ffed36b5aae77d4592941f4c3", 167_834_088),
    ),
    "llama-zero-one-random": (
        LLAMA,
        "causal",
        LLAMA_TWO,
        "zero_one_random",
        ("caa86280d8f8dcbb36c6268e6490cc6660c7c80139abead7be1160de2f1d2266", 167_832_240),
    ),
    "llada-random-random-xor": (
        LLADA,
        "bidirectional",
        LLADA_TWO,
        "random_random_xor",
        ("3f9bc13bf8379ca861cd6c30a6903288e6b5b0783bb30fda3f2cd8efc97e77ad", 167_834_088),
    ),
    "llama-random-random-xor": (
        LLAMA,
        "causal",
        LLAMA_TWO,
        "random_random_xor",
        ("2613de6f0ebba6e23df32147b798753a611a4d7b888f857dc52c2f2ee0bf7dd3", 167_832_240),
    ),
}
FINE_TUNED = [name for name, row in PRETRAINED.items() if row[4] is not None]


def one_hidden():
    strings = np.zeros((1, 64), dtype=np.int8)
    hidden = np.zeros((1, 64), dtype=bool)
    hidden[0, 3] = True
    return strings, hidden


def test_the_table_and_the_files():
    assert list(MODELS) == list(TABLE) + list(PRETRAINED)
    assert (models.MASKED_TWO_SYMBOLS, models.NEXT_TOKEN_TWO_SYMBOLS) == (
        MASKED_TWO,
        NEXT_TOKEN_TWO,
    )
    for name, (attention, layout, sha256, process, size) in TABLE.items():
        entry = MODELS[name]
        assert (entry.name, entry.kind, entry.source) == (name, "small", f"{name}.safetensors")
        assert (entry.attention, entry.layout, entry.revision) == (attention, layout, sha256)
        assert entry.process().name == process
        path = CHECKPOINTS / entry.source
        assert path.stat().st_size == size
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sha256


@pytest.mark.parametrize("name", TWO_SYMBOLS)
def test_a_model_of_two_symbols_codes_its_own_process(name):
    model = load_model(name)
    process = model.process
    assert (process.name, process.symbols) == (TABLE[name][3], 2)
    assert model.layers == ("layer_0", "layer_1", "layer_2", "layer_3", "final_norm")
    strings = process.sample(200, 64, seed=0)
    if model.attention == "causal":
        hidden, exact = hide_nothing(strings), next_symbol_probabilities
    else:
        hidden, exact = hide_scattered(strings, 8, seed=1), symbol_posteriors
    log_probabilities, positions = model.log_probabilities(strings, hidden)
    optimum = exact(process, strings, hidden, at=positions)
    observed = strings[positions.string, positions.symbol]
    rows = np.arange(len(positions))
    model_code = -log_probabilities[rows, observed].mean()
    optimal_code = -np.log(optimum[rows, observed]).mean()
    if name in UNIFORM:
        assert abs(model_code - np.log(2)) < 1e-3 and model_code - optimal_code > 0.4
    else:
        # within 5e-4 nats of the optimum; with the start and mask tokens swapped, 1e-3 to 0.17
        assert abs(model_code - optimal_code) < 5e-4


def test_model_entry_refusals():
    entry = MODELS["small-next-token"]
    with pytest.raises(ValueError):  # a causal model with a mask token
        dataclasses.replace(entry, layout=TokenLayout((0, 1, 2), 3, 4))
    with pytest.raises(ValueError):  # not a sha256
        dataclasses.replace(entry, revision="acc8ad74")
    adapter = Adapter("llama-mess3", "0" * 64)
    with pytest.raises(ValueError, match="a small model has no adapter"):
        dataclasses.replace(entry, adapter=adapter)
    with pytest.raises(ValueError, match="3 symbol tokens, but the process has 2 symbols"):
        dataclasses.replace(entry, process=zero_one_random)
    base, tuned = MODELS["llama-base"], MODELS["llama-mess3"]
    for revision in ("main", LLAMA[1].upper(), LLAMA[1][:12], "0" * 64):
        with pytest.raises(ValueError, match="40 lowercase hex characters"):
            dataclasses.replace(base, revision=revision)
    with pytest.raises(ValueError, match="exactly when it was trained on a process"):
        dataclasses.replace(base, adapter=adapter)  # an adapter, but trained on no process
    with pytest.raises(ValueError, match="exactly when it was trained on a process"):
        dataclasses.replace(tuned, adapter=None)  # trained on a process, but no adapter
    with pytest.raises(ValueError, match="2 symbol tokens, but the process has 3 symbols"):
        dataclasses.replace(MODELS["llama-zero-one-random"], process=tuned.process)


def test_adapter_refusals():
    assert Adapter("llada-mess3", "0" * 64).folder == "llada-mess3"
    for folder in (
        "llada/mess3",
        "../llada-mess3",
        "/adapters/llada-mess3",
        "Llada-mess3",
        "",
        "-llada",
    ):
        with pytest.raises(ValueError, match="plain name"):
            Adapter(folder, "0" * 64)
    for sha256 in ("0" * 63, "A" * 64, "g" * 64, "0" * 65):
        with pytest.raises(ValueError, match="64 lowercase hex characters"):
            Adapter("llada-mess3", sha256)


def test_the_pretrained_rows():
    layouts = (
        models.LLADA_TOKENS,
        models.LLADA_TOKENS_2,
        models.LLADA_TWO_SYMBOLS,
        models.LLAMA_TOKENS,
        models.LLAMA_TOKENS_2,
        models.LLAMA_TWO_SYMBOLS,
        models.QWEN_TOKENS,
    )
    assert layouts == (LLADA_1, LLADA_2, LLADA_TWO, LLAMA_1, LLAMA_2, LLAMA_TWO, QWEN_1)
    assert (models.LLADA_8B, models.LLAMA_3_8B, models.QWEN_7B) == (LLADA, LLAMA, QWEN)
    for name, (base, attention, layout, process, adapter) in PRETRAINED.items():
        entry = MODELS[name]
        assert (entry.name, entry.kind, (entry.source, entry.revision)) == (
            name,
            "pretrained",
            base,
        )
        assert (entry.attention, entry.layout) == (attention, layout)
        assert (None if entry.process is None else entry.process().name) == process
        # an adapter's folder is the model's own name
        assert entry.adapter == (None if adapter is None else Adapter(name, adapter[0]))
    # no Qwen row for the second assignment or a two-symbol process: no such adapter exists
    assert [name for name in PRETRAINED if name.startswith("qwen")] == ["qwen-base", "qwen-mess3"]
    assert len(FINE_TUNED) == 9


@pytest.mark.parametrize("name", FINE_TUNED)
def test_an_adapter_in_place_is_the_one_the_table_names(name):
    folder = adapters_root() / name
    if not folder.is_dir():
        pytest.skip(f"the adapter of {name} is not in {adapters_root()}")
    assert (folder / ADAPTER_WEIGHTS).stat().st_size == PRETRAINED[name][4][1]
    assert adapter_folder(MODELS[name]) == folder  # its sha256 is the table's


def test_where_adapters_are_looked_for(tmp_path, monkeypatch):
    assert ADAPTERS == ROOT / "adapters" and ADAPTERS.parent == CHECKPOINTS.parent
    assert "adapters/" in (ROOT / ".gitignore").read_text().splitlines()  # never committed
    monkeypatch.delenv(ADAPTERS_VARIABLE, raising=False)
    assert adapters_root() == ADAPTERS
    monkeypatch.setenv(ADAPTERS_VARIABLE, str(tmp_path))
    assert adapters_root() == tmp_path  # the environment is read at each call


def test_adapter_folder_checks_the_sha256_of_the_weights_file_only(tmp_path, monkeypatch):
    monkeypatch.setenv(ADAPTERS_VARIABLE, str(tmp_path))
    assert (
        adapter_folder(MODELS["llama-base"]) is None
        and adapter_folder(MODELS["small-masked"]) is None
    )
    folder = tmp_path / "llama-mess3"
    folder.mkdir()
    (folder / ADAPTER_CONFIG).write_text("{}")
    (folder / ADAPTER_WEIGHTS).write_bytes(b"adapter weights")
    sha256 = hashlib.sha256(b"adapter weights").hexdigest()
    entry = dataclasses.replace(MODELS["llama-mess3"], adapter=Adapter("llama-mess3", sha256))
    assert adapter_folder(entry) == folder
    (folder / ADAPTER_CONFIG).write_text('{"r": 16}')  # not hashed: its bytes vary between saves
    assert adapter_folder(entry) == folder
    expected = MODELS["llama-mess3"].adapter.sha256
    with pytest.raises(ValueError) as refused:  # another file under the right name
        adapter_folder(MODELS["llama-mess3"])
    # the words used for a small checkpoint
    assert (
        str(refused.value) == f"{folder / ADAPTER_WEIGHTS}: the file's sha256 is {sha256}, "
        f"but the entry for llama-mess3 expects {expected}"
    )


def test_a_missing_adapter_says_where_it_was_looked_for(tmp_path, monkeypatch):
    entry = MODELS["qwen-mess3"]
    monkeypatch.setenv(ADAPTERS_VARIABLE, str(tmp_path / "given"))
    monkeypatch.setattr(models, "ADAPTERS", tmp_path / "beside-the-source")
    with pytest.raises(FileNotFoundError) as refused:
        adapter_folder(entry)
    message = str(refused.value)
    for words in (
        "qwen-mess3",
        str(tmp_path / "given" / "qwen-mess3"),
        f"{ADAPTERS_VARIABLE} is set to {tmp_path / 'given'}",
        str(tmp_path / "beside-the-source"),
    ):
        assert words in message
    (tmp_path / "given" / "qwen-mess3").mkdir(parents=True)
    (tmp_path / "given" / "qwen-mess3" / ADAPTER_CONFIG).write_text("{}")
    # the weights are missing
    with pytest.raises(FileNotFoundError, match="adapter_model.safetensors"):
        adapter_folder(entry)
    monkeypatch.delenv(ADAPTERS_VARIABLE)
    with pytest.raises(FileNotFoundError) as refused:
        adapter_folder(entry)
    message = str(refused.value)
    assert (
        str(tmp_path / "beside-the-source" / "qwen-mess3") in message
        and f"{ADAPTERS_VARIABLE} is not set" in message
    )


def test_pretrained_device(monkeypatch):
    monkeypatch.setenv(DEVICE_VARIABLE, "cpu")
    assert pretrained_device("llada-base") == "cpu"
    for value in ("cuda", "CPU", ""):
        monkeypatch.setenv(DEVICE_VARIABLE, value)
        with pytest.raises(
            ValueError, match=f"^{DEVICE_VARIABLE} may only be set to 'cpu', not '{value}'$"
        ):
            pretrained_device("llada-base")
    monkeypatch.delenv(DEVICE_VARIABLE)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(
        RuntimeError, match="^llada-base is a pretrained model and needs a GPU; torch finds none$"
    ):
        pretrained_device("llada-base")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert pretrained_device("llada-base") == "cuda"


def test_the_checks_before_loading_import_no_torch():
    lines = [
        "import os, sys",
        f"os.environ[{DEVICE_VARIABLE!r}] = 'cpu'",
        "from belief_state_geometry.models import check_loadable",
        "check_loadable('llada-base')",
        "check_loadable('small-masked')",
        "print('torch' in sys.modules)",
    ]
    finished = subprocess.run(
        [sys.executable, "-c", "\n".join(lines)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    assert finished.stdout.strip() == "False"


def test_check_loadable(tmp_path, monkeypatch):
    monkeypatch.setenv(ADAPTERS_VARIABLE, str(tmp_path))
    with pytest.raises(
        KeyError, match="no model is named 'llada'; the known models are small-masked"
    ):
        check_loadable("llada")
    monkeypatch.setenv(DEVICE_VARIABLE, "a GPU please")
    # nothing more is checked for a small row: the variable is not read
    check_loadable("small-masked")
    with pytest.raises(ValueError, match="a GPU please"):
        check_loadable("llada-base")
    monkeypatch.setenv(DEVICE_VARIABLE, "cpu")
    check_loadable("llada-base")  # a base model has no adapter
    with pytest.raises(FileNotFoundError, match="llada-mess3"):
        check_loadable("llada-mess3")
    monkeypatch.delenv(DEVICE_VARIABLE)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="needs a GPU"):  # the GPU is checked before the adapter
        check_loadable("llada-mess3")


def test_check_loadable_refuses_a_scratch_folder_that_is_not_there_or_cannot_be_written(
    tmp_path, monkeypatch
):
    monkeypatch.setenv(DEVICE_VARIABLE, "cpu")
    missing = tmp_path / "missing"
    monkeypatch.setenv(SCRATCH_VARIABLE, str(missing))
    check_loadable("small-masked")  # a small model keeps no activations on disk
    with pytest.raises(FileNotFoundError) as refused:
        check_loadable("llada-base")
    assert str(missing) in str(refused.value) and SCRATCH_VARIABLE in str(refused.value)
    locked = tmp_path / "locked"
    locked.mkdir()
    make_file = tempfile.TemporaryFile

    def refused_in_locked(*arguments, dir=None, **options):
        # no file can be made in locked, whoever runs the test (root may write anywhere)
        if dir is not None and Path(dir) == locked:
            raise PermissionError(13, "Permission denied", str(dir))
        return make_file(*arguments, dir=dir, **options)

    monkeypatch.setenv(SCRATCH_VARIABLE, str(locked))
    with monkeypatch.context() as patched:
        patched.setattr(tempfile, "TemporaryFile", refused_in_locked)
        with pytest.raises(PermissionError) as refused:
            check_loadable("llada-base")
        assert str(locked) in str(refused.value) and "cannot be written" in str(refused.value)
        # before any model is loaded, even the small one named first
        events = recording_loads(monkeypatch)
        with pytest.raises(PermissionError):
            for model in each_model(default=[], names=["small-masked", "llada-base"]):
                events.append(("read", model.name))
        assert events == []
    check_loadable("llada-base")
    assert list(locked.iterdir()) == []  # the check leaves nothing behind
    monkeypatch.delenv(SCRATCH_VARIABLE)  # the system's temporary folder
    check_loadable("llada-base")


def test_load_model():
    model = load_model("small-next-token")
    assert (model.name, model.attention, model.process.name) == (
        "small-next-token",
        "causal",
        "mess3",
    )
    assert model.layers == ("layer_0", "layer_1", "layer_2", "layer_3", "final_norm")
    assert model.revision == TABLE["small-next-token"][2]
    assert model.batch_size == 256


def test_an_unknown_name_lists_the_known_ones():
    with pytest.raises(KeyError, match="small-masked"):
        load_model("small")


def test_load_model_checks_a_pretrained_row_before_reading_anything(tmp_path, monkeypatch):
    monkeypatch.setenv(ADAPTERS_VARIABLE, str(tmp_path))
    monkeypatch.delenv(DEVICE_VARIABLE, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(
        RuntimeError, match="^qwen-base is a pretrained model and needs a GPU; torch finds none$"
    ):
        load_model("qwen-base")
    monkeypatch.setenv(DEVICE_VARIABLE, "cpu")
    with pytest.raises(FileNotFoundError, match="qwen-mess3"):
        load_model("qwen-mess3")
    # the optional packages are not there: importing the pretrained module fails
    monkeypatch.setitem(sys.modules, "belief_state_geometry.pretrained", None)
    with pytest.raises(
        ImportError,
        match=r"^qwen-base needs the optional packages: pip install -e '\.\[pretrained\]'$",
    ):
        load_model("qwen-base")


def test_load_model_calls_check_loadable_first(monkeypatch):
    asked = []

    def refuse(name):
        asked.append(name)
        raise LookupError(f"{name} refused")

    monkeypatch.setattr(models, "check_loadable", refuse)
    with pytest.raises(LookupError, match="small-masked refused"):
        load_model("small-masked")
    assert asked == ["small-masked"]


def test_a_wrong_sha256_is_refused(monkeypatch):
    wrong = dataclasses.replace(MODELS["small-masked"], revision="0" * 64)
    monkeypatch.setitem(MODELS, "small-masked", wrong)
    with pytest.raises(ValueError, match="sha256"):
        load_model("small-masked")


def test_a_changed_file_is_refused(monkeypatch, tmp_path):
    data = bytearray((CHECKPOINTS / "small-masked.safetensors").read_bytes())
    data[-1] ^= 1
    (tmp_path / "small-masked.safetensors").write_bytes(bytes(data))
    monkeypatch.setattr(models, "CHECKPOINTS", tmp_path)
    with pytest.raises(ValueError, match="sha256"):
        load_model("small-masked")


def test_each_model_releases_a_model_before_loading_the_next(monkeypatch):
    strings, hidden = one_hidden()
    loaded = []

    def load_after_checking_the_release(name):
        if loaded:
            with pytest.raises(RuntimeError, match=loaded[-1].name):
                loaded[-1].activations(strings, hidden)
        loaded.append(load_model(name))
        return loaded[-1]

    monkeypatch.setattr(models, "load_model", load_after_checking_the_release)
    names = ["small-masked", "small-next-token"]
    assert [model.name for model in each_model(default=[], names=names)] == names
    with pytest.raises(RuntimeError):
        loaded[-1].activations(strings, hidden)


def test_each_model_releases_the_model_when_the_loop_ends_early():
    strings, hidden = one_hidden()
    iterator = each_model(default=[], names=["small-masked", "small-next-token"])
    model = next(iterator)
    iterator.close()  # what a break or an exception in the caller's loop does
    with pytest.raises(RuntimeError):
        model.activations(strings, hidden)


def test_each_model_reads_the_command_line(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["script.py", "small-next-token"])
    assert [m.name for m in each_model(default=["small-masked"])] == ["small-next-token"]
    monkeypatch.setattr(sys, "argv", ["script.py"])
    assert [m.name for m in each_model(default=["small-masked"])] == ["small-masked"]


def test_each_model_checks_every_name_before_loading_any(monkeypatch):
    calls = []
    monkeypatch.setattr(models, "load_model", calls.append)
    with pytest.raises(SystemExit, match="small-maskd"):
        list(each_model(default=[], names=["small-masked", "small-maskd"]))
    assert calls == []


class StandIn:
    """A loaded model as each_model sees it: a name, and a release that is recorded."""

    def __init__(self, name, events):
        self.name, self.events = name, events

    def release(self):
        self.events.append(("release", self.name))


def recording_loads(monkeypatch):
    """Replace load_model by one that records each load and returns a stand-in."""
    events = []

    def load(name):
        events.append(("load", name))
        return StandIn(name, events)

    monkeypatch.setattr(models, "load_model", load)
    return events


def test_command_line():
    assert command_line([]) == CommandLine([], False)
    assert command_line(["--skip-saved"]) == CommandLine([], True)
    given = ["small-masked", "--skip-saved", "small-next-token"]  # the flag may stand anywhere
    assert command_line(given) == CommandLine(["small-masked", "small-next-token"], True)
    for flag in ("--skip-save", "-s", "--hel"):
        with pytest.raises(SystemExit) as stopped:
            command_line(["small-masked", flag])
        assert str(stopped.value) == f"unknown flag {flag}; the flags are --skip-saved and --help"


@pytest.mark.parametrize("flag", ["--help", "-h"])
def test_command_line_help_prints_the_docstring_and_the_flags_and_exits_0(flag, capsys):
    description = "Does it?\n\n    python experiments/x.py [--skip-saved] [model ...]\n"
    # anywhere among the names, and before an unknown flag is refused
    with pytest.raises(SystemExit) as stopped:
        command_line(["small-masked", flag, "--no-such-flag"], description)
    assert stopped.value.code == 0
    shown = capsys.readouterr().out
    assert shown.startswith(description.rstrip() + "\n\n")  # as it is written
    listed = shown.removeprefix(description.rstrip())
    assert "model ..." in listed and "--skip-saved" in listed and "-h, --help" in listed


def test_a_script_that_reads_no_model_takes_only_help(capsys):
    assert command_line([], takes_models=False) == CommandLine([], False)
    for given in (["small-masked"], ["--skip-saved"]):
        with pytest.raises(SystemExit) as stopped:
            command_line(given, takes_models=False)
        assert "takes no arguments" in str(stopped.value) and stopped.value.code != 0
    with pytest.raises(SystemExit) as stopped:
        command_line(["--help"], "Does it agree?\n", takes_models=False)
    assert stopped.value.code == 0
    shown = capsys.readouterr().out
    assert shown.startswith("Does it agree?\n\n") and "-h, --help" in shown
    assert "--skip-saved" not in shown and "model" not in shown


def test_command_line_reads_sys_argv_when_given_nothing(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["script.py", "--skip-saved", "small-masked"])
    assert command_line() == CommandLine(["small-masked"], True)


def test_model_names(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["script.py", "--skip-saved", "small-next-token"])
    assert model_names(["small-masked"]) == ["small-next-token"]
    monkeypatch.setattr(sys, "argv", ["script.py", "--skip-saved"])
    assert model_names(["small-masked"]) == ["small-masked"]  # no names: the default
    monkeypatch.setattr(sys, "argv", ["script.py", "--no-such-flag"])
    # argv unread
    assert model_names(["small-masked"], ["small-next-token"]) == ["small-next-token"]
    with pytest.raises(SystemExit) as stopped:
        model_names(["small-masked"], ["small-masked", "small-maskd"])
    message = str(stopped.value)
    assert message.startswith("unknown model names: small-maskd; the known names are ")
    assert all(name in message for name in MODELS)


def test_each_model_asks_skip_just_before_each_load(monkeypatch):
    events = recording_loads(monkeypatch)

    def skip(name):
        events.append(("skip", name))
        return name == "small-next-token"

    names = ["small-masked", "small-next-token", "small-masked-seed-1"]
    loaded = [model.name for model in each_model(default=[], names=names, skip=skip)]
    assert loaded == ["small-masked", "small-masked-seed-1"]
    assert events == [
        ("skip", "small-masked"),
        ("load", "small-masked"),
        ("release", "small-masked"),
        ("skip", "small-next-token"),
        ("skip", "small-masked-seed-1"),
        ("load", "small-masked-seed-1"),
        ("release", "small-masked-seed-1"),
    ]


def test_an_exception_in_skip_leaves_no_model_loaded(monkeypatch):
    events = recording_loads(monkeypatch)

    def skip(name):
        if name == "small-next-token":
            raise ValueError("saved with other settings")
        return False

    with pytest.raises(ValueError, match="other settings"):
        for model in each_model(default=[], names=["small-masked", "small-next-token"], skip=skip):
            events.append(("read", model.name))
    assert events == [
        ("load", "small-masked"),
        ("read", "small-masked"),
        ("release", "small-masked"),
    ]


def test_each_model_checks_every_model_before_loading_the_first(monkeypatch):
    events = recording_loads(monkeypatch)
    monkeypatch.setattr(models, "check_loadable", lambda name: events.append(("check", name)))

    def skip(name):
        events.append(("skip", name))
        return name == "small-next-token"

    names = ["small-masked", "small-next-token", "small-masked-seed-1"]
    loaded = [model.name for model in each_model(default=[], names=names, skip=skip)]
    assert loaded == ["small-masked", "small-masked-seed-1"]
    assert events[:3] == [("check", name) for name in names]  # skipped or not
    assert events[3:] == [
        ("skip", "small-masked"),
        ("load", "small-masked"),
        ("release", "small-masked"),
        ("skip", "small-next-token"),
        ("skip", "small-masked-seed-1"),
        ("load", "small-masked-seed-1"),
        ("release", "small-masked-seed-1"),
    ]


def test_a_run_stops_at_its_start_when_a_later_adapter_is_missing(tmp_path, monkeypatch):
    events = recording_loads(monkeypatch)
    monkeypatch.setenv(ADAPTERS_VARIABLE, str(tmp_path))
    monkeypatch.setenv(DEVICE_VARIABLE, "cpu")
    names = ["small-masked", "llada-base", "small-next-token", "llama-mess3", "qwen-base"]
    with pytest.raises(FileNotFoundError, match="llama-mess3"):
        for model in each_model(default=[], names=names):
            events.append(("read", model.name))
    assert events == []  # not even the models named before it were loaded
