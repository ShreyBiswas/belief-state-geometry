import dataclasses
import hashlib
import importlib.metadata
import importlib.util
import json
import platform
import re
import subprocess
import sys
import tomllib
import types
from pathlib import Path

import numpy as np
import pytest

from belief_state_geometry import __version__, probing, results, statistics
from belief_state_geometry.beliefs import Positions
from belief_state_geometry.models import MODELS, Activations, Adapter
from belief_state_geometry.probing import Probe, fit_probe
from belief_state_geometry.results import EXACT, check_save, code_version, load, save, saved
from belief_state_geometry.statistics import SAVEABLE_STATISTICS, Excess, excess_over_ceiling

VERSION = re.compile(r"git:[0-9a-f]{40}(\+dirty:[0-9a-f]{12})?|version:\d+\.\d+\.\d+:[0-9a-f]{12}")
ROOT = Path(results.__file__).resolve().parents[1]
COMMIT = "0123456789abcdef0123456789abcdef01234567"
NAMES = ("script", "small-masked", "c")
PROBE_ARRAYS = (
    "validation_r2",
    "test_r2_by_layer",
    "weights",
    "intercepts",
    "baseline",
    "test_rows",
    "test_strings",
    "test_symbols",
    "test_targets",
    "test_readouts",
)


@pytest.fixture(scope="module")
def fitted():
    rng = np.random.default_rng(3)
    targets = rng.dirichlet(np.ones(3), size=800)
    belief = targets @ rng.normal(size=(3, 5)) + 0.05 * rng.normal(size=(800, 5))
    noise = rng.normal(size=(800, 5))
    activations = Activations(
        ("layer_0", "layer_1"), [noise.astype(np.float32), belief.astype(np.float32)]
    )
    string, symbol = np.repeat(np.arange(200), 4), np.tile(np.arange(4) - 1, 200)
    positions = Positions(string, symbol, strings=200)
    probe = fit_probe(activations, targets, positions, seed=(2, 7))
    return probe, rng.dirichlet(np.ones(3), size=800)


def test_a_probe_loads_back_as_a_probe(tmp_path, fitted):
    probe, ceiling = fitted
    excess = excess_over_ceiling(probe, ceiling)
    nonlinear = dataclasses.replace(probe, kind="nonlinear", weights=None, intercepts=None)
    save(
        "past_only_ceiling",
        "small-masked",
        "one_hidden",
        root=tmp_path,
        probe=probe,
        other=nonlinear,
        excess=excess,
        past_only=ceiling,
    )
    loaded = load("past_only_ceiling", "small-masked", "one_hidden", root=tmp_path)
    back = loaded["probe"]
    assert isinstance(back, Probe) and back.seed == (2, 7)
    for field in dataclasses.fields(Probe):
        before, after = getattr(probe, field.name), getattr(back, field.name)
        if isinstance(before, np.ndarray):
            assert after.dtype == before.dtype and np.array_equal(after, before)
            assert not after.flags.writeable
        else:
            assert type(after) is type(before) and after == before
    assert loaded["other"].kind == "nonlinear" and loaded["other"].weights is None
    assert isinstance(loaded["excess"], Excess) and loaded["excess"] == excess
    # the excess can be recomputed from saved results alone
    assert excess_over_ceiling(back, loaded["past_only"]) == excess


def test_a_probe_field_that_would_not_be_saved_stops_the_import(monkeypatch):
    @dataclasses.dataclass(frozen=True, eq=False)
    class WiderProbe(Probe):
        extra: int = 0

    monkeypatch.setattr(probing, "Probe", WiderProbe)
    spec = importlib.util.spec_from_file_location("results_with_a_wider_probe", results.__file__)
    with pytest.raises(AssertionError, match="extra"):
        spec.loader.exec_module(importlib.util.module_from_spec(spec))


def test_arrays_load_read_only(tmp_path):
    save(
        *NAMES,
        root=tmp_path,
        values=np.arange(4.0),
        flags=np.array([True, False]),
        empty=np.zeros((0, 3)),
    )
    loaded = load(*NAMES, root=tmp_path)
    assert all(not loaded[key].flags.writeable for key in ("values", "flags", "empty"))
    with pytest.raises(ValueError):
        loaded["values"][0] = 1.0
    assert loaded["flags"].dtype == bool and loaded["empty"].shape == (0, 3)


def test_plain_values_round_trip(tmp_path):
    save(
        *NAMES,
        root=tmp_path,
        count=3,
        label="x",
        sizes=(1, 2),
        info={"a": 1.5},
        flag=True,
        nothing=None,
        half=np.float64(0.5),
        dropped=np.int64(7),
    )
    loaded = load(*NAMES, root=tmp_path)
    assert (loaded["count"], loaded["label"], loaded["sizes"]) == (3, "x", [1, 2])
    assert loaded["info"] == {"a": 1.5} and loaded["flag"] is True and loaded["nothing"] is None
    assert type(loaded["half"]) is float and loaded["half"] == 0.5
    assert type(loaded["dropped"]) is int and loaded["dropped"] == 7


def test_provenance(tmp_path):
    save("script", "small-next-token", "c", root=tmp_path, x=np.zeros(2))
    provenance = load("script", "small-next-token", "c", root=tmp_path)["provenance"]
    assert (provenance["script"], provenance["model"], provenance["condition"]) == (
        "script",
        "small-next-token",
        "c",
    )
    entry = provenance["model_entry"]
    assert entry["revision"] == MODELS["small-next-token"].revision
    assert (entry["attention"], entry["process"]) == ("causal", "mess3")
    assert entry["layout"]["symbol_tokens"] == [0, 1, 2]
    assert VERSION.fullmatch(provenance["code_version"])
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", provenance["saved"])
    assert provenance["environment"]["numpy"] == np.__version__
    assert "values" not in provenance


def test_a_small_model_records_the_environment_it_always_did(tmp_path, monkeypatch):
    import torch

    # a run of a small model: neither library imported, and no GPU in sight
    for library in ("transformers", "peft"):
        monkeypatch.delitem(sys.modules, library, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    save("script", "small-masked", "c", root=tmp_path, x=np.zeros(2))
    environment = load("script", "small-masked", "c", root=tmp_path)["provenance"]["environment"]
    assert environment == {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": importlib.metadata.version("torch"),
    }
    assert "transformers" not in sys.modules and "peft" not in sys.modules  # nothing imported


def test_a_run_that_imported_the_pretrained_libraries_records_them_and_the_card(
    tmp_path, monkeypatch
):
    import torch

    for library, version in (("transformers", "9.1.0"), ("peft", "9.2.0")):
        stand_in = types.ModuleType(library)
        stand_in.__version__ = version  # what the module loaded says, whatever is installed
        monkeypatch.setitem(sys.modules, library, stand_in)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *device: "a test card")
    save("script", "llama-base", "c", root=tmp_path, x=np.zeros(2))
    environment = load("script", "llama-base", "c", root=tmp_path)["provenance"]["environment"]
    assert environment == {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": importlib.metadata.version("torch"),
        "transformers": "9.1.0",
        "peft": "9.2.0",
        "gpu": "a test card",
    }
    assert saved("script", "llama-base", "c", root=tmp_path)  # the environment is not compared


def test_layout_on_disk(tmp_path, fitted):
    probe, _ = fitted
    folder = save(*NAMES, root=tmp_path, probe=probe, x=np.zeros(2))
    assert folder == tmp_path / "script" / "small-masked" / "c"
    assert sorted(path.name for path in folder.iterdir()) == ["probe", "result.json", "x.npy"]
    expected = sorted(f"{name}.npy" for name in PROBE_ARRAYS)
    assert sorted(path.name for path in (folder / "probe").iterdir()) == expected


def test_saving_again_replaces_the_whole_result(tmp_path):
    save(*NAMES, root=tmp_path, a=np.zeros(2))
    save(*NAMES, root=tmp_path, b=np.ones(2))
    assert set(load(*NAMES, root=tmp_path)) == {"b", "settings", "provenance"}
    assert [path.name for path in (tmp_path / "script" / "small-masked").iterdir()] == ["c"]


def test_settings_are_saved_and_load_back(tmp_path):
    settings = {"strings": 2_000, "seeds": [0, 1, 2], "process": "mess3"}
    save(*NAMES, root=tmp_path, settings=settings, x=np.zeros(2))
    loaded = load(*NAMES, root=tmp_path)
    assert loaded["settings"] == settings and "settings" not in loaded["provenance"]
    save("script", "small-masked", "d", root=tmp_path, x=np.zeros(2))
    assert load("script", "small-masked", "d", root=tmp_path)["settings"] == {}


def test_a_result_with_other_settings_is_replaced_only_when_asked(tmp_path):
    save(*NAMES, root=tmp_path, settings={"strings": 35_000}, x=np.zeros(2))
    with pytest.raises(ValueError, match="replace=True"):  # a reduced run over a full one
        save(*NAMES, root=tmp_path, settings={"strings": 2_000}, x=np.ones(2))
    loaded = load(*NAMES, root=tmp_path)
    assert loaded["settings"] == {"strings": 35_000} and loaded["x"].tolist() == [0.0, 0.0]
    save(*NAMES, root=tmp_path, settings={"strings": 35_000}, x=np.ones(2))  # same settings
    assert load(*NAMES, root=tmp_path)["x"].tolist() == [1.0, 1.0]
    save(*NAMES, root=tmp_path, settings={"strings": 2_000}, replace=True, x=np.full(2, 2.0))
    loaded = load(*NAMES, root=tmp_path)
    assert loaded["settings"] == {"strings": 2_000} and loaded["x"].tolist() == [2.0, 2.0]


def test_a_failed_save_keeps_the_earlier_result(tmp_path):
    save(*NAMES, root=tmp_path, a=np.arange(3))
    with pytest.raises(TypeError, match="object"):
        save(*NAMES, root=tmp_path, a=np.arange(4), b=object())
    assert load(*NAMES, root=tmp_path)["a"].tolist() == [0, 1, 2]
    assert [path.name for path in (tmp_path / "script" / "small-masked").iterdir()] == ["c"]


def test_an_interrupted_save_is_never_loaded(tmp_path):
    save(*NAMES, root=tmp_path, a=np.arange(3))
    stale = tmp_path / "script" / "small-masked" / ".d.partial"
    stale.mkdir()
    (stale / "result.json").write_text("{}")
    assert set(load("script", "small-masked", root=tmp_path)) == {"c"}
    save("script", "small-masked", "d", root=tmp_path, a=np.arange(2))
    assert not stale.exists()
    assert set(load("script", "small-masked", root=tmp_path)) == {"c", "d"}


def test_a_changed_array_file_is_refused(tmp_path):
    folder = save(*NAMES, root=tmp_path, a=np.arange(3.0))
    np.save(folder / "a.npy", np.arange(1.0, 4.0))
    with pytest.raises(ValueError, match="sha256"):
        load(*NAMES, root=tmp_path)


def test_load_by_script_model_and_condition(tmp_path):
    for model in ("small-masked", "small-next-token"):
        for condition in ("one_hidden", "nothing_hidden"):
            save("script", model, condition, root=tmp_path, n=len(model + condition))
    everything = load("script", root=tmp_path)
    assert set(everything) == {"small-masked", "small-next-token"}
    assert set(everything["small-masked"]) == {"one_hidden", "nothing_hidden"}
    assert set(load("script", "small-masked", root=tmp_path)) == {"one_hidden", "nothing_hidden"}
    by_model = load("script", condition="one_hidden", root=tmp_path)
    assert set(by_model) == {"small-masked", "small-next-token"}
    assert by_model["small-masked"]["n"] == len("small-maskedone_hidden")
    with pytest.raises(FileNotFoundError, match="nothing_here"):
        load("script", "small-masked", "nothing_here", root=tmp_path)


def test_the_results_folder(tmp_path, monkeypatch):
    monkeypatch.delenv("BELIEF_STATE_GEOMETRY_RESULTS", raising=False)
    assert results.results_root() == Path(results.__file__).resolve().parents[1] / "results"
    assert results.results_root(tmp_path) == tmp_path
    monkeypatch.setenv("BELIEF_STATE_GEOMETRY_RESULTS", str(tmp_path))
    assert save(*NAMES, x=np.zeros(1)) == tmp_path / "script" / "small-masked" / "c"
    assert "x" in load(*NAMES)


@pytest.mark.parametrize(
    ("names", "values", "error"),
    [
        pytest.param(("Past only", "small-masked", "c"), {"x": 1}, ValueError, id="script-name"),
        pytest.param(("script", "small-masked", "c/d"), {"x": 1}, ValueError, id="condition"),
        pytest.param(NAMES, {"_x": 1}, ValueError, id="private-key"),
        pytest.param(NAMES, {"provenance": 1}, ValueError, id="reserved-key"),
        pytest.param(NAMES, {"x": object()}, TypeError, id="object"),
        pytest.param(NAMES, {"x": np.array([object()])}, TypeError, id="object-array"),
        pytest.param(NAMES, {"x": float("nan")}, ValueError, id="not-a-number"),
    ],
)
def test_save_refusals(tmp_path, names, values, error):
    with pytest.raises(error):
        save(*names, root=tmp_path, **values)
    assert not list(tmp_path.rglob("result.json")) and not list(tmp_path.rglob("*.partial"))


def test_an_unknown_model_lists_the_known_ones(tmp_path):
    with pytest.raises(ValueError, match="small-masked"):
        save("script", "no-such-model", "c", root=tmp_path, x=1)


def test_code_version():
    assert VERSION.fullmatch(code_version())
    pyproject = Path(results.__file__).resolve().parents[1] / "pyproject.toml"
    assert __version__ == tomllib.loads(pyproject.read_text())["project"]["version"]


def test_code_version_without_git(monkeypatch):
    def no_git(*args, **kwargs):
        raise OSError("git is not installed")

    monkeypatch.setattr(results.subprocess, "run", no_git)
    assert code_version() == f"version:{__version__}:{results._source_digest(ROOT)}"


def git_reporting(status):
    """A stand-in for subprocess.run that answers as git would, with this working-tree status."""

    def run(command, **kwargs):
        output = COMMIT + "\n" if "rev-parse" in command else status
        return subprocess.CompletedProcess(command, 0, stdout=output, stderr="")

    return run


def test_code_version_marks_uncommitted_code_with_a_digest_of_the_source(monkeypatch):
    monkeypatch.setattr(results.subprocess, "run", git_reporting(""))
    assert code_version() == f"git:{COMMIT}"
    monkeypatch.setattr(results.subprocess, "run", git_reporting(" M experiments/x.py\n"))
    assert code_version() == f"git:{COMMIT}+dirty:{results._source_digest(ROOT)}"


def test_the_source_digest_follows_the_bytes_of_the_source(tmp_path):
    (tmp_path / "belief_state_geometry").mkdir()
    (tmp_path / "experiments").mkdir()
    module = tmp_path / "belief_state_geometry" / "a.py"
    module.write_bytes(b"x = 1\n")
    (tmp_path / "experiments" / "b.py").write_bytes(b"y = 2\n")
    first = results._source_digest(tmp_path)
    assert first == hashlib.sha256(b"x = 1\ny = 2\n").hexdigest()[:12]
    module.write_bytes(b"x = 2\n")
    second = results._source_digest(tmp_path)
    assert second != first
    (tmp_path / "notes.md").write_text("not source")  # only .py files in the two folders count
    assert results._source_digest(tmp_path) == second


def test_the_library_imports_without_torch():
    modules = "processes, masking, beliefs, theory, models, probing, statistics, results"
    code = "\n".join(
        [
            "import sys",
            "import belief_state_geometry",
            f"from belief_state_geometry import {modules}",
            "print('torch' in sys.modules)",
        ]
    )
    finished = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    assert finished.stdout.strip() == "False"


@dataclasses.dataclass(frozen=True)
class Interval:
    """A statistic of the tests' own, with a tuple, a str and an int field."""

    bounds: tuple[float, ...]
    label: str
    count: int


@dataclasses.dataclass
class Unfrozen:
    mean: float


@dataclasses.dataclass(frozen=True)
class Typed:
    type: str


def results_again():
    """results.py executed afresh, so its checks at import see whatever a test has patched."""
    spec = importlib.util.spec_from_file_location("results_again", results.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_result_of_no_model_is_saved_under_exact(tmp_path):
    assert EXACT == "exact" and EXACT not in MODELS
    folder = save(
        "law_checks", EXACT, "spectrum", root=tmp_path, settings={"strings": 400}, x=np.zeros(2)
    )
    assert folder == tmp_path / "law_checks" / "exact" / "spectrum"
    record = json.loads((folder / "result.json").read_text())
    assert record["model"] == "exact" and record["model_entry"] is None
    loaded = load("law_checks", EXACT, "spectrum", root=tmp_path)
    assert loaded["provenance"]["model_entry"] is None and loaded["x"].tolist() == [0.0, 0.0]


def test_a_model_table_that_holds_the_reserved_name_stops_the_import(monkeypatch):
    monkeypatch.setitem(MODELS, "exact", MODELS["small-masked"])
    with pytest.raises(AssertionError, match="exact"):
        results_again()


def test_check_save_refuses_what_save_refuses_and_writes_nothing(tmp_path):
    with pytest.raises(ValueError, match="script name"):  # the names are checked first
        check_save("Past only", "no-such-model", "c", root=tmp_path, settings=[1])
    with pytest.raises(ValueError, match="condition name"):
        check_save("script", "small-masked", "c/d", root=tmp_path)
    with pytest.raises(ValueError, match="small-masked") as refused:
        check_save("script", "no-such-model", "c", root=tmp_path)
    assert "'exact'" in str(refused.value)  # the message names the reserved name too
    with pytest.raises(TypeError):
        check_save(*NAMES, root=tmp_path, settings=[("strings", 400)])
    with pytest.raises(TypeError):
        check_save(*NAMES, root=tmp_path, settings={"x": object()})
    with pytest.raises(TypeError):
        check_save(*NAMES, root=tmp_path, settings={1: 400})
    check_save(*NAMES, root=tmp_path, settings={"strings": 400})  # nothing saved there yet
    check_save("law_checks", EXACT, "spectrum", root=tmp_path)
    assert list(tmp_path.iterdir()) == []  # no folder was made


def test_check_save_refuses_other_settings_and_changes_nothing(tmp_path):
    folder = save(*NAMES, root=tmp_path, settings={"strings": 35_000}, x=np.zeros(2))
    before = {path.name: path.read_bytes() for path in folder.iterdir()}
    with pytest.raises(ValueError, match="replace=True") as refused:
        check_save(*NAMES, root=tmp_path, settings={"strings": 2_000})
    assert "35000" in str(refused.value) and "2000" in str(refused.value)  # both settings shown
    check_save(*NAMES, root=tmp_path, settings={"strings": 2_000}, replace=True)
    check_save(*NAMES, root=tmp_path, settings={"strings": 35_000})
    assert {path.name: path.read_bytes() for path in folder.iterdir()} == before
    assert [path.name for path in (tmp_path / "script" / "small-masked").iterdir()] == ["c"]


def test_save_calls_check_save_first(tmp_path, monkeypatch):
    calls = []

    def refuse(*args, **kwargs):
        calls.append((args, kwargs))
        raise RuntimeError("refused by check_save")

    monkeypatch.setattr(results, "check_save", refuse)
    with pytest.raises(RuntimeError, match="refused by check_save"):
        save(*NAMES, root=tmp_path, settings={"strings": 400}, replace=True, x=np.zeros(2))
    assert calls == [(NAMES, {"root": tmp_path, "settings": {"strings": 400}, "replace": True})]
    assert list(tmp_path.iterdir()) == []


def test_saved_says_whether_a_result_with_the_same_settings_is_there(tmp_path):
    settings = {"strings": 400, "counts": (1, 2, 4)}  # a tuple is saved as a list
    assert saved(*NAMES, settings=settings, root=tmp_path) is False
    save(*NAMES, root=tmp_path, settings=settings, x=np.zeros(2))
    assert saved(*NAMES, settings=settings, root=tmp_path) is True
    assert saved(*NAMES, settings={"strings": 400, "counts": [1, 2, 4]}, root=tmp_path) is True
    assert saved("script", "small-masked", "d", settings=settings, root=tmp_path) is False
    # a reduced run is never taken for the full one
    with pytest.raises(ValueError, match="replace=True"):
        saved(*NAMES, settings={"strings": 40, "counts": (1, 2, 4)}, root=tmp_path)
    save("law_checks", EXACT, "spectrum", root=tmp_path, x=np.zeros(1))
    assert saved("law_checks", EXACT, "spectrum", root=tmp_path) is True  # None means {}


def test_a_folder_without_result_json_is_not_saved(tmp_path):
    parent = tmp_path / "script" / "small-masked"
    (parent / "c").mkdir(parents=True)
    (parent / ".d.partial").mkdir()  # left by a save that was killed
    (parent / ".d.partial" / "result.json").write_text("{}")
    assert saved(*NAMES, root=tmp_path) is False
    assert saved("script", "small-masked", "d", root=tmp_path) is False


def test_a_result_measured_on_other_weights_is_not_saved(tmp_path, monkeypatch):
    settings = {"strings": 400}
    save(*NAMES, root=tmp_path, settings=settings, x=np.zeros(2))
    assert saved(*NAMES, settings=settings, root=tmp_path) is True
    # the table's sha256 of the model changes, as when its weights are replaced
    monkeypatch.setitem(
        MODELS, "small-masked", dataclasses.replace(MODELS["small-masked"], revision="0" * 64)
    )
    assert saved(*NAMES, settings=settings, root=tmp_path) is False  # measured again, not skipped
    check_save(*NAMES, root=tmp_path, settings=settings)  # and save may replace it: same settings
    save(*NAMES, root=tmp_path, settings=settings, x=np.ones(2))
    assert saved(*NAMES, settings=settings, root=tmp_path) is True


def test_saved_checks_the_names_and_the_model(tmp_path):
    with pytest.raises(ValueError, match="no-such-model"):
        saved("script", "no-such-model", "c", root=tmp_path)
    with pytest.raises(ValueError, match="condition name"):
        saved("script", "small-masked", "C", root=tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_load_refuses_a_condition_that_no_model_holds(tmp_path):
    for model in ("small-masked", "small-next-token"):
        save("demo", model, "one_hidden", root=tmp_path, x=np.zeros(1))
    save("demo", "small-masked", "nothing_hidden", root=tmp_path, x=np.zeros(1))
    with pytest.raises(FileNotFoundError, match="two_hidden") as refused:
        load("demo", condition="two_hidden", root=tmp_path)
    assert "nothing_hidden, one_hidden" in str(refused.value)  # each condition saved, once
    assert set(load("demo", condition="nothing_hidden", root=tmp_path)) == {"small-masked"}


def test_a_statistic_in_the_table_round_trips_with_tuples(tmp_path, monkeypatch):
    monkeypatch.setattr(statistics, "SAVEABLE_STATISTICS", (*SAVEABLE_STATISTICS, Interval))
    again = results_again()
    interval = Interval(bounds=(0.25, 0.75), label="middle", count=np.int64(3))
    folder = again.save(*NAMES, root=tmp_path, interval=interval)
    entry = json.loads((folder / "result.json").read_text())["values"]["interval"]
    assert entry == {"type": "Interval", "bounds": [0.25, 0.75], "label": "middle", "count": 3}
    back = again.load(*NAMES, root=tmp_path)["interval"]
    assert back == interval and type(back.bounds) is tuple and type(back.count) is int


def test_a_statistic_outside_the_table_is_refused(tmp_path):
    with pytest.raises(TypeError, match="Interval"):
        save(*NAMES, root=tmp_path, interval=Interval((0.25, 0.75), "middle", 3))
    assert not list(tmp_path.rglob("result.json"))


def test_an_excess_entry_in_result_json_loads_as_an_excess(tmp_path):
    assert Excess in SAVEABLE_STATISTICS
    folder = tmp_path / "past_only_ceiling" / "small-masked" / "one_hidden"
    folder.mkdir(parents=True)
    entry = {
        "type": "Excess",
        "mean": -0.128,
        "standard_error": 0.002,
        "strings": 6967,
        "ceiling_r2": 0.73,
    }
    record = {"script": "past_only_ceiling", "settings": {}, "values": {"excess": entry}}
    (folder / "result.json").write_text(json.dumps(record))
    loaded = load("past_only_ceiling", "small-masked", "one_hidden", root=tmp_path)
    assert loaded["excess"] == Excess(
        mean=-0.128, standard_error=0.002, strings=6967, ceiling_r2=0.73
    )
    record["values"]["excess"] = {"type": "Mystery"}
    (folder / "result.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="Mystery"):
        load("past_only_ceiling", "small-masked", "one_hidden", root=tmp_path)


@pytest.mark.parametrize(
    ("statistic", "word"),
    [
        pytest.param(Unfrozen, "frozen", id="not-frozen"),
        pytest.param(Typed, "'type'", id="a-field-named-type"),
        pytest.param(
            dataclasses.make_dataclass("json", [("value", float)], frozen=True),
            "'json'",
            id="a-reserved-name",
        ),
    ],
)
def test_a_statistic_that_cannot_be_saved_stops_the_import(monkeypatch, statistic, word):
    monkeypatch.setattr(statistics, "SAVEABLE_STATISTICS", (*SAVEABLE_STATISTICS, statistic))
    with pytest.raises(AssertionError, match=word):
        results_again()


def test_model_entry_records_an_adapter_for_a_fine_tuned_model_only():
    assert results.model_entry(EXACT) is None
    # a small model's entry has no adapter key, so a result recorded from it still counts as saved
    assert results.model_entry("small-masked") == {
        "name": "small-masked",
        "kind": "small",
        "source": "small-masked.safetensors",
        "revision": "2784d4b1c7d9f3bdc8dfb8ea5ca45ff3071bdb81507c71e6e37118573410dd6d",
        "attention": "bidirectional",
        "process": "mess3",
        "layout": {
            "symbol_tokens": [0, 1, 2],
            "start_token": 3,
            "mask_token": 4,
            "trained_columns": None,
        },
    }
    base = results.model_entry("llama-base")
    assert "adapter" not in base and base["process"] is None
    assert (base["kind"], base["source"], base["revision"]) == (
        "pretrained",
        "meta-llama/Meta-Llama-3-8B",
        "8cde5ca8380496c9a6cc7ef3a8b46a0372a1d920",
    )
    assert base["layout"] == {
        "symbol_tokens": [9998, 15140, 9624],
        "start_token": 128000,
        "mask_token": None,
        "trained_columns": None,
    }
    adapter = {
        "folder": "llama-mess3",
        "sha256": "6157365cf09793b12c393763ccd674fbf1d57be21145f1ab0e9534ef67986417",
    }
    assert results.model_entry("llama-mess3") == {
        **base,
        "name": "llama-mess3",
        "process": "mess3",
        "adapter": adapter,
    }


def test_a_fine_tuned_result_counts_as_saved_only_for_the_same_adapter(tmp_path, monkeypatch):
    settings = {"strings": 400}
    save("script", "llama-mess3", "c", root=tmp_path, settings=settings, x=np.zeros(2))
    provenance = load("script", "llama-mess3", "c", root=tmp_path)["provenance"]
    assert provenance["model_entry"] == results.model_entry("llama-mess3")
    assert saved("script", "llama-mess3", "c", settings=settings, root=tmp_path) is True
    # the adapter's weights file is replaced, and the table gets its sha256
    changed = dataclasses.replace(MODELS["llama-mess3"], adapter=Adapter("llama-mess3", "1" * 64))
    monkeypatch.setitem(MODELS, "llama-mess3", changed)
    assert saved("script", "llama-mess3", "c", settings=settings, root=tmp_path) is False
