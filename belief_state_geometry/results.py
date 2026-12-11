"""Saving and loading results, one folder for each script, model and condition.

A result lives in results_root() / script / model / condition /. Its result.json says where the
result came from (the model's entry, the code version, the time, the versions of Python, numpy and
torch, those of transformers and peft when the run imported them, and the name of the GPU when
torch found one), the settings of the run (its sizes and seeds), and how each saved value is
stored. Each array is a .npy file beside result.json, each probe a folder of .npy files, and every
other value is written into result.json itself: a statistic of a class in
statistics.SAVEABLE_STATISTICS as its class name and its fields, anything else as a JSON value.
The sha256 of every .npy file is recorded and checked on loading. A result that involves no model
is saved under the model name EXACT, which no model in MODELS may have, and its model entry is
null.

A save writes into a hidden partial folder first and renames it into place at the end, so a result
folder is either complete or absent. A save over an existing result replaces the whole of it, but
refuses to replace one saved with other settings unless told to, so a quick reduced run cannot
silently replace a full one. check_save raises whatever save would raise before it writes, so a
script can call it before its work rather than after; saved says whether a result with the same
settings, measured on the model's current entry, is already there.

Loading raises FileNotFoundError for a result that is not saved, and for a condition that no model
of the script holds.

Importing this module does not import torch.
"""

import dataclasses
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from belief_state_geometry import __version__
from belief_state_geometry.models import MODELS
from belief_state_geometry.probing import Probe
from belief_state_geometry.statistics import SAVEABLE_STATISTICS

RESULTS_VARIABLE = "BELIEF_STATE_GEOMETRY_RESULTS"

# The model name of a result that involves no model, such as one computed exactly.
EXACT = "exact"
assert EXACT not in MODELS, f"the model table must not hold the reserved name {EXACT!r}"

_ROOT = Path(__file__).resolve().parents[1]
_NAME = re.compile(r"[a-z0-9][a-z0-9_.-]*")
_PROBE_SCALARS = (
    "kind",
    "seed",
    "layers",
    "layer",
    "layer_index",
    "test_r2",
    "row_counts",
    "string_counts",
)
_PROBE_ARRAYS = (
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
# Every field of Probe is saved once, in result.json or as a .npy file, so none is dropped.
_PROBE_FIELDS = tuple(field.name for field in dataclasses.fields(Probe))
assert sorted(_PROBE_SCALARS + _PROBE_ARRAYS) == sorted(_PROBE_FIELDS), (
    f"a probe has the fields {_PROBE_FIELDS}, but saves {_PROBE_SCALARS + _PROBE_ARRAYS}"
)


def _statistics_by_name(statistics: tuple[type, ...]) -> dict[str, type]:
    """{class name: class} for the statistics that can be saved, each checked to be saveable.

    result.json records a statistic as {"type": its class name, field: value, ...}, so a class
    must be a frozen dataclass with no field named "type", and its name must be its own: neither
    another kind of saved value ("array", "json", "Probe") nor another statistic's.
    """
    by_name = {}
    for statistic in statistics:
        name = statistic.__name__
        assert dataclasses.is_dataclass(statistic) and statistic.__dataclass_params__.frozen, (
            f"{name} must be a frozen dataclass to be saved"
        )
        assert "type" not in {field.name for field in dataclasses.fields(statistic)}, (
            f"{name} has a field named 'type', which result.json uses for the kind of value"
        )
        assert name not in ("array", "json", "Probe"), f"a statistic may not be named {name!r}"
        assert name not in by_name, f"two statistics are named {name!r}"
        by_name[name] = statistic
    return by_name


_STATISTICS = _statistics_by_name(SAVEABLE_STATISTICS)


def results_root(root: Path | None = None) -> Path:
    """The folder results are saved in.

    root if given; otherwise the folder named by the environment variable RESULTS_VARIABLE, if it
    is set; otherwise the results folder beside the package. The environment is read at each call.
    """
    if root is not None:
        return Path(root)
    if RESULTS_VARIABLE in os.environ:
        return Path(os.environ[RESULTS_VARIABLE])
    return _ROOT / "results"


def check_save(
    script: str,
    model: str,
    condition: str,
    *,
    root: Path | None = None,
    settings: dict | None = None,
    replace: bool = False,
) -> None:
    """Raise what save would raise for these arguments before it writes anything.

    The checks, in save's order: each name must match [a-z0-9][a-z0-9_.-]* (ValueError); the
    model must be in MODELS or be EXACT (ValueError); settings must be None or a dict of JSON
    values (TypeError); and, unless replace is True, a result already saved there must have the
    same settings (ValueError). The keys of the result are not known yet, so are not checked.
    Nothing is written and no folder is made.
    """
    for role, name in (("script", script), ("model", model), ("condition", condition)):
        if not (isinstance(name, str) and _NAME.fullmatch(name)):
            raise ValueError(
                f"the {role} name {name!r} must match {_NAME.pattern}: lowercase letters, digits,"
                " '_', '.' and '-', starting with a letter or digit"
            )
    if model != EXACT and model not in MODELS:
        raise ValueError(
            f"no model is named {model!r}; the known models are {', '.join(MODELS)}, and"
            f" {EXACT!r} for a result of no model"
        )
    settings = _settings_json(settings)
    if not replace:
        _refuse_other_settings(results_root(root) / script / model / condition, settings)


def saved(
    script: str,
    model: str,
    condition: str,
    *,
    settings: dict | None = None,
    root: Path | None = None,
) -> bool:
    """Whether a result with these settings, measured on the model's current entry, is saved.

    The names, the model and the settings are checked as check_save checks them, so a result
    saved there with other settings raises save's ValueError: a reduced run is never taken for a
    full one. True when result.json is there and the model entry it records equals the model's
    entry in MODELS now (None for EXACT). False when there is no result.json, as in a folder left
    by a save that was killed, and when the result was measured on another entry, such as weights
    whose sha256 has changed since; save replaces such a result, as its settings are the same.
    """
    check_save(script, model, condition, root=root, settings=settings)
    path = results_root(root) / script / model / condition / "result.json"
    if not path.is_file():
        return False
    record = json.loads(path.read_text())
    return "model_entry" in record and record["model_entry"] == model_entry(model)


def save(
    script: str,
    model: str,
    condition: str,
    *,
    root: Path | None = None,
    settings: dict | None = None,
    replace: bool = False,
    **results,
) -> Path:
    """Save the keyword values as the result of a script, model and condition; return its folder.

    A value may be a numpy array of any dtype but object, a Probe, a statistic whose class is in
    statistics.SAVEABLE_STATISTICS (a subclass is not), or a JSON value: None, a bool, int, float
    or str, or a list, tuple or str-keyed dict of these. A statistic's fields must be JSON values.
    A numpy scalar, nested or not, is saved as the Python scalar its .item() gives, and a tuple as
    a list. A NaN or an infinity raises ValueError. settings holds the sizes and seeds of the run,
    as JSON values; None means none.

    check_save is called first, so the names, the model, the settings and a result already saved
    with other settings are checked as it checks them. The model may be EXACT, for a result that
    involves no model; its model entry is then saved as null. A key must be an identifier that
    does not start with "_" and is not "provenance". An existing result of the same script, model
    and condition is replaced whole, but one saved with other settings only when replace is True;
    otherwise a ValueError is raised before anything is written.
    """
    check_save(script, model, condition, root=root, settings=settings, replace=replace)
    for key in results:
        if not key.isidentifier() or key.startswith("_") or key == "provenance":
            raise ValueError(
                f"the key {key!r} must be an identifier that does not start with '_' and is not"
                " 'provenance'"
            )
    settings = _settings_json(settings)

    parent = results_root(root) / script / model
    folder = parent / condition
    partial = parent / f".{condition}.partial"
    parent.mkdir(parents=True, exist_ok=True)
    if partial.exists():  # left by a save that was killed
        shutil.rmtree(partial)
    partial.mkdir()
    try:
        values = {key: _write_value(partial, key, value) for key, value in results.items()}
        record = {
            "script": script,
            "model": model,
            "condition": condition,
            "model_entry": model_entry(model),
            "settings": settings,
            "code_version": code_version(),
            "saved": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "environment": _environment(),
            "values": values,
        }
        text = json.dumps(record, indent=2, sort_keys=True, allow_nan=False)
        (partial / "result.json").write_text(text + "\n")
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    if folder.exists():
        shutil.rmtree(folder)
    partial.rename(folder)
    return folder


def load(
    script: str,
    model: str | None = None,
    condition: str | None = None,
    *,
    root: Path | None = None,
) -> dict:
    """Load saved results of a script, rebuilding each value as it was saved.

    With a model and a condition, returns {key: value, ..., "settings": the settings of the run,
    "provenance": the rest of result.json}. With only a model, returns {condition: that dict}; with
    only a condition, {model: that dict}; with neither, {model: {condition: that dict}}. Only
    folders whose names are valid names and that hold a result.json are listed, so a partial save
    is never loaded. A result saved under EXACT loads like any other, with a model entry of None.
    Arrays are read-only, and a statistic loads back as its class in
    statistics.SAVEABLE_STATISTICS, each field saved as a list rebuilt as a tuple.

    A missing folder raises FileNotFoundError, as does a condition that no model of the script
    holds, with a message that lists the conditions saved. A .npy file whose sha256 differs from
    the one recorded raises ValueError.
    """
    folder = results_root(root) / script
    if model is not None and condition is not None:
        return _load_result(folder / model / condition)
    if model is not None:
        return _results_in(folder / model)
    if condition is not None:
        by_model = {
            path.name: _load_result(path / condition)
            for path in _named_folders(folder)
            if (path / condition / "result.json").is_file()
        }
        if not by_model:
            held = {
                path.name
                for parent in _named_folders(folder)
                for path in _named_folders(parent)
                if (path / "result.json").is_file()
            }
            listed = ", ".join(sorted(held)) or "none"
            raise FileNotFoundError(
                f"no model of {script!r} holds the condition {condition!r}; the conditions saved"
                f" are {listed}"
            )
        return by_model
    by_model = {path.name: _results_in(path) for path in _named_folders(folder)}
    return {name: found for name, found in by_model.items() if found}


def code_version() -> str:
    """The version of the code in this folder, as saved with every result.

    "git:<commit>" when git knows the commit and nothing in this folder differs from it;
    "git:<commit>+dirty:<digest>" when something does, where digest is _source_digest of this
    folder; and "version:<package version>:<digest>" when git cannot be run here or fails.
    """
    try:
        commit = _git("rev-parse", "HEAD").strip()
        status = _git("status", "--porcelain", "--", ".")
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return f"version:{__version__}:{_source_digest(_ROOT)}"
    if status.strip():
        return f"git:{commit}+dirty:{_source_digest(_ROOT)}"
    return f"git:{commit}"


def _source_digest(root: Path) -> str:
    """The first 12 hex characters of the sha256 of the source files under root.

    The bytes of every .py file under root / "belief_state_geometry" and root / "experiments" are
    hashed in sorted path order. A missing folder adds nothing.
    """
    digest = hashlib.sha256()
    paths = sorted(
        path
        for folder in ("belief_state_geometry", "experiments")
        for path in (root / folder).rglob("*.py")
    )
    for path in paths:
        digest.update(path.read_bytes())
    return digest.hexdigest()[:12]


def _environment() -> dict:
    """The versions and the card a result was computed with, as result.json records them.

    Always the versions of Python, numpy and torch. The versions of transformers and peft only when
    the run has imported them, as it does to read a pretrained model; they are looked up, never
    imported. The name of the GPU only when torch has been imported and finds one. A run of a small
    model on a machine with no GPU records the first three alone.
    """
    environment = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": importlib.metadata.version("torch"),
    }
    for library in ("transformers", "peft"):
        version = getattr(sys.modules.get(library), "__version__", None)
        if version is not None:
            environment[library] = version
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        environment["gpu"] = torch.cuda.get_device_name()
    return environment


def _git(*arguments: str) -> str:
    """The standard output of a git command run in this folder."""
    finished = subprocess.run(
        ["git", *arguments], cwd=_ROOT, capture_output=True, text=True, check=True, timeout=10
    )
    return finished.stdout


def _model_entry(model: str) -> dict:
    """The model's entry in MODELS, as JSON values; "adapter" only for an entry that has one."""
    entry = MODELS[model]
    recorded = {
        "name": entry.name,
        "kind": entry.kind,
        "source": entry.source,
        "revision": entry.revision,
        "attention": entry.attention,
        "process": entry.process().name if entry.process is not None else None,
        "layout": dataclasses.asdict(entry.layout),
    }
    if entry.adapter is not None:
        recorded["adapter"] = dataclasses.asdict(entry.adapter)
    return recorded


def model_entry(model: str) -> dict | None:
    """The model's current entry as result.json records it, as JSON values: None for EXACT.

    A result counts as saved only while the entry it records equals this one. An entry with no
    adapter, such as every small model's, records no "adapter" key.
    """
    if model == EXACT:
        return None
    return _json_value(_model_entry(model), "model_entry")


def _settings_json(settings) -> dict:
    """The settings of a run as JSON values; None means none, and anything but a dict is refused."""
    if settings is None:
        return {}
    if not isinstance(settings, dict):
        raise TypeError(f"settings must be a dict, not {type(settings).__name__}")
    return _json_value(settings, "settings")


def _refuse_other_settings(folder: Path, settings: dict) -> None:
    """Refuse to replace a result in folder that was saved with other settings."""
    path = folder / "result.json"
    if not path.is_file():
        return
    recorded = json.loads(path.read_text()).get("settings")
    if recorded != settings:
        raise ValueError(
            f"{folder} holds a result saved with settings {recorded}, not {settings}; pass"
            " replace=True to replace it"
        )


def _json_value(value, key: str):
    """The value as JSON: numpy scalars as Python scalars and tuples as lists; others refused."""
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, list | tuple):
        return [_json_value(item, key) for item in value]
    if isinstance(value, dict):
        for name in value:
            if not isinstance(name, str):
                raise TypeError(f"{key}: a dict key must be a str, not {type(name).__name__}")
        return {name: _json_value(item, key) for name, item in value.items()}
    raise TypeError(f"{key}: a value of type {type(value).__name__} cannot be saved")


def _write_value(folder: Path, key: str, value) -> dict:
    """Write one value into folder; return its entry in result.json."""
    if isinstance(value, np.ndarray):
        return {"type": "array", **_write_array(folder / f"{key}.npy", value, key)}
    if isinstance(value, Probe):
        return _write_probe(folder, key, value)
    if type(value) in SAVEABLE_STATISTICS:  # exactly: loading finds the class by its name
        fields = dataclasses.fields(value)
        return {
            "type": type(value).__name__,
            **{
                field.name: _json_value(getattr(value, field.name), f"{key}.{field.name}")
                for field in fields
            },
        }
    return {"type": "json", "value": _json_value(value, key)}


def _write_array(path: Path, array, key: str) -> dict:
    """Write an array to path as .npy; return its file name, dtype, shape and sha256."""
    if not isinstance(array, np.ndarray):
        raise TypeError(f"{key}: expected a numpy array, not {type(array).__name__}")
    if array.dtype.hasobject:
        raise TypeError(f"{key}: an array of dtype {array.dtype} cannot be saved")
    np.save(path, array, allow_pickle=False)
    return {
        "file": path.name,
        "dtype": str(array.dtype),
        "shape": list(array.shape),
        "sha256": _sha256(path),
    }


def _write_probe(folder: Path, key: str, probe: Probe) -> dict:
    """Write a probe's arrays into folder / key; return its entry, which holds its other fields."""
    (folder / key).mkdir()
    arrays = {}
    for name in _PROBE_ARRAYS:
        array = getattr(probe, name)
        path = folder / key / f"{name}.npy"
        arrays[name] = None if array is None else _write_array(path, array, f"{key}.{name}")
    scalars = {name: _json_value(getattr(probe, name), f"{key}.{name}") for name in _PROBE_SCALARS}
    return {"type": "Probe", "folder": key, **scalars, "arrays": arrays}


def _named_folders(parent: Path) -> list[Path]:
    """The sub-folders of parent whose names are valid names, in order of name."""
    if not parent.is_dir():
        raise FileNotFoundError(f"no results are saved in {parent}: the folder does not exist")
    return sorted(path for path in parent.iterdir() if path.is_dir() and _NAME.fullmatch(path.name))


def _results_in(parent: Path) -> dict:
    """{name: result} for every sub-folder of parent that holds a result."""
    return {
        path.name: _load_result(path)
        for path in _named_folders(parent)
        if (path / "result.json").is_file()
    }


def _load_result(folder: Path) -> dict:
    """The values saved in folder, with "settings" and "provenance"."""
    path = folder / "result.json"
    if not path.is_file():
        raise FileNotFoundError(f"no result is saved in {folder}: {path.name} does not exist")
    record = json.loads(path.read_text())
    values = record.pop("values")
    settings = record.pop("settings")
    loaded = {key: _read_value(folder, entry) for key, entry in values.items()}
    loaded["settings"] = settings
    loaded["provenance"] = record
    return loaded


def _read_value(folder: Path, entry: dict):
    """Rebuild one value from its entry in result.json."""
    kind = entry["type"]
    if kind == "array":
        return _read_array(folder, entry)
    if kind == "Probe":
        return _read_probe(folder / entry["folder"], entry)
    if kind == "json":
        return entry["value"]
    if kind in _STATISTICS:  # a statistic holds tuples, which result.json saves as lists
        statistic = _STATISTICS[kind]
        fields = {field.name: entry[field.name] for field in dataclasses.fields(statistic)}
        return statistic(
            **{
                name: tuple(value) if isinstance(value, list) else value
                for name, value in fields.items()
            }
        )
    raise ValueError(f"{folder / 'result.json'}: unknown value type {kind!r}")


def _read_array(folder: Path, entry: dict) -> np.ndarray:
    """Load one .npy file, read-only, after checking its sha256 against the recorded one."""
    path = folder / entry["file"]
    sha256 = _sha256(path)
    if sha256 != entry["sha256"]:
        raise ValueError(
            f"{path}: the file's sha256 is {sha256}, but result.json records {entry['sha256']}"
        )
    array = np.load(path, allow_pickle=False)
    array.setflags(write=False)
    return array


def _read_probe(folder: Path, entry: dict) -> Probe:
    """Rebuild a Probe from its entry and the arrays in folder."""
    arrays = {
        name: None if entry["arrays"][name] is None else _read_array(folder, entry["arrays"][name])
        for name in _PROBE_ARRAYS
    }
    seed = entry["seed"]
    return Probe(
        kind=entry["kind"],
        seed=tuple(seed) if isinstance(seed, list) else seed,
        layers=tuple(entry["layers"]),
        layer=entry["layer"],
        layer_index=entry["layer_index"],
        test_r2=entry["test_r2"],
        row_counts=tuple(entry["row_counts"]),
        string_counts=tuple(entry["string_counts"]),
        **arrays,
    )


def _sha256(path: Path) -> str:
    """The sha256 of a file's bytes, in hex."""
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()
