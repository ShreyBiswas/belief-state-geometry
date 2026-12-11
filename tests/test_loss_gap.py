import dataclasses
import math
import runpy
import sys

import numpy as np
import pytest

from belief_state_geometry import models
from belief_state_geometry.beliefs import symbol_posteriors
from belief_state_geometry.masking import hide_each_count
from belief_state_geometry.models import MODELS, load_model
from belief_state_geometry.processes import mess3
from belief_state_geometry.results import load, save
from belief_state_geometry.statistics import masked_loss_gap
from tests.scripts import EXPERIMENTS, load_script

SCRIPT = EXPERIMENTS / "loss_gap.py"
TESTED = [
    "small-next-token",
    "small-masked",
    "small-next-token-zero-one-random",
    "small-masked-random-random-xor",
]


def test_each_hidden_count_has_a_standard_error_and_the_defaults_have_an_optimum():
    script = load_script("loss_gap")
    assert script.STRINGS_PER_COUNT >= 2  # a standard error within each hidden count
    for name in script.DEFAULT_MODELS:
        assert MODELS[name].process is not None  # trained on a process, so there is an optimum


def test_loss_gap_end_to_end(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BELIEF_STATE_GEOMETRY_RESULTS", str(tmp_path))
    load_script("loss_gap").run(models=TESTED, strings_per_count=4)
    printed = capsys.readouterr().out.splitlines()
    assert [line.split()[:2] for line in printed] == [
        [name, "next_token" if MODELS[name].attention == "causal" else "masked"] for name in TESTED
    ]
    saved = {name: load("loss_gap", name) for name in TESTED}
    gaps = {}
    for name, by_condition in saved.items():
        ((condition, result),) = by_condition.items()
        gap = gaps[name] = result["gap"]
        assert result["settings"] == {
            "strings_per_count": 4,
            "length": 64,
            "string_seed": 0,
            "hidden_seed": 1,
        }
        assert result["dropped"] == 0 and set(result["seconds"]) == {"forward"}
        assert gap.strings == 256
        if condition == "next_token":
            assert gap.stratum_sizes == (64,)
        else:  # four strings for each hidden count 1 .. 64
            assert (condition, gap.stratum_sizes) == ("masked", tuple(range(1, 65)))
    for name in ("small-next-token", "small-masked"):
        # each model is near the optimum
        assert -3 * gaps[name].standard_error < gaps[name].gap < 0.01
    assert abs(gaps["small-next-token"].optimal_loss - gaps["small-masked"].optimal_loss) < 0.01
    assert abs(gaps["small-next-token-zero-one-random"].gap) < 0.001
    # this model predicts an approximately uniform distribution: about ln 2 nats per symbol, far
    # above the optimum
    failed = gaps["small-masked-random-random-xor"]
    assert failed.gap > 0.15 and failed.model_loss == pytest.approx(math.log(2), abs=1e-3)


def test_the_masked_gap_is_measured_on_the_stratified_design(tmp_path, monkeypatch):
    monkeypatch.setenv("BELIEF_STATE_GEOMETRY_RESULTS", str(tmp_path))
    load_script("loss_gap").run(models=["small-masked"], strings_per_count=2)
    strings = mess3().sample(128, 64, seed=0)
    hidden = hide_each_count(strings, seed=1)
    model = load_model("small-masked")
    log_probabilities, positions = model.log_probabilities(strings, hidden)
    expected = masked_loss_gap(
        log_probabilities,
        symbol_posteriors(mess3(), strings, hidden, at=positions),
        strings,
        positions,
    )
    assert load("loss_gap", "small-masked", "masked")["gap"] == expected


def test_refusals_before_any_model_is_loaded(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BELIEF_STATE_GEOMETRY_RESULTS", str(tmp_path))
    loaded = []
    monkeypatch.setattr(models, "load_model", loaded.append)
    for count in (1, np.int64(1)):  # one string per hidden count has no standard error
        with pytest.raises(ValueError, match="strings_per_count"):
            load_script("loss_gap").run(models=["small-masked"], strings_per_count=count)
    monkeypatch.setitem(
        MODELS,
        "stand-in",
        dataclasses.replace(MODELS["small-masked"], name="stand-in", process=None),
    )
    with pytest.raises(SystemExit) as stopped:  # named second, after a model with an optimum
        load_script("loss_gap").run(models=["small-masked", "stand-in"], strings_per_count=2)
    assert "stand-in" in str(stopped.value) and "no process" in str(stopped.value)
    assert loaded == [] and capsys.readouterr().out == "" and not any(tmp_path.iterdir())


def test_skip_saved_and_other_sizes(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BELIEF_STATE_GEOMETRY_RESULTS", str(tmp_path))
    script = load_script("loss_gap")
    script.run(models=["small-next-token"], strings_per_count=2)
    capsys.readouterr()
    loaded = []
    monkeypatch.setattr(models, "load_model", loaded.append)
    script.run(models=["small-next-token"], strings_per_count=2, skip_saved=True)
    assert (
        capsys.readouterr().out
        == "small-next-token: next_token is saved with these settings; not loaded\n"
    )
    for skip_saved in (False, True):
        with pytest.raises(ValueError, match="replace=True") as refused:
            script.run(models=["small-next-token"], strings_per_count=3, skip_saved=skip_saved)
        assert "'strings_per_count': 2" in str(refused.value) and "'strings_per_count': 3" in str(
            refused.value
        )
    assert loaded == []


def test_the_command_line_flag_reaches_run(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BELIEF_STATE_GEOMETRY_RESULTS", str(tmp_path))
    script = load_script("loss_gap")
    # a result saved under the full-size settings, so the full-size run has nothing left to do
    settings = {
        "strings_per_count": script.STRINGS_PER_COUNT,
        "length": script.LENGTH,
        "string_seed": script.STRING_SEED,
        "hidden_seed": script.HIDDEN_SEED,
    }
    save("loss_gap", "small-masked", "masked", settings=settings, note="saved by the test")
    loaded = []
    monkeypatch.setattr(models, "load_model", loaded.append)
    monkeypatch.setattr(sys, "argv", ["loss_gap.py", "--skip-saved", "small-masked"])
    runpy.run_path(str(SCRIPT), run_name="__main__")
    assert (
        loaded == []
        and capsys.readouterr().out
        == "small-masked: masked is saved with these settings; not loaded\n"
    )
