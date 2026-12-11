import contextlib
import dataclasses
import io
import math
import runpy
import sys

import numpy as np
import pytest

from belief_state_geometry import models
from belief_state_geometry.beliefs import (
    RunDepths,
    past_only_beliefs,
    run_depths,
    two_sided_beliefs,
)
from belief_state_geometry.masking import hide_nothing, hide_scattered, hide_suffix
from belief_state_geometry.models import MODELS, read_plan
from belief_state_geometry.processes import mess3
from belief_state_geometry.results import load, save
from belief_state_geometry.statistics import (
    concentration,
    contraction_rate,
    r_squared_by_depth,
)
from belief_state_geometry.theory import contraction
from tests.scripts import EXPERIMENTS, load_script, recording

SCRIPT = EXPERIMENTS / "readouts.py"
SIZES = {"whole_strings": 100, "hidden_strings": {6: 400, 32: 100}}
SETTINGS = {
    "whole_strings": 100,
    "hidden_strings": {"6": 400, "32": 100},
    "length": 64,
    "string_seed": 0,
    "hidden_seed": 1,
    "split_seed": 2,
}
# both kinds of model on mess3 and on random_random_xor, and the masked model on zero_one_random
TESTED = [
    "small-masked",
    "small-next-token",
    "small-masked-zero-one-random",
    "small-masked-random-random-xor",
    "small-next-token-random-random-xor",
]
HIDDEN = ("scattered_6", "suffix_6", "scattered_32", "suffix_32")


@pytest.fixture(scope="module")
def ran(tmp_path_factory):
    """The tested models, read once at small sizes: their saved results and the lines printed."""
    root = tmp_path_factory.mktemp("results")
    printed = io.StringIO()
    with pytest.MonkeyPatch.context() as patch, contextlib.redirect_stdout(printed):
        patch.setenv("BELIEF_STATE_GEOMETRY_RESULTS", str(root))
        load_script("readouts").run(models=TESTED, **SIZES)
    return load("readouts", root=root), printed.getvalue().splitlines()


def inputs(name, condition):
    """The strings, hidden symbols and positions of a condition, rebuilt from the script's rules."""
    entry = MODELS[name]
    process = entry.process()
    if condition == "nothing_hidden":
        strings = process.sample(100, 64, seed=0)
        hidden = hide_nothing(strings)
    else:
        kind, count = condition.split("_")
        count = int(count)
        strings = process.sample(SIZES["hidden_strings"][count], 64, seed=0)
        hidden = (
            hide_scattered(strings, count, seed=(1, count))
            if kind == "scattered"
            else hide_suffix(strings, count)
        )
    positions = read_plan(strings, hidden, entry.attention, entry.layout)[2]
    return process, strings, hidden, positions


def test_every_condition_is_sized_for_a_probe_and_the_defaults_are_in_the_table():
    script = load_script("readouts")
    # at least about 35,000 read positions: 64 a string with nothing hidden, one per hidden symbol
    assert script.WHOLE_STRINGS * script.LENGTH >= 34_000
    assert all(count * n >= 34_000 for count, n in script.HIDDEN_STRINGS.items())
    assert all(1 <= count <= script.LENGTH for count in script.HIDDEN_STRINGS)
    assert set(script.DEFAULT_MODELS) <= set(MODELS)


def test_each_model_takes_the_conditions_of_its_attention(ran):
    saved, _ = ran
    assert set(saved) == set(TESTED)
    for name in TESTED:
        causal = MODELS[name].attention == "causal"
        assert set(saved[name]) == ({"nothing_hidden"} if causal else set(HIDDEN))
        for condition, result in saved[name].items():
            keys = {
                "probe",
                "concentration",
                "process",
                "dropped",
                "seconds",
                "settings",
                "provenance",
            }
            keys |= {"count", "pattern"}
            hidden = condition != "nothing_hidden"
            keys |= {"by_depth", "depth", "terminal"} if hidden else set()
            keys |= {"contraction"} if condition.startswith("suffix_") else set()
            assert set(result) == keys
            # the hidden count and the pattern are saved, so no reader parses the name
            pattern, count = condition.rsplit("_", 1) if hidden else ("none", "0")
            assert (result["pattern"], result["count"]) == (pattern, int(count))
            assert result["settings"] == SETTINGS
            assert set(result["seconds"]) == {"forward", "probes"}
            assert result["process"] == MODELS[name].process().name
            rows = sum(result["probe"].row_counts)
            if causal:  # symbol 63 sits in the input column 64, which was never trained
                assert (rows, result["dropped"]) == (6_400, 100)
            else:
                count = int(condition.split("_")[1])
                assert (rows, result["dropped"]) == (count * SIZES["hidden_strings"][count], 0)


def test_the_targets_and_statistics_come_from_the_strings_of_each_condition(ran):
    saved, _ = ran
    for name in TESTED:
        exact = past_only_beliefs if MODELS[name].attention == "causal" else two_sided_beliefs
        for condition, result in saved[name].items():
            process, strings, hidden, positions = inputs(name, condition)
            probe = result["probe"]
            targets = exact(process, strings, hidden, at=positions)
            assert np.array_equal(probe.at_test_rows(targets), probe.test_targets)
            assert result["concentration"] == concentration(probe)
            if condition != "nothing_hidden":
                runs = run_depths(strings, hidden, positions)
                # one entry per position, so the statistics can be computed from what is saved
                assert np.array_equal(result["depth"], runs.depth)
                assert np.array_equal(result["terminal"], runs.terminal)
                saved_runs = RunDepths(result["depth"], result["terminal"])
                assert result["by_depth"] == r_squared_by_depth(probe, saved_runs)
                if "contraction" in result:
                    rate = contraction_rate(probe, saved_runs, process.start)
                    assert result["contraction"] == rate
    # the scattered and suffix conditions of a count hide symbols of the same strings
    masked = saved["small-masked"]
    assert np.array_equal(
        masked["scattered_6"]["probe"].test_strings, masked["suffix_6"]["probe"].test_strings
    )


def test_what_the_models_carry(ran):
    saved, _ = ran
    for condition in HIDDEN:
        probe = saved["small-masked"][condition]["probe"]
        assert probe.test_r2 > 0.95  # 0.966 to 0.994 at these sizes
        # before the first block, a hidden symbol's stream holds the mask token and its column only
        assert probe.test_r2_by_layer[0] < 0.1
        assert saved["small-masked-zero-one-random"][condition]["probe"].test_r2 > 0.99
        # this model predicts an approximately uniform distribution and carries no belief
        assert saved["small-masked-random-random-xor"][condition]["probe"].test_r2 < 0.05
    assert saved["small-next-token"]["nothing_hidden"]["probe"].test_r2 > 0.99  # 0.998
    # 0.84 at these sizes
    assert saved["small-next-token-random-random-xor"]["nothing_hidden"]["probe"].test_r2 > 0.7


def test_the_contraction_rate_stands_beside_the_exact_rate_of_the_same_rows(ran):
    saved, _ = ran
    for condition in ("suffix_6", "suffix_32"):
        rate = saved["small-masked"][condition]["contraction"]
        assert rate.target == pytest.approx(math.log(contraction(mess3())), abs=1e-12)
        assert -0.25 < rate.readout < -0.1  # -0.164 and -0.183 at these sizes
        # a hidden step moves zero_one_random's belief to the next phase, at the same distance
        assert saved["small-masked-zero-one-random"][condition]["contraction"].target == 0.0
        assert math.isfinite(
            saved["small-masked-random-random-xor"][condition]["contraction"].readout
        )


def test_the_printed_lines(ran):
    saved, printed = ran
    for name in TESTED:
        lines = [line for line in printed if line.startswith(f"{name} ")]
        assert len(lines) == len(saved[name])
        assert all("by layer" in line and "concentration" in line for line in lines)
    masked = [name for name in TESTED if MODELS[name].attention == "bidirectional"]
    depth_lines = [line for line in printed if line.startswith(" ")]
    assert len(depth_lines) == len(masked) * len(HIDDEN)  # one under each hidden condition
    assert all("R² at depth 1 " in line for line in depth_lines)
    # a slope, named apart from the contraction factor that law_checks.py prints
    assert (
        sum("slope of the log distance" in line and "exact" in line for line in depth_lines)
        == len(masked) * 2
    )
    assert not any("contraction" in line for line in printed)


def test_a_model_trained_on_no_process_is_read_on_mess3_strings(tmp_path, monkeypatch):
    monkeypatch.setenv("BELIEF_STATE_GEOMETRY_RESULTS", str(tmp_path))
    # the weights of small-masked, entered as a model trained on no process
    monkeypatch.setitem(
        MODELS,
        "stand-in",
        dataclasses.replace(MODELS["small-masked"], name="stand-in", process=None),
    )
    load_script("readouts").run(models=["stand-in"], whole_strings=60, hidden_strings={6: 100})
    for condition, result in load("readouts", "stand-in").items():
        assert result["process"] == "mess3"
        strings = mess3().sample(100, 64, seed=0)
        hidden = (
            hide_scattered(strings, 6, seed=(1, 6))
            if condition == "scattered_6"
            else hide_suffix(strings, 6)
        )
        positions = read_plan(strings, hidden, "bidirectional", MODELS["small-masked"].layout)[2]
        targets = two_sided_beliefs(mess3(), strings, hidden, at=positions)
        assert np.array_equal(result["probe"].at_test_rows(targets), result["probe"].test_targets)


def test_skip_saved_reads_only_what_is_not_saved(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BELIEF_STATE_GEOMETRY_RESULTS", str(tmp_path))
    script, sizes = load_script("readouts"), {"whole_strings": 60, "hidden_strings": {6: 100}}
    script.run(models=["small-masked", "small-next-token"], **sizes)
    folder = tmp_path / "readouts" / "small-masked"
    kept = (folder / "scattered_6" / "result.json").read_bytes()
    (folder / "suffix_6" / "result.json").unlink()  # as a killed save leaves it: not saved
    capsys.readouterr()
    loaded = recording(monkeypatch)
    script.run(models=["small-masked", "small-next-token"], **sizes, skip_saved=True)
    printed = capsys.readouterr().out.splitlines()
    assert loaded == ["small-masked"]
    assert [line.split()[:2] for line in printed if not line.startswith(" ")] == [
        ["small-masked", "suffix_6"],
        ["small-next-token:", "every"],
    ]
    assert (
        printed[-1] == "small-next-token: every condition is saved with these settings; not loaded"
    )
    assert (folder / "scattered_6" / "result.json").read_bytes() == kept
    assert (folder / "suffix_6" / "result.json").is_file()
    script.run(models=["small-masked", "small-next-token"], **sizes, skip_saved=True)
    assert loaded == ["small-masked"]  # nothing is loaded a second time


def test_a_run_with_other_sizes_stops_before_any_model_is_loaded(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BELIEF_STATE_GEOMETRY_RESULTS", str(tmp_path))
    script = load_script("readouts")
    script.run(models=["small-next-token"], whole_strings=60, hidden_strings={6: 100})
    capsys.readouterr()
    loaded = []
    monkeypatch.setattr(models, "load_model", loaded.append)
    for skip_saved in (False, True):
        # the saved model is named second
        with pytest.raises(ValueError, match="replace=True") as refused:
            script.run(
                models=["small-masked", "small-next-token"],
                whole_strings=80,
                hidden_strings={6: 100},
                skip_saved=skip_saved,
            )
        assert "'whole_strings': 60" in str(refused.value) and "'whole_strings': 80" in str(
            refused.value
        )
    assert loaded == [] and capsys.readouterr().out == ""
    assert not (tmp_path / "readouts" / "small-masked").exists()


def test_the_command_line_flag_reaches_run(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BELIEF_STATE_GEOMETRY_RESULTS", str(tmp_path))
    script = load_script("readouts")
    # a result saved under the full-size settings, so the full-size run has nothing left to do
    settings = {
        "whole_strings": script.WHOLE_STRINGS,
        "hidden_strings": {str(count): n for count, n in script.HIDDEN_STRINGS.items()},
        "length": script.LENGTH,
        "string_seed": script.STRING_SEED,
        "hidden_seed": script.HIDDEN_SEED,
        "split_seed": script.SPLIT_SEED,
    }
    save(
        "readouts",
        "small-next-token",
        "nothing_hidden",
        settings=settings,
        note="saved by the test",
    )
    loaded = []
    monkeypatch.setattr(models, "load_model", loaded.append)
    monkeypatch.setattr(sys, "argv", ["readouts.py", "small-next-token", "--skip-saved"])
    runpy.run_path(str(SCRIPT), run_name="__main__")
    assert (
        capsys.readouterr().out
        == "small-next-token: every condition is saved with these settings; not loaded\n"
    )
    monkeypatch.setattr(sys, "argv", ["readouts.py", "small-next-token", "--skip-save"])
    with pytest.raises(SystemExit, match="unknown flag --skip-save;"):
        runpy.run_path(str(SCRIPT), run_name="__main__")
    assert loaded == []


def test_the_contraction_rate_follows_the_pattern_not_the_name(tmp_path, monkeypatch):
    monkeypatch.setenv("BELIEF_STATE_GEOMETRY_RESULTS", str(tmp_path))
    script = load_script("readouts")
    named = script.conditions

    def renamed(*arguments):
        return {f"end_{name}": condition for name, condition in named(*arguments).items()}

    monkeypatch.setattr(script, "conditions", renamed)
    script.run(models=["small-masked"], whole_strings=60, hidden_strings={6: 100})
    saved = load("readouts", "small-masked")
    assert "contraction" in saved["end_suffix_6"] and "contraction" not in saved["end_scattered_6"]


def test_sizes_below_1_stop_the_run_before_any_model_is_loaded(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BELIEF_STATE_GEOMETRY_RESULTS", str(tmp_path))
    script, loaded = load_script("readouts"), recording(monkeypatch)
    for sizes in (
        {"whole_strings": 0, "hidden_strings": {6: 100}},
        {"whole_strings": 60, "hidden_strings": {6: -5}},
        {"whole_strings": 60, "hidden_strings": {0: 100}},
    ):
        with pytest.raises(ValueError, match="at least 1"):
            script.run(models=["small-masked", "small-next-token"], **sizes)
    assert loaded == [] and capsys.readouterr().out == "" and not any(tmp_path.iterdir())


def test_sizes_the_script_cannot_take(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BELIEF_STATE_GEOMETRY_RESULTS", str(tmp_path))
    script, loaded = load_script("readouts"), recording(monkeypatch)
    # 65 hidden symbols in strings of 64, asked of the model named second
    with pytest.raises(ValueError, match="not 65"):
        script.run(
            models=["small-next-token", "small-masked"],
            whole_strings=60,
            hidden_strings={6: 100, 65: 100},
        )
    assert loaded == [] and capsys.readouterr().out == "" and not any(tmp_path.iterdir())
    # one hidden symbol runs to the end; a slope against depth needs two depths, so no rate is saved
    script.run(models=["small-masked"], whole_strings=60, hidden_strings={1: 400})
    suffix = load("readouts", "small-masked", "suffix_1")
    assert "contraction" not in suffix and suffix["by_depth"].depths == (1,)
