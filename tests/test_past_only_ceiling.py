import dataclasses
import runpy
import sys

import numpy as np
import pytest

from belief_state_geometry import models
from belief_state_geometry.models import MODELS
from belief_state_geometry.results import load, save
from belief_state_geometry.statistics import excess_over_ceiling
from tests.scripts import EXPERIMENTS, load_script, recording

SCRIPT = EXPERIMENTS / "past_only_ceiling.py"
LAYERS = ("layer_0", "layer_1", "layer_2", "layer_3", "final_norm")
SETTINGS = {"strings": 2_000, "whole_strings": 100, "length": 64}
SETTINGS |= {"string_seed": 0, "hidden_seed": 1, "split_seed": 2}


def test_both_conditions_are_sized_for_a_probe_and_the_defaults_read_mess3():
    script = load_script("past_only_ceiling")
    # at least about 35,000 read positions: one hidden symbol a string, or 64 with nothing hidden
    assert script.STRINGS >= 34_000 and script.WHOLE_STRINGS * script.LENGTH >= 34_000
    assert script.WHOLE_STRINGS <= script.STRINGS
    for name in script.DEFAULT_MODELS:
        process = MODELS[name].process
        assert process is None or process().name == "mess3"


def test_past_only_ceiling_end_to_end(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BELIEF_STATE_GEOMETRY_RESULTS", str(tmp_path))
    load_script("past_only_ceiling").run(
        models=["small-masked", "small-next-token"], strings_drawn=2_000, whole_strings=100
    )
    printed = capsys.readouterr().out.splitlines()
    assert len(printed) == 4
    assert all("read-out R²" in line and "ceiling R²" in line for line in printed)

    saved = load("past_only_ceiling")
    masked, next_token = saved["small-masked"], saved["small-next-token"]
    rows = {
        (name, condition): (sum(result["probe"].row_counts), result["dropped"])
        for name, by_condition in saved.items()
        for condition, result in by_condition.items()
    }
    assert rows == {
        ("small-masked", "one_hidden"): (2_000, 0),
        ("small-masked", "nothing_hidden"): (6_500, 0),
        ("small-next-token", "one_hidden"): (2_000, 0),
        ("small-next-token", "nothing_hidden"): (6_400, 100),  # its untrained last input
    }

    # the masked model's excess lies well below zero; the next-token model's does not
    assert masked["one_hidden"]["excess"].mean < -0.05
    assert masked["nothing_hidden"]["excess"].mean < -0.03
    for result in next_token.values():
        assert result["excess"].mean > -3 * result["excess"].standard_error
        assert result["excess"].mean < 0.03

    # both models are scored on the same test strings, against the same ceiling
    one_masked, one_next = masked["one_hidden"], next_token["one_hidden"]
    assert np.array_equal(one_masked["probe"].test_strings, one_next["probe"].test_strings)
    assert one_masked["excess"].ceiling_r2 == one_next["excess"].ceiling_r2

    for name, by_condition in saved.items():
        for result in by_condition.values():
            assert result["probe"].layer in LAYERS
            assert result["provenance"]["model_entry"]["revision"] == MODELS[name].revision
            assert excess_over_ceiling(result["probe"], result["past_only"]) == result["excess"]
            assert result["settings"] == SETTINGS  # the string counts and seeds of this run


def test_the_command_line_chooses_the_models(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BELIEF_STATE_GEOMETRY_RESULTS", str(tmp_path))
    script = load_script("past_only_ceiling")
    monkeypatch.setattr(sys, "argv", ["past_only_ceiling.py", "small-next-token"])
    script.run(models=None, strings_drawn=200, whole_strings=60)
    printed = capsys.readouterr().out.splitlines()
    assert len(printed) == 2 and all(line.startswith("small-next-token ") for line in printed)
    assert set(load("past_only_ceiling")) == {"small-next-token"}

    loaded = []
    monkeypatch.setattr(models, "load_model", loaded.append)
    monkeypatch.setattr(sys, "argv", ["past_only_ceiling.py", "small-maskd"])
    with pytest.raises(SystemExit) as exit_info:
        script.run(models=None, strings_drawn=200, whole_strings=60)
    message = str(exit_info.value)
    assert "small-maskd" in message and all(name in message for name in MODELS)
    assert loaded == [] and capsys.readouterr().out == ""  # no model loaded, nothing run


def test_more_whole_strings_than_strings_drawn_is_refused(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BELIEF_STATE_GEOMETRY_RESULTS", str(tmp_path))
    loaded = []
    monkeypatch.setattr(models, "load_model", loaded.append)
    with pytest.raises(ValueError, match="whole_strings"):
        load_script("past_only_ceiling").run(
            models=["small-masked"], strings_drawn=100, whole_strings=101
        )
    assert loaded == [] and capsys.readouterr().out == "" and not any(tmp_path.iterdir())


def test_sizes_are_integers_of_at_least_1(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BELIEF_STATE_GEOMETRY_RESULTS", str(tmp_path))
    script = load_script("past_only_ceiling")
    # a numpy integer counts as an int, and is saved as one
    script.run(models=["small-next-token"], strings_drawn=np.int64(200), whole_strings=np.int8(60))
    settings = load("past_only_ceiling", "small-next-token", "one_hidden")["settings"]
    assert (settings["strings"], settings["whole_strings"]) == (200, 60)
    capsys.readouterr()
    loaded = []
    monkeypatch.setattr(models, "load_model", loaded.append)
    with pytest.raises(TypeError):  # 200.0 would be saved as another setting than 200
        script.run(models=["small-masked"], strings_drawn=200.0, whole_strings=60)
    for strings_drawn, whole_strings in ((200, 0), (0, 0), (-1, -5)):
        with pytest.raises(ValueError, match="at least 1"):
            script.run(
                models=["small-masked"], strings_drawn=strings_drawn, whole_strings=whole_strings
            )
    assert loaded == [] and capsys.readouterr().out == ""
    assert not (tmp_path / "past_only_ceiling" / "small-masked").exists()


def test_the_printed_line_calls_the_excess_an_error(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BELIEF_STATE_GEOMETRY_RESULTS", str(tmp_path))
    load_script("past_only_ceiling").run(
        models=["small-next-token"], strings_drawn=200, whole_strings=60
    )
    printed = capsys.readouterr().out.splitlines()
    assert len(printed) == 2 and all("  excess error " in line for line in printed)


def test_a_model_of_another_process_stops_the_run_before_any_model_is_loaded(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("BELIEF_STATE_GEOMETRY_RESULTS", str(tmp_path))
    loaded = []
    monkeypatch.setattr(models, "load_model", loaded.append)
    with pytest.raises(SystemExit) as stopped:  # named second, after a model of mess3
        load_script("past_only_ceiling").run(
            models=["small-masked", "small-masked-zero-one-random"],
            strings_drawn=200,
            whole_strings=60,
        )
    message = str(stopped.value)
    assert "small-masked-zero-one-random" in message and "zero_one_random" in message
    assert loaded == [] and capsys.readouterr().out == "" and not any(tmp_path.iterdir())


def test_a_model_of_no_process_is_read_on_mess3_strings(tmp_path, monkeypatch):
    monkeypatch.setenv("BELIEF_STATE_GEOMETRY_RESULTS", str(tmp_path))
    # the weights of small-next-token, entered as a model trained on no process
    monkeypatch.setitem(
        MODELS,
        "stand-in",
        dataclasses.replace(MODELS["small-next-token"], name="stand-in", process=None),
    )
    load_script("past_only_ceiling").run(
        models=["stand-in", "small-next-token"], strings_drawn=200, whole_strings=60
    )
    for condition in ("one_hidden", "nothing_hidden"):
        stand_in = load("past_only_ceiling", "stand-in", condition)
        assert (
            stand_in["excess"] == load("past_only_ceiling", "small-next-token", condition)["excess"]
        )


def test_seconds_and_skip_saved(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BELIEF_STATE_GEOMETRY_RESULTS", str(tmp_path))
    script = load_script("past_only_ceiling")
    script.run(models=["small-next-token"], strings_drawn=200, whole_strings=60)
    for result in load("past_only_ceiling", "small-next-token").values():
        assert set(result["seconds"]) == {"forward", "probes"}
        assert all(seconds >= 0 for seconds in result["seconds"].values())
    folder = tmp_path / "past_only_ceiling" / "small-next-token"
    kept = (folder / "one_hidden" / "result.json").read_bytes()
    (folder / "nothing_hidden" / "result.json").unlink()  # as a killed save leaves it: not saved
    capsys.readouterr()
    loaded = recording(monkeypatch)
    script.run(models=["small-next-token"], strings_drawn=200, whole_strings=60, skip_saved=True)
    printed = capsys.readouterr().out.splitlines()
    assert loaded == ["small-next-token"] and len(printed) == 1 and " nothing_hidden " in printed[0]
    assert (folder / "one_hidden" / "result.json").read_bytes() == kept
    script.run(models=["small-next-token"], strings_drawn=200, whole_strings=60, skip_saved=True)
    assert loaded == ["small-next-token"]  # nothing is loaded a second time
    assert (
        capsys.readouterr().out
        == "small-next-token: every condition is saved with these settings; not loaded\n"
    )


def test_a_second_run_without_skip_saved_computes_again(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BELIEF_STATE_GEOMETRY_RESULTS", str(tmp_path))
    script, conditions = load_script("past_only_ceiling"), ("one_hidden", "nothing_hidden")
    script.run(models=["small-next-token"], strings_drawn=200, whole_strings=60)
    capsys.readouterr()
    folder = tmp_path / "past_only_ceiling" / "small-next-token"
    for condition in conditions:
        (folder / condition / "left_by_the_test").write_text("")
    loaded = recording(monkeypatch)
    script.run(models=["small-next-token"], strings_drawn=200, whole_strings=60)
    printed = capsys.readouterr().out.splitlines()
    assert loaded == ["small-next-token"] and len(printed) == 2
    for condition, line in zip(conditions, printed, strict=True):
        # each result was measured again and its folder replaced whole
        assert f" {condition} " in line and (folder / condition / "result.json").is_file()
        assert not (folder / condition / "left_by_the_test").exists()
        # the line shows the seconds of the forward pass and of the fits, as saved
        seconds = load("past_only_ceiling", "small-next-token", condition)["seconds"]
        shown = f"forward {seconds['forward']:.1f} s, probes {seconds['probes']:.1f} s)"
        assert line.endswith(shown)


def test_a_run_with_other_sizes_stops_before_any_model_is_loaded(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BELIEF_STATE_GEOMETRY_RESULTS", str(tmp_path))
    script = load_script("past_only_ceiling")
    script.run(models=["small-next-token"], strings_drawn=200, whole_strings=60)
    capsys.readouterr()
    loaded = []
    monkeypatch.setattr(models, "load_model", loaded.append)
    for skip_saved in (False, True):
        # the saved model is named second
        with pytest.raises(ValueError, match="replace=True") as refused:
            script.run(
                models=["small-masked", "small-next-token"],
                strings_drawn=300,
                whole_strings=60,
                skip_saved=skip_saved,
            )
        assert "'strings': 200" in str(refused.value) and "'strings': 300" in str(refused.value)
    assert loaded == [] and capsys.readouterr().out == ""


def test_the_untrained_model_does_not_beat_the_ceiling(tmp_path, monkeypatch):
    monkeypatch.setenv("BELIEF_STATE_GEOMETRY_RESULTS", str(tmp_path))
    load_script("past_only_ceiling").run(
        models=["small-masked-untrained"], strings_drawn=1_000, whole_strings=60
    )
    result = load("past_only_ceiling", "small-masked-untrained", "one_hidden")
    assert (
        result["provenance"]["model_entry"]["revision"] == MODELS["small-masked-untrained"].revision
    )
    # at 1,000 strings: read-out R² 0.13 against 0.99 for the trained model, excess +0.29 ± 0.03
    assert result["probe"].test_r2 < 0.5
    assert result["excess"].mean > 3 * result["excess"].standard_error


def test_the_command_line_flag_reaches_run(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BELIEF_STATE_GEOMETRY_RESULTS", str(tmp_path))
    script = load_script("past_only_ceiling")
    # results saved under the full-size settings, so the full-size run has nothing left to do
    settings = {
        "strings": script.STRINGS,
        "whole_strings": script.WHOLE_STRINGS,
        "length": script.LENGTH,
        "string_seed": script.STRING_SEED,
        "hidden_seed": script.HIDDEN_SEED,
        "split_seed": script.SPLIT_SEED,
    }
    for condition in ("one_hidden", "nothing_hidden"):
        save(
            "past_only_ceiling",
            "small-masked",
            condition,
            settings=settings,
            note="saved by the test",
        )
    loaded = []
    monkeypatch.setattr(models, "load_model", loaded.append)
    monkeypatch.setattr(sys, "argv", ["past_only_ceiling.py", "--skip-saved", "small-masked"])
    runpy.run_path(str(SCRIPT), run_name="__main__")
    assert (
        loaded == []
        and capsys.readouterr().out
        == "small-masked: every condition is saved with these settings; not loaded\n"
    )
