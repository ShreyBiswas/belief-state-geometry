import contextlib
import io
import runpy
import sys

import numpy as np
import pytest

from belief_state_geometry import models, probing
from belief_state_geometry.beliefs import two_sided_beliefs
from belief_state_geometry.masking import hide_scattered
from belief_state_geometry.models import MODELS, load_model, read_plan
from belief_state_geometry.probing import apply_probe
from belief_state_geometry.processes import mess3, uniform_strings
from belief_state_geometry.results import load, save
from tests.scripts import EXPERIMENTS, load_script, recording

SCRIPT = EXPERIMENTS / "layer_fade.py"
STEPS = 5  # steps of the nonlinear fit in these tests: the recipe's 400 take seconds per layer here
SETTINGS = {
    "strings": 100,
    "hidden": 32,
    "length": 64,
    "string_seed": 0,
    "hidden_seed": 1,
    "split_seed": 2,
    "nonlinear_steps": STEPS,
}
CONDITIONS = ("process_strings", "uniform_strings")
LAYERS = ("layer_0", "layer_1", "layer_2", "layer_3", "final_norm")
KEYS = {
    "affine",
    "log_coordinate",
    "nonlinear",
    "transfer_affine",
    "transfer_log_coordinate",
    "dropped",
    "seconds",
    "settings",
    "provenance",
}


@pytest.fixture(scope="module")
def ran(tmp_path_factory):
    """small-masked, read once on 100 strings per source: its results and printed lines."""
    root = tmp_path_factory.mktemp("results")
    printed = io.StringIO()
    with pytest.MonkeyPatch.context() as patch, contextlib.redirect_stdout(printed):
        patch.setenv("BELIEF_STATE_GEOMETRY_RESULTS", str(root))
        patch.setattr(probing, "NONLINEAR_STEPS", STEPS)
        load_script("layer_fade").run(models=["small-masked"], strings=100)
    return load("layer_fade", "small-masked", root=root), printed.getvalue().splitlines()


def inputs(condition, strings=100):
    """A source's strings and hidden symbols, rebuilt from the script's rules."""
    if condition == "process_strings":
        drawn = mess3().sample(strings, 64, seed=0)
    else:
        drawn = uniform_strings(strings, 64, 3, seed=0)
    return drawn, hide_scattered(drawn, 32, seed=1)


def test_the_sizes_and_seeds_are_constants_at_the_top():
    script = load_script("layer_fade")
    assert script.DEFAULT_MODELS == ["llada-base"]
    assert (script.STRINGS, script.HIDDEN, script.LENGTH) == (1_100, 32, 64)
    assert (script.STRING_SEED, script.HIDDEN_SEED, script.SPLIT_SEED) == (0, 1, 2)
    assert script.KINDS == ("affine", "log-coordinate", "nonlinear")


def test_each_source_saves_three_kinds_and_the_transfer(ran):
    saved, _ = ran
    assert set(saved) == set(CONDITIONS)
    for result in saved.values():
        assert set(result) == KEYS
        assert result["settings"] == SETTINGS  # the steps of the nonlinear fit are a setting
        assert set(result["seconds"]) == {"forward", "probes"}
        assert result["dropped"] == 0
        for key, kind in (
            ("affine", "affine"),
            ("log_coordinate", "log-coordinate"),
            ("nonlinear", "nonlinear"),
        ):
            probe = result[key]
            assert (probe.kind, probe.layers, probe.seed) == (kind, LAYERS, 2)
            assert sum(probe.row_counts) == 3_200  # 32 hidden symbols in each of 100 strings
        assert result["nonlinear"].weights is None
        assert result["transfer_affine"].shape == result["transfer_log_coordinate"].shape == (5,)


def test_both_sources_are_read_against_mess3_beliefs_at_the_same_positions(ran):
    saved, _ = ran
    for condition, result in saved.items():
        strings, hidden = inputs(condition)
        positions = read_plan(strings, hidden, "bidirectional", MODELS["small-masked"].layout)[2]
        targets = two_sided_beliefs(mess3(), strings, hidden, at=positions)
        for key in ("affine", "log_coordinate", "nonlinear"):
            assert np.array_equal(result[key].at_test_rows(targets), result[key].test_targets)
    process, uniform = (saved[condition]["affine"] for condition in CONDITIONS)
    # one seed hides the same symbols of both sources and splits the same strings
    assert np.array_equal(process.test_strings, uniform.test_strings)
    assert np.array_equal(process.test_symbols, uniform.test_symbols)
    assert not np.array_equal(process.test_targets, uniform.test_targets)


def test_the_transfer_applies_the_probe_fitted_on_the_other_source(ran):
    saved, _ = ran
    model = load_model("small-masked")
    for condition, other in zip(CONDITIONS, reversed(CONDITIONS), strict=True):
        strings, hidden = inputs(condition)
        activations, positions = model.activations(strings, hidden)
        targets = two_sided_beliefs(mess3(), strings, hidden, at=positions)
        for key in ("affine", "log_coordinate"):
            transfer = saved[condition][f"transfer_{key}"]
            np.testing.assert_allclose(
                transfer,
                apply_probe(saved[other][key], activations, targets, positions),
                rtol=0,
                atol=1e-12,
            )
            # not the probe fitted on this source
            assert np.abs(transfer - saved[condition][key].test_r2_by_layer).max() > 1e-3
    model.release()


def test_what_the_small_model_carries(ran):
    saved, _ = ran
    for result in saved.values():
        for key in ("affine", "log_coordinate"):
            r2 = result[key].test_r2_by_layer
            # nothing before the first block; no fade after the last
            assert r2[0] < 0.1 and r2[-1] > 0.95
        log_coordinate = result["log_coordinate"].test_readouts
        assert (log_coordinate >= 0).all() and np.allclose(
            log_coordinate.sum(axis=1), 1, rtol=0, atol=1e-12
        )
        # 0.87 after five steps; an unfitted network reads nothing
        assert result["nonlinear"].test_r2 > 0.5


# test R² at every layer of the linear kinds, recorded once: a regression guard of the strings,
# the hiding, the split and the two linear recipes, which are exact
PINNED = {
    ("process_strings", "affine"): [
        -0.031242771328249486,
        -0.023346025784461766,
        0.9639670253898776,
        0.975398455204428,
        0.987611450057179,
    ],
    ("process_strings", "log_coordinate"): [
        -0.05064021375173189,
        -0.05605427436872534,
        0.9794279230285157,
        0.9885942874836103,
        0.9857520114092737,
    ],
    ("process_strings", "transfer_affine"): [
        -0.024830667596704492,
        -0.021932099571205788,
        0.9350709882782213,
        0.9653263831852521,
        0.986347072911206,
    ],
    ("process_strings", "transfer_log_coordinate"): [
        -0.041196777879306756,
        -0.041848170838190146,
        0.9781045145338403,
        0.9880178986637881,
        0.9885651041667531,
    ],
    ("uniform_strings", "affine"): [
        -0.02613034348534682,
        -0.023414271123737507,
        0.9410110615524983,
        0.958245632662845,
        0.9726958020062318,
    ],
    ("uniform_strings", "log_coordinate"): [
        -0.05381370556164655,
        -0.057277243946529,
        0.9611622248312183,
        0.9754037390676988,
        0.9757644217017593,
    ],
    ("uniform_strings", "transfer_affine"): [
        -0.043729109906740504,
        -0.05533956612708413,
        0.9243863247878776,
        0.9513439110134927,
        0.9721631643910486,
    ],
    ("uniform_strings", "transfer_log_coordinate"): [
        -0.0760245078032511,
        -0.1176097574285373,
        0.9564987684449779,
        0.973553500555535,
        0.9653340293819587,
    ],
}


def test_the_values_of_the_linear_kinds_are_unchanged(ran):
    saved, _ = ran
    for (condition, key), pinned in PINNED.items():
        found = saved[condition][key]
        found = found.test_r2_by_layer if key in ("affine", "log_coordinate") else found
        np.testing.assert_allclose(found, pinned, rtol=0, atol=1e-9)


def test_the_printed_lines(ran):
    saved, printed = ran
    assert len(printed) == 6  # one per source and kind
    for line, (condition, kind) in zip(
        printed,
        [(c, k) for c in CONDITIONS for k in ("affine", "log-coordinate", "nonlinear")],
        strict=True,
    ):
        assert line.startswith("small-masked ") and f" {condition} " in line and f" {kind} " in line
        # the last block's output and the final norm
        assert " layer_3 " in line and " final_norm " in line
        assert ("fitted on " in line) == (kind != "nonlinear")


def test_models_the_experiment_cannot_take(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BELIEF_STATE_GEOMETRY_RESULTS", str(tmp_path))
    loaded = []
    monkeypatch.setattr(models, "load_model", loaded.append)
    for name, reason in (
        ("small-next-token", "is causal"),
        ("small-masked-zero-one-random", "was trained on zero_one_random"),
    ):
        with pytest.raises(SystemExit) as refused:  # named second, after a model it takes
            load_script("layer_fade").run(models=["small-masked", name], strings=40)
        assert str(refused.value).startswith(f"{name} {reason}")
    assert loaded == [] and capsys.readouterr().out == "" and not any(tmp_path.iterdir())


def test_skip_saved_and_the_steps_of_the_nonlinear_fit(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BELIEF_STATE_GEOMETRY_RESULTS", str(tmp_path))
    monkeypatch.setattr(probing, "NONLINEAR_STEPS", 2)
    script = load_script("layer_fade")
    script.run(models=["small-masked"], strings=40)
    capsys.readouterr()
    loaded = recording(monkeypatch)
    script.run(models=["small-masked"], strings=40, skip_saved=True)
    assert (
        loaded == []
        and capsys.readouterr().out
        == "small-masked: every condition is saved with these settings; not loaded\n"
    )
    # with one condition not saved, the model is read again, and both conditions are measured
    folder = tmp_path / "layer_fade" / "small-masked"
    (folder / "uniform_strings" / "result.json").unlink()
    script.run(models=["small-masked"], strings=40, skip_saved=True)
    assert loaded == ["small-masked"] and len(capsys.readouterr().out.splitlines()) == 6
    assert all((folder / condition / "result.json").is_file() for condition in CONDITIONS)
    # more steps of the nonlinear fit make another run, which stops before any model is loaded
    monkeypatch.setattr(probing, "NONLINEAR_STEPS", 3)
    for skip_saved in (False, True):
        with pytest.raises(ValueError, match="replace=True") as refused:
            script.run(models=["small-masked"], strings=40, skip_saved=skip_saved)
        assert "'nonlinear_steps': 2" in str(refused.value) and "'nonlinear_steps': 3" in str(
            refused.value
        )
    assert loaded == ["small-masked"] and capsys.readouterr().out == ""


def test_the_command_line_flag_reaches_run(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BELIEF_STATE_GEOMETRY_RESULTS", str(tmp_path))
    script = load_script("layer_fade")
    # results saved under the full-size settings, so the full-size run has nothing left to do
    settings = {
        "strings": script.STRINGS,
        "hidden": script.HIDDEN,
        "length": script.LENGTH,
        "string_seed": script.STRING_SEED,
        "hidden_seed": script.HIDDEN_SEED,
        "split_seed": script.SPLIT_SEED,
        "nonlinear_steps": probing.NONLINEAR_STEPS,
    }
    for condition in CONDITIONS:
        save("layer_fade", "small-masked", condition, settings=settings, note="saved by the test")
    loaded = []
    monkeypatch.setattr(models, "load_model", loaded.append)
    monkeypatch.setattr(sys, "argv", ["layer_fade.py", "--skip-saved", "small-masked"])
    runpy.run_path(str(SCRIPT), run_name="__main__")
    assert (
        loaded == []
        and capsys.readouterr().out
        == "small-masked: every condition is saved with these settings; not loaded\n"
    )
