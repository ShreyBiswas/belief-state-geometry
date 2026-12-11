import contextlib
import dataclasses
import io
import runpy
import sys

import numpy as np
import pytest

from belief_state_geometry import models
from belief_state_geometry.beliefs import two_sided_beliefs
from belief_state_geometry.masking import hide_scattered
from belief_state_geometry.models import MODELS, load_model
from belief_state_geometry.probing import smallest_edit
from belief_state_geometry.processes import generator, mess3
from belief_state_geometry.results import load, save
from belief_state_geometry.statistics import ShareMoved, share_moved
from tests.scripts import EXPERIMENTS, load_script, recording

SIZES = {"strings": 512, "steered": 128, "controls": 2}
SETTINGS = SIZES | {"length": 64, "string_seed": 10, "hidden_seed": 11, "control_seed": 12}
CEILING = {"strings_drawn": 2_000, "whole_strings": 100}  # a reduced past_only_ceiling.py run
LAYERS = ("layer_0", "layer_1", "layer_2", "layer_3", "final_norm")


@pytest.fixture(scope="module")
def ran(tmp_path_factory):
    """A reduced ceiling run and the steering run on small-masked and on small-next-token, which
    is causal: the results folder, small-masked's saved ceiling and steering results, and the
    lines steering printed, small-masked's first."""
    root = tmp_path_factory.mktemp("results")
    printed = io.StringIO()
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("BELIEF_STATE_GEOMETRY_RESULTS", str(root))
        load_script("past_only_ceiling").run(models=["small-masked", "small-next-token"], **CEILING)
        with contextlib.redirect_stdout(printed):
            load_script("steering").run(models=["small-masked", "small-next-token"], **SIZES)
    ceiling = load("past_only_ceiling", "small-masked", "one_hidden", root=root)
    steered = load("steering", "small-masked", "one_hidden", root=root)
    return root, ceiling, steered, printed.getvalue().splitlines()


def inputs():
    """The strings and hidden symbols of the run, and the positions small-masked reads."""
    strings = mess3().sample(512, 64, seed=10)
    hidden = hide_scattered(strings, 1, seed=11)
    return strings, hidden


def distribution(log_probabilities):
    probabilities = np.exp(log_probabilities)
    return probabilities / probabilities.sum(axis=1, keepdims=True)


def test_the_sizes_and_seeds_are_constants_at_the_top():
    script = load_script("steering")
    assert script.DEFAULT_MODELS == ["llada-mess3", "llama-mess3", "qwen-mess3"]
    assert (script.STRINGS, script.STEERED, script.CONTROLS, script.LENGTH) == (4_096, 128, 2, 64)
    # not past_only_ceiling.py's string seed 0, on whose strings its probe was fitted
    assert (script.STRING_SEED, script.HIDDEN_SEED, script.CONTROL_SEED) == (10, 11, 12)


def test_what_is_saved(ran):
    _, ceiling, steered, printed = ran
    probe = ceiling["probe"]
    keys = {
        "share",
        "standard_error",
        "control_share",
        "size",
        "length",
        "before",
        "after",
        "leaked",
        "target",
        "donor",
        "at_chosen_layer",
        "probe_layer",
        "probe_settings",
        "dropped",
        "seconds",
    }
    assert set(steered) == keys | {"settings", "provenance"}
    assert steered["settings"] == SETTINGS
    assert steered["probe_settings"] == ceiling["settings"]  # the reduced run is named as such
    assert steered["probe_layer"] == probe.layer == "final_norm"
    assert steered["provenance"]["model_entry"] == ceiling["provenance"]["model_entry"]
    shapes = {
        "share": (5,),
        "standard_error": (5,),
        "control_share": (5, 2),
        "size": (5, 128),
        "length": (5, 128),
        "before": (5, 128, 3),
        "after": (5, 128, 3),
        "leaked": (5, 128),
        "target": (128, 3),
        "donor": (128, 3),
    }
    assert {key: steered[key].shape for key in shapes} == shapes
    index = LAYERS.index(probe.layer)
    chosen = steered["at_chosen_layer"]
    assert chosen == ShareMoved(steered["share"][index], steered["standard_error"][index], 128)
    assert steered["dropped"] == 0 and set(steered["seconds"]) == {"forward", "steering"}
    # six lines per model
    assert len(printed) == 12 and [line.split()[1] for line in printed[:5]] == list(LAYERS)
    assert printed[5].startswith(printed[index]) and "the probe's layer" in printed[5]
    assert all(line.startswith("small-next-token ") for line in printed[6:])


def test_the_targets_are_the_exact_beliefs_of_the_next_strings(ran):
    _, _, steered, _ = ran
    strings, hidden = inputs()
    positions = models.read_plan(strings, hidden, "bidirectional", MODELS["small-masked"].layout)[2]
    beliefs = two_sided_beliefs(mess3(), strings, hidden, at=positions)
    assert np.array_equal(steered["donor"], beliefs[1:129])
    assert np.array_equal(steered["target"], steered["donor"] @ mess3().symbol_given_state_entered)
    model = load_model("small-masked")
    unedited, _ = model.log_probabilities(strings[:128], hidden[:128])
    # a zero vector added to a float32 network changes no bit, at any layer
    for before in steered["before"]:
        assert np.array_equal(before, distribution(unedited))
    np.testing.assert_allclose(
        steered["leaked"],
        np.broadcast_to(1 - np.exp(unedited).sum(axis=1), (5, 128)),
        rtol=0,
        atol=1e-15,
    )
    assert np.all(steered["leaked"] > 0)  # the start and mask tokens keep a share


def test_the_edits_and_the_controls_at_the_probes_layer(ran):
    _, ceiling, steered, _ = ran
    probe = ceiling["probe"]
    index = probe.layer_index
    strings, hidden = inputs()
    model = load_model("small-masked")
    activations, _ = model.activations(strings, hidden)
    stream = np.asarray(activations[index], dtype=np.float64)
    change = steered["donor"] - probe.predict(stream[:128], probe.layer)
    edits, size = smallest_edit(probe, probe.layer, stream, change)
    np.testing.assert_allclose(steered["size"][index], size, rtol=1e-12, atol=0)
    np.testing.assert_allclose(
        steered["length"][index], np.linalg.norm(edits, axis=1), rtol=1e-12, atol=0
    )
    moved, _ = model.log_probabilities(
        strings[:128], hidden[:128], add=(probe.layer, edits.astype(np.float32))
    )
    np.testing.assert_allclose(steered["after"][index], distribution(moved), rtol=0, atol=1e-12)
    rng = generator((12, index), "control directions")
    for draw in range(2):
        direction = rng.normal(size=edits.shape)
        direction *= (np.linalg.norm(edits, axis=1) / np.linalg.norm(direction, axis=1))[:, None]
        shifted, _ = model.log_probabilities(
            strings[:128], hidden[:128], add=(probe.layer, direction.astype(np.float32))
        )
        found = share_moved(steered["before"][index], distribution(shifted), steered["target"])
        assert steered["control_share"][index, draw] == pytest.approx(found.share, abs=1e-12)


def test_the_edit_moves_the_output_and_random_directions_do_not(ran):
    _, _, steered, _ = ran
    share, control = steered["share"], steered["control_share"].mean(axis=1)
    # final_norm, the probe's layer: +1.0077 ± 0.0040 against +0.0134 for the controls
    assert share[4] > 0.9 and control[4] < 0.1
    assert share[4] - 5 * steered["standard_error"][4] > 0.95
    # before the first block (layer_0) and after it (layer_1) the probe reads almost nothing
    assert np.all(share[2:] - control[2:] > 0.8)
    # the edit is about 1.7 standard deviations of the stream's spread wherever the probe reads
    assert np.all(
        (np.median(steered["size"][2:], axis=1) > 1) & (np.median(steered["size"][2:], axis=1) < 3)
    )
    # regression guards: the values recorded when this test was written
    np.testing.assert_allclose(
        share,
        [
            0.12047392159604088,
            0.0015697257832228322,
            0.9240597098726174,
            1.0160575941676033,
            1.007719880132696,
        ],
        rtol=0,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        steered["control_share"][4], [0.015548932664234018, 0.011296905617568348], rtol=0, atol=1e-6
    )


def test_a_causal_model_is_moved_too(ran):
    root = ran[0]
    # small-next-token is read at the token before its hidden symbol, as Llama and Qwen are
    ceiling = load("past_only_ceiling", "small-next-token", "one_hidden", root=root)
    steered = load("steering", "small-next-token", "one_hidden", root=root)
    index = ceiling["probe"].layer_index
    assert steered["probe_layer"] == ceiling["probe"].layer and steered["dropped"] == 0
    chosen = steered["at_chosen_layer"]
    assert chosen == ShareMoved(steered["share"][index], steered["standard_error"][index], 128)
    # measured when this test was written: +0.9544 ± 0.0053 at the probe's layer, controls +0.0066
    assert 0.9 < chosen.share < 1.1 and chosen.share - 5 * chosen.standard_error > 0.9
    assert abs(steered["control_share"][index].mean()) < 0.1


def test_skip_saved_loads_nothing(ran, monkeypatch, capsys):
    root = ran[0]
    monkeypatch.setenv("BELIEF_STATE_GEOMETRY_RESULTS", str(root))
    loaded = recording(monkeypatch)
    load_script("steering").run(models=["small-masked"], **SIZES, skip_saved=True)
    assert loaded == []
    assert (
        capsys.readouterr().out
        == "small-masked: every condition is saved with these settings; not loaded\n"
    )


def test_the_command_line_flag_reaches_run(ran, tmp_path, monkeypatch, capsys):
    _, ceiling, _, _ = ran
    monkeypatch.setenv("BELIEF_STATE_GEOMETRY_RESULTS", str(tmp_path))
    save(
        "past_only_ceiling",
        "small-masked",
        "one_hidden",
        settings=ceiling["settings"],
        probe=ceiling["probe"],
    )
    script = load_script("steering")
    full = {
        "strings": script.STRINGS,
        "steered": script.STEERED,
        "controls": script.CONTROLS,
        "length": script.LENGTH,
        "string_seed": script.STRING_SEED,
        "hidden_seed": script.HIDDEN_SEED,
        "control_seed": script.CONTROL_SEED,
    }
    save("steering", "small-masked", "one_hidden", settings=full, note="saved by the test")
    loaded = recording(monkeypatch)
    monkeypatch.setattr(sys, "argv", ["steering.py", "small-masked", "--skip-saved"])
    runpy.run_path(str(EXPERIMENTS / "steering.py"), run_name="__main__")
    assert (
        capsys.readouterr().out
        == "small-masked: every condition is saved with these settings; not loaded\n"
    )
    assert loaded == []


def saved_ceiling(ran, model="small-masked", **changes):
    """The ceiling result of the run, saved again under model, its probe changed as asked."""
    _, ceiling, _, _ = ran
    probe = dataclasses.replace(ceiling["probe"], **changes)
    save("past_only_ceiling", model, "one_hidden", settings=ceiling["settings"], probe=probe)


def test_what_is_refused_before_any_model_is_loaded(ran, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BELIEF_STATE_GEOMETRY_RESULTS", str(tmp_path))
    script, loaded = load_script("steering"), recording(monkeypatch)
    with pytest.raises(SystemExit, match="run past_only_ceiling.py on small-masked first"):
        script.run(models=["small-masked"], **SIZES)
    saved_ceiling(ran)
    # another process than mess3: no past_only_ceiling.py result can exist, so none is looked for
    for name, process in (
        ("small-masked-zero-one-random", "zero_one_random"),
        ("small-masked-random-random-xor", "random_random_xor"),
    ):
        # named after a model it takes
        with pytest.raises(SystemExit, match=f"^{name} was trained on {process}, but the probe"):
            script.run(models=["small-masked", name], **SIZES)
    with pytest.raises(
        SystemExit,
        match="^small-masked: 128 of the 128 strings have a read position, but 129 are needed",
    ):
        script.run(models=["small-masked"], strings=128, steered=128)
    with pytest.raises(ValueError, match="at least 1"):
        script.run(models=["small-masked"], strings=512, steered=128, controls=0)
    # the trained weights of small-masked, entered as a model of no process
    monkeypatch.setitem(
        MODELS,
        "stand-in",
        dataclasses.replace(MODELS["small-masked"], name="stand-in", process=None),
    )
    with pytest.raises(SystemExit, match="^stand-in was trained on no process"):
        script.run(models=["stand-in", "small-masked"], **SIZES)
    saved_ceiling(ran, "small-masked-seed-1", kind="log-coordinate")
    with pytest.raises(SystemExit, match="'log-coordinate', not affine"):
        script.run(models=["small-masked", "small-masked-seed-1"], **SIZES)
    save("steering", "small-masked", "one_hidden", settings=SETTINGS | {"controls": 1})
    with pytest.raises(ValueError, match="replace=True"):  # saved with other settings
        script.run(models=["small-masked"], **SIZES)
    # the entry changed after the ceiling was saved, as when a sha256 in the table changes
    monkeypatch.setitem(
        MODELS, "small-masked", dataclasses.replace(MODELS["small-masked"], revision="0" * 64)
    )
    with pytest.raises(SystemExit, match="measured on another entry"):
        script.run(models=["small-masked"], **SIZES)
    assert loaded == [] and capsys.readouterr().out == ""


def test_what_is_refused_once_the_model_is_loaded(ran, tmp_path, monkeypatch):
    monkeypatch.setenv("BELIEF_STATE_GEOMETRY_RESULTS", str(tmp_path))
    script, loaded = load_script("steering"), recording(monkeypatch)
    saved_ceiling(ran, layers=("a", "b", "c", "d", "e"))
    with pytest.raises(ValueError, match="are not the model's"):
        script.run(models=["small-masked"], **SIZES)
    assert loaded == ["small-masked"]
    assert not (tmp_path / "steering").exists()
