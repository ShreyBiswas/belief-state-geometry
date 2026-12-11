import numpy as np
import pytest

from belief_state_geometry import models, probing
from belief_state_geometry.beliefs import (
    next_symbol_probabilities,
    past_only_beliefs,
    two_sided_beliefs,
)
from belief_state_geometry.masking import hide_nothing, hide_scattered, hide_suffix
from belief_state_geometry.models import MODELS, read_plan
from belief_state_geometry.processes import mess3, random_random_xor, zero_one_random
from belief_state_geometry.results import load
from tests.scripts import load_script, recording

tiny = pytest.importorskip("tests.tiny")

TINY_LAYERS = ("layer_0", "layer_1", "layer_2", "final_norm")
FIRST_HIDDEN = 3  # of past_only_ceiling.py's first 200 strings, 3 hide symbol 0
# a tiny model of each spelling: as LLaDA, Llama and Qwen spell a string
SPELLINGS = {
    "tiny-bidirectional": ("bidirectional", tiny.BIDIRECTIONAL),
    "tiny-causal": ("causal", tiny.CAUSAL),
    "tiny-causal-no-start": ("causal", tiny.CAUSAL_NO_START),
}


@pytest.fixture
def scratch(tmp_path, monkeypatch):
    """A results folder, and a scratch folder for activations; the scratch folder is returned."""
    monkeypatch.setenv("BELIEF_STATE_GEOMETRY_RESULTS", str(tmp_path / "results"))
    (tmp_path / "scratch").mkdir()
    monkeypatch.setenv("BELIEF_STATE_GEOMETRY_SCRATCH", str(tmp_path / "scratch"))
    return tmp_path / "scratch"


def test_the_ceiling_on_the_three_spellings(scratch, monkeypatch):
    for name, (attention, layout) in SPELLINGS.items():
        tiny.register(monkeypatch, f"{name}-base", attention, layout)
    tiny.register(monkeypatch, "tiny-causal-no-start-mess3", "causal", tiny.CAUSAL_NO_START, mess3)
    names = [f"{name}-base" for name in SPELLINGS] + ["tiny-causal-no-start-mess3"]
    load_script("past_only_ceiling").run(models=names, strings_drawn=200, whole_strings=20)
    saved = load("past_only_ceiling")
    strings = mess3().sample(200, 64, seed=0)
    # the hidden symbol is symbol 0
    at_first = np.flatnonzero(hide_scattered(strings, 1, seed=1)[:, 0])
    assert len(at_first) == FIRST_HIDDEN
    expected = {  # rows read and positions dropped, one hidden and nothing hidden
        "tiny-bidirectional-base": ((200, 0), (1_280, 20)),  # no column for symbol -1
        "tiny-causal-base": ((200, 0), (1_300, 0)),  # the start token's column serves symbol -1
        # nor one before symbol 0
        "tiny-causal-no-start-base": ((200 - FIRST_HIDDEN, FIRST_HIDDEN), (1_280, 20)),
        "tiny-causal-no-start-mess3": ((200 - FIRST_HIDDEN, FIRST_HIDDEN), (1_280, 20)),
    }
    for name, reads in expected.items():
        for condition, (rows, dropped) in zip(("one_hidden", "nothing_hidden"), reads, strict=True):
            result = saved[name][condition]
            assert (sum(result["probe"].row_counts), result["dropped"]) == (rows, dropped)
            assert result["probe"].layers == TINY_LAYERS
            entry = result["provenance"]["model_entry"]
            assert (entry["source"], entry["revision"]) == (f"tiny/{name}", "0" * 40)
    # the ceiling depends on the positions read, not on the model
    one = {name: saved[name]["one_hidden"]["excess"].ceiling_r2 for name in names}
    assert (
        one["tiny-bidirectional-base"]
        == one["tiny-causal-base"]
        != one["tiny-causal-no-start-base"]
    )
    assert one["tiny-causal-no-start-base"] == one["tiny-causal-no-start-mess3"]
    whole = {name: saved[name]["nothing_hidden"]["excess"].ceiling_r2 for name in names}
    assert (
        whole["tiny-bidirectional-base"]
        == whole["tiny-causal-no-start-base"]
        != whole["tiny-causal-base"]
    )
    tests = {name: set(saved[name]["one_hidden"]["probe"].test_strings.tolist()) for name in names}
    assert tests["tiny-causal-no-start-base"] == tests["tiny-causal-base"] - set(at_first.tolist())
    # a fine-tuned model's record names its adapter; a base model's has no such key
    adapter = saved["tiny-causal-no-start-mess3"]["one_hidden"]["provenance"]["model_entry"][
        "adapter"
    ]
    assert adapter == {"folder": "tiny-causal-no-start-mess3", "sha256": "0" * 64}
    assert "adapter" not in saved["tiny-causal-base"]["one_hidden"]["provenance"]["model_entry"]
    assert list(scratch.iterdir()) == []  # every condition's activations are removed


def test_readouts_on_the_three_spellings(scratch, monkeypatch):
    tiny.register(
        monkeypatch,
        "tiny-bidirectional-zero-one-random",
        "bidirectional",
        tiny.BIDIRECTIONAL_TWO_SYMBOLS,
        zero_one_random,
    )
    tiny.register(
        monkeypatch,
        "tiny-causal-random-random-xor",
        "causal",
        tiny.CAUSAL_TWO_SYMBOLS,
        random_random_xor,
    )
    tiny.register(monkeypatch, "tiny-causal-no-start-base", "causal", tiny.CAUSAL_NO_START)
    load_script("readouts").run(
        models=[
            "tiny-bidirectional-zero-one-random",
            "tiny-causal-random-random-xor",
            "tiny-causal-no-start-base",
        ],
        whole_strings=40,
        hidden_strings={6: 60},
    )
    saved = load("readouts")
    # name: process read, conditions, columns of the target, rows read and positions dropped
    expected = {
        "tiny-bidirectional-zero-one-random": (
            zero_one_random(),
            {"scattered_6", "suffix_6"},
            3,
            (360, 0),
        ),
        "tiny-causal-random-random-xor": (random_random_xor(), {"nothing_hidden"}, 5, (2_600, 0)),
        # a base model reads mess3
        "tiny-causal-no-start-base": (mess3(), {"nothing_hidden"}, 3, (2_560, 40)),
    }
    for name, (process, conditions, columns, reads) in expected.items():
        entry = MODELS[name]
        assert set(saved[name]) == conditions
        for condition, result in saved[name].items():
            probe = result["probe"]
            assert result["process"] == process.name and probe.test_targets.shape[1] == columns
            assert (sum(probe.row_counts), result["dropped"]) == reads
            if condition == "nothing_hidden":
                strings = process.sample(40, 64, seed=0)
                hidden, exact = hide_nothing(strings), past_only_beliefs
            else:
                strings = process.sample(60, 64, seed=0)
                hidden = (
                    hide_scattered(strings, 6, seed=(1, 6))
                    if condition == "scattered_6"
                    else hide_suffix(strings, 6)
                )
                exact = two_sided_beliefs
            positions = read_plan(strings, hidden, entry.attention, entry.layout)[2]
            assert np.array_equal(
                probe.at_test_rows(exact(process, strings, hidden, at=positions)),
                probe.test_targets,
            )
    assert list(scratch.iterdir()) == []


def test_the_masking_grid_on_a_tiny_bidirectional_model(scratch, monkeypatch, capsys):
    tiny.register(monkeypatch, "tiny-bidirectional-base", "bidirectional", tiny.BIDIRECTIONAL)
    tiny.register(
        monkeypatch, "tiny-bidirectional-mess3", "bidirectional", tiny.BIDIRECTIONAL, mess3
    )
    names = ["tiny-bidirectional-base", "tiny-bidirectional-mess3"]
    load_script("masking_grid").run(
        models=names, strings={1: 60, 4: 30}, counts=(1, 4), shares=(1.0, 0.0)
    )
    printed = capsys.readouterr().out.splitlines()
    for name in names:
        saved = load("masking_grid", name)
        assert set(saved) == {
            "hidden_1_share_1.0",
            "hidden_1_share_0.0",
            "hidden_4_share_1.0",
            "hidden_4_share_0.0",
        }
        for result in saved.values():
            assert (sum(result["probe"].row_counts), result["dropped"]) == (
                {1: 60, 4: 120}[result["count"]],
                0,
            )
            assert result["shuffled"].shape == (5,)
        assert (
            sum(
                line.startswith(f"{name} ") and "one layer for every cell" in line
                for line in printed
            )
            == 1
        )
    assert list(scratch.iterdir()) == []


def test_the_loss_gap_on_the_three_spellings(scratch, monkeypatch):
    for name, (attention, layout) in SPELLINGS.items():
        tiny.register(monkeypatch, f"{name}-mess3", attention, layout, mess3)
    names = [f"{name}-mess3" for name in SPELLINGS]
    load_script("loss_gap").run(models=names, strings_per_count=2)
    saved = load("loss_gap")
    masked = saved["tiny-bidirectional-mess3"]["masked"]
    assert masked["gap"].stratum_sizes == tuple(range(1, 65)) and masked["dropped"] == 0
    with_start = saved["tiny-causal-mess3"]["next_token"]
    assert with_start["gap"].stratum_sizes == (64,) and with_start["dropped"] == 0
    # without a start token, symbol 0 has no column before it: one stratum of 63 positions
    no_start = saved["tiny-causal-no-start-mess3"]["next_token"]
    assert no_start["gap"].stratum_sizes == (63,) and no_start["dropped"] == 128
    for result in (masked, with_start, no_start):
        # an untrained network is far from the optimum
        assert result["gap"].strings == 128 and result["gap"].gap > 0
    # the model's code length is read where the model predicts each symbol
    strings = mess3().sample(128, 64, seed=0)
    model = models.load_model("tiny-causal-no-start-mess3")
    log_probabilities, positions = model.log_probabilities(strings, hide_nothing(strings))
    observed = strings[positions.string, positions.symbol]
    code = -log_probabilities[np.arange(len(positions)), observed].mean()
    assert no_start["gap"].model_loss == pytest.approx(code, abs=1e-12)
    optimum = next_symbol_probabilities(mess3(), strings, hide_nothing(strings), at=positions)
    assert no_start["gap"].optimal_loss == pytest.approx(
        -np.log(optimum[np.arange(len(positions)), observed]).mean(), abs=1e-12
    )


# sizes small enough for a tiny model, for each script that reads activations
SMALL_SIZES = {
    "readouts": {"whole_strings": 20, "hidden_strings": {6: 20}},
    "past_only_ceiling": {"strings_drawn": 20, "whole_strings": 10},
    "masking_grid": {"strings": {1: 20}, "counts": (1,), "shares": (1.0,)},
}


@pytest.mark.parametrize("experiment", sorted(SMALL_SIZES))
def test_a_failed_condition_leaves_no_activations_on_disk(experiment, scratch, monkeypatch):
    tiny.register(monkeypatch, "tiny-bidirectional-base", "bidirectional", tiny.BIDIRECTIONAL)
    script = load_script(experiment)
    held = []  # a reference that outlives the failure, as a traceback's frame does

    def fail(activations, *arguments, **options):
        held.append(activations)
        assert any(scratch.iterdir())  # the condition's activations are on disk
        raise RuntimeError("the fit failed")

    monkeypatch.setattr(script, "fit_probe", fail)
    with pytest.raises(RuntimeError, match="the fit failed"):
        script.run(models=["tiny-bidirectional-base"], **SMALL_SIZES[experiment])
    assert len(held) == 1 and list(scratch.iterdir()) == []  # removed though still referenced


def test_layer_fade_holds_both_sources_on_disk_and_drops_them(scratch, monkeypatch, capsys):
    monkeypatch.setattr(probing, "NONLINEAR_STEPS", 2)
    tiny.register(monkeypatch, "tiny-bidirectional-base", "bidirectional", tiny.BIDIRECTIONAL)
    tiny.register(
        monkeypatch, "tiny-bidirectional-mess3", "bidirectional", tiny.BIDIRECTIONAL, mess3
    )
    held, apply_probe = [], probing.apply_probe

    def counting(*arguments):
        held.append(len(list(scratch.glob("activations-*"))))
        return apply_probe(*arguments)

    # before the script is loaded, which imports it
    monkeypatch.setattr(probing, "apply_probe", counting)
    load_script("layer_fade").run(
        models=["tiny-bidirectional-base", "tiny-bidirectional-mess3"], strings=40
    )
    # two linear kinds on two sources per model: both sources are on disk at each transfer, and the
    # first model's are gone before the second model's are written
    assert held == [2] * 8
    assert list(scratch.iterdir()) == []
    for name in ("tiny-bidirectional-base", "tiny-bidirectional-mess3"):
        for result in load("layer_fade", name).values():
            assert result["affine"].layers == TINY_LAYERS
            assert (sum(result["affine"].row_counts), result["dropped"]) == (1_280, 0)
            assert result["settings"]["nonlinear_steps"] == 2
    printed = capsys.readouterr().out.splitlines()
    assert len(printed) == 12 and all(
        " layer_2 " in line and " final_norm " in line for line in printed
    )


def test_layer_fade_refuses_a_causal_model_and_another_process(scratch, monkeypatch, capsys):
    tiny.register(monkeypatch, "tiny-causal-base", "causal", tiny.CAUSAL)
    tiny.register(
        monkeypatch,
        "tiny-bidirectional-zero-one-random",
        "bidirectional",
        tiny.BIDIRECTIONAL_TWO_SYMBOLS,
        zero_one_random,
    )
    loaded = []
    monkeypatch.setattr(models, "load_model", loaded.append)
    for name, reason in (
        ("tiny-causal-base", "is causal"),
        ("tiny-bidirectional-zero-one-random", "was trained on zero_one_random"),
    ):
        with pytest.raises(SystemExit) as refused:
            load_script("layer_fade").run(models=[name], strings=40)
        assert str(refused.value).startswith(f"{name} {reason}")
    assert loaded == [] and capsys.readouterr().out == ""


# a step that fails with one source on disk (its targets), and one that fails with both (a fit)
@pytest.mark.parametrize(("step", "on_disk"), [("two_sided_beliefs", 1), ("fit_probe", 2)])
def test_layer_fade_removes_its_activations_when_a_step_fails(step, on_disk, scratch, monkeypatch):
    tiny.register(monkeypatch, "tiny-bidirectional-base", "bidirectional", tiny.BIDIRECTIONAL)
    script = load_script("layer_fade")
    found = []

    def fail(*arguments, **options):
        found.append(len(list(scratch.glob("activations-*"))))
        raise RuntimeError(f"{step} failed")

    monkeypatch.setattr(script, step, fail)
    with pytest.raises(RuntimeError, match=f"{step} failed") as failed:
        script.run(models=["tiny-bidirectional-base"], strings=20)
    assert found == [on_disk]
    # removed though failed keeps the traceback, and with it the run's frame and its activations
    assert failed.tb is not None and list(scratch.iterdir()) == []


def test_steering_on_a_causal_model_with_no_start_token(tmp_path, monkeypatch):
    monkeypatch.setenv("BELIEF_STATE_GEOMETRY_RESULTS", str(tmp_path / "results"))
    (tmp_path / "scratch").mkdir()
    monkeypatch.setenv("BELIEF_STATE_GEOMETRY_SCRATCH", str(tmp_path / "scratch"))
    name = "tiny-causal-no-start-mess3"  # spelt as Qwen spells, with a random adapter
    tiny.register(monkeypatch, name, "causal", tiny.CAUSAL_NO_START, mess3)
    load_script("past_only_ceiling").run(models=[name], strings_drawn=300, whole_strings=20)
    steering, loaded = load_script("steering"), recording(monkeypatch)
    # of the 96 strings, string 62 hides its symbol 0, and the model has no column before it
    with pytest.raises(
        SystemExit, match=f"^{name}: 95 of the 96 strings have a read position, but 96 are needed"
    ):
        steering.run(models=[name], strings=96, steered=95, controls=1)
    assert loaded == []
    steering.run(models=[name], strings=96, steered=64, controls=1)
    assert loaded == [name]
    saved = load("steering", name, "one_hidden")
    strings = mess3().sample(96, 64, seed=10)
    hidden = hide_scattered(strings, 1, seed=11)
    assert np.flatnonzero(hidden[:, 0]).tolist() == [62]
    positions = read_plan(strings, hidden, "causal", tiny.CAUSAL_NO_START)[2]
    edited = positions.string[:64]
    assert edited.tolist() == [*range(62), 63, 64]  # the first 64 strings with a read position
    beliefs = two_sided_beliefs(mess3(), strings, hidden, at=positions)
    assert np.array_equal(saved["donor"], beliefs[1:65])  # the next string with a position
    assert saved["dropped"] == 1
    shapes = {
        "share": (4,),
        "control_share": (4, 1),
        "size": (4, 64),
        "before": (4, 64, 3),
        "target": (64, 3),
    }
    assert {key: saved[key].shape for key in shapes} == shapes
    # the model's distribution over each edited string's hidden symbol, read before the edits
    model = models.load_model(name)
    unedited, _ = model.log_probabilities(strings[edited], hidden[edited])
    probabilities = np.exp(unedited)
    for before in saved["before"]:  # a zero vector on a float32 network changes no bit
        assert np.array_equal(before, probabilities / probabilities.sum(axis=1, keepdims=True))
    assert np.all(saved["leaked"] > 0.5)  # 8 of the 11 tokens are no symbol
    assert np.all(np.isfinite(saved["share"])) and np.all(saved["size"] >= 0)
    # nothing is left on the scratch disk
    assert not any((tmp_path / "scratch").iterdir())


def test_steering_removes_its_activations_when_a_step_fails(scratch, monkeypatch):
    name = "tiny-causal-no-start-mess3"
    tiny.register(monkeypatch, name, "causal", tiny.CAUSAL_NO_START, mess3)
    load_script("past_only_ceiling").run(models=[name], strings_drawn=300, whole_strings=20)
    script = load_script("steering")
    found = []

    def fail(*arguments, **options):
        found.append(len(list(scratch.glob("activations-*"))))
        raise RuntimeError("the edit failed")

    monkeypatch.setattr(script, "smallest_edit", fail)
    with pytest.raises(RuntimeError, match="the edit failed") as failed:
        script.run(models=[name], strings=96, steered=64, controls=1)
    assert found == [1]  # the model's activations were on disk when the step failed
    # removed though the traceback keeps the run's frame, and with it the activations
    assert failed.tb is not None and list(scratch.iterdir()) == []
