import numpy as np
import pytest

from belief_state_geometry import models
from belief_state_geometry.beliefs import hidden_positions, past_only_beliefs, two_sided_beliefs
from belief_state_geometry.masking import hide_each_count, hide_nothing, hide_scattered, hide_suffix
from belief_state_geometry.models import MODELS, Activations, read_plan
from belief_state_geometry.probing import fit_probe
from belief_state_geometry.processes import mess3
from belief_state_geometry.statistics import excess_over_ceiling
from tests.scripts import load_script

PRETRAINED = [name for name, entry in MODELS.items() if entry.kind == "pretrained"]
FINE_TUNED = [name for name in PRETRAINED if MODELS[name].adapter is not None]
# the pretrained rows each script takes; it refuses the others before any model is loaded
TAKES = {
    "readouts": set(PRETRAINED),
    "past_only_ceiling": {
        "llada-base",
        "llama-base",
        "qwen-base",
        "llada-base-assignment-2",
        "llama-base-assignment-2",
        "llada-mess3",
        "llama-mess3",
        "qwen-mess3",
        "llada-mess3-assignment-2",
        "llama-mess3-assignment-2",
    },
    "masking_grid": {
        "llada-base",
        "llada-base-assignment-2",
        "llada-mess3",
        "llada-mess3-assignment-2",
    },
    "loss_gap": set(FINE_TUNED),
}
# sizes small enough that the checks made before any model is loaded take no time
SIZES = {
    "readouts": {"whole_strings": 20, "hidden_strings": {6: 20}},
    "past_only_ceiling": {"strings_drawn": 20, "whole_strings": 10},
    "masking_grid": {"strings": {1: 20}, "counts": (1,), "shares": (1.0,)},
    "loss_gap": {"strings_per_count": 2},
}


class Stopped(Exception):
    """Raised in place of the first check of a model to load: the script's own checks passed."""


def test_the_pretrained_rows():
    assert len(PRETRAINED) == 14 and len(FINE_TUNED) == 9
    assert all(set(names) <= set(PRETRAINED) for names in TAKES.values())


@pytest.mark.parametrize("name", PRETRAINED)
@pytest.mark.parametrize("experiment", sorted(TAKES))
def test_which_pretrained_rows_each_script_takes(experiment, name, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BELIEF_STATE_GEOMETRY_RESULTS", str(tmp_path))
    checked, loaded = [], []

    def stop(asked):
        checked.append(asked)
        raise Stopped(asked)

    monkeypatch.setattr(models, "check_loadable", stop)
    monkeypatch.setattr(models, "load_model", loaded.append)
    run = load_script(experiment).run
    entry = MODELS[name]
    if name in TAKES[experiment]:
        with pytest.raises(Stopped):
            run(models=[name], **SIZES[experiment])
        assert checked == [name]
    else:
        with pytest.raises(SystemExit) as refused:
            run(models=[name], **SIZES[experiment])
        if experiment == "loss_gap":
            reason = "was trained on no process"
        elif experiment == "masking_grid" and entry.attention == "causal":
            reason = "is causal"
        else:
            reason = f"was trained on {entry.process().name}"
        assert str(refused.value).startswith(f"{name} {reason}")
        assert checked == []
    assert loaded == [] and capsys.readouterr().out == "" and not any(tmp_path.iterdir())


@pytest.fixture(scope="module")
def ceiling_inputs():
    """The ceiling script, its strings and hidden symbols, and the exact beliefs at each one."""
    ceiling = load_script("past_only_ceiling")
    process = mess3()
    strings = process.sample(ceiling.STRINGS, ceiling.LENGTH, seed=ceiling.STRING_SEED)
    hidden = hide_scattered(strings, count=1, seed=ceiling.HIDDEN_SEED)
    every = hidden_positions(hidden)
    beliefs = (
        two_sided_beliefs(process, strings, hidden, at=every),
        past_only_beliefs(process, strings, hidden, at=every),
    )
    return ceiling, strings, hidden, every, beliefs


# rows read, positions dropped, test strings and the ceiling's R² on the scripts' strings, by family
# of layout: LLaDA has a mask token and no start token, Llama a start token, Qwen neither
CEILING = {
    ("llada", "one_hidden"): (35_000, 0, 6_967, 0.7365643897482959),
    ("llama", "one_hidden"): (35_000, 0, 6_967, 0.7365643897482959),
    ("qwen", "one_hidden"): (34_454, 546, 6_874, 0.7443209692870967),  # no column before symbol 0
    # no column for symbol -1
    ("llada", "nothing_hidden"): (96_000, 1_500, 284, 0.8663928478072276),
    ("llama", "nothing_hidden"): (97_500, 0, 284, 0.8577455891978629),
    ("qwen", "nothing_hidden"): (96_000, 1_500, 284, 0.8663928478072276),
}


@pytest.mark.parametrize("name", sorted(TAKES["past_only_ceiling"]))
def test_the_reads_and_the_ceiling_of_each_layout(name, ceiling_inputs):
    ceiling, strings, hidden, every, (two_sided, past_only) = ceiling_inputs
    entry = MODELS[name]
    whole = strings[: ceiling.WHOLE_STRINGS]
    for condition in ("one_hidden", "nothing_hidden"):
        if condition == "one_hidden":
            positions = read_plan(strings, hidden, entry.attention, entry.layout)[2]
            # one hidden symbol per string
            rows = np.flatnonzero(np.isin(every.string, positions.string))
            assert np.array_equal(every.symbol[rows], positions.symbol)
            targets, past = two_sided[rows], past_only[rows]
        else:
            nothing = hide_nothing(whole)
            positions = read_plan(whole, nothing, entry.attention, entry.layout)[2]
            targets = two_sided_beliefs(mess3(), whole, nothing, at=positions)
            past = past_only_beliefs(mess3(), whole, nothing, at=positions)
        # the ceiling's R² needs no activations: a probe of one constant layer gives it
        constant = Activations(("constant",), [np.zeros((len(positions), 1), dtype=np.float32)])
        probe = fit_probe(constant, targets, positions, seed=ceiling.SPLIT_SEED)
        excess = excess_over_ceiling(probe, past)
        rows_read, dropped, test_strings, r2 = CEILING[name.split("-")[0], condition]
        assert (len(positions), positions.dropped, excess.strings) == (
            rows_read,
            dropped,
            test_strings,
        )
        assert excess.ceiling_r2 == pytest.approx(r2, abs=1e-12)


def test_the_reads_of_the_loss_gap_and_of_the_readouts():
    gap = load_script("loss_gap")
    strings = mess3().sample(gap.STRINGS_PER_COUNT * gap.LENGTH, gap.LENGTH, seed=gap.STRING_SEED)
    every_count = hide_each_count(strings, seed=gap.HIDDEN_SEED)
    expected = {
        "llada-mess3": (66_560, 0),
        "llama-mess3": (131_072, 0),
        "qwen-mess3": (129_024, 2_048),
    }
    for name, (rows, dropped) in expected.items():
        entry = MODELS[name]
        hidden = every_count if entry.attention == "bidirectional" else hide_nothing(strings)
        positions = read_plan(strings, hidden, entry.attention, entry.layout, predicting=True)[2]
        assert (len(positions), positions.dropped) == (rows, dropped)
    # the hidden conditions of readouts.py on LLaDA: every hidden symbol is read
    readouts = load_script("readouts")
    pool = mess3().sample(
        max(readouts.HIDDEN_STRINGS.values()), readouts.LENGTH, seed=readouts.STRING_SEED
    )
    expected = {6: 36_000, 19: 34_200, 32: 35_200, 45: 36_000, 58: 46_400}
    for count, n in readouts.HIDDEN_STRINGS.items():
        inputs = pool[:n]
        for hidden in (
            hide_scattered(inputs, count, seed=(readouts.HIDDEN_SEED, count)),
            hide_suffix(inputs, count),
        ):
            positions = read_plan(inputs, hidden, "bidirectional", MODELS["llada-base"].layout)[2]
            assert (len(positions), positions.dropped) == (expected[count], 0)
