import dataclasses
import math
import warnings

import numpy as np
import pytest

from belief_state_geometry.beliefs import (
    Positions,
    RunDepths,
    every_position,
    hidden_positions,
    next_symbol_probabilities,
    run_depths,
    symbol_posteriors,
    two_sided_beliefs,
)
from belief_state_geometry.masking import hide_each_count, hide_nothing, hide_suffix
from belief_state_geometry.models import Activations
from belief_state_geometry.probing import Probe, fit_probe
from belief_state_geometry.processes import mess3, random_random_xor, zero_one_random
from belief_state_geometry.results import load, save
from belief_state_geometry.statistics import (
    DEEPEST,
    RADIUS_FLOOR,
    SAVEABLE_STATISTICS,
    Concentration,
    ContractionRate,
    DepthCurve,
    Excess,
    Fade,
    GridSummary,
    LayerCost,
    LossGap,
    ShareMoved,
    attenuation,
    concentration,
    contraction_rate,
    excess_over_ceiling,
    fade,
    grid_summary,
    masked_loss_gap,
    next_token_loss_gap,
    off_simplex,
    r_squared,
    r_squared_by_depth,
    recovered_share,
    share_moved,
    single_layer_cost,
    validation_test_gap,
)
from belief_state_geometry.theory import contraction

TARGETS = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
PREDICTIONS = np.array([[0.9, 0.1], [0.2, 0.7], [1.0, 1.0]])


def test_r_squared_pools_rows_and_columns_around_the_baseline():
    value = r_squared(TARGETS, PREDICTIONS, np.array([0.5, 0.5]))
    assert type(value) is float
    assert value == pytest.approx(0.9, abs=1e-15)  # 1 - 0.15 / 1.5


def test_r_squared_uses_the_baseline_it_is_given():
    # the scored rows have mean (2/3, 2/3); the baseline (0, 0) is used instead
    assert r_squared(TARGETS, PREDICTIONS, np.zeros(2)) == pytest.approx(1 - 0.15 / 4, abs=1e-15)


@pytest.mark.parametrize(
    ("targets", "predictions", "baseline"),
    [
        pytest.param(TARGETS, PREDICTIONS[:2], np.zeros(2), id="shapes-differ"),
        pytest.param(TARGETS[:, 0], PREDICTIONS[:, 0], np.zeros(1), id="one-dimensional"),
        pytest.param(TARGETS, PREDICTIONS, np.zeros(3), id="baseline-length"),
        pytest.param(np.full((3, 2), 0.5), PREDICTIONS, np.full(2, 0.5), id="no-spread"),
    ],
)
def test_r_squared_refusals(targets, predictions, baseline):
    with pytest.raises(ValueError):
        r_squared(targets, predictions, baseline)


CEILING = np.array([[0.3, 0.7], [0.5, 0.5], [0.2, 0.8], [0.9, 0.1], [1.0, 0.0], [0.5, 0.5]])


def hand_built_probe():
    """Six positions; test rows 1, 2, 4 and 5 belong to strings 7, 7, 3 and 9."""
    return Probe(
        kind="nonlinear",
        seed=2,
        layers=("only",),
        layer="only",
        layer_index=0,
        test_r2=0.7,
        validation_r2=np.array([0.7]),
        test_r2_by_layer=np.array([0.7]),
        weights=None,
        intercepts=None,
        baseline=np.array([0.5, 0.5]),
        test_rows=np.array([1, 2, 4, 5]),
        test_strings=np.array([7, 7, 3, 9]),
        test_symbols=np.array([0, 1, 5, 2]),
        test_targets=np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]]),
        test_readouts=np.array([[0.8, 0.2], [0.0, 1.0], [0.5, 0.5], [0.1, 0.9]]),
        row_counts=(1, 1, 4),
        string_counts=(1, 1, 3),
    )


def test_the_excess_is_paired_and_averaged_within_each_string_first():
    excess = excess_over_ceiling(hand_built_probe(), CEILING)
    # rows: -0.42, -0.08, +0.5, -0.48; strings: 3 -> +0.5, 7 -> -0.25, 9 -> -0.48
    assert isinstance(excess, Excess) and excess.strings == 3
    assert excess.mean == pytest.approx(-0.23 / 3, abs=1e-12)
    assert excess.standard_error == pytest.approx(0.29587910444038534, abs=1e-12)
    assert excess.ceiling_r2 == pytest.approx(0.46, abs=1e-12)
    probe = hand_built_probe()
    read_out = r_squared(probe.test_targets, probe.test_readouts, probe.baseline)
    # the read-out's R² is above the ceiling's and its mean excess below 0, by less than one
    # standard error
    assert read_out == pytest.approx(0.7, abs=1e-12)


def test_the_sign_of_the_excess():
    probe = hand_built_probe()
    same = CEILING.copy()
    same[probe.test_rows] = probe.test_readouts
    excess = excess_over_ceiling(probe, same)
    assert (excess.mean, excess.standard_error) == (0.0, 0.0)
    perfect = CEILING.copy()
    perfect[probe.test_rows] = probe.test_targets
    excess = excess_over_ceiling(probe, perfect)
    assert excess.mean > 0 and excess.ceiling_r2 == 1.0  # a better ceiling: positive excess


def test_with_equal_rows_per_string_the_excess_rescales_the_r_squared_difference():
    rng = np.random.default_rng(20261210)
    targets = rng.dirichlet(np.ones(3), size=2_400)
    noise = 0.05 * rng.normal(size=(2_400, 6))
    features = (targets @ rng.normal(size=(3, 6)) + noise).astype(np.float32)
    string, symbol = np.repeat(np.arange(600), 4), np.tile(np.arange(4) - 1, 600)
    positions = Positions(string, symbol, strings=600)
    probe = fit_probe(Activations(("belief",), [features]), targets, positions, seed=2)
    excess = excess_over_ceiling(probe, np.tile(probe.baseline, (2_400, 1)))
    assert excess.ceiling_r2 == 0.0 and excess.strings == probe.string_counts[2]
    spread = ((probe.test_targets - probe.baseline) ** 2).sum()
    expected = (excess.ceiling_r2 - probe.test_r2) * spread / len(probe.test_rows)
    assert excess.mean == pytest.approx(expected, abs=1e-12)


def test_excess_refusals():
    probe = hand_built_probe()
    with pytest.raises(ValueError):  # one row per position of the condition
        excess_over_ceiling(probe, CEILING[:5])
    with pytest.raises(ValueError):  # the columns of the targets
        excess_over_ceiling(probe, np.hstack([CEILING, CEILING[:, :1]]))
    one_string = dataclasses.replace(probe, test_strings=np.array([7, 7, 7, 7]))
    with pytest.raises(ValueError):  # a standard error needs two strings
        excess_over_ceiling(one_string, CEILING)


def hand_probe(
    test_strings,
    test_targets,
    test_readouts,
    *,
    before=(0, 0),
    baseline=None,
    validation_r2=(1.0,),
    layer_index=0,
):
    """A probe whose test rows are the last of its condition, after before[0] + before[1] others.

    Its layers are named a, b, c, ... after validation_r2, and its baseline is the mean of the
    test targets unless one is given.
    """
    test_targets = np.asarray(test_targets, dtype=np.float64)
    count, layers = len(test_targets), tuple("abcdefgh"[: len(validation_r2)])
    if baseline is None:
        baseline = test_targets.mean(axis=0)
    return Probe(
        kind="nonlinear",
        seed=2,
        layers=layers,
        layer=layers[layer_index],
        layer_index=layer_index,
        test_r2=validation_r2[layer_index],
        validation_r2=np.array(validation_r2),
        test_r2_by_layer=np.array(validation_r2),
        weights=None,
        intercepts=None,
        baseline=np.asarray(baseline, dtype=np.float64),
        test_rows=np.arange(sum(before), sum(before) + count),
        test_strings=np.asarray(test_strings),
        test_symbols=np.zeros(count, dtype=np.int64),
        test_targets=test_targets,
        test_readouts=np.asarray(test_readouts, dtype=np.float64),
        row_counts=(*before, count),
        string_counts=(0, 0, len(np.unique(test_strings))),
    )


FOUR_TARGETS = [[0.8, 0.1, 0.1], [0.5, 0.3, 0.2], [0.2, 0.2, 0.6], [1 / 3, 1 / 3, 1 / 3]]
FOUR_READOUTS = [[0.7, 0.2, 0.1], [0.5, 0.25, 0.25], [0.25, 0.15, 0.6], [0.4, 0.3, 0.3]]


def four_rows(readouts=FOUR_READOUTS):
    """Eight positions; test rows 4 .. 7 belong to strings 7, 7, 3 and 9.

    The training mean is (1/3, 1/3, 1/3).
    """
    return hand_probe(
        [7, 7, 3, 9], FOUR_TARGETS, readouts, before=(2, 2), baseline=np.full(3, 1 / 3)
    )


def by_depth(depth, terminal=False):
    """RunDepths for the eight positions of four_rows."""
    return RunDepths(np.array(depth), np.full(len(depth), terminal))


def test_r_squared_by_depth_scores_each_depth_against_the_training_mean():
    curve = r_squared_by_depth(four_rows(), by_depth([1, 2, 1, 2, 1, 2, 1, 2]))
    assert isinstance(curve, DepthCurve)
    assert (curve.depths, curve.rows) == ((1, 2), (2, 2))
    # 1 - 0.025 / (13/30) and 1 - (7/600) / (7/150); a mean of each depth's own targets gives others
    assert curve.r2 == pytest.approx((0.9423076923076923, 0.75), abs=1e-15)
    assert curve.squared_error == pytest.approx((0.0125, 0.005833333333333333), abs=1e-15)
    assert all(type(value) is int for value in curve.depths + curve.rows)
    assert all(type(value) is float for value in curve.r2 + curve.squared_error)
    # interior and terminal runs are pooled
    assert (
        r_squared_by_depth(four_rows(), by_depth([1, 2, 1, 2, 1, 2, 1, 2], terminal=True)) == curve
    )
    visible = r_squared_by_depth(four_rows(), by_depth([1, 2, 1, 2, 0, 2, 1, 2]))
    assert (visible.depths, visible.rows) == ((1, 2), (1, 2))  # depth 0 lies in no run


def test_r_squared_by_depth_refusals():
    with pytest.raises(ValueError):  # one entry per position of the condition
        r_squared_by_depth(four_rows(), by_depth([1, 2, 1, 2, 1, 2, 1]))
    with pytest.raises(ValueError, match="no test row lies inside a hidden run"):
        r_squared_by_depth(four_rows(), by_depth([1, 1, 1, 1, 0, 0, 0, 0]))


CENTRE = np.full(3, 1 / 3)
DIRECTION = np.array([2.0, -1.0, -1.0]) / np.sqrt(6)
OFFSETS = {4: np.array([0.4, -0.2, -0.2]), 9: np.array([-0.1, 0.3, -0.2])}
LOG_DISTANCES = {4: (-1.0, -1.2, -1.4), 9: (-0.5, -0.6, -0.8)}


def contraction_case(extra=()):
    """Two other positions, then test rows of strings 4 and 9 at depths 1 .. 3 of a terminal run.

    The read-outs leave the centre along one direction, at the log distances of LOG_DISTANCES; the
    targets shrink toward it by 0.85 a step. extra adds test rows (string, depth, terminal,
    target, read-out) after these six.
    """
    rows = []
    for s in (4, 9):
        for d in (1, 2, 3):
            readout = CENTRE + math.exp(LOG_DISTANCES[s][d - 1]) * DIRECTION
            rows.append((s, d, True, CENTRE + 0.85**d * OFFSETS[s], readout))
    strings, depth, terminal, targets, readouts = zip(*rows, *extra, strict=True)
    probe = hand_probe(strings, targets, readouts, before=(1, 1))
    return probe, RunDepths(np.array([0, 0, *depth]), np.array([False, False, *terminal]))


def test_the_contraction_rate_is_a_slope_within_strings():
    rate = contraction_rate(*contraction_case(), CENTRE)
    assert isinstance(rate, ContractionRate) and (rate.rows, rate.strings) == (6, 2)
    assert rate.readout == pytest.approx(-0.175, abs=1e-14)  # (-0.4 - 0.3) / 4
    # residuals give sum(x e) = -0.05 in string 4 and +0.05 in string 9
    assert rate.standard_error == pytest.approx(math.sqrt(2) / 80, abs=1e-14)
    # the targets shrink by 0.85 a step
    assert rate.target == pytest.approx(math.log(0.85), abs=1e-14)


def test_rows_outside_the_rule_leave_the_rate_unchanged():
    rate = contraction_rate(*contraction_case(), CENTRE)
    far, near = CENTRE + 0.3 * DIRECTION, CENTRE + 0.5 * RADIUS_FLOOR * DIRECTION
    extra = [
        (4, DEEPEST + 1, True, far, far),  # deeper than DEEPEST
        (9, 2, False, far, 0.9 * far),  # in a run that does not end the string
        (4, 4, True, far, CENTRE),  # a read-out at the centre
        (9, 4, True, near, far),  # a target within RADIUS_FLOOR of the centre
        (5, 1, True, far, 0.9 * far),  # the one kept row of string 5: no slope within it
    ]
    wider = contraction_rate(*contraction_case(extra), CENTRE)
    assert dataclasses.astuple(wider) == pytest.approx(dataclasses.astuple(rate), abs=1e-15)


def test_contraction_rate_refusals():
    probe, runs = contraction_case()
    with pytest.raises(ValueError):  # a centre of another shape
        contraction_rate(probe, runs, CENTRE[:2])
    with pytest.raises(ValueError):  # one entry per position of the condition
        contraction_rate(probe, RunDepths(runs.depth[1:], runs.terminal[1:]), CENTRE)
    with pytest.raises(ValueError):  # a slope within strings needs two strings
        contraction_rate(dataclasses.replace(probe, test_strings=np.full(6, 4)), runs, CENTRE)
    # 0 and 1 as integers would pick rows 0 and 1 by number, not the rows of terminal runs
    with pytest.raises(ValueError, match="terminal must be a boolean numpy array"):
        contraction_rate(probe, RunDepths(runs.depth, runs.terminal.astype(int)), CENTRE)


def test_the_contraction_rate_refuses_rows_with_no_spread_in_depth():
    # each string keeps two rows at depth 1, as positions that repeat give: no slope within
    point = CENTRE + 0.3 * DIRECTION
    probe = hand_probe([4, 4, 9, 9], [point] * 4, [point] * 4)
    runs = RunDepths(np.ones(4, dtype=np.int64), np.ones(4, dtype=bool))
    with pytest.raises(ValueError, match="no spread in depth"):
        contraction_rate(probe, runs, CENTRE)


def exact_probe(process, strings, hidden):
    """Read-outs equal to the exact two-sided beliefs at every hidden symbol, and the run depths."""
    positions = hidden_positions(hidden)
    targets = two_sided_beliefs(process, strings, hidden, at=positions)
    return hand_probe(positions.string, targets, targets), run_depths(strings, hidden, positions)


@pytest.mark.parametrize("count", [6, 32])
def test_on_exact_beliefs_the_rate_of_mess3_is_its_contraction(count):
    process = mess3()
    strings = process.sample(200, 64, seed=0)
    rate = contraction_rate(
        *exact_probe(process, strings, hide_suffix(strings, count)), process.start
    )
    assert rate.target == pytest.approx(math.log(contraction(process)), abs=1e-12)
    assert rate.readout == rate.target and rate.standard_error < 1e-12
    assert (rate.rows, rate.strings) == (200 * min(count, DEEPEST), 200)


def test_on_exact_beliefs_zero_one_random_keeps_its_distance():
    process = zero_one_random()
    strings = process.sample(200, 64, seed=0)
    rate = contraction_rate(*exact_probe(process, strings, hide_suffix(strings, 32)), process.start)
    # a hidden step moves the belief to the next phase, at the same distance from the start
    assert (rate.readout, rate.standard_error, rate.target) == (0.0, 0.0, 0.0)


def test_the_rate_needs_no_law_of_the_process():
    process = random_random_xor()
    with pytest.raises(ValueError):  # contraction() refuses this process
        contraction(process)
    strings = process.sample(200, 64, seed=0)
    rate = contraction_rate(*exact_probe(process, strings, hide_suffix(strings, 6)), process.start)
    assert rate.readout == rate.target
    # the slope on exact beliefs of five states; guards the grouping on a process with no law
    assert rate.target == pytest.approx(-0.0004076285073585512, abs=1e-12)


def test_depth_curves_and_contraction_rates_load_back(tmp_path):
    assert {DepthCurve, ContractionRate} <= set(SAVEABLE_STATISTICS)
    curve = r_squared_by_depth(four_rows(), by_depth([1, 2, 1, 2, 1, 2, 1, 2]))
    rate = contraction_rate(*contraction_case(), CENTRE)
    save("readouts", "small-masked", "suffix_6", root=tmp_path, by_depth=curve, contraction=rate)
    loaded = load("readouts", "small-masked", "suffix_6", root=tmp_path)
    assert loaded["by_depth"] == curve and type(loaded["by_depth"].r2) is tuple
    assert loaded["contraction"] == rate


def test_concentration_compares_largest_coordinates_within_strings_first():
    found = concentration(four_rows())
    # rows -0.1, 0, 0, +1/15; strings 3 -> 0, 7 -> -0.05, 9 -> +1/15
    assert isinstance(found, Concentration) and found.strings == 3
    assert found.mean == pytest.approx(0.005555555555555554, abs=1e-15)
    assert found.standard_error == pytest.approx(0.03379312516832347, abs=1e-15)
    assert found.readout == pytest.approx(0.5333333333333333, abs=1e-15)  # strings 0.6, 0.6, 0.4
    assert found.target == pytest.approx(0.5277777777777778, abs=1e-15)  # strings 0.6, 0.65, 1/3
    # read-outs are never clipped: string 7 becomes +0.2
    raw = concentration(four_rows([[1.2, -0.1, -0.1], *FOUR_READOUTS[1:]]))
    assert raw.mean == pytest.approx(4 / 45, abs=1e-15)


def test_concentration_needs_two_test_strings():
    with pytest.raises(ValueError):
        concentration(dataclasses.replace(four_rows(), test_strings=np.full(4, 7)))


def test_attenuation():
    value = attenuation(four_rows(), CENTRE)
    assert type(value) is float and value == pytest.approx(0.84375, abs=1e-15)  # 0.405 / 0.48
    shrunk = CENTRE + 0.9 * (np.array(FOUR_TARGETS) - CENTRE)
    assert attenuation(four_rows(shrunk), CENTRE) == pytest.approx(0.9, abs=1e-15)
    with pytest.raises(ValueError):  # a centre of another shape
        attenuation(four_rows(), CENTRE[:2])
    with pytest.raises(ValueError):  # targets with no spread around the centre
        attenuation(dataclasses.replace(four_rows(), test_targets=np.tile(CENTRE, (4, 1))), CENTRE)


def test_off_simplex_counts_rows_with_a_negative_read_out():
    readouts = [[-0.1, 0.6, 0.5], [0.2, 0.3, 0.5], [1.1, -0.05, -0.05], [0.0, 0.5, 0.5]]
    assert off_simplex(four_rows(readouts)) == 0.5  # a coordinate of exactly 0 is on the simplex
    assert off_simplex(four_rows()) == 0.0


def two_probes():
    """Two probes over layers a, b and c, chosen at b and at c on validation R²."""
    first = hand_probe(
        [0, 1], FOUR_TARGETS[:2], FOUR_READOUTS[:2], validation_r2=(0.5, 0.9, 0.8), layer_index=1
    )
    second = hand_probe(
        [0, 1], FOUR_TARGETS[:2], FOUR_READOUTS[:2], validation_r2=(0.6, 0.7, 0.75), layer_index=2
    )
    return [first, second]


def test_single_layer_cost_takes_the_layer_whose_largest_cost_is_smallest():
    cost = single_layer_cost(two_probes())
    # costs: a (0.4, 0.15), b (0.0, 0.05), c (0.1, 0.0)
    assert isinstance(cost, LayerCost) and cost.layer == "b"
    assert cost.largest == pytest.approx(0.05, abs=1e-15)
    assert cost.mean == pytest.approx(0.025, abs=1e-15)
    misleading = [
        dataclasses.replace(probe, test_r2_by_layer=np.array([1.0, 0.0, 0.0]))
        for probe in two_probes()
    ]
    assert single_layer_cost(misleading) == cost  # test R² never enters the choice
    tied = hand_probe([0, 1], FOUR_TARGETS[:2], FOUR_READOUTS[:2], validation_r2=(0.9, 0.9, 0.5))
    assert single_layer_cost([tied]) == LayerCost("a", 0.0, 0.0)  # a and b tie: the earlier


def test_single_layer_cost_refusals():
    with pytest.raises(ValueError):
        single_layer_cost([])
    first, second = two_probes()
    with pytest.raises(ValueError):  # probes over other layers
        single_layer_cost([first, dataclasses.replace(second, layers=("x", "y", "z"))])


def test_concentrations_and_layer_costs_load_back(tmp_path):
    assert {Concentration, LayerCost} <= set(SAVEABLE_STATISTICS)
    found, cost = concentration(four_rows()), single_layer_cost(two_probes())
    save("readouts", "small-masked", "suffix_6", root=tmp_path, concentration=found, cost=cost)
    loaded = load("readouts", "small-masked", "suffix_6", root=tmp_path)
    assert loaded["concentration"] == found and loaded["cost"] == cost


def grid_cell(scale, validation_r2, test_r2, copies=1):
    """A cell over layers a and b, chosen at b, whose read-outs lie at scale times the targets'
    offsets from the centre: at scale 1.05 the read-out of the corner (1, 0, 0) falls below 0."""
    targets = np.tile(
        [[1.0, 0.0, 0.0], [0.5, 0.3, 0.2], [0.2, 0.2, 0.6], [1 / 3, 1 / 3, 1 / 3]], (copies, 1)
    )
    readouts = CENTRE + scale * (targets - CENTRE)
    probe = hand_probe(
        np.arange(len(targets)), targets, readouts, validation_r2=validation_r2, layer_index=1
    )
    return dataclasses.replace(probe, test_r2=test_r2)


def test_the_validation_test_gap_is_taken_at_the_chosen_layer_with_its_sign():
    # validation R² 0.98 at the chosen layer b against test R² 0.97; layer a's 0.99 is not read
    found = validation_test_gap(grid_cell(0.9, (0.99, 0.98), 0.97))
    assert type(found) is float and found == pytest.approx(0.01, abs=1e-12)
    # 0.9664 against 0.97: the sign is kept, so the gap is not 0.0036
    assert validation_test_gap(grid_cell(0.9, (0.5, 0.9664), 0.97)) == pytest.approx(
        -0.0036, abs=1e-12
    )


def test_a_grid_summary_gathers_its_cells():
    first, second = grid_cell(1.05, (0.5, 0.9704), 0.97), grid_cell(0.9, (0.6, 0.9864), 0.99)
    found = grid_summary([first, second], [np.array([-0.24, -0.23]), np.array([-0.17])], CENTRE)
    assert type(found) is GridSummary and found.cells == 2
    # every number a Python float and the count an int, never a numpy scalar
    types = {field.name: type(getattr(found, field.name)) for field in dataclasses.fields(found)}
    assert types == {**dict.fromkeys(types, float), "cells": int, "layer_cost": LayerCost}
    assert (found.r2_low, found.r2_high, found.shuffled_high) == (0.97, 0.99, -0.17)
    # with their signs the gaps are 0.0004 and -0.0036, whose median is -0.0016 and largest 0.0004
    assert found.gap_median == pytest.approx(0.002, abs=1e-12)
    assert found.gap_high == pytest.approx(0.0036, abs=1e-12)
    assert found.attenuation_low == pytest.approx(0.9, abs=1e-12)
    assert found.attenuation_high == pytest.approx(1.05, abs=1e-12)
    # one of four rows, and none of four
    assert (found.off_simplex_pooled, found.off_simplex_high) == (0.125, 0.25)
    assert found.layer_cost == single_layer_cost([first, second]) == LayerCost("b", 0.0, 0.0)
    assert GridSummary not in SAVEABLE_STATISTICS  # no experiment saves one


@pytest.mark.parametrize("first", [True, False], ids=["nan-cell-first", "nan-cell-second"])
def test_a_cell_that_is_not_a_number_shows_in_the_summary_in_either_order(first):
    good = grid_cell(0.9, (0.6, 0.98), 0.98)
    # read-outs that are not numbers, as a cell of a model computing in bfloat16 could give
    bad = grid_cell(0.9, (0.6, 0.98), math.nan)
    bad = dataclasses.replace(bad, test_readouts=np.full_like(bad.test_readouts, math.nan))
    cells, shuffled = [bad, good], [np.array([math.nan, -0.1]), np.array([-0.2])]
    if not first:
        cells, shuffled = cells[::-1], shuffled[::-1]
    found = grid_summary(cells, shuffled, CENTRE)
    taken_over_cells = (
        "r2_low",
        "r2_high",
        "shuffled_high",
        "gap_median",
        "gap_high",
        "attenuation_low",
        "attenuation_high",
    )
    assert [name for name in taken_over_cells if not math.isnan(getattr(found, name))] == []
    assert all(type(getattr(found, name)) is float for name in taken_over_cells)


def test_the_share_off_the_simplex_is_pooled_over_rows():
    # one row of 4 and none of 12: 1/16, each row counted once; the cells' mean share is 1/8
    cells = [grid_cell(1.05, (0.5, 0.97), 0.97), grid_cell(0.9, (0.6, 0.98), 0.98, copies=3)]
    found = grid_summary(cells, [np.array([-0.1]), np.array([-0.2])], CENTRE)
    assert (found.off_simplex_pooled, found.off_simplex_high) == (0.0625, 0.25)


def test_grid_summary_refusals():
    cell = grid_cell(0.9, (0.6, 0.98), 0.98)
    # each refusal is known by its message, so a ValueError raised for another reason fails
    with pytest.raises(ValueError, match="a grid summary needs at least one cell"):  # no cell
        grid_summary([], [], CENTRE)
    # a shuffled control missing
    with pytest.raises(ValueError, match="shuffled has length 1, but there are 2 cells"):
        grid_summary([cell, cell], [np.array([-0.1])], CENTRE)
    # a cell with no shuffled refit
    with pytest.raises(ValueError, match="cell 0 has no shuffled refit"):
        grid_summary([cell], [np.array([])], CENTRE)
    # probes whose layers differ, which single_layer_cost refuses
    with pytest.raises(ValueError, match="the probes' layers differ"):
        grid_summary(
            [cell, dataclasses.replace(cell, layers=("x", "y"))], [np.array([-0.1])] * 2, CENTRE
        )
    # a centre of another shape, which attenuation refuses
    with pytest.raises(ValueError, match=r"centre must have shape \(3,\), not \(2,\)"):
        grid_summary([cell], [np.array([-0.1])], CENTRE[:2])


LOG_2 = math.log(2)


def masked_case():
    """Four strings of two symbols: strings 0 and 1 hide one symbol, strings 2 and 3 both."""
    strings = np.array([[0, 1], [1, 1], [0, 0], [1, 0]], dtype=np.int8)
    positions = Positions([0, 1, 2, 2, 3, 3], [1, 0, 0, 1, 0, 1], strings=4)
    model = np.log([[0.5, 0.5], [0.75, 0.25], [0.5, 0.5], [0.25, 0.75], [0.5, 0.5], [0.5, 0.5]])
    return model, np.full((6, 2), 0.5), strings, positions


def next_token_case():
    """Three strings of two symbols, each read at both symbols."""
    strings = np.array([[0, 1], [1, 0], [0, 0]], dtype=np.int8)
    positions = Positions([0, 0, 1, 1, 2, 2], [0, 1, 0, 1, 0, 1], strings=3)
    model = np.log([[0.5, 0.5], [0.75, 0.25], [0.5, 0.5], [0.5, 0.5], [0.25, 0.75], [0.25, 0.75]])
    return model, np.full((6, 2), 0.5), strings, positions


def test_the_masked_loss_gap_averages_within_strings_then_within_counts():
    gap = masked_loss_gap(*masked_case())
    # excess per string: 0 and ln 2 at one hidden symbol; ln 2 / 2 and 0 at two
    assert isinstance(gap, LossGap) and (gap.strings, gap.stratum_sizes) == (4, (1, 2))
    assert gap.stratum_gaps == pytest.approx((LOG_2 / 2, LOG_2 / 4), abs=1e-15)
    # pooled over the six rows it would be ln 2 / 3
    assert gap.gap == pytest.approx(3 * LOG_2 / 8, abs=1e-15)
    assert gap.standard_error == pytest.approx(LOG_2 * math.sqrt(5) / 8, abs=1e-15)
    assert gap.model_loss == pytest.approx(11 * LOG_2 / 8, abs=1e-15)
    assert gap.optimal_loss == pytest.approx(LOG_2, abs=1e-15)
    assert gap.relative == pytest.approx(0.375, abs=1e-15)


def test_the_next_token_loss_gap():
    gap = next_token_loss_gap(*next_token_case())
    # excess per string: ln 2 / 2, 0 and ln 2
    assert (gap.strings, gap.stratum_sizes) == (3, (2,))
    assert gap.gap == pytest.approx(LOG_2 / 2, abs=1e-15)
    assert gap.stratum_gaps == pytest.approx((LOG_2 / 2,), abs=1e-15)
    assert gap.standard_error == pytest.approx(LOG_2 / math.sqrt(12), abs=1e-15)
    assert gap.model_loss == pytest.approx(1.5 * LOG_2, abs=1e-15)
    assert gap.optimal_loss == pytest.approx(LOG_2, abs=1e-15)


def test_the_masked_loss_gap_needs_every_hidden_count_with_two_strings():
    model, optimal, strings, positions = masked_case()
    three = Positions(positions.string[:4], positions.symbol[:4], strings=3)
    with pytest.raises(ValueError):  # without string 3, one string hides two symbols
        masked_loss_gap(model[:4], optimal[:4], strings[:3], three)
    longer = np.hstack([strings, np.zeros((4, 1), dtype=np.int8)])
    with pytest.raises(ValueError):  # T = 3, but no string hides three symbols
        masked_loss_gap(model, optimal, longer, positions)


def test_the_masked_loss_gap_refuses_hidden_symbols_the_model_could_not_read():
    model, optimal, strings, positions = masked_case()
    # a string whose hidden symbol was dropped would count in a smaller stratum
    dropped = Positions(positions.string, positions.symbol, strings=4, dropped=1)
    with pytest.raises(ValueError, match="could not read 1 of the hidden symbols"):
        masked_loss_gap(model, optimal, strings, dropped)


def test_the_next_token_loss_gap_needs_one_stratum_of_two_strings():
    strings = np.array([[0, 1], [1, 0], [0, 0], [1, 1]], dtype=np.int8)
    two_strata = Positions([0, 0, 1, 1, 2, 3], [0, 1, 0, 1, 1, 1], strings=4)
    half = np.full((6, 2), 0.5)
    with pytest.raises(ValueError):  # strings read at two symbols and at one
        next_token_loss_gap(np.log(half), half, strings, two_strata)
    # the masked design takes these strata
    assert masked_loss_gap(np.log(half), half, strings, two_strata).gap == 0.0
    with pytest.raises(ValueError):  # one string
        next_token_loss_gap(
            np.log(half[:2]), half[:2], strings[:1], Positions([0, 0], [0, 1], strings=1)
        )


@pytest.mark.parametrize(
    ("function", "case"),
    [
        pytest.param(masked_loss_gap, masked_case, id="masked"),
        pytest.param(next_token_loss_gap, next_token_case, id="next-token"),
    ],
)
def test_loss_gap_input_refusals(function, case):
    model, optimal, strings, positions = case()
    function(model, optimal, strings, positions)  # the case itself is taken
    with pytest.raises(ValueError):  # a column more in the model than in the optimum
        function(np.hstack([model, model[:, :1]]), optimal, strings, positions)
    with pytest.raises(ValueError):  # a row fewer than there are positions
        function(model[:5], optimal[:5], strings, positions)
    first_before = Positions(
        positions.string, np.r_[-1, positions.symbol[1:]], strings=positions.strings
    )
    with pytest.raises(ValueError):  # symbol -1 has no symbol
        function(model, optimal, strings, first_before)
    one_more = Positions(positions.string, positions.symbol, strings=positions.strings + 1)
    with pytest.raises(ValueError):  # positions made for another number of strings
        function(model, optimal, strings, one_more)
    with pytest.raises(ValueError):  # strings that are not integers
        function(model, optimal, strings.astype(float), positions)
    beyond = Positions(
        positions.string, np.r_[strings.shape[1], positions.symbol[1:]], strings=positions.strings
    )
    with pytest.raises(ValueError):  # a symbol beyond the last
        function(model, optimal, strings, beyond)
    unknown = strings.copy()
    unknown[positions.string[0], positions.symbol[0]] = 2
    with pytest.raises(ValueError):  # an observed symbol with no column: the arrays have two
        function(model, optimal, unknown, positions)
    for value in (np.nan, -np.inf):
        broken = model.copy()
        broken[0, 0] = value
        with pytest.raises(ValueError):  # a model log-probability that is not finite
            function(broken, optimal, strings, positions)
    impossible = optimal.copy()
    impossible[0, strings[positions.string[0], positions.symbol[0]]] = 0.0
    with pytest.raises(ValueError):  # the optimum rules out a symbol that was observed
        function(model, impossible, strings, positions)


def test_an_optimum_of_zero_is_taken_at_a_symbol_not_observed():
    model, _, strings, positions = next_token_case()
    observed = strings[positions.string, positions.symbol]
    certain = np.zeros((6, 2))
    certain[np.arange(6), observed] = 1.0  # as zero_one_random's optimum often is
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no logarithm of 0 is taken
        gap = next_token_loss_gap(model, certain, strings, positions)
    assert gap.optimal_loss == 0.0 and gap.gap == gap.model_loss
    # a share of an optimal loss of 0 is undefined
    assert math.isnan(gap.relative)


def stratified_mess3():
    """24 mess3 strings of 8 symbols, with the optimum of each objective at its positions.

    Next-token: every symbol of every string. Masked: 3 strings for each hidden count 1 .. 8.
    """
    process = mess3()
    strings = process.sample(24, 8, seed=5)
    every = every_position(24, 8, start=False)
    next_symbol = next_symbol_probabilities(process, strings, hide_nothing(strings), at=every)
    hidden = hide_each_count(strings, seed=1)
    at = hidden_positions(hidden)
    posterior = symbol_posteriors(process, strings, hidden, at=at)
    return strings, (every, next_symbol), (at, posterior)


def test_a_model_that_is_the_optimum_has_no_gap():
    strings, (every, next_symbol), (at, posterior) = stratified_mess3()
    gap = next_token_loss_gap(np.log(next_symbol), next_symbol, strings, every)
    assert (gap.gap, gap.standard_error, gap.stratum_sizes) == (0.0, 0.0, (8,))
    gap = masked_loss_gap(np.log(posterior), posterior, strings, at)
    assert (gap.gap, gap.standard_error, gap.stratum_sizes) == (0.0, 0.0, tuple(range(1, 9)))


def test_a_uniform_model_over_five_tokens_scores_log_5():
    strings, (every, next_symbol), (at, posterior) = stratified_mess3()
    # the start and mask tokens keep their share: the probabilities are never renormalised
    uniform = np.full((len(every), 3), -math.log(5))
    found = next_token_loss_gap(uniform, next_symbol, strings, every)
    assert found.model_loss == pytest.approx(math.log(5), abs=1e-15)
    uniform = np.full((len(at), 3), -math.log(5))
    found = masked_loss_gap(uniform, posterior, strings, at)
    assert found.model_loss == pytest.approx(math.log(5), abs=1e-15)


def test_loss_gaps_load_back(tmp_path):
    assert LossGap in SAVEABLE_STATISTICS
    gap = masked_loss_gap(*masked_case())
    save("loss_gap", "small-masked", "masked", root=tmp_path, gap=gap)
    loaded = load("loss_gap", "small-masked", "masked", root=tmp_path)["gap"]
    assert loaded == gap and type(loaded.stratum_sizes) is tuple and loaded.relative == gap.relative


# The share of the way an edit moves the output

BEFORE = np.array([[0.5, 0.3, 0.2], [0.2, 0.2, 0.6]])
TARGET = np.array([[0.7, 0.2, 0.1], [0.2, 0.6, 0.2]])


def test_the_share_moved_pools_over_strings():
    # half the way on the first string (its way 0.06 squared), all of it on the second (0.32)
    after = np.array([[0.6, 0.25, 0.15], [0.2, 0.6, 0.2]])
    found = share_moved(BEFORE, after, TARGET)
    assert type(found) is ShareMoved and found.strings == 2
    # (0.03 + 0.32) / (0.06 + 0.32), pooled; the mean of the two shares would be 0.75
    assert found.share == pytest.approx(35 / 38, abs=1e-15)
    # sqrt(2 * 2 * (0.96 / 38)**2) / 0.38
    assert found.standard_error == pytest.approx(48 / 361, abs=1e-15)


def test_the_share_moved_at_its_ends():
    assert share_moved(BEFORE, BEFORE, TARGET) == ShareMoved(0.0, 0.0, 2)
    assert share_moved(BEFORE, TARGET, TARGET) == ShareMoved(1.0, 0.0, 2)
    away = share_moved(BEFORE, 2 * BEFORE - TARGET, TARGET)
    assert away.share == pytest.approx(-1.0, abs=1e-15) and away.standard_error == pytest.approx(
        0.0, abs=1e-15
    )
    across = np.array([[0.0, 1.0, -1.0], [2.0, -1.0, -1.0]])  # at right angles to each way
    assert share_moved(BEFORE, BEFORE + 0.01 * across, TARGET).share == pytest.approx(
        0.0, abs=1e-15
    )


def test_share_moved_refusals():
    with pytest.raises(ValueError, match="one shape"):
        share_moved(BEFORE, BEFORE[:, :2], TARGET)
    with pytest.raises(ValueError, match="two axes"):
        share_moved(BEFORE[0], BEFORE[0], TARGET[0])
    with pytest.raises(ValueError, match="at least two rows"):
        share_moved(BEFORE[:1], BEFORE[:1], TARGET[:1])
    with pytest.raises(ValueError, match="not above 0"):
        share_moved(BEFORE, TARGET, BEFORE)


def test_a_share_moved_loads_back(tmp_path):
    assert ShareMoved in SAVEABLE_STATISTICS
    found = share_moved(BEFORE, np.array([[0.6, 0.25, 0.15], [0.2, 0.6, 0.2]]), TARGET)
    save("steering", "small-masked", "one_hidden", root=tmp_path, at_chosen_layer=found)
    assert load("steering", "small-masked", "one_hidden", root=tmp_path)["at_chosen_layer"] == found


FADE_LAYERS = ("layer_0", "layer_7", "final_norm")


def fading(test_r2_by_layer, layer="layer_7", kind="affine"):
    """A probe over FADE_LAYERS with these test R², its layer chosen on validation rows at layer."""
    index = FADE_LAYERS.index(layer)
    validation_r2 = tuple(1.0 if k == index else 0.0 for k in range(3))
    probe = hand_probe(
        [0, 1], FOUR_TARGETS[:2], FOUR_READOUTS[:2], validation_r2=validation_r2, layer_index=index
    )
    return dataclasses.replace(
        probe,
        kind=kind,
        layers=FADE_LAYERS,
        layer=layer,
        test_r2=test_r2_by_layer[index],
        test_r2_by_layer=np.array(test_r2_by_layer),
    )


AFFINE_FADE = fading((-0.0001, 0.97, 0.82))
LOG_FADE = fading((-0.0008, 0.99, 0.91), kind="log-coordinate")


def test_the_fade_starts_at_the_layer_chosen_on_validation_rows():
    found = fade(AFFINE_FADE)
    assert (found.layer, found.at_layer, found.last, found.at_last) == (
        "layer_7",
        0.97,
        "final_norm",
        0.82,
    )
    assert found.fall == pytest.approx(0.15, abs=1e-15)  # 0.97 - 0.82
    assert all(type(value) is float for value in (found.at_layer, found.at_last, found.fall))
    # the test R² is highest at layer_0, but validation chose layer_7: the fall is 0.15, not 0.17
    assert fade(fading((0.99, 0.97, 0.82))).fall == pytest.approx(0.15, abs=1e-15)
    # chosen at the last layer: no fall; and any kind of read-out has a fade
    assert fade(fading((0.1, 0.9, 0.95), layer="final_norm", kind="nonlinear")) == Fade(
        "final_norm", 0.95, "final_norm", 0.95, 0.0
    )
    assert Fade not in SAVEABLE_STATISTICS  # no experiment saves one


def test_the_recovered_share_takes_each_fall_from_its_own_chosen_layer():
    # 1 - (0.99 - 0.91) / (0.97 - 0.82) = 1 - 0.08 / 0.15 = 7/15; (0.91 - 0.82) / 0.15, the share
    # of the gap at the last layer, would be 0.6
    assert recovered_share(AFFINE_FADE, LOG_FADE) == pytest.approx(7 / 15, abs=1e-12)
    # chosen at layer_0, the other read-out falls 0.95 - 0.92 = 0.03, so 1 - 0.03 / 0.15 = 0.8;
    # from layer_7, the affine one's chosen layer, it would fall 0.99 - 0.92 and give 8/15
    early = fading((0.95, 0.99, 0.92), layer="layer_0", kind="nonlinear")
    assert recovered_share(AFFINE_FADE, early) == pytest.approx(0.8, abs=1e-12)
    assert recovered_share(AFFINE_FADE, AFFINE_FADE) == 0.0  # it falls as far: nothing recovered
    # chosen at the last layer, the other read-out does not fall: all is recovered
    assert recovered_share(AFFINE_FADE, fading((0.1, 0.9, 0.95), layer="final_norm")) == 1.0


@pytest.mark.parametrize(
    ("affine", "other"),
    [
        pytest.param(LOG_FADE, AFFINE_FADE, id="first-not-affine"),
        pytest.param(
            AFFINE_FADE,
            dataclasses.replace(LOG_FADE, layers=("layer_0", "layer_8", "final_norm")),
            id="other-layers",
        ),
        pytest.param(
            AFFINE_FADE,
            dataclasses.replace(LOG_FADE, test_strings=np.array([0, 2])),
            id="other-test-strings",
        ),
        pytest.param(
            AFFINE_FADE,
            dataclasses.replace(LOG_FADE, test_symbols=np.array([0, 5])),
            id="other-test-symbols",
        ),
        pytest.param(
            fading((0.1, 0.9, 0.95), layer="final_norm"), LOG_FADE, id="affine-does-not-fall"
        ),
        pytest.param(fading((0.1, 0.8, 0.9)), LOG_FADE, id="affine-rises"),
    ],
)
def test_recovered_share_refusals(affine, other):
    with pytest.raises(ValueError):
        recovered_share(affine, other)
