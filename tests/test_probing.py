import dataclasses
import subprocess
import sys
import tracemalloc
from pathlib import Path

import numpy as np
import pytest

from belief_state_geometry import probing
from belief_state_geometry.beliefs import Positions, hidden_positions, two_sided_beliefs
from belief_state_geometry.masking import hide_nothing, hide_scattered
from belief_state_geometry.models import Activations, load_model
from belief_state_geometry.probing import (
    CONSTANT_CUTOFF,
    EDIT_CUTOFF,
    SPREAD_CUTOFF,
    TEST,
    TRAIN,
    VALIDATION,
    apply_probe,
    fit_affine,
    fit_probe,
    log_coordinates,
    shuffled_control,
    smallest_edit,
    softmax,
    split_strings,
)
from belief_state_geometry.processes import generator, mess3
from belief_state_geometry.statistics import r_squared

LAYERS = ("constant", "belief", "noise")


def synthetic(seed=20261210, strings=600, mixing=None):
    """Four rows per string. Layer 0 is constant, layer 1 a noisy map of the targets, 2 noise."""
    rng = np.random.default_rng(seed)
    rows = 4 * strings
    targets = rng.dirichlet(np.ones(3), size=rows)
    if mixing is None:
        mixing = rng.normal(size=(3, 6))
    layers = [
        np.full((rows, 6), 0.25, dtype=np.float32),
        (targets @ mixing + 0.05 * rng.normal(size=(rows, 6))).astype(np.float32),
        rng.normal(size=(rows, 6)).astype(np.float32),
    ]
    positions = Positions(
        np.repeat(np.arange(strings), 4), np.tile(np.arange(4) - 1, strings), strings=strings
    )
    return Activations(LAYERS, layers), targets, positions, mixing


def parts(positions, seed=2):
    """The row numbers of each part, by the split rule."""
    part = split_strings(positions.strings, seed)[positions.string]
    return [np.flatnonzero(part == p) for p in (TRAIN, VALIDATION, TEST)]


def planted(noise=0.01):
    rng = np.random.default_rng(12345)
    weights = rng.normal(size=(20, 3))
    intercept = rng.normal(size=3)
    x = rng.normal(size=(2_000, 20)) + 3.0
    fresh = rng.normal(size=(500, 20)) + 3.0
    y = x @ weights + intercept + noise * rng.normal(size=(2_000, 3))
    return x, y, fresh, weights, intercept


def lstsq_predict(x, y, *rows):
    solution = np.linalg.lstsq(np.hstack([x, np.ones((len(x), 1))]), y, rcond=None)[0]
    return [np.hstack([r, np.ones((len(r), 1))]) @ solution for r in rows]


def dependent(x):
    x = x.copy()
    x[:, 5] = x[:, 3]
    x[:, 7] = x[:, 1] + 2 * x[:, 2]
    return x


@pytest.fixture(scope="module")
def fitted():
    activations, targets, positions, mixing = synthetic()
    probe = fit_probe(activations, targets, positions, seed=2)
    return probe, activations, targets, positions, mixing


def with_row_counts(fitted, count):
    """The fitted condition cut to count[i] rows for string i: symbols -1 .. count[i] - 2."""
    _, activations, targets, positions, _ = fitted
    keep = positions.symbol + 1 < count[positions.string]
    cut = Positions(positions.string[keep], positions.symbol[keep], strings=positions.strings)
    return Activations(LAYERS, [layer[keep] for layer in activations]), targets[keep], cut


# The split


def test_split_follows_one_uniform_per_string():
    u = generator(2, "split").random(20)
    expected = np.where(u < 0.6, TRAIN, np.where(u < 0.8, VALIDATION, TEST))
    split = split_strings(20, 2)
    assert split.dtype == np.int8 and split.tolist() == expected.tolist()
    assert (TRAIN, VALIDATION, TEST) == (0, 1, 2)


def test_split_depends_on_string_index_and_seed_only():
    long = split_strings(35_000, 2)
    assert np.array_equal(split_strings(1_500, 2), long[:1_500])
    assert np.array_equal(split_strings(1_500, (2,)), long[:1_500])
    assert not np.array_equal(split_strings(1_500, 3), long[:1_500])
    assert split_strings(0, 2).shape == (0,)


def test_split_proportions():
    for count in (35_000, 1_500):
        observed = np.bincount(split_strings(count, 2), minlength=3)
        expected = count * np.array([0.6, 0.2, 0.2])
        spread = np.sqrt(count * np.array([0.6 * 0.4, 0.2 * 0.8, 0.2 * 0.8]))
        assert (np.abs(observed - expected) < 4 * spread).all()


def test_split_refuses_a_negative_count():
    with pytest.raises(ValueError):
        split_strings(-1, 2)


# The linear fit


def test_the_cut_offs():
    assert (SPREAD_CUTOFF, CONSTANT_CUTOFF) == (1e-10, 1e-6)


def test_fit_affine_recovers_a_planted_map():
    x, _, _, weights, intercept = planted()
    fitted_weights, fitted_intercept = fit_affine(x, x @ weights + intercept)
    assert fitted_weights.dtype == np.float64 and fitted_weights.shape == (20, 3)
    assert fitted_intercept.shape == (3,)
    assert np.abs(fitted_weights - weights).max() <= 1e-12  # measured 3.2e-15
    assert np.abs(fitted_intercept - intercept).max() <= 1e-12  # measured 5.0e-14


@pytest.mark.parametrize("case", ["full rank", "columns scaled 1 to 1e-4", "rank deficient"])
def test_fit_affine_agrees_with_least_squares_where_that_is_sound(case):
    x, y, fresh, _, _ = planted()
    if case == "columns scaled 1 to 1e-4":
        scale = np.logspace(0, -4, 20)
        x, fresh = x * scale, fresh * scale
    if case == "rank deficient":
        x, fresh = dependent(x), dependent(fresh)
    weights, intercept = fit_affine(x, y)
    on_train, on_fresh = lstsq_predict(x, y, x, fresh)
    assert np.abs(x @ weights + intercept - on_train).max() <= 1e-10  # measured <= 3.4e-13
    assert np.abs(fresh @ weights + intercept - on_fresh).max() <= 1e-10


def test_a_constant_column_gets_zero_weight():
    x, y, fresh, _, _ = planted()
    x[:, 4] = 0.7
    held = fresh.copy()
    held[:, 4] = 0.7
    weights, intercept = fit_affine(x, y)
    assert (weights[4] == 0).all()
    [expected] = lstsq_predict(x, y, held)
    np.testing.assert_allclose(held @ weights + intercept, expected, rtol=0, atol=1e-10)
    # where that column varies, the fit still ignores it (least squares moves by up to 10)
    assert np.array_equal(fresh @ weights + intercept, held @ weights + intercept)


def test_a_column_with_rounding_level_spread_counts_as_constant():
    x, y, _, _, _ = planted()
    x[:, 4] = 0.7 + 1e-12 * np.random.default_rng(1).normal(size=2_000)
    weights, intercept = fit_affine(x, y)
    assert (weights[4] == 0).all()
    [expected] = lstsq_predict(x, y, x)
    np.testing.assert_allclose(x @ weights + intercept, expected, rtol=0, atol=1e-10)


def test_rows_that_are_all_equal_read_out_the_training_mean():
    _, y, fresh, _, _ = planted()
    weights, intercept = fit_affine(np.full((2_000, 20), 0.1), y)
    assert (weights == 0).all()
    assert np.array_equal(intercept, y.mean(axis=0))
    assert np.array_equal(fresh @ weights + intercept, np.tile(intercept, (500, 1)))


def test_the_layer_norm_rounding_direction_is_dropped():
    # Features after a float32 LayerNorm satisfy one linear identity, up to rounding.
    rng = np.random.default_rng(12345)
    z = rng.normal(size=(2_000, 64)).astype(np.float32)
    z = z * rng.uniform(0.5, 2, 64).astype(np.float32)
    gain = rng.uniform(0.5, 1.5, 64).astype(np.float32)
    bias = (rng.normal(size=64) * 0.1).astype(np.float32)
    centred = z - z.mean(axis=1, keepdims=True)
    variance = (centred**2).mean(axis=1, keepdims=True)
    x = (centred / np.sqrt(variance + np.float32(1e-5)) * gain + bias).astype(np.float32)
    y = x.astype(np.float64) @ rng.normal(size=(64, 3)) * 0.1 + 0.05 * rng.normal(size=(2_000, 3))
    weights, _ = fit_affine(x, y)
    assert np.abs(weights).max() < 10  # measured 0.31; least squares keeps the direction: 4.4e3


def test_an_underdetermined_fit_interpolates_the_training_rows():
    rng = np.random.default_rng(7)
    x, y = rng.normal(size=(50, 100)), rng.normal(size=(50, 3))
    weights, intercept = fit_affine(x, y)
    np.testing.assert_allclose(x @ weights + intercept, y, rtol=0, atol=1e-10)


def test_fit_affine_refusals():
    x, y, _, _, _ = planted()
    with pytest.raises(ValueError):
        fit_affine(x[:-1], y)
    with pytest.raises(ValueError):
        fit_affine(x, y[:, 0])
    broken = x.copy()
    broken[3, 4] = np.inf
    with pytest.raises(ValueError):
        fit_affine(broken, y)


# The probe


def test_fit_probe_record(fitted):
    probe, activations, targets, positions, _ = fitted
    train, validation, test = parts(positions)
    assert (probe.kind, probe.seed, probe.layers) == ("affine", 2, LAYERS)
    assert probe.row_counts == (len(train), len(validation), len(test))
    assert probe.string_counts == tuple(np.bincount(split_strings(600, 2), minlength=3).tolist())
    assert probe.row_counts == tuple(4 * count for count in probe.string_counts)
    assert probe.test_rows.dtype == np.int64 and np.array_equal(probe.test_rows, test)
    assert np.array_equal(probe.test_strings, positions.string[test])
    assert np.array_equal(probe.test_symbols, positions.symbol[test])
    assert probe.test_targets.dtype == np.float64
    assert np.array_equal(probe.test_targets, targets[test])
    np.testing.assert_allclose(probe.baseline, targets[train].mean(axis=0), rtol=0, atol=1e-15)
    assert probe.weights.shape == (3, 6, 3) and probe.intercepts.shape == (3, 3)
    assert probe.validation_r2.shape == probe.test_r2_by_layer.shape == (3,)
    assert type(probe.test_r2) is float and type(probe.layer_index) is int
    assert probe.test_r2 == probe.test_r2_by_layer[probe.layer_index]
    expected = probe.predict(activations[probe.layer_index][test])
    np.testing.assert_allclose(probe.test_readouts, expected, rtol=0, atol=1e-12)


def test_fit_probe_chooses_the_layer_on_validation_rows(fitted):
    probe, activations, targets, positions, _ = fitted
    assert (probe.layer, probe.layer_index) == ("belief", 1)
    assert probe.validation_r2[1] > 0.98 and probe.test_r2 > 0.98
    assert abs(probe.validation_r2[2]) < 0.03
    train, validation, test = parts(positions)
    for index in (1, 2):  # the same scores as least squares, where least squares is sound
        x = activations[index].astype(np.float64)
        on_validation, on_test = lstsq_predict(x[train], targets[train], x[validation], x[test])
        expected = r_squared(targets[validation], on_validation, probe.baseline)
        assert probe.validation_r2[index] == pytest.approx(expected, abs=1e-9)
        expected = r_squared(targets[test], on_test, probe.baseline)
        assert probe.test_r2_by_layer[index] == pytest.approx(expected, abs=1e-9)


def test_a_layer_whose_rows_are_all_equal_reads_out_the_mean_and_is_not_chosen(fitted):
    probe = fitted[0]
    assert probe.validation_r2[0] == 0.0 and probe.test_r2_by_layer[0] == 0.0
    assert (probe.weights[0] == 0).all()
    assert np.array_equal(probe.intercepts[0], probe.baseline)
    assert probe.layer != "constant"


def test_noise_in_place_of_the_test_targets_changes_nothing_that_was_chosen(fitted):
    probe, activations, targets, positions, _ = fitted
    noisy = targets.copy()
    noise = np.random.default_rng(5).dirichlet(np.ones(3), size=len(probe.test_rows))
    noisy[probe.test_rows] = noise
    again = fit_probe(activations, noisy, positions, seed=2)
    assert again.layer == probe.layer
    assert np.array_equal(again.validation_r2, probe.validation_r2)
    assert np.array_equal(again.weights, probe.weights)
    assert np.array_equal(again.intercepts, probe.intercepts)
    assert np.array_equal(again.baseline, probe.baseline)
    assert again.test_r2 < 0  # the test rows were scored, never consulted


def test_ties_go_to_the_earliest_layer(fitted):
    _, activations, targets, positions, _ = fitted
    copies = Activations(("first", "second"), [activations[1], activations[1].copy()])
    assert fit_probe(copies, targets, positions, seed=2).layer == "first"


def test_strings_a_model_could_not_read_leave_the_others_in_their_part(fitted):
    probe, activations, targets, positions, _ = fitted
    keep = positions.string % 7 != 0  # a model that could read no position of every 7th string
    fewer = fit_probe(
        Activations(LAYERS, [layer[keep] for layer in activations]),
        targets[keep],
        Positions(positions.string[keep], positions.symbol[keep], strings=600),
        seed=2,
    )
    assert np.array_equal(fewer.test_strings, probe.test_strings[probe.test_strings % 7 != 0])


def test_fit_probe_refusals(fitted):
    _, activations, targets, positions, _ = fitted
    with pytest.raises(ValueError):  # targets are 2-D
        fit_probe(activations, targets[:, 0], positions, seed=2)
    with pytest.raises(ValueError):  # one target row per position
        fit_probe(activations, targets[:-1], positions, seed=2)
    broken = [layer.copy() for layer in activations]
    broken[2][0, 0] = np.nan
    with pytest.raises(ValueError):
        fit_probe(Activations(LAYERS, broken), targets, positions, seed=2)
    with pytest.raises(ValueError):  # rows must be grouped by string
        backwards = Positions(positions.string[::-1], positions.symbol[::-1], strings=600)
        fit_probe(activations, targets, backwards, seed=2)
    two = Positions(positions.string[:8], positions.symbol[:8], strings=2)
    first_rows = Activations(LAYERS, [layer[:8] for layer in activations])
    with pytest.raises(ValueError):  # two strings cannot fill three parts
        fit_probe(first_rows, targets[:8], two, seed=2)
    with pytest.raises(TypeError):  # layers need names
        fit_probe(list(activations), targets, positions, seed=2)
    with pytest.raises(ValueError):
        fit_probe(activations, targets, positions, "quadratic", seed=2)


def test_a_test_part_of_one_string_is_refused(fitted):
    part = split_strings(600, 2)
    count = np.where(part == TEST, 0, 4)  # test strings give no rows ...
    count[np.flatnonzero(part == TEST)[0]] = 4  # ... except the first
    activations, targets, positions = with_row_counts(fitted, count)
    message = "at least two test strings with rows are needed; the test part holds 1$"
    with pytest.raises(ValueError, match=message):
        fit_probe(activations, targets, positions, seed=2)


def test_predict_and_at_test_rows(fitted):
    probe, activations, _, _, _ = fitted
    x = activations[2][:5]
    expected = x.astype(np.float64) @ probe.weights[2] + probe.intercepts[2]
    np.testing.assert_allclose(probe.predict(x, "noise"), expected, rtol=0, atol=1e-12)
    rows = activations[1][:5]
    assert np.array_equal(probe.predict(rows), probe.predict(rows, "belief"))
    with pytest.raises(ValueError):
        probe.predict(x, "final_norm")
    column = np.arange(2_400.0)
    assert np.array_equal(probe.at_test_rows(column), probe.test_rows.astype(np.float64))
    with pytest.raises(ValueError):
        probe.at_test_rows(column[:-1])
    nonlinear = dataclasses.replace(probe, kind="nonlinear", weights=None, intercepts=None)
    with pytest.raises(ValueError):
        nonlinear.predict(x)


# The shuffled control and applying a probe elsewhere


def test_shuffled_control_refits_at_the_chosen_layer_on_whole_strings(fitted, monkeypatch):
    probe, activations, targets, positions, _ = fitted
    calls = []

    def recording(targets, predictions, baseline):
        calls.append((np.array(targets), np.array(baseline)))
        return r_squared(targets, predictions, baseline)

    monkeypatch.setattr(probing, "r_squared", recording)
    control = shuffled_control(probe, activations, targets, positions, seed=3)
    assert control.dtype == np.float64 and control.shape == (5,)
    # about -(d + 1) / (n_train - d - 1), -0.0047 here; a re-chosen layer would give 0 exactly
    assert ((-0.02 <= control) & (control <= 0.005)).all()
    assert len(calls) == 5
    blocks = sorted(block.tobytes() for block in probe.test_targets.reshape(-1, 4, 3))
    for permuted, baseline in calls:
        np.testing.assert_allclose(baseline, probe.baseline, rtol=0, atol=1e-14)
        assert sorted(block.tobytes() for block in permuted.reshape(-1, 4, 3)) == blocks
        assert not np.array_equal(permuted, probe.test_targets)


def test_shuffled_control_is_reproducible_and_refuses_another_condition(fitted):
    probe, activations, targets, positions, _ = fitted
    five = shuffled_control(probe, activations, targets, positions, seed=3)
    two = shuffled_control(probe, activations, targets, positions, seed=3, draws=2)
    assert np.array_equal(two, five[:2])
    other_seed = shuffled_control(probe, activations, targets, positions, seed=4, draws=2)
    assert not np.array_equal(two, other_seed)
    other, other_targets, other_positions, _ = synthetic(seed=1, strings=500)
    with pytest.raises(ValueError):
        shuffled_control(probe, other, other_targets, other_positions, seed=3)


def test_shuffled_control_with_unequal_rows_per_string(fitted, monkeypatch):
    part = split_strings(600, 2)
    lone_train, lone_test = np.flatnonzero(part == TRAIN)[0], np.flatnonzero(part == TEST)[0]
    count = np.where(np.arange(600) % 2 == 0, 4, 3)
    count[lone_train], count[lone_test] = 2, 1  # no other string of their part has that count
    activations, targets, positions = with_row_counts(fitted, count)
    probe = fit_probe(activations, targets, positions, seed=2)
    seen = {TRAIN: [], TEST: []}

    solve = probing._solve

    def recording_solve(decomposition, targets):
        seen[TRAIN].append(np.array(targets))
        return solve(decomposition, targets)

    def recording_score(targets, predictions, baseline):
        seen[TEST].append(np.array(targets))
        return r_squared(targets, predictions, baseline)

    monkeypatch.setattr(probing, "_solve", recording_solve)
    monkeypatch.setattr(probing, "r_squared", recording_score)
    shuffled_control(probe, activations, targets, positions, seed=3)
    assert len(seen[TRAIN]) == len(seen[TEST]) == 5
    for p, lone in ((TRAIN, lone_train), (TEST, lone_test)):
        rows = np.flatnonzero(part[positions.string] == p)
        moved = set()
        for permuted in seen[p]:
            changed = (permuted != targets[rows]).any(axis=1)
            moved |= set(positions.string[rows][changed].tolist())
        # every string with a partner of equal row count moves in some draw; the lone one stays
        assert moved == set(np.flatnonzero(part == p).tolist()) - {int(lone)}

    count = np.where(part == TEST, 0, 4)
    count[np.flatnonzero(part == TEST)[:5]] = [3, 3, 1, 2, 4]  # 6 of 13 test rows have a partner
    activations, targets, positions = with_row_counts(fitted, count)
    probe = fit_probe(activations, targets, positions, seed=2)
    with pytest.raises(ValueError, match="at least half"):
        shuffled_control(probe, activations, targets, positions, seed=3)


def test_apply_probe(fitted):
    probe, activations, targets, positions, mixing = fitted
    same = apply_probe(probe, activations, targets, positions)
    assert same.dtype == np.float64 and same.shape == (3,)
    np.testing.assert_allclose(same, probe.test_r2_by_layer, rtol=0, atol=1e-12)
    other, other_targets, other_positions, _ = synthetic(seed=1, mixing=mixing)
    assert apply_probe(probe, other, other_targets, other_positions)[1] > 0.98


def test_apply_probe_refusals(fitted):
    probe, activations, targets, positions, _ = fitted
    renamed = Activations(("a", "b", "c"), list(activations))
    with pytest.raises(ValueError):
        apply_probe(probe, renamed, targets, positions)
    narrow = Activations(LAYERS, [layer[:, :5].copy() for layer in activations])
    with pytest.raises(ValueError):
        apply_probe(probe, narrow, targets, positions)
    nonlinear = dataclasses.replace(probe, kind="nonlinear", weights=None, intercepts=None)
    with pytest.raises(ValueError):
        apply_probe(nonlinear, activations, targets, positions)


# Values that depend on the seed scheme, recorded once as a regression guard.
PINNED_SPLIT_COUNTS = {
    35000: [21082, 6951, 6967],
    1500: [932, 284, 284],
    600: [365, 124, 111],
}
PINNED_VALIDATION_R2 = [0.0, 0.9927191040818307, -0.00867291710278284]
PINNED_TEST_R2_BY_LAYER = [0.0, 0.9936648897446744, -0.00024362535829891563]
PINNED_BASELINE = [0.31823248520768005, 0.3494781709417136, 0.33228934385060666]
PINNED_ROW_COUNTS = (1460, 496, 444)
PINNED_STRING_COUNTS = (365, 124, 111)
PINNED_SHUFFLED = [
    -0.010343133408368566,
    -0.00414865497173289,
    -0.007491115265688464,
    -0.0011090741547570282,
    -0.0068547233691682585,
]


def test_seed_dependent_values_are_unchanged(fitted):
    probe, activations, targets, positions, _ = fitted
    counts = {
        n: np.bincount(split_strings(n, 2), minlength=3).tolist() for n in PINNED_SPLIT_COUNTS
    }
    assert counts == PINNED_SPLIT_COUNTS
    assert (probe.row_counts, probe.string_counts) == (PINNED_ROW_COUNTS, PINNED_STRING_COUNTS)
    control = shuffled_control(probe, activations, targets, positions, seed=3)
    for value, pinned in [
        (probe.validation_r2, PINNED_VALIDATION_R2),
        (probe.test_r2_by_layer, PINNED_TEST_R2_BY_LAYER),
        (probe.baseline, PINNED_BASELINE),
        (control, PINNED_SHUFFLED),
    ]:
        np.testing.assert_allclose(value, pinned, rtol=0, atol=1e-9)


def test_shuffled_control_refuses_a_layer_of_another_row_count(fitted):
    probe, activations, targets, positions, _ = fitted
    longer = Activations(LAYERS, [np.vstack([layer, layer[:1]]) for layer in activations])
    with pytest.raises(
        ValueError, match="layer 'belief' has 2401 rows but there are 2400 positions"
    ):
        shuffled_control(probe, longer, targets, positions, seed=3)


def test_shuffled_control_refuses_fewer_than_one_draw(fitted):
    probe, activations, targets, positions, _ = fitted
    for draws in (0, -1):
        with pytest.raises(ValueError, match=f"draws must be at least 1, not {draws}"):
            shuffled_control(probe, activations, targets, positions, seed=3, draws=draws)
    with pytest.raises(TypeError):  # a number of draws must be an integer
        shuffled_control(probe, activations, targets, positions, seed=3, draws=2.0)
    two = shuffled_control(probe, activations, targets, positions, seed=3, draws=np.int64(2))
    assert two.shape == (2,)


@pytest.mark.parametrize(
    ("kept", "empty"),
    [
        pytest.param(TRAIN, "test", id="no-test-rows"),
        pytest.param(TEST, "training", id="no-training-rows"),
    ],
)
def test_apply_probe_refuses_a_part_with_no_rows(fitted, kept, empty):
    probe, activations, targets, positions, _ = fitted
    rows = parts(positions)[kept]  # the rows of one part only
    only = Positions(positions.string[rows], positions.symbol[rows], strings=positions.strings)
    layers = Activations(LAYERS, [layer[rows] for layer in activations])
    with pytest.raises(ValueError, match=f"the {empty} part holds no rows"):
        apply_probe(probe, layers, targets[rows], only)


# Reading a layer part by part


class RowsOnly:
    """A layer that hands out rows by an array of row numbers and refuses to be read whole."""

    def __init__(self, array, reads):
        self.array, self.reads, self.shape, self.dtype = array, reads, array.shape, array.dtype

    def __getitem__(self, rows):
        rows = np.asarray(rows)
        assert rows.ndim == 1 and rows.dtype.kind == "i", "a layer is read by row numbers only"
        self.reads.append(len(rows))
        return self.array[rows]

    def __array__(self, *arguments, **options):
        raise AssertionError("a whole layer was read")


class Watched(Activations):
    """Activations whose layers record the number of rows of each read and refuse a whole read."""

    def __init__(self, activations):
        self.layers = activations.layers
        self.reads = [[] for _ in activations.layers]
        self._layers = [
            RowsOnly(activations[index], self.reads[index]) for index in range(len(activations))
        ]

    def __getitem__(self, index):
        return self._layers[index]

    def __len__(self):
        return len(self._layers)


def test_each_layer_is_read_part_by_part_and_never_whole(fitted):
    probe, activations, targets, positions, _ = fitted
    train, validation, test = parts(positions)
    watched = Watched(activations)
    again = fit_probe(watched, targets, positions, seed=2)
    assert watched.reads == [[len(train), len(validation), len(test)]] * 3  # each layer once
    for field in ("validation_r2", "test_r2_by_layer", "weights", "intercepts", "test_readouts"):
        assert np.array_equal(getattr(again, field), getattr(probe, field))
    watched = Watched(activations)
    shuffled_control(probe, watched, targets, positions, seed=3, draws=2)
    # the chosen layer's training and test rows
    assert watched.reads == [[], [len(train), len(test)], []]
    watched = Watched(activations)
    apply_probe(probe, watched, targets, positions)
    assert watched.reads == [[len(test)]] * 3


def test_the_fit_is_bit_for_bit_that_of_the_whole_layer_in_float64(fitted):
    probe, activations, targets, positions, _ = fitted
    train, validation, test = parts(positions)
    for index in range(3):
        x = np.asarray(activations[index], dtype=np.float64)
        weights, intercept = fit_affine(x[train], targets[train])
        assert np.array_equal(probe.weights[index], weights) and np.array_equal(
            probe.intercepts[index], intercept
        )
        assert probe.validation_r2[index] == r_squared(
            targets[validation], x[validation] @ weights + intercept, probe.baseline
        )
        assert probe.test_r2_by_layer[index] == r_squared(
            targets[test], x[test] @ weights + intercept, probe.baseline
        )
    x = np.asarray(activations[probe.layer_index], dtype=np.float64)
    assert np.array_equal(
        probe.test_readouts,
        x[test] @ probe.weights[probe.layer_index] + probe.intercepts[probe.layer_index],
    )


# The linear fit in two halves, and in torch


def reference_fit_affine(features, targets):
    """The affine fit in one piece, in numpy: the split fit must give its bits exactly."""
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    origin = x[0].copy()
    z = x - origin
    centre = z.mean(axis=0)
    z -= centre
    scale = np.sqrt((z * z).mean(axis=0))
    spread = scale > CONSTANT_CUTOFF * scale.max()
    y_mean = y.mean(axis=0)
    weights = np.zeros((x.shape[1], y.shape[1]))
    if spread.any():
        s = scale[spread]
        gram = (z.T @ z)[np.ix_(spread, spread)] / np.outer(s, s)
        cross = (z.T @ (y - y_mean))[spread] / s[:, None]
        eigenvalues, vectors = np.linalg.eigh(gram)
        keep = eigenvalues > SPREAD_CUTOFF * eigenvalues[-1]
        v, kept = vectors[:, keep], eigenvalues[keep]
        weights[spread] = v @ ((v.T @ cross) / kept[:, None]) / s[:, None]
    intercept = y_mean - (origin + centre) @ weights
    return weights, intercept


def variant(case):
    """The planted fit's features in one of several forms, with its targets and fresh rows."""
    x, y, fresh, _, _ = planted()
    if case == "rank deficient":
        x, fresh = dependent(x), dependent(fresh)
    elif case == "columns scaled 1 to 1e-4":
        x, fresh = x * np.logspace(0, -4, 20), fresh * np.logspace(0, -4, 20)
    elif case == "constant column":
        x[:, 4] = 0.7
    elif case == "rows all equal":
        x = np.full((2_000, 20), 0.1)
    elif case == "float32 rows":
        x = x.astype(np.float32)
    return x, y, fresh


CASES = [
    "full rank",
    "rank deficient",
    "columns scaled 1 to 1e-4",
    "constant column",
    "rows all equal",
    "float32 rows",
]


def test_the_chunk_size():
    assert probing.FIT_CHUNK_ROWS == 8_192


@pytest.mark.parametrize("case", CASES)
def test_the_numpy_fit_is_bit_for_bit_what_it_was(case):
    x, y, _ = variant(case)
    weights, intercept = fit_affine(x, y)
    expected_weights, expected_intercept = reference_fit_affine(x, y)
    assert np.array_equal(weights, expected_weights) and np.array_equal(
        intercept, expected_intercept
    )


def test_the_fit_moves_to_torch_only_when_torch_is_imported_and_finds_a_gpu(monkeypatch):
    # a fresh interpreter: importing the module and asking where to fit imports no torch
    asked = "print(probing._fit_device(), 'torch' in sys.modules)"
    code = f"import sys; from belief_state_geometry import probing; {asked}"
    found = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        check=True,
    )
    assert found.stdout == "None False\n"
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert probing._fit_device() == "cuda"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert probing._fit_device() is None


def test_fit_affine_hands_the_device_to_the_decomposition(monkeypatch):
    x, y, _ = variant("full rank")
    devices, decompose = [], probing._decompose

    def recording(features, device):
        devices.append(device)
        return decompose(features, device)

    monkeypatch.setattr(probing, "_decompose", recording)
    monkeypatch.setattr(probing, "_fit_device", lambda: "cpu")
    fit_affine(x, y)
    assert devices == ["cpu"]


@pytest.mark.parametrize("case", CASES)
def test_the_torch_fit_agrees_with_the_numpy_fit(case, monkeypatch):
    x, y, fresh = variant(case)
    numpy_weights, numpy_intercept = fit_affine(x, y)
    monkeypatch.setattr(probing, "_fit_device", lambda: "cpu")  # the torch arithmetic, on the CPU
    weights, intercept = fit_affine(x, y)
    assert type(weights) is np.ndarray and weights.dtype == np.float64 and weights.shape == (20, 3)
    assert (
        type(intercept) is np.ndarray and intercept.dtype == np.float64 and intercept.shape == (3,)
    )
    np.testing.assert_allclose(
        fresh @ weights + intercept, fresh @ numpy_weights + numpy_intercept, rtol=0, atol=1e-10
    )
    if case == "constant column":
        assert (weights[4] == 0).all()
    if case == "rows all equal":  # no feature varies: the read-out is the mean of the targets
        assert (weights == 0).all() and np.array_equal(intercept, y.mean(axis=0))


def four_distinct_rows():
    """2,000 rows that take four values, as at a layer that sees only four tokens: rank 3."""
    rng = np.random.default_rng(7)
    x = rng.normal(size=(4, 20)).astype(np.float32)[np.arange(2_000) % 4]
    y = rng.normal(size=(2_000, 3))
    return x, y, rng.normal(size=(500, 20))


@pytest.mark.parametrize("case", ["full rank", "rank deficient", "four distinct rows"])
def test_an_eigendecomposition_that_fails_on_the_device_is_made_on_the_host(case, monkeypatch):
    import torch

    x, y, fresh = four_distinct_rows() if case == "four distinct rows" else variant(case)
    numpy_weights, numpy_intercept = fit_affine(x, y)
    asked = []

    def failing(matrix, *arguments, **options):
        asked.append(tuple(matrix.shape))
        raise torch.linalg.LinAlgError("linalg.eigh: The algorithm failed to converge")

    monkeypatch.setattr(torch.linalg, "eigh", failing)
    monkeypatch.setattr(probing, "_fit_device", lambda: "cpu")
    weights, intercept = fit_affine(x, y)
    assert asked == [(20, 20)]  # tried on the device first, once
    assert weights.dtype == np.float64 and intercept.dtype == np.float64
    # as the torch fit agrees with the numpy fit; measured: within 4.6e-14
    np.testing.assert_allclose(
        fresh @ weights + intercept, fresh @ numpy_weights + numpy_intercept, rtol=0, atol=1e-10
    )


def test_the_torch_fit_moves_float32_rows_and_widens_them_there(monkeypatch):
    import torch

    made, tensor = [], torch.tensor

    def recording(data, *arguments, **options):
        found = tensor(data, *arguments, **options)
        made.append(found.dtype)
        return found

    monkeypatch.setattr(torch, "tensor", recording)
    monkeypatch.setattr(probing, "FIT_CHUNK_ROWS", 3)
    rows = (np.arange(24, dtype=np.float32) / 7).reshape(8, 3)
    chunks = [chunk for (chunk,) in probing._chunks("cpu", rows)]
    assert made == [torch.float32] * 3  # moved in float32: half the bytes of float64
    assert [chunk.dtype for chunk in chunks] == [torch.float64] * 3
    assert np.array_equal(torch.cat(chunks).numpy(), rows.astype(np.float64))


def test_the_torch_fit_in_chunks(monkeypatch):
    x, y, fresh = variant("full rank")
    monkeypatch.setattr(probing, "_fit_device", lambda: "cpu")
    weights, intercept = fit_affine(x, y)
    monkeypatch.setattr(probing, "FIT_CHUNK_ROWS", 300)  # 2,000 rows: six whole chunks and a part
    chunked_weights, chunked_intercept = fit_affine(x, y)
    np.testing.assert_allclose(
        fresh @ chunked_weights + chunked_intercept, fresh @ weights + intercept, rtol=0, atol=1e-12
    )


def test_the_torch_fit_drops_the_layer_norm_rounding_direction(monkeypatch):
    rng = np.random.default_rng(12345)
    z = rng.normal(size=(2_000, 64)).astype(np.float32)
    z = z * rng.uniform(0.5, 2, 64).astype(np.float32)
    gain = rng.uniform(0.5, 1.5, 64).astype(np.float32)
    bias = (rng.normal(size=64) * 0.1).astype(np.float32)
    centred = z - z.mean(axis=1, keepdims=True)
    variance = (centred**2).mean(axis=1, keepdims=True)
    x = (centred / np.sqrt(variance + np.float32(1e-5)) * gain + bias).astype(np.float32)
    y = x.astype(np.float64) @ rng.normal(size=(64, 3)) * 0.1 + 0.05 * rng.normal(size=(2_000, 3))
    monkeypatch.setattr(probing, "_fit_device", lambda: "cpu")
    weights, _ = fit_affine(x, y)
    # as on the numpy path; least squares keeps the direction: 4.4e3
    assert np.abs(weights).max() < 10


def test_fit_probe_with_the_torch_fit_on_small_model_activations(monkeypatch):
    process = mess3()
    strings = process.sample(1_000, 64, seed=0)
    conditions = [
        (strings, hide_scattered(strings, 1, seed=1)),
        (strings[:100], hide_nothing(strings[:100])),
    ]
    for name in ("small-masked", "small-next-token"):
        model = load_model(name)
        for inputs, hidden in conditions:
            activations, positions = model.activations(inputs, hidden)
            targets = two_sided_beliefs(process, inputs, hidden, at=positions)
            expected = fit_probe(activations, targets, positions, seed=2)
            with monkeypatch.context() as patch:
                patch.setattr(probing, "_fit_device", lambda: "cpu")
                found = fit_probe(activations, targets, positions, seed=2)
            # measured: R² within 1.2e-13, read-outs within 2.4e-13
            assert found.layer == expected.layer
            np.testing.assert_allclose(
                found.validation_r2, expected.validation_r2, rtol=0, atol=1e-12
            )
            np.testing.assert_allclose(
                found.test_r2_by_layer, expected.test_r2_by_layer, rtol=0, atol=1e-12
            )
            np.testing.assert_allclose(
                found.test_readouts, expected.test_readouts, rtol=0, atol=1e-10
            )
        model.release()


def test_shuffled_control_decomposes_once_and_solves_once_per_draw(fitted, monkeypatch):
    probe, activations, targets, positions, _ = fitted
    calls, decompose, solve = [], probing._decompose, probing._solve

    def recording_decompose(features, device):
        calls.append(("decompose", len(features)))
        return decompose(features, device)

    def recording_solve(decomposition, targets):
        calls.append(("solve", len(targets)))
        return solve(decomposition, targets)

    monkeypatch.setattr(probing, "_decompose", recording_decompose)
    monkeypatch.setattr(probing, "_solve", recording_solve)
    control = shuffled_control(probe, activations, targets, positions, seed=3)
    rows = probe.row_counts[TRAIN]
    assert calls == [("decompose", rows)] + [("solve", rows)] * 5
    np.testing.assert_allclose(control, PINNED_SHUFFLED, rtol=0, atol=1e-9)


def test_shuffled_control_with_the_torch_fit(fitted, monkeypatch):
    probe, activations, targets, positions, _ = fitted
    expected = shuffled_control(probe, activations, targets, positions, seed=3)
    monkeypatch.setattr(probing, "_fit_device", lambda: "cpu")
    found = shuffled_control(probe, activations, targets, positions, seed=3)
    np.testing.assert_allclose(found, expected, rtol=0, atol=1e-12)


def test_shuffled_control_refuses_another_kind_and_rows_that_are_not_finite(fitted):
    probe, activations, targets, positions, _ = fitted
    for kind in ("log-coordinate", "nonlinear"):
        with pytest.raises(ValueError, match=f"'{kind}'"):
            shuffled_control(
                dataclasses.replace(probe, kind=kind), activations, targets, positions, seed=3
            )
    broken = [layer.copy() for layer in activations]
    broken[probe.layer_index][parts(positions)[TRAIN][0], 0] = np.inf
    with pytest.raises(ValueError, match="finite"):
        shuffled_control(probe, Activations(LAYERS, broken), targets, positions, seed=3)


# The log-coordinate and the nonlinear kind


@pytest.fixture(scope="module")
def mixed():
    """Exact beliefs at 4,800 hidden symbols, and a fixed affine mixing of three columns into 16."""
    process = mess3()
    strings = process.sample(600, 64, seed=0)
    hidden = hide_scattered(strings, 8, seed=1)
    positions = hidden_positions(hidden)
    beliefs = two_sided_beliefs(process, strings, hidden, at=positions)
    rng = generator(0, "test mixing")
    return beliefs, positions, rng.normal(size=(3, 16)), rng.normal(size=16)


def mixed_features(case, beliefs, mixing, bias):
    """One layer of float32 features: the mixing of the beliefs, or of their log coordinates."""
    if case == "linear in log coordinates":
        x = log_coordinates(beliefs) @ mixing + bias
    else:
        x = beliefs @ mixing + bias
    if case == "linear in the belief, with noise":
        x = x + 0.001 * generator(0, "test noise").normal(size=x.shape)
    return Activations(("only",), [x.astype(np.float32)])


# validation and test R² of each linear kind, by the features it reads: exact recipes
KIND_R2 = {
    "linear in the belief": {
        "affine": (1.0, 1.0),
        "log-coordinate": (0.981332184690, 0.981649733049),
    },
    "linear in log coordinates": {
        "affine": (0.943622803902, 0.944260319344),
        "log-coordinate": (1.0, 1.0),
    },
    "linear in the belief, with noise": {
        "affine": (0.999999723698, 0.999999744440),
        "log-coordinate": (0.981178307581, 0.981500470812),
    },
}


def test_the_constants_of_the_two_kinds():
    assert probing.LOG_CLIP == 1e-9
    assert (probing.NONLINEAR_HIDDEN, probing.NONLINEAR_STEPS) == (512, 400)
    assert (probing.NONLINEAR_LEARNING_RATE, probing.NONLINEAR_SCALE_FLOOR) == (1e-3, 1e-6)


def test_log_coordinates_and_softmax(mixed):
    beliefs = mixed[0]
    coordinates = log_coordinates(beliefs)
    assert coordinates.dtype == np.float64 and coordinates.shape == beliefs.shape
    assert np.abs(coordinates.sum(axis=1)).max() < 1e-14  # measured 2.2e-15
    # the inverse on the simplex
    np.testing.assert_allclose(softmax(coordinates), beliefs, rtol=0, atol=1e-15)
    # an entry of 0 is clipped at LOG_CLIP before its logarithm: log(1e-9) = -20.72326583694641
    corner = log_coordinates([[1.0, 0.0, 0.0]])
    np.testing.assert_allclose(
        corner, [[13.815510557964274, -6.907755278982137, -6.907755278982137]], rtol=1e-15
    )
    np.testing.assert_allclose(
        softmax(corner), [[1.0, 1e-9, 1e-9]] / np.float64(1 + 2e-9), rtol=1e-12
    )
    far = softmax([[1000.0, 0.0, -1000.0], [0.0, 0.0, 0.0]])  # the row maximum is taken off first
    assert np.isfinite(far).all() and np.array_equal(far[0], [1.0, 0.0, 0.0])
    assert np.ptp(far[1]) == 0 and far[1].sum() == pytest.approx(1, abs=1e-15)  # equal coordinates
    with pytest.raises(ValueError):
        log_coordinates([[1.25, -0.25, 0.0]])


@pytest.mark.parametrize("case", KIND_R2)
def test_each_linear_kind_reads_what_is_linear_in_its_own_coordinates(case, mixed):
    beliefs, positions, mixing, bias = mixed
    activations = mixed_features(case, beliefs, mixing, bias)
    for kind, (validation, test) in KIND_R2[case].items():
        probe = fit_probe(activations, beliefs, positions, kind, seed=2)
        assert probe.kind == kind and probe.row_counts == (2_920, 992, 888)
        assert probe.validation_r2[0] == pytest.approx(validation, abs=1e-9)
        assert probe.test_r2 == pytest.approx(test, abs=1e-9)


def test_a_log_coordinate_probe_stores_its_map_and_reads_out_probabilities(mixed):
    beliefs, positions, mixing, bias = mixed
    activations = mixed_features("linear in the belief", beliefs, mixing, bias)
    probe = fit_probe(activations, beliefs, positions, "log-coordinate", seed=2)
    train, _, test = parts(positions)
    assert probe.weights.shape == (1, 16, 3) and probe.intercepts.shape == (1, 3)
    # the R² is taken on probabilities, against the mean of the training beliefs
    np.testing.assert_allclose(probe.baseline, beliefs[train].mean(axis=0), rtol=0, atol=1e-15)
    assert (probe.test_readouts >= 0).all()
    np.testing.assert_allclose(probe.test_readouts.sum(axis=1), 1, rtol=0, atol=1e-12)
    assert probe.test_r2 == pytest.approx(
        r_squared(probe.test_targets, probe.test_readouts, probe.baseline), abs=1e-15
    )
    # the stored map leads into log coordinates, whose rows sum to 0; predict reads it back
    x = activations[0][test]
    linear = x.astype(np.float64) @ probe.weights[0] + probe.intercepts[0]
    np.testing.assert_allclose(linear.sum(axis=1), 0, rtol=0, atol=1e-9)
    np.testing.assert_allclose(probe.predict(x), softmax(linear), rtol=0, atol=1e-15)
    np.testing.assert_allclose(probe.predict(x), probe.test_readouts, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        apply_probe(probe, activations, beliefs, positions),
        probe.test_r2_by_layer,
        rtol=0,
        atol=1e-12,
    )


def test_apply_probe_serves_a_log_coordinate_probe_on_another_condition(mixed):
    beliefs, positions, mixing, bias = mixed
    probe = fit_probe(
        mixed_features("linear in log coordinates", beliefs, mixing, bias),
        beliefs,
        positions,
        "log-coordinate",
        seed=2,
    )
    process = mess3()
    strings = process.sample(300, 64, seed=5)
    hidden = hide_scattered(strings, 4, seed=6)
    other = hidden_positions(hidden)
    other_beliefs = two_sided_beliefs(process, strings, hidden, at=other)
    activations = mixed_features("linear in log coordinates", other_beliefs, mixing, bias)
    # the same mixing on other strings: the map still holds
    assert apply_probe(probe, activations, other_beliefs, other)[0] > 1 - 1e-9


@pytest.fixture
def few_steps(monkeypatch):
    """Ten steps of the nonlinear fit in place of the recipe's 400, which take seconds per layer."""
    monkeypatch.setattr(probing, "NONLINEAR_STEPS", 10)


# validation and test R² at the recipe's 400 steps, recorded once: a regression guard of the recipe
NONLINEAR_R2 = {
    "linear in the belief": (0.9968320027361846, 0.9971547905073088),
    "linear in log coordinates": (0.9999762958098736, 0.9999789870959572),
}


def test_the_nonlinear_recipe():
    # the one fit at the recipe's 400 steps, on 512 training rows
    process = mess3()
    strings = process.sample(100, 64, seed=0)
    hidden = hide_scattered(strings, 8, seed=1)
    positions = hidden_positions(hidden)
    beliefs = two_sided_beliefs(process, strings, hidden, at=positions)
    rng = generator(0, "test mixing")
    mixing, bias = rng.normal(size=(3, 16)), rng.normal(size=16)
    for case, pinned in NONLINEAR_R2.items():
        probe = fit_probe(
            mixed_features(case, beliefs, mixing, bias), beliefs, positions, "nonlinear", seed=2
        )
        assert probe.weights is None and probe.intercepts is None
        assert probe.row_counts == (512, 160, 128)
        assert probe.test_r2 > 0.99  # a network reads the belief through either mixing
        assert (probe.validation_r2[0], probe.test_r2) == pytest.approx(pinned, abs=1e-6)


def test_a_nonlinear_probe_is_reproducible_and_leaves_torch_as_it_found_it(mixed, few_steps):
    import torch

    beliefs, positions, mixing, bias = mixed
    activations = mixed_features("linear in the belief", beliefs, mixing, bias)
    state = torch.random.get_rng_state()
    first = fit_probe(activations, beliefs, positions, "nonlinear", seed=2)
    assert torch.equal(torch.random.get_rng_state(), state)  # the network is drawn inside fork_rng
    again = fit_probe(activations, beliefs, positions, "nonlinear", seed=2)
    assert np.array_equal(first.test_readouts, again.test_readouts)
    assert np.array_equal(first.validation_r2, again.validation_r2)
    other = fit_probe(activations, beliefs, positions, "nonlinear", seed=3)
    assert not np.array_equal(other.test_r2_by_layer, first.test_r2_by_layer)
    # each layer draws its own network: two equal layers give two fits
    twice = fit_probe(
        Activations(("a", "b"), [activations[0], activations[0]]),
        beliefs,
        positions,
        "nonlinear",
        seed=2,
    )
    assert twice.test_r2_by_layer[0] == first.test_r2
    assert twice.test_r2_by_layer[1] != first.test_r2
    # the read-outs are probabilities, and the probe stores no map
    assert (first.test_readouts >= 0).all()
    np.testing.assert_allclose(first.test_readouts.sum(axis=1), 1, rtol=0, atol=1e-6)
    assert first.weights is None and first.intercepts is None


def test_a_layer_whose_nonlinear_fit_fails_is_not_chosen(mixed, few_steps):
    beliefs, positions, mixing, bias = mixed
    belief = mixed_features("linear in the belief", beliefs, mixing, bias)[0]
    constant = np.full_like(belief, 0.25)  # nothing to read: the network can only learn the mean
    probe = fit_probe(
        Activations(("constant", "belief"), [constant, belief]),
        beliefs,
        positions,
        "nonlinear",
        seed=2,
    )
    assert probe.layer == "belief"
    assert probe.validation_r2[0] < 0.01 < probe.validation_r2[1]


def test_the_kinds_that_read_out_probabilities_refuse_other_targets(mixed, few_steps):
    beliefs, positions, mixing, bias = mixed
    activations = mixed_features("linear in the belief", beliefs, mixing, bias)
    negative = beliefs.copy()
    negative[0] = [1.25, -0.25, 0.0]  # sums to 1, but is no distribution
    for kind in ("log-coordinate", "nonlinear"):
        for targets in (2 * beliefs, negative):
            with pytest.raises(ValueError, match="probabilit"):
                fit_probe(activations, targets, positions, kind, seed=2)
    # an affine read-out takes any targets
    assert fit_probe(activations, 2 * beliefs, positions, seed=2).kind == "affine"


def test_a_nonlinear_probe_cannot_be_applied_or_predict(mixed, few_steps):
    beliefs, positions, mixing, bias = mixed
    activations = mixed_features("linear in the belief", beliefs, mixing, bias)
    probe = fit_probe(activations, beliefs, positions, "nonlinear", seed=2)
    with pytest.raises(ValueError, match="'nonlinear'"):
        probe.predict(activations[0][:5])
    with pytest.raises(ValueError, match="'nonlinear'"):
        apply_probe(probe, activations, beliefs, positions)


# The edit that moves a read-out


def natural(edits, stream):
    """The length of each edit in standard deviations of the stream: its Mahalanobis norm."""
    centred = stream - stream.mean(axis=0)
    covariance = centred.T @ centred / len(stream)
    return np.sqrt(np.einsum("nd,de,ne->n", edits, np.linalg.inv(covariance), edits))


def belief_layer(fitted):
    probe, activations, *_ = fitted
    return probe, np.asarray(activations[1], dtype=np.float64), probe.weights[1]


def test_the_edit_moves_the_read_out_by_the_change_less_its_row_mean(fitted):
    probe, stream, weights = belief_layer(fitted)
    change = generator(0, "test change").normal(size=(5, 3))
    edits, size = smallest_edit(probe, "belief", stream, change)
    assert edits.shape == (5, 6) and size.shape == (5,) and edits.dtype == size.dtype == np.float64
    # the read-outs sum to 1, so a change along (1, 1, 1) gets no edit (to 1e-15 when measured)
    np.testing.assert_allclose(
        edits @ weights, change - change.mean(axis=1, keepdims=True), rtol=0, atol=1e-12
    )
    moved = probe.predict(stream[:5] + edits, "belief") - probe.predict(stream[:5], "belief")
    np.testing.assert_allclose(
        moved, change - change.mean(axis=1, keepdims=True), rtol=0, atol=1e-12
    )
    assert EDIT_CUTOFF == 1e-6


def test_the_size_is_the_length_in_the_streams_own_spread_and_the_smallest(fitted):
    probe, stream, weights = belief_layer(fitted)
    change = generator(1, "test change").normal(size=(4, 3))
    change -= change.mean(axis=1, keepdims=True)
    edits, size = smallest_edit(probe, "belief", stream, change)
    np.testing.assert_allclose(size, natural(edits, stream), rtol=1e-9, atol=0)
    # any edit that makes the same move is at least as long in the stream's spread
    left, values, _ = np.linalg.svd(weights)
    unmoved = left[:, np.sum(values > 1e-9 * values[0]) :]  # directions w does not read
    other = edits + generator(2, "test change").normal(size=(4, unmoved.shape[1])) @ unmoved.T
    np.testing.assert_allclose(other @ weights, edits @ weights, rtol=0, atol=1e-12)
    assert np.all(natural(other, stream) > size)
    # the edit that is shortest in plain length is longer in the stream's spread
    euclidean = change @ np.linalg.pinv(weights, rcond=1e-6)
    np.testing.assert_allclose(euclidean @ weights, change, rtol=0, atol=1e-10)
    assert np.all(natural(euclidean, stream) > size)
    assert np.all(np.linalg.norm(euclidean, axis=1) < np.linalg.norm(edits, axis=1))
    doubled, twice = smallest_edit(probe, "belief", stream, 2 * change)
    np.testing.assert_allclose(doubled, 2 * edits, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(twice, 2 * size, rtol=1e-12, atol=1e-15)


def test_a_layer_the_probe_does_not_read_gets_no_edit(fitted):
    probe, activations, *_ = fitted
    stream = np.asarray(activations[0], dtype=np.float64)  # every row 0.25: the weights are 0
    edits, size = smallest_edit(probe, "constant", stream, np.ones((2, 3)))
    assert np.array_equal(edits, np.zeros((2, 6))) and np.array_equal(size, np.zeros(2))


def test_no_matrix_of_width_by_width_is_formed(fitted):
    probe = fitted[0]
    rng = generator(3, "test wide")
    wide = dataclasses.replace(probe, weights=rng.normal(size=(3, 3_000, 3)))
    stream = rng.normal(size=(40, 3_000))
    tracemalloc.start()
    try:
        smallest_edit(wide, "noise", stream, rng.normal(size=(8, 3)))
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 20_000_000  # a 3,000 by 3,000 float64 matrix alone is 72,000,000 bytes


def test_smallest_edit_refusals(fitted):
    probe, stream, _ = belief_layer(fitted)
    change = np.zeros((2, 3))
    for kind, weights in (("log-coordinate", probe.weights), ("nonlinear", None)):
        other = dataclasses.replace(probe, kind=kind, weights=weights)
        with pytest.raises(ValueError, match=f"not a {kind!r} probe"):
            smallest_edit(other, "belief", stream, change)
    with pytest.raises(ValueError, match="no layer 'final_norm'"):
        smallest_edit(probe, "final_norm", stream, change)
    with pytest.raises(ValueError, match="the probe's width"):
        smallest_edit(probe, "belief", stream[:, :5], change)
    with pytest.raises(ValueError, match="at least two rows"):
        smallest_edit(probe, "belief", stream[:1], change)
    with pytest.raises(ValueError, match="the probe's read-out"):
        smallest_edit(probe, "belief", stream, np.zeros((2, 2)))
