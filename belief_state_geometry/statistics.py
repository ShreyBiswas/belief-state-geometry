"""Statistics of read-outs against their targets, and of a model's loss against the optimum."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from belief_state_geometry.beliefs import Positions, RunDepths
    from belief_state_geometry.probing import Probe

DEEPEST = 10  # the deepest depth in a hidden run that contraction_rate uses
RADIUS_FLOOR = 1e-9  # a distance at or below this is dropped before its logarithm is taken


def r_squared(targets, predictions, baseline) -> float:
    """The share of the targets' spread around the baseline that the predictions explain.

    1 - sum((targets - predictions)**2) / sum((targets - baseline)**2), in float64 and pooled over
    every row and column. targets and predictions are (n, k); baseline is (k,), the mean of the
    training targets, broadcast over rows. It is never the mean of the rows scored. Predictions are
    used as given, never clipped, so the value can be below 0.
    """
    y = np.asarray(targets, dtype=np.float64)
    p = np.asarray(predictions, dtype=np.float64)
    b = np.asarray(baseline, dtype=np.float64)
    if y.shape != p.shape:
        raise ValueError(f"targets have shape {y.shape} but predictions have shape {p.shape}")
    if y.ndim != 2:
        raise ValueError(f"targets and predictions must have two axes (rows, k), not {y.ndim}")
    if b.shape != (y.shape[1],):
        raise ValueError(f"baseline must have shape ({y.shape[1]},), not {b.shape}")
    total = ((y - b) ** 2).sum()
    if not total > 0:
        raise ValueError(f"the targets' sum of squares around the baseline is {total}, not above 0")
    return float(1 - ((y - p) ** 2).sum() / total)


@dataclass(frozen=True)
class Excess:
    """How much larger a read-out's squared error is than a ceiling's, on the same test rows.

    mean is the mean over test strings of each string's mean paired difference, read-out error
    minus ceiling error, where a row's error is its squared error summed over the target columns;
    it is not on the R² scale. A negative mean says the read-out's error is the smaller on these
    test strings. standard_error is that mean's standard error across test strings (ddof=1), so it
    treats the string, not the row, as the unit. A read-out beats the ceiling when its excess is
    below zero by clearly more than that standard error. strings counts the test strings, and
    ceiling_r2 is the ceiling's R² on the test rows against the probe's training baseline.
    """

    mean: float
    standard_error: float
    strings: int
    ceiling_r2: float


def excess_over_ceiling(probe: Probe, ceiling: np.ndarray) -> Excess:
    """The paired excess of the probe's test read-outs over a ceiling, clustered by test string.

    ceiling has one row per position of the condition the probe was fitted on, in the layout of
    the targets given to fit_probe, and its test rows are compared with the stored read-outs
    against the same targets. Each row's difference, read-out error minus ceiling error, is
    averaged within its string first, so strings with more rows do not weigh more; the mean and
    standard error are then taken over strings. Any kind of probe can be compared, as only its
    stored read-outs are used. Refused when the test rows come from fewer than two strings.
    """
    c = probe.at_test_rows(np.asarray(ceiling, np.float64))
    y = probe.test_targets
    if c.shape != y.shape:
        raise ValueError(
            f"the ceiling's test rows have shape {c.shape} but the probe's targets have {y.shape}"
        )
    difference = ((probe.test_readouts - y) ** 2).sum(axis=1) - ((c - y) ** 2).sum(axis=1)
    (per_string,) = _per_string_means(probe.test_strings, difference)
    mean, standard_error, strings = _across_strings(per_string)
    return Excess(
        mean=mean,
        standard_error=standard_error,
        strings=strings,
        ceiling_r2=r_squared(y, c, probe.baseline),
    )


def _per_string_means(strings: np.ndarray, *values: np.ndarray) -> tuple[np.ndarray, ...]:
    """Each of values, one entry per test row, averaged within each test string.

    The strings are taken in ascending order, and every returned array has one entry per string.
    Refused when the rows come from fewer than two strings, as no standard error across strings
    can be taken then.
    """
    _, group = np.unique(strings, return_inverse=True)
    count = np.bincount(group)
    if len(count) < 2:
        raise ValueError(f"a standard error needs at least two test strings, not {len(count)}")
    return tuple(np.bincount(group, weights=value) / count for value in values)


def _across_strings(per_string: np.ndarray) -> tuple[float, float, int]:
    """The mean of per-string values, its standard error across strings (ddof=1), and the count."""
    strings = len(per_string)
    return float(per_string.mean()), float(per_string.std(ddof=1) / np.sqrt(strings)), strings


@dataclass(frozen=True)
class DepthCurve:
    """How well the read-outs match their targets at each depth inside a hidden run.

    depths are the depths of at least 1 present among the test rows, ascending. At each, r2 is
    the R² of the test read-outs there against the probe's training baseline, squared_error the
    mean over those rows of the squared error summed over the target columns, and rows the number
    of those rows. Deep inside a long run the targets spread less around the baseline, so r2 can
    fall below 0 while squared_error stays small; the two are read together.
    """

    depths: tuple[int, ...]
    r2: tuple[float, ...]
    squared_error: tuple[float, ...]
    rows: tuple[int, ...]


def r_squared_by_depth(probe: Probe, runs: RunDepths) -> DepthCurve:
    """The probe's test R² and squared error at each depth inside a hidden run.

    runs has one entry per position of the condition the probe was fitted on, and is cut to the
    test rows. Rows in interior runs and in runs that end the string are pooled. Every depth is
    scored against the probe's training baseline, never against the mean of that depth's own
    targets. Refused when no test row has a depth of at least 1.
    """
    depth = probe.at_test_rows(np.asarray(runs.depth))
    depths = np.unique(depth[depth >= 1])
    if len(depths) == 0:
        raise ValueError("no test row lies inside a hidden run")
    y, p = probe.test_targets, probe.test_readouts
    r2, squared_error, rows = [], [], []
    for d in depths:
        at = depth == d
        r2.append(r_squared(y[at], p[at], probe.baseline))
        squared_error.append(float(((y[at] - p[at]) ** 2).sum(axis=1).mean()))
        rows.append(int(at.sum()))
    return DepthCurve(
        depths=tuple(int(d) for d in depths),
        r2=tuple(r2),
        squared_error=tuple(squared_error),
        rows=tuple(rows),
    )


@dataclass(frozen=True)
class ContractionRate:
    """How fast the read-outs approach a centre with each step into a run that ends the string.

    readout is the slope of the log distance: the slope of the logarithm of each read-out's
    distance from the centre against its depth, taken within test strings, and standard_error is
    its standard error clustered by test string. target is the same slope for the exact targets on
    the same rows. The slope is on the log scale: for the exact beliefs of a process whose hidden
    step multiplies every offset from the start by a contraction factor λ (theory.contraction),
    read against the start, target is log λ, not λ. rows and strings count the rows and test
    strings the slopes were taken on. The standard error is across test strings for the probe as
    fitted: it does not include the uncertainty of the fit, and it is zero when every test string
    is read at the same positions and the read-out depends on the position only.
    """

    readout: float
    standard_error: float
    target: float
    rows: int
    strings: int


def contraction_rate(probe: Probe, runs: RunDepths, centre) -> ContractionRate:
    """The slope of the log distance from the centre against depth, within test strings.

    centre has one entry per target column; in practice it is the process's start. runs has one
    entry per position of the condition the probe was fitted on, and is cut to the test rows. The
    rows kept lie in a run that ends the string, at a depth from 1 to DEEPEST, with both the
    read-out and the target farther than RADIUS_FLOOR from the centre. They are grouped by test
    string, and a string with fewer than two kept rows is dropped, as it has no slope within it.
    Within each string depth and log distance are centred, and one slope is fitted across strings.
    Refused when runs.terminal is not a boolean numpy array, when fewer than two strings remain,
    and when the kept rows of every string share one depth.
    """
    columns = probe.test_targets.shape[1]
    centre = np.asarray(centre, dtype=np.float64)
    if centre.shape != (columns,):
        raise ValueError(f"centre must have shape ({columns},), not {centre.shape}")
    if not (isinstance(runs.terminal, np.ndarray) and runs.terminal.dtype == np.bool_):
        found = getattr(runs.terminal, "dtype", type(runs.terminal).__name__)
        raise ValueError(f"runs.terminal must be a boolean numpy array, not {found}")
    depth = probe.at_test_rows(np.asarray(runs.depth))
    terminal = probe.at_test_rows(runs.terminal)
    readout = np.linalg.norm(probe.test_readouts - centre, axis=1)
    target = np.linalg.norm(probe.test_targets - centre, axis=1)
    kept = (
        terminal
        & (depth >= 1)
        & (depth <= DEEPEST)
        & (readout > RADIUS_FLOOR)
        & (target > RADIUS_FLOOR)
    )
    _, group = np.unique(probe.test_strings[kept], return_inverse=True)
    paired = np.bincount(group)[group] >= 2
    _, group = np.unique(group[paired], return_inverse=True)
    strings = len(np.bincount(group))
    if strings < 2:
        raise ValueError(
            "a slope within strings needs at least two test strings with two kept rows,"
            f" not {strings}"
        )
    x = depth[kept][paired].astype(np.float64)
    slope, standard_error = _slope_within(group, x, np.log(readout[kept][paired]))
    target_slope, _ = _slope_within(group, x, np.log(target[kept][paired]))
    return ContractionRate(
        readout=slope,
        standard_error=standard_error,
        target=target_slope,
        rows=len(group),
        strings=strings,
    )


def _slope_within(group: np.ndarray, x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """The slope of y on x within groups, and its standard error clustered by group.

    x is the depth of each row. Refused when x does not vary within any group.
    """
    count = np.bincount(group)
    x = x - (np.bincount(group, weights=x) / count)[group]
    y = y - (np.bincount(group, weights=y) / count)[group]
    spread = (x * x).sum()
    if not spread > 0:
        raise ValueError(
            "the kept rows have no spread in depth within any test string, as when positions"
            " repeat, so there is no slope within strings"
        )
    slope = (x * y).sum() / spread
    clustered = np.bincount(group, weights=x * (y - slope * x))
    return float(slope), float(np.sqrt((clustered**2).sum()) / spread)


@dataclass(frozen=True)
class Concentration:
    """How much more weight a read-out puts on its largest coordinate than its target does.

    mean is the mean over test strings of each string's mean difference, the read-out's largest
    coordinate minus the target's on the same row; a positive mean says the read-outs are more
    concentrated than their targets. standard_error is that mean's standard error across test
    strings (ddof=1), and strings counts them. readout and target are the means over strings of
    each string's mean largest coordinate, of the read-outs and of the targets, so readout - target
    equals mean up to rounding. The standard error is across test strings for the probe as
    fitted: it does not include the uncertainty of the fit, and it is zero when every test string
    is read at the same positions, the read-out depends on the position only, and every test
    string's targets have the same mean largest coordinate.
    """

    mean: float
    standard_error: float
    strings: int
    readout: float
    target: float


def concentration(probe: Probe) -> Concentration:
    """The read-outs' largest coordinate against the targets', row by row, clustered by test string.

    Each test row's read-out is used as stored, never clipped, and is compared with the target
    of the same row, never with a constant. The differences are averaged within each string first,
    so strings with more rows do not weigh more; the mean and standard error are then taken over
    strings. Refused when the test rows come from fewer than two strings.
    """
    readout = probe.test_readouts.max(axis=1)
    target = probe.test_targets.max(axis=1)
    difference, string_readout, string_target = _per_string_means(
        probe.test_strings, readout - target, readout, target
    )
    mean, standard_error, strings = _across_strings(difference)
    return Concentration(
        mean=mean,
        standard_error=standard_error,
        strings=strings,
        readout=float(string_readout.mean()),
        target=float(string_target.mean()),
    )


def attenuation(probe: Probe, centre) -> float:
    """How far the read-outs reach from a centre along the targets' own offsets from it.

    sum((y - c) * (r - c)) / sum((y - c) ** 2), pooled over every test row and column, with y the
    targets, r the read-outs and c the centre: the least-squares slope of the read-outs' offsets on
    the targets'. 1 says the read-outs keep the targets' distance from the centre; below 1 says they
    are pulled toward it. centre has one entry per target column; in practice it is the process's
    start. Refused when the targets do not spread around the centre.
    """
    columns = probe.test_targets.shape[1]
    centre = np.asarray(centre, dtype=np.float64)
    if centre.shape != (columns,):
        raise ValueError(f"centre must have shape ({columns},), not {centre.shape}")
    target = probe.test_targets - centre
    spread = (target**2).sum()
    if not spread > 0:
        raise ValueError(f"the targets' sum of squares around the centre is {spread}, not above 0")
    return float((target * (probe.test_readouts - centre)).sum() / spread)


def _off_simplex_rows(probe: Probe) -> np.ndarray:
    """One flag per test row, bool (R,): whether its read-out has a coordinate strictly below 0."""
    return (probe.test_readouts < 0).any(axis=1)


def off_simplex(probe: Probe) -> float:
    """The share of test rows whose read-out has at least one coordinate strictly below 0."""
    return float(_off_simplex_rows(probe).mean())


@dataclass(frozen=True)
class Fade:
    """How far a read-out's test R² falls from its chosen layer to the model's last layer.

    layer is the probe's chosen layer, chosen on validation rows, and at_layer its test R² there;
    last is the last layer and at_last the test R² there; fall is at_layer - at_last. A probe whose
    chosen layer is the last has a fall of 0.
    """

    layer: str
    at_layer: float
    last: str
    at_last: float
    fall: float


def fade(probe: Probe) -> Fade:
    """The fall of the probe's test R² from its chosen layer to the last layer.

    Fade(probe.layer, probe.test_r2, probe.layers[-1], probe.test_r2_by_layer[-1], their
    difference), as Python floats. The start is the layer chosen on validation rows, never the
    layer where the test R² is highest. Any kind of probe has one.
    """
    at_layer = float(probe.test_r2)
    at_last = float(probe.test_r2_by_layer[-1])
    return Fade(probe.layer, at_layer, probe.layers[-1], at_last, at_layer - at_last)


def recovered_share(affine: Probe, other: Probe) -> float:
    """The share of the affine read-out's fall that another kind of read-out does not have.

    1 - fade(other).fall / fade(affine).fall, each fall from the probe's own chosen layer. 0 says
    the other read-out falls as far as the affine one, 1 that it does not fall at all. It is not
    (other's R² at the last layer - the affine one's there) / the affine fall, which also counts
    what the other read-out gains at its chosen layer. The share is a ratio to the affine fall, so
    it is unstable when that fall is small. Refused (ValueError): affine.kind is not "affine"; the
    probes' layers differ; their test rows differ (test_strings or test_symbols not equal), so they
    are not of one condition; and an affine fall that is not above 0.
    """
    if affine.kind != "affine":
        raise ValueError(f"the first probe must be an affine read-out, not a {affine.kind!r} one")
    if other.layers != affine.layers:
        raise ValueError(f"the probes' layers differ: {affine.layers} and {other.layers}")
    for attribute in ("test_strings", "test_symbols"):
        if not np.array_equal(getattr(affine, attribute), getattr(other, attribute)):
            raise ValueError(f"the probes' {attribute} differ, so they are not of one condition")
    fallen = fade(affine)
    if not fallen.fall > 0:
        raise ValueError(
            f"the affine read-out falls {fallen.fall} from {fallen.layer} to {fallen.last}, not"
            " above 0, so it has no fall for another read-out to recover"
        )
    return 1 - fade(other).fall / fallen.fall


@dataclass(frozen=True)
class LayerCost:
    """What reading every probe at one shared layer costs against each probe's own chosen layer.

    The cost of a layer in a probe is the probe's validation R² at its chosen layer minus its
    validation R² at that layer. layer is the layer whose largest cost over the probes is
    smallest, the earliest on ties; largest is that largest cost and mean its mean cost.
    """

    layer: str
    largest: float
    mean: float


def single_layer_cost(probes: Sequence[Probe]) -> LayerCost:
    """The one layer that serves every probe best in the worst case, on validation R² alone.

    The probes must share their layers. Only validation R² enters the choice and the costs; test
    R² is never read. Refused when there is no probe, or when the probes' layers differ.
    """
    if len(probes) == 0:
        raise ValueError("a single layer needs at least one probe")
    layers = probes[0].layers
    for probe in probes:
        if probe.layers != layers:
            raise ValueError(f"the probes' layers differ: {layers} and {probe.layers}")
    costs = np.array(
        [probe.validation_r2[probe.layer_index] - probe.validation_r2 for probe in probes]
    )
    largest = costs.max(axis=0)
    best = int(np.argmin(largest))  # the earliest on ties
    return LayerCost(
        layer=layers[best], largest=float(largest[best]), mean=float(costs[:, best].mean())
    )


def validation_test_gap(probe: Probe) -> float:
    """The probe's validation R² at its chosen layer less its test R² there, with its sign.

    A gap far from 0, either way, says that the validation rows which chose the layer score unlike
    the test rows. Any kind of probe has one.
    """
    return float(probe.validation_r2[probe.layer_index] - probe.test_r2)


@dataclass(frozen=True)
class GridSummary:
    """What the cells of one model's grid show together.

    cells counts them. r2_low and r2_high are the lowest and highest test R² of a cell.
    shuffled_high is the highest test R² of any shuffled refit of any cell. gap_median and
    gap_high are the median and the largest, over cells, of |validation_test_gap| of the cell's
    probe. attenuation_low and attenuation_high are the lowest and highest attenuation of a cell.
    off_simplex_pooled is the share, over the test rows of every cell together, of rows whose
    read-out has a coordinate below 0, so each row counts once and a cell with more rows weighs
    more; off_simplex_high is the largest share in one cell. layer_cost is single_layer_cost of
    the cells.
    """

    cells: int
    r2_low: float
    r2_high: float
    shuffled_high: float
    gap_median: float
    gap_high: float
    attenuation_low: float
    attenuation_high: float
    off_simplex_pooled: float
    off_simplex_high: float
    layer_cost: LayerCost


def grid_summary(probes: Sequence[Probe], shuffled: Sequence[np.ndarray], centre) -> GridSummary:
    """The summary of a grid from its cells' probes and their shuffled controls.

    probes holds one probe per cell and shuffled the array each cell saved, in the same order.
    centre is passed to attenuation; in practice it is the process's start. Every lowest, highest
    and median is numpy's, so a value that is not a number in any cell makes it NaN, whatever the
    order of the cells. Refused (ValueError): no probe; shuffled of another length than probes; a
    cell with no shuffled refit; and what attenuation and single_layer_cost refuse, such as probes
    whose layers differ.
    """
    if len(probes) == 0:
        raise ValueError("a grid summary needs at least one cell")
    if len(shuffled) != len(probes):
        raise ValueError(
            f"shuffled has length {len(shuffled)}, but there are {len(probes)} cells: it needs one"
            " array of refits per cell"
        )
    refits = [np.asarray(refit, dtype=np.float64) for refit in shuffled]
    for cell, refit in enumerate(refits):
        if refit.size == 0:
            raise ValueError(f"cell {cell} has no shuffled refit")
    layer_cost = single_layer_cost(probes)
    attenuations = np.array([attenuation(probe, centre) for probe in probes])
    test_r2 = np.array([probe.test_r2 for probe in probes], dtype=np.float64)
    gaps = np.abs([validation_test_gap(probe) for probe in probes])
    # one flag per test row of every cell, so each row counts once
    off = np.concatenate([_off_simplex_rows(probe) for probe in probes])
    return GridSummary(
        cells=len(probes),
        r2_low=float(test_r2.min()),
        r2_high=float(test_r2.max()),
        shuffled_high=float(np.max([refit.max() for refit in refits])),
        gap_median=float(np.median(gaps)),
        gap_high=float(gaps.max()),
        attenuation_low=float(attenuations.min()),
        attenuation_high=float(attenuations.max()),
        off_simplex_pooled=float(off.mean()),
        off_simplex_high=float(np.max([off_simplex(probe) for probe in probes])),
        layer_cost=layer_cost,
    )


@dataclass(frozen=True)
class LossGap:
    """How much longer a model's code for the observed symbols is than the optimum's, in nats.

    A row's excess is the model's code length of the observed symbol, -log of its probability,
    minus the optimum's. Each string's excess is the mean over its rows, a stratum is the strings
    with the same number of rows, and gap is the mean over strata of each stratum's mean excess, so
    every stratum weighs the same whatever its number of strings. model_loss and optimal_loss are
    the same means of the two code lengths, so gap = model_loss - optimal_loss up to rounding.
    standard_error is gap's standard error stratified by stratum: the square root of the sum over
    strata of the variance of the strings' excess (ddof=1) over the stratum's number of strings,
    divided by the number of strata. strings counts the strings with at least one row,
    stratum_sizes holds each stratum's rows per string, ascending, and stratum_gaps each stratum's
    mean excess. relative is gap / optimal_loss, and NaN when optimal_loss is 0.
    """

    gap: float
    standard_error: float
    model_loss: float
    optimal_loss: float
    strings: int
    stratum_sizes: tuple[int, ...]
    stratum_gaps: tuple[float, ...]

    @property
    def relative(self) -> float:
        """gap / optimal_loss: the share of the optimum's loss the model adds.

        NaN when optimal_loss is 0, as for a process whose symbols can all be predicted exactly:
        no share of a loss of 0 is defined.
        """
        if self.optimal_loss == 0:
            return float("nan")
        return self.gap / self.optimal_loss


def next_token_loss_gap(
    model_log_probabilities, optimal_probabilities, strings, positions: Positions
) -> LossGap:
    """The loss gap of a model that predicts each symbol from the symbols before it.

    model_log_probabilities is float (R, X), the model's log-probability of each symbol at each
    position, as Model.log_probabilities returns it; it is never renormalised, so the share of
    tokens that are not symbols counts as loss. optimal_probabilities is (R, X), from
    next_symbol_probabilities at the same positions, and strings is the integer array (N, T) the
    positions are in. Row k of both arrays is about symbol positions.symbol[k] of string
    positions.string[k], and the column scored is the symbol observed there; the logarithm of the
    optimum is taken at that column only, so the optimum may give 0 to a symbol not observed.
    Every string must be read at the same number of positions, so there is one stratum and gap is
    the mean over strings of each string's mean excess.

    Refused: strings read at different numbers of positions, or fewer than two strings; strings
    that are not an integer array (N, T); arrays that are not (len(positions), X), or that differ
    in shape; positions made for another number of strings; symbol -1, which has no symbol, a
    symbol at or beyond T, and an observed symbol with no column in the arrays; a model
    log-probability that is not finite; an optimal probability that is not above 0 at an observed
    symbol; and no position at all.
    """
    found = _loss_gap(model_log_probabilities, optimal_probabilities, strings, positions)
    if len(found.stratum_sizes) != 1:
        raise ValueError(
            "every string must be read at the same number of positions, but the strings are read"
            f" at {', '.join(str(size) for size in found.stratum_sizes)} positions"
        )
    return found


def masked_loss_gap(
    model_log_probabilities, optimal_probabilities, strings, positions: Positions
) -> LossGap:
    """The loss gap of a model that predicts the hidden symbols of a stratified sample of masks.

    The positions are the hidden symbols, and the strings must hide each number of symbols from 1
    to T, T = strings.shape[1], with at least two strings for each: the design that
    masking.hide_each_count makes. The strings that hide the same number of symbols form a
    stratum, and each stratum weighs the same, so gap is the expected value of the excess of the
    masked training objective with no floor on the rate, under which each number hidden from 1 to
    T weighs the same. A mean pooled over hidden symbols would weigh the strings that hide more
    symbols more, and is another quantity. model_log_probabilities is float (R, X) as
    Model.log_probabilities returns it, never renormalised; optimal_probabilities is (R, X), from
    symbol_posteriors at the same positions. Row k of both arrays is about symbol
    positions.symbol[k] of string positions.string[k], and the column scored is the symbol
    observed there.

    Refused: strata other than exactly 1 .. T, or a stratum of one string; hidden symbols the
    model could not read, counted in positions.dropped, since a string would then count in a
    smaller stratum; and the inputs next_token_loss_gap refuses: strings that are not an integer
    array (N, T), arrays of another shape, positions made for another number of strings, symbol
    -1, a symbol at or beyond T, an observed symbol with no column, a model log-probability that
    is not finite, and an optimal probability that is not above 0 at an observed symbol.
    """
    if positions.dropped > 0:
        raise ValueError(
            f"the model could not read {positions.dropped} of the hidden symbols, so a string that"
            " hid them would count in a smaller stratum"
        )
    found = _loss_gap(model_log_probabilities, optimal_probabilities, strings, positions)
    length = np.shape(strings)[1]
    expected = tuple(range(1, length + 1))
    if found.stratum_sizes != expected:
        missing = [size for size in expected if size not in found.stratum_sizes]
        reason = (
            f"none hides {', '.join(str(size) for size in missing)}"
            if missing
            else f"some are read at more than {length} positions"
        )
        raise ValueError(
            f"the strings must hide each number of symbols from 1 to {length}, with at least two"
            f" strings for each, but {reason}"
        )
    return found


def _loss_gap(model_log_probabilities, optimal_probabilities, strings, positions) -> LossGap:
    """The stratified loss gap of a model over the optimum, whatever its strata.

    Row k of both arrays is about symbol positions.symbol[k] of string positions.string[k], and the
    column scored is the symbol observed there. The logarithm of the optimum is taken at the
    observed symbols only, so the optimum may give 0 to a symbol not observed. Refused before any
    arithmetic: strings that are not an integer array (N, T); a model array that is not
    (len(positions), X), and an optimum of another shape; positions made for another number of
    strings than N; symbol -1, which has no symbol, and a symbol at or beyond T; an observed symbol
    outside 0 .. X - 1; a model log-probability that is not finite; an optimal probability that is
    not above 0 at an observed symbol; no position at all; and a stratum of fewer than two strings,
    which has no variance.
    """
    strings = np.asarray(strings)
    if not np.issubdtype(strings.dtype, np.integer):
        raise ValueError(f"strings must have an integer dtype, not {strings.dtype}")
    if strings.ndim != 2:
        raise ValueError(f"strings must have two axes (strings, symbols), not {strings.ndim}")
    n, length = strings.shape
    model = np.asarray(model_log_probabilities, dtype=np.float64)
    optimal = np.asarray(optimal_probabilities, dtype=np.float64)
    if model.ndim != 2 or model.shape[0] != len(positions):
        raise ValueError(
            f"the model's log-probabilities must have one row per position, ({len(positions)},"
            f" symbols), not {model.shape}"
        )
    if optimal.shape != model.shape:
        raise ValueError(
            f"the optimal probabilities have shape {optimal.shape} but the model's"
            f" log-probabilities have {model.shape}"
        )
    if positions.strings != n:
        raise ValueError(f"the positions were made for {positions.strings} strings, not {n}")
    if np.any(positions.symbol < 0):
        raise ValueError(
            "symbol -1 is the state before the first symbol and has no symbol to score"
        )
    if np.any(positions.symbol >= length):
        raise ValueError(f"every symbol must be below the string length {length}")
    observed = strings[positions.string, positions.symbol]
    columns = model.shape[1]
    if np.any((observed < 0) | (observed >= columns)):
        raise ValueError(
            f"every observed symbol must lie in 0 .. {columns - 1}, a column of the arrays"
        )
    if not np.all(np.isfinite(model)):
        raise ValueError("every model log-probability must be finite")
    rows = np.arange(len(positions))
    probability = optimal[rows, observed]
    if not np.all(probability > 0):
        raise ValueError("the optimum gives an observed symbol a probability that is not above 0")
    # group: each row's string among those read; stratum: each string's stratum
    _, group, rows_per_string = np.unique(positions.string, return_inverse=True, return_counts=True)
    sizes, stratum, strings_per_stratum = np.unique(
        rows_per_string, return_inverse=True, return_counts=True
    )
    if len(sizes) == 0:
        raise ValueError("there is no position to score")
    if np.any(strings_per_stratum < 2):
        alone = ", ".join(str(size) for size in sizes[strings_per_stratum < 2])
        raise ValueError(
            "a standard error needs at least two strings in each stratum, but the strata of"
            f" {alone} positions per string hold one string each"
        )
    model_code = -model[rows, observed]
    optimal_code = -np.log(probability)
    string_excess, string_model, string_optimal = (
        np.bincount(group, weights=code) / rows_per_string
        for code in (model_code - optimal_code, model_code, optimal_code)
    )
    stratum_excess, stratum_model, stratum_optimal = (
        np.bincount(stratum, weights=value) / strings_per_stratum
        for value in (string_excess, string_model, string_optimal)
    )
    spread = np.bincount(stratum, weights=(string_excess - stratum_excess[stratum]) ** 2)
    variance = spread / (strings_per_stratum - 1)
    return LossGap(
        gap=float(stratum_excess.mean()),
        standard_error=float(np.sqrt((variance / strings_per_stratum).sum()) / len(sizes)),
        model_loss=float(stratum_model.mean()),
        optimal_loss=float(stratum_optimal.mean()),
        strings=len(rows_per_string),
        stratum_sizes=tuple(sizes.tolist()),
        stratum_gaps=tuple(stratum_excess.tolist()),
    )


@dataclass(frozen=True)
class ShareMoved:
    """The share of the way to their targets that an edit moved distributions, pooled over strings.

    A string's a is (after - before) . (target - before) and its b is |target - before|², with
    before and after its distributions without and with the edit. share is sum(a) / sum(b): 1 says
    the distributions moved all the way to their targets, 0 not at all, and a share below 0 says
    they moved away. It is a ratio of sums, not the mean of the strings' shares, so a string whose
    way is short weighs little. standard_error is the ratio's standard error with the string as
    the unit, sqrt(n / (n - 1) * sum((a - share * b)²)) / sum(b), and strings is n, the rows.
    """

    share: float
    standard_error: float
    strings: int


def share_moved(before, after, target) -> ShareMoved:
    """The share of the way from before to target that after moved, pooled over strings.

    before, after and target are float (n, X), one row per string: the distribution before an
    edit, after it, and the one it aims at. Every sum is taken in float64. Refused: arrays of
    different shapes, or without two axes; fewer than two rows, which give no standard error; and
    targets whose squared distances from the befores sum to 0 or less, so there is no way to move.
    """
    before, after, target = (np.asarray(x, dtype=np.float64) for x in (before, after, target))
    if not before.shape == after.shape == target.shape:
        raise ValueError(
            "before, after and target must have one shape, not"
            f" {before.shape}, {after.shape} and {target.shape}"
        )
    if before.ndim != 2:
        raise ValueError(
            f"before, after and target must have two axes (strings, symbols), not {before.ndim}"
        )
    strings = len(before)
    if strings < 2:
        raise ValueError(f"a standard error needs at least two rows, one per string, not {strings}")
    moved = after - before
    way = target - before
    a = (moved * way).sum(axis=1)
    b = (way * way).sum(axis=1)
    total = b.sum()
    if not total > 0:
        raise ValueError(
            f"the targets' squared distances from the befores sum to {total}, not above 0"
        )
    share = a.sum() / total
    spread = strings / (strings - 1) * ((a - share * b) ** 2).sum()
    return ShareMoved(
        share=float(share), standard_error=float(np.sqrt(spread) / total), strings=strings
    )


SAVEABLE_STATISTICS: tuple[type, ...] = (
    Excess,
    DepthCurve,
    ContractionRate,
    Concentration,
    LayerCost,
    LossGap,
    ShareMoved,
)
