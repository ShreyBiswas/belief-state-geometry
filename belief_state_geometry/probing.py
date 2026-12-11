"""Read-outs of targets from a model's activations, and the controls that test them.

A probe is of one of three kinds. An "affine" probe is a least-squares affine map from a layer's
activations to the targets. A "log-coordinate" probe reads out probability vectors: an affine map
into their centred log coordinates, followed by the softmax. A "nonlinear" probe is a small network
with one hidden layer, trained to read out probability vectors through a softmax; it stores no map.

Strings, not rows, are split into a training, a validation and a test part, so every position of a
string falls in the same part. A string's part depends on its index and the seed only, so every
model of a condition is scored on the same test strings. A probe is fitted at every layer on the
training rows, its layer is chosen on the validation rows, and the test rows are only scored. Every
R² is taken against the mean of the training targets.
"""

import operator
import sys
from dataclasses import dataclass
from typing import Any

import numpy as np

from belief_state_geometry.beliefs import Positions
from belief_state_geometry.models import Activations
from belief_state_geometry.processes import Seed, generator
from belief_state_geometry.statistics import r_squared

TRAIN, VALIDATION, TEST = 0, 1, 2
SPREAD_CUTOFF = 1e-10
CONSTANT_CUTOFF = 1e-6
# The relative cut-off of the pseudo-inverse in smallest_edit: read-outs that sum to a constant
# leave one direction of their covariance empty.
EDIT_CUTOFF = 1e-6
FIT_CHUNK_ROWS = 8_192  # rows moved to the device at a time: 268 MB in float64 at width 4,096
LOG_CLIP = 1e-9  # a probability is clipped below at this before its logarithm
NONLINEAR_HIDDEN = 512  # units of the nonlinear probe's one hidden layer
NONLINEAR_STEPS = 400  # full-batch steps of Adam that train it
NONLINEAR_LEARNING_RATE = 1e-3
NONLINEAR_SCALE_FLOOR = 1e-6  # added to each feature's standard deviation before dividing by it

_KINDS = ("affine", "log-coordinate", "nonlinear")


def split_strings(count: int, seed: Seed) -> np.ndarray:
    """The part of each of count strings, int8 (count,): TRAIN, VALIDATION or TEST.

    String i draws the i-th uniform u of the seed's "split" stream and goes to TRAIN if u < 0.6,
    to VALIDATION if u < 0.8, and to TEST otherwise. Its part depends on i and the seed only, not
    on count, so a longer split begins with a shorter one.
    """
    if count < 0:
        raise ValueError(f"count must be at least 0, not {count}")
    u = generator(seed, "split").random(count)
    return np.where(u < 0.6, TRAIN, np.where(u < 0.8, VALIDATION, TEST)).astype(np.int8)


def fit_affine(features, targets) -> tuple[np.ndarray, np.ndarray]:
    """The least-squares affine map from features (n, d) to targets (n, k): weights and intercept.

    Returns weights float64 (d, k) and intercept float64 (k,), so a read-out is
    features @ weights + intercept. The rows are shifted by the first row, so rows that are all
    alike become exact zeros, then centred and standardised. A feature whose spread is at most
    CONSTANT_CUTOFF times the largest spread counts as constant and gets weight exactly 0. The
    normal equations are solved in float64 by an eigendecomposition, keeping only the directions
    whose eigenvalue is above SPREAD_CUTOFF times the largest; the others get no weight. With no
    feature that varies, the read-out is the mean of the targets.

    The fit runs in numpy on the host, unless torch is already imported and finds a GPU: then the
    same arithmetic runs in float64 on the GPU, the rows moved there FIT_CHUNK_ROWS at a time, and
    the results agree with the host's to rounding, amplified by the layer's conditioning.
    """
    _check_fit(features, targets)
    return _solve(_decompose(features, _fit_device()), targets)


def _fit_device() -> str | None:
    """Where the linear fit runs: "cuda" when torch is already imported and finds a GPU, else None.

    None is the host, in numpy. torch is only looked up here once something else has imported it,
    never loaded, so a fit in a process that has not imported torch stays free of it.
    """
    if "torch" not in sys.modules:
        return None
    import torch  # already loaded: a lookup

    return "cuda" if torch.cuda.is_available() else None


def _check_fit(features, targets) -> None:
    """fit_affine's refusals: arrays without two axes, unequal row counts, and values not finite.

    The features are checked as they are, with no float64 copy: a float32 value is finite exactly
    when its widening is.
    """
    x = np.asarray(features)
    y = np.asarray(targets, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2:
        raise ValueError(
            f"features and targets must have two axes (rows, columns), not {x.ndim} and {y.ndim}"
        )
    if len(x) != len(y):
        raise ValueError(f"features have {len(x)} rows but targets have {len(y)}")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("features and targets must be finite")


@dataclass(frozen=True, eq=False)
class _Decomposition:
    """What fit_affine needs of its features before it sees the targets, made by _decompose.

    device is None when the fit runs in numpy on the host; otherwise origin, centre, spread, s, v
    and kept are torch tensors on that device. origin is the first row and centre the mean of the
    rows less origin, float64 (d,). spread marks the features that vary and s is their scale; v
    and kept are the kept eigenvectors and eigenvalues of the Gram matrix of those features
    standardised. s, v and kept are None when no feature varies. On the host z is the rows less
    origin and centre, float64 (n, d), and rows is None. On a device rows holds the features as
    given, read again chunk by chunk for each solve, and z is None.
    """

    device: str | None
    width: int
    origin: Any
    centre: Any
    spread: Any
    s: Any
    v: Any
    kept: Any
    z: np.ndarray | None
    rows: np.ndarray | None


def _decompose(features, device: str | None) -> _Decomposition:
    """The part of the affine fit of features (n, d) that does not depend on the targets.

    With device None it runs in numpy on the host. With a device it runs in float64 torch there:
    the rows are moved FIT_CHUNK_ROWS at a time, a first pass sums them less origin for the
    centre, and a second sums z.T @ z for the Gram matrix, whose diagonal gives the scale. No
    float64 copy of the rows is kept on that path, only a reference to them.
    """
    if device is None:
        x = np.asarray(features, dtype=np.float64)
        origin = x[0].copy()
        z = x - origin  # rows that are all alike become exact zeros
        centre = z.mean(axis=0)
        z -= centre
        scale = np.sqrt((z * z).mean(axis=0))
        spread = scale > CONSTANT_CUTOFF * scale.max()  # the rest are constant: weight exactly 0
        s = v = kept = None
        if spread.any():
            s = scale[spread]
            # the Gram matrix of the standardised features, formed from z with no standardised copy
            gram = (z.T @ z)[np.ix_(spread, spread)] / np.outer(s, s)
            eigenvalues, vectors = np.linalg.eigh(gram)  # ascending
            keep = eigenvalues > SPREAD_CUTOFF * eigenvalues[-1]
            v, kept = vectors[:, keep], eigenvalues[keep]
        return _Decomposition(device, x.shape[1], origin, centre, spread, s, v, kept, z, None)

    import torch

    rows = np.asarray(features)  # the rows given: an array is not copied
    n, width = rows.shape
    origin = torch.tensor(np.asarray(rows[0]), dtype=torch.float64, device=device)
    centre = torch.zeros(width, dtype=torch.float64, device=device)
    for (chunk,) in _chunks(device, rows):
        centre += (chunk - origin).sum(dim=0)  # rows that are all alike sum to exact zeros
    centre /= n
    gram = torch.zeros((width, width), dtype=torch.float64, device=device)
    for (chunk,) in _chunks(device, rows):
        z = chunk - origin - centre
        gram += z.T @ z
    scale = torch.sqrt(torch.diagonal(gram) / n)
    spread = scale > CONSTANT_CUTOFF * scale.max()  # the rest are constant: weight exactly 0
    s = v = kept = None
    if spread.any():
        s = scale[spread]
        standardised = gram[spread][:, spread] / torch.outer(s, s)
        try:
            eigenvalues, vectors = torch.linalg.eigh(standardised)  # ascending
        except torch.linalg.LinAlgError:
            # torch's eigh can fail on a matrix with many repeated eigenvalues, such as that of a
            # layer whose rows take a few values; LAPACK on the host decomposes the same matrix
            on_host = np.linalg.eigh(standardised.cpu().numpy())
            eigenvalues, vectors = (torch.tensor(array, device=device) for array in on_host)
        keep = eigenvalues > SPREAD_CUTOFF * eigenvalues[-1]
        v, kept = vectors[:, keep], eigenvalues[keep]
    return _Decomposition(device, width, origin, centre, spread, s, v, kept, None, rows)


def _solve(decomposition: _Decomposition, targets) -> tuple[np.ndarray, np.ndarray]:
    """The weights float64 (d, k) and intercept float64 (k,) of the fit of targets (n, k).

    The targets' mean is taken in numpy on the host on either path, so where no feature varies the
    intercept is that mean exactly. On a device the cross products take one more pass over the
    rows, and the weights and intercept are formed there and returned as numpy arrays.
    """
    d = decomposition
    y = np.asarray(targets, dtype=np.float64)
    y_mean = y.mean(axis=0)
    if d.device is None:
        weights = np.zeros((d.width, y.shape[1]))
        if d.v is not None:
            cross = (d.z.T @ (y - y_mean))[d.spread] / d.s[:, None]
            weights[d.spread] = d.v @ ((d.v.T @ cross) / d.kept[:, None]) / d.s[:, None]
        intercept = y_mean - (d.origin + d.centre) @ weights
        return weights, intercept

    import torch

    mean = torch.tensor(y_mean, dtype=torch.float64, device=d.device)
    weights = torch.zeros((d.width, y.shape[1]), dtype=torch.float64, device=d.device)
    if d.v is not None:
        cross = torch.zeros((d.width, y.shape[1]), dtype=torch.float64, device=d.device)
        for chunk, y_chunk in _chunks(d.device, d.rows, y):
            cross += (chunk - d.origin - d.centre).T @ (y_chunk - mean)
        cross = cross[d.spread] / d.s[:, None]
        weights[d.spread] = d.v @ ((d.v.T @ cross) / d.kept[:, None]) / d.s[:, None]
    intercept = mean - (d.origin + d.centre) @ weights
    return weights.cpu().numpy(), intercept.cpu().numpy()


def _chunks(device: str, *arrays):
    """The same FIT_CHUNK_ROWS rows of each array at a time, as float64 torch tensors on the device.

    Each chunk is moved in its own dtype, so float32 rows cross at four bytes a value, and is
    widened to float64 on the device; a float32 value widens exactly wherever it is widened.
    torch.tensor copies, so the read-only rows of a memory-mapped layer serve as they are.
    """
    import torch

    step = FIT_CHUNK_ROWS
    for lo in range(0, len(arrays[0]), step):
        yield [
            torch.tensor(np.asarray(array[lo : lo + step]), device=device).to(torch.float64)
            for array in arrays
        ]


def log_coordinates(beliefs) -> np.ndarray:
    """The centred log coordinates of probability vectors (n, k): float64 (n, k), rows summing to 0.

    Each entry is clipped below at LOG_CLIP before its logarithm, so an entry of 0 has a finite
    coordinate, and each row's mean is then taken off. softmax is the inverse for rows whose
    entries are all above LOG_CLIP. An array without two axes, or with an entry below 0, is
    refused.
    """
    b = np.asarray(beliefs, dtype=np.float64)
    if b.ndim != 2:
        raise ValueError(f"beliefs must have two axes (rows, columns), not {b.ndim}")
    if (b < 0).any():
        raise ValueError("beliefs must be probabilities, with no entry below 0")
    logs = np.log(np.clip(b, LOG_CLIP, None))
    return logs - logs.mean(axis=1, keepdims=True)


def softmax(coordinates) -> np.ndarray:
    """The probability vectors of coordinates (n, k): float64 (n, k), rows summing to 1.

    Each row's maximum is taken off before the exponential, so large coordinates do not overflow;
    the exponentials are then divided by their row sum.
    """
    c = np.asarray(coordinates, dtype=np.float64)
    e = np.exp(c - c.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


@dataclass(frozen=True, eq=False)
class Probe:
    """A read-out fitted at every layer of one condition, with the layer chosen on validation rows.

    layers names the layers in order, and layer and layer_index give the chosen one. test_r2 is
    the test R² there; validation_r2 and test_r2_by_layer hold every layer's, float64 (L,).
    weights (L, d, k) and intercepts (L, k) are each layer's map (for a "log-coordinate" probe, the
    map into the log coordinates of the targets), or None for a kind that stores no linear map
    ("nonlinear"). baseline is the mean of the training targets, float64 (k,), against which every
    R² is taken. test_rows are the ascending row numbers of the test positions in the condition,
    and test_strings and test_symbols are those positions' string and symbol, all int64 (n_test,).
    test_targets and test_readouts are the targets there and the chosen layer's read-outs, float64
    (n_test, k), never clipped. row_counts and string_counts count the rows, and the strings with
    rows, of the training, validation and test parts. seed is the split seed, as given.
    """

    kind: str
    seed: Seed
    layers: tuple[str, ...]
    layer: str
    layer_index: int
    test_r2: float
    validation_r2: np.ndarray
    test_r2_by_layer: np.ndarray
    weights: np.ndarray | None
    intercepts: np.ndarray | None
    baseline: np.ndarray
    test_rows: np.ndarray
    test_strings: np.ndarray
    test_symbols: np.ndarray
    test_targets: np.ndarray
    test_readouts: np.ndarray
    row_counts: tuple[int, int, int]
    string_counts: tuple[int, int, int]

    def predict(self, features: np.ndarray, layer: str | None = None) -> np.ndarray:
        """The read-out of features (n, d) by the map of the named layer, or of the chosen one.

        Returns float64 (n, k): the affine map, and for a "log-coordinate" probe the softmax of
        it. A probe that stores no map is refused.
        """
        if self.weights is None or self.intercepts is None:
            raise ValueError(f"a {self.kind!r} probe stores no linear map to predict with")
        if layer is None:
            index = self.layer_index
        elif layer in self.layers:
            index = self.layers.index(layer)
        else:
            raise ValueError(f"the probe has no layer {layer!r}; its layers are {self.layers}")
        linear = (
            np.asarray(features, dtype=np.float64) @ self.weights[index] + self.intercepts[index]
        )
        return softmax(linear) if self.kind == "log-coordinate" else linear

    def at_test_rows(self, array: np.ndarray) -> np.ndarray:
        """The test rows of an array with one row per position of the probe's condition.

        An array of any other length is refused, so one from another condition, or one already
        cut to the test rows, is not cut again.
        """
        rows = sum(self.row_counts)
        if len(array) != rows:
            raise ValueError(
                f"the array has {len(array)} rows, but the probe's condition has {rows} positions"
            )
        return array[self.test_rows]


def fit_probe(
    activations: Activations, targets, positions: Positions, kind: str = "affine", *, seed: Seed
) -> Probe:
    """Fit a read-out of targets (R, k) at every layer, and choose the layer on validation rows.

    activations has one array (R, width) per layer and targets one row per position, with rows
    grouped by string. The strings are split by split_strings(positions.strings, seed). One layer
    is in memory at a time: it is read once, as float32 copies of the rows of its three parts,
    which together are the whole layer, and a non-finite value in them is refused. The fit widens
    the training rows to float64, on the host as a copy or on a GPU a chunk at a time, and the
    read-outs widen the validation and test rows. At each layer a read-out is fitted on the
    training rows, by kind:

    "affine"          the map fitted by fit_affine to the targets; it takes any targets.
    "log-coordinate"  the map fitted by fit_affine to the log_coordinates of the targets; its
                      read-out is the softmax of the map.
    "nonlinear"       a network with one hidden layer of NONLINEAR_HIDDEN units, fitted by
                      NONLINEAR_STEPS full-batch steps of Adam to the squared error of its softmax;
                      each layer's initial weights are drawn from the seed and the layer's index.
                      It stores no map.

    The last two kinds read out probabilities, so their targets must be probabilities: at least
    0, each row summing to 1 within 1e-9. Each layer's validation and test read-outs are scored by
    r_squared against the mean of the training targets. The chosen layer has the highest
    validation R², the earliest on ties; test values never enter the choice. The test part must
    hold rows from at least two strings, so a standard error across test strings can be taken.
    """
    if kind not in _KINDS:
        raise ValueError(f"kind must be one of {_KINDS}, not {kind!r}")
    targets = _targets(targets, positions)
    if len(activations) == 0:
        raise ValueError("at least one layer is needed")
    widths = set()
    for index in range(len(activations)):
        rows, width = np.shape(activations[index])
        if rows != len(positions):
            raise ValueError(
                f"layer {index} has {rows} rows but there are {len(positions)} positions"
            )
        widths.add(width)
    if len(widths) > 1:
        raise ValueError(f"every layer must have the same width, not {sorted(widths)}")
    if not np.isfinite(targets).all():
        raise ValueError("the targets must be finite")
    if kind != "affine" and ((targets < 0).any() or np.any(np.abs(targets.sum(axis=1) - 1) > 1e-9)):
        raise ValueError(
            f"a {kind!r} probe reads out probabilities, so its targets must be probabilities: "
            "at least 0, each row summing to 1 within 1e-9"
        )
    if np.any(np.diff(positions.string) < 0):
        raise ValueError("the rows must be grouped by string, with positions.string non-decreasing")
    train, validation, test = _part_rows(positions, seed)
    for name, rows in zip(
        ("training", "validation", "test"), (train, validation, test), strict=True
    ):
        if len(rows) == 0:
            raise ValueError(f"the {name} part holds no rows")
    count = len(np.unique(positions.string[test]))
    if count < 2:
        raise ValueError(
            f"at least two test strings with rows are needed; the test part holds {count}"
        )
    layers = _layer_names(activations)

    baseline = targets[train].mean(axis=0)  # for the last two kinds, the mean of the probabilities
    # the targets of the affine fit: for a "log-coordinate" probe, their log coordinates
    affine_targets = log_coordinates(targets[train]) if kind == "log-coordinate" else targets[train]
    seed_parts = seed if isinstance(seed, tuple) else (seed,)
    validation_r2 = np.empty(len(layers))
    test_r2_by_layer = np.empty(len(layers))
    weights, intercepts, readouts = [], [], []
    for index in range(len(layers)):
        layer = activations[index]  # read once, by the rows of each part
        on_train, at_validation, at_test = (
            np.asarray(layer[rows], dtype=np.float32) for rows in (train, validation, test)
        )
        if not all(np.isfinite(rows).all() for rows in (on_train, at_validation, at_test)):
            raise ValueError(f"layer {index} has a non-finite activation")
        if kind == "nonlinear":
            on_validation, on_test = _fit_nonlinear(
                on_train, targets[train], (at_validation, at_test), (*seed_parts, index)
            )
        else:
            layer_weights, layer_intercept = fit_affine(on_train, affine_targets)
            on_validation, on_test = (
                np.asarray(rows, dtype=np.float64) @ layer_weights + layer_intercept
                for rows in (at_validation, at_test)
            )
            if kind == "log-coordinate":
                on_validation, on_test = softmax(on_validation), softmax(on_test)
            weights.append(layer_weights)
            intercepts.append(layer_intercept)
        validation_r2[index] = r_squared(targets[validation], on_validation, baseline)
        test_r2_by_layer[index] = r_squared(targets[test], on_test, baseline)
        readouts.append(on_test)
        del layer, on_train, at_validation, at_test  # one layer's rows in memory at a time
    if not np.isfinite(validation_r2).all():
        raise ValueError(f"a validation R² is not finite: {validation_r2.tolist()}")
    layer_index = int(np.argmax(validation_r2))
    return Probe(
        kind=kind,
        seed=seed,
        layers=layers,
        layer=layers[layer_index],
        layer_index=layer_index,
        test_r2=float(test_r2_by_layer[layer_index]),
        validation_r2=validation_r2,
        test_r2_by_layer=test_r2_by_layer,
        weights=None if kind == "nonlinear" else np.stack(weights),
        intercepts=None if kind == "nonlinear" else np.stack(intercepts),
        baseline=baseline,
        test_rows=test.astype(np.int64),
        test_strings=positions.string[test],
        test_symbols=positions.symbol[test],
        test_targets=targets[test],
        test_readouts=readouts[layer_index],
        row_counts=(len(train), len(validation), len(test)),
        string_counts=tuple(
            len(np.unique(positions.string[rows])) for rows in (train, validation, test)
        ),
    )


def _fit_nonlinear(
    on_train: np.ndarray, targets: np.ndarray, scored: tuple[np.ndarray, ...], seed: Seed
) -> tuple[np.ndarray, ...]:
    """The nonlinear read-out fitted on the training rows: its read-outs of each array of rows in
    scored, float64."""
    import torch

    mean = on_train.mean(axis=0, dtype=np.float64)
    scale = on_train.std(axis=0, dtype=np.float64) + NONLINEAR_SCALE_FLOOR  # population std
    device = _fit_device() or "cpu"

    def standard(rows):
        return torch.tensor((rows - mean) / scale, dtype=torch.float32, device=device)

    # the one draw from torch's global generator, inside fork_rng, which restores it after
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(generator(seed, "nonlinear probe").integers(0, 2**63 - 1)))
        network = torch.nn.Sequential(
            torch.nn.Linear(on_train.shape[1], NONLINEAR_HIDDEN),
            torch.nn.ReLU(),
            torch.nn.Linear(NONLINEAR_HIDDEN, targets.shape[1]),
        )
    network.to(device)  # built on the CPU, so a fit on a GPU starts from the same weights
    inputs = standard(on_train)
    wanted = torch.tensor(targets, dtype=torch.float32, device=device)
    # torch's default betas and eps
    optimiser = torch.optim.Adam(network.parameters(), lr=NONLINEAR_LEARNING_RATE)
    for _ in range(NONLINEAR_STEPS):  # full batch; the module global, read at call time
        optimiser.zero_grad()
        loss = torch.mean((torch.softmax(network(inputs), dim=1) - wanted) ** 2)
        loss.backward()
        optimiser.step()
    with torch.no_grad():
        return tuple(
            torch.softmax(network(standard(rows)), dim=1).double().cpu().numpy() for rows in scored
        )


def shuffled_control(
    probe: Probe,
    activations: Activations,
    targets,
    positions: Positions,
    *,
    seed: Seed,
    draws: int = 5,
) -> np.ndarray:
    """The test R² of the probe refitted on targets shuffled between strings, float64 (draws,).

    The activations, targets and positions must be those of the condition the probe was fitted
    on. In each draw, whole strings' blocks of targets are permuted within each part, among the
    strings with the same number of rows, keeping the order of rows inside a string. A string that
    shares its row count with no other string of its part stays in place. The map is refitted at
    the probe's chosen layer only, on the permuted training rows, and the permuted test rows are
    scored against the permuted training mean. The training rows are decomposed once, and each
    draw is a solve against them. One generator, for the seed and the purpose "shuffled control",
    serves every draw. Refused when fewer than half of the test rows belong to strings that have a
    partner of equal row count.
    """
    total_rows = sum(probe.row_counts)
    if len(positions) != total_rows:
        raise ValueError(
            f"there are {len(positions)} positions, but the probe's condition has {total_rows}"
        )
    parts = _part_rows(positions, probe.seed)
    train, test = parts[TRAIN], parts[TEST]
    if not np.array_equal(test, probe.test_rows):
        raise ValueError("the test rows differ from the probe's: this is another condition")
    if _layer_names(activations) != probe.layers:
        raise ValueError(f"the layers {activations.layers} are not the probe's {probe.layers}")
    rows = np.shape(activations[probe.layer_index])[0]
    if rows != len(positions):
        raise ValueError(
            f"layer {probe.layer!r} has {rows} rows but there are {len(positions)} positions"
        )
    draws = operator.index(draws)
    if draws < 1:
        raise ValueError(f"draws must be at least 1, not {draws}")
    if probe.kind != "affine":
        raise ValueError(
            f"the shuffled control refits an affine map, so it cannot serve a {probe.kind!r} probe"
        )
    targets = _targets(targets, positions)

    first = np.flatnonzero(np.r_[True, positions.string[1:] != positions.string[:-1]])
    count = np.diff(np.r_[first, len(positions)])  # rows of each string
    in_part = [np.isin(first, rows) for rows in parts]  # each string's part, by its first row
    sizes, members = np.unique(count[in_part[TEST]], return_counts=True)
    partnered = int((sizes * members)[members > 1].sum())  # rows of test strings with a partner
    total = len(test)
    if 2 * partnered < total:
        raise ValueError(
            f"only {partnered} of {total} test rows belong to strings with a partner of equal row "
            "count; at least half are needed"
        )

    layer = activations[probe.layer_index]
    on_train = np.asarray(layer[train])  # as they are: float32, never a float64 copy
    on_test = np.asarray(layer[test], dtype=np.float64)
    _check_fit(on_train, targets[train])
    decomposition = _decompose(on_train, _fit_device())
    rng = generator(seed, "shuffled control")
    scores = np.empty(draws)
    for draw in range(draws):
        permuted = targets.copy()
        for p in (TRAIN, VALIDATION, TEST):
            for c in np.unique(count):  # ascending
                block = first[in_part[p] & (count == c)]
                if len(block) < 2:
                    continue
                rows = block[:, None] + np.arange(c)
                permuted[rows] = targets[rows[rng.permutation(len(block))]]
        weights, intercept = _solve(decomposition, permuted[train])
        scores[draw] = r_squared(
            permuted[test], on_test @ weights + intercept, permuted[train].mean(axis=0)
        )
    return scores


def apply_probe(
    probe: Probe, activations: Activations, targets, positions: Positions
) -> np.ndarray:
    """The test R² of the probe's map at every layer, on a condition, float64 (L,).

    The condition may be another than the one the probe was fitted on. It is split by the probe's
    seed, and each layer's read-out of its test rows is scored against its own mean training
    target.
    """
    if probe.weights is None or probe.intercepts is None:
        raise ValueError(f"a {probe.kind!r} probe stores no linear map to apply")
    if _layer_names(activations) != probe.layers:
        raise ValueError(f"the layers {activations.layers} are not the probe's {probe.layers}")
    targets = _targets(targets, positions)
    if targets.shape[1] != probe.weights.shape[2]:
        raise ValueError(
            f"the targets have {targets.shape[1]} columns but the probe reads out "
            f"{probe.weights.shape[2]}"
        )
    width = probe.weights.shape[1]
    for index, name in enumerate(probe.layers):
        rows, found = np.shape(activations[index])
        if found != width:
            raise ValueError(f"layer {name!r} has width {found}, but the probe's is {width}")
        if rows != len(positions):
            raise ValueError(
                f"layer {name!r} has {rows} rows but there are {len(positions)} positions"
            )
    parts = _part_rows(positions, probe.seed)
    train, test = parts[TRAIN], parts[TEST]
    for name, part in (("training", train), ("test", test)):
        if len(part) == 0:
            raise ValueError(f"the {name} part holds no rows")
    baseline = targets[train].mean(axis=0)
    scores = np.empty(len(probe.layers))
    for index, name in enumerate(probe.layers):
        scores[index] = r_squared(
            targets[test], probe.predict(activations[index][test], name), baseline
        )
    return scores


def smallest_edit(probe: Probe, layer: str, stream, change) -> tuple[np.ndarray, np.ndarray]:
    """The edits of a stream that move the probe's read-out by change where they can; their sizes.

    stream is float (R, d), the layer's activations at a sample of positions, R >= 2, over all of
    which the covariance is taken; change is float (n, k), the move wanted in the read-out, one
    row per edit. Of the edits that make a move, the one returned is the smallest when measured in
    the stream's own covariance, not in Euclidean length. With w the probe's weights at the layer,
    centred = stream - its mean, b = centred @ w, cov_b = b.T @ b / R (k, k), cov_bh = b.T @
    centred / R (k, d), and inverse the pseudo-inverse of cov_b with relative cut-off EDIT_CUTOFF:

        edits = change @ inverse @ cov_bh, float64 (n, d)
        size = the square root of each row's change @ inverse @ change, float64 (n,)

    A size is in standard deviations of the stream's natural spread along the edit. edits @ w is
    change projected onto the span of cov_b: the directions along which the probe's read-outs vary
    over the stream, those whose variance is above EDIT_CUTOFF times the largest. So the read-out
    moves by change exactly when change lies in that span, and otherwise by the part of change
    that lies in it. Read-outs that sum to 1 do not vary along (1, ..., 1), so a change whose rows
    do not sum to 0 loses at least its row mean; a probe whose read-outs vary along fewer
    directions moves less of change, and one whose read-outs do not vary moves none of it. Nothing
    here measures the move made: compare edits @ w with change for that. No d by d matrix is
    formed. Refused: a probe that is not "affine", whose read-out does not move linearly with the
    stream, or that stores no map; a layer the probe does not have; a stream of another width than
    the probe's, or with fewer than two rows; and change with another number of columns than the
    probe's read-out.
    """
    if probe.kind != "affine" or probe.weights is None:
        stores = "" if probe.weights is not None else " that stores no map"
        raise ValueError(
            "the edit needs an affine probe, whose read-out moves linearly with the stream,"
            f" not a {probe.kind!r} probe{stores}"
        )
    if layer not in probe.layers:
        raise ValueError(f"the probe has no layer {layer!r}; its layers are {probe.layers}")
    w = probe.weights[probe.layers.index(layer)]
    width, columns = w.shape
    stream = np.asarray(stream, dtype=np.float64)
    if stream.ndim != 2 or stream.shape[1] != width:
        raise ValueError(
            f"the stream must have shape (rows, {width}), the probe's width at {layer!r}, not"
            f" {stream.shape}"
        )
    rows = len(stream)
    if rows < 2:
        raise ValueError(f"the stream's covariance needs at least two rows, not {rows}")
    change = np.asarray(change, dtype=np.float64)
    if change.ndim != 2 or change.shape[1] != columns:
        raise ValueError(
            f"change must have shape (edits, {columns}), the probe's read-out at {layer!r}, not"
            f" {change.shape}"
        )
    centred = stream - stream.mean(axis=0)
    b = centred @ w
    cov_b = b.T @ b / rows
    cov_bh = b.T @ centred / rows
    inverse = np.linalg.pinv(cov_b, rcond=EDIT_CUTOFF, hermitian=True)
    edits = change @ inverse @ cov_bh
    # can round to a tiny negative for a change along the empty direction, whose root would warn
    quadratic = np.einsum("nk,kl,nl->n", change, inverse, change)
    return edits, np.sqrt(np.maximum(quadratic, 0.0))


def _part_rows(positions: Positions, seed: Seed) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The ascending row numbers of the training, validation and test parts, in that order.

    Each row falls in the part of its string under split_strings(positions.strings, seed).
    """
    part = split_strings(positions.strings, seed)[positions.string]
    train, validation, test = (np.flatnonzero(part == p) for p in (TRAIN, VALIDATION, TEST))
    return train, validation, test


def _targets(targets, positions: Positions) -> np.ndarray:
    """The targets as float64, after checking they are 2-D with one row per position."""
    targets = np.asarray(targets, dtype=np.float64)
    if targets.ndim != 2:
        raise ValueError(f"targets must have two axes (positions, k), not {targets.ndim}")
    if len(targets) != len(positions):
        raise ValueError(f"there are {len(targets)} targets but {len(positions)} positions")
    return targets


def _layer_names(activations) -> tuple[str, ...]:
    """The names of the layers; activations that do not name them are refused."""
    if not hasattr(activations, "layers"):
        raise TypeError("activations must name their layers, as Activations does")
    return tuple(activations.layers)
