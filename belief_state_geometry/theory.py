"""Closed forms for the beliefs inside a run of hidden symbols.

A hidden symbol tells nothing about the state, so across it the belief only moves by the
transition W. Inside a run of hidden symbols the two-sided belief therefore depends on the
visible symbols only through the forward row where the run begins and the backward row where it
ends. The run law states this for any process. For a process whose hidden step pulls every belief
straight toward its start at one rate, the two-anchor law writes the same belief as a product of
two offsets from the start, each shrunk by that rate once per step to its end of the run.

Every law here takes the arguments of two_sided_beliefs and returns its layout.
"""

import numpy as np

from belief_state_geometry.beliefs import Positions, _backward, _forward, _hidden_runs
from belief_state_geometry.processes import Process


def belief_update_spectrum(process: Process) -> np.ndarray:
    """The eigenvalues of the hidden step on offsets between beliefs, complex128 (S - 1,).

    The hidden step is v -> v @ W, taken on offsets that sum to zero in the basis e_i - e_last.
    The eigenvalues are sorted by descending modulus, rounded to 12 decimals, then by ascending
    angle.
    """
    step = process.transition.T
    on_offsets = step[:-1, :-1] - step[:-1, -1:]
    spectrum = np.linalg.eigvals(on_offsets).astype(complex)
    order = np.lexsort((np.angle(spectrum), -np.round(np.abs(spectrum), 12)))
    return spectrum[order]


def contraction(process: Process) -> float:
    """The contraction factor λ: a hidden step multiplies a belief's offset from the start by it.

    This is defined when W = λ I + (1 - λ) 1 start^T, so that a hidden step takes a belief v to
    start + λ (v - start). Then every eigenvalue of the hidden step is λ. Refuses any other process,
    including a process of that shape whose start is not the distribution it is pulled toward.
    """
    spectrum = belief_update_spectrum(process)
    if np.any(np.abs(spectrum.imag) > 1e-12):
        raise ValueError(f"{process.name}: the hidden step has complex eigenvalues {spectrum}")
    if np.ptp(spectrum.real) > 1e-12:
        raise ValueError(f"{process.name}: the hidden step has unequal eigenvalues {spectrum.real}")
    rate = float(spectrum.real.mean())
    states = process.states
    pulled = rate * np.eye(states) + (1 - rate) * np.outer(np.ones(states), process.start)
    if np.abs(process.transition - pulled).max() > 1e-12:
        raise ValueError(
            f"{process.name}: the hidden step does not pull every belief toward the start"
            f" at rate {rate}"
        )
    return rate


def run_law_beliefs(process: Process, strings, hidden, at: Positions | None = None) -> np.ndarray:
    """P(state | every visible symbol of the string), from the ends of the hidden run only.

    For a row r of a hidden run, between the row first before its first hidden symbol and the row
    last entered on its last one, the belief is
    normalise((forward[first] @ W^(r - first)) * (backward[last] @ (W^(last - r)).T)). Rows
    outside a run have first = last = r. Holds for any process. The layout is that of
    two_sided_beliefs.
    """
    forward, backward, runs = _passes_and_runs(process, strings, hidden, at)
    powers = _transition_powers(process, np.shape(strings)[1])
    depth, remaining = runs.row - runs.first, runs.last - runs.row
    from_first = forward[runs.string, runs.first]
    from_last = backward[runs.string, runs.last]
    carried_forward = np.empty_like(from_first)
    for steps in np.unique(depth):
        chosen = depth == steps
        carried_forward[chosen] = from_first[chosen] @ powers[steps]
    carried_back = np.empty_like(from_last)
    for steps in np.unique(remaining):
        chosen = remaining == steps
        carried_back[chosen] = from_last[chosen] @ powers[steps].T
    return _normalise(carried_forward * carried_back).reshape(runs.shape + (process.states,))


def two_anchor_beliefs(
    process: Process, strings, hidden, at: Positions | None = None
) -> np.ndarray:
    """P(state | every visible symbol of the string), as a product of two offsets from the start.

    For a row r of a hidden run, between the row first before its first hidden symbol and the row
    last entered on its last one, the belief is normalise(left * right / start). The left factor
    is start + λ^d (a - start) at depth d = r - first, where the left anchor a is the forward row
    at first. The right factor is start + λ^e (b - start), where the right anchor b is P(state |
    the visible symbol after the run and every visible symbol after it) at the row entered on that
    symbol, e steps after r, and is the start itself when the run reaches the end of the string.
    Rows outside a run have first = last = r. Each factor is evaluated as
    (1 - λ^k) start + λ^k anchor, which keeps the small probabilities of an anchor that forming
    anchor - start would round away.

    Holds when the hidden step pulls every belief toward the start by one factor λ (contraction),
    the start is stationary, and each symbol is emitted by the state it moves into. Refuses any
    other process. The layout is that of two_sided_beliefs.
    """
    rate = _two_anchor_contraction(process)
    start = process.start
    forward, backward, runs = _passes_and_runs(process, strings, hidden, at)
    left_anchor = forward[runs.string, runs.first]
    right_anchor = np.tile(start, (len(runs.row), 1))
    anchored = runs.next_symbol >= 0
    # entered[x, u]: P(emit x and move to u), from a state drawn from the start.
    entered = np.einsum("s,xsu->xu", start, process.emit_and_move)
    right_anchor[anchored] = _normalise(
        entered[runs.next_symbol[anchored]]
        * backward[runs.string[anchored], runs.next_row[anchored]]
    )
    left_factor = rate ** (runs.row - runs.first)[:, None]
    right_factor = rate ** (runs.next_row - runs.row)[:, None]
    left = (1 - left_factor) * start + left_factor * left_anchor
    right = (1 - right_factor) * start + right_factor * right_anchor
    return _normalise(left * right / start).reshape(runs.shape + (process.states,))


def _two_anchor_contraction(process: Process) -> float:
    """The contraction factor of a process the two-anchor law holds for; refuses any other."""
    rate = contraction(process)
    start, transition, emit_and_move = process.start, process.transition, process.emit_and_move
    if np.abs(start @ transition - start).max() > 1e-12:
        raise ValueError(f"{process.name}: the start is not stationary")
    with np.errstate(divide="ignore", invalid="ignore"):
        emission = np.einsum("s,xsu->ux", start, emit_and_move) / (start @ transition)[:, None]
    destination_emitting = np.einsum("su,ux->xsu", transition, emission)
    # A state the start gives no weight makes the emission NaN, which is refused here too.
    if not np.abs(emit_and_move - destination_emitting).max() <= 1e-12:
        raise ValueError(
            f"{process.name}: symbols are not emitted by the state moved into,"
            " or the start gives some state no weight"
        )
    return rate


def _passes_and_runs(process: Process, strings, hidden, at: Positions | None):
    """The forward and backward passes, and the hidden run around each row asked for."""
    forward = _forward(process, strings, hidden)
    backward = _backward(process, strings, hidden)
    return forward, backward, _hidden_runs(at, strings, hidden)


def _transition_powers(process: Process, length: int) -> np.ndarray:
    """W^0 .. W^length, float64, stacked along the first axis."""
    transition = process.transition
    powers = [np.eye(process.states)]
    for _ in range(length):
        powers.append(powers[-1] @ transition)
    return np.stack(powers)


def _normalise(rows: np.ndarray) -> np.ndarray:
    return rows / rows.sum(axis=-1, keepdims=True)
