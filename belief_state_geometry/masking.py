"""Masks that choose which symbols of each string are hidden.

Every function takes the shape (N, T) of the strings it is given and returns a fresh boolean array
of that shape, True where a symbol is hidden. Symbol values are never read.
"""

import math
import operator

import numpy as np

from belief_state_geometry.processes import Seed, generator


def _shape(strings) -> tuple[int, int]:
    """The shape (N, T) of the strings; refuses anything that is not 2-D."""
    shape = np.asarray(strings).shape
    if len(shape) != 2:
        raise ValueError(f"strings must have two axes (strings, symbols), not {len(shape)}")
    return shape


def _count(count) -> int:
    """count as a Python int, so arithmetic on it cannot overflow; refuses a float or a bool."""
    if not isinstance(count, bool | np.bool_):
        try:
            return operator.index(count)
        except TypeError:
            pass
    raise ValueError(f"count must be an integer, not {count!r}")


def hide_nothing(strings) -> np.ndarray:
    """Hide no symbol."""
    return np.zeros(_shape(strings), dtype=bool)


def hide_suffix(strings, count: int) -> np.ndarray:
    """Hide the last count symbols of every string, symbols T - count .. T - 1. Draws nothing."""
    count = _count(count)
    N, T = _shape(strings)
    if not 0 <= count <= T:
        raise ValueError(f"count must lie in 0 <= count <= {T}, not {count}")
    hidden = np.zeros((N, T), dtype=bool)
    hidden[:, T - count :] = True
    return hidden


def hide_scattered(strings, count: int | np.ndarray, seed: Seed) -> np.ndarray:
    """Hide count symbols of each string, uniformly over the subsets of that size.

    count is one integer for every string, or an integer array with one entry per string, each in
    0 .. T. Each string draws T uniforms and hides the symbols that hold its count smallest. The
    uniforms are drawn in one row-major call, so row i is the same however many rows are drawn.
    """
    if np.ndim(count) == 0:
        count = _count(count)
    N, T = _shape(strings)
    given = np.asarray(count)
    if not np.issubdtype(given.dtype, np.integer):
        raise ValueError(f"count must be an integer or an integer array, not {count!r}")
    if given.shape not in ((), (N,)):
        raise ValueError(f"count must be one integer or have shape ({N},), not {given.shape}")
    counts = np.broadcast_to(given, (N,))
    if not np.all((counts >= 0) & (counts <= T)):
        raise ValueError(f"every count must lie in 0 <= count <= {T}, not {count!r}")
    u = generator(seed, "hide_scattered").random((N, T))
    return u.argsort(axis=1).argsort(axis=1) < counts[:, None]


def hide_each_count(strings, seed: Seed) -> np.ndarray:
    """Hide each number of symbols from 1 to T in as many strings, at random places.

    The N strings are taken in T equal blocks, in order: the strings of the first block hide one
    symbol each, those of the next two, and so on to T. Each string's hidden symbols are those
    hide_scattered draws for its count with this seed. This is the stratified design
    statistics.masked_loss_gap measures a model on. Refuses N that is not a positive multiple
    of T.
    """
    N, T = _shape(strings)
    if T < 1 or N == 0 or N % T != 0:
        raise ValueError(
            f"the number of strings must be a positive multiple of their length {T}, not {N}"
        )
    return hide_scattered(strings, np.repeat(np.arange(1, T + 1), N // T), seed)


def hide_terminal_share(strings, count: int, share: float, seed: Seed) -> np.ndarray:
    """Hide count symbols of each string, placing on average share * count of them at its end.

    share is the share of the hidden symbols placed in the run that ends the string; the rest lie
    elsewhere. Share 1 is hide_suffix. Between 0 and 1, the hidden run that ends each string has
    floor(share * count) or floor(share * count) + 1 symbols, with mean share * count, and the
    other hidden symbols form interior runs that differ in length by at most one and are separated
    by visible symbols. At least two visible symbols come before a terminal run, so between the two
    ends count may be at most T - 2. The law is in _terminal_share_from_uniforms. Share 0 places
    none in that run: it is hide_scattered with the same seed, which scatters every hidden symbol
    over the whole string, so some still fall at its end by chance.
    """
    count = _count(count)
    N, T = _shape(strings)
    if not 0 <= share <= 1:
        raise ValueError(f"share must lie in 0 <= share <= 1, not {share}")
    if not 0 <= count <= T:
        raise ValueError(f"count must lie in 0 <= count <= {T}, not {count}")
    if count == 0:
        return hide_nothing(strings)
    if share == 1:
        return hide_suffix(strings, count)
    if share == 0:
        return hide_scattered(strings, count, seed)
    if count > T - 2:
        raise ValueError(f"a share strictly between 0 and 1 needs count <= {T - 2}, not {count}")
    u = generator(seed, "hide_terminal_share").random((N, _terminal_share_columns(count, share, T)))
    return _terminal_share_from_uniforms(u, count, share, T)


def _terminal_share_columns(count: int, share: float, length: int) -> int:
    """The number of uniforms each string needs under the composite law, 1 + k_target + T - n.

    k_sc is the mean number of hidden runs when n of T symbols are hidden at random, and at least 1.
    k_target, the most interior runs the law uses, is k_sc ** (1 - share) rounded half to even and
    clipped to 1 .. T - n - 1. Column 0 sets the terminal run, the next k_target columns choose
    which interior runs are longer, and the last T - n columns place the interior runs among the
    visible symbols.
    """
    n, T = count, length
    k_sc = max(1.0, n * (T - n + 1) / T)
    k_target = int(np.clip(round(float(k_sc ** (1.0 - share))), 1, T - n - 1))  # half to even
    return 1 + k_target + T - n


def _terminal_share_from_uniforms(uniforms, count: int, share: float, length: int) -> np.ndarray:
    """The composite law of hide_terminal_share, applied to given uniforms; it draws nothing.

    uniforms has one row per string and _terminal_share_columns(count, share, length) columns. A
    row's result depends only on its own uniforms. Column 0 sets the length t of the terminal run,
    symbols T - t .. T - 1: t is floor(share * n), plus one when the uniform is below the
    fractional part of share * n. When t < n, the other n - t symbols form interior runs in a
    window: symbols 0 .. T - t - 2 when t >= 1, so that symbol T - t - 1 stays visible, and the
    whole string when t = 0. The law guarantees:
      - every string hides exactly n symbols;
      - the mean terminal run is share * n;
      - interior runs differ in length by at most one;
      - visible symbols separate the interior runs;
      - at least two visible symbols come before a terminal run;
      - with no terminal run, the last symbol is visible.
    """
    u = np.asarray(uniforms)
    columns = _terminal_share_columns(count, share, length)
    if u.ndim != 2 or u.shape[1] != columns:
        raise ValueError(f"uniforms must have shape (strings, {columns}), not {u.shape}")
    n, T, N = count, length, len(u)
    k_target = columns - 1 - (T - n)
    t_base = math.floor(share * n)
    frac = share * n - t_base
    terminal = t_base + (u[:, 0] < frac)  # column 0 exists in every row, even when frac == 0
    hidden = np.zeros((N, T), dtype=bool)
    for t in np.unique(terminal):
        rows = np.flatnonzero(terminal == t)
        if t >= n:  # everything in the terminal run
            hidden[rows, T - n :] = True
            continue
        window = T - t - 1 if t >= 1 else T  # interior runs live in symbols 0 .. window - 1
        inner = n - t
        runs = max(1, min(k_target, inner, window - inner))
        long_slots = u[rows, 1 : 1 + runs]
        bar_slots = u[rows, 1 + k_target : 1 + k_target + window - inner]
        starts, lengths = _separated_runs(long_slots, bar_slots, window, inner, runs)
        symbol = np.arange(window)
        interior = np.zeros((len(rows), window), dtype=bool)
        for start, size in zip(starts.T, lengths.T, strict=True):
            interior |= (symbol >= start[:, None]) & (symbol < (start + size)[:, None])
        hidden[rows, :window] = interior
        if t >= 1:
            hidden[rows, T - t :] = True
    return hidden


def _separated_runs(
    long_slots: np.ndarray, bar_slots: np.ndarray, window: int, inner: int, runs: int
) -> tuple[np.ndarray, np.ndarray]:
    """Place the given number of hidden runs, inner symbols in all, in symbols 0 .. window - 1.

    Returns starts and lengths, both int (rows, runs), in order of position: run j hides symbols
    starts[j] .. starts[j] + lengths[j] - 1. Every run has inner // runs symbols, and inner % runs
    of them, chosen by long_slots (one uniform per run), have one more. bar_slots (one uniform per
    visible symbol of the window) picks runs of the window - inner visible symbols, and run j sits
    just before the j-th of those picked. So visible symbols separate the runs, and the last
    symbol of the window is visible.
    """
    base, extra = divmod(inner, runs)
    lengths = base + (long_slots.argsort(axis=1) < extra)  # argsort, not rank
    bars = np.sort(bar_slots.argsort(axis=1)[:, :runs], axis=1)
    edges = np.concatenate(
        [np.full((len(bars), 1), -1), bars, np.full((len(bars), 1), window - inner)], axis=1
    )
    parts = np.diff(edges, axis=1) - 1
    step = parts[:, :runs].copy()
    step[:, 1:] += 1 + lengths[:, :-1]
    starts = np.cumsum(step, axis=1)  # run j hides starts[j] .. starts[j] + lengths[j] - 1
    return starts, lengths
