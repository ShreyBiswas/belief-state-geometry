"""Exact beliefs about the hidden state of a process, given the visible symbols of each string.

Symbol j of a string is emitted on the move into the state at step j + 1, so a string of T symbols
has T + 1 belief rows: row 0 is the state before the first symbol and row j + 1 is the state
entered on emitting symbol j. This module is the only place a symbol index becomes a belief row.

Every function takes a process, strings (an integer array (N, T) of symbols) and hidden (a numpy
boolean array of the same shape, True where a symbol is hidden). The value of a hidden symbol is
never read, but it must still be one of the process's symbols.

The passes rescale their rows at every step, which is exact to rounding for a process whose states
mix. For a process with states that never mix, a state's share can fall below what float64 holds
on strings of several hundred symbols, and later evidence cannot restore it.
"""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from belief_state_geometry.processes import Process


@dataclass(frozen=True, eq=False)
class Positions:
    """Which belief each row is about: row k is symbol symbol[k] of string string[k].

    Symbol -1 is the state before the first symbol. strings is how many strings were given,
    including any that keep no position, and dropped counts the positions the model could not
    read. Both arrays are copied to int64 and made read-only; rows keep the order given.
    """

    string: np.ndarray
    symbol: np.ndarray
    strings: int
    dropped: int = 0

    def __post_init__(self) -> None:
        string = _integer(self.string, "string")
        symbol = _integer(self.symbol, "symbol")
        if string.ndim != 1 or symbol.ndim != 1:
            raise ValueError(
                f"string and symbol must have one axis each, not {string.ndim} and {symbol.ndim}"
            )
        if len(string) != len(symbol):
            raise ValueError(f"string has {len(string)} rows but symbol has {len(symbol)}")
        if self.strings < 0:
            raise ValueError(f"strings must be at least 0, not {self.strings}")
        if self.dropped < 0:
            raise ValueError(f"dropped must be at least 0, not {self.dropped}")
        if np.any(symbol < -1):
            raise ValueError("a symbol must be at least -1, the state before the first symbol")
        if np.any((string < 0) | (string >= self.strings)):
            raise ValueError(f"every string must lie in 0 .. {self.strings - 1}")
        string = string.astype(np.int64)
        symbol = symbol.astype(np.int64)
        string.flags.writeable = False
        symbol.flags.writeable = False
        object.__setattr__(self, "string", string)
        object.__setattr__(self, "symbol", symbol)

    def __len__(self) -> int:
        return len(self.string)


def hidden_positions(hidden: np.ndarray) -> Positions:
    """One position per hidden symbol, string by string and in order of symbol within a string."""
    hidden = _boolean(hidden)
    if hidden.ndim != 2:
        raise ValueError(f"hidden must have two axes (strings, symbols), not {hidden.ndim}")
    string, symbol = np.nonzero(hidden)
    return Positions(string, symbol, strings=hidden.shape[0])


def every_position(n: int, length: int, *, start: bool = True) -> Positions:
    """Every position of n strings of the given length, string by string.

    Each string has symbols -1 .. length - 1 in order, or 0 .. length - 1 with start=False.
    """
    if n < 0:
        raise ValueError(f"n must be at least 0, not {n}")
    if length < 1:
        raise ValueError(f"length must be at least 1, not {length}")
    symbols = np.arange(-1 if start else 0, length)
    return Positions(np.repeat(np.arange(n), len(symbols)), np.tile(symbols, n), strings=n)


def two_sided_beliefs(process: Process, strings, hidden, at: Positions | None = None) -> np.ndarray:
    """P(state | every visible symbol of the string), at each position.

    With at, float64 (R, S) with one row per position. Without it, float64 (N, T + 1, S), where
    index k is the state entered on symbol k - 1 and index 0 is the state before the first symbol.
    A row where the two passes share no state to within float64 is refused.
    """
    strings, hidden = _checked(strings, hidden, process.symbols)
    rows = _state_index(at, strings)
    joint = _forward(process, strings, hidden)[rows] * _backward(process, strings, hidden)[rows]
    return _normalised_product(joint, at)


def past_only_beliefs(process: Process, strings, hidden, at: Positions | None = None) -> np.ndarray:
    """P(state | the visible symbols up to and including this one), at each position.

    The layout is that of two_sided_beliefs. At symbol -1 this is the start distribution, which
    the two-sided belief there is not.
    """
    strings, hidden = _checked(strings, hidden, process.symbols)
    return _forward(process, strings, hidden)[_state_index(at, strings)]


def next_symbol_probabilities(
    process: Process, strings, hidden, at: Positions | None = None
) -> np.ndarray:
    """P(this symbol | the visible symbols before it), at each position.

    With at, float64 (R, X) with one row per position. Without it, float64 (N, T, X), indexed by
    symbol. Symbol -1 has no symbol to predict and is refused.
    """
    strings, hidden = _checked(strings, hidden, process.symbols)
    before, _ = _symbol_index(at, strings)
    forward = _forward(process, strings, hidden)[before]
    return np.einsum("...s,sx->...x", forward, process.next_symbol_given_state)


def symbol_posteriors(process: Process, strings, hidden, at: Positions | None = None) -> np.ndarray:
    """P(this symbol | every other visible symbol of the string), at each position.

    The symbol itself is left out of the conditioning. The result is a point mass only when the
    other visible symbols determine the symbol, as they can for a process such as zero_one_random.
    The layout is that of next_symbol_probabilities, and symbol -1 is refused, as is a position
    where the two passes share no state to within float64.
    """
    strings, hidden = _checked(strings, hidden, process.symbols)
    before, after = _symbol_index(at, strings)
    forward = _forward(process, strings, hidden)[before]
    backward = _backward(process, strings, hidden)[after]
    joint = np.einsum("...s,xsu,...u->...x", forward, process.emit_and_move, backward)
    return _normalised_product(joint, at)


def _forward(process: Process, strings, hidden) -> np.ndarray:
    """The forward pass, float64 (N, T + 1, S).

    Row r is P(state r | the visible symbols among 0 .. r - 1); row 0 is the start distribution
    for every string.
    """
    strings, hidden = _checked(strings, hidden, process.symbols)
    n, length = strings.shape
    forward = np.empty((n, length + 1, process.states))
    forward[:, 0] = process.start
    impossible = np.zeros(n, dtype=bool)
    for j in range(length):
        mass = np.einsum("ns,nsu->nu", forward[:, j], _step(process, strings, hidden, j))
        forward[:, j + 1] = _normalised(mass, impossible)
    _refuse_impossible(impossible)
    return forward


def _backward(process: Process, strings, hidden) -> np.ndarray:
    """The backward pass, float64 (N, T + 1, S).

    Row r is proportional to P(the visible symbols among r .. T - 1 | state r), normalised to sum
    to 1; row T is uniform.
    """
    strings, hidden = _checked(strings, hidden, process.symbols)
    n, length = strings.shape
    backward = np.empty((n, length + 1, process.states))
    backward[:, length] = 1 / process.states
    impossible = np.zeros(n, dtype=bool)
    for j in reversed(range(length)):
        mass = np.einsum("nsu,nu->ns", _step(process, strings, hidden, j), backward[:, j + 1])
        backward[:, j] = _normalised(mass, impossible)
    _refuse_impossible(impossible)
    return backward


def _state_rows(at: Positions, strings) -> tuple[np.ndarray, np.ndarray]:
    """The string index and the belief row of each position: symbol j is about row j + 1.

    Refuses positions made for a different number of strings, or beyond the last symbol.
    """
    n, length = np.shape(strings)
    if at.strings != n:
        raise ValueError(f"the positions were made for {at.strings} strings, not {n}")
    if np.any(at.symbol >= length):
        raise ValueError(f"every symbol must be below the string length {length}")
    return at.string, at.symbol + 1


class RunDepths(NamedTuple):
    """Where each position sits in its run of hidden symbols, one entry per position.

    depth is int64 (R,): d = 1 .. m for the d-th hidden symbol of a run of m, counted from the
    visible symbol before the run or from the start of the string, and 0 for a visible symbol and
    for symbol -1. terminal is bool (R,): True where depth > 0 and the run reaches the end of the
    string.
    """

    depth: np.ndarray
    terminal: np.ndarray


def run_depths(strings, hidden, at: Positions) -> RunDepths:
    """The depth of each position in its run of hidden symbols, and whether the run ends the string.

    at is required. hidden must be a numpy boolean array, and strings an integer array (N, T) of
    the same shape whose symbols are at least 0; the process is not needed, so no upper bound is
    checked. Positions made for another number of strings, or beyond the last symbol, are refused.
    """
    if not isinstance(at, Positions):
        raise ValueError(f"at must be a Positions, not {type(at).__name__}")
    strings, hidden = _shaped(strings, hidden)
    # a run that reaches the end of the string has next_symbol -1, so a symbol -1 after a run
    # would read as the end of the string
    if strings.size and strings.min() < 0:
        raise ValueError(f"every symbol must be at least 0, not {strings.min()}")
    runs = _hidden_runs(at, strings, hidden)
    # row - first, not last - first: on the visible symbol just before a run, last - first is the
    # run's length, where the depth is 0
    depth = runs.row - runs.first
    return RunDepths(depth, (depth > 0) & (runs.next_symbol < 0))


class _Runs(NamedTuple):
    """The hidden run around each belief row asked for, in rows of the passes, each int64 (R,).

    string and row are the string and belief row asked for. The run around row r is the hidden
    symbols entered between rows first and last: first is the row before its first hidden symbol
    and last the row entered on its last one, so outside a run first = last = r. next_symbol is
    the visible symbol after the run, or -1 where the run reaches the end of the string, and
    next_row is the row entered on it, one past the last row where there is none. shape is the
    layout the rows came from: (R,) for positions, (N, T + 1) for every row of every string.
    """

    string: np.ndarray
    row: np.ndarray
    first: np.ndarray
    last: np.ndarray
    next_row: np.ndarray
    next_symbol: np.ndarray
    shape: tuple[int, ...]


def _hidden_runs(at: Positions | None, strings, hidden) -> _Runs:
    """The hidden run around the belief row of each position, or around every row without at.

    Without at, the rows are every row of every string, string by string. strings must already
    have been checked.
    """
    hidden = _boolean(hidden)
    n, length = np.shape(strings)
    if at is None:
        shape = (n, length + 1)
        string, row = np.repeat(np.arange(n), length + 1), np.tile(np.arange(length + 1), n)
    else:
        shape = (len(at),)
        string, row = _state_rows(at, strings)
    # hidden symbols ending with the one each row was entered on, and starting with the next one
    hidden_before = np.zeros((n, length + 1), dtype=np.int64)
    for j in range(length):
        hidden_before[:, j + 1] = np.where(hidden[:, j], hidden_before[:, j] + 1, 0)
    hidden_after = np.zeros((n, length + 1), dtype=np.int64)
    for j in reversed(range(length)):
        hidden_after[:, j] = np.where(hidden[:, j], hidden_after[:, j + 1] + 1, 0)
    first = row - hidden_before[string, row]
    last = row + hidden_after[string, row]
    followed = last < length  # symbol `last`, entered on row last + 1, follows the run
    next_symbol = np.full(len(row), -1, dtype=np.int64)
    next_symbol[followed] = np.asarray(strings)[string[followed], last[followed]]
    return _Runs(string, row, first, last, last + 1, next_symbol, shape)


def _state_index(at: Positions | None, strings) -> tuple:
    """The index into a pass that gives the belief row of each position; every row without at."""
    return (Ellipsis,) if at is None else _state_rows(at, strings)


def _symbol_index(at: Positions | None, strings) -> tuple[tuple, tuple]:
    """Indices into the passes for the states before and after each symbol.

    Symbol j is emitted on the move from belief row j to row j + 1. Refuses symbol -1, which has
    no symbol.
    """
    if at is None:
        return np.s_[:, :-1], np.s_[:, 1:]
    string, row = _state_rows(at, strings)
    if np.any(row == 0):
        raise ValueError("symbol -1 is the state before the first symbol and has no symbol")
    return (string, row - 1), (string, row)


def _step(process: Process, strings: np.ndarray, hidden: np.ndarray, j: int) -> np.ndarray:
    """The step across symbol j for every string, float64 (N, S, S).

    Where symbol j is visible, step[n, s, u] is P(emit symbol j and move to u | state s); where it
    is hidden, it is P(move to u | state s).
    """
    visible = ~hidden[:, j, None, None]
    return np.where(visible, process.emit_and_move[strings[:, j]], process.transition)


def _normalised(mass: np.ndarray, impossible: np.ndarray) -> np.ndarray:
    """Each row of mass divided by its sum. Rows that sum to zero stay zero and are marked."""
    total = mass.sum(axis=1)
    zero = total <= 0
    impossible |= zero
    return mass / np.where(zero, 1.0, total)[:, None]


def _normalised_product(joint: np.ndarray, at: Positions | None) -> np.ndarray:
    """A product of the two passes divided by its sum over the last axis.

    joint is (R, k) with at and (N, ..., k) without. For a string of positive probability its sum
    is zero only where each pass has lost, below float64, every state the other keeps; such a row
    is refused, naming its strings.
    """
    total = joint.sum(axis=-1, keepdims=True)
    empty = total[..., 0] <= 0
    if empty.any():
        bad = np.unique(at.string[empty] if at is not None else np.nonzero(empty)[0])
        raise ValueError(
            "the forward and backward passes share no state to within float64 at a row of"
            f" strings {bad.tolist()}"
        )
    return joint / total


def _refuse_impossible(impossible: np.ndarray) -> None:
    if impossible.any():
        bad = np.flatnonzero(impossible)
        raise ValueError(
            f"visible symbols have zero probability under this process: strings {bad.tolist()}"
        )


def _checked(strings, hidden, symbols: int) -> tuple[np.ndarray, np.ndarray]:
    """strings and hidden as arrays, after checking them against each other and a symbol count.

    hidden must be a numpy boolean array, and strings an integer array (N, T) of the same shape.
    Every symbol must lie in 0 .. symbols - 1, hidden ones included: the passes, and a model's
    token ids, look up every symbol before a hidden one is set aside, so a placeholder such as -1
    would otherwise read the last symbol's entry. read_plan checks its inputs here too.
    """
    strings, hidden = _shaped(strings, hidden)
    if strings.size and not (strings.min() >= 0 and strings.max() < symbols):
        raise ValueError(
            f"every symbol must lie in 0 .. {symbols - 1}, hidden ones included,"
            f" not {strings.min()} .. {strings.max()}"
        )
    return strings, hidden


def _shaped(strings, hidden) -> tuple[np.ndarray, np.ndarray]:
    """strings and hidden as arrays, after checking their types and that they share a shape (N, T).

    hidden must be a numpy boolean array, and strings an integer array with two axes. The symbols
    themselves are not checked.
    """
    hidden = _boolean(hidden)
    strings = _integer(strings, "strings")
    if strings.ndim != 2:
        raise ValueError(f"strings must have two axes (strings, symbols), not {strings.ndim}")
    if strings.shape != hidden.shape:
        raise ValueError(f"strings has shape {strings.shape} but hidden has {hidden.shape}")
    return strings, hidden


def _integer(array, name: str) -> np.ndarray:
    array = np.asarray(array)
    if not np.issubdtype(array.dtype, np.integer):  # a bool dtype is not an integer one
        raise TypeError(f"{name} must have an integer dtype, not {array.dtype}")
    return array


def _boolean(hidden) -> np.ndarray:
    """hidden, after checking it is a numpy array of dtype bool; a list of bools is refused."""
    if not (isinstance(hidden, np.ndarray) and hidden.dtype == np.bool_):
        found = hidden.dtype if isinstance(hidden, np.ndarray) else type(hidden).__name__
        raise TypeError(
            "hidden must be a numpy array of dtype bool, True where a symbol is hidden,"
            f" not {found}"
        )
    return hidden
