"""Hidden Markov processes, the strings they emit, and the one place a seed becomes random numbers.

A process emits a symbol on every move between hidden states: symbol j of a string is emitted on
the move into the state at step j + 1.
"""

import hashlib
from dataclasses import dataclass

import numpy as np

Seed = int | tuple[int, ...]


def generator(seed: Seed, purpose: str) -> np.random.Generator:
    """Return the random number generator for one seed and one purpose.

    A seed is a non-negative integer below 2**32 or a non-empty tuple of them. The number of parts
    is mixed in, so 2 and (2, 0) give different numbers. The purpose is hashed into the spawn key,
    so each purpose draws its own stream from the same seed.
    """
    parts = seed if isinstance(seed, tuple) else (seed,)
    if not parts:
        raise ValueError("a seed tuple needs at least one part")
    for part in parts:
        if isinstance(part, bool | np.bool_) or not isinstance(part, int | np.integer):
            raise ValueError(f"a seed part must be an integer, not {part!r}")
        if not 0 <= int(part) < 2**32:
            raise ValueError(f"a seed part must lie in 0 <= part < 2**32, not {part}")
    word = int.from_bytes(hashlib.sha256(purpose.encode("utf-8")).digest()[:8], "big")
    return np.random.default_rng(
        np.random.SeedSequence((len(parts), *map(int, parts)), spawn_key=(word,))
    )


@dataclass(frozen=True, eq=False)
class Process:
    """A hidden Markov process with symbols emitted on the moves between states.

    emit_and_move[x, s, s2] is the probability of emitting symbol x and moving to state s2, given
    state s. start is the distribution of the state before the first symbol. Both arrays are
    copied to float64 and made read-only.
    """

    emit_and_move: np.ndarray
    start: np.ndarray
    name: str

    def __post_init__(self) -> None:
        emit_and_move = np.array(self.emit_and_move, dtype=np.float64)
        start = np.array(self.start, dtype=np.float64)
        if emit_and_move.ndim != 3:
            raise ValueError(f"emit_and_move must have three axes, not {emit_and_move.ndim}")
        _, states, next_states = emit_and_move.shape
        if states != next_states:
            raise ValueError(f"emit_and_move has {states} states but {next_states} next states")
        if not np.all(emit_and_move >= 0):
            raise ValueError("emit_and_move has a negative or NaN entry")
        mass = emit_and_move.sum(axis=(0, 2))
        if not np.all(np.abs(mass - 1) <= 1e-12):
            raise ValueError(f"the probabilities out of each state must sum to 1, not {mass}")
        if start.shape != (states,):
            raise ValueError(f"start must have shape ({states},), not {start.shape}")
        if not np.all(start >= 0):
            raise ValueError("start has a negative or NaN entry")
        if not abs(start.sum() - 1) <= 1e-12:
            raise ValueError(f"start must sum to 1, not {start.sum()}")
        emit_and_move.flags.writeable = False
        start.flags.writeable = False
        object.__setattr__(self, "emit_and_move", emit_and_move)
        object.__setattr__(self, "start", start)

    @property
    def symbols(self) -> int:
        """The number of symbols, X."""
        return self.emit_and_move.shape[0]

    @property
    def states(self) -> int:
        """The number of hidden states, S."""
        return self.emit_and_move.shape[1]

    @property
    def transition(self) -> np.ndarray:
        """P(next state | state), shape (S, S)."""
        return self.emit_and_move.sum(axis=0)

    @property
    def next_symbol_given_state(self) -> np.ndarray:
        """P(next symbol | current state), shape (S, X): the transition followed by the emission."""
        return self.emit_and_move.sum(axis=2).T

    @property
    def symbol_given_state_entered(self) -> np.ndarray:
        """P(symbol | state entered), shape (S, X), for a process whose symbol follows that state.

        With entered = transition.sum(axis=0), it is emit_and_move.sum(axis=1).T / entered[:, None].
        It is the law of the process only when emit_and_move[x, s, s2] = transition[s, s2] *
        this[s2, x] for every x, s and s2: then a belief b about the state entered on a symbol
        implies the distribution b @ this over that symbol. Refused: a process with a state that is
        never entered, whose row would be undefined, and a process whose emit_and_move differs from
        that product by more than 1e-12 anywhere, whose symbol depends on more than the state
        entered (the state left, too). A new array is returned at each call.
        """
        transition = self.transition
        entered = transition.sum(axis=0)
        never = np.flatnonzero(entered <= 0)
        if len(never) > 0:
            raise ValueError(
                f"{self.name}: states {never.tolist()} are never entered, so the law of the symbol"
                " on entering them is undefined"
            )
        law = self.emit_and_move.sum(axis=1).T / entered[:, None]
        gap = np.abs(np.einsum("su,ux->xsu", transition, law) - self.emit_and_move).max()
        if gap > 1e-12:
            raise ValueError(
                f"{self.name}: the symbol depends on more than the state entered (transition times"
                f" the law of the symbol on entering a state misses emit_and_move by {gap:.3g})"
            )
        return law

    @classmethod
    def from_state_emissions(
        cls, transition: np.ndarray, emission: np.ndarray, start: np.ndarray, name: str
    ) -> "Process":
        """Build a process that moves by transition[s, s2], then emits by emission[s2, x].

        The state entered emits the symbol, so emit_and_move[x, s, s2] is
        transition[s, s2] * emission[s2, x].
        """
        transition = np.asarray(transition, dtype=np.float64)
        emission = np.asarray(emission, dtype=np.float64)
        return cls(np.einsum("su,ux->xsu", transition, emission), start, name)

    def sample(self, n: int, length: int, seed: Seed) -> np.ndarray:
        """Draw n strings of the given length, as int8 (n, length).

        Each row draws length + 1 uniforms: the first picks the start state and each later one
        picks a symbol and the next state together. All uniforms are drawn in one row-major call,
        so row i is the same however many rows are drawn. Strings are int8, so a process with more
        than 127 symbols is refused, the limit uniform_strings has.
        """
        if n < 0:
            raise ValueError(f"n must be at least 0, not {n}")
        if length < 1:
            raise ValueError(f"length must be at least 1, not {length}")
        if not 1 <= self.symbols <= 127:
            raise ValueError(f"symbols must lie in 1 <= symbols <= 127, not {self.symbols}")
        uniforms = generator(seed, f"sample:{self.name}").random((n, length + 1))
        states = self.states
        cdf = np.cumsum(self.start)
        state = np.searchsorted(cdf / cdf[-1], uniforms[:, 0], side="right")
        # Row s lists every move out of state s; column symbol * S + next state.
        flat = self.emit_and_move.transpose(1, 0, 2).reshape(states, self.symbols * states)
        supports, cumulatives = [], []
        for s in range(states):
            support = np.flatnonzero(flat[s] > 0)
            cumulative = np.cumsum(flat[s, support])
            cumulative[-1] = 1.0
            supports.append(support)
            cumulatives.append(cumulative)
        strings = np.empty((n, length), dtype=np.int8)
        for t in range(length):
            next_state = np.empty_like(state)
            for s in range(states):
                rows = np.flatnonzero(state == s)
                if rows.size == 0:
                    continue
                support, cumulative = supports[s], cumulatives[s]
                pick = np.searchsorted(cumulative, uniforms[rows, t + 1], side="right")
                outcome = support[np.minimum(pick, len(support) - 1)]
                strings[rows, t] = outcome // states
                next_state[rows] = outcome % states
            state = next_state
        return strings


def mess3(hop: float = 0.05, accuracy: float = 0.85) -> Process:
    """The three-state process whose state entered reports itself with probability accuracy.

    Each step stays with probability 1 - 2 * hop and moves to each other state with probability
    hop. The state entered emits its own symbol with probability accuracy and each other symbol
    with probability (1 - accuracy) / 2. It starts from the uniform distribution.
    """
    transition = np.full((3, 3), hop)
    np.fill_diagonal(transition, 1.0 - 2.0 * hop)
    emission = np.full((3, 3), (1.0 - accuracy) / 2.0)
    np.fill_diagonal(emission, accuracy)
    return Process.from_state_emissions(transition, emission, np.full(3, 1 / 3), "mess3")


def zero_one_random(zero_probability: float = 0.5) -> Process:
    """The period-three process that emits 0, then 1, then a random symbol.

    The random symbol is 0 with probability zero_probability. It starts from the uniform
    distribution over its three phases.
    """
    emit_and_move = np.zeros((2, 3, 3))
    emit_and_move[0, 0, 1] = 1.0
    emit_and_move[1, 1, 2] = 1.0
    emit_and_move[0, 2, 0] = zero_probability
    emit_and_move[1, 2, 0] = 1.0 - zero_probability
    return Process(emit_and_move, np.full(3, 1 / 3), "zero_one_random")


def random_random_xor(first_zero: float = 0.5, second_zero: float = 0.5) -> Process:
    """The period-three process that emits two random bits and then their exclusive or.

    The first bit is 0 with probability first_zero and the second with probability second_zero.
    State 0 awaits the first bit, states 1 and 2 hold a first bit of 0 and 1, and states 3 and 4
    await a final bit of 1 and 0. It starts from its stationary distribution.
    """
    a, b = first_zero, second_zero
    emit_and_move = np.zeros((2, 5, 5))
    emit_and_move[0, 0, 1] = a
    emit_and_move[1, 0, 2] = 1 - a
    emit_and_move[0, 1, 4] = b
    emit_and_move[1, 1, 3] = 1 - b
    emit_and_move[0, 2, 3] = b
    emit_and_move[1, 2, 4] = 1 - b
    emit_and_move[1, 3, 0] = 1.0
    emit_and_move[0, 4, 0] = 1.0
    start = np.array(
        [
            1 / 3,
            a / 3,
            (1 - a) / 3,
            ((1 - b) * a + b * (1 - a)) / 3,
            (b * a + (1 - b) * (1 - a)) / 3,
        ]
    )
    return Process(emit_and_move, start, "random_random_xor")


def uniform_strings(n: int, length: int, symbols: int, seed: Seed) -> np.ndarray:
    """Draw n strings of the given length with every symbol independent and uniform, as int8.

    All draws are made in one row-major call, so row i is the same however many rows are drawn.
    """
    if n < 0:
        raise ValueError(f"n must be at least 0, not {n}")
    if length < 1:
        raise ValueError(f"length must be at least 1, not {length}")
    if not 1 <= symbols <= 127:
        raise ValueError(f"symbols must lie in 1 <= symbols <= 127, not {symbols}")
    return generator(seed, "uniform_strings").integers(0, symbols, size=(n, length), dtype=np.int8)
