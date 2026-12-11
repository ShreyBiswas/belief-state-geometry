"""A stand-in model for the alignment tests.

It is read where read_plan says. At each read it holds the exact belief that its input column
can hold, worked out from the token ids it is shown: a bidirectional model sees every column, a
causal model the read column and those before it. Its activations are a fixed linear function of
that belief, plus a little noise. `shift` moves the belief it holds by that many symbols.
"""

import numpy as np

from belief_state_geometry.beliefs import Positions, past_only_beliefs, two_sided_beliefs
from belief_state_geometry.models import Activations, TokenLayout, read_plan
from belief_state_geometry.processes import generator, mess3


class StandIn:
    name = "stand-in"
    layers = ("layer_0", "layer_1", "layer_2")
    signal = (0.0, 1.0, 0.3)  # layer_0 carries no belief

    def __init__(
        self,
        attention: str,
        layout: TokenLayout,
        *,
        shift: int = 0,
        noise: float = 0.01,
        width: int = 16,
        seed: int = 0,
    ) -> None:
        self.attention, self.layout = attention, layout
        self.shift, self.noise, self.seed = shift, noise, seed
        self.process = mess3()
        rng = generator(seed, "stand-in weights")
        self.mixing = rng.normal(size=(len(self.layers), self.process.states, width))
        self.bias = rng.normal(size=(len(self.layers), width))

    def activations(self, strings, hidden) -> tuple[Activations, Positions]:
        tokens, columns, positions = read_plan(strings, hidden, self.attention, self.layout)
        belief = self.held_belief(tokens, columns, positions)
        rng = generator(self.seed, "stand-in noise")
        arrays = []
        for scale, mixing, bias in zip(self.signal, self.mixing, self.bias, strict=True):
            noise = self.noise * rng.normal(size=(len(positions), bias.size))
            arrays.append((scale * belief @ mixing + bias + noise).astype(np.float32))
        return Activations(self.layers, arrays), positions

    def held_belief(self, tokens, columns, positions) -> np.ndarray:
        offset = int(self.layout.start_token is not None)
        shown = tokens[:, offset:]
        lookup = np.zeros(max(int(shown.max()), *self.layout.symbol_tokens) + 1, dtype=np.int8)
        lookup[list(self.layout.symbol_tokens)] = np.arange(len(self.layout.symbol_tokens))
        symbols = lookup[shown]
        if self.attention == "bidirectional":
            table = two_sided_beliefs(self.process, symbols, shown == self.layout.mask_token)
        else:  # row k uses the symbols before k only
            table = past_only_beliefs(self.process, symbols, np.zeros(shown.shape, dtype=bool))
        row = np.clip(columns - offset + 1 + self.shift, 0, shown.shape[1])
        return table[positions.string, row]

    def release(self) -> None:
        pass
