"""The small transformer trained on strings of a process, and the model that reads it.

SmallTransformer is the network: token and position embeddings, a stack of pre-norm blocks, a
final norm and an unembedding. It returns its logits and its residual stream after the embeddings,
after each block, and after the final norm. SmallModel holds one trained network, takes strings
and their hidden symbols, and reads the network where read_plan says.

Importing this module imports torch. models.py imports it only when a small model is loaded.
"""

from collections.abc import Iterator, Mapping

import numpy as np
import torch
from torch import nn

from belief_state_geometry.beliefs import Positions
from belief_state_geometry.models import (
    Activations,
    ModelEntry,
    TokenLayout,
    checked_add,
    read_plan,
)

HEADS = 4  # the head count of every small model; it cannot be read from the weight shapes


class _Block(nn.Module):
    """One pre-norm block: attention, then an MLP, each added back to the stream."""

    def __init__(self, width: int, heads: int, mlp: int) -> None:
        super().__init__()
        self.ln_attention = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.ln_mlp = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, mlp), nn.GELU(), nn.Linear(mlp, width))

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        h = self.ln_attention(x)
        x = x + self.attention(h, h, h, attn_mask=mask, need_weights=False)[0]
        return x + self.mlp(self.ln_mlp(x))


class SmallTransformer(nn.Module):
    """A small pre-norm transformer over token ids, with causal or bidirectional attention.

    The modules are built in a fixed order, which sets both the names of the weights and the
    initial weights drawn under torch.manual_seed. Run it in eval mode under torch.no_grad(): with
    gradients on, attention takes another path and its outputs move by up to about 1e-4.
    """

    def __init__(
        self,
        attention: str,
        *,
        vocabulary: int = 5,
        positions: int = 65,
        blocks: int = 3,
        width: int = 64,
        heads: int = 4,
        mlp: int = 256,
    ) -> None:
        if attention not in ("bidirectional", "causal"):
            raise ValueError(f"attention must be 'bidirectional' or 'causal', not {attention!r}")
        if width % heads != 0:
            raise ValueError(f"the width {width} must be a multiple of the head count {heads}")
        super().__init__()
        self.attention = attention
        self.positions = positions
        self.token_embedding = nn.Embedding(vocabulary, width)
        self.position_embedding = nn.Embedding(positions, width)
        self.blocks = nn.ModuleList(_Block(width, heads, mlp) for _ in range(blocks))
        self.final_norm = nn.LayerNorm(width)
        self.unembed = nn.Linear(width, vocabulary, bias=False)

    def forward(
        self,
        tokens: torch.Tensor,
        add: tuple[int, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Logits (n, L, vocabulary) and the streams, blocks + 2 tensors (n, L, width).

        tokens is an int64 tensor (n, L) of token ids. Stream 0 is the sum of the embeddings,
        stream k is the output of block k, and the last stream is the final norm of the one before
        it; the logits are the unembedding of the last stream.

        add = (layer, rows, columns, vectors) adds vectors[i] to stream layer at row rows[i] and
        column columns[i], right after that stream is computed; everything after it is computed
        from the edited stream, and the edited stream is the one returned. At the last index the
        vectors land after the final norm and before the unembedding.
        """
        length = tokens.shape[1]
        if length > self.positions:
            raise ValueError(
                f"{length} input columns, but the model has {self.positions} positions"
            )
        last = len(self.blocks) + 1
        if add is not None and not 0 <= add[0] <= last:
            raise ValueError(f"the stream to add to must lie in 0 .. {last}, not {add[0]}")
        mask = None
        if self.attention == "causal":  # True blocks attention to a later column
            mask = torch.triu(
                torch.ones(length, length, dtype=torch.bool, device=tokens.device), diagonal=1
            )
        x = self.token_embedding(tokens) + self.position_embedding(
            torch.arange(length, device=tokens.device)
        )
        streams = [_added(x, 0, add)]
        for block in self.blocks:
            streams.append(_added(block(streams[-1], mask), len(streams), add))
        streams.append(_added(self.final_norm(streams[-1]), last, add))
        return self.unembed(streams[-1]), streams


def _added(
    stream: torch.Tensor,
    layer: int,
    add: tuple[int, torch.Tensor, torch.Tensor, torch.Tensor] | None,
) -> torch.Tensor:
    """The stream with add's vectors added, if add is for this layer; otherwise the stream."""
    if add is None or add[0] != layer:
        return stream
    _, rows, columns, vectors = add
    stream = stream.clone()
    stream[rows, columns] += vectors
    return stream


class SmallModel:
    """A trained SmallTransformer, read where read_plan says. It is a Model.

    The vocabulary, positions, width, MLP width and block count are read from the weight shapes;
    the head count is HEADS. The network stays float32 on the CPU, in eval mode. Strings are run
    batch_size at a time, and only the columns read are kept.
    """

    def __init__(self, entry: ModelEntry, state_dict: Mapping[str, torch.Tensor]) -> None:
        vocabulary, width = state_dict["token_embedding.weight"].shape
        positions = state_dict["position_embedding.weight"].shape[0]
        mlp = state_dict["blocks.0.mlp.0.weight"].shape[0]
        blocks = len({key.split(".")[1] for key in state_dict if key.startswith("blocks.")})
        symbols = len(entry.layout.symbol_tokens)
        if vocabulary != symbols + 2:
            raise ValueError(
                f"{entry.name}: a vocabulary of {vocabulary} tokens, but its layout needs"
                f" {symbols} symbols and two more tokens, {symbols + 2} in all"
            )
        module = SmallTransformer(
            entry.attention,
            vocabulary=vocabulary,
            positions=positions,
            blocks=blocks,
            width=width,
            heads=HEADS,
            mlp=mlp,
        )
        module.load_state_dict(state_dict, strict=True)
        self._module: SmallTransformer | None = module.eval()
        self._width = width
        self.name = entry.name
        self.attention = entry.attention
        self.process = entry.process() if entry.process is not None else None
        self.layout: TokenLayout = entry.layout
        self.layers = tuple(f"layer_{k}" for k in range(blocks + 1)) + ("final_norm",)
        self.revision = entry.revision
        self.batch_size = 256

    def activations(self, strings, hidden) -> tuple[Activations, Positions]:
        """The stream at every layer, one float32 row (width,) per position of read_plan."""
        tokens, columns, positions = self._plan(strings, hidden, predicting=False)
        arrays = [np.empty((len(positions), self._width), dtype=np.float32) for _ in self.layers]
        for lo, hi, rows, read, _, streams in self._run(tokens, columns, positions):
            for array, stream in zip(arrays, streams, strict=True):
                array[lo:hi] = stream[rows, read].numpy()
        return Activations(self.layers, arrays), positions

    def log_probabilities(
        self, strings, hidden, add: tuple[str, np.ndarray] | None = None
    ) -> tuple[np.ndarray, Positions]:
        """Log-probabilities of each symbol, float64 (R, symbols), at the positions returned.

        The model is read to predict each position, by read_plan(..., predicting=True). The
        softmax runs over the whole vocabulary, so the start and mask tokens keep their share and
        a row's probabilities sum to at most one, the rest lying on tokens that are not symbols;
        they are not renormalised.

        add = (layer, vectors) adds vectors, float32 (R, width) with one row per position returned
        and in that order, to the stream of the named layer at the column each position is read
        at. With several reads in one string, a vector added at one read also reaches the others
        through the layers after it.
        """
        tokens, columns, positions = self._plan(strings, hidden, predicting=True)
        edit = checked_add(self.name, self.layers, add, len(positions), self._width)
        stream_add = None if edit is None else (self.layers.index(edit[0]), edit[1])
        symbol_tokens = torch.tensor(self.layout.symbol_tokens)
        result = np.empty((len(positions), len(symbol_tokens)), dtype=np.float64)
        for lo, hi, rows, read, logits, _ in self._run(tokens, columns, positions, stream_add):
            log_softmax = torch.log_softmax(logits[rows, read].double(), dim=-1)
            result[lo:hi] = log_softmax[:, symbol_tokens].numpy()
        return result, positions

    def release(self) -> None:
        """Drop the network. The model cannot be read after this; a second release does nothing."""
        self._module = None

    def _loaded(self) -> SmallTransformer:
        if self._module is None:
            raise RuntimeError(f"{self.name} has been released; load it again to read it")
        return self._module

    def _plan(
        self, strings, hidden, *, predicting: bool
    ) -> tuple[np.ndarray, np.ndarray, Positions]:
        """read_plan for this model, refusing more input columns than the model has positions."""
        module = self._loaded()
        tokens, columns, positions = read_plan(
            strings, hidden, self.attention, self.layout, predicting=predicting
        )
        if tokens.shape[1] > module.positions:
            raise ValueError(
                f"{self.name} takes at most {module.positions} input columns, not {tokens.shape[1]}"
            )
        return tokens, columns, positions

    def _run(
        self,
        tokens: np.ndarray,
        columns: np.ndarray,
        positions: Positions,
        add: tuple[int, np.ndarray] | None = None,
    ) -> Iterator[tuple[int, int, torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor]]]:
        """Run the strings batch_size at a time, skipping a batch that holds no position.

        Rows are string-major, so the positions of strings start .. stop - 1 are rows lo .. hi - 1.
        Yields lo, hi, the row in the batch and the column read for each of those positions, and
        the logits and streams of the batch.
        """
        module = self._loaded()
        n = tokens.shape[0]
        for start in range(0, n, self.batch_size):
            stop = min(start + self.batch_size, n)
            lo, hi = np.searchsorted(positions.string, [start, stop])
            if lo == hi:
                continue
            rows = torch.from_numpy(positions.string[lo:hi] - start)
            read = torch.from_numpy(columns[lo:hi])
            batch_add = None
            if add is not None:
                batch_add = (add[0], rows, read, torch.tensor(add[1][lo:hi]))
            with torch.no_grad():
                logits, streams = module(torch.from_numpy(tokens[start:stop]), add=batch_add)
            yield int(lo), int(hi), rows, read, logits, streams
