"""Sequence models over the symbols of a process: where a model is read, and what is read there.

A model takes one row of token ids per string: a start token first if its layout has one, then
one column per symbol. Symbol j sits in input column j + offset, where offset is 1 with a start
token and 0 without.

One rule, read_plan, decides where a model is read. It decides for a whole array of strings at
once, from whether any symbol is hidden, the model's attention, and whether the model is read to
predict each symbol.

* With symbols hidden, a bidirectional model sees each hidden symbol as the mask token and is read
  at that symbol's own column. A causal model sees every symbol as it is and is read at the column
  before each hidden symbol, which has not yet seen it. A causal model therefore takes at most one
  hidden symbol per string: a second one would be read at a column that has seen the first.
* With nothing hidden, a model is read at every symbol of every string, and at symbol -1, the
  state before the first symbol, each in its own column. A causal model read to predict is read
  instead at the column before each symbol 0 .. T - 1. A bidirectional model cannot be read to
  predict a symbol it sees.

A position whose column is below 0, or at or beyond the layout's trained_columns, cannot be read.
It is dropped and counted in positions.dropped.

MODELS names every model that can be loaded, and load_model loads one by name. A small model's
weights are a file in CHECKPOINTS, checked against the sha256 in its entry before it is loaded. A
pretrained model is a base model from the Hugging Face hub, pinned to a commit, alone or with a
LoRA adapter from a previous experiment. An adapter is a folder under adapters_root(), and the
sha256 of its weights file is checked against its entry. A pretrained model needs a GPU, unless
DEVICE_VARIABLE is set to "cpu". check_loadable raises what load_model would raise before any
weights are read, and each_model calls it for every model it is given before it loads the first.
A pretrained model's activations are too large to hold in memory: DiskActivations keeps them as
one file per layer under scratch_folder().
Importing this module does not import torch; loading a model does.
"""

import gc
import hashlib
import operator
import os
import re
import shutil
import sys
import tempfile
import weakref
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NamedTuple, Protocol, runtime_checkable

import numpy as np

from belief_state_geometry.beliefs import Positions, _checked, every_position, hidden_positions
from belief_state_geometry.processes import Process, mess3, random_random_xor, zero_one_random


@dataclass(frozen=True)
class TokenLayout:
    """How a model spells a string in its own vocabulary.

    symbol_tokens[x] is the token of symbol x. start_token, if not None, fills a column before the
    first symbol and is never hidden. mask_token, if not None, stands in for a hidden symbol on a
    bidirectional model; a causal model never sees it. trained_columns, if not None, is an absolute
    input column: the model was trained on the columns below it only, and no column at or beyond it
    is read. symbol_tokens is stored as a tuple.
    """

    symbol_tokens: tuple[int, ...]
    start_token: int | None
    mask_token: int | None
    trained_columns: int | None = None

    def __post_init__(self) -> None:
        symbol_tokens = tuple(self.symbol_tokens)
        if not symbol_tokens:
            raise ValueError("a layout needs at least one symbol token")
        if len(set(symbol_tokens)) != len(symbol_tokens):
            raise ValueError(f"the symbol tokens must all differ, not {symbol_tokens}")
        for name, token in (("start", self.start_token), ("mask", self.mask_token)):
            if token is not None and token in symbol_tokens:
                raise ValueError(f"the {name} token {token} is also a symbol token")
        if self.start_token is not None and self.start_token == self.mask_token:
            raise ValueError(f"the start and mask tokens must differ, not both {self.start_token}")
        if self.trained_columns is not None and self.trained_columns < 1:
            raise ValueError(f"trained_columns must be at least 1, not {self.trained_columns}")
        object.__setattr__(self, "symbol_tokens", symbol_tokens)


def read_plan(
    strings,
    hidden,
    attention: Literal["bidirectional", "causal"],
    layout: TokenLayout,
    *,
    predicting: bool = False,
) -> tuple[np.ndarray, np.ndarray, Positions]:
    """The token ids a model takes, and the input column it is read at for each position.

    strings is an integer array (N, T) of symbols and hidden a numpy boolean array of the same
    shape, True where a symbol is hidden. predicting reads a causal model at the column that
    predicts each symbol; it changes nothing when a symbol is hidden.

    Returns the token ids, int64 (N, T + offset); the input column read for each position, int64
    (R,); and the positions, string by string and in order of symbol within a string.
    positions.strings is N, and positions.dropped counts the positions the model cannot read. A
    string with no hidden symbol, in an array where some are hidden, gives no position and is not
    counted.
    """
    strings, hidden = _checked(strings, hidden, len(layout.symbol_tokens))
    if attention not in ("bidirectional", "causal"):
        raise ValueError(f"attention must be 'bidirectional' or 'causal', not {attention!r}")

    n, length = strings.shape
    causal = attention == "causal"
    tokens = np.asarray(layout.symbol_tokens, dtype=np.int64)[strings]
    if hidden.any():
        if causal and hidden.sum(axis=1).max() > 1:
            raise ValueError("a causal model is read before one hidden symbol per string only")
        if not causal:
            if layout.mask_token is None:
                raise ValueError("a bidirectional model needs a mask token to hide a symbol")
            tokens[hidden] = layout.mask_token
        positions = hidden_positions(hidden)
        before = int(causal)  # a causal model is read at the column before the hidden symbol
    elif not predicting:
        positions = every_position(n, length)
        before = 0
    elif causal:
        positions = every_position(n, length, start=False)
        before = 1
    else:
        raise ValueError(
            "a bidirectional model with nothing hidden sees every symbol, so it cannot be read"
            " to predict one"
        )

    offset = 0
    if layout.start_token is not None:
        offset = 1
        start = np.full((n, 1), layout.start_token, dtype=np.int64)
        tokens = np.concatenate([start, tokens], axis=1)
    columns = positions.symbol + offset - before
    readable = length + offset
    if layout.trained_columns is not None:
        readable = min(readable, layout.trained_columns)
    kept = (columns >= 0) & (columns < readable)
    kept_positions = Positions(
        positions.string[kept],
        positions.symbol[kept],
        strings=n,
        dropped=int(np.count_nonzero(~kept)),
    )
    return tokens, columns[kept], kept_positions


class Activations(Sequence[np.ndarray]):
    """A model's activations, one float32 array (R, width) per layer with one row per position.

    activations[i] is layer i's array and layers names them in order. The arrays given are kept as
    they are; nothing is copied. A subclass that holds its arrays elsewhere, such as on disk,
    overrides __getitem__, __len__ and remove.
    """

    def __init__(self, layers: Sequence[str], arrays: Sequence[np.ndarray]) -> None:
        layers = tuple(layers)
        arrays = tuple(arrays)
        if len(layers) != len(arrays):
            raise ValueError(f"{len(layers)} layer names were given for {len(arrays)} arrays")
        if len(set(layers)) != len(layers):
            raise ValueError(f"the layer names must all differ, not {layers}")
        for layer, array in zip(layers, arrays, strict=True):
            if not (isinstance(array, np.ndarray) and array.dtype == np.float32):
                found = getattr(array, "dtype", type(array).__name__)
                raise TypeError(f"layer {layer!r} must be a float32 numpy array, not {found}")
            if array.ndim != 2:
                raise ValueError(
                    f"layer {layer!r} must have two axes (positions, width), not {array.ndim}"
                )
        rows = sorted({array.shape[0] for array in arrays})
        if len(rows) > 1:
            raise ValueError(f"every layer must have the same number of rows, not {rows}")
        self.layers = layers
        self._arrays = arrays

    def __getitem__(self, index: int) -> np.ndarray:
        return self._arrays[index]

    def __len__(self) -> int:
        return len(self._arrays)

    def remove(self) -> None:
        """Remove whatever the activations keep outside memory.

        Arrays in memory keep nothing there, so this does nothing, and the arrays stay readable.
        It lets a caller remove activations of any kind the same way, in a finally, whatever model
        made them. DiskActivations removes its files.
        """


# Set to a folder on a disk large enough for a pretrained model's activations.
SCRATCH_VARIABLE = "BELIEF_STATE_GEOMETRY_SCRATCH"
SCRATCH_MARGIN = 2**30  # bytes that must stay free beyond the files themselves


def scratch_folder() -> Path:
    """The folder activations kept on disk are written under.

    The folder named by the environment variable SCRATCH_VARIABLE, if it is set; otherwise the
    system's temporary folder. The environment is read at each call, and the folder is not
    created.
    """
    if SCRATCH_VARIABLE in os.environ:
        return Path(os.environ[SCRATCH_VARIABLE])
    return Path(tempfile.gettempdir())


class DiskActivations(Activations):
    """Activations held as one float32 file per layer, written during the forward pass and
    removed when the object is dropped.

    The files are made in a fresh folder under scratch_folder(), after a check that its disk has
    room for them and SCRATCH_MARGIN more. Rows are written with write, in any order, each row
    exactly once; finish then reopens every file read-only, and from then on activations[i] is a
    read-only float32 np.memmap (rows, width). Nothing can be read before finish, and nothing
    written after it.

    The folder and its files are removed by remove, or when the last reference to the object goes:
    on del, when a forward pass raises half way, and at the latest when the interpreter exits. An
    array a caller still holds stays readable until it is released.
    """

    def __init__(self, layers: Sequence[str], rows: int, width: int) -> None:
        layers = tuple(layers)
        if len(set(layers)) != len(layers):
            raise ValueError(f"the layer names must all differ, not {layers}")
        rows, width = operator.index(rows), operator.index(width)
        root = scratch_folder()
        if not root.is_dir():
            raise FileNotFoundError(
                f"no scratch folder at {root}: activations on disk are written under the folder"
                f" named by {SCRATCH_VARIABLE} if it is set, and otherwise under the system's"
                " temporary folder"
            )
        needed = rows * width * np.dtype(np.float32).itemsize * len(layers) + SCRATCH_MARGIN
        free = shutil.disk_usage(root).free
        if free < needed:
            raise OSError(
                f"activations of {rows:,} rows by {width:,} in {len(layers)} layers need"
                f" {needed:,} bytes in the scratch folder {root}, with the margin, but {free:,}"
                f" are free; point {SCRATCH_VARIABLE} at a larger disk"
            )
        self.layers = layers
        self.folder = Path(tempfile.mkdtemp(prefix="activations-", dir=root))
        # holds the folder, not the object, so the object can be dropped and the folder removed
        self._removal = weakref.finalize(self, shutil.rmtree, self.folder, ignore_errors=True)
        self._removed = False
        self._width = width
        self._written = np.zeros(rows, dtype=np.int64)  # the writes of each row
        self._paths = [self.folder / f"{index:04d}.npy" for index in range(len(layers))]
        self._writers = [
            np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(rows, width))
            for path in self._paths
        ]

    def write(self, lo: int, blocks: Sequence[np.ndarray]) -> None:
        """Write rows lo .. lo + n - 1 of every layer: blocks[i] is float32 (n, width) for layer i.

        Every block has the same n. A write that is refused writes nothing.
        """
        if self._removed:
            raise ValueError("the activations were removed; nothing more can be written")
        if self._writers is None:
            raise ValueError("the activations are finished; nothing more can be written")
        blocks = list(blocks)
        if len(blocks) != len(self.layers):
            raise ValueError(f"{len(blocks)} blocks were given for {len(self.layers)} layers")
        for layer, block in zip(self.layers, blocks, strict=True):
            if not (
                isinstance(block, np.ndarray)
                and block.dtype == np.float32
                and block.ndim == 2
                and block.shape[1] == self._width
            ):
                found = (
                    f"{block.dtype} {block.shape}"
                    if isinstance(block, np.ndarray)
                    else type(block).__name__
                )
                raise ValueError(
                    f"the block of layer {layer!r} must be a float32 numpy array (rows,"
                    f" {self._width}), not {found}"
                )
        counts = sorted({len(block) for block in blocks})
        if len(counts) > 1:
            raise ValueError(f"every block must have the same number of rows, not {counts}")
        n = counts[0] if counts else 0
        lo = operator.index(lo)
        rows = len(self._written)
        if lo < 0 or lo + n > rows:
            raise ValueError(f"{n} rows written from row {lo} do not fit in {rows} rows")
        for writer, block in zip(self._writers, blocks, strict=True):
            writer[lo : lo + n] = block
        self._written[lo : lo + n] += 1

    def finish(self) -> "DiskActivations":
        """Flush and close the writers, reopen every file read-only, and return the object.

        Refused unless every row was written exactly once. A second finish returns the object as
        it is.
        """
        if self._removed:
            raise ValueError("the activations were removed; they cannot be finished")
        if self._writers is None:
            return self
        unwritten = int(np.count_nonzero(self._written == 0))
        repeated = int(np.count_nonzero(self._written > 1))
        if unwritten or repeated:
            raise ValueError(
                f"every row must be written exactly once: {unwritten} rows were never written"
                f" and {repeated} more than once"
            )
        for writer in self._writers:
            writer.flush()
        self._writers = None
        readers = [np.load(path, mmap_mode="r") for path in self._paths]
        Activations.__init__(self, self.layers, readers)
        return self

    def remove(self) -> None:
        """Remove the folder and its files now, rather than when the object is dropped.

        The object lets go of every file first, so their space is freed at once unless a caller
        still holds one of the arrays. Nothing can be written or read afterwards. A second call
        does nothing.
        """
        self._removed = True
        self._writers = None
        self._arrays = ()
        self._removal()

    def __getitem__(self, index: int) -> np.ndarray:
        if self._removed:
            raise RuntimeError("the activations were removed")
        if self._writers is not None:
            raise RuntimeError("the activations are still being written")
        return self._arrays[index]

    def __len__(self) -> int:
        return len(self.layers)


@runtime_checkable
class Model(Protocol):
    """A sequence model over the symbols of a process, read where read_plan says.

    activations gives the model's stream at every layer, one row per position. log_probabilities
    gives the log-probability of each symbol, float64 (R, symbols), at the positions the model is
    read at to predict; add = (layer, vectors) adds one vector per position to that layer's stream
    first. release drops the weights; the model cannot be read after it.
    """

    name: str
    attention: str
    process: Process | None
    layers: tuple[str, ...]

    def activations(self, strings, hidden) -> tuple[Activations, Positions]: ...

    def log_probabilities(
        self, strings, hidden, add: tuple[str, np.ndarray] | None = None
    ) -> tuple[np.ndarray, Positions]: ...

    def release(self) -> None: ...


def checked_add(
    name: str,
    layers: tuple[str, ...],
    add: tuple[str, np.ndarray] | None,
    rows: int,
    width: int,
) -> tuple[str, np.ndarray] | None:
    """The add argument of a model's log_probabilities, checked: None, or (layer, vectors).

    The layer must be one of the model's layers, and the vectors a float32 numpy array (rows,
    width), one row per position read. name is the model's, for the message.
    """
    if add is None:
        return None
    layer, vectors = add
    if layer not in layers:
        raise ValueError(f"{name} has no layer {layer!r}; its layers are {layers}")
    shape = (rows, width)
    if not isinstance(vectors, np.ndarray):
        raise ValueError(f"the vectors to add must be a numpy array, not {type(vectors)}")
    if vectors.dtype != np.float32 or vectors.shape != shape:
        raise ValueError(
            f"the vectors to add must be a float32 array of shape {shape}, one row per"
            f" position, not a {vectors.dtype} array of shape {vectors.shape}"
        )
    return layer, vectors


_ADAPTER_FOLDER = re.compile(r"[a-z0-9][a-z0-9_.-]*")


@dataclass(frozen=True)
class Adapter:
    """A LoRA adapter from a previous experiment: its folder, and the sha256 of its weights file.

    folder is the name of the folder under adapters_root() that holds ADAPTER_CONFIG and
    ADAPTER_WEIGHTS: a plain name matching [a-z0-9][a-z0-9_.-]*, never a path. In the model table
    it is the model's own name. sha256 is that of the weights file, 64 lowercase hex characters.
    """

    folder: str
    sha256: str

    def __post_init__(self) -> None:
        if not (isinstance(self.folder, str) and _ADAPTER_FOLDER.fullmatch(self.folder)):
            raise ValueError(
                f"an adapter's folder must be a plain name matching {_ADAPTER_FOLDER.pattern},"
                f" not {self.folder!r}"
            )
        if not (isinstance(self.sha256, str) and re.fullmatch(r"[0-9a-f]{64}", self.sha256)):
            raise ValueError(
                f"an adapter's sha256 must be 64 lowercase hex characters, not {self.sha256!r}"
            )


@dataclass(frozen=True)
class ModelEntry:
    """One row of the model table.

    kind is "small" or "pretrained". For a small model, source is the name of its weights file in
    CHECKPOINTS and revision is that file's sha256. For a pretrained model, source is the Hugging
    Face hub id of its base model, or a local folder that holds one, and revision is the hub
    commit the base model is pinned to, 40 lowercase hex characters. process makes the process the
    model was trained on, or is None; when it is given, the layout has one symbol token for each
    symbol of the process. adapter is the LoRA adapter a pretrained model was fine-tuned with, on
    its process: a pretrained model has an adapter exactly when it has a process, and a small
    model never has one.
    """

    name: str
    kind: Literal["small", "pretrained"]
    source: str
    revision: str
    attention: Literal["bidirectional", "causal"]
    process: Callable[[], Process] | None
    layout: TokenLayout
    adapter: Adapter | None = None

    def __post_init__(self) -> None:
        if self.kind not in ("small", "pretrained"):
            raise ValueError(
                f"{self.name}: kind must be 'small' or 'pretrained', not {self.kind!r}"
            )
        if self.attention not in ("bidirectional", "causal"):
            raise ValueError(
                f"{self.name}: attention must be 'bidirectional' or 'causal',"
                f" not {self.attention!r}"
            )
        if self.attention == "causal" and self.layout.mask_token is not None:
            raise ValueError(f"{self.name}: a causal model never sees a mask token, so has none")
        if self.kind == "small" and not re.fullmatch(r"[0-9a-f]{64}", self.revision):
            raise ValueError(
                f"{self.name}: a small model's revision is the sha256 of its weights file, 64"
                f" lowercase hex characters, not {self.revision!r}"
            )
        if self.kind == "pretrained" and not re.fullmatch(r"[0-9a-f]{40}", self.revision):
            raise ValueError(
                f"{self.name}: a pretrained model's revision is the commit of its base model, 40"
                f" lowercase hex characters, not {self.revision!r}"
            )
        if self.kind == "small" and self.adapter is not None:
            raise ValueError(f"{self.name}: a small model has no adapter")
        if self.kind == "pretrained" and (self.adapter is None) != (self.process is None):
            raise ValueError(
                f"{self.name}: a pretrained model has an adapter exactly when it was trained on a"
                " process, and a base model has neither"
            )
        if self.process is not None:
            tokens = len(self.layout.symbol_tokens)
            symbols = self.process().symbols
            if tokens != symbols:
                raise ValueError(
                    f"{self.name}: the layout has {tokens} symbol tokens, but the process has"
                    f" {symbols} symbols"
                )


CHECKPOINTS = Path(__file__).resolve().parents[1] / "checkpoints"
# Where adapters are looked for unless ADAPTERS_VARIABLE names another folder; never committed.
ADAPTERS = Path(__file__).resolve().parents[1] / "adapters"
ADAPTERS_VARIABLE = "BELIEF_STATE_GEOMETRY_ADAPTERS"
# The two files an adapter's folder holds; only the weights file is checked against a sha256.
ADAPTER_CONFIG = "adapter_config.json"
ADAPTER_WEIGHTS = "adapter_model.safetensors"
# Set to "cpu" to load a pretrained model on the CPU, whether or not there is a GPU; no other value
# is taken.
DEVICE_VARIABLE = "BELIEF_STATE_GEOMETRY_DEVICE"

MASKED = TokenLayout((0, 1, 2), start_token=3, mask_token=4)
# Token 4 exists in the next-token models' vocabulary but was never trained, so it is no mask
# token; input column 64 was never trained either.
NEXT_TOKEN = TokenLayout((0, 1, 2), start_token=3, mask_token=None, trained_columns=64)
# The two-symbol models spell a string the same way: the start token follows the symbol tokens,
# and in the masked layout the mask token follows the start token.
MASKED_TWO_SYMBOLS = TokenLayout((0, 1), start_token=2, mask_token=3)
NEXT_TOKEN_TWO_SYMBOLS = TokenLayout((0, 1), start_token=2, mask_token=None, trained_columns=64)


def _small(
    name: str,
    attention: Literal["bidirectional", "causal"],
    layout: TokenLayout,
    process: Callable[[], Process],
    sha256: str,
) -> ModelEntry:
    return ModelEntry(name, "small", f"{name}.safetensors", sha256, attention, process, layout)


# The words behind the token ids, each with a leading space: the first assignment is " stone",
# " river", " cloud"; the second is " glass", " door", " lamp". A two-symbol process takes the
# first two tokens of the first assignment. Every input column of these models was trained, so
# trained_columns is None. Llama's tokenizer puts 128000 before a text; the other two put nothing.
LLADA_TOKENS = TokenLayout((11979, 13750, 10333), start_token=None, mask_token=126336)
LLADA_TOKENS_2 = TokenLayout((7966, 6377, 28651), start_token=None, mask_token=126336)
LLADA_TWO_SYMBOLS = TokenLayout((11979, 13750), start_token=None, mask_token=126336)
LLAMA_TOKENS = TokenLayout((9998, 15140, 9624), start_token=128000, mask_token=None)
LLAMA_TOKENS_2 = TokenLayout((9168, 6134, 29062), start_token=128000, mask_token=None)
LLAMA_TWO_SYMBOLS = TokenLayout((9998, 15140), start_token=128000, mask_token=None)
QWEN_TOKENS = TokenLayout((9798, 14796, 9437), start_token=None, mask_token=None)

# The base models: (Hugging Face hub id, commit).
LLADA_8B = ("GSAI-ML/LLaDA-8B-Base", "0f2787f2d87eac5eed8a087d5ecd24277e6255b2")
LLAMA_3_8B = ("meta-llama/Meta-Llama-3-8B", "8cde5ca8380496c9a6cc7ef3a8b46a0372a1d920")
QWEN_7B = ("Qwen/Qwen2.5-7B", "d149729398750b98c0af14eb82c78cfe92750796")


def _pretrained(
    name: str,
    base: tuple[str, str],
    attention: Literal["bidirectional", "causal"],
    layout: TokenLayout,
    process: Callable[[], Process] | None = None,
    sha256: str | None = None,
) -> ModelEntry:
    source, revision = base
    adapter = None if sha256 is None else Adapter(name, sha256)
    return ModelEntry(name, "pretrained", source, revision, attention, process, layout, adapter)


# The ten trained small models were trained in a previous experiment, each on the process of its
# row; the two untrained ones are described above their rows.
# name, attention, layout, process, sha256 of checkpoints/<name>.safetensors
MODELS: dict[str, ModelEntry] = {
    entry.name: entry
    for entry in (
        _small(
            "small-masked",
            "bidirectional",
            MASKED,
            mess3,
            "2784d4b1c7d9f3bdc8dfb8ea5ca45ff3071bdb81507c71e6e37118573410dd6d",
        ),
        _small(
            "small-next-token",
            "causal",
            NEXT_TOKEN,
            mess3,
            "acc8ad74b542e1ac00add97976571ca18b8fa1a4aa7a48ccb87563b302dec557",
        ),
        _small(
            "small-masked-seed-1",
            "bidirectional",
            MASKED,
            mess3,
            "73ed42f7a2bf6e460406367daaa372dadb9d0b6a2c7337e32f0f79b7c3b1c4e9",
        ),
        _small(
            "small-next-token-seed-1",
            "causal",
            NEXT_TOKEN,
            mess3,
            "bb1125dca1a6f6b2b26c022394f73cf60474b7822be371ce13cbb7cf34a5b6ae",
        ),
        _small(
            "small-next-token-zero-one-random",
            "causal",
            NEXT_TOKEN_TWO_SYMBOLS,
            zero_one_random,
            "03f4366ccdcb83dd77a7ac03979cef3129c26dd05ae5b438be01a55abf4e1bd8",
        ),
        _small(
            "small-masked-zero-one-random",
            "bidirectional",
            MASKED_TWO_SYMBOLS,
            zero_one_random,
            "011e873507c053bbbd95343ad5054f001cf18c9f5a60a0bafe38b0738eae79cd",
        ),
        _small(
            "small-next-token-random-random-xor",
            "causal",
            NEXT_TOKEN_TWO_SYMBOLS,
            random_random_xor,
            "e4eb0897397fca664b7273f81e0239bcf69b7ac167133522a2b735b4c24ed0f8",
        ),
        _small(
            "small-masked-random-random-xor",
            "bidirectional",
            MASKED_TWO_SYMBOLS,
            random_random_xor,
            "06622659cd37db659a0b342af313e13e70d7fc2d931b6e36cdba34379f22b319",
        ),
        # seed 1, for 160,000 steps
        _small(
            "small-masked-random-random-xor-seed-1",
            "bidirectional",
            MASKED_TWO_SYMBOLS,
            random_random_xor,
            "5ce535a20a58f4f6a05c7e9275e2fe6a5dbf156d604fe0eb3ec9a2ab01bbe7cd",
        ),
        # learning rate 3e-3, for 160,000 steps
        _small(
            "small-masked-random-random-xor-lr-0.003",
            "bidirectional",
            MASKED_TWO_SYMBOLS,
            random_random_xor,
            "2e8cd24d970e07e5ec6cebfa3747d10743ae0918c56491a79a9cbdeb65ad4cc7",
        ),
        # The masked mess3 model before its first training step, under seeds 0 and 1: the files
        # experiments/train_small.py writes with --steps 0. A control with untrained weights.
        _small(
            "small-masked-untrained",
            "bidirectional",
            MASKED,
            mess3,
            "2c7c7fbe59ea23aa9197dc68010eba6629f58d3c5640086a04a84f0b05e429ee",
        ),
        _small(
            "small-masked-untrained-seed-1",
            "bidirectional",
            MASKED,
            mess3,
            "54b21dd59f0b9c0e10d29c1c4f9511d75055e052a2a22f9e083f43a6a1c2c4be",
        ),
        # The pretrained models: a base model alone, or with a LoRA adapter. The adapters come
        # from a previous experiment, each trained on the process of its row.
        # name, base, attention, layout, process, sha256 of the adapter's weights file, which is
        # <name>/adapter_model.safetensors under adapters_root()
        _pretrained("llada-base", LLADA_8B, "bidirectional", LLADA_TOKENS),
        _pretrained("llama-base", LLAMA_3_8B, "causal", LLAMA_TOKENS),
        _pretrained("qwen-base", QWEN_7B, "causal", QWEN_TOKENS),
        _pretrained("llada-base-assignment-2", LLADA_8B, "bidirectional", LLADA_TOKENS_2),
        _pretrained("llama-base-assignment-2", LLAMA_3_8B, "causal", LLAMA_TOKENS_2),
        _pretrained(
            "llada-mess3",
            LLADA_8B,
            "bidirectional",
            LLADA_TOKENS,
            mess3,
            "f9d127d560cdc3d2bb57af523adf0428f28fc479e679e448bc43ed97be6f1a51",
        ),
        _pretrained(
            "llama-mess3",
            LLAMA_3_8B,
            "causal",
            LLAMA_TOKENS,
            mess3,
            "6157365cf09793b12c393763ccd674fbf1d57be21145f1ab0e9534ef67986417",
        ),
        _pretrained(
            "qwen-mess3",
            QWEN_7B,
            "causal",
            QWEN_TOKENS,
            mess3,
            "f56192de9285f4fdd64d500eb6d4dd11cdff611dd7fac9bb695cc0fecd6547af",
        ),
        _pretrained(
            "llada-mess3-assignment-2",
            LLADA_8B,
            "bidirectional",
            LLADA_TOKENS_2,
            mess3,
            "4bac7476e373e96a346f7ea9d6913e9d99fe6620b4fd96a58874dd8fe7ed3cc9",
        ),
        _pretrained(
            "llama-mess3-assignment-2",
            LLAMA_3_8B,
            "causal",
            LLAMA_TOKENS_2,
            mess3,
            "2ce6394b7de301630c227bca6126312f879e9c2aec6483ffe55882072b4f6b7d",
        ),
        _pretrained(
            "llada-zero-one-random",
            LLADA_8B,
            "bidirectional",
            LLADA_TWO_SYMBOLS,
            zero_one_random,
            "45076cbbf50343763ab91dffc9ecd6cab3dda54ffed36b5aae77d4592941f4c3",
        ),
        _pretrained(
            "llama-zero-one-random",
            LLAMA_3_8B,
            "causal",
            LLAMA_TWO_SYMBOLS,
            zero_one_random,
            "caa86280d8f8dcbb36c6268e6490cc6660c7c80139abead7be1160de2f1d2266",
        ),
        _pretrained(
            "llada-random-random-xor",
            LLADA_8B,
            "bidirectional",
            LLADA_TWO_SYMBOLS,
            random_random_xor,
            "3f9bc13bf8379ca861cd6c30a6903288e6b5b0783bb30fda3f2cd8efc97e77ad",
        ),
        _pretrained(
            "llama-random-random-xor",
            LLAMA_3_8B,
            "causal",
            LLAMA_TWO_SYMBOLS,
            random_random_xor,
            "2613de6f0ebba6e23df32147b798753a611a4d7b888f857dc52c2f2ee0bf7dd3",
        ),
    )
}


def adapters_root() -> Path:
    """The folder adapters are looked for in.

    The folder named by the environment variable ADAPTERS_VARIABLE, if it is set; otherwise
    ADAPTERS. The environment is read at each call.
    """
    if ADAPTERS_VARIABLE in os.environ:
        return Path(os.environ[ADAPTERS_VARIABLE])
    return ADAPTERS


def adapter_folder(entry: ModelEntry) -> Path | None:
    """The folder of the entry's adapter, checked; None for an entry with no adapter.

    The folder is adapters_root() / entry.adapter.folder. It must hold ADAPTER_CONFIG and
    ADAPTER_WEIGHTS, or FileNotFoundError says where adapters are looked for. The sha256 of the
    weights file must be the one in the entry, or ValueError. The config file is not hashed: its
    bytes differ between two saves of one adapter.
    """
    if entry.adapter is None:
        return None
    folder = adapters_root() / entry.adapter.folder
    if not ((folder / ADAPTER_CONFIG).is_file() and (folder / ADAPTER_WEIGHTS).is_file()):
        if ADAPTERS_VARIABLE in os.environ:
            where = f"{ADAPTERS_VARIABLE} is set to {os.environ[ADAPTERS_VARIABLE]}"
        else:
            where = f"{ADAPTERS_VARIABLE} is not set"
        raise FileNotFoundError(
            f"{entry.name}: no adapter at {folder}, which must hold {ADAPTER_CONFIG} and"
            f" {ADAPTER_WEIGHTS}. Adapters are looked for in the folder named by"
            f" {ADAPTERS_VARIABLE} if it is set, and otherwise in {ADAPTERS}; " + where
        )
    path = folder / ADAPTER_WEIGHTS
    with path.open("rb") as file:
        sha256 = hashlib.file_digest(file, "sha256").hexdigest()
    if sha256 != entry.adapter.sha256:
        raise ValueError(
            f"{path}: the file's sha256 is {sha256}, but the entry for {entry.name} expects"
            f" {entry.adapter.sha256}"
        )
    return folder


def pretrained_device(name: str) -> str:
    """The device a pretrained model is loaded on: "cuda", or "cpu" when DEVICE_VARIABLE says so.

    When DEVICE_VARIABLE is set to "cpu", the answer is "cpu" and torch is not imported. When it is
    not set, torch is asked for a GPU: "cuda" if it finds one, RuntimeError if it finds none. Any
    other value of the variable is refused. name is only for the message.
    """
    if DEVICE_VARIABLE in os.environ:
        value = os.environ[DEVICE_VARIABLE]
        if value != "cpu":
            raise ValueError(f"{DEVICE_VARIABLE} may only be set to 'cpu', not {value!r}")
        return "cpu"
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(f"{name} is a pretrained model and needs a GPU; torch finds none")
    return "cuda"


def check_loadable(name: str) -> None:
    """Raise what load_model would raise for the name before it reads any weights.

    In order: KeyError for a name not in MODELS; then, for a pretrained row, what
    pretrained_device(name) raises, then what adapter_folder raises for its entry, and then what
    _check_scratch raises: a pretrained model keeps its activations on disk, so a scratch folder
    that is not there or cannot be written stops it here rather than after its weights are loaded.
    Nothing more is checked for a small row. Nothing is downloaded.
    """
    if name not in MODELS:
        raise KeyError(f"no model is named {name!r}; the known models are {', '.join(MODELS)}")
    entry = MODELS[name]
    if entry.kind == "pretrained":
        pretrained_device(name)
        adapter_folder(entry)
        _check_scratch(name)


def _check_scratch(name: str) -> None:
    """Refuse a scratch folder that is not there (FileNotFoundError) or cannot be written
    (PermissionError), naming it. A file is made there and removed at once to find out."""
    root = scratch_folder()
    where = (
        f"activations on disk are written under the folder named by {SCRATCH_VARIABLE} if it is"
        " set, and otherwise under the system's temporary folder"
    )
    if not root.is_dir():
        raise FileNotFoundError(f"{name}: no scratch folder at {root}: {where}")
    try:
        with tempfile.TemporaryFile(dir=root):
            pass
    except OSError as error:
        raise PermissionError(
            f"{name}: the scratch folder {root} cannot be written: {where}"
        ) from error


def load_model(name: str) -> Model:
    """The model of that name in MODELS, after check_loadable(name).

    A small model's weights file is checked against the sha256 in its entry. For a pretrained
    model, a GPU (or DEVICE_VARIABLE set to "cpu"), the adapter's folder and the sha256 of its
    weights file are checked before any weights are read, and the base model is pinned to the
    commit in its entry. A pretrained model needs the optional packages; without them, ImportError
    says how to install them.
    """
    check_loadable(name)
    entry = MODELS[name]
    if entry.kind == "pretrained":
        device = pretrained_device(name)
        folder = adapter_folder(entry)
        try:
            from belief_state_geometry.pretrained import load_pretrained
        except ImportError as error:
            raise ImportError(
                f"{name} needs the optional packages: pip install -e '.[pretrained]'"
            ) from error
        return load_pretrained(entry, folder, device)
    path = CHECKPOINTS / entry.source
    sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    if sha256 != entry.revision:
        raise ValueError(
            f"{path}: the file's sha256 is {sha256}, but the entry for {name} expects"
            f" {entry.revision}"
        )
    from safetensors.torch import load_file

    from belief_state_geometry.small import SmallModel

    return SmallModel(entry, load_file(path, device="cpu"))


class CommandLine(NamedTuple):
    """What a script was given on its command line."""

    models: list[str]  # the model names given, in order; empty when none was given
    skip_saved: bool  # whether --skip-saved was given


# What -h and --help print under a script's docstring: the arguments of a script that reads
# models, and of one that reads none.
MODEL_ARGUMENTS = """\
arguments:
  model ...     models of the model table, by name; none: the script's default models
  --skip-saved  skip what is already saved with these sizes and seeds from the weights the model
                table names now, and load no model whose results are all saved
  -h, --help    print this message and exit"""
NO_ARGUMENTS = """\
arguments:
  -h, --help    print this message and exit"""


def command_line(
    arguments: Sequence[str] | None = None,
    description: str | None = None,
    *,
    takes_models: bool = True,
) -> CommandLine:
    """The model names and the one flag, --skip-saved, given to a script.

    arguments=None reads sys.argv[1:]; this is the only place the library reads it. --skip-saved may
    stand anywhere among the names. -h or --help, anywhere, prints description, the script's
    docstring as it is written, then the arguments the script takes, and exits with status 0. Any
    other argument that starts with "-" stops the program with a message naming it. The names are
    kept in order and are not checked here. takes_models=False is for a script that reads no
    model: it takes no argument but -h and --help, and any other stops the program.
    """
    if arguments is None:
        arguments = sys.argv[1:]
    if "-h" in arguments or "--help" in arguments:
        listed = MODEL_ARGUMENTS if takes_models else NO_ARGUMENTS
        print(f"{description.rstrip()}\n\n{listed}" if description else listed)
        raise SystemExit(0)
    if not takes_models:
        if arguments:
            raise SystemExit(
                f"the script takes no arguments but -h and --help, as it reads no model; given"
                f" {' '.join(arguments)}"
            )
        return CommandLine([], False)
    names = []
    skip_saved = False
    for argument in arguments:
        if argument == "--skip-saved":
            skip_saved = True
        elif argument.startswith("-"):
            raise SystemExit(f"unknown flag {argument}; the flags are --skip-saved and --help")
        else:
            names.append(argument)
    return CommandLine(names, skip_saved)


def model_names(default: Sequence[str], names: Sequence[str] | None = None) -> list[str]:
    """The names of the models to load, every one checked.

    names=None takes the names from the command line, by command_line; no names means default. An
    unknown name stops the program with a message listing the known names.
    """
    if names is None:
        names = command_line().models
    names = list(names) or list(default)
    unknown = [name for name in names if name not in MODELS]
    if unknown:
        raise SystemExit(
            f"unknown model names: {', '.join(unknown)}; the known names are {', '.join(MODELS)}"
        )
    return names


def each_model(
    default: Sequence[str],
    names: Sequence[str] | None = None,
    *,
    skip: Callable[[str], bool] | None = None,
) -> Iterator[Model]:
    """Load the named models one at a time, releasing each before the next is loaded.

    The names are those of model_names(default, names). When the loop starts, before the first
    model is loaded, every name is passed to check_loadable, skipped or not, so a run stops at its
    start when a later model cannot be loaded, such as one whose adapter is missing. A name that
    skip would skip is checked too: a run with --skip-saved on a machine with no GPU stops at its
    start even when every result is saved. skip, if given, is called with each name immediately
    before that model would be loaded; a model it returns True for is neither loaded nor yielded.
    A model is released when the caller moves on, and also when the caller's loop breaks or
    raises, so an exception raised by skip leaves no model loaded.
    """
    names = model_names(default, names)
    for name in names:
        check_loadable(name)
    import torch

    for name in names:
        if skip is not None and skip(name):
            continue
        model = load_model(name)
        try:
            yield model
        finally:
            model.release()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
