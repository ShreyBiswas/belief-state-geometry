"""A pretrained Hugging Face network, with or without a LoRA adapter, read where read_plan says.

PretrainedModel takes a network already loaded and reads it with forward hooks, at the columns
read_plan gives. A network of L blocks has L + 2 layers: layer_k for k < L is the stream entering
block k, layer_L the stream leaving the last block, which the final norm takes, and final_norm
what the output head reads. MODULES names the blocks, the final norm and the output head of each
model type it reads.

A pretrained model's activations are too large to hold in memory: each layer is written to a file
on disk as the strings run, in a DiskActivations. Its log-probabilities come from logits computed
in float32 from the final norm's rows and the output head's weights, outside autocast, whatever
the precision of the network.

load_network loads the base network of a pretrained entry, pinned to the commit in the entry, and
load_pretrained puts the entry's adapter on it, unmerged, and wraps it in a PretrainedModel.

Importing this module imports torch, transformers and peft. models.load_model imports it only when
a pretrained model is loaded.
"""

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM

from belief_state_geometry.models import (
    DiskActivations,
    ModelEntry,
    Positions,
    TokenLayout,
    checked_add,
    read_plan,
)

# config.model_type -> the blocks, the final norm and the output head, as module paths
MODULES: dict[str, tuple[str, str, str]] = {
    "llada": ("model.transformer.blocks", "model.transformer.ln_f", "model.transformer.ff_out"),
    "llama": ("model.layers", "model.norm", "lm_head"),
    "qwen2": ("model.layers", "model.norm", "lm_head"),
}
REMOTE_CODE = frozenset({"GSAI-ML/LLaDA-8B-Base"})  # its architecture is code in its own repository
MAPS_PER_BLOCK = 7  # the linear maps of a block that an adapter adapts
BATCH_SIZE = 16
LOGIT_CHUNK_ROWS = 256  # rows of a batch whose logits are formed at a time (see log_probabilities)


def adapted_modules(network: torch.nn.Module) -> list[str]:
    """The names of the modules that hold a LoRA adapter, sorted; [] for a network with none.

    A module holds one when its lora_A is a non-empty torch.nn.ModuleDict.
    """
    return sorted(
        name
        for name, module in network.named_modules()
        if isinstance(getattr(module, "lora_A", None), torch.nn.ModuleDict)
        and len(module.lora_A) > 0
    )


def _base(network: torch.nn.Module) -> torch.nn.Module:
    """The network under its adapter, or the network itself when it holds none."""
    return network.get_base_model() if isinstance(network, PeftModel) else network


class PretrainedModel:
    """A Hugging Face network, with or without a LoRA adapter, read where read_plan says.

    It is a Model. The network's blocks, final norm and output head are found by MODULES from its
    model type. The width is the output head's input width, and the device and precision are those
    of the head's weights. A network whose head has a bias, or whose configuration sets
    scale_logits, is refused: the logits are the final norm's rows times the head's weights alone.
    Strings are run batch_size at a time, under torch.inference_mode(), and under bfloat16 autocast
    exactly when the weights are bfloat16; only the columns read are kept.
    """

    def __init__(self, entry: ModelEntry, network: torch.nn.Module) -> None:
        name = entry.name
        base = _base(network)
        model_type = base.config.model_type
        if model_type not in MODULES:
            raise ValueError(
                f"{name}: the network's model type is {model_type!r}; the known types are"
                f" {', '.join(MODULES)}"
            )
        blocks, _, head = (base.get_submodule(path) for path in MODULES[model_type])
        if getattr(head, "bias", None) is not None:
            raise ValueError(
                f"{name}: the output head has a bias, but the logits are computed from its"
                " weights alone"
            )
        if getattr(base.config, "scale_logits", False):
            raise ValueError(
                f"{name}: the configuration sets scale_logits, which scales the logits after the"
                " output head, but the logits are computed as the final norm's rows times the"
                " output head's weights"
            )
        rows = head.weight.shape[0]
        layout = entry.layout
        for token in (*layout.symbol_tokens, layout.start_token, layout.mask_token):
            if token is not None and token >= rows:
                raise ValueError(
                    f"{name}: the layout's token {token} is beyond the output head's {rows} rows"
                )
        adapted = len(adapted_modules(network))
        if entry.adapter is not None and not adapted:
            raise ValueError(f"{name}: the entry names an adapter, but the network holds none")
        if entry.adapter is None and adapted:
            raise ValueError(f"{name}: the network holds an adapter, but the entry names none")
        if entry.adapter is not None and adapted != MAPS_PER_BLOCK * len(blocks):
            raise ValueError(
                f"{name}: {adapted} modules hold the adapter, not {MAPS_PER_BLOCK} in each of the"
                f" {len(blocks)} blocks"
            )
        network.eval()
        self._network: torch.nn.Module | None = network
        self._paths = MODULES[model_type]
        self._width = head.weight.shape[1]
        self._device = head.weight.device
        self._bfloat16 = head.weight.dtype == torch.bfloat16
        self._head32: torch.Tensor | None = None
        self.name = name
        self.attention = entry.attention
        self.process = entry.process() if entry.process is not None else None
        self.layout: TokenLayout = layout
        self.layers = tuple(f"layer_{k}" for k in range(len(blocks) + 1)) + ("final_norm",)
        self.revision = entry.revision
        self.batch_size = BATCH_SIZE

    def activations(self, strings, hidden) -> tuple[DiskActivations, Positions]:
        """The stream at every layer, one float32 row (width,) per position of read_plan.

        The rows are written to disk, one file per layer, as the batches run; the scratch disk is
        checked for room before the first forward pass. A bfloat16 stream widens to float32
        exactly. When a batch raises, the files written so far are removed before the exception
        leaves the method.
        """
        self._parts()  # refused after release, before a file is made
        tokens, columns, positions = read_plan(strings, hidden, self.attention, self.layout)
        activations = DiskActivations(self.layers, len(positions), self._width)
        try:
            for lo, record in self._run(tokens, columns, positions, self.layers):
                activations.write(
                    lo, [record[layer].float().cpu().numpy() for layer in self.layers]
                )
            return activations.finish(), positions
        except BaseException:
            # now, not when the exception and the frames it holds are dropped
            activations.remove()
            raise

    def log_probabilities(
        self, strings, hidden, add: tuple[str, np.ndarray] | None = None
    ) -> tuple[np.ndarray, Positions]:
        """Log-probabilities of each symbol, float64 (R, symbols), at the positions returned.

        The model is read to predict each position, by read_plan(..., predicting=True). The logits
        are the final norm's rows in float32 times the output head's weights in float32, computed
        outside autocast; the network's own logits are not used. The softmax runs in float64 over
        every row of the head, so a row's probabilities sum to at most one, the rest lying on
        tokens that are not symbols; they are not renormalised. The logits are formed
        LOGIT_CHUNK_ROWS rows at a time, keeping only the symbol columns, which changes no result.

        add = (layer, vectors) adds vectors, float32 (R, width) with one row per position returned
        and in that order, to the stream of the named layer at the column each position is read
        at. The stream becomes float32 there, and the network goes on with the edited stream; an
        edit at final_norm reaches the logits. With several reads in one string, a vector added at
        one read also reaches the others through the layers after it. On a bfloat16 network the
        baseline for an edit is a run with zero vectors, not one with add=None, which takes another
        path; on a float32 network the two agree bit for bit.
        """
        _, _, _, head = self._parts()  # refused after release
        tokens, columns, positions = read_plan(
            strings, hidden, self.attention, self.layout, predicting=True
        )
        edit = checked_add(self.name, self.layers, add, len(positions), self._width)
        if self._head32 is None:
            self._head32 = head.weight.detach().float()
        head32 = self._head32
        chunk_rows = LOGIT_CHUNK_ROWS
        symbol_tokens = torch.tensor(self.layout.symbol_tokens, device=self._device)
        result = np.empty((len(positions), len(symbol_tokens)), dtype=np.float64)
        for lo, record in self._run(tokens, columns, positions, ("final_norm",), edit):
            normed = record["final_norm"]
            for begin in range(0, len(normed), chunk_rows):
                rows = normed[begin : begin + chunk_rows]
                with torch.autocast(self._device.type, enabled=False):
                    logits = rows.float() @ head32.T
                log_softmax = torch.log_softmax(logits.double(), dim=-1)[:, symbol_tokens]
                result[lo + begin : lo + begin + len(rows)] = log_softmax.cpu().numpy()
        return result, positions

    def release(self) -> None:
        """Drop the network and the float32 copy of its head.

        The model cannot be read after this; a second release does nothing.
        """
        self._network = None
        self._head32 = None

    def _parts(
        self,
    ) -> tuple[torch.nn.Module, torch.nn.Module, torch.nn.Module, torch.nn.Module]:
        """The network as given, and its blocks, final norm and output head; refused after
        release."""
        if self._network is None:
            raise RuntimeError(f"{self.name} has been released; load it again to read it")
        base = _base(self._network)
        blocks, norm, head = (base.get_submodule(path) for path in self._paths)
        return self._network, blocks, norm, head

    def _run(
        self,
        tokens: np.ndarray,
        columns: np.ndarray,
        positions: Positions,
        kept: tuple[str, ...],
        edit: tuple[str, np.ndarray] | None = None,
    ) -> Iterator[tuple[int, dict[str, torch.Tensor]]]:
        """Run the strings batch_size at a time, skipping a batch that holds no position.

        Rows are string-major, so the positions of strings start .. stop - 1 are rows lo .. hi - 1.
        Hooks registered for each batch, and removed after it, read each layer's stream at the row
        in the batch and the column of each of those positions. edit = (layer, vectors) adds that
        batch's rows of the vectors to the named layer's stream there, in float32, first. Yields
        lo and the rows read of each layer in kept, (hi - lo, width) on the device, still inside
        torch.inference_mode().
        """
        network, blocks, norm, _ = self._parts()
        device = self._device
        n = tokens.shape[0]
        for start in range(0, n, self.batch_size):
            stop = min(start + self.batch_size, n)
            lo, hi = np.searchsorted(positions.string, [start, stop])
            if lo == hi:
                continue
            rows = torch.tensor(positions.string[lo:hi] - start, device=device)
            read = torch.tensor(columns[lo:hi], device=device)
            vectors = None if edit is None else torch.tensor(edit[1][lo:hi], device=device)
            ids = torch.tensor(tokens[start:stop], device=device)
            record: dict[str, torch.Tensor] = {}

            def seen(layer: str, stream: torch.Tensor) -> torch.Tensor:
                if edit is not None and layer == edit[0]:
                    stream = stream.to(torch.float32, copy=True)  # a copy even when float32
                    stream[rows, read] += vectors
                if layer in kept:
                    record[layer] = stream[rows, read]
                return stream  # the network goes on with what was read

            def entering(layer: str):
                def hook(module, args, kwargs):
                    return (seen(layer, args[0]), *args[1:]), kwargs

                return hook

            with torch.inference_mode():
                handles = []
                try:
                    # layer_k for k < L enters block k; layer_L enters the final norm
                    for layer, module in zip(self.layers[:-1], [*blocks, norm], strict=True):
                        handles.append(
                            module.register_forward_pre_hook(entering(layer), with_kwargs=True)
                        )
                    handles.append(
                        norm.register_forward_hook(
                            lambda module, args, output: seen("final_norm", output)
                        )
                    )
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=self._bfloat16):
                        network(input_ids=ids, use_cache=False)
                finally:
                    for handle in handles:
                        handle.remove()
                yield int(lo), record


def load_network(entry: ModelEntry, device: str) -> torch.nn.Module:
    """The base network of a pretrained entry, without its adapter, on the device, in eval mode.

    The base model is pinned to the commit in the entry; a local folder given as the source is read
    as it is, and the commit is not looked at. Its weights are bfloat16 on "cuda" and float32
    elsewhere. A base model in REMOTE_CODE runs the code of its own repository. Every model type
    but "llada" is told to keep no cache of past keys and values; LLaDA's own code keeps the
    setting of its configuration.
    """
    network = AutoModelForCausalLM.from_pretrained(
        entry.source,
        revision=entry.revision,
        torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        trust_remote_code=entry.source in REMOTE_CODE,
        low_cpu_mem_usage=True,
    )
    network = network.to(device).eval()
    if network.config.model_type != "llada":
        network.config.use_cache = False
    return network


def load_pretrained(entry: ModelEntry, adapter: Path | None, device: str) -> PretrainedModel:
    """The pretrained model of an entry: its base network, with the adapter in the folder given.

    adapter is the folder models.adapter_folder(entry) returned, already checked, or None for a
    base model. The adapter is held as one and never merged into the base weights. PretrainedModel
    then refuses an adapter that does not fit the entry or the network.
    """
    network = load_network(entry, device)
    if adapter is not None:
        network = PeftModel.from_pretrained(network, str(adapter)).eval()
    return PretrainedModel(entry, network)
