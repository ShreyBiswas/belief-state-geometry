"""Fine-tune a LoRA adapter on an 8B base model, by the recipe of the adapters the experiments read.

    python experiments/finetune.py [--learning-rate R] [--steps N] <fine-tuned model>

The name is a fine-tuned row of the model table. Its entry gives the base model at its commit, the
process the adapter learns, the attention and the token layout. A bidirectional model (LLaDA)
learns the masked objective, with a floor of FLOOR on the rate at which symbols are hidden; a
causal model (Llama, Qwen) learns the next-token objective. Both objectives and the loop are those
of training.py: AdamW at a constant rate with no weight decay, fresh strings at every step,
gradients clipped to CLIP over the adapter's parameters. The adapter has rank RANK, alpha ALPHA and
no dropout, on the seven linear maps of every block, and starts from torch.manual_seed(ADAPTER_SEED)
set just before it is built. It is trained once from that start at each rate of LEARNING_RATES, and
the rate with the lowest mean loss over its last SELECTION_WINDOW steps is kept. --learning-rate R
trains at R alone; --steps N trains N steps at each rate. The base runs in bfloat16 on the GPU and
the adapter in float32; the loss is taken on the logits as the network returns them.

The adapters the experiments read come from a previous experiment. They were made by these laws
and constants, but their strings and hiding were drawn from other random streams, so a run gives
another adapter. Each was trained at 1e-4 for 3,000 steps, except llama-zero-one-random,
trained at 3e-4 for 6,000 steps.

The adapter goes to trained/<name>/ and a record of the run to trained/<name>.json: the recipe, the
mean loss of each rate's last window, the rate kept, every loss, the sha256 and size of the adapter,
the versions of torch, transformers and peft, and the code version. trained/ has the layout the
loader looks for, so a new adapter is read by pointing BELIEF_STATE_GEOMETRY_ADAPTERS at trained/
and putting its sha256 into the table. No file is overwritten, and no result is saved.

Its tests train tiny models for a few steps. No test runs LLaDA's own class, which is code in its
hub repository: the line that turns on its checkpointing of whole layers runs in a test on a
stand-in that takes its place.
"""

import argparse
import hashlib
import importlib.metadata
import json
import operator
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import torch
from peft import (
    LoraConfig,
    PeftModel,
    get_peft_model,
    get_peft_model_state_dict,
    set_peft_model_state_dict,
)

from belief_state_geometry import models, pretrained
from belief_state_geometry.models import ADAPTER_WEIGHTS, MODELS, TokenLayout, model_names
from belief_state_geometry.processes import Process
from belief_state_geometry.results import code_version
from belief_state_geometry.training import train

RANK, ALPHA, DROPOUT = 16, 32, 0.0
SEVEN_MAPS = ("down_proj", "gate_proj", "k_proj", "o_proj", "q_proj", "up_proj", "v_proj")
TARGETS = {  # config.model_type -> what LoraConfig(target_modules=...) is given
    "llama": SEVEN_MAPS,
    "qwen2": SEVEN_MAPS,
    # the full path: LLaDA's output head is named ff_out, as each block's last map is, and the
    # head is not adapted
    "llada": (
        r"(.*\.)?transformer\.blocks\.\d+\."
        r"(q_proj|k_proj|v_proj|attn_out|ff_proj|up_proj|ff_out)"
    ),
}
LEARNING_RATES = (1e-4, 3e-4)
SELECTION_WINDOW = 500  # the rate with the lowest mean loss over its last 500 steps is kept
STEPS = 3_000
BATCH_SIZE = 64
LENGTH = 64
CLIP = 1.0  # the largest gradient norm, over the adapter's parameters
FLOOR = 1e-3  # the floor of the hiding rate, masked objective only
ADAPTER_SEED = 20260814  # torch.manual_seed, immediately before the adapter is built
STRING_SEED = 101
REPORT_EVERY = 100  # steps in each printed mean loss
OUT = Path(__file__).resolve().parents[1] / "trained"


def add_adapter(network: torch.nn.Module) -> PeftModel:
    """The network wrapped by a fresh LoRA adapter of the recipe, its base weights frozen."""
    model_type = network.config.model_type
    if model_type not in TARGETS:
        raise ValueError(
            f"no adapter targets are known for a model of type {model_type!r}; the known types"
            f" are {', '.join(TARGETS)}"
        )
    blocks = len(network.get_submodule(pretrained.MODULES[model_type][0]))
    targets = TARGETS[model_type]
    config = LoraConfig(
        r=RANK,
        lora_alpha=ALPHA,
        lora_dropout=DROPOUT,
        bias="none",
        target_modules=targets if isinstance(targets, str) else list(targets),
    )
    # The adapter's initial weights are the one draw from torch's global generator.
    torch.manual_seed(ADAPTER_SEED)
    model = get_peft_model(network, config)
    adapted = len(pretrained.adapted_modules(model))
    if adapted != pretrained.MAPS_PER_BLOCK * blocks:
        raise ValueError(
            f"{adapted} modules hold the adapter, not {pretrained.MAPS_PER_BLOCK} in each of the"
            f" {blocks} blocks"
        )
    others = [
        name for name, p in model.named_parameters() if p.requires_grad and "lora_" not in name
    ]
    if others:
        raise ValueError(f"only the adapter may be trained, but these are too: {', '.join(others)}")
    return model


def select_learning_rate(
    curves: Mapping[float, np.ndarray], window: int = SELECTION_WINDOW
) -> float:
    """The rate whose mean loss over its last window steps is lowest; the lower rate on a tie."""
    window = operator.index(window)
    if not curves:
        raise ValueError("there is no curve to choose a learning rate from")
    if window < 1:
        raise ValueError(f"the window must be at least 1 step, not {window}")
    means = {}
    for rate, curve in curves.items():
        curve = np.asarray(curve, dtype=np.float64)
        if curve.ndim != 1 or len(curve) < window:
            raise ValueError(
                f"the curve of learning rate {rate:g} has {curve.size} steps, fewer than the"
                f" window of {window}"
            )
        means[rate] = float(curve[-window:].mean())
    return min(means, key=lambda rate: (means[rate], rate))


def fine_tune(
    model: PeftModel,
    process: Process,
    layout: TokenLayout,
    attention: str,
    *,
    learning_rates: Sequence[float] = LEARNING_RATES,
    steps: int = STEPS,
    batch_size: int = BATCH_SIZE,
    length: int = LENGTH,
    window: int = SELECTION_WINDOW,
) -> tuple[float, dict[float, np.ndarray]]:
    """Train the adapter from its initial state at each rate; keep the best; return it and each
    rate's losses, float64 (steps,).

    Every rate starts from the same adapter, restored and checked tensor by tensor, and sees the
    same strings, as training.train draws step k's strings with seed (STRING_SEED, k). The model
    is left holding the kept rate's adapter, in eval mode.
    """
    rates = _rates(learning_rates)
    steps, window = operator.index(steps), operator.index(window)
    if not 1 <= window <= steps:
        raise ValueError(f"the window must lie in 1 .. {steps} steps, not {window}")
    base = model.get_base_model()
    head = base.get_submodule(pretrained.MODULES[base.config.model_type][2]).weight
    device, half = head.device, head.dtype == torch.bfloat16

    def forward(tokens: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=half):
            return model(input_ids=tokens.to(device)).logits

    def state() -> dict[str, torch.Tensor]:
        return {
            k: v.detach().to("cpu", copy=True)
            for k, v in get_peft_model_state_dict(model, save_embedding_layers=False).items()
        }

    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    initial, final, curves = state(), {}, {}
    for rate in rates:
        set_peft_model_state_dict(model, initial)
        restored = state()
        if restored.keys() != initial.keys() or not all(
            torch.equal(restored[key], initial[key]) for key in initial
        ):
            raise RuntimeError(f"the adapter was not restored to its start before rate {rate:g}")
        block = []

        def report(step: int, loss: float) -> None:
            block.append(loss)
            if step % REPORT_EVERY == 0 or step == steps:
                first = step - len(block) + 1
                print(f"rate {rate:g}: steps {first:,} to {step:,}, mean loss {np.mean(block):.6f}")
                block.clear()

        model.train()
        curves[rate] = train(
            forward,
            parameters,
            process,
            layout,
            attention,
            steps=steps,
            batch_size=batch_size,
            length=length,
            learning_rate=rate,
            seed=STRING_SEED,
            clip=CLIP,
            floor=FLOOR if attention == "bidirectional" else 0.0,
            report=report,
        )
        final[rate] = state()
    kept = select_learning_rate(curves, window)
    set_peft_model_state_dict(model, final[kept])
    model.eval()
    return kept, curves


def run(
    name: str,
    *,
    learning_rates: Sequence[float] = LEARNING_RATES,
    steps: int = STEPS,
    out: Path = OUT,
) -> Path:
    """Fine-tune the base of a fine-tuned row and write its adapter and record; return its folder.

    Every check comes before the base is loaded: the name, the row's adapter, the rates, the steps,
    the files in the way, and the GPU.
    """
    (name,) = model_names([], [name])  # an unknown name stops the program here
    entry = MODELS[name]
    if entry.adapter is None:
        raise SystemExit(
            f"{name} has no adapter, so it is no fine-tuned model of the table and there is no"
            " process to fine-tune it on"
        )
    rates = _rates(learning_rates)
    steps = operator.index(steps)
    if steps < 1:
        raise ValueError(f"steps must be at least 1, not {steps}")
    out = Path(out)
    folder, record_path = out / name, out / f"{name}.json"
    for path in (folder, record_path):
        if path.exists():
            raise ValueError(f"{path} exists, and finetune.py never overwrites a file")
    window = min(SELECTION_WINDOW, steps)
    started = time.perf_counter()
    network = pretrained.load_network(entry, models.pretrained_device(name))

    # Train in little memory: recompute each block's activations in the backward pass.
    model_type = network.config.model_type
    if model_type == "llada":  # its own class, whose strategies are in its configuration module
        strategy = sys.modules[type(network.config).__module__].ActivationCheckpointingStrategy
        network.model.set_activation_checkpointing(strategy.whole_layer)
    else:
        network.config.use_cache = False
        network.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    # With the base frozen and checkpointed, the adapter would get no gradient without this.
    network.enable_input_require_grads()
    model = add_adapter(network)

    process = entry.process()
    kept, curves = fine_tune(
        model,
        process,
        entry.layout,
        entry.attention,
        learning_rates=rates,
        steps=steps,
        window=window,
    )
    seconds = time.perf_counter() - started
    model.save_pretrained(folder, save_embedding_layers=False)
    weights = folder / ADAPTER_WEIGHTS
    with weights.open("rb") as file:
        sha256 = hashlib.file_digest(file, "sha256").hexdigest()
    means = {f"{rate:g}": float(curve[-window:].mean()) for rate, curve in curves.items()}
    targets = TARGETS[model_type]
    record = {
        "name": name,
        "source": entry.source,
        "revision": entry.revision,
        "process": process.name,
        "attention": entry.attention,
        "layout": {
            "symbol_tokens": list(entry.layout.symbol_tokens),
            "start_token": entry.layout.start_token,
            "mask_token": entry.layout.mask_token,
            "trained_columns": entry.layout.trained_columns,
        },
        "rank": RANK,
        "alpha": ALPHA,
        "dropout": DROPOUT,
        "targets": targets if isinstance(targets, str) else list(targets),
        "learning_rates": list(rates),
        "window": window,
        "window_means": means,
        "learning_rate": kept,
        "steps": steps,
        "batch_size": BATCH_SIZE,
        "length": LENGTH,
        "clip": CLIP,
        "floor": FLOOR if entry.attention == "bidirectional" else 0.0,
        "adapter_seed": ADAPTER_SEED,
        "string_seed": STRING_SEED,
        "sha256": sha256,
        "bytes": weights.stat().st_size,
        "versions": {
            package: importlib.metadata.version(package)
            for package in ("torch", "transformers", "peft")
        },
        "code_version": code_version(),
        "seconds": seconds,
        "losses": {f"{rate:g}": curve.tolist() for rate, curve in curves.items()},
    }
    record_path.write_text(json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n")
    shown = ", ".join(f"{rate} {mean:.6f}" for rate, mean in means.items())
    print(f"{name}: mean loss of the last {window} steps at each rate: {shown}; kept {kept:g}")
    print(f"{name}: wrote {folder}, adapter sha256 {sha256}; the table's is {entry.adapter.sha256}")
    return folder


def _rates(learning_rates: Sequence[float]) -> tuple[float, ...]:
    """The learning rates as floats: at least one, all different, each above 0."""
    rates = tuple(float(rate) for rate in learning_rates)
    if not rates or len(set(rates)) != len(rates) or not all(rate > 0 for rate in rates):
        raise ValueError(
            f"the learning rates must be one or more different rates above 0, not {rates}"
        )
    return rates


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("model", help="a fine-tuned model of the model table")
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=None,
        help="train at this rate alone, instead of choosing between LEARNING_RATES",
    )
    parser.add_argument("--steps", type=int, default=STEPS, help="steps at each rate")
    arguments = parser.parse_args()
    rates = LEARNING_RATES if arguments.learning_rate is None else (arguments.learning_rate,)
    run(arguments.model, learning_rates=rates, steps=arguments.steps)
