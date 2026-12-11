"""Train small transformers on strings of a process, each by its published checkpoint's recipe.

    python experiments/train_small.py [--steps N] [model ...]

Each name is a small model of the model table. Its entry gives the process, the attention and the
token layout, SEEDS gives its seed, and RECIPES its steps, learning rate and gradient clipping.
RECIPES is the recipe of each published checkpoint, so a name given with no option is trained as
its checkpoint was. --steps N trains N steps instead, and --steps 0 writes the initial weights.
With no names, small-masked and small-next-token are trained. A causal model learns the
next-token objective and a bidirectional one the masked objective, both from training.py, with
AdamW at a constant learning rate, no weight decay and fresh strings at every step. At the 4 to 5
steps a second measured on one CPU thread, 50,000 steps take about 3 hours and 80,000 about 5.

The weights go to trained/<name>.safetensors and a record of the run to trained/<name>.json: the
recipe, the sha256 and size of the weights, the code version, the mean loss of each 1,000 steps,
and the loss gap of the weights written, measured as loss_gap.py measures it. Nothing is written
to checkpoints/ and no file is overwritten: retrained weights join the model table only when
someone puts their sha256 there.

Retraining gives slightly different weights, as the published checkpoints drew their strings and
hiding from other random streams. The two untrained ones are exactly what this script writes.
"""

import argparse
import dataclasses
import hashlib
import json
import operator
import runpy
import time
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from belief_state_geometry.beliefs import next_symbol_probabilities, symbol_posteriors
from belief_state_geometry.masking import hide_each_count, hide_nothing
from belief_state_geometry.models import CHECKPOINTS, MODELS, ModelEntry, model_names
from belief_state_geometry.results import code_version
from belief_state_geometry.small import HEADS, SmallModel, SmallTransformer
from belief_state_geometry.statistics import LossGap, masked_loss_gap, next_token_loss_gap
from belief_state_geometry.training import WEIGHT_DECAY, train

DEFAULT_MODELS = ["small-masked", "small-next-token"]
BATCH_SIZE = 64
LENGTH = 64
LEARNING_RATE = 1e-3
CLIP = 1.0  # the largest gradient norm
STEPS = {"causal": 50_000, "bidirectional": 80_000}  # next-token and masked models
BLOCKS, WIDTH, MLP = 3, 64, 256  # the head count is small.HEADS
REPORT_EVERY = 1_000  # steps in each printed mean loss
# The loss gap is measured as loss_gap.py measures it, with its sizes and seeds, read from it.
_LOSS_GAP = runpy.run_path(str(Path(__file__).with_name("loss_gap.py")))
GAP_STRINGS_PER_COUNT = _LOSS_GAP["STRINGS_PER_COUNT"]  # strings for each number hidden
GAP_LENGTH = _LOSS_GAP["LENGTH"]
GAP_STRING_SEED = _LOSS_GAP["STRING_SEED"]
GAP_HIDDEN_SEED = _LOSS_GAP["HIDDEN_SEED"]
SEEDS = {  # set by torch.manual_seed immediately before each model's network is built
    "small-masked": 0,
    "small-next-token": 0,
    "small-masked-seed-1": 1,
    "small-next-token-seed-1": 1,
    "small-next-token-zero-one-random": 0,
    "small-masked-zero-one-random": 0,
    "small-next-token-random-random-xor": 0,
    "small-masked-random-random-xor": 0,
    "small-masked-random-random-xor-seed-1": 1,
    "small-masked-random-random-xor-lr-0.003": 0,
    "small-masked-untrained": 0,
    "small-masked-untrained-seed-1": 1,
}


class Recipe(NamedTuple):
    """How a model is trained."""

    steps: int
    learning_rate: float
    clip: float | None  # the largest gradient norm, or None for no clipping


# The recipe each published checkpoint was trained by.
RECIPES = {
    "small-masked": Recipe(STEPS["bidirectional"], LEARNING_RATE, CLIP),
    "small-next-token": Recipe(STEPS["causal"], LEARNING_RATE, None),
    "small-masked-seed-1": Recipe(STEPS["bidirectional"], LEARNING_RATE, CLIP),
    "small-next-token-seed-1": Recipe(STEPS["causal"], LEARNING_RATE, None),
    "small-next-token-zero-one-random": Recipe(STEPS["causal"], LEARNING_RATE, CLIP),
    "small-masked-zero-one-random": Recipe(STEPS["bidirectional"], LEARNING_RATE, CLIP),
    "small-next-token-random-random-xor": Recipe(STEPS["causal"], LEARNING_RATE, CLIP),
    "small-masked-random-random-xor": Recipe(STEPS["bidirectional"], LEARNING_RATE, CLIP),
    "small-masked-random-random-xor-seed-1": Recipe(160_000, LEARNING_RATE, CLIP),
    "small-masked-random-random-xor-lr-0.003": Recipe(160_000, 3e-3, CLIP),
    # the masked mess3 recipe stopped before its first step
    "small-masked-untrained": Recipe(0, LEARNING_RATE, CLIP),
    "small-masked-untrained-seed-1": Recipe(0, LEARNING_RATE, CLIP),
}
OUT = Path(__file__).resolve().parents[1] / "trained"


def run(
    models: Sequence[str] | None = None,
    steps: int | None = None,
    out: Path = OUT,
    gap_strings_per_count: int = GAP_STRINGS_PER_COUNT,
) -> list[Path]:
    """Train each named model and write its weights and record to out; return the weights paths.

    Each name is trained by its recipe in RECIPES; steps, if given, replaces the recipe's steps,
    and steps=0 writes the initial weights. Every name and destination is checked before the
    first network is built, so a refusal costs nothing.
    """
    # Every check first: a bad name, a bad size or a file in the way stops the run here.
    names = model_names(DEFAULT_MODELS, models or DEFAULT_MODELS)
    for name in names:
        if MODELS[name].kind != "small" or name not in SEEDS or name not in RECIPES:
            raise SystemExit(
                f"{name} is not a small model of the table with a seed in SEEDS and a recipe in"
                " RECIPES, so train_small.py cannot train it"
            )
    for name in names:
        if names.count(name) > 1:
            raise ValueError(f"{name} is named twice")
    if steps is not None:
        steps = operator.index(steps)
        if steps < 0:
            raise ValueError(f"steps must be at least 0, not {steps}")
    if GAP_LENGTH > LENGTH:
        raise ValueError(
            f"the loss gap is measured on strings of {GAP_LENGTH} symbols, but the network is built"
            f" for strings of {LENGTH}"
        )
    gap_strings_per_count = operator.index(gap_strings_per_count)
    if gap_strings_per_count < 2:
        raise ValueError(
            "the stratified loss gap needs two strings for each hidden count, so"
            f" gap_strings_per_count must be at least 2, not {gap_strings_per_count}"
        )
    out = Path(out)
    if out.resolve() == CHECKPOINTS.resolve():
        raise ValueError(
            f"{out} holds the published weights, and train_small.py never writes there"
        )
    for name in names:
        for path in (out / f"{name}.safetensors", out / f"{name}.json"):
            if path.exists():
                raise ValueError(f"{path} exists, and train_small.py never overwrites a file")
    out.mkdir(parents=True, exist_ok=True)

    paths = []
    for name in names:
        entry = MODELS[name]
        layout = entry.layout
        recipe = RECIPES[name] if steps is None else RECIPES[name]._replace(steps=steps)
        count = recipe.steps
        clipping = "no clipping" if recipe.clip is None else f"gradients clipped to {recipe.clip}"
        print(
            f"{name}: {count:,} steps from seed {SEEDS[name]} at learning rate"
            f" {recipe.learning_rate}, {clipping}"
        )

        # The initial weights are the one draw from torch's global generator.
        torch.manual_seed(SEEDS[name])
        module = SmallTransformer(
            entry.attention,
            vocabulary=len(layout.symbol_tokens) + 2,
            positions=LENGTH + 1,
            blocks=BLOCKS,
            width=WIDTH,
            heads=HEADS,
            mlp=MLP,
        )

        block = []  # the losses since the last printed mean

        def report(step: int, loss: float) -> None:
            block.append(loss)
            if step % REPORT_EVERY == 0 or step == count:
                first = step - len(block) + 1
                print(f"{name}: steps {first:,} to {step:,}, mean loss {np.mean(block):.6f}")
                block.clear()

        process = entry.process()
        module.train()
        started = time.perf_counter()
        losses = train(
            lambda tokens: module(tokens)[0],
            list(module.parameters()),
            process,
            layout,
            entry.attention,
            steps=count,
            batch_size=BATCH_SIZE,
            length=LENGTH,
            learning_rate=recipe.learning_rate,
            seed=SEEDS[name],
            clip=recipe.clip,
            report=report,
        )
        seconds = time.perf_counter() - started
        module.eval()

        path = out / f"{name}.safetensors"
        save_file({k: v.contiguous() for k, v in module.state_dict().items()}, path)
        sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        size = path.stat().st_size
        # the model read records the file's own sha256, not the table's
        gap = _loss_gap(dataclasses.replace(entry, revision=sha256), path, gap_strings_per_count)

        record = {
            "name": name,
            "process": process.name,
            "attention": entry.attention,
            "layout": dataclasses.asdict(layout),
            "seed": SEEDS[name],
            "steps": count,
            "batch_size": BATCH_SIZE,
            "length": LENGTH,
            "learning_rate": recipe.learning_rate,
            "weight_decay": WEIGHT_DECAY,
            "clip": recipe.clip,
            "sha256": sha256,
            "bytes": size,
            "code_version": code_version(),
            "torch": str(torch.__version__),
            "seconds": seconds,
            "block_losses": [
                float(losses[i : i + REPORT_EVERY].mean()) for i in range(0, count, REPORT_EVERY)
            ],
            "loss_gap": dataclasses.asdict(gap),
        }
        text = json.dumps(record, indent=2, sort_keys=True, allow_nan=False)
        (out / f"{name}.json").write_text(text + "\n")
        print(
            f"{name}: wrote {path} ({size:,} bytes), sha256 {sha256};"
            f" the table's is {entry.revision}"
        )
        print(
            f"{name}: loss gap {gap.gap:+.6f} ± {gap.standard_error:.6f} nats,"
            f" {gap.relative:+.2%} of the optimal loss {gap.optimal_loss:.6f}"
        )
        paths.append(path)
    return paths


def _loss_gap(entry: ModelEntry, path: Path, strings_per_count: int) -> LossGap:
    """The loss gap of the weights in path, measured as loss_gap.py measures it.

    The strings are strings_per_count * GAP_LENGTH strings of the model's process. A causal model
    is scored with nothing hidden, at every symbol it predicts; a bidirectional one at the hidden
    symbols of hide_each_count, strings_per_count strings hiding each number of symbols from 1 to
    GAP_LENGTH. The model is released before this returns.
    """
    model = SmallModel(entry, load_file(path))
    try:
        process = model.process
        strings = process.sample(strings_per_count * GAP_LENGTH, GAP_LENGTH, seed=GAP_STRING_SEED)
        if entry.attention == "causal":
            hidden = hide_nothing(strings)
            log_probabilities, positions = model.log_probabilities(strings, hidden)
            optimum = next_symbol_probabilities(process, strings, hidden, at=positions)
            return next_token_loss_gap(log_probabilities, optimum, strings, positions)
        hidden = hide_each_count(strings, seed=GAP_HIDDEN_SEED)
        log_probabilities, positions = model.log_probabilities(strings, hidden)
        optimum = symbol_posteriors(process, strings, hidden, at=positions)
        return masked_loss_gap(log_probabilities, optimum, strings, positions)
    finally:
        model.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("models", nargs="*", help="small models of the model table")
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="train N steps instead of the recipe's; 0 writes the initial weights",
    )
    arguments = parser.parse_args()
    run(arguments.models, steps=arguments.steps)
