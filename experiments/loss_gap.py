"""How far is each model's loss from the best that any model could do?

The loss gap is the model's code length for each symbol it predicts minus the code length that
exact inference gives the same symbol, on the same strings with the same symbols hidden, in nats
per symbol. It is 0 for a model that predicts as well as exact inference. The model's
probabilities are taken over its whole vocabulary, as in training, and never renormalised over
the symbols.

    causal          next_token: every symbol, predicted from the symbols before it, against the
                    exact next-symbol probability.
    bidirectional   masked: STRINGS_PER_COUNT strings for each number of hidden symbols from 1 to
                    LENGTH, each hidden symbol predicted from every visible one, against the exact
                    posterior of that symbol. The code lengths are averaged within each string,
                    then within each hidden count, then over counts: the expected value of the
                    masked training objective, whose hiding rate is uniform, with no floor on the
                    rate.

The standard error is taken across strings, within each hidden count.

The experiment takes a model trained on a process; a model trained on none has no optimum to meet.

    python experiments/loss_gap.py [--skip-saved] [model ...]
"""

import operator
import time
from collections.abc import Sequence

from belief_state_geometry.beliefs import next_symbol_probabilities, symbol_posteriors
from belief_state_geometry.masking import hide_each_count, hide_nothing
from belief_state_geometry.models import MODELS, command_line, each_model, model_names
from belief_state_geometry.results import check_save, save, saved
from belief_state_geometry.statistics import masked_loss_gap, next_token_loss_gap

DEFAULT_MODELS = [
    "small-masked",
    "small-next-token",
    "small-masked-seed-1",
    "small-next-token-seed-1",
    "small-next-token-zero-one-random",
    "small-masked-zero-one-random",
    "small-next-token-random-random-xor",
    "small-masked-random-random-xor",
    "small-masked-random-random-xor-seed-1",
    "small-masked-random-random-xor-lr-0.003",
]
STRINGS_PER_COUNT = 32  # per hidden count 1 .. LENGTH: 2,048 strings in all
LENGTH = 64
STRING_SEED = 0
HIDDEN_SEED = 1
CONDITION = {"causal": "next_token", "bidirectional": "masked"}  # the objective of each attention


def run(
    models: Sequence[str] | None = None,
    strings_per_count: int = STRINGS_PER_COUNT,
    skip_saved: bool = False,
) -> None:
    """Run the experiment on strings_per_count * LENGTH strings of each model's process."""
    strings_per_count = operator.index(strings_per_count)
    if strings_per_count < 2:
        raise ValueError(
            "strings_per_count must be at least 2, so that each hidden count has a standard"
            f" error, not {strings_per_count}"
        )
    # Saved with every result; a result saved with other sizes or seeds is never replaced.
    settings = {
        "strings_per_count": strings_per_count,
        "length": LENGTH,
        "string_seed": STRING_SEED,
        "hidden_seed": HIDDEN_SEED,
    }

    # Before any model is loaded: a model with no optimum, or a result saved here with other
    # sizes or seeds, stops the run.
    names = model_names(DEFAULT_MODELS, models)
    for name in names:
        if MODELS[name].process is None:
            raise SystemExit(f"{name} was trained on no process, so it has no optimum to meet")
        check_save("loss_gap", name, CONDITION[MODELS[name].attention], settings=settings)

    def already_saved(name: str) -> bool:
        """With --skip-saved, whether the model's result is already saved."""
        condition = CONDITION[MODELS[name].attention]
        if skip_saved and saved("loss_gap", name, condition, settings=settings):
            print(f"{name}: {condition} is saved with these settings; not loaded")
            return True
        return False

    # One model at a time, named on the command line; each is released before the next loads.
    for model in each_model(DEFAULT_MODELS, names, skip=already_saved):
        process = model.process
        condition = CONDITION[model.attention]
        check_save("loss_gap", model.name, condition, settings=settings)
        strings = process.sample(strings_per_count * LENGTH, LENGTH, seed=STRING_SEED)
        if model.attention == "causal":
            hidden = hide_nothing(strings)
        else:  # strings_per_count strings hide each number of symbols from 1 to LENGTH
            hidden = hide_each_count(strings, seed=HIDDEN_SEED)

        start = time.perf_counter()
        log_probabilities, positions = model.log_probabilities(strings, hidden)
        forward = time.perf_counter() - start
        if model.attention == "causal":
            optimum = next_symbol_probabilities(process, strings, hidden, at=positions)
            gap = next_token_loss_gap(log_probabilities, optimum, strings, positions)
        else:
            optimum = symbol_posteriors(process, strings, hidden, at=positions)
            gap = masked_loss_gap(log_probabilities, optimum, strings, positions)

        save(
            "loss_gap",
            model.name,
            condition,
            settings=settings,
            gap=gap,
            dropped=positions.dropped,
            seconds={"forward": forward},
        )
        print(
            f"{model.name:39} {condition:10} model {gap.model_loss:.5f}  "
            f"optimum {gap.optimal_loss:.5f}  gap {gap.gap:+.6f} ± {gap.standard_error:.6f} "
            f"nats per symbol ({100 * gap.relative:+.3f}% of the optimum; {gap.strings:,} "
            f"strings, {positions.dropped:,} positions dropped; forward {forward:.1f} s)"
        )


if __name__ == "__main__":
    run(skip_saved=command_line(description=__doc__).skip_saved)
