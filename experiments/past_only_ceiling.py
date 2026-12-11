"""Can a model's read-out beat the best that any past-only reader could do?

A past-only reader sees, at each position, only the visible symbols up to and including that
position. The best it can do is the exact past-only belief: the ceiling.

Two conditions, on the same strings:
    one_hidden      one hidden symbol per string, read where the model reads that symbol;
                    the target is the exact belief given every visible symbol on both sides.
    nothing_hidden  nothing hidden, read at every position the model can serve; the target
                    is the exact belief given the whole string.

The excess is the read-out's squared error minus the ceiling's, averaged within each test
string and then over test strings: a mean over test strings, with its standard error across them.
A read-out beats the ceiling when its excess is below zero by clearly more than that standard
error.

The strings are mess3 strings, so the experiment takes a model trained on mess3 or on no process:
among the pretrained models, the base models and those fine-tuned on mess3, under either token
assignment.

    python experiments/past_only_ceiling.py [--skip-saved] [model ...]
"""

import operator
import time
from collections.abc import Sequence

from belief_state_geometry.beliefs import past_only_beliefs, two_sided_beliefs
from belief_state_geometry.masking import hide_nothing, hide_scattered
from belief_state_geometry.models import MODELS, command_line, each_model, model_names
from belief_state_geometry.probing import fit_probe
from belief_state_geometry.processes import mess3
from belief_state_geometry.results import check_save, save, saved
from belief_state_geometry.statistics import excess_over_ceiling

DEFAULT_MODELS = ["small-masked", "small-next-token"]
STRINGS = 35_000  # one hidden symbol each: 35,000 read positions
WHOLE_STRINGS = 1_500  # the first 1,500 strings, nothing hidden: 64 or 65 positions each
LENGTH = 64
STRING_SEED = 0
HIDDEN_SEED = 1
SPLIT_SEED = 2


def run(
    models: Sequence[str] | None = None,
    strings_drawn: int = STRINGS,
    whole_strings: int = WHOLE_STRINGS,
    skip_saved: bool = False,
) -> None:
    """Run the experiment; strings_drawn sizes one_hidden and whole_strings nothing_hidden."""
    strings_drawn = operator.index(strings_drawn)
    whole_strings = operator.index(whole_strings)
    if strings_drawn < 1 or whole_strings < 1:
        raise ValueError(
            f"strings_drawn and whole_strings must each be at least 1, not {strings_drawn} and"
            f" {whole_strings}"
        )
    if whole_strings > strings_drawn:
        raise ValueError(f"whole_strings {whole_strings} exceeds strings_drawn {strings_drawn}")
    process = mess3()
    strings = process.sample(strings_drawn, length=LENGTH, seed=STRING_SEED)
    whole = strings[:whole_strings]
    conditions = {
        "one_hidden": (strings, hide_scattered(strings, count=1, seed=HIDDEN_SEED)),
        "nothing_hidden": (whole, hide_nothing(whole)),
    }
    # Saved with every result; save refuses to let a run with other sizes or seeds replace it.
    settings = {
        "strings": strings_drawn,
        "whole_strings": whole_strings,
        "length": LENGTH,
        "string_seed": STRING_SEED,
        "hidden_seed": HIDDEN_SEED,
        "split_seed": SPLIT_SEED,
    }

    # Before any model is loaded: a model of another process, or a result saved here with other
    # sizes or seeds, stops the run.
    names = model_names(DEFAULT_MODELS, models)
    for name in names:
        entry = MODELS[name]
        if entry.process is not None and entry.process().name != process.name:
            raise SystemExit(
                f"{name} was trained on {entry.process().name}, but this experiment reads"
                f" {process.name} strings"
            )
        for condition in conditions:
            check_save("past_only_ceiling", name, condition, settings=settings)

    def already_saved(name: str) -> bool:
        """With --skip-saved, whether both conditions of the model are already saved."""
        if skip_saved and all(
            saved("past_only_ceiling", name, c, settings=settings) for c in conditions
        ):
            print(f"{name}: every condition is saved with these settings; not loaded")
            return True
        return False

    # One model at a time, named on the command line; each is released before the next loads.
    for model in each_model(DEFAULT_MODELS, names, skip=already_saved):
        for condition, (inputs, hidden) in conditions.items():
            if skip_saved and saved("past_only_ceiling", model.name, condition, settings=settings):
                continue
            check_save("past_only_ceiling", model.name, condition, settings=settings)

            # every layer, at every position where the model can be read
            start = time.perf_counter()
            activations, positions = model.activations(inputs, hidden)
            try:
                forward = time.perf_counter() - start
                two_sided = two_sided_beliefs(process, inputs, hidden, at=positions)  # both sides
                past_only = past_only_beliefs(process, inputs, hidden, at=positions)  # the ceiling

                # a linear read-out at every layer, with the layer chosen on validation strings
                start = time.perf_counter()
                probe = fit_probe(activations, two_sided, positions, seed=SPLIT_SEED)
                probes = time.perf_counter() - start
            finally:
                activations.remove()  # activations kept on disk go now, even when a step fails
            del activations  # freed before the next condition's forward pass
            excess = excess_over_ceiling(probe, past_only)
            save(
                "past_only_ceiling",
                model.name,
                condition,
                settings=settings,
                probe=probe,
                excess=excess,
                past_only=past_only,
                dropped=positions.dropped,
                seconds={"forward": forward, "probes": probes},
            )
            print(
                f"{model.name:29} {condition:15} layer {probe.layer:11} "
                f"read-out R² {probe.test_r2:.4f}  ceiling R² {excess.ceiling_r2:.4f}  "
                f"excess error {excess.mean:+.4f} ± {excess.standard_error:.4f}  "
                f"({excess.strings:,} test strings, {positions.dropped:,} positions dropped; "
                f"forward {forward:.1f} s, probes {probes:.1f} s)"
            )


if __name__ == "__main__":
    run(skip_saved=command_line(description=__doc__).skip_saved)
