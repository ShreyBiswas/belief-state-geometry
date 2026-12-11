"""Does a model carry the belief: by layer, by number of symbols hidden, by depth in a hidden run?

A linear read-out is fitted at every layer of the model, on training strings; the layer is chosen
on validation strings, and the read-out is scored on test strings. Where the model is read, and
what it is read against, depends on its attention:

    bidirectional   read at each hidden symbol, where it sees the mask token, against the exact
                    belief given every visible symbol on both sides. Two conditions for each
                    hidden count: scattered_<count> hides that many symbols at random places, and
                    suffix_<count> hides the last that many, so every hidden symbol lies in the
                    run that ends the string.
    causal          nothing hidden, read at every position it can serve, against the exact belief
                    given the symbols so far: nothing_hidden.

A model trained on a process is read on strings of that process, and a model trained on none on
mess3 strings. Every model in the table can be read. Every condition takes the first strings of
one sample per process, so every model of a process sees the same strings, and the two conditions
of a hidden count share their strings.

Besides the test R² at every layer, each condition saves, from the test strings:
    concentration   the read-out's largest coordinate minus the exact belief's, averaged within
                    each string and then over strings;
    by_depth        the R² at each depth inside a hidden run, with the squared error beside it;
    contraction     the slope of the log distance from the start distribution against depth, at
                    depths 1 to 10, for the read-out and for the exact belief on the same rows
                    (suffix conditions of two or more hidden symbols only: their runs end the
                    string, so no visible symbol after a run pulls on the belief). It is on the
                    log scale, unlike the contraction factor of law_checks.py: see
                    statistics.ContractionRate.
Each condition also saves its hidden count and its pattern (none, scattered or suffix), and one
with symbols hidden saves each position's depth in its run and whether the run ends the string,
from which by_depth and contraction are computed.

    python experiments/readouts.py [--skip-saved] [model ...]
"""

import operator
import time
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from typing import NamedTuple

import numpy as np

from belief_state_geometry.beliefs import past_only_beliefs, run_depths, two_sided_beliefs
from belief_state_geometry.masking import hide_nothing, hide_scattered, hide_suffix
from belief_state_geometry.models import MODELS, command_line, each_model, model_names
from belief_state_geometry.probing import fit_probe
from belief_state_geometry.processes import mess3
from belief_state_geometry.results import check_save, save, saved
from belief_state_geometry.statistics import concentration, contraction_rate, r_squared_by_depth

DEFAULT_MODELS = [
    "small-masked",
    "small-next-token",
    "small-masked-seed-1",
    "small-next-token-seed-1",
    "small-masked-zero-one-random",
    "small-next-token-zero-one-random",
    "small-masked-random-random-xor",
    "small-next-token-random-random-xor",
]
WHOLE_STRINGS = 1_500  # nothing hidden: 64 or 65 read positions each
HIDDEN_STRINGS = {6: 6_000, 19: 1_800, 32: 1_100, 45: 800, 58: 800}  # hidden count -> strings
LENGTH = 64
STRING_SEED = 0
HIDDEN_SEED = 1  # a scattered mask's seed is (HIDDEN_SEED, count)
SPLIT_SEED = 2
SHOWN_DEPTHS = (1, 2, 4, 8, 16)  # the depths whose R² is printed; every depth is saved


class Condition(NamedTuple):
    """How many strings a condition takes, and which of their symbols it hides."""

    strings: int
    count: int  # hidden symbols per string
    pattern: str  # "none", "scattered" or "suffix"
    hide: Callable[[np.ndarray], np.ndarray]  # strings -> hidden


def conditions(
    attention: str, whole_strings: int, hidden_strings: Mapping[int, int]
) -> dict[str, Condition]:
    """The conditions a model of this attention takes, by name."""
    if attention == "causal":
        return {"nothing_hidden": Condition(whole_strings, 0, "none", hide_nothing)}
    found = {}
    for count, n in hidden_strings.items():
        seed = (HIDDEN_SEED, count)
        scattered = partial(hide_scattered, count=count, seed=seed)
        found[f"scattered_{count}"] = Condition(n, count, "scattered", scattered)
        found[f"suffix_{count}"] = Condition(n, count, "suffix", partial(hide_suffix, count=count))
    return found


def run(
    models: Sequence[str] | None = None,
    whole_strings: int = WHOLE_STRINGS,
    hidden_strings: Mapping[int, int] = HIDDEN_STRINGS,
    skip_saved: bool = False,
) -> None:
    """Run the experiment; whole_strings sizes nothing_hidden, hidden_strings the hidden counts."""
    whole_strings = operator.index(whole_strings)
    hidden_strings = {operator.index(c): operator.index(n) for c, n in hidden_strings.items()}
    # A size below 1 leaves nothing to read: it stops the run before any model is loaded.
    if whole_strings < 1:
        raise ValueError(f"whole_strings must be at least 1, not {whole_strings}")
    for count, n in hidden_strings.items():
        if count < 1 or n < 1:
            raise ValueError(
                "a hidden count and its number of strings must each be at least 1, not"
                f" {count} and {n}"
            )
    # Saved with every result; a result saved with other sizes or seeds is never replaced.
    settings = {
        "whole_strings": whole_strings,
        "hidden_strings": {str(count): n for count, n in hidden_strings.items()},
        "length": LENGTH,
        "string_seed": STRING_SEED,
        "hidden_seed": HIDDEN_SEED,
        "split_seed": SPLIT_SEED,
    }

    # Before any model is loaded: the strings of each process and the mask of each condition, so
    # a size they cannot take stops the run here, and so does a result saved here with other
    # sizes or seeds.
    names = model_names(DEFAULT_MODELS, models)
    pool_size = max([whole_strings, *hidden_strings.values()])
    processes, pools, masks = {}, {}, {}
    for name in names:
        entry = MODELS[name]
        # a model trained on no process is read on mess3 strings
        process = processes[name] = entry.process() if entry.process is not None else mess3()
        if process.name not in pools:  # every model of a process reads the same strings
            pools[process.name] = process.sample(pool_size, LENGTH, seed=STRING_SEED)
        found = conditions(entry.attention, whole_strings, hidden_strings)
        for condition, design in found.items():
            if condition not in masks:  # a mask depends only on the shape of the strings
                masks[condition] = design.hide(pools[process.name][: design.strings])
            check_save("readouts", name, condition, settings=settings)

    def already_saved(name: str) -> bool:
        """With --skip-saved, whether every condition of the model is already saved."""
        found = conditions(MODELS[name].attention, whole_strings, hidden_strings)
        if skip_saved and all(saved("readouts", name, c, settings=settings) for c in found):
            print(f"{name}: every condition is saved with these settings; not loaded")
            return True
        return False

    # One model at a time, named on the command line; each is released before the next loads.
    for model in each_model(DEFAULT_MODELS, names, skip=already_saved):
        process = processes[model.name]
        pool = pools[process.name]
        exact = past_only_beliefs if model.attention == "causal" else two_sided_beliefs

        found = conditions(model.attention, whole_strings, hidden_strings)
        for condition, design in found.items():
            if skip_saved and saved("readouts", model.name, condition, settings=settings):
                continue
            check_save("readouts", model.name, condition, settings=settings)
            strings, hidden = pool[: design.strings], masks[condition]

            start = time.perf_counter()
            activations, positions = model.activations(strings, hidden)  # every layer
            try:
                forward = time.perf_counter() - start
                targets = exact(process, strings, hidden, at=positions)
                start = time.perf_counter()
                probe = fit_probe(activations, targets, positions, seed=SPLIT_SEED)
                probes = time.perf_counter() - start
            finally:
                activations.remove()  # activations kept on disk go now, even when a step fails
            del activations  # freed before the next forward pass

            statistics = {"concentration": concentration(probe)}
            if hidden.any():
                runs = run_depths(strings, hidden, positions)  # each position's depth in its run
                # saved one entry per position, so the statistics can be computed from the result
                statistics |= {"depth": runs.depth, "terminal": runs.terminal}
                statistics["by_depth"] = r_squared_by_depth(probe, runs)
                # a slope against depth needs two depths, which one hidden symbol does not give
                if design.pattern == "suffix" and runs.depth.max() >= 2:
                    statistics["contraction"] = contraction_rate(probe, runs, process.start)
            save(
                "readouts",
                model.name,
                condition,
                settings=settings,
                probe=probe,
                process=process.name,
                count=design.count,
                pattern=design.pattern,
                dropped=positions.dropped,
                seconds={"forward": forward, "probes": probes},
                **statistics,
            )

            concentrated = statistics["concentration"]
            by_layer = " ".join(f"{r2:.4f}" for r2 in probe.test_r2_by_layer)
            print(
                f"{model.name:34} {condition:14} layer {probe.layer:10} R² {probe.test_r2:.4f}  "
                f"by layer {by_layer}  "
                f"concentration {concentrated.mean:+.4f} ± {concentrated.standard_error:.4f}  "
                f"({probe.string_counts[2]:,} test strings, {positions.dropped:,} positions "
                f"dropped; forward {forward:.1f} s, probes {probes:.1f} s)"
            )
            if "by_depth" in statistics:
                curve = statistics["by_depth"]
                depths = dict(zip(curve.depths, curve.r2, strict=True))
                shown = ", ".join(f"{d} {depths[d]:.4f}" for d in SHOWN_DEPTHS if d in depths)
                line = f"{'':34} R² at depth {shown}"
                if "contraction" in statistics:
                    rate = statistics["contraction"]
                    line += (
                        f";  slope of the log distance {rate.readout:+.4f} ±"
                        f" {rate.standard_error:.4f},"
                        f" exact {rate.target:+.4f}"
                    )
                print(line)


if __name__ == "__main__":
    run(skip_saved=command_line(description=__doc__).skip_saved)
