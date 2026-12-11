"""How does the read-out change with how many symbols are hidden, and where?

A grid of cells. Each row hides the same number of symbols in every string; each column sets the
share of them placed in the run that ends the string. Share 1.0 hides the last symbols, share 0.0
hides them at random places, so some still fall at the end, and a share between hides one run at
the end and the rest in runs inside the string. The strings are uniform strings of three symbols,
not mess3 strings, and the targets are the exact mess3 beliefs given their visible symbols. The
cells of a row hide symbols of the same strings.

Each cell is read at its hidden symbols, against the exact belief given every visible symbol on
both sides. A linear read-out is fitted at every layer on training strings, the layer is chosen
on validation strings, and the read-out is scored on test strings. Besides its test R², a cell
saves:
    shuffled      a control: the test R² of read-outs refitted at the chosen layer to targets
                  permuted between strings, DRAWS times, which a read-out of the belief beats
                  by far;
    attenuation   how far the read-out moves from the start distribution for each step the exact
                  belief moves, over the test rows: 1 when the read-out keeps the belief's scale;
    off_simplex   the share of test rows whose read-out has a coordinate below 0.
After the cells, the summary of each model's grid, read from its saved cells, so a run that skips
every cell as saved prints it too: the number of cells, the range of their test R², the largest
test R² of a shuffled refit, and the gap between validation and test R² at the chosen layer. Then
the single-layer cost: the validation R² that the worst cell loses when every cell is read at one
layer, the layer for which that loss is smallest.

The grid takes a bidirectional model trained on mess3 or on no process: among the pretrained
models, LLaDA, base or fine-tuned on mess3, under either token assignment.

    python experiments/masking_grid.py [--skip-saved] [model ...]
"""

import operator
import time
from collections.abc import Mapping, Sequence

from belief_state_geometry.beliefs import two_sided_beliefs
from belief_state_geometry.masking import hide_terminal_share
from belief_state_geometry.models import MODELS, command_line, each_model, model_names
from belief_state_geometry.probing import fit_probe, shuffled_control
from belief_state_geometry.processes import mess3, uniform_strings
from belief_state_geometry.results import check_save, load, save, saved
from belief_state_geometry.statistics import attenuation, grid_summary, off_simplex

DEFAULT_MODELS = ["small-masked"]
# the strings of each hidden count: at least about 35,000 read positions per cell
STRINGS = {1: 35_000, 2: 17_100, 4: 8_600, 8: 4_300, 16: 2_200, 32: 1_100, 58: 800}
COUNTS = (1, 2, 4, 8, 16, 32, 58)  # hidden symbols per string: the rows
# the share of the hidden symbols placed in the run that ends the string: the columns
SHARES = (1.0, 0.875, 0.625, 0.375, 0.0)
LENGTH = 64
STRING_SEED = 0
HIDDEN_SEED = 1  # a cell's mask seed is (HIDDEN_SEED, count, column)
SPLIT_SEED = 2
SHUFFLE_SEED = 3
DRAWS = 5


def run(
    models: Sequence[str] | None = None,
    strings: Mapping[int, int] = STRINGS,
    counts: Sequence[int] = COUNTS,
    shares: Sequence[float] = SHARES,
    skip_saved: bool = False,
) -> None:
    """Run the grid; strings gives each count's strings, counts the rows, shares the columns."""
    strings = {operator.index(count): operator.index(n) for count, n in strings.items()}
    counts = [operator.index(count) for count in counts]
    shares = [float(share) for share in shares]
    # An empty grid, or a size below 1, leaves nothing to read: it stops the run here.
    if not counts:
        raise ValueError("counts must hold at least one count of hidden symbols")
    if not shares:
        raise ValueError("shares must hold at least one share")
    for count, n in strings.items():
        if count < 1:
            raise ValueError(f"a count must be at least 1, not {count}")
        if n < 1:
            raise ValueError(f"the count {count}'s number of strings must be at least 1, not {n}")
    # Saved with every cell; a result saved with other sizes or seeds is never replaced.
    settings = {
        "strings": {str(count): n for count, n in strings.items()},
        "counts": counts,
        "shares": shares,
        "length": LENGTH,
        "string_seed": STRING_SEED,
        "hidden_seed": HIDDEN_SEED,
        "split_seed": SPLIT_SEED,
        "shuffle_seed": SHUFFLE_SEED,
        "draws": DRAWS,
    }
    process = mess3()
    pool = uniform_strings(max(strings.values()), LENGTH, process.symbols, seed=STRING_SEED)
    # Every cell's strings and mask, before any model is loaded: a count with no number of
    # strings, or a count and share that no mask can take, stops the run here.
    cells = {}
    for count in counts:
        if count not in strings:
            raise ValueError(f"strings gives no number of strings for the count {count}")
        inputs = pool[: strings[count]]  # the cells of a row hide symbols of the same strings
        for column, share in enumerate(shares):
            hidden = hide_terminal_share(inputs, count, share, seed=(HIDDEN_SEED, count, column))
            cells[f"hidden_{count}_share_{share}"] = (count, share, inputs, hidden)

    # Before any model is loaded: a model the grid cannot take, or a result saved here with
    # other sizes or seeds, stops the run.
    names = model_names(DEFAULT_MODELS, models)
    for name in names:
        entry = MODELS[name]
        if entry.attention != "bidirectional":
            raise SystemExit(
                f"{name} is causal: a causal model is read before one hidden symbol per string"
                " only, and the grid hides several"
            )
        if entry.process is not None and entry.process().name != process.name:
            raise SystemExit(
                f"{name} was trained on {entry.process().name}, but the grid reads"
                f" {process.name} beliefs"
            )
        for cell in cells:
            check_save("masking_grid", name, cell, settings=settings)

    def already_saved(name: str) -> bool:
        """With --skip-saved, whether every cell of the model is already saved."""
        if skip_saved and all(saved("masking_grid", name, c, settings=settings) for c in cells):
            print(f"{name}: every cell is saved with these settings; not loaded")
            return True
        return False

    # One model at a time, named on the command line; each is released before the next loads.
    for model in each_model(DEFAULT_MODELS, names, skip=already_saved):
        for cell, (count, share, inputs, hidden) in cells.items():
            if skip_saved and saved("masking_grid", model.name, cell, settings=settings):
                continue
            check_save("masking_grid", model.name, cell, settings=settings)

            start = time.perf_counter()
            activations, positions = model.activations(inputs, hidden)  # every layer
            try:
                forward = time.perf_counter() - start
                targets = two_sided_beliefs(process, inputs, hidden, at=positions)
                start = time.perf_counter()
                probe = fit_probe(activations, targets, positions, seed=SPLIT_SEED)
                shuffled = shuffled_control(
                    probe, activations, targets, positions, seed=SHUFFLE_SEED, draws=DRAWS
                )
                probes = time.perf_counter() - start
            finally:
                activations.remove()  # activations kept on disk go now, even when a step fails
            del activations  # freed before the next forward pass

            shrink = attenuation(probe, process.start)
            negative = off_simplex(probe)
            save(
                "masking_grid",
                model.name,
                cell,
                settings=settings,
                probe=probe,
                shuffled=shuffled,
                attenuation=shrink,
                off_simplex=negative,
                count=count,
                share=share,
                dropped=positions.dropped,
                seconds={"forward": forward, "probes": probes},
            )
            print(
                f"{model.name:22} hidden {count:2}  share {share:5.3f}  "
                f"{len(inputs):6,} strings {len(positions):6,} rows  layer {probe.layer:10} "
                f"R² {probe.test_r2:.4f}  shuffled at most {shuffled.max():+.4f}  "
                f"attenuation {shrink:.4f}  off the simplex {negative:.4f}  "
                f"(forward {forward:.1f} s, probes {probes:.1f} s)"
            )

    # The summary of each model's grid, from its saved cells; then every cell read at one layer:
    # the cost against each cell's own choice, on validation R².
    for name in names:
        saved_cells = [load("masking_grid", name, cell) for cell in cells]
        summary = grid_summary(
            [cell["probe"] for cell in saved_cells],
            [cell["shuffled"] for cell in saved_cells],
            process.start,
        )
        print(
            f"{name:22} {summary.cells} cells: test R² {summary.r2_low:.4f} to "
            f"{summary.r2_high:.4f}, shuffled at most {summary.shuffled_high:+.4f}, gap between "
            f"validation and test R² at the chosen layer: median {summary.gap_median:.4f}, "
            f"largest {summary.gap_high:.4f}"
        )
        cost = summary.layer_cost
        print(
            f"{name:22} one layer for every cell: {cost.layer}, which costs at most "
            f"{cost.largest:.4f} and on average {cost.mean:.4f} of a cell's validation R²"
        )


if __name__ == "__main__":
    run(skip_saved=command_line(description=__doc__).skip_saved)
