"""The exact beliefs at the hidden symbols, in every cell of the masking grid.

One panel per cell: the number of symbols hidden in each string runs across, and the share of
them placed in the run that ends the string runs down; the rest lie elsewhere. At share 0 none is
placed there: every hidden symbol is scattered over the whole string, so some still fall at its
end. Each point is the exact belief at one hidden symbol of a test string, given every visible
symbol on both sides. It is placed in the triangle of beliefs over the three states and coloured
by its own coordinates as red, green and blue. The beliefs are the targets that
experiments/masking_grid.py saved with its read-outs of small-masked, so the figure shows the
strings, hidden symbols and test rows that the grids of read-outs show.

    python figures/theory_grid.py [--results FOLDER] [--out FOLDER]
"""

from pathlib import Path

from style import (
    Figure,
    belief_colours,
    command_line,
    grid_figure,
    load_grid,
    simplex_panel,
    write_figure,
)

MODEL = "small-masked"  # the exact targets are the same for every model read on these cells
# The two cells whose beliefs have a name of their own, each written under its panel: one hidden
# symbol at the end of the string, and one hidden symbol with every other symbol visible.
NOTES = {(1, 1.0): "= next-token prediction", (1, 0.0): "≈ fully two-sided"}


def draw(root: Path | None = None) -> Figure:
    """The figure, built from the results saved under root."""
    grid = load_grid(MODEL, root)
    heading = f"exact beliefs — symbols hidden (of {grid.length}) →"
    fig, panels = grid_figure(heading, grid.counts, grid.shares)
    for cell, axes in panels.items():
        targets = grid.cells[cell]["probe"].test_targets
        simplex_panel(axes, targets, belief_colours(targets), NOTES.get(cell))
    return fig


def main(arguments=None) -> Path:
    given = command_line(__doc__, arguments)
    return write_figure(draw(given.results), given.out, "theory_grid")


if __name__ == "__main__":
    main()
