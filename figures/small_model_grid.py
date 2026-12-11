"""The read-outs of the small masked transformer, in every cell of the masking grid.

The panels are those of theory_grid.py. Each point is the read-out of one hidden symbol of a test
string at the layer chosen on validation strings. It is placed in the triangle of beliefs and
never clipped, so a read-out with a coordinate below 0 lies outside the triangle, though one beyond
the panel's fixed limits is not drawn. Each point is coloured by the exact belief of its own row:
a read-out that lands where its belief lies has the colour theory_grid.py gives that place. Under
each panel is the cell's test R². Read from the results of experiments/masking_grid.py.

    python figures/small_model_grid.py [--results FOLDER] [--out FOLDER]
"""

from pathlib import Path

from style import Figure, command_line, readout_grid, write_figure

MODEL = "small-masked"


def draw(root: Path | None = None) -> Figure:
    """The figure, built from the results saved under root."""
    return readout_grid(MODEL, root)


def main(arguments=None) -> Path:
    given = command_line(__doc__, arguments)
    return write_figure(draw(given.results), given.out, "small_model_grid")


if __name__ == "__main__":
    main()
