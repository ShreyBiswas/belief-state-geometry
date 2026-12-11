"""The read-outs of base LLaDA, in every cell of the masking grid.

Drawn as small_model_grid.py draws those of the small masked transformer. Each point is the
read-out of one hidden symbol of a test string, at the layer chosen on validation strings, never
clipped, and coloured by the exact belief of its own row; a read-out beyond the panel's fixed
limits is not drawn. Under each panel is the cell's test R². The strings, hidden symbols and test
rows are those of the small model's grid. The results come from a run on a GPU:
python experiments/masking_grid.py llada-base, a line of run_8b.sh.

    python figures/llada_grid.py [--results FOLDER] [--out FOLDER]
"""

from pathlib import Path

from style import Figure, command_line, readout_grid, write_figure

MODEL = "llada-base"


def draw(root: Path | None = None) -> Figure:
    """The figure, built from the results saved under root."""
    return readout_grid(MODEL, root)


def main(arguments=None) -> Path:
    given = command_line(__doc__, arguments)
    return write_figure(draw(given.results), given.out, "llada_grid")


if __name__ == "__main__":
    main()
