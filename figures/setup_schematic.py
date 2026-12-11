"""The setup: a string with hidden symbols, a model with one layer read by a probe, and the
triangle of beliefs over the three hidden states, holding the exact belief at each hidden symbol.

It reads the worked example that experiments/law_checks.py saves: one mess3 string, the symbols
it hides, and the exact two-sided belief at each of them. A hidden symbol is drawn dark, holding
"?", with its position in the string under it, counted from 1. Its belief is the point in the
triangle labelled with that position, coloured by the belief itself as red, green and blue.

    python figures/setup_schematic.py [--results FOLDER] [--out FOLDER]
"""

from pathlib import Path

import numpy as np

from belief_state_geometry.results import EXACT
from style import (
    BAND,
    INK,
    LINE_WIDTH,
    MASK,
    MUTED,
    SIMPLEX,
    SMALL_SIZE,
    TAP,
    THIN_WIDTH,
    TINY_SIZE,
    WHITE,
    WIDTH,
    Figure,
    belief_colours,
    command_line,
    figure,
    load_results,
    simplex_panel,
    simplex_xy,
    write_figure,
)

HEIGHT = 2.0  # inches
LETTERS = "ABC"  # the letter drawn for each symbol
DIAGRAM = 0.74  # the share of the width that holds the string and the model
# The string and the model are drawn in inches, from the lower left corner of the figure.
SIDE, PITCH, FIRST = 0.26, 0.30, 0.12  # a symbol's box, the step to the next, the first's left
MIDDLE = 1.05  # the height of the row of symbols, of the layer read and of the probe's arrow
LAYERS, READ = 5, 2  # the boxes drawn for the layers, and the one read, counted from 0 below
STACK_X, STACK_WIDTH, LAYER_HEIGHT, LAYER_GAP = 2.80, 0.62, 0.24, 0.06
POINT = 18.0  # points squared: one belief in the triangle
LABEL_OFFSET = 4.0  # points from a belief to its label, towards the triangle's centre
LABELS_Y = 0.07  # the height of the three labels under the parts, as a share of the figure's


def draw(root: Path | None = None) -> Figure:
    """The figure, built from the results saved under root."""
    (example,) = load_results([("law_checks", EXACT, "worked_example")], root)
    string, hidden = example["strings"][0], example["hidden"][0]
    # the position of each hidden symbol in the string, counted from 0, and the belief there
    positions, beliefs = example["symbols"], example["two_sided"]

    fig = figure(HEIGHT)
    diagram = fig.add_axes((0.0, 0.0, DIAGRAM, 1.0))
    diagram.set_xlim(0.0, DIAGRAM * WIDTH)
    diagram.set_ylim(0.0, HEIGHT)
    diagram.set_axis_off()

    # the string: one box per symbol, a hidden one dark and holding "?"
    for position, (symbol, is_hidden) in enumerate(zip(string, hidden, strict=True)):
        x = FIRST + position * PITCH
        box(diagram, x, MIDDLE - SIDE / 2, SIDE, SIDE, MASK if is_hidden else WHITE)
        diagram.text(
            x + SIDE / 2,
            MIDDLE,
            "?" if is_hidden else LETTERS[symbol],
            ha="center",
            va="center",
            fontsize=SMALL_SIZE,
            color=WHITE if is_hidden else INK,
        )
    for position in positions:
        diagram.text(
            FIRST + position * PITCH + SIDE / 2,
            MIDDLE - SIDE / 2 - 0.04,
            str(position + 1),
            ha="center",
            va="top",
            fontsize=TINY_SIZE,
            color=MUTED,
        )
    end = FIRST + (len(string) - 1) * PITCH + SIDE
    arrow(diagram, end + 0.06, STACK_X - 0.06)

    # the model: a stack of layers, one of them read by the probe
    for layer in range(LAYERS):
        y = MIDDLE - LAYER_HEIGHT / 2 + (layer - READ) * (LAYER_HEIGHT + LAYER_GAP)
        box(diagram, STACK_X, y, STACK_WIDTH, LAYER_HEIGHT, TAP if layer == READ else WHITE)
    diagram.text(
        STACK_X + STACK_WIDTH / 2, MIDDLE, "layer ℓ", ha="center", va="center", fontsize=SMALL_SIZE
    )
    start = STACK_X + STACK_WIDTH + 0.06
    arrow(diagram, start, DIAGRAM * WIDTH)
    centre = (start + DIAGRAM * WIDTH) / 2
    diagram.text(centre, MIDDLE + 0.07, "probe", ha="center", va="bottom", fontsize=SMALL_SIZE)
    diagram.text(
        centre, MIDDLE - 0.07, r"$b \approx Wa + c$", ha="center", va="top", fontsize=SMALL_SIZE
    )

    # the triangle: the exact belief at each hidden symbol, labelled with its position
    triangle = fig.add_axes((DIAGRAM + 0.01, 0.12, 0.98 - DIAGRAM, 0.84))
    simplex_panel(triangle, beliefs, belief_colours(beliefs), size=POINT, alpha=1.0)
    for position, point in zip(positions, simplex_xy(beliefs), strict=True):
        triangle.annotate(
            str(position + 1), xy=point, fontsize=SMALL_SIZE, color=INK, **towards_the_centre(point)
        )

    # a label under each part, in figure fractions
    string_centre = (FIRST + end) / 2 / WIDTH
    stack_centre = (STACK_X + STACK_WIDTH / 2) / WIDTH
    placed = triangle.get_position()
    for x, label in (
        (string_centre, "string with hidden symbols"),
        (stack_centre, "model"),
        ((placed.x0 + placed.x1) / 2, "belief triangle"),
    ):
        fig.text(x, LABELS_Y, label, ha="center", va="center", fontsize=SMALL_SIZE, color=MUTED)
    return fig


def towards_the_centre(point) -> dict:
    """Where the label of a point in the triangle goes: LABEL_OFFSET points from the point towards
    the triangle's centre, so away from the nearest edge, with the label's box on that side.

    A point at the centre has its label above it.
    """
    way = SIMPLEX.mean(axis=0) - point
    length = np.hypot(*way)
    dx, dy = way / length if length > 0 else (0.0, 1.0)
    return {
        "xytext": (LABEL_OFFSET * dx, LABEL_OFFSET * dy),
        "textcoords": "offset points",
        "ha": "center" if abs(dx) < 0.5 else ("left" if dx > 0 else "right"),
        "va": "center" if abs(dy) < 0.5 else ("bottom" if dy > 0 else "top"),
    }


def box(axes, x: float, y: float, width: float, height: float, face: str) -> None:
    """A box with its lower left corner at (x, y)."""
    axes.fill(
        [x, x + width, x + width, x],
        [y, y, y + height, y + height],
        facecolor=face,
        edgecolor=BAND,
        linewidth=THIN_WIDTH,
    )


def arrow(axes, start: float, end: float) -> None:
    """An arrow from start to end at the height MIDDLE."""
    axes.annotate(
        "",
        xy=(end, MIDDLE),
        xytext=(start, MIDDLE),
        arrowprops={
            "arrowstyle": "->",
            "color": MUTED,
            "linewidth": LINE_WIDTH,
            "shrinkA": 0,
            "shrinkB": 0,
        },
    )


def main(arguments=None) -> Path:
    given = command_line(__doc__, arguments)
    return write_figure(draw(given.results), given.out, "setup_schematic")


if __name__ == "__main__":
    main()
