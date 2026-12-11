"""Test R² at every layer of two 8B models. (a) The affine read-out of base LLaDA, a masked model,
at the symbols hidden at random places in uniform strings, beside that of base Llama, a next-token
model, on mess3 strings with nothing hidden. (b) Three kinds of read-out of base LLaDA on the same
rows: affine; affine in the log coordinates of the belief, read back through a softmax; nonlinear.

It reads the results of experiments/layer_fade.py for LLaDA and of experiments/readouts.py for
Llama. Every layer is drawn, and a dot marks the layer each read-out chose on validation strings.
The frame is Y_RANGE; a layer whose test R² lies below it is drawn off the frame.

    python figures/fade_curves.py [--results FOLDER] [--out FOLDER]
"""

from pathlib import Path

import numpy as np

from style import (
    FAINT,
    GREEN,
    INK,
    MARKER_SIZE,
    RUST,
    Figure,
    command_line,
    figure,
    layer_axis,
    line_axes,
    load_results,
    shared_layers,
    write_figure,
)

HEIGHT = 2.6  # inches
MASKED = "llada-base"
MASKED_CONDITION = "uniform_strings"  # of experiments/layer_fade.py
NEXT_TOKEN = "llama-base"
NEXT_TOKEN_CONDITION = "nothing_hidden"  # of experiments/readouts.py
PANELS = ((0.10, 0.17, 0.40, 0.73), (0.545, 0.17, 0.40, 0.73))  # (a) and (b), in figure fractions
Y_RANGE = (0.7, 1.01)
EVERY = 5  # a tick at every fifth layer


def draw(root: Path | None = None) -> Figure:
    """The figure, built from the results saved under root."""
    masked, next_token = load_results(
        [
            ("layer_fade", MASKED, MASKED_CONDITION),
            ("readouts", NEXT_TOKEN, NEXT_TOKEN_CONDITION),
        ],
        root,
    )
    strings = MASKED_CONDITION.replace("_", " ")
    panel_a = {
        f"{MASKED}, {strings}": (masked["affine"], RUST, "-", 1.0),
        f"{NEXT_TOKEN}, {next_token['process']} strings": (next_token["probe"], GREEN, "--", 1.0),
    }
    panel_b = {
        "affine": (masked["affine"], RUST, "-", 1.0),
        "log-coordinate": (masked["log_coordinate"], RUST, "-", FAINT),
        "nonlinear": (masked["nonlinear"], INK, "-", 1.0),
    }
    # the probes of one axes must share their layers; the names say whose they are
    layers = shared_layers({MASKED: masked["affine"], NEXT_TOKEN: next_token["probe"]})
    shared_layers({f"{MASKED} {kind}": probe for kind, (probe, *_) in panel_b.items()})

    fig = figure(HEIGHT)
    left = fig.add_axes(PANELS[0])
    right = fig.add_axes(PANELS[1], sharey=left)
    for axes, title, curves in (
        (left, "(a) affine read-out", panel_a),
        (right, f"(b) {MASKED}, {strings}", panel_b),
    ):
        line_axes(axes)
        for label, (probe, colour, dashes, alpha) in curves.items():
            axes.plot(
                np.arange(len(layers)),
                probe.test_r2_by_layer,
                color=colour,
                linestyle=dashes,
                alpha=alpha,
                marker="o",
                markersize=MARKER_SIZE,
                markevery=[probe.layer_index],  # the dot: the layer chosen on validation strings
                label=label,
            )
        layer_axis(axes, layers, every=EVERY)
        axes.set_title(title)
        axes.legend(loc="lower right")
    left.set_ylim(*Y_RANGE)
    left.set_ylabel("test R²")
    right.tick_params(labelleft=False)
    return fig


def main(arguments=None) -> Path:
    given = command_line(__doc__, arguments)
    return write_figure(draw(given.results), given.out, "fade_curves")


if __name__ == "__main__":
    main()
