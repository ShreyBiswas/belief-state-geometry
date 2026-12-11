"""Test R² at every layer of the four trained small mess3 transformers, from the embedding to the
final norm: the next-token models read with nothing hidden, and the masked models at the hidden
symbols of scattered_32, which hides 32 symbols of each string at random places.

It reads the results of experiments/readouts.py. Each curve is the test R² of the affine read-out
fitted at each layer, for one model; the model of the second training seed of each objective is
drawn fainter.

    python figures/small_layer_curves.py [--results FOLDER] [--out FOLDER]
"""

from pathlib import Path

import numpy as np

from style import (
    ACCENT,
    FAINT,
    GREEN,
    Figure,
    command_line,
    figure,
    layer_axis,
    line_axes,
    load_results,
    shared_layers,
    write_figure,
)

HEIGHT = 2.8  # inches
NEXT_TOKEN = ("small-next-token", "small-next-token-seed-1")
NEXT_TOKEN_CONDITION = "nothing_hidden"
MASKED = ("small-masked", "small-masked-seed-1")
MASKED_CONDITION = "scattered_32"
MARGINS = (0.09, 0.15, 0.89, 0.82)  # the axes: left, bottom, width, height, in figure fractions
Y_RANGE = (-0.05, 1.05)


def draw(root: Path | None = None) -> Figure:
    """The figure, built from the results saved under root."""
    wanted = [("readouts", model, NEXT_TOKEN_CONDITION) for model in NEXT_TOKEN]
    wanted += [("readouts", model, MASKED_CONDITION) for model in MASKED]
    found = load_results(wanted, root)
    probes = {model: result["probe"] for (_, model, _), result in zip(wanted, found, strict=True)}
    layers = shared_layers(probes)

    fig = figure(HEIGHT)
    axes = fig.add_axes(MARGINS)
    line_axes(axes)
    for models, colour, dashes in ((NEXT_TOKEN, GREEN, "--"), (MASKED, ACCENT, "-")):
        for model, alpha in zip(models, (1.0, FAINT), strict=True):
            axes.plot(
                np.arange(len(layers)),
                probes[model].test_r2_by_layer,
                color=colour,
                linestyle=dashes,
                alpha=alpha,
                label=model,
            )
    layer_axis(axes, layers)
    axes.set_ylim(*Y_RANGE)
    axes.set_ylabel("test R²")
    axes.legend(loc="lower right")
    return fig


def main(arguments=None) -> Path:
    given = command_line(__doc__, arguments)
    return write_figure(draw(given.results), given.out, "small_layer_curves")


if __name__ == "__main__":
    main()
