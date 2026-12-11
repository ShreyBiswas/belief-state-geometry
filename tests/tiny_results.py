"""Hand-made results for the tests of the figure scripts."""

import struct
from pathlib import Path

import numpy as np

from belief_state_geometry.probing import Probe
from belief_state_geometry.results import save

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def tiny_probe(
    test_targets,
    test_readouts,
    *,
    layers=("layer_0", "final_norm"),
    test_r2_by_layer=None,
    validation_r2=None,
    layer=None,
    kind="affine",
    test_strings=None,
) -> Probe:
    """A hand-made probe whose every row is a test row, to be saved as part of a tiny result.

    test_r2_by_layer defaults to 0.0 at every layer; validation_r2 defaults to test_r2_by_layer;
    layer defaults to the layer with the highest validation R², the earliest on ties; test_r2 is
    test_r2_by_layer at that layer. test_strings defaults to one string per row. The baseline is
    the mean of the targets, the weights are zeros (L, 2, k), or None for the nonlinear kind, and
    row_counts is (0, 0, n).
    """
    targets = np.asarray(test_targets, dtype=np.float64)
    readouts = np.asarray(test_readouts, dtype=np.float64)
    count, columns, depth = len(targets), targets.shape[1], len(layers)
    by_layer = np.zeros(depth) if test_r2_by_layer is None else np.asarray(test_r2_by_layer, float)
    validation = by_layer if validation_r2 is None else np.asarray(validation_r2, float)
    index = int(np.argmax(validation)) if layer is None else layers.index(layer)
    strings = np.arange(count) if test_strings is None else np.asarray(test_strings, np.int64)
    linear = kind != "nonlinear"
    return Probe(
        kind=kind,
        seed=2,
        layers=tuple(layers),
        layer=layers[index],
        layer_index=index,
        test_r2=float(by_layer[index]),
        validation_r2=validation,
        test_r2_by_layer=by_layer,
        weights=np.zeros((depth, 2, columns)) if linear else None,
        intercepts=np.zeros((depth, columns)) if linear else None,
        baseline=targets.mean(axis=0),
        test_rows=np.arange(count),
        test_strings=strings,
        test_symbols=np.zeros(count, dtype=np.int64),
        test_targets=targets,
        test_readouts=readouts,
        row_counts=(0, 0, count),
        string_counts=(0, 0, len(np.unique(strings))),
    )


def png_size(path) -> tuple[int, int]:
    """The width and height in pixels that a PNG file's header states."""
    with open(path, "rb") as file:
        head = file.read(24)
    assert head[:8] == PNG_SIGNATURE, f"{path} is not a PNG file"
    return struct.unpack(">II", head[16:24])


def save_grid(
    root: Path, model: str, counts, shares, *, length: int = 64, skip=()
) -> dict[tuple[int, float], Probe]:
    """Save a hand-made masking grid of the model under root; return {(count, share): probe}.

    Cell number c, counted over counts then shares, has 2 + c % 4 test rows of its own exact
    beliefs (a Dirichlet draw of seed c), and read-outs 0.05 away from them in a direction of
    its own, except the first, which lies outside the triangle. Its probe has two layers and is
    chosen at the second on validation R² (0.1, 0.9); its test R² there is 0.5 + c / 100, below
    the first layer's 0.99, so the chosen layer is not the one with the highest test R².
    Each cell is saved as masking_grid.py saves one, under its condition name, with the probe,
    count and share; the settings hold counts, shares and length. A cell in skip is not saved.
    """
    settings = {"counts": list(counts), "shares": list(shares), "length": length}
    probes = {}
    for c, (count, share) in enumerate((count, share) for count in counts for share in shares):
        rng = np.random.default_rng(c)
        targets = rng.dirichlet(np.ones(3), size=2 + c % 4)
        readouts = targets + 0.05 * (rng.dirichlet(np.ones(3)) - 1 / 3)
        readouts[0] = (1.1, 0.05, -0.15)  # below 0: outside the triangle
        probes[count, share] = tiny_probe(
            targets, readouts, test_r2_by_layer=(0.99, 0.5 + c / 100), validation_r2=(0.1, 0.9)
        )
        if (count, share) not in skip:
            condition = f"hidden_{count}_share_{share}"
            save(
                "masking_grid",
                model,
                condition,
                root=root,
                settings=settings,
                probe=probes[count, share],
                count=count,
                share=share,
            )
    return probes
