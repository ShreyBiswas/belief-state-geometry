"""How far each kind of read-out of base LLaDA falls in the last layers, on each source of strings,
and how much of the affine read-out's fall the other two kinds recover.

It reads the results of experiments/layer_fade.py. A read-out is quoted at the layer it chose on
validation strings and at the model's last layer, and its fall is its test R² at the first less
its test R² at the second. The share of the affine fall recovered is 1 less the other read-out's
fall over the affine one's, each fall from the read-out's own chosen layer. It is a ratio to the
affine fall, so it is unstable when that fall is small. It is left empty for the affine read-out
itself, and on a source where the affine read-out does not fall.

    python figures/fade_table.py [--results FOLDER] [--out FOLDER]
"""

from pathlib import Path

from belief_state_geometry.statistics import fade, recovered_share
from style import command_line, load_results, number, write_table

MODEL = "llada-base"
SOURCES = ("uniform_strings", "process_strings")  # the conditions of experiments/layer_fade.py
KINDS = ("affine", "log_coordinate", "nonlinear")  # the keys its read-outs are saved under
HEADER = (
    "strings",
    "read-out",
    "layer",
    "R² at the layer",
    "R² at the last layer",
    "share of the affine fall recovered",
)


def rows(root: Path | None = None) -> list[tuple[str, ...]]:
    """One row per source and, within it, per kind of read-out."""
    wanted = [("layer_fade", MODEL, source) for source in SOURCES]
    table = []
    for source, result in zip(SOURCES, load_results(wanted, root), strict=True):
        affine = result["affine"]
        # with no affine fall there is no share of it to recover
        falls = fade(affine).fall > 0
        for key in KINDS:
            probe = result[key]
            fallen = fade(probe)
            recovered = (
                number(recovered_share(affine, probe), 3) if key != "affine" and falls else ""
            )
            table.append(
                (
                    source.replace("_", " "),
                    probe.kind,
                    fallen.layer,
                    number(fallen.at_layer, 4),
                    number(fallen.at_last, 4),
                    recovered,
                )
            )
    return table


def main(arguments=None) -> list[Path]:
    given = command_line(__doc__, arguments)
    return list(write_table(HEADER, rows(given.results), given.out, "fade_table"))


if __name__ == "__main__":
    main()
