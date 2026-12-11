"""The past-only ceiling test, as two tables of one set of rows: for each target and model, the
layer the read-out chose on validation strings, its test R² there, the ceiling's R² on the same
test rows, and the excess of the read-out's squared error over the ceiling's.

It reads the results of experiments/past_only_ceiling.py. The ceiling is the exact past-only
belief, the best any reader of the symbols up to a position can do. Given the whole string, the
next-token models are read at 64 positions per string and the masked ones at 65, so the ceiling
there differs between the two kinds of model. The excess is the mean over test strings of each
string's mean paired difference in squared error, read-out minus ceiling, with its standard error
across test strings; it is not the difference of the two R² columns. A read-out beats the ceiling
when its excess is below zero by clearly more than that standard error. ceiling_table holds the
rows of SHORT_TABLE and ceiling_table_full those of FULL_TABLE, whose two untrained models are the
masked transformer before its first training step, at each seed.

    python figures/ceiling_tables.py [--results FOLDER] [--out FOLDER]
"""

from pathlib import Path

from style import command_line, load_results, number, write_table

SCRIPT = "past_only_ceiling"
SHORT_TABLE = ("small-next-token", "small-masked")
FULL_TABLE = (
    "small-next-token",
    "small-next-token-seed-1",
    "small-masked",
    "small-masked-seed-1",
    "small-masked-untrained",
    "small-masked-untrained-seed-1",
)
TARGETS = {
    "nothing_hidden": "the belief given the whole string",
    "one_hidden": "the belief at one hidden symbol",
}
HEADER = ("target", "model", "layer", "read-out R²", "ceiling R²", "excess ± standard error")


def rows(root: Path | None = None, models=FULL_TABLE) -> list[tuple[str, ...]]:
    """One row per target and model: the targets in the order of TARGETS, then the models."""
    wanted = [(SCRIPT, model, condition) for condition in TARGETS for model in models]
    table = []
    for (_, model, condition), result in zip(wanted, load_results(wanted, root), strict=True):
        probe, excess = result["probe"], result["excess"]
        excess_cell = f"{number(excess.mean, 4, signed=True)} ± {number(excess.standard_error, 4)}"
        table.append(
            (
                TARGETS[condition],
                model,
                probe.layer,
                number(probe.test_r2, 4),
                number(excess.ceiling_r2, 4),
                excess_cell,
            )
        )
    return table


def main(arguments=None) -> list[Path]:
    given = command_line(__doc__, arguments)
    full = rows(given.results)  # every model at once, so the two tables share one set of results
    short = [row for row in full if row[1] in SHORT_TABLE]
    return [
        *write_table(HEADER, short, given.out, "ceiling_table"),
        *write_table(HEADER, full, given.out, "ceiling_table_full"),
    ]


if __name__ == "__main__":
    main()
