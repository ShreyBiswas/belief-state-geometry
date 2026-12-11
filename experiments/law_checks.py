"""Do the closed-form laws agree with exact inference?

Inside a run of hidden symbols the two-sided belief depends on the visible symbols only through
the two ends of the run. Two laws in theory.py say how. The run law holds for any process. The
two-anchor law holds for a process whose hidden step pulls every belief toward its start at one
rate, as mess3's does, and writes the belief as a product of two offsets from the start.

Each law is compared with exact inference at every belief row of every string, on a grid of
masks: each count of hidden symbols in COUNTS, with each share in SHARES of them placed in the run
that ends the string. Share 1.0 hides a suffix and share 0.0 scatters the hidden symbols. The run
law is checked on strings of each of the three processes, and on uniform strings read as mess3
strings; the two-anchor law on mess3 strings and on uniform strings. A law agrees when its
largest difference from exact inference is at most TOLERANCE.

Also saved: the spectrum of each process's hidden step, the contraction factor of mess3 (the
number each hidden step multiplies a belief's offset from the start by), and a worked example, one
short mess3 string with three hidden symbols and the exact beliefs at them.

No model is involved, so the results are saved under the model name "exact". Every line is
printed and every result saved first; then the script exits with status 1 if a law disagrees.

    python experiments/law_checks.py
"""

import numpy as np

from belief_state_geometry.beliefs import (
    hidden_positions,
    next_symbol_probabilities,
    past_only_beliefs,
    symbol_posteriors,
    two_sided_beliefs,
)
from belief_state_geometry.masking import hide_terminal_share
from belief_state_geometry.models import command_line
from belief_state_geometry.processes import (
    mess3,
    random_random_xor,
    uniform_strings,
    zero_one_random,
)
from belief_state_geometry.results import EXACT, check_save, save
from belief_state_geometry.theory import (
    belief_update_spectrum,
    contraction,
    run_law_beliefs,
    two_anchor_beliefs,
)

STRINGS = 400  # per process and string source; every belief row of every string is compared
LENGTH = 64
COUNTS = (1, 2, 4, 8, 16, 32, 58)  # hidden symbols per string: the rows of the grid
SHARES = (1.0, 0.875, 0.625, 0.375, 0.0)  # the share of them placed in the last run: the columns
STRING_SEED = 0
HIDDEN_SEED = 1  # a cell's mask seed is (HIDDEN_SEED, count, column)
TOLERANCE = 1e-12
EXAMPLE = (0, 0, 0, 1, 1, 1, 2, 2)  # the worked example: one string of mess3 symbols
EXAMPLE_HIDDEN = (2, 4, 6)  # its hidden symbols


def run(strings_per_cell: int = STRINGS) -> None:
    """Compare each law with exact inference in every cell, save it all, exit 1 if one differs."""
    # Saved with every result. A result already saved with other settings stops the run here,
    # before anything is computed.
    settings = {
        "strings": strings_per_cell,
        "length": LENGTH,
        "counts": list(COUNTS),
        "shares": list(SHARES),
        "string_seed": STRING_SEED,
        "hidden_seed": HIDDEN_SEED,
        "tolerance": TOLERANCE,
    }
    for condition in ("run_law", "run_law_uniform", "two_anchor_law", "spectrum", "worked_example"):
        check_save("law_checks", EXACT, condition, settings=settings)

    process = mess3()  # the uniform strings, the two-anchor law and the worked example use mess3
    processes = [process, zero_one_random(), random_random_xor()]
    process_strings = [
        each.sample(strings_per_cell, LENGTH, seed=STRING_SEED) for each in processes
    ]
    # every symbol independent and equally likely, read as mess3 strings
    uniform = uniform_strings(strings_per_cell, LENGTH, process.symbols, seed=STRING_SEED)

    # The largest difference from exact inference in each cell: counts by shares.
    run_law = np.stack(
        [
            largest_differences(run_law_beliefs, each, strings)
            for each, strings in zip(processes, process_strings, strict=True)
        ]
    )
    run_law_uniform = largest_differences(run_law_beliefs, process, uniform)
    two_anchor = np.stack(
        [
            largest_differences(two_anchor_beliefs, process, strings)
            for strings in (process_strings[0], uniform)
        ]
    )

    rows = len(COUNTS) * len(SHARES) * strings_per_cell * (LENGTH + 1)  # belief rows compared
    checks = [
        ("run law", each.name, "process strings", differences)
        for each, differences in zip(processes, run_law, strict=True)
    ]
    checks += [
        ("run law", process.name, "uniform strings", run_law_uniform),
        ("two-anchor law", process.name, "process strings", two_anchor[0]),
        ("two-anchor law", process.name, "uniform strings", two_anchor[1]),
    ]
    all_agree = True
    for law, name, source, differences in checks:
        largest = float(differences.max())
        agrees = largest <= TOLERANCE  # False for NaN too
        all_agree = all_agree and agrees
        print(
            f"{law:14} {name:17} {source:15} {differences.size} cells, {rows:,} belief rows:"
            f" largest difference {largest:.1e} (tolerance {TOLERANCE:.0e}) "
            + ("agree" if agrees else "DISAGREE")
        )

    # The eigenvalues of the hidden step on offsets between beliefs. For mess3 every one of them
    # is the contraction factor: a hidden step pulls every belief toward the start by that factor.
    spectra = {each.name: belief_update_spectrum(each) for each in processes}
    rate = contraction(process)
    for name, spectrum in spectra.items():
        print(f"spectrum of the hidden step, {name}: " + ", ".join(f"{z:.4f}" for z in spectrum))
    print(f"contraction factor of mess3: {rate}")

    # The worked example: the exact beliefs at its three hidden symbols.
    strings = np.array([EXAMPLE], dtype=np.int8)
    hidden = np.isin(np.arange(len(EXAMPLE)), EXAMPLE_HIDDEN)[None, :]
    at = hidden_positions(hidden)
    example = {
        "two_sided": two_sided_beliefs(process, strings, hidden, at=at),
        "past_only": past_only_beliefs(process, strings, hidden, at=at),
        "run_law": run_law_beliefs(process, strings, hidden, at=at),
        "two_anchor": two_anchor_beliefs(process, strings, hidden, at=at),
        "next_symbol": next_symbol_probabilities(process, strings, hidden, at=at),
        "symbol_posteriors": symbol_posteriors(process, strings, hidden, at=at),
    }
    shown = " ".join(
        "?" if is_hidden else str(symbol)
        for symbol, is_hidden in zip(strings[0], hidden[0], strict=True)
    )
    print(f"worked example, mess3: {shown}")
    for k, symbol in enumerate(at.symbol):
        print(
            f"  symbol {symbol}: two-sided {four_decimals(example['two_sided'][k])},"
            f" past-only {four_decimals(example['past_only'][k])}"
        )

    save(
        "law_checks",
        EXACT,
        "run_law",
        settings=settings,
        largest_difference=run_law,
        processes=[each.name for each in processes],
        counts=list(COUNTS),
        shares=list(SHARES),
    )
    save(
        "law_checks",
        EXACT,
        "run_law_uniform",
        settings=settings,
        largest_difference=run_law_uniform,
        counts=list(COUNTS),
        shares=list(SHARES),
    )
    save(
        "law_checks",
        EXACT,
        "two_anchor_law",
        settings=settings,
        largest_difference=two_anchor,
        sources=["process_strings", "uniform_strings"],
        counts=list(COUNTS),
        shares=list(SHARES),
    )
    save("law_checks", EXACT, "spectrum", settings=settings, contraction=rate, **spectra)
    save(
        "law_checks",
        EXACT,
        "worked_example",
        settings=settings,
        strings=strings,
        hidden=hidden,
        symbols=at.symbol,
        **example,
    )
    if not all_agree:
        raise SystemExit(1)


def largest_differences(law, process, strings) -> np.ndarray:
    """The largest difference between a law and exact inference in each cell, float64 (7, 5).

    Every belief row of every string is compared, the state before the first symbol included.
    """
    differences = np.empty((len(COUNTS), len(SHARES)))
    for row, count in enumerate(COUNTS):
        for column, share in enumerate(SHARES):
            hidden = hide_terminal_share(strings, count, share, seed=(HIDDEN_SEED, count, column))
            exact = two_sided_beliefs(process, strings, hidden)
            differences[row, column] = np.abs(law(process, strings, hidden) - exact).max()
    return differences


def four_decimals(belief) -> str:
    return "(" + ", ".join(f"{value:.4f}" for value in belief) + ")"


if __name__ == "__main__":
    command_line(description=__doc__, takes_models=False)  # -h and --help, and nothing else
    run()
