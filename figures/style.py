"""What the figure scripts share: the house style as exact values, the command line, how saved
results are found, and how a figure or a table is written."""

import argparse
import fractions
import shlex
from pathlib import Path
from typing import NamedTuple

import numpy as np

from belief_state_geometry import results

try:
    import matplotlib
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from matplotlib.patches import Polygon
except ImportError:
    raise SystemExit(
        'the figure scripts need matplotlib; install it with: pip install -e ".[figures]"'
    ) from None

INK = "#1A2027"  # text; the nonlinear read-out's curve
MUTED = "#566068"  # tick labels; the label under a panel
BAND = "#D4D7DC"  # outlines, spines, grid lines
WHITE = "#FFFFFF"  # every background
ACCENT = "#2A6FBB"  # the small masked model
RUST = "#B8542C"  # the masked 8B model
GREEN = "#5A8A4A"  # next-token models
MASK = "#3C444C"  # the box of a hidden symbol
TAP = "#EDF3FA"  # the box of the layer that is read
FAINT = 0.45  # the alpha of a second curve of one colour: seed 1; the log-coordinate read-out

WIDTH = 6.0  # inches: the width every image is drawn at and printed at
DPI = 300  # so every image is 1,800 pixels wide
GRID_HEIGHT = 4.5  # inches: a grid figure is 1,800 by 1,350 pixels
TEXT_SIZE = 8.0  # points: headings, axis labels, panel titles
SMALL_SIZE = 7.0  # points: tick labels, legends, the titles of a grid's rows and columns
TINY_SIZE = 6.0  # points: the label under a panel of a grid
LINE_WIDTH = 1.2  # points: a curve
THIN_WIDTH = 0.5  # points: an outline, a spine, a grid line
POINT_AREA = 0.12  # points squared: one point of a grid panel
POINT_ALPHA = 0.55
MARKER_SIZE = 3.0  # points: the dot at a probe's chosen layer
FONT = "DejaVu Sans"

RC = {
    "font.family": [FONT],
    "font.size": TEXT_SIZE,
    "mathtext.fontset": "dejavusans",
    "text.color": INK,
    "axes.edgecolor": BAND,
    "axes.labelcolor": INK,
    "axes.labelsize": TEXT_SIZE,
    "axes.titlesize": TEXT_SIZE,
    "axes.linewidth": THIN_WIDTH,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelsize": SMALL_SIZE,
    "ytick.labelsize": SMALL_SIZE,
    "xtick.major.width": THIN_WIDTH,
    "ytick.major.width": THIN_WIDTH,
    "legend.fontsize": SMALL_SIZE,
    "legend.frameon": False,
    "lines.linewidth": LINE_WIDTH,
    "figure.facecolor": WHITE,
    "axes.facecolor": WHITE,
    "savefig.facecolor": WHITE,
}

# The corners of the belief triangle, for states 0, 1 and 2.
SIMPLEX = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, np.sqrt(3.0) / 2.0]])


def figure(height: float) -> Figure:
    """A new figure WIDTH inches wide and height inches high, in the house style.

    Sets matplotlib's rcParams to RC, for the process, then returns
    Figure(figsize=(WIDTH, height), dpi=DPI). Every figure script starts here.
    """
    matplotlib.rcParams.update(RC)
    return Figure(figsize=(WIDTH, height), dpi=DPI)


def _three_states(beliefs) -> np.ndarray:
    """beliefs as a float64 array, refused (ValueError) unless it is (n, 3)."""
    array = np.asarray(beliefs, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 3:
        raise ValueError(f"beliefs over three states must have shape (n, 3), not {array.shape}")
    return array


def simplex_xy(beliefs) -> np.ndarray:
    """Where beliefs over three states lie in the triangle: float64 (n, 3) -> (n, 2).

    beliefs @ SIMPLEX, never clipped, so a read-out with a coordinate below 0 lies outside the
    triangle. Refused (ValueError): an array that is not (n, 3).
    """
    return _three_states(beliefs) @ SIMPLEX


def belief_colours(beliefs) -> np.ndarray:
    """The colour of each belief over three states: its coordinates as red, green and blue.

    Each coordinate is clipped to 0 .. 1 and each row divided by its sum, which leaves an exact
    belief unchanged. Refused (ValueError): an array that is not (n, 3), and a row whose clipped
    sum is 0.
    """
    clipped = np.clip(_three_states(beliefs), 0.0, 1.0)
    sums = clipped.sum(axis=1, keepdims=True)
    empty = np.flatnonzero(sums[:, 0] == 0.0)
    if empty.size:
        raise ValueError(f"row {empty[0]} has no coordinate above 0, so it has no colour")
    return clipped / sums


def simplex_panel(
    axes,
    beliefs,
    colours,
    label: str | None = None,
    *,
    size: float = POINT_AREA,
    alpha: float = POINT_ALPHA,
):
    """Draw beliefs (n, 3) as points in the triangle on axes; return the scatter's collection.

    The triangle's outline: Polygon(SIMPLEX, closed=True, fill=False, edgecolor=BAND,
    linewidth=THIN_WIDTH, zorder=1). The points: axes.scatter at simplex_xy(beliefs) with s=size,
    c=colours (n, 3), linewidths=0, alpha=alpha, zorder=2. label, if given, is written under the
    triangle: axes.text(0.5, -0.06, label, ha="center", va="top", fontsize=TINY_SIZE,
    color=MUTED). Then xlim (-0.06, 1.06), ylim (-0.20, SIMPLEX[2, 1] + 0.04), equal aspect,
    axis off.
    """
    outline = Polygon(
        SIMPLEX, closed=True, fill=False, edgecolor=BAND, linewidth=THIN_WIDTH, zorder=1
    )
    axes.add_patch(outline)
    x, y = simplex_xy(beliefs).T
    points = axes.scatter(x, y, s=size, c=colours, linewidths=0, alpha=alpha, zorder=2)
    if label is not None:
        axes.text(0.5, -0.06, label, ha="center", va="top", fontsize=TINY_SIZE, color=MUTED)
    axes.set_xlim(-0.06, 1.06)
    axes.set_ylim(-0.20, SIMPLEX[2, 1] + 0.04)
    axes.set_aspect("equal")
    axes.set_axis_off()
    return points


def share_title(share: float) -> str:
    """The title of a grid row: "1 (suffix)", "0 (scattered)", else the share as a fraction.

    The share is that of the hidden symbols placed in the run that ends the string; the rest lie
    elsewhere. At 0 none is placed there: every hidden symbol is scattered over the whole string,
    so some still fall at its end. A share between 0 and 1 is written as the fraction that
    fractions.Fraction(share).limit_denominator(64) gives, as "7/8 at end".
    """
    if share == 1:
        return "1 (suffix)"
    if share == 0:
        return "0 (scattered)"
    fraction = fractions.Fraction(share).limit_denominator(64)
    return f"{fraction.numerator}/{fraction.denominator} at end"


def grid_figure(heading: str, counts, shares) -> tuple[Figure, dict[tuple[int, float], Axes]]:
    """A figure of len(shares) rows by len(counts) columns of panels, keyed by (count, share).

    figure(GRID_HEIGHT); add_gridspec(len(shares), len(counts), left=0.15, right=0.995,
    bottom=0.01, top=0.90, wspace=0.04, hspace=0.04). The panel of counts[i] and shares[j] is at
    grid[j, i]: the counts run across in the order given and the shares down. With first the
    position of the panel (counts[0], shares[0]), in figure fractions: each count is written
    above its column, centred, at first.y1 + 0.008, SMALL_SIZE; heading is centred over the
    panels at first.y1 + 0.05, TEXT_SIZE; share_title(share) is written left of each row,
    right-aligned at first.x0 - 0.012 and centred on the row, SMALL_SIZE. All with fig.text.
    """
    fig = figure(GRID_HEIGHT)
    grid = fig.add_gridspec(
        len(shares),
        len(counts),
        left=0.15,
        right=0.995,
        bottom=0.01,
        top=0.90,
        wspace=0.04,
        hspace=0.04,
    )
    panels = {
        (count, share): fig.add_subplot(grid[j, i])
        for j, share in enumerate(shares)
        for i, count in enumerate(counts)
    }
    # read before anything is drawn: each panel's slot in the grid
    first = panels[counts[0], shares[0]].get_position()
    last = panels[counts[-1], shares[0]].get_position()
    for count in counts:
        column = panels[count, shares[0]].get_position()
        x = (column.x0 + column.x1) / 2
        fig.text(x, first.y1 + 0.008, str(count), ha="center", va="bottom", fontsize=SMALL_SIZE)
    x = (first.x0 + last.x1) / 2
    fig.text(x, first.y1 + 0.05, heading, ha="center", va="bottom", fontsize=TEXT_SIZE)
    for share in shares:
        row = panels[counts[0], share].get_position()
        y = (row.y0 + row.y1) / 2
        fig.text(
            first.x0 - 0.012, y, share_title(share), ha="right", va="center", fontsize=SMALL_SIZE
        )
    return fig, panels


def line_axes(axes) -> None:
    """Dress axes for curves: no top or right spine; a grid of horizontal lines in BAND at
    THIN_WIDTH, drawn below the curves (set_axisbelow(True))."""
    axes.spines[["top", "right"]].set_visible(False)
    axes.grid(True, axis="y", color=BAND, linewidth=THIN_WIDTH)
    axes.set_axisbelow(True)


def layer_axis(axes, layers, every: int = 1) -> None:
    """Label the x axis by layer, for curves drawn at x = 0 .. len(layers) - 1.

    A tick at every index divisible by every and at the last index; a tick closer than every to
    the last index is left out. A layer named layer_<k> is labelled <k>; any other name is written
    with spaces for its underscores ("final norm"). The x label is "layer".
    """
    last = len(layers) - 1
    ticks = [index for index in range(0, last, every) if last - index >= every] + [last]
    labels = []
    for index in ticks:
        name = layers[index]
        depth = name.removeprefix("layer_")
        labels.append(depth if depth.isdigit() else name.replace("_", " "))
    axes.set_xticks(ticks, labels)
    axes.set_xlabel("layer")


OUT = Path(__file__).resolve().parent / "out"  # where a script writes unless --out says otherwise


def command_line(description: str, arguments=None) -> argparse.Namespace:
    """The two options of every figure script: .results (Path or None) and .out (Path).

    --results FOLDER: the results folder; None when not given, which results.load reads as the
    library's default. --out FOLDER: where to write; OUT when not given. arguments=None reads
    sys.argv[1:]. description is the script's docstring, shown by --help as it is written.
    """
    parser = argparse.ArgumentParser(
        description=description, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=None,
        metavar="FOLDER",
        help=f"the results folder (default: {results.RESULTS_VARIABLE} if set, else results/)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=OUT,
        metavar="FOLDER",
        help="the folder to write into, made if missing (default: figures/out/)",
    )
    return parser.parse_args(arguments)


def _not_saved(missing: list[tuple[str, ...]], root: Path | None) -> None:
    """Stop the program: name every result in missing, the folder looked in, and what to run.

    missing holds (script, model, condition), or (script, model) when nothing is saved for the
    model. A folder that does not exist is named as one. One command per experiment script, in
    the order its first missing result is met, with its models in the order met and each once; a
    result of EXACT adds no model. When root is given, as --results gives it, each command sets
    results.RESULTS_VARIABLE to it first, so that the experiment saves where the script reads.
    """
    folder = results.results_root(root)
    commands: dict[str, list[str]] = {}
    for script, model, *_ in missing:
        models = commands.setdefault(script, [])
        if model != results.EXACT and model not in models:
            models.append(model)
    if not folder.exists():
        heading = (
            f"the results folder {folder} does not exist, so none of the results this script needs"
            " is saved:"
        )
    else:
        verb = "is" if len(missing) == 1 else "are"
        heading = f"{len(missing)} of the results this script needs {verb} not saved in {folder}:"
    python = "python"
    if root is not None:  # the folder given: set the variable, so the experiment saves there
        python = f"{results.RESULTS_VARIABLE}={shlex.quote(str(folder))} python"
    lines = [
        heading,
        *(f"  {' / '.join(names)}" for names in missing),
        "Run first:",
        *(
            " ".join([f"  {python}", f"experiments/{script}.py", *models])
            for script, models in commands.items()
        ),
    ]
    raise SystemExit("\n".join(lines))


def _same_settings(script: str, saved: list[tuple[str, dict]]) -> None:
    """Stop the program when results of one experiment script were saved with different settings.

    saved holds ("<model> / <condition>", settings) for each result of the script, in the order
    read. The first result whose settings differ from the first's is named beside it.
    """
    first, settings = saved[0]
    for name, other in saved[1:]:
        if other != settings:
            raise SystemExit(
                f"results of experiments/{script}.py saved with different settings are not drawn"
                f" together:\n  {first}: {settings}\n  {name}: {other}"
            )


def load_results(wanted, root: Path | None = None) -> list[dict]:
    """The saved result of each (script, model, condition) in wanted, in order.

    Each is read with results.load(script, model, condition, root=root). Stops the program,
    before returning anything, with one SystemExit:
    when results are not saved, naming all of them, the folder looked in and what to run:
        <n> of the results this script needs are not saved in <results_root(root)>:
      ("is not saved" when n is 1; "the results folder <folder> does not exist, so none of the
      results this script needs is saved:" when the folder does not exist)
          <script> / <model> / <condition>
          ...
        Run first:
          python experiments/<script>.py <model> <model> ...
          ...
      (one command for each experiment script, with its missing models in the order met and each
      once; no model for a result of EXACT; with root given, each command begins with
      RESULTS_VARIABLE=<root>, so that the experiment saves there)
    when two results of one experiment script were saved with different settings, naming the
    first result of that script and the first that differs from it, each with its settings:
        results of experiments/<script>.py saved with different settings are not drawn together:
          <model> / <condition>: <settings>
          <model> / <condition>: <settings>
    Settings are compared whole, with ==, among results of the same script only.
    """
    loaded, missing = [], []
    for script, model, condition in wanted:
        try:
            result = results.load(script, model, condition, root=root)
        except FileNotFoundError:
            missing.append((script, model, condition))
        else:
            loaded.append((script, f"{model} / {condition}", result))
    if missing:
        _not_saved(missing, root)
    by_script: dict[str, list[tuple[str, dict]]] = {}
    for script, name, result in loaded:
        by_script.setdefault(script, []).append((name, result["settings"]))
    for script, saved in by_script.items():
        _same_settings(script, saved)
    return [result for _, _, result in loaded]


class Grid(NamedTuple):
    """The cells of one model's masking grid, as saved."""

    counts: tuple[int, ...]  # hidden symbols per string, from the saved settings
    shares: tuple[float, ...]  # the share of them placed in the run that ends the string
    length: int  # symbols per string
    # (count, share) -> the cell's result, keyed by its saved count and share, never by its
    # condition name
    cells: dict[tuple[int, float], dict]


def load_grid(model: str, root: Path | None = None) -> Grid:
    """Every cell of masking_grid.py saved for the model, checked to be one whole grid.

    Reads results.load("masking_grid", model, root=root). Stops the program with SystemExit, in
    the words of load_results: when nothing is saved for the model (the folder is missing or
    holds no result), naming "masking_grid / <model>" and the command; when two cells were saved
    with different settings; and when a cell of the saved settings' counts x shares is missing,
    naming each missing cell as "masking_grid / <model> / hidden_<count>_share_<share>".
    """
    script = "masking_grid"
    try:
        saved = results.load(script, model, root=root)
    except FileNotFoundError:  # no folder for the script or the model
        saved = {}
    if not saved:  # also a model's folder that holds no complete result
        _not_saved([(script, model)], root)
    _same_settings(
        script, [(f"{model} / {name}", cell["settings"]) for name, cell in saved.items()]
    )
    settings = next(iter(saved.values()))["settings"]
    counts = tuple(settings["counts"])
    shares = tuple(float(share) for share in settings["shares"])
    cells = {(cell["count"], cell["share"]): cell for cell in saved.values()}
    missing = [
        (script, model, f"hidden_{count}_share_{share}")
        for count in counts
        for share in shares
        if (count, share) not in cells
    ]
    if missing:
        _not_saved(missing, root)
    return Grid(counts, shares, settings["length"], cells)


def readout_grid(model: str, root: Path | None = None) -> Figure:
    """The model's read-outs in every cell of its masking grid, from the results saved under root.

    load_grid(model, root), then grid_figure with the heading
    f"read-outs of {model} — symbols hidden (of {length}) →". Each panel is
    simplex_panel(axes, probe.test_readouts, belief_colours(probe.test_targets),
    f"R² {number(probe.test_r2, 3)}") of the cell's probe: each read-out coloured by the exact
    belief of its own row, and the cell's test R² under the panel, with the tables' minus sign.
    """
    grid = load_grid(model, root)
    heading = f"read-outs of {model} — symbols hidden (of {grid.length}) →"
    fig, panels = grid_figure(heading, grid.counts, grid.shares)
    for cell, axes in panels.items():
        probe = grid.cells[cell]["probe"]
        # coloured by the exact belief of each read-out's own row, never by the read-out
        colours = belief_colours(probe.test_targets)
        simplex_panel(axes, probe.test_readouts, colours, f"R² {number(probe.test_r2, 3)}")
    return fig


def shared_layers(probes: dict) -> tuple[str, ...]:
    """The layers every probe has; stops when two probes' layers differ, naming both.

    probes maps a name, such as a model's, to a probe. Each probe is compared with the first, in
    the dict's order; the first whose layers differ stops the program with the message
    "<first> and <other> have different layers (<n> and <m>), so their curves are not drawn on one
    axes". Otherwise the first probe's layers are returned.
    """
    first, probe = next(iter(probes.items()))
    for name, other in probes.items():
        if other.layers != probe.layers:
            raise SystemExit(
                f"{first} and {name} have different layers ({len(probe.layers)} and"
                f" {len(other.layers)}), so their curves are not drawn on one axes"
            )
    return probe.layers


def write_figure(fig: Figure, out: Path, name: str) -> Path:
    """Save the figure fig as <out>/<name>.png at DPI, print the path, and return it.

    out is made if it is not there. A file of that name is replaced.
    """
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.png"
    # never bbox_inches="tight": it crops the image and changes its size in pixels
    fig.savefig(path, dpi=DPI)
    print(path)
    return path


def number(value: float, digits: int, *, signed: bool = False) -> str:
    """value with digits decimals, with "−" (U+2212) for a minus; signed puts "+" before a value
    that is not negative."""
    written = f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"
    return written.replace("-", "−")


# How a character of a cell is written in a LaTeX table.
LATEX = {"²": "$^2$", "±": "$\\pm$", "−": "$-$", "_": "\\_", "%": "\\%", "&": "\\&", "#": "\\#"}
# Characters no cell may hold: "|" and a newline break a Markdown table, the rest mean something
# in LaTeX that LATEX does not write.
_REFUSED = frozenset("|\n\\${}~^")


def _check_cell(cell: str) -> None:
    """Refuse (ValueError) a cell that holds a character write_table cannot write in both files."""
    for character in cell:
        if character in _REFUSED or not (character.isascii() or character in LATEX):
            outside = " ".join(key for key in LATEX if not key.isascii())
            raise ValueError(
                f"the cell {cell!r} holds {character!r}, which a table cannot hold: no cell may"
                f" hold a newline or one of | \\ $ {{ }} ~ ^, nor a character outside ASCII but"
                f" {outside}"
            )


def _latex(cell: str) -> str:
    """The cell as LaTeX: each character through LATEX, so an escape is never escaped again."""
    return "".join(LATEX.get(character, character) for character in cell)


def write_table(header, rows, out: Path, name: str) -> tuple[Path, Path]:
    r"""Write one table twice, as <out>/<name>.md and <out>/<name>.tex; print and return the paths.

    header is a sequence of str and rows a sequence of sequences of str, one cell per column. The
    Markdown file is a pipe table: the header, a line of ---, one line per row. The LaTeX file is
    a tabular and nothing else, no caption and no table environment:
        \begin{tabular}{<one l per column>}
        \toprule
        <header cells joined by " & "> \\
        \midrule
        <one line per row> \\
        \bottomrule
        \end{tabular}
    In the LaTeX file each cell is escaped by LATEX: "²" -> "$^2$", "±" -> "$\pm$", "−" -> "$-$",
    "_" -> "\_", "%" -> "\%", "&" -> "\&", "#" -> "\#". Refused (ValueError), before any file is
    written: a row whose length is not the header's; a cell holding "|", a newline, one of
    \ $ { } ~ ^, or a character outside ASCII that LATEX does not map.
    """
    for row in rows:
        if len(row) != len(header):
            raise ValueError(
                f"the row {row!r} has {len(row)} cells, but the header has {len(header)}"
            )
    for cell in [*header, *(cell for row in rows for cell in row)]:
        _check_cell(cell)
    markdown = [
        "| " + " | ".join(header) + " |",
        "|" + "|".join(["---"] * len(header)) + "|",
        *("| " + " | ".join(row) + " |" for row in rows),
    ]
    latex = [
        r"\begin{tabular}{" + "l" * len(header) + "}",
        r"\toprule",
        " & ".join(map(_latex, header)) + r" \\",
        r"\midrule",
        *(" & ".join(map(_latex, row)) + r" \\" for row in rows),
        r"\bottomrule",
        r"\end{tabular}",
    ]
    out.mkdir(parents=True, exist_ok=True)
    paths = (out / f"{name}.md", out / f"{name}.tex")
    for path, lines in zip(paths, (markdown, latex), strict=True):
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    for path in paths:
        print(path)
    return paths
