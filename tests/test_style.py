import os
import shlex
import subprocess
import sys
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import pytest
from matplotlib import colors, font_manager
from matplotlib.collections import PathCollection
from matplotlib.patches import Polygon

import style
from belief_state_geometry.results import EXACT, RESULTS_VARIABLE, load, save
from tests.tiny_results import png_size, save_grid, tiny_probe

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "figures"
COUNTS = (1, 2, 4, 8, 16, 32, 58)
SHARES = (1.0, 0.875, 0.625, 0.375, 0.0)
# the exact two-sided beliefs at the three hidden symbols of law_checks.py's worked example
WORKED = np.array(
    [
        [0.5078042750511934, 0.44660871450232037, 0.0455870104464861],
        [0.09778556804172457, 0.8335003617668129, 0.06871407019146263],
        [0.07296105884814036, 0.5966465059827306, 0.3303924351691289],
    ]
)
# where they lie in the triangle: x = b1 + b2 / 2, y = b2 * sqrt(3) / 2
WORKED_XY = np.array(
    [
        [0.4694022197255634, 0.03947950912924355],
        [0.8678573968625442, 0.05950813038323367],
        [0.7618427235672951, 0.2861282420746688],
    ]
)
MESSAGE = 'the figure scripts need matplotlib; install it with: pip install -e ".[figures]"'
# imports the modules named after it; prints whether torch, pyplot and matplotlib are then loaded
IMPORTS = """
import importlib, sys
for name in sys.argv[1:]:
    importlib.import_module(name)
print(*(sys.modules.get(m) is not None for m in ("torch", "matplotlib.pyplot", "matplotlib")))
"""
# the same, with matplotlib made unimportable first
WITHOUT_MATPLOTLIB = "import sys\nsys.modules['matplotlib'] = None" + IMPORTS


def run_python(program, *arguments):
    """Run a program in a fresh interpreter, with the folder and figures/ on its path."""
    environment = os.environ | {"PYTHONPATH": f"{ROOT}{os.pathsep}{FIGURES}"}
    return subprocess.run(
        [sys.executable, "-W", "error", "-c", program, *arguments],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_no_file_of_the_library_names_matplotlib():
    sources = {path.name: path for path in (ROOT / "belief_state_geometry").glob("*.py")}
    assert {"__init__.py", "results.py", "statistics.py", "small.py"} <= set(sources)
    for name, path in sources.items():
        assert "matplotlib" not in path.read_text(), name


def test_style_and_every_figure_script_import_neither_torch_nor_pyplot():
    names = sorted(path.stem for path in FIGURES.glob("*.py"))
    assert "style" in names
    finished = run_python(IMPORTS, *names)
    assert finished.returncode == 0, finished.stderr
    assert finished.stdout == "False False True\n"  # matplotlib, but neither torch nor pyplot


def test_without_matplotlib_the_library_imports_and_style_says_which_extra_to_install():
    finished = run_python(
        WITHOUT_MATPLOTLIB, "belief_state_geometry.results", "belief_state_geometry.statistics"
    )
    assert (finished.returncode, finished.stdout) == (0, "False False False\n")
    finished = run_python(WITHOUT_MATPLOTLIB, "style")
    assert finished.returncode == 1
    assert finished.stderr == MESSAGE + "\n"  # a plain message, no traceback


def test_without_matplotlib_every_file_of_figures_says_which_extra_to_install(tmp_path):
    # a matplotlib that fails to import, found first: a script reaches it only through style
    (tmp_path / "matplotlib").mkdir()
    (tmp_path / "matplotlib" / "__init__.py").write_text("raise ImportError('no matplotlib')\n")
    environment = os.environ | {"PYTHONPATH": os.pathsep.join([str(tmp_path), str(ROOT)])}
    paths = sorted(FIGURES.glob("*.py"))
    assert FIGURES / "style.py" in paths
    for path in paths:
        # run as a program, as the README runs a figure script: a plain message, no traceback
        finished = subprocess.run(
            [sys.executable, "-W", "error", str(path)],
            cwd=ROOT,
            env=environment,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert (finished.returncode, finished.stderr) == (1, MESSAGE + "\n"), path.name


def test_a_figure_is_drawn_at_its_printed_width_in_the_house_style():
    # the printed width, the dots per inch, and the one set of font sizes
    assert (style.WIDTH, style.DPI, style.GRID_HEIGHT) == (6.0, 300, 4.5)
    assert (style.TEXT_SIZE, style.SMALL_SIZE, style.TINY_SIZE) == (8.0, 7.0, 6.0)
    matplotlib.rcParams["font.size"] = 12.0  # as if something else in the process had changed it
    figure = style.figure(2.0)
    assert tuple(figure.get_size_inches()) == (6.0, 2.0) and figure.dpi == 300
    for key, value in style.RC.items():
        assert matplotlib.rcParams[key] == value, key
    assert (
        matplotlib.rcParams["font.family"] == ["DejaVu Sans"]
        and matplotlib.rcParams["font.size"] == 8.0
    )
    found = font_manager.findfont(
        font_manager.FontProperties(family=style.FONT), fallback_to_default=False
    )
    assert Path(found).name == "DejaVuSans.ttf"  # shipped with matplotlib: no fallback, no log
    assert colors.to_hex(figure.get_facecolor()) == "#ffffff"


def test_text_with_the_symbols_the_figures_use_draws_without_a_warning(tmp_path):
    figure = style.figure(1.0)
    axes = figure.add_axes((0.1, 0.1, 0.8, 0.8))
    # as plain text, as the figures write them: a glyph missing from the font warns only there,
    # while mathtext logs it
    axes.set_title("R² ± → ≈ ℓ — −")
    axes.set_xlabel(r"$b \approx Wa + c$")
    # a warning fails the test however the suite is run, with -W error or without
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        figure.savefig(tmp_path / "symbols.png")
    assert (tmp_path / "symbols.png").stat().st_size > 0


def test_simplex_xy():
    assert np.array_equal(style.SIMPLEX, [[0.0, 0.0], [1.0, 0.0], [0.5, 0.8660254037844386]])
    np.testing.assert_allclose(
        style.simplex_xy([[1 / 3, 1 / 3, 1 / 3]]), [[0.5, 0.28867513459481287]], rtol=0, atol=1e-15
    )
    np.testing.assert_allclose(style.simplex_xy(WORKED), WORKED_XY, rtol=0, atol=1e-15)
    # never clipped: a read-out with a coordinate below 0 stays outside the triangle
    outside = style.simplex_xy([[1.1, 0.05, -0.15]])
    np.testing.assert_allclose(
        outside, [[0.05 - 0.075, -0.15 * np.sqrt(3) / 2]], rtol=0, atol=1e-15
    )
    assert style.simplex_xy(np.zeros((0, 3))).shape == (0, 2)
    for wrong in (np.ones(3), np.ones((4, 2)), np.ones((2, 3, 1))):
        with pytest.raises(ValueError):
            style.simplex_xy(wrong)


def test_belief_colours():
    assert np.array_equal(style.belief_colours([[0.2, 0.3, 0.5]]), [[0.2, 0.3, 0.5]])
    assert np.array_equal(style.belief_colours([[1.2, -0.1, -0.1]]), [[1.0, 0.0, 0.0]])
    assert np.array_equal(style.belief_colours([[0.6, 0.6, -0.2]]), [[0.5, 0.5, 0.0]])
    # an exact belief keeps its own colour
    np.testing.assert_allclose(style.belief_colours(WORKED), WORKED, rtol=0, atol=1e-15)
    with pytest.raises(ValueError):
        style.belief_colours([[-0.1, -0.2, -0.3]])  # nothing left after clipping
    with pytest.raises(ValueError):
        style.belief_colours(np.ones((2, 4)))


def test_a_simplex_panel():
    figure = style.figure(2.0)
    axes = figure.add_subplot()
    readouts = np.array([[0.2, 0.3, 0.5], [1.1, 0.05, -0.15]])
    colours = style.belief_colours([[0.25, 0.25, 0.5], [1.0, 0.0, 0.0]])
    points = style.simplex_panel(axes, readouts, colours, "R² 0.912")
    assert isinstance(points, PathCollection) and list(axes.collections) == [points]
    np.testing.assert_array_equal(points.get_offsets(), style.simplex_xy(readouts))
    faces = points.get_facecolors()
    np.testing.assert_allclose(faces[:, :3], colours, rtol=0, atol=1e-12)
    assert np.all(faces[:, 3] == 0.55)
    assert list(points.get_sizes()) == [0.12] and list(points.get_linewidths()) == [0]
    (outline,) = axes.patches
    assert isinstance(outline, Polygon) and not outline.get_fill()
    np.testing.assert_array_equal(outline.get_xy()[:3], style.SIMPLEX)
    assert colors.to_hex(outline.get_edgecolor()) == "#d4d7dc" and outline.get_linewidth() == 0.5
    assert outline.get_zorder() == 1 and points.get_zorder() == 2
    (label,) = axes.texts
    assert label.get_text() == "R² 0.912" and label.get_position() == (0.5, -0.06)
    assert (label.get_ha(), label.get_va(), label.get_fontsize()) == ("center", "top", 6.0)
    assert colors.to_hex(label.get_color()) == "#566068"
    assert axes.get_xlim() == (-0.06, 1.06) and axes.get_ylim() == (-0.2, np.sqrt(3) / 2 + 0.04)
    assert axes.get_aspect() == 1.0 and not axes.axison
    other = style.figure(2.0).add_subplot()
    bigger = style.simplex_panel(other, readouts, colours, size=9.0, alpha=1.0)
    assert (
        list(other.texts) == []
        and list(bigger.get_sizes()) == [9.0]
        and np.all(bigger.get_facecolors()[:, 3] == 1.0)
    )


@pytest.mark.parametrize(
    ("share", "title"),
    [
        (1.0, "1 (suffix)"),
        (0.875, "7/8 at end"),
        (0.625, "5/8 at end"),
        (0.375, "3/8 at end"),
        (0.0, "0 (scattered)"),
        (0.5, "1/2 at end"),
        (0.3, "3/10 at end"),
    ],
)
def test_share_title(share, title):
    assert style.share_title(share) == title


def test_a_grid_is_keyed_by_count_and_share():
    figure, panels = style.grid_figure("heading →", COUNTS, SHARES)
    assert len(figure.axes) == 35 and set(panels) == {(c, s) for c in COUNTS for s in SHARES}
    assert tuple(figure.get_size_inches()) == (6.0, 4.5)
    for i, count in enumerate(COUNTS):
        for j, share in enumerate(SHARES):
            spec = panels[count, share].get_subplotspec()
            # the counts run across in the order given and the shares down
            assert (spec.rowspan, spec.colspan) == (range(j, j + 1), range(i, i + 1)), (
                count,
                share,
            )
    first = panels[1, 1.0].get_position()
    assert (first.x0, first.y1) == pytest.approx((0.15, 0.90), abs=1e-12)
    assert panels[58, 0.0].get_position().x1 == pytest.approx(0.995, abs=1e-12)
    assert panels[58, 0.0].get_position().y0 == pytest.approx(0.01, abs=1e-12)
    texts = {text.get_text(): text for text in figure.texts}
    assert len(figure.texts) == 13 and len(texts) == 13  # 7 counts, the heading, 5 shares
    for count in COUNTS:
        text, box = texts[str(count)], panels[count, 1.0].get_position()
        assert text.get_position() == pytest.approx(((box.x0 + box.x1) / 2, 0.908), abs=1e-12)
        assert (text.get_ha(), text.get_va(), text.get_fontsize()) == ("center", "bottom", 7.0)
    heading = texts["heading →"]
    assert heading.get_position() == pytest.approx(((0.15 + 0.995) / 2, 0.95), abs=1e-12)
    assert (heading.get_ha(), heading.get_va(), heading.get_fontsize()) == ("center", "bottom", 8.0)
    for share in SHARES:
        text, box = texts[style.share_title(share)], panels[1, share].get_position()
        assert text.get_position() == pytest.approx((0.138, (box.y0 + box.y1) / 2), abs=1e-12)
        assert (text.get_ha(), text.get_va(), text.get_fontsize()) == ("right", "center", 7.0)


def test_a_smaller_grid_in_another_order():
    figure, panels = style.grid_figure("h", (58, 1), (0.0, 1.0))
    assert len(figure.axes) == 4 and len(figure.texts) == 5
    assert panels[58, 0.0].get_subplotspec().colspan == range(0, 1)
    assert panels[1, 1.0].get_subplotspec().rowspan == range(1, 2)
    assert [text.get_text() for text in figure.texts] == [
        "58",
        "1",
        "h",
        "0 (scattered)",
        "1 (suffix)",
    ]


def test_line_axes():
    axes = style.figure(2.0).add_subplot()
    style.line_axes(axes)
    assert not axes.spines["top"].get_visible() and not axes.spines["right"].get_visible()
    assert axes.spines["left"].get_visible() and axes.spines["bottom"].get_visible()
    assert axes.get_axisbelow() is True
    horizontal = axes.yaxis.get_gridlines()
    assert horizontal and all(line.get_visible() for line in horizontal)
    assert all(
        colors.to_hex(line.get_color()) == "#d4d7dc" and line.get_linewidth() == 0.5
        for line in horizontal
    )
    assert not any(line.get_visible() for line in axes.xaxis.get_gridlines())


@pytest.mark.parametrize(
    ("layers", "every", "ticks", "labels"),
    [
        (
            (*(f"layer_{k}" for k in range(33)), "final_norm"),
            5,
            [0, 5, 10, 15, 20, 25, 33],
            ["0", "5", "10", "15", "20", "25", "final norm"],
        ),
        # 30 layers: 25 is closer than 5 to the last index, 29, and is left out
        (
            (*(f"layer_{k}" for k in range(29)), "final_norm"),
            5,
            [0, 5, 10, 15, 20, 29],
            ["0", "5", "10", "15", "20", "final norm"],
        ),
        (
            ("layer_0", "layer_1", "layer_2", "layer_3", "final_norm"),
            1,
            [0, 1, 2, 3, 4],
            ["0", "1", "2", "3", "final norm"],
        ),
        (("layer_0", "layer_32", "final_norm"), 1, [0, 1, 2], ["0", "32", "final norm"]),
    ],
)
def test_layer_axis(layers, every, ticks, labels):
    axes = style.figure(2.0).add_subplot()
    style.layer_axis(axes, layers, every)
    assert list(axes.get_xticks()) == ticks
    assert [label.get_text() for label in axes.get_xticklabels()] == labels
    assert axes.get_xlabel() == "layer"


# ── the common shape ──────────────────────────────────────────────────────────────────────────

SMALL_SETTINGS = {"strings": 40, "length": 64, "string_seed": 0}


def save_ceiling(root, model, condition, settings=SMALL_SETTINGS):
    """A tiny result of past_only_ceiling.py: a probe and a note naming it."""
    probe = tiny_probe([[0.2, 0.3, 0.5], [0.6, 0.3, 0.1]], [[0.25, 0.25, 0.5], [0.5, 0.4, 0.1]])
    save(
        "past_only_ceiling",
        model,
        condition,
        root=root,
        settings=settings,
        probe=probe,
        note=f"{model} {condition}",
    )


def test_the_command_line(capsys):
    given = style.command_line("doc", [])
    assert given.results is None and given.out == style.OUT == FIGURES / "out"
    given = style.command_line("doc", ["--results", "saved", "--out", "drawn"])
    assert (given.results, given.out) == (Path("saved"), Path("drawn"))
    with pytest.raises(SystemExit) as refused:
        style.command_line("doc", ["--outt", "drawn"])
    assert refused.value.code == 2 and "unrecognized arguments: --outt" in capsys.readouterr().err
    description = "The first line.\n\n    python figures/x.py [--results FOLDER] [--out FOLDER]\n"
    with pytest.raises(SystemExit):
        style.command_line(description, ["--help"])
    shown = capsys.readouterr().out
    assert "\n    python figures/x.py [--results FOLDER] [--out FOLDER]\n" in shown  # as written
    assert "--results FOLDER" in shown and "--out FOLDER" in shown


def test_figures_out_is_ignored_by_git():
    assert "figures/out/" in (ROOT / ".gitignore").read_text().splitlines()


def test_load_results_in_order_from_the_root_given(tmp_path, monkeypatch):
    save_ceiling(tmp_path, "small-masked", "one_hidden")
    save_ceiling(tmp_path, "small-next-token", "nothing_hidden")
    save(
        "law_checks", EXACT, "worked_example", root=tmp_path, settings={"strings": 1}, note="exact"
    )
    wanted = [
        ("past_only_ceiling", "small-next-token", "nothing_hidden"),
        ("law_checks", EXACT, "worked_example"),
        ("past_only_ceiling", "small-masked", "one_hidden"),
    ]
    found = style.load_results(wanted, tmp_path)
    assert [result["note"] for result in found] == [
        "small-next-token nothing_hidden",
        "exact",
        "small-masked one_hidden",
    ]
    assert found[0]["probe"].test_r2 == 0.0 and found[1]["settings"] == {"strings": 1}
    # root None reads the results folder the environment names
    monkeypatch.setenv(RESULTS_VARIABLE, str(tmp_path))
    assert [result["note"] for result in style.load_results(wanted)] == [
        "small-next-token nothing_hidden",
        "exact",
        "small-masked one_hidden",
    ]


def test_load_results_names_every_result_that_is_not_saved_and_what_to_run(tmp_path, monkeypatch):
    save_ceiling(tmp_path, "small-masked", "one_hidden")
    wanted = [
        ("past_only_ceiling", "small-masked", "one_hidden"),
        ("past_only_ceiling", "small-masked-seed-1", "one_hidden"),
        ("readouts", "llama-base", "nothing_hidden"),
        ("past_only_ceiling", "small-masked-seed-1", "nothing_hidden"),
        ("past_only_ceiling", "small-masked-untrained", "one_hidden"),
        ("law_checks", EXACT, "worked_example"),
    ]
    with pytest.raises(SystemExit) as refused:
        style.load_results(wanted, tmp_path)
    # given the folder, as --results gives it, each command sets the variable to it, so that the
    # experiment saves where the script reads
    assert refused.value.code == (
        f"5 of the results this script needs are not saved in {tmp_path}:\n"
        "  past_only_ceiling / small-masked-seed-1 / one_hidden\n"
        "  readouts / llama-base / nothing_hidden\n"
        "  past_only_ceiling / small-masked-seed-1 / nothing_hidden\n"
        "  past_only_ceiling / small-masked-untrained / one_hidden\n"
        "  law_checks / exact / worked_example\n"
        "Run first:\n"
        f"  BELIEF_STATE_GEOMETRY_RESULTS={shlex.quote(str(tmp_path))}"
        " python experiments/past_only_ceiling.py"
        " small-masked-seed-1 small-masked-untrained\n"
        f"  BELIEF_STATE_GEOMETRY_RESULTS={shlex.quote(str(tmp_path))}"
        " python experiments/readouts.py llama-base\n"
        f"  BELIEF_STATE_GEOMETRY_RESULTS={shlex.quote(str(tmp_path))}"
        " python experiments/law_checks.py"
    )
    # the folder named is the one looked in: --results first, then the environment
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.setenv(RESULTS_VARIABLE, str(elsewhere))
    with pytest.raises(SystemExit) as refused:
        style.load_results(wanted[:1])
    # one result missing: "is"; and the variable is set already, so the command does not set it
    assert refused.value.code == (
        f"1 of the results this script needs is not saved in {elsewhere}:\n"
        "  past_only_ceiling / small-masked / one_hidden\n"
        "Run first:\n"
        "  python experiments/past_only_ceiling.py small-masked"
    )
    assert len(style.load_results(wanted[:1], tmp_path)) == 1


def test_a_results_folder_that_does_not_exist_is_named_as_one(tmp_path, monkeypatch):
    missing = tmp_path / "not made"  # with a space, which the commands quote
    wanted = [
        ("law_checks", EXACT, "worked_example"),
        ("past_only_ceiling", "small-masked", "one_hidden"),
    ]
    named = (
        f"the results folder {missing} does not exist, so none of the results this script needs"
        " is saved:\n"
        "  law_checks / exact / worked_example\n"
        "  past_only_ceiling / small-masked / one_hidden\n"
        "Run first:\n"
    )
    with pytest.raises(SystemExit) as refused:
        style.load_results(wanted, missing)
    assert refused.value.code == named + (
        f"  BELIEF_STATE_GEOMETRY_RESULTS='{missing}' python experiments/law_checks.py\n"
        f"  BELIEF_STATE_GEOMETRY_RESULTS='{missing}' python experiments/past_only_ceiling.py"
        " small-masked"
    )
    # the folder the environment names when no folder is given: the variable is set already
    monkeypatch.setenv(RESULTS_VARIABLE, str(missing))
    with pytest.raises(SystemExit) as refused:
        style.load_results(wanted)
    assert refused.value.code == named + (
        "  python experiments/law_checks.py\n  python experiments/past_only_ceiling.py small-masked"
    )
    with pytest.raises(SystemExit) as refused:
        style.load_grid("llada-base")
    assert refused.value.code.startswith(f"the results folder {missing} does not exist, so none")
    assert not missing.exists()


def test_load_results_refuses_results_of_one_script_saved_with_different_settings(tmp_path):
    save_ceiling(tmp_path, "small-masked", "one_hidden")
    save_ceiling(tmp_path, "small-masked", "nothing_hidden")
    save_ceiling(
        tmp_path, "small-masked-seed-1", "one_hidden", settings=SMALL_SETTINGS | {"strings": 35_000}
    )
    save(
        "readouts",
        "small-masked",
        "scattered_32",
        root=tmp_path,
        settings={"strings": 6_000},
        note="readouts",
    )
    wanted = [
        ("past_only_ceiling", "small-masked", "one_hidden"),
        ("past_only_ceiling", "small-masked", "nothing_hidden"),
        ("past_only_ceiling", "small-masked-seed-1", "one_hidden"),
    ]
    with pytest.raises(SystemExit) as refused:
        style.load_results(wanted, tmp_path)
    assert refused.value.code == (
        "results of experiments/past_only_ceiling.py saved with different settings"
        " are not drawn together:\n"
        "  small-masked / one_hidden: {'length': 64, 'string_seed': 0, 'strings': 40}\n"
        "  small-masked-seed-1 / one_hidden: {'length': 64, 'string_seed': 0, 'strings': 35000}"
    )
    # results of different scripts are not compared: their settings mean different things
    assert (
        len(
            style.load_results(
                wanted[:2] + [("readouts", "small-masked", "scattered_32")], tmp_path
            )
        )
        == 3
    )


def test_load_grid_keys_each_cell_by_its_saved_count_and_share(tmp_path):
    probes = save_grid(tmp_path, "small-masked", COUNTS, SHARES, length=32)
    grid = style.load_grid("small-masked", tmp_path)
    assert isinstance(grid, style.Grid)
    # from the saved settings
    assert (grid.counts, grid.shares, grid.length) == (COUNTS, SHARES, 32)
    assert set(grid.cells) == set(probes)
    for cell, probe in probes.items():
        assert np.array_equal(grid.cells[cell]["probe"].test_readouts, probe.test_readouts), cell


def test_load_grid_never_reads_a_cell_from_its_condition_name(tmp_path):
    probes = save_grid(tmp_path, "small-masked", (1, 16), (1.0, 0.0))
    folder = tmp_path / "masking_grid" / "small-masked"
    # swap the folders of two cells: each result still says which cell it is
    (folder / "hidden_1_share_1.0").rename(folder / "swap")
    (folder / "hidden_16_share_0.0").rename(folder / "hidden_1_share_1.0")
    (folder / "swap").rename(folder / "hidden_16_share_0.0")
    grid = style.load_grid("small-masked", tmp_path)
    assert np.array_equal(grid.cells[1, 1.0]["probe"].test_targets, probes[1, 1.0].test_targets)
    assert np.array_equal(grid.cells[16, 0.0]["probe"].test_targets, probes[16, 0.0].test_targets)


def test_load_grid_names_every_missing_cell(tmp_path):
    save_grid(tmp_path, "small-masked", COUNTS, SHARES, skip={(2, 0.875), (58, 0.0)})
    with pytest.raises(SystemExit) as refused:
        style.load_grid("small-masked", tmp_path)
    assert refused.value.code == (
        f"2 of the results this script needs are not saved in {tmp_path}:\n"
        "  masking_grid / small-masked / hidden_2_share_0.875\n"
        "  masking_grid / small-masked / hidden_58_share_0.0\n"
        "Run first:\n"
        f"  BELIEF_STATE_GEOMETRY_RESULTS={shlex.quote(str(tmp_path))}"
        " python experiments/masking_grid.py"
        " small-masked"
    )


def test_load_grid_with_nothing_saved_for_the_model(tmp_path):
    message = (
        f"1 of the results this script needs is not saved in {tmp_path}:\n"
        "  masking_grid / llada-base\n"
        "Run first:\n"
        f"  BELIEF_STATE_GEOMETRY_RESULTS={shlex.quote(str(tmp_path))}"
        " python experiments/masking_grid.py llada-base"
    )
    model = tmp_path / "masking_grid" / "llada-base"
    # nothing; the script's folder; the model's folder, empty; the folder a killed save leaves
    for made in (None, model.parent, model, model / ".hidden_1_share_1.0.partial"):
        if made is not None:
            made.mkdir()
        with pytest.raises(SystemExit) as refused:
            style.load_grid("llada-base", tmp_path)
        assert refused.value.code == message, made


def test_load_grid_refuses_cells_saved_with_different_settings(tmp_path):
    probes = save_grid(tmp_path, "small-masked", (1, 58), (1.0, 0.0))
    other = {"counts": [1, 58], "shares": [1.0, 0.0], "length": 32}
    save(
        "masking_grid",
        "small-masked",
        "hidden_58_share_0.0",
        root=tmp_path,
        settings=other,
        replace=True,
        probe=probes[58, 0.0],
        count=58,
        share=0.0,
    )
    with pytest.raises(SystemExit) as refused:
        style.load_grid("small-masked", tmp_path)
    assert refused.value.code == (
        "results of experiments/masking_grid.py saved with different settings"
        " are not drawn together:\n"
        "  small-masked / hidden_1_share_0.0:"
        " {'counts': [1, 58], 'length': 64, 'shares': [1.0, 0.0]}\n"
        "  small-masked / hidden_58_share_0.0:"
        " {'counts': [1, 58], 'length': 32, 'shares': [1.0, 0.0]}"
    )


def test_shared_layers_names_the_first_probe_whose_layers_differ_from_the_first():
    targets = [[0.2, 0.3, 0.5]]
    five = ("layer_0", "layer_1", "layer_2", "layer_3", "final_norm")
    probes = {
        "small-masked": tiny_probe(targets, targets, layers=five),
        "small-next-token": tiny_probe(targets, targets, layers=five),
    }
    assert style.shared_layers(probes) == five
    probes["qwen-base"] = tiny_probe(targets, targets, layers=("layer_0", "layer_1", "final_norm"))
    probes["llama-base"] = tiny_probe(targets, targets, layers=("layer_0", "final_norm"))
    with pytest.raises(SystemExit) as refused:
        style.shared_layers(probes)
    assert refused.value.code == (
        "small-masked and qwen-base have different layers (5 and 3),"
        " so their curves are not drawn on one axes"
    )


def test_write_figure(tmp_path, capsys, monkeypatch):
    out = tmp_path / "made" / "here"
    path = style.write_figure(style.figure(2.0), out, "panel")
    assert path == out / "panel.png" and capsys.readouterr().out == f"{path}\n"
    assert png_size(path) == (1800, 600)  # 6.0 by 2.0 inches at 300 dots per inch
    style.write_figure(style.figure(style.GRID_HEIGHT), out, "panel")  # replaced
    assert png_size(path) == (1800, 1350) and capsys.readouterr().out == f"{path}\n"
    monkeypatch.chdir(tmp_path)
    relative = style.write_figure(style.figure(1.0), Path("drawn"), "panel")
    assert relative == Path("drawn/panel.png") and capsys.readouterr().out == "drawn/panel.png\n"
    assert png_size(tmp_path / "drawn" / "panel.png") == (1800, 300)


@pytest.mark.parametrize(
    ("value", "digits", "signed", "written"),
    [
        (-0.123456, 4, True, "−0.1235"),
        (0.004321, 4, True, "+0.0043"),
        (0.987654, 4, False, "0.9877"),
        (-0.0007, 4, False, "−0.0007"),
        (0.0, 4, True, "+0.0000"),
        (0.123456789, 3, False, "0.123"),
    ],
)
def test_number(value, digits, signed, written):
    assert style.number(value, digits, signed=signed) == written


HEADER = ("target", "model", "layer", "read-out R²", "excess ± standard error")
ROWS = [
    ("whole string", "small-masked", "final_norm", "0.9876", "−0.0543 ± 0.0021"),
    ("one hidden", "small-next-token", "layer_3", "0.6789", "+0.0098 ± 0.0012"),
]


def test_write_table(tmp_path, capsys):
    paths = style.write_table(HEADER, ROWS, tmp_path / "tables", "ceiling")
    assert paths == (tmp_path / "tables" / "ceiling.md", tmp_path / "tables" / "ceiling.tex")
    assert capsys.readouterr().out == f"{paths[0]}\n{paths[1]}\n"
    assert paths[0].read_text() == (
        "| target | model | layer | read-out R² | excess ± standard error |\n"
        "|---|---|---|---|---|\n"
        "| whole string | small-masked | final_norm | 0.9876 | −0.0543 ± 0.0021 |\n"
        "| one hidden | small-next-token | layer_3 | 0.6789 | +0.0098 ± 0.0012 |\n"
    )
    assert paths[1].read_text() == (
        "\\begin{tabular}{lllll}\n"
        "\\toprule\n"
        "target & model & layer & read-out R$^2$ & excess $\\pm$ standard error \\\\\n"
        "\\midrule\n"
        "whole string & small-masked & final\\_norm & 0.9876 & $-$0.0543 $\\pm$ 0.0021 \\\\\n"
        "one hidden & small-next-token & layer\\_3 & 0.6789 & +0.0098 $\\pm$ 0.0012 \\\\\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
    )
    assert style.LATEX == {
        "²": "$^2$",
        "±": "$\\pm$",
        "−": "$-$",
        "_": "\\_",
        "%": "\\%",
        "&": "\\&",
        "#": "\\#",
    }
    style.write_table(("a",), [("100% & #1",)], tmp_path, "escaped")
    assert (tmp_path / "escaped.tex").read_text().splitlines()[4] == "100\\% \\& \\#1 \\\\"


@pytest.mark.parametrize(
    "rows",
    [
        [("a", "b")],  # fewer cells than the header
        [("a", "b", "c", "d", "e", "f")],  # more
        [("a|b", "b", "c", "d", "e")],  # breaks the Markdown table
        [("a\nb", "b", "c", "d", "e")],
        *([(f"a{character}", "b", "c", "d", "e")] for character in "\\${}~^"),
        [("R³", "b", "c", "d", "e")],  # outside ASCII, and not one LATEX maps
        [("0.5 − 0.2", "b", "c", "d", "≤")],  # the first cell can be written, the last cannot
    ],
)
def test_write_table_refusals_write_nothing(tmp_path, rows):
    with pytest.raises(ValueError):
        style.write_table(HEADER, rows, tmp_path / "tables", "refused")
    assert not (tmp_path / "tables").exists()


def test_a_tiny_probe_saves_and_loads_back(tmp_path):
    targets = [[0.2, 0.3, 0.5], [0.6, 0.3, 0.1], [0.1, 0.1, 0.8]]
    probe = tiny_probe(
        targets,
        np.add(targets, 0.01),
        layers=("layer_0", "layer_1", "final_norm"),
        test_r2_by_layer=(0.1, 0.9, 0.8),
    )
    assert (probe.layer, probe.layer_index, probe.test_r2) == ("layer_1", 1, 0.9)
    assert probe.row_counts == (0, 0, 3) and probe.string_counts == (0, 0, 3)
    assert probe.weights.shape == (3, 2, 3) and probe.intercepts.shape == (3, 3)
    np.testing.assert_allclose(probe.baseline, [0.3, 7 / 30, 7 / 15], rtol=0, atol=1e-15)
    chosen = tiny_probe(
        targets,
        targets,
        layers=("layer_0", "final_norm"),
        test_r2_by_layer=(0.2, 0.7),
        validation_r2=(0.9, 0.8),
    )
    assert (chosen.layer, chosen.test_r2) == ("layer_0", 0.2)  # chosen on validation R², not test
    assert (tiny_probe(targets, targets).layer, tiny_probe(targets, targets).test_r2) == (
        "layer_0",
        0.0,
    )
    nonlinear = tiny_probe(targets, targets, kind="nonlinear", test_strings=[4, 4, 9])
    assert (
        nonlinear.weights is None
        and nonlinear.intercepts is None
        and nonlinear.string_counts == (0, 0, 2)
    )
    save(
        "layer_fade",
        "llada-base",
        "uniform_strings",
        root=tmp_path,
        affine=probe,
        nonlinear=nonlinear,
    )
    loaded = load("layer_fade", "llada-base", "uniform_strings", root=tmp_path)
    assert (
        np.array_equal(loaded["affine"].test_r2_by_layer, [0.1, 0.9, 0.8])
        and loaded["nonlinear"].kind == "nonlinear"
    )


def test_png_size(tmp_path):
    path = tmp_path / "two_dots_high.png"
    style.figure(1.0).savefig(path, dpi=2)  # 6.0 by 1.0 inches at 2 dots per inch
    assert png_size(path) == (12, 2)
    (tmp_path / "text.png").write_text("not an image")
    with pytest.raises(AssertionError):
        png_size(tmp_path / "text.png")
