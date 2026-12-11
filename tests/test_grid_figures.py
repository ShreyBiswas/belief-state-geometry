import os
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import llada_grid
import small_model_grid
import style
import theory_grid
from belief_state_geometry.results import save
from tests.tiny_results import png_size, save_grid, tiny_probe

ROOT = Path(__file__).resolve().parents[1]
COUNTS = (1, 2, 4, 8, 16, 32, 58)
SHARES = (1.0, 0.875, 0.625, 0.375, 0.0)
READOUT_SCRIPTS = [
    (small_model_grid, "small-masked", "small_model_grid"),
    (llada_grid, "llada-base", "llada_grid"),
]


@pytest.fixture(scope="module")
def saved(tmp_path_factory):
    """A whole hand-made grid of each model, saved once: (the results folder, {model: probes})."""
    root = tmp_path_factory.mktemp("results")
    return root, {
        model: save_grid(root, model, COUNTS, SHARES) for model in ("small-masked", "llada-base")
    }


def drawn_panels(figure, counts, shares):
    """{(count, share): axes}, each panel found by its place in the figure's grid."""
    return {
        (counts[spec.colspan.start], shares[spec.rowspan.start]): axes
        for axes in figure.axes
        for spec in [axes.get_subplotspec()]
    }


def notes(panels):
    """The text under each panel that has one."""
    return {
        cell: [text.get_text() for text in axes.texts]
        for cell, axes in panels.items()
        if axes.texts
    }


def test_the_theory_grid_draws_each_cell_s_exact_beliefs_in_its_own_place(saved):
    root, probes = saved
    figure = theory_grid.draw(root)
    panels = drawn_panels(figure, COUNTS, SHARES)
    assert len(figure.axes) == 35 and set(panels) == set(probes["small-masked"])
    for cell, axes in panels.items():
        targets = probes["small-masked"][cell].test_targets
        (points,) = axes.collections
        np.testing.assert_array_equal(points.get_offsets(), style.simplex_xy(targets))
        np.testing.assert_allclose(
            points.get_facecolors()[:, :3], style.belief_colours(targets), rtol=0, atol=1e-12
        )
    # 2 + c % 4 rows in cell c: 9 cells of 2, 9 of 3, 9 of 4 and 8 of 5
    assert sum(len(axes.collections[0].get_offsets()) for axes in figure.axes) == 121
    assert notes(panels) == {(1, 1.0): ["= next-token prediction"], (1, 0.0): ["≈ fully two-sided"]}
    assert "exact beliefs — symbols hidden (of 64) →" in [text.get_text() for text in figure.texts]


def test_a_note_whose_cell_is_not_in_the_grid_is_not_drawn(tmp_path):
    save_grid(tmp_path, "small-masked", (1, 58), (1.0, 0.375), length=32)
    figure = theory_grid.draw(tmp_path)
    assert notes(drawn_panels(figure, (1, 58), (1.0, 0.375))) == {
        (1, 1.0): ["= next-token prediction"]
    }
    # the length saved, not one typed in
    assert "exact beliefs — symbols hidden (of 32) →" in [text.get_text() for text in figure.texts]


@pytest.mark.parametrize(("script", "model", "name"), READOUT_SCRIPTS)
def test_a_grid_of_read_outs_coloured_by_the_exact_belief_of_each_row(saved, script, model, name):
    root, probes = saved
    figure = script.draw(root)
    panels = drawn_panels(figure, COUNTS, SHARES)
    assert len(figure.axes) == 35 and set(panels) == set(probes[model])
    for c, cell in enumerate((count, share) for count in COUNTS for share in SHARES):
        probe, axes = probes[model][cell], panels[cell]
        (points,) = axes.collections
        offsets = points.get_offsets()
        np.testing.assert_array_equal(offsets, style.simplex_xy(probe.test_readouts))
        assert offsets[0, 1] < 0  # the read-out below 0 stays outside the triangle
        np.testing.assert_allclose(
            points.get_facecolors()[:, :3],
            style.belief_colours(probe.test_targets),
            rtol=0,
            atol=1e-12,
        )
        # the cell's own test R²
        assert [text.get_text() for text in axes.texts] == [f"R² {0.5 + c / 100:.3f}"]
    assert f"read-outs of {model} — symbols hidden (of 64) →" in [
        text.get_text() for text in figure.texts
    ]


@pytest.mark.parametrize(("script", "model", "name"), READOUT_SCRIPTS)
def test_a_negative_r2_under_a_panel_has_the_minus_sign_of_the_tables(
    tmp_path, script, model, name
):
    targets = [[0.6, 0.3, 0.1], [0.2, 0.2, 0.6]]
    probe = tiny_probe(targets, targets, test_r2_by_layer=(0.99, -0.0123), validation_r2=(0.1, 0.9))
    settings = {"counts": [1], "shares": [1.0], "length": 64}
    cell = {"probe": probe, "count": 1, "share": 1.0}
    save("masking_grid", model, "hidden_1_share_1.0", root=tmp_path, settings=settings, **cell)
    (axes,) = script.draw(tmp_path).axes
    assert [text.get_text() for text in axes.texts] == ["R² −0.012"]  # U+2212, not a hyphen


@pytest.mark.parametrize(("script", "model", "name"), READOUT_SCRIPTS)
def test_a_grid_of_read_outs_is_written_at_its_printed_size(
    saved, tmp_path, capsys, script, model, name
):
    root, _ = saved
    path = script.main(["--results", str(root), "--out", str(tmp_path / "out")])
    assert path == tmp_path / "out" / f"{name}.png"
    assert capsys.readouterr().out == f"{path}\n"
    assert png_size(path) == (1800, 1350)


def test_the_theory_grid_runs_as_a_program_from_another_folder(saved, tmp_path):
    root, _ = saved
    # the folder on the path stands in for the editable install; figures/ is not on it
    environment = os.environ | {"PYTHONPATH": str(ROOT)}
    command = [
        sys.executable,
        "-W",
        "error",
        str(ROOT / "figures" / "theory_grid.py"),
        "--results",
        str(root),
        "--out",
        "drawn",
    ]
    finished = subprocess.run(
        command, cwd=tmp_path, env=environment, capture_output=True, text=True, timeout=60
    )
    assert finished.returncode == 0, finished.stderr
    assert (finished.stdout, finished.stderr) == ("drawn/theory_grid.png\n", "")
    assert png_size(tmp_path / "drawn" / "theory_grid.png") == (1800, 1350)


def test_the_llada_grid_before_the_gpu_run(tmp_path, capsys):
    with pytest.raises(SystemExit) as refused:
        llada_grid.main(["--results", str(tmp_path / "results"), "--out", str(tmp_path / "out")])
    results = tmp_path / "results"
    assert refused.value.code == (
        f"the results folder {results} does not exist, so none of the results this script needs"
        " is saved:\n"
        "  masking_grid / llada-base\n"
        "Run first:\n"
        f"  BELIEF_STATE_GEOMETRY_RESULTS={shlex.quote(str(results))}"
        " python experiments/masking_grid.py llada-base"
    )
    assert not (tmp_path / "out").exists() and capsys.readouterr().out == ""


@pytest.mark.parametrize("script", [theory_grid, small_model_grid])
def test_a_grid_with_missing_cells_is_not_drawn(tmp_path, capsys, script):
    save_grid(
        tmp_path / "results", "small-masked", (1, 16), (1.0, 0.375), skip={(16, 1.0), (1, 0.375)}
    )
    with pytest.raises(SystemExit) as refused:
        script.main(["--results", str(tmp_path / "results"), "--out", str(tmp_path / "out")])
    # every missing cell, in the order of the grid, though hidden_16 sorts before hidden_1
    results = tmp_path / "results"
    assert refused.value.code == (
        f"2 of the results this script needs are not saved in {results}:\n"
        "  masking_grid / small-masked / hidden_1_share_0.375\n"
        "  masking_grid / small-masked / hidden_16_share_1.0\n"
        "Run first:\n"
        f"  BELIEF_STATE_GEOMETRY_RESULTS={shlex.quote(str(results))}"
        " python experiments/masking_grid.py small-masked"
    )
    assert not (tmp_path / "out").exists() and capsys.readouterr().out == ""
