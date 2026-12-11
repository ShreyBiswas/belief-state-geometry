import dataclasses

import numpy as np
import pytest

from belief_state_geometry import models
from belief_state_geometry.beliefs import hidden_positions, two_sided_beliefs
from belief_state_geometry.masking import hide_terminal_share
from belief_state_geometry.models import MODELS
from belief_state_geometry.processes import mess3, uniform_strings
from belief_state_geometry.results import load
from belief_state_geometry.statistics import (
    attenuation,
    grid_summary,
    off_simplex,
    single_layer_cost,
)
from tests.scripts import load_script, recording

# share 0.875 is left out: at 400 strings with one hidden symbol its test rows sit where the
# training rows barely reach, and its shuffled control can fall far below 0
SIZES = {"strings": {1: 400, 58: 40}, "counts": (1, 58), "shares": (1.0, 0.625, 0.0)}
SETTINGS = {
    "strings": {"1": 400, "58": 40},
    "counts": [1, 58],
    "shares": [1.0, 0.625, 0.0],
    "length": 64,
}
SETTINGS |= {"string_seed": 0, "hidden_seed": 1, "split_seed": 2, "shuffle_seed": 3, "draws": 5}
# cell: count, share, and the share's column in SIZES["shares"]
CELLS = {
    "hidden_1_share_1.0": (1, 1.0, 0),
    "hidden_1_share_0.625": (1, 0.625, 1),
    "hidden_1_share_0.0": (1, 0.0, 2),
    "hidden_58_share_1.0": (58, 1.0, 0),
    "hidden_58_share_0.625": (58, 0.625, 1),
    "hidden_58_share_0.0": (58, 0.0, 2),
}
ONE_CELL = {"strings": {58: 40}, "counts": (58,), "shares": (0.0,)}


def summary_of(saved, cells):
    """The grid_summary of the saved cells, in the order given."""
    return grid_summary(
        [saved[cell]["probe"] for cell in cells],
        [saved[cell]["shuffled"] for cell in cells],
        mess3().start,
    )


def check_summary(line, summary):
    """The summary line names the cells, the range of test R², the largest shuffled R² and the
    validation-test gap, each at the digits printed."""
    assert line.startswith("small-masked ") and f" {summary.cells} cells: " in line
    assert f"test R² {summary.r2_low:.4f} to {summary.r2_high:.4f}" in line
    assert f"shuffled at most {summary.shuffled_high:+.4f}" in line
    assert f"median {summary.gap_median:.4f}, largest {summary.gap_high:.4f}" in line


def test_every_cell_is_sized_for_a_probe_and_the_defaults_are_models_the_grid_takes():
    script = load_script("masking_grid")
    # at least about 35,000 read positions in every cell: one per hidden symbol
    assert all(count * script.STRINGS[count] >= 34_000 for count in script.COUNTS)
    for name in script.DEFAULT_MODELS:
        entry = MODELS[name]
        assert entry.attention == "bidirectional"
        assert entry.process is None or entry.process().name == "mess3"


def test_the_grid_end_to_end(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BELIEF_STATE_GEOMETRY_RESULTS", str(tmp_path))
    load_script("masking_grid").run(models=["small-masked"], **SIZES)
    printed = capsys.readouterr().out.splitlines()
    saved = load("masking_grid", "small-masked")
    assert set(saved) == set(CELLS)  # the cells are the only conditions saved
    pool = uniform_strings(400, 64, 3, seed=0)
    for cell, (count, share, column) in CELLS.items():
        result = saved[cell]
        probe = result["probe"]
        assert (result["count"], result["share"], result["dropped"]) == (count, share, 0)
        assert result["settings"] == SETTINGS and set(result["seconds"]) == {"forward", "probes"}
        # the strings of a row are the first of one pool, and each cell draws its own mask
        inputs = pool[: SIZES["strings"][count]]
        hidden = hide_terminal_share(inputs, count, share, seed=(1, count, column))
        targets = two_sided_beliefs(mess3(), inputs, hidden, at=hidden_positions(hidden))
        assert np.array_equal(probe.at_test_rows(targets), probe.test_targets)
        assert result["attenuation"] == attenuation(probe, mess3().start)
        assert result["off_simplex"] == off_simplex(probe)
        assert probe.test_r2 > 0.9  # 0.936 to 0.995 at these sizes
        assert result["shuffled"].shape == (5,) and result["shuffled"].max() < 0.1
        assert 0.85 < result["attenuation"] < 1.1  # 0.93 to 1.02 at these sizes
    cell_lines = [
        line for line in printed if line.startswith("small-masked ") and " share " in line
    ]
    assert len(cell_lines) == len(CELLS) and len(printed) == len(CELLS) + 2
    # after the last cell, the summary of the grid, read from the saved cells
    check_summary(printed[-2], summary_of(saved, CELLS))
    cost = single_layer_cost([saved[cell]["probe"] for cell in CELLS])
    assert (
        printed[-1].startswith("small-masked ")
        and f"one layer for every cell: {cost.layer}," in printed[-1]
    )


@pytest.mark.parametrize(
    ("name", "reason"),
    [
        pytest.param("small-next-token", "causal", id="causal"),
        pytest.param("small-masked-zero-one-random", "zero_one_random", id="another-process"),
    ],
)
def test_a_model_the_grid_cannot_take_stops_the_run_before_any_model_is_loaded(
    tmp_path, monkeypatch, capsys, name, reason
):
    monkeypatch.setenv("BELIEF_STATE_GEOMETRY_RESULTS", str(tmp_path))
    loaded = []
    monkeypatch.setattr(models, "load_model", loaded.append)
    with pytest.raises(SystemExit) as stopped:  # named second, after a model the grid takes
        load_script("masking_grid").run(models=["small-masked", name], **ONE_CELL)
    assert name in str(stopped.value) and reason in str(stopped.value)
    assert loaded == [] and capsys.readouterr().out == "" and not any(tmp_path.iterdir())


def test_a_bidirectional_model_of_no_process_is_taken(tmp_path, monkeypatch):
    monkeypatch.setenv("BELIEF_STATE_GEOMETRY_RESULTS", str(tmp_path))
    # the weights of small-masked, entered as a model trained on no process
    monkeypatch.setitem(
        MODELS,
        "stand-in",
        dataclasses.replace(MODELS["small-masked"], name="stand-in", process=None),
    )
    load_script("masking_grid").run(models=["stand-in", "small-masked"], **ONE_CELL)
    stand_in = load("masking_grid", "stand-in", "hidden_58_share_0.0")["probe"]
    masked = load("masking_grid", "small-masked", "hidden_58_share_0.0")["probe"]
    # the same strings and masks
    assert np.array_equal(stand_in.test_readouts, masked.test_readouts)


def test_skip_saved_reads_only_the_cells_not_saved(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BELIEF_STATE_GEOMETRY_RESULTS", str(tmp_path))
    script, sizes = (
        load_script("masking_grid"),
        {"strings": {58: 40}, "counts": (58,), "shares": (1.0, 0.0)},
    )
    script.run(models=["small-masked"], **sizes)
    folder = tmp_path / "masking_grid" / "small-masked"
    kept = (folder / "hidden_58_share_1.0" / "result.json").read_bytes()
    # as a killed save leaves it: not saved
    (folder / "hidden_58_share_0.0" / "result.json").unlink()
    capsys.readouterr()
    loaded = recording(monkeypatch)
    script.run(models=["small-masked"], **sizes, skip_saved=True)
    printed = capsys.readouterr().out.splitlines()
    assert loaded == ["small-masked"] and len(printed) == 3
    # the cell not saved is read again, and the summary and the single-layer cost are taken from
    # both cells
    summary = summary_of(
        load("masking_grid", "small-masked"), ["hidden_58_share_1.0", "hidden_58_share_0.0"]
    )
    assert "share 0.000" in printed[0] and "one layer for every cell" in printed[2]
    check_summary(printed[1], summary)
    assert (folder / "hidden_58_share_1.0" / "result.json").read_bytes() == kept
    script.run(models=["small-masked"], **sizes, skip_saved=True)
    printed = capsys.readouterr().out.splitlines()
    assert loaded == ["small-masked"]  # nothing is loaded a second time
    assert printed[0] == "small-masked: every cell is saved with these settings; not loaded"
    # every cell skipped as saved: the summary is still printed, from the saved cells
    assert len(printed) == 3 and "one layer for every cell" in printed[2]
    check_summary(printed[1], summary)


def test_a_run_with_other_sizes_stops_before_any_model_is_loaded(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BELIEF_STATE_GEOMETRY_RESULTS", str(tmp_path))
    script = load_script("masking_grid")
    script.run(models=["small-masked"], **ONE_CELL)
    capsys.readouterr()
    loaded = []
    monkeypatch.setattr(models, "load_model", loaded.append)
    for skip_saved in (False, True):
        with pytest.raises(ValueError, match="replace=True") as refused:
            script.run(
                models=["small-masked"],
                strings={58: 30},
                counts=(58,),
                shares=(0.0,),
                skip_saved=skip_saved,
            )
        assert "{'58': 40}" in str(refused.value) and "{'58': 30}" in str(refused.value)
    assert loaded == [] and capsys.readouterr().out == ""


def test_empty_rows_or_columns_and_sizes_below_1_stop_the_run_before_any_model_is_loaded(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("BELIEF_STATE_GEOMETRY_RESULTS", str(tmp_path))
    script, loaded = load_script("masking_grid"), []
    monkeypatch.setattr(models, "load_model", loaded.append)
    for sizes, message in (
        ({"strings": {58: 40}, "counts": (), "shares": (0.0,)}, "counts must hold at least one"),
        ({"strings": {58: 40}, "counts": (58,), "shares": ()}, "shares must hold at least one"),
        ({"strings": {58: 0}, "counts": (58,), "shares": (0.0,)}, "strings must be at least 1"),
        ({"strings": {0: 40}, "counts": (0,), "shares": (0.0,)}, "count must be at least 1"),
    ):
        with pytest.raises(ValueError, match=message):
            script.run(models=["small-masked"], **sizes)
    assert loaded == [] and capsys.readouterr().out == "" and not any(tmp_path.iterdir())


def test_sizes_the_grid_cannot_take_stop_the_run_before_any_model_is_loaded(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("BELIEF_STATE_GEOMETRY_RESULTS", str(tmp_path))
    script, loaded = load_script("masking_grid"), []
    monkeypatch.setattr(models, "load_model", loaded.append)
    # 63 hidden symbols of 64 leave no room for a run inside the string beside the last one
    with pytest.raises(ValueError, match="needs count <= 62"):
        script.run(
            models=["small-masked"], strings={58: 40, 63: 40}, counts=(58, 63), shares=(1.0, 0.625)
        )
    with pytest.raises(ValueError, match="no number of strings for the count 32"):
        script.run(models=["small-masked"], strings={58: 40}, counts=(58, 32), shares=(0.0,))
    assert loaded == [] and capsys.readouterr().out == "" and not any(tmp_path.iterdir())
