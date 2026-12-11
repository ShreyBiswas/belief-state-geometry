import runpy
import sys

import numpy as np
import pytest

from belief_state_geometry.beliefs import two_sided_beliefs
from belief_state_geometry.masking import hide_terminal_share
from belief_state_geometry.processes import mess3, uniform_strings
from belief_state_geometry.results import EXACT, load, save
from belief_state_geometry.theory import run_law_beliefs, two_anchor_beliefs
from tests.scripts import EXPERIMENTS, load_script

SCRIPT = EXPERIMENTS / "law_checks.py"
CELL = 4  # strings per cell in these tests
SETTINGS = {
    "strings": CELL,
    "length": 64,
    "counts": [1, 2, 4, 8, 16, 32, 58],
    "shares": [1.0, 0.875, 0.625, 0.375, 0.0],
    "string_seed": 0,
    "hidden_seed": 1,
    "tolerance": 1e-12,
}
CONDITIONS = {"run_law", "run_law_uniform", "two_anchor_law", "spectrum", "worked_example"}
# The worked example's exact beliefs at its hidden symbols 2, 4 and 6, one row each.
TWO_SIDED = [
    [0.5078042750511934, 0.44660871450232037, 0.0455870104464861],
    [0.09778556804172457, 0.8335003617668129, 0.06871407019146263],
    [0.07296105884814036, 0.5966465059827306, 0.3303924351691289],
]
PAST_ONLY = [
    [0.8784720289451712, 0.06076398552741443, 0.060763985527414424],
    [0.38027879207577076, 0.5275816505249674, 0.09213955739926184],
    [0.1015806313972689, 0.8306859817488097, 0.06773338685392148],
]
NEXT_SYMBOL = [
    [0.7558158224325078, 0.1220920887837462, 0.1220920887837462],
    [0.36971606385872235, 0.48387577915684976, 0.14640815698442794],
    [0.1537249893328834, 0.7187816358553275, 0.12749337481178916],
]
SYMBOL_POSTERIORS = [
    [0.46854831316467505, 0.4211217537392983, 0.11032993309602675],
    [0.15078381523233653, 0.7209627803692799, 0.12825340439838354],
    [0.1315448206073088, 0.5374010421366163, 0.3310541372560749],
]


def close(actual, expected, tolerance=1e-15):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=tolerance)


def test_the_laws_agree_with_exact_inference(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BELIEF_STATE_GEOMETRY_RESULTS", str(tmp_path))
    load_script("law_checks").run(strings_per_cell=CELL)
    printed = capsys.readouterr().out.splitlines()
    laws = printed[:6]
    assert all(line.endswith(" agree") for line in laws)
    assert all("35 cells, 9,100 belief rows" in line for line in laws)  # 35 x 4 strings x 65 rows
    assert [line.startswith("two-anchor law") for line in laws] == [False] * 4 + [True] * 2
    assert "worked example, mess3: 0 0 ? 1 ? 1 ? 2" in printed
    # a multiplier, named apart from the slope of a log distance that readouts.py prints
    assert "contraction factor of mess3: 0.85" in printed
    assert (
        "  symbol 2: two-sided (0.5078, 0.4466, 0.0456), past-only (0.8785, 0.0608, 0.0608)"
        in printed
    )

    saved = load("law_checks", EXACT)
    assert set(saved) == CONDITIONS
    for result in saved.values():
        assert result["settings"] == SETTINGS
        assert (
            result["provenance"]["model"] == EXACT and result["provenance"]["model_entry"] is None
        )
    run_law, uniform, two_anchor = (
        saved[name] for name in ("run_law", "run_law_uniform", "two_anchor_law")
    )
    assert run_law["processes"] == ["mess3", "zero_one_random", "random_random_xor"]
    assert two_anchor["sources"] == ["process_strings", "uniform_strings"]
    for result, shape in ((run_law, (3, 7, 5)), (uniform, (7, 5)), (two_anchor, (2, 7, 5))):
        assert (result["counts"], result["shares"]) == (SETTINGS["counts"], SETTINGS["shares"])
        assert (
            result["largest_difference"].shape == shape
            and result["largest_difference"].dtype == np.float64
        )
        assert result["largest_difference"].max() <= 1e-12

    # one cell of two grids, recomputed: count 8 (row 3) at share 0.625 (column 2) on mess3
    # strings, and count 58 (row 6) at share 0.375 (column 3) on uniform strings
    process = mess3()
    strings = process.sample(CELL, 64, seed=0)
    hidden = hide_terminal_share(strings, 8, 0.625, seed=(1, 8, 2))
    difference = np.abs(
        run_law_beliefs(process, strings, hidden) - two_sided_beliefs(process, strings, hidden)
    ).max()
    assert run_law["largest_difference"][0, 3, 2] == difference  # the same expression, again
    strings = uniform_strings(CELL, 64, 3, seed=0)
    hidden = hide_terminal_share(strings, 58, 0.375, seed=(1, 58, 3))
    difference = np.abs(
        two_anchor_beliefs(process, strings, hidden) - two_sided_beliefs(process, strings, hidden)
    ).max()
    assert two_anchor["largest_difference"][1, 6, 3] == difference

    spectrum = saved["spectrum"]
    assert spectrum["mess3"].dtype == np.complex128
    close(spectrum["mess3"], [0.85, 0.85], 1e-12)
    close(np.abs(spectrum["zero_one_random"]), [1.0, 1.0], 1e-12)  # a rotation by a third of a turn
    assert spectrum["random_random_xor"].shape == (4,)
    close(spectrum["contraction"], 0.85, 1e-12)

    example = saved["worked_example"]
    assert example["strings"].dtype == np.int8 and example["strings"].tolist() == [
        [0, 0, 0, 1, 1, 1, 2, 2]
    ]
    assert example["hidden"].dtype == np.bool_ and np.flatnonzero(
        example["hidden"][0]
    ).tolist() == [2, 4, 6]
    assert example["symbols"].dtype == np.int64 and example["symbols"].tolist() == [2, 4, 6]
    close(example["two_sided"], TWO_SIDED)
    close(example["past_only"], PAST_ONLY)
    close(example["next_symbol"], NEXT_SYMBOL)
    close(example["symbol_posteriors"], SYMBOL_POSTERIORS)
    close(example["run_law"], TWO_SIDED)
    close(example["two_anchor"], TWO_SIDED)


def test_a_law_that_disagrees_is_reported_and_the_run_exits_with_status_1(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("BELIEF_STATE_GEOMETRY_RESULTS", str(tmp_path))
    script = load_script("law_checks")

    def run_law_lost_on_random_random_xor(process, strings, hidden, at=None):
        beliefs = run_law_beliefs(process, strings, hidden, at=at)
        return beliefs * np.nan if process.name == "random_random_xor" else beliefs

    def two_anchor_off_by_1e_11(process, strings, hidden, at=None):
        return two_anchor_beliefs(process, strings, hidden, at=at) + 1e-11

    monkeypatch.setattr(script, "run_law_beliefs", run_law_lost_on_random_random_xor)
    monkeypatch.setattr(script, "two_anchor_beliefs", two_anchor_off_by_1e_11)
    with pytest.raises(SystemExit) as exit_info:
        script.run(strings_per_cell=CELL)
    assert exit_info.value.code == 1
    laws = capsys.readouterr().out.splitlines()[:6]
    # a NaN is a disagreement too: it compares false with the tolerance
    assert [line.rsplit(" ", 1)[1] for line in laws] == [
        "agree",
        "agree",
        "DISAGREE",
        "agree",
        "DISAGREE",
        "DISAGREE",
    ]
    saved = load("law_checks", EXACT)
    assert set(saved) == CONDITIONS  # every result is saved before the exit
    assert np.isnan(saved["run_law"]["largest_difference"][2]).all()
    assert (saved["two_anchor_law"]["largest_difference"] > 1e-12).all()


def test_a_result_saved_with_other_settings_stops_the_run_before_anything_is_computed(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("BELIEF_STATE_GEOMETRY_RESULTS", str(tmp_path))
    save("law_checks", EXACT, "worked_example", settings={"strings": 400})
    with pytest.raises(ValueError, match="settings"):
        load_script("law_checks").run(strings_per_cell=CELL)
    assert capsys.readouterr().out == ""
    assert set(load("law_checks", EXACT)) == {"worked_example"}


def test_the_script_takes_no_arguments(tmp_path, monkeypatch):
    monkeypatch.setenv("BELIEF_STATE_GEOMETRY_RESULTS", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["law_checks.py", "small-masked"])
    with pytest.raises(SystemExit, match="no arguments"):
        runpy.run_path(str(SCRIPT), run_name="__main__")
