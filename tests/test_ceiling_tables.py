import shlex

import pytest

import ceiling_tables
from belief_state_geometry.results import save
from belief_state_geometry.statistics import Excess
from tests.tiny_results import tiny_probe

SETTINGS = {
    "strings": 40,
    "whole_strings": 10,
    "length": 64,
    "string_seed": 0,
    "hidden_seed": 1,
    "split_seed": 2,
}
LAYERS = ("layer_0", "layer_1", "final_norm")
TARGETS = [[0.5, 0.3, 0.2], [0.2, 0.3, 0.5]]
WHOLE, ONE = "the belief given the whole string", "the belief at one hidden symbol"
# Hand-made: per condition and model, the chosen layer, the test R² there, the excess, and the
# row the table should hold. The excess is never the difference of the two R² columns.
CELLS = {
    ("nothing_hidden", "small-next-token"): (
        "final_norm",
        0.811234,
        Excess(0.004321, 0.000222, 9, 0.815678),
        "0.8112",
        "0.8157",
        "+0.0043 ± 0.0002",
    ),
    ("nothing_hidden", "small-next-token-seed-1"): (
        "final_norm",
        0.809876,
        Excess(0.005012, 0.000287, 9, 0.815678),
        "0.8099",
        "0.8157",
        "+0.0050 ± 0.0003",
    ),
    ("nothing_hidden", "small-masked"): (
        "layer_1",
        0.943219,
        Excess(-0.052468, 0.000911, 9, 0.817654),
        "0.9432",
        "0.8177",
        "−0.0525 ± 0.0009",
    ),
    ("nothing_hidden", "small-masked-seed-1"): (
        "final_norm",
        0.941002,
        Excess(-0.050123, 0.000876, 9, 0.817654),
        "0.9410",
        "0.8177",
        "−0.0501 ± 0.0009",
    ),
    ("nothing_hidden", "small-masked-untrained"): (
        "layer_0",
        0.611111,
        Excess(0.090909, 0.001234, 9, 0.817654),
        "0.6111",
        "0.8177",
        "+0.0909 ± 0.0012",
    ),
    ("nothing_hidden", "small-masked-untrained-seed-1"): (
        "layer_1",
        0.598765,
        Excess(0.093456, 0.001345, 9, 0.817654),
        "0.5988",
        "0.8177",
        "+0.0935 ± 0.0013",
    ),
    ("one_hidden", "small-next-token"): (
        "final_norm",
        0.701234,
        Excess(0.003456, 0.000412, 7, 0.704567),
        "0.7012",
        "0.7046",
        "+0.0035 ± 0.0004",
    ),
    ("one_hidden", "small-next-token-seed-1"): (
        "layer_1",
        0.699871,
        Excess(0.003987, 0.000398, 7, 0.704567),
        "0.6999",
        "0.7046",
        "+0.0040 ± 0.0004",
    ),
    ("one_hidden", "small-masked"): (
        "final_norm",
        0.987654,
        Excess(-0.110987, 0.002345, 7, 0.704567),
        "0.9877",
        "0.7046",
        "−0.1110 ± 0.0023",
    ),
    ("one_hidden", "small-masked-seed-1"): (
        "final_norm",
        0.985432,
        Excess(-0.108765, 0.002298, 7, 0.704567),
        "0.9854",
        "0.7046",
        "−0.1088 ± 0.0023",
    ),
    ("one_hidden", "small-masked-untrained"): (
        "layer_1",
        -0.012345,
        Excess(0.301234, 0.004567, 7, 0.704567),
        "−0.0123",
        "0.7046",
        "+0.3012 ± 0.0046",
    ),
    ("one_hidden", "small-masked-untrained-seed-1"): (
        "layer_0",
        0.004321,
        Excess(0.298765, 0.004432, 7, 0.704567),
        "0.0043",
        "0.7046",
        "+0.2988 ± 0.0044",
    ),
}
FULL = [
    ((WHOLE if condition == "nothing_hidden" else ONE), model, cell[0], *cell[3:])
    for (condition, model), cell in CELLS.items()
]
SHORT = [row for row in FULL if row[1] in ("small-next-token", "small-masked")]


def save_cells(root, models=None):
    for (condition, model), (layer, r2, excess, *_) in CELLS.items():
        if models is None or model in models:
            # every other layer reads 0.9999, above the chosen one: the table quotes the chosen one
            by_layer = [r2 if name == layer else 0.9999 for name in LAYERS]
            # the validation curve differs from the test curve, so quoting the wrong one fails
            validation = [value - 0.01 for value in by_layer]
            probe = tiny_probe(
                TARGETS,
                TARGETS,
                layers=LAYERS,
                test_r2_by_layer=by_layer,
                validation_r2=validation,
                layer=layer,
            )
            save(
                "past_only_ceiling",
                model,
                condition,
                root=root,
                settings=SETTINGS,
                probe=probe,
                excess=excess,
            )


def cells(line, separator):
    """The cells of one line of a Markdown table (separator "|") or of a LaTeX one (" & ")."""
    if separator == "|":
        return tuple(cell.strip() for cell in line.strip().strip("|").split("|"))
    return tuple(line.removesuffix(r" \\").split(" & "))


def test_the_rows_quote_each_read_out_at_its_chosen_layer(tmp_path):
    save_cells(tmp_path)
    assert ceiling_tables.rows(tmp_path) == FULL
    assert ceiling_tables.rows(tmp_path, ceiling_tables.SHORT_TABLE) == SHORT


def test_main_writes_both_tables_from_one_set_of_rows(tmp_path, capsys):
    save_cells(tmp_path)
    out = tmp_path / "tables"
    paths = ceiling_tables.main(["--results", str(tmp_path), "--out", str(out)])
    names = [
        "ceiling_table.md",
        "ceiling_table.tex",
        "ceiling_table_full.md",
        "ceiling_table_full.tex",
    ]
    assert paths == [out / name for name in names]
    assert capsys.readouterr().out == "".join(f"{path}\n" for path in paths)
    for name, rows in (("ceiling_table", SHORT), ("ceiling_table_full", FULL)):
        markdown = (out / f"{name}.md").read_text().splitlines()
        assert cells(markdown[0], "|") == ceiling_tables.HEADER
        assert [cells(line, "|") for line in markdown[2:]] == rows
        latex = (out / f"{name}.tex").read_text().splitlines()
        body = latex[latex.index(r"\midrule") + 1 : latex.index(r"\bottomrule")]
        assert len(body) == len(rows)
    latex = (out / "ceiling_table_full.tex").read_text().splitlines()
    assert cells(latex[2], " & ") == (
        "target",
        "model",
        "layer",
        "read-out R$^2$",
        "ceiling R$^2$",
        r"excess $\pm$ standard error",
    )
    # the masked untrained model at one hidden symbol: a minus, an underscore and a "±" in LaTeX
    assert cells(latex[14], " & ") == (
        ONE,
        "small-masked-untrained",
        r"layer\_1",
        "$-$0.0123",
        "0.7046",
        r"+0.3012 $\pm$ 0.0046",
    )


def test_with_the_default_models_only_it_stops_and_names_the_rest(tmp_path):
    # the two models past_only_ceiling.py runs when it is named no model
    save_cells(tmp_path, models=("small-next-token", "small-masked"))
    out = tmp_path / "tables"
    with pytest.raises(SystemExit) as stopped:
        ceiling_tables.main(["--results", str(tmp_path), "--out", str(out)])
    lines = str(stopped.value).splitlines()
    others = [
        "small-next-token-seed-1",
        "small-masked-seed-1",
        "small-masked-untrained",
        "small-masked-untrained-seed-1",
    ]
    # a table script is a script, not a figure
    assert lines[0] == f"8 of the results this script needs are not saved in {tmp_path}:"
    assert lines[1:9] == [
        f"  past_only_ceiling / {model} / {condition}"
        for condition in ("nothing_hidden", "one_hidden")
        for model in others
    ]
    assert lines[-1] == (
        f"  BELIEF_STATE_GEOMETRY_RESULTS={shlex.quote(str(tmp_path))}"
        " python experiments/past_only_ceiling.py " + " ".join(others)
    )
    assert not out.exists()


def test_results_saved_with_other_settings_are_not_put_in_one_table(tmp_path):
    save_cells(tmp_path)
    probe = tiny_probe(TARGETS, TARGETS, layers=LAYERS)
    save(
        "past_only_ceiling",
        "small-masked-seed-1",
        "one_hidden",
        root=tmp_path,
        settings=SETTINGS | {"strings": 41},
        replace=True,
        probe=probe,
        excess=Excess(0.0, 0.1, 7, 0.5),
    )
    out = tmp_path / "tables"
    with pytest.raises(SystemExit) as stopped:
        ceiling_tables.main(["--results", str(tmp_path), "--out", str(out)])
    lines = str(stopped.value).splitlines()
    assert lines[0].startswith(
        "results of experiments/past_only_ceiling.py saved with different settings"
    )
    assert lines[1].startswith("  small-next-token / nothing_hidden: ") and "41" not in lines[1]
    assert lines[2].startswith("  small-masked-seed-1 / one_hidden: ") and "41" in lines[2]
    assert not out.exists()
