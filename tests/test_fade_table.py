import shlex

import pytest

import fade_table
from belief_state_geometry.results import save
from tests.tiny_results import tiny_probe

LAYERS = ("layer_0", "layer_7", "final_norm")
TARGETS = [[0.5, 0.3, 0.2], [0.2, 0.3, 0.5], [0.3, 0.4, 0.3]]
SETTINGS = {
    "strings": 40,
    "hidden": 32,
    "length": 64,
    "string_seed": 0,
    "hidden_seed": 1,
    "split_seed": 2,
    "nonlinear_steps": 5,
}
# hand-made test R² by layer and chosen layer of each read-out, by source
CURVES = {
    "uniform_strings": {
        "affine": ((-0.0001, 0.97, 0.82), "layer_7"),
        "log_coordinate": ((-0.0008, 0.99, 0.91), "layer_7"),
        # chosen at another layer than the affine one
        "nonlinear": ((0.95, 0.99, 0.92), "layer_0"),
    },
    # here the affine read-out does not fall: it chose the last layer
    "process_strings": {
        "affine": ((0.0012, 0.9801, 0.9843), "final_norm"),
        "log_coordinate": ((0.0021, 0.9911, 0.9637), "layer_7"),
        "nonlinear": ((0.0033, 0.9888, 0.9702), "layer_7"),
    },
}


def save_sources(root, settings=SETTINGS):
    for source, kinds in CURVES.items():
        # each validation curve differs from its test curve, so quoting the wrong one fails
        probes = {
            key: tiny_probe(
                TARGETS,
                TARGETS,
                layers=LAYERS,
                test_r2_by_layer=curve,
                validation_r2=[value - 0.01 for value in curve],
                layer=layer,
                kind=key.replace("_", "-"),
            )
            for key, (curve, layer) in kinds.items()
        }
        save("layer_fade", "llada-base", source, root=root, settings=settings, **probes)


def test_the_rows(tmp_path):
    save_sources(tmp_path)
    assert fade_table.rows(tmp_path) == [
        # 1 - (0.99 - 0.91) / (0.97 - 0.82) = 1 - 0.08 / 0.15 = 7/15 = 0.4667
        ("uniform strings", "affine", "layer_7", "0.9700", "0.8200", ""),
        ("uniform strings", "log-coordinate", "layer_7", "0.9900", "0.9100", "0.467"),
        # 1 - (0.95 - 0.92) / 0.15 = 0.8; from layer_7 it would be 1 - 0.07 / 0.15 = 8/15 = 0.533
        ("uniform strings", "nonlinear", "layer_0", "0.9500", "0.9200", "0.800"),
        ("process strings", "affine", "final_norm", "0.9843", "0.9843", ""),
        ("process strings", "log-coordinate", "layer_7", "0.9911", "0.9637", ""),
        ("process strings", "nonlinear", "layer_7", "0.9888", "0.9702", ""),
    ]


def test_main_writes_the_table_twice(tmp_path, capsys):
    save_sources(tmp_path)
    out = tmp_path / "tables"
    paths = fade_table.main(["--results", str(tmp_path), "--out", str(out)])
    assert paths == [out / "fade_table.md", out / "fade_table.tex"]
    assert capsys.readouterr().out == f"{paths[0]}\n{paths[1]}\n"
    latex = paths[1].read_text().splitlines()
    assert latex[2].removesuffix(r" \\").split(" & ") == [
        "strings",
        "read-out",
        "layer",
        "R$^2$ at the layer",
        "R$^2$ at the last layer",
        "share of the affine fall recovered",
    ]
    assert latex[5] == r"uniform strings & log-coordinate & layer\_7 & 0.9900 & 0.9100 & 0.467 \\"
    assert latex[7] == r"process strings & affine & final\_norm & 0.9843 & 0.9843 &  \\"
    markdown = paths[0].read_text().splitlines()
    assert [
        tuple(cell.strip() for cell in line.strip().strip("|").split("|")) for line in markdown[2:]
    ] == fade_table.rows(tmp_path)


def test_before_the_gpu_run_it_stops_and_says_what_to_run(tmp_path):
    out = tmp_path / "tables"
    with pytest.raises(SystemExit) as stopped:
        fade_table.main(["--results", str(tmp_path), "--out", str(out)])
    lines = str(stopped.value).splitlines()
    assert lines[1:3] == [
        "  layer_fade / llada-base / uniform_strings",
        "  layer_fade / llada-base / process_strings",
    ]
    # the model named once
    assert lines[-1] == (
        f"  BELIEF_STATE_GEOMETRY_RESULTS={shlex.quote(str(tmp_path))}"
        " python experiments/layer_fade.py llada-base"
    )
    assert not out.exists()


def test_sources_saved_with_other_settings_are_not_put_in_one_table(tmp_path):
    save_sources(tmp_path)
    probes = {
        key: tiny_probe(TARGETS, TARGETS, layers=LAYERS, kind=key.replace("_", "-"))
        for key in fade_table.KINDS
    }
    save(
        "layer_fade",
        "llada-base",
        "process_strings",
        root=tmp_path,
        settings=SETTINGS | {"nonlinear_steps": 400},
        replace=True,
        **probes,
    )
    with pytest.raises(SystemExit) as stopped:
        fade_table.rows(tmp_path)
    lines = str(stopped.value).splitlines()
    assert lines[1].startswith("  llada-base / uniform_strings: ") and "400" not in lines[1]
    assert lines[2].startswith("  llada-base / process_strings: ") and "400" in lines[2]
