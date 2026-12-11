import shlex

import numpy as np
import pytest
from matplotlib.colors import same_color

import fade_curves
import small_layer_curves
from belief_state_geometry.results import save
from style import ACCENT, FAINT, GREEN, INK, MARKER_SIZE, RUST
from tests.tiny_results import png_size, tiny_probe

TARGETS = [[0.5, 0.3, 0.2], [0.2, 0.3, 0.5]]
READOUTS = {
    "whole_strings": 10,
    "hidden_strings": {"32": 6},
    "length": 64,
    "string_seed": 0,
    "hidden_seed": 1,
    "split_seed": 2,
}
SMALL_LAYERS = ("layer_0", "layer_1", "layer_2", "layer_3", "final_norm")
# hand-made test R² at each layer, a different curve for each model
SMALL = {
    ("small-next-token", "nothing_hidden"): [0.71, 0.93, 0.97, 0.985, 0.992],
    ("small-next-token-seed-1", "nothing_hidden"): [0.70, 0.88, 0.975, 0.983, 0.990],
    ("small-masked", "scattered_32"): [-0.01, 0.05, 0.94, 0.962, 0.981],
    ("small-masked-seed-1", "scattered_32"): [-0.02, 0.03, 0.93, 0.958, 0.979],
}
LAYERS = (*(f"layer_{k}" for k in range(33)), "final_norm")  # 34, as LLaDA and Llama have
RISE = np.linspace(0.0, 1.0, 34)
FADE = {
    "affine": 0.80 + 0.15 * RISE,
    "log_coordinate": 0.82 + 0.15 * RISE,
    "nonlinear": 0.84 + 0.15 * RISE,
}
LLAMA = 0.86 + 0.13 * RISE
# the layers chosen on validation rows; none is the layer where the test R² is highest. Each
# probe's validation curve is its test curve less 0.01, so a validation curve drawn fails.
CHOSEN = {
    "affine": "layer_7",
    "log_coordinate": "layer_9",
    "nonlinear": "layer_20",
    "llama": "layer_4",
}


def save_small(root, skip=(), three_layers=()):
    """Save the small results but those in skip; those in three_layers with three layers."""
    for (model, condition), curve in SMALL.items():
        if model not in skip:
            layers = ("layer_0", "layer_1", "final_norm") if model in three_layers else SMALL_LAYERS
            probe = tiny_probe(
                TARGETS,
                TARGETS,
                layers=layers,
                test_r2_by_layer=curve[: len(layers)],
                validation_r2=np.subtract(curve[: len(layers)], 0.01),
            )
            save("readouts", model, condition, root=root, settings=READOUTS, probe=probe)


def save_fade(root, llama_layers=LAYERS):
    probes = {
        key: tiny_probe(
            TARGETS,
            TARGETS,
            layers=LAYERS,
            test_r2_by_layer=curve,
            validation_r2=curve - 0.01,
            layer=CHOSEN[key],
            kind=key.replace("_", "-"),
        )
        for key, curve in FADE.items()
    }
    save(
        "layer_fade", "llada-base", "uniform_strings", root=root, settings={"strings": 40}, **probes
    )
    llama = tiny_probe(
        TARGETS,
        TARGETS,
        layers=llama_layers,
        test_r2_by_layer=LLAMA[: len(llama_layers)],
        validation_r2=LLAMA[: len(llama_layers)] - 0.01,
        layer=CHOSEN["llama"],
    )
    save(
        "readouts",
        "llama-base",
        "nothing_hidden",
        root=root,
        settings=READOUTS,
        probe=llama,
        process="mess3",
    )


def test_small_layer_curves_draw_one_test_curve_per_model(tmp_path):
    save_small(tmp_path)
    (axes,) = small_layer_curves.draw(tmp_path).axes
    lines = axes.get_lines()
    assert [line.get_label() for line in lines] == [
        "small-next-token",
        "small-next-token-seed-1",
        "small-masked",
        "small-masked-seed-1",
    ]
    for line, curve in zip(lines, SMALL.values(), strict=True):
        np.testing.assert_array_equal(line.get_xdata(), np.arange(5))
        np.testing.assert_array_equal(line.get_ydata(), curve)
    assert [same_color(line.get_color(), GREEN) for line in lines] == [True, True, False, False]
    assert [same_color(line.get_color(), ACCENT) for line in lines] == [False, False, True, True]
    assert [line.get_linestyle() for line in lines] == ["--", "--", "-", "-"]
    # the second seed of each objective fainter
    assert [line.get_alpha() for line in lines] == [1.0, FAINT, 1.0, FAINT]
    assert [label.get_text() for label in axes.get_xticklabels()] == [
        "0",
        "1",
        "2",
        "3",
        "final norm",
    ]
    assert (axes.get_xlabel(), axes.get_ylabel()) == ("layer", "test R²")
    assert [text.get_text() for text in axes.get_legend().get_texts()] == [
        line.get_label() for line in lines
    ]


def test_small_layer_curves_main(tmp_path, capsys):
    save_small(tmp_path)
    path = small_layer_curves.main(["--results", str(tmp_path), "--out", str(tmp_path / "drawn")])
    assert path == tmp_path / "drawn" / "small_layer_curves.png"
    assert capsys.readouterr().out == f"{path}\n"
    assert png_size(path) == (1800, 840)  # 6.0 by 2.8 inches at 300 dots per inch


def test_small_layer_curves_without_the_second_seeds(tmp_path):
    save_small(tmp_path, skip=("small-next-token-seed-1", "small-masked-seed-1"))
    with pytest.raises(SystemExit) as stopped:
        small_layer_curves.main(["--results", str(tmp_path), "--out", str(tmp_path / "drawn")])
    lines = str(stopped.value).splitlines()
    assert lines[1:3] == [
        "  readouts / small-next-token-seed-1 / nothing_hidden",
        "  readouts / small-masked-seed-1 / scattered_32",
    ]
    assert lines[-1] == (
        f"  BELIEF_STATE_GEOMETRY_RESULTS={shlex.quote(str(tmp_path))}"
        " python experiments/readouts.py"
        " small-next-token-seed-1 small-masked-seed-1"
    )
    assert not (tmp_path / "drawn").exists()


def test_small_layer_curves_refuse_other_settings_and_other_layers(tmp_path):
    save_small(tmp_path)
    save(
        "readouts",
        "small-masked-seed-1",
        "scattered_32",
        root=tmp_path,
        settings=READOUTS | {"whole_strings": 11},
        replace=True,
        probe=tiny_probe(TARGETS, TARGETS, layers=SMALL_LAYERS),
    )
    with pytest.raises(SystemExit) as stopped:
        small_layer_curves.draw(tmp_path)
    lines = str(stopped.value).splitlines()
    assert lines[1].startswith("  small-next-token / nothing_hidden: ")
    assert lines[2].startswith("  small-masked-seed-1 / scattered_32: ") and "11" in lines[2]
    save_small(tmp_path / "other", three_layers=("small-masked",))
    with pytest.raises(SystemExit) as stopped:
        small_layer_curves.draw(tmp_path / "other")
    assert str(stopped.value).startswith(
        "small-next-token and small-masked have different layers (5 and 3)"
    )


def test_fade_curves_draw_every_layer_with_a_dot_at_the_chosen_one(tmp_path):
    save_fade(tmp_path)
    left, right = fade_curves.draw(tmp_path).axes
    assert left.get_shared_y_axes().joined(left, right)
    expected = {
        left: [
            (FADE["affine"], RUST, "-", 1.0, "layer_7", "llada-base, uniform strings"),
            (LLAMA, GREEN, "--", 1.0, "layer_4", "llama-base, mess3 strings"),
        ],
        right: [
            (FADE["affine"], RUST, "-", 1.0, "layer_7", "affine"),
            (FADE["log_coordinate"], RUST, "-", FAINT, "layer_9", "log-coordinate"),
            (FADE["nonlinear"], INK, "-", 1.0, "layer_20", "nonlinear"),
        ],
    }
    for axes, curves in expected.items():
        lines = axes.get_lines()
        assert len(lines) == len(curves)
        for line, (curve, colour, dashes, alpha, chosen, label) in zip(lines, curves, strict=True):
            np.testing.assert_array_equal(line.get_xdata(), np.arange(34))  # every layer is drawn
            np.testing.assert_array_equal(line.get_ydata(), curve)
            assert (
                same_color(line.get_color(), colour)
                and line.get_linestyle() == dashes
                and line.get_alpha() == alpha
            )
            assert (line.get_marker(), line.get_markersize(), line.get_markevery()) == (
                "o",
                MARKER_SIZE,
                [LAYERS.index(chosen)],
            )
            assert line.get_label() == label
        assert [label.get_text() for label in axes.get_xticklabels()] == [
            "0",
            "5",
            "10",
            "15",
            "20",
            "25",
            "final norm",
        ]
    assert (left.get_title(), right.get_title()) == (
        "(a) affine read-out",
        "(b) llada-base, uniform strings",
    )
    assert left.get_ylabel() == "test R²"


def test_fade_curves_main(tmp_path, capsys):
    save_fade(tmp_path)
    path = fade_curves.main(["--results", str(tmp_path), "--out", str(tmp_path / "drawn")])
    assert capsys.readouterr().out == f"{path}\n"
    assert png_size(path) == (1800, 780)  # 6.0 by 2.6 inches at 300 dots per inch


def test_fade_curves_before_the_gpu_run(tmp_path):
    with pytest.raises(SystemExit) as stopped:
        fade_curves.main(["--results", str(tmp_path), "--out", str(tmp_path / "drawn")])
    lines = str(stopped.value).splitlines()
    assert lines[0].startswith("2 of the results") and str(tmp_path) in lines[0]
    assert lines[1:3] == [
        "  layer_fade / llada-base / uniform_strings",
        "  readouts / llama-base / nothing_hidden",
    ]
    assert lines[-2:] == [
        f"  BELIEF_STATE_GEOMETRY_RESULTS={shlex.quote(str(tmp_path))}"
        " python experiments/layer_fade.py llada-base",
        f"  BELIEF_STATE_GEOMETRY_RESULTS={shlex.quote(str(tmp_path))}"
        " python experiments/readouts.py llama-base",
    ]
    assert not (tmp_path / "drawn").exists()


def test_fade_curves_refuse_curves_of_other_layers_on_one_axes(tmp_path):
    # Llama saved with 30 layers, against LLaDA's 34
    save_fade(tmp_path, llama_layers=(*(f"layer_{k}" for k in range(29)), "final_norm"))
    with pytest.raises(SystemExit) as stopped:
        fade_curves.draw(tmp_path)
    assert str(stopped.value).startswith(
        "llada-base and llama-base have different layers (34 and 30)"
    )
