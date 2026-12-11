import shlex

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import same_color

import setup_schematic
from belief_state_geometry.results import EXACT, save
from style import INK, MASK, TAP, WHITE, belief_colours, simplex_xy
from tests.tiny_results import png_size

# a hand-made worked example, unlike the saved one: C A B B A C, hiding the second and fifth
STRING = np.array([[2, 0, 1, 1, 0, 2]], dtype=np.int8)
HIDDEN = np.array([[False, True, False, False, True, False]])
BELIEFS = np.array([[0.6, 0.3, 0.1], [0.2, 0.2, 0.6]])  # one exact belief per hidden symbol


# hand-made examples whose beliefs lie close to the triangle's outline, each as
# (string, hidden, beliefs): one shaped like the saved worked example, with its beliefs rounded,
# whose points 5 and 7 lie close to the right edge; and one with a point close to each edge and one
# below the top corner
CLOSE_TO_THE_OUTLINE = {
    "like-the-worked-example": (
        [[0, 0, 0, 1, 1, 1, 2, 2]],
        [[False, False, True, False, True, False, True, False]],
        [[0.51, 0.45, 0.04], [0.10, 0.83, 0.07], [0.07, 0.60, 0.33]],
    ),
    "close-to-each-edge": (
        [[0, 1, 2, 0, 1, 2, 0, 1]],
        [[False, True, False, True, False, True, False, True]],
        [[0.05, 0.60, 0.35], [0.60, 0.05, 0.35], [0.45, 0.50, 0.05], [0.10, 0.10, 0.80]],
    ),
}


def save_example(root, string=STRING, hidden=HIDDEN, beliefs=BELIEFS):
    string, hidden = np.asarray(string, dtype=np.int8), np.asarray(hidden)
    save(
        "law_checks",
        EXACT,
        "worked_example",
        root=root,
        settings={"strings": 4},
        strings=string,
        hidden=hidden,
        symbols=np.flatnonzero(hidden[0]),
        two_sided=np.asarray(beliefs, dtype=np.float64),
    )


def centre(patch):
    """The centre of a box drawn by fill: the mean of its four corners."""
    return tuple(patch.get_xy()[:4].mean(axis=0))


def test_the_string_is_drawn_symbol_by_symbol(tmp_path):
    save_example(tmp_path)
    diagram = setup_schematic.draw(tmp_path).axes[0]
    boxes, letters = diagram.patches[:6], diagram.texts[:6]
    assert [same_color(box.get_facecolor(), MASK) for box in boxes] == HIDDEN[0].tolist()
    assert [same_color(box.get_facecolor(), WHITE) for box in boxes] == (~HIDDEN[0]).tolist()
    assert [letter.get_text() for letter in letters] == ["C", "?", "B", "B", "?", "C"]
    assert [same_color(letter.get_color(), WHITE) for letter in letters] == HIDDEN[0].tolist()
    assert all(
        same_color(letter.get_color(), INK) for letter in letters if letter.get_text() != "?"
    )
    for box, letter in zip(boxes, letters, strict=True):
        assert letter.get_position() == pytest.approx(centre(box))
    lefts = [box.get_xy()[:, 0].min() for box in boxes]
    assert lefts == sorted(lefts) and len(set(lefts)) == 6  # in the order of the string
    # each hidden symbol's position, counted from 1, under its box
    under = {
        text.get_text(): text.get_position()[0]
        for text in diagram.texts
        if text.get_text() in ("2", "5")
    }
    assert under == {
        "2": pytest.approx(centre(boxes[1])[0]),
        "5": pytest.approx(centre(boxes[4])[0]),
    }


def test_the_model_and_the_probe(tmp_path):
    save_example(tmp_path)
    fig = setup_schematic.draw(tmp_path)
    diagram = fig.axes[0]
    layers = diagram.patches[6:]
    assert len(layers) == setup_schematic.LAYERS
    assert [same_color(box.get_facecolor(), TAP) for box in layers] == [
        k == setup_schematic.READ for k in range(setup_schematic.LAYERS)
    ]
    (read,) = [text for text in diagram.texts if text.get_text() == "layer ℓ"]
    assert read.get_position() == pytest.approx(centre(layers[setup_schematic.READ]))
    assert {"probe", r"$b \approx Wa + c$"} <= {text.get_text() for text in diagram.texts}
    assert [text.get_text() for text in fig.texts] == [
        "string with hidden symbols",
        "model",
        "belief triangle",
    ]


def test_the_triangle_holds_the_exact_beliefs_and_nothing_else(tmp_path):
    save_example(tmp_path)
    triangle = setup_schematic.draw(tmp_path).axes[1]
    (points,) = triangle.collections  # no other point and no cloud
    np.testing.assert_array_equal(points.get_offsets(), simplex_xy(BELIEFS))
    np.testing.assert_array_equal(points.get_facecolors()[:, :3], belief_colours(BELIEFS))
    labels = [(text.get_text(), tuple(text.xy)) for text in triangle.texts]
    assert labels == [("2", tuple(simplex_xy(BELIEFS)[0])), ("5", tuple(simplex_xy(BELIEFS)[1]))]


def inside_the_triangle(xy) -> np.ndarray:
    """Whether each point (x, y) lies inside the triangle of beliefs or on its outline."""
    x, y = np.asarray(xy, dtype=np.float64).T
    root3 = np.sqrt(3.0)
    return (y >= 0) & (y <= root3 * x) & (y <= root3 * (1 - x))


@pytest.mark.parametrize("example", ["the-example-above", *CLOSE_TO_THE_OUTLINE])
def test_no_label_crosses_the_triangle_s_outline(tmp_path, example):
    if example == "the-example-above":
        save_example(tmp_path)
    else:
        save_example(tmp_path, *CLOSE_TO_THE_OUTLINE[example])
    figure = setup_schematic.draw(tmp_path)
    triangle = figure.axes[1]
    renderer = FigureCanvasAgg(figure).get_renderer()
    assert len(triangle.texts) == len(triangle.collections[0].get_offsets())  # one per point
    for label in triangle.texts:
        box = label.get_window_extent(renderer)  # in pixels, after the label's offset
        corners = triangle.transData.inverted().transform(box.corners())
        # every corner of the label's box inside: the box neither crosses the outline nor lies
        # outside it
        assert inside_the_triangle(corners).all(), (label.get_text(), corners.tolist())


def test_main_writes_the_image_at_its_printed_width(tmp_path, capsys):
    save_example(tmp_path)
    out = tmp_path / "drawn"
    path = setup_schematic.main(["--results", str(tmp_path), "--out", str(out)])
    assert path == out / "setup_schematic.png"
    assert capsys.readouterr().out == f"{path}\n"
    assert png_size(path) == (1800, 600)  # 6.0 by 2.0 inches at 300 dots per inch


def test_without_the_worked_example_it_stops_and_says_what_to_run(tmp_path):
    out = tmp_path / "drawn"
    with pytest.raises(SystemExit) as stopped:
        setup_schematic.main(["--results", str(tmp_path), "--out", str(out)])
    lines = str(stopped.value).splitlines()
    assert str(tmp_path) in lines[0]
    assert "  law_checks / exact / worked_example" in lines
    # an exact result names no model
    variable = f"BELIEF_STATE_GEOMETRY_RESULTS={shlex.quote(str(tmp_path))}"
    assert lines[-1] == f"  {variable} python experiments/law_checks.py"
    assert not out.exists()
