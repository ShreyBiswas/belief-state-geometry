import numpy as np
import pytest

from belief_state_geometry.masking import (
    hide_each_count,
    hide_nothing,
    hide_scattered,
    hide_suffix,
    hide_terminal_share,
)


def blank(n, length):
    return np.zeros((n, length), dtype=np.int8)


def hidden_symbols(hidden):
    return [np.flatnonzero(row).tolist() for row in hidden]


def runs_in(row):
    """Lengths of the maximal runs of hidden symbols, in order of position."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], row.astype(np.int8), [0]])))
    return (edges[1::2] - edges[0::2]).tolist()


def shape_of(row):
    """Terminal run length, interior run lengths longest first, visible symbols after them."""
    visible = np.flatnonzero(~row)
    terminal = len(row) - 1 - int(visible[-1]) if len(visible) else len(row)
    body = row[: len(row) - terminal]
    interior = tuple(sorted(runs_in(body), reverse=True))
    gap = len(body) - 1 - int(np.flatnonzero(body)[-1]) if body.any() else None
    return terminal, interior, gap


def test_hide_nothing():
    hidden = hide_nothing(blank(3, 5))
    assert hidden.dtype == np.bool_ and hidden.shape == (3, 5) and not hidden.any()


@pytest.mark.parametrize(
    "hide",
    [
        hide_nothing,
        lambda s: hide_suffix(s, 1),
        lambda s: hide_scattered(s, 1, seed=0),
        lambda s: hide_terminal_share(s, 1, 0.5, seed=0),
    ],
)
def test_strings_must_be_two_dimensional(hide):
    with pytest.raises(ValueError):
        hide(np.zeros(5, dtype=np.int8))


def test_hide_suffix():
    assert hidden_symbols(hide_suffix(blank(2, 8), 3)) == [[5, 6, 7], [5, 6, 7]]
    assert not hide_suffix(blank(2, 8), 0).any()
    assert hide_suffix(blank(2, 8), 8).all()
    for count in (-1, 9):
        with pytest.raises(ValueError):
            hide_suffix(blank(2, 8), count)


def test_hide_scattered_values_for_a_fixed_seed():
    assert hidden_symbols(hide_scattered(blank(4, 8), 3, seed=1)) == [
        [0, 2, 4],
        [0, 3, 6],
        [0, 1, 4],
        [1, 2, 7],
    ]
    assert hidden_symbols(hide_scattered(blank(4, 8), np.array([0, 1, 2, 8]), seed=1)) == [
        [],
        [6],
        [0, 4],
        [0, 1, 2, 3, 4, 5, 6, 7],
    ]
    assert hidden_symbols(hide_scattered(blank(5, 64), 1, seed=1)) == [[14], [52], [17], [4], [32]]
    assert np.array_equal(
        hide_scattered(blank(1000, 8), 3, seed=1)[:4], hide_scattered(blank(4, 8), 3, seed=1)
    )


def test_hide_scattered_is_uniform_over_symbols():
    hidden = hide_scattered(blank(20_000, 8), 2, seed=3)
    assert (hidden.sum(axis=1) == 2).all()
    np.testing.assert_allclose(hidden.mean(axis=0), 2 / 8, atol=0.015)


@pytest.mark.parametrize(
    "count", [-1, 9, np.array([1, 2, 3]), np.array([1.0, 1.0, 1.0, 1.0]), np.array([0, 1, 2, 9])]
)
def test_hide_scattered_refuses_bad_counts(count):
    with pytest.raises(ValueError):
        hide_scattered(blank(4, 8), count, seed=0)


def test_hide_each_count_hides_each_count_in_an_equal_block_of_strings():
    hidden = hide_each_count(blank(12, 4), seed=1)
    # three strings for each count from 1 to 4, in order of count
    assert hidden.sum(axis=1).tolist() == [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4]
    # each string's places are those hide_scattered draws for its count under the same seed
    counts = np.repeat(np.arange(1, 5), 3)
    assert np.array_equal(hidden, hide_scattered(blank(12, 4), counts, seed=1))
    for n in (0, 10):  # not a positive multiple of the length
        with pytest.raises(ValueError, match="multiple"):
            hide_each_count(blank(n, 4), seed=1)


def test_terminal_share_at_its_ends():
    strings = blank(50, 64)
    assert np.array_equal(
        hide_terminal_share(strings, 8, 0.0, seed=4), hide_scattered(strings, 8, seed=4)
    )
    assert np.array_equal(hide_terminal_share(strings, 8, 1.0, seed=4), hide_suffix(strings, 8))
    assert not hide_terminal_share(strings, 0, 0.5, seed=4).any()


def test_terminal_share_refusals():
    strings = blank(10, 64)
    for count, share in ((8, -0.1), (8, 1.1), (63, 0.5), (65, 1.0)):
        with pytest.raises(ValueError):
            hide_terminal_share(strings, count, share, seed=0)
    assert (hide_terminal_share(strings, 62, 0.5, seed=0).sum(axis=1) == 62).all()


def test_a_narrow_integer_count_hides_what_a_python_int_does():
    strings = blank(50, 64)
    assert np.array_equal(
        hide_terminal_share(strings, np.int8(32), 0.5, seed=0),
        hide_terminal_share(strings, 32, 0.5, seed=0),
    )


@pytest.mark.parametrize("count", [3.0, np.float64(3.0), True])
def test_a_count_that_is_not_an_integer_is_refused(count):
    with pytest.raises(ValueError):
        hide_suffix(blank(4, 8), count)
    with pytest.raises(ValueError):
        hide_terminal_share(blank(4, 8), count, 0.5, seed=0)
    with pytest.raises(ValueError):
        hide_scattered(blank(4, 8), count, seed=0)


@pytest.mark.parametrize("count", [1, 2, 4, 8, 16, 32, 58])
@pytest.mark.parametrize("share", [0.875, 0.625, 0.375])
def test_terminal_share_hides_count_symbols_and_the_share_at_the_end(count, share):
    hidden = hide_terminal_share(blank(2000, 64), count, share, seed=(5, count))
    assert (hidden.sum(axis=1) == count).all()
    terminal = np.argmax(~hidden[:, ::-1], axis=1)  # hidden symbols after the last visible one
    assert abs(terminal.mean() - share * count) < 0.05


DETERMINISTIC_CELLS = [
    (8, 0.875, 7, (1,)),
    (16, 0.875, 14, (2,)),
    (32, 0.875, 28, (4,)),
    (8, 0.625, 5, (2, 1)),
    (16, 0.625, 10, (2, 2, 2)),
    (32, 0.625, 20, (4, 4, 4)),
    (8, 0.375, 3, (2, 2, 1)),
    (16, 0.375, 6, (2, 2, 2, 2, 2)),
    (32, 0.375, 12, (4, 4, 3, 3, 3, 3)),
]


@pytest.mark.parametrize("count, share, terminal, interior", DETERMINISTIC_CELLS)
def test_terminal_share_cells_with_one_shape(count, share, terminal, interior):
    shapes = [
        shape_of(row) for row in hide_terminal_share(blank(2000, 64), count, share, seed=(5, count))
    ]
    assert {(t, runs) for t, runs, _ in shapes} == {(terminal, interior)}
    assert min(gap for _, _, gap in shapes) == 2


RANDOMISED_CELLS = [
    (58, 0.875, {(51, (7,)): 0.75, (50, (8,)): 0.25}),
    (58, 0.625, {(36, (11, 11)): 0.75, (37, (11, 10)): 0.25}),
    (58, 0.375, {(22, (12, 12, 12)): 0.75, (21, (13, 12, 12)): 0.25}),
    (2, 0.875, {(2, ()): 0.75, (1, (1,)): 0.25}),
    (4, 0.625, {(3, (1,)): 0.5, (2, (1, 1)): 0.5}),
]


@pytest.mark.parametrize("count, share, law", RANDOMISED_CELLS)
def test_terminal_share_cells_with_two_shapes(count, share, law):
    rows = hide_terminal_share(blank(4000, 64), count, share, seed=(5, count))
    shapes = [shape_of(row) for row in rows]
    assert {(t, runs) for t, runs, _ in shapes} == set(law)
    assert all(gap is None or gap >= 2 for _, _, gap in shapes)
    for (terminal, interior), probability in law.items():
        share_of_rows = sum((t, runs) == (terminal, interior) for t, runs, _ in shapes) / len(
            shapes
        )
        assert abs(share_of_rows - probability) < 0.03


@pytest.mark.parametrize("share", [0.875, 0.625, 0.375])
def test_terminal_share_with_one_hidden_symbol(share):
    hidden = hide_terminal_share(blank(4000, 64), 1, share, seed=(5, 1))
    assert (hidden.sum(axis=1) == 1).all()
    assert abs(hidden[:, 63].mean() - share) < 0.03
    assert hidden[:, :63].any(axis=0).sum() > 50  # otherwise spread over symbols 0..62


TERMINAL_SHARE_SEED_0 = [[5, 6, 10, 14, 15], [1, 2, 5, 14, 15], [2, 10, 13, 14, 15]]


def test_terminal_share_values_for_a_fixed_seed():
    assert (
        hidden_symbols(hide_terminal_share(blank(3, 16), 5, 0.5, seed=0)) == TERMINAL_SHARE_SEED_0
    )
