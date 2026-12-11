import numpy as np
import pytest

from belief_state_geometry.models import Activations, TokenLayout, read_plan

F, T = False, True
MASKED = TokenLayout((0, 1, 2), start_token=3, mask_token=4)
NEXT_TOKEN = TokenLayout((0, 1, 2), start_token=3, mask_token=None, trained_columns=64)
BIDIRECTIONAL_NO_START = TokenLayout((10, 11, 12), start_token=None, mask_token=99)
CAUSAL_NO_START = TokenLayout((10, 11, 12), start_token=None, mask_token=None)
ONE = [[0, 1, 2, 0]]
TWO = [[0, 1, 2, 0], [2, 2, 1, 0]]
NONE_HIDDEN = [[F, F, F, F]]

# name: ((strings, hidden, attention, layout, predicting), (ids, columns, string, symbol, dropped))
CASES = {
    "bidirectional, one hidden: read at its own token, shown as the mask": (
        (ONE, [[F, F, T, F]], "bidirectional", MASKED, False),
        ([[3, 0, 1, 4, 0]], [3], [0], [2], 0),
    ),
    "bidirectional, two hidden in one string": (
        (ONE, [[F, T, F, T]], "bidirectional", MASKED, False),
        ([[3, 0, 4, 2, 4]], [2, 4], [0, 0], [1, 3], 0),
    ),
    "bidirectional, no start token: a hidden first symbol is read": (
        (TWO, [[T, F, F, F], [F, F, T, F]], "bidirectional", BIDIRECTIONAL_NO_START, False),
        ([[99, 11, 12, 10], [12, 12, 99, 10]], [0, 2], [0, 1], [0, 2], 0),
    ),
    "bidirectional, partly hidden: a string with nothing hidden gives nothing": (
        (TWO, [[F, T, F, F], [F, F, F, F]], "bidirectional", MASKED, False),
        ([[3, 0, 4, 2, 0], [3, 2, 2, 1, 0]], [2], [0], [1], 0),
    ),
    "causal, one hidden: read at the token before it, tokens plain": (
        (ONE, [[F, F, T, F]], "causal", NEXT_TOKEN, False),
        ([[3, 0, 1, 2, 0]], [2], [0], [2], 0),
    ),
    "causal, start token: a hidden first symbol is read at the start token": (
        (TWO, [[T, F, F, F], [F, F, T, F]], "causal", NEXT_TOKEN, False),
        ([[3, 0, 1, 2, 0], [3, 2, 2, 1, 0]], [0, 2], [0, 1], [0, 2], 0),
    ),
    "causal, no start token: a hidden first symbol is dropped": (
        (TWO, [[T, F, F, F], [F, F, T, F]], "causal", CAUSAL_NO_START, False),
        ([[10, 11, 12, 10], [12, 12, 11, 10]], [1], [1], [2], 1),
    ),
    "causal, partly hidden: a string with nothing hidden gives nothing": (
        (TWO, [[F, F, T, F], [F, F, F, F]], "causal", NEXT_TOKEN, False),
        ([[3, 0, 1, 2, 0], [3, 2, 2, 1, 0]], [2], [0], [2], 0),
    ),
    "nothing hidden, bidirectional, start token: the start token is read": (
        (ONE, NONE_HIDDEN, "bidirectional", MASKED, False),
        ([[3, 0, 1, 2, 0]], [0, 1, 2, 3, 4], [0] * 5, [-1, 0, 1, 2, 3], 0),
    ),
    "nothing hidden, bidirectional, no start token: symbol -1 is dropped": (
        (ONE, NONE_HIDDEN, "bidirectional", BIDIRECTIONAL_NO_START, False),
        ([[10, 11, 12, 10]], [0, 1, 2, 3], [0] * 4, [0, 1, 2, 3], 1),
    ),
    "nothing hidden, causal, start token": (
        (ONE, NONE_HIDDEN, "causal", NEXT_TOKEN, False),
        ([[3, 0, 1, 2, 0]], [0, 1, 2, 3, 4], [0] * 5, [-1, 0, 1, 2, 3], 0),
    ),
    "nothing hidden, causal, no start token: symbol -1 is dropped": (
        (ONE, NONE_HIDDEN, "causal", CAUSAL_NO_START, False),
        ([[10, 11, 12, 10]], [0, 1, 2, 3], [0] * 4, [0, 1, 2, 3], 1),
    ),
    "nothing hidden, causal: an untrained column 4 is dropped": (
        (ONE, NONE_HIDDEN, "causal", TokenLayout((0, 1, 2), 3, None, trained_columns=4), False),
        ([[3, 0, 1, 2, 0]], [0, 1, 2, 3], [0] * 4, [-1, 0, 1, 2], 1),
    ),
    "predicting, causal, start token: each symbol at the token before it": (
        (ONE, NONE_HIDDEN, "causal", NEXT_TOKEN, True),
        ([[3, 0, 1, 2, 0]], [0, 1, 2, 3], [0] * 4, [0, 1, 2, 3], 0),
    ),
    "predicting, causal, no start token: symbol 0 is dropped": (
        (ONE, NONE_HIDDEN, "causal", CAUSAL_NO_START, True),
        ([[10, 11, 12, 10]], [0, 1, 2], [0] * 3, [1, 2, 3], 1),
    ),
    "predicting changes nothing when a symbol is hidden, causal": (
        (ONE, [[F, F, T, F]], "causal", NEXT_TOKEN, True),
        ([[3, 0, 1, 2, 0]], [2], [0], [2], 0),
    ),
    "predicting changes nothing when a symbol is hidden, bidirectional": (
        (ONE, [[F, F, T, F]], "bidirectional", MASKED, True),
        ([[3, 0, 1, 4, 0]], [3], [0], [2], 0),
    ),
}


@pytest.mark.parametrize("name", list(CASES))
def test_read_rule(name):
    (strings, hidden, attention, layout, predicting), expected = CASES[name]
    ids, columns, string, symbol, dropped = expected
    token_ids, read_columns, positions = read_plan(
        np.array(strings, dtype=np.int8),
        np.array(hidden, dtype=bool),
        attention,
        layout,
        predicting=predicting,
    )
    assert token_ids.dtype == np.int64 and token_ids.tolist() == ids
    assert read_columns.dtype == np.int64 and read_columns.tolist() == columns
    assert positions.string.dtype == np.int64 and positions.string.tolist() == string
    assert positions.symbol.dtype == np.int64 and positions.symbol.tolist() == symbol
    assert positions.dropped == dropped
    assert positions.strings == len(strings)
    assert len(positions) == len(columns)


def test_small_model_layouts_on_full_length_strings():
    strings = np.zeros((3, 64), dtype=np.int8)
    nothing = np.zeros((3, 64), dtype=bool)
    _, columns, positions = read_plan(strings, nothing, "causal", NEXT_TOKEN)
    assert len(positions) == 192 and positions.dropped == 3  # input column 64 is never read
    assert columns.max() == 63 and positions.symbol.max() == 62
    _, columns, positions = read_plan(strings, nothing, "bidirectional", MASKED)
    assert len(positions) == 195 and positions.dropped == 0
    assert columns.max() == 64 and positions.symbol.max() == 63
    _, columns, positions = read_plan(strings, nothing, "causal", NEXT_TOKEN, predicting=True)
    assert len(positions) == 192 and positions.dropped == 0
    assert columns.tolist() == list(range(64)) * 3
    assert positions.symbol.tolist() == list(range(64)) * 3


def test_trained_columns_is_an_absolute_column():
    strings = np.zeros((2, 40), dtype=np.int8)
    nothing = np.zeros((2, 40), dtype=bool)
    _, columns, positions = read_plan(strings, nothing, "causal", NEXT_TOKEN)
    assert len(positions) == 82 and positions.dropped == 0 and columns.max() == 40


def test_each_kind_of_dropped_position_is_counted():
    strings = np.zeros((4, 8), dtype=np.int8)
    nothing = np.zeros((4, 8), dtype=bool)
    # the state before the first symbol, on a model with no start token
    assert read_plan(strings, nothing, "bidirectional", BIDIRECTIONAL_NO_START)[2].dropped == 4
    # a hidden first symbol, on a causal model with no start token
    hidden = np.zeros((4, 8), dtype=bool)
    hidden[[0, 2], 0] = True
    hidden[[1, 3], 3] = True
    _, columns, positions = read_plan(strings, hidden, "causal", CAUSAL_NO_START)
    assert (positions.dropped, positions.strings) == (2, 4)
    assert positions.string.tolist() == [1, 3] and positions.symbol.tolist() == [3, 3]
    assert columns.tolist() == [2, 2]
    # an input column the model never trained
    untrained = TokenLayout((0, 1, 2), 3, None, trained_columns=8)
    assert read_plan(strings, nothing, "causal", untrained)[2].dropped == 4


def test_a_causal_model_takes_one_hidden_symbol_per_string():
    strings = np.array(TWO, dtype=np.int8)
    hidden = np.array([[F, F, F, F], [T, F, T, F]])
    with pytest.raises(ValueError, match="one hidden symbol per string"):
        read_plan(strings, hidden, "causal", NEXT_TOKEN)


STRINGS = np.array(ONE, dtype=np.int8)
NOTHING = np.zeros((1, 4), dtype=bool)


@pytest.mark.parametrize(
    ("strings", "hidden", "error"),
    [
        pytest.param(STRINGS, NOTHING.astype(np.int64), TypeError, id="hidden-integers"),
        pytest.param(STRINGS, NOTHING.tolist(), TypeError, id="hidden-list"),
        pytest.param(STRINGS.astype(np.float64), NOTHING, TypeError, id="strings-float"),
        pytest.param(STRINGS.astype(bool), NOTHING, TypeError, id="strings-bool"),
        pytest.param(STRINGS[0], NOTHING[0], ValueError, id="strings-one-dimensional"),
        pytest.param(STRINGS, NOTHING[:, :3], ValueError, id="shapes-differ"),
        pytest.param(np.array([[0, -1, 2, 0]], np.int8), NOTHING, ValueError, id="symbol-negative"),
        pytest.param(np.array([[0, 3, 2, 0]], np.int8), NOTHING, ValueError, id="symbol-too-large"),
    ],
)
def test_read_plan_refuses_inputs(strings, hidden, error):
    with pytest.raises(error):
        read_plan(strings, hidden, "causal", NEXT_TOKEN)


def test_read_plan_refuses_what_a_model_cannot_take():
    with pytest.raises(ValueError):
        read_plan(STRINGS, NOTHING, "encoder", NEXT_TOKEN)
    no_mask = TokenLayout((0, 1, 2), start_token=3, mask_token=None)
    with pytest.raises(ValueError):  # a bidirectional model needs a mask token to hide a symbol
        read_plan(STRINGS, np.array([[F, F, T, F]]), "bidirectional", no_mask)
    with pytest.raises(ValueError):  # the model would see the symbol it predicts
        read_plan(STRINGS, NOTHING, "bidirectional", MASKED, predicting=True)


@pytest.mark.parametrize(
    "arguments",
    [
        dict(symbol_tokens=(), start_token=None, mask_token=None),
        dict(symbol_tokens=(0, 0, 1), start_token=3, mask_token=4),
        dict(symbol_tokens=(0, 1, 2), start_token=1, mask_token=4),
        dict(symbol_tokens=(0, 1, 2), start_token=3, mask_token=2),
        dict(symbol_tokens=(0, 1, 2), start_token=3, mask_token=3),
        dict(symbol_tokens=(0, 1, 2), start_token=3, mask_token=None, trained_columns=0),
    ],
)
def test_token_layout_refuses(arguments):
    with pytest.raises(ValueError):
        TokenLayout(**arguments)


def test_activations_is_a_sequence_of_layers():
    arrays = [np.zeros((3, 2), dtype=np.float32), np.ones((3, 2), dtype=np.float32)]
    activations = Activations(("layer_0", "final_norm"), arrays)
    assert len(activations) == 2
    assert activations.layers == ("layer_0", "final_norm")
    assert activations[1] is arrays[1]
    assert all(a is b for a, b in zip(activations, arrays, strict=True))


@pytest.mark.parametrize(
    ("layers", "arrays", "error"),
    [
        (("a",), [np.zeros((3, 2), np.float32)] * 2, ValueError),
        (("a", "a"), [np.zeros((3, 2), np.float32)] * 2, ValueError),
        (("a", "b"), [np.zeros((3, 2), np.float32), np.zeros((4, 2), np.float32)], ValueError),
        (("a",), [np.zeros(3, np.float32)], ValueError),
        (("a",), [np.zeros((3, 2), np.float64)], TypeError),
    ],
)
def test_activations_refuses(layers, arrays, error):
    with pytest.raises(error):
        Activations(layers, arrays)
