import itertools
import tracemalloc

import numpy as np
import pytest

from belief_state_geometry.beliefs import (
    Positions,
    RunDepths,
    _backward,
    _hidden_runs,
    every_position,
    hidden_positions,
    next_symbol_probabilities,
    past_only_beliefs,
    run_depths,
    symbol_posteriors,
    two_sided_beliefs,
)
from belief_state_geometry.masking import hide_nothing, hide_scattered
from belief_state_geometry.models import TokenLayout, read_plan
from belief_state_geometry.processes import (
    Process,
    mess3,
    random_random_xor,
    uniform_strings,
    zero_one_random,
)
from belief_state_geometry.statistics import r_squared
from tests.reference import probability, state_posterior, symbol_posterior

ALL_FUNCTIONS = (two_sided_beliefs, past_only_beliefs, next_symbol_probabilities, symbol_posteriors)


def worked_example():
    strings = np.array([[0, 0, 0, 1, 1, 1, 2, 2]], dtype=np.int8)
    hidden = np.isin(np.arange(8), [2, 4, 6])[None, :]
    return strings, hidden


WORKED_TWO_SIDED = [
    [0.8402854463846101, 0.09677774771139051, 0.06293680590399936],
    [0.9297475839818942, 0.05503264436634187, 0.01521977165176402],
    [0.901820779353338, 0.08460893794123868, 0.01357028270542332],
    [0.5078042750511935, 0.44660871450232037, 0.0455870104464861],
    [0.13510663827178898, 0.8270652086685043, 0.03782815305970668],
    [0.09778556804172457, 0.8335003617668129, 0.06871407019146263],
    [0.05620690218547023, 0.8507057673599262, 0.09308733045460366],
    [0.07296105884814036, 0.5966465059827306, 0.3303924351691289],
    [0.06456908518747634, 0.35806312698818077, 0.5773677878243427],
]
WORKED_PAST_ONLY = [
    [1 / 3, 1 / 3, 1 / 3],
    [0.85, 0.07499999999999994, 0.07499999999999994],
    [0.9746729752296132, 0.01266351238519343, 0.01266351238519343],
    [0.8784720289451712, 0.06076398552741442, 0.06076398552741442],
    [0.38856328479502444, 0.561860765323491, 0.04957594988148451],
    [0.38027879207577076, 0.5275816505249674, 0.09213955739926184],
    [0.06068309576149281, 0.9184540961750701, 0.02086280806343704],
    [0.1015806313972689, 0.8306859817488097, 0.06773338685392148],
    [0.06456908518747635, 0.3580631269881808, 0.5773677878243428],
]
WORKED_NEXT_SYMBOL_AT_HIDDEN = [
    [0.7558158224325078, 0.1220920887837462, 0.1220920887837462],
    [0.36971606385872235, 0.48387577915684976, 0.14640815698442794],
    [0.1537249893328834, 0.7187816358553275, 0.12749337481178916],
]
WORKED_POSTERIORS_AT_HIDDEN = [
    [0.46854831316467505, 0.4211217537392982, 0.11032993309602675],
    [0.15078381523233653, 0.7209627803692799, 0.12825340439838354],
    [0.1315448206073088, 0.5374010421366163, 0.3310541372560749],
]
NOTHING_HIDDEN_TWO_SIDED = [
    [0.881344826260977, 0.06275887176639024, 0.0558963019726328],
    [0.97805273677762, 0.01501043737222387, 0.00693682585015631],
    [0.9801536854354033, 0.01712608520884887, 0.00272022935574792],
    [0.9063575650952982, 0.08748260696919985, 0.00615982793550199],
    [0.0994767286420116, 0.8876043532616923, 0.01291891809629618],
    [0.02303823442442762, 0.9554314655014035, 0.02153030007416904],
    [0.01390243830276736, 0.8949948886486739, 0.0911026730485588],
    [0.011999332710394, 0.16807971982651881, 0.8199209474630872],
    [0.01664177158553037, 0.10411539513412779, 0.8792428332803419],
]
NOTHING_HIDDEN_PAST_ONLY = [
    [1 / 3, 1 / 3, 1 / 3],
    [0.85, 0.07499999999999994, 0.07499999999999994],
    [0.9746729752296132, 0.01266351238519343, 0.01266351238519343],
    [0.9879407157688526, 0.00602964211557378, 0.00602964211557378],
    [0.5668541603992798, 0.39802590666012116, 0.03511993294059893],
    [0.1060965521214175, 0.8779733969717903, 0.01593005090679203],
    [0.0151906194398759, 0.9779239050023223, 0.00688547555780172],
    [0.03988984061584518, 0.5587538404388156, 0.40135631894533924],
    [0.01664177158553037, 0.10411539513412778, 0.8792428332803418],
]


def close(actual, expected, tolerance=1e-14):
    np.testing.assert_allclose(actual, expected, atol=tolerance, rtol=0)


def test_positions_hold_read_only_int64_rows_in_the_order_given():
    at = Positions(
        string=np.array([1, 0, 1], dtype=np.int32), symbol=np.array([4, -1, 0]), strings=2
    )
    assert len(at) == 3 and at.strings == 2 and at.dropped == 0
    assert at.string.dtype == np.int64 and at.symbol.dtype == np.int64
    assert at.string.tolist() == [1, 0, 1]
    with pytest.raises(ValueError):
        at.symbol[0] = 1


@pytest.mark.parametrize(
    "string, symbol, strings, dropped, error",
    [
        ([0, 1], [0], 2, 0, ValueError),  # lengths differ
        ([[0]], [[0]], 1, 0, ValueError),  # not one-dimensional
        ([0], [-2], 1, 0, ValueError),  # before the state before the first symbol
        ([2], [0], 2, 0, ValueError),  # a string beyond the count
        ([-1], [0], 2, 0, ValueError),
        ([0], [0], 1, -1, ValueError),
        ([0.0], [0], 1, 0, TypeError),
        ([True], [0], 1, 0, TypeError),
    ],
)
def test_positions_refuse_inconsistent_rows(string, symbol, strings, dropped, error):
    with pytest.raises(error):
        Positions(np.array(string), np.array(symbol), strings=strings, dropped=dropped)


def test_hidden_positions():
    at = hidden_positions(np.array([[False, True, False, True], [True, False, False, False]]))
    assert at.string.tolist() == [0, 0, 1] and at.symbol.tolist() == [1, 3, 0]
    assert (at.strings, at.dropped) == (2, 0)
    assert len(hidden_positions(np.zeros((3, 4), dtype=bool))) == 0
    with pytest.raises(TypeError):
        hidden_positions(np.array([[0, 1]]))


def test_every_position():
    at = every_position(2, 3)
    assert at.string.tolist() == [0, 0, 0, 0, 1, 1, 1, 1]
    assert at.symbol.tolist() == [-1, 0, 1, 2, -1, 0, 1, 2]
    assert at.strings == 2
    assert every_position(2, 3, start=False).symbol.tolist() == [0, 1, 2, 0, 1, 2]


FACTORIES = {
    "mess3": mess3,
    "zero_one_random": zero_one_random,
    "random_random_xor": random_random_xor,
}
BRUTE_FORCE_CASES = [
    ("mess3", [0, 1, 0, 0, 0, 0, 0], [1, 3, 4]),
    ("zero_one_random", [1, 0, 1, 1, 0, 1, 1], [0, 2, 5]),
    ("random_random_xor", [1, 1, 0, 1, 0, 0, 0], [1, 2, 6]),
    ("mess3", [0, 1, 0, 0, 0, 0, 0], []),
    ("mess3", [0, 1, 0, 0, 0, 0, 0], [0, 1, 2, 3, 4, 5, 6]),
    ("zero_one_random", [1, 0, 1, 1, 0, 1, 1], []),
    ("zero_one_random", [1, 0, 1, 1, 0, 1, 1], [0, 1, 2, 3, 4, 5, 6]),
]


@pytest.mark.parametrize("name, string, hidden_at", BRUTE_FORCE_CASES)
def test_exact_beliefs_equal_brute_force_over_state_paths(name, string, hidden_at):
    process = FACTORIES[name]()
    strings = np.array([string], dtype=np.int8)
    length = len(string)
    hidden = np.isin(np.arange(length), hidden_at)[None, :]
    visible = ~hidden[0]
    two_sided = two_sided_beliefs(process, strings, hidden)[0]
    past_only = past_only_beliefs(process, strings, hidden)[0]
    next_symbol = next_symbol_probabilities(process, strings, hidden)[0]
    posteriors = symbol_posteriors(process, strings, hidden)[0]
    for j in range(-1, length):
        close(two_sided[j + 1], state_posterior(process, string, visible, row=j + 1), 1e-12)
        up_to_j = visible & (np.arange(length) <= j)
        close(past_only[j + 1], state_posterior(process, string, up_to_j, row=j + 1), 1e-12)
    for j in range(length):
        before_j = visible & (np.arange(length) < j)
        close(next_symbol[j], symbol_posterior(process, string, before_j, position=j), 1e-12)
        all_but_j = visible.copy()
        all_but_j[j] = False
        close(posteriors[j], symbol_posterior(process, string, all_but_j, position=j), 1e-12)


def test_worked_example():
    process = mess3()
    strings, hidden = worked_example()
    at = hidden_positions(hidden)
    assert at.symbol.tolist() == [2, 4, 6]
    two_sided = two_sided_beliefs(process, strings, hidden)
    assert two_sided.shape == (1, 9, 3) and two_sided.dtype == np.float64
    close(two_sided[0], WORKED_TWO_SIDED)
    close(
        two_sided_beliefs(process, strings, hidden, at=at), [WORKED_TWO_SIDED[k] for k in (3, 5, 7)]
    )
    close(past_only_beliefs(process, strings, hidden)[0], WORKED_PAST_ONLY)
    close(
        past_only_beliefs(process, strings, hidden, at=at), [WORKED_PAST_ONLY[k] for k in (3, 5, 7)]
    )
    close(next_symbol_probabilities(process, strings, hidden, at=at), WORKED_NEXT_SYMBOL_AT_HIDDEN)
    close(symbol_posteriors(process, strings, hidden, at=at), WORKED_POSTERIORS_AT_HIDDEN)


def test_worked_example_with_nothing_hidden():
    process = mess3()
    strings, _ = worked_example()
    nothing = hide_nothing(strings)
    close(two_sided_beliefs(process, strings, nothing)[0], NOTHING_HIDDEN_TWO_SIDED)
    close(past_only_beliefs(process, strings, nothing)[0], NOTHING_HIDDEN_PAST_ONLY)


def test_at_a_hidden_symbol_the_posterior_is_the_two_sided_belief_through_the_emissions():
    process = mess3()
    strings = process.sample(40, 16, seed=5)
    hidden = hide_scattered(strings, 4, seed=5)
    at = hidden_positions(hidden)
    emission = np.full((3, 3), (1 - 0.85) / 2)
    np.fill_diagonal(emission, 0.85)
    close(
        symbol_posteriors(process, strings, hidden, at=at),
        two_sided_beliefs(process, strings, hidden, at=at) @ emission,
        1e-15,
    )


def test_full_arrays_and_every_position_agree():
    process = mess3()
    strings = process.sample(6, 10, seed=0)
    hidden = hide_scattered(strings, 3, seed=0)
    for function in (two_sided_beliefs, past_only_beliefs):
        full = function(process, strings, hidden)
        assert full.shape == (6, 11, 3)
        close(
            function(process, strings, hidden, at=every_position(6, 10)), full.reshape(66, 3), 1e-15
        )
    for function in (next_symbol_probabilities, symbol_posteriors):
        full = function(process, strings, hidden)
        assert full.shape == (6, 10, 3)
        close(
            function(process, strings, hidden, at=every_position(6, 10, start=False)),
            full.reshape(60, 3),
            1e-15,
        )


def test_rows_come_back_in_the_order_asked():
    process = mess3()
    strings = process.sample(2, 6, seed=1)
    hidden = hide_scattered(strings, 2, seed=1)
    at = Positions(string=np.array([1, 0, 1]), symbol=np.array([4, -1, 0]), strings=2)
    full = two_sided_beliefs(process, strings, hidden)
    close(two_sided_beliefs(process, strings, hidden, at=at), full[[1, 0, 1], [5, 0, 1]], 1e-15)


def test_the_first_rows():
    process = mess3()
    strings = process.sample(5, 6, seed=2)
    hidden = hide_scattered(strings, 2, seed=2)
    assert np.array_equal(
        past_only_beliefs(process, strings, hidden)[:, 0], np.tile(process.start, (5, 1))
    )
    first_symbol = process.start @ process.next_symbol_given_state
    close(
        next_symbol_probabilities(process, strings, hidden)[:, 0],
        np.tile(first_symbol, (5, 1)),
        1e-15,
    )


def test_the_hidden_run_around_each_row():
    strings = np.array([[2, 1, 0, 1, 2, 0]], dtype=np.int8)
    hidden = np.isin(np.arange(6), [1, 2, 5])[None, :]  # runs: symbols 1-2, and 5 at the end
    runs = _hidden_runs(None, strings, hidden)
    assert runs.shape == (1, 7) and runs.row.tolist() == list(range(7))
    assert runs.first.tolist() == [0, 1, 1, 1, 4, 5, 5]
    assert runs.last.tolist() == [0, 3, 3, 3, 4, 6, 6]
    assert runs.next_symbol.tolist() == [2, 1, 1, 1, 2, -1, -1]
    assert runs.next_row.tolist() == [1, 4, 4, 4, 5, 7, 7]
    runs = _hidden_runs(hidden_positions(hidden), strings, hidden)
    assert runs.shape == (3,) and runs.row.tolist() == [2, 3, 6]
    assert (runs.first.tolist(), runs.last.tolist()) == ([1, 1, 5], [3, 3, 6])
    assert (runs.next_symbol.tolist(), runs.next_row.tolist()) == ([1, 1, -1], [4, 4, 7])


def test_positions_must_fit_the_strings():
    process = mess3()
    strings = process.sample(2, 8, seed=0)
    hidden = hide_nothing(strings)
    with pytest.raises(ValueError):
        two_sided_beliefs(process, strings, hidden, at=every_position(3, 8))  # three strings
    with pytest.raises(ValueError):
        two_sided_beliefs(
            process, strings, hidden, at=Positions(np.array([0]), np.array([8]), strings=2)
        )
    before_first = Positions(np.array([0]), np.array([-1]), strings=2)
    for function in (next_symbol_probabilities, symbol_posteriors):
        with pytest.raises(ValueError):
            function(process, strings, hidden, at=before_first)


def test_inputs_are_checked():
    process = mess3()
    strings = np.array([[0, 1, 2, 0]], dtype=np.int8)
    hidden = np.array([[False, True, False, False]])
    with pytest.raises(TypeError):
        two_sided_beliefs(process, strings, hidden.astype(np.int8))
    for wrong in (strings.astype(bool), strings.astype(float)):
        with pytest.raises(TypeError):
            two_sided_beliefs(process, wrong, hidden)
    with pytest.raises(ValueError):
        two_sided_beliefs(process, strings, hidden[:, :3])
    with pytest.raises(ValueError):
        two_sided_beliefs(process, strings[0], hidden[0])
    for placeholder in (-1, 3):  # checked even at a hidden symbol
        wrong = strings.copy()
        wrong[0, 1] = placeholder
        with pytest.raises(ValueError):
            two_sided_beliefs(process, wrong, hidden)


def test_beliefs_and_read_plan_refuse_the_same_inputs_alike():
    process = mess3()
    layout = TokenLayout((0, 1, 2), start_token=3, mask_token=4)
    strings = np.array([[0, 1, 2, 0]], dtype=np.int8)
    hidden = np.array([[False, True, False, False]])
    cases = [
        (strings, hidden.tolist()),  # a list of bools is not a numpy boolean array
        (strings, hidden.astype(np.int8)),
        (strings.astype(float), hidden),
        (strings.astype(bool), hidden),
        (strings[0], hidden[0]),
        (strings, hidden[:, :3]),
        (np.array([[0, -1, 2, 0]], dtype=np.int8), hidden),
        (np.array([[0, 3, 2, 0]], dtype=np.int8), hidden),
    ]
    for wrong_strings, wrong_hidden in cases:
        with pytest.raises((TypeError, ValueError)) as from_beliefs:
            two_sided_beliefs(process, wrong_strings, wrong_hidden)
        with pytest.raises((TypeError, ValueError)) as from_read_plan:
            read_plan(wrong_strings, wrong_hidden, "bidirectional", layout)
        assert from_beliefs.type is from_read_plan.type
        assert str(from_beliefs.value) == str(from_read_plan.value)


def test_values_at_hidden_symbols_are_ignored():
    process = mess3()
    strings = process.sample(50, 16, seed=0)
    hidden = hide_scattered(strings, 5, seed=0)
    changed = np.where(hidden, (strings + 1) % 3, strings).astype(np.int8)
    for function in ALL_FUNCTIONS:
        assert np.array_equal(
            function(process, strings, hidden), function(process, changed, hidden)
        )


def test_impossible_visible_symbols_are_refused():
    process = zero_one_random()
    strings = np.array([[0, 1, 0], [0, 0, 0]], dtype=np.int8)  # string 1 is impossible
    message = r"zero probability under this process: strings \[1\]"
    with pytest.raises(ValueError, match=message):
        two_sided_beliefs(process, strings, hide_nothing(strings))
    with pytest.raises(ValueError, match=message):
        _backward(process, strings, hide_nothing(strings))
    middle_hidden = np.array([[False, False, False], [False, True, False]])
    two_sided_beliefs(process, strings, middle_hidden)  # possible once the middle is hidden


def test_a_row_where_the_passes_share_no_state_is_refused():
    # Two states that never mix, equally likely: the exact belief at every row is [0.5, 0.5].
    # After 400 symbols of each kind, each pass has lost one state below what float64 holds.
    process = Process.from_state_emissions(
        np.eye(2), np.array([[0.9, 0.1], [0.1, 0.9]]), np.array([0.5, 0.5]), "fixed state"
    )
    strings = np.array([[0] * 400 + [1] * 400])
    hidden = np.zeros_like(strings, dtype=bool)
    message = r"share no state to within float64 at a row of strings \[0\]"
    for function in (two_sided_beliefs, symbol_posteriors):
        with pytest.raises(ValueError, match=message):
            function(process, strings, hidden)
        with pytest.raises(ValueError, match=message):
            function(process, strings, hidden, at=every_position(1, 800, start=False))


@pytest.mark.parametrize("make", [mess3, zero_one_random, random_random_xor])
def test_samples_have_positive_probability(make):
    process = make()
    strings = process.sample(300, 32, seed=0)
    close(two_sided_beliefs(process, strings, hide_nothing(strings)).sum(axis=2), 1.0, 1e-12)


def test_uniform_strings_are_possible_under_mess3_only():
    strings = uniform_strings(100, 16, 2, seed=0)
    two_sided_beliefs(mess3(), strings, hide_nothing(strings))
    with pytest.raises(ValueError):
        two_sided_beliefs(zero_one_random(), strings, hide_nothing(strings))


def test_past_only_is_the_average_of_two_sided_over_the_symbols_that_follow():
    process = mess3()
    strings = np.array(list(itertools.product(range(3), repeat=5)), dtype=np.int8)
    weight = np.array([probability(process, s, np.ones(5, dtype=bool)) for s in strings])
    assert abs(weight.sum() - 1) < 1e-12
    cases = [(hide_nothing(strings), j, j + 1) for j in range(-1, 5)]  # condition on symbols 0..j
    for j in range(5):  # symbol j hidden: condition on symbols 0..j-1
        hidden = np.zeros(strings.shape, dtype=bool)
        hidden[:, j] = True
        cases.append((hidden, j, j))
    for hidden, j, shared in cases:
        two_sided = two_sided_beliefs(process, strings, hidden)[:, j + 1]
        past_only = past_only_beliefs(process, strings, hidden)[:, j + 1]
        for prefix in set(map(tuple, strings[:, :shared])):
            group = np.all(strings[:, :shared] == prefix, axis=1)
            mean = weight[group] @ two_sided[group] / weight[group].sum()
            close(past_only[group], np.broadcast_to(mean, past_only[group].shape), 1e-12)


def test_past_only_reads_out_less_than_two_sided_on_a_full_sized_condition():
    process = mess3()
    baseline = process.start  # the stationary distribution: the mean belief of the process
    strings = process.sample(35_000, 64, seed=0)
    hidden = hide_scattered(strings, 1, seed=1)
    at = hidden_positions(hidden)
    assert at.symbol[0] == 14
    one_hidden = r_squared(
        two_sided_beliefs(process, strings, hidden, at=at),
        past_only_beliefs(process, strings, hidden, at=at),
        baseline,
    )
    whole = strings[:1500]
    nothing, at = hide_nothing(whole), every_position(1500, 64)
    whole_r2 = r_squared(
        two_sided_beliefs(process, whole, nothing, at=at),
        past_only_beliefs(process, whole, nothing, at=at),
        baseline,
    )
    assert 0 < one_hidden < whole_r2 < 1
    # guards the seed scheme: it moves only if other strings or other hidden symbols are drawn
    assert abs(one_hidden - 0.7308047593933857) < 1e-12


def test_beliefs_at_positions_are_built_one_step_at_a_time():
    process = mess3()
    strings = process.sample(20_000, 64, seed=0)
    hidden = hide_scattered(strings, 1, seed=1)
    at = hidden_positions(hidden)
    tracemalloc.start()
    two_sided_beliefs(process, strings, hidden, at=at)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 110e6  # forward and backward are 31 MB each; an (N, T, S, S) array alone is 92 MB


def depths(strings, hidden, at):
    """run_depths as two plain lists, to compare with exact values."""
    runs = run_depths(strings, hidden, at)
    return runs.depth.tolist(), runs.terminal.tolist()


def test_run_depths_count_from_the_visible_symbol_before_the_run():
    strings = np.zeros((1, 8), dtype=np.int8)
    hidden = np.isin(np.arange(8), [2, 3, 6, 7])[None, :]
    runs = run_depths(strings, hidden, every_position(1, 8))
    assert isinstance(runs, RunDepths)
    assert runs.depth.dtype == np.int64 and runs.terminal.dtype == bool
    # symbols -1 .. 7; symbol 1, the visible symbol just before the first run, has depth 0
    assert runs.depth.tolist() == [0, 0, 0, 1, 2, 0, 0, 1, 2]
    assert runs.terminal.tolist() == [False] * 7 + [True, True]
    assert depths(strings, hidden, hidden_positions(hidden)) == (
        [1, 2, 1, 2],
        [False, False, True, True],
    )


@pytest.mark.parametrize(
    ("length", "hidden_at", "expected"),
    [
        pytest.param(4, [0, 1], ([1, 2], [False, False]), id="a-run-at-the-start"),
        pytest.param(5, [2, 3, 4], ([1, 2, 3], [True, True, True]), id="a-suffix"),
        pytest.param(8, [2, 4, 6], ([1, 1, 1], [False, False, False]), id="the-worked-example"),
    ],
)
def test_run_depths_at_hidden_symbols(length, hidden_at, expected):
    strings = np.zeros((1, length), dtype=np.int8)
    hidden = np.isin(np.arange(length), hidden_at)[None, :]
    assert depths(strings, hidden, hidden_positions(hidden)) == expected


def test_run_depths_of_two_strings():
    strings = np.zeros((2, 6), dtype=np.int8)
    hidden = np.array([[0, 1, 1, 0, 1, 1], [1, 0, 0, 0, 0, 1]], dtype=bool)
    positions = hidden_positions(hidden)
    assert positions.string.tolist() == [0, 0, 0, 0, 1, 1]
    assert positions.symbol.tolist() == [1, 2, 4, 5, 0, 5]
    assert depths(strings, hidden, positions) == (
        [1, 2, 1, 2, 1, 1],
        [False, False, True, True, False, True],
    )


def test_run_depths_agree_with_counting_symbol_by_symbol():
    rng = np.random.default_rng(20261210)
    strings = rng.integers(0, 3, size=(40, 12)).astype(np.int8)
    hidden = rng.random((40, 12)) < 0.5
    at = every_position(40, 12)
    runs = run_depths(strings, hidden, at)
    for k, (string, symbol) in enumerate(zip(at.string, at.symbol, strict=True)):
        depth = 0
        while symbol - depth >= 0 and hidden[string, symbol - depth]:
            depth += 1
        assert runs.depth[k] == depth
        assert runs.terminal[k] == (depth > 0 and hidden[string, symbol:].all())


def test_run_depths_refusals():
    strings = np.zeros((2, 6), dtype=np.int8)
    hidden = np.zeros((2, 6), dtype=bool)
    hidden[:, 5] = True
    at = hidden_positions(hidden)
    with pytest.raises(TypeError):  # a list of bools
        run_depths(strings, hidden.tolist(), at)
    with pytest.raises(TypeError):  # symbols that are not integers
        run_depths(strings.astype(float), hidden, at)
    with pytest.raises(ValueError):  # shapes that differ
        run_depths(strings[:, :5], hidden, at)
    with pytest.raises(ValueError):  # one axis
        run_depths(strings[0], hidden[0], at)
    with pytest.raises(ValueError):  # positions made for three strings
        run_depths(strings, hidden, Positions([0, 1], [5, 5], strings=3))
    with pytest.raises(ValueError):  # a symbol beyond the last
        run_depths(strings, hidden, Positions([0, 1], [5, 6], strings=2))
    with pytest.raises(ValueError):  # a symbol below 0 would read as the end of the string
        run_depths(np.full((2, 6), -1, dtype=np.int8), hidden, at)
    with pytest.raises(ValueError):  # at is required: without it the layout would be another
        run_depths(strings, hidden, None)
