import numpy as np
import pytest

from belief_state_geometry.beliefs import hidden_positions, symbol_posteriors, two_sided_beliefs
from belief_state_geometry.masking import hide_scattered
from belief_state_geometry.processes import (
    Process,
    generator,
    mess3,
    random_random_xor,
    uniform_strings,
    zero_one_random,
)


def first_draws(seed, purpose="x"):
    return generator(seed, purpose).random(4)


def test_an_int_seed_and_a_one_part_tuple_give_the_same_draws():
    assert np.array_equal(first_draws(0), first_draws((0,)))
    assert np.array_equal(first_draws(np.int64(3)), first_draws(3))
    generator(2**32 - 1, "x")


def test_different_seeds_or_purposes_give_different_draws():
    assert not np.array_equal(first_draws(2), first_draws((2, 0)))
    assert not np.array_equal(first_draws((1, 2)), first_draws((1, 2, 0)))
    assert not np.array_equal(first_draws(0, "a"), first_draws(0, "b"))


@pytest.mark.parametrize(
    "seed", [(), True, np.True_, (1, True), 1.5, -1, 2**32, (0, 2**32), [1, 2], None]
)
def test_bad_seeds_are_refused(seed):
    with pytest.raises(ValueError):
        generator(seed, "x")


def test_mess3_numbers():
    process = mess3()
    assert (process.name, process.symbols, process.states) == ("mess3", 3, 3)
    distinct = {
        float.fromhex(h)
        for h in (
            "0x1.87ae147ae147bp-1",
            "0x1.5c28f5c28f5c3p-5",
            "0x1.147ae147ae149p-4",
            "0x1.eb851eb851ebap-9",
        )
    }
    assert set(np.unique(process.emit_and_move).tolist()) == distinct
    np.testing.assert_allclose(
        process.emit_and_move,
        [
            [[0.765, 0.00375, 0.00375], [0.0425, 0.0675, 0.00375], [0.0425, 0.00375, 0.0675]],
            [[0.0675, 0.0425, 0.00375], [0.00375, 0.765, 0.00375], [0.00375, 0.0425, 0.0675]],
            [[0.0675, 0.00375, 0.0425], [0.00375, 0.0675, 0.0425], [0.00375, 0.00375, 0.765]],
        ],
        atol=1e-12,
        rtol=0,
    )
    assert np.array_equal(
        process.transition,
        [
            [0.9, 0.05000000000000001, 0.05],
            [0.05000000000000001, 0.9, 0.05],
            [0.05000000000000001, 0.05000000000000001, 0.9],
        ],
    )
    assert np.array_equal(
        process.next_symbol_given_state,
        [
            [0.7725000000000001, 0.11375000000000002, 0.11375000000000002],
            [0.11375000000000002, 0.7725000000000001, 0.11375000000000002],
            [0.11375000000000002, 0.11375000000000002, 0.7725],
        ],
    )
    assert np.array_equal(process.start, np.full(3, 1 / 3))
    np.testing.assert_allclose(
        process.start @ process.transition, process.start, atol=1e-15, rtol=0
    )


def test_mess3_parameters_are_used():
    process = mess3(hop=0.1, accuracy=0.6)
    move = np.full((3, 3), 0.1)
    np.fill_diagonal(move, 0.8)
    report = np.full((3, 3), 0.2)
    np.fill_diagonal(report, 0.6)
    np.testing.assert_allclose(process.transition, move, atol=1e-15, rtol=0)
    np.testing.assert_allclose(process.next_symbol_given_state, move @ report, atol=1e-15, rtol=0)


def test_from_state_emissions_moves_then_the_state_entered_emits():
    process = Process.from_state_emissions(
        np.array([[0.2, 0.8], [0.6, 0.4]]),
        np.array([[1.0, 0.0], [0.3, 0.7]]),
        np.array([0.5, 0.5]),
        "two",
    )
    np.testing.assert_allclose(
        process.emit_and_move, [[[0.2, 0.24], [0.6, 0.12]], [[0.0, 0.56], [0.0, 0.28]]], atol=1e-15
    )
    np.testing.assert_allclose(process.transition, [[0.2, 0.8], [0.6, 0.4]], atol=1e-15)
    np.testing.assert_allclose(
        process.next_symbol_given_state, [[0.44, 0.56], [0.72, 0.28]], atol=1e-15
    )


def test_zero_one_random_numbers():
    process = zero_one_random(0.2)
    expected = np.zeros((2, 3, 3))
    expected[0, 0, 1] = expected[1, 1, 2] = 1.0
    expected[0, 2, 0], expected[1, 2, 0] = 0.2, 0.8
    np.testing.assert_allclose(process.emit_and_move, expected, atol=1e-15, rtol=0)
    default = zero_one_random()
    assert default.name == "zero_one_random"
    assert np.array_equal(default.start, np.full(3, 1 / 3))
    assert np.array_equal(default.start @ default.transition, default.start)


def test_random_random_xor_numbers():
    process = random_random_xor(0.3, 0.8)
    expected = np.zeros((2, 5, 5))
    expected[0, 0, 1], expected[1, 0, 2] = 0.3, 0.7
    expected[0, 1, 4], expected[1, 1, 3] = 0.8, 0.2
    expected[0, 2, 3], expected[1, 2, 4] = 0.8, 0.2
    expected[1, 3, 0] = expected[0, 4, 0] = 1.0
    np.testing.assert_allclose(process.emit_and_move, expected, atol=1e-15, rtol=0)
    np.testing.assert_allclose(
        process.start @ process.transition, process.start, atol=1e-15, rtol=0
    )
    default = random_random_xor()
    assert default.name == "random_random_xor"
    assert np.array_equal(default.start, [1 / 3, 1 / 6, 1 / 6, 1 / 6, 1 / 6])
    assert np.array_equal(default.start @ default.transition, default.start)


def test_bad_parameters_are_refused():
    for make in (lambda: zero_one_random(1.5), lambda: mess3(hop=0.6), lambda: mess3(accuracy=1.2)):
        with pytest.raises(ValueError):
            make()


@pytest.mark.parametrize(
    "emit_and_move, start",
    [
        (np.full((3, 3), 1 / 3), np.full(3, 1 / 3)),  # not three-dimensional
        (np.full((2, 3, 2), 0.25), np.full(3, 1 / 3)),  # the two state axes differ
        (mess3().emit_and_move * 1.01, np.full(3, 1 / 3)),  # a state's mass is not 1
        (mess3().emit_and_move, np.full(2, 0.5)),  # start of the wrong length
        (mess3().emit_and_move, np.array([1.2, -0.1, -0.1])),  # negative start
        (mess3().emit_and_move, np.array([0.5, 0.3, 0.3])),  # start does not sum to 1
    ],
)
def test_inconsistent_numbers_are_refused(emit_and_move, start):
    with pytest.raises(ValueError):
        Process(emit_and_move, start, "bad")


def test_a_process_copies_and_freezes_its_numbers():
    tensor = mess3().emit_and_move.copy()
    process = Process(tensor, np.full(3, 1 / 3), "copy")
    tensor[0, 0, 0] = 5.0
    assert process.emit_and_move[0, 0, 0] == mess3().emit_and_move[0, 0, 0]
    with pytest.raises(ValueError):
        process.emit_and_move[0, 0, 0] = 1.0
    with pytest.raises(ValueError):
        process.start[0] = 1.0


def test_sample_values_for_fixed_seeds():
    expected = np.array(
        [
            [0, 1, 0, 2, 2, 2, 2, 2],
            [2, 2, 2, 1, 1, 1, 1, 0],
            [2, 2, 2, 0, 1, 1, 2, 1],
            [2, 2, 2, 2, 2, 2, 2, 2],
        ],
        dtype=np.int8,
    )
    strings = mess3().sample(4, 8, seed=0)
    assert strings.dtype == np.int8
    assert np.array_equal(strings, expected)
    assert np.array_equal(mess3().sample(1000, 8, seed=0)[:4], expected)  # same first rows
    assert np.array_equal(mess3().sample(35_000, 64, seed=0)[0, :8], expected[0])
    assert np.array_equal(
        mess3().sample(3, 8, seed=(0, 1)),
        [[2, 2, 2, 2, 2, 2, 2, 2], [0, 0, 0, 0, 0, 2, 2, 2], [1, 1, 1, 1, 1, 1, 1, 0]],
    )
    assert np.array_equal(
        zero_one_random().sample(2, 8, seed=0), [[1, 0, 1, 1, 0, 1, 0, 0], [0, 1, 1, 0, 1, 0, 0, 1]]
    )
    assert np.array_equal(
        random_random_xor().sample(2, 8, seed=0),
        [[1, 1, 1, 1, 0, 0, 0, 0], [1, 1, 0, 0, 1, 1, 0, 0]],
    )


def test_sample_frequencies():
    strings = mess3().sample(4000, 64, seed=0)
    np.testing.assert_allclose(
        np.bincount(strings.ravel(), minlength=3) / strings.size, 1 / 3, atol=0.02
    )
    np.testing.assert_allclose(np.bincount(strings[:, 0], minlength=3) / 4000, 1 / 3, atol=0.03)
    zeros = (zero_one_random(0.2).sample(2000, 30, seed=0) == 0).mean()
    assert abs(zeros - 0.4) < 0.01  # (1 + 0.2) / 3: one symbol in three is drawn


def zero_one_phase(string, phase):
    return np.all(string[phase::3] == 0) and np.all(string[(phase + 1) % 3 :: 3] == 1)


def xor_phase(string, phase):
    triples = string[phase:][: (len(string) - phase) // 3 * 3].reshape(-1, 3)
    return np.all(triples[:, 0] ^ triples[:, 1] == triples[:, 2])


def test_samples_never_take_an_impossible_move():
    assert all(
        any(zero_one_phase(s, p) for p in range(3))
        for s in zero_one_random().sample(500, 30, seed=1)
    )
    assert all(
        any(xor_phase(s, p) for p in range(3)) for s in random_random_xor().sample(500, 30, seed=1)
    )


def test_sample_sizes():
    assert mess3().sample(0, 8, seed=0).shape == (0, 8)
    for n, length in ((-1, 8), (2, 0)):
        with pytest.raises(ValueError):
            mess3().sample(n, length, seed=0)


def one_symbol_always(symbols):
    """A one-state process that emits its last symbol at every step."""
    emit_and_move = np.zeros((symbols, 1, 1))
    emit_and_move[-1] = 1.0
    return Process(emit_and_move, np.ones(1), f"symbol {symbols - 1} always")


def test_sample_refuses_more_symbols_than_int8_holds():
    assert one_symbol_always(127).sample(1, 3, seed=0).tolist() == [[126, 126, 126]]
    for symbols in (128, 129):
        with pytest.raises(ValueError, match=f"1 <= symbols <= 127, not {symbols}"):
            one_symbol_always(symbols).sample(1, 3, seed=0)


def test_uniform_strings():
    strings = uniform_strings(2, 8, 3, seed=0)
    assert strings.dtype == np.int8
    assert np.array_equal(strings, [[0, 1, 1, 0, 2, 1, 0, 2], [2, 2, 1, 2, 0, 0, 0, 2]])
    assert np.array_equal(uniform_strings(1000, 8, 3, seed=0)[:2], strings)
    many = uniform_strings(3000, 20, 4, seed=1)
    np.testing.assert_allclose(np.bincount(many.ravel(), minlength=4) / many.size, 0.25, atol=0.01)
    for n, length, symbols in ((-1, 8, 3), (2, 0, 3), (2, 8, 0), (2, 8, 128)):
        with pytest.raises(ValueError):
            uniform_strings(n, length, symbols, seed=0)


def test_the_symbol_given_the_state_entered():
    law = mess3(hop=0.1, accuracy=0.7).symbol_given_state_entered
    assert law.shape == (3, 3) and law.dtype == np.float64
    np.testing.assert_allclose(law, np.where(np.eye(3, dtype=bool), 0.7, 0.15), rtol=0, atol=1e-15)
    rng = generator(0, "test law")
    transition = rng.dirichlet(np.ones(4), size=4)
    emission = rng.dirichlet(np.ones(3), size=4)
    built = Process.from_state_emissions(transition, emission, np.full(4, 0.25), "built")
    np.testing.assert_allclose(built.symbol_given_state_entered, emission, rtol=0, atol=1e-15)
    # entering phase 0 draws the random symbol; entering phases 1 and 2 emits 0 and 1
    expected = np.array([[0.25, 0.75], [1.0, 0.0], [0.0, 1.0]])
    np.testing.assert_allclose(
        zero_one_random(0.25).symbol_given_state_entered, expected, rtol=0, atol=1e-15
    )


def test_a_symbol_that_depends_on_the_state_left_is_refused():
    # random_random_xor enters state 3 on a 1 from state 1 and on a 0 from state 2
    with pytest.raises(ValueError, match="depends on more than the state entered"):
        random_random_xor().symbol_given_state_entered
    emit_and_move = np.zeros((2, 2, 2))
    emit_and_move[0, :, 0] = 1.0  # state 1 is never entered
    with pytest.raises(ValueError, match="never entered"):
        Process(emit_and_move, np.array([0.5, 0.5]), "stuck").symbol_given_state_entered


@pytest.mark.parametrize("process", [mess3(), zero_one_random()], ids=lambda process: process.name)
def test_a_belief_about_the_state_entered_implies_the_symbol_posterior(process):
    strings = process.sample(200, 16, seed=0)
    hidden = hide_scattered(strings, 3, seed=1)
    positions = hidden_positions(hidden)
    implied = (
        two_sided_beliefs(process, strings, hidden, at=positions)
        @ process.symbol_given_state_entered
    )
    # 2.3e-16 for mess3 when this test was written
    np.testing.assert_allclose(
        implied, symbol_posteriors(process, strings, hidden, at=positions), rtol=0, atol=1e-14
    )
