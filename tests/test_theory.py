import numpy as np
import pytest

from belief_state_geometry import beliefs, theory
from belief_state_geometry.beliefs import (
    every_position,
    hidden_positions,
    past_only_beliefs,
    two_sided_beliefs,
)
from belief_state_geometry.masking import hide_scattered, hide_suffix, hide_terminal_share
from belief_state_geometry.processes import Process, mess3, random_random_xor, zero_one_random
from belief_state_geometry.theory import (
    belief_update_spectrum,
    contraction,
    run_law_beliefs,
    two_anchor_beliefs,
)


def uneven_mess3():
    return Process(mess3().emit_and_move, np.array([0.6, 0.3, 0.1]), "mess3 with an uneven start")


def mess3_emitting_before_it_moves():
    move = np.full((3, 3), 0.05)
    np.fill_diagonal(move, 0.9)
    report = np.full((3, 3), 0.075)
    np.fill_diagonal(report, 0.85)
    return Process(
        np.einsum("sx,su->xsu", report, move), np.full(3, 1 / 3), "mess3 emitting before it moves"
    )


PROCESSES = {
    "mess3": mess3,
    "zero_one_random": zero_one_random,
    "random_random_xor": random_random_xor,
    "mess3 with an uneven start": uneven_mess3,
}
PATTERNS = {
    "scattered 6": lambda s: hide_scattered(s, 6, seed=1),
    "scattered 32": lambda s: hide_scattered(s, 32, seed=1),
    "scattered 58": lambda s: hide_scattered(s, 58, seed=1),
    "suffix 19": lambda s: hide_suffix(s, 19),
    "terminal share": lambda s: hide_terminal_share(s, 32, 0.375, seed=1),
}
WORKED_AT_HIDDEN = [
    [0.5078042750511935, 0.44660871450232037, 0.0455870104464861],
    [0.09778556804172457, 0.8335003617668129, 0.06871407019146263],
    [0.07296105884814036, 0.5966465059827306, 0.3303924351691289],
]


def close(actual, expected, tolerance=1e-13):
    np.testing.assert_allclose(actual, expected, atol=tolerance, rtol=0)


def test_spectrum_of_the_belief_update():
    spectrum = belief_update_spectrum(mess3())
    assert spectrum.dtype == np.complex128
    assert np.array_equal(spectrum, [0.85, 0.85])
    close(
        belief_update_spectrum(zero_one_random()),
        [-0.5 - 0.8660254037844385j, -0.5 + 0.8660254037844385j],
        1e-12,
    )
    spectrum = belief_update_spectrum(random_random_xor())
    assert spectrum.shape == (4,)
    close(spectrum[:2], [-0.5 - 0.8660254037844386j, -0.5 + 0.8660254037844386j], 1e-12)
    assert np.all(np.abs(spectrum[2:]) < 1e-6)  # a defective pair at zero


def test_contraction():
    assert contraction(mess3()) == 0.85
    assert abs(contraction(mess3(hop=0.1, accuracy=0.6)) - 0.7) < 1e-12  # 1 - 3 * hop
    for process in (zero_one_random(), random_random_xor(), uneven_mess3()):
        with pytest.raises(ValueError):
            contraction(process)


@pytest.mark.parametrize("pattern", PATTERNS)
@pytest.mark.parametrize("name", PROCESSES)
def test_run_law_equals_exact_inference(name, pattern):
    process = PROCESSES[name]()
    strings = process.sample(400, 64, seed=7)
    hidden = PATTERNS[pattern](strings)
    close(run_law_beliefs(process, strings, hidden), two_sided_beliefs(process, strings, hidden))
    at = hidden_positions(hidden)
    close(
        run_law_beliefs(process, strings, hidden, at=at),
        two_sided_beliefs(process, strings, hidden, at=at),
    )


@pytest.mark.parametrize("pattern", PATTERNS)
@pytest.mark.parametrize(
    "make", [mess3, lambda: mess3(hop=0.1, accuracy=0.6)], ids=["default", "hop 0.1"]
)
def test_two_anchor_law_equals_exact_inference_for_mess3(make, pattern):
    process = make()
    strings = process.sample(400, 64, seed=7)
    hidden = PATTERNS[pattern](strings)
    close(two_anchor_beliefs(process, strings, hidden), two_sided_beliefs(process, strings, hidden))
    at = hidden_positions(hidden)
    close(
        two_anchor_beliefs(process, strings, hidden, at=at),
        two_sided_beliefs(process, strings, hidden, at=at),
    )


@pytest.mark.parametrize(
    "make", [zero_one_random, random_random_xor, uneven_mess3, mess3_emitting_before_it_moves]
)
def test_two_anchor_law_refuses_processes_it_does_not_hold_for(make):
    process = make()
    strings = process.sample(5, 16, seed=0)
    with pytest.raises(ValueError):
        two_anchor_beliefs(process, strings, hide_scattered(strings, 3, seed=0))


@pytest.mark.parametrize("law", [run_law_beliefs, two_anchor_beliefs])
def test_the_laws_check_their_inputs(law):
    process = mess3()
    strings = process.sample(4, 16, seed=0)
    hidden = hide_scattered(strings, 3, seed=0)
    with pytest.raises(TypeError):  # hidden must be boolean
        law(process, strings, hidden.astype(np.int8))
    with pytest.raises(ValueError):  # positions for five strings, four given
        law(process, strings, hidden, at=every_position(5, 16))


@pytest.mark.parametrize("law", [run_law_beliefs, two_anchor_beliefs])
def test_the_laws_read_the_passes_only_at_the_ends_of_each_hidden_run(monkeypatch, law):
    process = mess3()
    strings = process.sample(200, 64, seed=7)
    hidden = hide_terminal_share(strings, 32, 0.375, seed=1)
    exact = two_sided_beliefs(process, strings, hidden)
    forward, backward = beliefs._forward, beliefs._backward

    def forward_outside_runs(process, strings, hidden):
        rows = forward(process, strings, hidden).copy()
        rows[:, 1:][hidden] = np.nan  # rows entered by a hidden symbol
        return rows

    def backward_outside_runs(process, strings, hidden):
        rows = backward(process, strings, hidden).copy()
        if law is run_law_beliefs:
            rows[:, :-1][hidden] = np.nan  # rows whose next symbol is hidden
        else:
            rows[:, 1:][hidden] = np.nan  # rows entered by a hidden symbol
        return rows

    for module in (beliefs, theory):
        monkeypatch.setattr(module, "_forward", forward_outside_runs)
        monkeypatch.setattr(module, "_backward", backward_outside_runs)
    close(law(process, strings, hidden), exact)


def test_two_anchor_law_keeps_small_probabilities_between_long_visible_runs():
    process = mess3(hop=0)  # contraction 1: a hidden step leaves the belief where it is
    strings = np.array([[0] * 20 + [0] + [1] * 20])
    hidden = np.zeros_like(strings, dtype=bool)
    hidden[0, 20] = True
    at = hidden_positions(hidden)
    exact = two_sided_beliefs(process, strings, hidden, at=at)
    close(two_anchor_beliefs(process, strings, hidden, at=at), exact, 1e-12)
    close(two_anchor_beliefs(process, strings, hidden)[0, 21], exact[0], 1e-12)


def test_two_anchor_law_in_expanded_form_on_the_worked_example():
    process = mess3()
    strings = np.array([[0, 0, 0, 1, 1, 1, 2, 2]], dtype=np.int8)
    hidden = np.isin(np.arange(8), [2, 4, 6])[None, :]
    rate, start = contraction(process), process.start
    past = past_only_beliefs(process, strings, hidden)[0]
    for symbol, target in zip([2, 4, 6], WORKED_AT_HIDDEN, strict=True):
        first, last, run, depth = symbol, symbol + 1, 1, 1  # each hidden symbol stands alone
        left = past[first] - start  # belief row `first`: the state before the run
        only_from_last = hidden.copy()
        only_from_last[0, :last] = True
        anchor = two_sided_beliefs(process, strings, only_from_last)[0, last + 1]
        right = anchor - start  # the state entered by symbol `last`, given symbols from `last` on
        expanded = (
            1 / 9
            + (rate**depth * left + rate ** (run + 1 - depth) * right) / 3
            + rate ** (run + 1) * left * right
        )
        close(expanded / expanded.sum(), target)
    at = hidden_positions(hidden)
    close(two_anchor_beliefs(process, strings, hidden, at=at), WORKED_AT_HIDDEN)
    close(run_law_beliefs(process, strings, hidden, at=at), WORKED_AT_HIDDEN)


def test_inside_a_hidden_suffix_the_offset_from_the_start_shrinks_by_the_contraction():
    process = mess3()
    strings = process.sample(50, 64, seed=3)
    exact = two_sided_beliefs(process, strings, hide_suffix(strings, 24))
    offsets = exact[:, 40:] - process.start  # rows 40..64: the last visible symbol, then 24 hidden
    close(offsets[:, 1:], contraction(process) * offsets[:, :-1], 1e-14)
