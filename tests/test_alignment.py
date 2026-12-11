import pytest

from belief_state_geometry.beliefs import past_only_beliefs, two_sided_beliefs
from belief_state_geometry.masking import hide_nothing, hide_scattered
from belief_state_geometry.models import TokenLayout
from belief_state_geometry.probing import fit_probe
from belief_state_geometry.processes import uniform_strings
from tests.standin import StandIn

ALIGNED = 0.999  # test R² of a stand-in that holds the right belief
MISALIGNED = 0.97  # test R² that a stand-in with a convention fault must stay below

LAYOUTS = {
    ("bidirectional", "start token"): TokenLayout((0, 1, 2), start_token=3, mask_token=4),
    ("bidirectional", "no start token"): TokenLayout((10, 11, 12), None, mask_token=99),
    ("causal", "start token"): TokenLayout((0, 1, 2), start_token=3, mask_token=None),
    ("causal", "no start token"): TokenLayout((10, 11, 12), None, mask_token=None),
}
# the belief each kind of model can hold where it is read
TARGETS = {"bidirectional": two_sided_beliefs, "causal": past_only_beliefs}


def strings_and_hidden(condition):
    if condition == "one hidden":
        strings = uniform_strings(2_000, 64, 3, seed=0)
        return strings, hide_scattered(strings, 1, seed=1)
    strings = uniform_strings(200, 64, 3, seed=0)
    return strings, hide_nothing(strings)


def read_out(model, strings, shown_hidden, hidden):
    """Probe what the model holds when shown `shown_hidden`, against beliefs given `hidden`."""
    activations, positions = model.activations(strings, shown_hidden)
    targets = TARGETS[model.attention](model.process, strings, hidden, at=positions)
    return fit_probe(activations, targets, positions, seed=2)


@pytest.mark.parametrize("layout", ["start token", "no start token"])
@pytest.mark.parametrize("condition", ["one hidden", "nothing hidden"])
@pytest.mark.parametrize("attention", ["bidirectional", "causal"])
def test_a_stand_in_reads_out_the_belief_it_holds(attention, condition, layout):
    strings, hidden = strings_and_hidden(condition)
    probe = read_out(StandIn(attention, LAYOUTS[attention, layout]), strings, hidden, hidden)
    assert probe.test_r2 > ALIGNED
    assert probe.layer != "layer_0"


@pytest.mark.parametrize("condition", ["one hidden", "nothing hidden"])
@pytest.mark.parametrize("attention", ["bidirectional", "causal"])
def test_a_belief_shifted_by_one_symbol_is_caught(attention, condition):
    strings, hidden = strings_and_hidden(condition)
    model = StandIn(attention, LAYOUTS[attention, "start token"], shift=1)
    assert read_out(model, strings, hidden, hidden).test_r2 < MISALIGNED


def test_hidden_inverted_on_a_bidirectional_stand_in_is_caught():
    strings, hidden = strings_and_hidden("one hidden")
    model = StandIn("bidirectional", LAYOUTS["bidirectional", "start token"])
    assert read_out(model, strings, ~hidden, hidden).test_r2 < MISALIGNED
