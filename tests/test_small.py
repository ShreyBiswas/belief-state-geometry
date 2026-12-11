import numpy as np
import pytest
import torch
from safetensors.torch import load_file

from belief_state_geometry.beliefs import next_symbol_probabilities, symbol_posteriors
from belief_state_geometry.masking import hide_nothing, hide_scattered
from belief_state_geometry.models import CHECKPOINTS, MODELS, Activations, Model, load_model
from belief_state_geometry.processes import mess3
from belief_state_geometry.small import SmallTransformer

NAMES = ["small-masked", "small-next-token", "small-masked-seed-1", "small-next-token-seed-1"]
LAYERS = ("layer_0", "layer_1", "layer_2", "layer_3", "final_norm")


@pytest.fixture(scope="module")
def masked():
    return load_model("small-masked")


@pytest.fixture(scope="module")
def next_token():
    return load_model("small-next-token")


def one_hidden_at(symbol):
    strings = np.zeros((1, 64), dtype=np.int8)
    hidden = np.zeros((1, 64), dtype=bool)
    hidden[0, symbol] = True
    return strings, hidden


def tokens(n, seed):
    strings = mess3().sample(n, 64, seed=seed).astype(np.int64)
    return torch.from_numpy(np.concatenate([np.full((n, 1), 3), strings], axis=1))


def expected_shapes():
    shapes = {"token_embedding.weight": (5, 64), "position_embedding.weight": (65, 64)}
    for i in range(3):
        shapes |= {
            f"blocks.{i}.ln_attention.weight": (64,),
            f"blocks.{i}.ln_attention.bias": (64,),
            f"blocks.{i}.attention.in_proj_weight": (192, 64),
            f"blocks.{i}.attention.in_proj_bias": (192,),
            f"blocks.{i}.attention.out_proj.weight": (64, 64),
            f"blocks.{i}.attention.out_proj.bias": (64,),
            f"blocks.{i}.ln_mlp.weight": (64,),
            f"blocks.{i}.ln_mlp.bias": (64,),
            f"blocks.{i}.mlp.0.weight": (256, 64),
            f"blocks.{i}.mlp.0.bias": (256,),
            f"blocks.{i}.mlp.2.weight": (64, 256),
            f"blocks.{i}.mlp.2.bias": (64,),
        }
    shapes |= {"final_norm.weight": (64,), "final_norm.bias": (64,), "unembed.weight": (5, 64)}
    return shapes


def test_state_dict_names_shapes_and_size():
    state = SmallTransformer("causal").state_dict()
    assert [(k, tuple(v.shape)) for k, v in state.items()] == list(expected_shapes().items())
    assert sum(v.numel() for v in state.values()) == 154_880
    assert all(v.dtype == torch.float32 for v in state.values())


@pytest.mark.parametrize("name", NAMES)
def test_each_weights_file_loads_strictly(name):
    state = load_file(CHECKPOINTS / MODELS[name].source)
    result = SmallTransformer(MODELS[name].attention).load_state_dict(state, strict=True)
    assert not result.missing_keys and not result.unexpected_keys


# The next two tests guard the order in which SmallTransformer builds, and so draws, its modules.
# Their values are drawn by torch's random number generator, so they depend on the torch version.
@pytest.mark.parametrize(
    ("seed", "name"), [(0, "small-next-token"), (1, "small-next-token-seed-1")]
)
def test_construction_order_reproduces_the_initial_weights(seed, name):
    # A next-token model never trains input column 64 or token 4, so those rows keep their
    # initial values. Equality shows the modules are built, and drawn, in the training order.
    torch.manual_seed(seed)
    fresh = SmallTransformer("causal").state_dict()
    trained = load_file(CHECKPOINTS / MODELS[name].source)
    for key, row in [("position_embedding.weight", 64), ("token_embedding.weight", 4)]:
        assert torch.equal(fresh[key][row], trained[key][row])
    key = "position_embedding.weight"
    assert not torch.equal(fresh[key][63], trained[key][63])


def test_initial_position_row_at_seed_0():
    torch.manual_seed(0)
    row = SmallTransformer("causal").state_dict()["position_embedding.weight"][64, :4]
    expected = [0.22419242560863495, 2.0919690132141113, 0.3548891544342041, 0.3511539399623871]
    assert torch.equal(row, torch.tensor(expected))


def test_architecture_refusals():
    with pytest.raises(ValueError):
        SmallTransformer("encoder")
    with pytest.raises(ValueError):
        SmallTransformer("causal", heads=5)
    with pytest.raises(ValueError):
        SmallTransformer("causal")(torch.zeros((1, 66), dtype=torch.int64))


@pytest.mark.parametrize("attention", ["causal", "bidirectional"])
def test_forward(attention):
    torch.manual_seed(0)
    net = SmallTransformer(attention).eval()
    ids = tokens(4, seed=1)
    changed = ids.clone()
    changed[:, 10] = 4
    with torch.no_grad():
        logits, streams = net(ids)
        _, changed_streams = net(changed)
        assert torch.equal(streams[4], net.final_norm(streams[3]))
        assert torch.equal(logits, net.unembed(streams[4]))
    assert logits.shape == (4, 65, 5) and logits.dtype == torch.float32
    assert [s.shape for s in streams] == [(4, 65, 64)] * 5
    assert all(s.dtype == torch.float32 for s in streams)
    # a causal model cannot see a later token; a bidirectional one can
    earlier_unchanged = torch.equal(changed_streams[3][:, :10], streams[3][:, :10])
    assert earlier_unchanged == (attention == "causal")
    assert not torch.equal(changed_streams[3][:, 10:], streams[3][:, 10:])


@pytest.mark.parametrize("layer", [0, 2, 4])
def test_forward_add(layer):
    torch.manual_seed(0)
    net = SmallTransformer("causal").eval()
    ids = tokens(6, seed=3)
    rows = torch.arange(6)
    columns = torch.tensor([5, 10, 20, 30, 40, 64])
    vectors = torch.randn(6, 64, generator=torch.Generator().manual_seed(5))
    with torch.no_grad():
        logits, streams = net(ids)
        zero_logits, zero_streams = net(ids, add=(layer, rows, columns, torch.zeros(6, 64)))
        moved_logits, moved_streams = net(ids, add=(layer, rows, columns, vectors))
    assert torch.equal(zero_logits, logits)
    assert all(torch.equal(a, b) for a, b in zip(zero_streams, streams, strict=True))
    edited = moved_streams[layer][rows, columns]
    assert torch.equal(edited, streams[layer][rows, columns] + vectors)
    for row, column in enumerate(columns.tolist()):
        assert torch.equal(moved_logits[row, :column], logits[row, :column])
        assert not torch.equal(moved_logits[row, column], logits[row, column])


def test_a_small_model_is_a_model(masked, next_token):
    assert isinstance(masked, Model) and isinstance(next_token, Model)
    assert masked.layers == next_token.layers == LAYERS
    assert (masked.attention, next_token.attention) == ("bidirectional", "causal")


def test_activations_at_one_hidden_symbol(masked, next_token):
    strings = mess3().sample(40, 64, seed=0)
    hidden = hide_scattered(strings, 1, seed=1)
    for model in (masked, next_token):
        activations, positions = model.activations(strings, hidden)
        assert isinstance(activations, Activations) and activations.layers == LAYERS
        assert [a.shape for a in activations] == [(40, 64)] * 5
        assert all(a.dtype == np.float32 and a.flags.c_contiguous for a in activations)
        assert positions.string.tolist() == list(range(40))
        assert positions.symbol.tolist() == np.nonzero(hidden)[1].tolist()
        assert (positions.dropped, positions.strings) == (0, 40)


def test_activations_with_nothing_hidden(masked, next_token):
    strings = mess3().sample(3, 64, seed=0)
    activations, positions = masked.activations(strings, hide_nothing(strings))
    assert activations[0].shape == (195, 64) and positions.dropped == 0
    activations, positions = next_token.activations(strings, hide_nothing(strings))
    assert activations[0].shape == (192, 64) and positions.dropped == 3  # input column 64
    assert positions.symbol.tolist() == list(range(-1, 63)) * 3


@pytest.mark.parametrize("name", ["small-masked", "small-next-token"])
def test_results_do_not_depend_on_batch_size(name):
    model = load_model(name)
    strings = mess3().sample(40, 64, seed=0)
    hidden = hide_scattered(strings, 1, seed=1)
    hidden[5:30] = False  # some batches then hold no read
    activations, positions = model.activations(strings, hidden)
    log_probabilities, _ = model.log_probabilities(strings, hidden)
    model.batch_size = 7
    batched, batched_positions = model.activations(strings, hidden)
    batched_log_probabilities, _ = model.log_probabilities(strings, hidden)
    assert np.array_equal(batched_positions.string, positions.string)
    assert np.array_equal(batched_positions.symbol, positions.symbol)
    for a, b in zip(batched, activations, strict=True):
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-5)
    np.testing.assert_allclose(batched_log_probabilities, log_probabilities, rtol=0, atol=1e-5)


# The activations and log-probabilities pinned in the next three tests guard the forward pass
# against the weight files; they depend on the torch version. The exact values beside them come
# from beliefs.py and do not.
def test_next_token_log_probabilities_with_nothing_hidden(next_token):
    strings = (np.arange(64) % 3).astype(np.int8)[None]
    nothing = hide_nothing(strings)
    log_probabilities, positions = next_token.log_probabilities(strings, nothing)
    assert log_probabilities.shape == (64, 3) and log_probabilities.dtype == np.float64
    assert positions.symbol.tolist() == list(range(64)) and positions.dropped == 0
    first = [-1.1245944305, -1.0857510483, -1.0859909794]
    last = [-1.7441867822, -1.2504278504, -0.6183538818]
    np.testing.assert_allclose(log_probabilities[[0, 63]], [first, last], rtol=0, atol=1e-5)
    own = log_probabilities[np.arange(64), strings[0]]
    assert -own.mean() == pytest.approx(1.7407733043, abs=1e-5)
    # the same positions index the exact next-symbol distribution
    exact = np.log(next_symbol_probabilities(mess3(), strings, nothing, at=positions))
    expected = [-1.6957234999, -1.2886694099, -0.6145277791]
    np.testing.assert_allclose(exact[63], expected, rtol=0, atol=1e-9)
    assert -exact[np.arange(64), strings[0]].mean() == pytest.approx(1.6890878846, abs=1e-9)


def test_masked_model_at_symbol_32_of_a_string_of_zeros(masked):
    strings, hidden = one_hidden_at(32)
    activations, positions = masked.activations(strings, hidden)
    assert positions.symbol.tolist() == [32]
    sums = [float(layer[0].astype(np.float64).sum()) for layer in activations]
    expected = [0.8853244781, 4.3725525886, -29.9868576527, -73.45108217, 2.225704345]
    np.testing.assert_allclose(sums, expected, rtol=0, atol=1e-3)
    expected = [-1.5698702, -0.5754602, -3.1637695]
    np.testing.assert_allclose(activations[0][0, :3], expected, rtol=0, atol=1e-6)
    log_probabilities, same = masked.log_probabilities(strings, hidden)
    assert same.symbol.tolist() == [32]
    expected = [-0.1790102837, -2.4570499775, -2.5483063576]
    np.testing.assert_allclose(log_probabilities[0], expected, rtol=0, atol=1e-5)
    exact = np.log(symbol_posteriors(mess3(), strings, hidden, at=positions))
    expected = [-0.1693257436, -2.5525466465, -2.5525466465]
    np.testing.assert_allclose(exact[0], expected, rtol=0, atol=1e-9)


def test_next_token_model_at_symbol_32_of_a_string_of_zeros(next_token):
    strings, hidden = one_hidden_at(32)
    activations, positions = next_token.activations(strings, hidden)
    assert positions.symbol.tolist() == [32]
    sums = [float(layer[0].astype(np.float64).sum()) for layer in activations]
    expected = [9.7598308921, 8.8585402071, -24.102318659, -47.402058363, 0.026412414775]
    np.testing.assert_allclose(sums, expected, rtol=0, atol=1e-3)
    log_probabilities, _ = next_token.log_probabilities(strings, hidden)
    expected = [-0.2637890711, -2.1812999979, -2.1288858786]
    np.testing.assert_allclose(log_probabilities[0], expected, rtol=0, atol=1e-5)
    exact = np.log(next_symbol_probabilities(mess3(), strings, hidden, at=positions))
    expected = [-0.2672794218, -2.1432727101, -2.1432727101]
    np.testing.assert_allclose(exact[0], expected, rtol=0, atol=1e-9)


def test_log_probabilities_keep_the_mass_outside_the_symbols(masked, next_token):
    strings = mess3().sample(200, 64, seed=11)
    cases = [(masked, hide_scattered(strings, 1, seed=12)), (next_token, hide_nothing(strings))]
    for model, hidden in cases:
        log_probabilities, _ = model.log_probabilities(strings, hidden)
        shortfall = 1 - np.exp(log_probabilities).sum(axis=1)
        assert 0 < shortfall.max() < 1e-4 and shortfall.min() > -1e-12


def test_small_model_refusals(masked):
    strings = np.zeros((1, 64), dtype=np.int8)
    with pytest.raises(ValueError):  # a masked model would see the symbol it predicts
        masked.log_probabilities(strings, hide_nothing(strings))
    longer = np.zeros((1, 65), dtype=np.int8)
    with pytest.raises(ValueError):  # 66 input columns, 65 positions
        masked.activations(longer, hide_nothing(longer))


def test_log_probabilities_with_an_added_vector(next_token):
    strings = mess3().sample(20, 64, seed=3)
    hidden = hide_scattered(strings, 1, seed=4)
    plain, positions = next_token.log_probabilities(strings, hidden)
    _, read = next_token.activations(strings, hidden)
    # one hidden symbol per string: the add vectors follow the same positions as the activations
    assert np.array_equal(positions.string, read.string)
    assert np.array_equal(positions.symbol, read.symbol)
    zeros = np.zeros((20, 64), dtype=np.float32)
    unmoved, _ = next_token.log_probabilities(strings, hidden, add=("layer_2", zeros))
    assert np.array_equal(unmoved, plain)
    vectors = np.random.default_rng(5).standard_normal((20, 64)).astype(np.float32)
    moved, _ = next_token.log_probabilities(strings, hidden, add=("layer_2", vectors))
    assert (np.abs(moved - plain).max(axis=1) > 0).all()
    wrong = [
        ("layer_9", vectors),
        ("layer_2", vectors[:19]),
        ("layer_2", vectors.astype(np.float64)),
    ]
    for add in wrong:
        with pytest.raises(ValueError):
            next_token.log_probabilities(strings, hidden, add=add)


def test_release_drops_the_weights():
    model = load_model("small-masked")
    strings, hidden = one_hidden_at(3)
    model.release()
    with pytest.raises(RuntimeError, match="small-masked"):
        model.activations(strings, hidden)
    with pytest.raises(RuntimeError, match="small-masked"):
        model.log_probabilities(strings, hidden)
    model.release()
