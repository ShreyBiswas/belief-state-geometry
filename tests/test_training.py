import ast
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from belief_state_geometry import training
from belief_state_geometry.masking import hide_each_count, hide_nothing
from belief_state_geometry.models import MASKED, NEXT_TOKEN, TokenLayout, read_plan
from belief_state_geometry.processes import mess3
from belief_state_geometry.small import SmallTransformer
from belief_state_geometry.statistics import masked_loss_gap
from belief_state_geometry.training import (
    BETAS,
    EPSILON,
    WEIGHT_DECAY,
    hide_at_random_rate,
    masked_loss,
    next_token_loss,
    train,
)

STRINGS = np.array([[0, 1, 2, 0], [2, 2, 1, 0]], dtype=np.int8)
HIDDEN = np.array([[True, False, False, False], [True, True, False, True]])
WEIGHTS = np.array([2.0, 4.0])
NO_START = TokenLayout((0, 1, 2), start_token=None, mask_token=None)
NO_START_MASKED = TokenLayout((0, 1, 2), start_token=None, mask_token=4)
ROOT = Path(training.__file__).resolve().parents[1]


def zero(tokens):
    """Equal logits for all five tokens: a uniform model."""
    return torch.zeros(*tokens.shape, 5)


def stay(tokens):
    """Logit 30 at each column on the token that column holds."""
    return torch.zeros(*tokens.shape, 5).scatter_(2, tokens[..., None], 30.0)


def peek(tokens):
    """Logit 30 at each column on the token of the next column: a perfect next-token predictor."""
    logits = torch.zeros(*tokens.shape, 5)
    logits[:, :-1].scatter_(2, tokens[:, 1:, None], 30.0)
    return logits


def oracle(start_token):
    """Logit 30 at each column on the token of the symbol there, hidden or not.

    With a start token the symbols sit one column to the right; given to a layout without one,
    this oracle is one column off.
    """
    true = torch.tensor(STRINGS, dtype=torch.int64)
    if start_token is not None:
        true = torch.cat([torch.full((len(true), 1), start_token), true], dim=1)

    def forward(tokens):
        return torch.zeros(*tokens.shape, 5).scatter_(2, true[:, : tokens.shape[1], None], 30.0)

    return forward


def gradient_columns(loss, columns):
    """The input columns whose logits receive a gradient from the loss of a forward."""
    leaf = torch.randn(
        2, columns, 5, generator=torch.Generator().manual_seed(3), requires_grad=True
    )
    loss(lambda tokens: leaf).backward()
    return (leaf.grad.abs().sum(dim=2) > 0).int().tolist()


def imported(path):
    """The modules a source file imports, by dotted name, and every name it imports from one."""
    names = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            names |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            names |= {node.module or ""} | {f"{node.module}.{alias.name}" for alias in node.names}
    return names


def test_a_uniform_model_scores_ln_5_on_the_next_token_objective():
    for layout in (MASKED, NEXT_TOKEN, NO_START):
        loss = next_token_loss(zero, STRINGS, layout)
        assert loss.shape == () and loss.item() == pytest.approx(math.log(5), abs=1e-6)


def test_the_next_token_objective_reads_each_column_against_the_symbol_after_it():
    assert next_token_loss(peek, STRINGS, NEXT_TOKEN).item() == pytest.approx(0.0, abs=1e-6)
    assert next_token_loss(peek, STRINGS, NO_START).item() == pytest.approx(0.0, abs=1e-6)
    # a model that repeats its input: 7 of 8 targets wrong with a start token, each costing 30
    assert next_token_loss(stay, STRINGS, NEXT_TOKEN).item() == pytest.approx(26.25, abs=1e-4)
    # without a start token symbol 0 is no target: 5 of 6 wrong
    assert next_token_loss(stay, STRINGS, NO_START).item() == pytest.approx(25.0, abs=1e-4)


def test_a_uniform_model_on_the_masked_objective():
    loss = masked_loss(zero, STRINGS, HIDDEN, WEIGHTS, MASKED)
    # (2 x 1 + 4 x 3) ln 5 / T / 2 strings, T = 4: each string's weight times its hidden count
    assert loss.shape == () and loss.dtype == torch.float64
    assert loss.item() == pytest.approx(1.75 * math.log(5), abs=1e-6)
    some_hidden = HIDDEN.copy()
    some_hidden[0] = False
    # a string with nothing hidden adds 0 and still counts among the 2 strings: 4 x 3 ln 5 / 4 / 2
    assert masked_loss(zero, STRINGS, some_hidden, WEIGHTS, MASKED).item() == pytest.approx(
        1.5 * math.log(5), abs=1e-6
    )


def test_the_masked_objective_reads_each_hidden_symbol_at_its_own_column():
    assert masked_loss(oracle(3), STRINGS, HIDDEN, WEIGHTS, MASKED).item() == pytest.approx(
        0.0, abs=1e-4
    )
    # the model sees the mask token, so repeating its input gets every hidden symbol wrong
    assert masked_loss(stay, STRINGS, HIDDEN, WEIGHTS, MASKED).item() == pytest.approx(
        52.5, abs=1e-4
    )
    assert masked_loss(
        oracle(None), STRINGS, HIDDEN, WEIGHTS, NO_START_MASKED
    ).item() == pytest.approx(0.0, abs=1e-4)
    # one column off without a start token: 3 of the 4 hidden symbols wrong
    assert masked_loss(
        oracle(3), STRINGS, HIDDEN, WEIGHTS, NO_START_MASKED
    ).item() == pytest.approx(37.5, abs=1e-4)


def test_half_precision_logits_are_scored_in_float32():
    # In float16 the mean of 65,536 cross-entropies of ln 5 overflows to NaN, and a logit
    # difference of 120,000 gives an infinite cross-entropy; both objectives read in float32.
    def uniform(tokens):
        return torch.zeros(*tokens.shape, 5, dtype=torch.float16)

    loss = next_token_loss(uniform, np.zeros((1024, 64), dtype=np.int8), NEXT_TOKEN)
    assert loss.dtype == torch.float32 and loss.item() == pytest.approx(math.log(5), abs=1e-6)

    def far_apart(tokens):
        logits = torch.zeros(*tokens.shape, 5, dtype=torch.float16)
        logits[..., 0], logits[..., 1] = -60_000, 60_000
        return logits

    strings = np.zeros((2, 1), dtype=np.int8)
    loss = masked_loss(far_apart, strings, np.ones((2, 1), dtype=bool), np.ones(2), MASKED)
    # each string's one hidden symbol 0 costs 60,000 - (-60,000) nats
    assert loss.item() == 120_000


def test_the_masked_objective_divides_by_the_length_not_by_the_hidden_count():
    logits = torch.zeros(1, 4, 5)
    logits[0, 1, 0] = math.log(2.0)
    hidden = np.array([[True, False, True]])
    loss = masked_loss(
        lambda tokens: logits, np.array([[0, 1, 2]], dtype=np.int8), hidden, np.array([4.0]), MASKED
    )
    # 4 (ln 3 + ln 5) / 3; dividing by the 2 hidden symbols would give 5.4161
    assert loss.item() == pytest.approx(4 * math.log(15) / 3, abs=1e-6)


def test_only_the_columns_read_receive_a_gradient():
    hidden = np.array([[False, True, False, False], [False, False, False, True]])

    def masked(layout):
        return lambda forward: masked_loss(forward, STRINGS, hidden, np.ones(2), layout)

    assert gradient_columns(masked(MASKED), 5) == [[0, 0, 1, 0, 0], [0, 0, 0, 0, 1]]
    assert gradient_columns(masked(NO_START_MASKED), 4) == [[0, 1, 0, 0], [0, 0, 0, 1]]
    # next-token: every column but the last, which holds the last symbol and predicts nothing
    assert (
        gradient_columns(lambda forward: next_token_loss(forward, STRINGS, NEXT_TOKEN), 5)
        == [[1, 1, 1, 1, 0]] * 2
    )
    assert (
        gradient_columns(lambda forward: next_token_loss(forward, STRINGS, NO_START), 4)
        == [[1, 1, 1, 0]] * 2
    )


def test_a_batch_with_nothing_hidden_has_loss_zero_and_a_gradient_path():
    # the hiding law hides nothing in this one-symbol batch; nothing is drawn again
    strings = np.zeros((1, 1), dtype=np.int8)
    hidden, weights = hide_at_random_rate(strings, seed=1)
    assert not hidden.any()
    leaf = torch.randn(1, 2, 5, generator=torch.Generator().manual_seed(3), requires_grad=True)
    loss = masked_loss(lambda tokens: leaf, strings, hidden, weights, MASKED)
    # the weighted sum over hidden symbols is empty: exactly 0, and still connected to the logits
    assert loss.item() == 0.0 and loss.requires_grad
    loss.backward()
    assert leaf.grad is not None and not leaf.grad.any()


def test_the_masked_objective_refuses_a_hidden_symbol_the_layout_cannot_read():
    # trained on the columns below 4 only: the hidden symbol 3 of string 1 sits in column 4, and
    # dropping it would lose a target while the string's weight and the divisor stay
    short = TokenLayout((0, 1, 2), start_token=3, mask_token=4, trained_columns=4)
    with pytest.raises(ValueError, match="cannot read 1 of the hidden symbols"):
        masked_loss(zero, STRINGS, HIDDEN, WEIGHTS, short)


def test_objective_refusals():
    with pytest.raises(TypeError):  # hidden must be a numpy bool array
        masked_loss(zero, STRINGS, HIDDEN.tolist(), WEIGHTS, MASKED)
    with pytest.raises(ValueError):  # a bidirectional model needs a mask token
        masked_loss(zero, STRINGS, HIDDEN, WEIGHTS, NEXT_TOKEN)
    for weights in (
        np.array([2, 4]),
        np.ones(3),
        np.array([1.0, np.nan]),
        np.array([1.0, 0.0]),
        np.array([1.0, -1.0]),
    ):
        with pytest.raises(ValueError):  # float, one per string, finite and positive
            masked_loss(zero, STRINGS, HIDDEN, weights, MASKED)
    with pytest.raises(ValueError):  # logits over fewer tokens than the layout uses
        next_token_loss(lambda tokens: torch.zeros(*tokens.shape, 3), STRINGS, NEXT_TOKEN)
    with pytest.raises(ValueError):  # logits for another number of columns
        next_token_loss(lambda tokens: torch.zeros(2, 3, 5), STRINGS, NEXT_TOKEN)
    # one symbol, no start token
    with pytest.raises(ValueError, match="no symbol can be predicted"):
        next_token_loss(zero, STRINGS[:, :1], NO_START)


def costs_more_with_more_hidden(tokens):
    """Logits whose cost at a hidden symbol grows with the row's mask tokens and the column.

    The symbol tokens have logit 0 and the start and mask tokens m + column / 2, m being the
    row's mask tokens, so a hidden symbol costs ln(3 + 2 exp(m + column / 2)) whatever it is.
    """
    hidden_count = (tokens == MASKED.mask_token).sum(dim=1, keepdim=True)
    other = (hidden_count + 0.5 * torch.arange(tokens.shape[1])).to(torch.float64)
    logits = torch.zeros(*tokens.shape, 5, dtype=torch.float64)
    logits[..., 3:] = other[..., None]
    return logits


def test_the_mean_of_the_masked_objective_is_the_stratified_design():
    # Under the hiding law with no floor on the rate, the number hidden is uniform on 0 .. T and
    # the weight 1 / rate cancels the chance of each symbol, so the objective's mean is the mean
    # over hidden counts 1 .. T of the mean cost per hidden symbol: the model loss of
    # masked_loss_gap on the design of hide_each_count. Strings of 4 symbols.
    process, length = mess3(), 4
    losses = []
    for batch in range(100):
        strings = process.sample(2_000, length, seed=(7, batch))
        hidden, weights = hide_at_random_rate(strings, seed=(7, batch))
        loss = masked_loss(costs_more_with_more_hidden, strings, hidden, weights, MASKED)
        losses.append(loss.item())
    law, law_error = np.mean(losses), np.std(losses, ddof=1) / math.sqrt(len(losses))

    strings = process.sample(5_000 * length, length, seed=8)
    hidden = hide_each_count(strings, seed=9)
    tokens, columns, positions = read_plan(strings, hidden, "bidirectional", MASKED)
    logits = costs_more_with_more_hidden(torch.from_numpy(tokens))
    read = torch.log_softmax(logits, dim=-1).numpy()[positions.string, columns][:, :3]
    design = masked_loss_gap(read, np.full(read.shape, 1 / 3), strings, positions)
    # the optimum is uniform, so the gap's standard error is that of the model loss
    tolerance = 4 * math.hypot(law_error, design.standard_error)
    assert abs(law - design.model_loss) < tolerance  # 4.531 ± 0.018 against 4.506 ± 0.002
    # a mean pooled over hidden symbols weighs the strings that hide more symbols more: 4.982
    pooled = -read[np.arange(len(read)), strings[positions.string, positions.symbol]].mean()
    assert abs(pooled - law) > 3 * tolerance


def test_the_hiding_law_is_pinned():
    hidden, weights = hide_at_random_rate(np.zeros((3, 5), dtype=np.int8), seed=0)
    # the law with its purpose string "masked_hiding": another draw changes these values
    assert hidden.dtype == np.bool_ and weights.dtype == np.float64
    assert hidden.astype(int).tolist() == [[1, 0, 0, 1, 1], [1, 0, 0, 0, 0], [1, 1, 1, 0, 1]]
    np.testing.assert_allclose(
        weights, [1.3889962320083522, 3.745845731890523, 1.8486035046416551], rtol=0, atol=1e-15
    )
    floored_hidden, floored = hide_at_random_rate(
        np.zeros((3, 5), dtype=np.int8), seed=0, floor=1e-3
    )
    # the same uniforms against a slightly higher chance
    assert np.array_equal(floored_hidden, hidden)
    np.testing.assert_allclose(
        floored, [1.3884561278063268, 3.7355883824744063, 1.8470361033311684], rtol=0, atol=1e-15
    )
    first_two, first_weights = hide_at_random_rate(np.zeros((2, 5), dtype=np.int8), seed=0)
    # row i is the same however many rows are drawn
    assert np.array_equal(first_two, hidden[:2]) and np.array_equal(first_weights, weights[:2])


@pytest.mark.parametrize("floor", [0.0, 1e-3])
def test_the_hiding_law_hides_half_the_symbols_on_average(floor):
    hidden, weights = hide_at_random_rate(
        np.zeros((20_000, 64), dtype=np.int8), seed=5, floor=floor
    )
    assert abs(hidden.mean() - ((1 - floor) / 2 + floor)) < 0.01  # the mean chance of a symbol
    assert weights.min() >= 1.0 and (floor == 0.0 or weights.max() <= 1 / floor)
    # a string hides nothing with chance about 1 / 65, and is not drawn again
    assert 240 <= np.count_nonzero(~hidden.any(axis=1)) <= 360


def test_hiding_refusals():
    for floor in (1.0, -0.1):
        with pytest.raises(ValueError):
            hide_at_random_rate(np.zeros((3, 5), dtype=np.int8), seed=0, floor=floor)
    with pytest.raises(ValueError):  # strings have two axes
        hide_at_random_rate(np.zeros(5, dtype=np.int8), seed=0)


def test_the_first_batch_of_a_fresh_small_model():
    strings = mess3().sample(64, 64, seed=(0, 1))  # the strings of step 1 under seed 0
    torch.manual_seed(0)
    module = SmallTransformer("causal")
    loss = next_token_loss(lambda tokens: module(tokens)[0], strings, NEXT_TOKEN)
    # regression guard: the sampler, the initial weights and the next-token objective together
    assert loss.item() == pytest.approx(1.8416606187820435, abs=1e-6)
    hidden, weights = hide_at_random_rate(strings, seed=(0, 1))
    assert hidden.sum() == 2_176 and weights.max() == pytest.approx(254.17872389019348, abs=1e-9)
    torch.manual_seed(0)
    module = SmallTransformer("bidirectional")
    loss = masked_loss(lambda tokens: module(tokens)[0], strings, hidden, weights, MASKED)
    # regression guard: the same with the hiding law and the masked objective
    assert loss.item() == pytest.approx(1.7304154780591186, abs=1e-6)


def test_training_imports_no_pretrained_library_and_only_the_training_scripts_import_it():
    names = imported(ROOT / "belief_state_geometry" / "training.py")
    assert "torch" in names and not {name.split(".")[0] for name in names} & {
        "transformers",
        "peft",
    }
    paths = [*(ROOT / "belief_state_geometry").glob("*.py"), *(ROOT / "experiments").glob("*.py")]
    for path in paths:
        if path.name not in ("train_small.py", "finetune.py"):
            assert not any(
                name.startswith("belief_state_geometry.training") for name in imported(path)
            ), path.name


def tiny(attention):
    """A transformer of 17 positions under seed 0, small enough to train in a test."""
    torch.manual_seed(0)
    return SmallTransformer(
        attention, vocabulary=5, positions=17, blocks=1, width=16, heads=4, mlp=32
    )


def train_tiny(module, attention, **options):
    """Train a tiny transformer on mess3 strings of 16 symbols, 8 a batch, 3 steps unless told."""
    layout = NEXT_TOKEN if attention == "causal" else MASKED
    options = {"steps": 3, "learning_rate": 1e-3, "seed": 5} | options
    return train(
        lambda tokens: module(tokens)[0],
        list(module.parameters()),
        mess3(),
        layout,
        attention,
        batch_size=8,
        length=16,
        **options,
    )


def test_the_optimiser_constants():
    assert (BETAS, EPSILON, WEIGHT_DECAY) == ((0.9, 0.999), 1e-8, 0.0)


@pytest.mark.parametrize("attention", ["causal", "bidirectional"])
def test_each_step_draws_fresh_strings_from_the_seed_and_the_step(attention):
    module, seen = tiny(attention), []

    def forward(tokens):
        seen.append(tokens.clone())
        return module(tokens)[0]

    layout = NEXT_TOKEN if attention == "causal" else MASKED
    train(
        forward,
        list(module.parameters()),
        mess3(),
        layout,
        attention,
        steps=2,
        batch_size=8,
        length=16,
        learning_rate=1e-3,
        seed=(5, 7),
        floor=0.5,
    )
    assert len(seen) == 2
    for step, tokens in enumerate(seen, start=1):
        strings = mess3().sample(8, 16, seed=(5, 7, step))
        # the floor reaches the hiding law; a causal model hides nothing whatever the floor
        hidden = (
            hide_nothing(strings)
            if attention == "causal"
            else hide_at_random_rate(strings, seed=(5, 7, step), floor=0.5)[0]
        )
        expected, _, _ = read_plan(strings, hidden, attention, layout)
        assert torch.equal(tokens, torch.from_numpy(expected))


@pytest.mark.parametrize("attention", ["causal", "bidirectional"])
def test_training_repeats_exactly_and_every_rate_starts_from_the_same_batch(attention):
    first, second, faster = tiny(attention), tiny(attention), tiny(attention)
    losses = train_tiny(first, attention)
    assert losses.dtype == np.float64 and losses.shape == (3,)
    assert np.array_equal(train_tiny(second, attention), losses)
    assert all(
        torch.equal(a, b) for a, b in zip(first.parameters(), second.parameters(), strict=True)
    )
    other = train_tiny(faster, attention, learning_rate=3e-3)
    assert other[0] == losses[0] and other[1] != losses[1]


def test_gradients_are_clipped_to_the_norm_given():
    def final_weights(clip):
        module = tiny("bidirectional")
        train_tiny(module, "bidirectional", clip=clip)
        return [parameter.detach().clone() for parameter in module.parameters()]

    unclipped = final_weights(None)
    # a norm no gradient reaches changes nothing, bit for bit; a tight one changes every step
    assert all(torch.equal(a, b) for a, b in zip(final_weights(1e6), unclipped, strict=True))
    assert not all(torch.equal(a, b) for a, b in zip(final_weights(1e-3), unclipped, strict=True))


@pytest.mark.parametrize(
    ("attention", "unchanged"),
    [("causal", [True, False, False, True, False]), ("bidirectional", [False] * 5)],
)
def test_what_the_next_token_objective_never_reads_keeps_its_initial_weights(attention, unchanged):
    # Column 16 holds the last symbol, which predicts nothing, and token 4 is the mask token,
    # which a next-token input never holds. With no weight decay both keep their initial values
    # bit for bit; torch's default decay of 0.01 would shrink them.
    module = tiny(attention)
    position = module.position_embedding.weight.detach().clone()
    token = module.token_embedding.weight.detach().clone()
    train_tiny(module, attention)
    after_position, after_token = module.position_embedding.weight, module.token_embedding.weight
    rows = [
        (after_position, position, 16),
        (after_position, position, 15),
        (after_position, position, 0),
        (after_token, token, 4),
        (after_token, token, 3),
    ]
    assert [torch.equal(trained[row], initial[row]) for trained, initial, row in rows] == unchanged


@pytest.mark.parametrize(
    ("attention", "layout", "expected"),
    [
        ("causal", NEXT_TOKEN, [1.8416606187820435, 1.5257765054702759, 1.3058689832687378]),
        ("bidirectional", MASKED, [1.7304154780591186, 1.510412605498813, 1.2986104172161888]),
    ],
)
def test_the_first_steps_of_the_small_model_recipe(attention, layout, expected):
    torch.manual_seed(0)
    module = SmallTransformer(attention)
    losses = train(
        lambda tokens: module(tokens)[0],
        list(module.parameters()),
        mess3(),
        layout,
        attention,
        steps=3,
        batch_size=64,
        length=64,
        learning_rate=1e-3,
        seed=0,
    )
    # Regression guard. Step 1 is the batch of test_the_first_batch_of_a_fresh_small_model; steps
    # 2 and 3 guard the optimiser: its betas, epsilon, zero weight decay and clipping at 1.0.
    np.testing.assert_allclose(losses, expected, rtol=0, atol=1e-6)


def test_training_stops_when_no_gradient_arrives():
    module = tiny("causal")
    unused = torch.nn.Parameter(torch.zeros(3))
    with pytest.raises(RuntimeError, match="no parameter received"):
        train(
            lambda tokens: module(tokens)[0],
            [unused],
            mess3(),
            NEXT_TOKEN,
            "causal",
            steps=2,
            batch_size=8,
            length=16,
            learning_rate=1e-3,
            seed=5,
        )


def test_a_step_that_hides_nothing_is_taken_with_loss_zero():
    # Under seed 8, steps 1 and 3 of a one-symbol batch hide nothing and step 2 hides the symbol.
    # The run goes on, and the gradient check waits for the first step with a target.
    module = tiny("bidirectional")
    losses = train(
        lambda tokens: module(tokens)[0],
        list(module.parameters()),
        mess3(),
        MASKED,
        "bidirectional",
        steps=3,
        batch_size=1,
        length=1,
        learning_rate=1e-3,
        seed=8,
    )
    assert losses[0] == 0.0 and losses[1] > 0 and losses[2] == 0.0


def test_a_loss_that_is_not_finite_stops_training_before_it_reaches_the_weights():
    module, calls = tiny("causal"), []

    def failing_at_step_3(tokens):
        calls.append(len(calls) + 1)
        logits = module(tokens)[0]
        return logits * math.nan if len(calls) == 3 else logits

    with pytest.raises(RuntimeError, match="step 3"):
        train(
            failing_at_step_3,
            list(module.parameters()),
            mess3(),
            NEXT_TOKEN,
            "causal",
            steps=5,
            batch_size=8,
            length=16,
            learning_rate=1e-3,
            seed=5,
        )
    two_steps = tiny("causal")
    train_tiny(two_steps, "causal", steps=2)
    assert all(
        torch.equal(a, b) for a, b in zip(module.parameters(), two_steps.parameters(), strict=True)
    )


def test_train_refusals():
    module = tiny("causal")
    parameters = list(module.parameters())
    initial = [parameter.detach().clone() for parameter in parameters]

    def attempt(attention="causal", given=parameters, **changes):
        options = {
            "steps": 1,
            "batch_size": 8,
            "length": 16,
            "learning_rate": 1e-3,
            "seed": 5,
        } | changes
        return train(
            lambda tokens: module(tokens)[0], given, mess3(), NEXT_TOKEN, attention, **options
        )

    frozen = torch.nn.Parameter(torch.zeros(3), requires_grad=False)
    for changes in (
        {"steps": -1},
        {"batch_size": 0},
        {"length": 0},
        {"learning_rate": 0.0},
        {"clip": 0.0},
        {"floor": 1.0},
        {"floor": -0.1},
        {"given": []},
        {"given": [frozen]},
        {"attention": "sideways"},
    ):
        with pytest.raises(ValueError):
            attempt(**changes)
    with pytest.raises(TypeError):  # a count of steps is an integer
        attempt(steps=2.0)
    assert attempt(steps=0).shape == (0,)  # zero steps: nothing drawn, nothing changed
    assert all(torch.equal(a, b) for a, b in zip(parameters, initial, strict=True))
    assert attempt(steps=np.int64(1)).shape == (1,)  # a numpy integer counts as an int
