"""Training a small model: the two objectives, the law that hides symbols for one, and the loop.

Both objectives take a forward: a callable from token ids, an int64 tensor (n, C) on the CPU, to
logits (n, C, V) on any device and in any float dtype. The forward owns the device, the precision
and the model's mode. Every input column is fed; the loss reads only the columns read_plan names,
with the softmax over the whole vocabulary, start and mask tokens included.

* next_token_loss is the objective of a causal model. Each symbol is read at the column before it,
  and the loss is the cross-entropy of the symbol's token there, the mean over every symbol read.
  Without a start token, symbol 0 has no column before it and is no target.
* masked_loss is the objective of a bidirectional model. Each hidden symbol is seen as the mask
  token and read at its own column. A string's cross-entropies are summed, multiplied by the
  string's weight and divided by the length T of the strings, never by the hidden count; the loss
  is the mean of that over the strings.

hide_at_random_rate is the hiding law of the masked objective: each string draws a rate, hides
each of its symbols independently with a chance set by that rate, and is weighted by one over the
chance.

train is the loop: AdamW at a constant learning rate with no weight decay, fresh strings at every
step, and the gradients clipped to a largest norm unless clip is None.

Importing this module imports torch.
"""

import math
import operator
from collections.abc import Callable, Sequence
from typing import Literal

import numpy as np
import torch
from torch.nn import functional

from belief_state_geometry.beliefs import Positions, _boolean, hidden_positions
from belief_state_geometry.masking import _shape, hide_nothing
from belief_state_geometry.models import TokenLayout, read_plan
from belief_state_geometry.processes import Process, Seed, generator

Forward = Callable[[torch.Tensor], torch.Tensor]
BETAS = (0.9, 0.999)
EPSILON = 1e-8
WEIGHT_DECAY = 0.0  # passed to AdamW explicitly: torch's default is 0.01


def hide_at_random_rate(
    strings, seed: Seed, *, floor: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """Hide each symbol of a string with one chance per string; return the hidden and the weights.

    Each string draws T + 1 uniforms u. Its rate is 1 - u[0], which lies in (0, 1], and its chance
    is (1 - floor) * rate + floor. Symbol j is hidden where u[j + 1] is below the chance, and the
    string's weight is 1 / chance, at least 1 and, with a floor above 0, at most 1 / floor. The
    uniforms are drawn in one row-major call, so row i is the same however many rows are drawn. A
    string may come out with nothing hidden, with chance 1 / (T + 1) when floor is 0; it is not
    drawn again.

    Returns hidden, bool (N, T), and the weights, float64 (N,). Symbol values are never read.
    """
    N, T = _shape(strings)
    if not 0 <= floor < 1:
        raise ValueError(f"floor must lie in 0 <= floor < 1, not {floor}")
    u = generator(seed, "masked_hiding").random((N, T + 1))
    rate = 1.0 - u[:, 0]
    chance = (1.0 - floor) * rate + floor
    hidden = u[:, 1:] < chance[:, None]
    weights = 1.0 / chance
    return hidden, weights


def next_token_loss(forward: Forward, strings, layout: TokenLayout) -> torch.Tensor:
    """The next-token objective: the mean cross-entropy of each symbol at the column before it.

    strings is an integer array (N, T) of symbols. Returns a 0-dim float32 tensor, or float64 if
    the logits are float64; logits in half precision are read in float32. Refuses strings that
    leave no symbol to predict, such as one symbol and no start token.
    """
    tokens, columns, positions = read_plan(
        strings, hide_nothing(strings), "causal", layout, predicting=True
    )
    if len(positions) == 0:
        raise ValueError(
            "no symbol can be predicted: these strings leave no column this layout can read"
        )
    logits, targets, _ = _read_logits(forward, tokens, columns, positions, strings, layout)
    return functional.cross_entropy(logits, targets)


def masked_loss(forward: Forward, strings, hidden, weights, layout: TokenLayout) -> torch.Tensor:
    """The masked objective: each string's cross-entropies at its hidden symbols, weighted.

    strings is an integer array (N, T) of symbols, hidden a numpy boolean array of the same shape,
    and weights a float array (N,), one finite positive weight per string. The loss is the mean
    over strings of weights[s] times the sum of string s's cross-entropies, divided by T. A string
    with nothing hidden adds 0 and still counts in the mean. A batch with nothing hidden at all
    has no target and a loss of exactly 0; the forward still runs, so the loss stays connected to
    the logits and backward gives every parameter a zero gradient. Returns a 0-dim float64 tensor.
    Refuses a layout that cannot read a hidden symbol, which read_plan would drop.
    """
    hidden = _boolean(hidden)
    N, T = _shape(strings)
    weights = np.asarray(weights)
    if not np.issubdtype(weights.dtype, np.floating) or weights.shape != (N,):
        raise ValueError(
            f"weights must be a float array of shape ({N},), one per string, not a"
            f" {weights.dtype} array of shape {weights.shape}"
        )
    if not (np.all(np.isfinite(weights)) and np.all(weights > 0)):
        raise ValueError(f"every weight must be finite and positive, not {weights.tolist()}")
    tokens, columns, positions = read_plan(strings, hidden, "bidirectional", layout)
    if not hidden.any():
        # no target: the strings are fed as read_plan spells them, and no column is read
        columns, positions = columns[:0], hidden_positions(hidden)
    elif positions.dropped > 0:
        raise ValueError(
            f"this layout cannot read {positions.dropped} of the hidden symbols, so the objective"
            " would lose them as targets while keeping their strings' weights and the divisor"
        )
    logits, targets, rows = _read_logits(forward, tokens, columns, positions, strings, layout)
    per_target = functional.cross_entropy(logits, targets, reduction="none")
    per_string = torch.zeros(N, dtype=torch.float64, device=logits.device).index_add(
        0, rows, per_target.to(torch.float64)
    )
    weights = torch.tensor(weights, dtype=torch.float64, device=logits.device)
    return (weights * per_string / T).mean()


def train(
    forward: Forward,
    parameters: Sequence[torch.nn.Parameter],
    process: Process,
    layout: TokenLayout,
    attention: Literal["bidirectional", "causal"],
    *,
    steps: int,
    batch_size: int,
    length: int,
    learning_rate: float,
    seed: Seed,
    clip: float | None = 1.0,
    floor: float = 0.0,
    report: Callable[[int, float], None] | None = None,
) -> np.ndarray:
    """Train the parameters for steps steps on fresh strings of the process; return each loss.

    A causal model learns next_token_loss and a bidirectional one masked_loss, its symbols hidden
    by hide_at_random_rate with this floor. One AdamW optimiser, at a constant learning rate with
    BETAS, EPSILON and WEIGHT_DECAY, updates the parameters. Step k, from 1, draws its batch_size
    strings of length symbols with seed (*parts, k), parts being the seed as a tuple, and hides
    with the same seed; the generator keeps the two draws apart. clip, if not None, is the largest
    norm of the gradients of all the parameters together. report, if given, is called after each
    step with the step and its loss. forward owns the device and the precision; train does not
    set the model's mode, so the caller calls .train() before and .eval() after.

    Returns float64 (steps,), the loss of each step. Zero steps draw nothing, change nothing and
    return an empty array. A loss that is not finite stops the run before it reaches the weights
    (RuntimeError), and so does the first step with a target in which no parameter receives a
    non-zero gradient.

    With the masked objective, a batch in which no string hides a symbol has no target: its loss
    is 0, every gradient is 0, the step is still taken and nothing is drawn again. With floor 0 a
    string hides nothing with chance 1 / (T + 1), so a batch does with chance
    (1 / (T + 1)) ** batch_size: nil at batch size 64, but likely within a long run at batch size
    1 or 2.
    """
    steps = operator.index(steps)
    batch_size = operator.index(batch_size)
    length = operator.index(length)
    if steps < 0:
        raise ValueError(f"steps must be at least 0, not {steps}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be at least 1, not {batch_size}")
    if length < 1:
        raise ValueError(f"length must be at least 1, not {length}")
    if not learning_rate > 0:
        raise ValueError(f"the learning rate must be above 0, not {learning_rate}")
    if clip is not None and not clip > 0:
        raise ValueError(f"clip must be None or above 0, not {clip}")
    if not 0 <= floor < 1:
        raise ValueError(f"floor must lie in 0 <= floor < 1, not {floor}")
    parameters = list(parameters)
    if not parameters:
        raise ValueError("there are no parameters to train")
    if not all(parameter.requires_grad for parameter in parameters):
        raise ValueError("every parameter to train must require a gradient")
    if attention not in ("bidirectional", "causal"):
        raise ValueError(f"attention must be 'bidirectional' or 'causal', not {attention!r}")
    if steps == 0:
        return np.empty(0)

    parts = seed if isinstance(seed, tuple) else (seed,)
    optimiser = torch.optim.AdamW(
        parameters, lr=learning_rate, betas=BETAS, eps=EPSILON, weight_decay=WEIGHT_DECAY
    )
    losses = np.empty(steps)
    gradient_checked = False  # whether a step with a target has shown that gradients arrive
    for step in range(1, steps + 1):
        strings = process.sample(batch_size, length, seed=(*parts, step))
        if attention == "causal":
            loss = next_token_loss(forward, strings, layout)
            has_target = True
        else:
            hidden, weights = hide_at_random_rate(strings, seed=(*parts, step), floor=floor)
            loss = masked_loss(forward, strings, hidden, weights, layout)
            has_target = bool(hidden.any())
        value = float(loss.detach())
        if not math.isfinite(value):
            raise RuntimeError(f"step {step}: the loss is {value}")
        optimiser.zero_grad()
        loss.backward()
        if has_target and not gradient_checked:
            if not any(
                parameter.grad is not None and bool(torch.any(parameter.grad != 0))
                for parameter in parameters
            ):
                raise RuntimeError(f"step {step}: no parameter received a non-zero gradient")
            gradient_checked = True
        if clip is not None:
            torch.nn.utils.clip_grad_norm_(parameters, clip)
        optimiser.step()
        losses[step - 1] = value
        if report is not None:
            report(step, value)
    return losses


def _read_logits(
    forward: Forward,
    tokens: np.ndarray,
    columns: np.ndarray,
    positions: Positions,
    strings,
    layout: TokenLayout,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The logits at each position, the token of its symbol, and its string, on the logits' device.

    tokens, columns and positions are what read_plan returns for strings and layout. The forward
    is given every input column, not only the columns read. The logits read are returned in
    float32, or float64 if the forward gave float64: a cross-entropy taken in half precision
    overflows. Refuses logits that are not (n, C, V) for tokens of shape (n, C) with V above
    every token id fed and every symbol token.
    """
    if np.any(positions.symbol < 0):
        raise ValueError("a position at symbol -1 has no symbol, so it cannot be a target")
    logits = forward(torch.from_numpy(tokens))
    largest = max(int(tokens.max()), *layout.symbol_tokens)
    if logits.ndim != 3 or tuple(logits.shape[:2]) != tokens.shape or logits.shape[2] <= largest:
        raise ValueError(
            f"the forward must return logits of shape ({tokens.shape[0]}, {tokens.shape[1]}, V)"
            f" with V above the largest token id {largest}, not {tuple(logits.shape)}"
        )
    device = logits.device
    rows = torch.tensor(positions.string, device=device)
    read = torch.from_numpy(columns).to(device)
    symbols = np.asarray(strings)[positions.string, positions.symbol]
    targets = np.asarray(layout.symbol_tokens, dtype=np.int64)[symbols]
    read_logits = logits[rows, read]
    read_logits = read_logits.to(torch.promote_types(read_logits.dtype, torch.float32))
    return read_logits, torch.tensor(targets, device=device), rows
