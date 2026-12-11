"""Does moving the residual stream along the probe direction move the output?

Each string has one hidden symbol, so the probe and the output are read at the same token: a
bidirectional model at the hidden symbol, where it sees the mask token, and a causal model at the
token before it. The direction comes from the one-hidden-symbol probe that past_only_ceiling.py
saved for the same model, on other strings. At every layer, the read-out of each edited string is
moved toward the exact belief of the next string, a real belief, so the target stays on the
simplex. The read-out reaches that belief when the change lies in the span of the directions along
which the probe's read-outs vary over the stream; otherwise the edit moves it by the part of the
change that lies in that span (probing.smallest_edit). The edit is the one that makes this move and
is smallest when measured in the layer's own spread, in standard deviations of the stream along the
edit, not in Euclidean length; it is added at the token read. The model's distribution over the
hidden symbol is read with the edit and with a zero vector in its place, so that both runs take
the same arithmetic.

The score, share_moved, is the share of the way from the distribution before the edit to the
distribution the edited belief implies that the edit moves it: 1 is all the way, 0 not at all. It
reports how far the distribution moved, whatever part of the change the read-out made. Random
directions of the same Euclidean length as each edit are the control.

The experiment takes a model trained on mess3, once past_only_ceiling.py, which takes mess3 models
only, has saved the model's one_hidden result in the same results folder.

    python experiments/steering.py [--skip-saved] [model ...]
"""

import operator
import time
from collections.abc import Sequence

import numpy as np

from belief_state_geometry.beliefs import two_sided_beliefs
from belief_state_geometry.masking import hide_scattered
from belief_state_geometry.models import MODELS, command_line, each_model, model_names, read_plan
from belief_state_geometry.probing import smallest_edit
from belief_state_geometry.processes import generator, mess3
from belief_state_geometry.results import check_save, load, model_entry, save, saved
from belief_state_geometry.statistics import share_moved

DEFAULT_MODELS = ["llada-mess3", "llama-mess3", "qwen-mess3"]
STRINGS = 4_096  # one hidden symbol each; the stream's covariance is taken over all of them
STEERED = 128  # the first 128 strings that have a read position are edited
CONTROLS = 2  # random directions per edited string and layer
LENGTH = 64
STRING_SEED = 10  # not 0: past_only_ceiling.py fitted its probe on the strings of seed 0
HIDDEN_SEED = 11
CONTROL_SEED = 12  # a layer's control directions are drawn with seed (CONTROL_SEED, its index)


def distribution(log_probabilities: np.ndarray) -> np.ndarray:
    """The model's distribution over the symbols: each row's probabilities over their sum."""
    probabilities = np.exp(log_probabilities)
    return probabilities / probabilities.sum(axis=1, keepdims=True)


def run(
    models: Sequence[str] | None = None,
    strings: int = STRINGS,
    steered: int = STEERED,
    controls: int = CONTROLS,
    skip_saved: bool = False,
) -> None:
    """Run the experiment; strings sizes the sample, steered and controls the edits."""
    strings = operator.index(strings)
    steered = operator.index(steered)
    controls = operator.index(controls)
    if steered < 1 or controls < 1:
        raise ValueError(
            f"steered and controls must each be at least 1, not {steered} and {controls}"
        )
    # Saved with every result; a result saved with other sizes or seeds is never replaced.
    settings = {
        "strings": strings,
        "steered": steered,
        "controls": controls,
        "length": LENGTH,
        "string_seed": STRING_SEED,
        "hidden_seed": HIDDEN_SEED,
        "control_seed": CONTROL_SEED,
    }

    # Before any model is loaded: every model named must be trained on mess3, have a probe saved
    # by past_only_ceiling.py from its current entry, and have enough strings it can read.
    names = model_names(DEFAULT_MODELS, models)
    samples, ceilings = {}, {}
    for name in names:
        entry = MODELS[name]
        if entry.process is None:
            raise SystemExit(
                f"{name} was trained on no process, so no belief implies a distribution over its"
                " hidden symbol"
            )
        process = entry.process()
        if process.name != mess3().name:
            raise SystemExit(
                f"{name} was trained on {process.name}, but the probe this experiment moves comes"
                " from past_only_ceiling.py, which takes a model trained on mess3 or on no process"
            )
        try:
            ceiling = load("past_only_ceiling", name, "one_hidden")
        except FileNotFoundError:
            raise SystemExit(
                f"{name}: no one_hidden result of past_only_ceiling.py is saved, and its probe"
                f" gives the direction; run past_only_ceiling.py on {name} first"
            ) from None
        if ceiling["provenance"]["model_entry"] != model_entry(name):
            raise SystemExit(
                f"{name}: the saved one_hidden result of past_only_ceiling.py was measured on"
                f" another entry of the model table; run past_only_ceiling.py on {name} again"
            )
        if ceiling["probe"].kind != "affine":
            raise SystemExit(
                f"{name}: the saved one_hidden probe is {ceiling['probe'].kind!r}, not affine, so"
                " its read-out does not move linearly with the stream"
            )
        if process.name not in samples:  # every model of a process reads the same strings
            drawn = process.sample(strings, LENGTH, seed=STRING_SEED)
            samples[process.name] = (drawn, hide_scattered(drawn, count=1, seed=HIDDEN_SEED))
        drawn, hidden = samples[process.name]
        readable = len(read_plan(drawn, hidden, entry.attention, entry.layout)[2])
        if readable < steered + 1:
            raise SystemExit(
                f"{name}: {readable} of the {strings} strings have a read position, but"
                f" {steered + 1} are needed: {steered} to edit, and one more whose belief is the"
                " last one's target"
            )
        ceilings[name] = ceiling
        check_save("steering", name, "one_hidden", settings=settings)

    def already_saved(name: str) -> bool:
        """With --skip-saved, whether the model's result is already saved."""
        if skip_saved and saved("steering", name, "one_hidden", settings=settings):
            print(f"{name}: every condition is saved with these settings; not loaded")
            return True
        return False

    # One model at a time, named on the command line; each is released before the next loads.
    for model in each_model(DEFAULT_MODELS, names, skip=already_saved):
        process = model.process
        law = process.symbol_given_state_entered  # P(symbol | state entered), (states, symbols)
        ceiling = ceilings[model.name]
        probe = ceiling["probe"]
        if probe.layers != model.layers:
            raise ValueError(
                f"{model.name}: the saved probe's layers {probe.layers} are not the model's"
                f" {model.layers}"
            )
        check_save("steering", model.name, "one_hidden", settings=settings)
        drawn, hidden = samples[process.name]

        # every layer, at the one read position of each string that has one
        start = time.perf_counter()
        activations, positions = model.activations(drawn, hidden)
        try:
            forward = time.perf_counter() - start
            beliefs = two_sided_beliefs(process, drawn, hidden, at=positions)

            # Rows 0 .. steered - 1 are the first strings with a read position. Each is moved to the
            # exact belief of the next one, whose distribution over the hidden symbol is the target.
            edited = positions.string[:steered]
            donor = beliefs[1 : steered + 1]
            target = donor @ law
            inputs, masks = drawn[edited], hidden[edited]

            start = time.perf_counter()
            layers, symbols = len(model.layers), law.shape[1]
            share, standard_error = np.empty(layers), np.empty(layers)
            control_share = np.empty((layers, controls))
            size, length, leaked = (np.empty((layers, steered)) for _ in range(3))
            before, after = (
                np.empty((layers, steered, symbols)),
                np.empty((layers, steered, symbols)),
            )
            by_layer = []
            for index, layer in enumerate(model.layers):
                stream = np.asarray(activations[index], dtype=np.float64)  # every string's row
                change = donor - probe.predict(stream[:steered], layer)
                edits, size[index] = smallest_edit(probe, layer, stream, change)
                del stream
                length[index] = np.linalg.norm(edits, axis=1)
                zero = np.zeros(edits.shape, dtype=np.float32)
                unedited, _ = model.log_probabilities(inputs, masks, add=(layer, zero))
                moved, _ = model.log_probabilities(
                    inputs, masks, add=(layer, edits.astype(np.float32))
                )
                leaked[index] = 1 - np.exp(unedited).sum(axis=1)  # the share on other tokens
                before[index], after[index] = distribution(unedited), distribution(moved)
                found = share_moved(before[index], after[index], target)
                by_layer.append(found)
                share[index], standard_error[index] = found.share, found.standard_error

                # random directions, each as long as the edit it stands beside
                rng = generator((CONTROL_SEED, index), "control directions")
                for draw in range(controls):
                    direction = rng.normal(size=edits.shape)
                    direction *= (length[index] / np.linalg.norm(direction, axis=1))[:, None]
                    vectors = direction.astype(np.float32)
                    shifted, _ = model.log_probabilities(inputs, masks, add=(layer, vectors))
                    control_share[index, draw] = share_moved(
                        before[index], distribution(shifted), target
                    ).share
            steering = time.perf_counter() - start
        finally:
            activations.remove()  # activations kept on disk go now, even when a step fails
        del activations  # freed before the next model's forward pass

        save(
            "steering",
            model.name,
            "one_hidden",
            settings=settings,
            share=share,
            standard_error=standard_error,
            control_share=control_share,
            size=size,
            length=length,
            before=before,
            after=after,
            leaked=leaked,
            target=target,
            donor=donor,
            at_chosen_layer=by_layer[probe.layer_index],
            probe_layer=probe.layer,
            probe_settings=ceiling["settings"],
            dropped=positions.dropped,
            seconds={"forward": forward, "steering": steering},
        )

        lines = [
            f"{model.name:24} {layer:11} validation R² {probe.validation_r2[index]:.4f}  "
            f"size {np.median(size[index]):.3f} sd, length {np.median(length[index]):.4g}  "
            f"share moved {share[index]:+.4f} ± {standard_error[index]:.4f}  "
            f"controls {control_share[index].mean():+.4f}"
            for index, layer in enumerate(model.layers)
        ]
        print("\n".join(lines))
        print(
            f"{lines[probe.layer_index]}  (the probe's layer; {steered} strings edited,"
            f" {positions.dropped:,} positions dropped; forward {forward:.1f} s,"
            f" steering {steering:.1f} s)"
        )


if __name__ == "__main__":
    run(skip_saved=command_line(description=__doc__).skip_saved)
