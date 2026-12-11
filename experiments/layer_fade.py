"""Why does the read-out fade in the last layers?

Three kinds of read-out are fitted at every layer of a model, on the same rows:
    affine          the linear read-out of the other experiments;
    log-coordinate  affine in the centred logarithm of the belief, read back through a softmax;
    nonlinear       a small network with one hidden layer and a softmax output.
If the last layers re-encode the belief rather than lose it, a read-out that can follow the
re-encoding holds up where the affine one falls. Each is fitted on training strings, its layer
chosen on validation strings, and it is scored on test strings at every layer.

Two sources of strings, which are the two conditions, each with HIDDEN symbols of every string
hidden at random places, the same places in both:
    process_strings   mess3 strings;
    uniform_strings   strings of three symbols drawn uniformly, with no process behind them.
Both are read at the hidden symbols against the exact mess3 belief given every visible symbol on
both sides, so the experiment takes a bidirectional model trained on mess3 or on no process.

A read-out fitted on one source is also applied to the other. If the last layers specialise to
the strings they are given, the cost of changing source grows with depth. Each condition saves
the test R², at every layer, of the two linear read-outs fitted on the other source. As the two
conditions are measured together, --skip-saved skips a model only when both are saved.

    python experiments/layer_fade.py [--skip-saved] [model ...]
"""

import operator
import time
from collections.abc import Sequence

from belief_state_geometry import probing
from belief_state_geometry.beliefs import two_sided_beliefs
from belief_state_geometry.masking import hide_scattered
from belief_state_geometry.models import MODELS, command_line, each_model, model_names
from belief_state_geometry.probing import apply_probe, fit_probe
from belief_state_geometry.processes import mess3, uniform_strings
from belief_state_geometry.results import check_save, save, saved

DEFAULT_MODELS = ["llada-base"]
STRINGS = 1_100  # per string source; 32 hidden symbols each: 35,200 read positions
HIDDEN = 32  # hidden symbols per string, scattered
LENGTH = 64
STRING_SEED = 0
HIDDEN_SEED = 1
SPLIT_SEED = 2
KINDS = ("affine", "log-coordinate", "nonlinear")


def run(
    models: Sequence[str] | None = None, strings: int = STRINGS, skip_saved: bool = False
) -> None:
    """Run the experiment on strings strings of each source."""
    strings = operator.index(strings)
    process = mess3()
    sources = {
        "process_strings": process.sample(strings, LENGTH, seed=STRING_SEED),
        "uniform_strings": uniform_strings(strings, LENGTH, process.symbols, seed=STRING_SEED),
    }
    # the same seed hides the same symbols in both, so the transfer compares the same positions
    hidden = {c: hide_scattered(s, count=HIDDEN, seed=HIDDEN_SEED) for c, s in sources.items()}
    other = {"process_strings": "uniform_strings", "uniform_strings": "process_strings"}
    linear = [kind for kind in KINDS if kind != "nonlinear"]  # the kinds with a map to apply
    # Saved with every result; a result saved with other sizes, seeds or steps is never replaced.
    settings = {
        "strings": strings,
        "hidden": HIDDEN,
        "length": LENGTH,
        "string_seed": STRING_SEED,
        "hidden_seed": HIDDEN_SEED,
        "split_seed": SPLIT_SEED,
        "nonlinear_steps": probing.NONLINEAR_STEPS,
    }

    # Before any model is loaded: a model the experiment cannot take, or a result saved here
    # with other settings, stops the run.
    names = model_names(DEFAULT_MODELS, models)
    for name in names:
        entry = MODELS[name]
        if entry.attention != "bidirectional":
            raise SystemExit(
                f"{name} is causal: a causal model is read before one hidden symbol per string"
                f" only, and this experiment hides {HIDDEN}"
            )
        if entry.process is not None and entry.process().name != process.name:
            raise SystemExit(
                f"{name} was trained on {entry.process().name}, but this experiment reads"
                f" {process.name} beliefs"
            )
        for condition in sources:
            check_save("layer_fade", name, condition, settings=settings)

    def already_saved(name: str) -> bool:
        """With --skip-saved, whether both conditions of the model are already saved."""
        if skip_saved and all(saved("layer_fade", name, c, settings=settings) for c in sources):
            print(f"{name}: every condition is saved with these settings; not loaded")
            return True
        return False

    # One model at a time, named on the command line; each is released before the next loads.
    for model in each_model(DEFAULT_MODELS, names, skip=already_saved):
        # Both sources are read before any read-out is fitted: the transfer needs both at once.
        read, forward, held = {}, {}, []
        try:
            for condition, inputs in sources.items():
                check_save("layer_fade", model.name, condition, settings=settings)
                start = time.perf_counter()
                activations, positions = model.activations(inputs, hidden[condition])
                held.append(activations)  # so the finally removes them whatever fails after this
                forward[condition] = time.perf_counter() - start
                targets = two_sided_beliefs(process, inputs, hidden[condition], at=positions)
                read[condition] = (activations, targets, positions)

            # every kind of read-out, fitted at every layer of each source
            probes, seconds = {}, {}
            for condition, (activations, targets, positions) in read.items():
                start = time.perf_counter()
                probes[condition] = {
                    kind: fit_probe(activations, targets, positions, kind, seed=SPLIT_SEED)
                    for kind in KINDS
                }
                seconds[condition] = time.perf_counter() - start

            # the linear read-outs fitted on the other source, scored here at every layer
            for condition, (activations, targets, positions) in read.items():
                start = time.perf_counter()
                transfer = {
                    kind: apply_probe(
                        probes[other[condition]][kind], activations, targets, positions
                    )
                    for kind in linear
                }
                seconds[condition] += time.perf_counter() - start
                save(
                    "layer_fade",
                    model.name,
                    condition,
                    settings=settings,
                    **{kind.replace("-", "_"): probe for kind, probe in probes[condition].items()},
                    **{f"transfer_{kind.replace('-', '_')}": r2 for kind, r2 in transfer.items()},
                    dropped=positions.dropped,
                    seconds={"forward": forward[condition], "probes": seconds[condition]},
                )
                for kind, probe in probes[condition].items():
                    r2 = probe.test_r2_by_layer
                    best = int(r2.argmax())
                    line = (
                        f"{model.name:24} {condition:15} {kind:14} layer {probe.layer:10} "
                        f"R² {probe.test_r2:.4f}  largest {r2[best]:.4f} at {probe.layers[best]}  "
                        f"{probe.layers[-2]} {r2[-2]:.4f}  {probe.layers[-1]} {r2[-1]:.4f}"
                    )
                    if kind in transfer:
                        fitted = probes[other[condition]][kind]
                        line += (
                            f"  fitted on {other[condition]}:"
                            f" {transfer[kind][fitted.layer_index]:.4f} at {fitted.layer},"
                            f" {transfer[kind][-1]:.4f} at {probe.layers[-1]}"
                        )
                    print(line)
        finally:
            for activations in held:
                activations.remove()  # activations kept on disk go now, even when a step fails
        del read, held, activations  # both sources' activations are dropped before the next model


if __name__ == "__main__":
    run(skip_saved=command_line(description=__doc__).skip_saved)
