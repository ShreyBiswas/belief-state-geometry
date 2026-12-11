import dataclasses
import hashlib
import json
import re
import runpy
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

from belief_state_geometry.models import CHECKPOINTS, MODELS, NEXT_TOKEN_TWO_SYMBOLS
from belief_state_geometry.results import load
from tests.scripts import load_script

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "experiments" / "train_small.py"
VERSION = re.compile(r"git:[0-9a-f]{40}(\+dirty:[0-9a-f]{12})?|version:\d+\.\d+\.\d+:[0-9a-f]{12}")
RECORD = {
    "name",
    "process",
    "attention",
    "layout",
    "seed",
    "steps",
    "batch_size",
    "length",
    "learning_rate",
    "weight_decay",
    "clip",
    "sha256",
    "bytes",
    "code_version",
    "torch",
    "seconds",
    "block_losses",
    "loss_gap",
}
LOSS_GAP = {
    "gap",
    "standard_error",
    "model_loss",
    "optimal_loss",
    "strings",
    "stratum_sizes",
    "stratum_gaps",
}


def record(folder, name):
    return json.loads((folder / f"{name}.json").read_text())


def as_json(layout):
    return json.loads(json.dumps(dataclasses.asdict(layout)))


def test_every_small_model_has_a_seed_and_a_recipe_and_retrained_weights_stay_out_of_git():
    script = load_script("train_small")
    small = {name for name, entry in MODELS.items() if entry.kind == "small"}
    assert set(script.SEEDS) == set(script.RECIPES) == small
    assert set(script.DEFAULT_MODELS) <= small
    # a name that ends in -seed-1 is trained from seed 1, every other from seed 0
    assert all((seed == 1) == name.endswith("-seed-1") for name, seed in script.SEEDS.items())
    ignored = (ROOT / ".gitignore").read_text().splitlines()
    assert f"{script.OUT.relative_to(ROOT).as_posix()}/" in ignored
    assert script.OUT.resolve() != CHECKPOINTS.resolve()


def test_ten_steps_of_the_recipe(tmp_path, capsys):
    script = load_script("train_small")
    names = ["small-masked", "small-next-token"]
    initial = script.run(names, steps=0, out=tmp_path / "initial", gap_strings_per_count=2)
    trained = script.run(names, steps=10, out=tmp_path / "trained", gap_strings_per_count=2)
    assert initial == [tmp_path / "initial" / f"{name}.safetensors" for name in names]
    assert trained == [tmp_path / "trained" / f"{name}.safetensors" for name in names]
    printed = capsys.readouterr().out
    assert printed.count(": steps 1 to 10, mean loss ") == 2 and printed.count(": loss gap ") == 4

    for name, path in zip(names, trained, strict=True):
        entry, before, after = (
            MODELS[name],
            record(tmp_path / "initial", name),
            record(tmp_path / "trained", name),
        )
        assert set(after) == RECORD and set(after["loss_gap"]) == LOSS_GAP
        assert (after["name"], after["process"], after["attention"]) == (
            name,
            "mess3",
            entry.attention,
        )
        assert after["layout"] == as_json(entry.layout)
        assert (after["seed"], after["steps"], after["batch_size"], after["length"]) == (
            0,
            10,
            64,
            64,
        )
        # each name's recipe: the next-token mess3 model was trained without clipping
        clip = {"small-masked": 1.0, "small-next-token": None}[name]
        assert (after["learning_rate"], after["weight_decay"], after["clip"]) == (1e-3, 0.0, clip)
        assert after["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest() != entry.revision
        assert after["bytes"] == path.stat().st_size == 623_160
        assert VERSION.fullmatch(after["code_version"]) and after["torch"] == torch.__version__
        # 10 steps: one block, cut short
        assert after["seconds"] > 0 and len(after["block_losses"]) == 1
        assert (before["steps"], before["block_losses"]) == (0, [])
        # the same strings and masks measure both files; 10 steps close over half the gap
        assert after["loss_gap"]["optimal_loss"] == before["loss_gap"]["optimal_loss"]
        assert after["loss_gap"]["gap"] < 0.5 * before["loss_gap"]["gap"]

    # the next-token objective never reads the last input column or the mask token
    start, end = (load_file(paths[1]) for paths in (initial, trained))
    position, token = "position_embedding.weight", "token_embedding.weight"
    assert torch.equal(end[position][64], start[position][64]) and torch.equal(
        end[token][4], start[token][4]
    )
    assert not torch.equal(end[position][63], start[position][63])


def test_zero_steps_write_the_published_untrained_weights(tmp_path):
    names = ["small-masked-untrained", "small-masked-untrained-seed-1"]
    paths = load_script("train_small").run(names, steps=0, out=tmp_path, gap_strings_per_count=2)
    for name, path in zip(names, paths, strict=True):
        # torch.manual_seed(seed) immediately before the network is built, as for the table's files
        assert hashlib.sha256(path.read_bytes()).hexdigest() == MODELS[name].revision
        assert record(tmp_path, name)["loss_gap"]["gap"] > 0.5  # untrained: far from the optimum


def test_a_name_with_no_steps_given_follows_its_checkpoints_recipe(tmp_path, monkeypatch):
    script = load_script("train_small")
    given = []

    class Stopped(Exception):
        """Raised in place of training: these recipes would take hours."""

    def stop_before_training(*arguments, **options):
        given.append((options["steps"], options["learning_rate"], options["clip"]))
        raise Stopped

    monkeypatch.setattr(script, "train", stop_before_training)
    for name, steps in (
        ("small-masked-random-random-xor-lr-0.003", None),
        ("small-masked-random-random-xor-lr-0.003", 10),
        ("small-next-token", None),
    ):
        with pytest.raises(Stopped):
            script.run([name], steps=steps, out=tmp_path)
    # 160,000 steps at learning rate 3e-3; --steps replaces the steps only; the next-token mess3
    # model was trained without gradient clipping
    assert given == [(160_000, 3e-3, 1.0), (10, 3e-3, 1.0), (50_000, 1e-3, None)]


def test_an_untrained_name_trains_zero_steps_by_default(tmp_path):
    [path] = load_script("train_small").run(
        ["small-masked-untrained"], out=tmp_path, gap_strings_per_count=2
    )
    assert record(tmp_path, "small-masked-untrained")["steps"] == 0
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest() == MODELS["small-masked-untrained"].revision
    )


def test_the_record_holds_the_loss_gap_that_loss_gap_py_measures(tmp_path, monkeypatch):
    monkeypatch.setenv("BELIEF_STATE_GEOMETRY_RESULTS", str(tmp_path / "results"))
    # zero steps write the published untrained weights, which loss_gap.py can read
    load_script("train_small").run(
        ["small-masked-untrained"], out=tmp_path, gap_strings_per_count=2
    )
    load_script("loss_gap").run(models=["small-masked-untrained"], strings_per_count=2)
    measured = load("loss_gap", "small-masked-untrained", "masked")["gap"]
    as_saved = json.loads(json.dumps(dataclasses.asdict(measured)))
    assert record(tmp_path, "small-masked-untrained")["loss_gap"] == as_saved


def test_the_network_takes_its_vocabulary_from_the_layout(tmp_path):
    name = "small-next-token-zero-one-random"
    [path] = load_script("train_small").run([name], steps=0, out=tmp_path, gap_strings_per_count=2)
    assert path.stat().st_size == 622_648  # vocabulary 4: two symbols, a start and a mask token
    assert tuple(load_file(path)["token_embedding.weight"].shape) == (4, 64)
    saved = record(tmp_path, name)
    assert (saved["process"], saved["attention"], saved["seed"]) == ("zero_one_random", "causal", 0)
    assert saved["layout"] == as_json(NEXT_TOKEN_TWO_SYMBOLS)


def test_every_name_and_destination_is_checked_before_anything_is_built(tmp_path, monkeypatch):
    script = load_script("train_small")
    built = []
    monkeypatch.setattr(
        script, "SmallTransformer", lambda *arguments, **options: built.append(arguments)
    )
    published = sorted(CHECKPOINTS.iterdir())
    with pytest.raises(SystemExit, match="small-maskd"):  # one bad name among good ones
        script.run(["small-masked", "small-maskd"], steps=0, out=tmp_path)
    with pytest.raises(SystemExit, match="^llama-base is not a small model of the table"):
        script.run(["small-masked", "llama-base"], steps=0, out=tmp_path)  # a pretrained row
    monkeypatch.setattr(script, "LENGTH", script.GAP_LENGTH - 1)
    with pytest.raises(ValueError, match="loss gap is measured"):  # a network too short for it
        script.run(["small-masked"], steps=0, out=tmp_path)
    monkeypatch.setattr(script, "LENGTH", script.GAP_LENGTH)
    with pytest.raises(ValueError, match="published weights"):  # checkpoints/, however it is spelt
        script.run(["small-masked"], steps=0, out=CHECKPOINTS / ".." / "checkpoints")
    (tmp_path / "small-next-token.json").write_text("{}")
    with pytest.raises(ValueError, match="small-next-token.json"):  # no file is overwritten
        script.run(["small-masked", "small-next-token"], steps=0, out=tmp_path)
    for options in ({"steps": -1}, {"steps": 0, "gap_strings_per_count": 1}):
        with pytest.raises(ValueError):
            script.run(["small-masked"], out=tmp_path / "other", **options)
    with pytest.raises(ValueError, match="twice"):
        script.run(["small-masked", "small-masked"], steps=0, out=tmp_path / "other")
    assert built == []
    assert sorted(path.name for path in tmp_path.iterdir()) == ["small-next-token.json"]
    assert sorted(CHECKPOINTS.iterdir()) == published


def test_the_command_line(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["train_small.py", "--steps", "0", "small-maskd"])
    with pytest.raises(SystemExit, match="small-maskd"):
        runpy.run_path(str(SCRIPT), run_name="__main__")
    monkeypatch.setattr(sys, "argv", ["train_small.py", "--skip-saved", "small-masked"])
    with pytest.raises(SystemExit) as exit_info:  # it saves no result, so has nothing to skip
        runpy.run_path(str(SCRIPT), run_name="__main__")
    assert exit_info.value.code == 2 and "--skip-saved" in capsys.readouterr().err
