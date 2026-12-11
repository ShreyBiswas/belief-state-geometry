import os
import stat
import subprocess
import tomllib

import pytest

from belief_state_geometry.models import MODELS
from tests.scripts import EXPERIMENTS

ROOT = EXPERIMENTS.parent
SCRIPT = ROOT / "run_8b.sh"
SECOND = [
    "llada-base-assignment-2",
    "llada-mess3-assignment-2",
    "llama-base-assignment-2",
    "llama-mess3-assignment-2",
]


def lines():
    """Each run line of run_8b.sh, its continuations joined: (script, [model, ...])."""
    text = SCRIPT.read_text().replace("\\\n", " ")
    found = []
    for line in text.splitlines():
        if line.startswith("run "):
            script, *models = line.split()[1:]
            found.append((script, models))
    return found


def test_the_script_runs_each_line_once_with_skip_saved(tmp_path):
    record = tmp_path / "calls.txt"
    fake = tmp_path / "bin" / "python"  # stands in for python: records its arguments
    fake.parent.mkdir()
    fake.write_text('#!/bin/sh\necho "$@" >> "$RECORD"\n')
    fake.chmod(0o755)
    environment = os.environ | {
        "PATH": f"{fake.parent}:{os.environ['PATH']}",
        "RECORD": str(record),
    }
    subprocess.run(["bash", str(SCRIPT)], cwd=tmp_path, env=environment, check=True, timeout=60)
    expected = [
        f"experiments/{script}.py --skip-saved {' '.join(models)}" for script, models in lines()
    ]
    assert record.read_text().splitlines() == expected
    assert len(expected) == 8
    assert SCRIPT.stat().st_mode & stat.S_IXUSR  # it can be run as ./run_8b.sh too


def test_every_pair_is_one_the_script_can_take():
    pairs = [(script, model) for script, models in lines() for model in models]
    assert len(pairs) == 38 and len(set(pairs)) == 38  # no pair twice
    assert {script for script, _ in pairs} == {
        "past_only_ceiling",
        "steering",
        "masking_grid",
        "layer_fade",
        "readouts",
        "loss_gap",
    }
    for script, model in pairs:
        assert (EXPERIMENTS / f"{script}.py").is_file()
        entry = MODELS[model]
        assert entry.kind == "pretrained"
        process = None if entry.process is None else entry.process()
        if script in ("past_only_ceiling", "masking_grid", "layer_fade"):  # mess3 strings
            assert process is None or process.name == "mess3", (script, model)
        if script in ("masking_grid", "layer_fade"):  # many hidden symbols per string
            assert entry.attention == "bidirectional", (script, model)
        if script in ("loss_gap", "steering"):  # a model trained on a process
            assert process is not None, (script, model)
        if script == "steering":  # its probe comes from past_only_ceiling.py: mess3 only
            assert process.name == "mess3", (script, model)


def test_steering_follows_the_ceiling_whose_probe_it_reads_and_the_second_assignment_is_last():
    found = lines()
    ceilings = set()
    for script, models in found:
        if script == "past_only_ceiling":
            ceilings |= set(models)
        if script == "steering":
            assert set(models) <= ceilings
    # the line a shortened run leaves out first is the last
    assert found[-1] == ("past_only_ceiling", SECOND)
    # the loss gap reads the two fine-tuned ones, the read-outs and this line all four
    assert sum(model in SECOND for _, models in found for model in models) == 10


def test_the_pretrained_extra_pins_the_versions_the_adapters_were_made_with():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert project["optional-dependencies"]["pretrained"] == [
        "transformers==4.46.3",
        "peft==0.14.0",
        "accelerate",
    ]
    assert "transformers" not in str(project["dependencies"])


@pytest.mark.parametrize(
    "name",
    [
        "BELIEF_STATE_GEOMETRY_RESULTS",
        "BELIEF_STATE_GEOMETRY_SCRATCH",
        "BELIEF_STATE_GEOMETRY_ADAPTERS",
        "BELIEF_STATE_GEOMETRY_DEVICE",
        "CUDA_VISIBLE_DEVICES",
        "run_8b.sh",
        *(path.name for path in EXPERIMENTS.glob("*.py")),
    ],
)
def test_the_readme_names_it(name):
    assert name in (ROOT / "README.md").read_text()
