"""Every script of experiments/ and figures/ answers -h and --help with its docstring and flags."""

import ast
import re
import runpy
import sys
from pathlib import Path

import pytest

from belief_state_geometry import models

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = [
    *sorted((ROOT / "experiments").glob("*.py")),
    *sorted(path for path in (ROOT / "figures").glob("*.py") if path.name != "style.py"),
]


def test_the_scripts_are_every_experiment_and_every_figure_script():
    assert len(SCRIPTS) == 17  # nine experiments and eight figure scripts


@pytest.mark.parametrize("flag", ["--help", "-h"])
@pytest.mark.parametrize("path", SCRIPTS, ids=lambda path: f"{path.parent.name}/{path.stem}")
def test_a_script_given_help_prints_its_docstring_and_flags_and_does_nothing_else(
    path, flag, tmp_path, monkeypatch, capsys
):
    if path.name == "finetune.py":
        pytest.importorskip("peft")  # it imports the pretrained extra at its top
    results = tmp_path / "results"
    monkeypatch.setenv("BELIEF_STATE_GEOMETRY_RESULTS", str(results))
    loaded = []
    monkeypatch.setattr(models, "load_model", loaded.append)
    monkeypatch.setattr(sys, "argv", [path.name, flag])
    with pytest.raises(SystemExit) as stopped:
        runpy.run_path(str(path), run_name="__main__")
    assert stopped.value.code == 0
    shown = capsys.readouterr().out
    docstring = ast.get_docstring(ast.parse(path.read_text()), clean=False).strip()
    assert docstring in shown  # as it is written
    # the flags the docstring's command line names are listed after it, and so is -h, --help
    command = f"python {path.parent.name}/{path.name}"
    (usage,) = [line for line in docstring.splitlines() if line.strip().startswith(command)]
    listed = shown.replace(docstring, "")
    for named in re.findall(r"--[a-z-]+", usage):
        assert named in listed, named
    assert "-h, --help" in listed
    if path.name == "law_checks.py":  # it takes no argument but -h and --help
        assert "--skip-saved" not in listed and "model" not in listed
    # nothing loaded, nothing saved
    assert loaded == [] and not results.exists()
