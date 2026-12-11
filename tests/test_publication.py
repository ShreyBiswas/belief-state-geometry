import ast
import hashlib
import importlib
import re
import shlex
import tomllib
from pathlib import Path

import pytest

from belief_state_geometry.models import CHECKPOINTS, MODELS

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
# the MIT licence, byte for byte
LICENSE_BYTES = 1_069
LICENSE_SHA256 = "7ebe5be586ef36d4e97ae4c42dbc7683a263d893108105f3f0289a06392f52f1"
CHECKPOINTS_LICENSE = """\
The twelve files in this folder, the weights of the small transformers, are licensed under the
Creative Commons Attribution 4.0 International licence (CC BY 4.0):
https://creativecommons.org/licenses/by/4.0/

Copyright (c) 2026 Shrey Biswas
"""
# the README's sections, in order
SECTIONS = [
    "# Belief state geometry",
    "## Setup",
    "## Tests",
    "## Experiments",
    "## Figures",
    "## Running the 8B experiments",
    "## Results",
    "## Models",
    "## Pretrained models",
    "## Training",
    "## Citation",
    "## Licence",
    "## Poster",
]
# the items of the paper in the order it prints them, each with the script that draws it
ITEMS = [
    ("Figure 1", "setup_schematic"),
    ("Figure 2", "theory_grid"),
    ("Table 1", "ceiling_tables"),
    ("Figure 3", "small_model_grid"),
    ("Figure 4", "llada_grid"),
    ("Figure 5", "fade_curves"),
    ("Table in section 5.3", "fade_table"),
    ("Figure 6", "small_layer_curves"),
    ("Table 2", "ceiling_tables"),
]
# the versions the suite was run with before the first publication
VERSIONS = [
    "Python 3.13.12",
    "numpy 2.5.2",
    "torch 2.13.0",
    "matplotlib 3.11.1",
    "transformers 4.46.3",
    "peft 0.14.0",
]
COMMAND = r"`(python experiments/[^`]+)`"


def cells(line):
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def figure_rows():
    """The rows of the README's table of figures, each a dict from column heading to cell."""
    section = README.read_text().split("\n## Figures\n")[1].split("\n## ")[0]
    table = [line for line in section.splitlines() if line.startswith("|")]
    header = cells(table[0])
    return [dict(zip(header, cells(line), strict=True)) for line in table[2:]]


def defaults(script):
    """The DEFAULT_MODELS of experiments/<script>.py, read from its source; [] if it has none."""
    for node in ast.parse((ROOT / "experiments" / f"{script}.py").read_text()).body:
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "DEFAULT_MODELS":
            return ast.literal_eval(node.value)
    return []


def made_by(command):
    """The (script, model) pairs that `python experiments/<script>.py [model ...]` saves results of.

    With no model named, the script's default models; the model None for a script that reads none.
    """
    _, path, *names = command.split()
    script = Path(path).stem
    models = [name for name in names if not name.startswith("-")] or defaults(script) or [None]
    return {(script, model) for model in models}


def needed(name, tmp_path):
    """The (script, model) pairs that figures/<name>.py asks to run when no result is saved."""
    script = importlib.import_module(name)
    with pytest.raises(SystemExit) as stopped:
        script.main(["--results", str(tmp_path / "empty"), "--out", str(tmp_path / "out")])
    assert not (tmp_path / "out").exists()  # it wrote nothing
    commands = str(stopped.value.code).split("Run first:\n")[1].splitlines()
    # each command saves into the folder given to the script
    given = f"  BELIEF_STATE_GEOMETRY_RESULTS={shlex.quote(str(tmp_path / 'empty'))} "
    assert all(command.startswith(given) for command in commands), commands
    return set().union(*(made_by(command.removeprefix(given)) for command in commands))


def test_the_package_names_its_readme_licence_and_author():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert project["readme"] == "README.md"
    assert project["license"] == "MIT"  # an SPDX expression, the form setuptools 77 and later take
    assert project["authors"] == [{"name": "Shrey Biswas"}]


def test_the_figure_scripts_have_an_extra_and_the_tests_bring_matplotlib_too():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    extras = project["optional-dependencies"]
    assert set(extras) == {"figures", "pretrained", "test"}
    assert extras["figures"] == ["matplotlib"]
    assert extras["test"] == ["pytest", "ruff", "matplotlib"]  # so the figure tests always run
    # the library never draws, so an install with no extra has no matplotlib
    assert not any("matplotlib" in each for each in project["dependencies"])


def test_the_code_is_under_the_mit_licence():
    data = (ROOT / "LICENSE").read_bytes()
    assert len(data) == LICENSE_BYTES
    assert hashlib.sha256(data).hexdigest() == LICENSE_SHA256
    assert data.startswith(b"MIT License\n\nCopyright (c) 2026 Shrey Biswas\n")


def test_the_checkpoints_are_under_cc_by_and_are_the_twelve_files_their_licence_names():
    assert (CHECKPOINTS / "LICENSE").read_text() == CHECKPOINTS_LICENSE
    weights = {entry.source for entry in MODELS.values() if entry.kind == "small"}
    assert len(weights) == 12  # the number the licence file states
    assert {path.name for path in CHECKPOINTS.iterdir()} == weights | {"LICENSE"}


def test_the_readme_has_its_sections_in_order():
    assert re.findall(r"^#{1,2} .*$", README.read_text(), flags=re.MULTILINE) == SECTIONS


def test_the_readme_names_every_figure_script_and_every_script_it_names_exists():
    text = README.read_text()
    for path in (ROOT / "figures").glob("*.py"):
        if path.name != "style.py":
            assert f"figures/{path.name}" in text
    for folder, name in re.findall(r"\b(figures|experiments)/(\w+\.py)", text):
        assert (ROOT / folder / name).is_file(), f"{folder}/{name}"
    for name in re.findall(r"`(\w+\.py)`", text):
        assert any(
            (ROOT / folder / name).is_file()
            for folder in ("experiments", "figures", "belief_state_geometry")
        ), name


def test_the_table_of_figures_has_each_item_of_the_paper_once_with_its_script():
    rows = figure_rows()
    assert list(rows[0]) == ["Paper", "What it shows", "Results from", "Drawn by"]
    assert [(row["Paper"], row["Drawn by"]) for row in rows] == [
        (item, f"`figures/{name}.py`") for item, name in ITEMS
    ]


@pytest.mark.parametrize(("item", "name"), ITEMS)
def test_the_commands_of_a_row_make_every_result_its_script_needs(item, name, tmp_path):
    row = {row["Paper"]: row for row in figure_rows()}[item]
    made = set().union(*(made_by(command) for command in re.findall(COMMAND, row["Results from"])))
    wanted = needed(name, tmp_path)
    assert wanted <= made
    # and the row names no experiment that the script does not read
    assert {script for script, _ in made} == {script for script, _ in wanted}


def test_only_figures_4_and_5_and_the_table_of_section_5_3_need_an_8b_model():
    on_a_gpu = []
    for row in figure_rows():
        pairs = set().union(
            *(made_by(command) for command in re.findall(COMMAND, row["Results from"]))
        )
        if any(model is not None and MODELS[model].kind == "pretrained" for _, model in pairs):
            on_a_gpu.append(row["Paper"])
    assert on_a_gpu == ["Figure 4", "Figure 5", "Table in section 5.3"]


def test_the_readme_names_the_versions_the_suite_was_run_with():
    text = " ".join(README.read_text().split())  # a version may be wrapped onto the next line
    for version in VERSIONS:
        assert version in text


def test_the_readme_links_only_to_files_of_this_folder_and_gives_no_download():
    text = README.read_text()
    links = re.findall(r"\]\(([^)]+)\)", text)
    assert "LICENSE" in links and "checkpoints/LICENSE" in links
    for link in links:
        # a file of this folder: neither ../LICENSE nor an absolute path, though either is a file
        found = (ROOT / link).resolve()
        assert found.is_relative_to(ROOT) and found.is_file(), link
    # the results and the adapters are not published yet, so no address and no download command
    assert "://" not in text and "hf download" not in text
