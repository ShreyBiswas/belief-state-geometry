"""Helpers for the tests of the experiment scripts."""

import importlib.util
from pathlib import Path

from belief_state_geometry import models

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"


def load_script(name: str):
    """The script experiments/<name>.py, loaded from its file as a fresh module."""
    spec = importlib.util.spec_from_file_location(name, EXPERIMENTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def recording(monkeypatch) -> list[str]:
    """Record the name of each model loaded, and load it; return the names, in order."""
    loaded, load_model = [], models.load_model

    def load_and_record(name):
        loaded.append(name)
        return load_model(name)

    monkeypatch.setattr(models, "load_model", load_and_record)
    return loaded
