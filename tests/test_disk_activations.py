import gc
import shutil
import tempfile
import weakref
from collections import namedtuple
from pathlib import Path

import numpy as np
import pytest

from belief_state_geometry.beliefs import Positions
from belief_state_geometry.models import (
    SCRATCH_MARGIN,
    SCRATCH_VARIABLE,
    Activations,
    DiskActivations,
    scratch_folder,
)
from belief_state_geometry.probing import apply_probe, fit_probe, shuffled_control

LAYERS = ("layer_0", "layer_1", "final_norm")
Usage = namedtuple("Usage", "total used free")


@pytest.fixture
def scratch(tmp_path, monkeypatch):
    folder = tmp_path / "scratch"
    folder.mkdir()
    monkeypatch.setenv(SCRATCH_VARIABLE, str(folder))
    return folder


def arrays(rows, width=4, seed=0):
    """One float32 array (rows, width) per layer."""
    rng = np.random.default_rng(seed)
    return [rng.normal(size=(rows, width)).astype(np.float32) for _ in LAYERS]


def on_disk(layers, cuts):
    """The arrays held on disk, written in pieces that start at each cut, in order."""
    rows, width = layers[0].shape
    activations = DiskActivations(LAYERS, rows, width)
    for lo, hi in zip(cuts, [*cuts[1:], rows], strict=True):
        activations.write(lo, [layer[lo:hi] for layer in layers])
    return activations.finish()


def test_the_scratch_folder(tmp_path, monkeypatch):
    assert (SCRATCH_VARIABLE, SCRATCH_MARGIN) == ("BELIEF_STATE_GEOMETRY_SCRATCH", 2**30)
    monkeypatch.delenv(SCRATCH_VARIABLE, raising=False)
    assert scratch_folder() == Path(tempfile.gettempdir())
    monkeypatch.setenv(SCRATCH_VARIABLE, str(tmp_path / "elsewhere"))
    assert scratch_folder() == tmp_path / "elsewhere"  # read at each call
    assert not (tmp_path / "elsewhere").exists()  # and not created


def test_written_rows_read_back_as_read_only_float32_arrays(scratch):
    layers = arrays(10)
    activations = on_disk(layers, [0, 3, 7])
    assert (
        isinstance(activations, Activations)
        and activations.layers == LAYERS
        and len(activations) == 3
    )
    for index, layer in enumerate(layers):
        read = activations[index]
        assert isinstance(read, np.ndarray) and read.dtype == np.float32 and read.shape == (10, 4)
        assert np.array_equal(read, layer) and not read.flags.writeable
    [folder] = scratch.iterdir()
    assert folder == activations.folder and folder.name.startswith("activations-")
    assert len(list(folder.iterdir())) == 3  # one file per layer


def test_rows_may_be_written_in_any_order(scratch):
    layers = arrays(10)
    activations = DiskActivations(LAYERS, 10, 4)
    for lo, hi in ((7, 10), (0, 3), (3, 7)):
        activations.write(lo, [layer[lo:hi] for layer in layers])
    activations.finish()
    assert all(np.array_equal(activations[index], layers[index]) for index in range(3))


def test_no_rows(scratch):
    activations = DiskActivations(LAYERS, 0, 3).finish()
    assert [activations[index].shape for index in range(3)] == [(0, 3)] * 3


def test_nothing_is_read_before_the_writing_is_finished(scratch):
    activations = DiskActivations(LAYERS, 4, 2)
    with pytest.raises(RuntimeError, match="^the activations are still being written$"):
        activations[0]
    activations.write(0, arrays(4, width=2))
    with pytest.raises(RuntimeError, match="^the activations are still being written$"):
        activations[0]
    activations.finish()
    with pytest.raises(ValueError):  # nothing is written after finish
        activations.write(0, arrays(4, width=2))


def test_every_row_must_be_written_exactly_once(scratch):
    layers = arrays(6, width=2)
    never = DiskActivations(LAYERS, 6, 2)
    never.write(0, [layer[:5] for layer in layers])
    with pytest.raises(ValueError, match="1 rows were never written"):
        never.finish()
    twice = DiskActivations(LAYERS, 6, 2)
    twice.write(0, layers)
    twice.write(2, [layer[2:3] for layer in layers])
    with pytest.raises(ValueError, match="1 more than once"):
        twice.finish()


def test_write_refusals(scratch):
    activations = DiskActivations(LAYERS, 6, 2)
    layers = arrays(6, width=2)
    with pytest.raises(ValueError):  # a block for every layer
        activations.write(0, layers[:2])
    with pytest.raises(ValueError):  # float32 only
        activations.write(0, [layer.astype(np.float64) for layer in layers])
    with pytest.raises(ValueError):  # the width
        activations.write(0, arrays(6, width=3))
    with pytest.raises(ValueError):  # the same rows in every layer
        activations.write(0, [layers[0][:2], layers[1][:3], layers[2][:3]])
    for lo in (4, -1):  # rows beyond the end, or before the start
        with pytest.raises(ValueError):
            activations.write(lo, [layer[:3] for layer in layers])
    activations.write(0, layers)  # no refused write was counted
    activations.finish()
    with pytest.raises(ValueError, match="must all differ"):
        DiskActivations(("layer_0", "layer_0"), 6, 2)


def test_the_files_are_removed_when_the_object_is_dropped(scratch):
    activations = on_disk(arrays(5), [0])
    folder = activations.folder
    held = activations[1]
    del activations
    gc.collect()
    assert not folder.exists() and list(scratch.iterdir()) == []
    assert held.shape == (5, 4) and np.isfinite(held).all()  # an array still held stays readable


def test_a_half_written_object_is_removed_too(scratch):
    def forward_pass_that_fails():
        activations = DiskActivations(LAYERS, 8, 4)
        activations.write(0, arrays(4))
        raise RuntimeError("the forward pass failed half way")

    with pytest.raises(RuntimeError, match="half way"):
        forward_pass_that_fails()
    gc.collect()
    assert list(scratch.iterdir()) == []


def test_too_little_room_is_refused_before_anything_is_written(scratch, monkeypatch):
    needed = 1_000 * 16 * 4 * 3 + SCRATCH_MARGIN  # four bytes a value, three layers, and the margin
    asked = []

    def usage(free):
        return lambda path: asked.append(Path(path)) or Usage(10**13, 0, free)

    monkeypatch.setattr(shutil, "disk_usage", usage(needed - 1))
    with pytest.raises(OSError) as refused:
        DiskActivations(LAYERS, 1_000, 16)
    message = str(refused.value)
    for words in (f"{needed:,}", f"{needed - 1:,}", str(scratch), SCRATCH_VARIABLE):
        assert words in message
    assert asked == [scratch] and list(scratch.iterdir()) == []
    monkeypatch.setattr(shutil, "disk_usage", usage(needed))
    assert DiskActivations(LAYERS, 1_000, 16).layers == LAYERS


def test_a_scratch_folder_that_does_not_exist_is_named(tmp_path, monkeypatch):
    monkeypatch.setenv(SCRATCH_VARIABLE, str(tmp_path / "missing"))
    with pytest.raises(FileNotFoundError) as refused:
        DiskActivations(LAYERS, 10, 4)
    assert str(tmp_path / "missing") in str(refused.value) and SCRATCH_VARIABLE in str(
        refused.value
    )
    assert not (tmp_path / "missing").exists()


def test_probing_activations_on_disk_gives_what_it_gives_in_memory(scratch):
    rng = np.random.default_rng(1)
    targets = rng.dirichlet(np.ones(3), size=1_200)  # 300 strings of four positions
    layers = arrays(1_200, width=6, seed=2)
    layers[1] = (targets @ rng.normal(size=(3, 6)) + 0.05 * layers[1]).astype(np.float32)
    positions = Positions(np.repeat(np.arange(300), 4), np.tile(np.arange(4) - 1, 300), strings=300)
    memory, disk = Activations(LAYERS, layers), on_disk(layers, [0, 500, 1_000])
    in_memory, held_on_disk = (
        fit_probe(memory, targets, positions, seed=2),
        fit_probe(disk, targets, positions, seed=2),
    )
    assert held_on_disk.layer == in_memory.layer == "layer_1"
    for field in (
        "validation_r2",
        "test_r2_by_layer",
        "weights",
        "intercepts",
        "baseline",
        "test_rows",
        "test_targets",
        "test_readouts",
    ):
        assert np.array_equal(getattr(held_on_disk, field), getattr(in_memory, field))
    assert np.array_equal(
        shuffled_control(held_on_disk, disk, targets, positions, seed=3),
        shuffled_control(in_memory, memory, targets, positions, seed=3),
    )
    assert np.array_equal(
        apply_probe(held_on_disk, disk, targets, positions),
        apply_probe(in_memory, memory, targets, positions),
    )


def test_the_files_can_be_removed_before_the_object_is_dropped(scratch):
    activations = on_disk(arrays(5), [0])
    held, mapped = activations[1], weakref.ref(activations[0])
    activations.remove()
    gc.collect()
    # removed at once, while the object is still referenced, and the object maps no file any more
    assert list(scratch.iterdir()) == [] and mapped() is None
    with pytest.raises(RuntimeError, match="^the activations were removed$"):
        activations[0]
    with pytest.raises(ValueError, match="removed"):
        activations.write(0, arrays(5))
    activations.remove()  # a second removal does nothing
    assert len(activations) == 3 and held.shape == (5, 4) and np.isfinite(held).all()
    half = DiskActivations(LAYERS, 8, 4)  # half written, as when a forward pass fails
    half.write(0, arrays(4))
    half.remove()
    assert list(scratch.iterdir()) == []
    with pytest.raises(ValueError, match="removed"):
        half.finish()


def test_activations_of_any_kind_are_removed_the_same_way(scratch):
    layers = arrays(5)
    for activations in (Activations(LAYERS, layers), on_disk(layers, [0])):
        try:
            assert np.array_equal(activations[1], layers[1])
        finally:
            # the same call for both kinds, with no branch on the kind
            activations.remove()
    assert list(scratch.iterdir()) == []
    memory = Activations(LAYERS, layers)
    memory.remove()
    memory.remove()
    # arrays in memory keep no file, so nothing changes and they stay readable
    assert len(memory) == 3 and all(memory[index] is layers[index] for index in range(3))
