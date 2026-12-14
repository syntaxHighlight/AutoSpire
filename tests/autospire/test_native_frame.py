"""Exercise the native owners independently of the simulator build."""

import ctypes as ct
import gc
from typing import cast
from weakref import ref

import pytest

from autospire.engine import native_frame
from autospire.engine.native_frame import NativeFrame, NativeTrajectory, View
from autospire.recipes import DecisionRecipes, RecipeRows


class _Library:
    def __init__(self) -> None:
        self.frames: list[int] = []
        self.trajectories: list[int] = []

    def training_drop_frame(self, view: View) -> None:
        self.frames.append(view.owner)

    def training_trajectory_new(self) -> int:
        return 42

    def training_trajectory_drop(self, ptr: int) -> None:
        self.trajectories.append(ptr)


def test_trajectory_boundaries_and_last_slice_share_frame() -> None:
    drops = _Library()
    lib = cast(ct.CDLL, drops)
    data = (ct.c_uint32 * 4)(0, 1, 2, 3)
    view = View(owner=17)
    view.columns[0].data = ct.addressof(data)
    view.columns[0].size = ct.sizeof(data)
    frame = NativeFrame(lib, view, 0)
    rows = RecipeRows(1, frame.column(0)[:2], frame.column(0)[2:3], None)
    trajectory = NativeTrajectory(lib, DecisionRecipes("opening", rows, (), ()))
    retained = frame.column(0, 2)[1:, 1]
    owner = ref(frame)
    del rows, frame
    gc.collect()
    assert owner() is not None and not drops.frames
    del trajectory
    gc.collect()
    # Rust paths own boundary records. Exported columns only need the frame.
    assert drops.trajectories == [42]
    assert not drops.frames and retained.tolist() == [3] and not retained.flags.writeable
    del retained
    gc.collect()
    assert owner() is None and drops.frames == [17]


def test_repeated_destruction_without_module_globals(monkeypatch: pytest.MonkeyPatch) -> None:
    drops = _Library()
    lib = cast(ct.CDLL, drops)
    frame = NativeFrame(lib, View(owner=17), 0)
    trajectory = NativeTrajectory(lib, cast(DecisionRecipes, object()))
    monkeypatch.setattr(native_frame, "ct", None)
    for _ in range(2):
        frame.__del__()
        trajectory.__del__()
    del frame, trajectory
    assert drops.frames == [17]
    assert drops.trajectories == [42]


@pytest.mark.filterwarnings("error::pytest.PytestUnraisableExceptionWarning")
def test_batch_destruction_releases_every_native_frame_once() -> None:
    drops = _Library()
    lib = cast(ct.CDLL, drops)
    frames = [NativeFrame(lib, View(owner=i), 0) for i in range(1, 5001)]
    frames.clear()
    gc.collect()
    assert sorted(drops.frames) == list(range(1, 5001))
