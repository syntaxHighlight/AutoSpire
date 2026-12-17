"""Exercise native lifetime anchors independently of the simulator build."""

import ctypes as ct
import gc
from concurrent.futures import ThreadPoolExecutor
from typing import cast
from weakref import ref

import pytest

from autospire.engine import native_frame
from autospire.engine.native_frame import NativeFrame, NativeTrajectory, View
from autospire.recipes import DecisionRecipes, RecipeRows


class _Owner:
    pass


class _Extension:
    @staticmethod
    def new_trajectory() -> tuple[int, _Owner]:
        return 42, _Owner()


def test_trajectory_boundaries_and_last_slice_share_frame(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(native_frame, "load_native_extension", lambda path: _Extension())
    lib = ct.CDLL(None)
    data = (ct.c_uint32 * 4)(0, 1, 2, 3)
    view = View(owner=17)
    view.columns[0].data = ct.addressof(data)
    view.columns[0].size = ct.sizeof(data)
    frame = NativeFrame(lib, view, data, 0)
    rows = RecipeRows(1, frame.column(0)[:2], frame.column(0)[2:3], None)
    trajectory = NativeTrajectory(lib, DecisionRecipes("opening", rows, (), ()))
    retained = frame.column(0, 2)[1:, 1]
    frame_owner = ref(data)
    path_owner = ref(trajectory.owner)
    del rows, frame, data
    gc.collect()
    assert frame_owner() is not None and path_owner() is not None
    del trajectory
    gc.collect()
    assert path_owner() is None and frame_owner() is not None
    assert retained.tolist() == [3] and not retained.flags.writeable
    del retained
    gc.collect()
    assert frame_owner() is None


@pytest.mark.filterwarnings("error::pytest.PytestUnraisableExceptionWarning")
def test_batch_destruction_on_learner_releases_every_owner() -> None:
    lib = cast(ct.CDLL, object())
    frames = [NativeFrame(lib, View(owner=i), _Owner(), 0) for i in range(1, 5001)]
    owners = [ref(frame.owner) for frame in frames]
    with ThreadPoolExecutor(max_workers=1) as learner:
        learner.submit(frames.clear).result()
    gc.collect()
    assert all(owner() is None for owner in owners)
