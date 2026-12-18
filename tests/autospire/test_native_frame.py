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


def _frame(columns: dict[int, list[int]]) -> NativeFrame:
    view = View(owner=17)
    buffers = []
    for index, words in columns.items():
        data = (ct.c_uint32 * len(words))(*words)
        view.columns[index].data = ct.addressof(data)
        view.columns[index].size = ct.sizeof(data)
        buffers.append(data)
    return NativeFrame(ct.CDLL(None), view, buffers, 0)


def test_section_and_continuity_pairs_are_values_independent_of_frame() -> None:
    frame = _frame({0: [0, 0, 0], 3: [1, 1, 0, 1], 8: [1, 0, 0, 1], 9: [2]})
    sections = frame.decision("b").sections
    link = frame.continuity("a", "b")
    del frame
    assert sections == ((native_frame.SECTIONS[1], 1), (native_frame.SECTIONS[0], 1))
    assert link.pairs == ((1, 0), (0, 1))
    assert link.removed_rows == (2,)
    empty = _frame({0: [0]})
    assert empty.decision("b").sections == ()
    assert empty.continuity("a", "b").pairs == ()


def test_short_strided_critic_column_skips_absent_queues_and_unknown_kinds() -> None:
    frame = _frame({7: [0, 4100, 2, 2, 4111, 0, 3, 8, 4, 3, 10, 5, 5, 1, 9]})
    critic = frame.critic("b")
    del frame
    assert critic.record_counts == (1, 0, 1, 2, 0)
    assert critic.draw_order is not None and critic.draw_order.upgrade_level.tolist() == [2]
    assert critic.elite_definition_indices is not None and critic.elite_definition_indices.tolist() == [4111]
    assert critic.enemy_moves is not None
    assert critic.enemy_moves.enemy_row.tolist() == [8, 10]
    assert critic.enemy_moves.move_index.tolist() == [4, 5]
    assert not critic.enemy_moves.move_index.flags.writeable
    assert _frame({7: [1, 4102, 0]}).critic("b").record_counts == (0, 1, 0, 0, 0)
    assert _frame({}).critic("b").record_counts == (0, 0, 0, 0, 0)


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
    with pytest.raises(ValueError):
        retained.setflags(write=True)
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
