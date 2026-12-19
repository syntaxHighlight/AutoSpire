"""Exercise native lifetime anchors independently of the simulator build."""

import ctypes as ct
import gc
from concurrent.futures import ThreadPoolExecutor
from typing import cast
from weakref import ref

import numpy as np
import pytest

from autospire.engine import native_frame
from autospire.engine.native_frame import NativeFrame, NativeTrajectory, View
from autospire.engine.native_scene import NativePairs
from autospire.engine.training_vocabulary import FrozenVocabulary, InstalledVocabulary
from autospire.recipe_wire import RecipeContinuity
from autospire.recipes import DecisionRecipes, RecipeError, RecipeRows, RecipeVocabulary


def _vocab(vocab_id: str, table_size: int = 1) -> RecipeVocabulary:
    stub = object.__new__(InstalledVocabulary)
    stub.plan = FrozenVocabulary(vocab_id, b"{}", table_size, (), ())
    return RecipeVocabulary(stub, table_size)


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


@pytest.mark.parametrize(("outcome", "source"), [(1, "run_ended_victory"), (2, "run_ended_defeat")])
def test_native_successor_binds_progress_and_continuity_to_the_settled_boundary(outcome: int, source: str) -> None:
    vocabulary = _vocab("test", 1)
    opening = _frame({0: [0, 0, 0], 5: [0, 0]})
    opening.view.native_steps = opening.view.forced_steps = 4
    first = opening.decision("a")
    initial = opening.successor("test", first)
    assert initial.bind(vocabulary) is first
    assert initial.continuity is initial.victory is initial.outcome_source is None
    assert initial.execution_progress is not None and initial.execution_progress.delta is None
    with pytest.raises(RecipeError, match="step counts"):
        initial.bind(vocabulary, opening.decision("foreign"))

    terminal = _frame({0: [0, 0], 8: [1, 0], 9: [0]})
    terminal.view.outcome = outcome
    terminal.view.native_steps, terminal.view.forced_steps, terminal.view.battles = 44, 43, 2
    terminal.view.floors[:] = (0, 1, 3)
    terminal.view.bosses[:] = (0, 1, 0)
    final = terminal.decision("b", previous="a")
    receipt = terminal.successor("test", final)
    assert receipt.victory == (outcome == 1) and receipt.outcome_source == source
    assert (receipt.native_steps, receipt.native_forced_steps, receipt.native_battles) == (44, 43, 2)
    assert receipt.execution_progress is not None and receipt.execution_progress.delta is not None
    delta = receipt.execution_progress.delta
    assert list(delta.floors_by_act) == [0, 1, 3] and list(delta.bosses_by_act) == [0, 1, 0]
    assert receipt.bind(vocabulary, first) is final
    assert receipt.continuity == RecipeContinuity("a", "b", ((1, 0),), (0,))
    with pytest.raises(RecipeError, match="predecessor"):
        receipt.bind(vocabulary, opening.decision("foreign"))
    with pytest.raises(RecipeError, match="vocabulary"):
        receipt.bind(_vocab("foreign", 1), first)
    forced = _frame({0: [0, 0]})
    forced.view.outcome = outcome
    forced.view.native_steps = forced.view.forced_steps = 7
    immediate = forced.successor("test", forced.decision("opening-terminal"), privileged=True)
    assert immediate.bind(vocabulary, privileged=True) is immediate.decision
    assert immediate.victory == (outcome == 1) and immediate.critic_inputs is None
    with pytest.raises(RecipeError, match="step counts"):
        immediate.bind(vocabulary, first, privileged=True)


def test_native_continuity_borrows_both_columns_and_keeps_pair_semantics() -> None:
    frame = _frame({8: [5, 1, 3, 0], 9: [4]})
    owner = ref(frame)
    link = frame.continuity("a", "b")
    pairs = link.pairs
    assert isinstance(pairs, NativePairs)
    assert np.shares_memory(pairs.first, frame.column(8))
    assert np.shares_memory(pairs.second, frame.column(8))
    del frame
    reference = RecipeContinuity("a", "b", ((5, 1), (3, 0)), (4,))
    assert link == reference and reference == link and hash(link) == hash(reference)
    assert pairs[::-1] == ((3, 0), (5, 1))
    assert dict(link.pairs) == {5: 1, 3: 0}
    last = pairs.second[:1]
    del link, pairs
    gc.collect()
    assert owner() is not None and last.tolist() == [1]
    with pytest.raises(ValueError):
        last.setflags(write=True)
    del last
    gc.collect()
    assert owner() is None


def test_complete_csr_is_borrowed_only_on_first_use(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = _frame({0: [0, 1, 3], 1: [23, 41, 65], 2: [0x3F800000, 0, 0xBF800000]})
    requested = []
    original = NativeFrame.column

    def column(self, index, *args, **kwargs):
        requested.append(index)
        return original(self, index, *args, **kwargs)

    monkeypatch.setattr(NativeFrame, "column", column)
    owner = ref(frame)
    rows = frame.decision("a").entities
    del frame
    assert rows.row_count == 2 and requested == []
    part, = rows.parts
    assert part is rows.parts[0] and requested == [0, 1, 2]
    assert part.offsets.tolist() == [0, 1, 3] and part.indices.tolist() == [23, 41, 65]
    assert part.coefficients is not None
    weights = part.coefficients[::2]
    del part, rows
    gc.collect()
    assert owner() is not None and weights.tolist() == [1.0, -1.0]
    with pytest.raises(ValueError):
        weights.setflags(write=True)
    del weights
    gc.collect()
    assert owner() is None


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
