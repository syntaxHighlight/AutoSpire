"""Exercise BorrowedFrame lifetime anchors and metadata decoding via PyO3."""

import gc
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from weakref import ref

import numpy as np
import pytest

from autospire.engine import load_catalog
from autospire.engine import rollout as native_frame
from autospire.engine.native import default_extension_path, load_native_extension
from autospire.engine.rollout import BorrowedFrame, BorrowedTrajectory, NativePairs
from autospire.engine.training_vocabulary import FrozenVocabulary, InstalledVocabulary
from autospire.recipes import DecisionRecipes, RecipeContinuity, RecipeRows, RecipeVocabulary

ROOT = Path(__file__).resolve().parents[2]
FORK = ROOT / "vendor/spire-sim"


def _vocab(vocab_id: str, table_size: int = 1) -> RecipeVocabulary:
    stub = object.__new__(InstalledVocabulary)
    stub.plan = FrozenVocabulary(vocab_id, b"{}", table_size, (), ())
    return RecipeVocabulary(stub, table_size)


@pytest.fixture(scope="module")
def installed_vocab() -> InstalledVocabulary:
    if not default_extension_path(FORK).is_file():
        pytest.skip("compiled _spire_native extension not present")
    return load_catalog(FORK, ROOT)


class _Owner:
    pass


class _FakeRawFrame:
    """Minimal in-memory PyFrame stand-in for pure-Python metadata/continuity tests."""

    def __init__(
        self,
        *,
        offsets: list[int] | None = None,
        indices: list[int] | None = None,
        weights: list[float] | None = None,
        sections: list[tuple[int, int]] | None = None,
        operations: list[int] | None = None,
        pairs: list[int] | None = None,
        removed: list[int] | None = None,
        outcome: int = 0,
        native_steps: int = 0,
        forced_steps: int = 0,
        battles: int = 0,
        floors: tuple[int, int, int] = (0, 0, 0),
        bosses: tuple[int, int, int] = (0, 0, 0),
        scene_kind: int = 0,
        cleared_act3_first_boss: bool = False,
    ) -> None:
        self._cols: dict[int, np.ndarray] = {
            0: np.array(offsets or [0], dtype=np.uint32),
            1: np.array(indices or [], dtype=np.uint32),
            2: np.array(weights or [], dtype=np.float32),
            4: np.array([], dtype=np.int32),
            5: np.array(operations or [], dtype=np.uint32),
            6: np.array([], dtype=np.int32),
            7: np.array([], dtype=np.uint32),
            8: np.array(pairs or [], dtype=np.uint32),
            9: np.array(removed or [], dtype=np.uint32),
            10: np.array([], dtype=np.uint32),
            11: np.array([], dtype=np.uint32),
        }
        for arr in self._cols.values():
            arr.setflags(write=False)
        self._sections = sections or []
        self.outcome = outcome
        self.native_steps = native_steps
        self.forced_steps = forced_steps
        self.battles = battles
        self.floors = list(floors)
        self.bosses = list(bosses)
        self.act = 0
        self.floor = 0
        self.in_combat = 0
        self.player_hp_fraction = -1.0
        self.scene_kind = scene_kind
        self.cleared_act3_first_boss = cleared_act3_first_boss

    @property
    def row_count(self) -> int:
        return max(0, int(self._cols[0].size) - 1)

    @property
    def edge_count(self) -> int:
        return 0

    @property
    def operation_count(self) -> int:
        return int(self._cols[5].size)

    @property
    def has_critic(self) -> bool:
        return bool(self._cols[7].size)

    def sections_raw(self) -> list[tuple[int, int]]:
        return list(self._sections)

    def column(self, index: int) -> np.ndarray:
        return self._cols[index]


def test_section_and_continuity_pairs_are_values_independent_of_frame() -> None:
    frame = BorrowedFrame(_FakeRawFrame(offsets=[0, 0, 0], sections=[(1, 1), (0, 1)], pairs=[1, 0, 0, 1], removed=[2]))
    sections = frame.decision("b").sections
    link = frame.continuity("a", "b")
    del frame
    assert sections == ((native_frame.SECTIONS[1], 1), (native_frame.SECTIONS[0], 1))
    assert link.pairs == ((1, 0), (0, 1))
    assert link.removed_rows == (2,)
    empty = BorrowedFrame(_FakeRawFrame(offsets=[0]))
    assert empty.decision("b").sections == ()
    assert empty.continuity("a", "b").pairs == ()


def test_native_continuity_borrows_both_columns_and_keeps_pair_semantics() -> None:
    frame = BorrowedFrame(_FakeRawFrame(pairs=[5, 1, 3, 0], removed=[4]))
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
    assert last.tolist() == [1]
    with pytest.raises(ValueError):
        last.setflags(write=True)


def test_complete_csr_is_borrowed_only_on_first_use(
    installed_vocab: InstalledVocabulary, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ext = load_native_extension(FORK)
    raw = ext.make_test_frame(
        installed_vocab._raw,
        sections=[],
        offsets=[0, 1, 3],
        indices=[23, 41, 65],
        coefficients=[1.0, 0.0, -1.0],
    )
    frame = BorrowedFrame(raw)
    requested: list[int] = []
    original = BorrowedFrame.column

    def column(self, index, *args, **kwargs):
        requested.append(index)
        return original(self, index, *args, **kwargs)

    monkeypatch.setattr(BorrowedFrame, "column", column)
    rows = frame.decision("a").entities
    del frame, raw
    assert rows.row_count == 2 and requested == []
    part, = rows.parts
    assert part is rows.parts[0] and requested == [0, 1, 2]
    assert part.offsets.tolist() == [0, 1, 3] and part.indices.tolist() == [23, 41, 65]
    assert part.coefficients is not None
    weights = part.coefficients[::2]
    del part, rows
    gc.collect()
    assert weights.tolist() == [1.0, -1.0]
    with pytest.raises(ValueError):
        weights.setflags(write=True)


def test_short_strided_critic_column_skips_absent_queues_and_unknown_kinds(
    installed_vocab: InstalledVocabulary,
) -> None:
    ext = load_native_extension(FORK)
    raw = ext.make_test_frame(
        installed_vocab._raw,
        sections=[],
        offsets=[0],
        indices=[],
        critic=[(0, 4100, 2), (2, 4111, 0), (3, 8, 4), (3, 10, 5), (5, 1, 9)],
    )
    frame = BorrowedFrame(raw)
    critic = frame.critic("b")
    del frame, raw
    assert critic.record_counts == (1, 0, 1, 2, 0)
    assert critic.draw_order is not None and critic.draw_order.upgrade_level.tolist() == [2]
    assert critic.elite_definition_indices is not None and critic.elite_definition_indices.tolist() == [4111]
    assert critic.enemy_moves is not None
    assert critic.enemy_moves.enemy_row.tolist() == [8, 10]
    assert critic.enemy_moves.move_index.tolist() == [4, 5]
    assert not critic.enemy_moves.move_index.flags.writeable

    raw_normal = ext.make_test_frame(installed_vocab._raw, sections=[], offsets=[0], indices=[], critic=[(1, 4102, 0)])
    assert BorrowedFrame(raw_normal).critic("b").record_counts == (0, 1, 0, 0, 0)
    raw_empty = ext.make_test_frame(installed_vocab._raw, sections=[], offsets=[0], indices=[])
    assert BorrowedFrame(raw_empty).critic("b").record_counts == (0, 0, 0, 0, 0)


def test_borrowed_frame_columns_preserve_native_dtypes_and_readonly_views(
    installed_vocab: InstalledVocabulary,
) -> None:
    ext = load_native_extension(FORK)
    raw = ext.make_test_frame(
        installed_vocab._raw,
        sections=[],
        offsets=[0, 1, 2],
        indices=[23, 41],
        coefficients=[1.5, -0.5],
        edges=[(0, 1, 0, -1)],
    )
    frame = BorrowedFrame(raw)
    assert frame.column(0).dtype == np.uint32
    assert frame.column(1).dtype == np.uint32
    assert frame.column(2).dtype == np.float32
    assert frame.column(4, 4).dtype == np.int32
    assert frame.column(4, 4).shape == (1, 4)
    for col in (frame.column(0), frame.column(1), frame.column(2), frame.column(4, 4)):
        assert not col.flags.writeable
    with pytest.raises(TypeError):
        frame.column(2, dtype=np.float32)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        frame.decision("r1", "r0")  # type: ignore[call-arg]
    link = frame.continuity("r0", "r1")
    assert (link.from_revision, link.to_revision) == ("r0", "r1")


def test_trajectory_owner_and_batch_destruction_release_every_owner() -> None:
    rows = RecipeRows(1, np.array([0, 1], np.uint32), np.array([0], np.uint32), None)
    owner = _Owner()
    owner_ref = ref(owner)
    trajectory = BorrowedTrajectory(SimpleNamespace(logps=lambda _: []), owner, [DecisionRecipes("opening", rows, (), ())])
    del owner
    gc.collect()
    assert owner_ref() is not None
    del trajectory
    gc.collect()
    assert owner_ref() is None


@pytest.mark.filterwarnings("error::pytest.PytestUnraisableExceptionWarning")
def test_batch_destruction_on_learner_releases_every_owner() -> None:
    frames = [BorrowedFrame(_FakeRawFrame(), _Owner()) for _ in range(5000)]
    owners = [ref(frame.owner) for frame in frames]
    with ThreadPoolExecutor(max_workers=1) as learner:
        learner.submit(frames.clear).result()
    gc.collect()
    assert all(owner() is None for owner in owners)


def test_scene_kind_and_cleared_act3_first_boss_exposure_and_fallback(
    installed_vocab: InstalledVocabulary,
) -> None:
    from autospire.recipes import RecipeAction, RecipeRoutes
    from autospire.representation.packing import prepare_decision
    from autospire.representation.recipe_steps import infer_scene_kind
    from autospire.representation.scene_schema import OPERATIONS, ROLES, SCENE_KINDS, validate_symbols

    assert SCENE_KINDS == ("combat", "card_select", "map", "meta")

    ext = load_native_extension(FORK)
    ops = validate_symbols(OPERATIONS)
    roles = validate_symbols(ROLES)
    for kind in range(4):
        raw = ext.make_test_frame(
            installed_vocab._raw,
            sections=[],
            offsets=[0, 1],
            indices=[1],
            operations=[ops["end_turn"]],
            scene_kind=kind,
            cleared_act3_first_boss=(kind == 3),
        )
        frame = BorrowedFrame(raw)
        assert raw.scene_kind == kind
        assert frame.scene_kind == kind
        assert raw.cleared_act3_first_boss is (kind == 3)
        assert frame.cleared_act3_first_boss is (kind == 3)
        decision = frame.decision(f"k:{kind}")
        prepared = prepare_decision(decision, operation_ids=ops, role_ids=roles)
        assert prepared.scene_kind == kind

    # BorrowedFrame reads scene_kind and cleared_act3_first_boss directly from the raw frame.
    combat_stub = BorrowedFrame(_FakeRawFrame(offsets=[0, 1], indices=[1], sections=[(1, 1)], scene_kind=0))
    assert combat_stub.scene_kind == 0
    assert combat_stub.cleared_act3_first_boss is False
    assert infer_scene_kind(combat_stub.decision("c")) == 0

    meta_stub = BorrowedFrame(
        _FakeRawFrame(offsets=[0, 1], indices=[1], sections=[(0, 1)], scene_kind=3, cleared_act3_first_boss=True),
    )
    assert meta_stub.scene_kind == 3
    assert meta_stub.cleared_act3_first_boss is True
    assert infer_scene_kind(meta_stub.decision("m")) == 3

    # Pure-Python DecisionRecipes without native_frame infer scene_kind from sections and routes.
    rows = RecipeRows(1, np.array([0, 1], np.uint32), np.array([1], np.uint32), None)
    meta_dec = DecisionRecipes("meta", rows, (("player", 1),), (), RecipeRoutes((RecipeAction("end_turn", 0, ()),)))
    assert infer_scene_kind(meta_dec) == 3
    map_dec = DecisionRecipes("map", rows, (("player", 1),), (), RecipeRoutes((RecipeAction("travel", 0, ()),)))
    assert infer_scene_kind(map_dec) == 2
    sel_dec = DecisionRecipes("sel", rows, (("player", 1),), (), RecipeRoutes((RecipeAction("select_one", 0, ()),)))
    assert infer_scene_kind(sel_dec) == 1
    in_combat_sel = DecisionRecipes(
        "csel", rows, (("player", 1), ("combat", 1)), (), RecipeRoutes((RecipeAction("select_one", 0, ()),)),
    )
    assert infer_scene_kind(in_combat_sel) == 0
