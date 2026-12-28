"""Exercise BorrowedFrame lifetime anchors and metadata decoding via PyO3."""

import gc
from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace
from weakref import ref

import numpy as np
import pytest

from autospire.config import DEFAULT_NONCOMBAT_MAP_DEPTH
from autospire.engine import load_catalog
from autospire.engine.native import default_extension_path, load_native_extension
from autospire.engine.native_frame import BorrowedFrame, BorrowedTrajectory
from autospire.engine.rollout import NativeRollout
from autospire.engine.training_vocabulary import SECTIONS, FrozenVocabulary, InstalledVocabulary
from autospire.recipes import DecisionRecipes, RecipeRows, RecipeVocabulary
from autospire.representation.scene_layout import SceneEncoding, scene_layout, unpack_native_eager_batch
from autospire.torch_model.scene_encoder import _compile_scene_edges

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
        }
        for arr in self._cols.values():
            arr.setflags(write=False)
        self._sections = sections or []
        self.sections_reads = 0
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
        self.sections_reads += 1
        return list(self._sections)

    def column(self, index: int) -> np.ndarray:
        return self._cols[index]


def test_sections_are_read_lazily_and_cached() -> None:
    raw = _FakeRawFrame(offsets=[0, 0, 0], sections=[(1, 1), (0, 1)])
    frame = BorrowedFrame(raw)
    decision = frame.decision("b")
    assert raw.sections_reads == 0
    sections = decision.sections
    assert raw.sections_reads == 1
    assert decision.sections == sections
    assert raw.sections_reads == 1
    del frame
    assert sections == ((SECTIONS[1], 1), (SECTIONS[0], 1))
    empty = BorrowedFrame(_FakeRawFrame(offsets=[0]))
    assert empty.decision("b").sections == ()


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
    with pytest.raises(ValueError, match="out of range"):
        frame.column(8)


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


def _check_encoding(actual: SceneEncoding) -> None:
    compiled = actual._compiled_edges
    assert compiled is not None and compiled is _compile_scene_edges(actual)
    for field in fields(compiled):
        value = getattr(compiled, field.name)
        if field.name == "fold" and value is not None:
            for column in value:
                assert not column.flags.writeable and column.flags.c_contiguous
        elif isinstance(value, np.ndarray):
            assert not value.flags.writeable and value.flags.c_contiguous


def check_native_scene(decision: DecisionRecipes) -> None:
    for depth in (0, 2, 4):
        scene = scene_layout(decision, noncombat_map_depth=depth)
        assert scene._native is not None
        actor = scene.actor_encoding()
        assert actor is scene.actor_encoding()
        _check_encoding(actor)
        retained = tuple(range(scene.row_count)) if scene.retained is None else tuple(scene.retained.tolist())
        for rows in ((), retained[:1], retained[::-2], retained):
            _check_encoding(scene.target_encoding(rows))


def test_compiled_slice_keeps_closed_rollout_alive() -> None:
    if not default_extension_path(FORK).is_file():
        pytest.skip("compiled _spire_native extension not present")
    installed = InstalledVocabulary.load(load_native_extension(FORK), ROOT, FORK)
    run = NativeRollout.new_batched(
        installed, [("Silent", "native-scene-lifetime", 0, "r0", 0, 101, True, False)],
        workers=1, capacity=1, max_steps=1, privileged=False, timeout_ms=10_000,
    )
    try:
        batch, ended, done = run.take_batch(1, 1, 65536, 10_000)
        assert batch is not None and not ended and not done
        (boundary,) = unpack_native_eager_batch(batch, scene_depth=DEFAULT_NONCOMBAT_MAP_DEPTH)
        used = run.stats()["live_frame_bytes"]
        scene = scene_layout(boundary.decision)
        assert run.stats()["live_frame_bytes"] > used
        actor = scene.actor_encoding()
        compiled = actor._compiled_edges
        assert compiled is not None
        column = next(
            array for array in (
                compiled.fold[0] if compiled.fold is not None else None, compiled.tag_rows,
            )
            if array is not None
        )[:1]
        expected = column.copy()
    finally:
        run.close()
    del batch, boundary, run, scene, actor, compiled
    gc.collect()
    np.testing.assert_array_equal(column, expected, strict=True)
    assert not column.flags.writeable
    del column
    gc.collect()
