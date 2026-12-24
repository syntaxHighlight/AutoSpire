"""Native rollout scheduler, frames, scenes, routes, and step settlement via PyO3."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from itertools import count
from threading import Condition, Lock
from typing import TYPE_CHECKING, Any, overload

import numpy as np
from numpy.typing import NDArray

from autospire.config import DEFAULT_NONCOMBAT_MAP_DEPTH, normalize_character_name
from autospire.critic_inputs import CriticDrawOrder, CriticEnemyMoves, CriticInputs, CriticUnknownRooms
from autospire.engine import EngineError
from autospire.engine.native import load_native_extension, rust_frame_budget_bytes
from autospire.engine.training_vocabulary import SECTIONS
from autospire.json_types import JSONObject
from autospire.recipes import (
    BorrowedRecipeRows,
    DecisionRecipes,
    RecipeAction,
    RecipeContinuity,
    RecipeError,
    RecipeOperand,
    RecipeRelation,
    RecipeRoutes,
    RecipeRowGroup,
    RecipeRows,
)
from autospire.representation.planning import PlanningCounts
from autospire.representation.recipe_steps import ActionRoutes, OperandRoutes
from autospire.representation.scene_layout import (
    SceneEncoding,
    SceneLayout,
    _CompiledSceneEdges,
)
from autospire.representation.scene_schema import OPERATIONS, RELATIONS, ROLES, validate_symbols

if TYPE_CHECKING:
    from autospire.engine.training_vocabulary import InstalledVocabulary
    from autospire.representation.recipe_steps import RecipeStep

_rounds = count()
_OPERATIONS = validate_symbols(OPERATIONS)
_ROLES = validate_symbols(ROLES)
_EMPTY_OPERANDS = OperandRoutes((), (), ())

type FusedSettled = tuple[
    SceneLayout,
    SceneEncoding | None,
    RecipeRowGroup | None,
    NDArray[np.int32],
    NDArray[np.int32],
    NDArray[np.int32],
    PlanningCounts[int],
]


# ============================================================================
# Lazy sequence wrappers over zero-copy NumPy views
# ============================================================================

class _Edges(Sequence[RecipeRelation]):
    """Expose the diagnostic records lazily. Training reads only the columns."""

    __slots__ = ("dst", "kind", "pos", "src")

    def __init__(
        self,
        src: NDArray[np.int32],
        dst: NDArray[np.int32],
        kind: NDArray[np.int32],
        pos: NDArray[np.int32],
    ) -> None:
        self.src, self.dst, self.kind, self.pos = src, dst, kind, pos

    def __len__(self) -> int:
        return self.src.size

    @overload
    def __getitem__(self, index: int) -> RecipeRelation: ...
    @overload
    def __getitem__(self, index: slice) -> tuple[RecipeRelation, ...]: ...
    def __getitem__(self, index: int | slice) -> RecipeRelation | tuple[RecipeRelation, ...]:
        if isinstance(index, slice):
            return tuple(self[i] for i in range(*index.indices(len(self))))
        pos = int(self.pos[index])
        return RecipeRelation(
            int(self.src[index]),
            int(self.dst[index]),
            RELATIONS[int(self.kind[index])],
            None if pos < 0 else pos,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Sequence) or isinstance(other, (str, bytes)):
            return NotImplemented
        return tuple(self) == tuple(other)

    def __hash__(self) -> int:
        return hash(tuple(self))


class NativePairs(Sequence[tuple[int, int]]):
    """Expose diagnostic index pairs lazily. Training reads only the compiled columns."""

    __slots__ = ("first", "second")

    def __init__(self, first: np.ndarray, second: np.ndarray) -> None:
        self.first, self.second = first, second

    def __len__(self) -> int:
        return self.first.size

    def __iter__(self) -> Iterator[tuple[int, int]]:
        return zip(self.first.tolist(), self.second.tolist(), strict=True)

    @overload
    def __getitem__(self, index: int) -> tuple[int, int]: ...
    @overload
    def __getitem__(self, index: slice) -> tuple[tuple[int, int], ...]: ...
    def __getitem__(self, index: int | slice) -> tuple[int, int] | tuple[tuple[int, int], ...]:
        if isinstance(index, slice):
            return tuple(self[i] for i in range(*index.indices(len(self))))
        return int(self.first[index]), int(self.second[index])

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Sequence) or isinstance(other, (str, bytes)):
            return NotImplemented
        return tuple(self) == tuple(other)

    def __hash__(self) -> int:
        return hash(tuple(self))


# ============================================================================
# Frame & Trajectory wrappers backed by PyFrame / PyTrajectory
# ============================================================================

class _Records[T](Sequence[T]):
    """Access individual records for inspection without expanding the whole domain."""

    __slots__ = ("_count", "frame")

    def __init__(self, frame: BorrowedFrame, count: int) -> None:
        self.frame = frame
        self._count = count

    def __len__(self) -> int:
        return self._count

    def _read(self, index: int) -> T:
        raise NotImplementedError

    @overload
    def __getitem__(self, index: int) -> T: ...
    @overload
    def __getitem__(self, index: slice) -> tuple[T, ...]: ...
    def __getitem__(self, index: int | slice) -> T | tuple[T, ...]:
        if isinstance(index, slice):
            return tuple(self._read(i) for i in range(*index.indices(self._count)))
        return self._read(range(self._count)[index])


class _Relations(_Records[RecipeRelation]):
    __slots__ = ()

    def _read(self, index: int) -> RecipeRelation:
        a, b, k, pos = self.frame.column(4, 4, np.int32)[index].tolist()
        return RecipeRelation(a, b, RELATIONS[k], pos if pos >= 0 else None)


class _Actions(_Records[RecipeAction]):
    __slots__ = ("_selected",)

    def __init__(self, frame: BorrowedFrame, count: int) -> None:
        super().__init__(frame, count)
        self._selected: RecipeAction | None = None

    def _read(self, index: int) -> RecipeAction:
        if (selected := self._selected) is not None and selected.command_ordinal == index:
            return selected
        op_id, raw_operands = self.frame._raw.action_record(index)
        operands = tuple(
            RecipeOperand(ROLES[r], "scalar" if k else "row", v)
            for r, k, v in raw_operands
        )
        selected = RecipeAction(OPERATIONS[op_id], index, operands)
        self._selected = selected
        return selected


class BorrowedFrame:
    """Zero-copy Python view over a PyO3 `PyFrame`."""

    __slots__ = ("__weakref__", "_ext", "_raw", "owner", "timings")

    def __init__(self, raw: Any, owner: object = None, *, ext: Any = None) -> None:
        self._raw = raw
        self.owner = owner
        self._ext = ext
        self.timings: JSONObject | None = None

    @property
    def view(self) -> Any:
        return self._raw

    @property
    def nbytes(self) -> int:
        return int(self._raw.nbytes)

    def column(self, index: int, width: int = 1, dtype: Any = np.uint32) -> np.ndarray:
        _ = dtype
        array: np.ndarray = self._raw.column(index)
        return array.reshape(-1, width) if width > 1 else array

    def _sections(self) -> tuple[tuple[str, int], ...]:
        return tuple((SECTIONS[k], n) for k, n in self._raw.sections_raw())

    def decision(self, revision: str, previous: str | None = None) -> DecisionRecipes:
        _ = previous
        rows = BorrowedRecipeRows(int(self._raw.row_count), self)
        edges = _Relations(self, int(self._raw.edge_count))
        routes = RecipeRoutes(_Actions(self, int(self._raw.operation_count)))
        return DecisionRecipes(
            revision, rows, self._sections(), edges, routes, native_observed=None, native_frame=self,
        )

    def continuity(self, previous: str, revision: str) -> RecipeContinuity:
        col9 = self.column(9)
        removed = tuple(col9.tolist()) if col9.size else ()
        column = self.column(8)
        pairs = NativePairs(column[::2], column[1::2]) if column.size else ()
        return RecipeContinuity(previous, revision, pairs, removed)

    def critic(self, revision: str) -> CriticInputs:
        if not self._raw.has_critic:
            return CriticInputs(revision, None, None, None, None, None)
        b1, b2, b3, b4, b5, known_draw = self._raw.decode_critic()
        values = self.column(7, 3)
        draw = values[:b1]
        normal = values[b1:b2]
        elite = values[b2:b3]
        moves = values[b3:b4]
        rooms = values[b4:b5]
        previews = None
        if len(rooms):
            room_kinds = rooms[:, 2:].view(np.uint8)[:, 0 if np.little_endian else -1]
            previews = CriticUnknownRooms(rooms[:, 1], room_kinds)
        return CriticInputs(
            revision,
            CriticDrawOrder(draw[:, 1], draw[:, 2]) if known_draw else None,
            normal[:, 1] if len(normal) else None,
            elite[:, 1] if len(elite) else None,
            CriticEnemyMoves(moves[:, 1], moves[:, 2]) if len(moves) else None,
            previews,
        )


class BorrowedTrajectory:
    """Wrapper over a PyO3 `PyTrajectory` enforcing decision boundary alignment."""

    __slots__ = ("_raw", "boundaries", "owner")

    def __init__(self, raw: Any, owner: object, boundaries: list[DecisionRecipes]) -> None:
        self._raw = raw
        self.owner = owner
        self.boundaries = boundaries

    def logps(self, steps: Sequence[RecipeStep]) -> tuple[float, ...]:
        if len(self.boundaries) != len(steps) + 1:
            raise EngineError("Missing native trajectory boundary")
        path = []
        for index, step in enumerate(steps):
            if step.decision is not self.boundaries[index] or step.after is not self.boundaries[index + 1]:
                raise EngineError("Training step belongs to a different native boundary")
            path.append(step.command_ordinal)
        try:
            return tuple(self._raw.logps(path))
        except ValueError as exc:
            raise EngineError(str(exc)) from exc


# ============================================================================
# Scene & Routes & Settlement helpers
# ============================================================================

def _cold_groups_from_columns(
    cols: tuple[NDArray[np.int32], NDArray[np.int32], NDArray[np.int32]] | None,
) -> tuple[tuple[int, NDArray[np.int32]], ...]:
    if cols is None:
        return ()
    piles, lens, members = cols
    groups: list[tuple[int, NDArray[np.int32]]] = []
    cursor = 0
    for pile_id, length in zip(piles.tolist(), lens.tolist(), strict=True):
        groups.append((pile_id, members[cursor:cursor + length]))
        cursor += length
    return tuple(groups)


def materialize_encoding(
    raw_enc: Any,
) -> tuple[
    Sequence[RecipeRelation],
    tuple[tuple[int, int, int, int], ...],
    tuple[tuple[int, NDArray[np.int32]], ...],
    _CompiledSceneEdges,
]:
    """Build diagnostic and compiled edge views on demand from a PySceneEncoding."""
    fold_cols = raw_enc.fold_columns()
    if fold_cols is not None:
        f_src, f_dst, f_kind, f_pos, f_type, f_mod = fold_cols
        folds: Sequence[RecipeRelation] = _Edges(f_src, f_dst, f_kind, f_pos)
        fold = (f_src, f_dst, f_type, f_mod)
    else:
        folds = ()
        fold = None

    tag_cols = raw_enc.tag_columns()
    if tag_cols is not None:
        t_rows, t_vals, t_slots, t_pos, t_mod = tag_cols
        tags: tuple[tuple[int, int, int, int], ...] = tuple(
            zip(t_rows.tolist(), t_vals.tolist(), t_slots.tolist(), t_pos.tolist(), strict=True)
        )
    else:
        t_rows = t_vals = t_slots = t_mod = None
        tags = ()

    cold_cols = raw_enc.cold_columns()
    cold_groups = _cold_groups_from_columns(cold_cols)
    if cold_cols is not None:
        c_piles, c_lens, c_members = cold_cols
    else:
        c_piles = c_lens = c_members = None

    compiled_edges = _CompiledSceneEdges(
        fold, t_rows, t_vals, t_slots, t_mod, raw_enc.max_tag, c_members, c_piles, c_lens,
    )
    return folds, tags, cold_groups, compiled_edges


def materialize_layout_graph(
    raw_layout: Any,
) -> tuple[
    Sequence[RecipeRelation],
    tuple[tuple[int, int, int, int], ...],
    tuple[tuple[int, NDArray[np.int32]], ...],
]:
    """Build diagnostic layout graph views on demand from a PySceneLayout."""
    fold_cols = raw_layout.fold_columns()
    folds: Sequence[RecipeRelation] = _Edges(*fold_cols) if fold_cols is not None else ()
    tag_cols = raw_layout.tag_columns()
    if tag_cols is not None:
        t_rows, t_vals, t_slots, t_pos = tag_cols
        tags: tuple[tuple[int, int, int, int], ...] = tuple(
            zip(t_rows.tolist(), t_vals.tolist(), t_slots.tolist(), t_pos.tolist(), strict=True)
        )
    else:
        tags = ()
    cold_groups = _cold_groups_from_columns(raw_layout.cold_columns())
    return folds, tags, cold_groups


class NativeScene:
    __slots__ = ("_raw", "actions", "actor", "count", "frame", "rows")

    def __init__(
        self,
        frame: BorrowedFrame,
        raw_scene: Any,
        count: int,
        actor: SceneEncoding,
        actions: ActionRoutes | None,
        rows: RecipeRows | None,
    ) -> None:
        self.frame = frame
        self._raw = raw_scene
        self.count = count
        self.actor = actor
        self.actions = actions
        self.rows = rows

    def encode(self, rows: tuple[int, ...] | None) -> SceneEncoding:
        try:
            raw_enc = self._raw.encode(list(rows) if rows is not None else None)
        except ValueError as exc:
            raise RecipeError(str(exc)) from exc
        return scene_encoding_from_native(raw_enc)


def scene_encoding_from_native(raw_enc: Any) -> SceneEncoding:
    inputs_arr = raw_enc.inputs
    return SceneEncoding(
        raw_enc.row_count,
        inputs_arr,
        raw_enc.outputs,
        _folds=None,
        _owner_tags=None,
        _cold_groups=None,
        _compiled_edges_cache=None,
        _input_arr=inputs_arr,
        _native=raw_enc,
    )


def scene_layout_from_native(
    frame: BorrowedFrame, raw_layout: Any, depth: int,
) -> SceneLayout:
    count = raw_layout.row_count
    actor_encoding = scene_encoding_from_native(raw_layout.actor)
    routes_arr = raw_layout.routes
    routes = route_columns(routes_arr) if routes_arr is not None else None
    csr_pair = raw_layout.csr
    rows = selected_row_columns(csr_pair[0], csr_pair[1]) if csr_pair is not None else None
    return SceneLayout(
        count,
        raw_layout.retained,
        raw_layout.positions,
        _folds=None,
        _owner_tags=None,
        action_rows=raw_layout.actions,
        noncombat_map_depth=depth,
        _cold_groups=None,
        _native=NativeScene(frame, raw_layout, count, actor_encoding, routes, rows),
    )


def native_layout(frame: BorrowedFrame, depth: int) -> SceneLayout:
    try:
        raw_layout = frame._raw.scene(depth)
    except ValueError as exc:
        raise RecipeError(str(exc)) from exc
    return scene_layout_from_native(frame, raw_layout, depth)


def route_columns(raw_routes: Any) -> ActionRoutes:
    operations = raw_routes.operations
    groups: list[OperandRoutes] = []
    for i in range(4):
        owners, roles, values = raw_routes.group(i)
        groups.append(OperandRoutes(owners, roles, values) if owners.size else _EMPTY_OPERANDS)
    row, preview, scalar, position = groups
    return ActionRoutes(operations, row, scalar, position, preview, _native=raw_routes)


def _to_i32_list(col: Any) -> list[int] | None:
    arr = np.asarray(col, dtype=np.int64)
    if arr.size and (arr.min() < -(2**31) or arr.max() >= 2**31):
        return None
    return arr.tolist()


def compact_actions(routes: ActionRoutes) -> Any | None:
    """Borrow native PyActionRoutes or construct one for standalone decisions."""
    if routes._native is not None:
        return routes._native
    ops = _to_i32_list(routes.operations)
    if ops is None:
        return None
    group_args: list[tuple[list[int], list[int], list[int]]] = []
    for group in (routes.row, routes.preview, routes.scalar, routes.position):
        owners = _to_i32_list(group.owners)
        roles = _to_i32_list(group.roles)
        values = _to_i32_list(group.values)
        if owners is None or roles is None or values is None:
            return None
        if len(roles) != len(owners) or len(values) != len(owners):
            raise RecipeError("Mismatched action operand column lengths")
        group_args.append((owners, roles, values))
    return load_native_extension().PyActionRoutes(ops, *group_args)


def selected_row_columns(csr: NDArray[np.uint32], count: int) -> RecipeRows:
    end = count + 1
    split = end + (csr.size - end) // 2
    return RecipeRows(count, csr[:end], csr[end:split], csr[split:].view(np.float32))


def action_routes(
    decision: DecisionRecipes,
    operation_ids: Mapping[str, int],
    role_ids: Mapping[str, int],
    scene: SceneLayout | None = None,
    encoding: SceneEncoding | None = None,
    *,
    ordinal: int | None = None,
) -> ActionRoutes | None:
    frame = decision.native_frame
    if (
        frame is None
        or (operation_ids is not _OPERATIONS and operation_ids != _OPERATIONS)
        or (role_ids is not _ROLES and role_ids != _ROLES)
    ):
        return None
    if ordinal is None:
        if scene is None or (native := scene._native) is None or native.frame is not frame or encoding is not native.actor:
            return None
        return native.actions
    if ordinal < 0:
        raise RecipeError("Invalid settled action ordinal")
    try:
        raw_routes = frame._raw.action_routes(_OPERATIONS["travel"], _ROLES["row"], _ROLES["col"], ordinal)
    except ValueError as exc:
        raise RecipeError(str(exc)) from exc
    return route_columns(raw_routes)


def select_rows(decision: DecisionRecipes, rows: NDArray[np.int32]) -> RecipeRows | None:
    """Select an int32 row array from a native frame into one contiguous CSR buffer in Rust."""
    frame = decision.native_frame
    if frame is None:
        return None
    count = int(rows.size)
    try:
        csr = frame._raw.select_rows(rows)
    except ValueError as exc:
        raise RecipeError(str(exc)) from exc
    return selected_row_columns(csr, count)


def _wrap_settled(
    settled: Any,
    after_frame: BorrowedFrame,
    after_entities: RecipeRowGroup,
    depth: int,
) -> FusedSettled:
    (
        after_py_layout,
        vis_before,
        vis_target,
        vis_removed,
        target_out,
        planning_record,
    ) = settled
    after_scene = scene_layout_from_native(after_frame, after_py_layout, depth)

    target_encoding: SceneEncoding | None = None
    target_recipes: RecipeRowGroup | None = None
    if target_out is not None:
        target_py_enc, target_csr = target_out
        target_encoding = scene_encoding_from_native(target_py_enc)
        if target_csr is None:
            target_recipes = after_entities
        else:
            target_recipes = selected_row_columns(target_csr[0], target_csr[1])

    return (
        after_scene,
        target_encoding,
        target_recipes,
        vis_before,
        vis_target,
        vis_removed,
        PlanningCounts(*planning_record),
    )


def settle_step(
    step: RecipeStep,
    scene: SceneLayout,
) -> FusedSettled | None:
    """Fuse after_scene, visible filtering, target_encoding/recipes, history CSR, and planning in one PyO3 call."""
    before_frame = step.decision.native_frame
    after_frame = step.after.native_frame
    native_scene = scene._native
    if before_frame is None or after_frame is None or native_scene is None:
        return None
    try:
        settled = before_frame._raw.settle_step(
            after_frame._raw, native_scene._raw, scene.noncombat_map_depth, step.command_ordinal,
        )
    except ValueError as exc:
        raise RecipeError(str(exc)) from exc
    return _wrap_settled(settled, after_frame, step.after.entities, scene.noncombat_map_depth)


# ============================================================================
# Rollout Scheduler (Root & NativeRollout)
# ============================================================================

class _EmptyView:
    outcome = 0
    act = 0
    floor = 0
    in_combat = 0
    player_hp_fraction = -1.0


_EMPTY_VIEW = _EmptyView()


class Root:
    """Root or final boundary. Only a leased nonterminal root can be submitted."""

    __slots__ = (
        "_decision", "_frame", "_opening", "_previous", "_revision", "_run", "_settled", "_trajectory",
        "attempt", "failure", "position", "retry_reason", "slot", "view",
    )

    def __init__(self, run: NativeRollout, item: tuple[Any, ...]) -> None:
        slot, attempt, position, py_frame, py_traj, failure, retry_reason, py_opening, py_settled = item
        self._run = run
        self.slot, self.attempt, self.position = slot, attempt, position
        self.failure: str | None = failure
        self.retry_reason: str | None = retry_reason
        self._trajectory = py_traj
        self._frame: BorrowedFrame | None = (
            BorrowedFrame(py_frame, run, ext=run._ext) if py_frame is not None else None
        )
        self.view: Any = py_frame if py_frame is not None else _EMPTY_VIEW
        self._opening = py_opening
        self._settled = py_settled
        self._decision: DecisionRecipes | None = None
        self._revision: str | None = None
        self._previous: str | None = None

    def opening_scene(self, depth: int) -> SceneLayout | None:
        if self._opening is None or self._frame is None:
            return None
        return scene_layout_from_native(self._frame, self._opening, depth)

    def take_settled(
        self, before_frame: BorrowedFrame, after_entities: RecipeRowGroup, depth: int,
    ) -> FusedSettled | None:
        settled_obj = self._settled
        if settled_obj is None or self._frame is None:
            return None
        self._settled = None
        return decode_settled(settled_obj, before_frame, self._frame, after_entities, depth)

    def decision(self) -> DecisionRecipes:
        if self.failure:
            raise EngineError(self.failure)
        assert self._frame is not None
        if self._decision is None:
            key = f"rollout:{self._run.number}:{self.slot}:{self.attempt}:"
            self._revision = f"{key}{self.position}"
            self._previous = f"{key}{self.position - 1}" if self.position else None
            self._decision = self._frame.decision(self._revision, self._previous)
        return self._decision

    def trajectory(self, steps: Sequence[RecipeStep]) -> BorrowedTrajectory:
        if self.failure or self._trajectory is None or not self.view.outcome or len(steps) != self.position:
            raise EngineError("Incomplete native trajectory")
        boundaries = [step.decision for step in steps]
        key = f"rollout:{self._run.number}:{self.slot}:{self.attempt}:"
        if any(d.revision != f"{key}{i}" for i, d in enumerate(boundaries)):
            raise EngineError("Training positions belong to a different rollout")
        boundaries.append(self.decision())
        return BorrowedTrajectory(self._trajectory, self._run, boundaries)


def decode_settled(
    settled_obj: Any,
    before_frame: BorrowedFrame,
    after_frame: BorrowedFrame,
    after_entities: RecipeRowGroup,
    depth: int,
) -> FusedSettled:
    try:
        decoded = settled_obj.decode(before_frame._raw, after_frame._raw)
    except ValueError as exc:
        raise RecipeError(str(exc)) from exc
    return _wrap_settled(decoded, after_frame, after_entities, depth)


def _prepare_starts(starts: Sequence[tuple[str, str, int]]) -> list[tuple[str, str, int]]:
    items: list[tuple[str, str, int]] = []
    for character, seed, ascension in starts:
        if "\0" in character or "\0" in seed or not 0 <= ascension <= 255:
            raise EngineError("Invalid native start parameters")
        items.append((normalize_character_name(character), seed, ascension))
    return items


class NativeRollout:
    def __init__(
        self,
        vocabulary: InstalledVocabulary,
        starts: Sequence[tuple[str, str, int]],
        *,
        workers: int,
        privileged: bool,
        timeout_ms: int,
        max_steps: int,
        retries: int = 1,
        capacity: int,
        scene_depth: int = DEFAULT_NONCOMBAT_MAP_DEPTH,
    ) -> None:
        self.number = next(_rounds)
        self._ext = vocabulary._ext
        self.vocabulary = vocabulary
        self._lifetime = Condition()
        self._take_lock = Lock()
        self._active = 0
        self.privileged = privileged
        self.capacity = capacity
        self.workers = min(workers, self.capacity)
        self.budget = rust_frame_budget_bytes()
        if min(self.workers, self.budget, max_steps, timeout_ms) <= 0 or retries < 0 or scene_depth < 0:
            raise ValueError("Invalid rollout budgets or concurrency")
        items = _prepare_starts(starts)
        self._remaining = len(starts)
        self._closed = False
        try:
            self._raw = self._ext.PyRollout(
                vocabulary._raw,
                items,
                self.workers,
                self.capacity,
                self.budget,
                timeout_ms,
                max_steps,
                retries,
                privileged,
                scene_depth,
            )
        except RuntimeError as exc:
            raise EngineError(str(exc)) from exc

    @classmethod
    def new_batched(
        cls,
        vocabulary: InstalledVocabulary,
        starts: Sequence[tuple[str, str, int, str, int, int, bool, bool]],
        *,
        workers: int,
        privileged: bool,
        timeout_ms: int,
        max_steps: int,
        retries: int = 1,
        capacity: int,
        scene_depth: int = DEFAULT_NONCOMBAT_MAP_DEPTH,
    ) -> NativeRollout:
        self = cls.__new__(cls)
        self.number = next(_rounds)
        self._ext = vocabulary._ext
        self.vocabulary = vocabulary
        self._lifetime = Condition()
        self._take_lock = Lock()
        self._active = 0
        self.privileged = privileged
        self.capacity = capacity
        self.workers = min(workers, self.capacity)
        self.budget = rust_frame_budget_bytes()
        if min(self.workers, self.budget, max_steps, timeout_ms) <= 0 or retries < 0 or scene_depth < 0:
            raise ValueError("Invalid rollout budgets or concurrency")
        items: list[tuple[str, str, int, str, int, int, bool, bool]] = []
        for character, seed, ascension, run_id, group_slot, policy_seed, record_steps, audit in starts:
            if "\0" in character or "\0" in seed or not 0 <= ascension <= 255:
                raise EngineError("Invalid native start parameters")
            items.append((
                normalize_character_name(character),
                seed,
                ascension,
                run_id,
                group_slot,
                policy_seed,
                record_steps,
                audit,
            ))
        self._remaining = len(starts)
        self._closed = False
        try:
            self._raw = self._ext.PyRollout.new_batched(
                vocabulary._raw,
                items,
                self.workers,
                self.capacity,
                self.budget,
                timeout_ms,
                max_steps,
                retries,
                privileged,
                scene_depth,
            )
        except RuntimeError as exc:
            raise EngineError(str(exc)) from exc
        return self

    def take_batch(
        self, max_width: int, min_batch: int, work_limit: int, wait_ms: int,
    ) -> tuple[Any | None, list[Any], bool]:
        if max_width <= 0 or min_batch <= 0 or work_limit <= 0 or wait_ms < 0:
            raise ValueError("Invalid batch request")
        max_width = min(max_width, self.capacity)
        min_batch = min(min_batch, max_width)
        with self._lifetime:
            if self._closed:
                raise EngineError("Native rollout closed")
            self._active += 1
        try:
            with self._take_lock:
                try:
                    batch, ended, done = self._raw.take_batch(max_width, min_batch, work_limit, wait_ms)
                except RuntimeError as exc:
                    raise EngineError(str(exc)) from exc
            if ended:
                with self._lifetime:
                    self._remaining -= len(ended)
            return batch, ended, bool(done)
        finally:
            with self._lifetime:
                self._active -= 1
                if self._closed and not self._active:
                    self._lifetime.notify_all()

    def submit_batch(
        self,
        slots: Sequence[int],
        ordinals: Sequence[int],
        logps: Sequence[float],
        errors: Sequence[str | None] | None = None,
    ) -> None:
        err_list: list[str | None] = (
            [None] * len(slots)
            if errors is None
            else [(e.replace("\0", "?") if e is not None else None) for e in errors]
        )
        with self._lifetime:
            if self._closed:
                raise EngineError("Native rollout closed")
            self._active += 1
        try:
            try:
                self._raw.submit_batch(
                    [int(s) for s in slots],
                    [int(o) for o in ordinals],
                    [float(lp) for lp in logps],
                    err_list,
                )
            except RuntimeError as exc:
                raise EngineError(str(exc)) from exc
        finally:
            with self._lifetime:
                self._active -= 1
                if self._closed and not self._active:
                    self._lifetime.notify_all()

    def stop(self) -> None:
        with self._lifetime:
            if not self._closed:
                self._raw.stop()

    @property
    def done(self) -> bool:
        with self._lifetime:
            return self._remaining == 0

    def take(self, width: int, wait_ms: float = 0.0, *, wait_for_first: bool = False) -> list[Root]:
        if width <= 0 or wait_ms < 0:
            raise ValueError("Invalid batch request")
        width = min(width, self.capacity)
        with self._lifetime:
            if self._closed:
                raise EngineError("Native rollout closed")
            self._active += 1
        try:
            with self._take_lock:
                try:
                    raw_items = self._raw.take(width, int(wait_ms * 1000), wait_for_first)
                except RuntimeError as exc:
                    raise EngineError(str(exc)) from exc
                roots = [Root(self, item) for item in raw_items]
            finished = sum(1 for r in roots if r.failure or r.view.outcome)
            if finished:
                with self._lifetime:
                    self._remaining -= finished
            return roots
        finally:
            with self._lifetime:
                self._active -= 1
                if self._closed and not self._active:
                    self._lifetime.notify_all()

    def submit(
        self, roots: Sequence[Root], samples: Sequence[tuple[int, float] | str],
    ) -> None:
        payload: list[tuple[int, Any, int, float, str | None]] = []
        for root, sample in zip(roots, samples, strict=True):
            if root._run is not self:
                raise EngineError("Foreign rollout root")
            raw_frame = root._frame._raw if root._frame is not None else None
            if isinstance(sample, str):
                payload.append((root.slot, raw_frame, 0, 0.0, (sample or "policy_failure").replace("\0", "?")))
                continue
            route, logp = sample
            if type(route) is not int or not 0 <= route < 1 << 63 or isinstance(logp, bool):
                raise EngineError("Invalid native action")
            payload.append((root.slot, raw_frame, route, float(logp), None))
        with self._lifetime:
            if self._closed:
                raise EngineError("Native rollout closed")
            self._active += 1
        try:
            try:
                self._raw.submit(payload)
            except RuntimeError as exc:
                raise EngineError(str(exc)) from exc
        finally:
            with self._lifetime:
                self._active -= 1
                if self._closed and not self._active:
                    self._lifetime.notify_all()

    def stats(self) -> dict[str, int]:
        boundaries, forced, steps, submissions, peak_jobs, live_frame_bytes, peak_frame_bytes = self._raw.stats()
        return {
            "workers": self.workers,
            "capacity": self.capacity,
            "frame_budget_bytes": self.budget,
            "jobs": boundaries,
            "boundaries": boundaries,
            "forced": forced,
            "steps": steps,
            "submissions": submissions,
            "peak_jobs": peak_jobs,
            "live_frame_bytes": live_frame_bytes,
            "peak_frame_bytes": peak_frame_bytes,
        }

    def set_active_workers(self, limit: int) -> None:
        if not self._closed:
            self._raw.set_active_workers(max(1, int(limit)))

    def close(self) -> None:
        with self._lifetime:
            if self._closed:
                return
            self._closed = True
            self._raw.stop()
            self._lifetime.notify_all()
            self._lifetime.wait_for(lambda: not self._active)
            self._raw.close()
