"""Joint scene model for complete game actions and evidenced differences."""

import math
from collections import Counter, OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import Enum
from threading import RLock
from time import perf_counter
from weakref import ReferenceType, ref

import mlx.core as mx
from mlx import nn

from autospire.actions import ActionRoot, ActionSpace, ActionToken, CompleteAction
from autospire.config import ModelConfig
from autospire.mlx_model.embedding import (
    EntityTokenEncoder,
    PreparedEntityBatch,
    PreparedEntityGroupPlan,
)
from autospire.mlx_model.geometry import (
    SceneBatchPlan,
    ScenePackLimits,
    plan_scene_packs,
    scene_geometry,
)
from autospire.mlx_model.history import HistoryTransformer
from autospire.mlx_model.inputs import (
    EntityTokenPreparation,
    EntityVocabulary,
    ModelActionToken,
    ModelInputError,
    ModelToken,
    PreparedEntityTokens,
    PreparedTokenSource,
    SceneRecords,
    action_attention_relations,
    action_feature,
    prepared_token_segments,
    split_prepared_tokens,
)
from autospire.mlx_model.layers import policy_linear
from autospire.mlx_model.scene import (
    ActionDecoderTransformer,
    SceneExecution,
    SceneForwardInput,
    SceneTransformer,
)
from autospire.mlx_model.transitions import PolicyTrainingStep as TrainingStep

_ACTION_SLOTS = 3
_UINT64_MASK = (1 << 64) - 1


class _HistoryPreparation(Enum):
    MISSING = 0


class PolicyRandom:
    def __init__(self, seed: int) -> None:
        self._state = seed

    def draw(self) -> float:
        self._state = (self._state + 0x9E3779B97F4A7C15) & _UINT64_MASK
        value = self._state
        value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & _UINT64_MASK
        value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & _UINT64_MASK
        return ((value ^ (value >> 31)) >> 11) / (1 << 53)


@dataclass(frozen=True, slots=True)
class _Root:
    source: ActionRoot
    prefix: tuple[ActionToken, ...]
    action: CompleteAction | None


def _expand_root(space: ActionSpace, root: ActionRoot, prefix: tuple[ActionToken, ...]) -> list[_Root]:
    result = space.inspect(prefix, root)
    if result.kind == "complete":
        if len(prefix) == len(root.prefix) + 2 and prefix[-1].kind == "list_end":
            prefix = prefix[:-1]
        return [_Root(root, prefix, result.action)]
    if result.kind == "branch":
        return [leaf for token in result.tokens for leaf in _expand_root(space, root, (*prefix, token))]
    raise ValueError("Bounded selection has an invalid legal prefix")


def model_roots(space: ActionSpace) -> tuple[_Root, ...]:
    roots: list[_Root] = []
    expanded = False
    for root in space.roots:
        maximum = space.maximum_selection_count(root) if root.action is None else None
        if maximum is not None and maximum <= 1:
            expanded = True
            roots.extend(_expand_root(space, root, root.prefix))
        else:
            roots.append(_Root(root, root.prefix, root.action))
    if expanded:
        actions = [root.action for root in roots if root.action is not None]
        if len(actions) != len(set(actions)):
            raise ValueError("Duplicate model action root")
    return tuple(roots)


@dataclass(frozen=True, slots=True)
class PreparedAction[SceneInput]:
    scene: SceneRecords
    space: ActionSpace
    scene_tokens: SceneInput
    roots: tuple[_Root, ...]
    root_tokens: PreparedEntityTokens
    scene_positions: tuple[int | None, ...]
    slots: tuple[int, ...]

    def with_scene_tokens[Replacement](self, tokens: Replacement) -> PreparedAction[Replacement]:
        return PreparedAction(self.scene, self.space, tokens, self.roots, self.root_tokens, self.scene_positions, self.slots)


@dataclass(frozen=True, slots=True)
class PreparedSuffix:
    columns: PreparedEntityTokens
    scene_positions: tuple[int, ...]
    prefix_length: int
    chosen: int = -1


@dataclass(frozen=True, slots=True)
class PreparedActionRoute:
    root_index: int
    suffixes: tuple[PreparedSuffix, ...]


@dataclass(frozen=True, slots=True)
class PreparedDifference:
    action: PreparedEntityTokens
    targets: PreparedEntityTokens
    locations: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class RootWork:
    roots: tuple[_Root, ...]
    scene_positions: tuple[int | None, ...]
    slots: tuple[int, ...]
    field_rows: int


@dataclass(frozen=True, slots=True)
class SuffixWork:
    prefix: tuple[ActionToken, ...]
    options: tuple[ActionToken, ...]
    chosen: int
    field_rows: int


@dataclass(frozen=True, slots=True)
class RouteWork:
    root_index: int
    suffixes: tuple[SuffixWork, ...]


@dataclass(frozen=True, slots=True)
class DifferenceWork:
    locations: tuple[int, ...]
    action_count: int
    action_rows: int
    target_rows: int


@dataclass(frozen=True, slots=True)
class StepWorkCounts:
    vocabulary_id: str
    history_rows: int
    scene_count: int
    scene_rows: int
    scene_ready: bool
    roots: RootWork | None
    route: RouteWork | None
    difference: DifferenceWork | None


@dataclass(frozen=True, slots=True)
class _WorkReference:
    source: ReferenceType[TrainingStep]
    work: StepWorkCounts


@dataclass(frozen=True, slots=True)
class PreparedTrainingStep:
    source: TrainingStep
    scene: PreparedEntityTokens
    action: PreparedAction[PreparedEntityTokens] | None
    route: PreparedActionRoute | None
    difference: PreparedDifference | None


@dataclass(frozen=True, slots=True)
class _ActionColumns:
    source: ReferenceType[SceneRecords]
    space: ReferenceType[ActionSpace]
    roots: tuple[_Root, ...]
    root_tokens: PreparedEntityTokens
    scene_positions: tuple[int | None, ...]
    slots: tuple[int, ...]

    @classmethod
    def from_action[SceneInput](cls, action: PreparedAction[SceneInput]) -> _ActionColumns:
        return cls(ref(action.scene), ref(action.space), action.roots, action.root_tokens,
                   action.scene_positions, action.slots)

    def bind[SceneInput](self, scene: SceneRecords, space: ActionSpace, tokens: SceneInput) -> PreparedAction[SceneInput]:
        return PreparedAction(scene, space, tokens, self.roots, self.root_tokens, self.scene_positions, self.slots)


@dataclass(frozen=True, slots=True)
class _StepColumns:
    source: ReferenceType[TrainingStep]
    scene: PreparedEntityTokens | None
    action: _ActionColumns | None
    route: PreparedActionRoute | None
    difference: PreparedDifference | None

    @property
    def estimated_bytes(self) -> int:
        columns = [self.scene] if self.scene is not None else []
        if self.action is not None:
            columns.append(self.action.root_tokens)
        if self.difference is not None:
            columns.extend((self.difference.action, self.difference.targets))
        if self.route is not None:
            columns.extend(suffix.columns for suffix in self.route.suffixes)
        return 512 + sum(column.estimated_packed_bytes for column in columns)


@dataclass(frozen=True, slots=True)
class TrainingBatchPlan:
    requests: tuple[tuple[Sequence[TrainingStep], tuple[int, ...], tuple[bool, ...], bool], ...]
    rows: tuple[tuple[PreparedTrainingStep, bool, bool], ...]
    entities: PreparedEntityGroupPlan | None
    suffixes: tuple[PreparedEntityBatch, ...]
    history: PreparedEntityGroupPlan | None
    geometry: SceneBatchPlan


@dataclass(frozen=True, slots=True)
class TrainingNumericInputs:
    features: tuple[mx.array, ...]
    suffixes: tuple[mx.array, ...]
    views: tuple[SceneForwardInput, ...]


@dataclass(frozen=True, slots=True)
class _HistoryColumns:
    source: Sequence[ModelToken]
    columns: PreparedEntityTokens


@dataclass(frozen=True, slots=True)
class _SceneColumns:
    source: ReferenceType[SceneRecords]
    columns: PreparedEntityTokens


@dataclass(frozen=True, slots=True)
class _EntityColumns:
    columns: PreparedEntityTokens


@dataclass(frozen=True, slots=True)
class _SuffixColumns:
    source: ReferenceType[SceneRecords]
    suffix: PreparedSuffix


class HostPreparer:
    """Bounded, nonblocking cache for reconstructible, weight-free columns."""

    def __init__(self, vocabulary: EntityVocabulary) -> None:
        self.encoder = EntityTokenPreparation(vocabulary)
        self._training_lock = RLock()
        self.reset_training_cache(0)

    def reset_training_cache(self, capacity: int) -> None:
        self._training_capacity = capacity
        self._training_bytes = 0
        self._training_peak = 0
        self._work: dict[int, _WorkReference] = {}
        self._training_columns: OrderedDict[tuple[object, ...], tuple[object, int]] = OrderedDict()
        self.preparation_counts: Counter[str] = Counter()

    def _get(self, key: tuple[object, ...]) -> object | None:
        with self._training_lock:
            if (entry := self._training_columns.get(key)) is not None:
                self._training_columns.move_to_end(key)
                self.preparation_counts[f"{key[0]}_hits"] += 1
                return entry[0]
        return None

    def _put(self, key: tuple[object, ...], value: object, size: int) -> bool:
        with self._training_lock:
            if not 0 < size <= self._training_capacity:
                self.preparation_counts["uncached_results"] += 1
                return False
            if (previous := self._training_columns.pop(key, None)) is not None:
                self._training_bytes -= previous[1]
            while self._training_bytes + size > self._training_capacity:
                _, (_, displaced_size) = self._training_columns.popitem(last=False)
                self._training_bytes -= displaced_size
                self.preparation_counts["cache_evictions"] += 1
            self._training_columns[key] = (value, size)
            self._training_bytes += size
            self._training_peak = max(self._training_peak, self._training_bytes)
            return True

    def count(self, name: str, amount: int = 1) -> None:
        with self._training_lock:
            self.preparation_counts[name] += amount

    def preparation_checkpoint(self) -> tuple[int, int, int, int]:
        with self._training_lock:
            counts = self.preparation_counts
            return counts["scene_builds"], counts["root_builds"], counts["target_scans"], counts["history_builds"]

    def record_loss_preparation(self, before: tuple[int, int, int, int]) -> None:
        with self._training_lock:
            for name, prior in zip(("scene_builds", "root_builds", "target_scans", "history_builds"), before, strict=True):
                self.preparation_counts[f"loss_{name}"] += self.preparation_counts[name] - prior

    def record_scene_plan(self, plan: SceneBatchPlan) -> None:
        with self._training_lock:
            self.preparation_counts["planned_scene_batches"] += 1
            self.preparation_counts["planned_physical_packs"] += len(plan.packs)
            for name, value in (("tokens", plan.work.tokens), ("pairs", plan.work.pairs),
                                ("segments", plan.work.segments), ("edges", plan.work.edges)):
                self.preparation_counts[f"planned_scene_{name}"] += value
            for pack in plan.packs:
                self.preparation_counts.update(f"physical_split_{reason}" for reason in pack.split_reasons)
                self.preparation_counts.update(f"physical_oversize_{reason}" for reason in pack.oversize_reasons)

    def metrics(self) -> dict[str, int]:
        with self._training_lock:
            return {**self.preparation_counts, "resident_bytes": self._training_bytes,
                    "peak_resident_bytes": self._training_peak, "capacity_bytes": self._training_capacity,
                    "resident_entries": len(self._training_columns), "work_entries": len(self._work)}

    def _forget_work(self, identifier: int, source: ReferenceType[TrainingStep]) -> None:
        with self._training_lock:
            existing = self._work.get(identifier)
            if existing is not None and existing.source is source:
                del self._work[identifier]

    def _peek_work(self, step: TrainingStep) -> StepWorkCounts | None:
        with self._training_lock:
            entry = self._work.get(id(step))
            if entry is not None and entry.source() is step and entry.work.vocabulary_id == self.encoder.vocabulary_id:
                return entry.work
        return None

    def work(self, step: TrainingStep, *, include_policy: bool, include_difference: bool) -> StepWorkCounts:
        result = self._peek_work(step)
        if (result is None or (include_policy and step.space.has_choice and result.roots is None)
                or (include_difference and step.targets and result.difference is None)):
            raise ValueError("Prepare training work metadata before device budget planning")
        return result

    def prepare_work(
        self, step: TrainingStep, *, include_policy: bool = True, include_difference: bool = True,
    ) -> StepWorkCounts:
        include_policy = include_policy and step.space.has_choice
        include_difference = include_difference and bool(step.targets)
        prior = self._peek_work(step)
        if (prior is not None and (not include_policy or prior.roots is not None)
                and (not include_difference or prior.difference is not None)):
            self.count("work_hits")
            return prior
        self.count("work_builds")
        history = self._get(("history", id(step.history_tokens))) if prior is None else None
        history_rows = prior.history_rows if prior is not None else (
            history.columns.record_count if isinstance(history, _HistoryColumns) and history.source is step.history_tokens
            else self.encoder.count_rows(step.history_tokens)
        )
        scene_ready = (prior.scene_ready if prior is not None else False) or include_policy or include_difference
        scene_rows = prior.scene_rows if prior is not None else 0
        if scene_ready and (prior is None or not prior.scene_ready):
            scene = self._get(("scene", id(step.scene)))
            if isinstance(scene, _SceneColumns) and scene.source() is step.scene:
                scene_rows = scene.columns.record_count
            elif (sources := self.scene_column_sources(step.scene)) is not None:
                scene_rows = sum(source.record_count for source in sources.values())
                uncovered = [step.scene.feature(entity) for position, entity in enumerate(step.scene.entities)
                             if position not in sources]
                if uncovered:
                    scene_rows += self.encoder.count_rows(uncovered)
            else:
                scene_rows = self.encoder.count_rows(step.scene.tokens)
        roots = prior.roots if prior is not None else None
        route = prior.route if prior is not None else None
        if include_policy and roots is None:
            action = self._get(("action", id(step.scene), id(step.space)))
            if isinstance(action, _ActionColumns) and action.source() is step.scene and action.space() is step.space:
                roots = RootWork(action.roots, action.scene_positions, action.slots, action.root_tokens.record_count)
            else:
                model = model_roots(step.space)
                features: list[ModelActionToken] = []
                slots: list[int] = []
                for root in model:
                    length = len(root.prefix)
                    if not 1 <= length <= _ACTION_SLOTS:
                        raise ValueError("Policy root exceeds its fixed readout slots")
                    start = len(features) + 1
                    slots.extend(range(start, start + length))
                    slots.extend([0] * (_ACTION_SLOTS - length))
                    features.extend(action_feature(token, step.scene) for token in root.prefix)
                roots = RootWork(model, tuple(feature.scene_position for feature in features), tuple(slots),
                                 self.encoder.count_rows([feature.token for feature in features]))
            route = self._route_work(step, roots.roots)
        difference = prior.difference if prior is not None else None
        if include_difference and difference is None:
            positions: list[int] = []
            for address in step.targets:
                position = step.scene.position(address)
                if position is None:
                    raise ValueError("Difference supervision refers to an entity outside the before scene")
                positions.append(position)
            positions.sort()
            actions = tuple(feature.token for feature in step.action_tokens)
            difference = DifferenceWork(tuple(positions), len(actions), self.encoder.count_rows(actions),
                                        self.encoder.count_rows(step.targets.values()))
        result = StepWorkCounts(self.encoder.vocabulary_id, history_rows, len(step.scene.entities), scene_rows,
                                scene_ready, roots, route, difference)
        identifier = id(step)
        with self._training_lock:
            current = self._work.get(identifier)
            if current is not None and current.source() is step and current.work.vocabulary_id == result.vocabulary_id:
                old = current.work
                result = replace(result, roots=result.roots if result.roots is not None else old.roots,
                                 route=result.route if result.route is not None else old.route,
                                 difference=result.difference if result.difference is not None else old.difference,
                                 scene_rows=result.scene_rows if result.scene_ready else old.scene_rows,
                                 scene_ready=result.scene_ready or old.scene_ready)
                source = current.source
            else:
                source = ref(step, lambda source: self._forget_work(identifier, source))
            self._work[identifier] = _WorkReference(source, result)
        return result

    def _route_work(self, step: TrainingStep, roots: tuple[_Root, ...]) -> RouteWork:
        for index, root in enumerate(roots):
            if root.action == step.action:
                return RouteWork(index, ())
        binding = step.space.root_and_tokens_for(step.action)
        if binding is not None:
            source, tokens = binding
            for index, root in enumerate(roots):
                if root.action is not None or root.source != source:
                    continue
                prefix = root.prefix
                suffixes: list[SuffixWork] = []
                for token in tokens[len(prefix):]:
                    options = step.space.inspect(prefix, source).tokens
                    if len(options) > 1:
                        chosen = options.index(token)
                        cached = self._get(("suffix", id(step.scene), prefix, options))
                        rows = (cached.suffix.columns.record_count
                                if isinstance(cached, _SuffixColumns) and cached.source() is step.scene
                                else self.encoder.count_rows([action_feature(part, step.scene).token
                                                              for part in (*prefix, *options)]))
                        suffixes.append(SuffixWork(prefix, options, chosen, rows))
                    prefix = (*prefix, token)
                return RouteWork(index, tuple(suffixes))
        raise ValueError("Recorded action has no legal completion")

    def history(self, tokens: Sequence[ModelToken]) -> PreparedEntityTokens:
        cached = self._get(("history", id(tokens)))
        if isinstance(cached, _HistoryColumns) and cached.source is tokens:
            return cached.columns
        self.count("history_builds")
        columns = self.encoder.prepare(tokens)
        self.remember_history(tokens, columns)
        return columns

    def remember_history(self, tokens: Sequence[ModelToken], columns: PreparedEntityTokens) -> bool:
        if columns.vocabulary_id != self.encoder.vocabulary_id:
            raise ValueError("Prepared history uses a different vocabulary")
        return self._put(("history", id(tokens)), _HistoryColumns(tokens, columns), columns.estimated_packed_bytes)

    def can_remember_history(self, columns: PreparedEntityTokens) -> bool:
        return 0 < columns.estimated_packed_bytes <= self._training_capacity

    def scene_column_sources(self, scene: SceneRecords) -> Mapping[int, PreparedTokenSource] | None:
        prepared = scene.prepared_columns
        if prepared is None:
            return None
        if prepared.vocabulary_id != self.encoder.vocabulary_id:
            raise ModelInputError("Prepared scene columns use a different vocabulary")
        return prepared.by_position

    def scene(self, scene: SceneRecords) -> PreparedEntityTokens:
        cached = self._get(("scene", id(scene)))
        if isinstance(cached, _SceneColumns) and cached.source() is scene:
            return cached.columns
        if (sources := self.scene_column_sources(scene)) is not None:
            fallback = [(position, scene.feature(entity)) for position, entity in enumerate(scene.entities)
                        if position not in sources]
            keys = {position: token.content_key() for position, token in fallback} if self.cache_enabled else None
            segments = self.prepare_scene_source_segments(sources, fallback, keys=keys, context="deferred_scene")
            combined = self.encoder._combine(segments)
            if combined is None:
                raise ModelInputError("A scene must contain its public scene record")
            columns = combined.tokens
            if len(segments) > 1:
                self.count("deferred_scene_bytes_combined", columns.estimated_packed_bytes)
                if self.cache_enabled:
                    self._put(("scene", id(scene)), _SceneColumns(ref(scene), columns), columns.estimated_packed_bytes)
            return columns
        self.count("scene_builds")
        tokens = scene.tokens
        if self.cache_enabled:
            return self.scene_from_tokens(scene, tokens, tuple(token.content_key() for token in tokens))
        return self.encoder.prepare(tokens)

    def entity_columns(self, key: bytes) -> PreparedEntityTokens | None:
        cached = self._get(("entity", key))
        return cached.columns if isinstance(cached, _EntityColumns) else None

    @property
    def entity_column_capacity_bytes(self) -> int:
        return self._training_capacity

    def can_remember_entity_columns(self, key: bytes, packed_size: int) -> bool:
        return 0 < packed_size + len(key) + 128 <= self._training_capacity

    def remember_entity_columns(self, key: bytes, columns: PreparedEntityTokens) -> bool:
        if columns.vocabulary_id != self.encoder.vocabulary_id or columns.count != 1:
            raise ValueError("Entity columns must contain one token in the current vocabulary")
        return self._put(("entity", key), _EntityColumns(columns), columns.estimated_packed_bytes + len(key) + 128)

    def prepare_scene_source_segments(
        self, sources: Mapping[int, PreparedTokenSource], fallback: Sequence[tuple[int, ModelToken]],
        *, keys: Mapping[int, bytes] | None, context: str,
    ) -> list[PreparedEntityTokens]:
        """Resolve entity rows in scene order, filling gaps with Python columns."""
        resolved = dict(sources)
        fresh: list[tuple[int, ModelToken]] = []
        for position, token in fallback:
            cached = self.entity_columns(keys[position]) if keys is not None else None
            if cached is None:
                fresh.append((position, token))
            else:
                resolved[position] = PreparedTokenSource(cached, 0)
        self.count(f"{context}_tokens_native", len(sources))
        self.count(f"{context}_tokens_prepared", len(fresh))
        if keys is not None:
            self.count(f"{context}_tokens_reused", len(fallback) - len(fresh))
        if fresh:
            packed = self.encoder.prepare([token for _, token in fresh])
            resolved.update((position, PreparedTokenSource(packed, index))
                            for index, (position, _) in enumerate(fresh))
            if keys is not None:
                remaining = self.entity_column_capacity_bytes
                admitted_keys: set[bytes] = set()

                def include(index: int, size: int) -> bool:
                    nonlocal remaining
                    key = keys[fresh[index][0]]
                    retained_size = size + len(key) + 128
                    if key in admitted_keys or retained_size > remaining:
                        return False
                    remaining -= retained_size
                    admitted_keys.add(key)
                    return True

                fragments = ((0, packed),) if packed.count == 1 else split_prepared_tokens(packed, include=include)
                admitted = copied = copy_bytes = 0
                for index, columns in fragments:
                    admitted += self.remember_entity_columns(keys[fresh[index][0]], columns)
                    if packed.count != 1:
                        copied += 1
                        copy_bytes += columns.estimated_packed_bytes
                self.count(f"{context}_tokens_cached", admitted)
                self.count(f"{context}_tokens_copied", copied)
                self.count(f"{context}_bytes_copied", copy_bytes)

        return prepared_token_segments([resolved[position] for position in range(len(resolved))])

    def scene_from_tokens(
        self, scene: SceneRecords, tokens: Sequence[ModelToken], keys: Sequence[bytes],
    ) -> PreparedEntityTokens:
        cached = self._get(("scene", id(scene)))
        if isinstance(cached, _SceneColumns) and cached.source() is scene:
            return cached.columns
        entries: dict[bytes, PreparedEntityTokens] = {}
        missing: dict[bytes, ModelToken] = {}
        for key, token in zip(keys, tokens, strict=True):
            if key in entries or key in missing:
                continue
            columns = self.entity_columns(key)
            if columns is None:
                missing[key] = token
            else:
                entries[key] = columns
        if not entries:
            self.count("deferred_scene_tokens_prepared", len(tokens))
            columns = self.encoder.prepare(tokens)
            self._put(("scene", id(scene)), _SceneColumns(ref(scene), columns), columns.estimated_packed_bytes)
            return columns
        if missing:
            self.count("deferred_scene_tokens_prepared", len(missing))
            packed = self.encoder.prepare(tuple(missing.values()))
            for key, (_, columns) in zip(missing, split_prepared_tokens(packed), strict=True):
                entries[key] = columns
                self.remember_entity_columns(key, columns)
        self.count("deferred_scene_tokens_reused", len(tokens) - len(missing))
        combined = self.encoder._combine([entries[key] for key in keys])
        if combined is None:
            raise ValueError("A scene must contain its public scene record")
        columns = combined.tokens
        self._put(("scene", id(scene)), _SceneColumns(ref(scene), columns), columns.estimated_packed_bytes)
        return columns

    @property
    def cache_enabled(self) -> bool:
        return self._training_capacity > 0

    def remember_roots[SceneInput](self, prepared: PreparedAction[SceneInput]) -> None:
        self._put(("action", id(prepared.scene), id(prepared.space)), _ActionColumns.from_action(prepared),
                  256 + prepared.root_tokens.estimated_packed_bytes + 8 * len(prepared.slots))

    def remember_decision(self, prepared: PreparedAction[PreparedEntityTokens]) -> None:
        """Take ownership of online columns and roots without another projection."""
        if prepared.scene.prepared_columns is None:
            self._put(("scene", id(prepared.scene)), _SceneColumns(ref(prepared.scene), prepared.scene_tokens),
                      prepared.scene_tokens.estimated_packed_bytes)
        self.remember_roots(prepared)
        self.count("online_decisions_transferred")

    def action(self, scene: SceneRecords, space: ActionSpace) -> PreparedAction[PreparedEntityTokens]:
        return self.action_with_scene(scene, space, self.scene(scene))

    def action_with_scene[SceneInput](
        self, scene: SceneRecords, space: ActionSpace, scene_tokens: SceneInput, *, work: RootWork | None = None,
    ) -> PreparedAction[SceneInput]:
        key = ("action", id(scene), id(space))
        cached = self._get(key)
        if isinstance(cached, _ActionColumns) and cached.source() is scene and cached.space() is space:
            return cached.bind(scene, space, scene_tokens)
        self.count("root_builds")
        roots = model_roots(space) if work is None else work.roots
        features: list[ModelActionToken] = []
        slots: list[int] = []
        for root in roots:
            length = len(root.prefix)
            if not 1 <= length <= _ACTION_SLOTS:
                raise ValueError("Policy root exceeds its fixed readout slots")
            start = len(features) + 1
            slots.extend(range(start, start + length))
            slots.extend([0] * (_ACTION_SLOTS - length))
            features.extend(action_feature(token, scene) for token in root.prefix)
        prepared = PreparedAction(
            scene, space, scene_tokens, roots, self.encoder.prepare([feature.token for feature in features]),
            tuple(feature.scene_position for feature in features), tuple(slots),
        )
        self.remember_roots(prepared)
        return prepared

    def suffix(self, scene: SceneRecords, prefix: Sequence[ActionToken], options: Sequence[ActionToken]) -> PreparedSuffix:
        key = ("suffix", id(scene), tuple(prefix), tuple(options))
        cached = self._get(key)
        if isinstance(cached, _SuffixColumns) and cached.source() is scene:
            return cached.suffix
        self.count("suffix_builds")
        features = [action_feature(token, scene) for token in (*prefix, *options)]
        suffix = PreparedSuffix(
            self.encoder.prepare([feature.token for feature in features]),
            tuple(len(scene.entities) if feature.scene_position is None else feature.scene_position for feature in features),
            len(prefix),
        )
        self._put(key, _SuffixColumns(ref(scene), suffix), 128 + suffix.columns.estimated_packed_bytes + 8 * len(features))
        return suffix

    def step(
        self, step: TrainingStep, *, context: str = "consumer", include_policy: bool = True,
        include_difference: bool = True,
    ) -> PreparedTrainingStep:
        include_policy = include_policy and step.space.has_choice
        include_difference = include_difference and bool(step.targets)
        key = ("step", id(step), include_policy, include_difference)
        self.count(f"{context}_step_lookups")
        cached = self._get(key)
        if not isinstance(cached, _StepColumns) or cached.source() is not step:
            if not include_policy or not include_difference:
                cached = self._get(("step", id(step), bool(step.space.has_choice), bool(step.targets)))
        if isinstance(cached, _StepColumns) and cached.source() is step:
            self.count(f"{context}_step_hits")
            scene = cached.scene if cached.scene is not None else self.scene(step.scene)
            action = cached.action.bind(step.scene, step.space, scene) if include_policy and cached.action is not None else None
            return PreparedTrainingStep(step, scene, action, cached.route if include_policy else None,
                                        cached.difference if include_difference else None)
        self.count(f"{context}_step_builds")
        self.count("step_builds")
        work = self.prepare_work(step, include_policy=include_policy, include_difference=include_difference)
        scene = self.scene(step.scene)
        action = self.action_with_scene(step.scene, step.space, scene, work=work.roots) if include_policy else None
        difference = None
        if include_difference:
            assert work.difference is not None
            actions = tuple(feature.token for feature in step.action_tokens)
            targets = tuple(step.targets[step.scene.entities[position].address] for position in work.difference.locations)
            difference = PreparedDifference(self.encoder.prepare(actions), self.encoder.prepare(targets),
                                            work.difference.locations)
        route = None
        if action is not None:
            assert work.route is not None
            route = PreparedActionRoute(work.route.root_index, tuple(
                replace(self.suffix(step.scene, suffix.prefix, suffix.options), chosen=suffix.chosen)
                for suffix in work.route.suffixes
            ))
        prepared = PreparedTrainingStep(step, scene, action, route, difference)
        # A short native view can reference a larger asset and stays with the scene.
        cached = _StepColumns(ref(step), scene if step.scene.prepared_columns is None else None,
                              _ActionColumns.from_action(action) if action is not None else None, route, difference)
        self._put(key, cached, cached.estimated_bytes)
        return prepared



@dataclass(frozen=True, slots=True)
class Decision:
    scene: SceneRecords
    space: ActionSpace
    vectors: mx.array
    roots: tuple[_Root, ...]
    root_logp: mx.array


@dataclass(frozen=True, slots=True)
class SampledAction:
    action: CompleteAction
    log_probability: float


def _choose(logp: Sequence[float], draw: Callable[[], float]) -> int:
    if not logp or not all(math.isfinite(value) for value in logp):
        raise ValueError("Legal action probabilities must be finite")
    if len(logp) == 1:
        return 0
    point = draw()
    total = 0.0
    for index, value in enumerate(logp):
        total += math.exp(value)
        if point < total:
            return index
    return len(logp) - 1


def _sampling_values(
    rows: Sequence[mx.array], stage: str, started: float, timings: Counter[str] | None,
) -> list[float]:
    scores = mx.concatenate(rows)
    if timings is None:
        return scores.tolist()
    constructed = perf_counter()
    mx.eval(scores)
    evaluated = perf_counter()
    values = scores.tolist()
    timings[f"{stage}_construct_ms"] += 1000 * (constructed - started)
    timings[f"{stage}_eval_ms"] += 1000 * (evaluated - constructed)
    timings[f"{stage}_readback_ms"] += 1000 * (perf_counter() - evaluated)
    return values


class ScenePolicy(nn.Module):
    def __init__(self, vocabulary: EntityVocabulary, configuration: ModelConfig) -> None:
        super().__init__()
        self.configuration = configuration
        self.vocabulary = vocabulary
        self.host = HostPreparer(vocabulary)
        width, heads = configuration.width, configuration.heads
        self.compute_dtype = mx.bfloat16 if configuration.precision == "bfloat16" else mx.float32
        self.encoder = EntityTokenEncoder(
            vocabulary, width, compute_dtype=self.compute_dtype, field_projection=configuration.field_projection,
        )
        self.history = HistoryTransformer(
            width=width, heads=heads, layers=configuration.history_layers,
            slots=configuration.history_slots, architecture=configuration.history_architecture,
        )
        self.backbone = SceneTransformer(
            width=width, heads=heads, layers=configuration.scene_layers, precision=configuration.precision,
        )
        self.scene_execution: SceneExecution = "eager"
        self.scene_pack_limits = ScenePackLimits()
        self.action_decoder = ActionDecoderTransformer(width=width, heads=heads, layers=configuration.decoder_layers)
        self.rootCandidate = nn.Linear(6 * width, width)
        self.rootEnergy = nn.Linear(width, 1)
        self.objectContext = nn.Linear(width, width, bias=False)
        self.suffixQuery = nn.Linear(width, width, bias=False)
        self.suffixCandidate = nn.Linear(width, width, bias=False)

    def history_vectors(
        self, settled: Sequence[Sequence[ModelToken]], *, strategy: str | None = None
    ) -> mx.array:
        if not settled:
            return mx.zeros((0, self.configuration.width), dtype=self.compute_dtype)
        tokens = [self.host.history(row) for row in settled]
        encoded = self.encoder.encode_prepared_batches(tokens)
        strategy = strategy or ("bucketed" if self.configuration.precision == "bfloat16" else "baseline")
        return self.history.encode_steps(encoded, strategy=strategy)

    def history_readout(self, settled: Sequence[Sequence[ModelToken]]) -> mx.array:
        return self.history.read(self.history_vectors(settled))

    def _root_decision[SceneInput](
        self, prepared: PreparedAction[SceneInput], scene_vectors: mx.array, query: mx.array, features: mx.array,
    ) -> Decision:
        width = self.configuration.width
        empty = mx.zeros((1, width), dtype=features.dtype)
        positions = mx.array([0 if pos is None else 1 + pos for pos in prepared.scene_positions], dtype=mx.int32)
        contextual = features + policy_linear(self.objectContext, mx.concatenate([empty, scene_vectors])[positions])
        candidates = mx.concatenate([empty, contextual])[mx.array(prepared.slots, dtype=mx.int32)]
        candidates = candidates.reshape((-1, _ACTION_SLOTS, width))
        joint = mx.concatenate([candidates, candidates * query], axis=-1).reshape((-1, 6 * width))
        hidden = nn.gelu(policy_linear(self.rootCandidate, joint)).astype(mx.float32)
        logits = self.rootEnergy(hidden).squeeze(-1)
        return Decision(prepared.scene, prepared.space, scene_vectors, prepared.roots, nn.log_softmax(logits))

    def decisions(
        self, prepared: Sequence[PreparedAction[PreparedEntityTokens]], history: Sequence[mx.array],
    ) -> list[Decision]:
        if not prepared or len(prepared) != len(history):
            raise ValueError("Expected aligned scene and history requests")
        count = len(prepared)
        encoded = self.encoder.encode_prepared_batches(
            [item.scene_tokens for item in prepared] + [item.root_tokens for item in prepared],
        )
        return self._score_decisions(prepared, history, encoded[:count], encoded[count:], debug_validation=True)

    def _score_decisions[SceneInput](
        self, prepared: Sequence[PreparedAction[SceneInput]], history: Sequence[mx.array],
        scenes: Sequence[mx.array], roots: Sequence[mx.array], *, debug_validation: bool = False,
    ) -> list[Decision]:
        views = [
            self.backbone.action_view(scene, readout)
            for item, scene, readout in zip(prepared, scenes, history, strict=True)
        ]
        geometry = plan_scene_packs([
            scene_geometry(view.history.shape[0], view.scene.shape[0], self.backbone.action_slot_count,
                           item.scene.attention_relations)
            for item, view in zip(prepared, views, strict=True)
        ], limits=self.scene_pack_limits)
        self.host.record_scene_plan(geometry)
        return [
            self._root_decision(item, vectors, queries, features)
            for item, (vectors, queries), features in zip(
                prepared, self.backbone.forward(views, plan=geometry, execution=self.scene_execution,
                                                validate_plan=debug_validation), roots, strict=True,
            )
        ]

    def _suffix_numeric(self, decision: Decision, suffix: PreparedSuffix, structural: mx.array) -> mx.array:
        width = self.configuration.width
        vectors = decision.vectors
        table = mx.concatenate([vectors, mx.zeros((1, width), dtype=vectors.dtype)])
        contextual = structural + policy_linear(self.objectContext, table[mx.array(suffix.scene_positions, dtype=mx.int32)])
        state = self.action_decoder(contextual[:suffix.prefix_length], vectors)[-1]
        query = policy_linear(self.suffixQuery, state).astype(mx.float32)
        candidates = policy_linear(self.suffixCandidate, contextual[suffix.prefix_length:]).astype(mx.float32)
        return nn.log_softmax((candidates * query).sum(-1) / math.sqrt(width))

    def _suffix(self, decision: Decision, prefix: Sequence[ActionToken], options: Sequence[ActionToken]) -> mx.array:
        suffix = self.host.suffix(decision.scene, prefix, options)
        return self._suffix_numeric(decision, suffix, self.encoder.encode_prepared(suffix.columns))

    def sample_batch(
        self, decisions: Sequence[Decision], seeds: Sequence[int], *,
        on_sample: Callable[[int, SampledAction], None] | None = None,
        timings: Counter[str] | None = None,
        started: float = 0.0,
    ) -> list[SampledAction]:
        if len(decisions) != len(seeds):
            raise ValueError("Expected aligned decisions and sampling seeds")
        if not decisions:
            return []
        offsets = [len(decision.roots) for decision in decisions]
        values = _sampling_values([decision.root_logp for decision in decisions], "root", started, timings)
        samples: dict[int, SampledAction] = {}

        def complete(index: int, action: CompleteAction, logp: float) -> None:
            sample = samples[index] = SampledAction(action, logp)
            if on_sample is not None:
                on_sample(index, sample)

        pending: list[tuple[int, _Root, list[ActionToken], float, PolicyRandom]] = []
        cursor = 0
        for index, (decision, seed, count) in enumerate(zip(decisions, seeds, offsets, strict=True)):
            random = PolicyRandom(seed)
            row = values[cursor:cursor + count]
            root_index = _choose(row, random.draw)
            root = decision.roots[root_index]
            if root.action is not None:
                complete(index, root.action, row[root_index])
            else:
                pending.append((index, root, list(root.prefix), row[root_index], random))
            cursor += count
        while pending:
            started = perf_counter()
            branches = []
            for index, root, prefix, logp, random in pending:
                space = decisions[index].space
                result = space.inspect(prefix, root.source)
                while result.kind == "branch" and len(result.tokens) == 1:
                    prefix.append(result.tokens[0])
                    result = space.inspect(prefix, root.source)
                if result.action is not None:
                    complete(index, result.action, logp)
                elif result.kind == "branch" and result.tokens:
                    branches.append((index, root, prefix, logp, random, result.tokens))
                else:
                    raise ValueError("Decoder reached an invalid legal prefix")
            pending.clear()
            if branches:
                scores = [self._suffix(decisions[index], prefix, options)
                          for index, _, prefix, _, _, options in branches]
                probabilities = _sampling_values(scores, "suffix", started, timings)
                cursor = 0
                for index, root, prefix, logp, random, options in branches:
                    row = probabilities[cursor:cursor + len(options)]
                    chosen = _choose(row, random.draw)
                    prefix.append(options[chosen])
                    pending.append((index, root, prefix, logp + row[chosen], random))
                    cursor += len(options)
        return [samples[index] for index in range(len(decisions))]

    def log_probability(self, action: CompleteAction, decision: Decision) -> mx.array:
        source = decision.space.root_for(action)
        for index, root in enumerate(decision.roots):
            if root.action == action:
                return decision.root_logp[index]
            if root.action is not None or root.source != source:
                continue
            tokens = decision.space.tokens_for(action)
            if tokens is None:
                break
            prefix = list(root.prefix)
            probability = decision.root_logp[index]
            for token in tokens[len(prefix):]:
                result = decision.space.inspect(prefix, root.source)
                if result.kind != "branch" or token not in result.tokens:
                    raise ValueError("Recorded action is outside its legal continuation")
                if len(result.tokens) > 1:
                    probability = probability + self._suffix(decision, prefix, result.tokens)[result.tokens.index(token)]
                prefix.append(token)
            if decision.space.inspect(prefix, root.source).action == action:
                return probability
            break
        raise ValueError("Recorded action has no legal completion")

    def training_losses(
        self, steps: Sequence[TrainingStep], *, positions: Sequence[int], include_policy: Sequence[bool],
        include_difference: bool, debug_validation: bool = True,
    ) -> tuple[list[mx.array | None], list[mx.array | None]]:
        return self.training_batch_losses(((steps, tuple(positions), tuple(include_policy), include_difference),),
                                          debug_validation=debug_validation)[0]

    def training_history_readouts(
        self, episodes: Sequence[tuple[Sequence[TrainingStep], int]],
        *, prepared: PreparedEntityGroupPlan | None | _HistoryPreparation = _HistoryPreparation.MISSING,
        debug_validation: bool = True,
    ) -> list[mx.array]:
        if isinstance(prepared, _HistoryPreparation):
            prepared = self._prepare_training_history(episodes)
        empty = self.history.empty_history(mx.float32)[None]
        if prepared is None:
            return [empty for _ in episodes]
        vectors = self._pool_training_history(prepared, debug_validation=debug_validation)
        active: list[mx.array] = []
        start = 0
        for _, position in episodes:
            if position:
                active.append(vectors[start:start + position])
            start += position
        packed = iter(self.history.read_packed(active))
        return [next(packed).astype(mx.float32) if position else empty for _, position in episodes]

    def _prepare_training_history(
        self, episodes: Sequence[tuple[Sequence[TrainingStep], int]],
    ) -> PreparedEntityGroupPlan | None:
        return self.encoder._prepare_combined_batches(
            [self.host.history(step.history_tokens) for steps, position in episodes for step in steps[:position]],
        )

    def _pool_training_history(self, prepared: PreparedEntityGroupPlan, *, debug_validation: bool = False) -> mx.array:
        strategy = "bucketed" if self.configuration.precision == "bfloat16" else "baseline"
        return self.history.encode_steps(self.encoder.encode_prepared_groups(prepared, validate_layout=debug_validation),
                                         strategy=strategy)

    def prepare_training_work(
        self, steps: Sequence[TrainingStep], *, include_policy: Sequence[bool], include_difference: Sequence[bool],
    ) -> tuple[StepWorkCounts, ...]:
        return tuple(self.host.prepare_work(step, include_policy=policy, include_difference=difference)
                     for step, policy, difference in zip(steps, include_policy, include_difference, strict=True))

    def training_device_work(
        self, steps: Sequence[TrainingStep], *, include_policy: Sequence[bool], include_difference: Sequence[bool],
    ) -> tuple[tuple[int, ...], tuple[tuple[int, int, int], ...]]:
        history: list[int] = []
        work: list[tuple[int, int, int]] = []
        config = self.configuration
        vector_bytes = config.width * (2 if config.precision == "bfloat16" else 4)
        for step, policy, difference in zip(steps, include_policy, include_difference, strict=True):
            packed = self.host.work(step, include_policy=policy, include_difference=difference)
            history.append(packed.history_rows)
            fields = packed.scene_rows
            lengths: list[int] = []
            base = packed.scene_count + config.history_slots
            if policy and packed.roots is not None:
                lengths.append(base + self.backbone.action_slot_count)
                fields += packed.roots.field_rows
                if packed.route is not None:
                    fields += sum(suffix.field_rows for suffix in packed.route.suffixes)
            if difference and packed.difference is not None:
                lengths.append(base + packed.difference.action_count)
                fields += packed.difference.action_rows + packed.difference.target_rows
            tokens = sum(lengths)
            pairs = sum(length * length for length in lengths)
            estimate = (fields + tokens * config.scene_layers) * vector_bytes * 16 + pairs * config.heads * 4
            work.append((tokens, pairs, estimate if lengths else 0))
        return tuple(history), tuple(work)

    def prepare_training_batch(
        self, requests: Sequence[tuple[Sequence[TrainingStep], tuple[int, ...], tuple[bool, ...], bool]],
        *, include_history: bool = True, debug_validation: bool = True,
    ) -> TrainingBatchPlan:
        if debug_validation and any(not positions or len(positions) != len(flags) for _, positions, flags, _ in requests):
            raise ValueError("Expected aligned training positions and policy flags")
        rows = tuple((self.host.step(steps[position], context="batch", include_policy=policy, include_difference=difference), policy, difference)
                     for steps, positions, flags, difference in requests
                     for position, policy in zip(positions, flags, strict=True))
        inputs: list[PreparedEntityTokens] = []
        suffixes: list[PreparedEntityTokens] = []
        geometries = []
        for prepared, policy, difference in rows:
            step = prepared.source
            inputs.append(prepared.scene)
            if policy and prepared.action is not None:
                inputs.append(prepared.action.root_tokens)
                geometries.append(scene_geometry(self.configuration.history_slots, prepared.scene.count,
                                                self.backbone.action_slot_count, step.scene.attention_relations))
                if prepared.route is not None:
                    suffixes.extend(suffix.columns for suffix in prepared.route.suffixes)
            if difference and prepared.difference is not None:
                inputs.extend((prepared.difference.action, prepared.difference.targets))
                geometries.append(scene_geometry(self.configuration.history_slots, prepared.scene.count,
                                                prepared.difference.action.count, step.scene.attention_relations,
                                                action_attention_relations(step.action_tokens)))
        history = self._prepare_training_history([(steps, max(positions)) for steps, positions, _, _ in requests]) if include_history else None
        self.host.count("batch_plans")
        geometry = plan_scene_packs(geometries, limits=self.scene_pack_limits,
                                    compact_relation_bias=self.backbone.compact_relation_bias)
        self.host.record_scene_plan(geometry)
        return TrainingBatchPlan(tuple(requests), rows, self.encoder._prepare_combined_batches(inputs),
                                 tuple(self.encoder._prepare_batch(suffix) for suffix in suffixes), history,
                                 geometry)

    def training_numeric_inputs(
        self, plan: TrainingBatchPlan, readout_rows: Sequence[mx.array] | None = None, *, debug_validation: bool = True,
    ) -> TrainingNumericInputs:
        if readout_rows is None:
            readouts = self.training_history_readouts(
                [(steps, max(positions)) for steps, positions, _, _ in plan.requests], prepared=plan.history,
                debug_validation=debug_validation,
            )
            readout_rows = [readout[position] for (_, positions, _, _), readout in zip(plan.requests, readouts, strict=True)
                            for position in positions]
        if debug_validation and len(plan.rows) != len(readout_rows):
            raise ValueError("Prepared training readouts must align with rows")
        features = self.encoder.encode_prepared_groups(plan.entities, validate_layout=debug_validation) if (
            plan.entities is not None
        ) else ()
        suffixes = tuple(self.encoder.encode_prepared(suffix, validate_layout=debug_validation) for suffix in plan.suffixes)
        columns = iter(features)
        views: list[SceneForwardInput] = []
        for (prepared, policy, difference), readout in zip(plan.rows, readout_rows, strict=True):
            scene = next(columns)
            if policy and prepared.action is not None:
                next(columns)
                views.append(self.backbone.action_view(scene, readout))
            if difference and prepared.difference is not None:
                action_vectors = next(columns)
                next(columns)
                views.append(SceneForwardInput(scene, readout, action_vectors))
        return TrainingNumericInputs(features, suffixes, tuple(views))

    def training_losses_from_numeric(
        self, plan: TrainingBatchPlan, features: Sequence[mx.array], suffix_features: Sequence[mx.array],
        outputs: Sequence[tuple[mx.array, mx.array]],
    ) -> list[tuple[list[mx.array | None], list[mx.array | None]]]:
        columns = iter(features)
        suffix_columns = iter(suffix_features)
        policy_values: list[mx.array | None] = []
        difference_values: list[mx.array | None] = []
        view_index = 0
        for prepared, policy, difference in plan.rows:
            next(columns)
            probability = loss = None
            if policy and prepared.action is not None:
                assert prepared.route is not None
                decision = self._root_decision(prepared.action, *outputs[view_index], next(columns))
                view_index += 1
                probability = decision.root_logp[prepared.route.root_index]
                for suffix in prepared.route.suffixes:
                    probability = probability + self._suffix_numeric(decision, suffix, next(suffix_columns))[suffix.chosen]
            if difference and prepared.difference is not None:
                next(columns)
                target = mx.stop_gradient(next(columns)).astype(mx.float32)
                vectors = outputs[view_index][0][mx.array(prepared.difference.locations, dtype=mx.int32)].astype(mx.float32)
                view_index += 1
                loss = ((vectors - target) ** 2).mean()
            policy_values.append(probability)
            difference_values.append(loss)
        policies, losses = iter(policy_values), iter(difference_values)
        return [([next(policies) for _ in positions], [next(losses) for _ in positions])
                for _, positions, _, _ in plan.requests]

    def training_batch_losses(
        self,
        requests: Sequence[tuple[Sequence[TrainingStep], tuple[int, ...], tuple[bool, ...], bool]],
        *, readout_rows: Sequence[mx.array] | None = None, plan: TrainingBatchPlan | None = None,
        debug_validation: bool = True,
    ) -> list[tuple[list[mx.array | None], list[mx.array | None]]]:
        # Direct callers may use the convenience boundary. GRPO always supplies
        # a plan constructed before value_and_grad, including when cache is 0.
        if plan is None:
            plan = self.prepare_training_batch(requests, include_history=readout_rows is None,
                                               debug_validation=debug_validation)
        inputs = self.training_numeric_inputs(plan, readout_rows, debug_validation=debug_validation)
        outputs = self.backbone.forward(inputs.views, plan=plan.geometry, execution=self.scene_execution,
                                        differentiate=True, validate_plan=debug_validation) if inputs.views else []
        return self.training_losses_from_numeric(plan, inputs.features, inputs.suffixes, outputs)
