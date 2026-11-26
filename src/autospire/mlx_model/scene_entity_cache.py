"""Bounded scene entity vectors for a single frozen policy session."""

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from itertools import accumulate, pairwise
from time import perf_counter_ns
from typing import cast

import mlx.core as mx

from autospire.actions import ActionSpace
from autospire.json_types import JSONObject
from autospire.mlx_model.inputs import (
    ModelToken,
    PreparedEntityTokens,
    PreparedTokenSource,
    SceneRecords,
    split_prepared_tokens,
)
from autospire.mlx_model.policy import (
    HostPreparer,
    PreparedAction,
    SampledAction,
    ScenePolicy,
)


@dataclass(frozen=True, slots=True)
class KeyedSceneTokens:
    """Projected tokens shared between cache misses and deferred column preparation."""

    tokens: tuple[ModelToken | None, ...]
    keys: tuple[bytes, ...]


type SceneInput = PreparedEntityTokens | KeyedSceneTokens


def _prepare_scene_misses(
    host: HostPreparer, keys: Sequence[bytes], tokens: Sequence[ModelToken],
) -> PreparedEntityTokens:
    if not host.cache_enabled:
        host.count("online_column_tokens_prepared", len(tokens))
        return host.encoder.prepare(tokens)

    columns = [host.entity_columns(key) for key in keys]
    fresh = [index for index, value in enumerate(columns) if value is None]
    host.count("online_column_tokens_reused", len(keys) - len(fresh))
    if fresh:
        host.count("online_column_tokens_prepared", len(fresh))
        prepared = host.encoder.prepare([tokens[index] for index in fresh])
        all_fresh = len(fresh) == len(keys)
        remaining = host.entity_column_capacity_bytes

        def include(index: int, size: int) -> bool:
            nonlocal remaining
            if not all_fresh:
                # Every fragment is consumed by the mixed batch, whether it
                # can remain resident afterwards or not.
                return True
            key = keys[fresh[index]]
            retained_size = size + len(key) + 128
            if retained_size > remaining or not host.can_remember_entity_columns(key, size):
                return False
            remaining -= retained_size
            return True

        copied = 0
        copy_bytes = 0
        cached = 0
        handoff_started = perf_counter_ns()
        fragments = ((0, prepared),) if prepared.count == 1 else split_prepared_tokens(prepared, include=include)
        for index, fragment in fragments:
            position = fresh[index]
            if not all_fresh:
                columns[position] = fragment
            cached += host.remember_entity_columns(keys[position], fragment)
            if prepared.count != 1:
                copied += 1
                copy_bytes += fragment.estimated_packed_bytes
        host.count("online_column_tokens_cached", cached)
        host.count("online_column_tokens_copied", copied)
        host.count("online_column_bytes_copied", copy_bytes)
        host.count("online_column_handoff_ns", perf_counter_ns() - handoff_started)
        if all_fresh:
            return prepared

    groups = [value for value in columns if value is not None]
    assert len(groups) == len(keys)
    if len(groups) == 1:
        return groups[0]
    combine_started = perf_counter_ns()
    combined = host.encoder.combine(groups)
    assert combined is not None
    host.count("online_column_bytes_combined", combined.tokens.estimated_packed_bytes)
    host.count("online_column_combine_ns", perf_counter_ns() - combine_started)
    return combined.tokens


class SceneEntityCache:
    """Host workers prepare keys. The serial device worker owns the rows and table."""

    def __init__(self, budget_bytes: int) -> None:
        self._key_budget = budget_bytes // 2
        self._vector_budget = budget_bytes - self._key_budget
        self._rows: dict[bytes, int] = {}
        self._table: mx.array | None = None
        self._key_bytes = 0
        self._requested = 0
        self._encoded = 0

    def clear(self) -> None:
        self._table = None
        self._rows.clear()
        self._key_bytes = 0

    def metrics(self) -> JSONObject:
        return {
            "requested": self._requested,
            "encoded": self._encoded,
            "resident": len(self._rows),
            "key_bytes": self._key_bytes,
            "vector_bytes": self._table.nbytes if self._table is not None else 0,
        }

    def prepare(
        self, host: HostPreparer, scene: SceneRecords, space: ActionSpace,
    ) -> PreparedAction[SceneInput]:
        if not self._vector_budget:
            return host.action(scene, space)
        sources = host.scene_column_sources(scene)
        if not sources:
            unprepared = scene.tokens
            keyed = KeyedSceneTokens(unprepared, tuple(token.content_key() for token in unprepared))
            return host.action_with_scene(scene, space, keyed)
        tokens: list[ModelToken | None] = []
        keys: list[bytes] = []
        for position, entity in enumerate(scene.entities):
            source = sources.get(position)
            if source is not None and source.key is not None:
                tokens.append(None)
                keys.append(source.key)
            else:
                token = scene.feature(entity)
                tokens.append(token)
                keys.append(token.content_key())
        keyed = KeyedSceneTokens(tuple(tokens), tuple(keys))
        return host.action_with_scene(scene, space, keyed)

    def sample(
        self, model: ScenePolicy, prepared: Sequence[PreparedAction[SceneInput]], history: Sequence[mx.array],
        seeds: Sequence[int], *, on_sample: Callable[[int, SampledAction], None],
        timings: Counter[str], started: float,
    ) -> None:
        # The same budget choice also determines the representation returned by prepare.
        if not self._vector_budget:
            columns = cast("Sequence[PreparedAction[PreparedEntityTokens]]", prepared)
            model.sample_batch(model.decisions(columns, history), seeds, on_sample=on_sample,
                               timings=timings, started=started)
            return
        keyed = cast("Sequence[PreparedAction[KeyedSceneTokens]]", prepared)
        first_miss = len(self._rows)
        pending: dict[bytes, int] = {}
        misses: list[ModelToken | None] = []
        native_misses: dict[int, PreparedTokenSource] = {}
        routes: list[int] = []
        for item in keyed:
            prepared_columns = item.scene.prepared_columns
            for position, (key, token) in enumerate(zip(item.scene_tokens.keys, item.scene_tokens.tokens, strict=True)):
                row = self._rows.get(key)
                if row is None:
                    row = pending.get(key)
                    if row is None:
                        row = pending[key] = first_miss + len(misses)
                        misses.append(token)
                    if prepared_columns is not None and (source := prepared_columns.by_position.get(position)) is not None:
                        native_misses.setdefault(row - first_miss, source)
                routes.append(row)

        roots = [item.root_tokens for item in keyed]
        # Transfer weight-free columns before a completed sample can reach its episode consumer.
        if native_misses:
            fallback = [(position, token) for position, token in enumerate(misses)
                        if position not in native_misses and token is not None]
            fallback_keys = None
            if model.host.cache_enabled and fallback:
                keys = tuple(pending)
                fallback_keys = {position: keys[position] for position, _ in fallback}
            segments = model.host.prepare_scene_source_segments(
                native_misses, fallback, keys=fallback_keys, context="online_column",
            )
            plan = model.encoder._prepare_combined_batches([*segments, *roots])
            assert plan is not None
            # All scene misses already occupy the first output span in order.
            plan = replace(plan, group_counts=(len(misses), *plan.group_counts[len(segments):]))
            encoded = model.encoder.encode_prepared_groups(plan, validate_layout=False)
        else:
            columns = [_prepare_scene_misses(model.host, tuple(pending), [token for token in misses if token is not None]),
                       *roots] if misses else roots
            encoded = model.encoder.encode_prepared_batches(columns)
        table = self._table
        admitted: dict[bytes, int] = {}
        key_bytes = self._key_bytes
        if misses:
            width = model.configuration.width
            row_limit = self._vector_budget // (width * model.compute_dtype.size)
            for key, row in pending.items():
                if first_miss + len(admitted) >= row_limit:
                    break
                size = len(key)
                if key_bytes + size > self._key_budget:
                    continue
                key_bytes += size
                admitted[key] = row
            if admitted:
                end = first_miss + len(admitted)
                capacity = table.shape[0] if table is not None else 0
                if end > capacity:
                    grown = min(row_limit, max(128, capacity * 2, end))
                    extra = mx.zeros((grown - capacity, width), dtype=model.compute_dtype)
                    table = extra if table is None else mx.concatenate((table, extra))
                assert table is not None
                new_rows = encoded[0]
                if len(admitted) < len(misses):
                    new_rows = new_rows[mx.array([row - first_miss for row in admitted.values()], dtype=mx.int32)]
                table = mx.slice_update(table, new_rows, mx.array([first_miss], dtype=mx.int32), axes=(0,))

        if table is None:
            values = encoded[0][mx.array(routes, dtype=mx.int32)]
        elif len(admitted) == len(misses):
            values = table[mx.array(routes, dtype=mx.int32)]
        else:
            remap = {row: index for index, row in enumerate(admitted.values(), start=first_miss)}
            cached: list[int] = []
            spill: list[int] = []
            source: list[int] = []
            for position, row in enumerate(routes):
                slot = row if row < first_miss else remap.get(row)
                if slot is None:
                    spill.append(position)
                    source.append(row - first_miss)
                cached.append(0 if slot is None else slot)
            values = table[mx.array(cached, dtype=mx.int32)]
            values[mx.array(spill, dtype=mx.int32)] = encoded[0][mx.array(source, dtype=mx.int32)]

        offsets = accumulate((len(item.scene_tokens.tokens) for item in keyed), initial=0)
        scenes = [values[begin:end] for begin, end in pairwise(offsets)]
        decisions = model._score_decisions(prepared, history, scenes, encoded[1:] if misses else encoded)
        model.sample_batch(decisions, seeds, on_sample=on_sample, timings=timings, started=started)
        # Sampling evaluates the scores that depend on these rows. Publish only after it succeeds.
        self._rows.update((key, row) for row, key in enumerate(admitted, start=first_miss))
        self._table = table
        self._key_bytes = key_bytes
        self._requested += len(routes)
        self._encoded += len(misses)
