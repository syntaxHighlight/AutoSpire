"""Bounded scene entity vectors for a single frozen policy session."""

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import replace
from itertools import accumulate, pairwise
from typing import cast

import mlx.core as mx

from autospire.actions import ActionSpace
from autospire.history import SampledAction
from autospire.json_types import JSONObject
from autospire.mlx_model.inputs import (
    EntityRecord,
    KeyedSceneTokens,
    ModelToken,
    PreparedEntityTokens,
    SceneRecords,
)
from autospire.mlx_model.policy import (
    HostPreparer,
    PreparedAction,
    ScenePolicy,
)
from autospire.mlx_model.scene import SceneActivationSelection


type SceneInput = PreparedEntityTokens | KeyedSceneTokens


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
        keys, tokens = zip(*scene.keyed_features(), strict=True)
        keyed = KeyedSceneTokens(tokens, keys)
        return host.action_with_scene(scene, space, keyed)

    def sample(
        self, model: ScenePolicy, prepared: Sequence[PreparedAction[SceneInput]], history: Sequence[mx.array],
        seeds: Sequence[int], *, on_sample: Callable[[int, SampledAction], None],
        timings: Counter[str], started: float,
        scene_retention: SceneActivationSelection | None = None,
    ) -> None:
        # The same budget choice also determines the representation returned by prepare.
        if not self._vector_budget:
            columns = cast("Sequence[PreparedAction[PreparedEntityTokens]]", prepared)
            model.sample_batch(model.decisions(columns, history, scene_retention=scene_retention), seeds, on_sample=on_sample,
                               timings=timings, started=started)
            return
        keyed = cast("Sequence[PreparedAction[KeyedSceneTokens]]", prepared)
        first_miss = len(self._rows)
        pending: dict[bytes, int] = {}
        misses: list[EntityRecord | ModelToken] = []
        routes: list[int] = []
        for item in keyed:
            for key, token in zip(item.scene_tokens.keys, item.scene_tokens.tokens, strict=True):
                row = self._rows.get(key)
                if row is None:
                    row = pending.get(key)
                    if row is None:
                        row = pending[key] = first_miss + len(misses)
                        misses.append(token)
                routes.append(row)

        roots = [item.root_tokens for item in keyed]
        # Transfer weight-free columns before a completed sample can reach its episode consumer.
        segments = model.host.scene_segments(tuple(pending), misses, context="online_column") if misses else []
        plan = model.encoder._prepare_combined_batches([*segments, *roots])
        assert plan is not None
        if segments:
            model.host.count("online_column_field_rows_assembled", sum(segment.record_count for segment in segments))
        if len(segments) > 1:
            # All scene misses already occupy the first output span in order.
            plan = replace(plan, group_counts=(len(misses), *plan.group_counts[len(segments):]))
        encoded = model.encoder.encode_prepared_groups(plan, validate_layout=False)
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
        decisions = model._score_decisions(prepared, history, scenes, encoded[1:] if misses else encoded,
                                           scene_retention=scene_retention)
        model.sample_batch(decisions, seeds, on_sample=on_sample, timings=timings, started=started)
        # Sampling evaluates the scores that depend on these rows. Publish only after it succeeds.
        self._rows.update((key, row) for row, key in enumerate(admitted, start=first_miss))
        self._table = table
        self._key_bytes = key_bytes
        self._requested += len(routes)
        self._encoded += len(misses)
