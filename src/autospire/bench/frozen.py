"""Instrument one real frozen rollout, then replay prepared decisions without simulation."""

from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import partial
from random import Random
from time import perf_counter
from typing import Any

import numpy as np
import torch

from autospire.config import ModelConfig, TrainingConfig
from autospire.engine import EngineOptions, RunTarget, probe_start
from autospire.representation.packing import PreparedRecipeBatch
from autospire.rollouts.native_round import capture
from autospire.rollouts.qualification import GroupSlot
from autospire.rollouts.recipe_collection import (
    RecipeCollector,
    SinglePlan,
    _Attempt,
    online_policy_seed,
    recipe_vocabulary,
)
from autospire.torch_model.recipe_runtime import (
    Choice,
    RecipeActor,
    _Draw,
    _PreparedBatch,
    _Request,
    _RootInputs,
    sampling_policy,
)
from autospire.training._support import materialize, memory_peak, reset_memory_peak


def distribution(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {"count": 0}
    lo, median, p95, hi = np.percentile(values, [0, 50, 95, 100])
    return {"count": len(values), "min": float(lo), "median": float(median), "p95": float(p95), "max": float(hi)}


def entity_bytes(rows: PreparedRecipeBatch | Sequence[PreparedRecipeBatch], sources: Sequence[Any]) -> tuple[int, int]:
    """Count CSR output bytes and the subset with new storage, excluding temporary copies."""
    batches = (rows,) if isinstance(rows, PreparedRecipeBatch) else rows
    payload = allocated = 0
    for batch in batches:
        for key in ("indices", "offsets", "coefficients"):
            column = getattr(batch, key)
            if column is None:
                continue
            payload += column.nbytes
            if not any(np.shares_memory(column, getattr(part, key)) for part in sources if getattr(part, key) is not None):
                allocated += column.nbytes
    return payload, allocated


@dataclass
class Window:
    """Dispatch and decision return are distinct events on the asyncio thread."""

    decisions: int = 0
    widths: Counter[int] = field(default_factory=Counter)
    ready: list[int] = field(default_factory=list)
    active: list[int] = field(default_factory=list)
    wait_ms: list[float] = field(default_factory=list)

    def report(self, seconds: float) -> dict[str, Any]:
        requests = sum(width * count for width, count in self.widths.items())
        return {
            "status": "measured" if seconds > 0 else "no_window",
            "seconds": seconds, "decisions": self.decisions,
            "decisions_per_second": self.decisions / seconds if seconds > 0 else None,
            "batch_widths": {str(w): count for w, count in sorted(self.widths.items())},
            "batches": self.widths.total(), "requests": requests,
            "mean_batch_width": requests / self.widths.total() if self.widths else None,
            "queue_wait_ms": distribution(self.wait_ms), "ready_at_dispatch": distribution(self.ready),
            "active_games_at_dispatch": distribution(self.active),
        }


class ProbeActor(RecipeActor):
    def begin(self, capacity: int, seed: int) -> None:
        self.samples: list[tuple[_RootInputs, int]] = []
        self._native_samples: list[tuple[Any, ...]] = []
        self.shapes: list[tuple[int, int, int]] = []
        self.capacity = min(256, capacity)
        self.random = Random(seed)
        self.seen = 0
        self.warmup, self.steady, self.tail = Window(), Window(), Window()
        self.window = self.warmup
        self.warmed: float | None = None
        self.exhausted: float | None = None

    def exhaust(self, now: float) -> None:
        self.exhausted = now
        self.window = self.tail

    def phases(self, start: float, end: float) -> dict[str, Any]:
        assert self.exhausted is not None
        warmed = self.warmed if self.warmed is not None else self.exhausted
        return {
            "warmup": self.warmup.report(warmed - start),
            "steady": self.steady.report(self.exhausted - warmed),
            "tail": self.tail.report(end - self.exhausted),
        }

    def _take(self, width: int, cutoff: float) -> list[int]:
        ids = super()._take(width, cutoff)
        if ids:
            now = perf_counter()
            self.window.widths[len(ids)] += 1
            self.window.active.append(self._producers)
            self.window.ready.append(len(self._pending))
            self.window.wait_ms.extend((now - self._pending[key].queued) * 1000 for key in ids)
        return ids

    async def __call__(self, *args: Any, **kwargs: Any) -> Choice:
        choice = await super().__call__(*args, **kwargs)
        self.window.decisions += 1
        if self.window is self.warmup:
            self.warmed = perf_counter()
            self.window = self.steady
        return choice

    def _sample(
        self, batch: Sequence[_Request],
        prepared: _PreparedBatch,
        *, mark: Callable[[str], None] | None = None,
    ) -> list[_Draw]:
        draws = super()._sample(batch, prepared, mark=mark)
        # Retain the host description and final derived draw key only.
        for inputs, key in zip(prepared.roots, prepared.draws, strict=True):
            self.seen += 1
            if len(self.samples) < self.capacity:
                self.samples.append((inputs, key))
            elif (index := self.random.randrange(self.seen)) < self.capacity:
                self.samples[index] = (inputs, key)
        return draws

    def _record_native_samples(self, batch: Any) -> None:
        # The same pull can fall back from graph to eager. Sample only once, before dispatch.
        shapes = batch.workload_shapes
        self.shapes.extend(shapes)
        roots = None
        for i in range(len(shapes)):
            self.seen += 1
            target = len(self._native_samples) if self.seen <= self.capacity else self.random.randrange(self.seen)
            if target >= self.capacity:
                continue
            if roots is None:
                roots = batch.to_eager_inputs()
            if target == len(self._native_samples):
                self._native_samples.append(roots[i])
            else:
                self._native_samples[target] = roots[i]

    def prepare_replay(self) -> None:
        """Prepare the retained roots once, outside the measured rollout and replay intervals."""
        from autospire.engine.rollout import BorrowedFrame, scene_layout_from_native

        for (
            slot, _run_id, character, _policy_seed, draw_key_val, visible_key,
            _reset_flag, py_frame, py_layout, _py_settled, _prev_action_ordinal,
        ) in self._native_samples:
            frame = BorrowedFrame(py_frame)
            decision = frame.decision(f"native:{slot}:{visible_key}", previous=None)
            layout = scene_layout_from_native(frame, py_layout, self.model.noncombat_map_depth)
            prepared = self.model.prepare_decision(decision, layout=layout, character=character)
            self.model.scene_encoder.precompile(prepared.encoding)
            self.samples.append((_RootInputs(prepared), int(draw_key_val)))
        self._native_samples.clear()

    def drive_native_rollout(
        self,
        engine: Any,
        *,
        on_ended: Callable[[list[Any]], None],
        max_width: int | None = None,
        min_batch: int | None = None,
        work_limit: int | None = None,
        wait_ms: int | None = None,
        scene_depth: int = 0,
        read_logps: bool = True,
    ) -> None:
        actor = self

        class _ProbeEngine:
            def __getattr__(self, name: str) -> Any:
                return getattr(engine, name)

            def take_batch(self, *args: Any, **kwargs: Any) -> Any:
                batch, ended, done = engine.take_batch(*args, **kwargs)
                if batch is not None:
                    actor.window.widths[len(batch)] += 1
                    actor._record_native_samples(batch)
                return batch, ended, done

            def submit_batch(
                self, slots: Sequence[int], ordinals: Sequence[int], logps: Sequence[float] | None, errors: Any = None,
            ) -> None:
                engine.submit_batch(slots, ordinals, logps, errors)
                count = len(slots)
                if count:
                    actor.window.decisions += count
                    if actor.window is actor.warmup:
                        actor.warmed = perf_counter()
                        actor.window = actor.steady

        super().drive_native_rollout(
            _ProbeEngine(),
            on_ended=on_ended,
            max_width=max_width,
            min_batch=min_batch,
            work_limit=work_limit,
            wait_ms=wait_ms,
            scene_depth=scene_depth,
            read_logps=read_logps,
        )

    @torch.inference_mode()
    def replay(self, width: int, repeats: int) -> dict[str, Any]:
        available = len(self.samples)
        if available < width:
            reason = "reservoir_limit" if self.seen >= width else "insufficient_roots"
            return {"width": width, "status": reason, "available": available}
        batches = available // width
        # Include every full batch at least once and avoid overweighting the first
        # samples. For power-of-two widths this traverses the same reservoir.
        repeats = ((repeats + batches - 1) // batches) * batches
        times, pack_ms, payload, allocated = [], [], [], []
        host: defaultdict[str, list[float]] = defaultdict(list)
        stream: defaultdict[str, list[float]] = defaultdict(list)
        # CUDA event intervals include launch gaps. Never synchronize between stages.
        cuda = self.model.device.type == "cuda"
        events = [torch.cuda.Event(enable_timing=True) for _ in range(6)] if cuda else []
        marks: list[tuple[str, float]] = []

        def mark(name: str) -> None:
            if cuda:
                events[len(marks)].record()
            marks.append((name, perf_counter()))

        reset_memory_peak()
        for i in range(repeats + 1):
            start = (max(0, i - 1) % batches) * width
            window = self.samples[start:start + width]
            roots = [inputs for inputs, _ in window]
            draw_keys = [key for _, key in window]
            began = perf_counter()
            packed = self._ensure_prepare_executor().submit(self._prepare_drawn_batch, roots, draw_keys).result()
            elapsed = perf_counter() - began
            materialize()
            marks.clear()
            mark("start")
            draws = super()._sample((), packed, mark=mark)
            mark("end")
            materialize()
            duration = perf_counter() - marks[0][1]
            if not all(np.isfinite(draw.logp) for draw in draws):
                raise ValueError("non-finite replay log probability")
            del draws
            if i:
                times.append(duration * 1000)
                for j in range(1, len(marks)):
                    name, stop = marks[j]
                    host[name].append((stop - marks[j - 1][1]) * 1000)
                    if cuda:
                        stream[name].append(events[j - 1].elapsed_time(events[j]))
                if cuda:
                    stream["total"].append(events[0].elapsed_time(events[len(marks) - 1]))
                pack_ms.append(elapsed * 1000)
                p_bytes, a_bytes = entity_bytes(packed.root_plan.entities, [r.prepared.entities for r in roots])
                payload.append(p_bytes)
                allocated.append(a_bytes)
            del window, roots, draw_keys, packed
        return {
            "width": width, "status": "measured", "warmup_batches": 1,
            "distinct_measured_roots": min(repeats, batches) * width,
            "sample_ms": distribution(times), "roots_per_second": 1000 * width * repeats / sum(times),
            "device_peak_bytes": memory_peak(), "cuda_stream_ms": distribution(stream["total"]),
            "stages": {name: {"host_ms": distribution(values), "cuda_stream_ms": distribution(stream[name])}
                       for name, values in host.items() if name != "end"},
            "root_pack_ms": distribution(pack_ms),
            "root_entity_payload_bytes": distribution(payload),
            "root_entity_new_storage_bytes": distribution(allocated),
        }


async def measure_frozen(
    model: ModelConfig, config: TrainingConfig, games: int, widths: list[int], repeats: int,
) -> dict[str, Any]:
    seed = config.training_seed
    lanes = min(games, config.rollout.concurrency)
    options = EngineOptions.from_config(config.engine, command_timing=True)
    async with RecipeCollector(options, lanes) as collector:
        vocab = recipe_vocabulary(await collector.load_catalog())

        from autospire.engine.training_vocabulary import numeric_symbol_ids

        vocab_num_ids = numeric_symbol_ids(vocab.message)

        def build():
            torch.manual_seed(seed)
            return sampling_policy(vocab.table_size, model, numeric_symbol_ids=vocab_num_ids)

        async with ProbeActor(build, width=min(config.rollout.batch_size, lanes),
                              wait_seconds=config.rollout.wait_seconds,
                              work_limit=config.rollout.work_limit) as actor:
            actor.begin(max(widths) * (repeats + 1), seed)
            actor.set_producers(lanes)
            await actor.run(materialize)
            reset_memory_peak()
            episodes: list[dict[str, Any]] = []
            game_decisions: list[int] = []
            plans = [
                SinglePlan(
                    probe_start(
                        options,
                        f"BENCH-{seed:X}-{i}",
                        target=RunTarget(
                            character=config.rollout_characters[i % len(config.rollout_characters)],
                            ascension=options.ascension or 0,
                        ),
                    ),
                    "frozen",
                    (GroupSlot(0, f"BENCH-{seed:X}-{i}", online_policy_seed(seed, i, 0, f"BENCH-{seed:X}-{i}", 0)),),
                )
                for i in range(games)
            ]

            def on_attempt(attempt: _Attempt) -> None:
                finished = perf_counter() - started
                row = attempt.row
                if attempt.summary is None or row["stop"] != "terminal":
                    raise ValueError(f"Frozen workload did not finish: {row}")
                counts = row["counts"]
                assert isinstance(counts, dict) and isinstance(counts["substantive"], int)
                episodes.append({"finished_seconds": finished, **row})
                game_decisions.append(counts["substantive"])
                if games > lanes and len(episodes) == games - lanes:
                    actor.exhaust(perf_counter())

            started = perf_counter()
            if games == lanes:
                actor.exhaust(started)
            _, native_stats = await capture(
                plans, vocab, actor, capacity=lanes, timeout=options.timeout,
                budget=config.engine.decision_budget, privileged=False, audit=False,
                executor=collector._host_executor, on_finished=None, retries=0,
                on_attempt=on_attempt, summary_only=True, need_successor=False,
            )
            ended = perf_counter()
            wall = ended - started
            metrics = actor.metrics()
            peak = memory_peak()
            decisions = sum(game_decisions)
            if not decisions or actor.seen != decisions or len(actor.shapes) != decisions:
                raise ValueError("Expected one sampled root per substantive decision")
            phases = actor.phases(started, ended)
            if sum(phase["decisions"] for phase in phases.values()) != decisions:
                raise ValueError("Incomplete frozen decision counts")
            await actor.run(actor.prepare_replay)
            actor.random.shuffle(actor.samples)
            replays = [await actor.run(partial(actor.replay, width, repeats)) for width in widths]
            return {
                "native_pool": native_stats,
                "last_start_to_finish_seconds": phases["tail"]["seconds"], "phases": phases,
                "replay_sampling": {
                    "capacity": actor.capacity, "roots_seen": actor.seen, "roots_retained": len(actor.samples),
                },
                "vocabulary": vocab.message.vocabulary_id, "actors": metrics, "episodes": episodes,
                "frozen_wall_seconds": wall,
                "terminal_decisions_per_second": decisions / wall, "decisions": decisions,
                "frozen_device_peak_bytes": peak, "replay": replays,
                "shapes": {
                    **{key: distribution([row[i] for row in actor.shapes])
                       for i, key in enumerate(("entities", "actions", "terms"))},
                    "decision_index": distribution([index for count in game_decisions for index in range(count)]),
                },
                "game_decisions": distribution(game_decisions),
            }
