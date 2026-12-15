"""Instrument one real frozen rollout, then replay prepared root and prefix inputs without simulation."""

import asyncio
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import partial
from random import Random
from time import perf_counter
from typing import Any

import numpy as np
import torch

from autospire.config import ModelConfig, TrainingConfig, integer
from autospire.engine import RunTarget
from autospire.engine.session import EngineOptions, RecipeChoicePrefix
from autospire.representation.packing import PreparedRecipeBatch
from autospire.rollouts.recipe_collection import RecipeCollector, online_policy_seed, recipe_vocabulary
from autospire.torch_model.recipe_runtime import (
    Choice,
    RecipeActor,
    _Draw,
    _PrefixInputs,
    _PreparedBatch,
    _Request,
    _RootInputs,
    recipe_policy,
)
from autospire.training._support import materialize, memory_peak, reset_memory_peak, seed_device


def distribution(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {"count": 0}
    lo, median, p95, hi = np.percentile(values, [0, 50, 95, 100])
    return {"count": len(values), "min": float(lo), "median": float(median), "p95": float(p95), "max": float(hi)}


def entity_bytes(rows: PreparedRecipeBatch, sources: Sequence[Any]) -> tuple[int, int]:
    """Count CSR output bytes and the subset with new storage, excluding temporary copies."""
    payload = allocated = 0
    for key in ("indices", "offsets", "coefficients"):
        column = getattr(rows, key)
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
        return {
            "status": "measured" if seconds > 0 else "no_window",
            "seconds": seconds, "decisions": self.decisions,
            "decisions_per_second": self.decisions / seconds if seconds > 0 else None,
            "batch_widths": {str(w): count for w, count in sorted(self.widths.items())},
            "batches": self.widths.total(), "requests": len(self.wait_ms),
            "mean_batch_width": len(self.wait_ms) / self.widths.total() if self.widths else None,
            "queue_wait_ms": distribution(self.wait_ms), "ready_at_dispatch": distribution(self.ready),
            "active_games_at_dispatch": distribution(self.active),
        }


# Store only the host description and recurrent cache, never a whole packed decision's device tensors.
type PrefixSample = tuple[_RootInputs, int, RecipeChoicePrefix, int]


class ProbeActor(RecipeActor):
    def begin(self, capacity: int, seed: int) -> None:
        self.samples: list[tuple[_RootInputs, int]] = []
        self.prefixes: list[PrefixSample] = []
        self.capacity = min(256, capacity)
        self.random = Random(seed)
        self.seen = self.prefix_seen = 0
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

    def _retain[T](self, samples: list[T], item: T, seen: int) -> None:
        if len(samples) < self.capacity:
            samples.append(item)
        elif (index := self.random.randrange(seen)) < self.capacity:
            samples[index] = item

    def _sample(
        self, batch: Sequence[_Request],
        prepared: _PreparedBatch,
        *, mark: Callable[[str], None] | None = None,
    ) -> list[_Draw]:
        draws = super()._sample(batch, prepared, mark=mark)
        for index, inputs, _, _ in prepared.roots:
            self.seen += 1
            self._retain(self.samples, (inputs, batch[index].key), self.seen)
        for index, _, _ in prepared.prefixes:
            item = batch[index]
            prefix = item.inputs
            assert isinstance(prefix, _PrefixInputs)
            self.prefix_seen += 1
            root = _RootInputs(prefix.state.prepared, prefix.state.history, ())
            self._retain(self.prefixes, (root, prefix.ordinal, prefix.prefix, item.key), self.prefix_seen)
        return draws

    def _rebuild_prefixes(self, samples: list[PrefixSample], unused: asyncio.Future[_Draw]) -> list[_Request]:
        states = self.model.decisions(
            [root.prepared for root, *_ in samples], [root.history for root, *_ in samples],
        )
        return [
            _Request(_PrefixInputs(state, ordinal, prefix), key, 1, 0, lambda _: None, lambda _: None, lambda: False)
            for state, (_, ordinal, prefix, key) in zip(states, samples, strict=True)
        ]

    @torch.inference_mode()
    def replay(self, width: int, repeats: int, unused: asyncio.Future[_Draw], *, prefix: bool = False) -> dict[str, Any]:
        kind = "prefixes" if prefix else "roots"
        available = len(self.prefixes if prefix else self.samples)
        if available < width:
            seen = self.prefix_seen if prefix else self.seen
            reason = "reservoir_limit" if seen >= width else f"insufficient_{kind}"
            return {"width": width, "status": reason, "available": available}
        batches = available // width
        # Include every full batch at least once and avoid overweighting the first
        # samples. For power-of-two widths this traverses the same reservoir.
        repeats = ((repeats + batches - 1) // batches) * batches
        times, pack_ms, payload, allocated, history_widths = [], [], [], [], []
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
            if prefix:
                batch = self._rebuild_prefixes(self.prefixes[start:start + width], unused)
            else:
                batch = [
                    _Request(inputs, key, 1, 0, lambda _: None, lambda _: None, lambda: False)
                    for inputs, key in self.samples[start:start + width]
                ]
            began = perf_counter()
            packed = self._prepare_executor.submit(self._prepare_batch, batch).result()
            elapsed = perf_counter() - began
            materialize()
            marks.clear()
            mark("start")
            draws = super()._sample(batch, packed, mark=mark)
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
                settled = packed.root_plan.settled if packed.root_plan else None
                history_widths.append(len(settled[0]) if settled else 0)
                size = new = 0
                if settled is not None:
                    parts = [part for request in batch if isinstance(request.inputs, _RootInputs)
                             for step in request.inputs.unsettled for group in (step.history_before, step.history_after)
                             for part in group.parts]
                    size, new = entity_bytes(settled[2].batch, parts)
                payload.append(size)
                allocated.append(new)
            del batch, packed
        report = {
            "width": width, "status": "measured", "warmup_batches": 1,
            f"distinct_measured_{kind}": min(repeats, batches) * width,
            "sample_ms": distribution(times), f"{kind}_per_second": 1000 * width * repeats / sum(times),
            "device_peak_bytes": memory_peak(), "cuda_stream_ms": distribution(stream["total"]),
            "stages": {name: {"host_ms": distribution(values), "cuda_stream_ms": distribution(stream[name])}
                       for name, values in host.items() if name != "end"},
        }
        if not prefix:
            report.update(history_widths=distribution(history_widths), settled_pack_ms=distribution(pack_ms),
                          settled_entity_payload_bytes=distribution(payload),
                          settled_entity_new_storage_bytes=distribution(allocated))
        return report


async def measure_frozen(
    model: ModelConfig, config: TrainingConfig, games: int, widths: list[int], repeats: int,
) -> dict[str, Any]:
    fields = config.fields
    seed = integer(fields, "trainingSeed", minimum=0)
    lanes = min(games, integer(fields, "rolloutConcurrency"))
    options = EngineOptions.from_config(config.engine, command_timing=True)
    async with RecipeCollector(options, lanes, critic_inputs=True) as collector:
        vocab = recipe_vocabulary(await collector.load_catalog())
        _, move_count = await collector.bind_critic_vocabulary(vocab)

        def build():
            seed_device(seed)
            return recipe_policy(vocab.table_size, model, critic_move_count=move_count)

        async with ProbeActor(build, width=min(integer(fields, "rolloutBatchSize"), lanes),
                              wait_seconds=integer(fields, "rolloutBatchWaitMilliseconds", 2, minimum=0) / 1000,
                              work_limit=integer(fields, "rolloutBatchWorkLimit", 65_536)) as actor:
            actor.begin(max(widths) * (repeats + 1), seed)
            actor.set_producers(lanes)
            await actor.run(materialize)
            reset_memory_peak()
            jobs = iter(range(games))
            totals: defaultdict[str, float] = defaultdict(float)
            episodes = []
            shapes: list[dict[str, Any]] = []
            game_decisions = []
            live = lanes

            async def worker() -> None:
                nonlocal live
                for i in jobs:
                    if i == games - 1 and games > lanes:
                        actor.exhaust(perf_counter())
                    name = f"BENCH-{seed:X}-{i}"
                    character = config.rollout_characters[i % len(config.rollout_characters)]
                    attempt = await collector._capture_recipe(
                        vocabulary=vocab, seed=name, run_id=name, policy_id="frozen",
                        choose=actor, finish=actor.finish, seed_for=partial(online_policy_seed, seed, i, 0, name),
                        budget=integer(config.engine, "decisionBudget"), plan=None,
                        target=RunTarget(character=character, ascension=options.ascension or 0),
                    )
                    finished = perf_counter() - started
                    row = attempt.row
                    if attempt.run is None or row["stop"] != "terminal" or row.get("warm_start_failure"):
                        raise ValueError(f"Frozen workload did not finish: {row}")
                    steps = attempt.run.steps
                    timings = row["timings"]
                    assert isinstance(timings, dict)
                    for key, value in timings.items():
                        assert isinstance(value, (float, int))
                        totals[key] += value
                    episodes.append({"finished_seconds": finished, **row})
                    for history, step in enumerate(steps):
                        prepared = step.prepared
                        assert prepared is not None
                        entities = prepared.entities
                        shapes.append({
                            "game": attempt.run.run_id, "history": history, "entities": entities.row_count,
                            "actions": len(prepared.choices), "terms": entities.indices.size,
                            "prefixes": len(step.choice_prefixes),
                        })
                    game_decisions.append(len(steps))
                    del attempt, steps
                live -= 1
                actor.set_producers(live)

            started = perf_counter()
            if games == lanes:
                actor.exhaust(started)
            async with asyncio.TaskGroup() as tasks:
                for _ in range(lanes):
                    tasks.create_task(worker())
            ended = perf_counter()
            wall = ended - started
            metrics = actor.metrics()
            peak = memory_peak()
            if not shapes or actor.seen != len(shapes):
                raise ValueError("Expected one sampled root per substantive decision")
            phases = actor.phases(started, ended)
            if sum(phase["decisions"] for phase in phases.values()) != len(shapes):
                raise ValueError("Incomplete frozen decision counts")
            actor.random.shuffle(actor.samples)
            actor.random.shuffle(actor.prefixes)
            unused = asyncio.get_running_loop().create_future()
            replays = [await actor.run(partial(actor.replay, width, repeats, unused)) for width in widths]
            prefixes = [await actor.run(partial(actor.replay, width, repeats, unused, prefix=True)) for width in widths]
            return {
                "native_pool": collector.native_stats(),
                "last_start_to_finish_seconds": phases["tail"]["seconds"], "phases": phases,
                "prefix_replay": prefixes, "replay_sampling": {
                    "capacity_per_kind": actor.capacity, "roots_seen": actor.seen, "prefixes_seen": actor.prefix_seen,
                    "roots_retained": len(actor.samples), "prefixes_retained": len(actor.prefixes),
                },
                "vocabulary": vocab.message.vocabulary_id, "actors": metrics, "episodes": episodes,
                "native_and_host_totals": dict(totals), "frozen_wall_seconds": wall,
                "terminal_decisions_per_second": len(shapes) / wall, "decisions": len(shapes),
                "frozen_device_peak_bytes": peak, "replay": replays, "workload": shapes,
                "shapes": {k: distribution([s[k] for s in shapes]) for k in ("entities", "actions", "terms", "history")},
                "game_decisions": distribution(game_decisions),
            }
