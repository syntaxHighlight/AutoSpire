"""Replay the same final update with a fixed optimizer, EMA, history and critic plan."""

import argparse
import asyncio
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
from pathlib import Path
from threading import get_ident
from time import perf_counter, thread_time
from unittest.mock import patch

import torch

from autospire.bench_online import _summarize
from autospire.benchmark import environment, save
from autospire.config import ModelConfig, TrainingConfig, read_config
from autospire.presets import preset_paths
from autospire.training import online, rloo
from autospire.training._support import memory_peak, reset_memory_peak
from autospire.training.batching import RecipeTrainingMemory


def cpu_copy(state):
    return {k: v.detach().to("cpu", copy=True) for k, v in state.items()}


class StageTimer:
    """Exclusive wall and calling-thread CPU time, retaining the full nested path."""

    def __init__(self, sync=None):
        self.sync = sync
        self.stages = defaultdict(float)
        self.cpu = defaultdict(float)
        self.parent = ""

    @contextmanager
    def stage(self, name):
        parent = self.parent
        key = f"{parent}.{name}" if parent else name
        if self.sync:
            self.sync()
        self.parent = key
        start, cpu = perf_counter(), thread_time()
        try:
            yield
        finally:
            if self.sync:
                self.sync()
            elapsed, used = perf_counter() - start, thread_time() - cpu
            self.stages[key] += elapsed
            self.cpu[key] += used
            if parent:
                self.stages[parent] -= elapsed
                self.cpu[parent] -= used
            self.parent = parent

    def wrap(self, stack, owner, method, name):
        fn = getattr(owner, method)
        owner_thread = get_ident()

        def call(*args, **kwargs):
            # Prefetch runs concurrently. It cannot enter the learner's
            # exclusive stage stack or synchronize the learner CUDA stream.
            if get_ident() != owner_thread:
                return fn(*args, **kwargs)
            with self.stage(name):
                return fn(*args, **kwargs)

        stack.enter_context(patch.object(owner, method, call))

    def instrument(self, stack, model, optimizer):
        for method, label in (
            ("_prepare", "prepare"),
            ("_plan_recipe_update", "plan"),
            ("_frozen_credit", "targets"),
            ("build_policy_advantages", "advantages"),
            ("compute_policy_scales", "scales"),
            ("_zero_all_grads", "zero_grad"),
            ("_compute_update", "update"),
            ("_differentiate_device_batch", "joint"),
            ("_read_metrics", "read_metrics"),
            ("_validate_and_publish", "publish"),
        ):
            self.wrap(stack, rloo, method, label)
        self.wrap(stack, rloo._CohortAdjoint, "prepare", "history")
        self.wrap(stack, rloo._CohortAdjoint, "backward_history", "backward_history")
        for method, label in (
            ("prepare_history_batch", "pack"),
            ("encode_prepared_history", "encode"),
            ("_prepare_critic_inputs", "critic_inputs"),
            ("_critic_from_prepared", "critic_head"),
            ("training_batch_losses", "forward"),
            ("advance_scene_ema", "ema"),
        ):
            self.wrap(stack, model, method, label)
        self.wrap(stack, torch.Tensor, "backward", "backward")
        self.wrap(stack, optimizer, "step", "optimizer")


def replay(model, optimizer, groups, kwargs, path, factors, sync_stages):
    cuda = model.device.type == "cuda"
    sync = torch.cuda.current_stream(model.device).synchronize if cuda else None

    weights = cpu_copy(model.state_dict())
    ema = cpu_copy(model.scene_ema_parameters()) if kwargs["options"].difference_enabled else None
    opt = cpu_copy(optimizer.state_tensors())
    gradient_bytes = 4 * sum(p.numel() for p in model.parameters() if p.requires_grad)
    memory = model.training_memory(rloo.memory_active(), gradient_bytes)
    plan = RecipeTrainingMemory.plan_scenes
    # Each actual update retires the visible rows before backward. Retain a
    # host snapshot only in this diagnostic and restore it outside the timer.
    visible = kwargs["visible_round"]
    visible.wait()
    rows = visible.rows[:visible.used].cpu()
    spans = visible._spans.copy()
    reference = None
    cases = []

    def restore():
        model.load_weights(weights)
        if ema is not None:
            model.load_scene_ema_parameters(ema)
        optimizer.load_state_tensors(opt)
        if not len(visible.rows):
            visible.begin()
            visible.rows[:len(rows)].copy_(rows)
            visible.used = len(rows)
            visible._spans.update(spans)
            visible.seal()

    def trial(scale, *, audit=False, synchronize=False):
        nonlocal reference
        restore()
        timer = StageTimer(sync if synchronize else None)

        def scenes(self, shapes, *, resident_bytes, budget_bytes):
            return plan(self, shapes, resident_bytes=resident_bytes, budget_bytes=budget_bytes * scale)

        with ExitStack() as stack:
            stack.enter_context(patch.object(RecipeTrainingMemory, "plan_scenes", scenes))
            stack.enter_context(patch.object(model, "training_memory", lambda *_: memory))
            timer.instrument(stack, model, optimizer)
            if sync is not None:
                sync()
                reset_memory_peak()
            start = perf_counter()
            options = {**kwargs, "debug_validation": audit, "calibrator": None}
            result = rloo.train_rloo(model, optimizer, groups, **options)
            if sync is not None:
                with timer.stage("drain"):
                    sync()
            end = perf_counter()
        if not result.did_update:
            raise ValueError("Expected a real update")
        peak = memory_peak() if cuda else None
        delta = torch.cat([(p.detach().cpu() - weights[name]).flatten() for name, p in model.named_parameters()]).double()
        if reference is None:
            reference = delta
        row = dict(
            scale=scale,
            actor_gradient_norm=result.actor_gradient_norm,
            actor_gradient_clip_scale=result.actor_gradient_clip_scale,
            critic_gradient_norm=result.critic_gradient_norm,
            critic_gradient_clip_scale=result.critic_gradient_clip_scale,
            critic_trunk_grad_cos=result.critic_trunk_grad_cos,
            critic_trunk_grad_ratio=result.critic_trunk_grad_ratio,
            difference_grad_cos=result.difference_grad_cos,
            difference_grad_conflict_fraction=result.difference_grad_conflict_fraction,
            difference_grad_raw_ratio=result.difference_grad_raw_ratio,
            difference_grad_effective_ratio=result.difference_grad_effective_ratio,
            critic_visible=visible.metrics(),
            start=start,
            end=end,
            seconds=end - start,
            sync_stages=synchronize,
            audit=result.max_behavior_log_probability_error,
            stages=dict(timer.stages),
            thread_cpu=dict(timer.cpu),
            unattributed_seconds=end - start - sum(timer.stages.values()),
            batches=result.device_batch_count,
            history_cohorts=result.history_adjoint_cohort_count,
            budget_bytes=kwargs["training_memory_budget_bytes"],
            critic_batches=result.critic_device_batch_count,
            decisions=result.policy_objective_decision_count,
            predicted=result.estimated_peak_active_bytes,
            peak=peak,
            delta_relative=((delta - reference).norm() / reference.norm()).item(),
            cosine=torch.nn.functional.cosine_similarity(delta, reference, dim=0).item(),
        )
        cases.append(row)
        save(path / f"trial-{len(cases):02}.json", row)
        return row

    try:
        for scale in factors:
            row = trial(scale)
            if cuda and row["peak"] * 2 > torch.cuda.get_device_properties(model.device).total_memory * 0.8:
                break
            if len(cases) > 1 and row["batches"] == cases[-2]["batches"]:
                break
        best = min(cases, key=lambda r: r["seconds"])["scale"]
        # Measure a warm reference, then audit the chosen plan outside the timed sweep.
        trial(1)
        trial(best, audit=True)
        if sync_stages:
            trial(best, synchronize=True)
    finally:
        restore()


def profile_batch(path):
    original = rloo._differentiate_device_batch
    index = 0

    def measured(*args, **kwargs):
        nonlocal index
        index += 1
        if index != 2:
            return original(*args, **kwargs)
        with torch.profiler.profile() as profiler:
            start = perf_counter()
            result = original(*args, **kwargs)
            seconds = perf_counter() - start
        events = profiler.events()
        spans = sorted(
            (e.time_range.start, e.time_range.end) for e in events if e.device_type == torch.autograd.DeviceType.CUDA
        )
        cuda_names = [e.name for e in events if e.device_type == torch.autograd.DeviceType.CUDA]
        covered = end = 0.0
        for a, b in spans:
            covered += max(0.0, b - max(a, end))
            end = max(end, b)
        save(
            path / "profile.json",
            dict(
                host=seconds,
                activities=len(spans),
                kernel_count=sum(not name.startswith(("Memcpy", "Memset")) for name in cuda_names),
                cat_calls=sum(e.name == "aten::cat" for e in events),
                blocks=len(args[0].blocks),
                decisions=sum(len(block.positions) for block in args[0].blocks),
                covered_us=covered,
                span_us=end - spans[0][0] if spans else None,
                under_5us=sum(b - a < 5 for a, b in spans),
                syncs=sum("Synchronize" in e.name for e in events),
                kernels=Counter(name[:120] for name in cuda_names).most_common(24),
            ),
        )
        return result

    return patch.object(rloo, "_differentiate_device_batch", measured)


async def run(path, seed, groups, factors, sync_stages):
    train = online.train_rloo
    index = 0

    def update(model, optimizer, episodes, **kwargs):
        nonlocal index
        index += 1
        if index == 2:
            replay(model, optimizer, episodes, kwargs, path, factors, sync_stages)
            if model.device.type == "cuda":
                with profile_batch(path):
                    return train(model, optimizer, episodes, **kwargs)
        return train(model, optimizer, episodes, **kwargs)

    paths = preset_paths(model=None, training=None)
    fields = read_config(paths["training"])
    fields.update(
        trainingSeed=seed,
        rounds=2,
        groupsPerRound=groups,
        rolloutConcurrency=64,
        onlineMaximumInFlight=64,
        rolloutBatchSize=32,
    )
    model = ModelConfig.from_json(read_config(paths["model"]))
    path.mkdir(parents=True)
    save(path / "setup.json", dict(environment=environment(), args=dict(seed=seed, timeline=True), training=fields))
    with patch.object(online, "train_rloo", update):
        await online.train_configured_online(model, TrainingConfig.from_json(fields), path, emit=lambda _: None)
    if _summarize(path, 0)["updates"] != 2:
        raise ValueError("Expected two committed updates")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--groups", type=int, default=16)
    parser.add_argument("--factors", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--sync-stages", action="store_true", help="add a separate synchronized stage breakdown")
    args = parser.parse_args()
    asyncio.run(run(args.output, args.seed, args.groups, args.factors, args.sync_stages))
