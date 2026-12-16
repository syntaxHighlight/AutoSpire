"""Replay the same final update with a fixed optimizer, EMA, history and critic plan."""

import argparse
import asyncio
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from pathlib import Path
from threading import Event
from time import perf_counter, thread_time
from unittest.mock import patch

import torch

from autospire.bench_online import _summarize
from autospire.benchmark import environment, save
from autospire.config import ModelConfig, TrainingConfig, read_config
from autospire.torch_model.recipe_runtime import RecipeActor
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

        def call(*args, **kwargs):
            with self.stage(name):
                return fn(*args, **kwargs)

        stack.enter_context(patch.object(owner, method, call))

    def instrument(self, stack, model, optimizer):
        for method, label in (
            ("_prepare", "prepare"),
            ("_plan_recipe_update", "plan"),
            ("_collect_critic_credit_and_targets", "targets"),
            ("build_policy_advantages", "advantages"),
            ("compute_policy_scales", "scales"),
            ("_zero_all_grads", "zero_grad"),
            ("_compute_update", "update"),
            ("_cohort_critic_backward", "critic"),
            ("_differentiate_device_batch", "actor"),
            ("_read_metrics", "read_metrics"),
            ("_validate_and_publish", "publish"),
            ("trim_device_cache", "trim"),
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


def replay(model, optimizer, groups, kwargs, actor, batches, loop, sample, path, factors, fusion, sync_stages):
    cuda = model.device.type == "cuda"
    if cuda:
        sync = torch.cuda.current_stream().synchronize
    elif model.device.type == "mps":
        sync = torch.mps.synchronize
    else:
        def sync():
            pass

    weights = cpu_copy(model.state_dict())
    ema = cpu_copy(model.scene_ema_parameters())
    opt = cpu_copy(optimizer.state_tensors())
    gradient_bytes = 4 * sum(p.numel() for p in model.parameters() if p.requires_grad)
    memory = model.training_memory(rloo.memory_active(), gradient_bytes)
    if fusion and not memory.triton_attention:
        raise ValueError("--fusion requires CUDA with Triton scene attention")
    plan = RecipeTrainingMemory.plan_scenes
    reference = None
    reference_grad = None
    cases = []

    def restore():
        model.load_weights(weights)
        model.load_scene_ema_parameters(ema)
        optimizer.load_state_tensors(opt)

    def trial(scale, joint, *, audit=False, synchronize=False, eager=False):
        nonlocal reference, reference_grad
        restore()
        timer = StageTimer(sync if synchronize else None)
        stop = Event()
        ready = Event()
        calls = []

        @torch.inference_mode()
        def concurrent():
            actor.model.scene.seal_cuda_graphs()
            ready.set()
            while not stop.is_set():
                batch, packed, history = batches[len(calls) % len(batches)]
                if history is not None:
                    ids, recurrent, latest = history
                    pool = actor.graphs.pool
                    pool.recurrent.index_copy_(0, ids, recurrent)
                    pool.latest.index_copy_(0, ids, latest)
                sample(actor, batch, packed)
                calls.append(len(batch))

        def scenes(self, shapes, *, resident_bytes, budget_bytes):
            return plan(self, shapes, resident_bytes=resident_bytes, budget_bytes=budget_bytes * scale)

        gradients = []
        publish = rloo._validate_and_publish

        def record_gradients(*args, **kw):
            gradients.append(
                torch.cat(
                    [
                        (p.grad.detach() if p.grad is not None else torch.zeros_like(p)).flatten()
                        for p in model.parameters()
                        if p.requires_grad
                    ]
                )
            )
            return publish(*args, **kw)

        with ExitStack() as stack:
            if eager:
                # Preserve the attention backend, memory budget and logical PCGrad groups.
                stack.enter_context(patch("autospire.torch_model.layers.use_scene_kernels", return_value=False))
                stack.enter_context(patch("autospire.torch_model.scene_encoder.use_scene_kernels", return_value=False))
                stack.enter_context(patch("autospire.torch_model.history.use_actor_kernels", return_value=False))
            current = memory
            if fusion:
                stack.enter_context(patch.object(rloo, "_validate_and_publish", record_gradients))
            else:
                stack.enter_context(patch.object(RecipeTrainingMemory, "plan_scenes", scenes))
            stack.enter_context(patch.object(model, "training_memory", lambda *_: current))
            timer.instrument(stack, model, optimizer)
            sync()
            if cuda:
                reset_memory_peak()
            future = None
            try:
                if joint:
                    future = asyncio.run_coroutine_threadsafe(actor.run(concurrent), loop)
                    if not ready.wait(10):
                        raise TimeoutError("Actor replay did not start")
                start = perf_counter()
                options = kwargs.copy()
                options["debug_validation"] = audit
                options["calibrator"] = None
                result = rloo.train_rloo(model, optimizer, groups, **options)
                with timer.stage("drain"):
                    sync()
                end = perf_counter()
            finally:
                stop.set()
                if future is not None:
                    future.result()
        if not result.did_update:
            raise ValueError("Expected a real update")
        peak = memory_peak() if cuda else None
        delta = torch.cat([(p.detach().cpu() - weights[name]).flatten() for name, p in model.named_parameters()]).double()
        if reference is None:
            reference = delta
        row = dict(
            scale=scale,
            joint=joint,
            start=start,
            end=end,
            seconds=end - start,
            sync_stages=synchronize,
            eager_scene=eager,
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
            actor_batches=len(calls),
            actor_requests=sum(calls),
            delta_relative=((delta - reference).norm() / reference.norm()).item(),
            cosine=torch.nn.functional.cosine_similarity(delta, reference, dim=0).item(),
        )
        if (visible := kwargs.get("visible_round")) is not None:
            row["critic_visible"] = visible.metrics()
        if fusion:
            (grad,) = gradients
            grad = grad.cpu().double()
            if reference_grad is None:
                reference_grad = grad
            row.update(
                grad_relative=((grad - reference_grad).norm() / reference_grad.norm()).item(),
                grad_cosine=torch.nn.functional.cosine_similarity(grad, reference_grad, dim=0).item(),
                loss=result.loss,
                pcgrad_ratio=result.difference_grad_effective_ratio,
                audit=result.max_behavior_log_probability_error,
            )
        cases.append(row)
        save(path / f"trial-{len(cases):02}.json", row)
        return row

    try:
        for scale in factors:
            row = trial(scale, False)
            if cuda and row["peak"] * 2 > torch.cuda.get_device_properties(0).total_memory * 0.8:
                break
            if not fusion and len(cases) > 1 and row["batches"] == cases[-2]["batches"]:
                break
        best = min(cases, key=lambda r: r["seconds"])["scale"]
        trial(1, True)
        trial(1, False)
        if fusion:
            # Always measure contention at the production setting even if a different
            # factor wins a single exploratory run.
            best = 1
        if best != 1:
            # The memory cutoff may skip the production shape in the sweep.
            # Separate its first use (including compilation) from warm replays.
            trial(best, False)
            if fusion:
                for _ in range(3):
                    trial(best, False)
            trial(best, True)
        if fusion:
            trial(best, False, audit=True)
            trial(1, False, audit=True)
        if sync_stages:
            # Replay the identical update once more, keeping barriers out of the throughput trials.
            trial(best, False, synchronize=True)
            if fusion:
                trial(1, False, audit=True, eager=True)
                if best != 8:
                    # Keep the historical eight-group Kineto point separate
                    # from all timed production replays.
                    with profile_batch(path, filename="profile-8.json"):
                        trial(8, False)
    finally:
        restore()


def profile_batch(path, *, filename="profile.json"):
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
            path / filename,
            dict(
                host=seconds,
                activities=len(spans),
                kernel_count=sum(not name.startswith(("Memcpy", "Memset")) for name in cuda_names),
                cat_calls=sum(e.name == "aten::cat" for e in events),
                logical_groups=len(kwargs["pcgrad_stops"]) + 1,
                decisions=sum(len(block.positions) for block in args[0]),
                covered_us=covered,
                span_us=end - spans[0][0] if spans else None,
                under_5us=sum(b - a < 5 for a, b in spans),
                syncs=sum("Synchronize" in e.name for e in events),
                kernels=Counter(name[:120] for name in cuda_names).most_common(24),
            ),
        )
        return result

    return patch.object(rloo, "_differentiate_device_batch", measured)


async def run(path, seed, groups, factors, fusion, sync_stages):
    loop = asyncio.get_running_loop()
    train = online.train_rloo
    sample = RecipeActor._sample
    batches = []
    owner = None
    count = 0
    index = 0

    def collect(actor, batch, packed):
        nonlocal owner, count
        owner = actor
        count += 1
        if index == 1 and count in range(10, 90, 5):
            # Replays outlive the live A/B slab leases and the resident History
            # advances. Keep both inputs private for these contention trials.
            replay_batch = packed
            history = None
            if packed.roots and packed.roots[0][1].slot is not None:
                pool = actor.graphs.pool
                slots = [item.slot for _, item, _, _ in packed.roots]
                ids = torch.tensor(slots, device=pool.latest.device, dtype=torch.long)
                history = ids, pool.recurrent.index_select(0, ids), pool.latest.index_select(0, ids)
                if packed.static is not None:
                    static = actor.graphs.prepare(packed.root_plan, slots, dedicated=True)
                    assert static is not None
                    replay_batch = replace(packed, static=static)
            batches.append((batch, replay_batch, history))
        return sample(actor, batch, packed)

    def update(model, optimizer, episodes, **kwargs):
        nonlocal index, count
        index += 1
        count = 0
        if index == 2:
            assert batches and owner is not None
            replay(model, optimizer, episodes, kwargs, owner, batches, loop, sample, path, factors, fusion, sync_stages)
            if model.device.type == "cuda":
                with profile_batch(path):
                    return train(model, optimizer, episodes, **kwargs)
        return train(model, optimizer, episodes, **kwargs)

    fields = read_config(Path("configs/training/rloo-all-characters.yaml"))
    fields.update(
        trainingSeed=seed,
        rounds=2,
        groupsPerRound=groups,
        maxPolicyLag=0,
        criticWarmupRounds=0,
        rolloutConcurrency=64,
        onlineMaximumInFlight=64,
        rolloutBatchSize=32,
    )
    model = ModelConfig.from_json(read_config(Path("configs/models/scene-20m-mingru-critic.yaml")))
    path.mkdir(parents=True)
    save(path / "setup.json", dict(environment=environment(), args=dict(seed=seed, timeline=True), training=fields))
    with patch.object(RecipeActor, "_sample", collect), patch.object(online, "train_rloo", update):
        await online.train_configured_online(model, TrainingConfig.from_json(fields), path, emit=lambda _: None)
    if _summarize(path, 0)["updates"] != 2:
        raise ValueError("Expected two committed updates")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--groups", type=int, default=16)
    parser.add_argument("--factors", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--fusion", action="store_true", help="keep logical batches and physical memory budget fixed")
    parser.add_argument("--sync-stages", action="store_true", help="add a separate synchronized stage breakdown")
    args = parser.parse_args()
    if args.fusion:
        args.factors = [1, 2, 4, 8, 16, 32]
    asyncio.run(run(args.output, args.seed, args.groups, args.factors, args.fusion, args.sync_stages))
