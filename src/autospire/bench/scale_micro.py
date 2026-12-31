"""Time Actor, Critic and joint Learner on the same seeded native openings."""

import argparse
import hashlib
import math
from collections import Counter
from collections.abc import Callable, Sequence
from contextlib import closing
from itertools import zip_longest
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from autospire.bench import save
from autospire.config import DEFAULT_CHARACTER_EXPERT_CHARACTERS, ModelConfig, read_config
from autospire.engine import load_catalog
from autospire.engine.rollout import NativeRollout
from autospire.engine.training_vocabulary import InstalledVocabulary, numeric_symbol_ids
from autospire.representation.recipe_steps import PreparedRecipeDecision, RecipeStep, decode_settled
from autospire.representation.scene_layout import unpack_native_eager_batch
from autospire.representation.scene_schema import SCENE_KINDS
from autospire.torch_model.recipe_policy import PreparedTrainingBatch, RecipePolicy
from autospire.torch_model.recipe_runtime import recipe_policy

_WARMUP = 3
_CHARACTERS = DEFAULT_CHARACTER_EXPERT_CHARACTERS


def _opening(vocab: InstalledVocabulary, character: str, seed: int, depth: int, count: int) -> list[RecipeStep]:
    """Use one short A8 prefix per character. Draw actions independently of model weights."""
    rng = Random(f"{seed}:{character}")
    run = NativeRollout.new_batched(
        vocab, [(character, f"scale-{seed}-{character}", 8, character, 0, seed, True, False)],
        workers=1, capacity=1, privileged=True, timeout_ms=5000, max_steps=512, retries=0, scene_depth=depth,
    )
    steps = []
    with closing(run):
        batch, _, _ = run.take_batch(1, 1, 65536, 5000)
        if batch is None:
            raise RuntimeError(f"Missing native opening for {character}")
        (item,) = unpack_native_eager_batch(batch, scene_depth=depth)
        for _ in range(count):
            assert item.decision.routes is not None
            choices = len(item.decision.routes.actions)
            ordinal = rng.randrange(choices)
            run.submit_batch(batch, [ordinal], [-math.log(choices)])
            batch, ended, _ = run.take_batch(1, 1, 65536, 5000)
            if batch is None:
                if ended:
                    break
                raise RuntimeError(f"Missing native decision for {character}")
            (after,) = unpack_native_eager_batch(batch, scene_depth=depth)
            steps.append(RecipeStep(
                item.decision, ordinal, after=after.decision, character=character, _before_scene=item.layout,
                _fused=decode_settled(after.settled, after.frame, depth) if after.settled is not None else None,
            ))
            item = after

    # Put each scene's first occurrence before repeats, even in the smallest batches.
    seen: Counter[int] = Counter()

    def occurrence(step: RecipeStep) -> int:
        seen[step.scene_kind] += 1
        return seen[step.scene_kind]

    return sorted(steps, key=occurrence)


def _inputs(vocab: InstalledVocabulary, seed: int, depth: int, size: int) -> tuple[list[RecipeStep], str]:
    count = max(24, math.ceil(size / len(_CHARACTERS)))
    openings = [_opening(vocab, character, seed, depth, count) for character in _CHARACTERS]
    steps = [step for row in zip_longest(*openings) for step in row if step is not None][:size]
    if len(steps) != size:
        raise RuntimeError(f"Only {len(steps)} native decisions for requested batch {size}")
    digest = hashlib.sha256(f"{vocab.vocabulary_id}:{depth}".encode())
    for step in steps:
        scene = step.scene._native
        assert scene is not None and scene.actions is not None
        frame = scene.frame
        digest.update(f"{step.character}:{frame.ascension}:{frame.act}:{step.scene_kind}:{step.command_ordinal};".encode())
        # PyFrame columns 0..6 contain public recipes, edges and actions, 7 contains private state.
        for column in (*map(frame.column, range(8)), np.asarray(scene.actions.group_ids, dtype=np.int32)):
            digest.update(len(column).to_bytes(8, "little"))
            digest.update(memoryview(column))
    return steps, digest.hexdigest()


def _timed[T](work: Callable[[], T], repeats: int, device: torch.device) -> tuple[float, T]:
    for _ in range(_WARMUP):
        result = work()
    if device.type == "cuda":
        pairs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(repeats)]
        torch.cuda.synchronize(device)
        for start, end in pairs:
            start.record()
            result = work()
            end.record()
        torch.cuda.synchronize(device)
        samples = [start.elapsed_time(end) for start, end in pairs]
    else:
        samples = []
        for _ in range(repeats):
            before = perf_counter()
            result = work()
            samples.append(1000 * (perf_counter() - before))
    if not all(math.isfinite(ms) and ms > 0 for ms in samples):
        raise RuntimeError(f"Invalid timing samples: {samples}")
    return median(samples), result


def _inference(
    model: RecipePolicy, items: list[PreparedRecipeDecision], batch: PreparedTrainingBatch, repeats: int,
) -> tuple[float, float]:
    device = model.device
    critic = batch.critic
    assert critic is not None and batch.plan is not None
    root = model.prepare_root_batch(items, range(len(items)), plan=batch.plan).bind(device)
    model.eval()
    with model.frozen_weights():
        actor_ms, decisions = _timed(lambda: model.decisions(items, root=root, online=False), repeats, device)
        context = decisions[0]._packed_context
        critic_ms, (v_micro, v_macro) = _timed(lambda: model.evaluate_actor_critic_batch(critic, context), repeats, device)
        if (
            not torch.isfinite(decisions[0]._packed_log_probs).all()
            or not torch.isfinite(v_micro).all()
            or not torch.isfinite(v_macro).all()
        ):
            raise RuntimeError("Non-finite Actor or Critic output")
    return actor_ms, critic_ms


def _measure(model: RecipePolicy, steps: list[RecipeStep], repeats: int) -> dict:
    n, device = len(steps), model.device
    items, private = [], []
    for step in steps:
        frame = step.decision.native_frame
        assert frame is not None
        private.append(frame.critic(step.decision.revision))
        items.append(model.prepare_decision(
            step.decision, layout=step.scene, encoding=step.encoding, character=step.character,
        ))
    requests = [(steps, tuple(range(n)), (True,) * n)]
    private_records = sum(sum(row.record_counts) for row in private)
    if not private_records:
        raise RuntimeError("Native batch contains no privileged Critic records")
    batch = model.prepare_training_batch(requests, critic_inputs=private).bind_device(device)
    actor_ms, critic_ms = _inference(model, items, batch, repeats)

    model.train()
    model.refresh_training_weights()
    targets = torch.arange(n, device=device).remainder(2).float()

    def learner() -> torch.Tensor:
        model.zero_grad(set_to_none=True)
        scores = model.training_batch_losses(requests, prepared=batch)
        assert scores.critic_output is not None
        loss = (
            -scores.log_probs.mean()
            + F.binary_cross_entropy_with_logits(scores.critic_output.win_logit.float(), targets)
            + 0.01 * scores.critic_output.value_logits.float().square().mean()
        )
        loss.backward()
        return loss.detach()

    learner_ms, loss = _timed(learner, repeats, device)
    finite = [torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None]
    if not torch.isfinite(loss) or not torch.stack(finite).all():
        raise RuntimeError("Non-finite Learner loss or gradients")
    model.zero_grad(set_to_none=True)
    return {
        "batch": n, "actor_ms": actor_ms, "critic_ms": critic_ms, "learner_ms": learner_ms,
        "private_records": private_records,
        "characters": Counter(step.character for step in steps),
        "scenes": Counter(SCENE_KINDS[step.scene_kind] for step in steps),
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batches", type=int, nargs="+", default=[16, 32, 64, 128])
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--cpu-smoke", action="store_true", help="Functional checks only. Use wall time on CPU.")
    args = parser.parse_args(argv)
    if min(args.batches) < 1 or len(set(args.batches)) != len(args.batches) or args.repeats < 1:
        parser.error("Use distinct positive batch sizes and positive repeats")
    if not 0 <= args.seed < 2**63:
        parser.error("Use --seed in [0, 2**63)")
    if not args.cpu_smoke and not torch.cuda.is_available():
        raise RuntimeError("CUDA required for scale benchmarks. Use --cpu-smoke only for functional checks.")
    device = torch.device("cpu" if args.cpu_smoke else "cuda")
    config = ModelConfig.from_json(read_config(args.model))
    vocab = load_catalog(Path("vendor/spire-sim"))
    steps, digest = _inputs(vocab, args.seed, config.noncombat_map_depth, max(args.batches))
    torch.manual_seed(args.seed)
    model = recipe_policy(
        vocab.table_size, config, critic_move_count=len(vocab.moves), device=device,
        numeric_symbol_ids=numeric_symbol_ids(vocab),
    )
    args.output.mkdir(parents=True, exist_ok=True)
    save(args.output / "micro.json", {
        "input_sha256": digest, "seed": args.seed, "model": config.to_json(), "device": device.type,
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "active_parameter_count": model.active_parameter_count(),
        "warmup": _WARMUP, "repeats": args.repeats, "timer": "perf_counter" if args.cpu_smoke else "cuda_events",
        "scope": {
            "statistic": "median ms, prepacked inputs, no simulator, sampling, CUDA graphs or optimizer step",
            "actor": "frozen eager Actor through joint action log probabilities",
            "critic": "privileged win probability reusing frozen Actor context",
            "learner": "zero_grad, joint forward and backward on action NLL + BCE with alternating synthetic targets",
        },
        "batches": [_measure(model, steps[:n], args.repeats) for n in args.batches],
    })


if __name__ == "__main__":
    main()
