"""Export architecture-agnostic offline soft-label bootstrap datasets (autospire-bootstrap-v1)."""

from __future__ import annotations

import hashlib
import math
import uuid
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from autospire.bootstrap_data import (
    BOOTSTRAP_FORMAT,
    BOOTSTRAP_RNG_MODE,
    BOOTSTRAP_SIM_VERSION,
    BootstrapError,
    BootstrapManifest,
    BootstrapShard,
    BootstrapShardMeta,
    bootstrap_s3_prefix,
    replay_bootstrap_shard,
    write_bootstrap_manifest,
    write_bootstrap_shard,
)
from autospire.config import EngineConfig, ModelConfig, normalize_character_name
from autospire.critic_inputs import CriticInputs
from autospire.engine import EffectiveStart, EngineOptions, critic_move_vocabulary
from autospire.engine.training_vocabulary import numeric_symbol_ids, vocabulary_symbols
from autospire.host_workers import host_workers
from autospire.recipes import RecipeVocabulary
from autospire.representation.recipe_steps import RecipeStep
from autospire.rollouts import native_round, recipe_collection
from autospire.rollouts.native_steps import RecipeEpisode
from autospire.rollouts.qualification import GroupSlot, SinglePlan
from autospire.storage import S3Backend
from autospire.torch_model.action_head import score_packed_actions
from autospire.torch_model.recipe_policy import PreparedTrainingBatch, RecipePolicy
from autospire.torch_model.recipe_runtime import RecipeActor, recipe_policy
from autospire.training._support import _configure_memory
from autospire.training.checkpoint import (
    CheckpointMetadata,
    load_checkpoint_weights,
    remap_checkpoint_vocabulary,
    verify_checkpoint_compatibility,
    verify_checkpoint_tensors,
)

_ALL_CHARACTERS: tuple[str, ...] = ("Ironclad", "Silent", "Defect", "Regent", "Necrobinder", "Fool")


@dataclass(frozen=True, slots=True)
class ExportBootstrapResult:
    output_dir: Path
    manifest: BootstrapManifest
    remote_target: str | None
    victories: int
    skipped_episodes: int


def _policy_seed(seed_prefix: str, character: str, ascension: int, index: int) -> int:
    payload = f"bootstrap:{seed_prefix}:{character}:A{ascension}:{index}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def _build_export_plans(
    *,
    characters: Sequence[str],
    ascensions: Sequence[int],
    episodes_per_pair: int,
    seed_prefix: str,
    policy_id: str,
) -> list[SinglePlan]:
    plans: list[SinglePlan] = []
    # Interleave (ascension, character) so every shard is balanced across all characters & ascensions.
    for index in range(episodes_per_pair):
        for ascension in ascensions:
            for character in characters:
                seed = f"{seed_prefix}-{character}-A{ascension}-{index:05d}"
                start = EffectiveStart(character=character, seed=seed, ascension=ascension)
                slot = GroupSlot(
                    group_slot=0,
                    run_id=f"EXP-{uuid.uuid4().hex[:12].upper()}",
                    policy_seed=_policy_seed(seed_prefix, character, ascension, index),
                )
                plans.append(SinglePlan(start=start, policy_id=policy_id, slots=(slot,)))
    return plans


def _load_teacher_policy(
    teacher_metadata: CheckpointMetadata,
    *,
    vocabulary: RecipeVocabulary,
    device: torch.device,
) -> RecipePolicy:
    verify_checkpoint_compatibility(teacher_metadata)
    model_config = ModelConfig.from_json(teacher_metadata.model_configuration)
    move_id, critic_move_count = critic_move_vocabulary(vocabulary)
    model = recipe_policy(
        vocabulary.table_size,
        model_config,
        critic_move_count=critic_move_count,
        device=device,
        numeric_symbol_ids=numeric_symbol_ids(vocabulary.message),
    )
    weights = load_checkpoint_weights(teacher_metadata)
    old_vocab = teacher_metadata.vocabulary
    if (
        old_vocab.get("recipeVocabularyID") != vocabulary.message.vocabulary_id
        or old_vocab.get("tableSize") != vocabulary.table_size
        or old_vocab.get("criticMoveVocabularyID") != move_id
        or old_vocab.get("criticMoveCount") != critic_move_count
    ):
        weights, _, _ = remap_checkpoint_vocabulary(
            weights,
            None,
            old_vocabulary=old_vocab,
            new_symbols=vocabulary_symbols(vocabulary.message),
            new_moves=vocabulary.message.moves,
            new_move_id=move_id,
            expected_weights=model.state_dict(),
        )
    verify_checkpoint_tensors(weights, model.state_dict())
    model.load_weights(weights)
    model.eval()
    return model


@torch.no_grad()
def _score_prepared_batch(
    model: RecipePolicy,
    batch: PreparedTrainingBatch,
) -> tuple[torch.Tensor, tuple[int, ...], torch.Tensor]:
    device = model.device
    assert (
        batch.scene is not None
        and batch.plan is not None
        and batch.entities is not None
        and batch.actions is not None
        and batch.critic is not None
        and batch.policy_scene_kinds is not None
    )
    uploaded = (
        batch.uploaded
        if batch.uploaded is not None
        else (None if batch.transfer is None else batch.transfer.bind(device))
    )
    entities = model.entities.encode_prepared(batch.entities, uploaded)
    encoded_entities, cold_tokens, _ = model.scene_encoder.encode_scene_prepared(batch.scene, entities, uploaded)
    pack = model._gather_scene(
        batch.plan, encoded_entities, cold_tokens, uploaded, batch.attention,
        pad=False, scene_slices=batch.scene_slices,
    )
    packed_output = model._scene_forward_packed(pack, count=len(batch.actor), online=False)
    scores = score_packed_actions(
        model.action_head,
        batch.actions,
        device=device,
        compute_dtype=model.entities.compute_dtype,
        final_norm=model.scene.final_norm,
        operation_embeddings=model.operation_embeddings,
        role_embeddings=model.role_embeddings,
        scalar_weight=model.scalar_weight,
        position_weight=model.position_weight,
        packed_keys=encoded_entities,
        packed_output=packed_output,
        compute_entropy=False,
        uploaded=uploaded,
        scene_kinds=batch.policy_scene_kinds,
    )
    critic_inputs = model._bind_critic_inputs(
        batch.critic,
        scores.context,
        pre_normalized=True,
        uploaded=uploaded if batch.critic.transfer is None else None,
    )
    critic_logits = model._critic_from_prepared(critic_inputs)
    return scores.log_probs, batch.actions.root_starts, torch.sigmoid(critic_logits.float())


def _score_episodes_to_shard(
    model: RecipePolicy,
    episodes: Sequence[tuple[SinglePlan, RecipeEpisode]],
    *,
    score_batch_size: int,
    executor: ThreadPoolExecutor,
) -> tuple[BootstrapShard, int]:
    """Run frozen model forward over collected episodes and pack one BootstrapShard."""
    seeds: list[str] = []
    characters: list[str] = []
    ascensions: list[int] = []
    outcomes: list[str] = []
    cleared_boss3: list[bool] = []
    step_starts: list[int] = [0]
    chosen_list: list[int] = []
    in_combat_list: list[bool] = []
    acts_list: list[int] = []
    all_steps: list[RecipeStep] = []
    all_critic: list[CriticInputs] = []
    victories = 0

    for plan, ep in episodes:
        if ep.outcome.result not in ("victory", "defeat") or not ep.steps:
            continue
        if ep.critic_inputs is None or len(ep.critic_inputs) != len(ep.steps):
            raise BootstrapError(f"Episode {ep.run_id} is missing privileged critic_inputs")
        if ep.critic_credit is None or len(ep.critic_credit) != len(ep.steps):
            raise BootstrapError(f"Episode {ep.run_id} is missing critic_credit step metadata")
        if any(ci is None for ci in ep.critic_inputs):
            raise BootstrapError(f"Episode {ep.run_id} contains None critic_inputs")

        seeds.append(plan.start.seed)
        characters.append(normalize_character_name(plan.start.character))
        ascensions.append(int(plan.start.ascension))
        outcomes.append(ep.outcome.result)
        if ep.outcome.result == "victory":
            victories += 1
        cleared_boss3.append(bool(ep.outcome.cleared_act3_first_boss))
        for step, ci, credit in zip(ep.steps, ep.critic_inputs, ep.critic_credit, strict=True):
            assert ci is not None
            all_steps.append(step)
            all_critic.append(ci)
            chosen_list.append(int(step.command_ordinal))
            in_combat_list.append(bool(credit.in_combat))
            acts_list.append(int(credit.act))
        step_starts.append(len(all_steps))

    n_steps = len(all_steps)
    if n_steps == 0:
        raise BootstrapError("No valid terminal episodes collected for bootstrap shard")

    action_counts = np.empty(n_steps, dtype=np.uint16)
    q_probs_f16 = np.full((n_steps, 4), np.nan, dtype=np.float16)
    logp_chunks: list[np.ndarray] = []

    def _prepare_slice(s0: int, s1: int) -> PreparedTrainingBatch:
        sub_steps = all_steps[s0:s1]
        count = s1 - s0
        request = (sub_steps, tuple(range(count)), (True,) * count)
        return model.prepare_training_batch((request,), critic_inputs=all_critic[s0:s1])

    ranges = [(s, min(n_steps, s + score_batch_size)) for s in range(0, n_steps, score_batch_size)]
    prefetch_depth = 2
    pending = []
    next_idx = 0
    for _ in range(min(prefetch_depth, len(ranges))):
        s0, s1 = ranges[next_idx]
        pending.append((s0, s1, executor.submit(_prepare_slice, s0, s1)))
        next_idx += 1

    teacher_heads = model.critic.act_boss_heads
    while pending:
        s0, s1, fut = pending.pop(0)
        if next_idx < len(ranges):
            n0, n1 = ranges[next_idx]
            pending.append((n0, n1, executor.submit(_prepare_slice, n0, n1)))
            next_idx += 1
        prepared = fut.result()
        lp, root_starts, q_t = _score_prepared_batch(model, prepared)
        if q_t.shape != (s1 - s0, teacher_heads):
            raise BootstrapError(f"Unexpected teacher q_probs shape {tuple(q_t.shape)}")
        counts = np.diff(np.asarray(root_starts, dtype=np.int64))
        if counts.shape != (s1 - s0,) or bool(np.any(counts <= 0)) or bool(np.any(counts > 65535)):
            raise BootstrapError("Invalid action_counts returned by frozen model")
        action_counts[s0:s1] = counts.astype(np.uint16)
        lp_np = lp.detach().to(torch.float32).cpu().numpy()
        if not bool(np.isfinite(lp_np).all()):
            raise BootstrapError("Non-finite teacher log_probs encountered during bootstrap export")
        # Clamp extreme negative tail to representable float16 finite range before casting.
        lp_f16 = np.clip(lp_np, -65000.0, 0.0).astype(np.float16)
        logp_chunks.append(lp_f16)
        q_np = q_t.detach().to(torch.float32).cpu().numpy()
        if not bool(np.isfinite(q_np).all()):
            raise BootstrapError("Non-finite teacher q_probs encountered during bootstrap export")
        q_probs_f16[s0:s1, :teacher_heads] = np.clip(q_np, 0.0, 1.0).astype(np.float16)

    logp_starts = np.empty(n_steps + 1, dtype=np.int64)
    logp_starts[0] = 0
    np.cumsum(action_counts.astype(np.int64), out=logp_starts[1:])
    log_probs = np.concatenate(logp_chunks, axis=0) if logp_chunks else np.empty(0, dtype=np.float16)

    shard = BootstrapShard(
        seeds=tuple(seeds),
        characters=tuple(characters),
        ascensions=np.asarray(ascensions, dtype=np.int16),
        outcomes=tuple(outcomes),
        cleared_act3_first_boss=np.asarray(cleared_boss3, dtype=np.bool_),
        step_starts=np.asarray(step_starts, dtype=np.int64),
        chosen_ordinal=np.asarray(chosen_list, dtype=np.uint16),
        action_counts=action_counts,
        logp_starts=logp_starts,
        log_probs=log_probs,
        q_probs=q_probs_f16,
        in_combat=np.asarray(in_combat_list, dtype=np.bool_),
        acts=np.asarray(acts_list, dtype=np.uint8),
    )
    return shard, victories


async def export_bootstrap_dataset(
    teacher_metadata: CheckpointMetadata,
    output_dir: Path,
    *,
    dataset_name: str,
    teacher_source: str,
    characters: Sequence[str] = _ALL_CHARACTERS,
    ascensions: Sequence[int] = tuple(range(10)),
    episodes_per_pair: int = 60,
    shard_size: int = 256,
    concurrency: int = 128,
    batch_width: int = 64,
    score_batch_size: int = 2048,
    seed_prefix: str = "bootstrap-v1",
    greedy: bool = False,
    decision_budget: int = 1500,
    timeout_seconds: float = 120.0,
    s3_store: S3Backend | None = None,
    verify_first_shard: bool = True,
    device: torch.device | None = None,
    progress_cb: Any = None,
) -> ExportBootstrapResult:
    """Collect teacher rollouts, score full soft labels, write shards locally and optionally to S3."""
    resolved_chars = tuple(normalize_character_name(c) for c in characters)
    resolved_ascs = tuple(sorted({int(a) for a in ascensions}))
    if not resolved_chars or not resolved_ascs or episodes_per_pair <= 0:
        raise BootstrapError("characters, ascensions, and episodes_per_pair must be non-empty / positive")

    _configure_memory()
    output_dir.mkdir(parents=True, exist_ok=True)
    engine_options = EngineOptions.from_config(EngineConfig(
        fork="vendor/spire-sim",
        character=resolved_chars[0],
        decision_budget=decision_budget,
        timeout_seconds=timeout_seconds,
    ))
    policy_id = teacher_metadata.online_policy_id or f"round-{teacher_metadata.completed_rounds}"
    all_plans = _build_export_plans(
        characters=resolved_chars,
        ascensions=resolved_ascs,
        episodes_per_pair=episodes_per_pair,
        seed_prefix=seed_prefix,
        policy_id=policy_id,
    )
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    shard_metas: list[BootstrapShardMeta] = []
    total_episodes = 0
    total_decisions = 0
    total_victories = 0
    skipped_episodes = 0
    s3_prefix = bootstrap_s3_prefix(dataset_name) if s3_store is not None else None

    async with recipe_collection.RecipeCollector(engine_options, concurrency=min(concurrency, len(all_plans))) as collector:
        vocabulary = recipe_collection.recipe_vocabulary(await collector.load_catalog())
        model = _load_teacher_policy(teacher_metadata, vocabulary=vocabulary, device=device)
        teacher_heads = model.critic.act_boss_heads
        num_shards = math.ceil(len(all_plans) / shard_size)
        with ThreadPoolExecutor(max_workers=host_workers().host, thread_name_prefix="autospire-bsexp") as pool:
            async with RecipeActor(
                model,
                width=min(batch_width, concurrency),
                wait_seconds=0.002,
                work_limit=131072,
                concurrency=min(concurrency, len(all_plans)),
                min_batch=min(48, batch_width, concurrency),
                greedy=greedy,
            ) as actor:
                for shard_idx in range(num_shards):
                    chunk_plans = all_plans[shard_idx * shard_size:(shard_idx + 1) * shard_size]
                    completed, _ = await native_round.capture(
                        chunk_plans,
                        vocabulary,
                        actor,
                        capacity=min(concurrency, len(chunk_plans)),
                        timeout=timeout_seconds,
                        budget=decision_budget,
                        privileged=True,
                        audit=False,
                        executor=pool,
                        on_finished=None,
                        retries=1,
                        diagnostic=False,
                        summary_only=False,
                    )
                    plan_by_run_id = {p.slots[0].run_id: p for p in chunk_plans}
                    collected: list[tuple[SinglePlan, RecipeEpisode]] = []
                    for run_id, (attempt, err) in completed.items():
                        if err is None and attempt.run is not None and attempt.run.outcome.result in ("victory", "defeat"):
                            collected.append((plan_by_run_id[run_id], attempt.run))
                        else:
                            skipped_episodes += 1
                    # Keep deterministic order matching chunk_plans.
                    collected_map = {p.slots[0].run_id: (p, ep) for p, ep in collected}
                    ordered = [collected_map[p.slots[0].run_id] for p in chunk_plans if p.slots[0].run_id in collected_map]

                    shard, shard_victories = await actor.run(
                        lambda ordered=ordered: _score_episodes_to_shard(
                            model, ordered, score_batch_size=score_batch_size, executor=pool,
                        ),
                    )
                    if verify_first_shard and shard_idx == 0:
                        replay_bootstrap_shard(
                            shard,
                            vocabulary,
                            scene_depth=model.noncombat_map_depth,
                            privileged=False,
                            record_steps=False,
                            timeout_seconds=timeout_seconds,
                            max_steps=decision_budget,
                        )
                    shard_path = output_dir / f"shard-{shard_idx:04d}.npz"
                    meta = write_bootstrap_shard(shard_path, shard)
                    if s3_store is not None and s3_prefix is not None:
                        s3_store.upload_file(shard_path, f"{s3_prefix}/{meta.file}")
                    shard_metas.append(meta)
                    total_episodes += meta.episodes
                    total_decisions += meta.decisions
                    total_victories += shard_victories
                    if progress_cb is not None:
                        progress_cb({
                            "shard": shard_idx + 1,
                            "total_shards": num_shards,
                            "episodes": meta.episodes,
                            "decisions": meta.decisions,
                            "victories": shard_victories,
                            "bytes": meta.bytes,
                            "total_episodes": total_episodes,
                            "total_decisions": total_decisions,
                        })

    manifest = BootstrapManifest(
        format=BOOTSTRAP_FORMAT,
        sim_version=BOOTSTRAP_SIM_VERSION,
        rng_mode=BOOTSTRAP_RNG_MODE,
        teacher_source=teacher_source,
        teacher_critic_heads=teacher_heads,
        greedy=greedy,
        characters=resolved_chars,
        ascensions=resolved_ascs,
        episodes=total_episodes,
        decisions=total_decisions,
        shards=tuple(shard_metas),
    )
    manifest_path = write_bootstrap_manifest(output_dir, manifest)
    remote_target: str | None = None
    if s3_store is not None and s3_prefix is not None:
        s3_store.upload_file(manifest_path, f"{s3_prefix}/manifest.json")
        remote_target = s3_store.target(s3_prefix)
    return ExportBootstrapResult(
        output_dir=output_dir,
        manifest=manifest,
        remote_target=remote_target,
        victories=total_victories,
        skipped_episodes=skipped_episodes,
    )
