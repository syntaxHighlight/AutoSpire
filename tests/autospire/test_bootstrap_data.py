"""Tests for offline soft-label bootstrap dataset format, export, and deterministic Rust replay."""

from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np
import pytest

from autospire.bootstrap_data import (
    BOOTSTRAP_FORMAT,
    BOOTSTRAP_RNG_MODE,
    BOOTSTRAP_SIM_VERSION,
    BootstrapError,
    BootstrapManifest,
    BootstrapReplayError,
    BootstrapShard,
    read_bootstrap_manifest,
    read_bootstrap_shard,
    replay_bootstrap_shard,
    write_bootstrap_manifest,
    write_bootstrap_shard,
)
from autospire.config import EngineConfig
from autospire.engine import EngineOptions
from autospire.rollouts import recipe_collection
from autospire.torch_model.recipe_policy import RecipePolicy
from autospire.training.bootstrap_export import export_bootstrap_dataset
from autospire.training.checkpoint import save_checkpoint
from autospire.training.optimizing import make_optimizer


def _make_tiny_shard() -> BootstrapShard:
    return BootstrapShard(
        seeds=("SEED-A", "SEED-B"),
        characters=("IRONCLAD", "SILENT"),
        ascensions=np.asarray([0, 3], dtype=np.int16),
        outcomes=("victory", "defeat"),
        cleared_act3_first_boss=np.asarray([True, False], dtype=np.bool_),
        step_starts=np.asarray([0, 2, 3], dtype=np.int64),
        chosen_ordinal=np.asarray([1, 0, 2], dtype=np.uint16),
        action_counts=np.asarray([3, 2, 4], dtype=np.uint16),
        logp_starts=np.asarray([0, 3, 5, 9], dtype=np.int64),
        log_probs=np.asarray([-2.0, -0.5, -1.5, -0.3, -1.4, -2.0, -2.0, -0.4, -2.5], dtype=np.float16),
        q_probs=np.asarray([
            [0.8, 0.6, 0.4, np.nan],
            [0.9, 0.7, 0.5, np.nan],
            [0.5, 0.3, 0.1, np.nan],
        ], dtype=np.float16),
        in_combat=np.asarray([True, False, True], dtype=np.bool_),
        acts=np.asarray([0, 0, 1], dtype=np.uint8),
    )


def test_bootstrap_shard_and_manifest_roundtrip(tmp_path: Path) -> None:
    shard = _make_tiny_shard()
    shard_path = tmp_path / "shard-0000.npz"
    meta = write_bootstrap_shard(shard_path, shard)
    assert meta.episodes == 2
    assert meta.decisions == 3
    assert meta.bytes > 0

    loaded = read_bootstrap_shard(shard_path, expected_sha256=meta.sha256)
    assert loaded.seeds == shard.seeds
    assert loaded.characters == shard.characters
    assert loaded.outcomes == shard.outcomes
    assert np.array_equal(loaded.chosen_ordinal, shard.chosen_ordinal)
    assert np.array_equal(loaded.action_counts, shard.action_counts)
    assert np.array_equal(loaded.log_probs, shard.log_probs)
    assert np.array_equal(loaded.q_probs[:, :3], shard.q_probs[:, :3])
    assert bool(np.isnan(loaded.q_probs[:, 3]).all())

    with pytest.raises(BootstrapError, match="checksum mismatch"):
        read_bootstrap_shard(shard_path, expected_sha256="0" * 64)

    manifest = BootstrapManifest(
        format=BOOTSTRAP_FORMAT,
        sim_version=BOOTSTRAP_SIM_VERSION,
        rng_mode=BOOTSTRAP_RNG_MODE,
        teacher_source="test/round-0",
        teacher_critic_heads=3,
        greedy=False,
        characters=("IRONCLAD", "SILENT"),
        ascensions=(0, 3),
        episodes=2,
        decisions=3,
        shards=(meta,),
    )
    write_bootstrap_manifest(tmp_path, manifest)
    loaded_manifest = read_bootstrap_manifest(tmp_path)
    assert loaded_manifest == manifest

    with pytest.raises(BootstrapError, match="sim_version mismatch"):
        read_bootstrap_manifest(tmp_path, expected_sim_version="v9.99.0")


def test_bootstrap_shard_validation_errors() -> None:
    shard = _make_tiny_shard()
    bad_chosen = shard.chosen_ordinal.copy()
    bad_chosen[0] = 3  # equal to action_counts[0]
    with pytest.raises(BootstrapError, match="chosen_ordinal"):
        BootstrapShard(
            seeds=shard.seeds,
            characters=shard.characters,
            ascensions=shard.ascensions,
            outcomes=shard.outcomes,
            cleared_act3_first_boss=shard.cleared_act3_first_boss,
            step_starts=shard.step_starts,
            chosen_ordinal=bad_chosen,
            action_counts=shard.action_counts,
            logp_starts=shard.logp_starts,
            log_probs=shard.log_probs,
            q_probs=shard.q_probs,
            in_combat=shard.in_combat,
            acts=shard.acts,
        )


def test_export_bootstrap_and_deterministic_replay_end_to_end(tmp_path: Path) -> None:
    from autospire.config import CriticConfig, ModelConfig, OptimizerConfig
    from autospire.engine.training_vocabulary import numeric_symbol_ids, vocabulary_symbols
    from autospire.torch_model.recipe_runtime import recipe_policy

    engine = EngineOptions.from_config(EngineConfig(
        fork="vendor/spire-sim",
        character="Ironclad",
        decision_budget=200,
        timeout_seconds=30.0,
    ))

    async def _run() -> None:
        async with recipe_collection.RecipeCollector(engine, concurrency=2) as collector:
            vocab = recipe_collection.recipe_vocabulary(await collector.load_catalog())

        model_cfg = ModelConfig(
            width=32,
            heads=2,
            scene_schedule="A",
            precision="float32",
            critic=CriticConfig(layers=1, readout_layers=1, act_boss_heads=4, domain_readouts=True),
            scene_action_heads=True,
        )
        from autospire.engine import critic_move_vocabulary

        move_id, move_count = critic_move_vocabulary(vocab)
        policy: RecipePolicy = recipe_policy(
            vocab.table_size,
            model_cfg,
            critic_move_count=move_count,
            numeric_symbol_ids=numeric_symbol_ids(vocab.message),
        )
        opt_cfg = OptimizerConfig(learning_rate=1e-3, weight_decay=0.0)
        opt = make_optimizer(policy, opt_cfg)
        ckpt_dir = tmp_path / "teacher-ckpt"
        meta = save_checkpoint(
            ckpt_dir,
            0,
            model_configuration=model_cfg.to_json(),
            vocabulary={
                "recipeVocabularyID": vocab.message.vocabulary_id,
                "tableSize": vocab.table_size,
                "criticMoveVocabularyID": move_id,
                "criticMoveCount": move_count,
                "symbols": list(vocabulary_symbols(vocab.message)),
                "moves": list(vocab.message.moves),
            },
            optimizer_configuration=opt_cfg.to_json(),
            weights=policy.state_dict(),
            optimizer_state=opt.state_views(),
            online_policy_id="test-teacher",
        )
        out_dir = tmp_path / "bootstrap-out"
        result = await export_bootstrap_dataset(
            meta,
            out_dir,
            dataset_name="smoke-bs",
            teacher_source="local-test",
            characters=("IRONCLAD", "SILENT"),
            ascensions=(0,),
            episodes_per_pair=1,
            shard_size=4,
            concurrency=2,
            batch_width=2,
            score_batch_size=32,
            seed_prefix="TEST-BS",
            decision_budget=400,
            timeout_seconds=30.0,
            verify_first_shard=True,
        )
        assert result.manifest.episodes == 2
        assert result.manifest.decisions > 0
        assert len(result.manifest.shards) == 1

        shard = read_bootstrap_shard(out_dir / result.manifest.shards[0].file)
        replayed = replay_bootstrap_shard(
            shard,
            vocab,
            scene_depth=model_cfg.noncombat_map_depth,
            privileged=True,
            record_steps=True,
            max_steps=400,
            timeout_seconds=30.0,
        )
        assert len(replayed) == 2
        for idx, ep in enumerate(replayed):
            assert ep is not None
            expected_len = int(shard.step_starts[idx + 1] - shard.step_starts[idx])
            assert len(ep.steps) == expected_len
            assert ep.critic_inputs is not None and len(ep.critic_inputs) == expected_len

        # Corrupting an action_count must trigger Fail-Fast BootstrapReplayError.
        bad_counts = shard.action_counts.copy()
        bad_counts[0] = np.uint16(int(bad_counts[0]) + 1)
        bad_logp_starts = np.empty(shard.decision_count + 1, dtype=np.int64)
        bad_logp_starts[0] = 0
        np.cumsum(bad_counts.astype(np.int64), out=bad_logp_starts[1:])
        bad_logps = np.concatenate([shard.log_probs, np.asarray([-1.0], dtype=np.float16)])
        bad_shard = BootstrapShard(
            seeds=shard.seeds,
            characters=shard.characters,
            ascensions=shard.ascensions,
            outcomes=shard.outcomes,
            cleared_act3_first_boss=shard.cleared_act3_first_boss,
            step_starts=shard.step_starts,
            chosen_ordinal=shard.chosen_ordinal,
            action_counts=bad_counts,
            logp_starts=bad_logp_starts,
            log_probs=bad_logps,
            q_probs=shard.q_probs,
            in_combat=shard.in_combat,
            acts=shard.acts,
        )
        with pytest.raises(BootstrapReplayError, match="legal action count mismatch"):
            replay_bootstrap_shard(
                bad_shard,
                vocab,
                scene_depth=model_cfg.noncombat_map_depth,
                privileged=False,
                record_steps=False,
                max_steps=400,
                timeout_seconds=30.0,
            )

    asyncio.run(_run())
