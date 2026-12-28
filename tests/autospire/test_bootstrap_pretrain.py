"""End-to-end tests for offline soft-label bootstrap pretraining (`src/autospire/training/bootstrap.py`)."""

from __future__ import annotations

import asyncio
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from rich.text import Text

from autospire.bootstrap_data import (
    BOOTSTRAP_FORMAT,
    BOOTSTRAP_RNG_MODE,
    BootstrapError,
    BootstrapManifest,
    BootstrapReplayError,
    BootstrapShard,
    read_bootstrap_manifest,
    read_bootstrap_shard,
    write_bootstrap_manifest,
    write_bootstrap_shard,
)
from autospire.config import CriticConfig, EngineConfig, ModelConfig, OptimizerConfig
from autospire.engine import EngineOptions, critic_move_vocabulary
from autospire.engine.training_vocabulary import numeric_symbol_ids, vocabulary_symbols
from autospire.json_types import JSONValue
from autospire.rollouts import recipe_collection
from autospire.torch_model.recipe_runtime import recipe_policy
from autospire.training.bootstrap import (
    BootstrapConfig,
    bootstrap_online,
    initial_curriculum_state,
)
from autospire.training.bootstrap_export import export_bootstrap_dataset
from autospire.training.checkpoint import (
    load_checkpoint,
    load_checkpoint_weights,
    save_checkpoint,
    verify_checkpoint_compatibility,
    verify_checkpoint_tensors,
)
from autospire.training.console import TrainingConsole
from autospire.training.optimizing import make_optimizer
from autospire.training.run_metrics import RunCache


class _FakeS3Backend:
    """In-memory S3Backend stub serving local bootstrap dataset directories."""

    def __init__(self, datasets: dict[str, Path]) -> None:
        self._datasets = datasets

    def _resolve(self, key: str) -> Path:
        parts = key.strip("/").split("/")
        assert len(parts) >= 3 and parts[0] == "bootstrap", f"Unexpected S3 key: {key}"
        name = parts[1]
        rel = "/".join(parts[2:])
        return self._datasets[name] / rel

    def read_bytes(self, key: str) -> bytes:
        return self._resolve(key).read_bytes()

    def download_files(self, items: list[tuple[str, Path]]) -> None:
        for key, dest in items:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(self.read_bytes(key))


def _export_mini_corpus(tmp_path: Path, *, seed_prefix: str, subdir: str) -> tuple[Path, ModelConfig]:
    engine = EngineOptions.from_config(EngineConfig(
        fork="vendor/spire-sim",
        character="Ironclad",
        decision_budget=250,
        timeout_seconds=30.0,
    ))
    model_cfg = ModelConfig(
        width=32,
        heads=2,
        scene_schedule="A",
        precision="float32",
        critic=CriticConfig(layers=1, readout_layers=1),
    )

    async def _run() -> Path:
        async with recipe_collection.RecipeCollector(engine, concurrency=2) as collector:
            vocab = recipe_collection.recipe_vocabulary(await collector.load_catalog())

        move_id, move_count = critic_move_vocabulary(vocab)
        torch.manual_seed(42)
        teacher = recipe_policy(
            vocab.table_size,
            model_cfg,
            critic_move_count=move_count,
            device=torch.device("cpu"),
            numeric_symbol_ids=numeric_symbol_ids(vocab.message),
        )
        # Sharpen teacher logits slightly so KL starts clearly above 0 against a random student.
        with torch.no_grad():
            for name, param in teacher.named_parameters():
                if "scorer_out" in name and param.ndim >= 2:
                    param.mul_(4.0)
                elif name.startswith("critic.readout") and param.ndim >= 2:
                    param.mul_(3.0)

        opt_cfg = OptimizerConfig(learning_rate=1e-3, weight_decay=0.0)
        opt = make_optimizer(teacher, opt_cfg)
        ckpt_dir = tmp_path / f"{subdir}-teacher"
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
            weights=teacher.state_dict(),
            optimizer_state=opt.state_views(),
            online_policy_id="mini-teacher",
        )
        out_dir = tmp_path / subdir
        await export_bootstrap_dataset(
            meta,
            out_dir,
            dataset_name=subdir,
            teacher_source="local-mini-teacher",
            characters=("IRONCLAD", "SILENT"),
            ascensions=(0,),
            episodes_per_pair=1,
            shard_size=4,
            concurrency=2,
            batch_width=2,
            score_batch_size=32,
            seed_prefix=seed_prefix,
            decision_budget=250,
            timeout_seconds=30.0,
            verify_first_shard=True,
            device=torch.device("cpu"),
        )
        return out_dir

    return asyncio.run(_run()), model_cfg


def _make_three_head_nan_copy(src_dir: Path, dst_dir: Path) -> Path:
    """Rewrite a bootstrap dataset so column 3 of q_probs is NaN (simulating a 3-head A0-A9 teacher)."""
    manifest = read_bootstrap_manifest(src_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    new_metas = []
    for meta in manifest.shards:
        shard = read_bootstrap_shard(src_dir / meta.file, expected_sha256=meta.sha256)
        q_nan = shard.q_probs.copy()
        q_nan[:, 3] = np.nan
        rewritten = BootstrapShard(
            seeds=shard.seeds,
            characters=shard.characters,
            ascensions=shard.ascensions,
            outcomes=shard.outcomes,
            cleared_act3_first_boss=shard.cleared_act3_first_boss,
            step_starts=shard.step_starts,
            chosen_ordinal=shard.chosen_ordinal,
            action_counts=shard.action_counts,
            logp_starts=shard.logp_starts,
            log_probs=shard.log_probs,
            q_probs=q_nan,
            in_combat=shard.in_combat,
            acts=shard.acts,
        )
        new_metas.append(write_bootstrap_shard(dst_dir / meta.file, rewritten))
    new_manifest = BootstrapManifest(
        format=BOOTSTRAP_FORMAT,
        sim_version=manifest.sim_version,
        rng_mode=BOOTSTRAP_RNG_MODE,
        teacher_source=manifest.teacher_source,
        teacher_critic_heads=3,
        greedy=manifest.greedy,
        characters=manifest.characters,
        ascensions=manifest.ascensions,
        episodes=manifest.episodes,
        decisions=manifest.decisions,
        shards=tuple(new_metas),
    )
    write_bootstrap_manifest(dst_dir, new_manifest)
    return dst_dir


def test_bootstrap_online_end_to_end_reduces_kl_and_bce_and_publishes_v6_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ds_local, model_cfg = _export_mini_corpus(tmp_path, seed_prefix="BS-PRE1", subdir="ds-local")
    ds_3head = _make_three_head_nan_copy(ds_local, tmp_path / "ds-3head")

    # Merge two datasets: one local path + one remote name via FakeS3Backend.
    fake_s3 = _FakeS3Backend({"v2-r8192-a0a9-mini": ds_3head})
    events: list[dict[str, object]] = []

    class _Terminal(io.StringIO):
        def isatty(self) -> bool:
            return True

    stderr = _Terminal()
    monkeypatch.setattr(sys, "stderr", stderr)
    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.setenv("COLUMNS", "100")
    monkeypatch.setenv("LINES", "24")

    exp_dir = tmp_path / "exp-bootstrap"
    curriculum = initial_curriculum_state({"Ironclad": 2, "Silent": 1})
    cfg = BootstrapConfig(
        epochs=2,
        learning_rate=5e-3,
        weight_decay=0.0,
        learning_rate_schedule="cosine",
        warmup_ratio=0.1,
        min_learning_rate_ratio=0.2,
        combat_policy_share=0.65,
        microbatch_decisions=32,
        batch_decisions=64,
        training_seed=7,
        decision_budget=250,
        timeout_seconds=30.0,
    )

    with TrainingConsole() as console:
        def _collect(ev: JSONValue) -> None:
            console.handle(ev)
            if isinstance(ev, dict):
                events.append(ev)

        result = bootstrap_online(
            model_cfg,
            [ds_local, "v2-r8192-a0a9-mini"],
            exp_dir,
            config=cfg,
            emit=_collect,
            s3_store=fake_s3,  # ty: ignore[invalid-argument-type]
            curriculum_state=curriculum,
            debug_validation=True,
            device=torch.device("cpu"),
        )

    assert len(result.epochs) == 2
    assert result.optimizer_updates >= 2
    assert result.total_episodes == 4
    assert result.total_decisions > 0

    ep1, ep2 = result.epochs[0], result.epochs[1]
    assert np.isfinite(ep1.policy_kl) and np.isfinite(ep2.policy_kl)
    assert np.isfinite(ep1.critic_bce) and np.isfinite(ep2.critic_bce)
    assert ep2.policy_kl < ep1.policy_kl, f"Expected KL drop: ep1={ep1.policy_kl:.4f}, ep2={ep2.policy_kl:.4f}"
    assert ep2.critic_bce < ep1.critic_bce, f"Expected BCE drop: ep1={ep1.critic_bce:.4f}, ep2={ep2.critic_bce:.4f}"

    # Verify structured JSON events emitted and written to events.jsonl.
    event_types = [ev["type"] for ev in events]
    assert event_types == [
        "bootstrap_started",
        "bootstrap_epoch_committed",
        "bootstrap_epoch_committed",
        "bootstrap_completed",
    ]
    for epoch_ev in events[1:3]:
        assert "bootstrap_policy_kl" in epoch_ev
        assert "bootstrap_combat_policy_kl" in epoch_ev
        assert "bootstrap_between_combat_policy_kl" in epoch_ev
        assert "bootstrap_critic_bce" in epoch_ev
        assert "learning_rate" in epoch_ev

    # Verify TrainingConsole rendered bootstrap telemetry cleanly.
    rendered = Text.from_ansi(stderr.getvalue()).plain
    assert "离线软标签预热" in rendered
    assert "策略 KL" in rendered
    assert "软交叉熵" in rendered

    # Verify RunCache ingests the emitted events.jsonl cleanly.
    cache = RunCache(run_id="exp-bootstrap", path=exp_dir / "events.jsonl")
    assert cache.refresh()
    summary = cache.summary_payload(now=cache.mtime)
    assert summary["completed"] is True
    assert summary["latest_round"] == 2
    assert summary["kpi"]["bootstrap_policy_kl"] == pytest.approx(ep2.policy_kl)
    assert summary["kpi"]["bootstrap_critic_bce"] == pytest.approx(ep2.critic_bce)

    # Verify standard autospire-checkpoint-v6 metadata & reloadability.
    ckpt_meta = result.checkpoint
    assert ckpt_meta.format == "autospire-checkpoint-v6"
    assert ckpt_meta.experiment_kind == "bootstrap"
    assert ckpt_meta.completed_rounds == 2
    assert ckpt_meta.archived is True
    assert ckpt_meta.curriculum_state == curriculum
    assert (exp_dir / "checkpoints" / "model.json").is_file()

    loaded = load_checkpoint(exp_dir / "checkpoints", 2, model_configuration=model_cfg.to_json())
    verify_checkpoint_compatibility(loaded.metadata, model_configuration=model_cfg.to_json())
    weights = load_checkpoint_weights(loaded.metadata)
    table_size = int(loaded.metadata.vocabulary["tableSize"])  # ty: ignore[invalid-argument-type]
    move_count = int(loaded.metadata.vocabulary["criticMoveCount"])  # ty: ignore[invalid-argument-type]
    fresh = recipe_policy(table_size, model_cfg, critic_move_count=move_count, device=torch.device("cpu"))
    verify_checkpoint_tensors(weights, fresh.state_dict())
    fresh.load_weights(weights)


def test_bootstrap_online_fail_fast_on_sim_version_and_action_count_mismatch(tmp_path: Path) -> None:
    ds_dir, model_cfg = _export_mini_corpus(tmp_path, seed_prefix="BS-FAIL", subdir="ds-orig")

    # 1. sim_version mismatch must Fail-Fast with BootstrapError.
    bad_ver_dir = tmp_path / "ds-bad-ver"
    bad_ver_dir.mkdir()
    manifest_raw = json.loads((ds_dir / "manifest.json").read_text(encoding="utf-8"))
    manifest_raw["sim_version"] = "v9.99.0"
    (bad_ver_dir / "manifest.json").write_text(json.dumps(manifest_raw), encoding="utf-8")
    with pytest.raises(BootstrapError, match="sim_version mismatch"):
        bootstrap_online(
            model_cfg,
            bad_ver_dir,
            tmp_path / "exp-bad-ver",
            config=BootstrapConfig(epochs=1, decision_budget=250, timeout_seconds=30.0),
            device=torch.device("cpu"),
        )

    # 2. Corrupted action_counts must Fail-Fast with BootstrapReplayError during Rust replay.
    manifest = read_bootstrap_manifest(ds_dir)
    shard = read_bootstrap_shard(ds_dir / manifest.shards[0].file)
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
    bad_action_dir = tmp_path / "ds-bad-action"
    bad_meta = write_bootstrap_shard(bad_action_dir / "shard-0000.npz", bad_shard)
    write_bootstrap_manifest(
        bad_action_dir,
        BootstrapManifest(
            format=manifest.format,
            sim_version=manifest.sim_version,
            rng_mode=manifest.rng_mode,
            teacher_source=manifest.teacher_source,
            teacher_critic_heads=manifest.teacher_critic_heads,
            greedy=manifest.greedy,
            characters=manifest.characters,
            ascensions=manifest.ascensions,
            episodes=bad_meta.episodes,
            decisions=bad_meta.decisions,
            shards=(bad_meta,),
        ),
    )
    with pytest.raises(BootstrapReplayError, match="legal action count mismatch"):
        bootstrap_online(
            model_cfg,
            bad_action_dir,
            tmp_path / "exp-bad-action",
            config=BootstrapConfig(epochs=1, decision_budget=250, timeout_seconds=30.0),
            device=torch.device("cpu"),
        )


def test_bootstrap_online_reports_intermediate_shard_progress(tmp_path: Path) -> None:
    ds1, model_cfg = _export_mini_corpus(tmp_path, seed_prefix="BS-PROG-1", subdir="ds-p1")
    ds2, _ = _export_mini_corpus(tmp_path, seed_prefix="BS-PROG-2", subdir="ds-p2")
    exp_dir = tmp_path / "exp-shard-report"
    events: list[dict[str, object]] = []

    bootstrap_online(
        model_cfg,
        (ds1, ds2),
        exp_dir,
        config=BootstrapConfig(
            epochs=2,
            learning_rate=1e-3,
            microbatch_decisions=64,
            batch_decisions=128,
            report_every_shards=1,
            decision_budget=250,
            timeout_seconds=30.0,
        ),
        emit=lambda ev: events.append(ev) if isinstance(ev, dict) else None,
        device=torch.device("cpu"),
    )

    started = [ev for ev in events if ev.get("type") == "bootstrap_started"][0]
    committed = [ev for ev in events if ev.get("type") == "bootstrap_epoch_committed"]
    assert started["rounds"] == 4
    assert started["report_every_shards"] == 1
    assert [(ev["round"], ev["epoch"], ev["shards_completed"], ev["shards_total"]) for ev in committed] == [
        (1, 1, 1, 2),
        (2, 1, 2, 2),
        (3, 2, 1, 2),
        (4, 2, 2, 2),
    ]
    cache = RunCache(run_id="exp-shard-report", path=exp_dir / "events.jsonl")
    assert cache.refresh()
    assert cache.round_steps == [1, 2, 3, 4]
    summary = cache.summary_payload(now=cache.mtime)
    assert summary["completed"] is True
    assert summary["latest_round"] == 4
    assert summary["target_rounds"] == 4
