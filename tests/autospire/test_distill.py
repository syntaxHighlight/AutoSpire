"""Tests for cross-vocabulary distillation (`autospire distill`), read-only checkpoint sources, and RL `--init-from`."""

from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from autospire.config import (
    CharacterExpertsConfig,
    CriticConfig,
    ModelConfig,
    SceneExpertsConfig,
    TrainingConfig,
    read_config,
)
from autospire.critic_inputs import CriticDrawOrder, CriticEnemyMoves, CriticInputs, CriticUnknownRooms
from autospire.engine import EngineOptions, RunTarget, critic_move_vocabulary, load_catalog
from autospire.engine.training_vocabulary import vocabulary_symbols
from autospire.json_types import JSONObject, JSONValue
from autospire.representation.packing import PreparedRecipeBatch
from autospire.representation.routes import ActionRoutes, OperandRoutes
from autospire.representation.scene_schema import OPERATIONS, ROLES
from autospire.rollouts.recipe_collection import RecipeCollector, recipe_vocabulary
from autospire.torch_model.recipe_policy import RecipePolicy
from autospire.torch_model.recipe_runtime import recipe_policy
from autospire.training.checkpoint import (
    MANIFEST_NAME,
    OPTIMIZER_NAME,
    WEIGHTS_NAME,
    CheckpointError,
    CheckpointMetadata,
    load_latest_checkpoint,
    read_checkpoint_metadata,
    save_checkpoint,
)
from autospire.training.checkpoint_store import open_readonly_checkpoint
from autospire.training.curriculum import CurriculumState
from autospire.training.distill import (
    DistillEpisode,
    FrozenTeacher,
    _critic_distill_masks,
    distill_configured_online,
    train_distill_step,
)
from autospire.training.online import train_configured_online
from autospire.training.optimizing import make_optimizer
from autospire.training.rloo_math import RLOOError

_REPO_ROOT = Path(__file__).resolve().parents[2]
_FORK = _REPO_ROOT / "vendor/spire-sim"
_CHARACTERS = ("Ironclad", "Silent")


def _v2_teacher_model_config() -> ModelConfig:
    return ModelConfig(
        width=64,
        heads=2,
        scene_schedule="AB | C",
        precision="float32",
        critic=CriticConfig(layers=2, readout_layers=1, act_boss_heads=3, domain_readouts=False),
        character_experts=CharacterExpertsConfig(
            layers="AB", shared_width=64, expert_width=64, characters=_CHARACTERS,
        ),
        scene_experts=None,
        scene_action_heads=False,
        noncombat_map_depth=5,
        logit_softcap=24.0,
    )


def _v3_student_model_config() -> ModelConfig:
    return ModelConfig(
        width=64,
        heads=2,
        scene_schedule="AB",
        precision="float32",
        critic=CriticConfig(layers=2, readout_layers=1, act_boss_heads=4, domain_readouts=True),
        character_experts=CharacterExpertsConfig(
            layers="AB", shared_width=64, expert_width=64, characters=_CHARACTERS,
        ),
        scene_experts=SceneExpertsConfig(
            layers="AB", expert_width=64,
        ),
        scene_action_heads=True,
        noncombat_map_depth=5,
        logit_softcap=24.0,
    )


def _build_synthetic_v2_teacher_checkpoint(
    checkpoints_dir: Path,
    *,
    completed_rounds: int = 8,
    ascension: int = 5,
    corrupt_optimizer: bool = True,
) -> tuple[CheckpointMetadata, list[str]]:
    """Create a real V2-format checkpoint (L2·D64, 3-head Critic, single ActionHead, 6 roles, subset vocab, A5 curriculum)."""
    catalog = load_catalog(_FORK, _REPO_ROOT)
    full_symbols = list(vocabulary_symbols(catalog))
    # Drop V3 extra numeric symbols (summary / tail num:* symbols) so teacher vocab is a strict subset of V3 vocab.
    dropped = [sym for sym in full_symbols if sym.startswith("num:deck_") or sym.startswith("num:remaining_")]
    if len(dropped) < 5:
        dropped = [sym for sym in full_symbols if sym.startswith("num:")][-15:]
    dropped_set = set(dropped)
    v2_symbols = [sym for sym in full_symbols if sym not in dropped_set]
    v2_table_size = len(v2_symbols) + 1
    v2_numeric_ids = tuple(idx for idx, sym in enumerate(v2_symbols, start=1) if sym.startswith("num:"))

    v2_moves = list(catalog.moves[:-2]) if len(catalog.moves) > 4 else list(catalog.moves)
    v2_config = _v2_teacher_model_config()

    torch.manual_seed(12345)
    v2_model = RecipePolicy(
        v2_table_size,
        v2_config.width,
        operations=OPERATIONS,
        roles=ROLES[:6],
        compute_dtype=v2_config.precision,
        heads=v2_config.heads,
        schedule=v2_config.scene_schedule,
        critic=v2_config.critic,
        critic_move_count=len(v2_moves),
        character_experts=v2_config.character_experts,
        scene_experts=None,
        scene_action_heads=False,
        noncombat_map_depth=v2_config.noncombat_map_depth,
        logit_softcap=v2_config.logit_softcap,
        numeric_symbol_ids=v2_numeric_ids,
    ).to("cpu")
    # Give teacher non-trivial critic readout weights so soft targets are informative (not uniform 0.5).
    with torch.no_grad():
        assert v2_model.critic.readout is not None
        v2_model.critic.readout.weight.normal_(0.0, 0.2)
        v2_model.critic.readout.bias.copy_(torch.linspace(-0.4, 0.5, v2_model.critic.readout.bias.numel()))
        assert v2_model.action_head is not None
        v2_model.action_head.scorer_out.weight.normal_(0.0, 0.25)

    curriculum_state: JSONObject = {
        "progress": {
            char: {"ascension": ascension, "evalHistory": []}
            for char in _CHARACTERS
        },
        "observations": {char: {} for char in _CHARACTERS},
        "roleSampling": {
            char: {"assignedGroups": 0, "lastGroup": 0, "decisionHistory": {}}
            for char in _CHARACTERS
        },
    }
    teacher_vocab: JSONObject = {
        "recipeVocabularyID": "synthetic-v2-subset-vocab",
        "tableSize": v2_table_size,
        "criticMoveVocabularyID": "synthetic-v2-moves",
        "criticMoveCount": len(v2_moves),
        "symbols": v2_symbols,
        "moves": v2_moves,
    }
    metadata = save_checkpoint(
        checkpoints_dir,
        completed_rounds,
        model_configuration=v2_config.to_json(),
        vocabulary=teacher_vocab,
        optimizer_configuration={"learningRate": 0.0005, "weightDecay": 0.01},
        weights=v2_model.state_dict(),
        optimizer_state={},
        optimizer_updates=completed_rounds,
        curriculum_state=curriculum_state,
        online_policy_id=f"v2-teacher:{completed_rounds}",
    )
    if corrupt_optimizer:
        # Prove distillation NEVER reads optimizer.pt (complete V2 R8192 compatibility).
        (metadata.directory / OPTIMIZER_NAME).write_bytes(b"incompatible-v2-optimizer-bytes")
    return metadata, dropped


def _collect_real_episodes(
    decision_budget: int = 20,
    groups_per_round: int = 1,
    group_size: int = 2,
) -> tuple[list[DistillEpisode], Any, str, int]:
    """Collect a small batch of real native Rust episodes for unit tests."""
    from autospire.rollouts import native_round

    async def _run() -> tuple[list[DistillEpisode], Any, str, int]:
        engine = EngineOptions(
            fork=_FORK,
            character="Ironclad",
            ascension=0,
            timeout=30.0,
            repository=_REPO_ROOT,
        )
        async with RecipeCollector(engine, concurrency=2, critic_inputs=True) as collector:
            catalog = await collector.load_catalog()
            vocab = recipe_vocabulary(catalog)
            move_id, move_count = await collector.bind_critic_vocabulary(vocab)
            plans = await collector.prepare_round(
                [(f"DISTILL-UNIT-{i}", RunTarget(_CHARACTERS[i % len(_CHARACTERS)], 0)) for i in range(groups_per_round)],
                group_size,
                policy_id="unit:0",
                policy_seed=7,
            )
            actor = native_round._UniformActor(batch_width=2)
            results, _ = await native_round.capture(
                plans,
                vocab,
                actor,
                capacity=2,
                timeout=30.0,
                budget=decision_budget,
                privileged=True,
                audit=False,
                executor=collector._host_executor,
                on_finished=None,
                need_successor=False,
            )
            episodes: list[DistillEpisode] = []
            for plan in plans:
                for slot in plan.slots:
                    attempt, _ = results[slot.run_id]
                    run = attempt.run
                    if run is not None and run.steps:
                        episodes.append(DistillEpisode(
                            steps=run.steps,
                            critic_inputs=run.critic_inputs,  # type: ignore[arg-type]
                            critic_credit=run.critic_credit,
                            character=plan.start.character,
                            ascension=plan.start.ascension,
                        ))
            return episodes, vocab, move_id, move_count

    return asyncio.run(_run())


def test_distill_v3_config_parses() -> None:
    cfg = TrainingConfig.from_json(read_config(_REPO_ROOT / "configs/training/distill-v3.yaml"))
    assert cfg.rounds == 192
    assert cfg.groups_per_round == 64
    assert cfg.group_size == 2
    assert cfg.rloo_options.difference_grad_cap == 0.0
    assert cfg.curriculum is not None
    assert cfg.curriculum.max_ascension == 9
    assert cfg.evaluation is not None
    assert cfg.evaluation.every_rounds == 32
    assert cfg.optimizer.learning_rate_schedule == "cosine"


def test_frozen_teacher_cross_vocab_projection_and_no_optimizer_read(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "v2_teacher" / "checkpoints"
    teacher_meta, dropped_symbols = _build_synthetic_v2_teacher_checkpoint(
        ckpt_dir, completed_rounds=12, ascension=5, corrupt_optimizer=True,
    )
    assert dropped_symbols, "Expected at least one dropped symbol for cross-vocab test"

    catalog = load_catalog(_FORK, _REPO_ROOT)
    student_vocab = recipe_vocabulary(catalog)
    _, move_count = critic_move_vocabulary(student_vocab)
    student_symbols = list(vocabulary_symbols(catalog))
    dropped_id = student_symbols.index(dropped_symbols[0]) + 1
    kept_symbol = next(s for s in student_symbols if s not in set(dropped_symbols))
    kept_id = student_symbols.index(kept_symbol) + 1

    # Also test open_readonly_checkpoint on a round-N dir with corrupt/missing optimizer.pt.
    (teacher_meta.directory / OPTIMIZER_NAME).unlink()
    with open_readonly_checkpoint(teacher_meta.directory) as resolved:
        assert resolved.completed_rounds == 12
        teacher = FrozenTeacher.from_checkpoint(
            resolved,
            student_vocabulary=student_vocab,
            student_critic_move_count=move_count,
            device="cpu",
        )

    assert not teacher.symbols_identity
    assert not teacher.roles_identity
    assert teacher.act_boss_heads == 3
    assert not teacher.v3_critic_privileged
    assert all(not p.requires_grad for p in teacher.teacher.parameters())

    # 1. CSR entity recipe projection drops unknown V3 symbols cleanly without corrupting offsets.
    batch = PreparedRecipeBatch(
        row_counts=(2,),
        indices=np.array([kept_id, dropped_id, dropped_id], dtype=np.uint32),
        offsets=np.array([0, 2, 3], dtype=np.uint32),
        coefficients=np.array([1.0, 2.5, 3.0], dtype=np.float32),
    )
    projected_batch = teacher.project_recipe_batch(batch)
    assert projected_batch.offsets.tolist() == [0, 1, 1]
    assert projected_batch.indices.tolist() == [int(teacher.symbol_map[kept_id])]
    assert projected_batch.coefficients is not None
    assert projected_batch.coefficients.tolist() == [1.0]

    # 2. Action route projection strips V3 consequence scalar roles (role ID >= 6) while preserving actions.
    routes = ActionRoutes(
        operations=np.array([0, 1], dtype=np.int64),
        row=OperandRoutes(
            np.array([0], dtype=np.int64),
            np.array([3], dtype=np.int64),
            np.array([0], dtype=np.int64),
        ),
        scalar=OperandRoutes(
            np.array([0, 0, 1], dtype=np.int64),
            np.array([0, 6, 18], dtype=np.int64),
            np.array([2, 12, 1], dtype=np.int64),
        ),
    )
    projected_routes = teacher.project_action_routes(routes)
    assert list(projected_routes.operations) == [0, 1]
    assert list(projected_routes.row.roles) == [3]
    assert list(projected_routes.scalar.roles) == [0]
    assert list(projected_routes.scalar.values) == [2]

    # 3. Critic input projection remaps known symbols/moves (preserving index 0), drops unknown moves
    #    together with their enemy_row, and strips V3-only draw_next_turn / room_event_ids.
    teacher_moves = list(teacher_meta.vocabulary["moves"])  # type: ignore[arg-type]
    student_moves = list(catalog.moves)
    known_zero_name = teacher_moves[0]
    known_nonzero_name = teacher_moves[1]
    known_zero_sid = student_moves.index(known_zero_name)
    known_nonzero_sid = student_moves.index(known_nonzero_name)
    unknown_move_names = [mv for mv in student_moves if mv not in set(teacher_moves)]
    assert len(unknown_move_names) >= 2, "Expected dropped moves in synthetic V2 teacher"
    unknown_sid_a = student_moves.index(unknown_move_names[0])
    unknown_sid_b = student_moves.index(unknown_move_names[1])
    assert int(teacher.move_map[known_zero_sid]) == 0
    assert int(teacher.move_map[known_nonzero_sid]) == 1
    assert int(teacher.move_map[unknown_sid_a]) == -1
    assert int(teacher.move_map[unknown_sid_b]) == -1

    critic_entry = CriticInputs(
        revision="rev-1",
        draw_order=CriticDrawOrder(
            card_definition_index=np.array([kept_id, dropped_id], dtype=np.uint32),
            upgrade_level=np.array([1, 0], dtype=np.uint32),
            next_turn_draw=np.array([1, 0], dtype=np.uint8),
        ),
        normal_definition_indices=np.array([kept_id, dropped_id], dtype=np.uint32),
        elite_definition_indices=np.array([dropped_id], dtype=np.uint32),
        enemy_moves=CriticEnemyMoves(
            enemy_row=np.array([0, 1, 2, 3], dtype=np.uint32),
            move_index=np.array(
                [known_zero_sid, unknown_sid_a, known_nonzero_sid, unknown_sid_b],
                dtype=np.uint32,
            ),
        ),
        unknown_rooms=CriticUnknownRooms(
            map_node_row=np.array([0], dtype=np.uint32),
            room_kind=np.array([2], dtype=np.uint8),
            event_definition_index=np.array([kept_id], dtype=np.uint32),
        ),
    )
    projected_critic = teacher.project_critic_inputs(critic_entry)
    assert projected_critic.draw_order is not None
    assert projected_critic.draw_order.card_definition_index.tolist() == [int(teacher.symbol_map[kept_id])]
    assert projected_critic.draw_order.next_turn_draw is None
    assert projected_critic.normal_definition_indices is not None
    assert projected_critic.normal_definition_indices.tolist() == [int(teacher.symbol_map[kept_id])]
    assert projected_critic.elite_definition_indices is not None
    assert projected_critic.elite_definition_indices.size == 0
    assert projected_critic.enemy_moves is not None
    assert projected_critic.enemy_moves.enemy_row.tolist() == [0, 2]
    assert projected_critic.enemy_moves.move_index.tolist() == [0, 1]
    assert [teacher_moves[idx] for idx in projected_critic.enemy_moves.move_index.tolist()] == [
        known_zero_name,
        known_nonzero_name,
    ]
    assert projected_critic.unknown_rooms is not None
    assert projected_critic.unknown_rooms.event_definition_index is None

    # All-unknown moves must filter both enemy_row and move_index to empty arrays (never fallback to 0).
    only_unknown_critic = CriticInputs(
        revision="rev-2",
        draw_order=None,
        normal_definition_indices=None,
        elite_definition_indices=None,
        enemy_moves=CriticEnemyMoves(
            enemy_row=np.array([0, 1], dtype=np.uint32),
            move_index=np.array([unknown_sid_a, unknown_sid_b], dtype=np.uint32),
        ),
        unknown_rooms=None,
    )
    projected_empty_moves = teacher.project_critic_inputs(only_unknown_critic)
    assert projected_empty_moves.enemy_moves is not None
    assert projected_empty_moves.enemy_moves.enemy_row.tolist() == []
    assert projected_empty_moves.enemy_moves.move_index.tolist() == []

    # Teacher checkpoint lacking embedded 'moves' and matching criticMoveVocabularyID must be rejected
    # even if its move count happens to equal the student's move count (no order guessing by count).
    full_moves_dir = tmp_path / "ambiguous_moves_teacher" / "checkpoints"
    full_moves_cfg = _v2_teacher_model_config()
    v2_syms = list(teacher_meta.vocabulary["symbols"])  # type: ignore[arg-type]
    v2_num = tuple(idx for idx, sym in enumerate(v2_syms, start=1) if sym.startswith("num:"))
    full_move_model = RecipePolicy(
        len(v2_syms) + 1,
        full_moves_cfg.width,
        operations=OPERATIONS,
        roles=ROLES[:6],
        compute_dtype=full_moves_cfg.precision,
        heads=full_moves_cfg.heads,
        schedule=full_moves_cfg.scene_schedule,
        critic=full_moves_cfg.critic,
        critic_move_count=len(student_moves),
        character_experts=full_moves_cfg.character_experts,
        scene_experts=None,
        scene_action_heads=False,
        noncombat_map_depth=full_moves_cfg.noncombat_map_depth,
        logit_softcap=full_moves_cfg.logit_softcap,
        numeric_symbol_ids=v2_num,
    ).to("cpu")
    ambiguous_meta = save_checkpoint(
        full_moves_dir,
        1,
        model_configuration=full_moves_cfg.to_json(),
        vocabulary={
            "recipeVocabularyID": "synthetic-v2-subset-vocab",
            "tableSize": len(v2_syms) + 1,
            "criticMoveVocabularyID": "different-move-order-hash",
            "criticMoveCount": len(student_moves),
            "symbols": v2_syms,
        },
        optimizer_configuration={"learningRate": 0.0005, "weightDecay": 0.01},
        weights=full_move_model.state_dict(),
        optimizer_state={},
        optimizer_updates=1,
        online_policy_id="ambiguous:1",
    )
    with pytest.raises(CheckpointError, match="critic move vocabulary mismatch"):
        FrozenTeacher.from_checkpoint(
            ambiguous_meta,
            student_vocabulary=student_vocab,
            student_critic_move_count=move_count,
            device="cpu",
        )

    # 4. Score real native student steps directly on frozen V2 teacher without a second simulation.
    episodes, _, _, _ = _collect_real_episodes(decision_budget=400, groups_per_round=1, group_size=2)
    assert episodes
    ep = episodes[0]
    flags = [step.has_choice for step in ep.steps]
    t_lp, root_starts, t_q = teacher.score_batch(ep.steps, flags, ep.critic_inputs)
    assert torch.isfinite(t_lp).all()
    assert len(root_starts) == sum(flags) + 1
    assert t_q is not None and t_q.shape == (len(ep.steps), 3)
    assert torch.isfinite(t_q).all() and bool(((t_q > 0.0) & (t_q < 1.0)).all())


def test_distill_loss_decreases_and_respects_head_alignment_and_q4_masking(tmp_path: Path) -> None:
    # Verify act + dual_boss mask contract directly.
    acts = np.array([0, 1, 2, 0, 2], dtype=np.int64)
    dual_boss = np.array([False, False, False, True, True], dtype=np.bool_)
    masks4 = _critic_distill_masks(acts, dual_boss, aligned_heads=4)
    assert masks4[:, 0].tolist() == [True, False, False, True, False]
    assert masks4[:, 1].tolist() == [True, True, False, True, False]
    assert masks4[:, 2].tolist() == [True, True, True, True, True]
    assert masks4[:, 3].tolist() == [False, False, False, True, True]

    ckpt_dir = tmp_path / "teacher" / "checkpoints"
    teacher_meta, _ = _build_synthetic_v2_teacher_checkpoint(ckpt_dir, completed_rounds=4, ascension=0)
    episodes, student_vocab, _, move_count = _collect_real_episodes(decision_budget=400, groups_per_round=1, group_size=2)
    assert episodes

    teacher = FrozenTeacher.from_checkpoint(
        teacher_meta,
        student_vocabulary=student_vocab,
        student_critic_move_count=move_count,
        device="cpu",
    )
    student_config = _v3_student_model_config()
    torch.manual_seed(99)
    student = recipe_policy(
        student_vocab.table_size,
        student_config,
        critic_move_count=move_count,
        device="cpu",
    )
    optimizer = make_optimizer(student, {"learningRate": 0.005, "weightDecay": 0.0, "criticLearningRateMultiplier": 2.0})

    # Verify q4 head (index 3) weights stay strictly untouched when supervised by a 3-head teacher.
    assert student.critic.readout_combat is not None and student.critic.readout_between is not None
    q4_combat_before = student.critic.readout_combat.bias[3::4].detach().clone()
    q4_between_before = student.critic.readout_between.bias[3::4].detach().clone()

    history = []
    for _ in range(5):
        m = train_distill_step(
            student,
            teacher,
            optimizer,
            episodes,
            combat_policy_share=0.65,
            training_memory_budget_bytes=512 * 1024 * 1024,
            debug_validation=True,
        )
        assert m.did_update
        assert m.aligned_critic_heads == 3
        history.append(m)

    assert history[-1].policy_kl < history[0].policy_kl
    assert history[-1].critic_bce is not None and history[0].critic_bce is not None
    assert history[-1].critic_bce < history[0].critic_bce
    assert torch.equal(student.critic.readout_combat.bias[3::4], q4_combat_before)
    assert torch.equal(student.critic.readout_between.bias[3::4], q4_between_before)


def test_readonly_checkpoint_resolution_local_and_s3(tmp_path: Path) -> None:
    storage_root = tmp_path / "storage"
    ckpt_dir = storage_root / "v2-exp" / "checkpoints"
    meta, _ = _build_synthetic_v2_teacher_checkpoint(ckpt_dir, completed_rounds=10, ascension=5, corrupt_optimizer=True)

    # 1. Direct round-N, checkpoints/, experiment dir, and local --storage experiment / round-N.
    for source, local_root in (
        (meta.directory, None),
        (ckpt_dir, None),
        (storage_root / "v2-exp", None),
        ("v2-exp", storage_root),
        ("v2-exp/round-10", storage_root),
    ):
        with open_readonly_checkpoint(source, local_root=local_root) as resolved:
            assert resolved.completed_rounds == 10
            assert resolved.curriculum_state is not None

    # 2. Fake S3 backend verifies ONLY model.pt and checkpoint.json are downloaded (never optimizer.pt).
    downloaded_keys: list[str] = []

    class FakeS3:
        def target(self, prefix: str) -> str:
            return f"s3://bucket/{prefix}"

        def list_prefixes(self, prefix: str) -> list[str]:
            assert prefix == "experiments/v2-remote/checkpoints"
            return ["round-10", "round-11"]

        def list_files(self, prefix: str) -> list[str]:
            if prefix.endswith("round-11"):
                # Incomplete round (missing checkpoint.json) must be skipped for latest-complete selection.
                return [WEIGHTS_NAME]
            return [WEIGHTS_NAME, OPTIMIZER_NAME, MANIFEST_NAME]

        def download_files(self, pairs: list[tuple[str, Path]]) -> None:
            for key, dest in pairs:
                downloaded_keys.append(key)
                name = key.rsplit("/", 1)[-1]
                assert name != OPTIMIZER_NAME, "Read-only download must never fetch optimizer.pt"
                dest.write_bytes((meta.directory / name).read_bytes())

    with open_readonly_checkpoint(
        "v2-remote", remote=FakeS3(), scratch_parent=tmp_path / "scratch",  # type: ignore[arg-type]
    ) as remote_meta:
        assert remote_meta.completed_rounds == 10
        assert (remote_meta.directory / WEIGHTS_NAME).is_file()
        assert not (remote_meta.directory / OPTIMIZER_NAME).exists()

    assert set(downloaded_keys) == {
        f"experiments/v2-remote/checkpoints/round-10/{WEIGHTS_NAME}",
        f"experiments/v2-remote/checkpoints/round-10/{MANIFEST_NAME}",
    }

    downloaded_keys.clear()
    with open_readonly_checkpoint(
        "v2-remote/round-10", remote=FakeS3(), scratch_parent=tmp_path / "scratch",  # type: ignore[arg-type]
    ) as explicit_meta:
        assert explicit_meta.completed_rounds == 10
    assert all(not key.endswith(OPTIMIZER_NAME) for key in downloaded_keys)

    with pytest.raises(CheckpointError), open_readonly_checkpoint(tmp_path / "nonexistent"):
        pass


def test_end_to_end_v2_teacher_distill_to_v3_rl_init_from_and_resume(tmp_path: Path) -> None:
    """Full end-to-end chain: V2 teacher -> 2-phase V3 distill -> V3 RL --init-from -> cross-round resume."""
    teacher_ckpts = tmp_path / "v2-teacher" / "checkpoints"
    teacher_meta, _ = _build_synthetic_v2_teacher_checkpoint(
        teacher_ckpts, completed_rounds=8, ascension=5, corrupt_optimizer=True,
    )

    v3_model_cfg = _v3_student_model_config()
    distill_cfg = TrainingConfig.from_json({
        "rounds": 2,
        "groupsPerRound": 2,
        "groupSize": 2,
        "rolloutConcurrency": 2,
        "rolloutBatchSize": 2,
        "trainingSeed": 20261227,
        "checkpointEveryRounds": 1,
        "checkpointArchiveEveryRounds": 0,
        "learningRate": 0.002,
        "criticLearningRateMultiplier": 1.5,
        "differenceGradCap": 0.0,
        "rolloutCharacters": list(_CHARACTERS),
        "curriculum": {
            "maxAscension": 10,
            "promotionWinRate": 0.5,
            "consecutivePasses": 2,
            "frontierMinFraction": 0.5,
            "retentionFraction": 0.25,
            "roleExplorationFraction": 0.25,
        },
        "engine": {
            "fork": str(_FORK),
            "character": "Ironclad",
            "ascension": 0,
            "decisionBudget": 400,
            "timeoutSeconds": 60,
        },
        "evaluation": {
            "everyRounds": 2,
            "greedy": True,
            "seeds": {"prefix": "DISTILLE2E", "count": 2},
        },
    })

    # Phase A: Run real 2-round distillation (Round 1 = teacher_rollout, Round 2 = student_dagger).
    distill_exp = tmp_path / "v3-distill-exp"
    distill_events: list[JSONValue] = []
    asyncio.run(distill_configured_online(
        v3_model_cfg,
        distill_cfg,
        distill_exp,
        teacher=teacher_meta,
        teacher_source="synthetic-v2-teacher/round-8",
        teacher_rollout_rounds=1,
        emit=distill_events.append,
        run_id="distill-e2e-1",
        mode="distill",
    ))

    started_events = [e for e in distill_events if isinstance(e, dict) and e.get("type") == "rloo_started"]
    assert len(started_events) == 1
    started = started_events[0]
    assert started["mode"] == "distill"
    assert started["teacher_source"] == "synthetic-v2-teacher/round-8"
    assert started["teacher_round"] == 8
    assert started["teacher_rollout_rounds"] == 1
    assert started["distill_aligned_critic_heads"] == 3
    assert started["scene_action_heads"] is True
    assert started["critic_act_boss_heads"] == 4
    assert started["critic_domain_readouts"] is True

    committed = [e for e in distill_events if isinstance(e, dict) and e.get("type") == "rloo_round_committed"]
    assert [e["round"] for e in committed] == [1, 2]
    s1 = committed[0]["summary"]
    s2 = committed[1]["summary"]
    assert isinstance(s1, dict) and isinstance(s2, dict)
    assert s1["distill_phase"] == "teacher_rollout"
    assert s2["distill_phase"] == "student_dagger"
    assert s1["did_update"] is True and s2["did_update"] is True
    assert isinstance(s1["distill_policy_kl"], float) and s1["distill_policy_kl"] >= 0.0
    assert isinstance(s2["distill_policy_kl"], float) and s2["distill_policy_kl"] >= 0.0
    assert isinstance(s1["distill_critic_bce"], float) and s1["distill_critic_bce"] >= 0.0
    assert isinstance(s2["distill_critic_bce"], float) and s2["distill_critic_bce"] >= 0.0

    eval_events = [e for e in distill_events if isinstance(e, dict) and e.get("type") == "rloo_evaluation"]
    assert len(eval_events) == len(_CHARACTERS)
    completed_events = [e for e in distill_events if isinstance(e, dict) and e.get("type") == "rloo_completed"]
    assert len(completed_events) == 1 and completed_events[0]["round"] == 2

    # Inspect published V3 distilled checkpoint: must inherit A5 curriculum and V3 model configuration.
    distilled_meta = read_checkpoint_metadata(distill_exp / "checkpoints", 2)
    assert distilled_meta.model_configuration == v3_model_cfg.to_json()
    assert distilled_meta.curriculum_state is not None
    distilled_curriculum = CurriculumState.from_json(distill_cfg, distilled_meta.curriculum_state)
    assert all(target.ascension == 5 for target in distilled_curriculum.evaluation_targets())

    # Phase B: Launch independent V3 RL experiment via --init-from with adaptive LR, dynamic entropy, and adaptive GAE.
    rl_fields: JSONObject = {
        "rounds": 1,
        "groupsPerRound": 2,
        "groupSize": 2,
        "rolloutConcurrency": 2,
        "rolloutBatchSize": 2,
        "trainingSeed": 20261228,
        "checkpointEveryRounds": 1,
        "checkpointArchiveEveryRounds": 0,
        "learningRate": 0.0006,
        "adaptiveLr": True,
        "ppoEpochs": 2,
        "targetKl": 0.05,
        "combatPolicyShare": 0.65,
        "combatTerminalMix": 0.15,
        "pureVictory": False,
        "differenceGradCap": 0.0,
        "criticLambda": None,
        "combatLambda": None,
        "adaptiveEntropy": {
            "combatTarget": [0.40, 0.22],
            "betweenCombatTarget": [0.35, 0.20],
        },
        "rolloutCharacters": list(_CHARACTERS),
        "curriculum": {
            "maxAscension": 10,
            "promotionWinRate": 0.5,
            "consecutivePasses": 2,
            "frontierMinFraction": 0.5,
            "retentionFraction": 0.25,
            "roleExplorationFraction": 0.25,
        },
        "engine": {
            "fork": str(_FORK),
            "character": "Ironclad",
            "ascension": 0,
            "decisionBudget": 400,
            "timeoutSeconds": 60,
        },
        "evaluation": {
            "everyRounds": 1,
            "greedy": True,
            "seeds": {"prefix": "RLINIT", "count": 2},
        },
    }
    rl_cfg_r1 = TrainingConfig.from_json(rl_fields)
    rl_exp = tmp_path / "v3-rl-exp"
    rl_events: list[JSONValue] = []
    asyncio.run(train_configured_online(
        v3_model_cfg,
        rl_cfg_r1,
        rl_exp,
        emit=rl_events.append,
        init_from=distilled_meta,
        init_from_source="v3-distill-exp/round-2",
        run_id="rl-init-1",
        mode="train",
    ))

    rl_started = next(e for e in rl_events if isinstance(e, dict) and e.get("type") == "rloo_started")
    assert rl_started["completed_rounds"] == 0
    assert rl_started["optimizer_updates"] == 0
    assert rl_started["init_from"] == "v3-distill-exp/round-2"
    assert rl_started["scene_action_heads"] is True
    assert rl_started["critic_act_boss_heads"] == 4
    assert rl_started["critic_domain_readouts"] is True
    assert rl_started["pure_victory"] is False
    assert isinstance(rl_started["adaptive_lr"], dict)

    rl_r1_commit = next(e for e in rl_events if isinstance(e, dict) and e.get("type") == "rloo_round_committed")
    assert rl_r1_commit["round"] == 1
    rl_r1_summary = rl_r1_commit["summary"]
    assert isinstance(rl_r1_summary, dict)
    assert "lr_scale" in rl_r1_summary and "lr_cap" in rl_r1_summary and "desired_kl" in rl_r1_summary
    assert rl_r1_summary["combat_entropy_target"] == pytest.approx(0.40)
    assert rl_r1_summary["between_combat_entropy_target"] == pytest.approx(0.35)

    r1_meta = read_checkpoint_metadata(rl_exp / "checkpoints", 1)
    assert r1_meta.adaptive_lr_state is not None
    assert r1_meta.adaptive_entropy_state is not None
    assert r1_meta.adaptive_schedule_state is not None
    assert r1_meta.curriculum_state is not None
    r1_curriculum = CurriculumState.from_json(rl_cfg_r1, r1_meta.curriculum_state)
    assert all(target.ascension == 5 for target in r1_curriculum.evaluation_targets())

    # Phase C: Resume the V3 RL experiment for round 2 and verify seamless state continuation.
    rl_cfg_r2 = TrainingConfig.from_json({**rl_fields, "rounds": 2})
    resume_events: list[JSONValue] = []
    asyncio.run(train_configured_online(
        v3_model_cfg,
        rl_cfg_r2,
        rl_exp,
        emit=resume_events.append,
        restored=r1_meta,
        run_id="rl-resume-2",
        mode="resume",
    ))
    resume_started = next(e for e in resume_events if isinstance(e, dict) and e.get("type") == "rloo_started")
    assert resume_started["completed_rounds"] == 1
    assert resume_started["optimizer_updates"] == r1_meta.optimizer_updates
    r2_meta = read_checkpoint_metadata(rl_exp / "checkpoints", 2)
    assert r2_meta.completed_rounds == 2
    assert r2_meta.adaptive_lr_state is not None
    assert r2_meta.curriculum_state is not None
    assert (rl_exp / "checkpoints" / "round-2" / "checkpoint.json").is_file()
    raw_manifest = json.loads((rl_exp / "checkpoints" / "round-2" / "checkpoint.json").read_text())
    assert "adaptiveLrState" in raw_manifest


def test_inherit_curriculum_clears_eval_history_observations_and_role_counters(tmp_path: Path) -> None:
    from autospire.training.online_runtime import _inherit_curriculum

    cfg = TrainingConfig.from_json({
        "rounds": 4,
        "groupsPerRound": 2,
        "groupSize": 2,
        "trainingSeed": 1,
        "learningRate": 0.0005,
        "rolloutCharacters": ["Ironclad", "Silent"],
        "curriculum": {
            "maxAscension": 10,
            "promotionWinRate": 0.5,
            "consecutivePasses": 2,
            "frontierMinFraction": 0.5,
            "retentionFraction": 0.25,
            "roleExplorationFraction": 0.25,
        },
        "engine": {"fork": str(_FORK), "character": "Ironclad", "ascension": 0, "decisionBudget": 400, "timeoutSeconds": 60},
        "evaluation": {"everyRounds": 2, "greedy": True, "seeds": {"prefix": "CURR", "count": 2}},
    })
    source = CheckpointMetadata(
        directory=tmp_path / "round-8192",
        completed_rounds=8192,
        model_configuration={},
        vocabulary={},
        optimizer_configuration={},
        optimizer_updates=8192,
        curriculum_state={
            "progress": {
                "Ironclad": {"ascension": 9, "evalHistory": [[140, 256]]},
                "Silent": {"ascension": 8, "evalHistory": [[130, 256]]},
            },
            "observations": {
                "Ironclad": {"9": [[1, 1], [1, 0]]},
                "Silent": {"8": [[1, 1]]},
            },
            "roleSampling": {
                "Ironclad": {"assignedGroups": 5000, "lastGroup": 9999, "decisionHistory": {"9": [420.0]}},
                "Silent": {"assignedGroups": 4999, "lastGroup": 9998, "decisionHistory": {"8": [380.0]}},
            },
            "previewVisits": {"Ironclad": 40, "Silent": 12},
        },
    )

    inherited = _inherit_curriculum(source, cfg)
    data = inherited.to_json()
    assert data["progress"] == {
        "Ironclad": {"ascension": 9, "evalHistory": []},
        "Silent": {"ascension": 8, "evalHistory": []},
    }
    assert data["observations"] == {"Ironclad": {}, "Silent": {}}
    rs = data["roleSampling"]
    assert isinstance(rs, dict)
    assert rs["Ironclad"] == {"assignedGroups": 0, "lastGroup": 0, "decisionHistory": {}}
    assert rs["Silent"] == {"assignedGroups": 0, "lastGroup": 0, "decisionHistory": {}}


def test_resume_cli_rejects_distillation_checkpoint(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    from autospire.cli import main as cli_main
    from autospire.training.checkpoint import save_checkpoint
    from autospire.training.checkpoint_store import save_configuration

    storage_root = tmp_path / "storage"
    exp_dir = storage_root / "my-distill"
    ckpts = exp_dir / "checkpoints"
    model_cfg = {"width": 32, "heads": 2, "sceneLayers": "[A]"}
    train_cfg = {
        "rounds": 4,
        "groupsPerRound": 2,
        "groupSize": 2,
        "engine": {"fork": str(_FORK), "character": "Ironclad", "ascension": 0, "decisionBudget": 400, "timeoutSeconds": 60},
    }
    save_configuration(ckpts, model_cfg, train_cfg)
    save_checkpoint(
        ckpts,
        2,
        model_configuration=model_cfg,
        vocabulary={"id": "v", "symbols": ["a"], "operations": ["END_TURN"], "roles": ["source"]},
        optimizer_configuration={"learning_rate": 1e-3},
        weights={"w": torch.zeros(1)},
        optimizer_state={"optimizer.step": torch.tensor(2, dtype=torch.int64)},
        optimizer_updates=2,
        online_policy_id="p:2",
        experiment_kind="distill",
    )
    rc = cli_main(["resume", "my-distill", "--storage", str(storage_root)])
    assert rc == 1
    assert "Cannot resume a distillation experiment" in capsys.readouterr().err


def test_distill_memory_budget_boundaries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Distillation strictly enforces training_memory_budget_bytes: exact fit / -1 byte / 1 MiB infeasible."""
    from autospire.representation.planning import add_critic_columns
    from autospire.training._support import memory_active

    ckpt_dir = tmp_path / "teacher" / "checkpoints"
    teacher_meta, _ = _build_synthetic_v2_teacher_checkpoint(ckpt_dir, completed_rounds=4, ascension=0)
    episodes, student_vocab, _, move_count = _collect_real_episodes(decision_budget=250, groups_per_round=1, group_size=2)
    assert episodes
    single_ep = [DistillEpisode(
        steps=episodes[0].steps[:4],
        critic_inputs=None if episodes[0].critic_inputs is None else episodes[0].critic_inputs[:4],
        critic_credit=None if episodes[0].critic_credit is None else episodes[0].critic_credit[:4],
        character=episodes[0].character,
        ascension=episodes[0].ascension,
    )]

    teacher = FrozenTeacher.from_checkpoint(
        teacher_meta,
        student_vocabulary=student_vocab,
        student_critic_move_count=move_count,
        device="cpu",
    )
    student_config = _v3_student_model_config()
    torch.manual_seed(77)
    student = recipe_policy(
        student_vocab.table_size,
        student_config,
        critic_move_count=move_count,
        device="cpu",
    )
    optimizer = make_optimizer(student, {"learningRate": 0.002, "weightDecay": 0.0})

    # Compute the exact minimum single-step peak required by the planner.
    steps = single_ep[0].steps
    choices = np.asarray([s.has_choice for s in steps], dtype=np.bool_)
    covered = np.zeros(len(steps), dtype=np.bool_)
    has_critic = np.full(len(steps), single_ep[0].critic_inputs is not None, dtype=np.bool_)
    gradients_bytes = 4 * sum(p.numel() for p in student.parameters() if p.requires_grad)
    memory = student.training_memory(memory_active(), gradients_bytes)
    shapes = student.training_memory_columns([s.planning for s in steps], choices, covered)
    if single_ep[0].critic_inputs is not None:
        private_counts = []
        for step, item in zip(steps, single_ep[0].critic_inputs, strict=True):
            native = step.scene._native
            hidden_count = native._raw.critic_hidden_map_count if native is not None else 0
            private_counts.append(item.planning(hidden_map_count=hidden_count))
        add_critic_columns(shapes, private_counts, has_critic, has_critic & ~choices)
    active_idx = np.flatnonzero(choices | has_critic)
    min_required = int(
        memory.step_base + np.ceil(memory._joint_workspace(shapes.take(active_idx, axis=1))).astype(np.int64).max()
    )
    assert min_required > 1 * 1024 * 1024

    score_calls = 0
    real_score = teacher.score_batch

    def _spy_score(*args: Any, **kwargs: Any) -> Any:
        nonlocal score_calls
        score_calls += 1
        return real_score(*args, **kwargs)

    monkeypatch.setattr(teacher, "score_batch", _spy_score)

    # 1. Single-step infeasible (1 MiB): must fail before entering forward and report budget + minimum.
    with pytest.raises(RLOOError) as exc_low:
        train_distill_step(
            student, teacher, optimizer, single_ep,
            training_memory_budget_bytes=1 * 1024 * 1024,
        )
    assert str(1 * 1024 * 1024) in str(exc_low.value)
    assert str(min_required) in str(exc_low.value)
    assert score_calls == 0

    # 2. One byte short of minimum single-step peak: must fail before entering forward.
    with pytest.raises(RLOOError) as exc_minus_one:
        train_distill_step(
            student, teacher, optimizer, single_ep,
            training_memory_budget_bytes=min_required - 1,
        )
    assert str(min_required - 1) in str(exc_minus_one.value)
    assert str(min_required) in str(exc_minus_one.value)
    assert score_calls == 0

    # 3. Exact fit: succeeds cleanly.
    metrics = train_distill_step(
        student, teacher, optimizer, single_ep,
        training_memory_budget_bytes=min_required,
        debug_validation=True,
    )
    assert metrics.did_update is True
    assert metrics.device_batch_count >= 1
    assert score_calls == metrics.device_batch_count


def test_a10_distill_masks_and_isolates_q3_and_q4_for_three_head_teacher(tmp_path: Path) -> None:
    """When a 3-head teacher supervises a 4-head student on A10 (dual_boss=True), mask both q3 and q4."""
    acts = np.array([0, 1, 2, 0, 1, 2, 3], dtype=np.int64)
    dual_boss = np.array([False, False, False, True, True, True, True], dtype=np.bool_)

    # 3-head teacher + 4-head student: A0-A9 aligns q1/q2/q3; A10 aligns ONLY q1/q2 (q3 masked!).
    masks3 = _critic_distill_masks(acts, dual_boss, aligned_heads=3)
    assert masks3[:, 0].tolist() == [True, False, False, True, False, False, False]
    assert masks3[:, 1].tolist() == [True, True, False, True, True, False, False]
    assert masks3[:, 2].tolist() == [True, True, True, False, False, False, False]

    # 4-head teacher + 4-head student: A10 keeps full 4-head alignment (q3 = first boss, q4 = second boss).
    masks4 = _critic_distill_masks(acts, dual_boss, aligned_heads=4)
    assert masks4[:, 2].tolist() == [True, True, True, True, True, True, False]
    assert masks4[:, 3].tolist() == [False, False, False, True, True, True, True]

    # End-to-end gradient isolation on real episodes tagged as A10 (ascension=10 -> dual_boss=True).
    ckpt_dir = tmp_path / "teacher" / "checkpoints"
    teacher_meta, _ = _build_synthetic_v2_teacher_checkpoint(ckpt_dir, completed_rounds=4, ascension=5)
    episodes, student_vocab, _, move_count = _collect_real_episodes(decision_budget=300, groups_per_round=1, group_size=2)
    assert episodes
    a10_episodes = [
        DistillEpisode(
            steps=ep.steps,
            critic_inputs=ep.critic_inputs,
            critic_credit=ep.critic_credit,
            character=ep.character,
            ascension=10,
        )
        for ep in episodes
    ]

    teacher = FrozenTeacher.from_checkpoint(
        teacher_meta,
        student_vocabulary=student_vocab,
        student_critic_move_count=move_count,
        device="cpu",
    )
    student_config = _v3_student_model_config()
    torch.manual_seed(101)
    student = recipe_policy(
        student_vocab.table_size,
        student_config,
        critic_move_count=move_count,
        device="cpu",
    )
    optimizer = make_optimizer(student, {"learningRate": 0.005, "weightDecay": 0.0, "criticLearningRateMultiplier": 2.0})

    assert student.critic.readout_combat is not None and student.critic.readout_between is not None
    combat_w_before = student.critic.readout_combat.weight.detach().clone()
    combat_b_before = student.critic.readout_combat.bias.detach().clone()
    between_w_before = student.critic.readout_between.weight.detach().clone()
    between_b_before = student.critic.readout_between.bias.detach().clone()

    metrics = train_distill_step(
        student,
        teacher,
        optimizer,
        a10_episodes,
        combat_policy_share=0.65,
        training_memory_budget_bytes=512 * 1024 * 1024,
        debug_validation=True,
    )
    assert metrics.did_update is True
    assert metrics.aligned_critic_heads == 3
    assert metrics.critic_bce is not None and metrics.critic_bce > 0.0

    # q1 and q2 MUST update (proving critic supervision ran on A10).
    q12_changed = (
        not torch.equal(student.critic.readout_combat.bias[0::4], combat_b_before[0::4])
        or not torch.equal(student.critic.readout_between.bias[0::4], between_b_before[0::4])
        or not torch.equal(student.critic.readout_combat.bias[1::4], combat_b_before[1::4])
        or not torch.equal(student.critic.readout_between.bias[1::4], between_b_before[1::4])
    )
    assert q12_changed

    # q3 (index 2::4) AND q4 (index 3::4) MUST remain strictly untouched (zero cross-event supervision).
    for head_idx in (2, 3):
        assert torch.equal(student.critic.readout_combat.weight[head_idx::4], combat_w_before[head_idx::4])
        assert torch.equal(student.critic.readout_combat.bias[head_idx::4], combat_b_before[head_idx::4])
        assert torch.equal(student.critic.readout_between.weight[head_idx::4], between_w_before[head_idx::4])
        assert torch.equal(student.critic.readout_between.bias[head_idx::4], between_b_before[head_idx::4])


def test_distill_interrupt_atomic_commit_during_second_step_update(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancelling while round-2 train_distill_step has stepped weights must commit round 2 atomically."""
    import autospire.training.distill as distill_mod

    teacher_ckpts = tmp_path / "v2-teacher" / "checkpoints"
    teacher_meta, _ = _build_synthetic_v2_teacher_checkpoint(
        teacher_ckpts, completed_rounds=8, ascension=5, corrupt_optimizer=True,
    )
    v3_model_cfg = _v3_student_model_config()
    distill_cfg = TrainingConfig.from_json({
        "rounds": 4,
        "groupsPerRound": 1,
        "groupSize": 2,
        "rolloutConcurrency": 2,
        "rolloutBatchSize": 2,
        "trainingSeed": 20261229,
        "checkpointEveryRounds": 32,
        "checkpointArchiveEveryRounds": 0,
        "learningRate": 0.002,
        "criticLearningRateMultiplier": 1.5,
        "differenceGradCap": 0.0,
        "rolloutCharacters": list(_CHARACTERS),
        "curriculum": {
            "maxAscension": 9,
            "promotionWinRate": 0.5,
            "consecutivePasses": 2,
            "frontierMinFraction": 0.5,
            "retentionFraction": 0.25,
            "roleExplorationFraction": 0.25,
        },
        "engine": {
            "fork": str(_FORK),
            "character": "Ironclad",
            "ascension": 0,
            "decisionBudget": 300,
            "timeoutSeconds": 60,
        },
        "evaluation": {
            "everyRounds": 32,
            "greedy": True,
            "seeds": {"prefix": "DISTILLINT", "count": 2},
        },
    })

    real_step = distill_mod.train_distill_step
    step_count = 0
    step2_updated = threading.Event()
    cancel_issued = threading.Event()
    round2_weights: dict[str, torch.Tensor] = {}

    def _barrier_step(*args: Any, **kwargs: Any) -> Any:
        nonlocal step_count
        metrics = real_step(*args, **kwargs)
        step_count += 1
        if step_count == 2:
            student_model = args[0]
            round2_weights.update({k: v.detach().cpu().clone() for k, v in student_model.state_dict().items()})
            step2_updated.set()
            assert cancel_issued.wait(timeout=15.0), "Timed out waiting for cancellation signal"
        return metrics

    monkeypatch.setattr(distill_mod, "train_distill_step", _barrier_step)

    distill_exp = tmp_path / "distill-interrupt"
    events: list[JSONValue] = []

    async def _run_and_cancel() -> None:
        task = asyncio.create_task(distill_configured_online(
            v3_model_cfg,
            distill_cfg,
            distill_exp,
            teacher=teacher_meta,
            teacher_rollout_rounds=1,
            emit=events.append,
        ))
        assert await asyncio.to_thread(step2_updated.wait, 60.0), "Timed out waiting for step 2 update"
        task.cancel()
        cancel_issued.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(_run_and_cancel())

    assert step_count == 2
    assert round2_weights

    # Both rounds 1 and 2 must be committed cleanly before interrupt checkpoint publication.
    committed = [e for e in events if isinstance(e, dict) and e.get("type") == "rloo_round_committed"]
    assert [e["round"] for e in committed] == [1, 2]

    loaded = load_latest_checkpoint(distill_exp / "checkpoints", model_configuration=v3_model_cfg.to_json())
    assert loaded is not None
    assert loaded.metadata.completed_rounds == 2
    assert loaded.metadata.optimizer_updates == 2
    assert int(loaded.optimizer_state["optimizer.step"].item()) == 2
    assert loaded.metadata.online_policy_id is not None and loaded.metadata.online_policy_id.endswith(":2")

    # Saved model weights must match round 2 exactly (never round 2 weights stamped as round 1).
    assert set(loaded.weights) == set(round2_weights)
    for key, expected in round2_weights.items():
        assert torch.equal(loaded.weights[key].cpu(), expected), f"Weight mismatch for {key}"

    # Saved curriculum must reflect round 2 (2 assigned groups total, lastGroup == 2, not round 1's 1).
    assert loaded.metadata.curriculum_state is not None
    raw_role_sampling = loaded.metadata.curriculum_state.get("roleSampling")
    assert isinstance(raw_role_sampling, dict)
    total_assigned = sum(
        int(entry["assignedGroups"])
        for entry in raw_role_sampling.values()
        if isinstance(entry, dict)
    )
    max_last_group = max(
        int(entry["lastGroup"])
        for entry in raw_role_sampling.values()
        if isinstance(entry, dict)
    )
    assert total_assigned == 2
    assert max_last_group == 2

    # Complementary window: cancelling during round-2 collection (before step 2 update starts)
    # must preserve round-1 manifest, optimizer.step, weights, and curriculum cleanly.
    monkeypatch.setattr(distill_mod, "train_distill_step", real_step)
    distill_exp_collect = tmp_path / "distill-interrupt-collect"
    collect_events: list[JSONValue] = []
    round1_weights: dict[str, torch.Tensor] = {}

    def _record_r1_step(*args: Any, **kwargs: Any) -> Any:
        metrics = real_step(*args, **kwargs)
        if not round1_weights:
            round1_weights.update({k: v.detach().cpu().clone() for k, v in args[0].state_dict().items()})
        return metrics

    monkeypatch.setattr(distill_mod, "train_distill_step", _record_r1_step)

    async def _run_and_cancel_in_r2_collect() -> None:
        task_holder: list[asyncio.Task[None]] = []

        def _on_event(ev: JSONValue) -> None:
            collect_events.append(ev)
            if isinstance(ev, dict) and ev.get("type") == "rloo_round_started" and ev.get("round") == 2:
                task_holder[0].cancel()

        task = asyncio.create_task(distill_configured_online(
            v3_model_cfg,
            distill_cfg,
            distill_exp_collect,
            teacher=teacher_meta,
            teacher_rollout_rounds=1,
            emit=_on_event,
        ))
        task_holder.append(task)
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(_run_and_cancel_in_r2_collect())

    loaded_r1 = load_latest_checkpoint(
        distill_exp_collect / "checkpoints", model_configuration=v3_model_cfg.to_json(),
    )
    assert loaded_r1 is not None
    assert loaded_r1.metadata.completed_rounds == 1
    assert loaded_r1.metadata.optimizer_updates == 1
    assert int(loaded_r1.optimizer_state["optimizer.step"].item()) == 1
    for key, expected in round1_weights.items():
        assert torch.equal(loaded_r1.weights[key].cpu(), expected), f"Round-1 weight mismatch for {key}"
    assert loaded_r1.metadata.curriculum_state is not None
    r1_role_sampling = loaded_r1.metadata.curriculum_state.get("roleSampling")
    assert isinstance(r1_role_sampling, dict)
    assert sum(int(e["assignedGroups"]) for e in r1_role_sampling.values() if isinstance(e, dict)) == 1


def test_distill_heldout_kl_bce_converges_across_teacher_and_dagger_phases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Measure KL/BCE on the same held-out subset of collected frames before/after Phase 1 and Phase 2."""
    import torch.nn.functional as F

    import autospire.training.distill as distill_mod
    from autospire.training.distill import _compute_critic_head_scales, _plan_distill_batches, _student_distill_forward
    from kernels.torch_device import to_device

    ckpt_dir = tmp_path / "v2-teacher" / "checkpoints"
    teacher_meta, _ = _build_synthetic_v2_teacher_checkpoint(
        ckpt_dir, completed_rounds=8, ascension=0, corrupt_optimizer=True,
    )

    @torch.inference_mode()
    def _eval_heldout(
        student_model: RecipePolicy,
        frozen_teacher: FrozenTeacher,
        heldout_episodes: list[DistillEpisode],
    ) -> tuple[float, float]:
        aligned_heads = min(frozen_teacher.act_boss_heads, student_model.critic.act_boss_heads)
        mask_q3 = frozen_teacher.act_boss_heads != student_model.critic.act_boss_heads
        batches, (combat_c, between_c), _, _ = _plan_distill_batches(
            student_model, heldout_episodes, budget_bytes=512 * 1024 * 1024,
        )
        c_scale = 0.65 / combat_c if (combat_c > 0 and between_c > 0) else (1.0 / combat_c if combat_c > 0 else 0.0)
        b_scale = 0.35 / between_c if (combat_c > 0 and between_c > 0) else (1.0 / between_c if between_c > 0 else 0.0)
        head_scales = _compute_critic_head_scales(batches, aligned_heads, mask_dual_boss_q3=mask_q3)
        kl_total = 0.0
        bce_total = 0.0
        device = student_model.device
        for batch in batches:
            t_lp, _, t_q = frozen_teacher.score_batch(batch.steps, batch.policy_flags, batch.critic_inputs)
            prepared = student_model.prepare_training_batch(batch.requests, critic_inputs=batch.critic_inputs)
            scores, c_logits = _student_distill_forward(student_model, prepared, critic_trunk_grad_scale=0.5)
            if scores is not None and prepared.actions is not None:
                s_lp = scores.log_probs.float()
                t_probs = torch.exp(t_lp)
                kl_terms = torch.where(t_probs > 0.0, t_probs * (t_lp - s_lp), torch.zeros_like(s_lp))
                n_pol = len(prepared.actions.root_starts) - 1
                owners = to_device(prepared.actions.root_owners, device, dtype=torch.long)
                kl_dec = torch.zeros((n_pol,), dtype=torch.float32, device=device)
                kl_dec.index_add_(0, owners, kl_terms)
                pol_c = to_device(batch.in_combat[np.asarray(batch.policy_flags, dtype=np.bool_)].astype(np.float32), device)
                scales = pol_c * c_scale + (1.0 - pol_c) * b_scale
                kl_total += float((kl_dec * scales).sum().item())
            if batch.critic_inputs is not None and c_logits is not None and t_q is not None:
                masks = to_device(
                    _critic_distill_masks(batch.acts, batch.dual_boss, aligned_heads, mask_dual_boss_q3=mask_q3).astype(np.float32),
                    device,
                )
                c_mask = to_device(batch.in_combat.astype(np.float32), device)
                b_mask = 1.0 - c_mask
                bce = F.binary_cross_entropy_with_logits(
                    c_logits.float()[:, :aligned_heads],
                    t_q[:, :aligned_heads].clamp(1e-6, 1.0 - 1e-6),
                    reduction="none",
                ) * masks
                for h in range(aligned_heads):
                    sc_c, sc_b = head_scales[h]
                    if sc_c > 0.0 or sc_b > 0.0:
                        bce_total += float((sc_c * (c_mask * bce[:, h]).sum() + sc_b * (b_mask * bce[:, h]).sum()).item())
        return kl_total, bce_total

    real_step = distill_mod.train_distill_step
    heldout: list[DistillEpisode] = []
    stage_scores: dict[str, tuple[float, float]] = {}
    step_idx = 0

    def _observing_step(
        student_model: RecipePolicy,
        frozen_teacher: FrozenTeacher,
        opt: Any,
        eps: Any,
        **kwargs: Any,
    ) -> Any:
        nonlocal step_idx
        step_idx += 1
        train_eps = list(eps)
        if step_idx == 1:
            assert len(train_eps) >= 2
            heldout.append(train_eps.pop(0))
            stage_scores["init"] = _eval_heldout(student_model, frozen_teacher, heldout)
        metrics = real_step(student_model, frozen_teacher, opt, train_eps, **kwargs)
        if step_idx == 2:
            stage_scores["after_phase1"] = _eval_heldout(student_model, frozen_teacher, heldout)
        elif step_idx == 4:
            stage_scores["after_phase2"] = _eval_heldout(student_model, frozen_teacher, heldout)
        return metrics

    monkeypatch.setattr(distill_mod, "train_distill_step", _observing_step)

    v3_model_cfg = _v3_student_model_config()
    distill_cfg = TrainingConfig.from_json({
        "rounds": 4,
        "groupsPerRound": 2,
        "groupSize": 2,
        "rolloutConcurrency": 2,
        "rolloutBatchSize": 2,
        "trainingSeed": 20261230,
        "checkpointEveryRounds": 4,
        "checkpointArchiveEveryRounds": 0,
        "learningRate": 0.003,
        "criticLearningRateMultiplier": 2.0,
        "differenceGradCap": 0.0,
        "rolloutCharacters": list(_CHARACTERS),
        "engine": {
            "fork": str(_FORK),
            "character": "Ironclad",
            "ascension": 0,
            "decisionBudget": 250,
            "timeoutSeconds": 60,
        },
    })
    distill_exp = tmp_path / "distill-heldout"
    events: list[JSONValue] = []
    asyncio.run(distill_configured_online(
        v3_model_cfg,
        distill_cfg,
        distill_exp,
        teacher=teacher_meta,
        teacher_rollout_rounds=2,
        emit=events.append,
    ))

    committed = [e for e in events if isinstance(e, dict) and e.get("type") == "rloo_round_committed"]
    assert [e["summary"]["distill_phase"] for e in committed] == [  # type: ignore[index]
        "teacher_rollout", "teacher_rollout", "student_dagger", "student_dagger",
    ]
    assert set(stage_scores) == {"init", "after_phase1", "after_phase2"}
    kl_init, bce_init = stage_scores["init"]
    kl_p1, bce_p1 = stage_scores["after_phase1"]
    kl_p2, bce_p2 = stage_scores["after_phase2"]

    # Held-out KL and BCE drop across Phase 1 (teacher rollout) and stay converged / improve further in Phase 2 (DAgger).
    assert kl_p1 < kl_init
    assert bce_p1 < bce_init
    assert kl_p2 < kl_p1
    assert bce_p2 < bce_p1


def test_distill_rejects_three_head_student_model(tmp_path: Path) -> None:
    """3-head models are retired for distillation students while remaining valid as frozen V2 teachers."""
    teacher_ckpts = tmp_path / "v2-teacher" / "checkpoints"
    teacher_meta, _ = _build_synthetic_v2_teacher_checkpoint(teacher_ckpts, completed_rounds=4, ascension=0)
    three_head_student_cfg = _v2_teacher_model_config()
    distill_cfg = TrainingConfig.from_json({
        "rounds": 1,
        "groupsPerRound": 1,
        "groupSize": 2,
        "trainingSeed": 7,
        "learningRate": 0.001,
        "differenceGradCap": 0.0,
        "rolloutCharacters": list(_CHARACTERS),
        "engine": {
            "fork": str(_FORK),
            "character": "Ironclad",
            "ascension": 0,
            "decisionBudget": 200,
            "timeoutSeconds": 60,
        },
    })
    with pytest.raises(ValueError, match="3-head Critic models are retired"):
        asyncio.run(distill_configured_online(
            three_head_student_cfg,
            distill_cfg,
            tmp_path / "rejected-distill",
            teacher=teacher_meta,
            teacher_rollout_rounds=1,
            emit=lambda _: None,
        ))


def test_checkpoint_receipts_allow_unchanged_first_char_during_multichar_reeval(tmp_path: Path) -> None:
    """Same-round multi-char re-eval interrupted after an unchanged 1st char must still persist receipts."""
    receipts: JSONObject = {
        "CHARACTER.IRONCLAD": {
            "status": "completed",
            "policy_id": "p:1",
            "round": 1,
            "character": "CHARACTER.IRONCLAD",
            "target_ascension": 0,
            "attempts": 4,
            "verified_terminal_runs": 4,
            "wins": 2,
        },
    }
    meta = save_checkpoint(
        tmp_path / "ckpts",
        1,
        model_configuration={"width": 16},
        vocabulary={"id": "v", "symbols": ["a"], "operations": ["END_TURN"], "roles": ["source"]},
        optimizer_configuration={"learning_rate": 1e-3},
        weights={"w": torch.zeros(1)},
        optimizer_state={"optimizer.step": torch.tensor(1, dtype=torch.int64)},
        optimizer_updates=1,
        online_policy_id="p:1",
        evaluated_round=1,
        evaluated_openings=(("CHARACTER.IRONCLAD", 0), ("CHARACTER.SILENT", 0)),
        evaluation_receipts=receipts,
    )
    assert meta.evaluation_receipts is not None
    assert "CHARACTER.IRONCLAD" in meta.evaluation_receipts
