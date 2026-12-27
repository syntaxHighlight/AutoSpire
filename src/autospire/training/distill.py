"""Online cross-vocabulary teacher-to-student distillation (Teacher rollout -> DAgger)."""

from __future__ import annotations

import asyncio
import gc
import json
import threading
from collections import Counter, deque
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import AbstractContextManager, nullcontext, suppress
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from math import isfinite
from pathlib import Path
from time import perf_counter
from typing import Any, cast
from uuid import uuid4

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray

from autospire.config import ModelConfig, TrainingConfig, read_config
from autospire.critic_inputs import CriticDrawOrder, CriticEnemyMoves, CriticInputs, CriticUnknownRooms
from autospire.engine import EngineOptions, critic_move_vocabulary
from autospire.engine.native_frame import _OPERATIONS as _NATIVE_OPS
from autospire.engine.native_frame import _ROLES as _NATIVE_ROLES
from autospire.engine.training_vocabulary import (
    checkpoint_vocabulary_metadata,
    numeric_symbol_ids,
    vocabulary_symbols,
)
from autospire.host_workers import host_workers
from autospire.json_types import JSONObject, JSONValue, write_json
from autospire.recipes import RecipeVocabulary
from autospire.representation.packing import (
    PreparedRecipeBatch,
    concat_prepared_recipe_batches,
    pack_decision_actions,
    pack_slab,
    plan_critic_anchors,
    plan_scene_gather,
    prepare_decision,
)
from autospire.representation.planning import add_critic_columns
from autospire.representation.recipe_steps import PreparedRecipeDecision, RecipeStep
from autospire.representation.routes import _EMPTY_OPERANDS, ActionRoutes, OperandRoutes
from autospire.representation.scene_layout import unpack_native_eager_batch
from autospire.representation.scene_schema import OPERATIONS, ROLES
from autospire.rollouts.recipe_collection import RecipeCollector, RecipeGroupResult, recipe_vocabulary
from autospire.torch_model.action_head import PackedActionScores, score_packed_with_heads
from autospire.torch_model.actor_graph import install_actor_weights
from autospire.torch_model.critic import _CriticPlan, bind_critic_inputs, critic_from_prepared
from autospire.torch_model.recipe_policy import PreparedTrainingBatch, RecipePolicy
from autospire.torch_model.recipe_runtime import RecipeActor, recipe_policy, sampling_policy
from autospire.torch_model.sampling_policy import _rle_scene_slices
from autospire.training import TRANSIENT_TRAINING_EVENT_TYPES
from autospire.training._support import (
    _MIB,
    Emit,
    PolicyVersion,
    _configure_memory,
    materialize,
    memory_active,
    memory_cache,
    memory_peak,
    reset_memory_peak,
)
from autospire.training.checkpoint import (
    CheckpointError,
    CheckpointMetadata,
    ExperimentLock,
    load_checkpoint_weights,
    verify_checkpoint_tensors,
)
from autospire.training.checkpoint_store import CheckpointStore
from autospire.training.critic_credit import CriticCreditStep
from autospire.training.evaluate import evaluate_recipes
from autospire.training.online_outcomes import (
    _evaluated_state,
    _evaluation_due,
    _round_objectives,
    _update_opening_length_ema,
    _validate_character_experts,
)
from autospire.training.online_runtime import (
    _attempt_directories,
    _derive_owner_tag_perm,
    _inherit_curriculum,
    _round_gc,
    _round_json_writer,
    _started_event,
    _write_model_graph_preview,
)
from autospire.training.optimizing import (
    MoonlightOptimizer,
    make_optimizer,
    optimizer_learning_rates,
)
from autospire.training.publication import CheckpointMirror, CheckpointPublisher, TrainingState
from autospire.training.rloo_math import RLOOError, TrainingLossRequest
from autospire.training.rloo_update import GradientStepStats, _zero_all_grads, commit_gradient_step
from kernels.torch_device import DeviceExecutor, default_device, to_device

__all__ = [
    "DEFAULT_TEACHER_ROLLOUT_ROUNDS",
    "DistillEpisode",
    "DistillMetrics",
    "FrozenTeacher",
    "TeacherRolloutActor",
    "distill_configured_online",
    "distill_online",
    "train_distill_step",
]

DEFAULT_TEACHER_ROLLOUT_ROUNDS = 32
_GC_INTERVAL = 64
_MISSING_MOVE = -1


def _resolve_teacher_symbols(
    metadata: CheckpointMetadata,
    *,
    teacher_table_size: int,
    student_vocabulary: RecipeVocabulary,
) -> tuple[tuple[str, ...], tuple[int, ...] | None]:
    raw_symbols = metadata.vocabulary.get("symbols")
    if isinstance(raw_symbols, list) and all(isinstance(sym, str) for sym in raw_symbols):
        if len(raw_symbols) + 1 != teacher_table_size:
            raise CheckpointError(
                f"Teacher vocabulary symbol count ({len(raw_symbols)}) does not match "
                f"entities.embedding.weight rows - 1 ({teacher_table_size - 1})"
            )
        symbols = tuple(cast(list[str], raw_symbols))
        numeric_ids = tuple(idx for idx, sym in enumerate(symbols, start=1) if sym.startswith("num:"))
        return symbols, numeric_ids
    student_syms = _try_student_symbols(student_vocabulary)
    if (
        metadata.vocabulary.get("recipeVocabularyID") == student_vocabulary.message.vocabulary_id
        and teacher_table_size == student_vocabulary.table_size
    ):
        if student_syms is not None:
            numeric_ids = tuple(idx for idx, sym in enumerate(student_syms, start=1) if sym.startswith("num:"))
            return student_syms, numeric_ids
        return tuple(f"sym:{i}" for i in range(1, teacher_table_size)), None
    raise CheckpointError(
        f"Teacher checkpoint vocabulary mismatch without embedded 'symbols': {metadata.directory}"
    )


def _try_student_symbols(vocabulary: RecipeVocabulary) -> tuple[str, ...] | None:
    try:
        return vocabulary_symbols(vocabulary.message)
    except (ValueError, KeyError):
        return None


def _resolve_teacher_moves(
    metadata: CheckpointMetadata,
    *,
    teacher_move_count: int,
    student_moves: Sequence[str],
    student_move_id: str | None = None,
) -> tuple[str, ...]:
    raw_moves = metadata.vocabulary.get("moves")
    if isinstance(raw_moves, list) and all(isinstance(mv, str) for mv in raw_moves):
        if len(raw_moves) != teacher_move_count:
            raise CheckpointError(
                f"Teacher critic move count ({len(raw_moves)}) does not match "
                f"critic.enemy_move.weight rows ({teacher_move_count})"
            )
        return tuple(cast(list[str], raw_moves))
    if (
        student_move_id is not None
        and metadata.vocabulary.get("criticMoveVocabularyID") == student_move_id
        and len(student_moves) == teacher_move_count
    ):
        return tuple(student_moves)
    raise CheckpointError(
        f"Teacher checkpoint critic move vocabulary mismatch without embedded 'moves': {metadata.directory}"
    )


class FrozenTeacher:
    """Read-only frozen teacher policy with one-time student->teacher vocabulary/role/move projection."""

    def __init__(
        self,
        teacher: RecipePolicy,
        metadata: CheckpointMetadata,
        *,
        symbol_map: NDArray[np.int64],
        symbols_identity: bool,
        move_map: NDArray[np.int64],
        moves_identity: bool,
        role_map: NDArray[np.int64],
        roles_identity: bool,
    ) -> None:
        self.teacher = teacher
        self.metadata = metadata
        self.symbol_map = symbol_map
        self.symbols_identity = symbols_identity
        self.move_map = move_map
        self.moves_identity = moves_identity
        self.role_map = role_map
        self.roles_identity = roles_identity
        self.v3_critic_privileged = teacher.critic.draw_next_turn is not None

    @classmethod
    def from_checkpoint(
        cls,
        metadata: CheckpointMetadata,
        *,
        student_vocabulary: RecipeVocabulary,
        student_critic_move_count: int | None = None,
        device: torch.device | str | None = None,
    ) -> FrozenTeacher:
        """Load a frozen teacher strictly from `checkpoint.json` + `model.pt` (never `optimizer.pt`)."""
        teacher_config = ModelConfig.from_json(metadata.model_configuration)
        weights = load_checkpoint_weights(metadata)

        emb_w = weights.get("entities.embedding.weight")
        move_w = weights.get("critic.enemy_move.weight")
        role_w = weights.get("role_embeddings.weight")
        op_w = weights.get("operation_embeddings.weight")
        if emb_w is None or move_w is None or role_w is None or op_w is None:
            raise CheckpointError(f"Teacher checkpoint is missing required embedding tensors: {metadata.directory}")

        teacher_table_size = int(emb_w.shape[0])
        teacher_move_count = int(move_w.shape[0])
        teacher_role_count = int(role_w.shape[0])
        teacher_op_count = int(op_w.shape[0])

        if teacher_op_count <= 0 or teacher_op_count > len(OPERATIONS):
            raise CheckpointError(
                f"Teacher operation count ({teacher_op_count}) is incompatible with current operations ({len(OPERATIONS)})"
            )
        if teacher_role_count <= 0 or teacher_role_count > len(ROLES):
            raise CheckpointError(
                f"Teacher role count ({teacher_role_count}) is incompatible with current roles ({len(ROLES)})"
            )

        teacher_ops = OPERATIONS[:teacher_op_count]
        teacher_roles = ROLES[:teacher_role_count]
        teacher_symbols, teacher_numeric_ids = _resolve_teacher_symbols(
            metadata, teacher_table_size=teacher_table_size, student_vocabulary=student_vocabulary,
        )
        student_syms = _try_student_symbols(student_vocabulary)
        if student_syms is None:
            student_syms = tuple(f"sym:{i}" for i in range(1, student_vocabulary.table_size))

        student_moves = student_vocabulary.message.moves
        if not student_moves:
            raise CheckpointError("Student vocabulary is missing critic move symbols")
        if student_critic_move_count is not None and len(student_moves) != student_critic_move_count:
            raise CheckpointError(
                f"Student critic move count ({len(student_moves)}) does not match "
                f"bound critic move count ({student_critic_move_count})"
            )
        student_move_id, _ = critic_move_vocabulary(student_vocabulary)
        teacher_moves = _resolve_teacher_moves(
            metadata,
            teacher_move_count=teacher_move_count,
            student_moves=student_moves,
            student_move_id=student_move_id,
        )

        teacher_sym_index = {sym: idx for idx, sym in enumerate(teacher_symbols, start=1)}
        symbol_map = np.zeros(student_vocabulary.table_size, dtype=np.int64)
        for s_idx, sym in enumerate(student_syms, start=1):
            t_idx = teacher_sym_index.get(sym)
            if t_idx is not None:
                symbol_map[s_idx] = t_idx
        symbol_map.setflags(write=False)
        symbols_identity = teacher_symbols == student_syms

        teacher_move_index = {mv: idx for idx, mv in enumerate(teacher_moves)}
        move_map = np.full(len(student_moves), _MISSING_MOVE, dtype=np.int64)
        for s_idx, mv in enumerate(student_moves):
            t_idx = teacher_move_index.get(mv)
            if t_idx is not None:
                move_map[s_idx] = t_idx
        move_map.setflags(write=False)
        moves_identity = teacher_moves == tuple(student_moves)

        role_map = np.full(len(ROLES), -1, dtype=np.int64)
        teacher_role_index = {role: idx for idx, role in enumerate(teacher_roles)}
        for s_idx, role in enumerate(ROLES):
            t_idx = teacher_role_index.get(role)
            if t_idx is not None:
                role_map[s_idx] = t_idx
        role_map.setflags(write=False)
        roles_identity = teacher_role_count == len(ROLES)

        target_device = default_device() if device is None else torch.device(device)
        teacher = RecipePolicy(
            teacher_table_size,
            teacher_config.width,
            operations=teacher_ops,
            roles=teacher_roles,
            compute_dtype=teacher_config.precision,
            heads=teacher_config.heads,
            schedule=teacher_config.scene_schedule,
            critic=teacher_config.critic,
            critic_move_count=teacher_move_count,
            character_experts=teacher_config.character_experts,
            scene_experts=teacher_config.scene_experts,
            scene_action_heads=teacher_config.scene_action_heads,
            noncombat_map_depth=teacher_config.noncombat_map_depth,
            logit_softcap=teacher_config.logit_softcap,
            numeric_symbol_ids=teacher_numeric_ids,
        ).to(target_device)
        teacher.configuration = teacher_config
        verify_checkpoint_tensors(weights, teacher.state_dict())
        teacher.load_weights(weights)
        teacher.eval()
        teacher.requires_grad_(False)
        teacher.enable_frozen_cache()
        return cls(
            teacher,
            metadata,
            symbol_map=symbol_map,
            symbols_identity=symbols_identity,
            move_map=move_map,
            moves_identity=moves_identity,
            role_map=role_map,
            roles_identity=roles_identity,
        )

    @property
    def device(self) -> torch.device:
        return self.teacher.device

    @property
    def act_boss_heads(self) -> int:
        return self.teacher.critic.act_boss_heads

    def project_recipe_batch(self, batch: PreparedRecipeBatch) -> PreparedRecipeBatch:
        if self.symbols_identity or not batch.indices.size:
            return batch
        mapped = self.symbol_map[batch.indices]
        keep = mapped != 0
        if bool(keep.all()):
            new_indices = mapped.astype(np.uint32, copy=False)
            new_indices.setflags(write=False)
            return PreparedRecipeBatch(batch.row_counts, new_indices, batch.offsets, batch.coefficients)
        new_indices = mapped[keep].astype(np.uint32, copy=False)
        new_indices.setflags(write=False)
        new_coeffs = None if batch.coefficients is None else batch.coefficients[keep]
        if new_coeffs is not None:
            new_coeffs.setflags(write=False)
        offsets_i64 = batch.offsets.astype(np.int64, copy=False)
        origin = int(offsets_i64[0])
        rel_offsets = offsets_i64 - origin
        keep_cumsum = np.empty(keep.size + 1, dtype=np.uint32)
        keep_cumsum[0] = 0
        np.cumsum(keep, dtype=np.uint32, out=keep_cumsum[1:])
        new_offsets = keep_cumsum[rel_offsets]
        new_offsets.setflags(write=False)
        return PreparedRecipeBatch(batch.row_counts, new_indices, new_offsets, new_coeffs)

    def _project_operands(self, operands: OperandRoutes) -> OperandRoutes:
        if self.roles_identity or not len(operands.owners):
            return operands
        roles_arr = np.asarray(operands.roles, dtype=np.int64)
        in_bounds = (roles_arr >= 0) & (roles_arr < self.role_map.size)
        safe_idx = np.where(in_bounds, roles_arr, 0)
        mapped = np.where(in_bounds, self.role_map[safe_idx], -1)
        keep = mapped >= 0
        if bool(keep.all()):
            return operands
        if not bool(keep.any()):
            return _EMPTY_OPERANDS
        owners_arr = np.asarray(operands.owners, dtype=np.int64)[keep]
        new_roles = mapped[keep]
        values_arr = np.asarray(operands.values, dtype=np.int64)[keep]
        return OperandRoutes(owners_arr, new_roles, values_arr)

    def project_action_routes(self, routes: ActionRoutes) -> ActionRoutes:
        if self.roles_identity:
            return routes
        return ActionRoutes(
            routes.operations,
            self._project_operands(routes.row),
            self._project_operands(routes.scalar),
            self._project_operands(routes.position),
            self._project_operands(routes.preview),
            packed=None,
            _native=None,
        )

    def project_prepared(self, item: PreparedRecipeDecision) -> PreparedRecipeDecision:
        if item.scene.noncombat_map_depth != self.teacher.noncombat_map_depth:
            raw = prepare_decision(
                item.decision,
                operation_ids=_NATIVE_OPS,
                role_ids=_NATIVE_ROLES,
                noncombat_map_depth=self.teacher.noncombat_map_depth,
                character=item.character,
            )
        else:
            raw = item
        entities = self.project_recipe_batch(raw.entities)
        actions = self.project_action_routes(raw.actions)
        character = (
            self.teacher.resolve_character(raw.character)
            if self.teacher.has_character_experts
            else raw.character
        )
        return PreparedRecipeDecision(
            raw.decision,
            entities,
            actions,
            raw.scene,
            raw.encoding,
            (self.teacher._operation_ids, self.teacher._role_ids),
            character,
        )

    def _remap_symbol_array(self, arr: NDArray[np.uint32] | None) -> NDArray[np.uint32] | None:
        if arr is None or not arr.size or self.symbols_identity:
            return arr
        mapped = self.symbol_map[arr]
        return mapped[mapped > 0].astype(np.uint32, copy=False)

    def project_critic_inputs(self, entry: CriticInputs) -> CriticInputs:
        if self.symbols_identity and self.moves_identity and self.v3_critic_privileged:
            return entry
        draw = entry.draw_order
        if draw is not None:
            if not self.symbols_identity and draw.card_definition_index.size:
                mapped_cards = self.symbol_map[draw.card_definition_index]
                keep = mapped_cards > 0
                cards = mapped_cards[keep].astype(np.uint32, copy=False)
                levels = draw.upgrade_level[keep]
                next_turn = (
                    draw.next_turn_draw[keep]
                    if (self.v3_critic_privileged and draw.next_turn_draw is not None)
                    else None
                )
            else:
                cards = draw.card_definition_index
                levels = draw.upgrade_level
                next_turn = draw.next_turn_draw if self.v3_critic_privileged else None
            draw = CriticDrawOrder(cards, levels, next_turn_draw=next_turn)

        normal = self._remap_symbol_array(entry.normal_definition_indices)
        elite = self._remap_symbol_array(entry.elite_definition_indices)

        moves = entry.enemy_moves
        if moves is not None and not self.moves_identity and moves.move_index.size:
            raw_idx = moves.move_index.astype(np.int64, copy=False)
            in_bounds = (raw_idx >= 0) & (raw_idx < self.move_map.size)
            safe_idx = np.where(in_bounds, raw_idx, 0)
            mapped = np.where(in_bounds, self.move_map[safe_idx], _MISSING_MOVE)
            keep = mapped >= 0
            if bool(keep.all()):
                moves = CriticEnemyMoves(moves.enemy_row, mapped.astype(np.uint32, copy=False))
            else:
                moves = CriticEnemyMoves(
                    moves.enemy_row[keep],
                    mapped[keep].astype(np.uint32, copy=False),
                )

        rooms = entry.unknown_rooms
        if rooms is not None:
            if self.v3_critic_privileged and rooms.event_definition_index is not None:
                if self.symbols_identity or not rooms.event_definition_index.size:
                    event_ids: NDArray[np.uint32] | None = rooms.event_definition_index
                else:
                    event_ids = self.symbol_map[rooms.event_definition_index].astype(np.uint32, copy=False)
            else:
                event_ids = None
            rooms = CriticUnknownRooms(rooms.map_node_row, rooms.room_kind, event_definition_index=event_ids)

        return CriticInputs(
            revision=entry.revision,
            draw_order=draw,
            normal_definition_indices=normal,
            elite_definition_indices=elite,
            enemy_moves=moves,
            unknown_rooms=rooms,
        )

    def _plan_teacher_critic(
        self,
        items: Sequence[PreparedRecipeDecision],
        critic_inputs: Sequence[CriticInputs],
        output_spans: Sequence[tuple[int, int]],
        *,
        characters: Sequence[str] | None,
    ) -> _CriticPlan:
        projected_inputs = [self.project_critic_inputs(entry) for entry in critic_inputs]
        anchors = plan_critic_anchors(
            items, projected_inputs, output_spans, entity_offset=self.teacher._entity_offset,
        )
        if anchors.hidden_map_batch is not None and not self.symbols_identity:
            anchors = replace(anchors, hidden_map_batch=self.project_recipe_batch(anchors.hidden_map_batch))
        scene_kinds = (
            tuple(item.scene_kind for item in items)
            if (self.teacher.critic.has_scene_experts or self.teacher.critic.has_domain_readouts)
            else None
        )
        layout = self.teacher.critic.plan_batch(
            anchors.visible_starts,
            projected_inputs,
            characters=characters,
            scene_kinds=scene_kinds,
            hidden_map_counts=anchors.hidden_map_counts,
            hidden_map_local_rows=anchors.hidden_map_local_rows,
        )
        extra_indices: list[Any] = [
            anchors.visible_gather,
            anchors.enemy_indices,
            anchors.room_visible_src,
            anchors.room_order,
            anchors.hidden_gather,
        ]
        extra_values: list[Any] = []
        if (batch := anchors.hidden_map_batch) is not None:
            extra_indices.extend((batch.indices, batch.offsets))
            extra_values.append(batch.coefficients)
        transfer = layout.stage(self.device, extra_indices, extra_values)
        return _CriticPlan(anchors, layout, transfer)

    def prepare_batch(
        self,
        steps: Sequence[RecipeStep],
        policy_flags: Sequence[bool],
        critic_inputs: Sequence[CriticInputs] | None,
    ) -> _PreparedTeacherBatch | None:
        """Pure-CPU preparation & pinned-memory staging for one frozen-teacher scoring batch."""
        device = self.device
        if not steps:
            return None
        if len(policy_flags) != len(steps):
            raise ValueError("policy_flags length must match steps length")
        if critic_inputs is not None and len(critic_inputs) != len(steps):
            raise ValueError("critic_inputs length must match steps length")

        items: list[PreparedRecipeDecision] = []
        for step in steps:
            base = step.prepared or prepare_decision(
                step.decision,
                operation_ids=_NATIVE_OPS,
                role_ids=_NATIVE_ROLES,
                layout=step.scene,
                encoding=step.encoding,
                noncombat_map_depth=step.scene.noncombat_map_depth,
                character=step.character,
            )
            items.append(self.project_prepared(base))

        layouts = [item.encoding for item in items]
        scene = self.teacher.scene_encoder.prepare(layouts)
        characters = (
            [self.teacher.resolve_character(item.character) for item in items]
            if self.teacher.has_character_experts
            else None
        )
        scene_names = (
            [self.teacher.resolve_scene(item.scene_kind) for item in items]
            if self.teacher.has_scene_experts
            else None
        )
        plan = plan_scene_gather(layouts, scene.starts, characters=characters, scenes=scene_names)
        scene_slices = (
            _rle_scene_slices(plan.output_spans, scene_names)
            if scene_names is not None
            else ()
        )
        attention = self.teacher._training_attention(plan)

        policy_items: list[PreparedRecipeDecision] = []
        policy_key_spans: list[tuple[int, int]] = []
        policy_output_spans: list[tuple[int, int]] = []
        for pos, (item, include_policy) in enumerate(zip(items, policy_flags, strict=True)):
            if include_policy:
                policy_items.append(item)
                policy_key_spans.append((scene.starts[pos], scene.starts[pos + 1]))
                policy_output_spans.append(plan.output_spans[pos])

        policy_scene_kinds = (
            tuple(item.scene_kind for item in policy_items)
            if (policy_items and self.teacher.has_scene_action_heads)
            else None
        )
        actions = (
            pack_decision_actions(
                policy_items, policy_key_spans, policy_output_spans,
                entity_offset=self.teacher._entity_offset, scene_kinds=policy_scene_kinds,
            )
            if policy_items
            else None
        )

        integers = (
            scene.indices,
            plan.gather,
            actions.output_starts if actions is not None else None,
            actions.root_owners if actions is not None else None,
            actions.root_starts if actions is not None else None,
            actions.routes.packed if actions is not None else None,
            *(actions.scene_bucket_columns() if actions is not None else ()),
        )
        slab = pack_slab(device, integers, (scene.weights,), rows=[item.entities.as_rows() for item in items])
        entities_batch = (
            slab.recipes
            if slab is not None
            else concat_prepared_recipe_batches([item.entities for item in items])
        )
        assert entities_batch is not None
        critic_plan = (
            self._plan_teacher_critic(items, critic_inputs, plan.output_spans, characters=characters)
            if critic_inputs is not None
            else None
        )
        return _PreparedTeacherBatch(
            count=len(items),
            scene=scene,
            plan=plan,
            scene_slices=scene_slices,
            attention=attention,
            actions=actions,
            policy_scene_kinds=policy_scene_kinds,
            slab=slab,
            entities_batch=entities_batch,
            critic_plan=critic_plan,
        )

    @torch.inference_mode()
    def score_prepared(
        self,
        prepared: _PreparedTeacherBatch | None,
    ) -> tuple[torch.Tensor, tuple[int, ...], torch.Tensor | None]:
        """Run frozen-teacher GPU forward on a CPU-prepared batch."""
        device = self.device
        if prepared is None:
            empty = torch.empty(0, dtype=torch.float32, device=device)
            return empty, (0,), None

        uploaded = prepared.slab.transfer.bind(device) if prepared.slab is not None else None
        entities = self.teacher.entities.encode_prepared(prepared.entities_batch, uploaded)
        encoded_entities, cold_tokens, _ = self.teacher.scene_encoder.encode_scene_prepared(
            prepared.scene, entities, uploaded,
        )
        pack = self.teacher._gather_scene(
            prepared.plan, encoded_entities, cold_tokens, uploaded, prepared.attention,
            pad=False, scene_slices=prepared.scene_slices,
        )
        packed_output = self.teacher._scene_forward_packed(pack, count=prepared.count, online=False)

        if prepared.actions is not None:
            scores = score_packed_with_heads(
                self.teacher._action_head_target,
                prepared.actions,
                device=device,
                compute_dtype=self.teacher.entities.compute_dtype,
                final_norm=self.teacher.scene.final_norm,
                operation_embeddings=self.teacher.operation_embeddings,
                role_embeddings=self.teacher.role_embeddings,
                scalar_weight=self.teacher.scalar_weight,
                position_weight=self.teacher.position_weight,
                packed_keys=encoded_entities,
                packed_output=packed_output,
                compute_entropy=False,
                uploaded=uploaded,
                scene_kinds=prepared.policy_scene_kinds,
            )
            teacher_log_probs = scores.log_probs.float()
            root_starts = prepared.actions.root_starts
        else:
            teacher_log_probs = torch.empty(0, dtype=torch.float32, device=device)
            root_starts = (0,)

        teacher_q_probs: torch.Tensor | None = None
        if prepared.critic_plan is not None:
            bound = bind_critic_inputs(
                prepared.critic_plan,
                packed_output,
                device=device,
                final_norm=self.teacher.scene.final_norm,
                entities=self.teacher.entities,
            )
            logits = critic_from_prepared(self.teacher.critic, bound, self.teacher.entities.embedding)
            teacher_q_probs = torch.sigmoid(logits.float())

        return teacher_log_probs, root_starts, teacher_q_probs

    @torch.inference_mode()
    def score_batch(
        self,
        steps: Sequence[RecipeStep],
        policy_flags: Sequence[bool],
        critic_inputs: Sequence[CriticInputs] | None,
    ) -> tuple[torch.Tensor, tuple[int, ...], torch.Tensor | None]:
        """Score a batch of student frames in one frozen teacher forward pass (no second simulation)."""
        return self.score_prepared(self.prepare_batch(steps, policy_flags, critic_inputs))


@dataclass(frozen=True, slots=True)
class _PreparedTeacherBatch:
    count: int
    scene: Any
    plan: Any
    scene_slices: tuple[tuple[str, int, int], ...]
    attention: Any
    actions: Any
    policy_scene_kinds: tuple[int, ...] | None
    slab: Any
    entities_batch: PreparedRecipeBatch
    critic_plan: _CriticPlan | None


class TeacherRolloutActor:
    """Native rollout driver using a frozen cross-vocabulary teacher for Phase 1 trajectory collection."""

    def __init__(
        self,
        teacher: FrozenTeacher,
        *,
        executor: DeviceExecutor,
        width: int,
        wait_seconds: float,
        work_limit: int,
        model: RecipePolicy | None = None,
        min_batch: int = 48,
        greedy: bool = False,
        host_executor: ThreadPoolExecutor | None = None,
    ) -> None:
        self.teacher = teacher
        self.model = model
        self._executor = executor
        self._host_executor = host_executor
        self._width = max(1, width)
        self._min_batch = max(1, min_batch)
        self._wait_seconds = wait_seconds
        self._work_limit = work_limit
        self._greedy = greedy
        self._lock = threading.Lock()
        self._batches: Counter[int] = Counter()
        self._sample_service = 0.0
        self._native_prepare = 0.0
        self._native_take = 0.0
        self._native_wait = 0.0
        self._native_submit = 0.0

    @property
    def batch_width(self) -> int:
        return self._width

    @property
    def greedy(self) -> bool:
        return self._greedy

    def set_width(self, width: int) -> None:
        self._width = max(1, width)

    def set_greedy(self, greedy: bool) -> None:
        self._greedy = bool(greedy)

    def reset_metrics(self) -> None:
        with self._lock:
            self._batches.clear()
            self._sample_service = 0.0
            self._native_prepare = 0.0
            self._native_take = 0.0
            self._native_wait = 0.0
            self._native_submit = 0.0

    def metrics(self) -> JSONObject:
        with self._lock:
            requests = sum(w * c for w, c in self._batches.items())
            return {
                "batches": self._batches.total(),
                "requests": requests,
                "maximum_batch_width": max(self._batches, default=0),
                "batch_widths": {str(w): c for w, c in sorted(self._batches.items())},
                "sample_service_ms": self._sample_service * 1000,
                "host_prepare_service_ms": self._native_prepare * 1000,
                "native_take_ms": self._native_take * 1000,
                "native_wait_ms": self._native_wait * 1000,
                "native_submit_ms": self._native_submit * 1000,
            }

    @torch.inference_mode()
    def _sample_native_batch(
        self,
        batch_obj: Any,
        scene_depth: int,
        read_logps: bool,
    ) -> tuple[list[int], list[float] | None]:
        started = perf_counter()
        unpacked = unpack_native_eager_batch(batch_obj, scene_depth=scene_depth)

        def _prep_item(item: Any) -> tuple[PreparedRecipeDecision, int]:
            student_prepared = prepare_decision(
                item.decision,
                operation_ids=_NATIVE_OPS,
                role_ids=_NATIVE_ROLES,
                layout=item.layout,
                noncombat_map_depth=scene_depth,
                character=item.character,
            )
            projected = self.teacher.project_prepared(student_prepared)
            self.teacher.teacher.scene_encoder.precompile(projected.encoding)
            return projected, item.draw_key

        if self._host_executor is not None and len(unpacked) >= 16:
            prepared_pairs = list(self._host_executor.map(_prep_item, unpacked))
        else:
            prepared_pairs = [_prep_item(item) for item in unpacked]
        teacher_items = [pair[0] for pair in prepared_pairs]
        draw_keys_list = [pair[1] for pair in prepared_pairs]

        packed = self.teacher.teacher.prepare_root_batch(teacher_items, draw_keys_list, resident=False)
        prepare_elapsed = perf_counter() - started
        packed = packed.bind(self.teacher.device)
        sample_started = perf_counter()
        decisions = self.teacher.teacher.decisions(teacher_items, root=packed, online=True)
        ordinals_arr, root_logps = self.teacher.teacher.sample_roots_arrays(
            decisions, draw_keys_list, prepared=packed.sampling, greedy=self._greedy,
        )
        if not read_logps:
            valid = (root_logps > -torch.inf) & (root_logps <= 0)
            ordinals = torch.where(valid, ordinals_arr, -1).to(torch.int32).cpu().tolist()
            result: tuple[list[int], list[float] | None] = ([int(o) for o in ordinals], None)
        elif ordinals_arr.is_cuda and packed.sampling.width <= 2**24:
            ordinal_values, logp_values = torch.stack((ordinals_arr.float(), root_logps)).cpu().tolist()
            result = ([int(o) for o in ordinal_values], [float(lp) for lp in logp_values])
        else:
            ordinal_values = ordinals_arr.cpu().tolist()
            logp_values = root_logps.cpu().tolist()
            result = ([int(o) for o in ordinal_values], [float(lp) for lp in logp_values])
        sample_elapsed = perf_counter() - sample_started
        with self._lock:
            self._native_prepare += prepare_elapsed
            self._sample_service += sample_elapsed
        return result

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
        eff_max_width = self._width if max_width is None else max_width
        eff_min_batch = self._min_batch if min_batch is None else min_batch
        eff_work_limit = self._work_limit if work_limit is None else work_limit
        eff_wait_ms = max(0, int(self._wait_seconds * 1000)) if wait_ms is None else wait_ms

        while True:
            t0 = perf_counter()
            batch, ended, done = engine.take_batch(eff_max_width, eff_min_batch, eff_work_limit, eff_wait_ms)
            with self._lock:
                self._native_take += perf_counter() - t0
            if ended:
                on_ended(ended)
            if batch is None:
                if done:
                    break
                continue
            slots = batch.slots
            t1 = perf_counter()
            future = self._executor.submit(self._sample_native_batch, batch, scene_depth, read_logps)
            draws = future.result()
            with self._lock:
                self._native_wait += perf_counter() - t1
            t2 = perf_counter()
            engine.submit_batch(slots, draws[0], draws[1], None)
            with self._lock:
                self._native_submit += perf_counter() - t2
                self._batches[len(slots)] += 1


@dataclass(frozen=True, slots=True)
class DistillEpisode:
    steps: Sequence[RecipeStep]
    critic_inputs: Sequence[CriticInputs] | None = None
    critic_credit: Sequence[CriticCreditStep] | None = None
    character: str | None = None
    ascension: int = 0


@dataclass(frozen=True, slots=True)
class DistillMetrics:
    loss: float
    policy_kl: float
    critic_bce: float | None
    combat_policy_kl: float | None
    between_combat_policy_kl: float | None
    policy_decision_count: int
    critic_decisions: int
    did_update: bool
    device_batch_count: int = 0
    actor_gradient_norm: float | None = None
    actor_gradient_clip_scale: float | None = None
    critic_gradient_norm: float | None = None
    critic_gradient_clip_scale: float | None = None
    combat_entropy: float | None = None
    between_combat_entropy: float | None = None
    combat_normalized_entropy: float | None = None
    between_combat_normalized_entropy: float | None = None
    aligned_critic_heads: int = 3

    def to_json(self) -> JSONObject:
        return {
            "loss": self.loss,
            "distill_policy_kl": self.policy_kl,
            "distill_critic_bce": self.critic_bce,
            "distill_combat_policy_kl": self.combat_policy_kl,
            "distill_between_combat_policy_kl": self.between_combat_policy_kl,
            "distill_aligned_critic_heads": self.aligned_critic_heads,
            "policy_decision_count": self.policy_decision_count,
            "critic_decisions": self.critic_decisions,
            "did_update": self.did_update,
            "device_batch_count": self.device_batch_count,
            "actor_gradient_norm": self.actor_gradient_norm,
            "actor_gradient_clip_scale": self.actor_gradient_clip_scale,
            "critic_gradient_norm": self.critic_gradient_norm,
            "critic_gradient_clip_scale": self.critic_gradient_clip_scale,
            "combat_entropy": self.combat_entropy,
            "between_combat_entropy": self.between_combat_entropy,
            "combat_normalized_entropy": self.combat_normalized_entropy,
            "between_combat_normalized_entropy": self.between_combat_normalized_entropy,
        }


@dataclass(frozen=True, slots=True)
class _DistillBatch:
    requests: tuple[TrainingLossRequest[RecipeStep], ...]
    steps: tuple[RecipeStep, ...]
    policy_flags: tuple[bool, ...]
    in_combat: NDArray[np.bool_]
    acts: NDArray[np.int64]
    dual_boss: NDArray[np.bool_]
    critic_inputs: tuple[CriticInputs, ...] | None


def _plan_distill_batches(
    student: RecipePolicy,
    episodes: Sequence[DistillEpisode],
    *,
    budget_bytes: int,
) -> tuple[list[_DistillBatch], tuple[float, float], int, int]:
    """Plan memory-safe distillation microbatches and round-level policy/critic normalizers."""
    valid_episodes = [ep for ep in episodes if ep.steps]
    if not valid_episodes:
        return [], (0.0, 0.0), 0, 0

    all_steps: list[RecipeStep] = []
    ep_indices: list[int] = []
    pos_indices: list[int] = []
    has_choice_list: list[bool] = []
    in_combat_list: list[bool] = []
    act_list: list[int] = []
    dual_boss_list: list[bool] = []
    has_critic_list: list[bool] = []
    critic_inputs_by_global: list[CriticInputs | None] = []

    for ep_idx, ep in enumerate(valid_episodes):
        ep_has_critic = (
            ep.critic_inputs is not None
            and len(ep.critic_inputs) == len(ep.steps)
            and all(item is not None for item in ep.critic_inputs)
        )
        ep_credit = ep.critic_credit if (ep.critic_credit is not None and len(ep.critic_credit) == len(ep.steps)) else None
        ep_dual = ep.ascension >= 10
        for pos, step in enumerate(ep.steps):
            all_steps.append(step)
            ep_indices.append(ep_idx)
            pos_indices.append(pos)
            has_choice_list.append(step.has_choice)
            in_combat_list.append(ep_credit[pos].in_combat if ep_credit is not None else (step.scene_kind == 0))
            act_list.append(ep_credit[pos].act if ep_credit is not None else 0)
            dual_boss_list.append(ep_dual)
            has_critic_list.append(ep_has_critic)
            critic_inputs_by_global.append(ep.critic_inputs[pos] if (ep_has_critic and ep.critic_inputs is not None) else None)

    total_n = len(all_steps)
    choices_arr = np.asarray(has_choice_list, dtype=np.bool_)
    covered_arr = np.zeros(total_n, dtype=np.bool_)
    in_combat_arr = np.asarray(in_combat_list, dtype=np.bool_)
    act_arr = np.asarray(act_list, dtype=np.int64)
    dual_boss_arr = np.asarray(dual_boss_list, dtype=np.bool_)
    has_critic_arr = np.asarray(has_critic_list, dtype=np.bool_)

    # Memory planning via student's exact shape model.
    gradients_bytes = 4 * sum(p.numel() for p in student.parameters() if p.requires_grad)
    memory = student.training_memory(memory_active(), gradients_bytes)
    shapes = student.training_memory_columns([step.planning for step in all_steps], choices_arr, covered_arr)
    if bool(has_critic_arr.any()):
        private_counts = []
        for idx, has_c in enumerate(has_critic_list):
            if not has_c:
                continue
            item = critic_inputs_by_global[idx]
            assert item is not None
            native = all_steps[idx].scene._native
            hidden_count = native._raw.critic_hidden_map_count if native is not None else 0
            private_counts.append(item.planning(hidden_map_count=hidden_count))
        forced = has_critic_arr & ~choices_arr
        add_critic_columns(shapes, private_counts, has_critic_arr, forced)

    # Group by critic presence so every microbatch has uniform critic_inputs availability.
    active_indices = np.flatnonzero(choices_arr | has_critic_arr)
    batches: list[_DistillBatch] = []
    for want_critic in (True, False):
        group_indices = np.flatnonzero((has_critic_arr == want_critic) & (choices_arr | has_critic_arr))
        if not group_indices.size:
            continue
        max_slice = 4096
        slices = (
            [part for part in np.array_split(group_indices, max(1, (group_indices.size + max_slice - 1) // max_slice)) if part.size]
            if group_indices.size >= max_slice
            else [group_indices]
        )
        for sub in slices:
            sub_shapes = shapes.take(sub, axis=1)
            cuts = memory.plan_scenes(sub_shapes, resident_bytes=0, budget_bytes=budget_bytes)
            if cuts is None:
                active_shapes = shapes.take(active_indices, axis=1)
                min_required = int(
                    memory.step_base + np.ceil(memory._joint_workspace(active_shapes)).astype(np.int64).max()
                )
                raise RLOOError(
                    f"Distillation training memory budget {budget_bytes} bytes cannot fit a single-step "
                    f"microbatch (minimum required: {min_required} bytes)"
                )
            cut_ranges: list[tuple[int, int]] = []
            offset = 0
            for cut in cuts:
                cut_ranges.append((offset, cut.stop))
                offset = cut.stop
            for start, stop in cut_ranges:
                sel = sub[start:stop].tolist()
                batch_steps = tuple(all_steps[i] for i in sel)
                batch_flags = tuple(has_choice_list[i] for i in sel)
                # Group contiguous positions within the same episode into TrainingLossRequest tuples.
                requests: list[TrainingLossRequest[RecipeStep]] = []
                cursor = 0
                while cursor < len(sel):
                    ep_i = ep_indices[sel[cursor]]
                    positions: list[int] = [pos_indices[sel[cursor]]]
                    flags: list[bool] = [has_choice_list[sel[cursor]]]
                    cursor += 1
                    while cursor < len(sel) and ep_indices[sel[cursor]] == ep_i:
                        positions.append(pos_indices[sel[cursor]])
                        flags.append(has_choice_list[sel[cursor]])
                        cursor += 1
                    requests.append((valid_episodes[ep_i].steps, tuple(positions), tuple(flags), False))
                batch_critic = (
                    tuple(cast(CriticInputs, critic_inputs_by_global[i]) for i in sel)
                    if want_critic
                    else None
                )
                batches.append(_DistillBatch(
                    requests=tuple(requests),
                    steps=batch_steps,
                    policy_flags=batch_flags,
                    in_combat=in_combat_arr[sel],
                    acts=act_arr[sel],
                    dual_boss=dual_boss_arr[sel],
                    critic_inputs=batch_critic,
                ))

    combat_choices = int(np.count_nonzero(choices_arr & in_combat_arr))
    between_choices = int(np.count_nonzero(choices_arr & ~in_combat_arr))
    critic_decisions = int(np.count_nonzero(has_critic_arr))
    return (
        batches,
        (float(combat_choices), float(between_choices)),
        combat_choices + between_choices,
        critic_decisions,
    )


def _critic_distill_masks(
    acts: NDArray[np.int64],
    dual_boss: NDArray[np.bool_],
    aligned_heads: int,
    *,
    mask_dual_boss_q3: bool | None = None,
) -> NDArray[np.bool_]:
    """Strict per-act conditional masks for critic soft-BCE distillation.

    When a 3-head teacher (q3 = final victory) supervises a 4-head student (q3 = Act 3
    first boss) on an A10 (`dual_boss=True`) step, mask out q3 as well as q4 to avoid
    cross-event supervision.
    """
    n = acts.shape[0]
    masks = np.zeros((n, aligned_heads), dtype=np.bool_)
    if aligned_heads >= 1:
        masks[:, 0] = acts == 0
    if aligned_heads >= 2:
        masks[:, 1] = acts <= 1
    if aligned_heads >= 3:
        mask_q3 = (aligned_heads == 3) if mask_dual_boss_q3 is None else mask_dual_boss_q3
        masks[:, 2] = (acts <= 2) & ~dual_boss if mask_q3 else (acts <= 2)
    if aligned_heads >= 4:
        masks[:, 3] = dual_boss
    return masks


def _compute_critic_head_scales(
    batches: Sequence[_DistillBatch],
    aligned_heads: int,
    *,
    mask_dual_boss_q3: bool | None = None,
) -> tuple[tuple[float, float], ...]:
    combat_counts = [0] * aligned_heads
    between_counts = [0] * aligned_heads
    for batch in batches:
        if batch.critic_inputs is None:
            continue
        masks = _critic_distill_masks(
            batch.acts, batch.dual_boss, aligned_heads, mask_dual_boss_q3=mask_dual_boss_q3,
        )
        for h in range(aligned_heads):
            m = masks[:, h]
            combat_counts[h] += int(np.count_nonzero(m & batch.in_combat))
            between_counts[h] += int(np.count_nonzero(m & ~batch.in_combat))
    scales: list[tuple[float, float]] = []
    for h in range(aligned_heads):
        ch, bh = combat_counts[h], between_counts[h]
        tot = ch + bh
        if ch and bh:
            scales.append((0.5 / ch, 0.5 / bh))
        elif tot:
            scales.append((1.0 / tot, 1.0 / tot))
        else:
            scales.append((0.0, 0.0))
    return tuple(scales)


def _student_distill_forward(
    student: RecipePolicy,
    batch: PreparedTrainingBatch,
    *,
    critic_trunk_grad_scale: float,
) -> tuple[PackedActionScores | None, torch.Tensor | None]:
    device = student.device
    if not batch.actor:
        return None, None
    assert batch.scene is not None and batch.plan is not None and batch.entities is not None
    uploaded = None if batch.transfer is None else batch.transfer.bind(device)
    entities = student.entities.encode_prepared(batch.entities, uploaded)
    encoded_entities, cold_tokens, _ = student.scene_encoder.encode_scene_prepared(batch.scene, entities, uploaded)
    pack = student._gather_scene(
        batch.plan, encoded_entities, cold_tokens, uploaded, batch.attention,
        pad=False, scene_slices=batch.scene_slices,
    )
    packed_output = student._scene_forward_packed(pack, count=len(batch.actor), online=False)

    critic_logits: torch.Tensor | None = None
    if batch.critic is not None:
        bound = student._bind_critic_inputs(batch.critic, packed_output, trunk_grad_scale=critic_trunk_grad_scale)
        critic_logits = student._critic_from_prepared(bound)

    action_scores: PackedActionScores | None = None
    if batch.actions is not None:
        action_scores = score_packed_with_heads(
            student._action_head_target,
            batch.actions,
            device=device,
            compute_dtype=student.entities.compute_dtype,
            final_norm=student.scene.final_norm,
            operation_embeddings=student.operation_embeddings,
            role_embeddings=student.role_embeddings,
            scalar_weight=student.scalar_weight,
            position_weight=student.position_weight,
            packed_keys=encoded_entities,
            packed_output=packed_output,
            compute_entropy=True,
            uploaded=uploaded,
            scene_kinds=batch.policy_scene_kinds,
        )
    return action_scores, critic_logits


def train_distill_step(
    student: RecipePolicy,
    teacher: FrozenTeacher,
    optimizer: MoonlightOptimizer,
    episodes: Sequence[DistillEpisode],
    *,
    combat_policy_share: float = 0.65,
    critic_trunk_grad_scale: float = 0.5,
    max_grad_norm: float | None = 1.2,
    critic_max_grad_norm: float = 1.5,
    training_memory_budget_bytes: int,
    debug_validation: bool = False,
    executor: ThreadPoolExecutor | None = None,
) -> DistillMetrics:
    """Accumulate Forward-KL policy loss + masked soft-BCE critic loss over one round and step optimizer."""
    if type(training_memory_budget_bytes) is not int or training_memory_budget_bytes <= 0:
        raise RLOOError("Distillation memory planning requires a positive byte budget")
    if student.critic.act_boss_heads != 4:
        raise RLOOError(
            "3-head Critic models are retired for training and distillation students "
            "(read-only inference / frozen --teacher only); use a 4-head V3 student model."
        )
    if any(layer.compute_weights is None for layer in student.scene.blocks):
        student.refresh_training_weights()

    aligned_heads = min(teacher.act_boss_heads, student.critic.act_boss_heads)
    mask_dual_boss_q3 = teacher.act_boss_heads != student.critic.act_boss_heads
    batches, (combat_choices, between_choices), policy_decisions, critic_decisions = _plan_distill_batches(
        student, episodes, budget_bytes=training_memory_budget_bytes,
    )
    if not batches or (policy_decisions == 0 and critic_decisions == 0):
        return DistillMetrics(
            loss=0.0,
            policy_kl=0.0,
            critic_bce=None,
            combat_policy_kl=None,
            between_combat_policy_kl=None,
            policy_decision_count=0,
            critic_decisions=0,
            did_update=False,
            device_batch_count=0,
            aligned_critic_heads=aligned_heads,
        )

    if combat_choices > 0 and between_choices > 0:
        combat_policy_scale = combat_policy_share / combat_choices
        between_policy_scale = (1.0 - combat_policy_share) / between_choices
    elif combat_choices > 0:
        combat_policy_scale = 1.0 / combat_choices
        between_policy_scale = 0.0
    elif between_choices > 0:
        combat_policy_scale = 0.0
        between_policy_scale = 1.0 / between_choices
    else:
        combat_policy_scale = between_policy_scale = 0.0

    head_scales = _compute_critic_head_scales(batches, aligned_heads, mask_dual_boss_q3=mask_dual_boss_q3)
    device = student.device
    zero = torch.zeros((), dtype=torch.float32, device=device)

    total_policy_loss_t = zero.clone()
    total_critic_loss_t = zero.clone()
    combat_kl_sum_t = zero.clone()
    between_kl_sum_t = zero.clone()
    combat_ent_sum_t = zero.clone()
    between_ent_sum_t = zero.clone()
    combat_norm_ent_sum_t = zero.clone()
    between_norm_ent_sum_t = zero.clone()
    combat_norm_count_t = zero.clone()
    between_norm_count_t = zero.clone()
    has_signal_grad = False

    prefetch_depth = 3
    pending_prep: deque[tuple[Future[_PreparedTeacherBatch | None], Future[PreparedTrainingBatch]]] = deque()
    next_prefetch = 0

    def _enqueue_prefetch() -> None:
        nonlocal next_prefetch
        if executor is None:
            return
        while next_prefetch < len(batches) and len(pending_prep) < prefetch_depth:
            upcoming = batches[next_prefetch]
            pending_prep.append((
                executor.submit(teacher.prepare_batch, upcoming.steps, upcoming.policy_flags, upcoming.critic_inputs),
                executor.submit(student.prepare_training_batch, upcoming.requests, critic_inputs=upcoming.critic_inputs),
            ))
            next_prefetch += 1

    _zero_all_grads(student, optimizer)
    try:
        _enqueue_prefetch()
        for batch in batches:
            if executor is not None:
                teacher_fut, student_fut = pending_prep.popleft()
                _enqueue_prefetch()
                prepared_teacher = teacher_fut.result()
                prepared = student_fut.result()
                teacher_lp, teacher_root_starts, teacher_q_probs = teacher.score_prepared(prepared_teacher)
            else:
                teacher_lp, teacher_root_starts, teacher_q_probs = teacher.score_batch(
                    batch.steps, batch.policy_flags, batch.critic_inputs,
                )
                prepared = student.prepare_training_batch(batch.requests, critic_inputs=batch.critic_inputs)

            action_scores, critic_logits = _student_distill_forward(
                student, prepared, critic_trunk_grad_scale=critic_trunk_grad_scale,
            )

            batch_policy_loss = zero
            if action_scores is not None and prepared.actions is not None:
                if prepared.actions.root_starts != teacher_root_starts:
                    raise RLOOError(
                        "Teacher and student legal action boundaries disagree during distillation"
                    )
                s_lp = action_scores.log_probs.float()
                t_lp = teacher_lp.to(device=device, dtype=torch.float32)
                if s_lp.shape != t_lp.shape:
                    raise RLOOError(
                        f"Teacher log_probs shape {tuple(t_lp.shape)} != student {tuple(s_lp.shape)}"
                    )
                t_probs = torch.exp(t_lp)
                kl_terms = torch.where(t_probs > 0.0, t_probs * (t_lp - s_lp), torch.zeros_like(s_lp))

                n_policy = len(prepared.actions.root_starts) - 1
                owners = to_device(prepared.actions.root_owners, device, dtype=torch.long)
                kl_per_dec = torch.zeros((n_policy,), dtype=torch.float32, device=device)
                kl_per_dec.index_add_(0, owners, kl_terms)

                policy_combat_mask = batch.in_combat[np.asarray(batch.policy_flags, dtype=np.bool_)]
                combat_t = to_device(policy_combat_mask.astype(np.float32), device)
                between_t = 1.0 - combat_t
                scales_t = combat_t * combat_policy_scale + between_t * between_policy_scale
                batch_policy_loss = (kl_per_dec * scales_t).sum()

                with torch.no_grad():
                    kl_det = kl_per_dec.detach()
                    combat_kl_sum_t = combat_kl_sum_t + (kl_det * combat_t).sum()
                    between_kl_sum_t = between_kl_sum_t + (kl_det * between_t).sum()
                    if action_scores.entropies is not None:
                        ent_det = action_scores.entropies.detach().float()
                        combat_ent_sum_t = combat_ent_sum_t + (ent_det * combat_t).sum()
                        between_ent_sum_t = between_ent_sum_t + (ent_det * between_t).sum()
                        counts = np.diff(np.asarray(prepared.actions.root_starts, dtype=np.int64))
                        k_t = to_device(counts.astype(np.float32), device)
                        multi = (k_t >= 2.0).float()
                        norm_ent = torch.where(k_t >= 2.0, ent_det / torch.log(k_t.clamp_min(2.0)), zero)
                        combat_norm_ent_sum_t = combat_norm_ent_sum_t + (norm_ent * combat_t * multi).sum()
                        between_norm_ent_sum_t = between_norm_ent_sum_t + (norm_ent * between_t * multi).sum()
                        combat_norm_count_t = combat_norm_count_t + (combat_t * multi).sum()
                        between_norm_count_t = between_norm_count_t + (between_t * multi).sum()

            batch_critic_loss = zero
            if batch.critic_inputs is not None and critic_logits is not None and teacher_q_probs is not None:
                masks_np = _critic_distill_masks(
                    batch.acts, batch.dual_boss, aligned_heads, mask_dual_boss_q3=mask_dual_boss_q3,
                )
                masks_t = to_device(masks_np.astype(np.float32), device)
                combat_c = to_device(batch.in_combat.astype(np.float32), device)
                between_c = 1.0 - combat_c
                s_logits = critic_logits.float()[:, :aligned_heads]
                t_probs_c = teacher_q_probs.to(device=device, dtype=torch.float32)[:, :aligned_heads].clamp(
                    1e-6, 1.0 - 1e-6,
                )
                bce = F.binary_cross_entropy_with_logits(s_logits, t_probs_c, reduction="none") * masks_t
                for h in range(aligned_heads):
                    sc_c, sc_b = head_scales[h]
                    if sc_c > 0.0 or sc_b > 0.0:
                        batch_critic_loss = batch_critic_loss + (
                            sc_c * (combat_c * bce[:, h]).sum() + sc_b * (between_c * bce[:, h]).sum()
                        )

            batch_total = batch_policy_loss + batch_critic_loss
            if debug_validation and not bool(torch.isfinite(batch_total).item()):
                raise RLOOError("Nonfinite distillation objective")
            total_policy_loss_t = total_policy_loss_t + batch_policy_loss.detach()
            total_critic_loss_t = total_critic_loss_t + batch_critic_loss.detach()
            if batch_total.requires_grad:
                batch_total.backward()
                has_signal_grad = True

        has_grads = has_signal_grad and any(p.grad is not None for p in student.parameters())
        grad_stats: GradientStepStats | None = None
        if has_grads:
            grad_stats = commit_gradient_step(
                student,
                optimizer,
                max_grad_norm=max_grad_norm,
                critic_max_grad_norm=critic_max_grad_norm,
                include_successor=False,
                debug_validation=debug_validation,
            )
    finally:
        for teacher_fut, student_fut in pending_prep:
            teacher_fut.cancel()
            student_fut.cancel()
        _zero_all_grads(student, optimizer)

    (
        total_policy_loss,
        total_critic_loss,
        combat_kl_sum,
        between_kl_sum,
        combat_ent_sum,
        between_ent_sum,
        combat_norm_ent_sum,
        between_norm_ent_sum,
        combat_norm_count,
        between_norm_count,
    ) = cast(
        list[float],
        torch.stack((
            total_policy_loss_t,
            total_critic_loss_t,
            combat_kl_sum_t,
            between_kl_sum_t,
            combat_ent_sum_t,
            between_ent_sum_t,
            combat_norm_ent_sum_t,
            between_norm_ent_sum_t,
            combat_norm_count_t,
            between_norm_count_t,
        )).cpu().tolist(),
    )

    total_loss = total_policy_loss + total_critic_loss
    if not isfinite(total_loss):
        raise RLOOError("Nonfinite distillation loss")
    return DistillMetrics(
        loss=total_loss,
        policy_kl=total_policy_loss,
        critic_bce=total_critic_loss if critic_decisions > 0 else None,
        combat_policy_kl=combat_kl_sum / combat_choices if combat_choices > 0 else None,
        between_combat_policy_kl=between_kl_sum / between_choices if between_choices > 0 else None,
        policy_decision_count=policy_decisions,
        critic_decisions=critic_decisions,
        did_update=has_grads,
        device_batch_count=len(batches),
        actor_gradient_norm=None if grad_stats is None else grad_stats.actor_gradient_norm,
        actor_gradient_clip_scale=None if grad_stats is None else grad_stats.actor_gradient_clip_scale,
        critic_gradient_norm=None if grad_stats is None else grad_stats.critic_gradient_norm,
        critic_gradient_clip_scale=None if grad_stats is None else grad_stats.critic_gradient_clip_scale,
        combat_entropy=combat_ent_sum / combat_choices if combat_choices > 0 else None,
        between_combat_entropy=between_ent_sum / between_choices if between_choices > 0 else None,
        combat_normalized_entropy=combat_norm_ent_sum / combat_norm_count if combat_norm_count > 0 else None,
        between_combat_normalized_entropy=(
            between_norm_ent_sum / between_norm_count if between_norm_count > 0 else None
        ),
        aligned_critic_heads=aligned_heads,
    )


def _extract_distill_episodes(
    groups: Sequence[RecipeGroupResult],
    plans: Sequence[Any],
) -> list[DistillEpisode]:
    """Collect every valid completed episode (without requiring RLOO within-group variance)."""
    episodes: list[DistillEpisode] = []
    for plan, group in zip(plans, groups, strict=True):
        ascension = int(plan.start.ascension)
        character = str(plan.start.character)
        for report, episode in zip(group.reports, group.episodes, strict=True):
            if report.failure_code is not None or episode is None or not episode.steps:
                continue
            critic_inputs = (
                tuple(episode.critic_inputs)
                if (
                    episode.critic_inputs is not None
                    and len(episode.critic_inputs) == len(episode.steps)
                    and all(item is not None for item in episode.critic_inputs)
                )
                else None
            )
            episodes.append(DistillEpisode(
                steps=episode.steps,
                critic_inputs=cast(Sequence[CriticInputs] | None, critic_inputs),
                critic_credit=episode.critic_credit,
                character=character,
                ascension=ascension,
            ))
    return episodes


async def distill_online(
    model_path: Path,
    training_path: Path,
    experiment: Path,
    *,
    teacher: CheckpointMetadata,
    teacher_source: str | None = None,
    teacher_rollout_rounds: int = DEFAULT_TEACHER_ROLLOUT_ROUNDS,
    emit: Emit,
    debug_validation: bool = False,
    checkpoint_store: Path | CheckpointMirror | None = None,
    checkpoint_every_rounds: int | None = None,
    checkpoint_archive_every_rounds: int | None = None,
    run_id: str | None = None,
    mode: str | None = "distill",
    commit: str | None = None,
    adjustment_note: str | None = None,
) -> None:
    from autospire.gpu_telemetry import training_gpu

    await distill_configured_online(
        ModelConfig.from_json(read_config(model_path)),
        TrainingConfig.from_json(read_config(training_path)),
        experiment,
        teacher=teacher,
        teacher_source=teacher_source,
        teacher_rollout_rounds=teacher_rollout_rounds,
        emit=emit,
        debug_validation=debug_validation,
        checkpoint_store=checkpoint_store,
        telemetry=training_gpu(experiment),
        checkpoint_every_rounds=checkpoint_every_rounds,
        checkpoint_archive_every_rounds=checkpoint_archive_every_rounds,
        run_id=run_id,
        mode=mode,
        commit=commit,
        adjustment_note=adjustment_note,
    )


async def distill_configured_online(
    model_config: ModelConfig,
    configuration: TrainingConfig,
    experiment: Path,
    *,
    teacher: CheckpointMetadata,
    teacher_source: str | None = None,
    teacher_rollout_rounds: int = DEFAULT_TEACHER_ROLLOUT_ROUNDS,
    emit: Emit,
    debug_validation: bool = False,
    checkpoint_store: Path | CheckpointMirror | None = None,
    telemetry: AbstractContextManager[Callable[[], JSONObject] | None] | None = None,
    checkpoint_every_rounds: int | None = None,
    checkpoint_archive_every_rounds: int | None = None,
    run_id: str | None = None,
    mode: str | None = "distill",
    commit: str | None = None,
    adjustment_note: str | None = None,
) -> None:
    """Run independent two-phase online distillation (Teacher rollout -> Student DAgger)."""
    from autospire.gpu_telemetry import CpuUtilizationSampler

    if type(teacher_rollout_rounds) is not int or teacher_rollout_rounds < 0:
        raise ValueError("teacher_rollout_rounds must be a non-negative integer")
    if model_config.critic.act_boss_heads != 4:
        raise ValueError(
            "3-head Critic models are retired for training and distillation students "
            "(read-only inference / frozen --teacher only); use a 4-head V3 student model."
        )

    options = configuration.rloo_options
    memory_budget_mib = configuration.training_memory_budget_mib
    optimizer_config = configuration.optimizer_configuration()
    model_configuration = model_config.to_json()
    learner_session = uuid4().hex
    checkpoints = experiment / "checkpoints"
    evidence = experiment / "rollouts"
    started = perf_counter()
    concurrency = configuration.rollout.concurrency
    rounds = configuration.rounds
    training_seed = configuration.training_seed
    groups_per_round = configuration.groups_per_round
    group_size = configuration.group_size
    planned_runs = groups_per_round * group_size
    decision_budget = configuration.engine.decision_budget
    _validate_character_experts(model_config, configuration)
    teacher_model_config = ModelConfig.from_json(teacher.model_configuration)
    _validate_character_experts(teacher_model_config, configuration)
    curriculum_enabled = configuration.curriculum is not None
    scheduled_openings = curriculum_enabled or configuration.rollout_characters != (configuration.engine.character,)
    store = (
        CheckpointStore(checkpoint_store, experiment, configuration.fields)
        if isinstance(checkpoint_store, Path)
        else checkpoint_store
    )
    _configure_memory()

    notify = emit
    with (
        ExperimentLock(experiment),
        telemetry if telemetry is not None else nullcontext() as gpu_snapshot,
        ThreadPoolExecutor(max_workers=1, thread_name_prefix="autospire-housekeeper") as housekeeper,
        _round_json_writer(housekeeper) as write_evidence,
        ThreadPoolExecutor(max_workers=host_workers().host, thread_name_prefix="autospire-host") as host_pool,
        (experiment / "events.jsonl").open("ab", buffering=0) as events,
        DeviceExecutor("autospire-learner", default_device()) as learner,
    ):
        def emit(event: JSONValue) -> None:
            if isinstance(event, dict) and event.get("type") not in TRANSIENT_TRAINING_EVENT_TYPES:
                event = {**event, "timestamp": datetime.now(UTC).isoformat(timespec="milliseconds")}
                line = json.dumps(event, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
                events.write(line + b"\n")
            notify(event)

        async def run_learner[Result](work: Callable[[], Result]) -> Result:
            return await asyncio.get_running_loop().run_in_executor(learner, work)

        attempts = _attempt_directories(evidence)
        engine = EngineOptions.from_config(configuration.engine)
        async with RecipeCollector(
            engine, concurrency=concurrency, critic_inputs=True, host_executor=host_pool,
        ) as collector:
            catalog = await collector.load_catalog()
            vocabulary = recipe_vocabulary(catalog)
            move_id, critic_move_count = await collector.bind_critic_vocabulary(vocabulary)
            checkpoint_vocabulary = checkpoint_vocabulary_metadata(
                vocabulary.message, move_id, critic_move_count,
            )
            vocab_numeric_ids = numeric_symbol_ids(vocabulary.message)

            def policy_id(optimizer_updates: int) -> str:
                return f"{learner_session}:{optimizer_updates}"

            def init_student_and_teacher() -> tuple[RecipePolicy, MoonlightOptimizer, FrozenTeacher]:
                torch.manual_seed(training_seed)
                student_model = recipe_policy(
                    vocabulary.table_size,
                    model_config,
                    critic_move_count=critic_move_count,
                    numeric_symbol_ids=vocab_numeric_ids,
                )
                opt = make_optimizer(student_model, optimizer_config)
                frozen_teacher = FrozenTeacher.from_checkpoint(
                    teacher,
                    student_vocabulary=vocabulary,
                    student_critic_move_count=critic_move_count,
                    device=student_model.device,
                )
                materialize()
                return student_model, opt, frozen_teacher

            model, optimizer, frozen_teacher = await run_learner(init_student_and_teacher)
            version = PolicyVersion(0, 0, policy_id(0))
            inherited_curriculum = _inherit_curriculum(teacher, configuration)
            training_state = TrainingState(
                version=version,
                curriculum=inherited_curriculum,
                ready=learner.ready(),
                evaluated_round=0,
            )

            resolved_checkpoint_every = (
                checkpoint_every_rounds if checkpoint_every_rounds is not None else configuration.checkpoint_every_rounds
            )
            resolved_checkpoint_archive = (
                checkpoint_archive_every_rounds
                if checkpoint_archive_every_rounds is not None
                else configuration.checkpoint_archive_every_rounds
            )
            publisher = CheckpointPublisher(
                directory=checkpoints,
                mirror=store,
                learner=learner,
                emit=emit,
                model=model,
                optimizer=optimizer,
                model_configuration=model_configuration,
                vocabulary=checkpoint_vocabulary,
                optimizer_configuration=optimizer_config,
                configuration=configuration,
                local=None,
                confirmed=None,
                checkpoint_every_rounds=resolved_checkpoint_every,
                checkpoint_archive_every_rounds=resolved_checkpoint_archive,
                experiment_kind="distill",
            )
            await publisher.publish(training_state, "initial")

            def make_actor_model():
                torch.manual_seed(training_seed)
                return sampling_policy(
                    vocabulary.table_size, model_config, numeric_symbol_ids=vocab_numeric_ids,
                )

            target_width = configuration.rollout.target_batch_width
            actor_context = RecipeActor(
                make_actor_model,
                width=min(target_width, concurrency),
                concurrency=concurrency,
                wait_seconds=configuration.rollout.wait_seconds,
                work_limit=configuration.rollout.work_limit,
            )
            teacher_actor = TeacherRolloutActor(
                frozen_teacher,
                executor=learner,
                width=min(target_width, concurrency),
                wait_seconds=configuration.rollout.wait_seconds,
                work_limit=configuration.rollout.work_limit,
                model=model,
                host_executor=collector._host_executor,
            )

            async with actor_context as actor, _round_gc() as collect_between_rounds:
                if model.device.type == "cuda":
                    from autospire.runtime import require_free_threaded_runtime

                    require_free_threaded_runtime()
                _write_model_graph_preview(experiment, model, model_config)
                started_payload = _started_event(
                    experiment=experiment,
                    model=model,
                    model_config=model_config,
                    model_configuration=model_configuration,
                    configuration=configuration,
                    optimizer_config=optimizer_config,
                    version=version,
                    move_id=move_id,
                    critic_move_count=critic_move_count,
                    scheduled_openings=scheduled_openings,
                    checkpoint_every_rounds=resolved_checkpoint_every,
                    checkpoint_archive_every_rounds=resolved_checkpoint_archive,
                    elapsed_seconds=perf_counter() - started,
                    run_id=run_id,
                    mode=mode,
                    commit=commit,
                    adjustment_note=adjustment_note,
                )
                started_payload.update({
                    "teacher_source": teacher_source if teacher_source is not None else str(teacher.directory),
                    "teacher_round": teacher.completed_rounds,
                    "teacher_rollout_rounds": teacher_rollout_rounds,
                    "teacher_model_configuration": teacher.model_configuration,
                    "distill_aligned_critic_heads": min(frozen_teacher.act_boss_heads, model.critic.act_boss_heads),
                })
                emit(started_payload)

                installed: str | None = None
                owner_tag_size = model.scene_encoder.owner_tag_perm.numel()

                async def install_student(behavior: TrainingState, *, perm_round: int | None = None) -> None:
                    nonlocal installed
                    perm = (
                        _derive_owner_tag_perm(training_seed, perm_round, owner_tag_size)
                        if perm_round is not None
                        else None
                    )
                    if installed != behavior.version.policy_id:
                        def load() -> None:
                            if behavior.ready is not None:
                                torch.cuda.current_stream().wait_event(behavior.ready)
                            install_actor_weights(actor.model, model, owner_tag_perm=perm)

                        await actor.run(load)
                        installed = behavior.version.policy_id
                    elif perm is not None:
                        await actor.run(lambda: actor.model.scene_encoder.set_owner_tag_perm(perm))

                async def evaluate() -> None:
                    nonlocal training_state
                    current = training_state
                    completed = current.version.completed_rounds
                    if not _evaluation_due(configuration, completed) or completed == current.evaluated_round:
                        return
                    receipts = dict(current.evaluation_receipts or {})
                    try:
                        await install_student(current)
                        saved_perm = await actor.run(
                            lambda: actor.model.scene_encoder.owner_tag_perm.detach().cpu().clone(),
                        )
                        await actor.run(
                            lambda: actor.model.scene_encoder.set_owner_tag_perm(
                                torch.arange(actor.model.scene_encoder.owner_tag_perm.numel(), dtype=torch.long)
                            )
                        )
                        try:
                            reports = await evaluate_recipes(
                                experiment,
                                current.version,
                                actor,
                                vocabulary,
                                configuration,
                                emit,
                                targets=current.curriculum.evaluation_targets(),
                                collector=collector,
                                concurrency=concurrency,
                                receipts=receipts,
                                debug_validation=debug_validation,
                            )
                        finally:
                            await actor.run(lambda: actor.model.scene_encoder.set_owner_tag_perm(saved_perm))
                        training_state, promoted = _evaluated_state(current, reports, emit, curriculum_enabled)
                    except (Exception, asyncio.CancelledError) as error:
                        training_state = replace(current, evaluation_receipts=receipts or None)
                        if not isinstance(error, asyncio.CancelledError):
                            await publisher.publish(training_state, "evaluation_error")
                        raise
                    await publisher.publish_if_due(training_state, final=completed == rounds, promoted=promoted)

                async def seal_graphs() -> None:
                    def seal() -> torch.cuda.Event | None:
                        actor.model.scene.seal_cuda_graphs()
                        return torch.cuda.current_stream().record_event() if learner.stream is not None else None

                    sealed = await actor.run(seal)
                    if sealed is not None:
                        assert learner.stream is not None
                        learner.stream.wait_event(sealed)

                process_peak = memory_peak()
                opening_length_ema: dict[tuple[str, int], float] = {}
                cpu_sampler = CpuUtilizationSampler()
                last_commit = perf_counter()
                cpu_sampler.sample()
                committing: asyncio.Task[TrainingState] | None = None

                async def commit_round(
                    round_index: int,
                    state: TrainingState,
                    *,
                    distill_phase: str,
                    behavior_policy_id: str,
                    behavior_updates: int,
                    round_perm: torch.Tensor,
                    round_started: float,
                    attempt: Path,
                    summary: JSONObject,
                    observations: list[Any],
                    distill_episodes: list[DistillEpisode],
                ) -> TrainingState:
                    nonlocal last_commit, process_peak
                    emit({
                        "type": "rloo_update_started",
                        "round": round_index,
                        "distill_phase": distill_phase,
                        "valid_runs": summary["valid_runs"],
                        "mean_native_progress": summary["mean_native_progress"],
                        "mean_return": summary["mean_return"],
                    })

                    def _run_distill_update() -> tuple[DistillMetrics, float, JSONObject, TrainingState]:
                        update_started = perf_counter()
                        model.scene_encoder.set_owner_tag_perm(round_perm)
                        distill_metrics = train_distill_step(
                            model,
                            frozen_teacher,
                            optimizer,
                            distill_episodes,
                            combat_policy_share=options.combat_policy_share,
                            critic_trunk_grad_scale=options.critic_trunk_grad_scale,
                            max_grad_norm=options.max_grad_norm,
                            critic_max_grad_norm=options.critic_max_grad_norm,
                            training_memory_budget_bytes=memory_budget_mib * _MIB,
                            debug_validation=debug_validation,
                            executor=collector._host_executor,
                        )
                        rates = optimizer_learning_rates(optimizer) if distill_metrics.did_update else {}
                        next_updates = state.version.optimizer_updates + int(distill_metrics.did_update)
                        next_policy_id = (
                            policy_id(next_updates)
                            if distill_metrics.did_update
                            else state.version.policy_id
                        )
                        updated_state = replace(
                            state,
                            version=PolicyVersion(round_index, next_updates, next_policy_id),
                            curriculum=state.curriculum.observe(observations),
                            ready=learner.ready(),
                            evaluation_receipts=None,
                        )
                        return distill_metrics, perf_counter() - update_started, rates, updated_state

                    distill_metrics, update_seconds, rates, updated = await run_learner(_run_distill_update)
                    summary.update(distill_metrics.to_json())
                    summary["update_seconds"] = update_seconds
                    summary.update(rates)
                    if gpu_snapshot is not None:
                        summary["gpu"] = gpu_snapshot()
                    cpu_util = cpu_sampler.sample()
                    if cpu_util is not None:
                        summary["cpu_utilization"] = cpu_util

                    metrics_path = attempt / "metrics.json"
                    write_evidence(metrics_path, {
                        "round": round_index,
                        "distillPhase": distill_phase,
                        "behaviorPolicyID": behavior_policy_id,
                        "eligibleGroups": summary["eligible_groups"],
                        "behaviorOptimizerUpdates": behavior_updates,
                        "learnerOptimizerUpdatesBefore": state.version.optimizer_updates,
                        "captureAndQualificationWallSeconds": summary["capture_seconds"],
                        "updateWallSeconds": update_seconds,
                        "trainingMemoryBudgetMiB": memory_budget_mib,
                        "summary": summary,
                    })

                    saved, checkpoint_seconds = None, 0.0
                    if not _evaluation_due(configuration, round_index):
                        saved, checkpoint_seconds = await publisher.publish_if_due(
                            updated, final=round_index == rounds,
                        )

                    committed = perf_counter()
                    elapsed = committed - round_started
                    interval = committed - last_commit
                    last_commit = committed
                    round_peak = memory_peak()
                    process_peak = max(process_peak, round_peak)
                    reset_memory_peak()
                    decisions = distill_metrics.policy_decision_count if distill_metrics.did_update else 0
                    emit({
                        "type": "rloo_round_committed",
                        "round": round_index,
                        "checkpoint": str(saved) if saved else None,
                        "policy_id": updated.version.policy_id,
                        "eligible_groups": summary["eligible_groups"],
                        "behavior_policy_id": behavior_policy_id,
                        "behavior_optimizer_updates": behavior_updates,
                        "optimizer_updates": updated.version.optimizer_updates,
                        "commit_interval_seconds": interval,
                        "committed_policy_decisions": decisions,
                        "committed_policy_decisions_per_second": decisions / interval if interval > 0 else 0.0,
                        "round_wall_seconds": elapsed,
                        "checkpoint_wall_seconds": checkpoint_seconds,
                        "elapsed_seconds": committed - started,
                        "round_peak_device_active_bytes": round_peak,
                        "peak_device_active_bytes": process_peak,
                        "device_active_bytes": memory_active(),
                        "device_cache_bytes": memory_cache(),
                        "metrics": str(metrics_path),
                        "summary": summary,
                    })
                    return updated

                async def drain_commit() -> None:
                    nonlocal committing, training_state
                    if committing is not None:
                        training_state = await asyncio.shield(committing)
                        committing = None

                try:
                    for round_index in range(1, rounds + 1):
                        distill_phase = (
                            "teacher_rollout" if round_index <= teacher_rollout_rounds else "student_dagger"
                        )
                        round_started = perf_counter()
                        attempt = next(attempts)
                        if distill_phase == "teacher_rollout":
                            behavior_policy_id = teacher.online_policy_id or f"teacher:round-{teacher.completed_rounds}"
                            behavior_updates = teacher.optimizer_updates
                            active_actor: Any = teacher_actor
                            teacher_actor.reset_metrics()
                            teacher_actor.set_width(min(target_width, concurrency))
                            round_perm = _derive_owner_tag_perm(training_seed, round_index, owner_tag_size)
                        else:
                            await install_student(training_state, perm_round=round_index)
                            behavior_policy_id = training_state.version.policy_id
                            behavior_updates = training_state.version.optimizer_updates
                            active_actor = actor
                            actor.reset_metrics()
                            actor.set_width(min(target_width, concurrency))
                            round_perm = await actor.run(
                                lambda: actor.model.scene_encoder.owner_tag_perm.detach().cpu().clone(),
                            )

                        write_json(attempt / "attempt.json", {
                            "round": round_index,
                            "distill_phase": distill_phase,
                            "behavior_policy_id": behavior_policy_id,
                            "behavior_optimizer_updates": behavior_updates,
                        })
                        emit({
                            "type": "rloo_round_started",
                            "round": round_index,
                            "planned_runs": planned_runs,
                            "distill_phase": distill_phase,
                        })

                        targets = (
                            training_state.curriculum.targets(round_index, groups_per_round)
                            if scheduled_openings
                            else (None,) * groups_per_round
                        )
                        openings = [
                            (f"GRP-{training_seed:X}-{round_index}-{index}", target)
                            for index, target in enumerate(targets, 1)
                        ]
                        plans = await collector.prepare_round(
                            openings, group_size, policy_id=behavior_policy_id, policy_seed=training_seed,
                        )
                        opening_priority = (
                            training_state.curriculum.frontier_mean_decisions()
                            if curriculum_enabled
                            else opening_length_ema
                        )
                        collection = await collector.collect_recipe_round(
                            attempt,
                            plans,
                            vocabulary=vocabulary,
                            write_summary=write_evidence,
                            decision_budget=decision_budget,
                            policy_id=behavior_policy_id,
                            actor=active_actor,
                            rollout_concurrency=concurrency,
                            debug_validation=debug_validation,
                            on_slot_finished=lambda completed, round_index=round_index: emit({
                                "type": "rloo_rollout_progress",
                                "round": round_index,
                                "completed_runs": completed,
                                "planned_runs": planned_runs,
                            }),
                            opening_priority=opening_priority,
                            need_successor=False,
                        )
                        if not curriculum_enabled:
                            _update_opening_length_ema(opening_length_ema, collection.groups, plans, decision_budget)
                        capture_ready = perf_counter()

                        events_buffer: list[JSONValue] = []
                        _, _, _, summary, observations = _round_objectives(
                            collection.groups,
                            plans,
                            evidence=attempt / "groups.json",
                            round_index=round_index,
                            emit=events_buffer.append,
                            track_curriculum=curriculum_enabled,
                            decision_budget=decision_budget,
                            pure_victory=options.pure_victory,
                        )
                        for event in events_buffer:
                            emit(event)
                        distill_episodes = _extract_distill_episodes(collection.groups, plans)
                        qual_ready = perf_counter()
                        summary["qualification_seconds"] = qual_ready - capture_ready
                        summary["capture_seconds"] = qual_ready - round_started
                        summary["distill_phase"] = distill_phase

                        await drain_commit()
                        # Refresh actor weights while learner is idle so Phase 2 Capture(r+1) runs
                        # race-free with fresh r-1 weights concurrently alongside Update(r).
                        if distill_phase == "student_dagger" and round_index < rounds:
                            await install_student(training_state)
                        committing = asyncio.create_task(commit_round(
                            round_index,
                            training_state,
                            distill_phase=distill_phase,
                            behavior_policy_id=behavior_policy_id,
                            behavior_updates=behavior_updates,
                            round_perm=round_perm,
                            round_started=round_started,
                            attempt=attempt,
                            summary=summary,
                            observations=observations,
                            distill_episodes=distill_episodes,
                        ))
                        del distill_episodes, collection
                        # Phase 1 shares the learner executor with TeacherRolloutActor, so drain immediately.
                        # Phase 2 (student_dagger) runs actor rollout on its own CUDA stream and overlaps
                        # Capture(r+1) with Update(r) unless an evaluation or final round requires draining.
                        if (
                            distill_phase == "teacher_rollout"
                            or _evaluation_due(configuration, round_index)
                            or round_index == rounds
                        ):
                            await drain_commit()

                        if collect_between_rounds and round_index < rounds and round_index % _GC_INTERVAL == 0:
                            gc.collect()
                        await evaluate()

                    await drain_commit()
                    await evaluate()
                    emit({
                        "type": "rloo_completed",
                        "round": training_state.version.completed_rounds,
                        "target_rounds": rounds,
                        "policy_id": training_state.version.policy_id,
                        "optimizer_updates": training_state.version.optimizer_updates,
                        **({"run_id": run_id} if run_id is not None else {}),
                    })
                except asyncio.CancelledError:
                    emit({"type": "rloo_stopping"})
                    if committing is not None:
                        # A learner thread can still mutate the optimizer after cancellation.
                        training_state = await committing
                        committing = None
                    await seal_graphs()
                    await publisher.publish(training_state, "interrupt")
                    raise
                finally:
                    if committing is not None:
                        with suppress(BaseException):
                            await committing
                    await publisher.close()
