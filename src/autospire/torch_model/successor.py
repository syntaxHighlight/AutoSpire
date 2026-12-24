"""Successor prediction helpers, EMA scene teacher, and pure-PyTorch asymmetric PCGrad."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from itertools import chain
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from autospire.engine import packing as native_slab
from autospire.representation.packing import (
    PackedScenePlan,
    PackedSuccessorPlan,
    PreparedRecipeBatch,
    plan_successor_pack,
    prepare_recipe_batch,
)
from autospire.representation.recipe_steps import PreparedRecipeDecision, RecipeStep
from autospire.representation.scene_layout import SceneEncoding
from kernels.torch_device import ColumnTransfer, to_device
from kernels.torch_scene_attention import PackedSceneAttention, packed_scene_readout_attention

from .action_head import operand_tokens
from .layers import PackedReadout, TransformerLayer, module_list, policy_linear, policy_norm, select_rows
from .recipe_embedding import EntityRecipeEncoder
from .scene_encoder import PreparedScene, SceneEncoder

_RMS_EPS = 1e-6


def effective_difference_weight(
    round_index: int,
    base_weight: float,
    anneal_start: int | None,
    anneal_end: int | None,
) -> float:
    """Compute linearly annealed successor-loss weight for the given training round."""
    if not math.isfinite(base_weight) or base_weight < 0.0:
        raise ValueError(f"base_weight must be finite and >= 0.0, got {base_weight!r}")
    if round_index < 0:
        raise ValueError(f"round_index must be >= 0, got {round_index!r}")
    if (anneal_start is None) != (anneal_end is None):
        raise ValueError(
            f"anneal_start and anneal_end must both be None or both be set, got ({anneal_start!r}, {anneal_end!r})",
        )
    if anneal_start is not None and anneal_end is not None and not (0 <= anneal_start < anneal_end):
        raise ValueError(
            f"anneal bounds must satisfy 0 <= anneal_start < anneal_end, got ({anneal_start!r}, {anneal_end!r})",
        )
    if base_weight <= 0.0:
        return 0.0
    if anneal_start is None or anneal_end is None or round_index <= anneal_start:
        return float(base_weight)
    if round_index >= anneal_end:
        return 0.0
    return float(base_weight) * (anneal_end - round_index) / (anneal_end - anneal_start)


def _unit_rms_norm(rows: torch.Tensor) -> torch.Tensor:
    """Parameter-free per-row RMS normalization for scale-invariant successor targets."""
    values = rows.float()
    return values * torch.rsqrt(torch.mean(values * values, dim=-1, keepdim=True) + _RMS_EPS)


class _PCGradSplit(torch.autograd.Function):
    """Project successor against policy alone, then add the scaled Critic gradient."""

    @staticmethod
    def forward(
        ctx: Any, base: torch.Tensor, cap: float | None, stats_sink: list[torch.Tensor] | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        ctx.cap = cap
        ctx.stats_sink = stats_sink
        ctx.base_dtype = base.dtype
        return base, base, base

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[torch.Tensor, None, None]:
        raw_pol, raw_diff, raw_critic = grad_outputs
        if raw_pol is None:
            raw_pol = torch.zeros_like(raw_diff if raw_diff is not None else raw_critic)
        project = raw_diff is not None and ctx.cap is not None
        report = None
        result = raw_pol.float()
        if project:
            result, report = _PCGradSplit._project(ctx.cap, result, raw_diff.float())
        elif raw_diff is not None:
            result = result + raw_diff.float()
        if raw_critic is not None:
            result = result + raw_critic.float()
        if ctx.stats_sink is not None and report is not None:
            ctx.stats_sink.append(report)
        return result.to(ctx.base_dtype), None, None

    @staticmethod
    def _project(cap: float, g_pol: torch.Tensor, g_diff: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        def denominator(norm: torch.Tensor) -> torch.Tensor:
            # A fixed epsilon biases projection and cosine even for active groups.
            return torch.where(norm == 0, 1.0, norm)

        pol_norm_sq = (g_pol * g_pol).sum()
        pol_norm = torch.sqrt(pol_norm_sq)
        diff_norm = torch.sqrt((g_diff * g_diff).sum())
        dot = (g_diff * g_pol).sum()
        has_pol = pol_norm > 1e-8
        has_both = has_pol & (diff_norm > 1e-8)
        # The auxiliary reporting threshold must not bypass projection of a negative dot.
        conflict = has_pol & (dot < 0.0)
        safe_sq = denominator(pol_norm_sq)
        coefficient = torch.where(conflict, dot / safe_sq, 0.0)
        residual = g_diff - coefficient * g_pol
        # Reorthogonalize before capping. FP32 reduction error in the first
        # coefficient can leave a parallel residual larger than the entire cap.
        correction = torch.where(conflict, (residual * g_pol).sum() / safe_sq, 0.0)
        g_proj = residual - correction * g_pol
        # Compare with local product roundoff, so small signals on independent
        # coordinates survive. Drop only whole unresolved projections: zeroing
        # individual coordinates could put the result back in conflict.
        roundoff = (2 * torch.finfo(torch.float32).eps) * g_diff.abs()
        resolved = (g_proj.abs() > roundoff).sum() > 0
        proj_norm = torch.sqrt((g_proj * g_proj).sum())
        zero = torch.zeros((), dtype=torch.float32, device=g_pol.device)
        one = torch.ones((), dtype=torch.float32, device=g_pol.device)
        # Relative gradient norm cap: ||g_eff|| <= cap * ||g_pol||, and 0 when batch has no policy signal.
        scale = torch.where(
            has_pol & (~conflict | resolved),
            torch.minimum(one, (cap * pol_norm) / denominator(proj_norm)),
            zero,
        )
        g_eff = g_proj * scale
        eff_norm = torch.sqrt((g_eff * g_eff).sum())
        cos = torch.where(has_both, dot / denominator(pol_norm * diff_norm), zero)
        conflict_f = torch.where(has_both & conflict, one, zero)
        safe_pol_norm = denominator(pol_norm)
        raw_ratio = torch.where(has_both, diff_norm / safe_pol_norm, zero)
        eff_ratio = torch.where(has_both, eff_norm / safe_pol_norm, zero)
        has_both_f = torch.where(has_both, one, zero)
        report = torch.stack((cos, conflict_f, raw_ratio, eff_ratio, has_both_f)).detach()
        return g_pol + g_eff, report


@dataclass(slots=True)
class _SceneTeacher:
    """Non-Module container so EMA teacher weights stay outside RecipePolicy.parameters()."""

    entities: EntityRecipeEncoder
    scene_encoder: SceneEncoder

    def refresh_frozen_weights(self) -> None:
        self.entities.publish_compute_weights()
        for layer in self.scene_encoder.projections:
            if layer.weight.is_cuda:
                layer.publish_compute_weights(self.entities.compute_dtype)
            else:
                layer.clear_compute_weights(release=True)

    def weight_views(self) -> dict[str, torch.Tensor]:
        return {**self.entities.state_dict(prefix="entities."), **self.scene_encoder.state_dict(prefix="scene_encoder.")}

    def to(self, device: torch.device) -> None:
        if self.entities.embedding.weight.device != device:
            self.entities.to(device)
            self.scene_encoder.to(device)
            self.refresh_frozen_weights()

    def load(self, weights: Mapping[str, torch.Tensor], *, device: torch.device) -> None:
        self.to(device)
        ent_state: dict[str, torch.Tensor] = {}
        scene_state: dict[str, torch.Tensor] = {}
        for key, value in weights.items():
            module, name = key.split(".", 1)
            target = ent_state if module == "entities" else scene_state
            target[name] = value.to(device=device)
        self.entities.load_state_dict(ent_state, strict=True)
        self.scene_encoder.load_state_dict(scene_state, strict=True)
        self.refresh_frozen_weights()


@dataclass(frozen=True, slots=True, eq=False)
class _PreparedTeacherTargets:
    scene: PreparedScene | None
    batch: PreparedRecipeBatch | None
    transfer: ColumnTransfer | None
    gather: NDArray[np.int32] | None
    bounds: tuple[int, ...]


@dataclass(frozen=True, slots=True, eq=False)
class _PreparedSuccessorBatch:
    decisions: tuple[int, ...]
    plan: PackedSuccessorPlan
    teacher: _PreparedTeacherTargets
    attention: PackedSceneAttention | None
    arrays: tuple[NDArray[np.int64], ...]
    transfer: ColumnTransfer | None


def prepare_teacher_targets(
    steps: Sequence[RecipeStep], *, scene_encoder: SceneEncoder, device: torch.device,
) -> _PreparedTeacherTargets:
    """Pure-CPU scene & slab packing for detached EMA successor targets."""
    real = [
        (i, step.target_recipes, step.target_encoding) for i, step in enumerate(steps)
        if step.target_recipes is not None and step.target_encoding is not None
    ]
    scene = None
    batch = None
    transfer = None
    real_info: dict[int, tuple[int, SceneEncoding]] = {}
    if real:
        rows = [recipes for _, recipes, _ in real]
        scene = scene_encoder.prepare([layout for _, _, layout in real])
        slab = native_slab.pack(device, (scene.indices,), (scene.weights,), rows=rows)
        batch = prepare_recipe_batch(rows) if slab is None else slab.recipes
        transfer = None if slab is None else slab.transfer
        for idx, (i, _, layout) in enumerate(real):
            real_info[i] = (scene.starts[idx], layout)

    gather_parts: list[NDArray[np.int32]] = []
    bounds = [0]
    for i, step in enumerate(steps):
        native = len(step.visible_target_rows)
        removed = len(step.visible_removed_rows)
        if native:
            e_start, layout = real_info[i]
            assert layout.output_rows is not None
            gather_parts.append(np.asarray(layout.output_rows[:native], dtype=np.int32) + (1 + e_start))
        if removed:
            gather_parts.append(np.zeros(removed, dtype=np.int32))
        bounds.append(bounds[-1] + native + removed)
    gather = np.concatenate(gather_parts) if gather_parts else None
    return _PreparedTeacherTargets(scene, batch, transfer, gather, tuple(bounds))


@torch.no_grad()
def successor_targets_from_prepared(
    prepared: _PreparedTeacherTargets, *, teacher: _SceneTeacher, removed: torch.Tensor,
    width: int, device: torch.device,
) -> torch.Tensor:
    teacher.to(device)
    if prepared.gather is None:
        return torch.zeros((0, width), dtype=torch.float32, device=device)
    source_parts: list[torch.Tensor] = [removed.detach().float()[None]]
    if prepared.scene is not None and prepared.batch is not None:
        uploaded = None if prepared.transfer is None else prepared.transfer.bind(device)
        embeddings = teacher.entities.encode_prepared(prepared.batch, uploaded)
        entities, _ = teacher.scene_encoder.encode_prepared(prepared.scene, embeddings, uploaded)
        source_parts.append(entities.float())
    gather_idx = to_device(prepared.gather, device, dtype=torch.long)
    gathered = torch.cat(source_parts, dim=0)[gather_idx]
    return _unit_rms_norm(gathered)


def prepare_successor_batch(
    plan: PackedScenePlan, actor: tuple[int, ...], successor: tuple[int, ...],
    prepared_decisions: Mapping[int, PreparedRecipeDecision], steps: Sequence[RecipeStep], *,
    entity_offset: int, operation_ids: Mapping[str, int], role_ids: Mapping[str, int],
    scene_encoder: SceneEncoder, successor_order: tuple[int, ...], head_width: int,
    compute_dtype: torch.dtype, device: torch.device,
) -> _PreparedSuccessorBatch:
    succ_plan = plan_successor_pack(
        plan.starts[-1], plan.output_spans, actor, successor, prepared_decisions,
        steps, entity_offset=entity_offset, operation_ids=operation_ids, role_ids=role_ids,
    )
    teacher = prepare_teacher_targets([steps[i] for i in successor], scene_encoder=scene_encoder, device=device)
    pos_parts: list[np.ndarray] = []
    pos_total = 0
    for pos, i in enumerate(successor):
        step = steps[i]
        layout = prepared_decisions[i].scene
        base = succ_plan.starts[pos] + entity_offset
        b_raw = step.visible_before_rows
        r_raw = step.visible_removed_rows
        if b_raw.size and r_raw.size:
            rows_arr = np.concatenate((b_raw, r_raw))
        elif b_raw.size:
            rows_arr = b_raw
        else:
            rows_arr = r_raw
        if rows_arr.size:
            if layout.retained is None:
                local_arr = rows_arr.astype(np.int64, copy=False)
            else:
                local_arr = layout.positions[rows_arr].astype(np.int64, copy=False)
            assert not (local_arr < 0).any(), f"Missing supervised row in decision {i}"
            pos_parts.append(local_arr + base)
            pos_total += int(local_arr.size)
        assert pos_total == teacher.bounds[pos + 1], f"Misaligned targets for decision {i}"
    positions_arr = np.concatenate(pos_parts) if pos_parts else np.empty(0, dtype=np.int64)
    counts = np.diff(np.asarray(teacher.bounds, dtype=np.int64))
    owners = np.repeat(np.arange(len(successor), dtype=np.int64), counts)
    succ_arrays = tuple(
        np.asarray(arr, dtype=np.int64)
        for arr in (
            succ_plan.op_ids, succ_plan.row_roles, succ_plan.row_base_indices,
            succ_plan.scalar_roles, succ_plan.scalar_values, succ_plan.gather, positions_arr, owners, counts,
        )
    )
    succ_slab = native_slab.pack(device, tuple(arr if len(arr) else None for arr in succ_arrays))
    # Only layers before the final readout attend over every successor row.
    succ_attention = None
    if len(successor_order) > 1:
        succ_attention = PackedSceneAttention.for_layout(
            succ_plan.starts, head_width=head_width, dtype=compute_dtype, device=device,
        ).prepare()
    return _PreparedSuccessorBatch(
        successor, succ_plan, teacher, succ_attention, succ_arrays,
        None if succ_slab is None else succ_slab.transfer,
    )


def successor_tokens(
    base: torch.Tensor, plan: PackedSuccessorPlan, columns: tuple[torch.Tensor, ...], *,
    device: torch.device, width: int, operation_embeddings: nn.Embedding, role_embeddings: nn.Embedding,
    scalar_weight: torch.Tensor, position_weight: torch.Tensor,
) -> torch.Tensor:
    """Gather action-conditioned successor scenes from the prepared training columns."""
    ops, r_roles, r_vals, s_roles, s_vals, gather_idx = columns
    base_fp32 = base.float()

    pool_parts: list[torch.Tensor] = [base_fp32]
    if plan.op_ids:
        pool_parts.append(select_rows(operation_embeddings.weight, ops).float())
    if plan.row_roles:
        pool_parts.append(operand_tokens(
            "row", r_roles, r_vals, 0,
            role_embeddings=role_embeddings, width=width,
            scalar_weight=scalar_weight, position_weight=position_weight, source=base_fp32,
        ))
    if plan.scalar_roles:
        pool_parts.append(operand_tokens(
            "scalar", s_roles, s_vals, 0,
            role_embeddings=role_embeddings, width=width,
            scalar_weight=scalar_weight, position_weight=position_weight,
        ))
    pool_parts.append(torch.zeros((1, width), dtype=torch.float32, device=device))

    return select_rows(torch.cat(pool_parts, dim=0), gather_idx)


class SuccessorHead(nn.Module):
    """Thin successor-scene prediction head with optional detached EMA scene teacher."""

    def __init__(self, width: int, heads: int, layers: int, hidden: int, order: tuple[int, ...]) -> None:
        super().__init__()
        self.width = width
        self.order = order
        self.blocks = module_list(TransformerLayer(width, heads, hidden) for _ in range(layers))
        self.norm = nn.RMSNorm(width, eps=1e-5)
        self.out = nn.Linear(width, width)
        self._teacher: _SceneTeacher | None = None

    def initialize_teacher(
        self, entities: EntityRecipeEncoder, scene_encoder: SceneEncoder, device: torch.device,
    ) -> _SceneTeacher:
        teacher = self._teacher
        if teacher is None:
            entities_copy = deepcopy(entities)
            scene_copy = deepcopy(scene_encoder)
            entities_copy.requires_grad_(False)
            scene_copy.requires_grad_(False)
            teacher = _SceneTeacher(entities_copy, scene_copy)
            teacher.refresh_frozen_weights()
            self._teacher = teacher
        teacher.to(device)
        return teacher

    @torch.no_grad()
    def advance_ema(
        self, entities: EntityRecipeEncoder, scene_encoder: SceneEncoder, decay: float, device: torch.device,
    ) -> None:
        teacher = self.initialize_teacher(entities, scene_encoder, device)
        targets: list[torch.Tensor] = list(chain(teacher.entities.parameters(), teacher.scene_encoder.parameters()))
        sources: list[torch.Tensor] = list(chain(entities.parameters(), scene_encoder.parameters()))
        # Match the existing multiply/add rounding order, including at decay = 0.
        torch._foreach_mul_(targets, decay)
        torch._foreach_add_(targets, sources, alpha=1.0 - decay)
        teacher.refresh_frozen_weights()

    @torch.no_grad()
    def targets_from_prepared(
        self, prepared: _PreparedTeacherTargets, *, entities: EntityRecipeEncoder,
        scene_encoder: SceneEncoder, removed: torch.Tensor, device: torch.device,
    ) -> torch.Tensor:
        teacher = self._teacher or _SceneTeacher(entities, scene_encoder)
        return successor_targets_from_prepared(
            prepared, teacher=teacher, removed=removed, width=self.width, device=device,
        )

    def losses(
        self, base: torch.Tensor, batch: _PreparedSuccessorBatch, targets: torch.Tensor, *,
        device: torch.device, compute_dtype: torch.dtype,
        operation_embeddings: nn.Embedding, role_embeddings: nn.Embedding,
        scalar_weight: torch.Tensor, position_weight: torch.Tensor,
    ) -> torch.Tensor:
        if batch.transfer is not None:
            uploaded = batch.transfer.bind(device)
            empty = torch.empty(0, dtype=torch.long, device=device)
            columns = tuple(uploaded[arr] if len(arr) else empty for arr in batch.arrays)
        else:
            columns = native_slab.upload_indices(batch.arrays, device)
        positions, owners, counts = columns[-3:]
        tokens = successor_tokens(
            base, batch.plan, columns[:-3],
            device=device, width=self.width, operation_embeddings=operation_embeddings,
            role_embeddings=role_embeddings, scalar_weight=scalar_weight, position_weight=position_weight,
        )
        readout = packed_scene_readout_attention(batch.plan.starts, batch.teacher.bounds, device=device)
        if len(self.order) > 1:
            assert batch.attention is not None
            attention = batch.attention.bind()
            for index in self.order[:-1]:
                block = self.blocks[index]
                tokens = block.forward_packed(tokens, attention, compute_dtype=compute_dtype)
        last_block = self.blocks[self.order[-1]]
        dtype = compute_dtype if tokens.is_cuda else torch.float32
        output = last_block.forward_packed(tokens, PackedReadout(positions, readout), compute_dtype=dtype)
        projected = policy_linear(self.out, policy_norm(self.norm, output.to(dtype))).float()
        diff = projected - targets
        row_mse = torch.mean(diff * diff, dim=-1)
        summed = torch.zeros((len(batch.decisions),), dtype=torch.float32, device=device)
        summed.index_add_(0, owners, row_mse)
        return summed / counts
