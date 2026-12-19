"""Shared scene Transformer, contextual interactive action heads, thin successor head, and causal history."""

from __future__ import annotations

from bisect import bisect_left
from collections import Counter
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, replace
from itertools import accumulate, chain, pairwise
from operator import attrgetter
from typing import Any, Self

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from torch import nn

from autospire.config import (
    DEFAULT_CRITIC_TRUNK_GRAD_SCALE,
    DEFAULT_NONCOMBAT_MAP_DEPTH,
    CharacterExpertsConfig,
    CriticConfig,
    ModelConfig,
    Precision,
    normalize_character_name,
    parse_scene_schedule,
    scene_feed_forward_width,
)
from autospire.critic_inputs import CriticInputs
from autospire.engine import native_slab
from autospire.engine.native_batch import HistoryColumns, IndexColumn
from autospire.json_types import JSONObject
from autospire.recipes import DecisionRecipes, RecipeError
from autospire.representation.packing import (
    PackedActionBatch,
    PackedCriticAnchors,
    PackedScenePlan,
    PackedSettledBatch,
    PackedSuccessorPlan,
    PreparedRecipeBatch,
    concat_prepared_recipe_batches,
    history_records,
    pack_decision_actions,
    pack_settled_steps,
    plan_critic_anchors,
    plan_scene_gather,
    plan_settled_steps,
    plan_successor_pack,
    prepare_decision,
    prepare_recipe_batch,
)
from autospire.representation.planning import RecipeDecisionWork, decision_columns
from autospire.representation.recipe_steps import (
    ActionRoutes,
    PreparedRecipeDecision,
    RecipeStep,
    RecipeTargets,
    forced_recipe_action,
)
from autospire.representation.scene_layout import SceneEncoding, SceneLayout
from autospire.representation.symbols import validate_symbols
from autospire.training.batching import RecipeTrainingMemory
from autospire.training.rloo_math import TrainingBatchLosses, TrainingLossRequest
from kernels.actor import root_cdf, use_actor_kernels, use_scene_kernels
from kernels.torch_device import ColumnTransfer, DeviceColumns, pack_indices_to_device, to_device
from kernels.torch_scene_attention import (
    PackedSceneAttention,
    packed_scene_readout_attention,
    packed_scene_readout_uses_padding,
    training_scene_spans,
)

from .critic import CriticHead, CriticLayout, PreparedCriticBatch
from .frozen_weights import FrozenLinear, refresh_copy
from .history import CausalCache, HistoryEncoder, PreparedEpisodes, PreparedHistory
from .layers import (
    FrozenFFN,
    PackedReadout,
    TransformerLayer,
    TransformerStack,
    clear_training_weights,
    module_list,
    pad_tokens,
    policy_linear,
    policy_norm,
    refresh_training_weights,
    select_rows,
    sinusoidal_positions,
)
from .recipe_embedding import EntityRecipeEncoder
from .scene_encoder import PreparedScene, SceneEncoder
from .visible_round import VisibleRound

__all__ = [
    "PreparedCriticInputs", "PreparedRecipeDecision", "PreparedTrainingBatch", "RecipePolicy", "RecipePolicyDecision",
    "RecipeStep", "RecipeTargets", "forced_recipe_action",
    "draw_key", "uniform_from_key",
]

_RMS_EPS = 1e-6

type _StepMetadata = tuple[RecipeStep, bool, bool]


def _mix64(value: int) -> int:
    z = (value + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF


def draw_key(key: int) -> int:
    """Derive a single 64-bit action sampling key from the decision key."""
    return _mix64((key + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF)


def uniform_from_key(key: int) -> float:
    """Map an integer RNG key deterministically to a uniform float in [0, 1)."""
    return (_mix64(key & 0xFFFFFFFFFFFFFFFF) >> 11) * (1.0 / (1 << 53))


def _root_uniforms(keys: Sequence[int]) -> NDArray[np.float32]:
    # Store distance from the nearer endpoint in the shared FP32 slab.
    # Tiny upper-tail draws stay distinct instead of rounding to 1. Greedy is -1.
    draws = (uniform_from_key(key) for key in keys)
    return np.fromiter((u - 1.0 if 0.5 < u < 1.0 else u for u in draws), dtype=np.float32, count=len(keys))


def _unit_rms_norm(rows: torch.Tensor) -> torch.Tensor:
    """Parameter-free per-row RMS normalization for scale-invariant successor targets."""
    values = rows.float()
    return values * torch.rsqrt(torch.mean(values * values, dim=-1, keepdim=True) + _RMS_EPS)


class _ScaleGrad(torch.autograd.Function):
    """Identity in the forward pass. Scale only the gradient entering the shared trunk."""

    @staticmethod
    def forward(ctx: Any, rows: torch.Tensor, scale: float) -> torch.Tensor:
        ctx.scale = scale
        return rows

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[torch.Tensor, None]:
        gradient, = grad_outputs
        return gradient * ctx.scale, None


def _split_pcgrad(
    output: torch.Tensor, cap: float | None, stats: list[torch.Tensor] | None, stops: tuple[int, ...],
    actor: Sequence[int], successor: Sequence[int], starts: tuple[int, ...],
    critic_stats: list[torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Map decision boundaries to real packed rows, excluding inactive metadata and padding."""
    groups = []
    begin = 0
    for end in (*stops, actor[-1] + 1):
        count = starts[bisect_left(actor, end)] - starts[bisect_left(actor, begin)]
        groups.append((count, bisect_left(successor, begin) < bisect_left(successor, end)))
        begin = end
    return _PCGradSplit.apply(output[:starts[-1]], cap, stats, tuple(groups), critic_stats)


class _PCGradSplit(torch.autograd.Function):
    """Project successor against policy alone, then add the scaled Critic gradient."""

    @staticmethod
    def forward(
        ctx: Any, base: torch.Tensor, cap: float | None, stats_sink: list[torch.Tensor] | None,
        groups: tuple[tuple[int, bool], ...] = (), critic_stats: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        ctx.groups = groups or ((len(base), True),)
        ctx.cap = cap
        ctx.stats_sink = stats_sink
        ctx.critic_stats = critic_stats
        ctx.base_dtype = base.dtype
        ctx.use_triton = use_scene_kernels(base.device)
        if ctx.use_triton:
            # The usual single microbatch needs only the scalar extent. Prepare
            # any extra logical boundaries before the heads run, never in backward.
            ctx.max_elements = base.numel()
            starts = None
            if cap is not None and len(ctx.groups) > 1:
                sizes = [n * base.shape[1] for n, _ in ctx.groups]
                ctx.max_elements = max(sizes)
                starts = to_device(list(accumulate(sizes, initial=0)), base.device, dtype=torch.int32)
            ctx.save_for_backward(starts)
        return base, base, base

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[torch.Tensor, None, None, None, None]:
        raw_pol, raw_diff, raw_critic = grad_outputs
        if raw_pol is None:
            raw_pol = torch.zeros_like(raw_diff if raw_diff is not None else raw_critic)
        project = raw_diff is not None and ctx.cap is not None
        report_critic = ctx.critic_stats is not None and raw_critic is not None
        reports = None
        if ctx.use_triton and (project or report_critic):
            from kernels._triton_learner import pcgrad

            starts, = ctx.saved_tensors
            result, reports, critic_report = pcgrad(
                raw_pol, raw_diff, raw_critic, ctx.cap, starts, ctx.max_elements, report_critic,
            )
            if critic_report is not None:
                ctx.critic_stats.append(critic_report)
        else:
            result = raw_pol.float()
            if report_critic:
                # Sum these scalars across microbatches before forming the round cosine and ratio.
                p, c = result.flatten(), raw_critic.float().flatten()
                ctx.critic_stats.append(torch.stack((p.dot(c), p.dot(p), c.dot(c))).detach())
            if project:
                result, reports = _PCGradSplit._project(ctx, result, raw_diff.float())
            elif raw_diff is not None:
                result = result + raw_diff
            if raw_critic is not None:
                result = result + raw_critic
        if ctx.stats_sink is not None and reports is not None:
            ctx.stats_sink.extend(row for row, (_, active) in zip(reports.unbind(), ctx.groups, strict=True) if active)
        return result.to(ctx.base_dtype), None, None, None, None

    @staticmethod
    def _project(ctx: Any, g_pol: torch.Tensor, g_diff: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        lengths = [n for n, _ in ctx.groups]

        def reduce_groups(values: torch.Tensor) -> torch.Tensor:
            # Keep each original FP32 reduction intact. Only the scalar algebra is batched.
            if len(lengths) == 1:
                return values.sum().reshape(1)
            return torch.stack([part.sum() for part in values.split(lengths)])

        def broadcast(values: torch.Tensor) -> torch.Tensor:
            if len(lengths) == 1:
                return values
            return torch.cat([v.expand(n, 1) for v, n in zip(values.unbind(), lengths, strict=True)])

        def denominator(norm: torch.Tensor) -> torch.Tensor:
            # A fixed epsilon biases projection and cosine even for active groups.
            return torch.where(norm == 0, 1.0, norm)

        pol_norm_sq = reduce_groups(g_pol * g_pol)
        pol_norm = torch.sqrt(pol_norm_sq)
        diff_norm = torch.sqrt(reduce_groups(g_diff * g_diff))
        dot = reduce_groups(g_diff * g_pol)
        has_pol = pol_norm > 1e-8
        has_both = has_pol & (diff_norm > 1e-8)
        # The auxiliary reporting threshold must not bypass projection of a negative dot.
        conflict = has_pol & (dot < 0.0)
        safe_sq = denominator(pol_norm_sq)
        coefficient = torch.where(conflict, dot / safe_sq, 0.0)
        residual = g_diff - broadcast(coefficient) * g_pol
        # Reorthogonalize before capping. FP32 reduction error in the first
        # coefficient can leave a parallel residual larger than the entire cap.
        correction = torch.where(conflict, reduce_groups(residual * g_pol) / safe_sq, 0.0)
        g_proj = residual - broadcast(correction) * g_pol
        # Compare with local product roundoff, so small signals on independent
        # coordinates survive. Drop only whole unresolved projections: zeroing
        # individual coordinates could put the result back in conflict.
        roundoff = (2 * torch.finfo(torch.float32).eps) * g_diff.abs()
        resolved = reduce_groups(g_proj.abs() > roundoff) > 0
        proj_norm = torch.sqrt(reduce_groups(g_proj * g_proj))
        zero = torch.zeros((), dtype=torch.float32, device=g_pol.device)
        one = torch.ones((), dtype=torch.float32, device=g_pol.device)
        # Relative gradient norm cap: ||g_eff|| <= cap * ||g_pol||, and 0 when batch has no policy signal.
        scale = torch.where(
            has_pol & (~conflict | resolved),
            torch.minimum(one, (ctx.cap * pol_norm) / denominator(proj_norm)),
            zero,
        )
        g_eff = g_proj * broadcast(scale)
        eff_norm = torch.sqrt(reduce_groups(g_eff * g_eff))
        cos = torch.where(has_both, dot / denominator(pol_norm * diff_norm), zero)
        conflict_f = torch.where(has_both & conflict, one, zero)
        safe_pol_norm = denominator(pol_norm)
        raw_ratio = torch.where(has_both, diff_norm / safe_pol_norm, zero)
        eff_ratio = torch.where(has_both, eff_norm / safe_pol_norm, zero)
        has_both_f = torch.where(has_both, one, zero)
        reports = torch.stack((cos, conflict_f, raw_ratio, eff_ratio, has_both_f), dim=1).detach()
        return g_pol + g_eff, reports


@dataclass(slots=True)
class _SceneTeacher:
    """Non-Module container so EMA teacher weights stay outside RecipePolicy.parameters()."""

    entities: EntityRecipeEncoder
    scene_encoder: SceneEncoder

    def refresh_frozen_weights(self) -> None:
        self.entities.refresh_frozen_weights()
        with torch.inference_mode(False), torch.no_grad():
            for layer in self.scene_encoder.projections:
                if layer.weight.is_cuda:
                    layer.refresh(self.entities.compute_dtype)
                else:
                    layer.disable(release=True)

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


@dataclass(frozen=True, slots=True)
class RootSampling:
    width: int
    first: int
    gather: NDArray[np.int64] | None
    last: NDArray[np.int64] | None
    uniforms: NDArray[np.float32]
    draws: tuple[torch.Tensor, torch.Tensor] | None = None
    uploaded: DeviceColumns | None = None


def _root_sampling(
    counts: Sequence[int], starts: Sequence[int], sentinel: int, keys: Sequence[int],
) -> RootSampling:
    width = max(counts)
    gather = last = None
    if min(counts) != width or any(start != starts[0] + i * width for i, start in enumerate(starts)):
        last = np.asarray(counts, dtype=np.int64) - 1
        columns = np.arange(width, dtype=np.int64)
        gather = np.asarray(starts, dtype=np.int64)[:, None] + columns
        gather[columns > last[:, None]] = sentinel
    return RootSampling(width, starts[0], gather, last, _root_uniforms(keys))


@dataclass(frozen=True, slots=True, eq=False)
class PreparedRootBatch:
    entities: PreparedRecipeBatch | tuple[PreparedRecipeBatch, ...]
    scene: PreparedScene
    plan: PackedScenePlan
    actions: PackedActionBatch | None
    sampling: RootSampling
    history: PreparedHistory | None
    attention: PackedSceneAttention | None
    settled: tuple[list[int], list[int], PackedSettledBatch] | None
    transfer: ColumnTransfer | None = None
    uploaded: DeviceColumns | None = None
    raw_scene_layouts: tuple[SceneEncoding, ...] | None = None
    raw_action_items: tuple[PreparedRecipeDecision, ...] | None = None
    raw_settled: tuple[list[int], list[int], Sequence[RecipeStep]] | None = None

    def packed_entities(self) -> PreparedRecipeBatch:
        """Only eager execution needs a contiguous, unpadded entity batch."""
        if isinstance(self.entities, tuple):
            return concat_prepared_recipe_batches(self.entities)
        return self.entities

    def bind(self, device: torch.device) -> PreparedRootBatch:
        """Each replay uploads fresh views on the sampling stream, never the packing worker."""
        if self.transfer is None or (use_scene_kernels(device) and not use_actor_kernels(device)):
            return self
        uploaded = self.transfer.bind(device)
        history = None if self.history is None else replace(self.history, uploaded=uploaded)
        assert self.actions is not None
        draws = (uploaded[self.sampling.uniforms], uploaded[self.actions.root_starts]) if use_actor_kernels(device) else None
        return replace(self, uploaded=uploaded, history=history, sampling=replace(self.sampling, draws=draws, uploaded=uploaded))


@dataclass(frozen=True, slots=True, eq=False)
class _ScenePack:
    tokens: torch.Tensor
    starts: tuple[int, ...]
    output_spans: tuple[tuple[int, int], ...]
    character_slices: tuple[tuple[str, int, int], ...]
    attention: PackedSceneAttention | None


@dataclass(frozen=True, slots=True, eq=False)
class PreparedCriticInputs:
    packed_visible: torch.Tensor
    batch: PreparedCriticBatch
    packed_enemy_anchors: torch.Tensor | None
    packed_room_anchors: torch.Tensor | None


@dataclass(frozen=True, slots=True, eq=False)
class _CriticPlan:
    anchors: PackedCriticAnchors
    layout: CriticLayout
    transfer: ColumnTransfer | None


@dataclass(frozen=True, slots=True, eq=False)
class _PreparedHistoryBatch:
    lengths: tuple[int, ...]
    settled: PackedSettledBatch | None
    history: PreparedHistory | None
    layout: PreparedEpisodes | None
    transfer: ColumnTransfer | None = None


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


@dataclass(frozen=True, slots=True, eq=False)
class PreparedTrainingBatch:
    actor: tuple[int, ...]
    actor_readout_indices: NDArray[np.int64] | None
    scene: PreparedScene | None
    plan: PackedScenePlan | None
    entities: PreparedRecipeBatch | None
    attention_tiles: tuple[tuple[int, PackedSceneAttention], ...]
    policy_items: tuple[PreparedRecipeDecision, ...]
    policy_key_spans: tuple[tuple[int, int], ...]
    policy_output_spans: tuple[tuple[int, int], ...]
    actions: PackedActionBatch | None
    transfer: ColumnTransfer | None
    successor_batch: _PreparedSuccessorBatch | None
    root_indices: NDArray[np.int64] | None
    critic: _CriticPlan | None


@dataclass(frozen=True, slots=True, eq=False)
class RecipePolicyDecision:
    _packed_log_probs: torch.Tensor
    _root_start: int
    _root_stop: int
    prepared: PreparedRecipeDecision
    history: CausalCache | None
    _packed_context: torch.Tensor
    _out_start: int
    _out_stop: int
    _packed_keys: torch.Tensor
    _key_start: int
    _key_stop: int
    _packed_root_entropies: torch.Tensor | None = None
    _decision_index: int = 0

    @property
    def root_log_probs(self) -> torch.Tensor:
        return self._packed_log_probs[self._root_start:self._root_stop]

    @property
    def context_tokens(self) -> torch.Tensor:
        return self._packed_context[self._out_start:self._out_stop]

    @property
    def entity_keys(self) -> torch.Tensor:
        return self._packed_keys[self._key_start:self._key_stop]

    @property
    def command_ordinals(self) -> range:
        return range(self._root_stop - self._root_start)


def _apply_logit_softcap(scores: torch.Tensor, cap: float | None) -> torch.Tensor:
    return scores if cap is None else cap * torch.tanh(scores / cap)


def _entropy_from_log_probs(log_probs: torch.Tensor) -> torch.Tensor:
    probs = torch.exp(log_probs)
    zero = torch.zeros((), dtype=log_probs.dtype, device=log_probs.device)
    return -torch.sum(torch.where(probs > 0, probs * log_probs, zero))


def _embedding_rows(table: nn.Embedding, rows: torch.Tensor) -> torch.Tensor:
    # Dense role, category and control tables have no padding or frequency scaling.
    return table.weight.index_select(0, rows) if rows.is_cuda else table(rows)


def _root_segment_log_softmax(scores: torch.Tensor, owners: torch.Tensor, count: int) -> torch.Tensor:
    maximum = torch.full((count,), -float("inf"), dtype=scores.dtype, device=scores.device)
    maximum.scatter_reduce_(0, owners, scores.detach(), reduce="amax", include_self=True)
    # Keep exactly one unit mass out of each sum. Gather its score with
    # gradients so the winner's derivative also retains the small tail.
    rows = torch.arange(scores.numel(), device=scores.device)
    candidates = torch.where(scores == select_rows(maximum, owners), rows, 0)
    pivot = rows.new_zeros(count).scatter_reduce_(0, owners, candidates, reduce="amax")
    winner = select_rows(pivot, owners)
    # The pivot's own difference is identically zero. Mask its backward
    # path too, avoiding cancellation of two unit gradients in index_add.
    is_winner = rows == winner
    shifted = (scores - select_rows(scores, winner)).masked_fill(is_winner, 0.0)
    tails = torch.zeros_like(maximum)
    tails.index_add_(0, owners, torch.exp(shifted).masked_fill(is_winner, 0.0))
    return shifted - select_rows(torch.log1p(tails), owners)


def _swiglu_pair_score(projected: torch.Tensor, out_proj: nn.Linear) -> torch.Tensor:
    gate, up = projected.float().chunk(2, dim=-1)
    hidden = F.silu(gate) * up
    return policy_linear(out_proj, hidden)[..., 0]


class RecipePolicy(nn.Module):
    configuration: ModelConfig

    def __init__(
        self, table_size: int, width: int, *, operations: Sequence[str], roles: Sequence[str],
        categories: Sequence[str] = (), relation_kinds: Sequence[str] = (),
        compute_dtype: torch.dtype | str = torch.float32, heads: int = 1, schedule: str = "A | B",
        feed_forward: int | None = None,
        history_slots: int = 1, history_layers: int = 1,
        critic: CriticConfig | None = None, critic_move_count: int = 0,
        character_experts: CharacterExpertsConfig | None = None,
        embedding_width: int | None = None, embedding_precision: Precision | None = None,
        history_width: int | None = None, history_heads: int | None = None,
        noncombat_map_depth: int = DEFAULT_NONCOMBAT_MAP_DEPTH,
        logit_softcap: float | None = None,
    ) -> None:
        super().__init__()
        critic_config = CriticConfig() if critic is None else critic
        self.entities = EntityRecipeEncoder(
            table_size, width, compute_dtype, embedding_width=embedding_width, embedding_precision=embedding_precision,
        )
        from autospire.engine.native_routes import _OPERATIONS as _NATIVE_OPS
        from autospire.engine.native_routes import _ROLES as _NATIVE_ROLES

        op_ids = validate_symbols(operations)
        role_ids = validate_symbols(roles)
        self._operation_ids = _NATIVE_OPS if op_ids == _NATIVE_OPS else op_ids
        self._role_ids = _NATIVE_ROLES if role_ids == _NATIVE_ROLES else role_ids
        self._category_ids = validate_symbols(categories)
        self.noncombat_map_depth = noncombat_map_depth
        self.logit_softcap = logit_softcap
        self.scene_encoder = SceneEncoder(width)
        self._scene_teacher: _SceneTeacher | None = None
        self.operation_embeddings = nn.Embedding(len(operations), width)
        self.role_embeddings = nn.Embedding(len(roles), width)
        self.category_embeddings = nn.Embedding(len(categories), width)
        self.scalar_weight = nn.Parameter(torch.randn(width) * width**-0.5)
        self.position_weight = nn.Parameter(torch.randn(width) * width**-0.5)

        # Interactive action head over contextualized scene rows.
        self.action_scorer_in = FrozenLinear(2 * width, 2 * width)
        self.action_scorer_out = nn.Linear(width, 1)
        with torch.no_grad():
            self.action_scorer_out.weight.mul_(0.1)
            self.action_scorer_out.bias.zero_()

        actor, successor = parse_scene_schedule(schedule)
        actor_symbols = validate_symbols(tuple(dict.fromkeys(actor)))
        successor_symbols = validate_symbols(tuple(dict.fromkeys(successor)))
        scene_hidden = scene_feed_forward_width(width, feed_forward)
        self._scene_feed_forward_width = scene_hidden
        self._character_experts = character_experts
        if character_experts is not None:
            if not set(character_experts.layers) <= set(actor_symbols):
                raise RecipeError("characterExperts.layers must be a subset of actor scene layers")
            self._character_names = character_experts.characters
            self._character_by_normalized = {
                normalize_character_name(name): name for name in self._character_names
            }
            self._expert_block_indices = frozenset(actor_symbols[symbol] for symbol in character_experts.layers)
        else:
            self._character_names = ()
            self._character_by_normalized = {}
            self._expert_block_indices = frozenset()

        self.scene = TransformerStack(
            width, heads, len(actor_symbols), scene_hidden,
            expert_layers=tuple(sorted(self._expert_block_indices)),
            shared_hidden=character_experts.shared_width if character_experts is not None else None,
            expert_hidden=character_experts.expert_width if character_experts is not None else None,
            characters=self._character_names,
        )
        self.successor_blocks = module_list(
            TransformerLayer(width, heads, scene_hidden) for _ in range(len(successor_symbols))
        )
        self.successor_norm = nn.RMSNorm(width, eps=1e-5)
        self.successor_out = nn.Linear(width, width)

        self._actor_order = tuple(actor_symbols[symbol] for symbol in actor)
        self._successor_order = tuple(successor_symbols[symbol] for symbol in successor)
        self._head_width = width // heads
        self._online_buckets: Counter[str] = Counter()

        self.scene_summary = nn.Parameter(torch.randn(1, width) * width**-0.5)
        self.removed = nn.Parameter(torch.randn(width) * width**-0.5)
        self.history_before = FrozenLinear(width, width, bias=False)
        self.history_after = FrozenLinear(width, width, bias=False)
        self.history = HistoryEncoder(
            width=width if history_width is None else history_width,
            heads=heads if history_heads is None else history_heads, layers=history_layers, slots=history_slots,
            input_width=width, output_width=width, compute_dtype=self.entities.compute_dtype,
        )
        self.critic = CriticHead(
            width, critic_move_count, heads=heads, layers=critic_config.layers, feed_forward_width=scene_hidden,
            definition_width=self.entities.embedding_width, compute_dtype=self.entities.compute_dtype,
            readout_hidden_width=critic_config.readout_hidden_width, readout_layers=critic_config.readout_layers,
            bins=critic_config.bins, characters=self._character_names,
            hl_gauss_sigma_ratio=critic_config.hl_gauss_sigma_ratio,
        )
        self._critic_configuration = critic_config
        self._cache_frozen = False
        self._frozen_cache_valid = False
        self._frozen_qkv: tuple[torch.Tensor, ...] | None = None
        self._frozen_ffn: tuple[FrozenFFN | None, ...] | None = None
        self._frozen_removed: torch.Tensor | None = None

    @property
    def device(self) -> torch.device:
        return self.entities.embedding.weight.device

    def project(self, layer: nn.Linear, inputs: torch.Tensor) -> torch.Tensor:
        dtype = self.entities.compute_dtype if inputs.is_cuda else torch.float32
        return policy_linear(layer, inputs.to(dtype))

    def projected_removed(self) -> torch.Tensor:
        if self.history_after.frozen and not torch.is_grad_enabled():
            assert self._frozen_removed is not None
            return self._frozen_removed
        return self.project(self.history_after, self.removed)

    @property
    def hl_gauss_sigma_ratio(self) -> float:
        return self.critic.hl_gauss_sigma_ratio

    @property
    def has_character_experts(self) -> bool:
        return self._character_experts is not None

    def resolve_character(self, character: str | None) -> str:
        if character is None:
            raise RecipeError("Character expert policy requires a character identity")
        canonical = self._character_by_normalized.get(normalize_character_name(character))
        if canonical is None:
            raise RecipeError(f"Unknown character for character experts: {character}")
        return canonical

    def active_parameter_count(self) -> int:
        if not self.has_character_experts:
            return sum(param.numel() for param in self.parameters())
        active_marker = f".character_experts.{self._character_names[0]}."
        return sum(
            param.numel() for name, param in self.named_parameters()
            if ".character_experts." not in name or active_marker in name
        )

    @contextmanager
    def frozen_weights(self, *, history_only: bool = False) -> Generator[None]:
        """Use one immutable parameter snapshot across learner microbatches."""
        with torch.no_grad():
            if self._frozen_cache_valid:
                yield
                return
            # Recomputing a cohort's history skips the scene and Critic snapshots.
            if history_only:
                self._refresh_history_cache()
                try:
                    yield
                finally:
                    self._clear_history_cache(release=False)
                return
            try:
                self.enable_frozen_cache()
                yield
            finally:
                self.disable_frozen_cache()

    def enable_frozen_cache(self) -> None:
        self._cache_frozen = True
        self._refresh_frozen_cache()

    def disable_frozen_cache(self) -> None:
        self._cache_frozen = False
        self._clear_frozen_cache()

    def _refresh_history_cache(self) -> None:
        self.entities.refresh_frozen_weights()
        with torch.inference_mode(False), torch.no_grad():
            self.history.refresh_pool_cache()
            if self.device.type == "cuda":
                self.history_before.refresh(self.entities.compute_dtype)
                self.history_after.refresh(self.entities.compute_dtype)
                if self.history_after.frozen:
                    projected = self.project(self.history_after, self.removed)
                    self._frozen_removed = refresh_copy(self._frozen_removed, projected, projected.dtype)

    def _clear_history_cache(self, *, release: bool) -> None:
        self.entities.disable_frozen_weights(release=release)
        self.history.clear_pool_cache(release=release)
        self.history_before.disable(release=release)
        self.history_after.disable(release=release)
        if release:
            self._frozen_removed = None

    def _clear_frozen_cache(self, *, release: bool = False) -> None:
        self._frozen_cache_valid = False
        self._clear_history_cache(release=release)
        for layer in (*self.scene_encoder.projections, self.action_scorer_in, *self.critic.projections):
            layer.disable(release=release)
        for stack in (self.scene, self.critic.transformer):
            for block in stack.blocks:
                block.disable_projections(release=release)

    def _release_frozen_cache(self) -> None:
        self._clear_frozen_cache(release=True)
        self._frozen_qkv = None
        self._frozen_ffn = None
        self.scene.clear_cuda_graphs()

    def _refresh_non_scene_cache(self) -> None:
        self._refresh_history_cache()
        if self.device.type == "cuda":
            for layer in (*self.scene_encoder.projections, self.action_scorer_in, *self.critic.projections):
                layer.refresh(self.entities.compute_dtype)
        critic_blocks = self.critic.transformer.blocks
        count = len(critic_blocks) if self.device.type == "cuda" else len(critic_blocks) - 1
        for index in range(count):
            critic_blocks[index].refresh_projections(self.entities.compute_dtype, critic=True)

    def _refresh_frozen_cache(self) -> None:
        with torch.inference_mode(False), torch.no_grad():
            compute_dtype = self.entities.compute_dtype
            device = self.device
            can_update_in_place = (
                self._frozen_qkv is not None
                and self._frozen_ffn is not None
                and len(self._frozen_qkv) == len(self.scene.blocks)
                and (
                    not self._frozen_qkv
                    or (self._frozen_qkv[0].device == device and self._frozen_qkv[0].dtype == compute_dtype)
                )
            )
            if not can_update_in_place:
                self._release_frozen_cache()
            self._refresh_non_scene_cache()
            for block in self.scene.blocks:
                block.refresh_projections(compute_dtype, critic=False)
            qkvs: list[torch.Tensor] = []
            ffns: list[FrozenFFN | None] = []
            for idx, block in enumerate(self.scene.blocks):
                qkv = None if self._frozen_qkv is None else self._frozen_qkv[idx]
                ffn = None if self._frozen_ffn is None else self._frozen_ffn[idx]
                qkvs.append(block.self_attention.fused_qkv_weight(compute_dtype, out=qkv))
                ffns.append(block.refresh_frozen_ffn(compute_dtype, ffn) if block.has_character_experts else None)
            self._frozen_qkv = tuple(qkvs)
            self._frozen_ffn = tuple(ffns)
            self._frozen_cache_valid = True

    def refresh_training_weights(self) -> None:
        if self.device.type == "cuda" and self.entities.compute_dtype == torch.bfloat16:
            refresh_training_weights(self)

    def _apply(self, fn: Any, recurse: bool = True) -> Self:
        result = super()._apply(fn, recurse=recurse)
        clear_training_weights(self)
        self._release_frozen_cache()
        if self._cache_frozen:
            self._refresh_frozen_cache()
        return result

    def load_weights(
        self, weights: Mapping[str, torch.Tensor] | Sequence[tuple[str, torch.Tensor]], *, strict: bool = True,
    ) -> RecipePolicy:
        target_device = self.device
        state = {
            name: tensor.to(device=target_device)
            for name, tensor in (weights.items() if isinstance(weights, Mapping) else weights)
        }
        self.load_state_dict(state, strict=strict)
        clear_training_weights(self)
        if self._cache_frozen:
            self._refresh_frozen_cache()
        else:
            self._clear_frozen_cache()
        return self

    def scene_compile_metrics(self) -> JSONObject:
        return {"online_input_buckets": dict(self._online_buckets),
                "cuda_graph_cumulative": dict(self.scene.cuda_graph_stats())}

    def prepare_decision(
        self, decision: DecisionRecipes, *, layout: SceneLayout | None = None, encoding: SceneEncoding | None = None,
        character: str | None = None,
    ) -> PreparedRecipeDecision:
        resolved_character = self.resolve_character(character) if self.has_character_experts else character
        return prepare_decision(
            decision, operation_ids=self._operation_ids, role_ids=self._role_ids, category_ids=self._category_ids,
            layout=layout, encoding=encoding, noncombat_map_depth=self.noncombat_map_depth,
            character=resolved_character,
        )

    def _live_teacher(self) -> _SceneTeacher:
        return _SceneTeacher(self.entities, self.scene_encoder)

    def _initialize_scene_teacher(self) -> _SceneTeacher:
        teacher = self._scene_teacher
        if teacher is None:
            entities_copy = deepcopy(self.entities)
            scene_copy = deepcopy(self.scene_encoder)
            entities_copy.requires_grad_(False)
            scene_copy.requires_grad_(False)
            teacher = _SceneTeacher(entities_copy, scene_copy)
            teacher.refresh_frozen_weights()
            self._scene_teacher = teacher
        teacher.to(self.device)
        return teacher

    def scene_ema_sources(self) -> dict[str, torch.Tensor]:
        """Borrow live encoder tensors to check the EMA layout without initializing a teacher."""
        return self._live_teacher().weight_views()

    def scene_ema_parameters(self) -> dict[str, torch.Tensor]:
        return {key: value.clone() for key, value in self._initialize_scene_teacher().weight_views().items()}

    def load_scene_ema_parameters(self, weights: Mapping[str, torch.Tensor]) -> None:
        self._initialize_scene_teacher().load(weights, device=self.device)

    @torch.no_grad()
    def advance_scene_ema(self, decay: float) -> None:
        teacher = self._initialize_scene_teacher()
        targets: list[torch.Tensor] = list(chain(teacher.entities.parameters(), teacher.scene_encoder.parameters()))
        sources: list[torch.Tensor] = list(chain(self.entities.parameters(), self.scene_encoder.parameters()))
        # Match the existing multiply/add rounding order, including at decay = 0.
        torch._foreach_mul_(targets, decay)
        torch._foreach_add_(targets, sources, alpha=1.0 - decay)
        teacher.refresh_frozen_weights()

    def _operand_values(
        self, kind: str, indices: torch.Tensor, max_operand: int, source: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if kind in ("row", "preview"):
            assert source is not None
            return select_rows(source, indices).float()
        if kind == "scalar":
            return indices[:, None].float() * self.scalar_weight.float()
        if kind == "position":
            width = self.entities.width
            return (
                sinusoidal_positions(max_operand + 1, width, torch.float32, device=indices.device)[indices]
                * self.position_weight.float()
            )
        return _embedding_rows(self.category_embeddings, indices).float()

    def _operand_tokens(
        self, kind: str, roles: torch.Tensor, indices: torch.Tensor, max_operand: int,
        source: torch.Tensor | None = None,
    ) -> torch.Tensor:
        values = self._operand_values(kind, indices, max_operand, source)
        return torch.tanh(_embedding_rows(self.role_embeddings, roles).float() + values)

    def _encode_action_routes(
        self, routes: ActionRoutes, *, row_source: torch.Tensor, preview_source: torch.Tensor | None = None,
        uploaded: DeviceColumns | None = None,
    ) -> torch.Tensor:
        """Encode operations and all role-typed operands in one role lookup, one tanh, and one scatter."""
        device = self.device
        active: list[tuple[str, IndexColumn, torch.Tensor | None]] = []
        owner_parts: list[IndexColumn] = []
        role_parts: list[IndexColumn] = []
        value_arrays: list[IndexColumn] = [routes.operations]
        for kind, route, source in (
            ("row", routes.row, row_source),
            ("preview", routes.preview, preview_source),
            ("scalar", routes.scalar, None),
            ("category", routes.category, None),
            ("position", routes.position, None),
        ):
            if len(route.owners):
                active.append((kind, route.values, source))
                owner_parts.append(route.owners)
                role_parts.append(route.roles)
                value_arrays.append(route.values)
        if not active:
            op_idx = uploaded[routes.packed] if uploaded else to_device(routes.operations, device, dtype=torch.long)
            return select_rows(self.operation_embeddings.weight, op_idx).float()
        if routes.packed is not None:
            sizes = [len(values) for values in value_arrays]
            count = sum(sizes[1:])
            packed = uploaded[routes.packed] if uploaded else to_device(routes.packed, device, dtype=torch.long)
            transferred = packed.split((*sizes, count, count))
        else:
            all_owners_np = np.concatenate([np.asarray(part, dtype=np.int64) for part in owner_parts])
            all_roles_np = np.concatenate([np.asarray(part, dtype=np.int64) for part in role_parts])
            transferred = pack_indices_to_device((*value_arrays, all_owners_np, all_roles_np), device, dtype=torch.long)
        roots = select_rows(self.operation_embeddings.weight, transferred[0]).float()
        all_owners = transferred[-2]
        all_roles = transferred[-1]
        val_tensors = [
            self._operand_values(kind, transferred[1 + idx_i], int(max(raw_vals)) if kind == "position" else 0, source)
            for idx_i, (kind, raw_vals, source) in enumerate(active)
        ]
        all_values = val_tensors[0] if len(val_tensors) == 1 else torch.cat(val_tensors, dim=0)
        all_tokens = torch.tanh(_embedding_rows(self.role_embeddings, all_roles).float() + all_values)
        return roots.index_add(0, all_owners, all_tokens)

    @property
    def _entity_offset(self) -> int:
        return 1 + self.history.slots

    def prepare_root_batch(
        self, items: Sequence[PreparedRecipeDecision], keys: Sequence[int],
        settled: tuple[list[int], list[int], PackedSettledBatch] | None,
        *, resident: bool = False,
        raw_settled: tuple[list[int], list[int], Sequence[RecipeStep]] | None = None,
    ) -> PreparedRootBatch:
        layouts = [item.encoding for item in items]
        if resident:
            scene_starts = tuple(accumulate((layout.row_count for layout in layouts), initial=0))
            scene = PreparedScene(scene_starts, None, [], None, [], None, None, [])
        else:
            scene = self.scene_encoder.prepare(layouts)
        characters = [self.resolve_character(item.character) for item in items] if self.has_character_experts else None
        plan = plan_scene_gather(layouts, scene.starts, self.history.slots, characters=characters)
        if resident:
            sampling = RootSampling(max(len(item.actions.operations) for item in items), 0, None, None, _root_uniforms(keys))
            fused = use_scene_kernels(self.device)
            history = None
            if settled is not None:
                records = history_records(settled[2]) if fused else None
                history = self.history.prepare_steps(settled[2].boundaries, records=records)
            parts = tuple(item.entities for item in items)
            return PreparedRootBatch(
                parts, scene, plan, None, sampling, history, None, settled,
                raw_scene_layouts=tuple(layouts),
                raw_action_items=tuple(items),
                raw_settled=raw_settled,
            )
        actions = pack_decision_actions(
            items, tuple(pairwise(scene.starts)), plan.output_spans, entity_offset=self._entity_offset,
        )
        starts = actions.root_starts
        sampling = _root_sampling([len(item.actions.operations) for item in items], starts[:-1], starts[-1], keys)
        fused = use_scene_kernels(self.device)
        history = None
        if settled is not None:
            records = history_records(settled[2]) if fused else None
            history = self.history.prepare_steps(settled[2].boundaries, records=records)
        attention = PackedSceneAttention.for_layout(
            plan.starts, head_width=self._head_width, dtype=self.entities.compute_dtype, device=self.device,
        ).prepare()
        previous = None if settled is None else settled[2]
        records = history.records if history is not None else None
        plain = previous if records is None else None
        integers = (
            scene.indices, plan.gather,
            None if fused else sampling.gather, None if fused else sampling.last,
            actions.output_starts, actions.root_owners, actions.root_starts, actions.routes.packed,
            previous.batch.indices if previous else None, previous.batch.offsets if previous else None,
            records.indices if records else None, history.indices if history else None,
            plain.indices if plain else None, plain.routes.packed if plain else None,
        )
        floats = (
            scene.weights, sampling.uniforms, previous.batch.coefficients if previous else None,
            previous.position_values if previous else None,
        )
        slab = native_slab.pack(self.device, integers, floats, rows=[item.entities.as_rows() for item in items])
        if slab is not None:
            transfer, entities = slab
            assert entities is not None
        else:
            entities = concat_prepared_recipe_batches([item.entities for item in items])
            transfer = ColumnTransfer(
                (entities.indices, entities.offsets, *integers), (entities.coefficients, *floats),
            ) if fused else None
        return PreparedRootBatch(entities, scene, plan, actions, sampling, history, attention, settled, transfer)

    def _encoded_entities(
        self, prepared: Sequence[PreparedRecipeDecision], root: PreparedRootBatch | None = None,
    ) -> torch.Tensor:
        if root is not None:
            return self.entities.encode_prepared(root.packed_entities(), root.uploaded)
        return self.entities.encode_packed_batches([item.entities for item in prepared])

    def _scene_pack_encoded(
        self, prepared: Sequence[PreparedRecipeDecision], entities: torch.Tensor | None, packed_readouts: torch.Tensor,
        root: PreparedRootBatch | None = None,
    ) -> tuple[_ScenePack, torch.Tensor, tuple[int, ...]]:
        """Encode scenes and assemble the padded backbone input in one gather."""
        device = self.device
        if root is None:
            layouts = [item.encoding for item in prepared]
            scene = self.scene_encoder.prepare(layouts)
            characters = [self.resolve_character(item.character) for item in prepared] if self.has_character_experts else None
            plan = plan_scene_gather(layouts, scene.starts, self.history.slots, characters=characters)
            uploaded = None
            if entities is None:
                slab = native_slab.pack(
                    device, (scene.indices, plan.gather), (scene.weights,),
                    rows=[item.entities.as_rows() for item in prepared],
                )
                if slab is None:
                    entities = self._encoded_entities(prepared)
                else:
                    assert slab.recipes is not None
                    uploaded = slab.transfer.bind(device)
                    entities = self.entities.encode_prepared(slab.recipes, uploaded)
        else:
            scene, plan, uploaded = root.scene, root.plan, root.uploaded
            assert entities is not None
        encoded_entities, key_starts = self.scene_encoder.encode_prepared(scene, entities, uploaded)
        attention = None if root is None else root.attention
        pack = self._gather_scene(plan, packed_readouts, encoded_entities, uploaded, attention, pad=True)
        return pack, encoded_entities, key_starts

    def _gather_scene(
        self, plan: PackedScenePlan, readouts: torch.Tensor, entities: torch.Tensor,
        uploaded: DeviceColumns | None, attention: PackedSceneAttention | None, *, pad: bool,
    ) -> _ScenePack:
        gather = uploaded[plan.gather] if uploaded is not None else to_device(plan.gather, self.device, dtype=torch.int32)
        pool = torch.cat((self.scene_summary.float(), readouts.float(), entities.float()), dim=0)
        tokens = select_rows(pool, gather)
        # Only the Actor needs static capacity. Exact training lengths also let
        # attention write out and dqkv without first zeroing the entire buffer.
        if pad:
            tokens = pad_tokens(tokens, plan.capacity)
        return _ScenePack(tokens, plan.starts, plan.output_spans, plan.character_slices, attention)

    def _scene_forward_packed(
        self, pack: _ScenePack, *, count: int, online: bool, frozen_critic: bool = False,
    ) -> torch.Tensor:
        if online:
            self._online_buckets[f"rows={len(pack.tokens)},segments={count}"] += 1
        compute_dtype = self.entities.compute_dtype
        use_cache = (
            self._cache_frozen and self._frozen_cache_valid
            and self._frozen_qkv is not None and not torch.is_grad_enabled()
        )
        character = (
            pack.character_slices[0][0]
            if self.has_character_experts and len(pack.character_slices) == 1
            else None
        )
        character_slices = pack.character_slices if self.has_character_experts else None
        layout = pack.attention or PackedSceneAttention.for_layout(
            pack.starts, head_width=self._head_width, dtype=compute_dtype, device=self.device,
        )
        attention = layout.bind()
        output = self.scene.packed(
            pack.tokens, attention, compute_dtype=compute_dtype, normalize=False, frozen_critic=frozen_critic,
            layer_order=self._actor_order,
            character=character,
            character_slices=character_slices,
            cached_qkv=self._frozen_qkv if use_cache else None,
            cached_ffn=self._frozen_ffn if use_cache else None,
        )
        return output[:pack.starts[-1]]

    def _successor_tokens(
        self, base: torch.Tensor, plan: PackedSuccessorPlan, columns: tuple[torch.Tensor, ...],
    ) -> torch.Tensor:
        """Gather action-conditioned successor scenes from the prepared training columns."""
        device = self.device
        ops, r_roles, r_vals, s_roles, s_vals, c_roles, c_vals, gather_idx = columns
        base_fp32 = base.float()
        width = self.entities.width

        pool_parts: list[torch.Tensor] = [base_fp32]
        if plan.op_ids:
            pool_parts.append(select_rows(self.operation_embeddings.weight, ops).float())
        if plan.row_roles:
            pool_parts.append(self._operand_tokens("row", r_roles, r_vals, 0, base_fp32))
        if plan.scalar_roles:
            pool_parts.append(self._operand_tokens("scalar", s_roles, s_vals, 0))
        if plan.cat_roles:
            pool_parts.append(self._operand_tokens("category", c_roles, c_vals, 0))
        pool_parts.append(torch.zeros((1, width), dtype=torch.float32, device=device))

        return select_rows(torch.cat(pool_parts, dim=0), gather_idx)

    def _successor_losses(
        self, base: torch.Tensor, batch: _PreparedSuccessorBatch, targets: torch.Tensor,
    ) -> torch.Tensor:
        device = self.device
        if batch.transfer is not None:
            uploaded = batch.transfer.bind(device)
            empty = torch.empty(0, dtype=torch.long, device=device)
            columns = tuple(uploaded[arr] if len(arr) else empty for arr in batch.arrays)
        else:
            columns = native_slab.upload_indices(batch.arrays, device)
        positions, owners, counts = columns[-3:]
        tokens = self._successor_tokens(base, batch.plan, columns[:-3])
        readout = packed_scene_readout_attention(batch.plan.starts, batch.teacher.bounds, device=device)
        order = self._successor_order
        if len(order) > 1:
            assert batch.attention is not None
            attention = batch.attention.bind()
            for index in order[:-1]:
                block = self.successor_blocks[index]
                tokens = block.forward_packed(tokens, attention, compute_dtype=self.entities.compute_dtype)
        last_block = self.successor_blocks[order[-1]]
        dtype = self.entities.compute_dtype if tokens.is_cuda else torch.float32
        output = last_block.forward_packed(tokens, PackedReadout(positions, readout), compute_dtype=dtype)
        projected = policy_linear(self.successor_out, policy_norm(self.successor_norm, output.to(dtype))).float()
        diff = projected - targets
        row_mse = torch.mean(diff * diff, dim=-1)
        summed = torch.zeros((len(batch.decisions),), dtype=torch.float32, device=device)
        summed.index_add_(0, owners, row_mse)
        return summed / counts

    def _score_decisions(
        self, items: Sequence[PreparedRecipeDecision], *, packed_keys: torch.Tensor,
        key_spans: Sequence[tuple[int, int]], packed_output: torch.Tensor,
        output_spans: Sequence[tuple[int, int]], histories: Sequence[CausalCache | None] | None = None,
        compute_entropy: bool = False, packed_actions: PackedActionBatch | None = None,
        uploaded: DeviceColumns | None = None,
    ) -> tuple[RecipePolicyDecision, ...]:
        if not items:
            return ()
        device = self.device
        context_packed = policy_norm(self.scene.final_norm, packed_output.float())
        if packed_actions is None:
            packed_actions = pack_decision_actions(items, key_spans, output_spans, entity_offset=self._entity_offset)
            slab = native_slab.pack(device, (
                packed_actions.output_starts, packed_actions.root_owners, packed_actions.root_starts, packed_actions.routes.packed,
            ))
            if slab is not None:
                uploaded = slab.transfer.bind(device)
        from kernels.actor import use_actor_kernels

        fused = use_actor_kernels(device)
        columns = (packed_actions.output_starts, packed_actions.root_owners)
        if uploaded:
            output_starts_t, owners = uploaded[packed_actions.output_starts], uploaded[packed_actions.root_owners]
            bounds = [uploaded[packed_actions.root_starts]]
        else:
            output_starts_t, owners, *bounds = pack_indices_to_device(
                (*columns, packed_actions.root_starts) if fused else columns, device, dtype=torch.long,
            )
        summaries = select_rows(context_packed, output_starts_t)
        action_vecs = self._encode_action_routes(
            packed_actions.routes, row_source=context_packed, preview_source=packed_keys, uploaded=uploaded,
        )
        pair = torch.cat((action_vecs, select_rows(summaries, owners)), dim=-1)
        projected = self.project(self.action_scorer_in, pair)
        if fused:
            from kernels._triton_actor import decision_log_probs

            packed_log_probs = decision_log_probs(projected, self.action_scorer_out, bounds[0], self.logit_softcap)
        else:
            scores = _apply_logit_softcap(_swiglu_pair_score(projected, self.action_scorer_out), self.logit_softcap)
            packed_log_probs = _root_segment_log_softmax(scores, owners, len(items))
        packed_entropies: torch.Tensor | None = None
        if compute_entropy:
            root_probs = torch.exp(packed_log_probs)
            zero = torch.zeros((), dtype=torch.float32, device=device)
            neg_p_lp = -torch.where(root_probs > 0, root_probs * packed_log_probs, zero)
            packed_entropies = torch.zeros((len(items),), dtype=torch.float32, device=device)
            packed_entropies.index_add_(0, owners, neg_p_lp)
        root_starts = packed_actions.root_starts
        history_seq = (None,) * len(items) if histories is None else histories
        return tuple(
            RecipePolicyDecision(
                packed_log_probs, root_starts[i], root_starts[i + 1], item, history,
                context_packed, out_start, out_stop, packed_keys, key_start, key_stop,
                packed_entropies, i,
            )
            for i, (item, (out_start, out_stop), (key_start, key_stop), history) in enumerate(
                zip(items, output_spans, key_spans, history_seq, strict=True),
            )
        )

    def decisions(
        self, prepared: Sequence[PreparedRecipeDecision], histories: Sequence[CausalCache | None],
        *, root: PreparedRootBatch | None = None, readouts: torch.Tensor | None = None,
    ) -> tuple[RecipePolicyDecision, ...]:
        if not prepared:
            return ()
        if readouts is None:
            empty = self.history.empty_history(torch.float32, device=self.device)
            readouts = torch.cat([empty if cache is None else cache.latest for cache in histories], dim=0)
            online = True
        else:
            # A whole-Actor bucket miss must not trigger a second (backbone-only) capture.
            online = False
        pack, encoded_entities, key_starts = self._scene_pack_encoded(
            prepared, self._encoded_entities(prepared, root), readouts, root,
        )
        packed_output = self._scene_forward_packed(pack, count=len(prepared), online=online)
        return self._score_decisions(
            prepared, packed_keys=encoded_entities, key_spans=tuple(pairwise(key_starts)),
            packed_output=packed_output, output_spans=pack.output_spans, histories=histories,
            packed_actions=None if root is None else root.actions, uploaded=None if root is None else root.uploaded,
        )

    def action_logp_and_entropy(
        self, state: RecipePolicyDecision, command_ordinal: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if command_ordinal not in state.command_ordinals:
            raise RecipeError("Recipe command is outside the decision routes")
        probability = state._packed_log_probs[state._root_start + command_ordinal]
        entropy = (
            state._packed_root_entropies[state._decision_index]
            if state._packed_root_entropies is not None
            else _entropy_from_log_probs(state.root_log_probs)
        )
        return probability, entropy

    def sample_roots_arrays(
        self, states: Sequence[RecipePolicyDecision], keys: Sequence[int],
        *, prepared: RootSampling | None = None, greedy: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Vectorized batch-width-invariant root sampling without host synchronization."""
        device = self.device
        n_items = len(states)
        if len(keys) != n_items:
            raise ValueError("Expected one RNG key per decision state")
        if not n_items:
            return (
                torch.zeros((0,), dtype=torch.int32, device=device),
                torch.zeros((0,), dtype=torch.float32, device=device),
            )
        packed = states[0]._packed_log_probs
        if prepared is None:
            counts = [len(state.command_ordinals) for state in states]
            if all(state._packed_log_probs is packed for state in states):
                starts = [state._root_start for state in states]
            else:
                packed = torch.cat([state.root_log_probs for state in states], dim=0)
                starts = list(accumulate(counts[:-1], initial=0))
            prepared = _root_sampling(counts, starts, len(packed), keys)
        if prepared.draws is not None and not greedy:
            from kernels._triton_actor import sample_roots

            return sample_roots(packed, *prepared.draws, prepared.width)
        max_len = prepared.width
        # The fused upload omits gather/last. Greedy eager still needs both for ragged argmax.
        uploaded = None if prepared.draws is not None else prepared.uploaded
        if prepared.gather is None:
            padded = packed.narrow(0, prepared.first, n_items * max_len).view(n_items, max_len)
            last_valid = None
        elif max_len == 1:
            index = uploaded[prepared.gather] if uploaded else to_device(prepared.gather, device, dtype=torch.long)
            padded = packed[index.reshape(n_items, 1)]
            last_valid = None
        else:
            assert prepared.last is not None
            if uploaded is not None:
                gather_flat, last_valid = uploaded[prepared.gather], uploaded[prepared.last]
            else:
                gather_flat, last_valid = pack_indices_to_device(
                    (prepared.gather.reshape(-1), prepared.last), device, dtype=torch.long,
                )
            buf = torch.cat((packed, torch.full((1,), -float("inf"), dtype=torch.float32, device=device)), dim=0)
            padded = buf[gather_flat.reshape(n_items, max_len)]
        if max_len == 1:
            return torch.zeros((n_items,), dtype=torch.int32, device=device), padded[:, 0]
        if greedy:
            indices = padded.argmax(dim=-1)
            return indices.to(torch.int32), padded.gather(1, indices[:, None]).squeeze(1)
        uniforms = uploaded[prepared.uniforms] if uploaded else to_device(prepared.uniforms, device, dtype=torch.float32)
        cdf, thresholds = root_cdf(padded, uniforms)
        # Count entries before the first strict hit. Roundoff can leave no hit.
        indices = (cdf <= thresholds[:, None]).sum(dim=-1)
        indices = indices.clamp_max_(max_len - 1) if last_valid is None else torch.minimum(indices, last_valid)
        return indices, padded.gather(1, indices[:, None]).squeeze(1)

    def _actor_history(
        self, prepared: PackedSettledBatch, history: PreparedHistory, encoded: torch.Tensor,
    ) -> torch.Tensor:
        from kernels._triton_history import settled_records

        plan = history.records
        assert plan is not None
        columns = history.uploaded
        packed = columns[plan.indices] if columns else to_device(plan.indices, encoded.device, dtype=torch.long)
        source, target, actions, operands, changes = packed.split(plan.sizes)
        before = self.project(self.history_before, encoded.index_select(0, source)) if len(source) else encoded[:0]
        after = self.project(self.history_after, encoded.index_select(0, target)) if len(target) else encoded[:0]
        removed = self.projected_removed() if prepared.sizes.removed_slots else self.removed
        values = encoded[:0]
        if prepared.position_values is not None:
            values = (columns[prepared.position_values] if columns else
                      to_device(prepared.position_values, encoded.device, dtype=torch.float32))
        records = settled_records(
            encoded, self.operation_embeddings.weight, self.role_embeddings.weight, self.category_embeddings.weight,
            self.scalar_weight, self.position_weight, actions, operands, changes,
            before, after, removed, values,
        )
        return self.history.pool_records(records, len(prepared.boundaries) - 1, history)

    def _encode_settled_vectors(
        self, prepared: PackedSettledBatch, history: PreparedHistory | None = None,
    ) -> torch.Tensor:
        device = self.device
        encoded = self.entities.encode_prepared(prepared.batch, None if history is None else history.uploaded)
        if history is not None and history.records is not None and use_actor_kernels(device):
            return self._actor_history(prepared, history, encoded)
        if history is None or history.records is not None:
            history = self.history.prepare_steps(prepared.boundaries)
        uploaded = history.uploaded
        contexts = self._encode_action_routes(prepared.routes, row_source=encoded, uploaded=uploaded)
        if uploaded and history.indices is not None:
            history.gather = uploaded[history.indices]
        if history.columns is None:
            indices = uploaded[prepared.indices] if uploaded else to_device(prepared.indices, device, dtype=torch.long)
            history.columns = HistoryColumns(*indices.split(prepared.sizes))
        columns = history.columns

        changes = torch.zeros((prepared.boundaries[-1], self.entities.width), dtype=torch.float32, device=device)
        change_slots: list[torch.Tensor] = []
        change_vecs: list[torch.Tensor] = []
        if prepared.sizes.source_rows:
            change_slots.append(columns.source_slots)
            change_vecs.append(self.project(self.history_before, select_rows(encoded, columns.source_rows)))
        if prepared.sizes.after_rows:
            change_slots.append(columns.after_slots)
            change_vecs.append(self.project(self.history_after, select_rows(encoded, columns.after_rows)))
        if prepared.sizes.removed_slots:
            rem_slots = columns.removed_slots
            change_slots.append(rem_slots)
            change_vecs.append(self.projected_removed().unsqueeze(0).expand(len(rem_slots), -1))
        if prepared.sizes.position_slots:
            assert prepared.position_values is not None
            if history.positions is None:
                history.positions = (uploaded[prepared.position_values].view(-1, 2) if uploaded else
                                     to_device(prepared.position_values, device, dtype=torch.float32))
            pos_vals = history.positions
            change_slots.append(columns.position_slots)
            if device.type == "cuda":
                change_vecs.append(pos_vals @ torch.stack((self.scalar_weight, self.position_weight)))
            else:
                change_vecs.append(pos_vals[:, 0:1] * self.scalar_weight + pos_vals[:, 1:2] * self.position_weight)
        if change_slots:
            all_slots = change_slots[0] if len(change_slots) == 1 else torch.cat(change_slots, dim=0)
            all_vecs = change_vecs[0] if len(change_vecs) == 1 else torch.cat(change_vecs, dim=0)
            if device.type == "cuda":
                changes.index_add_(0, all_slots, all_vecs.float())
            else:
                changes = changes.index_add(0, all_slots, all_vecs)
        return self.history.encode_steps(contexts, torch.tanh(changes), prepared.boundaries, history)

    def prepare_settled_steps(self, steps: Sequence[RecipeStep]) -> PackedSettledBatch:
        """Pure-CPU NumPy packing for settled history steps (safe to run on worker threads)."""
        return pack_settled_steps(
            steps, operation_ids=self._operation_ids, role_ids=self._role_ids, category_ids=self._category_ids,
        )

    def _settled_vectors(self, steps: Sequence[RecipeStep]) -> torch.Tensor:
        return self._encode_settled_vectors(self.prepare_settled_steps(steps))

    def _advance_histories_prepared(
        self,
        histories: Sequence[CausalCache | None],
        active: Sequence[int],
        lengths: Sequence[int],
        prepared: PackedSettledBatch,
        history: PreparedHistory | None = None,
    ) -> list[CausalCache | None]:
        caches = list(histories)
        vectors = self._encode_settled_vectors(prepared, history)
        updated = self.history.extend_recurrent_packed(
            [histories[i] for i in active],
            vectors,
            lengths,
        )
        for i, cache in zip(active, updated, strict=True):
            caches[i] = cache
        return caches

    def advance_histories(
        self, histories: Sequence[CausalCache | None], steps: Sequence[Sequence[RecipeStep]],
    ) -> list[CausalCache | None]:
        caches = list(histories)
        active = [i for i, prefix in enumerate(steps) if prefix]
        if not active:
            return caches
        prepared = self.prepare_settled_steps([step for i in active for step in steps[i]])
        return self._advance_histories_prepared(histories, active, [len(steps[i]) for i in active], prepared)

    def prepare_history_batch(self, episodes: Sequence[tuple[Sequence[RecipeStep], int]]) -> _PreparedHistoryBatch:
        lengths = tuple(length for _, length in episodes)
        steps = list(chain.from_iterable(episode[:length] for episode, length in episodes))
        if not steps:
            return _PreparedHistoryBatch(lengths, None, None, None)
        groups = list(chain.from_iterable(map(attrgetter("history_before", "history_after"), steps)))
        plan = plan_settled_steps(
            steps, groups, operation_ids=self._operation_ids, role_ids=self._role_ids, category_ids=self._category_ids,
        )
        history = self.history.prepare_steps(plan.boundaries)
        layout = self.history.prepare_episodes(lengths)
        slab = native_slab.pack(
            self.device, (plan.indices, plan.routes.packed, history.indices, layout.rows if layout else None),
            (plan.position_values,), rows=groups, compact=list(map(attrgetter("history_csr"), steps)),
        )
        batch = prepare_recipe_batch(groups) if slab is None else slab.recipes
        assert batch is not None
        return _PreparedHistoryBatch(
            lengths, PackedSettledBatch(batch, *plan), history, layout,
            None if slab is None else slab.transfer,
        )

    def encode_prepared_history(self, prepared: object) -> list[torch.Tensor]:
        assert isinstance(prepared, _PreparedHistoryBatch)
        if prepared.settled is None:
            return [self.history.empty_history(torch.float32, device=self.device)[None] for _ in prepared.lengths]
        history = prepared.history
        if prepared.transfer is not None and history is not None and history.uploaded is None:
            history.uploaded = prepared.transfer.bind(self.device)
            if prepared.layout is not None:
                padded, output = history.uploaded[prepared.layout.rows].view(2, -1).unbind()
                prepared.layout.bound = padded, output
        vectors = self._encode_settled_vectors(prepared.settled, history)
        return self.history.read_vectors(vectors, prepared.lengths, layout=prepared.layout)

    def history_requires_grad(self) -> bool:
        if self.removed.requires_grad or self.scalar_weight.requires_grad or self.position_weight.requires_grad:
            return True
        modules = (
            self.history, self.history_before, self.history_after, self.entities,
            self.operation_embeddings, self.role_embeddings, self.category_embeddings,
        )
        return any(param.requires_grad for module in modules for param in module.parameters())

    def training_history_readouts(self, episodes: Sequence[tuple[Sequence[RecipeStep], int]]) -> list[torch.Tensor]:
        return self.encode_prepared_history(self.prepare_history_batch(episodes))

    def _packed_training_readouts(
        self, requests: Sequence[TrainingLossRequest[RecipeStep]], supplied: Sequence[torch.Tensor] | torch.Tensor | None,
    ) -> torch.Tensor:
        width = self.entities.width
        device = self.device
        if supplied is not None:
            if isinstance(supplied, torch.Tensor):
                return supplied.reshape(-1, width)
            if not supplied:
                return torch.zeros((0, width), dtype=torch.float32, device=device)
            first = supplied[0]
            if first.ndim == 3:
                return (first if len(supplied) == 1 else torch.cat(list(supplied), dim=0)).reshape(-1, width)
            return torch.cat(list(supplied), dim=0)
        histories = self.training_history_readouts([(steps, max(positions)) for steps, positions, _, _ in requests])
        selected = [
            readout[torch.as_tensor(np.asarray(positions, dtype=np.int64), device=device)]
            for readout, (_, positions, _, _) in zip(histories, requests, strict=True)
        ]
        if not selected:
            return torch.zeros((0, width), dtype=torch.float32, device=device)
        return (selected[0] if len(selected) == 1 else torch.cat(selected, dim=0)).reshape(-1, width)

    def _training_plan(self, requests: Sequence[TrainingLossRequest[RecipeStep]]) -> list[_StepMetadata]:
        return [
            (steps[pos], policy, difference and steps[pos].has_visible_targets)
            for steps, positions, flags, difference in requests
            for pos, policy in zip(positions, flags, strict=True)
        ]

    def _prepare_teacher_targets(self, steps: Sequence[RecipeStep]) -> _PreparedTeacherTargets:
        """Pure-CPU scene & slab packing for detached EMA successor targets."""
        device = self.device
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
            scene = self.scene_encoder.prepare_training([layout for _, _, layout in real])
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
    def _successor_targets_from_prepared(self, prepared: _PreparedTeacherTargets) -> torch.Tensor:
        device = self.device
        teacher = self._scene_teacher or self._live_teacher()
        teacher.to(device)
        width = self.entities.width
        if prepared.gather is None:
            return torch.zeros((0, width), dtype=torch.float32, device=device)
        source_parts: list[torch.Tensor] = [self.removed.detach().float()[None]]
        if prepared.scene is not None and prepared.batch is not None:
            uploaded = None if prepared.transfer is None else prepared.transfer.bind(device)
            embeddings = teacher.entities.encode_prepared(prepared.batch, uploaded)
            entities, _ = teacher.scene_encoder.encode_prepared(prepared.scene, embeddings, uploaded)
            source_parts.append(entities.float())
        gather_idx = to_device(prepared.gather, device, dtype=torch.long)
        gathered = torch.cat(source_parts, dim=0)[gather_idx]
        return _unit_rms_norm(gathered)

    def _critic_plan(
        self, decisions: Sequence[RecipeStep | PreparedRecipeDecision], inputs: Sequence[CriticInputs],
        spans: Sequence[tuple[int, int]], *, entity_offset: int, characters: Sequence[str] | None = None,
    ) -> _CriticPlan:
        anchors = plan_critic_anchors(decisions, inputs, spans, entity_offset=entity_offset)
        if self.has_character_experts and characters is None:
            characters = tuple(self.resolve_character(item.character) for item in decisions)
        layout = self.critic.plan_batch(anchors.visible_starts, self.history.slots, inputs, characters=characters)
        columns = (anchors.visible_gather, anchors.enemy_indices, anchors.room_visible_src, anchors.room_order)
        hidden = anchors.room_hidden_batch
        transfer = layout.stage(
            self.device, columns if hidden is None else (*columns, hidden.indices, hidden.offsets),
            () if hidden is None else (hidden.coefficients,),
        )
        return _CriticPlan(anchors, layout, transfer)

    def _pack_visible_critic(
        self, steps: Sequence[RecipeStep], inputs: Sequence[CriticInputs], visible: VisibleRound,
    ) -> _CriticPlan:
        """Prepare host columns for one frozen batch, including partial episodes."""
        return self._critic_plan(steps, inputs, visible.spans(steps), entity_offset=1)

    @torch.no_grad()
    def _prepare_critic_inputs(
        self, steps: Sequence[RecipeStep], critic_inputs: Sequence[CriticInputs], packed_readouts: torch.Tensor,
        *, visible_round: VisibleRound | None = None, compare_visible: bool = False,
        prepared: _CriticPlan | None = None,
    ) -> PreparedCriticInputs:
        """Gather the frozen Actor rows. Offline training can compute them from the decisions."""
        if visible_round is not None and not compare_visible:
            plan = prepared or self._pack_visible_critic(steps, critic_inputs, visible_round)
            return self._bind_critic_inputs(plan, visible_round)

        decisions = [
            step.prepared or self.prepare_decision(
                step.decision, layout=step.scene, encoding=step.encoding, character=step.character,
            )
            for step in steps
        ]
        pack, _, _ = self._scene_pack_encoded(decisions, None, packed_readouts)
        output = self._scene_forward_packed(pack, count=len(decisions), online=False, frozen_critic=True)
        if visible_round is not None:
            # Audit the visible rows only. Private anchors and layouts are bound once for the actual prediction.
            plan = prepared or self._pack_visible_critic(steps, critic_inputs, visible_round)
            result = self._bind_critic_inputs(plan, visible_round)
            check = plan_critic_anchors(decisions, critic_inputs, pack.output_spans, entity_offset=self._entity_offset)
            rows = to_device(check.visible_gather, self.device, dtype=torch.int32)
            visible_round.compare(result.packed_visible, policy_norm(self.scene.final_norm, select_rows(output, rows)))
            return result
        plan = self._critic_plan(decisions, critic_inputs, pack.output_spans, entity_offset=self._entity_offset)
        return self._bind_critic_inputs(plan, output)

    def _bind_critic_inputs(
        self, plan: _CriticPlan, source: torch.Tensor | VisibleRound, *, trunk_grad_scale: float | None = None,
    ) -> PreparedCriticInputs:
        anchors = plan.anchors
        device = self.device
        columns = (anchors.visible_gather, anchors.enemy_indices, anchors.room_visible_src, anchors.room_order)
        hidden_batch = anchors.room_hidden_batch
        uploaded = None if plan.transfer is None else plan.transfer.bind(device)
        if uploaded is not None:
            visible, enemies, rooms, order = (uploaded[col] for col in columns)
        else:
            visible, enemies, rooms, order = pack_indices_to_device(columns, device)
        if isinstance(source, VisibleRound):
            packed_visible = source.gather(visible)
            source.reused_rows += len(packed_visible)
        else:
            packed_visible = policy_norm(self.scene.final_norm, select_rows(source, visible))
            if trunk_grad_scale is not None:
                packed_visible = _ScaleGrad.apply(packed_visible, trunk_grad_scale)
        packed_enemy_anchors = packed_visible.index_select(0, enemies) if len(enemies) else None
        packed_room_anchors = packed_visible.index_select(0, rooms) if len(rooms) else None
        if hidden_batch is not None:
            with torch.no_grad():
                hidden = self.entities.encode_prepared(hidden_batch, uploaded).float()
            if packed_room_anchors is None:
                packed_room_anchors = hidden
            else:
                packed_room_anchors = torch.cat((packed_room_anchors, hidden)).index_select(0, order)

        return PreparedCriticInputs(
            packed_visible=packed_visible,
            batch=plan.layout.bind(device, uploaded),
            packed_enemy_anchors=packed_enemy_anchors,
            packed_room_anchors=packed_room_anchors,
        )

    def _critic_from_prepared(
        self, prepared: PreparedCriticInputs, packed_readouts: torch.Tensor,
    ) -> torch.Tensor:
        return self.critic.forward_prepared(
            prepared.batch, prepared.packed_visible, prepared.packed_enemy_anchors, prepared.packed_room_anchors,
            packed_readouts, self.entities.embedding,
        )

    def _training_attention(self, plan: PackedScenePlan) -> tuple[tuple[int, PackedSceneAttention], ...]:
        # A mixed expert batch keeps its original character slices.
        device, dtype = self.device, self.entities.compute_dtype
        spans = (plan.starts,) if len(plan.character_slices) > 1 else training_scene_spans(
            plan.starts, width=self.entities.width, head_width=self._head_width, dtype=dtype, device=device,
        )
        return tuple(
            (s[-1], PackedSceneAttention.for_layout(s, head_width=self._head_width, dtype=dtype, device=device).prepare())
            for s in spans
        )

    def prepare_training_batch(
        self, requests: Sequence[TrainingLossRequest[RecipeStep]], *, critic_inputs: Sequence[CriticInputs] | None = None,
    ) -> PreparedTrainingBatch:
        """Pure-CPU microbatch packing for training_batch_losses (safe to run on a background thread)."""
        device = self.device
        metadata = self._training_plan(requests)
        slot_count = self.history.slots
        actor = tuple(
            i for i, (_, policy, difference) in enumerate(metadata) if policy or difference or critic_inputs is not None
        )
        if not actor:
            return PreparedTrainingBatch(
                (), None, None, None, None, (), (), (), (), None, None, None, None, None,
            )

        prepared_decisions: dict[int, PreparedRecipeDecision] = {}
        for i in actor:
            step = metadata[i][0]
            prepared_decisions[i] = step.prepared or self.prepare_decision(
                step.decision, layout=step.scene, encoding=step.encoding, character=step.character,
            )
        actor_items = tuple(prepared_decisions.values())
        successor = tuple(i for i in actor if metadata[i][2])
        actor_readout_indices: NDArray[np.int64] | None = None
        if len(actor) != len(metadata):
            actor_readout_indices = (
                np.asarray(actor, dtype=np.int64)[:, None] * slot_count
                + np.arange(slot_count, dtype=np.int64)[None, :]
            ).reshape(-1)

        layouts = [item.encoding for item in actor_items]
        scene = self.scene_encoder.prepare_training(layouts)
        characters = [self.resolve_character(item.character) for item in actor_items] if self.has_character_experts else None
        plan = plan_scene_gather(layouts, scene.starts, slot_count, characters=characters)
        attention = self._training_attention(plan)
        critic = None
        if critic_inputs is not None:
            critic = self._critic_plan(
                actor_items, critic_inputs, plan.output_spans, entity_offset=self._entity_offset, characters=characters,
            )

        policy_items_list: list[PreparedRecipeDecision] = []
        policy_key_spans_list: list[tuple[int, int]] = []
        policy_output_spans_list: list[tuple[int, int]] = []
        for pos, i in enumerate(actor):
            if metadata[i][1]:
                policy_items_list.append(prepared_decisions[i])
                policy_key_spans_list.append((scene.starts[pos], scene.starts[pos + 1]))
                policy_output_spans_list.append(plan.output_spans[pos])
        policy_items = tuple(policy_items_list)
        policy_key_spans = tuple(policy_key_spans_list)
        policy_output_spans = tuple(policy_output_spans_list)
        actions = (
            pack_decision_actions(policy_items, policy_key_spans, policy_output_spans, entity_offset=self._entity_offset)
            if policy_items else None
        )
        integers = (
            scene.indices, plan.gather,
            actions.output_starts if actions is not None else None,
            actions.root_owners if actions is not None else None,
            actions.root_starts if actions is not None else None,
            actions.routes.packed if actions is not None else None,
        )
        slab = native_slab.pack(
            device, integers, (scene.weights,), rows=[item.entities.as_rows() for item in actor_items],
        )
        if slab is not None:
            transfer, entities_batch = slab.transfer, slab.recipes
            assert entities_batch is not None
        else:
            transfer = None
            entities_batch = concat_prepared_recipe_batches([item.entities for item in actor_items])

        successor_batch: _PreparedSuccessorBatch | None = None
        if successor:
            succ_plan = plan_successor_pack(
                plan.starts[-1], plan.output_spans, actor, successor, prepared_decisions,
                [row[0] for row in metadata],
                entity_offset=self._entity_offset, operation_ids=self._operation_ids,
                role_ids=self._role_ids, category_ids=self._category_ids,
            )
            teacher = self._prepare_teacher_targets([metadata[i][0] for i in successor])
            positions: list[int] = []
            for pos, i in enumerate(successor):
                step = metadata[i][0]
                layout = prepared_decisions[i].scene
                base = succ_plan.starts[pos] + self._entity_offset
                for row in chain(step.visible_before_rows, step.visible_removed_rows):
                    local = layout.row_position(row)
                    assert local >= 0, f"Missing supervised row {row} in decision {i}"
                    positions.append(base + local)
                assert len(positions) == teacher.bounds[pos + 1], f"Misaligned targets for decision {i}"
            counts = np.diff(np.asarray(teacher.bounds, dtype=np.int64))
            owners = np.repeat(np.arange(len(successor), dtype=np.int64), counts)
            succ_arrays = tuple(
                np.asarray(arr, dtype=np.int64) for arr in (
                    succ_plan.op_ids, succ_plan.row_roles, succ_plan.row_base_indices,
                    succ_plan.scalar_roles, succ_plan.scalar_values, succ_plan.cat_roles,
                    succ_plan.cat_ids, succ_plan.gather, positions, owners, counts,
                )
            )
            succ_slab = native_slab.pack(device, tuple(arr if len(arr) else None for arr in succ_arrays))
            # Only layers before the final readout attend over every successor row.
            succ_attention = None
            if len(self._successor_order) > 1:
                succ_attention = PackedSceneAttention.for_layout(
                    succ_plan.starts, head_width=self._head_width, dtype=self.entities.compute_dtype, device=device,
                ).prepare()
            successor_batch = _PreparedSuccessorBatch(
                successor, succ_plan, teacher, succ_attention, succ_arrays,
                None if succ_slab is None else succ_slab.transfer,
            )

        root_indices_arr: NDArray[np.int64] | None = None
        if actions is not None:
            ordinals = np.asarray([step.command_ordinal for step, policy, _ in metadata if policy], dtype=np.int64)
            if np.any((ordinals < 0) | (ordinals >= np.diff(actions.root_starts))):
                raise RecipeError("Recipe command is outside the decision routes")
            root_indices_arr = actions.root_starts[:-1] + ordinals

        return PreparedTrainingBatch(
            actor, actor_readout_indices, scene, plan, entities_batch, attention,
            policy_items, policy_key_spans, policy_output_spans, actions, transfer,
            successor_batch, root_indices_arr, critic,
        )

    def training_batch_losses(
        self, requests: Sequence[TrainingLossRequest[RecipeStep]], *, readout_rows: Sequence[torch.Tensor] | None = None,
        critic_inputs: Sequence[CriticInputs] | None = None, critic_trunk_grad_scale: float = DEFAULT_CRITIC_TRUNK_GRAD_SCALE,
        critic_stats_sink: list[torch.Tensor] | None = None,
        pcgrad_cap: float | None = None, pcgrad_stats_sink: list[torch.Tensor] | None = None,
        pcgrad_stops: tuple[int, ...] = (), prepared: PreparedTrainingBatch | None = None,
    ) -> TrainingBatchLosses[torch.Tensor]:
        device = self.device
        batch = self.prepare_training_batch(requests, critic_inputs=critic_inputs) if prepared is None else prepared
        empty = torch.empty(0, dtype=torch.float32, device=device)
        actor = batch.actor
        if not actor:
            return TrainingBatchLosses(empty, empty, empty)

        # Run the detached teacher before retaining the student forward activations.
        successor = batch.successor_batch
        targets = self._successor_targets_from_prepared(successor.teacher) if successor is not None else empty
        packed_readouts = self._packed_training_readouts(requests, readout_rows)
        assert batch.scene is not None and batch.plan is not None and batch.entities is not None
        if batch.actor_readout_indices is None:
            actor_readouts = packed_readouts
        else:
            actor_readouts = select_rows(packed_readouts, to_device(batch.actor_readout_indices, device, dtype=torch.long))
        uploaded = None if batch.transfer is None else batch.transfer.bind(device)
        entities = self.entities.encode_prepared(batch.entities, uploaded)
        encoded_entities, _ = self.scene_encoder.encode_prepared(batch.scene, entities, uploaded)
        tiles = batch.attention_tiles
        pack = self._gather_scene(batch.plan, actor_readouts, encoded_entities, uploaded, tiles[0][1], pad=False)
        if len(tiles) == 1:
            packed_output = self._scene_forward_packed(pack, count=len(actor), online=False)
        else:
            character = pack.character_slices[0][0] if pack.character_slices else None
            packed_output = self.scene.packed_tiles(
                pack.tokens, tuple((size, layout.bind(), None) for size, layout in tiles),
                compute_dtype=self.entities.compute_dtype, normalize=False, layer_order=self._actor_order, character=character,
            )

        if (successor is not None and pcgrad_cap is not None) or (batch.critic is not None and critic_stats_sink is not None):
            # Physical batches concatenate whole character runs. The gather
            # must leave their decision order intact for PCGrad boundaries.
            if pcgrad_stops and len(pack.character_slices) > 1:
                assert all(span[0] == pack.starts[i] for i, span in enumerate(pack.output_spans))
            policy_output, successor_output, critic_output = _split_pcgrad(
                packed_output, pcgrad_cap, pcgrad_stats_sink, pcgrad_stops, actor,
                successor.decisions if successor is not None else (), pack.starts, critic_stats_sink,
            )
        else:
            policy_output = successor_output = critic_output = packed_output

        critic_logits = None
        if batch.critic is not None:
            inputs = self._bind_critic_inputs(batch.critic, critic_output, trunk_grad_scale=critic_trunk_grad_scale)
            critic_logits = self._critic_from_prepared(inputs, packed_readouts)

        policy_states = self._score_decisions(
            batch.policy_items, packed_keys=encoded_entities, key_spans=batch.policy_key_spans,
            packed_output=policy_output, output_spans=batch.policy_output_spans,
            compute_entropy=True, packed_actions=batch.actions, uploaded=uploaded,
        )

        difference_values = (
            self._successor_losses(successor_output, successor, targets) if successor is not None else empty
        )

        selected_lp = entropy = empty
        if policy_states:
            assert batch.root_indices is not None
            roots = policy_states[0]
            selected_lp = roots._packed_log_probs.index_select(0, to_device(batch.root_indices, device, dtype=torch.long))
            assert roots._packed_root_entropies is not None
            entropy = roots._packed_root_entropies
        return TrainingBatchLosses(selected_lp, difference_values, entropy, critic_logits)

    @torch.no_grad()
    def training_critic_values(
        self, requests: Sequence[TrainingLossRequest[RecipeStep]], *, readout_rows: Sequence[torch.Tensor],
        critic_inputs: Sequence[CriticInputs], visible_round: VisibleRound | None = None,
        compare_visible: bool = False, prepared: object | None = None,
    ) -> torch.Tensor:
        """Return an [N, bins] matrix of FP32 HL-Gauss remaining-progress logits."""
        steps = [steps[position] for steps, positions, _, _ in requests for position in positions]
        if not steps:
            return torch.empty((0, self.critic.bins), dtype=torch.float32, device=self.device)
        packed_histories = self._packed_training_readouts(requests, readout_rows)
        assert prepared is None or isinstance(prepared, _CriticPlan)
        inputs = self._prepare_critic_inputs(
            steps, critic_inputs, packed_histories, visible_round=visible_round,
            compare_visible=compare_visible, prepared=prepared,
        )
        return self._critic_from_prepared(inputs, packed_histories)

    def training_memory(self, active_bytes: int, gradient_bytes: int) -> RecipeTrainingMemory:
        history = self.history
        layer = self.scene.blocks[0]
        heads = layer.self_attention.num_heads
        base_hidden = self._scene_feed_forward_width
        scene_hidden = max(
            base_hidden,
            *(block.active_feed_forward_width for block in self.scene.blocks),
        )
        critic = self._critic_configuration
        triton_attention = PackedSceneAttention.uses_triton(
            head_width=self._head_width, dtype=self.entities.compute_dtype, device=self.device,
        )
        return RecipeTrainingMemory(
            active_bytes=active_bytes, gradient_bytes=gradient_bytes, width=self.entities.width,
            heads=heads, scene_layers=len(self._actor_order),
            successor_layers=len(self._successor_order),
            scene_hidden=scene_hidden, scene_compute_bytes=self.entities.compute_dtype.itemsize,
            history_slots=history.slots, history_layers=len(history.mingru.layers),
            history_pool_pads_keys=packed_scene_readout_uses_padding(device=self.device),
            critic_layers=critic.layers,
            critic_feed_forward=base_hidden,
            history_width=history.width,
            triton_attention=triton_attention,
        )

    def training_memory_columns(
        self, records: bytes, policy: NDArray[np.bool_], difference: NDArray[np.bool_],
    ) -> NDArray[np.int64]:
        return decision_columns(records, policy, difference, slots=self.history.slots, width=self.entities.width)

    def training_memory_work(
        self, steps: Sequence[RecipeStep], *, include_policy: Sequence[bool], include_difference: Sequence[bool],
    ) -> tuple[RecipeDecisionWork, ...]:
        columns = self.training_memory_columns(
            b"".join(step.planning for step in steps), np.asarray(include_policy, dtype=np.bool_),
            np.asarray(include_difference, dtype=np.bool_),
        )
        return tuple(RecipeDecisionWork(*row) for row in columns.T.tolist())
