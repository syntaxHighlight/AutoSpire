"""Shared scene Transformer, contextual interactive action heads, thin successor head, and causal history."""

from __future__ import annotations

import os
from bisect import bisect_left
from collections import Counter
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field, replace
from itertools import accumulate, chain, pairwise
from math import log1p
from operator import attrgetter
from typing import Any, Self

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from torch import nn

from autospire.config import (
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
from autospire.engine.native_batch import HistoryColumns, IndexColumn, prefix_indices
from autospire.json_types import JSONObject
from autospire.recipes import DecisionRecipes, RecipeChoice, RecipeError
from autospire.representation.packing import (
    PackedActionBatch,
    PackedScenePlan,
    PackedSettledBatch,
    PackedSuccessorPlan,
    PreparedRecipeBatch,
    build_action_routes,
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
from autospire.representation.recipe_steps import (
    ActionRoutes,
    PreparedRecipeDecision,
    RecipeChoiceToken,
    RecipeSelection,
    RecipeStep,
    RecipeTargets,
    ScoredChoicePrefix,
    forced_recipe_action,
)
from autospire.representation.scene_layout import SceneEncoding, SceneLayout
from autospire.representation.symbols import (
    ADD_TARGET_CONTROL,
    COMPLETION_CONTROLS,
    validate_symbols,
)
from autospire.training.batching import RecipeDecisionWork, RecipeTrainingMemory
from autospire.training.rloo_math import TrainingBatchLosses, TrainingLossRequest
from kernels.actor import use_actor_kernels, use_scene_kernels
from kernels.torch_device import ColumnTransfer, DeviceColumns, pack_indices_to_device, to_device
from kernels.torch_scene_attention import (
    PackedSceneAttention,
    packed_scene_readout_attention,
    packed_scene_readout_uses_padding,
)

from .critic import CriticHead, PreparedCriticBatch
from .history import CausalCache, HistoryEncoder, PreparedEpisodes, PreparedHistory
from .layers import (
    AffineTensors,
    CachedSplitFFN,
    CharacterExpertFFN,
    PackedReadout,
    TransformerLayer,
    TransformerStack,
    clear_training_weights,
    packed_readout_rows,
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
    "RecipePrefixRequest", "RecipeSelection", "RecipeStep", "RecipeTargets", "forced_recipe_action",
    "split_rng_key", "uniform_from_key",
]

_RMS_EPS = 1e-6

type _StepMetadata = tuple[RecipeStep, bool, bool]
type RecipePrefixRequest = tuple[RecipePolicyDecision, int, tuple[int, ...], tuple[RecipeChoiceToken, ...], int]


def _mix64(value: int) -> int:
    z = (value + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF


def split_rng_key(key: int) -> tuple[int, int]:
    """Deterministically split a 64-bit integer RNG key into (next_key, draw_key)."""
    base = key & 0xFFFFFFFFFFFFFFFF
    return _mix64(base), _mix64((base + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF)


def uniform_from_key(key: int) -> float:
    """Map an integer RNG key deterministically to a uniform float in [0, 1)."""
    return (_mix64(key & 0xFFFFFFFFFFFFFFFF) >> 11) * (1.0 / (1 << 53))


def _unit_rms_norm(rows: torch.Tensor) -> torch.Tensor:
    """Parameter-free per-row RMS normalization for scale-invariant successor targets."""
    values = rows.float()
    return values * torch.rsqrt(torch.mean(values * values, dim=-1, keepdim=True) + _RMS_EPS)


def _split_pcgrad(
    output: torch.Tensor, cap: float, stats: list[torch.Tensor], stops: tuple[int, ...],
    actor: Sequence[int], successor: Sequence[int], starts: tuple[int, ...],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map decision boundaries to real packed rows, excluding inactive metadata and padding."""
    groups = []
    begin = 0
    for end in (*stops, actor[-1] + 1):
        count = starts[bisect_left(actor, end)] - starts[bisect_left(actor, begin)]
        groups.append((count, bisect_left(successor, begin) < bisect_left(successor, end)))
        begin = end
    pair = _PCGradSplit.apply(output[:starts[-1]], cap, stats, tuple(groups))
    assert isinstance(pair, tuple)
    return pair[0], pair[1]


class _PCGradSplit(torch.autograd.Function):
    """Duplicate trunk output `base` for policy and successor heads, applying Asymmetric PCGrad + norm cap in backward."""

    @staticmethod
    def forward(
        ctx: Any, base: torch.Tensor, cap: float, stats_sink: list[torch.Tensor],
        groups: tuple[tuple[int, bool], ...] = (),
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx.groups = groups or ((len(base), True),)
        ctx.cap = cap
        ctx.stats_sink = stats_sink
        ctx.base_dtype = base.dtype
        return base.clone(), base.clone()

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[torch.Tensor, None, None, None]:
        raw_pol, raw_diff = grad_outputs
        if raw_pol is None and raw_diff is None:
            raise RuntimeError("PCGrad split requires at least one gradient branch")
        ref = raw_pol if raw_pol is not None else raw_diff
        g_pol = torch.zeros_like(ref, dtype=torch.float32) if raw_pol is None else raw_pol.float()
        g_diff = torch.zeros_like(ref, dtype=torch.float32) if raw_diff is None else raw_diff.float()
        lengths = [n for n, _ in ctx.groups]
        if use_scene_kernels(g_pol.device):
            from kernels._triton_learner import pcgrad

            result, reports = pcgrad(g_pol, g_diff, ctx.cap, lengths)
            ctx.stats_sink.extend(row for row, (_, active) in zip(reports.unbind(), ctx.groups, strict=True) if active)
            return result.to(ctx.base_dtype), None, None, None

        def reduce_groups(values: torch.Tensor) -> torch.Tensor:
            # Keep each original FP32 reduction intact. Only the scalar algebra is batched.
            if len(lengths) == 1:
                return values.sum().reshape(1)
            return torch.stack([part.sum() for part in values.split(lengths)])

        def broadcast(values: torch.Tensor) -> torch.Tensor:
            if len(lengths) == 1:
                return values
            return torch.cat([v.expand(n, 1) for v, n in zip(values.unbind(), lengths, strict=True)])

        pol_norm_sq = reduce_groups(g_pol * g_pol)
        pol_norm = torch.sqrt(pol_norm_sq)
        diff_norm = torch.sqrt(reduce_groups(g_diff * g_diff))
        dot = reduce_groups(g_diff * g_pol)
        has_pol = pol_norm > 1e-8
        has_both = has_pol & (diff_norm > 1e-8)
        conflict = has_both & (dot < 0.0)
        # Asymmetric PCGrad: remove only the conflicting (negative) projection of g_diff onto g_pol.
        coefficient = torch.where(conflict, dot / (pol_norm_sq + 1e-12), 0.0)
        g_proj = g_diff - broadcast(coefficient) * g_pol
        proj_norm = torch.sqrt(reduce_groups(g_proj * g_proj))
        zero = torch.zeros((), dtype=torch.float32, device=g_pol.device)
        one = torch.ones((), dtype=torch.float32, device=g_pol.device)
        # Relative gradient norm cap: ||g_eff|| <= cap * ||g_pol||, and 0 when batch has no policy signal.
        scale = torch.where(
            has_pol,
            torch.minimum(one, (ctx.cap * pol_norm) / (proj_norm + 1e-12)),
            zero,
        )
        g_eff = g_proj * broadcast(scale)
        eff_norm = torch.sqrt(reduce_groups(g_eff * g_eff))
        cos = torch.where(has_both, dot / (pol_norm * diff_norm + 1e-12), zero)
        conflict_f = torch.where(conflict, one, zero)
        raw_ratio = torch.where(has_both, diff_norm / (pol_norm + 1e-12), zero)
        eff_ratio = torch.where(has_both, eff_norm / (pol_norm + 1e-12), zero)
        has_both_f = torch.where(has_both, one, zero)
        reports = torch.stack((cos, conflict_f, raw_ratio, eff_ratio, has_both_f), dim=1).detach()
        ctx.stats_sink.extend(row for row, (_, active) in zip(reports.unbind(), ctx.groups, strict=True) if active)
        return (g_pol + g_eff).to(ctx.base_dtype), None, None, None


@dataclass(slots=True)
class _SceneTeacher:
    """Non-Module container so EMA teacher weights stay outside RecipePolicy.parameters()."""

    entities: EntityRecipeEncoder
    scene_encoder: SceneEncoder

    def weights(self) -> dict[str, torch.Tensor]:
        result = {f"entities.{k}": v.detach().clone() for k, v in self.entities.state_dict().items()}
        result.update({f"scene_encoder.{k}": v.detach().clone() for k, v in self.scene_encoder.state_dict().items()})
        return result

    def to(self, device: torch.device) -> None:
        if self.entities.embedding.weight.device != device:
            self.entities.to(device)
            self.scene_encoder.to(device)
            self.entities.refresh_frozen_weights()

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
        self.entities.refresh_frozen_weights()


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
    uniforms = np.fromiter((uniform_from_key(k) for k in keys), dtype=np.float32, count=len(keys))
    return RootSampling(width, starts[0], gather, last, uniforms)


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
    offsets: torch.Tensor
    output_spans: tuple[tuple[int, int], ...] = ()
    character_slices: tuple[tuple[str, int, int], ...] = ()
    attention: PackedSceneAttention | None = None


@dataclass(frozen=True, slots=True, eq=False)
class PreparedCriticInputs:
    packed_visible: torch.Tensor
    batch: PreparedCriticBatch | None
    packed_enemy_anchors: torch.Tensor | None
    packed_room_anchors: torch.Tensor | None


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
    plan: PackedSuccessorPlan
    supervised_rows: tuple[tuple[int, ...], ...]
    attention: PackedSceneAttention
    row_starts: tuple[int, ...]
    owners: NDArray[np.int64]
    counts: NDArray[np.int32]
    arrays: tuple[Sequence[int] | NDArray[np.int32] | NDArray[np.int64], ...]
    transfer: ColumnTransfer | None


@dataclass(frozen=True, slots=True, eq=False)
class _PreparedTrainingPrefixes:
    parent_specs: tuple[tuple[int, int], ...]
    choices: _PreparedChoices
    prefixes: PreparedPrefixes
    prefix_transfer: ColumnTransfer | None
    chosen: NDArray[np.int64]
    job_owners: NDArray[np.int64]
    token_owners: NDArray[np.int64]
    prefix_jobs_count: int
    prefix_parent_indices: tuple[tuple[int, tuple[int, ...], tuple[RecipeChoiceToken, ...]], ...]


@dataclass(frozen=True, slots=True, eq=False)
class PreparedTrainingBatch:
    metadata: tuple[_StepMetadata, ...]
    actor: tuple[int, ...]
    actor_items: tuple[PreparedRecipeDecision, ...]
    actor_readout_indices: NDArray[np.int64] | None
    scene: PreparedScene | None
    plan: PackedScenePlan | None
    entities: PreparedRecipeBatch | None
    attention: PackedSceneAttention | None
    policy_items: tuple[PreparedRecipeDecision, ...]
    policy_key_spans: tuple[tuple[int, int], ...]
    policy_output_spans: tuple[tuple[int, int], ...]
    actions: PackedActionBatch | None
    transfer: ColumnTransfer | None
    successor: tuple[int, ...]
    successor_batch: _PreparedSuccessorBatch | None
    teacher_targets: _PreparedTeacherTargets | None
    root_indices: NDArray[np.int64] | None
    prefixes: _PreparedTrainingPrefixes | None


@dataclass(frozen=True, slots=True, eq=False)
class RecipePolicyDecision:
    _packed_log_probs: torch.Tensor
    _root_start: int
    _root_stop: int
    choices: tuple[RecipeChoice | None, ...]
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
    choice_contexts: dict[int, _ChoiceContext] = field(default_factory=dict, repr=False)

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
        return range(len(self.choices))


@dataclass(frozen=True, slots=True, eq=False)
class _ChoiceContext:
    choice: RecipeChoice
    rows: NDArray[np.int64]
    tokens: torch.Tensor
    bases: torch.Tensor
    index: int


@dataclass(frozen=True, slots=True, eq=False)
class _PreparedChoices:
    lo: int
    hi: int
    actions: PackedActionBatch
    choices: list[tuple[RecipeChoice, NDArray[np.int64]]]


@dataclass(frozen=True, slots=True, eq=False)
class PreparedPrefixes:
    parents: list[_PreparedChoices | None]
    token_sources: list[int]
    base_sources: list[int]
    indices: NDArray[np.int64]
    sizes: tuple[int, ...]
    starts: tuple[int, ...]
    longest: int
    bounds: NDArray[np.float32]


type _PrefixRows = tuple[_ChoiceContext | _PreparedChoices, tuple[int, ...], tuple[RecipeChoiceToken, ...]]


def _prepare_prefix_rows(items: Sequence[_PrefixRows]) -> PreparedPrefixes:
    # Items retain the buffers while we deduplicate by identity. Source positions
    # address the compact scored batch, independently for tokens and parents.
    parents = []
    token_sources = []
    base_sources = []
    token_offsets: dict[int, int] = {}
    base_offsets: dict[int, int] = {}
    token_count = base_count = 0
    spans = []
    bounds = []
    base_indices = []
    pick_owners = []
    order = []
    counts = []
    for i, (context, picks, legal) in enumerate(items):
        if isinstance(context, _PreparedChoices):
            # A cold online context will materialize one token view and one base.
            parents.append(context)
            choice, raw_rows = context.choices[0]
            token_key = base_key = id(context)
            n_tokens, n_bases, index = context.hi - context.lo, 1, 0
        else:
            parents.append(None)
            choice, raw_rows = context.choice, context.rows
            token_key, base_key = id(context.tokens), id(context.bases)
            n_tokens, n_bases, index = len(context.tokens), len(context.bases), context.index
        if token_key not in token_offsets:
            token_sources.append(i)
            token_offsets[token_key] = token_count
            token_count += n_tokens
        if base_key not in base_offsets:
            base_sources.append(i)
            base_offsets[base_key] = base_count
            base_count += n_bases
        offset = token_offsets[token_key]
        base = base_offsets[base_key] + index
        rows = raw_rows + offset if offset else raw_rows
        spans.append((rows, picks, tuple(token if isinstance(token, int) else -COMPLETION_CONTROLS[token]
                                         for token in legal)))
        bounds.append((log1p(choice.minimum), log1p(choice.maximum), log1p(len(picks))))
        base_indices.append(base)
        counts.append(max(len(picks), 1))
        pick_owners.extend([i] * len(picks))
        order.extend(range(1, len(picks) + 1) if choice.ordered else [0] * len(picks))

    buffer, starts, adds = prefix_indices(spans, ADD_TARGET_CONTROL)
    sizes = (starts[-1], starts[-1], len(pick_owners), sum(adds), sum(adds),
             len(items), len(pick_owners), len(order), len(counts))
    indices = np.concatenate((buffer, np.asarray(base_indices + pick_owners + order + counts, dtype=np.int64)))
    return PreparedPrefixes(
        parents, token_sources, base_sources, indices, sizes, starts, max(order, default=0),
        np.asarray(bounds, dtype=np.float32),
    )


def _pick_positions(length: int, values: torch.Tensor) -> torch.Tensor:
    return 1.0 + sinusoidal_positions(length, values.shape[-1], values.dtype, device=values.device)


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
    shifted = scores - select_rows(maximum, owners)
    totals = torch.zeros_like(maximum)
    totals.index_add_(0, owners, torch.exp(shifted))
    return shifted - torch.log(select_rows(totals, owners))


def _swiglu_pair_score(in_proj: nn.Linear, out_proj: nn.Linear, pair: torch.Tensor) -> torch.Tensor:
    projected = policy_linear(in_proj, pair.float())
    gate, up = projected.chunk(2, dim=-1)
    hidden = F.silu(gate) * up
    return policy_linear(out_proj, hidden)[..., 0]


class RecipePolicy(nn.Module):
    supports_pcgrad: bool = True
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
        self.scene_encoder = SceneEncoder(width, validate_symbols(relation_kinds))
        self._scene_teacher: _SceneTeacher | None = None
        self.operation_embeddings = nn.Embedding(len(operations), width)
        self.role_embeddings = nn.Embedding(len(roles), width)
        self.category_embeddings = nn.Embedding(len(categories), width)
        self.controls = nn.Embedding(4, width)
        self.scalar_weight = nn.Parameter(torch.randn(width) * width**-0.5)
        self.position_weight = nn.Parameter(torch.randn(width) * width**-0.5)

        # Contextual interactive action and choice-prefix heads (2-layer SwiGLU MLPs over post-backbone H).
        self.action_scorer_in = nn.Linear(2 * width, 2 * width)
        self.action_scorer_out = nn.Linear(width, 1)
        with torch.no_grad():
            self.action_scorer_out.weight.mul_(0.1)
            self.action_scorer_out.bias.zero_()

        self.choice_bounds = nn.Linear(3, width, bias=False)
        self.choice_scorer_in = nn.Linear(2 * width, 2 * width)
        self.choice_scorer_out = nn.Linear(width, 1)
        with torch.no_grad():
            self.choice_scorer_out.weight.mul_(0.1)
            self.choice_scorer_out.bias.zero_()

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
        self.successor_blocks = nn.ModuleList([
            TransformerLayer(width, heads, scene_hidden) for _ in range(len(successor_symbols))
        ])
        self.successor_norm = nn.RMSNorm(width, eps=1e-5)
        self.successor_out = nn.Linear(width, width)

        self._actor_order = tuple(actor_symbols[symbol] for symbol in actor)
        self._successor_order = tuple(successor_symbols[symbol] for symbol in successor)
        self._head_width = width // heads
        self._online_buckets: Counter[str] = Counter()

        self.scene_summary = nn.Parameter(torch.randn(1, width) * width**-0.5)
        self.removed = nn.Parameter(torch.randn(width) * width**-0.5)
        self.history_before = nn.Linear(width, width, bias=False)
        self.history_after = nn.Linear(width, width, bias=False)
        self.history = HistoryEncoder(
            width=width if history_width is None else history_width,
            heads=heads if history_heads is None else history_heads, layers=history_layers, slots=history_slots,
            input_width=width, output_width=width,
        )
        self.critic = CriticHead(
            width, critic_move_count, heads=heads, layers=critic_config.layers, feed_forward_width=scene_hidden,
            definition_width=self.entities.embedding_width, compute_dtype=self.entities.compute_dtype,
            readout_hidden_width=critic_config.readout_hidden_width, readout_layers=critic_config.readout_layers,
            bins=critic_config.bins,
        )
        self._critic_configuration = critic_config
        self._cache_frozen = False
        self._frozen_cache_valid = False
        self._frozen_qkv: tuple[torch.Tensor, ...] | None = None
        self._frozen_ffn: tuple[dict[str, tuple[AffineTensors, AffineTensors]] | None, ...] | None = None
        self._frozen_split_ffn: tuple[CachedSplitFFN | None, ...] | None = None
        self._frozen_operation_table: torch.Tensor | None = None
        self._precomputed_targets: tuple[torch.Tensor, tuple[int, ...]] | None = None

    @property
    def device(self) -> torch.device:
        return self.entities.embedding.weight.device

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
            # Recomputing a cohort's history needs only the entity weights.
            if history_only:
                self.entities.refresh_frozen_weights()
                try:
                    yield
                finally:
                    self.entities.disable_frozen_weights(release=False)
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

    def _clear_frozen_cache(self, *, release: bool = False) -> None:
        self._frozen_cache_valid = False
        self.entities.disable_frozen_weights(release=release)
        self.history.clear_pool_cache(release=release)
        for stack in (self.scene, self.critic.transformer):
            for block in stack.blocks:
                assert isinstance(block, TransformerLayer)
                block.disable_projections(release=release)

    def _release_frozen_cache(self) -> None:
        self._clear_frozen_cache(release=True)
        self._frozen_qkv = None
        self._frozen_ffn = None
        self._frozen_split_ffn = None
        self._frozen_operation_table = None
        self.scene.clear_cuda_graphs()

    def _refresh_frozen_cache(self) -> None:
        with torch.inference_mode(False), torch.no_grad():
            compute_dtype = self.entities.compute_dtype
            device = self.device
            op_dtype = self.operation_embeddings.weight.dtype
            can_update_in_place = (
                self._frozen_qkv is not None
                and self._frozen_ffn is not None
                and self._frozen_split_ffn is not None
                and self._frozen_operation_table is not None
                and len(self._frozen_qkv) == len(self.scene.blocks)
                and (
                    not self._frozen_qkv
                    or (self._frozen_qkv[0].device == device and self._frozen_qkv[0].dtype == compute_dtype)
                )
                and self._frozen_operation_table.device == device
                and self._frozen_operation_table.dtype == op_dtype
            )
            if not can_update_in_place:
                self._release_frozen_cache()
            self.entities.refresh_frozen_weights()
            self.history.refresh_pool_cache()
            for block in self.scene.blocks:
                assert isinstance(block, TransformerLayer)
                block.refresh_projections(compute_dtype, critic=False)
            # The Critic's final thin readout uses FP32 master parameters.
            critic_blocks = self.critic.transformer.blocks
            for index in range(len(critic_blocks) - 1):
                block = critic_blocks[index]
                assert isinstance(block, TransformerLayer)
                block.refresh_projections(compute_dtype, critic=True)
            if can_update_in_place:
                assert self._frozen_qkv is not None
                assert self._frozen_ffn is not None
                assert self._frozen_split_ffn is not None
                assert self._frozen_operation_table is not None
                for idx, block in enumerate(self.scene.blocks):
                    assert isinstance(block, TransformerLayer)
                    block.self_attention.fused_qkv_weight(compute_dtype, out=self._frozen_qkv[idx])
                    if block.has_character_experts:
                        dst_ffns = self._frozen_ffn[idx]
                        dst_split = self._frozen_split_ffn[idx]
                        assert dst_ffns is not None and dst_split is not None
                        (dst_sh_in, dst_sh_out), dst_exp_only, (
                            _, dst_in_w_t, dst_in_b, dst_out_w_t, dst_out_b,
                        ) = dst_split
                        in_ws: list[torch.Tensor] = []
                        in_bs: list[torch.Tensor] = []
                        out_ws: list[torch.Tensor] = []
                        out_bs: list[torch.Tensor] = []
                        for name in self._character_names:
                            (in_w, in_b), (out_w, out_b) = block.fused_ffn_parameters(name)
                            (dst_in_w, dst_in_b_c), (dst_out_w, dst_out_b_c) = dst_ffns[name]
                            dst_in_w.copy_(in_w.detach().to(compute_dtype))
                            dst_in_b_c.copy_(in_b.detach().to(compute_dtype))
                            dst_out_w.copy_(out_w.detach().to(compute_dtype))
                            dst_out_b_c.copy_(out_b.detach().to(compute_dtype))
                            expert = block.character_experts[name]
                            assert isinstance(expert, CharacterExpertFFN)
                            ew_in = expert.feed_forward_in.weight.detach().to(compute_dtype)
                            eb_in = expert.feed_forward_in.bias.detach().to(compute_dtype)
                            ew_out = expert.feed_forward_out.weight.detach().to(compute_dtype)
                            eb_out = expert.feed_forward_out.bias.detach().to(compute_dtype)
                            (dst_ew_in, dst_eb_in), (dst_ew_out, dst_eb_out) = dst_exp_only[name]
                            dst_ew_in.copy_(ew_in)
                            dst_eb_in.copy_(eb_in)
                            dst_ew_out.copy_(ew_out)
                            dst_eb_out.copy_(eb_out)
                            in_ws.append(ew_in)
                            in_bs.append(eb_in)
                            out_ws.append(ew_out)
                            out_bs.append(eb_out)
                        dst_sh_in[0].copy_(block.feed_forward_in.weight.detach().to(compute_dtype))
                        dst_sh_in[1].copy_(block.feed_forward_in.bias.detach().to(compute_dtype))
                        dst_sh_out[0].copy_(block.feed_forward_out.weight.detach().to(compute_dtype))
                        dst_sh_out[1].copy_(block.feed_forward_out.bias.detach().to(compute_dtype))
                        dst_in_w_t.copy_(torch.stack(in_ws, dim=0).transpose(-1, -2))
                        dst_in_b.copy_(torch.stack(in_bs, dim=0))
                        dst_out_w_t.copy_(torch.stack(out_ws, dim=0).transpose(-1, -2))
                        dst_out_b.copy_(torch.stack(out_bs, dim=0))
                self._frozen_operation_table.copy_(
                    torch.cat((self.operation_embeddings.weight, self.controls.weight[:1]), dim=0).detach(),
                )
                self._frozen_cache_valid = True
                return

            qkvs: list[torch.Tensor] = []
            ffns: list[dict[str, tuple[AffineTensors, AffineTensors]] | None] = []
            split_ffns: list[CachedSplitFFN | None] = []
            char_index = {name: idx for idx, name in enumerate(self._character_names)}
            for block in self.scene.blocks:
                assert isinstance(block, TransformerLayer)
                qkvs.append(block.self_attention.fused_qkv_weight(compute_dtype).detach())
                if block.has_character_experts:
                    char_ffns: dict[str, tuple[AffineTensors, AffineTensors]] = {}
                    exp_only: dict[str, tuple[AffineTensors, AffineTensors]] = {}
                    in_ws = []
                    in_bs = []
                    out_ws = []
                    out_bs = []
                    for name in self._character_names:
                        (in_w, in_b), (out_w, out_b) = block.fused_ffn_parameters(name)
                        char_ffns[name] = (
                            (in_w.detach().to(compute_dtype), in_b.detach().to(compute_dtype)),
                            (out_w.detach().to(compute_dtype), out_b.detach().to(compute_dtype)),
                        )
                        expert = block.character_experts[name]
                        assert isinstance(expert, CharacterExpertFFN)
                        ew_in = expert.feed_forward_in.weight.detach().to(compute_dtype)
                        eb_in = expert.feed_forward_in.bias.detach().to(compute_dtype)
                        ew_out = expert.feed_forward_out.weight.detach().to(compute_dtype)
                        eb_out = expert.feed_forward_out.bias.detach().to(compute_dtype)
                        exp_only[name] = ((ew_in, eb_in), (ew_out, eb_out))
                        in_ws.append(ew_in)
                        in_bs.append(eb_in)
                        out_ws.append(ew_out)
                        out_bs.append(eb_out)
                    shared_pair = (
                        (block.feed_forward_in.weight.detach().to(compute_dtype),
                         block.feed_forward_in.bias.detach().to(compute_dtype)),
                        (block.feed_forward_out.weight.detach().to(compute_dtype),
                         block.feed_forward_out.bias.detach().to(compute_dtype)),
                    )
                    stacked_experts = (
                        char_index,
                        torch.stack(in_ws, dim=0).transpose(-1, -2).contiguous(),
                        torch.stack(in_bs, dim=0).contiguous(),
                        torch.stack(out_ws, dim=0).transpose(-1, -2).contiguous(),
                        torch.stack(out_bs, dim=0).contiguous(),
                    )
                    ffns.append(char_ffns)
                    split_ffns.append((shared_pair, exp_only, stacked_experts))
                else:
                    ffns.append(None)
                    split_ffns.append(None)
            self._frozen_qkv = tuple(qkvs)
            self._frozen_ffn = tuple(ffns)
            self._frozen_split_ffn = tuple(split_ffns)
            self._frozen_operation_table = torch.cat(
                (self.operation_embeddings.weight, self.controls.weight[:1]), dim=0,
            ).detach()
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
            entities_copy.refresh_frozen_weights()
            scene_copy.requires_grad_(False)
            teacher = _SceneTeacher(entities_copy, scene_copy)
            self._scene_teacher = teacher
        teacher.to(self.device)
        return teacher

    def scene_ema_parameters(self) -> dict[str, torch.Tensor]:
        return self._initialize_scene_teacher().weights()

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
        teacher.entities.refresh_frozen_weights()

    def _operation_table(self) -> torch.Tensor:
        if self._frozen_cache_valid and self._frozen_operation_table is not None and not torch.is_grad_enabled():
            return self._frozen_operation_table
        return torch.cat((self.operation_embeddings.weight, self.controls.weight[:1]), dim=0)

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
            return select_rows(self._operation_table(), op_idx).float()
        if routes.packed is not None:
            sizes = [len(values) for values in value_arrays]
            count = sum(sizes[1:])
            packed = uploaded[routes.packed] if uploaded else to_device(routes.packed, device, dtype=torch.long)
            transferred = packed.split((*sizes, count, count))
        else:
            all_owners_np = np.concatenate([np.asarray(part, dtype=np.int64) for part in owner_parts])
            all_roles_np = np.concatenate([np.asarray(part, dtype=np.int64) for part in role_parts])
            transferred = pack_indices_to_device((*value_arrays, all_owners_np, all_roles_np), device, dtype=torch.long)
        roots = select_rows(self._operation_table(), transferred[0]).float()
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
            scene = PreparedScene(scene_starts, None, [], None, [], [], None, [], None)
        else:
            scene = self.scene_encoder.prepare(layouts)
        characters = [self.resolve_character(item.character) for item in items] if self.has_character_experts else None
        plan = plan_scene_gather(layouts, scene.starts, self.history.slots, characters=characters)
        if resident:
            uniforms = np.fromiter((uniform_from_key(k) for k in keys), dtype=np.float32, count=len(keys))
            sampling = RootSampling(max(len(item.choices) for item in items), 0, None, None, uniforms)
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
        sampling = _root_sampling([len(item.choices) for item in items], starts[:-1], starts[-1], keys)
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
            scene.indices, plan.gather, plan.offsets,
            None if fused else sampling.gather, None if fused else sampling.last,
            actions.output_starts, actions.root_owners, actions.root_starts, actions.routes.packed,
            previous.batch.indices if previous else None, previous.batch.offsets if previous else None,
            records.indices if records else None, history.indices if history else None,
            plain.indices if plain else None, plain.routes.packed if plain else None,
        )
        floats = (
            scene.weights, sampling.uniforms, previous.batch.coefficients if previous else None,
            previous.position_values if previous else None, plain.pick_counts if plain else None,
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
                    device, (scene.indices, plan.gather, plan.offsets), (scene.weights,),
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
        if uploaded is not None:
            gather_idx, offsets_idx = uploaded[plan.gather], uploaded[plan.offsets]
        else:
            gather_idx, offsets_idx = pack_indices_to_device((plan.gather, plan.offsets), device, dtype=torch.int32)
        pool = torch.cat((
            self.scene_summary.float(),
            packed_readouts.float(),
            encoded_entities.float(),
        ), dim=0)
        packed = select_rows(pool, gather_idx)
        return (
            _ScenePack(
                pad_tokens(packed, plan.capacity),
                plan.starts,
                offsets_idx,
                plan.output_spans,
                plan.character_slices,
                None if root is None else root.attention,
            ),
            encoded_entities,
            key_starts,
        )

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
        attention = layout.bind(pack.offsets)
        output = self.scene.packed(
            pack.tokens, attention, compute_dtype=compute_dtype, normalize=False, frozen_critic=frozen_critic,
            layer_order=self._actor_order,
            character=character,
            character_slices=character_slices,
            cached_qkv=self._frozen_qkv if use_cache else None,
            cached_ffn=self._frozen_ffn if use_cache else None,
            cached_split_ffn=self._frozen_split_ffn if use_cache else None,
        )
        return output[:pack.starts[-1]]

    def _successor_pack_packed(
        self,
        base: torch.Tensor,
        actor_output_spans: Sequence[tuple[int, int]],
        actor_indices: Sequence[int],
        successor_indices: Sequence[int],
        prepared: dict[int, PreparedRecipeDecision],
        metadata: Sequence[_StepMetadata],
        *,
        prepared_successor: _PreparedSuccessorBatch | None = None,
    ) -> _ScenePack:
        """Pack action-conditioned successor scenes from pre-computed pure-NumPy gather indices."""
        device = self.device
        if prepared_successor is not None:
            plan = prepared_successor.plan
            if prepared_successor.transfer is not None:
                uploaded = prepared_successor.transfer.bind(device)
                empty_i64 = torch.empty(0, dtype=torch.long, device=device)
                ops, r_roles, r_vals, s_roles, s_vals, c_roles, c_vals, controls, pick_idx, pos_idx, gather_idx, offsets_idx = (
                    uploaded[arr] if len(arr) else empty_i64 for arr in prepared_successor.arrays
                )
            else:
                (ops, r_roles, r_vals, s_roles, s_vals, c_roles, c_vals,
                 controls, pick_idx, pos_idx, gather_idx, offsets_idx) = native_slab.upload_indices(
                    prepared_successor.arrays, device,
                )
            attention = prepared_successor.attention
        else:
            plan = plan_successor_pack(
                len(base), actor_output_spans, actor_indices, successor_indices, prepared,
                [row[0] for row in metadata],
                entity_offset=self._entity_offset, operation_ids=self._operation_ids,
                role_ids=self._role_ids, category_ids=self._category_ids,
            )
            (ops, r_roles, r_vals, s_roles, s_vals, c_roles, c_vals,
             controls, pick_idx, pos_idx, gather_idx, offsets_idx) = native_slab.upload_indices((
                plan.op_ids, plan.row_roles, plan.row_base_indices, plan.scalar_roles, plan.scalar_values,
                plan.cat_roles, plan.cat_ids, plan.ctrl_ids, plan.pick_base_indices,
                [p + 1 for p in plan.pick_ordered_positions] if plan.max_ordered else (),
                plan.gather, plan.offsets,
            ), device)
            attention = None
        base_fp32 = base.float()
        controls_w = self.controls.weight.float()
        width = self.entities.width

        pool_parts: list[torch.Tensor] = [base_fp32]
        if plan.op_ids:
            pool_parts.append(select_rows(self._operation_table(), ops).float())
        if plan.row_roles:
            pool_parts.append(self._operand_tokens("row", r_roles, r_vals, 0, base_fp32))
        if plan.scalar_roles:
            pool_parts.append(self._operand_tokens("scalar", s_roles, s_vals, 0))
        if plan.cat_roles:
            pool_parts.append(self._operand_tokens("category", c_roles, c_vals, 0))
        if plan.ctrl_ids:
            pool_parts.append(select_rows(controls_w, controls))
        if plan.pick_base_indices:
            pick_vecs = select_rows(base_fp32, pick_idx) + controls_w[ADD_TARGET_CONTROL]
            if plan.max_ordered:
                pos_table = torch.cat((
                    torch.zeros((1, width), dtype=torch.float32, device=device),
                    sinusoidal_positions(plan.max_ordered, width, torch.float32, device=device)
                    * self.position_weight.float(),
                ), dim=0)
                pick_vecs = pick_vecs + select_rows(pos_table, pos_idx)
            pool_parts.append(pick_vecs)
        pool_parts.append(torch.zeros((1, width), dtype=torch.float32, device=device))

        packed_tokens = select_rows(torch.cat(pool_parts, dim=0), gather_idx)
        return _ScenePack(packed_tokens, plan.starts, offsets_idx.int(), attention=attention)

    def _successor_readout_packed(
        self, pack: _ScenePack, rows: Sequence[tuple[int, ...]],
    ) -> tuple[torch.Tensor, tuple[int, ...]]:
        device = self.device
        selected = [tuple(self._entity_offset + row for row in scene_rows) for scene_rows in rows]
        positions, starts = packed_readout_rows(pack.starts, selected, device=device)
        readout = PackedReadout(positions, packed_scene_readout_attention(pack.starts, starts, device=device))
        compute_dtype = self.entities.compute_dtype
        layout = pack.attention or PackedSceneAttention.for_layout(
            pack.starts, head_width=self._head_width, dtype=compute_dtype, device=device,
        )
        attention = layout.bind(pack.offsets)
        tokens = pack.tokens.float()
        order = self._successor_order
        for index in order[:-1]:
            block = self.successor_blocks[index]
            assert isinstance(block, TransformerLayer)
            tokens = block.forward_packed(tokens, attention, compute_dtype=compute_dtype)
        last_block = self.successor_blocks[order[-1]]
        assert isinstance(last_block, TransformerLayer)
        output = last_block.forward_packed(tokens, readout.attention, compute_dtype=torch.float32, rows=readout.rows)
        projected = policy_linear(self.successor_out, policy_norm(self.successor_norm, output))
        return projected, starts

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
        if fused:
            from kernels._triton_actor import decision_log_probs

            packed_log_probs = decision_log_probs(
                policy_linear(self.action_scorer_in, pair.float()), self.action_scorer_out, bounds[0], self.logit_softcap,
            )
        else:
            scores = _apply_logit_softcap(
                _swiglu_pair_score(self.action_scorer_in, self.action_scorer_out, pair), self.logit_softcap,
            )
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
                packed_log_probs, root_starts[i], root_starts[i + 1], item.choices, item, history,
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

    def _prepare_choices(self, requests: Sequence[tuple[RecipePolicyDecision, int]]) -> _PreparedChoices:
        """Encode selected parent routes from one root pass, retaining packed context row numbers."""
        # Keep only the requested range when combining independent online passes.
        lo = min(state._out_start for state, _ in requests)
        hi = max(state._out_stop for state, _ in requests)
        items = []
        key_spans = []
        output_spans = []
        choices = []
        for state, ordinal in requests:
            choice = state.choices[ordinal]
            assert choice is not None
            prepared = state.prepared
            routes = prepared.decision.routes
            assert routes is not None
            action = routes.actions[ordinal] if ordinal < len(routes.actions) else None
            parent = build_action_routes(
                (action,), operation_ids=self._operation_ids, role_ids=self._role_ids, category_ids=self._category_ids,
                scene=prepared.scene, encoding=prepared.encoding, rank_travel=False,
            )
            items.append(replace(prepared, actions=parent))
            key_spans.append((state._key_start, state._key_stop))
            output_spans.append((state._out_start - lo, state._out_stop - lo))
            start = state._out_start - lo + self._entity_offset
            rows = np.fromiter((start + prepared.scene.row_position(row) for row in choice.rows),
                               dtype=np.int64, count=len(choice.rows))
            choices.append((choice, rows))

        packed = pack_decision_actions(items, key_spans, output_spans, entity_offset=self._entity_offset)
        return _PreparedChoices(lo, hi, packed, choices)

    def _choice_contexts(
        self, requests: Sequence[tuple[RecipePolicyDecision, int]], prepared: _PreparedChoices | None = None,
    ) -> list[_ChoiceContext]:
        plan = prepared if prepared is not None else self._prepare_choices(requests)
        packed, choices = plan.actions, plan.choices
        first = requests[0][0]
        tokens = first._packed_context[plan.lo:plan.hi].float()
        parents = self._encode_action_routes(packed.routes, row_source=tokens, preview_source=first._packed_keys)
        bases = select_rows(tokens, to_device(packed.output_starts, self.device, dtype=torch.long)) + parents
        return [_ChoiceContext(choice, rows, tokens, bases, i) for i, (choice, rows) in enumerate(choices)]

    def _choice_context(
        self, state: RecipePolicyDecision, ordinal: int, prepared: _PreparedChoices | None = None,
    ) -> _ChoiceContext:
        if ordinal not in state.choice_contexts:
            state.choice_contexts[ordinal] = self._choice_contexts(((state, ordinal),), prepared)[0]
        return state.choice_contexts[ordinal]

    def prepare_prefixes(self, requests: Sequence[RecipePrefixRequest]) -> PreparedPrefixes:
        """Prepare only scored requests, preserving the order used by sample_prefixes."""
        pending: dict[tuple[int, int], _PreparedChoices] = {}
        rows: list[_PrefixRows] = []
        for state, ordinal, picks, legal, _ in requests:
            if len(legal) == 1:
                continue
            context = state.choice_contexts.get(ordinal)
            if context is None:
                key = (id(state), ordinal)
                if key not in pending:
                    pending[key] = self._prepare_choices(((state, ordinal),))
                context = pending[key]
            rows.append((context, picks, legal))
        return _prepare_prefix_rows(rows)

    def _prefix_log_probs_batch(
        self, items: Sequence[tuple[_ChoiceContext, tuple[int, ...], tuple[RecipeChoiceToken, ...]]],
        prepared: PreparedPrefixes | None = None, *, transfer: ColumnTransfer | None = None,
    ) -> tuple[torch.Tensor, tuple[int, ...]]:
        """Gather all published candidates and reduce previous picks by prefix."""
        device = self.device
        if prepared is None:
            prepared = _prepare_prefix_rows(items)
        tokens = [items[i][0].tokens for i in prepared.token_sources]
        bases = [items[i][0].bases for i in prepared.base_sources]
        starts = prepared.starts
        if transfer is not None:
            uploaded = transfer.bind(device)
            indices = uploaded[prepared.indices]
            bounds_t = uploaded[prepared.bounds].view(prepared.bounds.shape)
        else:
            slab = native_slab.pack(device, (prepared.indices,), (prepared.bounds,))
            if slab is not None:
                uploaded = slab.transfer.bind(device)
                indices = uploaded[prepared.indices]
                bounds_t = uploaded[prepared.bounds].view(prepared.bounds.shape)
            else:
                indices = to_device(prepared.indices, device, dtype=torch.long)
                bounds_t = to_device(prepared.bounds, device, dtype=torch.float32)
        ctrl_t, owner_t, picked, positions, add_rows, base_idx, pick_owner, pick_order, pick_count = indices.split(
            prepared.sizes,
        )
        ctx = tokens[0] if len(tokens) == 1 else torch.cat(tokens)
        base = bases[0] if len(bases) == 1 else torch.cat(bases)
        prefix_vecs = select_rows(base, base_idx)
        if len(picked):
            previous = select_rows(ctx, picked)
            longest = prepared.longest
            if longest:
                weights = torch.cat((torch.ones_like(previous[:1]), _pick_positions(longest, previous)))
                previous = previous * weights[pick_order]
            sums = torch.zeros_like(prefix_vecs).index_add_(0, pick_owner, previous)
            prefix_vecs = prefix_vecs + sums / pick_count[:, None]

        prefix_vecs = prefix_vecs + policy_linear(self.choice_bounds, bounds_t)
        candidates = _embedding_rows(self.controls, ctrl_t).float()
        if len(add_rows):
            candidates = candidates.index_add(0, positions, select_rows(ctx, add_rows))
        scores = _apply_logit_softcap(
            _swiglu_pair_score(
                self.choice_scorer_in, self.choice_scorer_out, torch.cat((candidates, select_rows(prefix_vecs, owner_t)), dim=-1),
            ),
            self.logit_softcap,
        )
        return _root_segment_log_softmax(scores, owner_t, len(items)), starts

    def _prefix_log_probs(
        self, context: _ChoiceContext, picks: tuple[int, ...], legal: tuple[RecipeChoiceToken, ...],
    ) -> torch.Tensor:
        packed, _ = self._prefix_log_probs_batch(((context, picks, legal),))
        return packed

    def action_logp_and_entropy(
        self, state: RecipePolicyDecision, command_ordinal: int, selection: RecipeSelection = None,
        *, choice_prefixes: Sequence[ScoredChoicePrefix] = (),
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if command_ordinal not in state.command_ordinals:
            raise RecipeError("Recipe command is outside the decision routes")
        probability = state._packed_log_probs[state._root_start + command_ordinal]
        entropy = (
            state._packed_root_entropies[state._decision_index]
            if state._packed_root_entropies is not None
            else _entropy_from_log_probs(state.root_log_probs)
        )
        if state.choices[command_ordinal] is None:
            if selection is not None or choice_prefixes:
                raise RecipeError("Finite recipe route does not accept a selection")
            return probability, entropy
        selected = () if selection is None else selection
        actions: tuple[RecipeChoiceToken, ...] = ("cancel",) if selection is None else (*selected, "submit")
        if len(choice_prefixes) != len(actions):
            raise RecipeError("Recipe selection requires a complete published choice trace")
        context = None
        for i, (picks, legal, token) in enumerate(choice_prefixes):
            if token != actions[i] or picks != selected[:i] or token not in legal:
                raise RecipeError("Recipe selection disagrees with its published choice trace")
            if len(legal) > 1:
                if context is None:
                    context = self._choice_context(state, command_ordinal)
                prefix_lp = self._prefix_log_probs(context, picks, legal)
                probability = probability + prefix_lp[legal.index(token)]
                entropy = entropy + _entropy_from_log_probs(prefix_lp)
        return probability, entropy

    def sample_roots_arrays(
        self, states: Sequence[RecipePolicyDecision], keys: Sequence[int],
        *, prepared: RootSampling | None = None,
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
            counts = [len(state.choices) for state in states]
            if all(state._packed_log_probs is packed for state in states):
                starts = [state._root_start for state in states]
            else:
                packed = torch.cat([state.root_log_probs for state in states], dim=0)
                starts = list(accumulate(counts[:-1], initial=0))
            prepared = _root_sampling(counts, starts, len(packed), keys)
        if prepared.draws is not None:
            from kernels._triton_actor import sample_roots

            return sample_roots(packed, *prepared.draws, prepared.width)
        max_len = prepared.width
        uploaded = prepared.uploaded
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
        cdf = torch.cumsum(torch.exp(padded), dim=-1)
        uniforms = uploaded[prepared.uniforms] if uploaded else to_device(prepared.uniforms, device, dtype=torch.float32)
        u = uniforms[:, None]
        # Count entries before the first strict hit. Roundoff can leave no hit.
        indices = (cdf <= u).sum(dim=-1)
        indices = indices.clamp_max_(max_len - 1) if last_valid is None else torch.minimum(indices, last_valid)
        return indices, padded.gather(1, indices[:, None]).squeeze(1)

    def sample_prefixes(
        self, requests: Sequence[RecipePrefixRequest], *, prepared: PreparedPrefixes | None = None,
    ) -> tuple[tuple[RecipeChoiceToken, torch.Tensor], ...]:
        device = self.device
        batch_items: list[tuple[_ChoiceContext, tuple[int, ...], tuple[RecipeChoiceToken, ...]]] = []
        meta: list[tuple[tuple[RecipeChoiceToken, ...], int]] = []
        forced: dict[int, RecipeChoiceToken] = {}
        for i, (state, ordinal, picks, legal, key) in enumerate(requests):
            if len(legal) == 1:
                forced[i] = legal[0]
                continue
            parent = None if prepared is None else prepared.parents[len(batch_items)]
            batch_items.append((self._choice_context(state, ordinal, parent), picks, legal))
            meta.append((legal, key))
        sampled_list: list[tuple[RecipeChoiceToken, torch.Tensor]] = []
        if batch_items:
            packed_lp, starts = self._prefix_log_probs_batch(batch_items, prepared)
            probs_cpu = torch.exp(packed_lp).cpu().tolist()
            for idx, (legal, key) in enumerate(meta):
                s = starts[idx]
                u = uniform_from_key(key)
                acc = 0.0
                chosen = len(legal) - 1
                for local_i in range(len(legal)):
                    acc += float(probs_cpu[s + local_i])
                    if acc > u:
                        chosen = local_i
                        break
                sampled_list.append((legal[chosen], packed_lp[s + chosen]))
        sampled = iter(sampled_list)
        zero = torch.zeros((), dtype=torch.float32, device=device)
        return tuple((forced[i], zero) if i in forced else next(sampled) for i in range(len(requests)))

    def sample_prefixes_host(
        self, requests: Sequence[RecipePrefixRequest], *, prepared: PreparedPrefixes | None = None,
    ) -> list[tuple[RecipeChoiceToken, float]]:
        """Sample prefixes with a single host readback of log-probs (no second CUDA sync)."""
        from math import exp

        batch_items: list[tuple[_ChoiceContext, tuple[int, ...], tuple[RecipeChoiceToken, ...]]] = []
        meta: list[tuple[tuple[RecipeChoiceToken, ...], int]] = []
        forced: dict[int, RecipeChoiceToken] = {}
        for i, (state, ordinal, picks, legal, key) in enumerate(requests):
            if len(legal) == 1:
                forced[i] = legal[0]
                continue
            parent = None if prepared is None else prepared.parents[len(batch_items)]
            batch_items.append((self._choice_context(state, ordinal, parent), picks, legal))
            meta.append((legal, key))
        sampled_list: list[tuple[RecipeChoiceToken, float]] = []
        if batch_items:
            packed_lp, starts = self._prefix_log_probs_batch(batch_items, prepared)
            lp_cpu = packed_lp.cpu().tolist()
            for idx, (legal, key) in enumerate(meta):
                s = starts[idx]
                u = uniform_from_key(key)
                acc = 0.0
                chosen = len(legal) - 1
                for local_i in range(len(legal)):
                    acc += exp(float(lp_cpu[s + local_i]))
                    if acc > u:
                        chosen = local_i
                        break
                sampled_list.append((legal[chosen], float(lp_cpu[s + chosen])))
        sampled = iter(sampled_list)
        return [(forced[i], 0.0) if i in forced else next(sampled) for i in range(len(requests))]

    def _actor_history(
        self, prepared: PackedSettledBatch, history: PreparedHistory, encoded: torch.Tensor,
    ) -> torch.Tensor:
        from kernels._triton_history import settled_records

        plan = history.records
        assert plan is not None
        columns = history.uploaded
        packed = columns[plan.indices] if columns else to_device(plan.indices, encoded.device, dtype=torch.long)
        source, target, actions, operands, changes = packed.split(plan.sizes)
        before = self.history_before(encoded.index_select(0, source)) if len(source) else encoded[:0]
        after = self.history_after(encoded.index_select(0, target)) if len(target) else encoded[:0]
        removed = self.history_after(self.removed) if prepared.sizes.removed_slots else self.removed
        values = encoded[:0]
        if prepared.position_values is not None:
            values = (columns[prepared.position_values] if columns else
                      to_device(prepared.position_values, encoded.device, dtype=torch.float32))
        records = settled_records(
            encoded, self._operation_table(), self.role_embeddings.weight, self.category_embeddings.weight,
            self.controls.weight, self.scalar_weight, self.position_weight, actions, operands, changes,
            before, after, removed, values, ADD_TARGET_CONTROL,
        )
        return self.history.pool_records(records, len(prepared.boundaries) - 1, history)

    def _encode_settled_vectors(
        self, prepared: PackedSettledBatch, history: PreparedHistory | None = None,
    ) -> torch.Tensor:
        device = self.device
        encoded = self.entities.encode_prepared(prepared.batch, None if history is None else history.uploaded).float()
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

        if prepared.sizes.picked_rows:
            assert prepared.pick_counts is not None
            picked = select_rows(encoded, columns.picked_rows) + self.controls.weight[ADD_TARGET_CONTROL]
            if prepared.longest_ordered:
                identity = torch.ones_like(picked[:1])
                weights = torch.cat((identity, _pick_positions(prepared.longest_ordered, picked)), dim=0)
                picked = picked * weights[columns.ordered_positions]
            selected = torch.zeros_like(contexts)
            selected.index_add_(0, columns.pick_owners, picked)
            if history.pick_counts is None:
                history.pick_counts = (uploaded[prepared.pick_counts].view(-1, 1) if uploaded else
                                       to_device(prepared.pick_counts, device, dtype=torch.float32))
            pick_counts = history.pick_counts
            contexts = contexts + selected / torch.clamp(pick_counts, min=1.0) + pick_counts * self.scalar_weight
        if prepared.sizes.choice_owners:
            contexts = contexts.index_add(
                0, columns.choice_owners, _embedding_rows(self.controls, columns.controls),
            )

        changes = torch.zeros((prepared.boundaries[-1], self.entities.width), dtype=torch.float32, device=device)
        change_slots: list[torch.Tensor] = []
        change_vecs: list[torch.Tensor] = []
        if prepared.sizes.source_rows:
            change_slots.append(columns.source_slots)
            change_vecs.append(self.history_before(select_rows(encoded, columns.source_rows)))
        if prepared.sizes.after_rows:
            change_slots.append(columns.after_slots)
            change_vecs.append(self.history_after(select_rows(encoded, columns.after_rows)))
        if prepared.sizes.removed_slots:
            rem_slots = columns.removed_slots
            change_slots.append(rem_slots)
            change_vecs.append(self.history_after(self.removed).unsqueeze(0).expand(len(rem_slots), -1))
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
                changes.index_add_(0, all_slots, all_vecs)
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
            (plan.pick_counts, plan.position_values), rows=groups, compact=list(map(attrgetter("history_csr"), steps)),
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
            self.operation_embeddings, self.role_embeddings, self.category_embeddings, self.controls,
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
            scene = self.scene_encoder.prepare([layout for _, _, layout in real])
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
            if i in real_info:
                e_start, layout = real_info[i]
                base = 1 + e_start
                if native:
                    assert layout.output_rows is not None
                    gather_parts.append(np.asarray(layout.output_rows[:native], dtype=np.int32) + base)
                if removed:
                    gather_parts.append(np.zeros(removed, dtype=np.int32))
            elif removed:
                gather_parts.append(np.zeros(removed, dtype=np.int32))
            bounds.append(bounds[-1] + native + removed)
        gather = np.concatenate(gather_parts) if gather_parts else None
        return _PreparedTeacherTargets(scene, batch, transfer, gather, tuple(bounds))

    @contextmanager
    def detached_successor_targets(
        self, requests: Sequence[TrainingLossRequest[RecipeStep]], *, prepared: PreparedTrainingBatch | None = None,
    ) -> Generator[None]:
        """Compute detached unit-RMS EMA successor targets once outside the autodiff trace."""
        if prepared is not None:
            targets = self._successor_targets_from_prepared(prepared.teacher_targets) if prepared.teacher_targets is not None else None
        else:
            steps = [
                steps[pos]
                for steps, positions, _, difference in requests if difference
                for pos in positions if steps[pos].has_visible_targets
            ]
            targets = self._successor_targets_packed(steps) if steps else None
        previous = self._precomputed_targets
        self._precomputed_targets = targets
        try:
            yield
        finally:
            self._precomputed_targets = previous

    @torch.no_grad()
    def _successor_targets_from_prepared(self, prepared: _PreparedTeacherTargets) -> tuple[torch.Tensor, tuple[int, ...]]:
        device = self.device
        teacher = self._scene_teacher or self._live_teacher()
        teacher.to(device)
        width = self.entities.width
        if prepared.gather is None:
            return torch.zeros((0, width), dtype=torch.float32, device=device), prepared.bounds
        source_parts: list[torch.Tensor] = [self.removed.detach().float()[None]]
        if prepared.scene is not None and prepared.batch is not None:
            uploaded = None if prepared.transfer is None else prepared.transfer.bind(device)
            embeddings = teacher.entities.encode_prepared(prepared.batch, uploaded)
            entities, _ = teacher.scene_encoder.encode_prepared(prepared.scene, embeddings, uploaded)
            source_parts.append(entities.float())
        gather_idx = to_device(prepared.gather, device, dtype=torch.long)
        gathered = torch.cat(source_parts, dim=0)[gather_idx]
        return _unit_rms_norm(gathered).detach(), prepared.bounds

    @torch.no_grad()
    def _successor_targets_packed(self, steps: Sequence[RecipeStep]) -> tuple[torch.Tensor, tuple[int, ...]]:
        return self._successor_targets_from_prepared(self._prepare_teacher_targets(steps))

    @torch.no_grad()
    def _prepare_critic_inputs(
        self, steps: Sequence[RecipeStep], critic_inputs: Sequence[CriticInputs], packed_readouts: torch.Tensor,
        *, visible_round: VisibleRound | None = None, compare_visible: bool = False,
    ) -> PreparedCriticInputs:
        """Gather stop-gradient H in training order. Offline and debug runs recompute it."""
        device = self.device
        stitched_visible: torch.Tensor | None = None
        packed_output: torch.Tensor | None = None
        use_visible = visible_round is not None and not compare_visible
        hits = [visible_round.has_step(step) for step in steps] if use_visible and visible_round is not None else []
        all_hit = bool(use_visible and all(hits))
        any_hit = bool(use_visible and any(hits))
        if not any_hit:
            prepared = [
                step.prepared or self.prepare_decision(
                    step.decision, layout=step.scene, encoding=step.encoding, character=step.character,
                )
                for step in steps
            ]
            pack, _, _ = self._scene_pack_encoded(prepared, None, packed_readouts.detach())
            packed_output = self._scene_forward_packed(pack, count=len(prepared), online=False, frozen_critic=True)
            anchors = plan_critic_anchors(steps, critic_inputs, pack.output_spans, entity_offset=self._entity_offset)
        elif all_hit:
            assert visible_round is not None
            # The Actor already omitted the history slots and normalized each row.
            anchors = plan_critic_anchors(steps, critic_inputs, visible_round.spans(steps), entity_offset=1)
        else:
            assert visible_round is not None
            hit_indices = [i for i, hit in enumerate(hits) if hit]
            miss_indices = [i for i, hit in enumerate(hits) if not hit]
            hit_steps = [steps[i] for i in hit_indices]
            hit_spans = visible_round.spans(hit_steps)
            hit_starts: list[int] = []
            hit_cursor = 0
            for start, stop in hit_spans:
                hit_starts.append(hit_cursor)
                hit_cursor += stop - start
            hit_gather = np.concatenate([np.arange(start, stop, dtype=np.int64) for start, stop in hit_spans])
            hit_visible = visible_round.gather(hit_steps, hit_starts, to_device(hit_gather, device, dtype=torch.long))
            visible_round.reused_rows += len(hit_visible)

            miss_steps = [steps[i] for i in miss_indices]
            miss_prepared = [
                step.prepared or self.prepare_decision(
                    step.decision, layout=step.scene, encoding=step.encoding, character=step.character,
                )
                for step in miss_steps
            ]
            miss_readouts = (
                packed_readouts.detach()
                .view(len(steps), self.history.slots, -1)[miss_indices]
                .reshape(-1, packed_readouts.shape[-1])
            )
            miss_pack, _, _ = self._scene_pack_encoded(miss_prepared, None, miss_readouts)
            miss_output = self._scene_forward_packed(
                miss_pack, count=len(miss_prepared), online=False, frozen_critic=True,
            )
            miss_rows = np.concatenate([
                np.concatenate((
                    np.array([start], dtype=np.int64),
                    np.arange(start + self._entity_offset, stop, dtype=np.int64),
                ))
                for start, stop in miss_pack.output_spans
            ])
            miss_visible = policy_norm(
                self.scene.final_norm, miss_output.index_select(0, to_device(miss_rows, device, dtype=torch.long)),
            )

            step_spans: list[tuple[int, int]] = []
            hit_dst: list[NDArray[np.int64]] = []
            miss_dst: list[NDArray[np.int64]] = []
            cursor = 0
            for i, step in enumerate(steps):
                count = 1 + step.scene.token_count
                step_spans.append((cursor, cursor + count))
                (hit_dst if hits[i] else miss_dst).append(np.arange(cursor, cursor + count, dtype=np.int64))
                cursor += count
            stitched_visible = hit_visible.new_empty((cursor, hit_visible.shape[1]))
            stitched_visible.index_copy_(0, to_device(np.concatenate(hit_dst), device, dtype=torch.long), hit_visible)
            stitched_visible.index_copy_(
                0, to_device(np.concatenate(miss_dst), device, dtype=torch.long), miss_visible.to(stitched_visible.dtype),
            )
            anchors = plan_critic_anchors(steps, critic_inputs, step_spans, entity_offset=1)
        columns = (anchors.visible_gather, anchors.enemy_indices, anchors.room_visible_src, anchors.room_order)
        hidden_batch = anchors.room_hidden_batch
        slab = native_slab.pack(
            device, columns if hidden_batch is None else (*columns, hidden_batch.indices, hidden_batch.offsets),
            () if hidden_batch is None else (hidden_batch.coefficients,),
        )
        uploaded = None if slab is None else slab.transfer.bind(device)
        if uploaded is not None:
            visible, enemies, rooms, order = (uploaded[col] for col in columns)
        else:
            visible, enemies, rooms, order = pack_indices_to_device(columns, device)
        if packed_output is not None:
            packed_visible = policy_norm(self.scene.final_norm, packed_output.index_select(0, visible))
            if visible_round is not None and all(visible_round.has_step(step) for step in steps):
                check = plan_critic_anchors(steps, critic_inputs, visible_round.spans(steps), entity_offset=1)
                indices, = pack_indices_to_device((check.visible_gather,), device)
                visible_round.compare(visible_round.gather(steps, check.visible_starts, indices), packed_visible)
        elif stitched_visible is not None:
            packed_visible = stitched_visible.index_select(0, visible)
        else:
            assert visible_round is not None
            packed_visible = visible_round.gather(steps, anchors.visible_starts, visible)
            visible_round.reused_rows += len(packed_visible)
        packed_enemy_anchors = packed_visible.index_select(0, enemies) if len(enemies) else None
        packed_room_anchors = packed_visible.index_select(0, rooms) if len(rooms) else None
        if hidden_batch is not None:
            hidden = self.entities.encode_prepared(hidden_batch, uploaded).float()
            if packed_room_anchors is None:
                packed_room_anchors = hidden
            else:
                packed_room_anchors = torch.cat((packed_room_anchors, hidden)).index_select(0, order)

        return PreparedCriticInputs(
            packed_visible=packed_visible,
            batch=self.critic.prepare_batch(anchors.visible_starts, self.history.slots, critic_inputs),
            packed_enemy_anchors=packed_enemy_anchors,
            packed_room_anchors=packed_room_anchors,
        )

    def _critic_from_prepared(
        self, prepared: PreparedCriticInputs, packed_readouts: torch.Tensor,
    ) -> torch.Tensor:
        assert prepared.batch is not None
        return self.critic.forward_prepared(
            prepared.batch, prepared.packed_visible, prepared.packed_enemy_anchors, prepared.packed_room_anchors,
            packed_readouts, self.entities.embedding,
        )

    def _critic_forward(
        self, steps: Sequence[RecipeStep], critic_inputs: Sequence[CriticInputs], packed_readouts: torch.Tensor,
        *, visible_round: VisibleRound | None = None,
    ) -> torch.Tensor:
        """Feed Critic Actor trunk normalized output H (h_summary + visible entities, detached) + privileged anchors."""
        if not steps:
            return torch.zeros((0, self.critic.bins), dtype=torch.float32, device=self.device)
        prepared = self._prepare_critic_inputs(steps, critic_inputs, packed_readouts, visible_round=visible_round)
        return self._critic_from_prepared(prepared, packed_readouts)

    def _prepare_training_prefixes(
        self,
        policy_items: Sequence[PreparedRecipeDecision],
        policy_key_spans: Sequence[tuple[int, int]],
        policy_output_spans: Sequence[tuple[int, int]],
        parent_specs: Sequence[tuple[int, int]],
        prefix_jobs: Sequence[tuple[int, int, tuple[int, ...], tuple[RecipeChoiceToken, ...], int]],
    ) -> _PreparedTrainingPrefixes:
        lo = min(policy_output_spans[policy_pos][0] for policy_pos, _ in parent_specs)
        hi = max(policy_output_spans[policy_pos][1] for policy_pos, _ in parent_specs)
        items = []
        key_spans = []
        output_spans = []
        choices = []
        for policy_pos, ordinal in parent_specs:
            prepared = policy_items[policy_pos]
            choice = prepared.choices[ordinal]
            assert choice is not None
            routes = prepared.decision.routes
            assert routes is not None
            action = routes.actions[ordinal] if ordinal < len(routes.actions) else None
            parent = build_action_routes(
                (action,), operation_ids=self._operation_ids, role_ids=self._role_ids, category_ids=self._category_ids,
                scene=prepared.scene, encoding=prepared.encoding, rank_travel=False,
            )
            items.append(replace(prepared, actions=parent))
            key_spans.append(policy_key_spans[policy_pos])
            out_start, out_stop = policy_output_spans[policy_pos]
            output_spans.append((out_start - lo, out_stop - lo))
            start = out_start - lo + self._entity_offset
            rows = np.fromiter(
                (start + prepared.scene.row_position(row) for row in choice.rows),
                dtype=np.int64, count=len(choice.rows),
            )
            choices.append((choice, rows))
        packed_choices = _PreparedChoices(
            lo, hi, pack_decision_actions(items, key_spans, output_spans, entity_offset=self._entity_offset), choices,
        )

        spans = []
        bounds = []
        base_indices = []
        pick_owners = []
        order = []
        counts = []
        for j, (_, parent_index, picks, legal, _) in enumerate(prefix_jobs):
            choice, raw_rows = choices[parent_index]
            spans.append((
                raw_rows, picks,
                tuple(token if isinstance(token, int) else -COMPLETION_CONTROLS[token] for token in legal),
            ))
            bounds.append((log1p(choice.minimum), log1p(choice.maximum), log1p(len(picks))))
            base_indices.append(parent_index)
            counts.append(max(len(picks), 1))
            pick_owners.extend([j] * len(picks))
            order.extend(range(1, len(picks) + 1) if choice.ordered else [0] * len(picks))
        buffer, starts, adds = prefix_indices(spans, ADD_TARGET_CONTROL)
        sizes = (
            starts[-1], starts[-1], len(pick_owners), sum(adds), sum(adds),
            len(prefix_jobs), len(pick_owners), len(order), len(counts),
        )
        indices = np.concatenate((buffer, np.asarray(base_indices + pick_owners + order + counts, dtype=np.int64)))
        bounds_arr = np.asarray(bounds, dtype=np.float32)
        prefixes = PreparedPrefixes(
            [None] * len(prefix_jobs), [0], [0], indices, sizes, starts, max(order, default=0), bounds_arr,
        )
        prefix_slab = native_slab.pack(self.device, (indices,), (bounds_arr,))
        owners = np.asarray([job[0] for job in prefix_jobs], dtype=np.int64)
        chosen = np.asarray([starts[j] + job[-1] for j, job in enumerate(prefix_jobs)], dtype=np.int64)
        token_owners = np.repeat(owners, np.diff(starts))
        return _PreparedTrainingPrefixes(
            tuple(parent_specs),
            packed_choices,
            prefixes,
            None if prefix_slab is None else prefix_slab.transfer,
            chosen,
            owners,
            token_owners,
            len(prefix_jobs),
            tuple((parent_index, picks, legal) for _, parent_index, picks, legal, _ in prefix_jobs),
        )

    def prepare_training_batch(
        self, requests: Sequence[TrainingLossRequest[RecipeStep]], *, pcgrad_stops: tuple[int, ...] = (),
    ) -> PreparedTrainingBatch:
        """Pure-CPU microbatch packing for training_batch_losses (safe to run on a background thread)."""
        del pcgrad_stops
        device = self.device
        metadata = tuple(self._training_plan(requests))
        slot_count = self.history.slots
        actor = tuple(i for i, (_, policy, difference) in enumerate(metadata) if policy or difference)
        if not actor:
            return PreparedTrainingBatch(
                metadata, (), (), None, None, None, None, None, (), (), (), None, None, (), None, None, None, None,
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
        scene = self.scene_encoder.prepare(layouts)
        characters = [self.resolve_character(item.character) for item in actor_items] if self.has_character_experts else None
        plan = plan_scene_gather(layouts, scene.starts, slot_count, characters=characters)
        attention = PackedSceneAttention.for_layout(
            plan.starts, head_width=self._head_width, dtype=self.entities.compute_dtype, device=device,
        ).prepare()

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
            scene.indices, plan.gather, plan.offsets,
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
        teacher_targets: _PreparedTeacherTargets | None = None
        if successor:
            supervised_rows_list = []
            for i in successor:
                step = metadata[i][0]
                scene_obj = prepared_decisions[i].scene
                native = tuple(
                    scene_obj.row_position(row) for row in (*step.visible_before_rows, *step.visible_removed_rows)
                )
                assert all(row >= 0 for row in native)
                supervised_rows_list.append(native)
            supervised_rows = tuple(supervised_rows_list)
            succ_plan = plan_successor_pack(
                plan.starts[-1], plan.output_spans, actor, successor, prepared_decisions,
                [row[0] for row in metadata],
                entity_offset=self._entity_offset, operation_ids=self._operation_ids,
                role_ids=self._role_ids, category_ids=self._category_ids,
            )
            succ_arrays = tuple(
                np.asarray(arr, dtype=np.int64) for arr in (
                    succ_plan.op_ids, succ_plan.row_roles, succ_plan.row_base_indices,
                    succ_plan.scalar_roles, succ_plan.scalar_values, succ_plan.cat_roles,
                    succ_plan.cat_ids, succ_plan.ctrl_ids, succ_plan.pick_base_indices,
                    [p + 1 for p in succ_plan.pick_ordered_positions] if succ_plan.max_ordered else (),
                    succ_plan.gather, succ_plan.offsets,
                )
            )
            succ_slab = native_slab.pack(device, tuple(arr if len(arr) else None for arr in succ_arrays))
            succ_attention = PackedSceneAttention.for_layout(
                succ_plan.starts, head_width=self._head_width, dtype=self.entities.compute_dtype, device=device,
            ).prepare()
            row_starts = tuple(accumulate((len(r) for r in supervised_rows), initial=0))
            counts_np = np.diff(np.asarray(row_starts, dtype=np.int32))
            owners_np = np.repeat(np.arange(len(successor), dtype=np.int64), counts_np)
            successor_batch = _PreparedSuccessorBatch(
                succ_plan, supervised_rows, succ_attention, row_starts, owners_np, counts_np, succ_arrays,
                None if succ_slab is None else succ_slab.transfer,
            )
            teacher_targets = self._prepare_teacher_targets([metadata[i][0] for i in successor])

        root_indices_arr: NDArray[np.int64] | None = None
        prefixes: _PreparedTrainingPrefixes | None = None
        if policy_items:
            assert actions is not None
            root_starts = actions.root_starts
            root_indices_list: list[int] = []
            parent_specs: list[tuple[int, int]] = []
            prefix_jobs: list[tuple[int, int, tuple[int, ...], tuple[RecipeChoiceToken, ...], int]] = []
            policy_steps = (step for step, policy, _ in metadata if policy)
            for i, (step, item) in enumerate(zip(policy_steps, policy_items, strict=True)):
                ordinal = step.command_ordinal
                if ordinal < 0 or ordinal >= len(item.choices):
                    raise RecipeError("Recipe command is outside the decision routes")
                root_indices_list.append(int(root_starts[i]) + ordinal)
                if item.choices[ordinal] is None:
                    if step.selection is not None or step.choice_prefixes:
                        raise RecipeError("Finite recipe route does not accept a selection")
                    continue
                selected = () if step.selection is None else step.selection
                choice_actions: tuple[RecipeChoiceToken, ...] = ("cancel",) if step.selection is None else (*selected, "submit")
                if len(step.choice_prefixes) != len(choice_actions):
                    raise RecipeError("Recipe selection requires a complete published choice trace")
                parent_index = None
                for step_idx, (picks, legal, token) in enumerate(step.choice_prefixes):
                    if token != choice_actions[step_idx] or picks != selected[:step_idx] or token not in legal:
                        raise RecipeError("Recipe selection disagrees with its published choice trace")
                    if len(legal) > 1:
                        if parent_index is None:
                            parent_index = len(parent_specs)
                            parent_specs.append((i, ordinal))
                        prefix_jobs.append((i, parent_index, picks, legal, legal.index(token)))
            root_indices_arr = np.asarray(root_indices_list, dtype=np.int64)
            if prefix_jobs:
                prefixes = self._prepare_training_prefixes(
                    policy_items, policy_key_spans, policy_output_spans, parent_specs, prefix_jobs,
                )

        return PreparedTrainingBatch(
            metadata, actor, actor_items, actor_readout_indices, scene, plan, entities_batch, attention,
            policy_items, policy_key_spans, policy_output_spans, actions, transfer,
            successor, successor_batch, teacher_targets, root_indices_arr, prefixes,
        )

    def training_batch_losses(
        self, requests: Sequence[TrainingLossRequest[RecipeStep]], *, readout_rows: Sequence[torch.Tensor] | None = None,
        pcgrad_cap: float | None = None, pcgrad_stats_sink: list[torch.Tensor] | None = None,
        pcgrad_stops: tuple[int, ...] = (), prepared: PreparedTrainingBatch | None = None,
        compute_entropy: bool = True,
    ) -> TrainingBatchLosses[torch.Tensor]:
        device = self.device
        batch = self.prepare_training_batch(requests, pcgrad_stops=pcgrad_stops) if prepared is None else prepared
        metadata = batch.metadata
        packed_readouts = self._packed_training_readouts(requests, readout_rows)
        actor = batch.actor
        successor = batch.successor
        policy_states: tuple[RecipePolicyDecision, ...] = ()
        succ_projected: torch.Tensor | None = None
        succ_row_starts: tuple[int, ...] = (0,)

        if actor:
            assert batch.scene is not None and batch.plan is not None and batch.entities is not None
            if batch.actor_readout_indices is None:
                actor_readouts = packed_readouts
            else:
                actor_readouts = select_rows(packed_readouts, to_device(batch.actor_readout_indices, device, dtype=torch.long))
            uploaded = None if batch.transfer is None else batch.transfer.bind(device)
            entities = self.entities.encode_prepared(batch.entities, uploaded)
            encoded_entities, _ = self.scene_encoder.encode_prepared(batch.scene, entities, uploaded)
            if uploaded is not None:
                gather_idx, offsets_idx = uploaded[batch.plan.gather], uploaded[batch.plan.offsets]
            else:
                gather_idx, offsets_idx = pack_indices_to_device(
                    (batch.plan.gather, batch.plan.offsets), device, dtype=torch.int32,
                )
            pool = torch.cat((self.scene_summary.float(), actor_readouts.float(), encoded_entities.float()), dim=0)
            packed = select_rows(pool, gather_idx)
            pack = _ScenePack(
                pad_tokens(packed, batch.plan.capacity),
                batch.plan.starts,
                offsets_idx,
                batch.plan.output_spans,
                batch.plan.character_slices,
                batch.attention,
            )
            packed_output = self._scene_forward_packed(pack, count=len(actor), online=False)

            if successor and pcgrad_cap is not None and pcgrad_stats_sink is not None:
                # Physical batches concatenate whole character runs. The gather
                # must leave their decision order intact for PCGrad boundaries.
                if pcgrad_stops and len(pack.character_slices) > 1:
                    assert all(span[0] == pack.starts[i] for i, span in enumerate(pack.output_spans))
                policy_packed_output, successor_packed_output = _split_pcgrad(
                    packed_output, pcgrad_cap, pcgrad_stats_sink, pcgrad_stops, actor, successor, pack.starts,
                )
            else:
                policy_packed_output = successor_packed_output = packed_output

            policy_states = self._score_decisions(
                batch.policy_items, packed_keys=encoded_entities, key_spans=batch.policy_key_spans,
                packed_output=policy_packed_output, output_spans=batch.policy_output_spans,
                compute_entropy=compute_entropy, packed_actions=batch.actions, uploaded=uploaded,
            )

            if successor:
                assert batch.successor_batch is not None
                succ_pack = self._successor_pack_packed(
                    successor_packed_output, pack.output_spans, actor, successor, {}, metadata,
                    prepared_successor=batch.successor_batch,
                )
                succ_projected, succ_row_starts = self._successor_readout_packed(
                    succ_pack, batch.successor_batch.supervised_rows,
                )

        empty = torch.empty(0, dtype=torch.float32, device=device)
        difference_values = empty
        if successor:
            assert succ_projected is not None and batch.successor_batch is not None
            if self._precomputed_targets is not None:
                packed_targets, target_starts = self._precomputed_targets
            elif batch.teacher_targets is not None:
                packed_targets, target_starts = self._successor_targets_from_prepared(batch.teacher_targets)
            else:
                packed_targets, target_starts = self._successor_targets_packed([metadata[i][0] for i in successor])
            assert target_starts == succ_row_starts
            diff = succ_projected - packed_targets
            row_mse = torch.mean(diff * diff, dim=-1)
            summed = torch.zeros((len(successor),), dtype=torch.float32, device=device)
            owner_idx, counts = native_slab.upload_indices((batch.successor_batch.owners, batch.successor_batch.counts), device)
            summed.index_add_(0, owner_idx, row_mse)
            difference_values = summed / counts

        selected_lp = entropy = empty
        if policy_states:
            assert batch.root_indices is not None
            roots = policy_states[0]
            selected_lp = roots._packed_log_probs.index_select(0, to_device(batch.root_indices, device, dtype=torch.long))
            if compute_entropy:
                assert roots._packed_root_entropies is not None
                entropy = roots._packed_root_entropies
            if batch.prefixes is not None:
                pref = batch.prefixes
                parents = [(policy_states[policy_pos], ordinal) for policy_pos, ordinal in pref.parent_specs]
                contexts = self._choice_contexts(parents, prepared=pref.choices)
                packed_lp, _ = self._prefix_log_probs_batch(
                    [(contexts[index], picks, legal) for index, picks, legal in pref.prefix_parent_indices],
                    prepared=pref.prefixes,
                    transfer=pref.prefix_transfer,
                )
                if compute_entropy:
                    chosen, job_owners, token_owners = pack_indices_to_device(
                        (pref.chosen, pref.job_owners, pref.token_owners), device,
                    )
                    selected_lp = selected_lp.index_add(0, job_owners, packed_lp.index_select(0, chosen))
                    probs = packed_lp.exp()
                    contributions = -torch.where(probs > 0, probs * packed_lp, 0.0)
                    entropy = entropy.index_add(0, token_owners, contributions)
                else:
                    chosen, job_owners = pack_indices_to_device((pref.chosen, pref.job_owners), device)
                    selected_lp = selected_lp.index_add(0, job_owners, packed_lp.index_select(0, chosen))
        return TrainingBatchLosses(selected_lp, difference_values, entropy)

    def training_policy_log_probs(
        self, requests: Sequence[TrainingLossRequest[RecipeStep]], *, readout_rows: Sequence[torch.Tensor],
        prepared: object | None = None,
    ) -> torch.Tensor:
        """Compute only selected-action log probabilities (used by no-grad V-trace)."""
        assert prepared is None or isinstance(prepared, PreparedTrainingBatch)
        return self.training_batch_losses(
            requests, readout_rows=readout_rows, prepared=prepared, compute_entropy=False,
        ).log_probs

    def training_critic_values(
        self, requests: Sequence[TrainingLossRequest[RecipeStep]], *, readout_rows: Sequence[torch.Tensor],
        critic_inputs: Sequence[CriticInputs], visible_round: VisibleRound | None = None,
    ) -> torch.Tensor:
        """Return an [N, bins] matrix of FP32 HL-Gauss remaining-progress logits."""
        steps = [steps[position] for steps, positions, _, _ in requests for position in positions]
        packed_histories = self._packed_training_readouts(requests, readout_rows)
        return self._critic_forward(steps, critic_inputs, packed_histories, visible_round=visible_round)

    def training_critic_values_and_cache(
        self, requests: Sequence[TrainingLossRequest[RecipeStep]], *, readout_rows: Sequence[torch.Tensor],
        critic_inputs: Sequence[CriticInputs], visible_round: VisibleRound | None = None, compare_visible: bool = False,
    ) -> tuple[torch.Tensor, PreparedCriticInputs]:
        """Return Critic logits in the caller's grad mode, with detached H/anchor inputs."""
        steps = [steps[position] for steps, positions, _, _ in requests for position in positions]
        packed_histories = self._packed_training_readouts(requests, readout_rows)
        if not steps:
            empty = PreparedCriticInputs(
                torch.zeros((0, self.entities.width), dtype=torch.float32, device=self.device), None, None, None,
            )
            return torch.zeros((0, self.critic.bins), dtype=torch.float32, device=self.device), empty
        prepared = self._prepare_critic_inputs(
            steps, critic_inputs, packed_histories, visible_round=visible_round, compare_visible=compare_visible,
        )
        return self._critic_from_prepared(prepared, packed_histories), prepared

    def training_critic_values_cached(
        self, cached: object, requests: Sequence[TrainingLossRequest[RecipeStep]], *,
        readout_rows: Sequence[torch.Tensor], critic_inputs: Sequence[CriticInputs],
    ) -> torch.Tensor:
        """Compute Critic logits reusing frozen Actor trunk output H and anchors from Pass 1."""
        assert isinstance(cached, PreparedCriticInputs)
        if not critic_inputs:
            return torch.zeros((0, self.critic.bins), dtype=torch.float32, device=self.device)
        packed_histories = self._packed_training_readouts(requests, readout_rows)
        return self._critic_from_prepared(cached, packed_histories)

    def training_memory(self, active_bytes: int, gradient_bytes: int) -> RecipeTrainingMemory:
        history = self.history
        layer = self.scene.blocks[0]
        assert isinstance(layer, TransformerLayer)
        heads = layer.self_attention.num_heads
        base_hidden = self._scene_feed_forward_width
        scene_hidden = max(
            base_hidden,
            *(block.active_feed_forward_width for block in self.scene.blocks if isinstance(block, TransformerLayer)),
        )
        critic = self._critic_configuration
        fusion = 1
        triton_attention = PackedSceneAttention.uses_triton(
            head_width=self._head_width, dtype=self.entities.compute_dtype, device=self.device,
        )
        if triton_attention:
            fusion = int(os.environ.get("AUTOSPIRE_CUDA_SCENE_FUSION", "32"))
            if fusion not in (1, 2, 4, 8, 16, 32):
                raise ValueError("AUTOSPIRE_CUDA_SCENE_FUSION must be 1, 2, 4, 8, 16 or 32")
        return RecipeTrainingMemory(
            scene_fusion=fusion, triton_attention=triton_attention,
            active_bytes=active_bytes, gradient_bytes=gradient_bytes, width=self.entities.width,
            heads=heads, scene_layers=len(self._actor_order),
            successor_layers=len(self._successor_order),
            scene_hidden=scene_hidden, scene_compute_bytes=self.entities.compute_dtype.itemsize,
            history_slots=history.slots, history_layers=len(history.mingru.layers),
            history_pool_pads_keys=packed_scene_readout_uses_padding(history.slots, device=self.device),
            critic_width=self.entities.width,
            critic_heads=heads,
            critic_layers=critic.layers,
            critic_feed_forward=base_hidden,
            critic_readout=(critic.readout_hidden_width or base_hidden) * critic.readout_layers,
            history_width=history.width, history_heads=history.pooling_attention.num_heads,
            embedding_width=self.entities.embedding_width,
            cuda=self.device.type == "cuda",
        )

    def training_memory_columns(
        self, records: bytes, policy: NDArray[np.bool_], difference: NDArray[np.bool_],
    ) -> NDArray[np.int64]:
        from autospire.representation.planning import decision_columns

        return decision_columns(records, policy, difference, slots=self.history.slots, width=self.entities.width)

    def training_memory_work(
        self, steps: Sequence[RecipeStep], *, include_policy: Sequence[bool], include_difference: Sequence[bool],
    ) -> tuple[RecipeDecisionWork, ...]:
        columns = self.training_memory_columns(
            b"".join(step.planning for step in steps), np.asarray(include_policy, dtype=np.bool_),
            np.asarray(include_difference, dtype=np.bool_),
        )
        return tuple(RecipeDecisionWork(*row) for row in columns.T.tolist())
