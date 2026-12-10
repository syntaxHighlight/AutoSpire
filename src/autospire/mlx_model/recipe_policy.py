"""Shared scene Transformer, contextual interactive action heads, thin successor head, and causal history."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import accumulate, pairwise
from math import log1p
from typing import cast

import mlx.core as mx
import numpy as np
from mlx import nn
from mlx.utils import tree_flatten
from numpy.typing import NDArray

from autospire.config import (
    DEFAULT_NONCOMBAT_MAP_DEPTH,
    CharacterExpertsConfig,
    CriticConfig,
    EmbeddingNormalization,
    Precision,
    normalize_character_name,
    parse_scene_schedule,
    scene_feed_forward_width,
)
from autospire.critic_inputs import CriticInputs
from autospire.json_types import JSONObject
from autospire.recipes import DecisionRecipes, RecipeChoice, RecipeError
from autospire.representation.packing import (
    PackedSettledBatch,
    build_action_routes,
    pack_decision_actions,
    pack_settled_steps,
    plan_critic_anchors,
    plan_scene_gather,
    plan_successor_pack,
    prepare_decision,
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
from autospire.training.rloo_math import TrainingLossRequest, TrainingParameterGroups
from kernels.mlx_device import cuda_active
from kernels.mlx_scene_attention import (
    PackedSceneAttention,
    packed_scene_readout_attention,
    packed_scene_readout_uses_padding,
)

from ._mlx_types import flatten_arrays
from .critic import CriticHead
from .history import CausalCache, HistoryEncoder, RecurrentPrefix
from .layers import (
    PackedReadout,
    PackedStackParameters,
    PackedStackStructure,
    RoutedFFNSlice,
    TransformerLayer,
    TransformerStack,
    compiled_activations,
    packed_readout_rows,
    packed_stack,
    pad_tokens,
    policy_linear,
    policy_norm,
    sinusoidal_positions,
)
from .recipe_embedding import EntityRecipeEncoder, split_packed_rows
from .scene_encoder import SceneEncoder

__all__ = [
    "PreparedCriticInputs", "PreparedRecipeDecision", "RecipePolicy", "RecipePolicyDecision",
    "RecipePrefixRequest", "RecipeSelection", "RecipeStep", "RecipeTargets", "forced_recipe_action",
]

_RMS_EPS = 1e-6

type _ParameterTree = dict[str, _ParameterNode]
type _ParameterNode = mx.array | _ParameterTree | list[_ParameterNode] | tuple[_ParameterNode, ...]
type _Losses = tuple[list[mx.array | None], list[mx.array | None], list[mx.array | None]]
type _SceneFunction = Callable[[mx.array, mx.array, PackedStackParameters], mx.array]
type _StepMetadata = tuple[RecipeStep, bool, bool]
type _ChoiceContext = tuple[RecipeChoice, SceneLayout, mx.array, mx.array, mx.array]
type RecipePrefixRequest = tuple[RecipePolicyDecision, int, tuple[int, ...], tuple[RecipeChoiceToken, ...], mx.array]

_vmap_uniform = mx.vmap(lambda key: mx.random.uniform(key=key))


def _unit_rms_norm(rows: mx.array) -> mx.array:
    """Parameter-free per-row RMS normalization for scale-invariant successor targets."""
    values = rows.astype(mx.float32)
    return values * mx.rsqrt(mx.mean(mx.square(values), axis=-1, keepdims=True) + _RMS_EPS)


@mx.custom_function
def _pcgrad_split(base: mx.array, cap: mx.array, stats: mx.array) -> mx.array:
    """Duplicate trunk output `base` for policy and successor heads, applying Asymmetric PCGrad + norm cap in VJP."""
    return mx.stack([base, base], axis=0)


@_pcgrad_split.vjp
def _pcgrad_split_vjp(
    primals: tuple[mx.array, mx.array, mx.array],
    cotangent: mx.array,
    _output: mx.array,
) -> tuple[mx.array, mx.array, mx.array]:
    base, cap, _ = primals
    g_pol = cotangent[0].astype(mx.float32)
    g_diff = cotangent[1].astype(mx.float32)
    pol_norm_sq = mx.sum(mx.square(g_pol))
    pol_norm = mx.sqrt(pol_norm_sq)
    diff_norm = mx.sqrt(mx.sum(mx.square(g_diff)))
    dot = mx.sum(g_diff * g_pol)
    has_pol = pol_norm > 1e-8
    has_both = has_pol & (diff_norm > 1e-8)
    conflict = has_both & (dot < 0.0)
    # Asymmetric PCGrad: remove only the conflicting (negative) projection of g_diff onto g_pol.
    g_proj = mx.where(conflict, g_diff - (dot / (pol_norm_sq + 1e-12)) * g_pol, g_diff)
    proj_norm = mx.sqrt(mx.sum(mx.square(g_proj)))
    # Relative gradient norm cap: ||g_eff|| <= cap * ||g_pol||, and 0 when batch has no policy signal.
    scale = mx.where(
        has_pol,
        mx.minimum(mx.array(1.0, dtype=mx.float32), (cap * pol_norm) / (proj_norm + 1e-12)),
        mx.array(0.0, dtype=mx.float32),
    )
    g_eff = g_proj * scale
    eff_norm = mx.sqrt(mx.sum(mx.square(g_eff)))
    zero = mx.array(0.0, dtype=mx.float32)
    one = mx.array(1.0, dtype=mx.float32)
    cos = mx.where(has_both, dot / (pol_norm * diff_norm + 1e-12), zero)
    conflict_f = mx.where(conflict, one, zero)
    raw_ratio = mx.where(has_both, diff_norm / (pol_norm + 1e-12), zero)
    eff_ratio = mx.where(has_both, eff_norm / (pol_norm + 1e-12), zero)
    has_both_f = mx.where(has_both, one, zero)
    stats_grad = mx.stack([cos, conflict_f, raw_ratio, eff_ratio, has_both_f])
    return (g_pol + g_eff).astype(base.dtype), mx.zeros_like(cap), stats_grad


@dataclass(frozen=True, slots=True)
class _SceneTeacher:
    entities: EntityRecipeEncoder
    scene_encoder: SceneEncoder

    def weights(self) -> dict[str, mx.array]:
        return dict(tree_flatten({"entities": self.entities.parameters(), "scene_encoder": self.scene_encoder.parameters()}))

    def load(self, weights: dict[str, mx.array]) -> None:
        entities, scene = [], []
        for key, value in weights.items():
            module, name = key.split(".", 1)
            {"entities": entities, "scene_encoder": scene}[module].append((name, value))
        self.entities.load_weights(entities)
        self.scene_encoder.load_weights(scene)


@dataclass(frozen=True, slots=True)
class _ScenePack:
    tokens: mx.array
    starts: tuple[int, ...]
    offsets: mx.array
    output_spans: tuple[tuple[int, int], ...] = ()
    character_slices: tuple[tuple[str, int, int], ...] = ()


class _ScenePrograms:
    def __init__(
        self, structure: PackedStackStructure, head_width: int, order: tuple[int, ...], compute_dtype: mx.Dtype,
    ) -> None:
        self.structure = structure
        self.order = order
        self.compute_dtype = compute_dtype
        self.head_width = head_width
        self.traces: Counter[str] = Counter()
        self.online_buckets: Counter[str] = Counter()
        self.lookup = lru_cache(maxsize=64)(self._make)

    def attention_for(self, starts: tuple[int, ...]) -> PackedSceneAttention:
        return PackedSceneAttention.for_layout(starts, head_width=self.head_width, dtype=self.compute_dtype)

    def run(
        self, tokens: mx.array, offsets: mx.array, weights: PackedStackParameters, attention: PackedSceneAttention,
        *, readout: PackedReadout | None = None,
        routed_ffns: Sequence[tuple[RoutedFFNSlice, ...] | None] | None = None,
    ) -> mx.array:
        if not len(tokens):
            return tokens.astype(mx.float32)
        return packed_stack(
            tokens, attention.bind(offsets), weights, self.structure, normalize=False,
            layer_order=self.order, compute_dtype=self.compute_dtype, readout=readout,
            routed_ffns=routed_ffns,
        )

    def _make(self, capacity: int, segments: int) -> _SceneFunction:
        attention = PackedSceneAttention(None)

        def forward(tokens: mx.array, offsets: mx.array, weights: PackedStackParameters) -> mx.array:
            self.traces[f"rows={capacity},segments={segments},dtype={tokens.dtype}"] += 1
            return self.run(tokens, offsets, weights, attention)
        return mx.compile(forward)

    def metrics(self) -> JSONObject:
        return {"traces": self.traces.total(), "traces_by_shape": dict(self.traces),
                "cache_entries": self.lookup.cache_info().currsize, "online_input_buckets": dict(self.online_buckets)}


@dataclass(frozen=True, slots=True, eq=False)
class PreparedCriticInputs:
    packed_visible: mx.array
    visible_starts: tuple[int, ...]
    packed_enemy_anchors: mx.array | None
    packed_room_anchors: mx.array | None


@dataclass(frozen=True, slots=True, eq=False)
class _PreparedHistoryBatch:
    lengths: tuple[int, ...]
    settled: PackedSettledBatch | None


@dataclass(frozen=True, slots=True, eq=False)
class RecipePolicyDecision:
    _packed_log_probs: mx.array
    _root_start: int
    _root_stop: int
    choices: tuple[RecipeChoice | None, ...]
    prepared: PreparedRecipeDecision
    history: CausalCache | None
    _packed_context: mx.array
    _out_start: int
    _out_stop: int
    _packed_keys: mx.array
    _key_start: int
    _key_stop: int
    _packed_root_entropies: mx.array | None = None
    _decision_index: int = 0
    choice_contexts: dict[int, _ChoiceContext] = field(default_factory=dict, repr=False)

    @property
    def root_log_probs(self) -> mx.array:
        return self._packed_log_probs[self._root_start:self._root_stop]

    @property
    def context_tokens(self) -> mx.array:
        return self._packed_context[self._out_start:self._out_stop]

    @property
    def entity_keys(self) -> mx.array:
        return self._packed_keys[self._key_start:self._key_stop]

    @property
    def command_ordinals(self) -> range:
        return range(len(self.choices))


def _pick_positions(length: int, values: mx.array) -> mx.array:
    return 1 + sinusoidal_positions(length, values.shape[-1], values.dtype)


def _apply_logit_softcap(scores: mx.array, cap: float | None) -> mx.array:
    return scores if cap is None else cap * mx.tanh(scores / cap)


def _entropy_from_log_probs(log_probs: mx.array) -> mx.array:
    probs = mx.exp(log_probs)
    return -mx.sum(mx.where(probs > 0, probs * log_probs, mx.array(0.0, dtype=log_probs.dtype)))


def _root_segment_log_softmax(scores: mx.array, owners: mx.array, count: int) -> mx.array:
    maximum = mx.full((count,), -float("inf"), dtype=scores.dtype)
    maximum = maximum.at[owners].maximum(mx.stop_gradient(scores))
    shifted = scores - maximum[owners]
    totals = mx.zeros_like(maximum).at[owners].add(mx.exp(shifted))
    return shifted - mx.log(totals[owners])


def _swiglu_pair_score(in_proj: nn.Linear, out_proj: nn.Linear, pair: mx.array) -> mx.array:
    projected = policy_linear(in_proj, pair.astype(mx.float32))
    gate, up = mx.split(projected, 2, axis=-1)
    hidden = compiled_activations.silu(gate) * up
    return policy_linear(out_proj, hidden)[..., 0]


class RecipePolicy(nn.Module):
    supports_pcgrad: bool = True

    def __init__(
        self, table_size: int, width: int, *, operations: Sequence[str], roles: Sequence[str],
        categories: Sequence[str] = (), relation_kinds: Sequence[str] = (),
        compute_dtype: mx.Dtype | str = mx.float32, heads: int = 1, schedule: str = "A | B",
        feed_forward: int | None = None,
        history_slots: int = 1, history_layers: int = 1,
        critic: CriticConfig | None = None, critic_move_count: int = 0,
        character_experts: CharacterExpertsConfig | None = None,
        embedding_width: int | None = None, embedding_precision: Precision | None = None,
        embedding_normalization: EmbeddingNormalization = "rmsnorm",
        history_width: int | None = None, history_heads: int | None = None,
        noncombat_map_depth: int = DEFAULT_NONCOMBAT_MAP_DEPTH,
        logit_softcap: float | None = None,
    ) -> None:
        super().__init__()
        critic_config = CriticConfig() if critic is None else critic
        self.entities = EntityRecipeEncoder(
            table_size, width, compute_dtype, embedding_width=embedding_width, embedding_precision=embedding_precision,
            embedding_normalization=embedding_normalization,
        )
        self._operation_ids = validate_symbols(operations)
        self._role_ids = validate_symbols(roles)
        self._category_ids = validate_symbols(categories)
        self.noncombat_map_depth = noncombat_map_depth
        self.logit_softcap = logit_softcap
        self.scene_encoder = SceneEncoder(width, validate_symbols(relation_kinds))
        self._scene_teacher: _SceneTeacher | None = None
        self.operation_embeddings = nn.Embedding(len(operations), width)
        self.role_embeddings = nn.Embedding(len(roles), width)
        self.category_embeddings = nn.Embedding(len(categories), width)
        self.controls = nn.Embedding(4, width)
        self.scalar_weight = mx.random.normal((width,), scale=width**-0.5)
        self.position_weight = mx.random.normal((width,), scale=width**-0.5)

        # Contextual interactive action and choice-prefix heads (2-layer SwiGLU MLPs over post-backbone H).
        self.action_scorer_in = nn.Linear(2 * width, 2 * width)
        self.action_scorer_out = nn.Linear(width, 1)
        self.action_scorer_out.weight = 0.1 * self.action_scorer_out.weight
        self.action_scorer_out.bias = mx.zeros_like(self.action_scorer_out.bias)

        self.choice_bounds = nn.Linear(3, width, bias=False)
        self.choice_scorer_in = nn.Linear(2 * width, 2 * width)
        self.choice_scorer_out = nn.Linear(width, 1)
        self.choice_scorer_out.weight = 0.1 * self.choice_scorer_out.weight
        self.choice_scorer_out.bias = mx.zeros_like(self.choice_scorer_out.bias)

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
        self.successor_blocks: list[TransformerLayer] = [
            TransformerLayer(width, heads, scene_hidden) for _ in range(len(successor_symbols))
        ]
        self.successor_norm = nn.RMSNorm(width)
        self.successor_out = nn.Linear(width, width)

        actor_structure = self.scene.packed_structure()
        self._scene_programs = _ScenePrograms(
            actor_structure, width // heads, tuple(actor_symbols[symbol] for symbol in actor),
            self.entities.compute_dtype,
        )
        succ_structure = PackedStackStructure(
            heads, tuple((b.self_norm.eps, b.feed_forward_norm.eps) for b in self.successor_blocks),
            self.successor_norm.eps,
        )
        self._successor_programs = _ScenePrograms(
            succ_structure, width // heads, tuple(successor_symbols[symbol] for symbol in successor),
            self.entities.compute_dtype,
        )

        self.scene_summary = mx.random.normal((1, width), scale=width**-0.5)
        self.removed = mx.random.normal((width,), scale=width**-0.5)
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
        self._frozen_scene_weights: PackedStackParameters | None = None
        self._frozen_scene_weights_by_character: dict[str, PackedStackParameters] | None = None
        self._frozen_operation_table: mx.array | None = None
        self._precomputed_targets: tuple[mx.array, tuple[int, ...]] | None = None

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
        leaves = flatten_arrays(self.parameters())
        if not self.has_character_experts:
            return sum(value.size for _, value in leaves)
        active_marker = f".character_experts.{self._character_names[0]}."
        return sum(
            value.size for name, value in leaves
            if ".character_experts." not in name or active_marker in name
        )

    def actor_parameters_for_characters(
        self, actor_params: _ParameterTree, characters: Sequence[str | None],
    ) -> _ParameterTree:
        if not self.has_character_experts:
            return actor_params
        scene_params = actor_params.get("scene")
        if not isinstance(scene_params, dict) or not isinstance(blocks := scene_params.get("blocks"), list):
            return actor_params
        active = {self.resolve_character(character) for character in characters}
        filtered_blocks = []
        for block in blocks:
            if isinstance(block, dict) and isinstance(experts := block.get("character_experts"), dict):
                filtered = {name: value for name, value in experts.items() if name in active}
                filtered_blocks.append({**block, "character_experts": filtered})
            else:
                filtered_blocks.append(block)
        return {**actor_params, "scene": {**scene_params, "blocks": filtered_blocks}}

    def enable_frozen_cache(self) -> None:
        self._cache_frozen = True
        self._refresh_frozen_cache()

    def disable_frozen_cache(self) -> None:
        self._cache_frozen = False
        self._clear_frozen_cache()

    def _clear_frozen_cache(self) -> None:
        self._frozen_scene_weights = None
        self._frozen_scene_weights_by_character = None
        self._frozen_operation_table = None

    def _refresh_frozen_cache(self) -> None:
        self._clear_frozen_cache()
        projections = [layer.fused_projection(mx.float32) for layer in self.scene.blocks]
        op_table = mx.concatenate([self.operation_embeddings.weight, self.controls.weight[:1]])
        if self.has_character_experts:
            by_character = {
                name: self.scene.packed_parameters(projections, character=name)
                for name in self._character_names
            }
            mx.eval(by_character, op_table)
            self._frozen_scene_weights_by_character = by_character
        else:
            scene_weights = self.scene.packed_parameters(projections)
            mx.eval(scene_weights, op_table)
            self._frozen_scene_weights = scene_weights
        self._frozen_operation_table = op_table

    def update(self, parameters: dict[str, object], strict: bool = True) -> RecipePolicy:
        self._clear_frozen_cache()
        return cast(RecipePolicy, super().update(parameters, strict=strict))

    def load_weights(self, file_or_weights: str | list[tuple[str, mx.array]], strict: bool = True) -> RecipePolicy:
        result = cast(RecipePolicy, super().load_weights(file_or_weights, strict=strict))
        if self._cache_frozen:
            self._refresh_frozen_cache()
        return result

    def scene_compile_metrics(self) -> JSONObject:
        return self._scene_programs.metrics()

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
            live = self._live_teacher()
            shared = (*live.weights().values(), self.entities.compute_dtype, self.entities.embedding_compute_dtype)
            teacher = deepcopy(live, {id(value): value for value in shared})
            self._scene_teacher = teacher
        return teacher

    def scene_ema_parameters(self) -> dict[str, mx.array]:
        return self._initialize_scene_teacher().weights()

    def load_scene_ema_parameters(self, weights: dict[str, mx.array]) -> None:
        self._initialize_scene_teacher().load(weights)

    def advance_scene_ema(self, decay: float) -> None:
        teacher = self._initialize_scene_teacher()
        live = self._live_teacher().weights()
        updated = {key: decay * value + (1 - decay) * live[key] for key, value in teacher.weights().items()}
        mx.eval(updated)
        teacher.load(updated)

    def _operation_table(self) -> mx.array:
        if self._frozen_operation_table is not None:
            return self._frozen_operation_table
        return mx.concatenate([self.operation_embeddings.weight, self.controls.weight[:1]])

    def _operand_tokens(
        self, kind: str, roles: Sequence[int], operands: Sequence[int], source: mx.array | None = None,
    ) -> mx.array:
        indices = mx.array(np.asarray(operands, dtype=np.int32))
        if kind in ("row", "preview"):
            assert source is not None
            values = source[indices].astype(mx.float32)
        elif kind == "scalar":
            values = indices[:, None].astype(mx.float32) * self.scalar_weight.astype(mx.float32)
        elif kind == "position":
            width = self.entities.width
            values = sinusoidal_positions(max(operands) + 1, width, mx.float32)[indices] * self.position_weight.astype(mx.float32)
        else:
            values = self.category_embeddings(indices).astype(mx.float32)
        return mx.tanh(self.role_embeddings(mx.array(np.asarray(roles, dtype=np.int32))).astype(mx.float32) + values)

    def _encode_action_routes(
        self, routes: ActionRoutes, *, row_source: mx.array, preview_source: mx.array | None = None,
    ) -> mx.array:
        """Encode operations and all role-typed operands into FP32 action vectors."""
        roots = self._operation_table()[mx.array(np.asarray(routes.operations, dtype=np.int32))].astype(mx.float32)
        for kind, route, source in (
            ("row", routes.row, row_source),
            ("preview", routes.preview, preview_source),
            ("scalar", routes.scalar, None),
            ("category", routes.category, None),
            ("position", routes.position, None),
        ):
            if route.owners:
                tokens = self._operand_tokens(kind, route.roles, route.values, source)
                roots = roots.at[mx.array(np.asarray(route.owners, dtype=np.int32))].add(tokens)
        return roots

    @property
    def _entity_offset(self) -> int:
        return 1 + self.history.slots

    def _encoded_entities(self, prepared: Sequence[PreparedRecipeDecision]) -> mx.array:
        return self.entities.encode_packed_batches([item.entities for item in prepared])

    def _scene_weights(self, *, character: str | None = None) -> PackedStackParameters:
        if character is not None:
            if self._frozen_scene_weights_by_character is not None:
                return self._frozen_scene_weights_by_character[character]
            return self.scene.packed_parameters(
                [layer.fused_projection(mx.float32) for layer in self.scene.blocks], character=character,
            )
        if self._frozen_scene_weights is not None:
            return self._frozen_scene_weights
        return self.scene.packed_parameters([layer.fused_projection(mx.float32) for layer in self.scene.blocks])

    def _scene_routed_weights(
        self, character_slices: tuple[tuple[str, int, int], ...],
    ) -> tuple[PackedStackParameters, tuple[tuple[RoutedFFNSlice, ...] | None, ...]]:
        if self._frozen_scene_weights_by_character is not None:
            by_char = self._frozen_scene_weights_by_character
            base_weights = by_char[character_slices[0][0]]
            routed_ffns = tuple(
                tuple(
                    (start, stop, by_char[char][0][index][4], by_char[char][0][index][5])
                    for char, start, stop in character_slices
                )
                if index in self._expert_block_indices else None
                for index in range(len(self.scene.blocks))
            )
            return base_weights, routed_ffns
        projections = [layer.fused_projection(mx.float32) for layer in self.scene.blocks]
        base_weights = self.scene.packed_parameters(projections, character=character_slices[0][0])
        routed_ffns = tuple(
            tuple(
                (start, stop, *self.scene.blocks[index].fused_ffn_parameters(char))
                for char, start, stop in character_slices
            )
            if index in self._expert_block_indices else None
            for index in range(len(self.scene.blocks))
        )
        return base_weights, routed_ffns

    def _successor_weights(self) -> PackedStackParameters:
        return (
            tuple(block.packed_parameters(block.fused_projection(mx.float32)) for block in self.successor_blocks),
            (self.successor_norm.weight,),
        )

    def _scene_pack_encoded(
        self, prepared: Sequence[PreparedRecipeDecision], entities: mx.array, packed_readouts: mx.array,
    ) -> tuple[_ScenePack, mx.array, tuple[int, ...]]:
        """Encode scenes and assemble the padded backbone input in one gather."""
        layouts = [item.encoding for item in prepared]
        encoded_entities, key_starts = self.scene_encoder.encode_raw(layouts, entities)
        characters = [self.resolve_character(item.character) for item in prepared] if self.has_character_experts else None
        plan = plan_scene_gather(layouts, key_starts, self.history.slots, characters=characters)
        packed = mx.concatenate([
            self.scene_summary.astype(mx.float32),
            packed_readouts.astype(mx.float32),
            encoded_entities.astype(mx.float32),
        ])[mx.array(plan.gather)]
        return (
            _ScenePack(pad_tokens(packed, plan.capacity), plan.starts, mx.array(plan.offsets),
                       plan.output_spans, plan.character_slices),
            encoded_entities,
            key_starts,
        )

    def _scene_forward_packed(
        self, pack: _ScenePack, *, count: int, online: bool,
    ) -> mx.array:
        program = self._scene_programs
        attention = program.attention_for(pack.starts)
        if self.has_character_experts and len(pack.character_slices) > 1:
            if online:
                program.online_buckets[f"rows={len(pack.tokens)},segments={count}"] += 1
            base_weights, routed_ffns = self._scene_routed_weights(pack.character_slices)
            output = program.run(pack.tokens, pack.offsets, base_weights, attention, routed_ffns=routed_ffns)
            return output[:pack.starts[-1]]
        weights = (
            self._scene_weights(character=pack.character_slices[0][0])
            if self.has_character_experts else self._scene_weights()
        )
        if online:
            capacity = len(pack.tokens)
            program.online_buckets[f"rows={capacity},segments={count}"] += 1
            if attention._static_starts is None:
                output = program.lookup(capacity, pack.offsets.size - 1)(pack.tokens, pack.offsets, weights)
            else:
                output = program.run(pack.tokens, pack.offsets, weights, attention)
        else:
            output = program.run(pack.tokens, pack.offsets, weights, attention)
        return output[:pack.starts[-1]]

    def _successor_pack_packed(
        self,
        base: mx.array,
        actor_output_spans: Sequence[tuple[int, int]],
        actor_indices: Sequence[int],
        successor_indices: Sequence[int],
        prepared: dict[int, PreparedRecipeDecision],
        metadata: Sequence[_StepMetadata],
    ) -> _ScenePack:
        """Pack action-conditioned successor scenes from pre-computed pure-NumPy gather indices."""
        plan = plan_successor_pack(
            len(base), actor_output_spans, actor_indices, successor_indices, prepared,
            [row[0] for row in metadata],
            entity_offset=self._entity_offset, operation_ids=self._operation_ids,
            role_ids=self._role_ids, category_ids=self._category_ids,
        )
        base_fp32 = base.astype(mx.float32)
        controls_w = self.controls.weight.astype(mx.float32)
        width = self.entities.width

        pool_parts: list[mx.array] = [base_fp32]
        if plan.op_ids:
            pool_parts.append(self._operation_table()[mx.array(np.asarray(plan.op_ids, dtype=np.int32))].astype(mx.float32))
        if plan.row_roles:
            pool_parts.append(self._operand_tokens("row", plan.row_roles, plan.row_base_indices, base_fp32))
        if plan.scalar_roles:
            pool_parts.append(self._operand_tokens("scalar", plan.scalar_roles, plan.scalar_values))
        if plan.cat_roles:
            pool_parts.append(self._operand_tokens("category", plan.cat_roles, plan.cat_ids))
        if plan.ctrl_ids:
            pool_parts.append(controls_w[mx.array(np.asarray(plan.ctrl_ids, dtype=np.int32))])
        if plan.pick_base_indices:
            pick_vecs = base_fp32[mx.array(np.asarray(plan.pick_base_indices, dtype=np.int32))] + controls_w[ADD_TARGET_CONTROL]
            if plan.max_ordered:
                pos_table = mx.concatenate([
                    mx.zeros((1, width), dtype=mx.float32),
                    sinusoidal_positions(plan.max_ordered, width, mx.float32) * self.position_weight.astype(mx.float32),
                ])
                pos_idx = np.asarray([p + 1 for p in plan.pick_ordered_positions], dtype=np.int32)
                pick_vecs = pick_vecs + pos_table[mx.array(pos_idx)]
            pool_parts.append(pick_vecs)
        pool_parts.append(mx.zeros((1, width), dtype=mx.float32))

        packed_tokens = mx.concatenate(pool_parts)[mx.array(plan.gather)]
        return _ScenePack(packed_tokens, plan.starts, mx.array(plan.offsets))

    def _successor_readout_packed(
        self, weights: PackedStackParameters, pack: _ScenePack, rows: Sequence[tuple[int, ...]],
    ) -> tuple[mx.array, tuple[int, ...]]:
        selected = [tuple(self._entity_offset + row for row in scene_rows) for scene_rows in rows]
        positions, starts = packed_readout_rows(pack.starts, selected)
        readout = PackedReadout(positions, packed_scene_readout_attention(pack.starts, starts))
        program = self._successor_programs
        output = program.run(pack.tokens, pack.offsets, weights, program.attention_for(pack.starts), readout=readout)
        projected = policy_linear(self.successor_out, policy_norm(self.successor_norm, output))
        return projected, starts

    def _score_decisions(
        self, items: Sequence[PreparedRecipeDecision], *, packed_keys: mx.array,
        key_spans: Sequence[tuple[int, int]], packed_output: mx.array,
        output_spans: Sequence[tuple[int, int]], histories: Sequence[CausalCache | None] | None = None,
        compute_entropy: bool = False,
    ) -> tuple[RecipePolicyDecision, ...]:
        if not items:
            return ()
        context_packed = self.scene.final_norm(packed_output).astype(mx.float32)
        packed_actions = pack_decision_actions(items, key_spans, output_spans, entity_offset=self._entity_offset)
        summaries = context_packed[mx.array(packed_actions.output_starts)]
        owners = mx.array(packed_actions.root_owners)
        action_vecs = self._encode_action_routes(
            packed_actions.routes, row_source=context_packed, preview_source=packed_keys,
        )
        pair = mx.concatenate([action_vecs, summaries[owners]], axis=-1)
        scores = _apply_logit_softcap(
            _swiglu_pair_score(self.action_scorer_in, self.action_scorer_out, pair), self.logit_softcap,
        )
        packed_log_probs = _root_segment_log_softmax(scores, owners, len(items))
        packed_entropies: mx.array | None = None
        if compute_entropy:
            root_probs = mx.exp(packed_log_probs)
            neg_p_lp = -mx.where(root_probs > 0, root_probs * packed_log_probs, mx.array(0.0, dtype=mx.float32))
            packed_entropies = mx.zeros((len(items),), dtype=mx.float32).at[owners].add(neg_p_lp)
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
    ) -> tuple[RecipePolicyDecision, ...]:
        if not prepared:
            return ()
        empty = self.history.empty_history(mx.float32)
        packed_readouts = mx.concatenate([empty if cache is None else cache.latest for cache in histories])
        pack, encoded_entities, key_starts = self._scene_pack_encoded(
            prepared, self._encoded_entities(prepared), packed_readouts,
        )
        packed_output = self._scene_forward_packed(pack, count=len(prepared), online=True)
        return self._score_decisions(
            prepared, packed_keys=encoded_entities, key_spans=tuple(pairwise(key_starts)),
            packed_output=packed_output, output_spans=pack.output_spans, histories=histories,
        )

    def _choice_context(self, state: RecipePolicyDecision, ordinal: int) -> _ChoiceContext:
        cached = state.choice_contexts.get(ordinal)
        if cached is not None:
            return cached
        choice = state.choices[ordinal]
        assert choice is not None
        ctx = state.context_tokens.astype(mx.float32)
        routes = state.prepared.decision.routes
        assert routes is not None
        action = routes.actions[ordinal] if ordinal < len(routes.actions) else None
        action_routes = build_action_routes(
            (action,), operation_ids=self._operation_ids, role_ids=self._role_ids, category_ids=self._category_ids,
            scene=state.prepared.scene, encoding=state.prepared.encoding, rank_travel=False,
        )
        parent = self._encode_action_routes(
            action_routes, row_source=ctx[self._entity_offset:], preview_source=state.entity_keys,
        )[0]
        context = (choice, state.prepared.scene, ctx, ctx[0], parent)
        state.choice_contexts[ordinal] = context
        return context

    def _prefix_log_probs(
        self, context: _ChoiceContext, picks: tuple[int, ...], legal: tuple[RecipeChoiceToken, ...],
    ) -> mx.array:
        choice, scene, ctx, summary, parent = context
        rows = choice.rows
        entity_offset = self._entity_offset
        bounds = mx.array([log1p(choice.minimum), log1p(choice.maximum), log1p(len(picks))], dtype=mx.float32)
        prefix = summary + parent + policy_linear(self.choice_bounds, bounds)
        if picks:
            pick_indices = mx.array([entity_offset + scene.row_position(rows[pick]) for pick in picks], dtype=mx.int32)
            previous = ctx[pick_indices]
            if choice.ordered:
                previous = previous * _pick_positions(len(picks), previous)
            prefix = prefix + previous.mean(axis=0)

        control_ids = mx.array(
            [ADD_TARGET_CONTROL if isinstance(token, int) else COMPLETION_CONTROLS[token] for token in legal],
            dtype=mx.int32,
        )
        candidates = self.controls(control_ids).astype(mx.float32)
        add_positions = [index for index, token in enumerate(legal) if isinstance(token, int)]
        if add_positions:
            cand_indices = mx.array(
                [entity_offset + scene.row_position(rows[token]) for token in legal if isinstance(token, int)],
                dtype=mx.int32,
            )
            candidates = candidates.at[mx.array(add_positions, dtype=mx.int32)].add(ctx[cand_indices])
        prefix_broadcast = mx.broadcast_to(prefix[None], candidates.shape)
        scores = _apply_logit_softcap(
            _swiglu_pair_score(
                self.choice_scorer_in, self.choice_scorer_out, mx.concatenate([candidates, prefix_broadcast], axis=-1),
            ),
            self.logit_softcap,
        )
        return compiled_activations.log_softmax(scores)

    def action_logp_and_entropy(
        self, state: RecipePolicyDecision, command_ordinal: int, selection: RecipeSelection = None,
        *, choice_prefixes: Sequence[ScoredChoicePrefix] = (),
    ) -> tuple[mx.array, mx.array]:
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
        self, states: Sequence[RecipePolicyDecision], keys: Sequence[mx.array],
    ) -> tuple[mx.array, mx.array]:
        """Vectorized batch-width-invariant root sampling without host synchronization."""
        n_items = len(states)
        if len(keys) != n_items:
            raise ValueError("Expected one RNG key per decision state")
        if not n_items:
            return mx.zeros((0,), dtype=mx.int32), mx.zeros((0,), dtype=mx.float32)
        counts = [len(state.choices) for state in states]
        max_len = max(counts)
        shared = states[0]._packed_log_probs
        if all(state._packed_log_probs is shared for state in states):
            packed = shared
            starts = [state._root_start for state in states]
        else:
            packed = mx.concatenate([state.root_log_probs for state in states])
            starts = list(accumulate(counts[:-1], initial=0))
        if max_len == 1:
            idx_mx = mx.array(np.asarray(starts, dtype=np.int32))
            return mx.zeros((n_items,), dtype=mx.int32), packed[idx_mx]
        sentinel = len(packed)
        gather = np.full((n_items, max_len), sentinel, dtype=np.int32)
        for i, (start, count) in enumerate(zip(starts, counts, strict=True)):
            gather[i, :count] = np.arange(start, start + count, dtype=np.int32)
        buf = mx.concatenate([packed, mx.array([-float("inf")], dtype=mx.float32)])
        padded = buf[mx.array(gather)]
        cdf = mx.cumsum(mx.exp(padded), axis=-1)
        u = _vmap_uniform(mx.stack(list(keys)))[:, None]
        hits = cdf > u
        raw_idx = mx.argmax(hits, axis=-1).astype(mx.int32)
        last_valid = mx.array(np.asarray(counts, dtype=np.int32) - 1)
        indices = mx.where(mx.any(hits, axis=-1), mx.minimum(raw_idx, last_valid), last_valid)
        logps = padded[mx.arange(n_items, dtype=mx.int32), indices]
        return indices, logps

    def sample_prefixes(self, requests: Sequence[RecipePrefixRequest]) -> tuple[tuple[RecipeChoiceToken, mx.array], ...]:
        ranked: list[tuple[tuple[RecipeChoiceToken, ...], mx.array]] = []
        draws = []
        forced: dict[int, RecipeChoiceToken] = {}
        for i, (state, ordinal, picks, legal, key) in enumerate(requests):
            if len(legal) == 1:
                forced[i] = legal[0]
                continue
            logp = self._prefix_log_probs(self._choice_context(state, ordinal), picks, legal)
            ranked.append((legal, logp))
            draws.append(mx.random.categorical(logp, key=key))
        indices = cast(list[int], mx.stack(draws).tolist()) if draws else []
        sampled = iter((legal[index], logp[index]) for (legal, logp), index in zip(ranked, indices, strict=True))
        return tuple((forced[i], mx.array(0.0)) if i in forced else next(sampled) for i in range(len(requests)))

    def _encode_settled_vectors(self, prepared: PackedSettledBatch) -> mx.array:
        encoded = self.entities.encode_prepared(prepared.batch).astype(mx.float32)
        contexts = self._encode_action_routes(prepared.routes, row_source=encoded)
        if prepared.picked_rows is not None:
            assert prepared.pick_owners is not None and prepared.pick_counts is not None
            picked = encoded[mx.array(prepared.picked_rows)] + self.controls.weight[ADD_TARGET_CONTROL]
            if prepared.longest_ordered:
                assert prepared.ordered_positions is not None
                identity = mx.ones_like(picked[:1])
                weights = mx.concatenate([identity, _pick_positions(prepared.longest_ordered, picked)])
                picked = picked * weights[mx.array(prepared.ordered_positions)]
            selected = mx.zeros_like(contexts).at[mx.array(prepared.pick_owners)].add(picked)
            pick_counts = mx.array(prepared.pick_counts)
            contexts = contexts + selected / mx.maximum(pick_counts, 1) + pick_counts * self.scalar_weight
        if prepared.choice_owners is not None:
            assert prepared.controls is not None
            contexts = contexts.at[mx.array(prepared.choice_owners)].add(self.controls(mx.array(prepared.controls)))

        changes = mx.zeros((prepared.boundaries[-1], self.entities.width))
        if prepared.source_rows is not None:
            assert prepared.source_slots is not None
            changes[mx.array(prepared.source_slots)] = self.history_before(encoded[mx.array(prepared.source_rows)])
        if prepared.after_rows is not None:
            assert prepared.after_slots is not None
            changes = changes.at[mx.array(prepared.after_slots)].add(self.history_after(encoded[mx.array(prepared.after_rows)]))
        if prepared.removed_slots is not None:
            changes = changes.at[mx.array(prepared.removed_slots)].add(self.history_after(self.removed))
        if prepared.position_slots is not None:
            assert prepared.position_values is not None
            block, row = mx.array(prepared.position_values).T
            locations = block[:, None] * self.scalar_weight + row[:, None] * self.position_weight
            changes = changes.at[mx.array(prepared.position_slots)].add(locations)
        return self.history.encode_steps(contexts, mx.tanh(changes), prepared.boundaries)

    def _settled_vectors(self, steps: Sequence[RecipeStep]) -> mx.array:
        return self._encode_settled_vectors(pack_settled_steps(
            steps, operation_ids=self._operation_ids, role_ids=self._role_ids, category_ids=self._category_ids,
        ))

    def advance_histories(
        self, histories: Sequence[CausalCache | None], steps: Sequence[Sequence[RecipeStep]],
    ) -> list[CausalCache | None]:
        caches = list(histories)
        active = [i for i, prefix in enumerate(steps) if prefix]
        if not active:
            return caches
        vectors = self._settled_vectors([step for i in active for step in steps[i]])
        prefixes = []
        start = 0
        for i in active:
            end = start + len(steps[i])
            prefixes.append(RecurrentPrefix(histories[i], tuple(vectors[start:end])))
            start = end
        updated = self.history.extend_recurrent_caches(prefixes)
        for i, cache in zip(active, updated, strict=True):
            caches[i] = cache
        return caches

    def training_parameter_groups(self, params: _ParameterTree) -> TrainingParameterGroups[_ParameterTree]:
        action = {
            "entities", "operation_embeddings", "role_embeddings", "category_embeddings", "controls",
            "scalar_weight", "position_weight",
        }
        actor = action | {
            "scene", "scene_encoder", "scene_summary",
            "action_scorer_in", "action_scorer_out",
            "choice_bounds", "choice_scorer_in", "choice_scorer_out",
            "successor_blocks", "successor_norm", "successor_out",
        }
        critic = {"entities", "critic"}
        history = action | {"history", "history_before", "history_after", "removed"}

        def select(names: set[str]) -> _ParameterTree:
            return {name: value for name, value in params.items() if name in names}

        return TrainingParameterGroups(actor=select(actor), critic=select(critic), history=select(history))

    def prepare_history_batch(self, episodes: Sequence[tuple[Sequence[RecipeStep], int]]) -> _PreparedHistoryBatch:
        lengths = tuple(length for _, length in episodes)
        steps = [step for episode, length in episodes for step in episode[:length]]
        settled = (
            pack_settled_steps(
                steps, operation_ids=self._operation_ids, role_ids=self._role_ids, category_ids=self._category_ids,
            )
            if steps else None
        )
        return _PreparedHistoryBatch(lengths, settled)

    def encode_prepared_history(self, prepared: object) -> list[mx.array]:
        assert isinstance(prepared, _PreparedHistoryBatch)
        if prepared.settled is None:
            return [self.history.empty_history(mx.float32)[None] for _ in prepared.lengths]
        vectors = self._encode_settled_vectors(prepared.settled)
        starts = tuple(accumulate(prepared.lengths, initial=0))
        return self.history.read_packed(split_packed_rows(vectors, starts))

    def training_history_readouts(self, episodes: Sequence[tuple[Sequence[RecipeStep], int]]) -> list[mx.array]:
        return self.encode_prepared_history(self.prepare_history_batch(episodes))

    def _packed_training_readouts(
        self, requests: Sequence[TrainingLossRequest[RecipeStep]], supplied: Sequence[mx.array] | mx.array | None,
    ) -> mx.array:
        width = self.entities.width
        if supplied is not None:
            if isinstance(supplied, mx.array):
                return supplied.reshape(-1, width)
            if not supplied:
                return mx.zeros((0, width), dtype=mx.float32)
            first = supplied[0]
            if first.ndim == 3:
                return (first if len(supplied) == 1 else mx.concatenate(list(supplied))).reshape(-1, width)
            return mx.concatenate(list(supplied))
        histories = self.training_history_readouts([(steps, max(positions)) for steps, positions, _, _ in requests])
        selected = [readout[mx.array(np.asarray(positions, dtype=np.int32))]
                    for readout, (_, positions, _, _) in zip(histories, requests, strict=True)]
        if not selected:
            return mx.zeros((0, width), dtype=mx.float32)
        return (selected[0] if len(selected) == 1 else mx.concatenate(selected)).reshape(-1, width)

    def _training_plan(self, requests: Sequence[TrainingLossRequest[RecipeStep]]) -> list[_StepMetadata]:
        return [
            (steps[pos], policy, difference and steps[pos].has_visible_targets)
            for steps, positions, flags, difference in requests
            for pos, policy in zip(positions, flags, strict=True)
        ]

    @contextmanager
    def detached_successor_targets(self, requests: Sequence[TrainingLossRequest[RecipeStep]]) -> Generator[None]:
        """Compute detached unit-RMS EMA successor targets once outside the autodiff trace."""
        steps = [
            steps[pos]
            for steps, positions, _, difference in requests if difference
            for pos in positions if steps[pos].has_visible_targets
        ]
        previous = self._precomputed_targets
        self._precomputed_targets = self._successor_targets_packed(steps) if steps else None
        try:
            yield
        finally:
            self._precomputed_targets = previous

    def _successor_targets_packed(self, steps: Sequence[RecipeStep]) -> tuple[mx.array, tuple[int, ...]]:
        teacher = self._scene_teacher or self._live_teacher()
        width = self.entities.width
        real = [(i, step.target_recipes, step.target_encoding) for i, step in enumerate(steps)
                if step.target_recipes is not None and step.target_encoding is not None]

        source_parts: list[mx.array] = [self.removed.astype(mx.float32)[None]]
        real_entity_offset = 1
        real_info: dict[int, tuple[int, SceneEncoding]] = {}
        if real:
            batch = teacher.entities.prepare_batch([recipes for _, recipes, _ in real])
            embeddings = mx.stop_gradient(teacher.entities.encode_prepared(batch))
            layouts = [layout for _, _, layout in real]
            entities, starts = teacher.scene_encoder.encode_raw(layouts, embeddings)
            source_parts.append(entities.astype(mx.float32))
            for idx, (i, _, layout) in enumerate(real):
                real_info[i] = (starts[idx], layout)

        gather_parts: list[NDArray[np.int32]] = []
        bounds = [0]
        for i, step in enumerate(steps):
            native = len(step.visible_target_rows)
            removed = len(step.visible_removed_rows)
            if i in real_info:
                e_start, layout = real_info[i]
                base = real_entity_offset + e_start
                if native:
                    assert layout.output_rows is not None
                    gather_parts.append(np.asarray(layout.output_rows[:native], dtype=np.int32) + base)
                if removed:
                    gather_parts.append(np.zeros(removed, dtype=np.int32))
            elif removed:
                gather_parts.append(np.zeros(removed, dtype=np.int32))
            bounds.append(bounds[-1] + native + removed)

        if not gather_parts:
            return mx.zeros((0, width), dtype=mx.float32), tuple(bounds)
        gathered = mx.concatenate(source_parts)[mx.array(np.concatenate(gather_parts))]
        packed = mx.stop_gradient(_unit_rms_norm(gathered))
        return packed, tuple(bounds)

    def _prepare_critic_inputs(
        self, steps: Sequence[RecipeStep], critic_inputs: Sequence[CriticInputs], packed_readouts: mx.array,
    ) -> PreparedCriticInputs:
        """Compute stop-gradient Actor trunk output H (h_summary + visible entities) and privileged anchors."""
        prepared = [
            step.prepared or self.prepare_decision(
                step.decision, layout=step.scene, encoding=step.encoding, character=step.character,
            )
            for step in steps
        ]
        raw_entities = self._encoded_entities(prepared)
        pack, _, _ = self._scene_pack_encoded(prepared, raw_entities, mx.stop_gradient(packed_readouts))
        packed_output = self._scene_forward_packed(pack, count=len(prepared), online=False)
        context_packed = self.scene.final_norm(packed_output).astype(mx.float32)

        anchors = plan_critic_anchors(steps, critic_inputs, pack.output_spans, entity_offset=self._entity_offset)
        if anchors.visible_gather is not None and len(context_packed):
            packed_visible = mx.stop_gradient(context_packed[mx.array(anchors.visible_gather)])
        else:
            packed_visible = mx.zeros((0, self.entities.width), dtype=mx.float32)

        packed_enemy_anchors = (
            packed_visible[mx.array(anchors.enemy_indices)] if anchors.enemy_indices is not None else None
        )
        packed_room_anchors: mx.array | None = None
        if anchors.total_room_records:
            if anchors.room_hidden_batch is None:
                assert anchors.room_visible_src is not None
                packed_room_anchors = packed_visible[mx.array(anchors.room_visible_src)]
            else:
                hidden_vecs = mx.stop_gradient(
                    self.entities.encode_prepared(anchors.room_hidden_batch).astype(mx.float32)
                )
                if anchors.room_visible_out is None:
                    packed_room_anchors = hidden_vecs
                else:
                    assert anchors.room_visible_src is not None and anchors.room_hidden_out is not None
                    combined = mx.zeros((anchors.total_room_records, self.entities.width), dtype=mx.float32)
                    combined = combined.at[mx.array(anchors.room_visible_out)].add(
                        packed_visible[mx.array(anchors.room_visible_src)].astype(mx.float32)
                    )
                    combined = combined.at[mx.array(anchors.room_hidden_out)].add(hidden_vecs)
                    packed_room_anchors = mx.stop_gradient(combined)

        return PreparedCriticInputs(
            packed_visible=packed_visible,
            visible_starts=anchors.visible_starts,
            packed_enemy_anchors=packed_enemy_anchors,
            packed_room_anchors=packed_room_anchors,
        )

    def _critic_from_prepared(
        self, prepared: PreparedCriticInputs, critic_inputs: Sequence[CriticInputs], packed_readouts: mx.array,
    ) -> mx.array:
        return self.critic.forward_packed(
            prepared.packed_visible, prepared.visible_starts,
            prepared.packed_enemy_anchors, prepared.packed_room_anchors,
            packed_readouts, self.history.slots, critic_inputs, self.entities.embedding,
        )

    def _critic_forward(
        self, steps: Sequence[RecipeStep], critic_inputs: Sequence[CriticInputs], packed_readouts: mx.array,
    ) -> mx.array:
        """Feed Critic Actor trunk normalized output H (h_summary + visible entities, stop_gradient) + privileged anchors."""
        if not steps:
            return mx.zeros((0, self.critic.bins), dtype=mx.float32)
        prepared = self._prepare_critic_inputs(steps, critic_inputs, packed_readouts)
        return self._critic_from_prepared(prepared, critic_inputs, packed_readouts)

    def training_batch_losses(
        self, requests: Sequence[TrainingLossRequest[RecipeStep]], *, readout_rows: Sequence[mx.array] | None = None,
        pcgrad_cap: mx.array | None = None, pcgrad_stats: mx.array | None = None,
    ) -> list[_Losses]:
        metadata = self._training_plan(requests)
        packed_readouts = self._packed_training_readouts(requests, readout_rows)
        slot_count = self.history.slots
        actor = [i for i, (_, policy, difference) in enumerate(metadata) if policy or difference]
        prepared: dict[int, PreparedRecipeDecision] = {}
        for i in actor:
            step = metadata[i][0]
            prepared[i] = step.prepared or self.prepare_decision(
                step.decision, layout=step.scene, encoding=step.encoding, character=step.character,
            )
        actor_items = tuple(prepared.values())
        successor = [i for i in actor if metadata[i][2]]
        policy_states: tuple[RecipePolicyDecision, ...] = ()
        succ_projected: mx.array | None = None
        succ_row_starts: tuple[int, ...] = (0,)

        if actor:
            actor_entities = self._encoded_entities(actor_items)
            if len(actor) == len(metadata):
                actor_readouts = packed_readouts
            else:
                actor_r_idx = (np.asarray(actor, dtype=np.int32)[:, None] * slot_count
                               + np.arange(slot_count, dtype=np.int32)[None, :]).reshape(-1)
                actor_readouts = packed_readouts[mx.array(actor_r_idx)]
            pack, encoded_entities, enc_key_starts = self._scene_pack_encoded(actor_items, actor_entities, actor_readouts)
            packed_output = self._scene_forward_packed(pack, count=len(actor), online=False)

            if successor and pcgrad_cap is not None and pcgrad_stats is not None:
                split = _pcgrad_split(packed_output, pcgrad_cap, pcgrad_stats)
                assert isinstance(split, mx.array)
                policy_packed_output, successor_packed_output = split[0], split[1]
            else:
                policy_packed_output = successor_packed_output = packed_output

            policy_items: list[PreparedRecipeDecision] = []
            key_spans: list[tuple[int, int]] = []
            output_spans: list[tuple[int, int]] = []
            for pos, i in enumerate(actor):
                if metadata[i][1]:
                    policy_items.append(prepared[i])
                    key_spans.append((enc_key_starts[pos], enc_key_starts[pos + 1]))
                    output_spans.append(pack.output_spans[pos])
            policy_states = self._score_decisions(
                policy_items, packed_keys=encoded_entities, key_spans=key_spans,
                packed_output=policy_packed_output, output_spans=output_spans,
                compute_entropy=True,
            )

            if successor:
                supervised_rows = []
                for i in successor:
                    step = metadata[i][0]
                    scene = prepared[i].scene
                    native = tuple(scene.row_position(row) for row in (*step.visible_before_rows, *step.visible_removed_rows))
                    assert all(row >= 0 for row in native)
                    supervised_rows.append(native)
                succ_pack = self._successor_pack_packed(
                    successor_packed_output, pack.output_spans, actor, successor, prepared, metadata,
                )
                succ_projected, succ_row_starts = self._successor_readout_packed(
                    self._successor_weights(), succ_pack, supervised_rows,
                )

        diff_losses_by_index: dict[int, mx.array] = {}
        if successor:
            assert succ_projected is not None
            if self._precomputed_targets is not None:
                packed_targets, target_starts = self._precomputed_targets
            else:
                packed_targets, target_starts = self._successor_targets_packed([metadata[i][0] for i in successor])
            assert target_starts == succ_row_starts
            row_mse = mx.mean(mx.square(succ_projected - packed_targets), axis=-1)
            counts_np = np.diff(np.asarray(succ_row_starts, dtype=np.int32))
            owners_np = np.repeat(np.arange(len(successor), dtype=np.int32), counts_np)
            per_dec_mse = (
                mx.zeros((len(successor),), dtype=mx.float32).at[mx.array(owners_np)].add(row_mse)
                / mx.array(counts_np.astype(np.float32))
            )
            for pos, i in enumerate(successor):
                diff_losses_by_index[i] = per_dec_mse[pos]

        terms: list[tuple[mx.array | None, mx.array | None, mx.array | None]] = []
        states = iter(policy_states)
        for i, (step, policy, difference) in enumerate(metadata):
            probability = entropy = loss = None
            if policy:
                probability, entropy = self.action_logp_and_entropy(
                    next(states), step.command_ordinal, step.selection, choice_prefixes=step.choice_prefixes,
                )
            if difference:
                loss = diff_losses_by_index[i]
            terms.append((probability, loss, entropy))

        result: list[_Losses] = []
        offset = 0
        for _, positions, _, _ in requests:
            block = terms[offset:offset + len(positions)]
            result.append((
                [probability for probability, _, _ in block],
                [loss for _, loss, _ in block],
                [entropy for _, _, entropy in block],
            ))
            offset += len(positions)
        return result

    def training_critic_values(
        self, requests: Sequence[TrainingLossRequest[RecipeStep]], *, readout_rows: Sequence[mx.array],
        critic_inputs: Sequence[CriticInputs],
    ) -> mx.array:
        """Return an [N, bins] matrix of FP32 HL-Gauss remaining-progress logits."""
        steps = [steps[position] for steps, positions, _, _ in requests for position in positions]
        packed_histories = self._packed_training_readouts(requests, readout_rows)
        return self._critic_forward(steps, critic_inputs, packed_histories)

    def training_critic_values_and_cache(
        self, requests: Sequence[TrainingLossRequest[RecipeStep]], *, readout_rows: Sequence[mx.array],
        critic_inputs: Sequence[CriticInputs],
    ) -> tuple[mx.array, PreparedCriticInputs]:
        """Compute frozen Critic logits and return materialized stop-gradient H/anchor inputs for backward reuse."""
        steps = [steps[position] for steps, positions, _, _ in requests for position in positions]
        packed_histories = self._packed_training_readouts(requests, readout_rows)
        if not steps:
            empty = PreparedCriticInputs(mx.zeros((0, self.entities.width), dtype=mx.float32), (0,), None, None)
            return mx.zeros((0, self.critic.bins), dtype=mx.float32), empty
        prepared = self._prepare_critic_inputs(steps, critic_inputs, packed_histories)
        return self._critic_from_prepared(prepared, critic_inputs, packed_histories), prepared

    def training_critic_values_cached(
        self, cached: object, requests: Sequence[TrainingLossRequest[RecipeStep]], *,
        readout_rows: Sequence[mx.array], critic_inputs: Sequence[CriticInputs],
    ) -> mx.array:
        """Compute Critic logits reusing frozen Actor trunk output H and anchors from Pass 1."""
        assert isinstance(cached, PreparedCriticInputs)
        if not critic_inputs:
            return mx.zeros((0, self.critic.bins), dtype=mx.float32)
        packed_histories = self._packed_training_readouts(requests, readout_rows)
        return self._critic_from_prepared(cached, critic_inputs, packed_histories)

    @staticmethod
    def critic_cache_arrays(cached: object) -> tuple[mx.array, ...]:
        assert isinstance(cached, PreparedCriticInputs)
        arrays: list[mx.array] = [cached.packed_visible]
        if cached.packed_enemy_anchors is not None:
            arrays.append(cached.packed_enemy_anchors)
        if cached.packed_room_anchors is not None:
            arrays.append(cached.packed_room_anchors)
        return tuple(arrays)

    def training_memory(self, active_bytes: int, gradient_bytes: int) -> RecipeTrainingMemory:
        history = self.history
        layer = self.scene.blocks[0]
        heads = layer.self_attention.num_heads
        base_hidden = self._scene_feed_forward_width
        scene_hidden = max(base_hidden, *(block.active_feed_forward_width for block in self.scene.blocks))
        critic = self._critic_configuration
        return RecipeTrainingMemory(
            active_bytes=active_bytes, gradient_bytes=gradient_bytes, width=self.entities.width,
            heads=heads, scene_layers=len(self._scene_programs.order),
            successor_layers=len(self._successor_programs.order),
            scene_hidden=scene_hidden, scene_compute_bytes=self.entities.compute_dtype.size,
            history_slots=history.slots, history_layers=len(history.mingru.layers),
            history_pool_pads_keys=packed_scene_readout_uses_padding(history.slots),
            critic_width=self.entities.width,
            critic_heads=heads,
            critic_layers=critic.layers,
            critic_feed_forward=base_hidden,
            critic_readout=(critic.readout_hidden_width or base_hidden) * critic.readout_layers,
            history_width=history.width, history_heads=history.pooling_attention.num_heads,
            embedding_width=self.entities.embedding_width,
            cuda=cuda_active(),
        )

    def training_memory_work(
        self, steps: Sequence[RecipeStep], *, include_policy: Sequence[bool], include_difference: Sequence[bool],
    ) -> tuple[RecipeDecisionWork, ...]:
        work = []
        for step, policy, difference in zip(steps, include_policy, include_difference, strict=True):
            history_rows = step.history_before.row_count + step.history_after.row_count + 1
            observed = step.observed
            pool_rows = 1 + len(observed.before) + len(observed.after) + len(step.targets.removed_rows)
            difference = difference and step.has_visible_targets
            base = successor = auxiliary = root_score_bytes = 0
            scene = step.scene
            encoding = step.encoding
            active_scene = policy or difference
            if active_scene:
                base = scene.token_count + self._entity_offset
                auxiliary += encoding.message_count + max(0, encoding.row_count - scene.token_count)
            if policy:
                domain = step.decision.routes
                assert domain is not None
                roots = len(domain.actions) + int(domain.choice is not None)
                auxiliary += 2 * roots + sum(len(route.operands) for route in domain.actions)
                root_score_bytes = 32 * roots * self.entities.width
                prefix_rows = sum(len(picks) + len(legal) for picks, legal, _ in step.choice_prefixes if len(legal) > 1)
                if prefix_rows:
                    parent = step.action
                    auxiliary += 2 * prefix_rows + 1 + (len(parent.operands) if parent is not None else 0)
            if difference:
                domain = step.decision.routes
                assert domain is not None
                action = step.action
                choice = domain.choice if action is None else action.choice
                operands = sum(arg.role != "target_preview" for arg in action.operands) if action is not None else 0
                successor = base + 1 + operands + int(choice is not None) + len(step.selection or ())
                auxiliary += 2 * (len(step.visible_before_rows) + len(step.visible_removed_rows))
            teacher = step.target_encoding if difference else None
            work.append(RecipeDecisionWork(
                history_rows, pool_rows, base, ((base + 31) // 32 * 32) ** 2, auxiliary,
                successor_rows=successor, successor_pairs=((successor + 31) // 32 * 32) ** 2,
                public_rows=scene.token_count + 1,
                successor_readout_rows=len(step.visible_before_rows) + len(step.visible_removed_rows) if difference else 0,
                teacher_rows=teacher.row_count if teacher is not None else 0,
                teacher_auxiliary_rows=teacher.message_count if teacher is not None else 0,
                root_score_bytes=root_score_bytes,
            ))
        return tuple(work)
