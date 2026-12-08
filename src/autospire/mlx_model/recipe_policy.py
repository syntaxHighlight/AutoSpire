"""Shared scene Transformer, contextual interactive action heads, thin successor head, and causal history."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import accumulate, groupby, pairwise, repeat
from math import log1p
from typing import cast

import mlx.core as mx
import numpy as np
from mlx import nn
from mlx.utils import tree_flatten
from numpy.typing import NDArray

from autospire.config import (
    DEFAULT_NONCOMBAT_MAP_DEPTH,
    CriticConfig,
    EmbeddingNormalization,
    Precision,
    parse_scene_schedule,
    scene_feed_forward_width,
)
from autospire.critic_inputs import CriticInputs
from autospire.json_types import JSONObject
from autospire.recipes import (
    DecisionRecipes,
    RecipeAction,
    RecipeChoice,
    RecipeError,
    RecipeRowGroup,
)
from autospire.training.rloo import (
    TrainingLossRequest,
    TrainingParameterGroups,
    _ParameterTree,
)
from kernels.mlx_device import cuda_active
from kernels.mlx_scene_attention import (
    PackedSceneAttention,
    packed_scene_readout_attention,
    packed_scene_readout_uses_padding,
)

from .critic import CriticHead
from .history import CausalCache, HistoryEncoder, RecurrentPrefix
from .layers import (
    PackedReadout,
    PackedStackParameters,
    PackedStackStructure,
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
from .recipe_batching import RecipeDecisionWork, RecipeTrainingMemory
from .recipe_batching import scene_capacity as _scene_capacity
from .recipe_embedding import (
    EntityRecipeEncoder,
    PreparedRecipeBatch,
    split_packed_rows,
)
from .recipe_steps import (
    ActionRoutes,
    OperandRoutes,
    PreparedRecipeDecision,
    RecipeChoiceToken,
    RecipeSelection,
    RecipeStep,
    RecipeTargets,
    ScoredChoicePrefix,
    forced_recipe_action,
    scene_recipe_rows,
    selected_rows,
)
from .scene_encoder import EncodedScenes, SceneEncoder
from .scene_layout import (
    SceneEncoding,
    SceneLayout,
    scene_layout,
)

__all__ = [
    "PreparedRecipeDecision", "RecipePolicy", "RecipePolicyDecision", "RecipePolicySample", "RecipePrefixRequest",
    "RecipeSelection", "RecipeStep", "RecipeTargets", "forced_recipe_action",
]

_CANCEL, _SUBMIT, _ADD_TARGET = 1, 2, 3
_COMPLETION_CONTROLS = {"cancel": _CANCEL, "submit": _SUBMIT}
_RMS_EPS = 1e-6

type _Losses = tuple[list[mx.array | None], list[mx.array | None], list[mx.array | None]]
type _SceneFunction = Callable[[mx.array, mx.array, PackedStackParameters], mx.array]

type _StepMetadata = tuple[RecipeStep, bool, bool, CriticInputs | None]
type _ChoiceContext = tuple[RecipeChoice, SceneLayout, mx.array, mx.array, mx.array]
type RecipePrefixRequest = tuple[RecipePolicyDecision, int, tuple[int, ...], tuple[RecipeChoiceToken, ...], mx.array]

_vmap_uniform = mx.vmap(lambda key: mx.random.uniform(key=key))


def _recipe_term_count(rows: RecipeRowGroup) -> int:
    return sum(part.indices.size for part in rows.parts)


def _unit_rms_norm(rows: mx.array) -> mx.array:
    """Parameter-free per-row RMS normalization for scale-invariant successor targets."""
    values = rows.astype(mx.float32)
    return values * mx.rsqrt(mx.mean(mx.square(values), axis=-1, keepdims=True) + _RMS_EPS)


@mx.custom_function
def _pcgrad_split(base: mx.array, cap: mx.array, stats: mx.array) -> mx.array:
    """Duplicate trunk output `base` for policy and successor heads, applying Asymmetric PCGrad + norm cap in VJP."""
    return mx.stack((base, base), axis=0)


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
    stats_grad = mx.stack((cos, conflict_f, raw_ratio, eff_ratio, has_both_f))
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
    ) -> mx.array:
        if not len(tokens):
            return tokens.astype(mx.float32)
        return packed_stack(
            tokens, attention.bind(offsets), weights, self.structure, normalize=False,
            layer_order=self.order, compute_dtype=self.compute_dtype, readout=readout,
        )

    def _make(self, capacity: int, segments: int, attention: PackedSceneAttention) -> _SceneFunction:
        def forward(tokens: mx.array, offsets: mx.array, weights: PackedStackParameters) -> mx.array:
            self.traces[f"rows={capacity},segments={segments},dtype={tokens.dtype}"] += 1
            return self.run(tokens, offsets, weights, attention)
        return mx.compile(forward)

    def metrics(self) -> JSONObject:
        return {"traces": self.traces.total(), "traces_by_shape": dict(self.traces),
                "cache_entries": self.lookup.cache_info().currsize, "online_input_buckets": dict(self.online_buckets)}


def _symbols(values: Sequence[str]) -> dict[str, int]:
    result = {value: index for index, value in enumerate(values)}
    if len(result) != len(values) or "" in result:
        raise RecipeError("Recipe policy vocabulary must contain unique nonempty symbols")
    return result


@dataclass(frozen=True, slots=True, eq=False)
class _PreparedSettledVectors:
    batch: PreparedRecipeBatch
    offsets: tuple[int, ...]
    routes: ActionRoutes
    choice_owners: mx.array | None
    controls: mx.array | None
    picked_rows: mx.array | None
    pick_owners: mx.array | None
    ordered_positions: mx.array | None
    longest_ordered: int
    pick_counts: mx.array | None
    source_rows: mx.array | None
    source_slots: mx.array | None
    after_rows: mx.array | None
    after_slots: mx.array | None
    removed_slots: mx.array | None
    position_values: mx.array | None
    position_slots: mx.array | None
    boundaries: tuple[int, ...]


@dataclass(frozen=True, slots=True, eq=False)
class _PreparedHistoryBatch:
    lengths: tuple[int, ...]
    settled: _PreparedSettledVectors | None


@dataclass(frozen=True, slots=True, eq=False)
class RecipePolicyDecision:
    _packed_log_probs: mx.array
    _root_start: int
    _root_stop: int
    choices: tuple[RecipeChoice | None, ...]
    prepared: PreparedRecipeDecision
    history: CausalCache | None
    _packed_residuals: mx.array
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
    def residuals(self) -> mx.array:
        return self._packed_residuals[self._out_start:self._out_stop]

    @property
    def context_tokens(self) -> mx.array:
        return self._packed_context[self._out_start:self._out_stop]

    @property
    def entity_keys(self) -> mx.array:
        return self._packed_keys[self._key_start:self._key_stop]

    @property
    def command_ordinals(self) -> range:
        return range(len(self.choices))


@dataclass(frozen=True, slots=True, eq=False)
class RecipePolicySample:
    command_ordinal: int
    selection: RecipeSelection
    logp: mx.array


def _pick_positions(length: int, values: mx.array) -> mx.array:
    return 1 + sinusoidal_positions(length, values.shape[-1], values.dtype)


@dataclass(slots=True)
class _TrainingOperands:
    owners: list[int] = field(default_factory=list)
    roles: list[int] = field(default_factory=list)
    values: list[int] = field(default_factory=list)

    def append(self, route: OperandRoutes, root_start: int, value_start: int = 0) -> None:
        self.owners.extend(root_start + owner for owner in route.owners)
        self.roles.extend(route.roles)
        self.values.extend(value_start + value for value in route.values)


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
    _supports_pcgrad = True

    def __init__(
        self, table_size: int, width: int, *, operations: Sequence[str], roles: Sequence[str],
        categories: Sequence[str] = (), relation_kinds: Sequence[str] = (),
        compute_dtype: mx.Dtype | str = mx.float32, heads: int = 1, schedule: str = "A | B",
        feed_forward: int | None = None,
        history_slots: int = 1, history_layers: int = 1,
        critic: CriticConfig | None = None, critic_move_count: int = 0,
        embedding_width: int | None = None, embedding_precision: Precision | None = None,
        embedding_normalization: EmbeddingNormalization = "rmsnorm",
        history_width: int | None = None, history_heads: int | None = None,
        noncombat_map_depth: int = DEFAULT_NONCOMBAT_MAP_DEPTH,
        logit_softcap: float | None = None,
    ) -> None:
        super().__init__()
        self.entities = EntityRecipeEncoder(
            table_size, width, compute_dtype, embedding_width=embedding_width, embedding_precision=embedding_precision,
            embedding_normalization=embedding_normalization,
        )
        self._operation_ids = _symbols(operations)
        self._role_ids = _symbols(roles)
        self._category_ids = _symbols(categories)
        self.noncombat_map_depth = noncombat_map_depth
        self.logit_softcap = logit_softcap
        self.scene_encoder = SceneEncoder(width, _symbols(relation_kinds))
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
        actor_symbols = _symbols(tuple(dict.fromkeys(actor)))
        successor_only = tuple(dict.fromkeys(letter for letter in successor if letter not in actor_symbols))
        all_symbols = {**actor_symbols, **{letter: len(actor_symbols) + i for i, letter in enumerate(successor_only)}}
        scene_hidden = scene_feed_forward_width(width, feed_forward)

        self.scene = TransformerStack(width, heads, len(actor_symbols), scene_hidden)
        self.successor_blocks: list[TransformerLayer] = [
            TransformerLayer(width, heads, scene_hidden) for _ in range(len(successor_only))
        ]
        self.successor_norm = nn.RMSNorm(width)
        self.successor_out = nn.Linear(width, width)

        actor_structure = self.scene.packed_structure()
        self._scene_programs = _ScenePrograms(
            actor_structure, width // heads, tuple(actor_symbols[symbol] for symbol in actor),
            self.entities.compute_dtype,
        )
        succ_block_indices = tuple(all_symbols[symbol] for symbol in successor)
        self._successor_uses_actor_blocks = any(index < len(actor_symbols) for index in succ_block_indices)
        succ_only_eps = tuple((b.self_norm.eps, b.feed_forward_norm.eps) for b in self.successor_blocks)
        if self._successor_uses_actor_blocks:
            succ_structure = PackedStackStructure(heads, actor_structure.layer_epsilons + succ_only_eps, self.successor_norm.eps)
            succ_order = succ_block_indices
        else:
            succ_structure = PackedStackStructure(heads, succ_only_eps, self.successor_norm.eps)
            succ_order = tuple(index - len(actor_symbols) for index in succ_block_indices)
        self._successor_programs = _ScenePrograms(
            succ_structure, width // heads, succ_order, self.entities.compute_dtype,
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
        self.critic = None if critic is None else CriticHead(
            width, critic_move_count, heads=heads, layers=critic.layers, feed_forward_width=scene_hidden,
            definition_width=self.entities.embedding_width, compute_dtype=self.entities.compute_dtype,
            readout_hidden_width=critic.readout_hidden_width, readout_layers=critic.readout_layers,
            bins=critic.bins,
        )
        self._critic_configuration = critic
        self._cache_frozen = False
        self._frozen_scene_weights: PackedStackParameters | None = None
        self._frozen_operation_table: mx.array | None = None
        self._precomputed_targets: tuple[mx.array, tuple[int, ...]] | None = None

    def enable_frozen_cache(self) -> None:
        self._cache_frozen = True
        self._refresh_frozen_cache()

    def disable_frozen_cache(self) -> None:
        self._cache_frozen = False
        self._clear_frozen_cache()

    def _clear_frozen_cache(self) -> None:
        self._frozen_scene_weights = None
        self._frozen_operation_table = None

    def _refresh_frozen_cache(self) -> None:
        self._clear_frozen_cache()
        scene_weights = self.scene.packed_parameters([layer.fused_projection(mx.float32) for layer in self.scene.blocks])
        op_table = mx.concatenate((self.operation_embeddings.weight, self.controls.weight[:1]))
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

    def _routes(
        self, actions: Sequence[RecipeAction | None], *, settled_rows: Sequence[int] = (),
        scene: SceneLayout | None = None, encoding: SceneEncoding | None = None,
    ) -> ActionRoutes:
        operands: defaultdict[str, list[tuple[int, int, int]]] = defaultdict(list)
        travel: list[tuple[int, int, int]] = []
        operations = []
        for owner, action in enumerate(actions):
            if action is None:
                operations.append(len(self._operation_ids))
                continue
            operations.append(self._operation_ids[action.operation])
            row = settled_rows[owner] if settled_rows else 0
            rank_travel = encoding is not None and action.operation == "travel"
            if rank_travel:
                coordinates = {operand.role: int(operand.value) for operand in action.operands if operand.kind == "scalar"}
                travel.append((coordinates["row"], coordinates["col"], owner))
            for operand in action.operands:
                if rank_travel and operand.role == "col":
                    continue
                if operand.kind == "category":
                    operands["category"].append((owner, self._role_ids[operand.role], self._category_ids[str(operand.value)]))
                elif operand.kind == "row" and settled_rows:
                    operands["row"].append((owner, self._role_ids[operand.role], row))
                    row += 1
                elif operand.kind == "row" and scene is not None and encoding is not None:
                    native = int(operand.value)
                    scene_pos = scene.row_position(native)
                    if scene_pos >= 0:
                        operands["row"].append((owner, self._role_ids[operand.role], scene_pos))
                    else:
                        operands["preview"].append((owner, self._role_ids[operand.role], encoding.input_position(native)))
                else:
                    operands[operand.kind].append((owner, self._role_ids[operand.role], int(operand.value)))

        for _, floor in groupby(sorted(travel), key=lambda candidate: candidate[0]):
            operands["position"].extend((owner, self._role_ids["col"], rank)
                                        for rank, (_, _, owner) in enumerate(floor))

        def route(kind: str) -> OperandRoutes:
            rows = operands[kind]
            if not rows:
                return OperandRoutes((), (), ())
            owners, roles, values = zip(*rows, strict=True)
            return OperandRoutes(owners, roles, values)

        return ActionRoutes(
            tuple(operations), route("row"), route("scalar"), route("category"), route("position"), route("preview"),
        )

    def scene_compile_metrics(self) -> JSONObject:
        return self._scene_programs.metrics()

    def prepare_decision(
        self, decision: DecisionRecipes, *, layout: SceneLayout | None = None, encoding: SceneEncoding | None = None,
    ) -> PreparedRecipeDecision:
        routes = decision.routes
        if routes is None or not (routes.actions or routes.choice is not None):
            raise RecipeError("Decision recipes do not contain legal action routes")
        choices = tuple(action.choice for action in routes.actions)
        if routes.choice is not None:
            choices = (*choices, routes.choice)
        scene = layout or scene_layout(decision, noncombat_map_depth=self.noncombat_map_depth)
        encoding = encoding or scene.actor_encoding()
        actions = self._routes(
            (*routes.actions, None) if routes.choice is not None else routes.actions,
            scene=scene, encoding=encoding,
        )
        entities = self.entities.prepare_batch((scene_recipe_rows(decision.entities, encoding),))
        return PreparedRecipeDecision(decision, entities, actions, choices, scene, encoding)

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
        return mx.concatenate((self.operation_embeddings.weight, self.controls.weight[:1]))

    def _operations(self, routes: ActionRoutes) -> mx.array:
        return self._operation_table()[mx.array(np.asarray(routes.operations, dtype=np.int32))]

    def _operand_tokens(
        self, kind: str, roles: Sequence[int], operands: Sequence[int], entities: mx.array,
    ) -> mx.array:
        indices = mx.array(np.asarray(operands, dtype=np.int32))
        if kind in ("row", "preview"):
            values = entities[indices].astype(mx.float32)
        elif kind == "scalar":
            values = indices[:, None].astype(mx.float32) * self.scalar_weight.astype(mx.float32)
        elif kind == "position":
            values = sinusoidal_positions(max(operands) + 1, entities.shape[-1], mx.float32)[indices] * self.position_weight.astype(mx.float32)
        else:
            values = self.category_embeddings(indices).astype(mx.float32)
        return mx.tanh(self.role_embeddings(mx.array(np.asarray(roles, dtype=np.int32))).astype(mx.float32) + values)

    def _action_embeddings(self, actions: ActionRoutes, entities: mx.array) -> mx.array:
        roots = self._operations(actions).astype(mx.float32)
        for kind, route in (("row", actions.row), ("scalar", actions.scalar), ("category", actions.category)):
            if route.owners:
                tokens = self._operand_tokens(kind, route.roles, route.values, entities)
                roots = roots.at[mx.array(np.asarray(route.owners, dtype=np.int32))].add(tokens)
        return roots

    @property
    def _entity_offset(self) -> int:
        return 1 + self.history.slots

    def _encoded_entities(self, prepared: Sequence[PreparedRecipeDecision]) -> mx.array:
        return self.entities.encode_packed_batches([item.entities for item in prepared])

    def _scene_inputs(
        self, prepared: Sequence[PreparedRecipeDecision], entities: mx.array, readouts: Sequence[mx.array],
    ) -> tuple[list[mx.array], EncodedScenes]:
        scenes = self.scene_encoder([item.encoding for item in prepared], entities)
        tokens = [mx.concatenate((self.scene_summary, readout, rows))
                  for readout, rows in zip(readouts, scenes.tokens, strict=True)]
        return tokens, scenes

    def _scene_weights(self) -> PackedStackParameters:
        if self._frozen_scene_weights is not None:
            return self._frozen_scene_weights
        return self.scene.packed_parameters([layer.fused_projection(mx.float32) for layer in self.scene.blocks])

    def _successor_weights(self) -> PackedStackParameters:
        blocks = [*self.scene.blocks, *self.successor_blocks] if self._successor_uses_actor_blocks else self.successor_blocks
        return (
            tuple(block.packed_parameters(block.fused_projection(mx.float32)) for block in blocks),
            (self.successor_norm.weight,),
        )

    def _scene_pack(self, tokens: Sequence[mx.array]) -> _ScenePack:
        starts = tuple(accumulate(map(len, tokens), initial=0))
        rows = starts[-1]
        capacity = _scene_capacity(rows)
        segments = 1 << (len(tokens) - 1).bit_length()
        offsets = mx.array(np.asarray((*starts, *((rows,) * (segments - len(tokens)))), dtype=np.int32))
        return _ScenePack(pad_tokens(mx.concatenate(tokens), capacity), starts, offsets)

    def _scene_pack_encoded(
        self, prepared: Sequence[PreparedRecipeDecision], entities: mx.array, packed_readouts: mx.array,
    ) -> tuple[_ScenePack, mx.array, tuple[int, ...]]:
        """Encode scenes and assemble the padded backbone input in one gather."""
        layouts = [item.encoding for item in prepared]
        encoded_entities, key_starts = self.scene_encoder.encode_raw(layouts, entities)
        slot_count = self.history.slots
        readout_offset = 1
        entity_offset = readout_offset + len(prepared) * slot_count
        summary_index = np.array([0], dtype=np.int32)
        gather_parts: list[NDArray[np.int32]] = []
        starts = [0]
        for i, layout in enumerate(layouts):
            gather_parts.append(summary_index)
            r_start = readout_offset + i * slot_count
            gather_parts.append(np.arange(r_start, r_start + slot_count, dtype=np.int32))
            e_start = entity_offset + key_starts[i]
            if layout.output_rows is None:
                e_len = key_starts[i + 1] - key_starts[i]
                gather_parts.append(np.arange(e_start, e_start + e_len, dtype=np.int32))
                scene_len = 1 + slot_count + e_len
            else:
                out_rows = np.asarray(layout.output_rows, dtype=np.int32)
                gather_parts.append(out_rows + e_start)
                scene_len = 1 + slot_count + out_rows.size
            starts.append(starts[-1] + scene_len)

        packed = mx.concatenate((
            self.scene_summary.astype(mx.float32),
            packed_readouts.astype(mx.float32),
            encoded_entities.astype(mx.float32),
        ))[mx.array(np.concatenate(gather_parts))]
        rows = starts[-1]
        capacity = _scene_capacity(rows)
        segments = 1 << (len(prepared) - 1).bit_length()
        offsets = mx.array(np.asarray((*starts, *((rows,) * (segments - len(prepared)))), dtype=np.int32))
        return _ScenePack(pad_tokens(packed, capacity), tuple(starts), offsets), encoded_entities, key_starts

    def _scene_forward_packed(
        self, weights: PackedStackParameters, pack: _ScenePack, *, count: int, online: bool,
    ) -> mx.array:
        program = self._scene_programs
        attention = program.attention_for(pack.starts)
        if online:
            capacity = len(pack.tokens)
            program.online_buckets[f"rows={capacity},segments={count}"] += 1
            forward = program.lookup(capacity, pack.offsets.size - 1, attention)
            output = forward(pack.tokens, pack.offsets, weights)
        else:
            output = program.run(pack.tokens, pack.offsets, weights, attention)
        return output[:pack.starts[-1]]

    def _successor_pack_packed(
        self,
        base: mx.array,
        actor_starts: tuple[int, ...],
        actor_indices: Sequence[int],
        successor_indices: Sequence[int],
        prepared: dict[int, PreparedRecipeDecision],
        metadata: Sequence[_StepMetadata],
    ) -> _ScenePack:
        """Vectorized packing of action-conditioned successor scenes using a single pool gather."""
        actor_pos = {idx: pos for pos, idx in enumerate(actor_indices)}
        entity_offset = self._entity_offset
        width = self.entities.width

        op_ids: list[int] = []
        row_roles: list[int] = []
        row_base_idx: list[int] = []
        scalar_roles: list[int] = []
        scalar_vals: list[float] = []
        cat_roles: list[int] = []
        cat_ids: list[int] = []
        ctrl_ids: list[int] = []
        pick_base_idx: list[int] = []
        pick_ordered_pos: list[int] = []  # -1 if unordered, >=0 if ordered
        max_ordered = 0

        # Record per-decision token layout as (kind_code, local_index) before resolving pool offsets.
        # kind_code: 0=base_range(lo, hi), 1=op, 2=row_op, 3=scalar_op, 4=cat_op, 5=ctrl, 6=pick
        per_dec_specs: list[tuple[int, int, list[tuple[int, int]]]] = []
        succ_starts = [0]
        total_rows = 0

        for idx in successor_indices:
            pos = actor_pos[idx]
            lo, hi = actor_starts[pos], actor_starts[pos + 1]
            item = prepared[idx]
            step = metadata[idx][0]
            ordinal = step.command_ordinal
            selection = step.selection
            routes = item.decision.routes
            assert routes is not None
            action = routes.actions[ordinal] if ordinal < len(routes.actions) else None

            extras: list[tuple[int, int]] = []
            op_id = len(self._operation_ids) if action is None else self._operation_ids[action.operation]
            extras.append((1, len(op_ids)))
            op_ids.append(op_id)

            if action is not None:
                for operand in action.operands:
                    if operand.role == "target_preview":
                        continue
                    role_id = self._role_ids[operand.role]
                    if operand.kind == "row":
                        scene_pos = item.scene.row_position(int(operand.value))
                        assert scene_pos >= 0
                        extras.append((2, len(row_roles)))
                        row_roles.append(role_id)
                        row_base_idx.append(lo + entity_offset + scene_pos)
                    elif operand.kind == "scalar":
                        extras.append((3, len(scalar_roles)))
                        scalar_roles.append(role_id)
                        scalar_vals.append(float(int(operand.value)))
                    else:
                        extras.append((4, len(cat_roles)))
                        cat_roles.append(role_id)
                        cat_ids.append(self._category_ids[str(operand.value)])

            choice = item.choices[ordinal]
            if choice is not None:
                extras.append((5, len(ctrl_ids)))
                ctrl_ids.append(_CANCEL if selection is None else _SUBMIT)
                if selection:
                    if choice.ordered and len(selection) > max_ordered:
                        max_ordered = len(selection)
                    for sel_pos, pick in enumerate(selection):
                        scene_pos = item.scene.row_position(choice.rows[pick])
                        assert scene_pos >= 0
                        extras.append((6, len(pick_base_idx)))
                        pick_base_idx.append(lo + entity_offset + scene_pos)
                        pick_ordered_pos.append(sel_pos if choice.ordered else -1)

            per_dec_specs.append((lo, hi, extras))
            total_rows += (hi - lo) + len(extras)
            succ_starts.append(total_rows)

        base_fp32 = base.astype(mx.float32)
        role_w = self.role_embeddings.weight.astype(mx.float32)
        controls_w = self.controls.weight.astype(mx.float32)

        pool_parts: list[mx.array] = [base_fp32]
        pool_offsets: dict[int, int] = {0: 0}
        cursor = len(base_fp32)

        if op_ids:
            pool_offsets[1] = cursor
            op_vecs = self._operation_table()[mx.array(np.asarray(op_ids, dtype=np.int32))].astype(mx.float32)
            pool_parts.append(op_vecs)
            cursor += len(op_ids)
        if row_roles:
            pool_offsets[2] = cursor
            row_vecs = mx.tanh(
                role_w[mx.array(np.asarray(row_roles, dtype=np.int32))]
                + base_fp32[mx.array(np.asarray(row_base_idx, dtype=np.int32))]
            )
            pool_parts.append(row_vecs)
            cursor += len(row_roles)
        if scalar_roles:
            pool_offsets[3] = cursor
            sc_vecs = mx.tanh(
                role_w[mx.array(np.asarray(scalar_roles, dtype=np.int32))]
                + mx.array(np.asarray(scalar_vals, dtype=np.float32))[:, None] * self.scalar_weight.astype(mx.float32)
            )
            pool_parts.append(sc_vecs)
            cursor += len(scalar_roles)
        if cat_roles:
            pool_offsets[4] = cursor
            cat_w = self.category_embeddings.weight.astype(mx.float32)
            cat_vecs = mx.tanh(
                role_w[mx.array(np.asarray(cat_roles, dtype=np.int32))]
                + cat_w[mx.array(np.asarray(cat_ids, dtype=np.int32))]
            )
            pool_parts.append(cat_vecs)
            cursor += len(cat_roles)
        if ctrl_ids:
            pool_offsets[5] = cursor
            pool_parts.append(controls_w[mx.array(np.asarray(ctrl_ids, dtype=np.int32))])
            cursor += len(ctrl_ids)
        if pick_base_idx:
            pool_offsets[6] = cursor
            pick_vecs = base_fp32[mx.array(np.asarray(pick_base_idx, dtype=np.int32))] + controls_w[_ADD_TARGET]
            if max_ordered:
                pos_table = mx.concatenate((
                    mx.zeros((1, width), dtype=mx.float32),
                    sinusoidal_positions(max_ordered, width, mx.float32) * self.position_weight.astype(mx.float32),
                ))
                pos_idx = np.asarray([p + 1 for p in pick_ordered_pos], dtype=np.int32)
                pick_vecs = pick_vecs + pos_table[mx.array(pos_idx)]
            pool_parts.append(pick_vecs)
            cursor += len(pick_base_idx)

        zero_idx = cursor
        pool_parts.append(mx.zeros((1, width), dtype=mx.float32))
        pool = mx.concatenate(pool_parts)

        capacity = _scene_capacity(total_rows)
        gather = np.full(capacity, zero_idx, dtype=np.int32)
        out_cursor = 0
        for lo, hi, extras in per_dec_specs:
            n_base = hi - lo
            gather[out_cursor:out_cursor + n_base] = np.arange(lo, hi, dtype=np.int32)
            out_cursor += n_base
            for kind_code, local_i in extras:
                gather[out_cursor] = pool_offsets[kind_code] + local_i
                out_cursor += 1

        packed_tokens = pool[mx.array(gather)]
        count = len(successor_indices)
        segments = 1 << (count - 1).bit_length()
        offsets = mx.array(np.asarray((*succ_starts, *((total_rows,) * (segments - count))), dtype=np.int32))
        return _ScenePack(packed_tokens, tuple(succ_starts), offsets)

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

    def _successor_readout(
        self, weights: PackedStackParameters, tokens: Sequence[mx.array], rows: Sequence[tuple[int, ...]],
    ) -> list[mx.array]:
        projected, starts = self._successor_readout_packed(weights, self._scene_pack(tokens), rows)
        return split_packed_rows(projected, starts)

    def _read_training_decisions(
        self, items: Sequence[PreparedRecipeDecision], *, packed_keys: mx.array,
        key_spans: Sequence[tuple[int, int]], packed_output: mx.array,
        output_spans: Sequence[tuple[int, int]], histories: Sequence[CausalCache | None] | None = None,
        compute_entropy: bool = False,
    ) -> tuple[RecipePolicyDecision, ...]:
        if not items:
            return ()
        context_packed = self.scene.final_norm(packed_output).astype(mx.float32)
        entity_offset = self._entity_offset
        root_starts = [0]
        root_owners: list[int] = []
        operation_ids: list[int] = []
        row, preview, scalar, category, position = (_TrainingOperands() for _ in range(5))
        output_starts = [span[0] for span in output_spans]
        for i, (item, (key_start, _), out_start) in enumerate(zip(items, key_spans, output_starts, strict=True)):
            actions = item.actions
            root_start = root_starts[-1]
            root_starts.append(root_start + len(actions.operations))
            root_owners.extend(repeat(i, len(actions.operations)))
            operation_ids.extend(actions.operations)
            row.append(actions.row, root_start, out_start + entity_offset)
            preview.append(actions.preview, root_start, key_start)
            scalar.append(actions.scalar, root_start)
            category.append(actions.category, root_start)
            position.append(actions.position, root_start)

        summaries = context_packed[mx.array(np.asarray(output_starts, dtype=np.int32))]
        owners = mx.array(np.asarray(root_owners, dtype=np.int32))
        action_vecs = self._operation_table()[mx.array(np.asarray(operation_ids, dtype=np.int32))].astype(mx.float32)
        for kind, route, source in (
            ("row", row, context_packed),
            ("preview", preview, packed_keys),
            ("scalar", scalar, context_packed),
            ("category", category, context_packed),
            ("position", position, context_packed),
        ):
            if route.owners:
                tokens = self._operand_tokens(kind, route.roles, route.values, source)
                action_vecs = action_vecs.at[mx.array(np.asarray(route.owners, dtype=np.int32))].add(tokens)

        pair = mx.concatenate((action_vecs, summaries[owners]), axis=-1)
        scores = _apply_logit_softcap(
            _swiglu_pair_score(self.action_scorer_in, self.action_scorer_out, pair), self.logit_softcap,
        )
        packed_log_probs = _root_segment_log_softmax(scores, owners, len(items))
        packed_entropies: mx.array | None = None
        if compute_entropy:
            root_probs = mx.exp(packed_log_probs)
            neg_p_lp = -mx.where(root_probs > 0, root_probs * packed_log_probs, mx.array(0.0, dtype=mx.float32))
            packed_entropies = mx.zeros((len(items),), dtype=mx.float32).at[owners].add(neg_p_lp)
        if histories is None:
            return tuple(
                RecipePolicyDecision(
                    packed_log_probs, root_starts[i], root_starts[i + 1], item.choices, item, None,
                    packed_output, context_packed, out_start, out_stop, packed_keys, key_start, key_stop,
                    packed_entropies, i,
                )
                for i, (item, (out_start, out_stop), (key_start, key_stop)) in enumerate(
                    zip(items, output_spans, key_spans, strict=True),
                )
            )
        return tuple(
            RecipePolicyDecision(
                packed_log_probs, root_starts[i], root_starts[i + 1], item.choices, item, history,
                packed_output, context_packed, out_start, out_stop, packed_keys, key_start, key_stop,
                packed_entropies, i,
            )
            for i, (item, (out_start, out_stop), (key_start, key_stop), history) in enumerate(
                zip(items, output_spans, key_spans, histories, strict=True),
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
        packed_output = self._scene_forward_packed(self._scene_weights(), pack, count=len(prepared), online=True)
        output_spans = tuple(pairwise(pack.starts))
        key_spans = tuple(pairwise(key_starts))
        return self._read_training_decisions(
            prepared, packed_keys=encoded_entities, key_spans=key_spans,
            packed_output=packed_output, output_spans=output_spans, histories=histories,
        )

    def __call__(
        self, decision: DecisionRecipes | PreparedRecipeDecision, history: CausalCache | None = None,
    ) -> RecipePolicyDecision:
        item = self.prepare_decision(decision) if isinstance(decision, DecisionRecipes) else decision
        return self.decisions((item,), (history,))[0]

    def _bound_action_tokens(
        self, item: PreparedRecipeDecision, ordinal: int, context_or_base: mx.array, *,
        preview_keys: mx.array | None = None, scoring: bool = True,
    ) -> list[mx.array]:
        routes = item.decision.routes
        assert routes is not None
        action = routes.actions[ordinal] if ordinal < len(routes.actions) else None
        tokens = [
            self.controls.weight[0].astype(mx.float32) if action is None
            else self.operation_embeddings.weight[self._operation_ids[action.operation]].astype(mx.float32)
        ]
        entity_offset = self._entity_offset
        for operand in action.operands if action is not None else ():
            if not scoring and operand.role == "target_preview":
                continue
            if operand.kind == "row":
                native = int(operand.value)
                scene_pos = item.scene.row_position(native)
                if scene_pos >= 0:
                    value = context_or_base[entity_offset + scene_pos].astype(mx.float32)
                else:
                    assert preview_keys is not None
                    value = preview_keys[item.encoding.input_position(native)].astype(mx.float32)
            elif operand.kind == "scalar":
                value = float(int(operand.value)) * self.scalar_weight.astype(mx.float32)
            else:
                value = self.category_embeddings.weight[self._category_ids[str(operand.value)]].astype(mx.float32)
            tokens.append(mx.tanh(self.role_embeddings.weight[self._role_ids[operand.role]].astype(mx.float32) + value))
        return tokens

    def _choice_context(self, state: RecipePolicyDecision, ordinal: int) -> _ChoiceContext:
        cached = state.choice_contexts.get(ordinal)
        if cached is not None:
            return cached
        choice = state.choices[ordinal]
        assert choice is not None
        ctx = state.context_tokens.astype(mx.float32)
        summary = ctx[0]
        parent = mx.sum(
            mx.stack(self._bound_action_tokens(
                state.prepared, ordinal, ctx, preview_keys=state.entity_keys, scoring=True,
            )),
            axis=0,
        )
        context = (choice, state.prepared.scene, ctx, summary, parent)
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
            [_ADD_TARGET if isinstance(token, int) else _COMPLETION_CONTROLS[token] for token in legal],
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
                self.choice_scorer_in, self.choice_scorer_out, mx.concatenate((candidates, prefix_broadcast), axis=-1),
            ),
            self.logit_softcap,
        )
        return compiled_activations.log_softmax(scores)

    def prefix_distribution(
        self, state: RecipePolicyDecision, command_ordinal: int, picks: tuple[int, ...] = (),
        *, legal: tuple[RecipeChoiceToken, ...],
    ) -> tuple[tuple[RecipeChoiceToken, ...], mx.array]:
        if command_ordinal not in state.command_ordinals or state.choices[command_ordinal] is None:
            raise RecipeError("Recipe route has no choice prefix")
        if not legal:
            raise RecipeError("Published choice domain must contain a legal token")
        if len(legal) == 1:
            return legal, mx.zeros((1,))
        return legal, self._prefix_log_probs(self._choice_context(state, command_ordinal), picks, legal)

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

    def action_logp(
        self, state: RecipePolicyDecision, command_ordinal: int, selection: RecipeSelection = None,
        *, choice_prefixes: Sequence[ScoredChoicePrefix] = (),
    ) -> mx.array:
        return self.action_logp_and_entropy(
            state, command_ordinal, selection, choice_prefixes=choice_prefixes,
        )[0]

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
        buf = mx.concatenate((packed, mx.array([-float("inf")], dtype=mx.float32)))
        padded = buf[mx.array(gather)]
        cdf = mx.cumsum(mx.exp(padded), axis=-1)
        u = _vmap_uniform(mx.stack(keys))[:, None]
        hits = cdf > u
        raw_idx = mx.argmax(hits, axis=-1).astype(mx.int32)
        last_valid = mx.array(np.asarray(counts, dtype=np.int32) - 1)
        indices = mx.where(mx.any(hits, axis=-1), mx.minimum(raw_idx, last_valid), last_valid)
        logps = padded[mx.arange(n_items, dtype=mx.int32), indices]
        return indices, logps

    def sample_roots(
        self, states: Sequence[RecipePolicyDecision], keys: Sequence[mx.array],
    ) -> tuple[RecipePolicySample, ...]:
        if not states:
            return ()
        ordinals_arr, logps_arr = self.sample_roots_arrays(states, keys)
        mx.eval(ordinals_arr, logps_arr)
        ordinals = cast(list[int], ordinals_arr.tolist())
        return tuple(RecipePolicySample(ordinal, None, logps_arr[i]) for i, ordinal in enumerate(ordinals))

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

    def _successor_tokens(
        self, item: PreparedRecipeDecision, ordinal: int, selection: RecipeSelection, base: mx.array,
    ) -> mx.array:
        # Read all action operands strictly from `base` (A-L residual output) so 100% of
        # successor-to-trunk gradients pass through the `_pcgrad_split` boundary.
        extra = self._bound_action_tokens(item, ordinal, base, scoring=False)
        choice = item.choices[ordinal]
        if choice is not None:
            extra.append(self.controls.weight[_CANCEL if selection is None else _SUBMIT].astype(mx.float32))
            if selection:
                entity_offset = self._entity_offset
                positions = [entity_offset + item.scene.row_position(choice.rows[pick]) for pick in selection]
                picks = base[mx.array(positions, dtype=mx.int32)].astype(mx.float32) + self.controls.weight[_ADD_TARGET].astype(mx.float32)
                if choice.ordered:
                    picks = picks + sinusoidal_positions(len(selection), self.entities.width, mx.float32) * self.position_weight.astype(mx.float32)
                extra.extend(picks)
        return mx.concatenate((base.astype(mx.float32), mx.stack(extra)))

    def predict_next_rows(
        self, state: RecipePolicyDecision, command_ordinal: int, selection: RecipeSelection, before_rows: tuple[int, ...],
    ) -> mx.array:
        """Predict the normalized successor of a selection already accepted by the engine."""
        if any(not 0 <= row < state.prepared.decision.entities.row_count for row in before_rows):
            raise RecipeError("Successor prediction row is outside the prior decision")
        if command_ordinal not in state.command_ordinals:
            raise RecipeError("Recipe command is outside the decision routes")
        choice = state.choices[command_ordinal]
        if choice is None:
            if selection is not None:
                raise RecipeError("Finite recipe route does not accept a selection")
        elif selection is None:
            if not choice.cancelable:
                raise RecipeError("Recipe choice cannot be canceled")
        elif any(not 0 <= pick < len(choice.rows) for pick in selection):
            raise RecipeError("Selected target is outside the recipe choice")
        if not before_rows:
            return state.residuals[:0]
        inputs = self._successor_tokens(state.prepared, command_ordinal, selection, state.residuals)
        positions = tuple(state.prepared.scene.row_position(row) for row in before_rows)
        if min(positions) < 0:
            raise RecipeError("Successor prediction row is not a retained scene entity")
        output, = self._successor_readout(self._successor_weights(), (inputs,), (positions,))
        return output

    def _prepare_settled_vectors(self, steps: Sequence[RecipeStep]) -> _PreparedSettledVectors:
        groups = [group for step in steps for group in (step.history_before, step.history_after)]
        batch = self.entities.prepare_batch(groups)
        offsets = tuple(accumulate(batch.row_counts, initial=0))
        actions = [step.action for step in steps]
        routes = self._routes(actions, settled_rows=offsets[:-1:2])

        choice_owners: list[int] = []
        controls: list[int] = []
        picked_rows: list[int] = []
        pick_owners: list[int] = []
        ordered_positions: list[int] = []
        longest_ordered = 0
        for owner, (step, action, start) in enumerate(zip(steps, actions, offsets[:-1:2], strict=True)):
            step_routes = step.decision.routes
            assert step_routes is not None
            choice = step_routes.choice if action is None else action.choice
            if choice is None:
                continue
            choice_owners.append(owner)
            controls.append(_CANCEL if step.selection is None else _SUBMIT)
            count = step.history_picks
            first = start + step.history_operand_rows
            picked_rows.extend(range(first, first + count))
            pick_owners.extend(repeat(owner, count))
            if choice.ordered and choice.maximum > 1:
                ordered_positions.extend(range(1, count + 1))
                longest_ordered = max(longest_ordered, count)
            else:
                ordered_positions.extend(repeat(0, count))

        source_rows: list[int] = []
        source_slots: list[int] = []
        after_rows: list[int] = []
        after_slots: list[int] = []
        removed_slots: list[int] = []
        positions: list[tuple[int, int]] = []
        position_slots: list[int] = []
        boundaries = [0]
        for i, step in enumerate(steps):
            first, middle, end = offsets[2 * i:2 * i + 3]
            source = first + step.history_operand_rows + step.history_picks
            slot = boundaries[-1]
            source_rows.extend(range(source, middle))
            after_rows.extend(range(middle, end))
            if (observed := step.observed) is not None:
                old_end = slot + len(observed.before)
                new_end = old_end + len(observed.after)
                stop = new_end + len(step.targets.removed_rows)
                source_slots.extend(range(slot, old_end))
                source_slots.extend(range(new_end, stop))
                after_slots.extend(range(old_end, new_end))
                removed_slots.extend(range(new_end, stop))
                positions.extend((*observed.before_positions, *observed.after_positions))
                position_slots.extend(range(slot, new_end))
            else:
                stop = slot + len(step.targets)
                source_slots.extend(range(slot, stop))
                after_slots.extend(range(slot, slot + len(step.targets.before_rows)))
                removed_slots.extend(range(slot + len(step.targets.before_rows), stop))
            boundaries.append(stop)

        return _PreparedSettledVectors(
            batch=batch, offsets=offsets, routes=routes,
            choice_owners=mx.array(np.asarray(choice_owners, dtype=np.int32)) if choice_owners else None,
            controls=mx.array(np.asarray(controls, dtype=np.int32)) if choice_owners else None,
            picked_rows=mx.array(np.asarray(picked_rows, dtype=np.int32)) if picked_rows else None,
            pick_owners=mx.array(np.asarray(pick_owners, dtype=np.int32)) if picked_rows else None,
            ordered_positions=(mx.array(np.asarray(ordered_positions, dtype=np.int32))
                               if picked_rows and longest_ordered else None),
            longest_ordered=longest_ordered,
            pick_counts=(mx.array(np.fromiter((step.history_picks for step in steps), dtype=np.float32, count=len(steps)))[:, None]
                         if picked_rows else None),
            source_rows=mx.array(np.asarray(source_rows, dtype=np.int32)) if source_rows else None,
            source_slots=mx.array(np.asarray(source_slots, dtype=np.int32)) if source_rows else None,
            after_rows=mx.array(np.asarray(after_rows, dtype=np.int32)) if after_rows else None,
            after_slots=mx.array(np.asarray(after_slots, dtype=np.int32)) if after_rows else None,
            removed_slots=mx.array(np.asarray(removed_slots, dtype=np.int32)) if removed_slots else None,
            position_values=mx.log1p(mx.array(np.asarray(positions, dtype=np.float32))) if position_slots else None,
            position_slots=mx.array(np.asarray(position_slots, dtype=np.int32)) if position_slots else None,
            boundaries=tuple(boundaries),
        )

    def _encode_settled_vectors(self, prepared: _PreparedSettledVectors) -> mx.array:
        encoded = self.entities.encode_prepared(prepared.batch).astype(mx.float32)
        contexts = self._action_embeddings(prepared.routes, encoded)
        if prepared.picked_rows is not None:
            assert prepared.pick_owners is not None and prepared.pick_counts is not None
            picked = encoded[prepared.picked_rows] + self.controls.weight[_ADD_TARGET]
            if prepared.longest_ordered:
                assert prepared.ordered_positions is not None
                identity = mx.ones_like(picked[:1])
                weights = mx.concatenate((identity, _pick_positions(prepared.longest_ordered, picked)))
                picked = picked * weights[prepared.ordered_positions]
            selected = mx.zeros_like(contexts).at[prepared.pick_owners].add(picked)
            contexts = contexts + selected / mx.maximum(prepared.pick_counts, 1) + prepared.pick_counts * self.scalar_weight
        if prepared.choice_owners is not None:
            assert prepared.controls is not None
            contexts = contexts.at[prepared.choice_owners].add(self.controls(prepared.controls))

        changes = mx.zeros((prepared.boundaries[-1], self.entities.width))
        if prepared.source_rows is not None:
            assert prepared.source_slots is not None
            changes[prepared.source_slots] = self.history_before(encoded[prepared.source_rows])
        if prepared.after_rows is not None:
            assert prepared.after_slots is not None
            changes = changes.at[prepared.after_slots].add(self.history_after(encoded[prepared.after_rows]))
        if prepared.removed_slots is not None:
            changes = changes.at[prepared.removed_slots].add(self.history_after(self.removed))
        if prepared.position_slots is not None:
            assert prepared.position_values is not None
            block, row = prepared.position_values.T
            locations = block[:, None] * self.scalar_weight + row[:, None] * self.position_weight
            changes = changes.at[prepared.position_slots].add(locations)
        return self.history.encode_steps(contexts, mx.tanh(changes), prepared.boundaries)

    def _settled_vectors(self, steps: Sequence[RecipeStep]) -> mx.array:
        return self._encode_settled_vectors(self._prepare_settled_vectors(steps))

    def advance_history(self, history: CausalCache | None, step: RecipeStep) -> CausalCache:
        return self.history.extend_cache(history, (self._settled_vectors((step,))[0],))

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

    def commit_history(
        self, state: RecipePolicyDecision, command_ordinal: int, selection: RecipeSelection, targets: RecipeTargets,
        after: DecisionRecipes | None = None,
    ) -> CausalCache:
        return self.advance_history(state.history, RecipeStep(state.prepared.decision, command_ordinal, selection,
                                                             targets, state.prepared, after))

    def training_parameter_groups(self, params: _ParameterTree) -> TrainingParameterGroups:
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

        return TrainingParameterGroups(
            actor=select(actor), critic=select(critic), joint=select(actor | critic), history=select(history),
        )

    def prepare_history_batch(self, episodes: Sequence[tuple[Sequence[RecipeStep], int]]) -> _PreparedHistoryBatch:
        lengths = tuple(length for _, length in episodes)
        steps = [step for episode, length in episodes for step in episode[:length]]
        return _PreparedHistoryBatch(lengths, self._prepare_settled_vectors(steps) if steps else None)

    def encode_prepared_history(self, prepared: _PreparedHistoryBatch) -> list[mx.array]:
        if prepared.settled is None:
            return [self.history.empty_history(mx.float32)[None] for _ in prepared.lengths]
        vectors = self._encode_settled_vectors(prepared.settled)
        starts = tuple(accumulate(prepared.lengths, initial=0))
        return self.history.read_packed(split_packed_rows(vectors, starts))

    def training_history_readouts(self, episodes: Sequence[tuple[Sequence[RecipeStep], int]]) -> list[mx.array]:
        return self.encode_prepared_history(self.prepare_history_batch(episodes))

    def training_losses(
        self, steps: Sequence[RecipeStep], *, positions: Sequence[int],
        include_policy: Sequence[bool], include_difference: bool,
    ) -> _Losses:
        return self.training_batch_losses(((steps, tuple(positions), tuple(include_policy), include_difference),))[0]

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
                return (first if len(supplied) == 1 else mx.concatenate(supplied)).reshape(-1, width)
            return mx.concatenate(supplied)
        histories = self.training_history_readouts([(steps, max(positions)) for steps, positions, _, _ in requests])
        selected = [readout[mx.array(np.asarray(positions, dtype=np.int32))]
                    for readout, (_, positions, _, _) in zip(histories, requests, strict=True)]
        if not selected:
            return mx.zeros((0, width), dtype=mx.float32)
        return (selected[0] if len(selected) == 1 else mx.concatenate(selected)).reshape(-1, width)

    def _training_plan(
        self, requests: Sequence[TrainingLossRequest[RecipeStep]],
        critic_inputs: Sequence[CriticInputs | None] | None,
    ) -> list[_StepMetadata]:
        requested = (
            (steps[pos], policy, difference and steps[pos].has_visible_targets)
            for steps, positions, flags, difference in requests for pos, policy in zip(positions, flags, strict=True)
        )
        if critic_inputs is None:
            return [(*row, None) for row in requested]
        return [(*row, private) for row, private in zip(requested, critic_inputs, strict=True)]

    @contextmanager
    def detached_successor_targets(self, requests: Sequence[TrainingLossRequest[RecipeStep]]) -> Iterator[None]:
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

    def training_batch_losses(
        self, requests: Sequence[TrainingLossRequest[RecipeStep]], *, readout_rows: Sequence[mx.array] | None = None,
        pcgrad_cap: mx.array | None = None, pcgrad_stats: mx.array | None = None,
    ) -> list[_Losses]:
        return self._training_batch(
            requests, readout_rows=readout_rows, critic_inputs=None,
            pcgrad_cap=pcgrad_cap, pcgrad_stats=pcgrad_stats,
        )[0]

    def training_batch_critic_losses(
        self, requests: Sequence[TrainingLossRequest[RecipeStep]], *, readout_rows: Sequence[mx.array],
        critic_inputs: Sequence[CriticInputs | None],
        pcgrad_cap: mx.array | None = None, pcgrad_stats: mx.array | None = None,
    ) -> tuple[list[_Losses], list[mx.array | None]]:
        """Return policy/successor losses and two-value Critic rows for decisions with private input."""
        return self._training_batch(
            requests, readout_rows=readout_rows, critic_inputs=critic_inputs,
            pcgrad_cap=pcgrad_cap, pcgrad_stats=pcgrad_stats,
        )

    def _successor_targets_packed(self, steps: Sequence[RecipeStep]) -> tuple[mx.array, tuple[int, ...]]:
        teacher = self._scene_teacher or self._live_teacher()
        width = self.entities.width
        real = [(i, step.target_recipes, step.target_encoding) for i, step in enumerate(steps)
                if step.target_recipes is not None and step.target_encoding is not None]
        synthetic = [(i, step.target_recipes) for i, step in enumerate(steps)
                     if step.after is None and step.target_recipes is not None and step.visible_target_rows]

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
            synthetic_offset = real_entity_offset + len(entities)
        else:
            synthetic_offset = 1

        synthetic_starts: dict[int, int] = {}
        if synthetic:
            batch = teacher.entities.prepare_batch([after for _, after in synthetic])
            encoded = teacher.entities.encode_prepared(batch).astype(mx.float32)
            source_parts.append(encoded)
            cursor = synthetic_offset
            for (i, _), row_count in zip(synthetic, batch.row_counts, strict=True):
                synthetic_starts[i] = cursor
                cursor += row_count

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
            elif i in synthetic_starts:
                s_base = synthetic_starts[i]
                if native:
                    gather_parts.append(np.arange(s_base, s_base + native, dtype=np.int32))
                if removed:
                    gather_parts.append(np.zeros(removed, dtype=np.int32))
            else:
                if removed:
                    gather_parts.append(np.zeros(removed, dtype=np.int32))
            bounds.append(bounds[-1] + native + removed)

        if not gather_parts:
            return mx.zeros((0, width), dtype=mx.float32), tuple(bounds)
        gathered = mx.concatenate(source_parts)[mx.array(np.concatenate(gather_parts))]
        packed = mx.stop_gradient(_unit_rms_norm(gathered))
        return packed, tuple(bounds)

    def _successor_targets(self, steps: Sequence[RecipeStep]) -> list[mx.array]:
        packed, bounds = self._successor_targets_packed(steps)
        return split_packed_rows(packed, bounds)

    def _critic_forward(
        self, steps: Sequence[RecipeStep], critic_inputs: Sequence[CriticInputs], packed_readouts: mx.array,
        *, reused_prepared: dict[int, PreparedRecipeDecision] | None = None,
        reused_encoded: mx.array | None = None, reused_starts: Sequence[int] | None = None,
        reused_order: Sequence[int] | None = None, step_indices: Sequence[int] | None = None,
    ) -> mx.array:
        """Feed Critic the visible relation-encoded scene tokens (stop_gradient on scene_encoder) + privileged anchors."""
        assert self.critic is not None
        reused_map: dict[int, int] = {}
        if reused_order is not None and reused_encoded is not None and reused_starts is not None:
            reused_map = {step_idx: pos for pos, step_idx in enumerate(reused_order)}

        scenes: list[SceneLayout] = []
        encodings: list[SceneEncoding] = []
        missing_indices: list[int] = []
        missing_batches: list[PreparedRecipeBatch] = []
        for local_i, step in enumerate(steps):
            global_i = step_indices[local_i] if step_indices is not None else local_i
            if reused_prepared is not None and global_i in reused_prepared:
                item = reused_prepared[global_i]
                scenes.append(item.scene)
                encodings.append(item.encoding)
            else:
                sc = step.scene
                enc = step.encoding
                scenes.append(sc)
                encodings.append(enc)
            if global_i not in reused_map:
                missing_indices.append(local_i)
                if reused_prepared is not None and global_i in reused_prepared:
                    missing_batches.append(reused_prepared[global_i].entities)
                else:
                    missing_batches.append(
                        step.prepared.entities if step.prepared is not None
                        else self.entities.prepare_batch((scene_recipe_rows(step.decision.entities, encodings[-1]),))
                    )

        missing_encoded: mx.array | None = None
        missing_starts: tuple[int, ...] = (0,)
        missing_pos: dict[int, int] = {}
        if missing_indices:
            raw_missing = self.entities.encode_packed_batches(missing_batches)
            missing_layouts = [encodings[i] for i in missing_indices]
            missing_encoded, missing_starts = self.scene_encoder.encode_raw(missing_layouts, raw_missing)
            missing_pos = {local_i: pos for pos, local_i in enumerate(missing_indices)}

        # Assemble visible scene tokens across all critic decisions via a single gather + stop_gradient.
        pool_parts: list[mx.array] = []
        reused_pool_offset = 0
        missing_pool_offset = 0
        if reused_encoded is not None and len(reused_encoded):
            pool_parts.append(reused_encoded)
            missing_pool_offset = len(reused_encoded)
        if missing_encoded is not None and len(missing_encoded):
            pool_parts.append(missing_encoded)

        gather_parts: list[NDArray[np.int32]] = []
        visible_starts = [0]
        for local_i in range(len(steps)):
            global_i = step_indices[local_i] if step_indices is not None else local_i
            enc = encodings[local_i]
            if global_i in reused_map:
                assert reused_starts is not None
                pos = reused_map[global_i]
                base = reused_pool_offset + reused_starts[pos]
                count = reused_starts[pos + 1] - reused_starts[pos]
            else:
                pos = missing_pos[local_i]
                base = missing_pool_offset + missing_starts[pos]
                count = missing_starts[pos + 1] - missing_starts[pos]
            if enc.output_rows is None:
                gather_parts.append(np.arange(base, base + count, dtype=np.int32))
                visible_starts.append(visible_starts[-1] + count)
            else:
                gather_parts.append(np.asarray(enc.output_rows, dtype=np.int32) + base)
                visible_starts.append(visible_starts[-1] + len(enc.output_rows))

        if gather_parts and pool_parts:
            pool = pool_parts[0] if len(pool_parts) == 1 else mx.concatenate(pool_parts)
            packed_visible = mx.stop_gradient(pool[mx.array(np.concatenate(gather_parts))])
        else:
            packed_visible = mx.zeros((0, self.entities.width), dtype=mx.float32)

        # Build enemy and unknown-room anchors.
        enemy_anchor_indices: list[int] = []
        room_vis_slots: list[tuple[int, int]] = []  # (anchor_out_pos, visible_index)
        room_hidden_by_dec: list[tuple[int, tuple[int, ...]]] = []  # (local_decision_i, native_rows)
        room_hidden_out_pos: list[int] = []
        total_room_records = 0

        for local_i, (step, entry, sc) in enumerate(zip(steps, critic_inputs, scenes, strict=True)):
            vis_base = visible_starts[local_i]
            enemy_off = 0
            map_off = 0
            off = 0
            for name, cnt in step.decision.sections:
                if name == "enemies":
                    enemy_off = off
                elif name == "map_nodes":
                    map_off = off
                off += cnt
            if entry.enemy_moves is not None and entry.enemy_moves.enemy_row.size:
                for local_row in entry.enemy_moves.enemy_row.tolist():
                    pos = sc.row_position(enemy_off + int(local_row))
                    assert pos >= 0
                    enemy_anchor_indices.append(vis_base + pos)
            if entry.unknown_rooms is not None and entry.unknown_rooms.map_node_row.size:
                dec_hidden_rows: list[int] = []
                for local_row in entry.unknown_rooms.map_node_row.tolist():
                    native_row = map_off + int(local_row)
                    pos = sc.row_position(native_row)
                    if pos >= 0:
                        room_vis_slots.append((total_room_records, vis_base + pos))
                    else:
                        dec_hidden_rows.append(native_row)
                        room_hidden_out_pos.append(total_room_records)
                    total_room_records += 1
                if dec_hidden_rows:
                    room_hidden_by_dec.append((local_i, tuple(dec_hidden_rows)))

        packed_enemy_anchors = (
            packed_visible[mx.array(np.asarray(enemy_anchor_indices, dtype=np.int32))]
            if enemy_anchor_indices else None
        )

        packed_room_anchors: mx.array | None = None
        if total_room_records:
            if not room_hidden_by_dec:
                vis_idx = np.asarray([vis_i for _, vis_i in room_vis_slots], dtype=np.int32)
                packed_room_anchors = packed_visible[mx.array(vis_idx)]
            else:
                # Batch hidden `?` map node lookups once per decision via EntityRecipeEncoder (stop_gradient).
                hidden_groups = [
                    selected_rows(steps[dec_i].decision.entities, native_rows)
                    for dec_i, native_rows in room_hidden_by_dec
                ]
                hidden_vecs = mx.stop_gradient(
                    self.entities.encode_prepared(self.entities.prepare_batch(hidden_groups)).astype(mx.float32)
                )
                if not room_vis_slots:
                    packed_room_anchors = hidden_vecs
                else:
                    vis_out = np.asarray([out_i for out_i, _ in room_vis_slots], dtype=np.int32)
                    vis_src = np.asarray([vis_i for _, vis_i in room_vis_slots], dtype=np.int32)
                    hid_out = np.asarray(room_hidden_out_pos, dtype=np.int32)
                    combined = mx.zeros((total_room_records, self.entities.width), dtype=mx.float32)
                    combined = combined.at[mx.array(vis_out)].add(packed_visible[mx.array(vis_src)].astype(mx.float32))
                    combined = combined.at[mx.array(hid_out)].add(hidden_vecs)
                    packed_room_anchors = mx.stop_gradient(combined)

        return self.critic.forward_packed(
            packed_visible, visible_starts, packed_enemy_anchors, packed_room_anchors,
            packed_readouts, self.history.slots, critic_inputs, self.entities.embedding,
        )

    def _training_batch(
        self, requests: Sequence[TrainingLossRequest[RecipeStep]], *, readout_rows: Sequence[mx.array] | None,
        critic_inputs: Sequence[CriticInputs | None] | None,
        pcgrad_cap: mx.array | None = None, pcgrad_stats: mx.array | None = None,
    ) -> tuple[list[_Losses], list[mx.array | None]]:
        metadata = self._training_plan(requests, critic_inputs)
        packed_readouts = self._packed_training_readouts(requests, readout_rows)
        slot_count = self.history.slots
        actor = [i for i, (_, policy, difference, _) in enumerate(metadata) if policy or difference]
        private_indices = [i for i, (_, _, _, private) in enumerate(metadata) if private is not None]
        prepared: dict[int, PreparedRecipeDecision] = {}
        for i in actor:
            step = metadata[i][0]
            prepared[i] = step.prepared or self.prepare_decision(step.decision, layout=step.scene, encoding=step.encoding)
        actor_items = tuple(prepared.values())
        successor = [i for i in actor if metadata[i][2]]
        policy_states: tuple[RecipePolicyDecision, ...] = ()
        succ_projected: mx.array | None = None
        succ_row_starts: tuple[int, ...] = (0,)
        encoded_entities: mx.array | None = None
        enc_key_starts: tuple[int, ...] = (0,)

        if actor:
            weights = self._scene_weights()
            actor_entities = self._encoded_entities(actor_items)
            if len(actor) == len(metadata):
                actor_readouts = packed_readouts
            else:
                actor_r_idx = (np.asarray(actor, dtype=np.int32)[:, None] * slot_count
                               + np.arange(slot_count, dtype=np.int32)[None, :]).reshape(-1)
                actor_readouts = packed_readouts[mx.array(actor_r_idx)]
            pack, encoded_entities, enc_key_starts = self._scene_pack_encoded(actor_items, actor_entities, actor_readouts)
            packed_output = self._scene_forward_packed(weights, pack, count=len(actor), online=False)

            if successor and pcgrad_cap is not None and pcgrad_stats is not None:
                split = _pcgrad_split(packed_output, pcgrad_cap, pcgrad_stats)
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
                    output_spans.append((pack.starts[pos], pack.starts[pos + 1]))
            policy_states = self._read_training_decisions(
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
                    successor_packed_output, pack.starts, actor, successor, prepared, metadata,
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
        for i, (step, policy, difference, _) in enumerate(metadata):
            probability = None
            entropy = None
            loss = None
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
        if not private_indices:
            return result, []
        assert self.critic is not None
        if len(private_indices) == len(metadata):
            private_readouts = packed_readouts
        else:
            priv_r_idx = (np.asarray(private_indices, dtype=np.int32)[:, None] * slot_count
                          + np.arange(slot_count, dtype=np.int32)[None, :]).reshape(-1)
            private_readouts = packed_readouts[mx.array(priv_r_idx)]
        private_steps = [metadata[i][0] for i in private_indices]
        private_inputs = [cast(CriticInputs, metadata[i][3]) for i in private_indices]
        values = iter(self._critic_forward(
            private_steps, private_inputs, private_readouts,
            reused_prepared=prepared, reused_encoded=encoded_entities,
            reused_starts=enc_key_starts, reused_order=actor, step_indices=private_indices,
        ))
        return result, [next(values) if private is not None else None for _, _, _, private in metadata]

    def training_critic_values(
        self, requests: Sequence[TrainingLossRequest[RecipeStep]], *, readout_rows: Sequence[mx.array],
        critic_inputs: Sequence[CriticInputs],
    ) -> mx.array:
        """Return an [N, bins] matrix of FP32 HL-Gauss remaining-progress logits."""
        assert self.critic is not None
        steps = [steps[position] for steps, positions, _, _ in requests for position in positions]
        packed_histories = self._packed_training_readouts(requests, readout_rows)
        return self._critic_forward(steps, critic_inputs, packed_histories)

    def training_memory(self, active_bytes: int, gradient_bytes: int) -> RecipeTrainingMemory:
        history = self.history
        layer = self.scene.blocks[0]
        heads = layer.self_attention.num_heads
        scene_hidden = layer.feed_forward_out.weight.shape[1]
        critic = self._critic_configuration
        cuda = cuda_active()
        return RecipeTrainingMemory(
            active_bytes=active_bytes, gradient_bytes=gradient_bytes, width=self.entities.width,
            heads=heads, scene_layers=len(self._scene_programs.order),
            successor_layers=len(self._successor_programs.order),
            scene_hidden=scene_hidden, scene_compute_bytes=self.entities.compute_dtype.size,
            history_slots=history.slots, history_layers=len(history.mingru.layers),
            history_pool_pads_keys=packed_scene_readout_uses_padding(history.slots),
            critic_width=self.entities.width if critic is not None else 0,
            critic_heads=heads if critic is not None else 0,
            critic_layers=critic.layers if critic is not None else 0,
            critic_feed_forward=scene_hidden if critic is not None else 0,
            critic_readout=((critic.readout_hidden_width or scene_hidden) * critic.readout_layers
                            if critic is not None else 0),
            history_width=history.width, history_heads=history.pooling_attention.num_heads,
            embedding_width=self.entities.embedding_width,
            cuda_attention=cuda, cuda_recipe_embedding=cuda,
        )

    def training_memory_work(
        self, steps: Sequence[RecipeStep], *, include_policy: Sequence[bool], include_difference: Sequence[bool],
        include_critic: Sequence[bool] | None = None,
    ) -> tuple[RecipeDecisionWork, ...]:
        work = []
        critic = repeat(False, len(steps)) if include_critic is None else include_critic
        cuda = cuda_active()
        for step, policy, difference, joint_critic in zip(steps, include_policy, include_difference, critic, strict=True):
            history_rows = step.history_before.row_count + step.history_after.row_count + 1
            observed = step.observed
            pool_rows = (1 + len(step.targets) if observed is None else
                         1 + len(observed.before) + len(observed.after) + len(step.targets.removed_rows))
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
            history_recipe_terms = scene_recipe_terms = teacher_recipe_terms = public_recipe_terms = 0
            if cuda:
                history_recipe_terms = _recipe_term_count(step.history_before) + _recipe_term_count(step.history_after)
                public_recipe_terms = _recipe_term_count(step.decision.entities)
                if active_scene or joint_critic:
                    scene_recipe_terms = (
                        step.prepared.entities.indices.size if step.prepared is not None else public_recipe_terms
                    ) + encoding.message_count
                if difference:
                    targets = step.target_recipes if step.target_recipes is not None else step.targets.sparse_after
                    teacher_recipe_terms = _recipe_term_count(targets) + (teacher.message_count if teacher else 0)
            work.append(RecipeDecisionWork(
                history_rows, pool_rows, base, ((base + 31) // 32 * 32) ** 2, auxiliary,
                successor_rows=successor, successor_pairs=((successor + 31) // 32 * 32) ** 2,
                public_rows=scene.token_count,
                successor_readout_rows=len(step.visible_before_rows) + len(step.visible_removed_rows) if difference else 0,
                teacher_rows=teacher.row_count if teacher is not None else 0,
                teacher_auxiliary_rows=teacher.message_count if teacher is not None else 0,
                root_score_bytes=root_score_bytes,
                history_recipe_terms=history_recipe_terms, scene_recipe_terms=scene_recipe_terms,
                teacher_recipe_terms=teacher_recipe_terms, public_recipe_terms=public_recipe_terms,
            ))
        return tuple(work)
