"""Shared scene Transformer, complete legal actions, and causal recipe training."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import accumulate, groupby, repeat
from math import log1p, sqrt
from typing import cast

import mlx.core as mx
from mlx import nn
from mlx.utils import tree_flatten

from autospire.config import (
    DEFAULT_SCENE_COMPRESSION,
    CriticConfig,
    EmbeddingNormalization,
    Precision,
    SceneCompressionConfig,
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
    TransformerStack,
    compiled_activations,
    packed_readout_rows,
    packed_stack,
    pad_tokens,
    sinusoidal_positions,
)
from .recipe_batching import RecipeDecisionWork, RecipeTrainingMemory
from .recipe_batching import scene_capacity as _scene_capacity
from .recipe_embedding import (
    EntityRecipeEncoder,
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
)
from .scene_encoder import EncodedScenes, SceneEncoder
from .scene_layout import (
    PILE_QUERIES,
    CompressionWork,
    SceneEncoding,
    SceneLayout,
    scene_layout,
)

__all__ = [
    "PreparedRecipeDecision", "RecipePolicy", "RecipePolicyDecision", "RecipePolicySample", "RecipePrefixRequest", "RecipeSelection",
    "RecipeStep", "RecipeTargets", "forced_recipe_action",
]

_CANCEL, _SUBMIT, _ADD_TARGET = 1, 2, 3
_COMPLETION_CONTROLS = {"cancel": _CANCEL, "submit": _SUBMIT}

type _Losses = tuple[list[mx.array | None], list[mx.array | None]]
type _SceneFunction = Callable[[mx.array, mx.array, PackedStackParameters], mx.array]

type _StepMetadata = tuple[RecipeStep, bool, bool, CriticInputs | None]
type _DecisionReadout = tuple[PreparedRecipeDecision, mx.array, mx.array]
type _CriticScene = tuple[DecisionRecipes, mx.array, mx.array, CriticInputs]
type _ChoiceContext = tuple[RecipeChoice, SceneEncoding, mx.array, mx.array, mx.array]
type RecipePrefixRequest = tuple[RecipePolicyDecision, int, tuple[int, ...], tuple[RecipeChoiceToken, ...], mx.array]


def _recipe_term_count(rows: RecipeRowGroup) -> int:
    return sum(part.indices.size for part in rows.parts)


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
class RecipePolicyDecision:
    root_log_probs: mx.array
    choices: tuple[RecipeChoice | None, ...]
    prepared: PreparedRecipeDecision
    history: CausalCache | None
    residuals: mx.array
    query_outputs: mx.array
    entity_keys: mx.array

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
    queries: list[int] = field(default_factory=list)

    def append(
        self, route: OperandRoutes, root_start: int, query_start: int, role_queries: tuple[int, ...],
        value_start: int = 0,
    ) -> None:
        self.owners.extend(root_start + owner for owner in route.owners)
        self.roles.extend(route.roles)
        self.values.extend(value_start + value for value in route.values)
        self.queries.extend(query_start + role_queries[role] for role in route.roles)


def _root_segment_log_softmax(scores: mx.array, owners: mx.array, count: int) -> mx.array:
    maximum = mx.full((count,), -float("inf"), dtype=scores.dtype)
    maximum = maximum.at[owners].maximum(mx.stop_gradient(scores))
    shifted = scores - maximum[owners]
    totals = mx.zeros_like(maximum).at[owners].add(mx.exp(shifted))
    return shifted - mx.log(totals[owners])


class RecipePolicy(nn.Module):
    def __init__(
        self, table_size: int, width: int, *, operations: Sequence[str], roles: Sequence[str],
        categories: Sequence[str] = (), relation_kinds: Sequence[str] = (),
        compute_dtype: mx.Dtype | str = mx.float32, heads: int = 1, schedule: str = "A | A",
        feed_forward: int | None = None,
        history_slots: int = 1, history_layers: int = 1,
        critic: CriticConfig | None = None, critic_move_count: int = 0,
        embedding_width: int | None = None, embedding_precision: Precision | None = None,
        embedding_normalization: EmbeddingNormalization = "none",
        history_width: int | None = None, history_heads: int | None = None,
        compression: SceneCompressionConfig = DEFAULT_SCENE_COMPRESSION,
    ) -> None:
        super().__init__()
        self.entities = EntityRecipeEncoder(
            table_size, width, compute_dtype, embedding_width=embedding_width, embedding_precision=embedding_precision,
            embedding_normalization=embedding_normalization,
        )
        self._operation_ids = _symbols(operations)
        self._role_ids = _symbols(roles)
        self._operand_queries = tuple(1 if role == "source" else 2 for role in roles)
        self._score_scale = 1 / sqrt(3 * width)
        self._category_ids = _symbols(categories)
        self._compression_configuration = compression
        self.scene_encoder = SceneEncoder(width, heads, _symbols(relation_kinds), compression=compression,
                                          feed_forward=feed_forward)
        self._scene_teacher: _SceneTeacher | None = None
        self.operation_embeddings = nn.Embedding(len(operations), width)
        self.role_embeddings = nn.Embedding(len(roles), width)
        self.category_embeddings = nn.Embedding(len(categories), width)
        self.controls = nn.Embedding(4, width)
        self.scalar_weight = mx.random.normal((width,), scale=width**-0.5)
        self.position_weight = mx.random.normal((width,), scale=width**-0.5)
        actor, successor = parse_scene_schedule(schedule)
        blocks = _symbols(tuple(dict.fromkeys(actor + successor)))
        scene_hidden = scene_feed_forward_width(width, feed_forward)
        self.scene = TransformerStack(width, heads, len(blocks), scene_hidden)
        structure = self.scene.packed_structure()
        self._scene_programs = _ScenePrograms(
            structure, width // heads, tuple(blocks[symbol] for symbol in actor), self.entities.compute_dtype,
        )
        self._successor_programs = _ScenePrograms(
            structure, width // heads, tuple(blocks[symbol] for symbol in successor), self.entities.compute_dtype,
        )
        self.scene_query = mx.random.normal((3, width), scale=width**-0.5)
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
        )
        self._critic_configuration = critic

    def _routes(
        self, actions: Sequence[RecipeAction | None], *, settled_rows: Sequence[int] = (),
        encoding: SceneEncoding | None = None,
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
                    value = self._category_ids[str(operand.value)]
                elif operand.kind == "row" and settled_rows:
                    value = row
                    row += 1
                elif operand.kind == "row" and encoding is not None:
                    value = encoding.input_position(int(operand.value))
                else:
                    value = int(operand.value)
                operands[operand.kind].append((owner, self._role_ids[operand.role], value))

        # Rank the legal destinations on each floor. The command ordinal and
        # published coordinates used for execution and settled history stay native.
        for _, floor in groupby(sorted(travel), key=lambda candidate: candidate[0]):
            operands["position"].extend((owner, self._role_ids["col"], rank)
                                        for rank, (_, _, owner) in enumerate(floor))

        def route(kind: str) -> OperandRoutes:
            rows = operands[kind]
            if not rows:
                return OperandRoutes((), (), ())
            owners, roles, values = zip(*rows, strict=True)
            return OperandRoutes(owners, roles, values)

        return ActionRoutes(tuple(operations), route("row"), route("scalar"), route("category"), route("position"))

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
        scene = layout or scene_layout(decision)
        encoding = encoding or scene.actor_encoding()
        actions = self._routes((*routes.actions, None) if routes.choice is not None else routes.actions, encoding=encoding)
        entities = self.entities.prepare_batch((scene_recipe_rows(decision.entities, encoding),))
        return PreparedRecipeDecision(decision, entities, actions, choices, scene, encoding)

    def _live_teacher(self) -> _SceneTeacher:
        return _SceneTeacher(self.entities, self.scene_encoder)

    def _initialize_scene_teacher(self) -> _SceneTeacher:
        teacher = self._scene_teacher
        if teacher is None:
            live = self._live_teacher()
            # MLX replaces optimizer leaves. Sharing the snapshot's immutable
            # initial arrays is safe while keeping the teacher modules separate.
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
        return mx.concatenate((self.operation_embeddings.weight, self.controls.weight[:1]))

    def _operations(self, routes: ActionRoutes) -> mx.array:
        return self._operation_table()[mx.array(routes.operations, dtype=mx.int32)]

    def _operand_tokens(
        self, kind: str, roles: Sequence[int], operands: Sequence[int], entities: mx.array,
    ) -> mx.array:
        indices = mx.array(operands)
        if kind == "row":
            values = entities[indices]
        elif kind == "scalar":
            values = indices[:, None] * self.scalar_weight
        elif kind == "position":
            values = sinusoidal_positions(max(operands) + 1, entities.shape[-1], mx.float32)[indices] * self.position_weight
        else:
            values = self.category_embeddings(indices)
        return mx.tanh(self.role_embeddings(mx.array(roles)) + values)

    def _action_embeddings(self, actions: ActionRoutes, entities: mx.array) -> mx.array:
        roots = self._operations(actions)
        for kind, route in (("row", actions.row), ("scalar", actions.scalar), ("category", actions.category)):
            if route.owners:
                tokens = self._operand_tokens(kind, route.roles, route.values, entities)
                roots = roots.at[mx.array(route.owners)].add(tokens)
        return roots

    @property
    def _entity_offset(self) -> int:
        return len(self.scene_query) + self.history.slots

    def _encoded_entities(self, prepared: Sequence[PreparedRecipeDecision]) -> mx.array:
        return self.entities.encode_packed_batches([item.entities for item in prepared])

    def _scene_inputs(
        self, prepared: Sequence[PreparedRecipeDecision], entities: mx.array, readouts: Sequence[mx.array],
    ) -> tuple[list[mx.array], EncodedScenes]:
        scenes = self.scene_encoder([item.encoding for item in prepared], entities)
        tokens = [mx.concatenate((self.scene_query, readout, rows))
                  for readout, rows in zip(readouts, scenes.tokens, strict=True)]
        return tokens, scenes

    def _scene_weights(self) -> PackedStackParameters:
        # Cast inside the scene stack so packed projection cotangents return in the master dtype.
        return self.scene.packed_parameters([layer.fused_projection(mx.float32) for layer in self.scene.blocks])

    def _scene_pack(self, tokens: Sequence[mx.array]) -> _ScenePack:
        starts = tuple(accumulate(map(len, tokens), initial=0))
        rows = starts[-1]
        capacity = _scene_capacity(rows)
        segments = 1 << (len(tokens) - 1).bit_length()
        # Only the shared capacity tail is padded. Empty offsets stabilize graph
        # shapes without allocating tokens or adding attention work.
        offsets = mx.array((*starts, *((rows,) * (segments - len(tokens)))), dtype=mx.int32)
        return _ScenePack(pad_tokens(mx.concatenate(tokens), capacity), starts, offsets)

    def _scene_forward(
        self, weights: PackedStackParameters, tokens: Sequence[mx.array], *, online: bool,
    ) -> list[mx.array]:
        if not tokens:
            return []
        pack = self._scene_pack(tokens)
        program = self._scene_programs
        attention = program.attention_for(pack.starts)
        if online:
            capacity = len(pack.tokens)
            program.online_buckets[f"rows={capacity},segments={len(tokens)}"] += 1
            forward = program.lookup(capacity, pack.offsets.size - 1, attention)
            output = forward(pack.tokens, pack.offsets, weights)
        else:
            output = program.run(pack.tokens, pack.offsets, weights, attention)
        return split_packed_rows(output[:pack.starts[-1]], pack.starts)

    def _successor_readout(
        self, weights: PackedStackParameters, tokens: Sequence[mx.array], rows: Sequence[tuple[int, ...]],
    ) -> list[mx.array]:
        pack = self._scene_pack(tokens)
        selected = [tuple(self._entity_offset + row for row in scene_rows) for scene_rows in rows]
        positions, starts = packed_readout_rows(pack.starts, selected)
        readout = PackedReadout(positions, packed_scene_readout_attention(pack.starts, starts))
        program = self._successor_programs
        output = program.run(pack.tokens, pack.offsets, weights, program.attention_for(pack.starts), readout=readout)
        return split_packed_rows(self.scene.final_norm(output), starts)

    def _root_log_probs(self, item: PreparedRecipeDecision, queries: mx.array, entity_keys: mx.array) -> mx.array:
        actions = item.actions
        scores = self._operations(actions) @ queries[0]
        for kind, route in (("row", actions.row), ("scalar", actions.scalar), ("category", actions.category),
                            ("position", actions.position)):
            if route.owners:
                operands = self._operand_tokens(kind, route.roles, route.values, entity_keys)
                query_ids = mx.array([self._operand_queries[role] for role in route.roles])
                scores = scores.at[mx.array(route.owners)].add(mx.sum(operands * queries[query_ids], axis=-1))
        return compiled_activations.log_softmax(scores * self._score_scale)

    def _read_decision(
        self, item: PreparedRecipeDecision, output: mx.array, entity_keys: mx.array, history: CausalCache | None,
    ) -> RecipePolicyDecision:
        # Only queries come from the backbone output. Operands point to its public input rows.
        queries = self.scene.final_norm(output[:len(self.scene_query)])
        scores = self._root_log_probs(item, queries, entity_keys)
        return RecipePolicyDecision(scores, item.choices, item, history, output, queries, entity_keys)

    def _read_training_decisions(
        self, cases: Sequence[_DecisionReadout], *, packed_keys: mx.array, key_starts: Sequence[int],
    ) -> tuple[RecipePolicyDecision, ...]:
        if not cases:
            return ()
        query_count = len(self.scene_query)
        root_starts = [0]
        root_owners: list[int] = []
        operation_ids: list[int] = []
        row, scalar, category, position = (_TrainingOperands() for _ in range(4))
        for i, ((item, _, _), key_start) in enumerate(zip(cases, key_starts, strict=True)):
            actions = item.actions
            root_start = root_starts[-1]
            query_start = i * query_count
            root_starts.append(root_start + len(actions.operations))
            root_owners.extend(repeat(i, len(actions.operations)))
            operation_ids.extend(actions.operations)
            row.append(actions.row, root_start, query_start, self._operand_queries, key_start)
            scalar.append(actions.scalar, root_start, query_start, self._operand_queries)
            category.append(actions.category, root_start, query_start, self._operand_queries)
            position.append(actions.position, root_start, query_start, self._operand_queries)

        queries = self.scene.final_norm(mx.stack([output[:query_count] for _, output, _ in cases]))
        flat_queries = queries.reshape(-1, queries.shape[-1])
        scores_by_operation = queries[:, 0, :] @ self._operation_table().T
        owners = mx.array(root_owners, dtype=mx.int32)
        scores = scores_by_operation[owners, mx.array(operation_ids, dtype=mx.int32)]
        for kind, route in (("row", row), ("scalar", scalar), ("category", category), ("position", position)):
            if route.owners:
                operands = self._operand_tokens(kind, route.roles, route.values, packed_keys)
                selected_queries = flat_queries[mx.array(route.queries, dtype=mx.int32)]
                scores = scores.at[mx.array(route.owners, dtype=mx.int32)].add(
                    mx.sum(operands * selected_queries, axis=-1),
                )

        packed_log_probs = _root_segment_log_softmax(scores * self._score_scale, owners, len(cases))
        log_probs = split_packed_rows(packed_log_probs, root_starts)
        return tuple(RecipePolicyDecision(probs, item.choices, item, None, output, queries[i], entity_keys)
                     for i, ((item, output, entity_keys), probs) in enumerate(zip(cases, log_probs, strict=True)))

    def decisions(
        self, prepared: Sequence[PreparedRecipeDecision], histories: Sequence[CausalCache | None],
    ) -> tuple[RecipePolicyDecision, ...]:
        if not prepared:
            return ()
        readouts = [self.history.empty_history(mx.float32) if cache is None else cache.latest for cache in histories]
        inputs, scenes = self._scene_inputs(prepared, self._encoded_entities(prepared), readouts)
        outputs = self._scene_forward(self._scene_weights(), inputs, online=True)
        return tuple(self._read_decision(item, output, row_keys, history)
                     for item, output, row_keys, history in zip(prepared, outputs, scenes.row_keys, histories, strict=True))

    def __call__(
        self, decision: DecisionRecipes | PreparedRecipeDecision, history: CausalCache | None = None,
    ) -> RecipePolicyDecision:
        item = self.prepare_decision(decision) if isinstance(decision, DecisionRecipes) else decision
        return self.decisions((item,), (history,))[0]

    def _choice_context(self, state: RecipePolicyDecision, ordinal: int) -> _ChoiceContext:
        choice = state.choices[ordinal]
        assert choice is not None
        entities = state.entity_keys
        operation, _, target = state.query_outputs
        parent = mx.mean(mx.stack(self._bound_action_tokens(state.prepared, ordinal, entities)), axis=0)
        operation = operation + parent + log1p(choice.minimum) * self.position_weight
        target = target + parent + log1p(choice.maximum) * self.scalar_weight
        return choice, state.prepared.encoding, entities, operation, target

    def _prefix_log_probs(
        self, context: _ChoiceContext, picks: tuple[int, ...], legal: tuple[RecipeChoiceToken, ...],
    ) -> mx.array:
        choice, encoding, entities, operation, target = context
        rows = choice.rows
        position = encoding.input_position
        count = log1p(len(picks))
        operation = operation + count * self.scalar_weight
        target = target + count * self.position_weight
        if picks:
            previous = entities[mx.array([position(rows[pick]) for pick in picks])]
            if choice.ordered:
                previous = previous * _pick_positions(len(picks), previous)
            target = target + previous.mean(axis=0)
        operation_ids = mx.array([_ADD_TARGET if isinstance(token, int) else _COMPLETION_CONTROLS[token]
                                  for token in legal])
        scores = self.controls(operation_ids) @ operation
        add_positions = [index for index, token in enumerate(legal) if isinstance(token, int)]
        if add_positions:
            candidates = entities[mx.array([position(rows[token]) for token in legal if isinstance(token, int)])]
            scores = scores.at[mx.array(add_positions)].add(candidates @ target)
        return compiled_activations.log_softmax(scores * self._score_scale)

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

    def action_logp(
        self, state: RecipePolicyDecision, command_ordinal: int, selection: RecipeSelection = None,
        *, choice_prefixes: Sequence[ScoredChoicePrefix] = (),
    ) -> mx.array:
        if command_ordinal not in state.command_ordinals:
            raise RecipeError("Recipe command is outside the decision routes")
        probability = state.root_log_probs[command_ordinal]
        if state.choices[command_ordinal] is None:
            if selection is not None or choice_prefixes:
                raise RecipeError("Finite recipe route does not accept a selection")
            return probability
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
                probability = probability + self._prefix_log_probs(context, picks, legal)[legal.index(token)]
        return probability

    def sample_roots(
        self, states: Sequence[RecipePolicyDecision], keys: Sequence[mx.array],
    ) -> tuple[RecipePolicySample, ...]:
        indices = [mx.random.categorical(state.root_log_probs, key=key) if len(state.choices) > 1 else mx.array(0)
                   for state, key in zip(states, keys, strict=True)]
        if not indices:
            return ()
        ordinals = cast(list[int], mx.stack(indices).tolist())
        return tuple(RecipePolicySample(ordinal, None, state.root_log_probs[ordinal])
                     for state, ordinal in zip(states, ordinals, strict=True))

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

    def _bound_action_tokens(
        self, item: PreparedRecipeDecision, ordinal: int, entities: mx.array, *, scoring: bool = True,
    ) -> list[mx.array]:
        routes = item.decision.routes
        assert routes is not None
        action = routes.actions[ordinal] if ordinal < len(routes.actions) else None
        tokens = [self.controls.weight[0] if action is None
                  else self.operation_embeddings.weight[self._operation_ids[action.operation]]]
        for operand in action.operands if action is not None else ():
            if not scoring and operand.role == "target_preview":
                continue
            if operand.kind == "row":
                value = entities[item.encoding.input_position(int(operand.value))]
            elif operand.kind == "scalar":
                value = int(operand.value) * self.scalar_weight
            else:
                value = self.category_embeddings.weight[self._category_ids[str(operand.value)]]
            tokens.append(mx.tanh(self.role_embeddings.weight[self._role_ids[operand.role]] + value))
        return tokens

    def _successor_tokens(
        self, item: PreparedRecipeDecision, ordinal: int, selection: RecipeSelection, base: mx.array,
        entity_keys: mx.array,
    ) -> mx.array:
        extra = self._bound_action_tokens(item, ordinal, entity_keys, scoring=False)
        choice = item.choices[ordinal]
        if choice is not None:
            extra.append(self.controls.weight[_CANCEL if selection is None else _SUBMIT])
            if selection:
                rows = [item.encoding.input_position(choice.rows[pick]) for pick in selection]
                picks = entity_keys[mx.array(rows)] + self.controls.weight[_ADD_TARGET]
                if choice.ordered:
                    picks = picks + sinusoidal_positions(len(selection), self.entities.width, mx.float32) * self.position_weight
                extra.extend(picks)
        return mx.concatenate((base, mx.stack(extra)))

    def predict_next_rows(
        self, state: RecipePolicyDecision, command_ordinal: int, selection: RecipeSelection, before_rows: tuple[int, ...],
    ) -> mx.array:
        """Predict the successor of a selection already accepted by the engine."""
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
        inputs = self._successor_tokens(state.prepared, command_ordinal, selection, state.residuals, state.entity_keys)
        positions = tuple(state.prepared.scene.row_position(row) for row in before_rows)
        if min(positions) < 0:
            raise RecipeError("Successor prediction row is not a retained scene entity")
        output, = self._successor_readout(self._scene_weights(), (inputs,), (positions,))
        return output

    def _target_values(self, targets: RecipeTargets, after: mx.array) -> mx.array:
        if targets.removed_rows:
            special = mx.broadcast_to(self.removed, (len(targets.removed_rows), self.entities.width))
            return mx.concatenate((after, special))
        return after

    def _settled_actions(self, steps: Sequence[RecipeStep], starts: Sequence[int], encoded: mx.array) -> mx.array:
        actions = [step.action for step in steps]
        contexts = self._action_embeddings(self._routes(actions, settled_rows=starts), encoded)
        choice_owners: list[int] = []
        controls: list[int] = []
        picked_rows: list[int] = []
        pick_owners: list[int] = []
        positions: list[int] = []
        longest_ordered = 0
        for owner, (step, action, start) in enumerate(zip(steps, actions, starts, strict=True)):
            routes = step.decision.routes
            assert routes is not None
            choice = routes.choice if action is None else action.choice
            if choice is None:
                continue
            choice_owners.append(owner)
            controls.append(_CANCEL if step.selection is None else _SUBMIT)
            count = step.history_picks
            first = start + step.history_operand_rows
            picked_rows.extend(range(first, first + count))
            pick_owners.extend(repeat(owner, count))
            if choice.ordered and choice.maximum > 1:
                positions.extend(range(1, count + 1))
                longest_ordered = max(longest_ordered, count)
            else:
                positions.extend(repeat(0, count))
        if picked_rows:
            picked = encoded[mx.array(picked_rows)] + self.controls.weight[_ADD_TARGET]
            if longest_ordered:
                # Index zero leaves unordered picks unweighted.
                identity = mx.ones_like(picked[:1])
                weights = mx.concatenate((identity, _pick_positions(longest_ordered, picked)))
                picked = picked * weights[mx.array(positions)]
            counts = mx.array([step.history_picks for step in steps], dtype=mx.float32)[:, None]
            selected = mx.zeros_like(contexts).at[mx.array(pick_owners)].add(picked)
            contexts = contexts + selected / mx.maximum(counts, 1) + counts * self.scalar_weight
        if choice_owners:
            contexts = contexts.at[mx.array(choice_owners)].add(self.controls(mx.array(controls)))
        return contexts

    def _settled_vectors(self, steps: Sequence[RecipeStep]) -> mx.array:
        groups = [group for step in steps for group in (step.history_before, step.history_after)]
        batch = self.entities.prepare_batch(groups)
        encoded = self.entities.encode_prepared(batch).astype(mx.float32)
        offsets = tuple(accumulate(batch.row_counts, initial=0))
        contexts = self._settled_actions(steps, offsets[:-1:2], encoded)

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
                # Separate old and new positional facts; neither implies entity continuity.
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
        changes = mx.zeros((boundaries[-1], self.entities.width))
        if source_rows:
            changes[mx.array(source_slots)] = self.history_before(encoded[mx.array(source_rows)])
        if after_rows:
            changes = changes.at[mx.array(after_slots)].add(self.history_after(encoded[mx.array(after_rows)]))
        if removed_slots:
            changes = changes.at[mx.array(removed_slots)].add(self.history_after(self.removed))
        if position_slots:
            block, row = mx.log1p(mx.array(positions, dtype=mx.float32)).T
            locations = block[:, None] * self.scalar_weight + row[:, None] * self.position_weight
            changes = changes.at[mx.array(position_slots)].add(locations)
        return self.history.encode_steps(contexts, mx.tanh(changes), boundaries)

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
        # Actor and Critic receive history readouts as a separate differentiable argument.
        # The successor targets (teacher rows and the removed token) are detached.
        actor = action | {"scene", "scene_encoder", "scene_query"}
        critic = {"entities", "critic"}
        history = action | {"history", "history_before", "history_after", "removed"}

        def select(names: set[str]) -> _ParameterTree:
            return {name: value for name, value in params.items() if name in names}

        return TrainingParameterGroups(
            actor=select(actor), critic=select(critic), joint=select(actor | critic), history=select(history),
        )

    def training_history_readouts(self, episodes: Sequence[tuple[Sequence[RecipeStep], int]]) -> list[mx.array]:
        lengths = [length for _, length in episodes]
        steps = [step for episode, length in episodes for step in episode[:length]]
        if not steps:
            return [self.history.empty_history(mx.float32)[None] for _ in episodes]
        vectors = self._settled_vectors(steps)
        starts = tuple(accumulate(lengths, initial=0))
        return self.history.read_packed(split_packed_rows(vectors, starts))

    def training_losses(
        self, steps: Sequence[RecipeStep], *, positions: Sequence[int],
        include_policy: Sequence[bool], include_difference: bool,
    ) -> _Losses:
        return self.training_batch_losses(((steps, tuple(positions), tuple(include_policy), include_difference),))[0]

    def _training_readouts(
        self, requests: Sequence[TrainingLossRequest[RecipeStep]], supplied: Sequence[mx.array] | None,
    ) -> Sequence[mx.array]:
        if supplied is not None:
            return supplied
        histories = self.training_history_readouts([(steps, max(positions)) for steps, positions, _, _ in requests])
        return [readout[i] for readout, (_, positions, _, _) in zip(histories, requests, strict=True) for i in positions]

    def _training_plan(
        self, requests: Sequence[TrainingLossRequest[RecipeStep]],
        critic_inputs: Sequence[CriticInputs | None] | None,
    ) -> list[_StepMetadata]:
        requested = ((steps[pos], policy, difference and bool(steps[pos].targets or steps[pos].target_piles))
                     for steps, positions, flags, difference in requests for pos, policy in zip(positions, flags, strict=True))
        if critic_inputs is None:
            return [(*row, None) for row in requested]
        return [(*row, private) for row, private in zip(requested, critic_inputs, strict=True)]

    def training_batch_losses(
        self, requests: Sequence[TrainingLossRequest[RecipeStep]], *, readout_rows: Sequence[mx.array] | None = None,
    ) -> list[_Losses]:
        return self._training_batch(requests, readout_rows=readout_rows, critic_inputs=None)[0]

    def training_batch_critic_losses(
        self, requests: Sequence[TrainingLossRequest[RecipeStep]], *, readout_rows: Sequence[mx.array],
        critic_inputs: Sequence[CriticInputs | None],
    ) -> tuple[list[_Losses], list[mx.array | None]]:
        """Return policy losses and two-value Critic rows for decisions with private input."""
        return self._training_batch(requests, readout_rows=readout_rows, critic_inputs=critic_inputs)

    def _successor_targets(self, steps: Sequence[RecipeStep]) -> list[mx.array]:
        teacher = self._scene_teacher or self._live_teacher()
        # Real observations carry the same scene structure as actor inputs.
        # Sparse synthetic fixtures without a scene can only supply recipe rows.
        real = [(i, step.target_recipes, step.target_encoding) for i, step in enumerate(steps)
                if step.target_recipes is not None and step.target_encoding is not None]
        aligned: dict[int, mx.array] = {}
        if real:
            batch = teacher.entities.prepare_batch([recipes for _, recipes, _ in real])
            embeddings = mx.stop_gradient(teacher.entities.encode_prepared(batch))
            scenes = teacher.scene_encoder([layout for _, _, layout in real], embeddings)
            for (i, _, layout), tokens in zip(real, scenes.tokens, strict=True):
                step = steps[i]
                count = len(step.targets.target_rows)
                if step.target_piles:
                    positions = (*range(count), *layout.pile_positions(step.target_piles))
                    aligned[i] = tokens[mx.array(positions, dtype=mx.int32)]
                else:
                    aligned[i] = tokens[:count]
        synthetic = [(i, step.targets.sparse_after) for i, step in enumerate(steps) if step.after is None]
        if synthetic:
            batch = teacher.entities.prepare_batch([after for _, after in synthetic])
            encoded = teacher.entities.encode_prepared(batch)
            rows = split_packed_rows(encoded, tuple(accumulate(batch.row_counts, initial=0)))
            aligned.update((i, values) for (i, _), values in zip(synthetic, rows, strict=True))
        empty = mx.zeros((0, self.entities.width), dtype=mx.float32)
        result = []
        for i, step in enumerate(steps):
            values = aligned.get(i, empty).astype(mx.float32)
            native = len(step.targets.target_rows)
            result.append(mx.stop_gradient(
                mx.concatenate((self._target_values(step.targets, values[:native]), values[native:])),
            ))
        return result

    def _training_batch(
        self, requests: Sequence[TrainingLossRequest[RecipeStep]], *, readout_rows: Sequence[mx.array] | None,
        critic_inputs: Sequence[CriticInputs | None] | None,
    ) -> tuple[list[_Losses], list[mx.array | None]]:
        metadata = self._training_plan(requests, critic_inputs)
        readouts = self._training_readouts(requests, readout_rows)
        actor = [i for i, (_, policy, difference, _) in enumerate(metadata) if policy or difference]
        private_indices = [i for i, (_, _, _, private) in enumerate(metadata) if private is not None]
        prepared: dict[int, PreparedRecipeDecision] = {}
        for i in actor:
            step = metadata[i][0]
            prepared[i] = step.prepared or self.prepare_decision(step.decision, layout=step.scene, encoding=step.encoding)
        actor_items = tuple(prepared.values())
        raw: dict[int, mx.array] = {}
        if private_indices:
            # Share each lookup when an actor and Critic read the same frame.
            # Only frames used by the Critic pay for a full public embedding.
            active = sorted(prepared.keys() | set(private_indices))
            batches = [
                prepared[i].entities
                if i in prepared and (metadata[i][3] is None or prepared[i].encoding.input_rows is None)
                else self.entities.prepare_batch((metadata[i][0].decision.entities,))
                for i in active
            ]
            encoded = self.entities.encode_packed_batches(batches)
            raw = dict(zip(active, split_packed_rows(encoded, tuple(accumulate(
                (batch.row_count for batch in batches), initial=0,
            ))), strict=True))
        successor = [i for i in actor if metadata[i][2]]
        first_pass: dict[int, tuple[mx.array, mx.array]] = {}
        policy_states: tuple[RecipePolicyDecision, ...] = ()
        predictions: dict[int, mx.array] = {}
        if actor:
            weights = self._scene_weights()
            if private_indices:
                actor_parts = []
                for i in actor:
                    rows = prepared[i].encoding.input_rows
                    actor_parts.append(raw[i] if rows is None or metadata[i][3] is None else raw[i][mx.array(rows)])
                actor_entities = mx.concatenate(actor_parts)
            else:
                actor_entities = self._encoded_entities(actor_items)
            tokens, scenes = self._scene_inputs(actor_items, actor_entities, [readouts[i] for i in actor])
            outputs = self._scene_forward(weights, tokens, online=False)
            cases: list[_DecisionReadout] = []
            key_starts: list[int] = []
            for i, output, row_keys, start in zip(actor, outputs, scenes.row_keys, scenes.key_starts[:-1], strict=True):
                first_pass[i] = (output, row_keys)
                if metadata[i][1]:
                    cases.append((prepared[i], output, row_keys))
                    key_starts.append(start)
            policy_states = self._read_training_decisions(cases, packed_keys=scenes.packed_keys, key_starts=key_starts)
            conditioned = []
            supervised_rows = []
            for i in successor:
                step = metadata[i][0]
                conditioned.append(self._successor_tokens(prepared[i], step.command_ordinal, step.selection, *first_pass[i]))
                scene = prepared[i].scene
                native = tuple(scene.row_position(row) for row in (*step.targets.before_rows, *step.targets.removed_rows))
                assert all(row >= 0 for row in native)
                piles = scene.pile_positions(step.target_piles) if step.target_piles else ()
                supervised_rows.append((*native, *piles))
            if successor:
                predictions.update(zip(successor, self._successor_readout(weights, conditioned, supervised_rows), strict=True))

        targets = self._successor_targets([metadata[i][0] for i in successor]) if successor else []
        aligned = dict(zip(successor, targets, strict=True))
        terms: list[tuple[mx.array | None, mx.array | None]] = []
        private_scenes: list[_CriticScene] = []
        states = iter(policy_states)
        for i, (step, policy, difference, private) in enumerate(metadata):
            probability = None
            loss = None
            if policy:
                probability = self.action_logp(
                    next(states), step.command_ordinal, step.selection, choice_prefixes=step.choice_prefixes,
                )
            if difference:
                loss = mx.square(predictions[i] - aligned[i]).mean()
            if private is not None:
                private_scenes.append((step.decision, raw[i], readouts[i], private))
            terms.append((probability, loss))

        result: list[_Losses] = []
        offset = 0
        for _, positions, _, _ in requests:
            block = terms[offset:offset + len(positions)]
            result.append(([probability for probability, _ in block], [loss for _, loss in block]))
            offset += len(positions)
        if not private_scenes:
            return result, []
        values = iter(self._critic_values(private_scenes))
        return result, [next(values) if private is not None else None for _, _, _, private in metadata]

    def training_critic_values(
        self, requests: Sequence[TrainingLossRequest[RecipeStep]], *, readout_rows: Sequence[mx.array],
        critic_inputs: Sequence[CriticInputs],
    ) -> mx.array:
        """Return an [N, 2] matrix of remaining progress and combat survival estimates."""
        decisions = [steps[position].decision for steps, positions, _, _ in requests for position in positions]
        batch = self.entities.prepare_batch([decision.entities for decision in decisions])
        public = split_packed_rows(self.entities.encode_prepared(batch), tuple(accumulate(batch.row_counts, initial=0)))
        return self._critic_values(tuple(zip(decisions, public, readout_rows, critic_inputs, strict=True)))

    def _critic_values(self, scenes: Sequence[_CriticScene]) -> mx.array:
        assert self.critic is not None
        public, histories, enemies, nodes, private = [], [], [], [], []
        for decision, entities, history, inputs in scenes:
            enemy_section = node_section = entities[:0]
            critic_entities = entities
            offset = 0
            for name, count in decision.sections:
                if name == "enemies":
                    enemy_section = entities[offset:offset + count]
                elif name == "map_nodes" and count:
                    node_section = entities[offset:offset + count]
                    # The value trunk reads a single map summary. Private previews
                    # still bind to the original node keys in the current revision.
                    summary = compiled_activations.silu(node_section.astype(mx.float32)).mean(axis=0, keepdims=True)
                    critic_entities = mx.concatenate((entities[:offset], summary.astype(entities.dtype),
                                                     entities[offset + count:]))
                offset += count
            public.append(critic_entities)
            histories.append(history)
            enemies.append(enemy_section)
            nodes.append(node_section)
            private.append(inputs)
        return self.critic(public, histories, enemies, nodes, private, self.entities.embedding)

    def training_memory(self, active_bytes: int, gradient_bytes: int) -> RecipeTrainingMemory:
        history = self.history
        layer = self.scene.blocks[0]
        heads = layer.self_attention.num_heads
        scene_hidden = layer.feed_forward_out.weight.shape[1]
        critic = self._critic_configuration
        compression = self._compression_configuration
        compression_width, compression_heads = compression.dimensions(self.entities.width, heads)
        cuda = cuda_active()
        return RecipeTrainingMemory(
            active_bytes=active_bytes, gradient_bytes=gradient_bytes, width=self.entities.width,
            heads=heads, scene_layers=len(self._scene_programs.order),
            successor_layers=len(self._successor_programs.order),
            scene_hidden=scene_hidden, scene_compute_bytes=self.entities.compute_dtype.size,
            history_slots=history.slots, history_layers=len(history.mingru.layers),
            history_pool_pads_keys=packed_scene_readout_uses_padding(history.slots),
            compression_width=compression_width, compression_heads=compression_heads,
            compression_layers=compression.layers, compression_readout_pads_keys=packed_scene_readout_uses_padding(PILE_QUERIES),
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
        no_compression = CompressionWork()
        critic = repeat(False, len(steps)) if include_critic is None else include_critic
        # The batched scorer materializes the packed FP32 queries and dense
        # operation logits with their cotangents. The legal roots also use
        # segmented normalization buffers beyond the operand workspace.
        dense_score_bytes = 8 * (self.scene_query.size + len(self._operation_ids) + 1)
        cuda = cuda_active()
        for step, policy, difference, joint_critic in zip(steps, include_policy, include_difference, critic, strict=True):
            public_rows = step.decision.entities.row_count
            history_rows = step.history_before.row_count + step.history_after.row_count + 1
            observed = step.observed
            pool_rows = (1 + len(step.targets) if observed is None else
                         1 + len(observed.before) + len(observed.after) + len(step.targets.removed_rows))
            difference = difference and bool(step.targets or step.target_piles)
            base = successor = auxiliary = root_score_bytes = 0
            scene = step.scene
            encoding = step.encoding
            active_scene = policy or difference
            if policy or difference:
                base = scene.token_count + self._entity_offset
                embedded_rows = public_rows if joint_critic else encoding.row_count
                auxiliary += encoding.message_count + max(0, embedded_rows - scene.token_count)
            if policy:
                domain = step.decision.routes
                assert domain is not None
                roots = len(domain.actions) + int(domain.choice is not None)
                auxiliary += roots + sum(len(route.operands) for route in domain.actions)
                root_score_bytes = dense_score_bytes + 32 * roots
                prefix_rows = sum(len(picks) + len(legal) for picks, legal, _ in step.choice_prefixes if len(legal) > 1)
                if prefix_rows:
                    parent = step.action
                    auxiliary += prefix_rows + 1 + (len(parent.operands) if parent is not None else 0)
            if difference:
                domain = step.decision.routes
                assert domain is not None
                action = step.action
                choice = domain.choice if action is None else action.choice
                operands = sum(arg.role != "target_preview" for arg in action.operands) if action is not None else 0
                successor = base + 1 + operands + int(choice is not None) + len(step.selection or ())
                auxiliary += 2 * (len(step.targets) + PILE_QUERIES * len(step.target_piles))
            teacher = step.target_encoding if difference else None
            history_recipe_terms = scene_recipe_terms = teacher_recipe_terms = public_recipe_terms = 0
            if cuda:
                history_recipe_terms = _recipe_term_count(step.history_before) + _recipe_term_count(step.history_after)
                public_recipe_terms = _recipe_term_count(step.decision.entities)
                if active_scene:
                    # An unprepared scene selects unique rows from the public CSR.
                    scene_recipe_terms = (public_recipe_terms if joint_critic or step.prepared is None
                                          else step.prepared.entities.indices.size) + len(encoding.relations)
                elif joint_critic:
                    scene_recipe_terms = public_recipe_terms
                if difference:
                    targets = step.target_recipes if step.target_recipes is not None else step.targets.sparse_after
                    teacher_recipe_terms = _recipe_term_count(targets) + (len(teacher.relations) if teacher else 0)
            work.append(RecipeDecisionWork(
                history_rows, pool_rows, base, ((base + 31) // 32 * 32) ** 2, auxiliary,
                successor_rows=successor, successor_pairs=((successor + 31) // 32 * 32) ** 2, public_rows=public_rows,
                critic_map_rows=next((count for name, count in step.decision.sections if name == "map_nodes"), 0),
                successor_readout_rows=len(step.targets) + PILE_QUERIES * len(step.target_piles) if difference else 0,
                scene_compression=encoding.compression_work if active_scene else no_compression,
                teacher_rows=teacher.row_count if teacher is not None else 0,
                teacher_auxiliary_rows=teacher.message_count if teacher is not None else 0,
                teacher_compression=teacher.compression_work if teacher is not None else no_compression,
                root_score_bytes=root_score_bytes,
                history_recipe_terms=history_recipe_terms, scene_recipe_terms=scene_recipe_terms,
                teacher_recipe_terms=teacher_recipe_terms, public_recipe_terms=public_recipe_terms,
            ))
        return tuple(work)
