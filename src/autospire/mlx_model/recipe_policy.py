"""Shared scene Transformer, complete legal actions, and causal recipe training."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from itertools import accumulate, groupby, pairwise, repeat
from math import sqrt
from typing import cast

import mlx.core as mx
from mlx import nn

from autospire.config import (
    CriticConfig,
    EmbeddingNormalization,
    Precision,
    readout_hidden_widths,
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
from autospire.training.rloo import TrainingLossRequest
from kernels.mlx_scene_attention import packed_scene_attention

from .critic import CriticHead
from .history import CausalCache, HistoryEncoder, RecurrentPrefix
from .layers import (
    PackedStackParameters,
    PackedStackStructure,
    TransformerStack,
    packed_stack,
    pad_tokens,
    sinusoidal_positions,
)
from .recipe_batching import RecipeDecisionWork, RecipeTrainingMemory
from .recipe_batching import scene_capacity as _scene_capacity
from .recipe_embedding import (
    EntityRecipeEncoder,
    segmented_embedding,
    split_packed_rows,
)
from .recipe_steps import (
    ActionRoutes,
    OperandRoutes,
    PolicySceneRows,
    PreparedRecipeDecision,
    RecipeChoiceToken,
    RecipeSelection,
    RecipeStep,
    RecipeTargets,
    RelationRoutes,
    _selected_steps,
    _successors,
    forced_recipe_action,
    policy_scene_rows,
    scored_choice_prefixes,
)

__all__ = [
    "PreparedRecipeDecision", "RecipePolicy", "RecipePolicyDecision", "RecipePolicySample", "RecipePrefixRequest", "RecipeSelection",
    "RecipeStep", "RecipeTargets", "forced_recipe_action",
]

type _Losses = tuple[list[mx.array | None], list[mx.array | None]]
type _SceneFunction = Callable[[mx.array, mx.array, PackedStackParameters], mx.array]

type _StepMetadata = tuple[RecipeStep, bool, bool, CriticInputs | None]
type _CriticScene = tuple[PreparedRecipeDecision, mx.array, CriticInputs]
type RecipePrefixRequest = tuple[PreparedRecipeDecision, CausalCache | None, int, tuple[int, ...], mx.array]


@dataclass(frozen=True, slots=True)
class _ConditionedAction:
    action: RecipeAction | None
    choice: RecipeChoice | None
    selection: RecipeSelection
    legal: tuple[RecipeChoiceToken, ...] | None = None
    taken: RecipeChoiceToken | None = None

    @property
    def operand_slots(self) -> int:
        return 0 if self.action is None else min(2 - int(self.choice is not None), len(self.action.operands))

    @property
    def added_rows(self) -> int:
        return 1 + self.operand_slots + int(self.choice is not None)


type _SceneView = tuple[int, _ConditionedAction | None]


@dataclass(frozen=True, slots=True)
class _ScenePack:
    tokens: mx.array
    starts: tuple[int, ...]
    offsets: mx.array


class _ScenePrograms:
    def __init__(self, structure: PackedStackStructure, head_width: int) -> None:
        self.structure = structure
        self.uses_metal = head_width in range(8, 65, 8)
        self.traces: Counter[str] = Counter()
        self.online_buckets: Counter[str] = Counter()
        self.lookup = lru_cache(maxsize=64)(self._make)

    def run(
        self, tokens: mx.array, offsets: mx.array, weights: PackedStackParameters, native_starts: tuple[int, ...],
    ) -> mx.array:
        if not len(tokens):
            return tokens.astype(mx.float32)
        if self.uses_metal:
            def attend(q: mx.array, k: mx.array, v: mx.array) -> mx.array:
                return packed_scene_attention(q, k, v, offsets)
        else:
            def attend(q: mx.array, k: mx.array, v: mx.array) -> mx.array:
                outputs = []
                for start, stop in pairwise(native_starts):
                    inputs = [values[start:stop].transpose(1, 0, 2)[None] for values in (q, k, v)]
                    result = mx.fast.scaled_dot_product_attention(*inputs, scale=1 / sqrt(q.shape[-1]))
                    outputs.append(result[0].transpose(1, 0, 2))
                return mx.pad(mx.concatenate(outputs), [(0, len(tokens) - native_starts[-1]), (0, 0), (0, 0)])
        return packed_stack(tokens, attend, weights, self.structure, fp32_residuals=True)

    def _make(self, capacity: int, segments: int, native_starts: tuple[int, ...]) -> _SceneFunction:
        def forward(tokens: mx.array, offsets: mx.array, weights: PackedStackParameters) -> mx.array:
            self.traces[f"rows={capacity},segments={segments},dtype={tokens.dtype}"] += 1
            return self.run(tokens, offsets, weights, native_starts)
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

    @property
    def command_ordinals(self) -> range:
        return range(len(self.choices))


@dataclass(frozen=True, slots=True, eq=False)
class RecipePolicySample:
    command_ordinal: int
    selection: RecipeSelection
    logp: mx.array


def _readout_layers(width: int, hidden_width: int | None, layers: int | None) -> list[nn.Linear]:
    dimensions = (width, *readout_hidden_widths(width, hidden_width, layers))
    return [nn.Linear(input_width, output_width) for input_width, output_width in pairwise(dimensions)]


def _readout_hidden(layers: Sequence[nn.Linear], values: mx.array) -> mx.array:
    for layer in layers:
        values = nn.gelu(layer(values))
    return values


def _pick_positions(length: int, values: mx.array) -> mx.array:
    return 1 + sinusoidal_positions(length, values.shape[-1], values.dtype)


class RecipePolicy(nn.Module):
    def __init__(
        self, table_size: int, width: int, *, operations: Sequence[str], roles: Sequence[str],
        categories: Sequence[str] = (), relation_kinds: Sequence[str] = (),
        compute_dtype: mx.Dtype | str = mx.float32, heads: int = 1, layers: int = 1,
        feed_forward: int | None = None,
        history_slots: int = 1, history_layers: int = 1,
        critic: CriticConfig | None = None, critic_move_count: int = 0,
        embedding_width: int | None = None, embedding_precision: Precision | None = None,
        embedding_normalization: EmbeddingNormalization = "none",
        history_width: int | None = None, history_heads: int | None = None,
        history_feed_forward_width: int | None = None,
        policy_head_hidden_width: int | None = None, policy_head_layers: int | None = None,
        successor_head_hidden_width: int | None = None, successor_head_layers: int | None = None,
    ) -> None:
        super().__init__()
        self.entities = EntityRecipeEncoder(
            table_size, width, compute_dtype, embedding_width=embedding_width, embedding_precision=embedding_precision,
            embedding_normalization=embedding_normalization,
        )
        self._operation_ids = _symbols(operations)
        self._role_ids = _symbols(roles)
        self._category_ids = _symbols(categories)
        self._relation_ids = _symbols(relation_kinds)
        self.operation_embeddings = nn.Embedding(len(operations), width)
        self.role_embeddings = nn.Embedding(len(roles), width)
        self.category_embeddings = nn.Embedding(len(categories), width)
        self.relation_embeddings = nn.Embedding(len(relation_kinds), width)
        self.controls = nn.Embedding(4, width)
        self.scalar_weight = mx.random.normal((width,), scale=width**-0.5)
        self.position_weight = mx.random.normal((width,), scale=width**-0.5)
        self.choice_prompt = nn.Linear(3, width)
        self.relation_source = nn.Linear(width, width, bias=False)
        self.relation_target = nn.Linear(width, width, bias=False)
        self.scene = TransformerStack(width, heads, layers, scene_feed_forward_width(width, feed_forward), causal=False)
        self._scene_programs = _ScenePrograms(self.scene.packed_structure(), width // heads)
        self.scene_query = mx.random.normal((1, width), scale=width**-0.5)
        self.context_projection = nn.Linear(width, width)
        self.policy_head_hidden = _readout_layers(width, policy_head_hidden_width, policy_head_layers)
        policy_readout_width = self.policy_head_hidden[-1].weight.shape[0] if self.policy_head_hidden else width
        self.score = nn.Linear(policy_readout_width, 1, bias=False)
        self.successor_head_hidden = _readout_layers(width, successor_head_hidden_width, successor_head_layers)
        successor_readout_width = self.successor_head_hidden[-1].weight.shape[0] if self.successor_head_hidden else width
        self.next_row = nn.Linear(successor_readout_width, width)
        self.removed = mx.random.normal((width,), scale=width**-0.5)
        self.history_before = nn.Linear(width, width, bias=False)
        self.history_after = nn.Linear(width, width, bias=False)
        self.history = HistoryEncoder(
            width=width if history_width is None else history_width,
            heads=heads if history_heads is None else history_heads, layers=history_layers, slots=history_slots,
            feed_forward_width=history_feed_forward_width,
            input_width=width, output_width=width,
        )
        self.critic = None if critic is None else CriticHead(
            width, critic_move_count, width=critic.width, heads=critic.heads, layers=critic.layers,
            hidden_width=critic.hidden_width, definition_width=self.entities.embedding_width,
            transformer_feed_forward_width=critic.transformer_feed_forward_width,
            readout_hidden_width=critic.readout_hidden_width, readout_layers=critic.readout_layers,
        )
        self._critic_configuration = critic

    def _routes(
        self, actions: Sequence[RecipeAction | None], *, settled_rows: Sequence[int] = (),
        policy_positions: Sequence[int] = (),
    ) -> ActionRoutes:
        operands: defaultdict[str, list[tuple[int, int, int]]] = defaultdict(list)
        operations = []
        for owner, action in enumerate(actions):
            if action is None:
                operations.append(len(self._operation_ids))
                continue
            operations.append(self._operation_ids[action.operation])
            row = settled_rows[owner] if settled_rows else 0
            for operand in action.operands:
                if operand.kind == "category":
                    value = self._category_ids[str(operand.value)]
                elif operand.kind == "row" and settled_rows:
                    value = row
                    row += 1
                elif operand.kind == "row" and policy_positions:
                    value = policy_positions[int(operand.value)]
                else:
                    value = int(operand.value)
                operands[operand.kind].append((owner, self._role_ids[operand.role], value))

        def route(kind: str) -> OperandRoutes:
            rows = operands[kind]
            if not rows:
                return OperandRoutes((), (), ())
            owners, roles, values = zip(*rows, strict=True)
            return OperandRoutes(owners, roles, values)

        return ActionRoutes(tuple(operations), route("row"), route("scalar"), route("category"))

    def scene_compile_metrics(self) -> JSONObject:
        return self._scene_programs.metrics()

    def prepare_decision(self, decision: DecisionRecipes) -> PreparedRecipeDecision:
        routes = decision.routes
        if routes is None or not (routes.actions or routes.choice is not None):
            raise RecipeError("Decision recipes do not contain legal action routes")
        choices = tuple(action.choice for action in routes.actions)
        if routes.choice is not None:
            choices = (*choices, routes.choice)
        relations = None
        if decision.relations:
            by_source = sorted(decision.relations, key=lambda edge: edge.source)
            counts = [0] * decision.entities.row_count
            for edge in by_source:
                counts[edge.source] += 1
            relations = RelationRoutes(
                tuple(edge.source for edge in by_source), tuple(edge.target for edge in by_source),
                tuple(self._relation_ids[edge.kind] for edge in by_source),
                tuple(0 if edge.position is None else edge.position + 1 for edge in by_source),
                tuple(accumulate(counts, initial=0)),
            )
        layout = policy_scene_rows(decision)
        actions = self._routes((*routes.actions, None) if routes.choice is not None else routes.actions,
                               policy_positions=layout.positions if layout is not None else ())
        return PreparedRecipeDecision(decision, self.entities.prepare_batch((decision.entities,)), actions,
                                      choices, relations, layout)

    def _roots(self, actions: ActionRoutes, entities: mx.array) -> mx.array:
        table = mx.concatenate((self.operation_embeddings.weight, self.controls.weight[:1]))
        roots = table[mx.array(actions.operations, dtype=mx.int32)]
        for kind, route in (("row", actions.row), ("scalar", actions.scalar), ("category", actions.category)):
            if not route.owners:
                continue
            indices = mx.array(route.values)
            if kind == "row":
                values = entities[indices]
            elif kind == "scalar":
                values = indices[:, None] * self.scalar_weight
            else:
                values = self.category_embeddings(indices)
            roles = self.role_embeddings(mx.array(route.roles))
            roots = roots.at[mx.array(route.owners)].add(mx.tanh(roles + values))
        return roots

    def _relation_messages(
        self, prepared: Sequence[PreparedRecipeDecision], entities: mx.array, starts: Sequence[int],
    ) -> mx.array:
        if not any(item.relations is not None for item in prepared):
            return entities
        sources: list[int] = []
        targets: list[int] = []
        kinds: list[int] = []
        positions: list[int] = []
        offsets = [0]
        for item, (lo, hi) in zip(prepared, pairwise(starts), strict=True):
            edge_start = len(sources)
            if (edges := item.relations) is None:
                offsets.extend(repeat(edge_start, hi - lo))
                continue
            sources.extend(lo + row for row in edges.sources)
            targets.extend(lo + row for row in edges.targets)
            kinds.extend(edges.kinds)
            positions.extend(edges.positions)
            offsets.extend(edge_start + stop for stop in edges.source_offsets[1:])

        bias = self.relation_embeddings(mx.array(kinds)) + mx.array(positions)[:, None] * self.position_weight
        left = self.relation_source(entities[mx.array(sources)].astype(mx.float32))
        right = self.relation_target(entities[mx.array(targets)].astype(mx.float32))
        message = mx.tanh(left + right + bias)
        # Sum each source in its original wire order before rounding to the scene dtype.
        summed = segmented_embedding(mx.float32)(
            message, mx.arange(len(sources), dtype=mx.uint32), mx.array(offsets, dtype=mx.uint32), None,
        )
        return (entities.astype(mx.float32) + summed).astype(entities.dtype)

    def _pool_piles(self, entities: mx.array, scenes: Sequence[tuple[int, PolicySceneRows]]) -> list[mx.array]:
        if not scenes:
            return []
        indices: list[int] = []
        offsets = [0]
        scales: list[float] = []
        spans = [0]
        for row_start, layout in scenes:
            index_start = len(indices)
            indices.extend(row_start + row for row in layout.pooled)
            offsets.extend(index_start + stop for stop in layout.offsets[1:])
            scales.extend(layout.inverse_counts)
            spans.append(len(scales))
        totals = segmented_embedding(mx.float32)(
            entities, mx.array(indices, dtype=mx.uint32), mx.array(offsets, dtype=mx.uint32), None,
        )
        averages = (totals * mx.array(scales)[:, None]).astype(entities.dtype)
        return split_packed_rows(averages, spans)

    def _successor_action(
        self, prepared: PreparedRecipeDecision, ordinal: int, selection: RecipeSelection,
    ) -> _ConditionedAction:
        if not 0 <= ordinal < len(prepared.choices):
            raise RecipeError("Recipe command is outside the decision routes")
        choice = prepared.choices[ordinal]
        if choice is None:
            if selection is not None:
                raise RecipeError("Finite recipe route does not accept a selection")
        else:
            # Also validate explicit predictions and auxiliary-only training steps.
            for _ in _selected_steps(choice, selection):
                pass
        return _ConditionedAction(self._decision_action(prepared, ordinal), choice, selection)

    @staticmethod
    def _decision_action(prepared: PreparedRecipeDecision, ordinal: int) -> RecipeAction | None:
        routes = prepared.decision.routes
        assert routes is not None
        return routes.actions[ordinal] if ordinal < len(routes.actions) else None

    def _mark_selected(
        self, base: mx.array, choice: RecipeChoice, selection: tuple[int, ...], layout: PolicySceneRows | None,
    ) -> mx.array:
        positions = self._choice_rows(choice, selection, layout)
        marks = mx.broadcast_to(self.controls.weight[3], (len(selection), self.entities.width))
        if choice.ordered:
            order = sinusoidal_positions(len(selection), self.entities.width, mx.float32)
            marks = marks + order * self.position_weight
        return base.astype(mx.float32).at[positions].add(marks)

    def _choice_rows(
        self, choice: RecipeChoice, picks: Sequence[int], layout: PolicySceneRows | None,
    ) -> mx.array:
        rows = [choice.rows[pick] for pick in picks]
        if layout is not None:
            rows = [layout.positions[row] for row in rows]
        return mx.array(rows, dtype=mx.uint32) + (1 + self.history.slots)

    def _conditioned_scene(
        self, base: mx.array, entities: mx.array, chosen: _ConditionedAction, layout: PolicySceneRows | None = None,
    ) -> mx.array:
        action, choice, selection = chosen.action, chosen.choice, chosen.selection
        operation = (self.controls.weight[0] if action is None
                     else self.operation_embeddings.weight[self._operation_ids[action.operation]])
        arguments = []
        operand_slots = chosen.operand_slots
        for operand in action.operands if action is not None else ():
            if operand.kind == "row":
                value = entities[int(operand.value)]
            elif operand.kind == "scalar":
                value = int(operand.value) * self.scalar_weight
            else:
                value = self.category_embeddings.weight[self._category_ids[str(operand.value)]]
            typed = mx.tanh(self.role_embeddings.weight[self._role_ids[operand.role]] + value)
            if len(arguments) < operand_slots:
                arguments.append(typed)
            else:
                # Preserve additional structural operands, including target-specific previews.
                operation = operation + typed
        if choice is not None:
            if chosen.legal is None:
                control = self.controls.weight[1 if selection is None else 2]
            else:
                assert selection is not None
                control = self.choice_prompt(mx.log1p(mx.array([len(selection), choice.minimum, choice.maximum],
                                                               dtype=mx.float32)))
            arguments.append(control)
            if selection:
                base = self._mark_selected(base, choice, selection, layout)
        return mx.concatenate((base, mx.stack((operation, *arguments)))).astype(self.entities.compute_dtype)

    def _scene_inputs(
        self, prepared: Sequence[PreparedRecipeDecision], readouts: Sequence[mx.array], *, online: bool,
        views: Sequence[_SceneView] | None = None,
    ) -> tuple[PackedStackParameters, _ScenePack]:
        batches = [item.entities for item in prepared]
        input_starts = tuple(accumulate((batch.row_count for batch in batches), initial=0))
        inputs = self.entities.encode_packed_batches(batches)
        related = self._relation_messages(prepared, inputs, input_starts)
        if views is None:
            views = tuple((i, None) for i in range(len(prepared)))
        related_parts = split_packed_rows(related, input_starts)
        raw_parts = (split_packed_rows(inputs, input_starts)
                     if related is not inputs and any(action is not None for _, action in views) else related_parts)
        public_indexes = dict.fromkeys(i for i, action in views if action is None or action.legal is not None)
        layouts = [(i, layout) for i in public_indexes if (layout := prepared[i].policy_scene) is not None]
        pooled = self._pool_piles(related, [(input_starts[i], layout) for i, layout in layouts])
        pooled_rows = {
            i: mx.concatenate((related_parts[i][mx.array(layout.kept, dtype=mx.uint32)], values))
            for (i, layout), values in zip(layouts, pooled, strict=True)
        }
        public = {
            i: mx.concatenate((self.scene_query, readouts[i], pooled_rows.get(i, related_parts[i])))
            .astype(self.entities.compute_dtype) for i in public_indexes
        }
        tokens = []
        for i, action in views:
            if action is None:
                scene = public[i]
            elif action.legal is not None:
                scene = self._conditioned_scene(public[i], raw_parts[i], action, prepared[i].policy_scene)
            else:
                base = mx.concatenate((self.scene_query, readouts[i], related_parts[i])).astype(self.entities.compute_dtype)
                scene = self._conditioned_scene(base, raw_parts[i], action, None)
            tokens.append(scene)
        # Cast inside the scene stack so packed projection cotangents return in the master dtype.
        weights = self.scene.packed_parameters([layer.fused_projection(mx.float32) for layer in self.scene.blocks])
        lengths = [len(values) for values in tokens]
        starts = tuple(accumulate(lengths, initial=0))
        rows = starts[-1]
        capacity = _scene_capacity(rows)
        segments = 1 << (len(tokens) - 1).bit_length() if tokens else 0
        # Only the shared capacity tail is padded. Empty offsets stabilize graph
        # shapes without allocating tokens or adding attention work.
        offsets = mx.array((*starts, *((rows,) * (segments - len(tokens)))), dtype=mx.int32)
        packed = (mx.concatenate(tokens) if tokens
                  else mx.zeros((0, self.entities.width), dtype=self.entities.compute_dtype))
        if online:
            self._scene_programs.online_buckets[f"rows={capacity},segments={len(tokens)}"] += 1
        return weights, _ScenePack(pad_tokens(packed, capacity), starts, offsets)

    def _scene_forward(self, weights: PackedStackParameters, pack: _ScenePack) -> mx.array:
        native_starts = () if self._scene_programs.uses_metal else pack.starts
        forward = self._scene_programs.lookup(len(pack.tokens), pack.offsets.size - 1, native_starts)
        return forward(pack.tokens, pack.offsets, weights)

    @staticmethod
    def _unpack_views(pack: _ScenePack, output: mx.array) -> list[mx.array]:
        return split_packed_rows(output[:pack.starts[-1]], pack.starts)

    def _read_decision(
        self, item: PreparedRecipeDecision, output: mx.array, history: CausalCache | None,
    ) -> RecipePolicyDecision:
        start = 1 + self.history.slots
        entities = output[start:].astype(mx.float32)
        contexts = self._roots(item.actions, entities) + self.context_projection(output[0].astype(mx.float32))
        return RecipePolicyDecision(self._log_probs(contexts), item.choices, item, history)

    def decisions(
        self, prepared: Sequence[PreparedRecipeDecision], histories: Sequence[CausalCache | None],
    ) -> tuple[RecipePolicyDecision, ...]:
        readouts = [self.history.empty_history(mx.float32) if cache is None else cache.latest for cache in histories]
        weights, pack = self._scene_inputs(prepared, readouts, online=True)
        outputs = self._unpack_views(pack, self._scene_forward(weights, pack))
        return tuple(self._read_decision(item, output, history)
                     for item, output, history in zip(prepared, outputs, histories, strict=True))

    def __call__(
        self, decision: DecisionRecipes | PreparedRecipeDecision, history: CausalCache | None = None,
    ) -> RecipePolicyDecision:
        item = self.prepare_decision(decision) if isinstance(decision, DecisionRecipes) else decision
        return self.decisions((item,), (history,))[0]

    def _log_probs(self, values: mx.array) -> mx.array:
        return nn.log_softmax(self._policy_scores(values))

    def _policy_scores(self, values: mx.array) -> mx.array:
        return self.score(_readout_hidden(self.policy_head_hidden, mx.tanh(values))).squeeze(-1)

    def _prefix_log_probs(
        self, prepared: PreparedRecipeDecision, prefix: _ConditionedAction, output: mx.array,
    ) -> mx.array:
        choice, legal = prefix.choice, prefix.legal
        assert choice is not None and legal is not None
        picks = [token for token in legal if isinstance(token, int)]
        positions = self._choice_rows(choice, picks, prepared.policy_scene)
        # Legal controls precede candidate picks in the route.
        controls = self.controls(mx.array([1 if token == "cancel" else 2 for token in legal if isinstance(token, str)],
                                         dtype=mx.uint32))
        candidates = output[positions] + self.controls.weight[3]
        prompt = self.context_projection(output[-1])
        return self._log_probs(prompt + mx.concatenate((controls, candidates)))

    def _prefix_action(
        self, prepared: PreparedRecipeDecision, ordinal: int, picks: tuple[int, ...], legal: tuple[RecipeChoiceToken, ...],
        taken: RecipeChoiceToken | None = None,
    ) -> _ConditionedAction:
        return _ConditionedAction(self._decision_action(prepared, ordinal), prepared.choices[ordinal], picks, legal, taken)

    def _prefix_forward(
        self, prepared: Sequence[PreparedRecipeDecision], histories: Sequence[CausalCache | None],
        views: Sequence[_SceneView],
    ) -> list[mx.array]:
        readouts = [self.history.empty_history(mx.float32) if cache is None else cache.latest for cache in histories]
        weights, pack = self._scene_inputs(prepared, readouts, online=True, views=views)
        return self._unpack_views(pack, self._scene_forward(weights, pack))

    def prefix_distribution(
        self, state: RecipePolicyDecision, command_ordinal: int, picks: tuple[int, ...] = (),
    ) -> tuple[tuple[RecipeChoiceToken, ...], mx.array]:
        if command_ordinal not in state.command_ordinals or (choice := state.choices[command_ordinal]) is None:
            raise RecipeError("Recipe route has no choice prefix")
        for count, pick in enumerate(picks):
            if pick not in _successors(choice, picks[:count]):
                raise RecipeError("Recipe selection is outside the legal action prefix")
        legal = _successors(choice, picks)
        if len(legal) == 1:
            return legal, mx.zeros((1,))
        prefix = self._prefix_action(state.prepared, command_ordinal, picks, legal)
        output, = self._prefix_forward((state.prepared,), (state.history,), ((0, prefix),))
        return legal, self._prefix_log_probs(state.prepared, prefix, output)

    def action_logp(
        self, state: RecipePolicyDecision, command_ordinal: int, selection: RecipeSelection = None,
    ) -> mx.array:
        if command_ordinal not in state.command_ordinals:
            raise RecipeError("Recipe command is outside the decision routes")
        probability = state.root_log_probs[command_ordinal]
        prefixes = [self._prefix_action(state.prepared, command_ordinal, picks, legal, token)
                    for picks, legal, token in scored_choice_prefixes(state.choices[command_ordinal], selection)]
        if not prefixes:
            return probability
        outputs = self._prefix_forward((state.prepared,), (state.history,), [(0, prefix) for prefix in prefixes])
        for prefix, output in zip(prefixes, outputs, strict=True):
            probability = probability + self._taken_prefix_logp(state.prepared, prefix, output)
        return probability

    def _taken_prefix_logp(
        self, item: PreparedRecipeDecision, prefix: _ConditionedAction, output: mx.array,
    ) -> mx.array:
        assert prefix.legal is not None and prefix.taken is not None
        return self._prefix_log_probs(item, prefix, output)[prefix.legal.index(prefix.taken)]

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
        prepared = []
        histories = []
        prefixes = []
        keys = []
        forced: dict[int, RecipeChoiceToken] = {}
        for i, (item, history, ordinal, picks, key) in enumerate(requests):
            choice = item.choices[ordinal]
            assert choice is not None
            legal = _successors(choice, picks)
            if len(legal) == 1:
                forced[i] = legal[0]
                continue
            prepared.append(item)
            histories.append(history)
            prefixes.append(self._prefix_action(item, ordinal, picks, legal))
            keys.append(key)
        sampled: list[tuple[RecipeChoiceToken, mx.array]] = []
        if prefixes:
            outputs = self._prefix_forward(prepared, histories, list(enumerate(prefixes)))
            scores = [self._prefix_log_probs(item, prefix, output)
                      for item, prefix, output in zip(prepared, prefixes, outputs, strict=True)]
            draws = [mx.random.categorical(logp, key=key) for logp, key in zip(scores, keys, strict=True)]
            indices = cast(list[int], mx.stack(draws).tolist())
            for prefix, logp, index in zip(prefixes, scores, indices, strict=True):
                assert prefix.legal is not None
                sampled.append((prefix.legal[index], logp[index]))
        answers = iter(sampled)
        return tuple((forced[i], mx.array(0.0)) if i in forced else next(answers) for i in range(len(requests)))

    def sample_batch(
        self, states: Sequence[RecipePolicyDecision], keys: Sequence[mx.array],
    ) -> tuple[RecipePolicySample, ...]:
        split = [mx.random.split(key) for key in keys]
        next_keys = [pair[0] for pair in split]
        roots = self.sample_roots(states, [pair[1] for pair in split])
        results = list(roots)
        picks: list[tuple[int, ...]] = [()] * len(roots)
        active = [i for i, (state, root) in enumerate(zip(states, roots, strict=True))
                  if state.choices[root.command_ordinal] is not None]
        while active:
            requests: list[RecipePrefixRequest] = []
            for i in active:
                next_keys[i], draw = mx.random.split(next_keys[i])
                state = states[i]
                requests.append((state.prepared, state.history, roots[i].command_ordinal, picks[i], draw))
            remaining = []
            for i, (token, logp) in zip(active, self.sample_prefixes(requests), strict=True):
                if isinstance(token, int):
                    picks[i] = (*picks[i], token)
                    remaining.append(i)
                results[i] = RecipePolicySample(roots[i].command_ordinal, None if token == "cancel" else picks[i],
                                                results[i].logp + logp)
            active = remaining
        return tuple(results)

    def sample(self, state: RecipePolicyDecision, key: mx.array) -> RecipePolicySample:
        return self.sample_batch((state,), (key,))[0]

    def _prediction(self, conditioned: mx.array, rows: tuple[int, ...]) -> mx.array:
        positions = mx.array(rows, dtype=mx.uint32) + (1 + self.history.slots)
        return self.next_row(_readout_hidden(self.successor_head_hidden, conditioned[positions].astype(mx.float32)))

    def predict_next_rows(
        self, state: RecipePolicyDecision, command_ordinal: int, selection: RecipeSelection, before_rows: tuple[int, ...],
    ) -> mx.array:
        if any(not 0 <= row < state.prepared.decision.entities.row_count for row in before_rows):
            raise RecipeError("Successor prediction row is outside the prior decision")
        action = self._successor_action(state.prepared, command_ordinal, selection)
        history = self.history.empty_history(mx.float32) if state.history is None else state.history.latest
        weights, pack = self._scene_inputs((state.prepared,), (history,), online=False, views=((0, action),))
        output, = self._unpack_views(pack, self._scene_forward(weights, pack))
        return self._prediction(output, before_rows)

    def _target_values(self, targets: RecipeTargets, after: mx.array) -> mx.array:
        if targets.removed_rows:
            special = mx.broadcast_to(self.removed, (len(targets.removed_rows), self.entities.width))
            return mx.concatenate((after, special))
        return after

    def next_row_loss(
        self, state: RecipePolicyDecision, command_ordinal: int, selection: RecipeSelection,
        before_rows: tuple[int, ...], after: RecipeRowGroup, target_rows: tuple[int, ...], *, stop_gradient: bool = True,
    ) -> mx.array:
        targets = RecipeTargets(before_rows, after, target_rows)
        if not targets:
            return mx.zeros(())
        prediction = self.predict_next_rows(state, command_ordinal, selection, before_rows)
        target = self.entities(targets.sparse_after).astype(mx.float32)
        return mx.square(prediction - (mx.stop_gradient(target) if stop_gradient else target)).mean()

    def _settled_actions(self, steps: Sequence[RecipeStep], starts: Sequence[int], encoded: mx.array) -> mx.array:
        actions = [step.action for step in steps]
        contexts = self._roots(self._routes(actions, settled_rows=starts), encoded)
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
            controls.append(1 if step.selection is None else 2)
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
            picked = encoded[mx.array(picked_rows)] + self.controls.weight[3]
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
        if boundaries[-1] == 0:
            return self.history.encode_padded_steps(contexts[:, None])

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
        lengths = [1 + end - start for start, end in pairwise(boundaries)]
        longest = max(lengths)
        count = len(steps)
        # Pooling masks the padded positions; reuse the step's action row there.
        routes = [[i, *range(count + start, count + end), *([i] * (longest - length))]
                  for i, ((start, end), length) in enumerate(zip(pairwise(boundaries), lengths, strict=True))]
        records = mx.concatenate((contexts, mx.tanh(changes)))[mx.array(routes, dtype=mx.int32)]
        return self.history.encode_padded_steps(records, lengths)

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

    def training_history_readouts(self, episodes: Sequence[tuple[Sequence[RecipeStep], int]]) -> list[mx.array]:
        lengths = [length for _, length in episodes]
        steps = [step for episode, length in episodes for step in episode[:length]]
        if not steps:
            return [self.history.empty_history(mx.float32)[None] for _ in episodes]
        vectors = self._settled_vectors(steps)
        starts = tuple(accumulate(lengths, initial=0))
        return self.history.read_packed([vectors[start:end] for start, end in pairwise(starts)])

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
        critic_inputs: Sequence[CriticInputs | None] | None = None,
    ) -> tuple[list[_StepMetadata], list[int], list[PreparedRecipeDecision], list[_SceneView]]:
        requested = ((steps[pos], policy, difference and bool(steps[pos].targets))
                     for steps, positions, flags, difference in requests for pos, policy in zip(positions, flags, strict=True))
        metadata = ([(*row, None) for row in requested] if critic_inputs is None else
                    [(*row, private) for row, private in zip(requested, critic_inputs, strict=True)])
        active = [i for i, (_, policy, difference, private) in enumerate(metadata) if policy or difference or private is not None]
        steps = (metadata[i][0] for i in active)
        prepared = [step.prepared or self.prepare_decision(step.decision) for step in steps]
        views: list[_SceneView] = []
        for i, index in enumerate(active):
            step, policy, difference, private = metadata[index]
            item = prepared[i]
            ordinal = step.command_ordinal
            if policy or private is not None:
                views.append((i, None))
            if policy:
                if not 0 <= ordinal < len(item.choices):
                    raise RecipeError("Recipe command is outside the decision routes")
                views.extend((i, self._prefix_action(item, ordinal, picks, legal, token))
                             for picks, legal, token in scored_choice_prefixes(item.choices[ordinal], step.selection))
            if difference:
                action = (_ConditionedAction(self._decision_action(item, ordinal), item.choices[ordinal], step.selection)
                          if policy else self._successor_action(item, ordinal, step.selection))
                views.append((i, action))
        return metadata, active, prepared, views

    def training_batch_losses(
        self, requests: Sequence[TrainingLossRequest[RecipeStep]], *, readout_rows: Sequence[mx.array] | None = None,
    ) -> list[_Losses]:
        return self._training_batch(requests, readout_rows=readout_rows, critic_inputs=None)[0]

    def training_batch_critic_losses(
        self, requests: Sequence[TrainingLossRequest[RecipeStep]], *, readout_rows: Sequence[mx.array],
        critic_inputs: Sequence[CriticInputs | None],
    ) -> tuple[list[_Losses], list[mx.array | None]]:
        return self._training_batch(requests, readout_rows=readout_rows, critic_inputs=critic_inputs)

    def _training_batch(
        self, requests: Sequence[TrainingLossRequest[RecipeStep]], *, readout_rows: Sequence[mx.array] | None,
        critic_inputs: Sequence[CriticInputs | None] | None,
    ) -> tuple[list[_Losses], list[mx.array | None]]:
        metadata, active, prepared, views = self._training_plan(requests, critic_inputs)
        readouts = self._training_readouts(requests, readout_rows)
        weights, pack = self._scene_inputs(prepared, [readouts[i] for i in active], online=False, views=views)
        # Keep the forward and its activations in the joint training graph.
        encoded = self._scene_programs.run(pack.tokens, pack.offsets, weights, pack.starts)
        outputs = self._unpack_views(pack, encoded)
        return self._training_terms(requests, metadata, prepared, views, outputs)

    def _training_terms(
        self, requests: Sequence[TrainingLossRequest[RecipeStep]], metadata: Sequence[_StepMetadata],
        prepared: Sequence[PreparedRecipeDecision], views: Sequence[_SceneView], outputs: Sequence[mx.array],
    ) -> tuple[list[_Losses], list[mx.array | None]]:
        decisions = iter(prepared)
        scenes = groupby(zip(views, outputs, strict=True), key=lambda view: view[0][0])
        targets = [step.targets.sparse_after for step, _, difference, _ in metadata if difference]
        packed = self.entities.prepare_batch(targets)
        encoded = self.entities.encode_prepared(packed).astype(mx.float32)
        aligned = iter(accumulate(packed.row_counts, initial=0))
        start = next(aligned)
        terms: list[tuple[mx.array | None, mx.array | None]] = []
        private_scenes: list[_CriticScene] = []
        for step, policy, difference, private in metadata:
            if not (policy or difference or private is not None):
                terms.append((None, None))
                continue
            item = next(decisions)
            probability = None
            loss = None
            _, step_scenes = next(scenes)
            for (_, action), scene in step_scenes:
                if action is None:
                    if policy:
                        state = self._read_decision(item, scene, None)
                        probability = state.root_log_probs[step.command_ordinal]
                    if private is not None:
                        private_scenes.append((item, scene, private))
                elif action.legal is not None:
                    assert probability is not None
                    probability = probability + self._taken_prefix_logp(item, action, scene)
                else:
                    end = next(aligned)
                    target = mx.stop_gradient(self._target_values(step.targets, encoded[start:end]))
                    prediction = self._prediction(scene, (*step.targets.before_rows, *step.targets.removed_rows))
                    loss = mx.square(prediction - target).mean()
                    start = end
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
        steps = [steps[position] for steps, positions, _, _ in requests for position in positions]
        prepared = [step.prepared or self.prepare_decision(step.decision) for step in steps]
        weights, pack = self._scene_inputs(prepared, readout_rows, online=False)
        encoded = self._scene_programs.run(pack.tokens, pack.offsets, weights, pack.starts)
        outputs = self._unpack_views(pack, encoded)
        return self._critic_values(tuple(zip(prepared, outputs, critic_inputs, strict=True)))

    def _critic_values(self, scenes: Sequence[_CriticScene]) -> mx.array:
        assert self.critic is not None
        queries, enemies, nodes, private = [], [], [], []
        start = 1 + self.history.slots
        for item, scene, inputs in scenes:
            enemy_section = node_section = scene[:0]
            offset = 0
            for name, count in item.decision.sections:
                if count and (name == "enemies" and inputs.enemy_moves is not None
                              or name == "map_nodes" and inputs.unknown_rooms is not None):
                    # These sections are contiguous in the public output even after pile pooling.
                    row = item.policy_scene.positions[offset] if item.policy_scene is not None else offset
                    if name == "enemies":
                        enemy_section = scene[start + row:start + row + count]
                    else:
                        node_section = scene[start + row:start + row + count]
                offset += count
            queries.append(scene[0])
            enemies.append(enemy_section)
            nodes.append(node_section)
            private.append(inputs)
        return self.critic(queries, enemies, nodes, private, self.entities.embedding)

    def training_memory(self, active_bytes: int, gradient_bytes: int) -> RecipeTrainingMemory:
        history = self.history
        layer = self.scene.blocks[0]
        critic = self._critic_configuration
        return RecipeTrainingMemory(
            active_bytes=active_bytes, gradient_bytes=gradient_bytes, width=self.entities.width,
            heads=layer.self_attention.num_heads, scene_layers=len(self.scene.blocks),
            scene_hidden=layer.feed_forward_out.weight.shape[1], scene_compute_bytes=self.entities.compute_dtype.size,
            history_slots=history.slots, history_layers=len(history.mingru.layers),
            history_hidden=history.pool_out.weight.shape[1],
            critic_width=critic.width if critic is not None else 0,
            critic_heads=critic.heads if critic is not None else 0,
            critic_layers=critic.layers if critic is not None else 0,
            critic_feed_forward=(critic.transformer_feed_forward_width or critic.hidden_width) if critic is not None else 0,
            critic_readout=((critic.readout_hidden_width or critic.hidden_width) * critic.readout_layers
                            if critic is not None else 0),
            history_width=history.width, history_heads=history.pooling_attention.num_heads,
            embedding_width=self.entities.embedding_width,
            policy_readout=sum(layer.weight.shape[0] for layer in self.policy_head_hidden),
            successor_readout=sum(layer.weight.shape[0] for layer in self.successor_head_hidden),
        )

    def training_memory_work(
        self, steps: Sequence[RecipeStep], *, include_policy: Sequence[bool], include_difference: Sequence[bool],
        include_critic: Sequence[bool] | None = None,
    ) -> tuple[RecipeDecisionWork, ...]:
        work = []
        estimate_policy = bool(self.policy_head_hidden)
        estimate_successor = bool(self.successor_head_hidden)
        critic_flags = repeat(False, len(steps)) if include_critic is None else include_critic
        for step, policy, difference, critic in zip(steps, include_policy, include_difference, critic_flags, strict=True):
            history_rows = step.history_before.row_count + step.history_after.row_count + 1
            observed = step.observed
            pool_rows = (1 + len(step.targets) if observed is None else
                         1 + len(observed.before) + len(observed.after) + len(step.targets.removed_rows))
            difference = difference and bool(step.targets)
            if not (policy or difference or critic):
                work.append(RecipeDecisionWork(history_rows, pool_rows, 0, 0, 0))
                continue
            domain = step.decision.routes
            assert domain is not None
            action = step.action
            choice = domain.choice if action is None else action.choice
            base = step.decision.entities.row_count + self.history.slots + 1
            lengths = []
            auxiliary = policy_head_rows = successor_head_rows = 0
            if policy or critic:
                prepared = step.prepared
                layout = policy_scene_rows(step.decision) if prepared is None else prepared.policy_scene
                public = base if layout is None else layout.row_count + self.history.slots + 1
                lengths.append(public)
                if policy:
                    if prepared is not None:
                        routes = prepared.actions
                        auxiliary = len(routes.operations) + sum(len(route.owners) for route in
                                                                  (routes.row, routes.scalar, routes.category))
                    else:
                        auxiliary = sum(1 + len(route.operands) for route in domain.actions) + int(domain.choice is not None)
                    if estimate_policy:
                        policy_head_rows = len(domain.actions) + int(domain.choice is not None)
                    for picks, legal, _ in scored_choice_prefixes(choice, step.selection):
                        lengths.append(public + _ConditionedAction(action, choice, picks).added_rows)
                        auxiliary += len(picks) + len(legal) + (0 if action is None else len(action.operands))
                        if estimate_policy:
                            policy_head_rows += len(legal)
                if layout is not None:
                    # Pooling still reads and propagates gradients to all raw rows.
                    auxiliary += step.decision.entities.row_count
            if difference:
                lengths.append(base + _ConditionedAction(action, choice, step.selection).added_rows)
                auxiliary += 2 * len(step.targets) + len(step.selection or ())
                if estimate_successor:
                    successor_head_rows = len(step.targets)
            auxiliary += len(step.decision.relations)
            pairs = sum(((length + 31) // 32 * 32) ** 2 for length in lengths)
            work.append(RecipeDecisionWork(
                history_rows, pool_rows, sum(lengths), pairs, auxiliary,
                policy_head_rows=policy_head_rows, successor_head_rows=successor_head_rows,
            ))
        return tuple(work)
