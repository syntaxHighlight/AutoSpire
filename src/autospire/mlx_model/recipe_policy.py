"""Shared scene Transformer, complete legal actions, and causal recipe training."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from itertools import accumulate, pairwise, repeat
from math import log1p, sqrt
from typing import cast

import mlx.core as mx
from mlx import nn

from autospire.config import (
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
from autospire.training.rloo import TrainingLossRequest
from kernels.mlx_scene_attention import packed_scene_readout_attention

from .critic import CriticHead
from .history import CausalCache, HistoryEncoder, RecurrentPrefix
from .layers import (
    PackedReadout,
    PackedStackParameters,
    PackedStackStructure,
    TransformerStack,
    packed_readout_rows,
    packed_self_attention,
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
    PreparedRecipeDecision,
    RecipeChoiceToken,
    RecipeSelection,
    RecipeStep,
    RecipeTargets,
    RelationRoutes,
    ScoredChoicePrefix,
    forced_recipe_action,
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
type _CriticScene = tuple[PreparedRecipeDecision, mx.array, mx.array, CriticInputs]
type _ChoiceContext = tuple[RecipeChoice, mx.array, mx.array, mx.array]
type RecipePrefixRequest = tuple[RecipePolicyDecision, int, tuple[int, ...], tuple[RecipeChoiceToken, ...], mx.array]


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
        self.uses_metal = head_width in range(8, 65, 8)
        self.traces: Counter[str] = Counter()
        self.online_buckets: Counter[str] = Counter()
        self.lookup = lru_cache(maxsize=64)(self._make)

    def run(
        self, tokens: mx.array, offsets: mx.array, weights: PackedStackParameters, native_starts: tuple[int, ...],
        *, readout: PackedReadout | None = None,
    ) -> mx.array:
        if not len(tokens):
            return tokens.astype(mx.float32)
        attend = packed_self_attention(offsets, native_starts, use_metal=self.uses_metal)
        return packed_stack(
            tokens, attend, weights, self.structure, normalize=False, fp32_residuals=True,
            layer_order=self.order, compute_dtype=self.compute_dtype, readout=readout,
        )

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
        history_feed_forward_width: int | None = None,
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
        self._relation_ids = _symbols(relation_kinds)
        self.operation_embeddings = nn.Embedding(len(operations), width)
        self.role_embeddings = nn.Embedding(len(roles), width)
        self.category_embeddings = nn.Embedding(len(categories), width)
        self.relation_embeddings = nn.Embedding(len(relation_kinds), width)
        self.controls = nn.Embedding(4, width)
        self.scalar_weight = mx.random.normal((width,), scale=width**-0.5)
        self.position_weight = mx.random.normal((width,), scale=width**-0.5)
        self.relation_source = nn.Linear(width, width, bias=False)
        self.relation_target = nn.Linear(width, width, bias=False)
        actor, successor = parse_scene_schedule(schedule)
        blocks = _symbols(tuple(dict.fromkeys(actor + successor)))
        scene_hidden = scene_feed_forward_width(width, feed_forward)
        self.scene = TransformerStack(
            width, heads, len(blocks), scene_hidden, causal=False,
        )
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
            feed_forward_width=history_feed_forward_width,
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
        actions = self._routes((*routes.actions, None) if routes.choice is not None else routes.actions)
        return PreparedRecipeDecision(decision, self.entities.prepare_batch((decision.entities,)), actions, choices, relations)

    def _operations(self, routes: ActionRoutes) -> mx.array:
        table = mx.concatenate((self.operation_embeddings.weight, self.controls.weight[:1]))
        return table[mx.array(routes.operations, dtype=mx.int32)]

    def _operand_tokens(self, kind: str, route: OperandRoutes, entities: mx.array) -> mx.array:
        indices = mx.array(route.values)
        if kind == "row":
            values = entities[indices]
        elif kind == "scalar":
            values = indices[:, None] * self.scalar_weight
        else:
            values = self.category_embeddings(indices)
        return mx.tanh(self.role_embeddings(mx.array(route.roles)) + values)

    def _action_embeddings(self, actions: ActionRoutes, entities: mx.array) -> mx.array:
        roots = self._operations(actions)
        for kind, route in (("row", actions.row), ("scalar", actions.scalar), ("category", actions.category)):
            if route.owners:
                tokens = self._operand_tokens(kind, route, entities)
                roots = roots.at[mx.array(route.owners)].add(tokens)
        return roots

    def _relation_messages(
        self, prepared: Sequence[PreparedRecipeDecision], entities: mx.array, starts: Sequence[int],
    ) -> mx.array:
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

    @property
    def _entity_offset(self) -> int:
        return len(self.scene_query) + self.history.slots

    @staticmethod
    def _entity_starts(prepared: Sequence[PreparedRecipeDecision]) -> tuple[int, ...]:
        return tuple(accumulate((item.entities.row_count for item in prepared), initial=0))

    def _encoded_entities(self, prepared: Sequence[PreparedRecipeDecision]) -> mx.array:
        return self.entities.encode_packed_batches([item.entities for item in prepared])

    def _scene_inputs(
        self, prepared: Sequence[PreparedRecipeDecision], entities: mx.array, readouts: Sequence[mx.array],
    ) -> list[mx.array]:
        starts = self._entity_starts(prepared)
        if any(item.relations is not None for item in prepared):
            entities = self._relation_messages(prepared, entities, starts)
        return [mx.concatenate((self.scene_query, readout, entity_rows))
                for readout, entity_rows in zip(readouts, split_packed_rows(entities, starts), strict=True)]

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
        if online:
            capacity = len(pack.tokens)
            program.online_buckets[f"rows={capacity},segments={len(tokens)}"] += 1
            native_starts = () if program.uses_metal else pack.starts
            forward = program.lookup(capacity, pack.offsets.size - 1, native_starts)
            output = forward(pack.tokens, pack.offsets, weights)
        else:
            output = program.run(pack.tokens, pack.offsets, weights, pack.starts)
        return split_packed_rows(output[:pack.starts[-1]], pack.starts)

    def _successor_readout(
        self, weights: PackedStackParameters, tokens: Sequence[mx.array], rows: Sequence[tuple[int, ...]],
    ) -> list[mx.array]:
        pack = self._scene_pack(tokens)
        selected = [tuple(self._entity_offset + row for row in scene_rows) for scene_rows in rows]
        positions, starts = packed_readout_rows(pack.starts, selected)
        readout = PackedReadout(positions, packed_scene_readout_attention(pack.starts, starts))
        output = self._successor_programs.run(pack.tokens, pack.offsets, weights, pack.starts, readout=readout)
        return split_packed_rows(self.scene.final_norm(output), starts)

    def _root_log_probs(self, item: PreparedRecipeDecision, queries: mx.array, entity_keys: mx.array) -> mx.array:
        actions = item.actions
        scores = self._operations(actions) @ queries[0]
        for kind, route in (("row", actions.row), ("scalar", actions.scalar), ("category", actions.category)):
            if route.owners:
                operands = self._operand_tokens(kind, route, entity_keys)
                query_ids = mx.array([self._operand_queries[role] for role in route.roles])
                scores = scores.at[mx.array(route.owners)].add(mx.sum(operands * queries[query_ids], axis=-1))
        return nn.log_softmax(scores * self._score_scale)

    def _read_decision(
        self, item: PreparedRecipeDecision, output: mx.array, entity_keys: mx.array, history: CausalCache | None,
    ) -> RecipePolicyDecision:
        # Only queries come from the backbone output. Operands point to its public input rows.
        queries = self.scene.final_norm(output[:len(self.scene_query)])
        scores = self._root_log_probs(item, queries, entity_keys)
        return RecipePolicyDecision(scores, item.choices, item, history, output, queries, entity_keys)

    def decisions(
        self, prepared: Sequence[PreparedRecipeDecision], histories: Sequence[CausalCache | None],
    ) -> tuple[RecipePolicyDecision, ...]:
        if not prepared:
            return ()
        readouts = [self.history.empty_history(mx.float32) if cache is None else cache.latest for cache in histories]
        inputs = self._scene_inputs(prepared, self._encoded_entities(prepared), readouts)
        outputs = self._scene_forward(self._scene_weights(), inputs, online=True)
        return tuple(self._read_decision(item, output, inputs_before[self._entity_offset:], history)
                     for item, inputs_before, output, history in zip(prepared, inputs, outputs, histories, strict=True))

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
        return choice, entities, operation, target

    def _prefix_log_probs(
        self, context: _ChoiceContext, picks: tuple[int, ...], legal: tuple[RecipeChoiceToken, ...],
    ) -> mx.array:
        choice, entities, operation, target = context
        count = log1p(len(picks))
        operation = operation + count * self.scalar_weight
        target = target + count * self.position_weight
        if picks:
            previous = entities[mx.array([choice.rows[pick] for pick in picks])]
            if choice.ordered:
                previous = previous * _pick_positions(len(picks), previous)
            target = target + previous.mean(axis=0)
        operation_ids = mx.array([_ADD_TARGET if isinstance(token, int) else _COMPLETION_CONTROLS[token]
                                  for token in legal])
        scores = self.controls(operation_ids) @ operation
        add_positions = [index for index, token in enumerate(legal) if isinstance(token, int)]
        if add_positions:
            candidates = entities[mx.array([choice.rows[token] for token in legal if isinstance(token, int)])]
            scores = scores.at[mx.array(add_positions)].add(candidates @ target)
        return nn.log_softmax(scores * self._score_scale)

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

    def _bound_action_tokens(self, item: PreparedRecipeDecision, ordinal: int, entities: mx.array) -> list[mx.array]:
        routes = item.decision.routes
        assert routes is not None
        action = routes.actions[ordinal] if ordinal < len(routes.actions) else None
        tokens = [self.controls.weight[0] if action is None
                  else self.operation_embeddings.weight[self._operation_ids[action.operation]]]
        for operand in action.operands if action is not None else ():
            if operand.kind == "row":
                value = entities[int(operand.value)]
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
        extra = self._bound_action_tokens(item, ordinal, entity_keys)
        choice = item.choices[ordinal]
        if choice is not None:
            extra.append(self.controls.weight[_CANCEL if selection is None else _SUBMIT])
            if selection:
                picks = entity_keys[mx.array([choice.rows[pick] for pick in selection])] + self.controls.weight[_ADD_TARGET]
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
        output, = self._successor_readout(self._scene_weights(), (inputs,), (before_rows,))
        return output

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
        critic_inputs: Sequence[CriticInputs | None] | None,
    ) -> list[_StepMetadata]:
        requested = ((steps[pos], policy, difference and bool(steps[pos].targets))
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
        return self._training_batch(requests, readout_rows=readout_rows, critic_inputs=critic_inputs)

    def _training_batch(
        self, requests: Sequence[TrainingLossRequest[RecipeStep]], *, readout_rows: Sequence[mx.array] | None,
        critic_inputs: Sequence[CriticInputs | None] | None,
    ) -> tuple[list[_Losses], list[mx.array | None]]:
        metadata = self._training_plan(requests, critic_inputs)
        readouts = self._training_readouts(requests, readout_rows)
        active = [i for i, (_, policy, difference, private) in enumerate(metadata) if policy or difference or private is not None]
        prepared: dict[int, PreparedRecipeDecision] = {}
        for i in active:
            step = metadata[i][0]
            prepared[i] = step.prepared or self.prepare_decision(step.decision)
        items = tuple(prepared.values())
        entities = self._encoded_entities(items)
        raw: dict[int, mx.array] = {}
        if any(metadata[i][3] is not None for i in active):
            raw.update(zip(active, split_packed_rows(entities, self._entity_starts(items)), strict=True))
        actor = [i for i in active if metadata[i][1] or metadata[i][2]]
        successor = [i for i in actor if metadata[i][2]]
        first_pass: dict[int, tuple[mx.array, mx.array]] = {}
        predictions: dict[int, mx.array] = {}
        if actor:
            weights = self._scene_weights()
            actor_entities = entities if len(actor) == len(active) else mx.concatenate([raw[i] for i in actor])
            tokens = self._scene_inputs([prepared[i] for i in actor], actor_entities, [readouts[i] for i in actor])
            outputs = self._scene_forward(weights, tokens, online=False)
            first_pass.update((i, (output, before[self._entity_offset:]))
                              for i, output, before in zip(actor, outputs, tokens, strict=True))
            conditioned = []
            supervised_rows = []
            for i in successor:
                step = metadata[i][0]
                conditioned.append(self._successor_tokens(prepared[i], step.command_ordinal, step.selection, *first_pass[i]))
                supervised_rows.append((*step.targets.before_rows, *step.targets.removed_rows))
            if successor:
                predictions.update(zip(successor, self._successor_readout(weights, conditioned, supervised_rows), strict=True))

        target_rows: list[mx.array] = []
        if successor:
            packed = self.entities.prepare_batch([metadata[i][0].targets.sparse_after for i in successor])
            encoded = self.entities.encode_prepared(packed).astype(mx.float32)
            target_rows = split_packed_rows(encoded, tuple(accumulate(packed.row_counts, initial=0)))
        aligned = iter(target_rows)
        terms: list[tuple[mx.array | None, mx.array | None]] = []
        private_scenes: list[_CriticScene] = []
        for i, (step, policy, difference, private) in enumerate(metadata):
            probability = None
            loss = None
            if policy:
                state = self._read_decision(prepared[i], *first_pass[i], None)
                probability = self.action_logp(
                    state, step.command_ordinal, step.selection, choice_prefixes=step.choice_prefixes,
                )
            if difference:
                targets = step.targets
                target = mx.stop_gradient(self._target_values(targets, next(aligned)))
                loss = mx.square(predictions[i] - target).mean()
            if private is not None:
                private_scenes.append((prepared[i], raw[i], readouts[i], private))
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
        public = split_packed_rows(self._encoded_entities(prepared), self._entity_starts(prepared))
        return self._critic_values(tuple(zip(prepared, public, readout_rows, critic_inputs, strict=True)))

    def _critic_values(self, scenes: Sequence[_CriticScene]) -> mx.array:
        assert self.critic is not None
        public, histories, enemies, nodes, private = [], [], [], [], []
        for item, entities, history, inputs in scenes:
            enemy_section = node_section = entities[:0]
            offset = 0
            for name, count in item.decision.sections:
                if name == "enemies":
                    enemy_section = entities[offset:offset + count]
                elif name == "map_nodes":
                    node_section = entities[offset:offset + count]
                offset += count
            public.append(entities)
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
        return RecipeTrainingMemory(
            active_bytes=active_bytes, gradient_bytes=gradient_bytes, width=self.entities.width,
            heads=heads, scene_layers=len(self._scene_programs.order),
            successor_layers=len(self._successor_programs.order),
            scene_hidden=scene_hidden, scene_compute_bytes=self.entities.compute_dtype.size,
            history_slots=history.slots, history_layers=len(history.mingru.layers),
            history_hidden=history.pool_out.weight.shape[1],
            critic_width=self.entities.width if critic is not None else 0,
            critic_heads=heads if critic is not None else 0,
            critic_layers=critic.layers if critic is not None else 0,
            critic_feed_forward=scene_hidden if critic is not None else 0,
            critic_readout=((critic.readout_hidden_width or scene_hidden) * critic.readout_layers
                            if critic is not None else 0),
            history_width=history.width, history_heads=history.pooling_attention.num_heads,
            embedding_width=self.entities.embedding_width,
        )

    def training_memory_work(
        self, steps: Sequence[RecipeStep], *, include_policy: Sequence[bool], include_difference: Sequence[bool],
        include_critic: Sequence[bool] | None = None,
    ) -> tuple[RecipeDecisionWork, ...]:
        work = []
        for step, policy, difference in zip(steps, include_policy, include_difference, strict=True):
            public_rows = step.decision.entities.row_count
            history_rows = step.history_before.row_count + step.history_after.row_count + 1
            observed = step.observed
            pool_rows = (1 + len(step.targets) if observed is None else
                         1 + len(observed.before) + len(observed.after) + len(step.targets.removed_rows))
            difference = difference and bool(step.targets)
            base = successor = auxiliary = 0
            if policy or difference:
                base = public_rows + self._entity_offset
                auxiliary += len(step.decision.relations)
            if policy:
                domain = step.decision.routes
                assert domain is not None
                auxiliary += sum(1 + len(route.operands) for route in domain.actions) + int(domain.choice is not None)
                prefix_rows = sum(len(picks) + len(legal) for picks, legal, _ in step.choice_prefixes if len(legal) > 1)
                if prefix_rows:
                    parent = step.action
                    auxiliary += prefix_rows + 1 + (len(parent.operands) if parent is not None else 0)
            if difference:
                domain = step.decision.routes
                assert domain is not None
                action = step.action
                choice = domain.choice if action is None else action.choice
                operands = len(action.operands) if action is not None else 0
                successor = base + 1 + operands + int(choice is not None) + len(step.selection or ())
                auxiliary += 2 * len(step.targets)
            work.append(RecipeDecisionWork(
                history_rows, pool_rows, base, ((base + 31) // 32 * 32) ** 2, auxiliary,
                successor_rows=successor, successor_pairs=((successor + 31) // 32 * 32) ** 2, public_rows=public_rows,
                successor_readout_rows=len(step.targets) if difference else 0,
            ))
        return tuple(work)
