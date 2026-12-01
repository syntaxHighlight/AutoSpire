"""Shared scene Transformer, complete legal actions, and causal recipe training."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from itertools import accumulate, pairwise, repeat
from math import sqrt
from typing import cast

import mlx.core as mx
from mlx import nn

from autospire.json_types import JSONObject
from autospire.recipes import (
    DecisionRecipes,
    RecipeAction,
    RecipeChoice,
    RecipeError,
    RecipeRowGroup,
)
from autospire.rloo import TrainingLossRequest
from kernels.mlx_scene_attention import packed_scene_attention

from .history import CausalCache, HistoryTransformer, RecurrentPrefix
from .layers import (
    PackedStackParameters,
    PackedStackStructure,
    TransformerStack,
    feed_forward_width,
    packed_stack,
    pad_tokens,
)
from .recipe_batching import RecipeDecisionWork, RecipeTrainingMemory
from .recipe_batching import scene_capacity as _scene_capacity
from .recipe_embedding import EntityRecipeEncoder, segmented_embedding, split_packed_rows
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
)

__all__ = [
    "PreparedRecipeDecision", "RecipePolicy", "RecipePolicyDecision", "RecipePolicySample", "RecipeSelection",
    "RecipeStep", "RecipeTargets", "forced_recipe_action",
]

type _Losses = tuple[list[mx.array | None], list[mx.array | None]]
type _SceneFunction = Callable[[mx.array, mx.array, PackedStackParameters], mx.array]

type _StepMetadata = tuple[RecipeStep, bool, bool]


@dataclass(frozen=True, slots=True)
class _SuccessorAction:
    action: RecipeAction | None
    choice: RecipeChoice | None
    selection: RecipeSelection

    @property
    def operand_slots(self) -> int:
        return 0 if self.action is None else min(2 - int(self.choice is not None), len(self.action.operands))

    @property
    def added_rows(self) -> int:
        return 1 + self.operand_slots + int(self.choice is not None)


type _SceneView = tuple[int, _SuccessorAction | None]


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
    entity_vectors: mx.array
    root_contexts: mx.array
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


@dataclass(frozen=True, slots=True, eq=False)
class _PickPrefix:
    context: mx.array
    selected: mx.array
    count: int = 0


class RecipePolicy(nn.Module):
    def __init__(
        self, table_size: int, width: int, *, operations: Sequence[str], roles: Sequence[str],
        categories: Sequence[str] = (), relation_kinds: Sequence[str] = (),
        compute_dtype: mx.Dtype | str = mx.float32, heads: int = 1, layers: int = 1,
        feed_forward: int | None = None,
        history_slots: int = 1, history_layers: int = 1, history_architecture: str = "mingru",
        decoder_layers: int = 1,
    ) -> None:
        super().__init__()
        self.entities = EntityRecipeEncoder(table_size, width, compute_dtype)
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
        self.pick_count_weight = mx.zeros((width,))
        self.relation_source = nn.Linear(width, width, bias=False)
        self.relation_target = nn.Linear(width, width, bias=False)
        hidden = feed_forward_width(width, heads, layers, feed_forward)
        if feed_forward is None:
            tile = 32 if width % 32 == 0 else 1
            hidden = tile * round(2 * hidden / (3 * tile))
        self.scene = TransformerStack(width, heads, layers, hidden, causal=False, swiglu=True, rms_norm=True)
        self._scene_programs = _ScenePrograms(self.scene.packed_structure(), width // heads)
        self.scene_query = mx.random.normal((1, width), scale=width**-0.5)
        self.context_projection = nn.Linear(width, width)
        self.score = nn.Linear(width, 1, bias=False)
        self.prefix_layers = [nn.Linear(width, width) for _ in range(decoder_layers)]
        self.next_row = nn.Linear(width, width)
        self.removed = mx.random.normal((width,), scale=width**-0.5)
        self.history_before = nn.Linear(width, width, bias=False)
        self.history_after = nn.Linear(width, width, bias=False)
        self.history = HistoryTransformer(width=width, heads=heads, layers=history_layers, slots=history_slots,
                                          architecture=history_architecture)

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
    ) -> _SuccessorAction:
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
        routes = prepared.decision.routes
        assert routes is not None
        action = routes.actions[ordinal] if ordinal < len(routes.actions) else None
        return _SuccessorAction(action, choice, selection)

    def _conditioned_scene(self, base: mx.array, entities: mx.array, chosen: _SuccessorAction) -> mx.array:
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
            control = self.controls.weight[1 if selection is None else 2]
            arguments.append(control)
            if selection:
                rows = mx.array([1 + self.history.slots + choice.rows[pick] for pick in selection])
                role = self.controls.weight[3]
                if choice.ordered:
                    role = role + mx.arange(1, len(selection) + 1)[:, None] * self.position_weight
                # Each selected world row receives a typed message from the completion slot.
                world = base.astype(mx.float32)
                message = mx.tanh(self.relation_source(world[rows]) + self.relation_target(control) + role)
                base = world.at[rows].add(message)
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
        raw_parts = related_parts
        if related is not inputs and any(action is not None for _, action in views):
            raw_parts = split_packed_rows(inputs, input_starts)
        pooled = iter(self._pool_piles(related, [
            (input_starts[i], layout) for i, action in views
            if action is None and (layout := prepared[i].policy_scene) is not None
        ]))
        tokens = []
        for i, action in views:
            scene = related_parts[i]
            if action is None and (layout := prepared[i].policy_scene) is not None:
                scene = mx.concatenate((scene[mx.array(layout.kept, dtype=mx.uint32)], next(pooled)))
            scene = mx.concatenate((self.scene_query, readouts[i], scene)).astype(self.entities.compute_dtype)
            if action is not None:
                scene = self._conditioned_scene(scene, raw_parts[i], action)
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
        return RecipePolicyDecision(entities, contexts, self._log_probs(contexts), item.choices, item, history)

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
        return nn.log_softmax(self.score(mx.tanh(values)).squeeze(-1))

    def _options(self, state: RecipePolicyDecision, choice: RecipeChoice) -> mx.array:
        layout = state.prepared.policy_scene
        positions = choice.rows if layout is None else tuple(layout.positions[row] for row in choice.rows)
        rows = state.entity_vectors[mx.array(positions, dtype=mx.uint32)] + self.controls.weight[3]
        return mx.concatenate((self.controls.weight[1:3], rows))

    @staticmethod
    def _option_index(token: RecipeChoiceToken) -> int:
        if isinstance(token, int):
            return token + 2
        return 0 if token == "cancel" else 1

    def _choice_scores(self, prefix: _PickPrefix, options: mx.array) -> mx.array:
        context = prefix.context
        if prefix.count:
            context = context + prefix.selected / prefix.count + prefix.count * self.pick_count_weight
        return self.score(mx.tanh(context + options)).squeeze(-1)

    def _choice_probs(
        self, prefix: _PickPrefix, options: mx.array, tokens: tuple[RecipeChoiceToken, ...],
    ) -> mx.array:
        legal = options[mx.array([self._option_index(token) for token in tokens])]
        return nn.log_softmax(self._choice_scores(prefix, legal))

    def _pick(self, prefix: _PickPrefix, option: mx.array) -> _PickPrefix:
        return _PickPrefix(self._advance_vector(prefix.context, option), prefix.selected + option, prefix.count + 1)

    def _advance_vector(self, context: mx.array, option: mx.array) -> mx.array:
        for layer in self.prefix_layers:
            context = mx.tanh(layer(context) + option)
        return context

    def prefix_distribution(
        self, state: RecipePolicyDecision, command_ordinal: int, picks: tuple[int, ...] = (),
    ) -> tuple[tuple[RecipeChoiceToken, ...], mx.array]:
        if command_ordinal not in state.command_ordinals or (choice := state.choices[command_ordinal]) is None:
            raise RecipeError("Recipe route has no choice prefix")
        context = state.root_contexts[command_ordinal]
        prefix = _PickPrefix(context, mx.zeros_like(context))
        options = self._options(state, choice)
        picked: list[int] = []
        for pick in picks:
            if pick not in _successors(choice, picked):
                raise RecipeError("Recipe selection is outside the legal action prefix")
            prefix = self._pick(prefix, options[pick + 2])
            picked.append(pick)
        tokens = _successors(choice, picked)
        return tokens, self._choice_probs(prefix, options, tokens)

    def action_logp(
        self, state: RecipePolicyDecision, command_ordinal: int, selection: RecipeSelection = None,
    ) -> mx.array:
        if command_ordinal not in state.command_ordinals:
            raise RecipeError("Recipe command is outside the decision routes")
        context = state.root_contexts[command_ordinal]
        probability = state.root_log_probs[command_ordinal]
        choice = state.choices[command_ordinal]
        if choice is None:
            if selection is not None:
                raise RecipeError("Finite recipe route does not accept a selection")
        else:
            prefix = _PickPrefix(context, mx.zeros_like(context))
            options = self._options(state, choice)
            for legal, token in _selected_steps(choice, selection):
                if len(legal) > 1:
                    probability = probability + self._choice_probs(prefix, options, legal)[legal.index(token)]
                if isinstance(token, int):
                    prefix = self._pick(prefix, options[token + 2])
        return probability

    def _draw_suffix(
        self, state: RecipePolicyDecision, ordinal: int, choice: RecipeChoice, key: mx.array,
    ) -> tuple[mx.array, mx.array]:
        """Device-side legality masks match the teacher-forced prefix rules, including repeated positions."""
        options = self._options(state, choice)
        size = len(choice.rows)
        candidates = mx.arange(size)
        used = mx.zeros((size,), dtype=mx.bool_)
        last = mx.array(-1)
        ranks = mx.array(choice.order_groups, dtype=mx.int32)
        if choice.order_groups:
            # Nondecreasing picks have used no positions above the last rank.
            remaining = mx.array([sum(other >= rank for other in choice.order_groups) for rank in choice.order_groups])
        last_rank = mx.array(-1)
        used_at_rank = mx.array(0)
        context = state.root_contexts[ordinal]
        prefix = _PickPrefix(context, mx.zeros_like(context))
        live = mx.array(True)
        probability = mx.array(0.0)
        record: list[mx.array] = []
        # Include the terminal draw: a zero-maximum route may accept cancel as well as submit.
        for count in range(choice.maximum + 1):
            cards = mx.full((size,), count < choice.maximum, dtype=mx.bool_)
            needed = max(1, choice.minimum - count)
            if not choice.ordered:
                cards = cards & (candidates >= last + int(not choice.allow_repeated))
                if not choice.allow_repeated:
                    cards = cards & (candidates <= size - needed)
            else:
                if not choice.allow_repeated:
                    cards = cards & ~used
                if choice.order_groups:
                    cards = cards & (ranks >= last_rank)
                    if not choice.allow_repeated:
                        cards = cards & (remaining - mx.where(ranks == last_rank, used_at_rank, 0) >= needed)
            allowed = mx.concatenate((mx.stack((live & (count == 0 and choice.cancelable),
                                                ~live | (count >= choice.minimum))), live & cards))
            scores = self._choice_scores(prefix, options)
            logp = nn.log_softmax(mx.where(allowed, scores, -mx.inf))
            key, draw = mx.random.split(key)
            index = mx.random.categorical(logp, key=draw)
            record.append(index)
            probability = probability + logp[index]
            if count < choice.maximum:
                last = index - 2
                used = used | (candidates == last)
                if choice.order_groups:
                    rank = ranks[mx.maximum(last, 0)]
                    used_at_rank = mx.where(rank == last_rank, used_at_rank + 1, 1)
                    last_rank = rank
                live = live & (index >= 2)
                # Once terminal, only padding submits are legal and their logp is zero.
                prefix = self._pick(prefix, options[index])
        return mx.stack(record), probability

    def sample_batch(
        self, states: Sequence[RecipePolicyDecision], keys: Sequence[mx.array],
    ) -> tuple[RecipePolicySample, ...]:
        if not states:
            return ()
        records: list[mx.array] = []
        probabilities: list[mx.array] = []
        for state, key in zip(states, keys, strict=True):
            key, draw = mx.random.split(key)
            ordinal = (mx.random.categorical(state.root_log_probs, key=draw)
                       if len(state.choices) > 1 else mx.array(0))
            probability = state.root_log_probs[ordinal]
            count = max((choice.maximum + 1 for choice in state.choices if choice is not None), default=0)
            suffix = mx.full((count,), 1, dtype=mx.int32)
            for i, choice in enumerate(state.choices):
                if choice is not None:
                    chosen, delta = self._draw_suffix(state, i, choice, key)
                    suffix = mx.where(ordinal == i, mx.pad(chosen, (0, count - len(chosen)), constant_values=1), suffix)
                    probability = probability + mx.where(ordinal == i, delta, 0)
            records.append(mx.concatenate((ordinal[None], suffix)))
            probabilities.append(probability)
        record = mx.concatenate(records)
        mx.eval(record, probabilities)
        codes = cast(list[int], record.tolist())
        samples = []
        offset = 0
        for state, row, probability in zip(states, records, probabilities, strict=True):
            ordinal = codes[offset]
            selection: RecipeSelection = None
            if state.choices[ordinal] is not None and codes[offset + 1] != 0:
                selected = []
                for code in codes[offset + 1:offset + len(row)]:
                    if code < 2:
                        break
                    selected.append(code - 2)
                selection = tuple(selected)
            samples.append(RecipePolicySample(ordinal, selection, probability))
            offset += len(row)
        return tuple(samples)

    def sample(self, state: RecipePolicyDecision, key: mx.array) -> RecipePolicySample:
        return self.sample_batch((state,), (key,))[0]

    def _prediction(self, conditioned: mx.array, rows: tuple[int, ...]) -> mx.array:
        positions = mx.array(rows, dtype=mx.uint32) + (1 + self.history.slots)
        return self.next_row(conditioned[positions].astype(mx.float32))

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

    def _settled_vectors(self, steps: Sequence[RecipeStep]) -> mx.array:
        groups = [group for step in steps for group in (step.history_before, step.history_after)]
        batch = self.entities.prepare_batch(groups)
        encoded = self.entities.encode_prepared(batch).astype(mx.float32)
        offsets = tuple(accumulate(batch.row_counts, initial=0))
        starts = offsets[:-1:2]
        contexts = self._roots(self._routes([step.action for step in steps], settled_rows=starts), encoded)
        # Advance only choices that actually contain a pick at this depth.
        max_picks = max(step.history_picks for step in steps)
        for depth in range(max_picks):
            live = [i for i, step in enumerate(steps) if step.history_picks > depth]
            picked = mx.array([starts[i] + steps[i].history_operand_rows + depth for i in live])
            owners = mx.array(live)
            contexts[owners] = self._advance_vector(contexts[owners], encoded[picked] + self.controls.weight[3])
        choices = [i for i, step in enumerate(steps) if (action := step.action) is None or action.choice is not None]
        if choices:
            owners = mx.array(choices)
            controls = self.controls(mx.array([1 if steps[i].selection is None else 2 for i in choices]))
            contexts[owners] = self._advance_vector(contexts[owners], controls)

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
        if self.history.recurrent is None:
            updated = [self.history.extend_cache(entry.cache, entry.steps) for entry in prefixes]
        else:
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
    ) -> tuple[list[_StepMetadata], list[int], list[PreparedRecipeDecision], list[_SceneView]]:
        metadata = [(steps[pos], policy, difference and bool(steps[pos].targets))
                    for steps, positions, flags, difference in requests for pos, policy in zip(positions, flags, strict=True)]
        active = [i for i, (_, policy, difference) in enumerate(metadata) if policy or difference]
        steps = (metadata[i][0] for i in active)
        prepared = [step.prepared or self.prepare_decision(step.decision) for step in steps]
        views: list[_SceneView] = []
        for i, index in enumerate(active):
            step, policy, difference = metadata[index]
            if policy:
                views.append((i, None))
            if difference:
                views.append((i, self._successor_action(prepared[i], step.command_ordinal, step.selection)))
        return metadata, active, prepared, views

    def training_batch_losses(
        self, requests: Sequence[TrainingLossRequest[RecipeStep]], *, readout_rows: Sequence[mx.array] | None = None,
    ) -> list[_Losses]:
        metadata, active, prepared, views = self._training_plan(requests)
        readouts = self._training_readouts(requests, readout_rows)
        weights, pack = self._scene_inputs(prepared, [readouts[i] for i in active], online=False, views=views)
        # Keep the forward and its activations in the joint training graph.
        encoded = self._scene_programs.run(pack.tokens, pack.offsets, weights, pack.starts)
        outputs = self._unpack_views(pack, encoded)
        return self._training_terms(requests, metadata, prepared, outputs)

    def _training_terms(
        self, requests: Sequence[TrainingLossRequest[RecipeStep]], metadata: Sequence[_StepMetadata],
        prepared: Sequence[PreparedRecipeDecision], outputs: Sequence[mx.array],
    ) -> list[_Losses]:
        decisions = iter(prepared)
        views = iter(outputs)
        targets = [step.targets.sparse_after for step, _, difference in metadata if difference]
        packed = self.entities.prepare_batch(targets)
        encoded = self.entities.encode_prepared(packed).astype(mx.float32)
        aligned = iter(accumulate(packed.row_counts, initial=0))
        start = next(aligned)
        terms: list[tuple[mx.array | None, mx.array | None]] = []
        for step, policy, difference in metadata:
            if not (policy or difference):
                terms.append((None, None))
                continue
            item = next(decisions)
            probability = None
            if policy:
                state = self._read_decision(item, next(views), None)
                probability = self.action_logp(state, step.command_ordinal, step.selection)
            loss = None
            if difference:
                end = next(aligned)
                target = mx.stop_gradient(self._target_values(step.targets, encoded[start:end]))
                prediction = self._prediction(next(views), (*step.targets.before_rows, *step.targets.removed_rows))
                loss = mx.square(prediction - target).mean()
                start = end
            terms.append((probability, loss))
        result: list[_Losses] = []
        offset = 0
        for _, positions, _, _ in requests:
            block = terms[offset:offset + len(positions)]
            result.append(([probability for probability, _ in block], [loss for _, loss in block]))
            offset += len(positions)
        return result

    def training_memory(self, active_bytes: int, gradient_bytes: int) -> RecipeTrainingMemory:
        history = self.history
        if (recurrent := history.recurrent) is not None:
            history_layers = len(recurrent.layers)
        else:
            assert history.temporal is not None
            history_layers = len(history.temporal.blocks)
        layer = self.scene.blocks[0]
        return RecipeTrainingMemory(
            active_bytes=active_bytes, gradient_bytes=gradient_bytes, width=self.entities.width,
            heads=layer.self_attention.num_heads, scene_layers=len(self.scene.blocks),
            scene_hidden=layer.feed_forward_out.weight.shape[1], scene_compute_bytes=self.entities.compute_dtype.size,
            history_slots=history.slots, history_layers=history_layers, history_hidden=history.pool_out.weight.shape[1],
            history_architecture=("mingru" if history.mingru is not None else
                                  "gru" if history.gru is not None else "transformer"),
        )

    def training_memory_work(
        self, steps: Sequence[RecipeStep], *, include_policy: Sequence[bool], include_difference: Sequence[bool],
    ) -> tuple[RecipeDecisionWork, ...]:
        work = []
        for step, policy, difference in zip(steps, include_policy, include_difference, strict=True):
            history_rows = step.history_before.row_count + step.history_after.row_count + 1
            observed = step.observed
            pool_rows = (1 + len(step.targets) if observed is None else
                         1 + len(observed.before) + len(observed.after) + len(step.targets.removed_rows))
            difference = difference and bool(step.targets)
            if not policy and not difference:
                work.append(RecipeDecisionWork(history_rows, pool_rows, 0, 0, 0))
                continue
            domain = step.decision.routes
            assert domain is not None
            action = step.action
            choice = domain.choice if action is None else action.choice
            base = step.decision.entities.row_count + self.history.slots + 1
            lengths = []
            auxiliary = 0
            if policy:
                prepared = step.prepared
                layout = policy_scene_rows(step.decision) if prepared is None else prepared.policy_scene
                lengths.append(base if layout is None else layout.row_count + self.history.slots + 1)
                if prepared is not None:
                    routes = prepared.actions
                    auxiliary = len(routes.operations) + sum(len(route.owners) for route in
                                                              (routes.row, routes.scalar, routes.category))
                else:
                    auxiliary = sum(1 + len(route.operands) for route in domain.actions) + int(domain.choice is not None)
                if choice is not None:
                    auxiliary += len(choice.rows) * (len(step.selection or ()) + 1)
                if layout is not None:
                    # Pooling still reads and propagates gradients to all raw rows.
                    auxiliary += step.decision.entities.row_count
            if difference:
                lengths.append(base + _SuccessorAction(action, choice, step.selection).added_rows)
                auxiliary += 2 * len(step.targets)
            auxiliary += len(step.decision.relations)
            pairs = sum(((length + 31) // 32 * 32) ** 2 for length in lengths)
            work.append(RecipeDecisionWork(history_rows, pool_rows, sum(lengths), pairs, auxiliary))
        return tuple(work)
