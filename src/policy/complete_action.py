"""Observation-local complete actions and the lightweight conditional output path."""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from encoding.compilation import (
    compile_inference_function,
    compile_training_function,
    inference_input,
)
from encoding.swiglu import swiglu
from game.action_structure import ACTION_SYMBOLS, ActionStructure
from game.observation import ProtocolError
from game.selection_order import SelectionOrder
from policy.tensor_batching import _pad_rows

ActionRole = Literal['operation', 'source', 'target', 'selected', 'stop', 'tool', 'x', 'y']
ROLES: tuple[ActionRole, ...] = ('operation', 'source', 'target', 'selected', 'stop', 'tool', 'x', 'y')


def _inference_query_input(value: Tensor, axes: tuple[int, ...], *,
                           object_axis: int | None = None) -> Tensor:
    """Keep cheap singleton/empty query-head graphs instead of computing dummy rows.

    Other variable sizes retain the shared minimal padding, including singleton
    object/candidate axes. Empty objects can then skip read attention altogether.
    """
    dynamic = tuple(axis for axis in axes
                    if not (axis == 0 and value.shape[axis] == 1)
                    and not (axis == object_axis and value.shape[axis] == 0))
    return inference_input(value, dynamic)


@dataclass(frozen=True)
class ActionReference:
    role: Literal['source', 'target', 'selected']
    reference: str


@dataclass(frozen=True)
class CompleteAction:
    """One executable decision; references belong to its preceding Scene only."""

    operation: str
    references: tuple[ActionReference, ...] = ()
    selection_order: SelectionOrder = 'unknown'

    def __post_init__(self) -> None:
        if self.operation not in ACTION_SYMBOLS:
            raise ProtocolError('unknown complete action operation')
        if any(not item.reference or item.reference in ACTION_SYMBOLS for item in self.references):
            raise ProtocolError('invalid complete action object reference')
        roles = tuple(item.role for item in self.references)
        if self.operation == 'select_cards':
            if any(role != 'selected' for role in roles) or len({
                item.reference for item in self.references}) != len(self.references):
                raise ProtocolError('invalid ordered action selection')
        elif roles != ('source', 'target')[:len(roles)] or len(roles) > 2:
            raise ProtocolError('invalid ordinary action roles')

    @property
    def source(self) -> str | None:
        return next((item.reference for item in self.references if item.role == 'source'), None)

    @property
    def target(self) -> str | None:
        return next((item.reference for item in self.references if item.role == 'target'), None)

    @property
    def selected(self) -> tuple[str, ...]:
        return tuple(item.reference for item in self.references if item.role == 'selected')

    @property
    def count(self) -> int:
        return len(self.references)

    @classmethod
    def from_tokens(cls, tokens: tuple[str, ...], structure: ActionStructure) -> 'CompleteAction':
        structure.complete_command(structure.cursor(tokens), revision=structure.revision)
        operation = tokens[0]
        if operation == 'select_cards':
            refs = tuple(ActionReference('selected', ref)
                         for ref in structure.canonical_selected(tokens[1:-1]))
        else:
            refs = tuple(ActionReference('source' if i == 0 else 'target', ref)
                         for i, ref in enumerate(tokens[1:]))
        return cls(operation, refs, structure.selection_order)

    def tokens(self) -> tuple[str, ...]:
        result = (self.operation, *(item.reference for item in self.references))
        return (*result, 'finish') if self.operation == 'select_cards' else result


def action_role(prefix: tuple[str, ...]) -> ActionRole:
    if not prefix:
        return 'operation'
    if prefix[0] == 'select_cards':
        return 'selected'
    return 'source' if len(prefix) == 1 else 'target'


class SwiGLU(nn.Module):
    def __init__(self, dimension: int, input_dimension: int | None = None) -> None:
        super().__init__()
        hidden = math.ceil((8 * dimension / 3) / 8) * 8
        self.up = nn.Linear(input_dimension or dimension, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, dimension, bias=False)

    def forward(self, value: Tensor) -> Tensor:
        gate, content = self.up(value).chunk(2, dim=-1)
        output: Tensor = self.down(swiglu(gate, content))
        return output


class ConditionalActionHead(nn.Module):
    """Read all current objects, then match only the legal candidates.

    Read attention and candidate matching have independent keys. Prefix updates
    share their parameters for operations, sources, and targets.
    """

    def __init__(self, dimension: int, object_dimension: int, heads: int,
                 context_dimension: int | None = None) -> None:
        super().__init__()
        context_dimension = dimension if context_dimension is None else context_dimension
        self.context = (nn.Identity() if context_dimension == dimension else
                        nn.Linear(context_dimension, dimension, bias=False))
        self.operations = nn.Embedding(len(ACTION_SYMBOLS), dimension)
        self.roles = nn.Embedding(len(ROLES), dimension)
        self.objects = nn.Linear(object_dimension, dimension, bias=False)
        self.read = nn.MultiheadAttention(dimension, heads, dropout=0, batch_first=True)
        self.read_norm = nn.LayerNorm(dimension)
        self.ffn_norm = nn.LayerNorm(dimension)
        self.ffn = SwiGLU(dimension)
        self.condition = SwiGLU(dimension, 2 * dimension)
        self.score_key = nn.Linear(dimension, dimension, bias=False)
        self.score_query = nn.Linear(dimension, dimension, bias=False)
        self._inference_prepare: Callable[[Tensor, Tensor], tuple[Tensor, ...]] | None = None
        self._inference_read: Callable[[Tensor, Tensor, Tensor, Tensor, Tensor], Tensor] | None = None
        self._inference_score: Callable[[Tensor, Tensor], Tensor] | None = None
        self._inference_advance: Callable[[Tensor, Tensor], Tensor] | None = None

    def set_inference_compilation(self, enabled: bool) -> None:
        """Compile the shared tensor stages used by online active-row decoding."""
        device = self.objects.weight.device
        self._inference_prepare = (compile_inference_function(
            self._prepare_batch, device=device) if enabled else None)
        self._inference_read = (compile_inference_function(
            self._read_batch, device=device) if enabled else None)
        self._inference_score = (compile_inference_function(
            self._scores_batch, device=device) if enabled else None)
        self._inference_advance = (compile_inference_function(
            self.advance, device=device) if enabled else None)

    def _prepare_batch(self, context: Tensor, raw_objects: Tensor) -> tuple[Tensor, ...]:
        # An Identity context adapter aliases the caller's Trace output. Online
        # prefix transitions own mutable working queries, never that input.
        query = self.context(context).clone()
        objects = self.objects(raw_objects)
        operations = self.operations.weight.to(query.dtype)[None].expand(len(query), -1, -1)
        table = torch.cat((operations, objects.to(query.dtype)), dim=1)
        dimension, heads = query.shape[-1], self.read.num_heads
        weight, bias = self.read.in_proj_weight, self.read.in_proj_bias
        assert weight is not None and bias is not None
        key, value = F.linear(objects, weight[dimension:], bias[dimension:]).chunk(2, dim=-1)
        shape = (len(query), raw_objects.shape[1], heads, dimension // heads)
        # Materialize head-major K/V once here, rather than copying transposed
        # views at every subsequent compiled read boundary.
        return (query, table, key.reshape(shape).transpose(1, 2).contiguous(),
                value.reshape(shape).transpose(1, 2).contiguous(), self.score_key(table))

    def prepare_batch(self, context: Tensor, raw_objects: Tensor) -> tuple[Tensor, ...]:
        function = (self._inference_prepare if not self.training and not torch.is_grad_enabled()
                    else None) or self._prepare_batch
        if function is self._inference_prepare:
            count, objects = raw_objects.shape[:2]
            query, table, key, value, score_keys = function(
                _inference_query_input(context, (0,)),
                _inference_query_input(raw_objects, (0, 1), object_axis=1))
            width = len(ACTION_SYMBOLS) + objects
            return (query[:count], table[:count, :width], key[:count, :, :objects],
                    value[:count, :, :objects], score_keys[:count, :width])
        return function(context, raw_objects)

    def _read_batch(self, query: Tensor, key: Tensor, value: Tensor,
                    valid: Tensor, roles: Tensor) -> Tensor:
        query = query + self.roles(roles).to(query.dtype)
        if key.shape[2]:
            dimension = query.shape[-1]
            weight, bias = self.read.in_proj_weight, self.read.in_proj_bias
            assert weight is not None and bias is not None
            projected = F.linear(self.read_norm(query), weight[:dimension], bias[:dimension])
            projected = projected.reshape(len(query), self.read.num_heads, 1, -1)
            has_objects = valid.any(-1)
            readable = valid | ~has_objects[:, None]
            mask = query.new_zeros(valid.shape).masked_fill(~readable, -float('inf'))
            update = F.scaled_dot_product_attention(projected, key, value,
                                                    attn_mask=mask[:, None, None])
            update = update.reshape_as(query)
            update = F.linear(update, self.read.out_proj.weight, self.read.out_proj.bias)
            query = query + update * has_objects[:, None]
        output: Tensor = query + self.ffn(self.ffn_norm(query))
        return output

    def read_batch(self, query: Tensor, key: Tensor, value: Tensor,
                   valid: Tensor, roles: Tensor) -> Tensor:
        function = (self._inference_read if not self.training and not torch.is_grad_enabled()
                    else None) or self._read_batch
        if function is self._inference_read:
            count = len(query)
            return function(
                _inference_query_input(query, (0,)),
                _inference_query_input(key, (0, 2), object_axis=2),
                _inference_query_input(value, (0, 2), object_axis=2),
                _inference_query_input(valid, (0, 1), object_axis=1),
                _inference_query_input(roles, (0,)))[:count]
        return function(query, key, value, valid, roles)

    def _scores_batch(self, query: Tensor, candidate_keys: Tensor) -> Tensor:
        scores: Tensor = (candidate_keys * self.score_query(query)[:, None]).sum(-1)
        return scores / math.sqrt(query.shape[-1])

    def scores_batch(self, query: Tensor, candidate_keys: Tensor) -> Tensor:
        function = (self._inference_score if not self.training and not torch.is_grad_enabled()
                    else None) or self._scores_batch
        if function is self._inference_score:
            count, candidates = candidate_keys.shape[:2]
            return function(_inference_query_input(query, (0,)),
                            _inference_query_input(candidate_keys, (0, 1)))[:count, :candidates]
        return function(query, candidate_keys)

    def advance_batch(self, query: Tensor, selected: Tensor) -> Tensor:
        function = (self._inference_advance if not self.training and not torch.is_grad_enabled()
                    else None) or self.advance
        if function is self._inference_advance:
            return function(_inference_query_input(query, (0,)),
                            _inference_query_input(selected, (0,)))[:len(query)]
        return function(query, selected)

    def read_query(self, query: Tensor, objects: Tensor, role: ActionRole) -> Tensor:
        query = query + self.roles.weight[ROLES.index(role)].to(query.dtype)
        if len(objects):
            update, _ = self.read(self.read_norm(query)[None, None], objects[None],
                                  objects[None], need_weights=False)
            query = query + update[0, 0]
        output: Tensor = query + self.ffn(self.ffn_norm(query))
        return output

    def prepare_read(self, objects: Tensor) -> tuple[Tensor, Tensor] | None:
        """Project one context's read K/V once for incremental action decoding."""
        if not len(objects):
            return None
        dimension = objects.shape[-1]
        weight, bias = self.read.in_proj_weight, self.read.in_proj_bias
        assert weight is not None and bias is not None
        key, value = F.linear(objects, weight[dimension:], bias[dimension:]).chunk(2, dim=-1)
        heads = self.read.num_heads
        return (key.reshape(-1, heads, dimension // heads).transpose(0, 1)[None],
                value.reshape(-1, heads, dimension // heads).transpose(0, 1)[None])

    def read_prepared(self, query: Tensor, prepared: tuple[Tensor, Tensor] | None,
                      role: ActionRole) -> Tensor:
        query = query + self.roles.weight[ROLES.index(role)].to(query.dtype)
        if prepared is not None:
            dimension = query.shape[-1]
            weight, bias = self.read.in_proj_weight, self.read.in_proj_bias
            assert weight is not None and bias is not None
            projected = F.linear(self.read_norm(query), weight[:dimension], bias[:dimension])
            projected = projected.reshape(1, self.read.num_heads, 1, -1)
            update = F.scaled_dot_product_attention(projected, *prepared).reshape(dimension)
            query = query + F.linear(update, self.read.out_proj.weight, self.read.out_proj.bias)
        output: Tensor = query + self.ffn(self.ffn_norm(query))
        return output

    def advance(self, query: Tensor, selected: Tensor) -> Tensor:
        output: Tensor = query + self.condition(torch.cat((query, selected), dim=-1))
        return output

    def scores(self, query: Tensor, candidates: Tensor) -> Tensor:
        output: Tensor = self.score_key(candidates).mv(self.score_query(query)) / math.sqrt(query.shape[-1])
        return output

    def objectless_stage_logits(self, context: Tensor, raw_objects: Tensor, valid: Tensor,
                               paths: Tensor, stages: Tensor, active: Tensor,
                               candidates: Tensor, source_tokens: Tensor, source_slots: Tensor,
                               enabled: tuple[bool, bool]) -> Tensor:
        """Keep the no-object graph separate, including its unused parameters.

        This distinct compile entry avoids mixing the absent-read branch with
        dynamic object counts in the same Dynamo cache. No fake objects enter
        autograd, so absent read/projection parameters keep their None gradients.
        """
        return self.fixed_stage_logits(context, raw_objects, valid, paths, stages, active,
                                       candidates, source_tokens, source_slots, enabled)

    def fixed_stage_logits(self, context: Tensor, raw_objects: Tensor, valid: Tensor,
                           paths: Tensor, stages: Tensor, active: Tensor,
                           candidates: Tensor, source_tokens: Tensor, source_slots: Tensor,
                           enabled: tuple[bool, bool]) -> Tensor:
        """Score bounded ordinary requests at operation/source/target stages.

        Paths have shape [contexts, requests, 2]; stages and active select the
        requested prefix and valid rows. Source tokens have their own capacity
        and requests gather their unique operation prefix through source slots.
        Selection uses the source stage with its own role. Physical shapes
        depend on capacities, never prefix-tree frontiers. Object projections,
        read K/V, and common prefix states are shared by all requests.
        """
        objects = self.objects(raw_objects).to(context.dtype)
        operations = self.operations.weight.to(context.dtype)[None].expand(context.shape[0], -1, -1)
        table = torch.cat((operations, objects), dim=1) if objects.shape[1] else operations
        dimension = context.shape[-1]
        heads = self.read.num_heads
        head_dimension = dimension // heads
        weight = self.read.in_proj_weight
        bias = self.read.in_proj_bias
        assert weight is not None and bias is not None
        has_objects = valid.any(dim=1)
        if objects.shape[1]:
            key, value = F.linear(objects, weight[dimension:], bias[dimension:]).chunk(2, dim=-1)
            key = key.reshape(len(context), -1, heads, head_dimension).transpose(1, 2)
            value = value.reshape(len(context), -1, heads, head_dimension).transpose(1, 2)
            # Empty contexts must not run an all-masked softmax. Their complete
            # read update (including out-projection bias) is zero below.
            readable = valid | ~has_objects[:, None]
            read_mask = context.new_zeros(valid.shape).masked_fill(~readable, -float('inf'))
            read_mask = read_mask[:, None, None]

        def read(query: Tensor, roles: Tensor) -> Tensor:
            query = query + self.roles(roles).to(query.dtype)
            if objects.shape[1]:
                projected = F.linear(self.read_norm(query), weight[:dimension], bias[:dimension])
                projected = projected.reshape(len(context), -1, heads, head_dimension).transpose(1, 2)
                update = F.scaled_dot_product_attention(projected, key, value, attn_mask=read_mask)
                update = update.transpose(1, 2).reshape_as(query)
                update = F.linear(update, self.read.out_proj.weight, self.read.out_proj.bias)
                query = query + update * has_objects[:, None, None]
            output: Tensor = query + self.ffn(self.ffn_norm(query))
            return output

        rows = torch.arange(len(context), device=context.device)[:, None]
        root = read(context[:, None], torch.zeros_like(stages[:, :1]))
        query = root.expand(-1, paths.shape[1], -1)
        if enabled[0]:
            incoming = table[rows, source_tokens]
            source_role = torch.where(source_tokens == ACTION_SYMBOLS.index('select_cards'),
                                      ROLES.index('selected'), ROLES.index('source'))
            sources = read(self.advance(root.expand_as(incoming), incoming), source_role)
            source = sources[rows, source_slots]
            query = torch.where((stages == 0)[..., None], root, source)
            if enabled[1]:
                target = read(self.advance(source, table[rows, paths[:, :, 1]]),
                              torch.full_like(stages, ROLES.index('target')))
                query = torch.where((stages == 2)[..., None], target, query)
        keys = self.score_key(table)[rows[:, :, None], candidates]
        scores = (keys * self.score_query(query)[:, :, None]).sum(-1) / math.sqrt(dimension)
        result: Tensor = scores.masked_fill(~active[:, :, None], -float('inf'))
        return result


    def prefix_tree_logits(self, context: Tensor, raw_objects: Tensor, valid: Tensor,
                           levels: tuple[tuple[Tensor, bool], ...], candidates: Tensor,
                           requests: Tensor) -> Tensor:
        """Read each shared prefix once, reusing this call's object projections.

        A level row contains context, previous-level parent, incoming token and
        role indices. Its flag identifies aligned context/parent prefixes that
        can use views. Requests address nodes in concatenated levels.
        All tensors remain local to this call, including checkpoint recomputation.
        """
        objects = self.objects(raw_objects)
        operations = self.operations.weight.to(context.dtype)[None].expand(context.shape[0], -1, -1)
        table = torch.cat((operations, objects.to(context.dtype)), dim=1)
        dimension = context.shape[-1]
        heads = self.read.num_heads
        head_dimension = dimension // heads
        weight = self.read.in_proj_weight
        bias = self.read.in_proj_bias
        assert weight is not None and bias is not None
        if objects.shape[1]:
            # Match MultiheadAttention's packed K/V projection with shared input.
            key, value = F.linear(objects, weight[dimension:], bias[dimension:]).chunk(2, dim=-1)
            key = key.reshape(len(context), -1, heads, head_dimension).transpose(1, 2)
            value = value.reshape(len(context), -1, heads, head_dimension).transpose(1, 2)
            # MHA canonicalizes key padding to the pre-autocast query dtype.
            read_mask = context.new_zeros(valid.shape).masked_fill(~valid, -float('inf'))
            read_mask = read_mask[:, None, None]
        states: list[Tensor] = []
        for level, aligned in levels:
            scenes, parents, tokens, roles = level.unbind(1)
            if not states:
                query = context[:len(level)] if aligned else context.index_select(0, scenes)
            else:
                parent = states[-1][:len(level)] if aligned else states[-1].index_select(0, parents)
                query = self.advance(parent, table[scenes, tokens])
            query = query + self.roles(roles).to(query.dtype)
            if objects.shape[1]:
                projected = F.linear(self.read_norm(query), weight[:dimension], bias[:dimension])
                projected = projected.reshape(-1, heads, 1, head_dimension)
                update = F.scaled_dot_product_attention(
                    projected, key[:len(level)] if aligned else key.index_select(0, scenes),
                    value[:len(level)] if aligned else value.index_select(0, scenes),
                    attn_mask=read_mask[:len(level)] if aligned else read_mask.index_select(0, scenes))
                update = update.reshape(-1, dimension)
                query = query + F.linear(update, self.read.out_proj.weight, self.read.out_proj.bias)
            states.append(query + self.ffn(self.ffn_norm(query)))
        query = torch.cat(states).index_select(0, requests[:, 1])
        selected = table[requests[:, 0, None], candidates]
        keys = self.score_key(selected)
        scores: Tensor = torch.bmm(keys, self.score_query(query)[..., None]).squeeze(-1)
        return scores / math.sqrt(dimension)


class _ActionLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attention = nn.MultiheadAttention(128, 4, dropout=0, batch_first=True)
        self.norm = nn.LayerNorm(128)
        self.ffn_norm = nn.LayerNorm(128)
        self.ffn = SwiGLU(128)

    def forward(self, values: Tensor, padding: Tensor) -> Tensor:
        normalized = self.norm(values)
        update, _ = self.attention(normalized, normalized, normalized,
                                   key_padding_mask=padding, need_weights=False)
        values = values + update
        output: Tensor = values + self.ffn(self.ffn_norm(values))
        return output


def _positions(length: int, dimension: int, like: Tensor) -> Tensor:
    positions = torch.arange(length, device=like.device, dtype=torch.float32)[:, None]
    frequencies = torch.exp(torch.arange(0, dimension, 2, device=like.device,
                                        dtype=torch.float32) * (-math.log(10000) / dimension))
    angles = positions * frequencies
    return torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1).to(like.dtype)


class CompleteActionEncoder(nn.Module):
    """Bidirectional 128-wide, two-layer/four-head complete-action summary.

    Sinusoidal order/count encoding has no learned length table. Length buckets
    bound padded work, while individual long actions are never truncated.
    """

    def __init__(self, dimension: int, input_dimension: int | None = None) -> None:
        super().__init__()
        self.input = nn.Linear(input_dimension or dimension, 128, bias=False)
        self.roles = nn.Embedding(len(ROLES), 128)
        self.layers = nn.ModuleList([_ActionLayer(), _ActionLayer()])
        self.norm = nn.LayerNorm(128)
        self.output = nn.Linear(128, dimension, bias=False)
        self._compiled_stack: Callable[[Tensor, Tensor, Tensor, Tensor], Tensor] | None = None
        self._compiled_inference_stack: Callable[[Tensor, Tensor, Tensor, Tensor], Tensor] | None = None

    def set_compilation(self, enabled: bool) -> None:
        """Compile tensor projections and attention after Python action assembly."""
        self._compiled_stack = (compile_training_function(
            self._tensor_stack, device=self.input.weight.device, retain_graph=True,
        ) if enabled else None)
        self._compiled_inference_stack = (compile_inference_function(
            self._tensor_stack, device=self.input.weight.device) if enabled else None)

    def _tensor_stack(self, raw: Tensor, role_ids: Tensor, lengths: Tensor,
                      padding: Tensor) -> Tensor:
        projected = self.input(raw)
        # Autocast may change the projection dtype relative to raw inputs.
        positions = _positions(raw.shape[1] + 1, 128, projected)
        # Count contributes independently of position and order.
        counts = positions.index_select(0, lengths)[:, None]
        padded = (projected + self.roles(role_ids).to(projected.dtype)
                  + positions[None, :-1] + counts)
        for layer in self.layers:
            padded = layer(padded, padding)
        valid = (~padding).unsqueeze(-1)
        pooled = (self.norm(padded) * valid).sum(1) / lengths[:, None]
        output: Tensor = self.output(pooled)
        return output

    def forward(self, values: Sequence[Tensor], roles: Sequence[tuple[ActionRole, ...]]) -> Tensor:
        if not values:
            raise ProtocolError('complete action encoder requires actions')
        outputs: dict[int, Tensor] = {}
        buckets: dict[int, list[int]] = {}
        for i, row in enumerate(values):
            buckets.setdefault(1 << (len(row) - 1).bit_length(), []).append(i)
        for length, indices in sorted(buckets.items()):
            batch_size = max(1, min(32, 8192 // length, 262144 // (4 * length * length)))
            for start in range(0, len(indices), batch_size):
                group = indices[start:start + batch_size]
                rows = [values[i] for i in group]
                raw = _pad_rows(rows, length=length)
                lengths = torch.tensor([len(row) for row in rows], device=raw.device)
                role_ids = torch.tensor([
                    [ROLES.index(role) for role in roles[i]]
                    + [0] * (raw.shape[1] - len(roles[i])) for i in group
                ], device=raw.device)
                padding = torch.arange(raw.shape[1], device=raw.device)[None] >= lengths[:, None]
                stack: Callable[[Tensor, Tensor, Tensor, Tensor], Tensor] = self._tensor_stack
                if self.training and torch.is_grad_enabled() and self._compiled_stack is not None:
                    stack = self._compiled_stack
                elif (not self.training and not torch.is_grad_enabled()
                      and self._compiled_inference_stack is not None):
                    stack = self._compiled_inference_stack
                if stack is self._compiled_stack or stack is self._compiled_inference_stack:
                    # Training changes parameter/input gradients between BC,
                    # frozen-history MC, and joint IQL. Reuse inference's tensor
                    # boundary normalization so singleton B/L sizes do not
                    # multiply those necessary graph families as well.
                    raw = inference_input(raw, (0, 1))
                    role_ids = inference_input(role_ids, (0, 1))
                    lengths = inference_input(lengths, (0,), fill=1)
                    padding = inference_input(padding, (0, 1), fill=1)
                    # A dummy action must have a readable row and nonzero pool
                    # denominator. Its summary is discarded before publication.
                    padding[len(group):, 0] = False
                results = stack(raw, role_ids, lengths, padding)[:len(group)]
                for i, result in zip(group, results.unbind(0), strict=True):
                    outputs[i] = result
        return torch.stack([outputs[i] for i in range(len(values))])
