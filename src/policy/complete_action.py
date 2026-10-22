"""Observation-local complete actions and the lightweight conditional output path."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from game.action_structure import ACTION_SYMBOLS, ActionStructure
from game.observation import ProtocolError
from policy.tensor_batching import _pad_rows

ActionRole = Literal['operation', 'source', 'target', 'selected', 'stop']
ROLES: tuple[ActionRole, ...] = ('operation', 'source', 'target', 'selected', 'stop')


@dataclass(frozen=True)
class ActionReference:
    role: Literal['source', 'target', 'selected']
    reference: str


@dataclass(frozen=True)
class CompleteAction:
    """One executable decision; references belong to its preceding Scene only."""

    operation: str
    references: tuple[ActionReference, ...] = ()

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
            refs = tuple(ActionReference('selected', ref) for ref in tokens[1:-1])
        else:
            refs = tuple(ActionReference('source' if i == 0 else 'target', ref)
                         for i, ref in enumerate(tokens[1:]))
        return cls(operation, refs)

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
        output: Tensor = self.down(F.silu(gate) * content)
        return output


class ConditionalActionHead(nn.Module):
    """Read all current objects, then match only the legal candidates.

    Read attention and candidate matching have independent keys. Prefix updates
    share their parameters for operations, sources, and targets.
    """

    def __init__(self, dimension: int, object_dimension: int, heads: int) -> None:
        super().__init__()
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

    def read_query(self, query: Tensor, objects: Tensor, role: ActionRole) -> Tensor:
        query = query + self.roles.weight[ROLES.index(role)].to(query.dtype)
        if len(objects):
            update, _ = self.read(self.read_norm(query)[None, None], objects[None],
                                  objects[None], need_weights=False)
            query = query + update[0, 0]
        output: Tensor = query + self.ffn(self.ffn_norm(query))
        return output

    def advance(self, query: Tensor, selected: Tensor) -> Tensor:
        output: Tensor = query + self.condition(torch.cat((query, selected), dim=-1))
        return output

    def scores(self, query: Tensor, candidates: Tensor) -> Tensor:
        output: Tensor = self.score_key(candidates).mv(self.score_query(query)) / math.sqrt(query.shape[-1])
        return output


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

    def __init__(self, dimension: int) -> None:
        super().__init__()
        self.input = nn.Linear(dimension, 128, bias=False)
        self.roles = nn.Embedding(len(ROLES), 128)
        self.layers = nn.ModuleList([_ActionLayer(), _ActionLayer()])
        self.norm = nn.LayerNorm(128)
        self.output = nn.Linear(128, dimension, bias=False)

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
                raw = _pad_rows(rows)
                # Apply the bucket to the actual projection/attention inputs,
                # rather than only using it as a grouping key.
                if raw.shape[1] != length:
                    raw = F.pad(raw, (0, 0, 0, length - raw.shape[1]))
                lengths = torch.tensor([len(row) for row in rows], device=raw.device)
                role_ids = torch.tensor([
                    [ROLES.index(role) for role in roles[i]]
                    + [0] * (raw.shape[1] - len(roles[i])) for i in group
                ], device=raw.device)
                projected = self.input(raw)
                # Autocast may change the projection dtype relative to raw inputs.
                positions = _positions(raw.shape[1] + 1, 128, projected)
                # Count contributes independently of position and order.
                counts = positions.index_select(0, lengths)[:, None]
                padded = (projected + self.roles(role_ids).to(projected.dtype)
                          + positions[None, :-1] + counts)
                padding = torch.arange(padded.shape[1], device=padded.device)[None] >= lengths[:, None]
                for layer in self.layers:
                    padded = layer(padded, padding)
                valid = (~padding).unsqueeze(-1)
                pooled = (self.norm(padded) * valid).sum(1) / lengths[:, None]
                for i, result in zip(group, self.output(pooled).unbind(0), strict=True):
                    outputs[i] = result
        return torch.stack([outputs[i] for i in range(len(values))])
