"""Bounded, ragged scoring of already resolved legal action candidates."""

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor, nn

# These bound temporary candidate vectors, independently of the public padded
# ActionScores output. An individual large row is split without truncation.
_MAX_QUERIES = 128
_MAX_CANDIDATE_SLOTS = 8192


@dataclass(frozen=True)
class IndexedCandidates:
    batch: int
    position: int
    scene: int
    indices: tuple[int, ...]


@dataclass(frozen=True)
class _Chunk:
    row: int
    request: IndexedCandidates
    indices: tuple[int, ...]


def _groups(requests: Sequence[IndexedCandidates]) -> Iterator[list[_Chunk]]:
    group: list[_Chunk] = []
    slots = 0
    for row, request in enumerate(requests):
        if len(request.indices) <= 1:
            continue
        for start in range(0, len(request.indices), _MAX_CANDIDATE_SLOTS):
            indices = request.indices[start:start + _MAX_CANDIDATE_SLOTS]
            if group and (len(group) == _MAX_QUERIES or slots + len(indices)
                          > _MAX_CANDIDATE_SLOTS):
                yield group
                group, slots = [], 0
            group.append(_Chunk(row, request, indices))
            slots += len(indices)
    if group:
        yield group


def _score_group(hidden: Tensor, group: Sequence[_Chunk], keys: Sequence[Tensor],
                 pointer_query: nn.Linear, symbol_head: nn.Linear) -> Tensor:
    device = hidden.device
    queries = hidden[
        torch.tensor([chunk.request.batch for chunk in group], device=device),
        torch.tensor([chunk.request.position for chunk in group], device=device),
    ]
    symbol_slots: list[int] = []
    symbol_queries: list[int] = []
    symbols: list[int] = []
    # Group legal pointer gathers by scene, avoiding a copy of every scene's
    # complete object table or a query-by-all-objects score matrix.
    pointers: dict[int, list[tuple[int, int, int]]] = {}
    slot = 0
    for q, chunk in enumerate(group):
        for index in chunk.indices:
            if index < symbol_head.out_features:
                symbol_slots.append(slot)
                symbol_queries.append(q)
                symbols.append(index)
            else:
                pointers.setdefault(chunk.request.scene, []).append(
                    (slot, q, index - symbol_head.out_features))
            slot += 1
    scores = hidden.new_zeros(slot)
    if symbols:
        symbol_indices = torch.tensor(symbols, dtype=torch.long, device=device)
        selected = symbol_head.weight.index_select(0, symbol_indices)
        vectors = queries.index_select(
            0, torch.tensor(symbol_queries, dtype=torch.long, device=device))
        values = (selected * vectors).sum(dim=1)
        if symbol_head.bias is not None:
            values = values + symbol_head.bias.index_select(0, symbol_indices)
        scores = scores.index_copy(
            0, torch.tensor(symbol_slots, dtype=torch.long, device=device), values)
    if pointers:
        projected = pointer_query(queries)
        pointer_slots: list[int] = []
        pointer_queries: list[int] = []
        selected_keys = []
        for scene, entries in pointers.items():
            pointer_slots.extend(entry[0] for entry in entries)
            pointer_queries.extend(entry[1] for entry in entries)
            indices = torch.tensor([entry[2] for entry in entries], dtype=torch.long,
                                   device=device)
            selected_keys.append(keys[scene].index_select(0, indices))
        vectors = projected.index_select(
            0, torch.tensor(pointer_queries, dtype=torch.long, device=device))
        values = (torch.cat(selected_keys) * vectors).sum(dim=1) / math.sqrt(queries.shape[1])
        scores = scores.index_copy(
            0, torch.tensor(pointer_slots, dtype=torch.long, device=device), values)
    return scores


def _score_single(hidden: Tensor, request: IndexedCandidates, keys: Sequence[Tensor],
                  pointer_query: nn.Linear, symbol_head: nn.Linear) -> Tensor:
    """Score one bounded decode query without constructing a query batch."""
    query = hidden[request.batch, request.position]
    device = hidden.device
    symbol_count = symbol_head.out_features
    symbol_slots = [slot for slot, index in enumerate(request.indices) if index < symbol_count]
    pointer_slots = [slot for slot, index in enumerate(request.indices) if index >= symbol_count]
    if not pointer_slots:
        indices = torch.tensor(request.indices, dtype=torch.long, device=device)
        scores = symbol_head.weight.index_select(0, indices).mv(query)
        if symbol_head.bias is not None:
            scores = scores + symbol_head.bias.index_select(0, indices)
        return scores
    if not symbol_slots:
        indices = torch.tensor([index - symbol_count for index in request.indices],
                               dtype=torch.long, device=device)
        return keys[request.scene].index_select(0, indices).mv(pointer_query(query)) / math.sqrt(
            query.shape[0])
    symbol_indices = torch.tensor([request.indices[slot] for slot in symbol_slots],
                                  dtype=torch.long, device=device)
    pointer_indices = torch.tensor([request.indices[slot] - symbol_count for slot in pointer_slots],
                                   dtype=torch.long, device=device)
    symbol_values = symbol_head.weight.index_select(0, symbol_indices).mv(query)
    if symbol_head.bias is not None:
        symbol_values = symbol_values + symbol_head.bias.index_select(0, symbol_indices)
    pointer_values = keys[request.scene].index_select(0, pointer_indices).mv(pointer_query(query))
    pointer_values = pointer_values / math.sqrt(query.shape[0])
    scores = hidden.new_zeros(len(request.indices))
    scores = scores.index_copy(
        0, torch.tensor(symbol_slots, dtype=torch.long, device=device), symbol_values)
    return scores.index_copy(
        0, torch.tensor(pointer_slots, dtype=torch.long, device=device), pointer_values)


def candidate_scores(hidden: Tensor, requests: Sequence[IndexedCandidates], keys: Sequence[Tensor],
                     pointer_query: nn.Linear, symbol_head: nn.Linear, *,
                     gradient_anchor: Tensor | None = None) -> Tensor:
    """Score legal pairs with bounded temporaries and preserve candidate order.

    As before, the returned logits are padded to the widest legal row. Its
    allocation depends on the complete trajectory and largest legal candidate
    set; the budgets apply to intermediate scoring work, not that public output.
    """
    if not requests:
        return hidden.new_empty((0, 0))
    if len(requests) == 1 and 1 < len(requests[0].indices) <= _MAX_CANDIDATE_SLOTS:
        scores = _score_single(hidden, requests[0], keys, pointer_query, symbol_head)
        if gradient_anchor is not None:
            scores = scores + gradient_anchor
        return scores.unsqueeze(0)
    pieces: list[list[Tensor]] = [[] for _ in requests]
    for row, request in enumerate(requests):
        if len(request.indices) == 1:
            pieces[row].append(hidden.new_zeros(1))
    for group in _groups(requests):
        scores = _score_group(hidden, group, keys, pointer_query, symbol_head)
        offset = 0
        for chunk in group:
            pieces[chunk.row].append(scores[offset:offset + len(chunk.indices)])
            offset += len(chunk.indices)
    rows = [torch.cat(parts) if len(parts) > 1 else parts[0] for parts in pieces]
    if gradient_anchor is not None:
        # Attach the zero-valued gradient connection before padding, avoiding a
        # second allocation of the full public query-by-candidate output.
        rows[0] = rows[0] + gradient_anchor
    return nn.utils.rnn.pad_sequence(rows, batch_first=True, padding_value=-math.inf)
