"""Active-row complete-action decoding shared by single and batched inference."""

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
from torch import Tensor
from torch.nn import functional as F

from game.observation import ProtocolError
from policy.action_numerics import action_log_softmax
from policy.complete_action import ROLES, action_role
from policy.crystal import CrystalHead, CrystalLayout
from policy.greedy import greedy_argmax
from policy.tensor_batching import _pad_rows

if TYPE_CHECKING:
    from policy.scene_trace import SceneTracePolicy, TraceMemory


def _capacity(length: int) -> int:
    return 0 if length == 0 else 1 << (length - 1).bit_length()


def _pad_inference_rows(rows: Sequence[Tensor], width: int, fill: float = 0.0) -> Tensor:
    """Keep already aligned single rows as views instead of allocating copies."""
    if len(rows) == 1:
        row = rows[0]
        if len(row) == width:
            return row[None]
        padding = [0] * (2 * row.ndim)
        padding[-1] = width - len(row)
        return F.pad(row, padding, value=fill)[None]
    if all(len(row) == width for row in rows):
        return torch.stack(tuple(rows))
    return _pad_rows(rows, fill, length=width)


def _choose(probabilities: Tensor, counts: Sequence[int], *, sample: bool,
            generators: Sequence[torch.Generator | None],
            greedy_indices: Tensor | None = None) -> list[int]:
    """Read device results once; independent CPU generators own each stream."""
    if not sample:
        return list((probabilities.argmax(-1) if greedy_indices is None else greedy_indices).tolist())
    cpu = probabilities.exp().cpu()
    return [0 if count == 1 else int(torch.multinomial(row[:count], 1, generator=generator))
            for row, count, generator in zip(cpu, counts, generators, strict=True)]


def _crystal_actions(head: CrystalHead, queries: Tensor, layouts: Sequence[CrystalLayout], *,
                     sample: bool, generators: Sequence[torch.Generator | None],
                     ) -> tuple[list[str], Tensor]:
    prefixes: list[tuple[int, ...]] = [() for _ in layouts]
    totals = queries.new_zeros(len(layouts), dtype=torch.float32)
    for stage in range(3):
        options = [tuple(sorted({coordinate[stage] for coordinate in layout.clicks.values()
                                 if coordinate[:stage] == prefix}))
                   for layout, prefix in zip(layouts, prefixes, strict=True)]
        width = _capacity(max(map(len, options)))
        values = torch.tensor([(*row, *((0,) * (width - len(row)))) for row in options],
                              device=queries.device)
        counts = [len(row) for row in options]
        valid = torch.arange(width, device=queries.device)[None] < torch.tensor(
            counts, device=queries.device)[:, None]
        probabilities, embeddings = head.distribution_batch(queries, values, valid, stage)
        chosen = _choose(probabilities, counts, sample=sample, generators=generators)
        indices = torch.tensor(chosen, device=queries.device)
        rows = torch.arange(len(layouts), device=queries.device)
        totals = totals + probabilities[rows, indices]
        queries = head.advance_batch(queries, embeddings[rows, indices])
        prefixes = [(*prefix, row[index])
                    for prefix, row, index in zip(prefixes, options, chosen, strict=True)]
    references = [next(reference for reference, coordinate in layout.clicks.items()
                       if coordinate == prefix)
                  for layout, prefix in zip(layouts, prefixes, strict=True)]
    return references, totals


@torch.no_grad()
def decode_actions(model: 'SceneTracePolicy', memory: 'TraceMemory', scenes: Sequence[int],
                   hidden: Tensor, *, sample: bool,
                   generators: Sequence[torch.Generator | None],
                   ) -> tuple[list[tuple[str, ...]], Tensor]:
    """Decode current decisions without appending to any temporal cache.

    Python owns observation-local grammars. Projections, read attention,
    candidate scoring and prefix transitions operate on active row batches.
    """
    count = len(scenes)
    if hidden.shape != (count, model.policy_config.trace_dimension) or len(generators) != count:
        raise ProtocolError('inference decode batch size mismatch')
    if not count:
        return [], hidden.new_empty((0,), dtype=torch.float32)
    if model.flow_head is not None:
        from policy.flow_policy import decode_flow_actions
        result = decode_flow_actions(model, memory, scenes, hidden,
                                     sample=sample, generators=generators)
        return result.actions, result.endpoint_scores
    by_scene = {scene: step for trajectory, indices in zip(
        memory.trajectories, memory.scene_indices, strict=True)
                for step, scene in zip(trajectory, indices, strict=True)}
    steps = [by_scene[scene] for scene in scenes]
    structures = [step.structure or step.space.structure for step in steps]
    cursors = [structure.start() for structure in structures]
    prefixes: list[tuple[str, ...]] = [() for _ in scenes]
    indices = [memory.token_indices[scene] for scene in scenes]
    raw_rows = [memory.objects[scene] for scene in scenes]
    width = _capacity(max(map(len, raw_rows)))
    raw_objects = _pad_inference_rows(raw_rows, width)
    # Shape metadata is CPU-owned. Transfer the completed mask once instead of
    # launching device arange/comparison kernels for every online decision.
    valid = (torch.arange(width)[None] < torch.tensor([len(row) for row in raw_rows])[:, None]
             ).to(hidden.device)
    head = model.action_head
    queries, table, key, value, score_keys = head.prepare_batch(hidden, raw_objects)
    totals = hidden.new_zeros(count, dtype=torch.float32)
    selections: dict[int, tuple[tuple[str, ...], Tensor]] = {}
    full_rows = list(range(count))

    def read(rows: list[int], roles: list[int]) -> None:
        nonlocal queries
        if rows:
            role_ids = torch.tensor(roles, device=hidden.device)
            if rows == full_rows:
                queries = head.read_batch(queries, key, value, valid, role_ids)
            else:
                selected = torch.tensor(rows, device=hidden.device)
                updated = head.read_batch(queries[selected], key[selected], value[selected],
                                          valid[selected], role_ids)
                queries.index_copy_(0, selected, updated)

    while True:
        choices = [structure.choices(cursor)
                   for structure, cursor in zip(structures, cursors, strict=True)]
        active = [row for row, options in enumerate(choices) if options]
        if not active:
            break
        crystal_rows = [row for row in active
                        if memory.crystals and memory.crystals[scenes[row]] is not None
                        and prefixes[row] == ('choose_option',)]
        crystal_set = set(crystal_rows)
        ordinary = [row for row in active if row not in crystal_set]
        reading = [row for row in ordinary
                   if not (prefixes[row] and prefixes[row][0] == 'select_cards')]
        read(reading, [ROLES.index(action_role(prefixes[row])) for row in reading])
        if crystal_rows:
            read(crystal_rows, [ROLES.index('source')] * len(crystal_rows))
            layouts = [memory.crystals[scenes[row]] for row in crystal_rows]
            # Membership above guarantees these layouts; narrow without casting.
            crystal_layouts = [layout for layout in layouts if layout is not None]
            selected = (None if crystal_rows == full_rows else
                        torch.tensor(crystal_rows, device=hidden.device))
            references, probabilities = _crystal_actions(
                model.crystal_head, queries if selected is None else queries[selected], crystal_layouts,
                sample=sample, generators=[generators[row] for row in crystal_rows])
            if selected is None:
                totals = totals + probabilities
            else:
                totals.index_add_(0, selected, probabilities)
            for row, token in zip(crystal_rows, references, strict=True):
                cursors[row] = structures[row].advance(cursors[row], token)
                prefixes[row] += (token,)

        needs_selection = [row for row in ordinary if len(choices[row]) > 1
                           and prefixes[row] and prefixes[row][0] == 'select_cards'
                           and row not in selections]
        if needs_selection:
            selected = (None if needs_selection == full_rows else
                        torch.tensor(needs_selection, device=hidden.device))
            roles = torch.full((len(needs_selection),), ROLES.index('selected'), device=hidden.device)
            selection_queries = (head.read_batch(queries, key, value, valid, roles)
                                 if selected is None else head.read_batch(
                                     queries[selected], key[selected], value[selected],
                                     valid[selected], roles))
            all_options = [('finish', *(ref for ref, _ in structures[row].candidates or ()))
                           for row in needs_selection]
            capacity = _capacity(max(map(len, all_options)))
            candidates = torch.tensor([
                [indices[row][token] for token in options] + [0] * (capacity - len(options))
                for row, options in zip(needs_selection, all_options, strict=True)
            ], device=hidden.device)
            candidate_keys = (score_keys.gather(1, candidates[..., None].expand(
                -1, -1, score_keys.shape[-1])) if selected is None else
                score_keys[selected[:, None], candidates])
            scores = head.scores_batch(selection_queries, candidate_keys)
            for row, options, scores_row in zip(needs_selection, all_options, scores, strict=True):
                selections[row] = options, scores_row[:len(options)]

        scoring = [row for row in ordinary if len(choices[row]) > 1 and row not in selections]
        ordinary_scores: dict[int, Tensor] = {}
        scoring_logits: Tensor | None = None
        if scoring:
            selected = (None if scoring == full_rows else
                        torch.tensor(scoring, device=hidden.device))
            capacity = _capacity(max(len(choices[row]) for row in scoring))
            candidates = torch.tensor([
                [indices[row][token] for token in choices[row]] + [0] * (capacity - len(choices[row]))
                for row in scoring
            ], device=hidden.device)
            candidate_keys = (score_keys.gather(1, candidates[..., None].expand(
                -1, -1, score_keys.shape[-1])) if selected is None else
                score_keys[selected[:, None], candidates])
            scores = head.scores_batch(queries if selected is None else queries[selected], candidate_keys)
            counts = [len(choices[row]) for row in scoring]
            if all(length == capacity for length in counts):
                scoring_logits = scores
            else:
                score_valid = (torch.arange(capacity)[None] < torch.tensor(counts)[:, None]
                               ).to(hidden.device)
                scoring_logits = scores.masked_fill(~score_valid, -float('inf'))
            ordinary_scores = {row: scores_row[:len(choices[row])]
                               for row, scores_row in zip(scoring, scores, strict=True)}
        choosing = [row for row in ordinary if len(choices[row]) > 1]
        chosen_tokens = {row: choices[row][0] for row in ordinary if len(choices[row]) == 1}
        if choosing:
            if choosing == scoring and scoring_logits is not None:
                logits = scoring_logits
            else:
                score_rows = []
                for row in choosing:
                    if row in selections:
                        options, scores_row = selections[row]
                        positions = torch.tensor([options.index(token) for token in choices[row]],
                                                 device=hidden.device)
                        score_rows.append(scores_row.index_select(0, positions))
                    else:
                        score_rows.append(ordinary_scores[row])
                capacity = _capacity(max(map(len, score_rows)))
                logits = _pad_inference_rows(score_rows, capacity, -float('inf'))
            counts = [len(choices[row]) for row in choosing]
            legal = (torch.arange(logits.shape[-1])[None] < torch.tensor(counts)[:, None]
                     ).to(hidden.device)
            probabilities = action_log_softmax(logits.float(), legal)
            chosen = _choose(probabilities, counts,
                             sample=sample, generators=[generators[row] for row in choosing],
                             greedy_indices=None if sample else greedy_argmax(logits, [
                                 structures[row].greedy_ranks(cursors[row]) for row in choosing]))
            selected_probabilities = probabilities.gather(
                1, torch.tensor(chosen, device=hidden.device)[:, None]).flatten()
            if choosing == full_rows:
                totals = totals + selected_probabilities
            else:
                totals.index_add_(0, torch.tensor(choosing, device=hidden.device), selected_probabilities)
            chosen_tokens.update({row: choices[row][index]
                                  for row, index in zip(choosing, chosen, strict=True)})
        advancing = [row for row in ordinary
                     if not (prefixes[row] and prefixes[row][0] == 'select_cards')]
        if advancing:
            token_ids = [indices[row][chosen_tokens[row]] for row in advancing]
            if advancing == full_rows:
                if count == 1:
                    incoming = table[:, token_ids[0]]
                else:
                    tokens = torch.tensor(token_ids, device=hidden.device)
                    incoming = table.gather(1, tokens[:, None, None].expand(
                        -1, 1, table.shape[-1])).squeeze(1)
                queries = head.advance_batch(queries, incoming)
            else:
                selected = torch.tensor(advancing, device=hidden.device)
                tokens = torch.tensor(token_ids, device=hidden.device)
                queries.index_copy_(0, selected,
                                    head.advance_batch(queries[selected], table[selected, tokens]))
        for row in ordinary:
            token = chosen_tokens[row]
            cursors[row] = structures[row].advance(cursors[row], token)
            prefixes[row] += (token,)
    for structure, cursor in zip(structures, cursors, strict=True):
        if not structure.terminal:
            structure.complete_command(cursor, revision=structure.revision)
    return prefixes, totals.detach()
