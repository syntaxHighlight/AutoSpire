"""Bounded geometric candidates for crystal spheres; failure never proves UNSAT.

The beam retains different completed-item orders because even fixed gold rewards
advance the native RNG. All accepted paths still need native reward validation.
"""

import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from heapq import nsmallest
from typing import TYPE_CHECKING, Any, Literal

from autospire.replay_next.budget import Budget
from autospire.replay_next.candidates import CompilationError

if TYPE_CHECKING:
    from autospire.replay_next.crystal import Board


@dataclass(frozen=True, slots=True)
class BitmapCandidate:
    path: tuple[int, ...]
    completed: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class BitmapResult:
    candidates: tuple[BitmapCandidate, ...]
    stop_reason: Literal['complete', 'time_limit', 'node_limit', 'state_limit']
    expanded: int
    generated: int
    peak_states: int
    elapsed_seconds: float


@dataclass(frozen=True, slots=True)
class _State:
    visible: int
    done: int
    sequence: tuple[int, ...]
    path: tuple[int, ...]


def search_bitmap(
    board: 'Board', needs: dict[str, int], budget: Budget, *,
    potion_previews: list[dict[str, Any]] | None = None,
    required_potions: tuple[str, ...] = (),
    preferred_card_order: tuple[str, ...] = (),
    width: int = 512, seconds: float = 3.0, max_candidates: int = 64,
    max_generated: int = 500_000, max_states: int = 100_000,
) -> BitmapResult:
    """Return a bounded heuristic subset, never an exhaustion certificate.

    ``complete`` only means all beam levels were visited. It does not mean all
    geometric paths were enumerated. The caller's shared Budget always applies;
    local limits return any complete candidates already found, without charging
    another recovery attempt or consuming a native reload.
    """
    if min(width, max_candidates, max_generated, max_states) <= 0 or seconds < 0:
        raise ValueError('bitmap bounds must be positive and seconds nonnegative')
    budget.check()
    started = time.monotonic()
    deadline = started + seconds
    clicks = tuple((c.index, 1 << c.center, sum(1 << x for x in c.cells), c.cells)
                   for c in board.clicks())
    masks = tuple(sum(1 << cell for cell in item.cells) for item in board.items)
    groups = tuple((tuple(i for i, item in enumerate(board.items)
                          if key in {item.kind, f'{item.kind}:{item.rarity}',
                                     f'{item.kind}:{item.gold}'}), count)
                   for key, count in needs.items())
    potions = frozenset(i for i, item in enumerate(board.items) if item.kind == 'Potion')
    allowed: frozenset[tuple[int, ...]] | None = None
    prefixes: frozenset[tuple[int, ...]] | None = None
    if required_potions:
        if potion_previews is None:
            raise CompilationError('unsupported_crystal_sphere: missing native potion previews')
        required = Counter(required_potions)
        orders = []
        for preview in potion_previews:
            ids, models = preview['order'], preview['models']
            if (len(ids) != len(set(ids)) or not set(ids) <= potions
                    or len(ids) != len(models)):
                raise CompilationError('invalid native crystal potion preview')
            if not required - Counter(models):
                orders.append(tuple(ids))
        allowed = frozenset(orders)
        prefixes = frozenset(order[:i] for order in allowed for i in range(len(order) + 1))

    visible = ((1 << 121) - 1) ^ sum(1 << cell for cell in board.hidden)
    complete = tuple(i for i, mask in enumerate(masks) if not mask & ~visible)
    initial = _State(visible, sum(1 << i for i in complete), complete, ())
    initial_missing = tuple((mask & ~visible).bit_count() for mask in masks)
    expanded = generated = peak = 0
    found: dict[tuple[int, ...], _State] = {}

    def valid(state: _State) -> bool:
        return (all(sum((state.done >> i) & 1 for i in ids) >= count for ids, count in groups)
                and (allowed is None
                     or tuple(i for i in state.sequence if i in potions) in allowed))

    def score(state: _State) -> float:
        missing = [(mask & ~state.visible).bit_count() for mask in masks]
        value = 0.0
        for ids, count in groups:
            progress = sorted((1 - missing[i] / max(1, initial_missing[i]) for i in ids),
                              reverse=True)
            value += 10 * sum(progress[:count])
        if allowed:
            prefix = tuple(i for i in state.sequence if i in potions)
            value += 3 * max((sum(1 - missing[i] / max(1, initial_missing[i])
                                 for i in order[len(prefix):]) + len(prefix)
                             for order in allowed if order[:len(prefix)] == prefix), default=-100)
        return value + 0.03 * missing.count(0) - 0.01 * len(state.sequence)

    def hint_errors(state: _State) -> int:
        ranks = [preferred_card_order.index(board.items[i].rarity)
                 for i in state.sequence if board.items[i].kind == 'CardReward'
                 and board.items[i].rarity in preferred_card_order]
        return sum(a > b for offset, a in enumerate(ranks) for b in ranks[offset + 1:])

    def result(reason: Literal['complete', 'time_limit', 'node_limit', 'state_limit']) -> BitmapResult:
        budget.check()
        ordered = nsmallest(max_candidates, found.values(), key=lambda s: (
            len(s.sequence), hint_errors(s), -score(s), s.sequence))
        return BitmapResult(tuple(BitmapCandidate(s.path, s.sequence) for s in ordered), reason,
                            expanded, generated, peak, time.monotonic() - started)

    frontier = [initial]
    for depth in range(board.remaining):
        successors: dict[tuple[int, tuple[int, ...]], _State] = {}
        final = depth + 1 == board.remaining
        final_geometry: set[tuple[int, tuple[int, ...]]] = set()
        final_validity: dict[tuple[int, ...], bool] = {}
        for state in frontier:
            budget.check()
            if time.monotonic() >= deadline:
                return result('time_limit')
            expanded += 1
            for index, center, mask, cells in clicks:
                if state.visible & center:
                    continue
                if generated >= max_generated:
                    return result('node_limit')
                generated += 1
                revealed = state.visible | mask
                newly_complete = [i for i, item_mask in enumerate(masks)
                                  if not (state.done >> i) & 1 and not item_mask & ~revealed]
                if newly_complete:
                    positions = {cell: offset for offset, cell in enumerate(cells)}
                    newly_complete.sort(key=lambda i: max(
                        positions[cell] for cell in board.items[i].cells
                        if not (state.visible >> cell) & 1))
                sequence = state.sequence + tuple(newly_complete)
                if prefixes is not None and tuple(i for i in sequence if i in potions) not in prefixes:
                    continue
                key = (revealed, sequence)
                geometry_count = len(final_geometry) if final else len(successors)
                if key in (final_geometry if final else successors):
                    continue
                if geometry_count >= max_states:
                    return result('state_limit')
                peak = max(peak, geometry_count + 1)
                if final:
                    # Geometry still owns the limit, even when its effect sequence
                    # was already checked. Keep only the first accepted path.
                    final_geometry.add(key)
                    if sequence in final_validity:
                        continue
                    nxt = _State(revealed, state.done | sum(1 << i for i in newly_complete),
                                 sequence, state.path + (index,))
                    final_validity[sequence] = valid(nxt)
                    if final_validity[sequence]:
                        found.setdefault(sequence, nxt)
                else:
                    successors[key] = _State(revealed, state.done | sum(1 << i for i in newly_complete),
                                             sequence, state.path + (index,))
        if final:
            return result('complete')
        # Round-robin across effect sequences before allocating extra geometry.
        # Greedy progress alone discards valid RNG orders on real three-click boards.
        ranked = sorted(successors.values(), key=score, reverse=True)
        by_sequence: dict[tuple[int, ...], list[_State]] = defaultdict(list)
        for state in ranked:
            by_sequence[state.sequence].append(state)
        frontier = []
        layer = 0
        while len(frontier) < width:
            batch = [states[layer] for states in by_sequence.values() if len(states) > layer]
            if not batch:
                break
            frontier.extend(sorted(batch, key=score, reverse=True)[:width - len(frontier)])
            layer += 1
        if not frontier:
            break
    return result('complete')
