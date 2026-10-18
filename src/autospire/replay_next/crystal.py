"""Bounded private-board constraint search; native actions execute all game effects.

Select a set of clicks, constrain their center dependencies, and solve their order.
Blocking a completed-item sequence excludes all of its geometric variants at once.
No solver, hidden board, or source interpretation is needed during IR execution.
"""

import time
from collections import Counter
from dataclasses import dataclass
from typing import Any

import z3  # type: ignore[import-untyped]

from autospire.replay_next.budget import Budget, BudgetExceeded
from autospire.replay_next.candidates import BindingError, CompilationError
from autospire.replay_next.preparation import SourcePreparation


@dataclass(frozen=True)
class Item:
    cells: tuple[int, ...]
    kind: str
    rarity: str | None
    gold: int


@dataclass(frozen=True)
class Click:
    index: int
    center: int
    cells: tuple[int, ...]  # Native traversal order, including the center last for Big.


@dataclass(frozen=True)
class Board:
    hidden: frozenset[int]
    remaining: int
    items: tuple[Item, ...]

    @classmethod
    def read(cls, frame: dict[str, Any]) -> "Board":
        evidence = frame.get('replay_evidence', {})
        data = evidence.get('crystal_sphere')
        if evidence.get('crystal_sphere_version') != 1 or not isinstance(data, dict):
            raise CompilationError('unsupported_crystal_sphere: missing private board version 1')
        def integer(value: Any, low: int, high: int) -> int:
            if type(value) is not int or not low <= value <= high:
                raise CompilationError('invalid native crystal sphere geometry')
            return value
        if (data.get('width'), data.get('height')) != (11, 11):
            raise CompilationError('unsupported_crystal_sphere: expected 11 by 11 board')
        remaining = integer(data.get('remaining'), 1, 6)
        hidden = frozenset(integer(c, 0, 120) for c in data['hidden'])
        if len(hidden) != len(data['hidden']):
            raise CompilationError('duplicate native crystal sphere cell')
        items = []
        occupied: set[int] = set()
        for raw in data['items']:
            x, y = integer(raw['x'], 0, 10), integer(raw['y'], 0, 10)
            w, h = integer(raw['width'], 1, 11-x), integer(raw['height'], 1, 11-y)
            cells = tuple(11*b+a for b in range(y, y+h) for a in range(x, x+w))
            if occupied.intersection(cells) or raw['kind'] not in {
                'Gold', 'CardReward', 'Potion', 'Relic', 'Curse',
            }:
                raise CompilationError('invalid native crystal sphere item')
            occupied.update(cells)
            items.append(Item(cells, raw['kind'], raw.get('rarity'), integer(raw['gold'], 0, 30)))
        if not items or len(items) > 32:
            raise CompilationError('invalid native crystal sphere item count')
        return cls(hidden, remaining, tuple(items))

    def clicks(self) -> list[Click]:
        result = []
        for center in sorted(self.hidden):
            x, y = center % 11, center // 11
            adjacent = [(x-1,y), (x+1,y), (x,y-1), (x,y+1),
                        (x-1,y-1), (x-1,y+1), (x+1,y-1), (x+1,y+1), (x,y)]
            result.append(Click(2*center, center, (center,)))
            result.append(Click(2*center+1, center, tuple(11*b+a for a,b in adjacent
                                                       if 0 <= a < 11 and 0 <= b < 11)))
        return result


def visit_end(logs: list[dict[str, Any]], index: int) -> int:
    """Never collect requirements across reloads, gaps or another room visit."""
    location = logs[index]
    for end in range(index+1, len(logs)):
        event = logs[end]
        if (event['t'] in {'header', 'gap', 'room', 'room_exit', 'end'}
                or event['t'] == 'remap' and event.get('in_process') is True
                or (event.get('act'), event.get('floor')) !=
                   (location.get('act'), location.get('floor'))):
            return end
    return len(logs)


def requirements(logs: list[dict[str, Any]], index: int, end: int,
                 rarities: dict[str, str], preparation: SourcePreparation) -> dict[str, int]:
    """Lower bounds from consumed rewards, not whole-state or unselected offers."""
    needs: Counter[str] = Counter()
    cards: set[int] = set()
    for pos in range(index+1, end):
        event = logs[pos]
        if event['t'] == 'acquire' and event.get('id') == 'DOUBT':
            needs['Curse'] = 1
        elif event['t'] == 'acquire' and pos in preparation.card_rewards:
            acquisition = preparation.acquisitions.get(pos)
            anchor = acquisition.anchor if acquisition is not None else pos
            if anchor in cards:
                continue  # Relics can permit several selections from one card reward.
            cards.add(anchor)
            rarity = rarities.get('CARD.' + event['id'])
            needs['CardReward:' + rarity if rarity else 'CardReward'] += 1
        elif (event['t'] == 'outcome' and event.get('decision_type') == 'card_reward'
              and event.get('outcome') == 'skip'):
            decision = preparation.decision(pos)
            anchor = decision.offer if decision is not None else pos
            if anchor not in cards:
                cards.add(anchor)
                options = logs[anchor].get('options', [])
                kinds = {rarities.get('CARD.' + option['option_id']) for option in options}
                rarity = next(iter(kinds)) if len(kinds) == 1 else None
                needs['CardReward:' + rarity if rarity else 'CardReward'] += 1
        elif event['t'] == 'resolve':
            kind = event.get('reward_kind')
            if kind == 'GoldReward':
                gold = event.get('gold')
                needs[f'Gold:{gold}' if gold in (10, 30) else 'Gold'] += 1
            elif kind == 'PotionReward':
                rarity = rarities.get('POTION.' + event.get('id', ''))
                needs['Potion:' + rarity if rarity else 'Potion'] += 1
            elif kind == 'RelicReward':
                needs['Relic'] += 1
    return dict(needs)


def matches(item: Item, key: str) -> bool:
    return key in {item.kind, f'{item.kind}:{item.rarity}', f'{item.kind}:{item.gold}'}


def card_order_hint(logs: list[dict[str, Any]], index: int, end: int,
                    rarities: dict[str, str], preparation: SourcePreparation) -> tuple[str, ...]:
    """Generation offer order, restricted to rewards the source actually consumes."""
    anchors = set()
    for pos in range(index+1, end):
        if pos in preparation.card_rewards and pos in preparation.acquisitions:
            anchors.add(preparation.acquisitions[pos].anchor)
        elif (logs[pos]['t'] == 'outcome' and logs[pos].get('outcome') == 'skip'
              and logs[pos].get('decision_type') == 'card_reward'):
            decision = preparation.decision(pos)
            if decision is not None:
                anchors.add(decision.offer)
    result = []
    for anchor in sorted(anchors):
        kinds = {rarities.get('CARD.' + c['option_id']) for c in logs[anchor].get('options', [])}
        if len(kinds) == 1 and (kind := next(iter(kinds))) is not None and kind not in result:
            result.append(kind)
    return tuple(result)


class CrystalSearch:
    """Lazy deterministic candidates, shared by rebuild attempts of one source."""

    def __init__(self, board: Board, needs: dict[str, int], *,
                 potion_previews: list[dict[str, Any]] | None = None,
                 required_potions: tuple[str, ...] = (),
                 preferred_card_order: tuple[str, ...] = (), context: Any = None) -> None:
        self.board, self.needs = board, needs
        self.paths: list[tuple[int, ...]] = []
        self.checks: list[dict[str, Any]] = []
        self.exhausted = False
        self.clicks = board.clicks()
        self.context = context if context is not None else z3.main_ctx()
        self.solver = z3.Solver(ctx=self.context)
        self.solver.set(random_seed=0)
        self.level = sum(max(needs.get(kind, 0), sum(n for key, n in needs.items()
                             if key.startswith(kind + ':')))
                         for kind in {key.split(':')[0] for key in needs})
        chosen = self.chosen = [z3.Bool(f'click_{c.index}', ctx=self.context) for c in self.clicks]
        order = self.order = [z3.Int(f'order_{c.index}', ctx=self.context) for c in self.clicks]
        k = board.remaining
        self.solver.add(z3.PbEq([(v, 1) for v in chosen], k))
        for i, selected in enumerate(chosen):
            self.solver.add(z3.If(selected, z3.And(order[i] >= 0, order[i] < k),
                                 order[i] == k+i))
        self.solver.add(z3.Distinct(order))
        # If A uncovers B's center, B must occur first. Mutual coverage is a conflict.
        centers = {c.index: i for i, c in enumerate(self.clicks)}
        for i, click in enumerate(self.clicks):
            for cell in click.cells:
                for tool in (0, 1):
                    j = centers.get(2*cell+tool)
                    if j is not None and i != j:
                        self.solver.add(z3.Implies(z3.And(chosen[i], chosen[j]), order[j] < order[i]))
        sentinel = 9*k+1
        times = []
        for cell in range(121):
            alternatives = [z3.If(chosen[i], 9*order[i]+c.cells.index(cell)+1, sentinel)
                            for i, c in enumerate(self.clicks) if cell in c.cells]
            value = z3.IntVal(0 if cell not in board.hidden else sentinel, ctx=self.context)
            if cell in board.hidden:
                for alternative in alternatives:
                    value = z3.If(alternative < value, alternative, value)
            variable = z3.Int(f'cell_{cell}', ctx=self.context)
            self.solver.add(variable == value)
            times.append(variable)
        self.finish = []
        for i, item in enumerate(board.items):
            value = times[item.cells[0]]
            for cell in item.cells[1:]:
                value = z3.If(times[cell] > value, times[cell], value)
            variable = z3.Int(f'item_{i}', ctx=self.context)
            self.solver.add(variable == value)
            self.finish.append(variable)
        self.done = [v < sentinel for v in self.finish]
        self.hints = [z3.Implies(z3.And(self.done[a], self.done[b]), self.finish[a] < self.finish[b])
                      for a, first in enumerate(board.items) for b, second in enumerate(board.items)
                      if first.kind == second.kind == 'CardReward'
                      and first.rarity in preferred_card_order and second.rarity in preferred_card_order
                      and preferred_card_order.index(first.rarity) < preferred_card_order.index(second.rarity)]
        self.prefer_order = True
        for key, count in sorted(needs.items()):
            self.solver.add(z3.Sum([z3.If(self.done[i], 1, 0)
                                   for i, item in enumerate(board.items) if matches(item, key)]) >= count)
        if required_potions:
            if potion_previews is None:
                raise CompilationError('unsupported_crystal_sphere: missing native potion previews')
            alternatives = []
            required = Counter(required_potions)
            potion_ids = {i for i, item in enumerate(board.items) if item.kind == 'Potion'}
            for preview in potion_previews:
                ids, models = preview['order'], preview['models']
                if (len(ids) != len(set(ids)) or not set(ids) <= potion_ids
                        or len(ids) != len(models)):
                    raise CompilationError('invalid native crystal potion preview')
                if required - Counter(models):
                    continue
                clause = [self.done[i] if i in ids else z3.Not(self.done[i]) for i in potion_ids]
                clause += [self.finish[a] < self.finish[b] for a, b in zip(ids, ids[1:])]
                alternatives.append(z3.And(clause, self.context))
            self.solver.add(z3.Or(alternatives, self.context))
        # Incremental cardinality bounds avoid costly global integer optimization.
        # Raise the bound only after exhausting this level: extras remain reachable.
        self.total = z3.Sum([z3.If(v, 1, 0) for v in self.done])

    def block(self, ids: tuple[int, ...]) -> None:
        signature = [self.done[i] if i in ids else z3.Not(self.done[i])
                     for i in range(len(self.done))]
        signature += [self.finish[a] < self.finish[b] for a, b in zip(ids, ids[1:])]
        self.solver.add(z3.Not(z3.And(signature, self.context)))

    def candidate(self, rank: int, budget: Budget) -> tuple[int, ...]:
        retries = 0
        while len(self.paths) <= rank and not self.exhausted:
            budget.check()
            milliseconds = max(1, min((5000, 15000, 30000)[retries], int(1000*(budget.seconds-time.monotonic()+budget.started))))
            self.solver.set(timeout=milliseconds)
            self.solver.push()
            self.solver.add(self.total <= self.level)
            if self.prefer_order:
                self.solver.add(*self.hints)
            started = time.monotonic()
            outcome = self.solver.check()
            self.checks.append(dict(level=self.level, hints=self.prefer_order,
                timeout_ms=milliseconds, seconds=time.monotonic()-started,
                result=str(outcome), reason=self.solver.reason_unknown() if outcome == z3.unknown else None))
            budget.check()
            if outcome == z3.unknown:
                self.solver.pop()
                if retries < 2:
                    # UNKNOWN is no proof about the tighter bound. Relaxing an
                    # upper bound keeps every smaller solution reachable.
                    if self.prefer_order and self.hints:
                        self.prefer_order = False
                    else:
                        self.level = min(len(self.board.items), max(self.level + 1, 2 * self.level))
                    retries += 1
                    continue
                raise BudgetExceeded('budget_exhausted: crystal constraint solver time limit')
            retries = 0
            if outcome == z3.unsat:
                self.solver.pop()
                if self.prefer_order and self.hints:
                    self.prefer_order = False
                    continue
                self.level += 1
                self.prefer_order = True
                self.exhausted = self.level > len(self.board.items)
                continue
            model = self.solver.model()
            path = tuple(c.index for _, c in sorted(
                (model.eval(self.order[i]).as_long(), c) for i, c in enumerate(self.clicks)
                if z3.is_true(model.eval(self.chosen[i]))))
            completed = sorted((model.eval(t).as_long(), i) for i, t in enumerate(self.finish)
                               if z3.is_true(model.eval(self.done[i])))
            ids = [i for _, i in completed]
            signature = [self.done[i] if i in ids else z3.Not(self.done[i])
                         for i in range(len(self.done))]
            signature += [self.finish[a] < self.finish[b] for a, b in zip(ids, ids[1:])]
            self.solver.pop()
            self.solver.add(z3.Not(z3.And(signature, self.context)))
            self.paths.append(path)
        if rank >= len(self.paths):
            raise BindingError('source_insufficient: crystal sphere candidates exhausted')
        return self.paths[rank]


def completed_items(board: Board, path: tuple[int, ...]) -> tuple[int, ...]:
    """Exact native cell visitation order; fixed gold is part of the effect."""
    visible = set(range(121)) - board.hidden
    done: list[int] = []
    clicks = {click.index: click for click in board.clicks()}
    for index in path:
        click = clicks[index]
        if click.center in visible:
            raise CompilationError('invalid crystal candidate center')
        for cell in click.cells:
            visible.add(cell)
            for i, item in enumerate(board.items):
                if i not in done and set(item.cells) <= visible:
                    done.append(i)
    return tuple(done)


class HybridCrystalSearch:
    """Fast bounded beam, followed by lazy exact search; neither trusts model order."""

    def __init__(self, board: Board, needs: dict[str, int], **options: Any) -> None:
        self.board, self.needs = board, needs
        self.options = {k: v for k, v in options.items() if k != 'context'}
        self.paths: list[tuple[int, ...]] = []
        self.effects: set[tuple[int, ...]] = set()
        self.smt: CrystalSearch | None = None
        self.initialized = False
        self.smt_rank = 0
        self.diagnostics: dict[str, Any] = {}

    def ready_candidates(self, rank: int, limit: int) -> list[tuple[int, ...]]:
        """Read an existing candidate page without spending solver work."""
        if rank < 0 or not 1 <= limit <= 64:
            raise ValueError('invalid crystal candidate page')
        return self.paths[rank:rank + limit]

    def candidate(self, rank: int, budget: Budget) -> tuple[int, ...]:
        budget.check()
        if not self.initialized:
            from autospire.replay_next.crystal_bitmap import search_bitmap

            result = search_bitmap(self.board, self.needs, budget, **self.options)
            self.diagnostics['bitmap'] = dict(seconds=result.elapsed_seconds,
                generated=result.generated, peak_states=result.peak_states,
                candidates=len(result.candidates), stop_reason=result.stop_reason)
            for candidate in result.candidates:
                self.paths.append(candidate.path)
                self.effects.add(candidate.completed)
            self.initialized = True
        while len(self.paths) <= rank:
            if self.smt is None:
                started = time.monotonic()
                self.smt = CrystalSearch(self.board, self.needs, context=z3.Context(), **self.options)
                self.diagnostics['smt_build_seconds'] = time.monotonic() - started
                # Exclude all beam effects at once, not one expensive solve per duplicate.
                for effect in self.effects:
                    self.smt.block(effect)
                self.diagnostics['smt_checks'] = self.smt.checks
            path = self.smt.candidate(self.smt_rank, budget)
            self.smt_rank += 1
            effect = completed_items(self.board, path)
            if effect not in self.effects:
                self.paths.append(path)
                self.effects.add(effect)
        return self.paths[rank]
