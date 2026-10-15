"""Normalize source reload windows into explicit, lineage-owned save requests.

This module never constructs game state or resolves native object identities.
Invalid windows fail at their source boundary so earlier verified work survives.
"""

from dataclasses import dataclass
from typing import Any

from autospire.replay_next.candidates import CompilationError


def is_reload(event: dict[str, Any], index: int) -> bool:
    return bool(index and (event['t'] == 'header' or
                          event['t'] == 'remap' and event.get('in_process') is True))


@dataclass(frozen=True)
class RecoveryPoint:
    index: int
    mode: str
    room_index: int


@dataclass(frozen=True)
class ReloadIntent:
    index: int
    point: RecoveryPoint | None
    error: str | None = None

    def require_point(self) -> RecoveryPoint:
        if self.error or self.point is None:
            raise CompilationError('unsupported_recovery: ' + (self.error or 'missing source save'))
        return self.point


def _first_activity(logs: list[dict[str, Any]], window: range) -> int | None:
    """Recognize reward construction by its offered card identities."""
    bootstrap = {'resume', 'remap', 'deck', 'hp', 'gold', 'max_hp', 'relic_counter'}
    effects: list[int] = []
    for index in window:
        event = logs[index]
        if event['t'] in bootstrap:
            continue
        if event['t'] in {'enchant', 'upgrade'}:
            effects.append(index)
            continue
        if (event['t'] == 'decision' and event.get('decision_type') == 'card_reward'
                and all(any(effect.get('c') is not None
                            and effect['c'] == option.get('instance_id')
                            and effect.get('id') == option.get('option_id')
                            and all(effect.get(k) == event.get(k) for k in ('act', 'floor'))
                            for option in event.get('options', []))
                        for effect in (logs[i] for i in effects))):
            return index
        return effects[0] if effects else index
    return effects[0] if effects else None


class SourceRecovery:
    """One chronological source plan, independent of speculative engine attempts."""

    def __init__(self, logs: list[dict[str, Any]]) -> None:
        self.logs = logs
        self.intents: dict[int, ReloadIntent] = {}
        self.captures: dict[int, RecoveryPoint] = {}
        self.abandoned: list[tuple[int, int]] = []
        self.act_starts = {e['act']: e['floor'] for e in logs if e['t'] == 'act'}
        aliases: dict[int, int] = {}
        finished_events: dict[int, RecoveryPoint] = {}
        room_index: int | None = None
        parent_index: int | None = None
        reward_point: RecoveryPoint | None = None
        boundaries = [i for i, e in enumerate(logs) if is_reload(e, i)] + [len(logs)]
        next_boundary = dict(zip(boundaries, boundaries[1:]))
        for index, event in enumerate(logs):
            if event['t'] == 'room':
                room_index = index
                reward_point = None
                if event.get('depth') == 1:
                    parent_index = index
            elif (event['t'] == 'room_exit' and event.get('depth') == 1
                  and parent_index is not None
                  and all(event.get(k) == logs[parent_index].get(k) for k in ('act', 'floor'))):
                parent_index = None
            elif event['t'] == 'combat_end' and room_index is not None:
                reward_point = RecoveryPoint(index, 'reward', room_index)
            if event['t'] == 'event_proceed' and room_index is not None:
                prior_room = logs[room_index]
                origin = aliases.get(room_index, room_index)
                if (prior_room.get('kind') == 'event' and prior_room.get('point_type') == 'ancient'
                        and prior_room.get('depth') == 1
                        and event.get('event_id') == prior_room.get('id')
                        and all(event.get(k) == prior_room.get(k) for k in ('act', 'floor'))):
                    finished_events.setdefault(origin, RecoveryPoint(index, 'event', origin))
            if not is_reload(event, index):
                continue
            intent = ReloadIntent(index, None, 'missing preceding room visit')
            if room_index is not None:
                prior = logs[room_index]
                window = range(index + 1, next_boundary[index])
                # Bootstrap snapshots do not establish the resumed phase. Stop
                # at the first activity instead of scanning through ongoing
                # combat until a much later reward offer happens to appear.
                first = _first_activity(logs, window)
                # A reward decision inside an event is not a finished-combat save.
                reward = (first is not None and logs[first].get('decision_type') == 'card_reward'
                          and prior.get('kind') == 'combat')
                ongoing = (first is not None and prior.get('kind') == 'combat'
                           and logs[first]['t'] not in {'room', 'decision', 'combat_start', 'gap'})
                error: str | None
                if ongoing:
                    point = None
                    error = 'ongoing combat resume lacks an owned save'
                elif reward:
                    point = reward_point
                    error = None if point is not None else 'reward resume lacks finished combat'
                else:
                    resumed = next((i for i in window if logs[i]['t'] == 'room'), None)
                    owner = room_index
                    # A nested fight reloads the enclosing event's entrance,
                    # not a nonexistent depth-2 room save. Keep the original
                    # visit lineage across repeated reloads of that event.
                    if (parent_index is not None and prior.get('depth', 1) > 1
                            and resumed is not None
                            and all(prior.get(k) == logs[parent_index].get(k)
                                    for k in ('act', 'floor', 'coord'))
                            and self.same_room(logs[parent_index], logs[resumed])):
                        owner = parent_index
                    origin = aliases.get(owner, owner)
                    # Some recordings end immediately after an ancient reward,
                    # before event_proceed. A subsequent header can explicitly
                    # identify that granted relic in its saved inventory.
                    if (origin not in finished_events and event['t'] == 'header'
                            and prior.get('point_type') == 'ancient' and prior.get('kind') == 'event'):
                        chosen = next((i for i in range(index - 1, owner, -1)
                                       if logs[i]['t'] == 'outcome'
                                       and logs[i].get('decision_type') == 'event'
                                       and logs[i].get('outcome') == 'chosen'), None)
                        if chosen is not None:
                            outcome = logs[chosen]
                            offer: dict[str, Any] = next((e for e in reversed(logs[owner - 1:chosen])
                                          if e['t'] == 'decision' and e.get('event_id') == prior.get('id')
                                          and e.get('decision_id') == outcome.get('decision_id')), {})
                            selected = [o for o in offer.get('options', [])
                                        if o.get('option_index') == outcome.get('option_index')
                                        and o.get('option_id') == outcome.get('option_id')]
                            if (len(selected) == 1 and selected[0].get('grants_relic')
                                    in event.get('starting_relics', [])
                                    and selected[0].get('grants_relic') is not None):
                                finished_events[origin] = RecoveryPoint(chosen, 'event', origin)
                    point = finished_events.get(origin, RecoveryPoint(origin, 'room', origin))
                    error = None
                    if resumed is None or not self.same_room(logs[owner], logs[resumed]):
                        error = 'source resumes a different or unspecified room visit'
                    elif any(logs[i]['t'] in {'gap', 'combat_start', 'room_exit'}
                             for i in range(index + 1, resumed)):
                        error = 'resume window crosses a gameplay boundary'
                    else:
                        aliases[resumed] = origin
                if any(event.get(k) != prior.get(k) for k in ('act', 'floor')):
                    error = 'reload location differs from preceding room visit'
                intent = ReloadIntent(index, point, error)
                if not error and point is not None:
                    self.captures[point.index] = point
                    self.abandoned.append((point.index + (point.mode != 'room'), index))
            self.intents[index] = intent

    @staticmethod
    def same_room(left: dict[str, Any], right: dict[str, Any]) -> bool:
        required = ('act', 'floor', 'kind', 'room_type', 'depth', 'coord')
        return (all(k in left and k in right and left[k] == right[k] for k in required)
                and left.get('id') == right.get('id')
                and left.get('point_type') == right.get('point_type'))

    def room(self, point: RecoveryPoint) -> dict[str, Any]:
        source = self.logs[point.room_index]
        kinds = {'combat': 'ENCOUNTER.', 'event': 'EVENT.'}
        kind = (kinds[source['kind']] + source['id'] if source['kind'] in kinds
                else {'merchant': 'ROOM.MERCHANT', 'restsite': 'ROOM.REST_SITE'}.get(source['kind']))
        if kind is None or source.get('depth') != 1:
            raise CompilationError('unsupported_recovery: unsupported source room entrance')
        col, row = map(int, source['coord'].split(','))
        return dict(act=source['act'], floor=source['floor'] - self.act_starts[source['act']],
                    kind=kind, depth=source['depth'], coord=dict(col=col, row=row))

    def saved_expectations(self, index: int) -> tuple[dict[str, Any], dict[str, int]]:
        """Only saved-stage telemetry; a post-load remap is not a saved snapshot."""
        header = self.logs[index]
        if header['t'] != 'header':
            return {}, {}
        expected = dict(max_hp=header['starting_max_hp'],
                        relics=sorted('RELIC.' + r for r in header['starting_relics']),
                        deck=sorted(['CARD.' + c['id'], c['up'],
                                     'ENCHANTMENT.' + c['enchantment'] if c.get('enchantment') else '',
                                     c.get('amount', 0)] for c in header['starting_deck']))
        evidence = {k: index for k in expected}
        for position in range(index + 1, len(self.logs)):
            event = self.logs[position]
            if event['t'] not in {'resume', 'remap', 'deck'}:
                break
            if event['t'] == 'resume':
                for key in ('hp', 'gold'):
                    if key in event:
                        expected[key], evidence[key] = event[key], position
                break
        return expected, evidence

    @property
    def needs_rewards(self) -> bool:
        return any(i.point is not None and i.point.mode == 'reward' and not i.error
                   for i in self.intents.values())
