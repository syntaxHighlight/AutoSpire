"""Prepare only action ownership needed by compilation; keep recorded fields intact.

SpireCodex v1.1.x CardChangedPiles matches current/previous reward names before
checking the room, and RewardTaken uses the latest decision. Those hints cannot
outweigh a purchase receipt or a unique offered card instance in the same visit.
"""

from bisect import bisect_left
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Literal

from autospire.replay.evidence.source_inputs import classify_source
from autospire.replay_next.candidates import CompilationError


@dataclass
class Decision:
    offer: int
    pick: int | None = None
    outcome: int | None = None
    parent: int | None = None


def selection_outcome_matches(pick: dict[str, Any], event: dict[str, Any]) -> bool:
    # Outcomes can aggregate automatic transformations; the pick identifies
    # the player-submitted cards, including when its receipt arrives after reload.
    return (event.get('outcome') == ('select' if pick['cards'] else 'decline')
            and (event.get('outcome') != 'select' or 'selected_option_indices' not in event
                 or all(c['option_index'] in event['selected_option_indices']
                        for c in pick['cards'] if 'option_index' in c)))


@dataclass(frozen=True)
class Acquisition:
    kind: Literal['purchase', 'reward', 'special_reward']
    anchor: int  # Purchase receipt or card offer, in the unchanged source array.


@dataclass(frozen=True)
class ParentAction:
    kind: Literal['purchase', 'rest', 'relic_reward', 'special_reward']
    receipt: int


class SourcePreparation:
    """A reusable source plan, with no native state, search or execution progress."""

    def __init__(self, logs: list[dict[str, Any]]) -> None:
        self.logs = logs
        self.acquisitions: dict[int, Acquisition] = {}
        self.outcome_types: dict[int, str] = {}
        self.selection_end_turns: dict[int, int] = {}
        self.opening_offers: dict[int, int] = {}
        self.reward_versions: dict[int, list[tuple[int, list[dict[str, Any]]]]] = {}
        self._opening_offers(logs)
        self._selection_end_turns(logs)
        self._reward_skips(logs)
        self._purchases(logs)
        self._special_rewards(logs)
        self._rewards(logs)
        self._decisions(logs)
        self.parents: dict[int, list[ParentAction]] = {}
        self._parent_actions(logs)
        self._relic_rewards(logs)
        self.receipts = {parent.receipt: parent
                         for parents in self.parents.values() for parent in parents}
        self.card_rewards: set[int] = set()
        self._reward_epochs: list[int] = []
        self._event_reward_offers: dict[tuple[int, int | None, int | None, int | None], list[int]] = {}
        offered_cards: set[int] = set()
        epoch = 0
        for index, event in enumerate(logs):
            if event['t'] in {'header', 'gap', 'remap'}:
                epoch += 1
            self._reward_epochs.append(epoch)
            if event['t'] == 'header' or event['t'] == 'remap' and event.get('in_process') is True:
                offered_cards.clear()
            if event['t'] == 'decision' and event.get('decision_type') == 'card_reward':
                for instance in {option.get('instance_id') for option in event.get('options', [])}:
                    key = (epoch, event.get('act'), event.get('floor'), instance)
                    self._event_reward_offers.setdefault(key, []).append(index)
                offered_cards.update(c['instance_id'] for c in event.get('options', [])
                                     if 'instance_id' in c)
            elif event['t'] == 'acquire':
                binding = self.acquisitions.get(index)
                if (binding is not None and binding.kind == 'reward'
                        or binding is None and (event.get('source') == 'reward'
                                                or event.get('c') in offered_cards)):
                    self.card_rewards.add(index)
                    offered_cards.discard(event.get('c'))

    def removal_receipt(self, index: int) -> Decision | None:
        """Recognize the recorder's stale relic identity on a removal receipt.

        Require an adjacent submitted removal and unchanged relic stock across
        the same merchant visit. A delayed selection outcome is not required.
        """
        event = self.logs[index]
        if (index < 2 or event.get('kind') != 'relic'
                or event.get('cost_resource') != 'gold'):
            return None
        removed, pick = self.logs[index - 1], self.logs[index - 2]
        decision = self.decision(index - 2)
        if (removed['t'] != 'remove' or pick['t'] != 'pick' or decision is None
                or self.logs[decision.offer].get('decision_type') != 'deck_select_remove'
                or pick.get('selector') != 'human' or pick.get('n_picked') != 1
                or len(pick.get('cards', [])) != 1 or removed.get('removal_prevented')
                or any(removed.get(k) != pick['cards'][0].get(k) for k in ('c', 'id', 'option_index'))
                or removed.get('decision_id') != self.logs[decision.offer].get('decision_id')
                or any(row.get(k) != event.get(k) for row in (removed, pick) for k in ('act', 'floor'))):
            return None
        before = None
        for row in reversed(self.logs[:decision.offer]):
            if any(row.get(k) != event.get(k) for k in ('act', 'floor')):
                break
            if row['t'] == 'shop':
                before = row
                break
            if row['t'] not in {'room', 'decision', 'pick', 'outcome', 'deck'}:
                break
            if row['t'] == 'room' and row.get('kind') != 'merchant':
                break
        after = None
        for row in self.logs[index + 1:]:
            if any(row.get(k) != event.get(k) for k in ('act', 'floor')):
                break
            if row['t'] == 'shop':
                after = row
                break
            if row['t'] not in {'deck', 'outcome'}:
                break
        if before is None or after is None:
            return None
        price, gold = event.get('cost_current'), event.get('gold_on_hand')
        if (type(price) is not int or type(gold) is not int
                or before.get('removal_stocked') is not True
                or after.get('removal_stocked') is not False
                or before.get('removal_cost') != price or before.get('gold') != gold + price
                or after.get('gold') != gold):
            return None
        old = [r for r in before.get('relics', []) if r.get('id') == event.get('id')]
        new = [r for r in after.get('relics', []) if r.get('id') == event.get('id')]
        if len(old) != 1 or old != new or old[0].get('stocked') is not True:
            return None
        return decision

    def _decisions(self, logs: list[dict[str, Any]]) -> None:
        self.rows: dict[int, Decision] = {}
        self.invalid: set[int] = set()
        self.retired_receipts: dict[int, int] = {}
        offers: dict[tuple[Any, ...], Decision] = {}
        retired: dict[tuple[Any, ...], Decision] = {}
        reload_index: int | None = None
        rests: dict[tuple[Any, ...], int] = {}
        decision: Decision | None
        epoch = 0
        for index, event in enumerate(logs):
            if (event['t'] in {'header', 'gap'}
                    or event['t'] == 'remap' and event.get('in_process') is True):
                retired = {key[1:]: value for key, value in offers.items()
                           if key[0] == epoch and value.outcome is None
                           and logs[value.offer].get('source') == 'deck_select'}
                reload_index = index if event['t'] != 'gap' else None
                epoch += 1
                opening = self.opening_offers.get(index)
                if opening is not None:
                    offer = logs[opening]
                    offers[(epoch, offer.get('act'), offer.get('floor'),
                            offer.get('decision_id'))] = self.rows[opening]
            scope = (epoch, event.get('act'), event.get('floor'))
            key = (*scope, event.get('decision_id'))
            if event['t'] == 'decision':
                if key in offers or type(event.get('decision_id')) is not int:
                    self.invalid.add(index)
                decision = Decision(index, parent=rests.get(scope))
                self.rows[index] = offers[key] = decision
                if event.get('decision_type') == 'rest':
                    rests[scope] = index
                continue
            decision = offers.get(key) if 'decision_id' in event else None
            binding = self.acquisitions.get(index)
            if binding is not None:
                decision = self.rows.get(binding.anchor) if binding.kind == 'reward' else None
            old = retired.get(key[1:])
            if (decision is None and old is not None and reload_index is not None
                    and event['t'] == 'outcome'
                    and event.get('decision_type') == logs[old.offer].get('decision_type')
                    and ((old.pick is not None and selection_outcome_matches(logs[old.pick], event))
                         or old.pick is None and event.get('outcome') == 'decline'
                         and event.get('n_selected') == 0 and event.get('selected_option_indices') == [])):
                self.retired_receipts[index] = reload_index
                retired.pop(key[1:])
                continue
            if event['t'] == 'pick' and 'decision_id' not in event and index:
                prior = logs[index - 1]
                if (prior['t'] == 'decision' and prior.get('source') == 'deck_select'
                        and all(prior.get(k) == event.get(k) for k in ('act', 'floor'))):
                    decision = self.rows[index - 1]
            if decision is None:
                continue
            offer = logs[decision.offer]
            if ('decision_type' in event and event['decision_type'] != offer['decision_type']):
                self.invalid.add(index)
                continue
            self.rows[index] = decision
            if event['t'] in {'pick', 'outcome'}:
                field = event['t']
                if getattr(decision, field) is not None:
                    self.invalid.add(index)
                else:
                    setattr(decision, field, index)

    def _parent_actions(self, logs: list[dict[str, Any]]) -> None:
        for index, event in enumerate(logs):
            if event['t'] != 'rest' or event.get('mimicked') is True or index not in self.rows:
                continue
            decision = self.rows[index]
            commit = decision.offer + 1
            children = [child for position, child in self.rows.items()
                        if position == child.offer and child.parent == decision.offer
                        and decision.offer < position < index and child.pick is not None]
            submitted = [child.pick for child in children
                         if child.pick is not None
                         and (child.outcome is None or logs[child.outcome].get('outcome') != 'decline')]
            # Preview/cancel is not a submitted parent action. After the last
            # preview, the parent must precede its effects (including rewards),
            # even when the recorder writes the rest completion after them.
            while commit < index:
                child = self.rows.get(commit)
                if child is not None and child.parent == decision.offer and child.offer == commit:
                    if child.pick is None:
                        break
                    if child.outcome is not None and logs[child.outcome].get('outcome') == 'decline':
                        commit = child.pick + 1
                        continue
                    commit = child.pick
                    break
                if (child is not None and child.parent == decision.offer and child.pick is not None
                        and child.outcome == commit and logs[commit].get('outcome') == 'decline'):
                    commit += 1
                    continue
                break
            if submitted:
                # Entry effects (e.g. Eternal Feather healing) can precede a
                # cancelled preview. They do not submit SMITH/COOK themselves.
                commit = min(submitted)
            if (logs[decision.offer].get('decision_type') == 'rest'
                    and not any(e['t'] in {'room', 'room_exit', 'header', 'gap'}
                                for e in logs[decision.offer + 1:index])):
                self.parents.setdefault(commit, []).append(ParentAction('rest', index))
        for index, binding in self.acquisitions.items():
            if binding.kind == 'purchase':
                self.parents.setdefault(index, []).append(ParentAction('purchase', binding.anchor))
            elif binding.kind == 'special_reward':
                self.parents.setdefault(index, []).append(ParentAction('special_reward', binding.anchor))
        for index, event in enumerate(logs):
            if event['t'] != 'buy' or event.get('kind') != 'relic':
                continue
            grants = []
            for position in range(index - 1, -1, -1):
                row = logs[position]
                record = classify_source(row, position)
                if (record.role == 'control' or row['t'] == 'buy'
                        or row['t'] == 'remap'
                        or any(row.get(k) != event.get(k) for k in ('act', 'floor'))
                        or record.role in {'input', 'choice_result'}
                        and record.kind not in {'selection', 'card_reward'}):
                    break
                if row['t'] == 'relic':
                    if row.get('id') != event.get('id'):
                        break
                    grants.append(position)
            # Ordinary purchases keep their original source position. Advance
            # only a parent whose nested player input precedes the buy receipt.
            if len(grants) == 1 and any(
                classify_source(logs[i], i).kind in {'selection', 'card_reward'}
                and classify_source(logs[i], i).role in {'input', 'choice_result'}
                for i in range(grants[0] + 1, index)
            ):
                self.parents.setdefault(grants[0], []).append(ParentAction('purchase', index))

    def _relic_rewards(self, logs: list[dict[str, Any]]) -> None:
        pending: dict[str, list[int]] = {}
        place: tuple[Any, Any] | None = None
        for index, event in enumerate(logs):
            current = (event.get('act'), event.get('floor'))
            if current != place or event['t'] in {'header', 'gap', 'remap', 'room', 'room_exit',
                                                 'combat_start', 'combat_end', 'end', 'buy'}:
                pending.clear()
                place = current
            if event['t'] == 'relic' and not any(
                p.kind == 'purchase' for p in self.parents.get(index, [])) and event.get('id'):
                pending.setdefault(event['id'], []).append(index)
            elif event['t'] == 'resolve' and event.get('reward_kind') == 'RelicReward':
                grants = pending.pop(event.get('id') or '', [])
                if len(grants) == 1:
                    self.parents.setdefault(grants[0], []).append(ParentAction('relic_reward', index))

    def reward_skip_group(self, index: int) -> list[int]:
        """Receipts for one whole reward-set skip, bounded by source activity."""
        indices = []
        event = self.logs[index]
        for position in range(index, len(self.logs)):
            row = self.logs[position]
            kind = self.outcome_types.get(position, row.get('decision_type'))
            if any(row.get(k) != event.get(k) for k in ('act', 'floor')):
                break
            if row['t'] == 'decision' and kind in {'card_reward', 'relic_reward'}:
                continue
            if (row['t'] != 'outcome' or row.get('outcome') != 'skip'
                    or kind not in {'card_reward', 'relic_reward'}):
                break
            indices.append(position)
        return indices

    def late_reward_skips(self, index: int, consumed: set[int], *,
                          act: int, floor: int) -> Iterator[int]:
        """Late skip receipts before the next input or visit boundary.

        The caller updates consumed while yielding groups of receipts.
        """
        for position in range(index + 1, len(self.logs)):
            event = self.logs[position]
            if (position not in consumed and event['t'] == 'outcome'
                    and self.outcome_types.get(position, event.get('decision_type'))
                    in {'card_reward', 'relic_reward'} and event.get('outcome') == 'skip'
                    and (event.get('act'), event.get('floor')) == (act, floor)):
                yield position
                continue
            if position in consumed:
                continue
            if (event['t'] in {'room', 'header', 'end'}
                    or classify_source(event, position).role in {'input', 'choice_result'}):
                break

    def _opening_offers(self, logs: list[dict[str, Any]]) -> None:
        # An event's opening callback can run just before the in-process reload
        # remap is logged. Associate that declaration with its following room;
        # the complete native page is still checked when its outcome is used.
        for index, event in enumerate(logs):
            if not index or event['t'] != 'remap' or event.get('in_process') is not True:
                continue
            offer = logs[index - 1]
            if (offer['t'] != 'decision' or offer.get('decision_type') != 'event'
                    or not offer.get('event_id')
                    or any(offer.get(k) != event.get(k) for k in ('act', 'floor'))):
                continue
            room = next((logs[i] for i in range(index + 1, len(logs)) if logs[i]['t'] != 'deck'), {})
            if (room.get('t') == 'room' and room.get('kind') == 'event'
                    and room.get('id') == offer['event_id']
                    and all(room.get(k) == event.get(k) for k in ('act', 'floor'))):
                self.opening_offers[index] = index - 1

    def _selection_end_turns(self, logs: list[dict[str, Any]]) -> None:
        pending: list[int] = []
        place: tuple[Any, Any] | None = None
        for index, event in enumerate(logs):
            current = (event.get('act'), event.get('floor'))
            if current != place:
                pending.clear()
                place = current
            record = classify_source(event, index)
            if record.kind == 'end_turn' and record.role == 'input':
                self.selection_end_turns.update((pick, index) for pick in pending)
                pending.clear()
            elif record.kind == 'selection':
                pending.append(index)
            elif record.role != 'effect' or event['t'] in {'remap', 'turn', 'end_turn'}:
                pending.clear()

    def _reward_skips(self, logs: list[dict[str, Any]]) -> None:
        # CardRewardSkipped is the recorder's only producer of outcome=skip.
        # DemoteDecision may have cleared its one-deep cache after another reward.
        # Recover the action type, not an invented offer identity. Keep late
        # room_exit receipts, but never carry evidence into another visit/reload.
        offered = False
        place: tuple[Any, Any] | None = None
        for index, event in enumerate(logs):
            current = (event.get('act'), event.get('floor'))
            if current != place or event['t'] in {'room', 'header', 'gap', 'remap', 'end'}:
                offered = False
                place = current
            if event['t'] == 'decision' and event.get('decision_type') == 'card_reward':
                offered = True
            if (offered and event['t'] == 'outcome' and event.get('outcome') == 'skip'
                    and event.get('decision_id') == 0 and 'decision_type' not in event):
                self.outcome_types[index] = 'card_reward'

    def _special_rewards(self, logs: list[dict[str, Any]]) -> None:
        pending: int | None = None
        for index, event in enumerate(logs):
            if pending is not None:
                acquired = logs[pending]
                same_place = all(event.get(k) == acquired.get(k) for k in ('act', 'floor'))
                if (same_place and event['t'] == 'resolve'
                        and event.get('reward_kind') == 'SpecialCardReward'
                        and event.get('id', acquired['id']) == acquired['id']):
                    self.acquisitions[pending] = Acquisition('special_reward', index)
                elif same_place and event['t'] == 'relic_counter':
                    continue  # Native acquisition hooks can precede the receipt.
                pending = None
            if (event['t'] == 'acquire' and index not in self.acquisitions
                    and event.get('id') and type(event.get('c')) is int):
                pending = index

    def purchase_offer(self, index: int) -> dict[str, Any] | None:
        """Find the pre-purchase quote in this visit, never across another input."""
        purchase = self.logs[index]
        for position in range(index - 1, -1, -1):
            event = self.logs[position]
            if any(event.get(k) != purchase.get(k) for k in ('act', 'floor')):
                return None
            if event['t'] == 'shop':
                return event
            # The recorder emits the initial inventory immediately before room.
            if event['t'] == 'room' and event.get('kind') == 'merchant':
                prior = self.logs[position - 1] if position else {}
                return prior if (prior.get('t') == 'shop' and all(
                    prior.get(k) == purchase.get(k) for k in ('act', 'floor'))) else None
            if (event['t'] in {'room', 'room_exit', 'header', 'remap', 'gap'}
                    or classify_source(event, position).role != 'effect'):
                return None
        return None

    def _purchases(self, logs: list[dict[str, Any]]) -> None:
        pending: list[int] = []
        merchant = False
        place: tuple[Any, Any] | None = None
        for index, event in enumerate(logs):
            current = (event.get('act'), event.get('floor'))
            if current != place or event['t'] in {'header', 'gap', 'remap', 'room', 'room_exit'}:
                pending.clear()
                merchant = event['t'] == 'room' and event.get('kind') == 'merchant'
                place = current
            if event['t'] == 'shop':
                merchant = True
            if not merchant:
                continue
            if event['t'] == 'acquire':
                pending.append(index)
            elif event['t'] == 'buy':
                matches = [i for i in pending if logs[i].get('id') == event.get('id')]
                if event.get('kind') == 'card' and event.get('id') and len(matches) == 1:
                    self.acquisitions[matches[0]] = Acquisition('purchase', index)
                pending.clear()
            elif classify_source(event, index).role != 'effect':
                pending.clear()  # Never associate across another player choice.

    def _rewards(self, logs: list[dict[str, Any]]) -> None:
        # Index instances, not card names or the recorder's one-deep decision cache.
        instances: dict[int, set[int]] = {}
        offered: dict[int, list[dict[str, Any]]] = {}
        active: set[int] = set()
        decisions: dict[int, set[int]] = {}
        deck: set[int] = set()
        relic_grant = False
        place: tuple[Any, Any] | None = None
        for index, event in enumerate(logs):
            current = (event.get('act'), event.get('floor'))
            if current != place or event['t'] in {
                'header', 'gap', 'remap', 'room', 'room_exit', 'combat_start', 'combat_end', 'end',
            }:
                instances.clear()
                offered.clear()
                active.clear()
                decisions.clear()
                relic_grant = False
                place = current
            if event['t'] == 'deck':
                deck = {c['c'] for c in event.get('cards', [])}
            if event['t'] == 'relic':
                relic_grant = True
            elif event['t'] == 'resolve' and event.get('reward_kind') == 'RelicReward':
                relic_grant = False
            elif event['t'] == 'upgrade' and relic_grant and event.get('c') not in deck:
                # Reward hooks can replace a displayed card with an upgraded
                # clone without emitting another offer. Only the explicit
                # upgrade of an outstanding offered model can refresh it.
                upgrades = [(anchor, slot) for anchor in active
                           for slot, option in enumerate(offered[anchor])
                           if option.get('option_id') == event.get('id')
                           and option.get('up', 0) == 0]
                if len(upgrades) == 1 and type(event.get('c')) is int:
                    anchor, slot = upgrades[0]
                    options = list(offered[anchor])
                    old = options[slot]
                    options[slot] = dict(old, instance_id=event['c'], up=1)
                    offered[anchor] = options
                    if type(old.get('instance_id')) is int:
                        instances[old['instance_id']].discard(anchor)
                    instances.setdefault(event['c'], set()).add(anchor)
                    self.reward_versions.setdefault(anchor, []).append((index, options))
            if event['t'] == 'decision' and event.get('decision_type') == 'card_reward':
                decision_id = event.get('decision_id')
                if type(decision_id) is not int:
                    continue
                # A new generation replaces this decision's previous offered set.
                active.difference_update(decisions.get(decision_id, set()))
                decisions[decision_id] = {index}
                active.add(index)
                offered[index] = event.get('options', [])
                for option in offered[index]:
                    cid = option.get('instance_id')
                    if type(cid) is int:
                        instances.setdefault(cid, set()).add(index)
            elif event['t'] == 'outcome' and event.get('outcome') in {'skip', 'reroll'}:
                decision_id = event.get('decision_id')
                if type(decision_id) is int:
                    active.difference_update(decisions.get(decision_id, set()))
            elif event['t'] == 'acquire' and index not in self.acquisitions:
                cid = event.get('c')
                if type(cid) is not int:
                    continue
                matches = []
                for offer in instances.get(cid, set()) & active:
                    options = [o for o in offered[offer]
                               if o.get('instance_id') == event.get('c')
                               and o.get('option_id') == event.get('id')
                               and o.get('selectable') is True]
                    if len(options) == 1:
                        matches.append(offer)
                if len(matches) == 1:
                    self.acquisitions[index] = Acquisition('reward', matches[0])
                    active.remove(matches[0])

    def decision(self, index: int) -> Decision | None:
        if index in self.invalid:
            raise CompilationError('conflicting source decision association')
        return self.rows.get(index)

    def reward_offer(self, index: int) -> dict[str, Any] | None:
        if index in self.outcome_types:
            return None  # Type recovered; choose among native pending rewards.
        binding = self.acquisitions.get(index)
        if binding is not None:
            if binding.kind != 'reward':
                return None
            self.decision(binding.anchor)
            return self._reward_version(binding.anchor, index)
        decision = self.decision(index)
        event = self.logs[index]
        if 'decision_id' in event and decision is None:
            raise CompilationError('card reward lacks its explicit source decision')
        if decision is not None and self.logs[decision.offer]['decision_type'] == 'card_reward':
            return self._reward_version(decision.offer, index)
        if event.get('t') != 'acquire' or 'c' not in event:
            return None
        if decision is not None and event.get('source') != 'event':
            raise CompilationError('card reward acquisition has a conflicting decision type')
        # Some event acquisitions retain the parent event's decision ID. The
        # explicitly offered card instance may still identify its reward.
        matches = []
        key = (self._reward_epochs[index], event.get('act'), event.get('floor'), event['c'])
        offers = self._event_reward_offers.get(key, [])
        for prior in reversed(offers[:bisect_left(offers, index)]):
            self.decision(prior)
            matches.append(self.logs[prior])
        if len(matches) > 1:
            raise CompilationError('ambiguous source card reward offer')
        return matches[0] if matches else None

    def _reward_version(self, anchor: int, index: int) -> dict[str, Any]:
        for at, options in reversed(self.reward_versions.get(anchor, [])):
            if at <= index:
                return dict(self.logs[anchor], options=options)
        return self.logs[anchor]

    def evidence(self, logs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Compact explanations for changed ownership, never a rewritten journal."""
        result = []
        for index, kind in sorted(self.outcome_types.items()):
            event = logs[index]
            result.append(dict(index=index, sequence=event.get('s'), kind=kind,
                               rule='card_reward_skip_cleared_cache',
                               recorded={'decision_id': event['decision_id']}))
        for index, binding in sorted(self.acquisitions.items()):
            event, anchor = logs[index], logs[binding.anchor]
            if (binding.kind == 'purchase' and event.get('source') == 'shop'
                    and 'decision_id' not in event):
                continue
            if (binding.kind == 'reward' and event.get('source') == 'reward'
                    and event.get('decision_id') == anchor.get('decision_id')):
                continue
            result.append(dict(index=index, sequence=event.get('s'), kind=binding.kind,
                               anchor=binding.anchor, anchor_sequence=anchor.get('s'),
                               rule={'purchase': 'purchase_receipt', 'reward': 'offered_instance',
                                     'special_reward': 'special_reward_receipt'}[binding.kind],
                               recorded={key: event[key] for key in ('source', 'decision_id') if key in event}))
        return result
