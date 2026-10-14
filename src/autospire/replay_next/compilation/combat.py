"""Bind only objects consumed by a source action in the current branch."""

from typing import TYPE_CHECKING, Any

from autospire.game.actions import ActionSpace
from autospire.replay.evidence.source_inputs import classify_source
from autospire.replay_next.candidates import BindingError, CompilationError

if TYPE_CHECKING:
    from autospire.replay_next.compilation.session import SourceCompiler


class CombatInputs:
    def __init__(self, session: "SourceCompiler") -> None:
        self.session = session
        self.cards: dict[int, str] = {}
        self.enemies: dict[int, str] = {}
        self.enemy_kinds: dict[int, str] = {}
        self.enemy_slots: dict[int, str] = {}
        self.enemy_hints: dict[int, str] = {}
        self.hints: dict[int, str] = {}
        self.generations: list[int] = []
        self.active: tuple[Any, ...] | None = None
        self.card_scope: tuple[str, ...] | str | None = None

    def _sync_card_scope(self) -> None:
        evidence = self.session.executor.frame.get('replay_evidence', {})
        opening = tuple(c['ref'] for c in evidence.get('opening_draw_order') or [])
        scope = opening or evidence.get('energy_combat_ref')
        if scope is not None and scope != self.card_scope:
            self.cards.clear()
            self.hints.clear()
            self.generations.clear()
            self.card_scope = scope

    def card_bindings(self, sources: list[dict[str, Any]]) -> dict[int, str]:
        self._sync_card_scope()
        if any(type(source['c']) is not int for source in sources if 'c' in source):
            raise CompilationError('invalid source card identity')
        native = self.session.executor.frame.get('replay_evidence', {}).get('generated_cards', [])
        self.hints.update({cid: card['ref'] for cid, card in zip(self.generations, native)})
        if 'round' in self.session.executor.frame:
            return self.cards
        return self.session.deck

    def binding_conflicts(self, sources: list[dict[str, Any]],
                          available_refs: set[str]) -> list[str]:
        """Find bindings excluding objects otherwise eligible for this input."""
        bindings = self.card_bindings(sources)
        extension = self.session.executor.frame['autospire']
        refs: set[str] = set()
        occupied = set(bindings.values())
        for source in sources:
            available = {card['ref'] for card in extension['cards']
                         if card['ref'] in available_refs and card['kind'] == 'CARD.' + source['id']
                         and ('up' not in source or card['upgrade'] == source['up'])}
            if not available:
                continue
            if source.get('c') in bindings:
                refs.add(bindings[source['c']])
            refs.update(available & occupied)
        return list(refs)

    def target_index(self, event: dict[str, Any],
                     allowed_indices: set[int] | None = None) -> int:
        cid = event['target_cid']
        if self.session.executor.frame['decision'] == 'game_over':
            raise BindingError('source target requested after native game over')
        kind = self.enemy_kinds.get(cid)
        slot = self.enemy_slots.get(cid)
        if slot is not None and (not isinstance(slot, str) or not slot):
            raise CompilationError('invalid source enemy slot')
        available = [enemy for enemy in (self.session.executor.frame['autospire'].get('enemies') or [])
                     if (kind is None or enemy['kind'] == kind)
                     and (slot is None or enemy.get('slot') == slot)
                     and (allowed_indices is None or enemy['index'] in allowed_indices)]
        candidates = [enemy for enemy in available
                      if (cid not in self.enemies or enemy['ref'] == self.enemies[cid])
                      and all(other == cid or ref != enemy['ref']
                              for other, ref in self.enemies.items())]
        if cid not in self.enemies and kind is None:
            raise CompilationError('source target lacks an object declaration')
        candidates.sort(key=lambda e: (e['ref'] != self.enemy_hints.get(cid), e['index']))
        available_refs = {enemy['ref'] for enemy in available}
        related = [ref for other, ref in self.enemies.items()
                   if available_refs and (other == cid or ref in available_refs)]
        selected = self.session.actions.choose(candidates, f'target:{cid}', related_refs=related)
        self.enemies[cid] = selected['ref']
        return int(selected['index'])

    def reset(self) -> None:
        self.cards.clear()
        self.enemies.clear()
        self.enemy_kinds.clear()
        self.enemy_slots.clear()
        self.enemy_hints.clear()
        self.hints.clear()
        self.generations.clear()
        self.active = None
        self.card_scope = None

    def open_turn_end_selection(self, index: int) -> bool:
        if self.session.executor.frame['decision'] != 'combat_play':
            return False
        end = self.session.alignment.preparation.selection_end_turns.get(index)
        if end is None or end in self.session.consumed:
            return False
        self.session.action('end_turn', source_index=end)
        self.session.consumed.add(end)
        return True

    def process(self, event: dict[str, Any], index: int) -> bool:
        kind = event["t"]
        frame = self.session.executor.frame
        extension = frame["autospire"]
        if kind == 'combat_start':
            self.active = tuple(event.get(k) for k in ('act', 'floor', 'combat_id', 'attempt_id'))
            self._sync_card_scope()
            self.enemies.clear()
            self.enemy_kinds = {e['cid']: 'MONSTER.' + e['id'] for e in event.get('enemies', [])}
            self.enemy_slots = {e['cid']: e['slot'] for e in event.get('enemies', []) if e.get('slot') is not None}
            self.enemy_hints = {e['cid']: n['ref'] for e, n in
                                zip(event.get('enemies', []), extension.get('enemies') or [])}
        elif kind == 'spawn' and event.get('side') == 'enemy':
            self.enemy_kinds[event['cid']] = 'MONSTER.' + event['id']
            if event.get('slot') is not None:
                self.enemy_slots[event['cid']] = event['slot']
        elif kind == 'draw_order':
            self._sync_card_scope()
            native = frame.get('replay_evidence', {}).get('opening_draw_order') or []
            # Optional correspondence orders candidates at use; it is not a binding
            # and neither missing nor extra unused declarations gate execution.
            self.hints.update({cid: n['ref'] for cid, n in zip(event['order_c'], native)})
        elif kind == 'generate':
            self._sync_card_scope()
            if type(event.get('c')) is int:
                self.generations.append(event['c'])
        elif kind == 'draw':
            pass
        elif kind == 'transform':
            for cid in (event.get('from_c'), event.get('to_c')):
                if type(cid) is int:
                    self.cards.pop(cid, None)
                    self.session.deck.pop(cid, None)
                    self.hints.pop(cid, None)
        elif kind == 'play' and classify_source(event, index).kind == 'manual_play':
            bindings = self.card_bindings([event])
            legal = list(ActionSpace.from_response(frame).commands.values())
            source_cards = [card for card in extension['cards']
                            if card['zone'] == 'hand' and card['kind'] == 'CARD.' + event['id']
                            and card['upgrade'] == event['up']]
            matching_indices = {card['index'] for card in source_cards
                                if (event['c'] not in bindings or bindings[event['c']] == card['ref'])
                                and all(cid == event['c'] or ref != card['ref']
                                        for cid, ref in bindings.items())}
            commands = [command for command in legal if command['action'] == 'play_card'
                        and command['args']['card_index'] in matching_indices]
            if not commands:
                # A later identity conflict may need to revisit the card binding;
                # targets must still be legal for some source-compatible card.
                indices = {card['index'] for card in source_cards}
                commands = [command for command in legal if command['action'] == 'play_card'
                            and command['args']['card_index'] in indices]
            allowed_targets = {command['args']['target_index'] for command in commands
                               if 'target_index' in command['args']}
            target = self.target_index(event, allowed_targets) if 'target_cid' in event else None
            matches = []
            available_refs = set()
            for card in source_cards:
                args = {'card_index': card['index']}
                if target is not None:
                    args['target_index'] = target
                if dict(cmd='action', action='play_card', args=args) not in legal:
                    continue
                available_refs.add(card['ref'])
                if (event['c'] in bindings and bindings[event['c']] != card['ref']
                        or any(cid != event['c'] and ref == card['ref'] for cid, ref in bindings.items())):
                    continue
                matches.append(card)
            matches.sort(key=lambda c: (c['ref'] != self.hints.get(event['c']), c['index']))
            chosen = self.session.actions.choose(matches, 'played_card',
                related_refs=self.binding_conflicts([event], available_refs)
                if frame['decision'] == 'combat_play' else [])
            bindings[event['c']] = chosen['ref']
            args = {'card_index': chosen['index']}
            if target is not None:
                args['target_index'] = target
            self.session.action('play_card', **args)
        elif kind == "end_turn" and event["side"] == "player":
            if not self.session.alignment.confirm_turn_end(event, frame):
                self.session.action("end_turn")
        elif kind == "orb_passive" and frame["decision"] == "combat_play":
            end = next((i for i in range(index, len(self.session.logs))
                        if self.session.logs[i]["t"] in {"combat_end", "header", "room"}), None)
            tail = self.session.logs[index:end] if end is not None else []
            if (end is not None and self.session.logs[end]["t"] == "combat_end"
                    and tail and all(e["t"] in {"orb_passive", "hit", "death", "power_lost", "block"}
                                     for e in tail)
                    and any(e["t"] == "death" and e.get("killed_by") == event["id"] for e in tail)):
                # Recorder may terminate before it writes end_turn. This is
                # one source-constrained candidate, and the emitted IR
                # contains the exact command accepted by the native engine.
                self.session.action("end_turn")
        else:
            return False
        return True
