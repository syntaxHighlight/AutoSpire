"""Associate source decisions and native completions, without executing game rules."""

from collections import deque
from typing import Any

from autospire.replay_next.candidates import BindingError, CompilationError, selection_bindings
from autospire.replay_next.preparation import (
    Decision,
    SourcePreparation,
    selection_outcome_matches,
)


class SourceAlignment:
    """Recorder acknowledgements and native completion have independent positions.

    Prepared acquisition ownership, explicit decisions and adjacent deck picks
    join source rows. Native receipts belong to one action window; restore invalidates
    all execution progress, but never rewrites the immutable source associations.
    """

    def __init__(self, logs: list[dict[str, Any]],
                 preparation: SourcePreparation | None = None) -> None:
        self.logs = logs
        self.preparation = preparation if preparation is not None else SourcePreparation(logs)
        self.active_reload: int | None = None
        self.parents: dict[int, bool] = {}  # Submitted receipt -> completion confirmed.
        self.completed: dict[int, int | None] = {}
        self.selections: deque[list[dict[str, Any]]] = deque()
        self.selection_entry: tuple[int, int] | None = None
        self.removed_potions: list[dict[str, Any]] = []
        self.automatic_potions: list[dict[str, Any]] = []
        self.last_action = -1
        self.ended_turns: set[tuple[str, int]] = set()
        self.accounted_turn_ends: set[tuple[str, int]] = set()

    def submit_parent(self, index: int) -> None:
        parent = self.preparation.receipts.get(index)
        if parent is None or index in self.parents:
            raise CompilationError('source parent submitted twice or without its receipt')
        self.parents[index] = False

    def confirm_removal_purchase(self, index: int, frame: dict[str, Any]) -> bool:
        decision = self.preparation.removal_receipt(index)
        if (decision is None or decision.offer not in self.completed
                or self.last_action != decision.pick or frame.get('decision') != 'shop'):
            return False
        receipt = frame.get('replay_evidence', {}).get('merchant_purchase') or {}
        event = self.logs[index]
        return (receipt.get('action') == 'remove_card' and receipt.get('success') is True
                and receipt.get('price_before') == event['cost_current']
                and receipt.get('gold_after') == event['gold_on_hand'])

    def confirm_parent(self, index: int) -> bool:
        parent = self.preparation.receipts.get(index)
        if parent is None:
            return False
        if index not in self.parents:
            if parent.kind == 'relic_reward':
                return False  # A relic grant may already be a different parent's effect.
            raise CompilationError('source parent receipt lacks its submitted parent')
        if self.parents[index]:
            raise CompilationError('source receipt lacks its submitted parent or was confirmed twice')
        self.parents[index] = True
        return True

    def handled_by_parent(self, index: int) -> bool:
        # Rest can open an independent reward at its submission position;
        # that acquisition still needs its own input.
        return any(parent.kind != 'rest' and parent.receipt in self.parents
                   for parent in self.preparation.parents.get(index, []))

    def decision(self, index: int) -> Decision | None:
        return self.preparation.decision(index)

    def decline(self, index: int) -> Decision | None:
        decision = self.decision(index)
        if decision is None or decision.outcome is None:
            return None
        offer, outcome = self.logs[decision.offer], self.logs[decision.outcome]
        if outcome.get('outcome') != 'decline':
            return None
        if (offer.get('source') != 'deck_select' or offer.get('decline_available') is not True
                or type(outcome.get('n_selected')) is not int or outcome['n_selected'] != 0
                or outcome.get('selected_option_indices') != []):
            raise CompilationError('source decline lacks a cancelable closed offer')
        if decision.pick is not None:
            pick = self.logs[decision.pick]
            if (pick.get('selector') != 'human' or type(pick.get('n_picked')) is not int
                    or pick['n_picked'] != 0 or pick.get('cards') != []
                    or not decision.offer < decision.pick < decision.outcome):
                raise CompilationError('source decline conflicts with its pick')
        elif index == decision.outcome and self.last_action > decision.offer:
            raise CompilationError('source decline no longer owns the native prompt')
        return decision

    def complete(self, index: int, option: int | None = None) -> None:
        decision = self.decision(index)
        if decision is not None:
            if decision.offer in self.completed:
                raise CompilationError('source decision completed twice')
            self.completed[decision.offer] = option

    def acknowledged(self, index: int) -> bool:
        if index in self.preparation.retired_receipts:
            if self.active_reload != self.preparation.retired_receipts[index]:
                raise CompilationError('retired source receipt requires its completed reload')
            return True
        decision = self.decision(index)
        if decision is None or decision.offer not in self.completed:
            return False
        event = self.logs[index]
        if event['t'] == 'outcome':
            if decision.outcome != index or decision.pick is None:
                raise CompilationError('source outcome lacks its completed pick')
            pick = self.logs[decision.pick]
            if not selection_outcome_matches(pick, event):
                raise CompilationError('source outcome conflicts with its completed pick')
            if event.get('outcome') == 'decline':
                self.decline(index)
        elif event['t'] == 'rest' and event.get('option_index') != self.completed[decision.offer]:
            raise CompilationError('rest completion conflicts with submitted option')
        return True

    def reset(self, reload_index: int | None = None) -> None:
        self.active_reload = reload_index
        self.parents.clear()
        self.completed.clear()
        self.selections.clear()
        self.selection_entry = None
        self.removed_potions.clear()
        self.automatic_potions.clear()
        self.ended_turns.clear()
        self.accounted_turn_ends.clear()
        self.last_action = -1

    def boundary(self, *, opening: tuple[int, int] | None = None) -> None:
        if opening is None or opening != self.selection_entry:
            self.selections.clear()
        self.removed_potions.clear()
        self.automatic_potions.clear()

    def before_action(self) -> None:
        self.selections.clear()
        self.removed_potions.clear()
        self.automatic_potions.clear()

    def record_action(self, name: str, before: dict[str, Any], after: dict[str, Any], index: int) -> None:
        self.last_action = index
        combat = before.get('replay_evidence', {}).get('energy_combat_ref')
        turn = before.get('round')
        if name == 'end_turn' and combat is not None and type(turn) is int:
            self.accounted_turn_ends.add((combat, turn))
        if (combat is not None and type(turn) is int
                and after.get('replay_evidence', {}).get('energy_combat_ref') == combat
                and (after.get('round') == turn + 1 or
                     after.get('round') == turn
                     and before.get('replay_evidence', {}).get('combat_current_side') == 'player'
                     and after.get('replay_evidence', {}).get('combat_current_side') == 'enemy')):
            key = (combat, turn)
            if key not in self.accounted_turn_ends:
                self.ended_turns.add(key)
            # A pending enemy choice can return before the round increments.
            # Its continuation must not acknowledge this same turn a second time.
            self.accounted_turn_ends.add(key)
        previous = before.get('replay_evidence', {}).get('selections', [])
        current = after.get('replay_evidence', {}).get('selections', [])
        if current[:len(previous)] != previous:
            if name != 'select_map_node':
                raise CompilationError('native selection history changed within an action window')
            previous = []
        self.selections.extend(current[len(previous):])
        # Map entry can complete automatic opening choices before the recorder
        # emits room/combat_start. Keep their receipts for this room's picks.
        context = after.get('context', {})
        self.selection_entry = ((context['act'], context['floor'])
                                if name == 'select_map_node' and self.selections
                                and 'act' in context and 'floor' in context else None)
        # Automatic potion telemetry belongs to the native action's effects,
        # whether the potion has already disappeared or is still queued/present.
        potions = {p['ref']: p for frame in (after, before)
                   for p in frame.get('autospire', {}).get('potions', [])}
        self.automatic_potions = [p for p in potions.values() if p.get('usage') == 'Automatic']
        if name == 'choose_option' and before['decision'] == 'event_choice':
            remaining = {p['ref'] for p in after['autospire']['potions']}
            self.removed_potions = [p for p in before['autospire']['potions'] if p['ref'] not in remaining]

    def confirm_turn_end(self, event: dict[str, Any], frame: dict[str, Any]) -> bool:
        """A card/selection may have already advanced the native combat turn."""
        key = (frame.get('replay_evidence', {}).get('energy_combat_ref'), event.get('n'))
        if key not in self.ended_turns:
            return False
        self.ended_turns.remove(key)
        return True

    def is_automatic_potion(self, event: dict[str, Any]) -> bool:
        """Classify telemetry, not a consumption receipt or an extra player input.

        Native actions and subsequent checkpoints still establish game state;
        presence alone does not assert that the automatic effect has completed.
        """
        return any(p['kind'] == 'POTION.' + event['id']
                   and ('potion_index' not in event or (type(event['potion_index']) is int
                        and p['index'] == event['potion_index'])) for p in self.automatic_potions)

    def confirm_selection(self, event: dict[str, Any], bindings: dict[int, str]) -> dict[int, str] | None:
        if not self.selections:
            return None
        bound = selection_bindings(event['cards'], self.selections[0], bindings)
        self.selections.popleft()
        return bound

    def confirm_potion(self, event: dict[str, Any]) -> bool:
        if "potion_index" in event and (
            type(event["potion_index"]) is not int or event["potion_index"] < 0
        ):
            raise CompilationError("invalid recorded potion slot")
        if not self.removed_potions:
            return False
        matches = [p for p in self.removed_potions if p['kind'] == 'POTION.' + event['id']
                   and ('potion_index' not in event or (type(event['potion_index']) is int
                        and p['index'] == event['potion_index']))]
        if not matches:
            raise BindingError('potion removal conflicts with its native parent effect')
        self.removed_potions.remove(matches[0])
        return True
