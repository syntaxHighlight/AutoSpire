"""Bind recorded player choices to the current native decision surface."""

from typing import TYPE_CHECKING, Any

from autospire.game.actions import ActionSpace
from autospire.game.automatic import automatic_command
from autospire.replay.evidence.source_cards import validate_declined_deck_offer
from autospire.replay.evidence.source_rewards import check_gold_reward_removal
from autospire.replay_next.candidates import (
    CompilationError,
    bundle_candidates,
    card_candidates,
    card_reward_candidates,
    event_candidates,
    potion_candidates,
    resolve_candidates,
    shop_candidates,
)

if TYPE_CHECKING:
    from autospire.replay_next.compilation.session import SourceCompiler


class SourceActions:
    def __init__(self, session: "SourceCompiler") -> None:
        self.session = session

    def prepare(self, index: int) -> None:
        """Submit a parent before the source effects and nested choices it owns."""
        alignment = self.session.alignment
        for parent in alignment.preparation.parents.get(index, []):
            event = self.session.logs[parent.receipt]
            if parent.kind == 'purchase':
                self.buy(event, parent.receipt)
            elif parent.kind == 'rest':
                self.submit_rest(event, parent.receipt)
            elif parent.kind == 'special_reward':
                self.take_reward('special_card', self.session.logs[index]['id'])
            else:
                grant = self.session.logs[index]
                if not self.relic_reward_available(grant):
                    continue  # Already granted automatically by its native parent.
                self.take_reward('relic', grant['id'])
            alignment.submit_parent(parent.receipt)

    def relic_reward_available(self, event: dict[str, Any]) -> bool:
        return any(r['kind'] == 'relic' and r['model_id'] == 'RELIC.' + event['id']
                   for r in self.session.executor.frame['autospire'].get('rewards', []))

    def process(self, event: dict[str, Any], index: int) -> bool:
        """Execute a source choice, or confirm its previously submitted parent."""
        kind = event['t']
        alignment = self.session.alignment
        if kind == 'pick':
            self.select_cards(event)
        elif kind in {'buy', 'rest', 'resolve'} and alignment.confirm_parent(index):
            pass
        elif kind in {'acquire', 'relic'} and alignment.handled_by_parent(index):
            pass
        elif kind == 'relic' and self.relic_reward_available(event):
            self.take_reward('relic', event['id'])
        elif kind == 'resolve' and event.get('reward_kind') in {
            'GoldReward', 'PotionReward', 'RelicReward', 'SpecialCardReward',
        }:
            self.take_reward({'GoldReward': 'gold', 'PotionReward': 'potion',
                              'RelicReward': 'relic', 'SpecialCardReward': 'special_card'}[
                                  event['reward_kind']], event.get('id'),
                             amount=event.get('gold') if event['reward_kind'] == 'GoldReward' else None)
        elif kind == 'acquire' and index in alignment.preparation.card_rewards:
            if self.session.executor.frame['decision'] == 'reward_screen':
                reward = self.card_reward(index, event)
                self.session.action('take_reward', reward_index=reward['index'])
            prompt = self.session.executor.frame['autospire'].get('prompt', {})
            if prompt.get('kind') != 'card_reward':
                raise CompilationError('reward acquisition lacks native card reward prompt')
            options = card_candidates(self.session.executor.frame, event, {})
            chosen = self.choose(options, 'reward_card')
            self.session.action('select_card_reward', card_index=chosen['index'])
        elif kind == 'buy':
            if event['kind'] != 'removal_service' or not alignment.acknowledged(index):
                self.buy(event, index)
        elif kind == 'rest':
            self.submit_rest(event, index)
        elif kind in {'potion_start', 'potion_dropped'}:
            self.potion(event)
        elif kind == 'event_proceed' and self.session.executor.frame['decision'] == 'event_choice':
            commands = list(ActionSpace.from_response(self.session.executor.frame).commands.values())
            if len(commands) != 1:
                raise CompilationError('event continuation is ambiguous')
            if automatic_command(self.session.executor.frame) is not None:
                self.session.automatic()
            else:
                self.session.action(commands[0]['action'], **commands[0]['args'])
        elif kind == 'decision':
            if event['decision_type'] not in {
                'card_reward', 'event', 'map_node', 'rest', 'relic_reward', 'treasure',
            } and not event['decision_type'].startswith('deck_select_'):
                raise CompilationError(f"unsupported decision: {event['decision_type']}")
        else:
            return False
        return True

    def outcome(self, event: dict[str, Any], index: int) -> None:
        frame = self.session.executor.frame
        extension = frame['autospire']
        decision = self.session.alignment.preparation.outcome_types.get(
            index, event.get("decision_type")
        )
        if decision is None:
            raise CompilationError("source_insufficient: outcome decision type")
        if decision == "treasure" and event["outcome"] == "select":
            if not any(
                r["kind"] == "RELIC." + event["option_id"] for r in extension["relics"]
            ):
                raise CompilationError("native treasure grant differs from source choice")
            return
        if self.session.alignment.acknowledged(index):
            return
        if event["outcome"] == "decline" and self.session.alignment.decline(index) is not None:
            if self.session.executor.frame["autospire"].get("prompt", {}).get("cancelable"):
                self.select_cards(
                    dict(event, cards=[], n_picked=0, selector="human")
                )
                return
            raise CompilationError("source decline lacks native cancellation prompt")
        if decision in {"card_reward", "relic_reward"} and event["outcome"] == "skip":
            self.skip_rewards(index)
            return
        if event["outcome"] != "chosen":
            raise CompilationError(f"unsupported outcome: {event['outcome']}")
        if decision == "event":
            choices = extension.get("choices", [])
            if (
                event["s"] in self.session.ending_dialogues
                and len(choices) == 1
                and choices[0]["kind"] == "PROCEED"
                and choices[0]["enabled"]
            ):
                return  # Cosmetic source dialogue; native PROCEED must still execute.
            association = self.session.alignment.decision(index)
            offer = self.session.logs[association.offer] if association is not None else None
            choice = self.choose(
                event_candidates(frame, event, offer), "event_option"
            )
            self.session.action("choose_option", option_index=choice["index"])
        elif decision == "map_node":
            self.session.select_map_node(event["option_id"])
        else:
            raise CompilationError(f"unsupported decision: {decision}")

    def choose(self, candidates: list[dict[str, Any]], label: str,
               *, action: str | None = None) -> dict[str, Any]:
        return resolve_candidates(candidates, frame=self.session.executor.frame, at=self.session.at,
                                  label=label, plan=self.session.plan, action=action)

    def take_reward(self, kind: str, model: str | None = None, *, amount: int | None = None) -> None:
        frame = self.session.executor.frame
        choices = [r for r in frame["autospire"].get("rewards", [])
                   if r["kind"] == kind and r["enabled"]
                   and (model is None or r["model_id"].split(".")[-1] == model)
                   and (amount is None or r.get("amount") == amount)]
        chosen = self.choose(choices, kind + "_reward", action="take_reward")
        self.session.action("take_reward", reward_index=chosen["index"])
        if kind == "gold" and len(choices) > 1:
            check_gold_reward_removal(  # type: ignore[no-untyped-call]
                frame["autospire"]["rewards"], self.session.executor.frame["autospire"]["rewards"], chosen)

    def card_reward(self, index: int, acquired: dict[str, Any] | None = None) -> dict[str, Any]:
        return self.choose(card_reward_candidates(self.session.executor.frame,
                           self.session.alignment.preparation.reward_offer(index), acquired), 'card_reward')

    def skip_rewards(self, index: int) -> None:
        """OnSkipped receipts describe rejection, not closing a card preview."""
        frame = self.session.executor.frame
        legal = ActionSpace.from_response(frame).commands.values()
        if any(c['action'] == 'skip_reward' for c in legal):
            reward = (self.choose(self.skipped_relics(index), 'relic_reward_skip')
                      if self.session.logs[index].get('decision_type') == 'relic_reward'
                      else self.card_reward(index))
            self.session.action('skip_reward', reward_index=reward['index'])
            self.session.consumed.add(index)
            return
        # Native reward sets expose whole-set skipping only. The recorder emits
        # card and relic OnSkipped receipts for that same operation.
        indices = self.session.alignment.preparation.reward_skip_group(index)
        relic_indices = [i for i in indices if self.session.logs[i].get('decision_type') == 'relic_reward']
        card_indices = [i for i in indices if i not in relic_indices]
        remaining = [r for r in frame['autospire'].get('rewards', []) if r['kind'] == 'card']
        if not indices or len(remaining) != len(card_indices):
            raise CompilationError('reward set skip lacks its remaining card receipts')
        # Validate explicit offers as a multiset. No unique per-receipt identity
        # is needed: all these native rewards are rejected in the same operation.
        offers = [self.session.alignment.preparation.reward_offer(i) for i in card_indices]
        for offer in (o for o in offers if o is not None):
            candidates = card_reward_candidates(frame, offer)
            match = next((r for r in remaining if r in candidates), None)
            if match is None:
                raise CompilationError('reward set skip conflicts with its card offers')
            remaining.remove(match)
        relics = [r for r in frame['autospire'].get('rewards', []) if r['kind'] == 'relic']
        for receipt in relic_indices:
            candidates = self.skipped_relics(receipt)
            match = next((r for r in relics if r in candidates), None)
            if match is None:
                raise CompilationError('reward set skip conflicts with its relic offers')
            relics.remove(match)
        self.session.action('leave_rewards')
        self.session.consumed.update(indices)

    def skipped_relics(self, index: int) -> list[dict[str, Any]]:
        decision = self.session.alignment.decision(index)
        offer = self.session.logs[decision.offer] if decision is not None else {}
        options = offer.get('options', [])
        if (offer.get('decision_type') != 'relic_reward' or len(options) != 1
                or options[0].get('option_kind') != 'relic'):
            raise CompilationError('relic reward skip lacks its source offer')
        return [r for r in self.session.executor.frame['autospire'].get('rewards', [])
                if r['kind'] == 'relic' and r['model_id'] == 'RELIC.' + options[0]['option_id']]

    def buy(self, event: dict[str, Any], source_index: int) -> None:
        candidates = shop_candidates(self.session.executor.frame, event)
        post_purchase_price = False
        if not candidates:
            offer = self.session.alignment.preparation.purchase_offer(source_index)
            if offer is not None:
                candidates = shop_candidates(self.session.executor.frame, event, offer)
                post_purchase_price = bool(candidates)
        chosen = self.choose(candidates, 'shop_choice')
        self.session.action('buy_' + event['kind'], **{chosen['argument']: chosen['index']})
        if post_purchase_price:
            receipt = self.session.executor.frame.get('replay_evidence', {}).get('merchant_purchase')
            if (not receipt or receipt.get('entry_ref') != chosen['ref']
                    or receipt.get('action') != chosen['action'] or receipt.get('success') is not True
                    or receipt.get('price_before') != chosen['price']
                    or receipt.get('price_after') != event['cost_current']
                    or receipt.get('gold_after') != event.get('gold_on_hand')):
                raise CompilationError('shop purchase receipt conflicts with source price or payment')

    def potion(self, event: dict[str, Any]) -> None:
        if event['t'] == 'potion_dropped' and self.session.alignment.confirm_potion(event):
            return
        if event['t'] == 'potion_start' and self.session.alignment.is_automatic_potion(event):
            return
        name = 'use_potion' if event['t'] == 'potion_start' else 'discard_potion'
        target = self.session.combat_inputs.target_index(event) if 'target_cid' in event else None
        potions = potion_candidates(self.session.executor.frame, event, name, target)
        chosen = self.choose(potions, 'potion', action=name)
        args = {'potion_index': chosen['index']}
        if target is not None:
            args['target_index'] = target
        self.session.action(name, **args)

    def select_cards(self, event: dict[str, Any]) -> None:
        """Confirm a parent effect first, otherwise submit one native selection."""
        if type(event["n_picked"]) is not int or len(event["cards"]) != event["n_picked"]:
            raise CompilationError("selection count mismatch")
        source_ids = [c["c"] for c in event["cards"] if "c" in c]
        if len(set(source_ids)) != len(source_ids):
            raise CompilationError("duplicate source card selection")
        index = self.session.at['index']
        if not self.session.alignment.selections and event.get('selector') == 'human':
            self.session.combat_inputs.open_turn_end_selection(index)
        bindings = self.session.combat_inputs.card_bindings(event['cards'])
        bound = self.session.alignment.confirm_selection(event, bindings)
        if bound is not None:
            self.bind_selection(bound, bindings)
            return
        if event.get("selector") != "human":
            raise CompilationError("automatic source selection lacks native completion")
        decision = self.session.alignment.decision(index)
        decline = self.session.alignment.decline(index)
        frame = self.session.executor.frame
        if decline is not None and decline.pick is not None and frame["decision"] == "rest_site":
            # This source UI was closed before submitting the rest option.
            # Native legality and the entire offered deck still need proof.
            self.rest_parent(decline.offer, submit=False)
            validate_declined_deck_offer(  # type: ignore[no-untyped-call]
                self.session.logs[decline.offer], frame["autospire"]["cards"], self.session.deck)
            self.session.alignment.complete(index)
            return
        if decision is not None:
            self.prepare_selection(self.session.logs[decision.offer], decision.offer)
            bindings = self.session.combat_inputs.card_bindings(event['cards'])
            bound = self.session.alignment.confirm_selection(event, bindings)
            if bound is not None:
                self.bind_selection(bound, bindings)
                return
        frame = self.session.executor.frame
        extension = frame["autospire"]
        prompt = extension.get("prompt", {})
        if decline is not None:
            if prompt.get("kind") != "card_select" or not prompt.get("cancelable"):
                raise CompilationError("source decline lacks native cancellation prompt")
            validate_declined_deck_offer(  # type: ignore[no-untyped-call]
                self.session.logs[decline.offer], extension["cards"], self.session.deck)
        bound = {}
        if prompt.get("kind") == "bundle_select":
            bundles = bundle_candidates(frame, event["cards"], bindings)
            chosen = self.choose(bundles, "bundle")
            self.session.action("select_bundle", bundle_index=chosen["index"])
            bound = {card["c"]: ref for card, ref in zip(event["cards"], chosen["cards"], strict=True)
                     if "c" in card}
        elif prompt.get("kind") in {"card_select", "card_reward"}:
            selected: list[int] = []
            for position, card in enumerate(event["cards"]):
                options = [c for c in card_candidates(frame, card, bindings)
                           if c["index"] not in selected]
                chosen = self.choose(options, f"selected_card:{position}")
                selected.append(chosen["index"])
                if "c" in card:
                    bound[card["c"]] = chosen["ref"]
            if prompt["kind"] == "card_reward" and len(selected) == 1:
                self.session.action("select_card_reward", card_index=selected[0])
            elif prompt["kind"] == "card_select":
                self.session.action("select_cards", indices=",".join(map(str, selected)))
            else:
                raise CompilationError("unsupported selection count for reward")
        else:
            raise CompilationError("unsupported selection prompt")
        # Explicit selection produces its own receipt before any nested automatic
        # selections. Consume precisely that first receipt, retaining the tail.
        confirmed = self.session.alignment.confirm_selection(event, bindings)
        if confirmed is not None and confirmed != bound:
            raise CompilationError("selected native identity differs from submitted choice")
        self.bind_selection(bound, bindings)

    def bind_selection(self, bound: dict[int, str], bindings: dict[int, str]) -> None:
        remaining = {c["ref"] for c in self.session.executor.frame["autospire"]["cards"]}
        bindings.update({cid: ref for cid, ref in bound.items() if ref in remaining})
        self.session.alignment.complete(self.session.at["index"])

    def rest_parent(self, index: int, *, submit: bool = True) -> None:
        event = self.session.logs[index]
        decision = self.session.alignment.decision(index)
        if decision is None or decision.parent is None:
            raise CompilationError("rest selection lacks its parent offer")
        option = {"deck_select_upgrade": "SMITH", "deck_select_remove": "COOK"}.get(event["decision_type"])
        choices = [c for c in self.session.executor.frame["autospire"].get("choices", [])
                   if c["kind"] == option and c["enabled"]]
        chosen = self.choose(choices, "rest_selection")
        if submit:
            self.session.action("choose_option", option_index=chosen["index"])
            self.session.alignment.complete(decision.parent, chosen["index"])

    def prepare_selection(self, event: dict[str, Any], index: int) -> None:
        """Open only the parent action required by the current native surface."""
        decision = event["decision_type"]
        frame = self.session.executor.frame
        if frame["decision"] == "rest_site" and decision in {
            "deck_select_upgrade", "deck_select_remove"
        }:
            self.rest_parent(index)
        elif frame["decision"] == "shop" and decision == "deck_select_remove":
            self.session.action("remove_card")
        elif frame["decision"] == "reward_screen" and decision == "deck_select_remove":
            self.take_reward("card_removal")

    def submit_rest(self, event: dict[str, Any], index: int) -> None:
        if event.get("mimicked") is True:
            return
        decision = self.session.alignment.decision(index)
        if decision is None or self.session.logs[decision.offer]["decision_type"] != "rest":
            raise CompilationError("rest completion lacks its source offer")
        offered = [o for o in self.session.logs[decision.offer]["options"]
                   if o['option_index'] == event['option_index'] and o['option_id'] == event['option']
                   and o['selectable']]
        if len(offered) != 1:
            raise CompilationError("rest completion lacks matching rest options")
        if self.session.alignment.acknowledged(index):
            return
        if self.session.executor.frame["decision"] == "reward_screen":
            self.session.close_rewards()
        frame = self.session.executor.frame
        if frame["decision"] != "rest_site":
            raise CompilationError("rest completion lacks native rest options")
        choices = [c for c in frame["autospire"].get("choices", [])
                   if c["action"] == "choose_option"
                   and c["index"] == event["option_index"] and c["enabled"]]
        chosen = self.choose(choices, "rest")
        self.session.action("choose_option", option_index=chosen["index"])
        self.session.alignment.complete(index, chosen["index"])
