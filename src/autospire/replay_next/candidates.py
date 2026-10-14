"""Source identity constraints and candidate resolution; never execute or search."""

from typing import Any

from autospire.game.actions import ActionSpace
from autospire.replay.evidence.source_rewards import (
    equivalent_gold_rewards,
    equivalent_potion_choices,
)


class CompilationError(ValueError):
    pass


class ChoiceRequired(CompilationError):
    def __init__(self, key: str, index: int, options: list[int]) -> None:
        super().__init__(f"ambiguous_input: {key}")
        self.key, self.index, self.options = key, index, options


def resolve_candidates(candidates: list[dict[str, Any]], *, frame: dict[str, Any],
                       at: dict[str, Any], label: str, plan: dict[str, int],
                       action: str | None = None) -> dict[str, Any]:
    """Return a bound/equivalent candidate or expose alternatives to the compiler.

    Known equivalence can avoid a search. Otherwise compilation selects a
    source-compatible path; it need not prove the alternatives equivalent.
    """
    if not candidates:
        raise CompilationError(f"source_insufficient: {label} has no matching candidate")
    if len({c["index"] for c in candidates}) != len(candidates):
        raise CompilationError(f"invalid candidate indices: {label}")
    if len(candidates) == 1:
        return candidates[0]
    if (action == "take_reward" and equivalent_gold_rewards(frame, candidates)  # type: ignore[no-untyped-call]
            or action in {"take_reward", "use_potion"}
            and equivalent_potion_choices(candidates, action)):  # type: ignore[no-untyped-call]
        return min(candidates, key=lambda c: c["index"])
    key = f"{at['index']}:{label}"
    if key not in plan:
        raise ChoiceRequired(key, at["index"], [c["index"] for c in candidates])
    selected = [c for c in candidates if c["index"] == plan[key]]
    if len(selected) != 1:
        raise CompilationError("candidate identity changed between compilation attempts")
    return selected[0]


def _matches_card(card: dict[str, Any], source: dict[str, Any],
                  bindings: dict[int, str]) -> bool:
    ref = bindings.get(source["c"]) if "c" in source else None
    return bool(card["kind"] == "CARD." + source["id"]
                and ("up" not in source or card["upgrade"] == source["up"])
                and (ref is None or card["ref"] == ref)
                and all(cid == source.get("c") or bound != card["ref"]
                        for cid, bound in bindings.items()))


def card_candidates(frame: dict[str, Any], source: dict[str, Any],
                    bindings: dict[int, str]) -> list[dict[str, Any]]:
    """Bind within the current prompt, preserving known instance relationships."""
    matches = {c["ref"] for c in frame["autospire"]["cards"]
               if _matches_card(c, source, bindings)}
    return [c for c in frame["autospire"].get("prompt", {}).get("candidates", [])
            if c["ref"] in matches
            and (source.get("c") in bindings or "option_index" not in source
                 or c["index"] == source["option_index"])]


def selection_bindings(sources: list[dict[str, Any]], selected: list[dict[str, Any]],
                       bindings: dict[int, str]) -> dict[int, str]:
    """Match immutable native completion evidence with the usual identity rules."""
    if (len(sources) != len(selected) or len({c['ref'] for c in selected}) != len(selected)
            or not all(_matches_card(card, source, bindings)
                       for source, card in zip(sources, selected, strict=True))):
        raise CompilationError('native selection conflicts with source count or identity')
    return {source['c']: card['ref'] for source, card in zip(sources, selected, strict=True)
            if 'c' in source}


def bundle_candidates(frame: dict[str, Any], sources: list[dict[str, Any]],
                      bindings: dict[int, str]) -> list[dict[str, Any]]:
    cards = {c["ref"]: c for c in frame["autospire"]["cards"]}
    return [bundle for bundle in frame["autospire"]["prompt"]["candidates"]
            if len(bundle["cards"]) == len(sources)
            and len(set(bundle["cards"])) == len(sources)
            and all(_matches_card(cards[ref], source, bindings)
                    for ref, source in zip(bundle["cards"], sources, strict=True))]


def event_candidates(frame: dict[str, Any], event: dict[str, Any],
                     offer: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Bind the whole offered page before using its recorded option position."""
    if offer is None or offer.get('decision_type') != 'event':
        raise CompilationError('event option binding lacks its source offer')
    choices = frame['autospire'].get('choices', [])
    options = offer.get('options', [])
    context = 'EVENT.' + offer.get('event_id', '') + ':'
    if (frame['decision'] != 'event_choice' or not options or len(options) != len(choices)
            or any(o.get('option_index') != c['index']
                   or c['kind'] not in o.get('canonical_option_ids', [o.get('option_id')])
                   or o.get('selectable') is not c['enabled']
                   or not c.get('context', '').startswith(context)
                   for o, c in zip(options, choices, strict=True))):
        raise CompilationError('event option binding conflicts with the offered native page')
    if type(event.get('option_index')) is not int:
        raise CompilationError('event option binding lacks its recorded position')
    selected = [o for o in options if o['option_index'] == event['option_index']]
    if (len(selected) != 1 or selected[0].get('option_id') != event.get('option_id')
            or selected[0].get('selectable') is not True):
        raise CompilationError('event option binding conflicts with its source offer')
    return [c for c in choices if c['index'] == event['option_index'] and c['enabled']]


def card_reward_candidates(frame: dict[str, Any], offer: dict[str, Any] | None,
                           acquired: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Match reward identity using its complete card offer, before opening it."""
    rewards = [r for r in frame['autospire'].get('rewards', [])
               if r['kind'] == 'card' and r['enabled']]
    if offer is None:
        return rewards
    options = offer.get('options', [])
    if (offer.get('decision_type') != 'card_reward' or not options
            or any(o.get('option_kind') != 'card' or o.get('option_index') != i
                   for i, o in enumerate(options))):
        raise CompilationError('invalid source card reward offer')
    if acquired is not None:
        selected = [o for o in options if o.get('instance_id') == acquired.get('c')
                    and o.get('option_id') == acquired['id']
                    and ('up' not in acquired or o.get('up', 0) == acquired['up'])
                    and ('option_index' not in acquired
                         or o['option_index'] == acquired['option_index'])
                    and o.get('selectable') is True]
        if len(selected) != 1:
            raise CompilationError('card reward acquisition conflicts with its source offer')
    signature = [('CARD.' + o['option_id'], o.get('up', 0)) for o in options]
    refs = {r['ref'] for r in frame.get('replay_evidence', {}).get('reward_offers', [])
            if [(c['kind'], c['upgrade']) for c in r['cards']] == signature}
    return [r for r in rewards if r['ref'] in refs]


def shop_candidates(frame: dict[str, Any], purchase: dict[str, Any],
                    offer: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    name = 'buy_' + purchase['kind']
    price = purchase['cost_current']
    if offer is not None:
        quotes = [q for q in offer.get(purchase['kind'] + 's', [])
                  if q.get('id') == purchase.get('id') and q.get('stocked') is True
                  and ('slot' not in purchase or q.get('slot') == purchase['slot'])]
        if len(quotes) != 1:
            return []
        price = quotes[0]['cost']
    return [c for c in frame['autospire'].get('choices', [])
            if c['action'] == name and c['enabled']
            and c['kind'].split('.')[-1] == purchase.get('id')
            and ('slot' not in purchase or c['index'] == purchase['slot'])
            and c['price'] == price]


def potion_candidates(frame: dict[str, Any], source: dict[str, Any], action: str,
                      target_index: int | None = None) -> list[dict[str, Any]]:
    """Respect a recorded slot and filter by the native legal action surface."""
    if "potion_index" in source and (
        type(source["potion_index"]) is not int or source["potion_index"] < 0
    ):
        raise CompilationError("invalid recorded potion slot")
    space = ActionSpace.from_response(frame)
    legal = list(space.commands.values())
    result = []
    for potion in frame["autospire"]["potions"]:
        if (potion["kind"] != "POTION." + source["id"]
                or "potion_index" in source and potion["index"] != source["potion_index"]):
            continue
        args = {"potion_index": potion["index"]}
        if target_index is not None:
            args["target_index"] = target_index
        if dict(cmd="action", action=action, args=args) in legal:
            result.append(potion)
    return result
