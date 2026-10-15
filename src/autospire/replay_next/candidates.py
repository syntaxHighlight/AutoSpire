"""Source identity constraints and candidate resolution; never execute or search."""

from typing import Any

from autospire.game.actions import ActionSpace


class CompilationError(ValueError):
    pass


class InvariantError(ValueError):
    """Compiler/native candidate contract violation; never a source conflict."""


class BindingError(CompilationError):
    """Current native objects cannot satisfy an otherwise supported input."""

    def __init__(self, message: str, choice_keys: set[str] | None = None) -> None:
        super().__init__(message)
        self.choice_keys = choice_keys or set()
        self.initialization_domains: set[str] = set()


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
        raise BindingError(f"source_insufficient: {label} has no matching candidate")
    if len({c["index"] for c in candidates}) != len(candidates):
        raise InvariantError(f"invalid candidate indices: {label}")
    if len(candidates) == 1:
        return candidates[0]
    key = f"{at['index']}:{label}"
    if key not in plan:
        raise ChoiceRequired(key, at["index"], [c["index"] for c in candidates])
    selected = [c for c in candidates if c["index"] == plan[key]]
    if len(selected) != 1:
        raise InvariantError("candidate identity changed between compilation attempts")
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
    return sorted((c for c in frame["autospire"].get("prompt", {}).get("candidates", [])
                   if c["ref"] in matches),
                  key=lambda c: (c["index"] != source.get("option_index"), c["index"]))


def selection_bindings(sources: list[dict[str, Any]], selected: list[dict[str, Any]],
                       bindings: dict[int, str]) -> dict[int, str]:
    """Match immutable native completion evidence with the usual identity rules."""
    if (len(sources) != len(selected) or len({c['ref'] for c in selected}) != len(selected)
            or not all(_matches_card(card, source, bindings)
                       for source, card in zip(sources, selected, strict=True))):
        raise BindingError('native selection conflicts with source count or identity')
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
    """Bind only the selected source option within the native event context."""
    if offer is None:
        # Reloaded event pages may omit the offer record while retaining the
        # exact selected option identity. Bind that identity in its native event.
        identity = event.get('option_id')
        if (not isinstance(identity, str) or '.pages.' not in identity
                or '.options.' not in identity or type(event.get('option_index')) is not int):
            raise CompilationError('event option binding lacks its source offer or exact identity')
        context = 'EVENT.' + identity.split('.pages.', 1)[0] + ':'
        if frame['decision'] != 'event_choice':
            raise BindingError('event option binding requires a native event prompt')
        return sorted([c for c in frame['autospire'].get('choices', [])
                       if c['enabled'] and c['kind'] == identity
                       and c.get('context', '').startswith(context)],
                      key=lambda c: c['index'] != event['option_index'])
    if offer.get('decision_type') != 'event':
        raise CompilationError('event option binding lacks its source offer')
    choices = frame['autospire'].get('choices', [])
    options = offer.get('options', [])
    context = 'EVENT.' + offer.get('event_id', '') + ':'
    if frame['decision'] != 'event_choice':
        raise BindingError('event option binding requires a native event prompt')
    if type(event.get('option_index')) is not int:
        raise CompilationError('event option binding lacks its recorded position')
    selected = [o for o in options if o['option_index'] == event['option_index']]
    if (len(selected) != 1 or selected[0].get('option_id') != event.get('option_id')
            or selected[0].get('selectable') is not True):
        raise CompilationError('event option binding conflicts with its source offer')
    matches = [c for c in choices if c['enabled']
               and c.get('context', '').startswith(context)
               and c['kind'] in selected[0].get('canonical_option_ids', [selected[0]['option_id']])]
    # Position is an ordering hint, not an identity constraint: repeated event
    # option kinds (e.g. potion slots) must retain alternatives for later binding.
    return sorted(matches, key=lambda c: c['index'] != event['option_index'])


def card_reward_candidates(frame: dict[str, Any], offer: dict[str, Any] | None,
                           acquired: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Only the card actually selected constrains a reward opening."""
    rewards = [r for r in frame['autospire'].get('rewards', [])
               if r['kind'] == 'card' and r['enabled']]
    if acquired is None:
        return rewards
    offers = frame.get('replay_evidence', {}).get('reward_offers', [])
    refs = {r['ref'] for r in offers if any(
        c['kind'] == 'CARD.' + acquired['id']
        and ('up' not in acquired or c['upgrade'] == acquired['up']) for c in r['cards'])}
    return [r for r in rewards if r['ref'] in refs] if offers else rewards


def shop_candidates(frame: dict[str, Any], purchase: dict[str, Any],
                    offer: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    name = 'buy_' + purchase['kind']
    return [c for c in frame['autospire'].get('choices', [])
            if c['action'] == name and c['enabled']
            and c['kind'].split('.')[-1] == purchase.get('id')
            and ('slot' not in purchase or c['index'] == purchase['slot'])]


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
