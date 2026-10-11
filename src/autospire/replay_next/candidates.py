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

    Equivalence is deliberately limited to existing, native-verified predicates.
    A successful later checkpoint is not an equivalence proof.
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


def bundle_candidates(frame: dict[str, Any], sources: list[dict[str, Any]],
                      bindings: dict[int, str]) -> list[dict[str, Any]]:
    cards = {c["ref"]: c for c in frame["autospire"]["cards"]}
    return [bundle for bundle in frame["autospire"]["prompt"]["candidates"]
            if len(bundle["cards"]) == len(sources)
            and len(set(bundle["cards"])) == len(sources)
            and all(_matches_card(cards[ref], source, bindings)
                    for ref, source in zip(bundle["cards"], sources, strict=True))]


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
