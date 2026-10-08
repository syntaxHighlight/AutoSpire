"""Prove source cleanup against owned creature and effect projections.

Projection retirement and recorder process teardown are different observations.
Neither constitutes a consumed native removal hook. Callers own source order,
input receipts and creature bindings; this module never advances a journal.
"""

from copy import deepcopy
from typing import Any

from autospire.replay.evidence.creatures import match_creature_event


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError("effect cleanup: " + message)


def prove_effect_removals(
    rows: list[dict[str, Any]],
    before: dict[str, Any],
    after: dict[str, Any] | None = None,
    *,
    bindings: dict[int, str],
    semantics: str,
    act: int,
    floor: int,
) -> list[dict[str, Any]]:
    """Check complete removals of uniquely bound live effects, with no name rules."""
    require(semantics in {"process_teardown", "combat_retirement"}, "unknown cleanup semantics")
    require(len(set(bindings.values())) == len(bindings), "aliased creature bindings")
    require(all(type(cid) is int and cid > 0 and isinstance(ref, str) and bool(ref)
                for cid, ref in bindings.items()), "invalid creature bindings")
    player_ref = before["replay_evidence"].get("energy_player_ref")
    require(isinstance(player_ref, str) and bool(player_ref), "missing player identity")
    creatures = [*before["autospire"].get("enemies", []),
                 *before["autospire"].get("pets", [])]
    require(len({c.get("ref") for c in creatures}) == len(creatures),
            "duplicate projected creature identity")
    effects = before["autospire"].get("effects", [])
    require(len({e.get("ref") for e in effects}) == len(effects), "duplicate effect identity")
    require(all(isinstance(e.get("ref"), str) and bool(e["ref"]) for e in effects),
            "missing effect identity")
    seen: set[str] = set()
    sequences: set[int] = set()
    receipts = []
    for row in rows:
        require(row.get("t") == "power_lost" and type(row.get("s")) is int
                and row["s"] not in sequences
                and set(row) <= {"t", "s", "ms", "act", "floor", "id", "n", "amount",
                                 "tgt", "tgt_cid", "dead", "post_combat"}
                and all(type(row.get(k)) is int and row[k] == value
                        for k, value in (("act", act), ("floor", floor))),
                "invalid or repeated removal callback")
        sequences.add(row["s"])
        if semantics == "process_teardown":
            require("dead" not in row and "post_combat" not in row,
                    "process teardown has combat lifecycle flags")
        else:
            require((row.get("dead") is True) != (row.get("post_combat") is True),
                    "removal lacks an unambiguous combat lifecycle")
            require(all(key not in row or row[key] is True for key in ("dead", "post_combat")),
                    "unexpected combat lifecycle flags")
        cid = row.get("tgt_cid")
        if cid is None:
            require("tgt_cid" not in row, "explicit null creature identity")
            native_ref, owner = player_ref, "player"
            player_kind = before["autospire"].get("character", before["player"].get("character"))
            native_names = {event.get("target_kind", "").split(".", 1)[-1]
                            for event in before["replay_evidence"].get("creature_events", [])
                            if event.get("target_ref") == player_ref
                            and event.get("target_is_player") is True}
            if isinstance(player_kind, str) and player_kind:
                native_names = {player_kind.split(".", 1)[-1]}
            require(row.get("tgt") in native_names,
                    "unbound player target")
        else:
            require(type(cid) is int and cid in bindings, "unbound creature removal")
            native_ref = owner = bindings[cid]
            targets = [c for c in creatures if c.get("ref") == native_ref]
            require(len(targets) == 1 and isinstance(targets[0].get("kind"), str)
                    and row.get("tgt") == targets[0]["kind"].split(".", 1)[-1],
                    "removal creature kind mismatch")
        live = [e for e in effects if e.get("owner") == owner
                and e.get("kind") == "POWER." + str(row.get("id"))]
        require(len(live) == 1, "missing or ambiguous live effect")
        effect = live[0]
        amount = effect.get("amount")
        require(effect["ref"] not in seen and type(amount) is int and amount != 0
                and type(row.get("n")) is int and row["n"] == -amount
                and type(row.get("amount")) is int and row["amount"] == 0,
                "removal amount or identity mismatch")
        seen.add(effect["ref"])
        if semantics == "combat_retirement":
            require(after is not None and not any(e.get("ref") == effect["ref"]
                    for e in after["autospire"].get("effects", [])),
                    "effect projection did not retire")
        elif after is not None:
            require([e for e in after["autospire"].get("effects", [])
                     if e.get("ref") == effect["ref"]] == [effect],
                    "process teardown changed live effect")
        receipts.append({"source": deepcopy(row), "native_creature_ref": native_ref,
                         "live_power": deepcopy(effect), "semantics": semantics,
                         "native_event_consumed": False, "observed_removal_hook": False})
    return receipts


def bind_effect_history(
    source: list[dict[str, Any]], native: list[dict[str, Any]],
    effect: dict[str, Any], bindings: dict[int, str], *, domain: str,
) -> tuple[dict[int, str], dict[str, Any]]:
    """Bind every visible effect update to matching source/native power writes.

    Ambiguous same-kind creatures need an existing binding; no permutations are
    tried. Multiple updates are accepted only with identical ordered evidence.
    """
    applied = [r for r in native if r.get("event") == "power"
               and r.get("power_ref") == effect.get("ref")]
    require(bool(applied) and all(r.get("combat_ref") == domain
                                and r.get("power_kind") == effect.get("kind") for r in applied),
            "effect lacks native power history")
    target = applied[-1]
    require(isinstance(target.get("target_kind"), str), "power history lacks target kind")
    name = target["target_kind"].split(".", 1)[-1]
    known = [cid for cid, ref in bindings.items() if ref == target.get("target_ref")]
    powers = [r for r in source if r.get("t") == "power"
              and "POWER." + str(r.get("id")) == effect.get("kind")
              and r.get("tgt") == name
              and (not known or r.get("tgt_cid") == known[0])]
    require(len(powers) == len(applied), "ambiguous source power history")
    match: Any = match_creature_event
    result = dict(bindings)
    for recorded, actual in zip(powers, applied, strict=True):
        require(type(recorded.get("amount")) is int
                and actual.get("amount_after") == str(recorded["amount"]),
                "power history amount mismatch")
        result = match(recorded, actual, result)
    owner = target.get("target_ref")
    require(effect.get("owner") == ("player" if target.get("target_is_player") is True else owner)
            and type(effect.get("amount")) is int
            and target.get("amount_after") == str(effect["amount"]),
            "live power differs from bound history")
    return result, {"source_power_sequence": powers[-1]["s"],
                    "native_power_cursor": target["cursor"]}


def complete_cleanup_bindings(
    source_rows: list[dict[str, Any]], state: dict[str, Any],
    removal_rows: list[dict[str, Any]], bindings: dict[int, str], *, domain: str,
) -> tuple[dict[int, str], list[dict[str, Any]]]:
    """Complete omitted creature bindings using owned power-write histories.

    Names only narrow projected candidates. A unique candidate is still not a
    binding: every source/native power update must match and establish the exact
    removal CID. Ambiguous candidates reject without permutation search.
    """
    require(isinstance(domain, str) and bool(domain)
            and state["replay_evidence"].get("creature_combat_ref") == domain,
            "cleanup binding combat domain mismatch")
    require(len(set(bindings.values())) == len(bindings)
            and all(type(cid) is int and cid > 0 and isinstance(ref, str) and bool(ref)
                    for cid, ref in bindings.items()), "invalid cleanup creature bindings")
    result = dict(bindings)
    receipts = []
    creatures = [*(state["autospire"].get("enemies") or []),
                 *(state["autospire"].get("pets") or [])]
    effects = state["autospire"].get("effects", [])
    require(len({c.get("ref") for c in creatures}) == len(creatures),
            "duplicate projected cleanup creature")
    require(len({e.get("ref") for e in effects}) == len(effects),
            "duplicate projected cleanup effect")
    for row in removal_rows:
        require(row.get("t") == "power_lost", "cleanup binding has unrelated callback")
        if "tgt_cid" not in row:
            continue  # Player identity has no recorder creature CID.
        cid = row["tgt_cid"]
        require(type(cid) is int and cid > 0, "invalid cleanup source creature identity")
        if cid in result:
            continue
        owners = {c.get("ref") for c in creatures
                  if c.get("kind") == "MONSTER." + str(row.get("tgt"))}
        candidates = [e for e in effects if e.get("owner") in owners
                      and e.get("kind") == "POWER." + str(row.get("id"))]
        require(len(candidates) == 1, "ambiguous or missing cleanup power owner")
        effect = candidates[0]
        result, history = bind_effect_history(source_rows,
            state["replay_evidence"].get("creature_events", []), effect, result, domain=domain)
        require(cid in result and result[cid] == effect.get("owner"),
                "cleanup power history does not bind removal creature")
        receipts.append({"source_creature_cid": cid, "native_creature_ref": result[cid],
                         "native_power_ref": effect["ref"], **history,
                         "proof": "matched_source_and_native_power_history",
                         "native_event_consumed": False})
    return result, receipts
