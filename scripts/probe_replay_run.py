"""Replay one pinned public v7 run to its terminal state without debug mutations.

This is a feasibility probe, not a general replay importer. It deliberately accepts
only the audited input hash; identity mapping and event handling cover that run.
Download the source with curl --http1.1 -L --compressed and pass --replay explicitly.
"""

import argparse
import collections
import hashlib
import json
import sys
import traceback
from pathlib import Path

from autospire.actions import ActionSpace
from autospire.engine import EngineClient
from autospire.observation import ObservationAdapter

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--replay", type=Path, required=True)
parser.add_argument("--engine", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
source_bytes = args.replay.read_bytes()
source_hash = hashlib.sha256(source_bytes).hexdigest()
if source_hash != "9956e1ea42d5a5ceb5cca454303388479e612611121be40d44a5889bff13c827":
    parser.error("This probe accepts only the audited acbae33a8533c7ea replay bytes")
logs = [json.loads(line) for line in source_bytes.splitlines()]
h = logs[0]
history = []
cm = {}
em = {}
expected_hand = []
seq = -1
expected_hp = None
enemy_hp = {}
expected_energy = None
checks = collections.Counter()
expected_gold = None
expected_potions = collections.Counter()
adapter = ObservationAdapter(game_build="24724944", ascension=h["ascension"])


def check(ok, message):
    if not ok:
        raise ValueError(message)


def cards(zone):
    return [v for v in state["autospire"]["cards"] if v["zone"] == zone]


def checkpoint():
    if expected_gold is not None:
        check(state["player"]["gold"] == expected_gold, "gold mismatch")
        checks["gold"] += 1
    if expected_hp is not None:
        check(
            state["player"]["hp"] == expected_hp,
            f"player HP mismatch local={state['player']['hp']} expected={expected_hp}",
        )
        checks["player_hp"] += 1
    if state["decision"] == "combat_play":
        for local, stats in zip(state["autospire"]["enemies"], state["enemies"]):
            cid = next(k for k, v in em.items() if v == local["ref"])
            check(
                stats["hp"] == enemy_hp[cid],
                f"enemy HP mismatch cid={cid} local={stats['hp']} expected={enemy_hp[cid]}",
            )
            checks["enemy_hp"] += 1


def act(prefix):
    global state
    space = ActionSpace.from_response(state)
    adapter.encode(state)
    before = state["decision"]
    state = client.submit(tuple(prefix), revision=space.revision)
    history.append(
        {
            "sequence": seq,
            "phase": before,
            "action": prefix[0],
            "next_phase": state["decision"],
            "hp": state["player"]["hp"],
            "energy": state.get("energy"),
        }
    )
    print(history[-1], flush=True)


def command(name, args):
    space = ActionSpace.from_response(state)
    matches = [p for p, c in space.commands.items() if c["action"] == name and c["args"] == args]
    check(len(matches) == 1, f"command not uniquely legal {name} {args}")
    act(matches[0])


def leave_to_map():
    if state["decision"] == "reward_screen":
        act(("leave_rewards",))
    if state["decision"] in ("event_choice", "rest_site"):
        space = ActionSpace.from_response(state)
        check(len(space.commands) == 1, "ambiguous proceed")
        act(next(iter(space.commands)))
    check(state["decision"] == "map_select", "expected map")


try:
    with EngineClient(args.engine) as client:
        state = client.request(
            {
                "cmd": "start_run",
                "character": h["character"].title(),
                "ascension": h["ascension"],
                "seed": h["seed"],
            }
        )
        for index, e in enumerate(logs):
            seq = e["s"]
            t = e["t"]
            if t in ("hp", "max_hp") and e.get("dst") == "player":
                expected_hp = e["hp"]
            if t == "hit":
                if e.get("dst") in ("player", h["character"]):
                    expected_hp = max(0, expected_hp - e["dmg"])
                elif e.get("dst_cid") in enemy_hp:
                    enemy_hp[e["dst_cid"]] = max(0, enemy_hp[e["dst_cid"]] - e["dmg"])
            if t == "hp_loss":
                previous = logs[index - 1]
                check(
                    previous["t"] == "hp"
                    and previous.get("dst") == "player"
                    and previous["d"] == -e["dmg"],
                    "unpaired hp loss",
                )
            if t == "hp" and e.get("dst_cid") in enemy_hp:
                enemy_hp[e["dst_cid"]] = e["hp"]
            if t == "energy":
                expected_energy = e["energy"]
            if t == "turn" and e["side"] == "player":
                checkpoint()
                check(state["energy"] == expected_energy, "turn energy mismatch")
                checks["turn_energy"] += 1

            if t == "gold":
                expected_gold = e["gold"]
            if t == "potion_got":
                expected_potions[e["id"]] += 1
            if t in ("resume", "remap", "gap"):
                raise ValueError("unsupported reload/gap")
            if t == "outcome" and e.get("outcome") == "chosen":
                if e["decision_type"] == "event":
                    opts = [
                        c
                        for c in state["autospire"].get("choices", [])
                        if c["kind"] == e["option_id"]
                    ]
                    check(len(opts) == 1, "event option mismatch")
                    act(("choose_option", opts[0]["ref"]))
                elif e["decision_type"] == "map_node":
                    leave_to_map()
                    col, row = map(int, e["option_id"].split(","))
                    command("select_map_node", {"col": col, "row": row})
            elif t == "room" and e.get("coord"):
                if state["decision"] in ("reward_screen", "map_select"):
                    leave_to_map()
                    col, row = map(int, e["coord"].split(","))
                    command("select_map_node", {"col": col, "row": row})
            elif t == "combat_start":
                check(state["decision"] == "combat_play", "expected combat start")
                cm = {}
                em = {}
                expected_hand = []
                local = state["autospire"]["enemies"]
                check(len(local) == len(e["enemies"]), "enemy count mismatch")
                for enemy, actual, stats in zip(e["enemies"], local, state["enemies"]):
                    check(
                        actual["kind"] == "MONSTER." + enemy["id"]
                        and stats["hp"] == enemy["hp"]
                        and stats["max_hp"] == enemy["max_hp"],
                        "initial enemy mismatch",
                    )
                    em[enemy["cid"]] = actual["ref"]
                    enemy_hp[enemy["cid"]] = enemy["hp"]
                    checks["initial_enemy"] += 1
            elif t == "draw":
                hand = cards("hand")
                ref = cm.get(e["c"])
                if ref is None:
                    free = [v for v in hand if v["ref"] not in cm.values()]
                    check(bool(free), f"new draw absent {e['id']}")
                    actual = free[0]
                    check(
                        actual["kind"] == "CARD." + e["id"],
                        f"draw order mismatch expected {e['id']} actual {actual['kind']}",
                    )
                    cm[e["c"]] = actual["ref"]
                else:
                    check(any(v["ref"] == ref for v in hand), "redrawn card absent")
                expected_hand.append(e["c"])
            elif t == "play" and not e.get("auto"):
                checkpoint()
                hand = cards("hand")
                check(
                    collections.Counter(v["ref"] for v in hand)
                    == collections.Counter(cm[c] for c in expected_hand),
                    "pre-action hand mismatch",
                )
                card = next(v for v in hand if v["ref"] == cm[e["c"]])
                check(
                    card["kind"] == "CARD." + e["id"] and card["upgrade"] == e["up"],
                    "played card mismatch",
                )
                prefix = ["play_card", card["ref"]]
                if "target_cid" in e:
                    prefix.append(em[e["target_cid"]])
                act(prefix)
                expected_hand.remove(e["c"])
                checks["pre_action_hand"] += 1
            elif t == "flush":
                expected_hand = [c for c in expected_hand if c not in e["flushed_c"]]
            elif t == "end_turn" and e["side"] == "player":
                act(("end_turn",))
            elif t == "exhaust":
                if e["c"] in expected_hand:
                    expected_hand.remove(e["c"])
            elif t == "generate":
                pass
            elif t == "combat_end":
                check(
                    state["decision"]
                    == ("game_over" if e["result"] == "loss" else "reward_screen"),
                    "combat result mismatch",
                )
            elif t == "resolve" and e.get("reward_kind") in (
                "GoldReward",
                "PotionReward",
                "RelicReward",
            ):
                kind = {"GoldReward": "gold", "PotionReward": "potion", "RelicReward": "relic"}[
                    e["reward_kind"]
                ]
                rewards = [
                    r
                    for r in state["autospire"].get("rewards", [])
                    if r["kind"] == kind
                    and (kind == "gold" or r["model_id"].split(".", 1)[1] == e["id"])
                ]
                check(len(rewards) == 1, "reward mismatch")
                if kind == "gold":
                    check(rewards[0]["amount"] == e["gold"], "gold reward amount mismatch")
                act(("take_reward", rewards[0]["ref"]))
            elif t == "acquire" and e.get("source") == "reward":
                reward = next(r for r in state["autospire"]["rewards"] if r["kind"] == "card")
                act(("take_reward", reward["ref"]))
                options = state["autospire"]["prompt"]["candidates"]
                candidate = next(v for v in options if v["index"] == e["option_index"])
                card = next(v for v in state["autospire"]["cards"] if v["ref"] == candidate["ref"])
                check(card["kind"] == "CARD." + e["id"], "card reward mismatch")
                act(("select_card_reward", candidate["ref"]))
            elif t == "end":
                check(state["decision"] == "game_over", "not terminal")
                checkpoint()
                check(
                    state["player"]["hp"] == e["hp"] and state["player"]["max_hp"] == e["max_hp"],
                    "terminal HP mismatch",
                )
                check(
                    collections.Counter(
                        (c["kind"].split(".", 1)[1], c["upgrade"]) for c in cards("deck")
                    )
                    == collections.Counter((c["id"], c.get("up", 0)) for c in e["final_deck"]),
                    "final deck mismatch",
                )
                check(
                    sorted(r["kind"].split(".", 1)[1] for r in state["autospire"]["relics"])
                    == sorted(e["final_relics"]),
                    "final relic mismatch",
                )
                check(state["player"]["gold"] == expected_gold, "final gold mismatch")
                check(
                    collections.Counter(
                        p["kind"].split(".", 1)[1] for p in state["autospire"]["potions"]
                    )
                    == expected_potions,
                    "final potion mismatch",
                )
                checks["terminal_hp_deck_relics_gold_potions"] += 1
                result = {
                    "success": True,
                    "last_sequence": seq,
                    "checks": dict(checks),
                    "actions": history,
                }
except Exception as exc:
    result = {"success": False, "last_sequence": seq, "error": str(exc), "actions": history}
    traceback.print_exc()

result.update(
    {
        "source_url": "https://spire-codex.com/api/runs/acbae33a8533c7ea/replay",
        "source_sha256": source_hash,
        "game_build_full": h["build_id_full"],
        "replay_version": h["replay_version"],
        "character": h["character"],
        "ascension": h["ascension"],
        "journal_lines": len(logs),
        "combat_count": sum(e["t"] == "combat_start" for e in logs),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "validation_scope": "Legal actions, drawn card order/identity within combat, pre-play hand, enemy entry stats and HP checkpoints, player HP checkpoints, turn energy, gold, selected reward, terminal HP/deck/relics/gold/potions. No full effect/RNG/internal-state equality claim.",
    }
)
args.output.write_text(json.dumps(result, indent=2) + "\n")
print("RESULT", result["success"], seq, result.get("error"))
sys.exit(0 if result["success"] else 1)
