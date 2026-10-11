"""Compile recorded player inputs; the engine alone executes game rules."""

import gzip
import hashlib
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from autospire.game.actions import ActionSpace
from autospire.game.engine import EngineError
from autospire.replay.evidence.source_cards import (
    closed_deck_selection_decline,
    validate_declined_deck_offer,
)
from autospire.replay.evidence.source_ending import architect_ending_dialogues
from autospire.replay.evidence.source_inputs import classify_source
from autospire.replay.evidence.source_rewards import check_gold_reward_removal
from autospire.replay.evidence.terminal import recording_exit_hp_cleanup
from autospire.replay.execution.profiles import replay_profile
from autospire.replay.validation.admission import admit_replay
from autospire.replay_next.budget import Budget, BudgetExceeded
from autospire.replay_next.candidates import (
    ChoiceRequired,
    bundle_candidates,
    card_candidates,
    potion_candidates,
    resolve_candidates,
)
from autospire.replay_next.candidates import (
    CompilationError as CompilationError,
)
from autospire.replay_next.runtime import Executor, ReplayError, replay_program
from autospire.replay_next.schema import FORMAT


class VerificationError(CompilationError):
    pass


@dataclass(frozen=True)
class VerifiedPrefix:
    instruction_count: int
    source_index: int
    digest: str


def location(event: dict[str, Any], index: int, attempt: int = 0) -> dict[str, Any]:
    return dict(index=index, sequence=event["s"], attempt=attempt)


def resume_mode(logs: list[dict[str, Any]], index: int) -> str:
    entry = next((e for e in logs[index + 1:]
                  if e["t"] in {"room", "decision", "combat_start", "header"}), {})
    return "reward" if entry.get("decision_type") == "card_reward" else "room"


def has_rune_identifier(value: Any) -> bool:
    if isinstance(value, str):
        return re.fullmatch(r"[A-Z][A-Z0-9_]*_RUNE", value.rsplit(".", 1)[-1]) is not None
    if isinstance(value, dict):
        return any(has_rune_identifier(child) for child in value.values())
    if isinstance(value, list):
        return any(has_rune_identifier(child) for child in value)
    return False


class SourceCompiler:
    def __init__(self, logs: list[dict[str, Any]], executor: Executor, budget: Budget,
                 plan: dict[str, int] | None = None, proof_after: int | None = None,
                 *, recovery: bool = True, reload_limit: int = 8) -> None:
        self.logs = logs
        self.executor = executor
        self.budget = budget
        self.plan = plan or {}
        self.proof_after = proof_after
        self.recovery = recovery
        self.reload_limit = reload_limit
        self.end_kind = "prefix"
        self.reward_offers: set[int] = set()
        self.claimed_relics: list[str] = []
        self.ending_dialogues = architect_ending_dialogues(logs)  # type: ignore[no-untyped-call]
        self.instructions: list[dict[str, Any]] = []
        self.cards: dict[int, str] = {}
        self.deck: dict[int, str] = {}
        self.selections: set[int] = set()
        self.rests: set[int] = set()
        self.consumed: set[int] = set()
        self.enemies: dict[int, str] = {}
        self.spawns: dict[int, tuple[int, dict[str, Any]]] = {}
        self.facts: dict[str, Any] = {"max_hp": logs[0]["starting_max_hp"]}
        self.evidence: dict[str, Any] = {"max_hp": location(logs[0], 0)}
        self.relics = ["RELIC." + r for r in logs[0]["starting_relics"]]
        self.relic_evidence = location(logs[0], 0)
        self.combat: tuple[Any, ...] | None = None
        self.settled_combats: set[tuple[Any, ...]] = set()
        self.deck_snapshot: tuple[dict[str, Any], int] | None = None
        self.prefix: VerifiedPrefix | None = None
        self.prefixes: list[VerifiedPrefix] = []
        self.at = location(logs[0], 0)
        self.act_starts = {e["act"]: e["floor"] for e in logs if e["t"] == "act"}
        self.rooms = {self.room_position(e): e for e in logs if e["t"] == "room"}
        self.reload_modes = {self.room_position(e): resume_mode(logs, i)
                             for i, e in enumerate(logs) if i and e["t"] == "header"}
        self.bookmarks: dict[tuple[int, int], dict[str, Any]] = {}
        self.attempt = 0
        self.generated_cursor = 0
        self.abandoned: list[tuple[int, int]] = []
        for index, header in enumerate(logs):
            if not index or header["t"] != "header":
                continue
            prior_room = next((i for i in range(index - 1, -1, -1)
                               if logs[i]["t"] == "room"
                               and (logs[i]["act"], logs[i]["floor"]) ==
                               (header["act"], header["floor"])), None)
            if prior_room is None:
                continue
            entry = next((e for e in logs[index + 1:]
                          if e["t"] in {"room", "decision", "combat_start", "header"}), {})
            if entry.get("decision_type") == "card_reward":
                prior_room = next((i + 1 for i in range(index - 1, prior_room, -1)
                                   if logs[i]["t"] == "combat_end"), prior_room)
            self.abandoned.append((prior_room, index))

    def emit(self, instruction: dict[str, Any]) -> None:
        self.executor.execute(instruction)
        self.instructions.append(instruction)

    def room_position(self, event: dict[str, Any]) -> tuple[int, int]:
        # Recorder floors are cumulative; native public/IR floors are act-local.
        return event["act"], event["floor"] - self.act_starts[event["act"]]

    def commit_prefix(self) -> None:
        self.prefix = VerifiedPrefix(len(self.instructions), self.instructions[-1]["at"]["index"],
                                     self.executor.summary()["digest"])
        self.prefixes.append(self.prefix)

    def action(self, name: str, **args: Any) -> None:
        instruction = self.executor.action(name, args, self.at)
        instruction["canonical"] = not any(start <= self.at["index"] < end
                                           for start, end in self.abandoned)
        self.emit(instruction)

    def target_index(self, event: dict[str, Any]) -> int:
        cid = event["target_cid"]
        frame = self.executor.frame
        if cid not in self.enemies and cid in self.spawns:
            ordinal, source = self.spawns[cid]
            native = frame.get("replay_evidence", {}).get("spawned_enemies", [])
            if ordinal >= len(native):
                raise CompilationError("source spawn lacks native combat evidence")
            enemy = native[ordinal]
            if ((enemy["kind"], enemy["slot"], enemy["hp"], enemy["max_hp"]) != (
                "MONSTER." + source["id"], source["slot"], source["hp"], source["max_hp"]
            ) or enemy["ref"] in self.enemies.values()):
                raise CompilationError("spawned source enemy identity mismatch")
            self.enemies[cid] = enemy["ref"]
        targets = [e for e in frame["autospire"]["enemies"]
                   if e["ref"] == self.enemies.get(cid)]
        if len(targets) != 1:
            raise CompilationError("target identity is missing or ambiguous")
        return int(targets[0]["index"])

    def choose(self, candidates: list[dict[str, Any]], label: str,
               *, action: str | None = None) -> dict[str, Any]:
        return resolve_candidates(candidates, frame=self.executor.frame, at=self.at,
                                  label=label, plan=self.plan, action=action)

    def take_reward(self, kind: str, model: str | None = None, *, amount: int | None = None) -> None:
        frame = self.executor.frame
        choices = [r for r in frame["autospire"].get("rewards", [])
                   if r["kind"] == kind and r["enabled"]
                   and (model is None or r["model_id"].split(".")[-1] == model)
                   and (amount is None or r.get("amount") == amount)]
        chosen = self.choose(choices, kind + "_reward", action="take_reward")
        self.action("take_reward", reward_index=chosen["index"])
        if kind == "gold" and len(choices) > 1:
            check_gold_reward_removal(  # type: ignore[no-untyped-call]
                frame["autospire"]["rewards"], self.executor.frame["autospire"]["rewards"], chosen)

    def select_cards(self, event: dict[str, Any]) -> None:
        """One source pick completes the current native prompt, including bundles."""
        frame = self.executor.frame
        extension = frame["autospire"]
        prompt = extension.get("prompt", {})
        if len(event["cards"]) != event["n_picked"]:
            raise CompilationError("selection count mismatch")
        source_ids = [c["c"] for c in event["cards"] if "c" in c]
        if len(set(source_ids)) != len(source_ids):
            raise CompilationError("duplicate source card selection")
        bindings = self.cards if "round" in frame else self.deck
        bound: dict[int, str] = {}
        decline = closed_deck_selection_decline(self.logs, self.at["index"])  # type: ignore[no-untyped-call]
        if decline is not None:
            if prompt.get("kind") != "card_select" or not prompt.get("cancelable"):
                raise CompilationError("source decline lacks native cancellation prompt")
            validate_declined_deck_offer(  # type: ignore[no-untyped-call]
                self.logs[decline[0]], extension["cards"], self.deck)
        if prompt.get("kind") == "bundle_select":
            bundles = bundle_candidates(frame, event["cards"], bindings)
            chosen = self.choose(bundles, "bundle")
            self.action("select_bundle", bundle_index=chosen["index"])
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
                self.action("select_card_reward", card_index=selected[0])
            elif prompt["kind"] == "card_select":
                self.action("select_cards", indices=",".join(map(str, selected)))
            else:
                raise CompilationError("unsupported selection count for reward")
        else:
            raise CompilationError("unsupported selection prompt")
        remaining = {c["ref"] for c in self.executor.frame["autospire"]["cards"]}
        bindings.update({cid: ref for cid, ref in bound.items() if ref in remaining})
        if decline is not None:
            self.consumed.add(decline[2])
        if "decision_id" in event:
            self.selections.add(event["decision_id"])

    def prepare_selection(self, event: dict[str, Any], index: int) -> None:
        """Open only the parent action required by the current native surface."""
        decision = event["decision_type"]
        frame = self.executor.frame
        if frame["decision"] == "rest_site" and decision in {
            "deck_select_upgrade", "deck_select_remove"
        }:
            option = "SMITH" if decision == "deck_select_upgrade" else "COOK"
            choices = [c for c in frame["autospire"].get("choices", [])
                       if c["kind"] == option and c["enabled"]]
            chosen = self.choose(choices, "rest_selection")
            self.action("choose_option", option_index=chosen["index"])
        elif frame["decision"] == "shop" and decision == "deck_select_remove":
            self.action("remove_card")
        elif decision == "rest":
            # A delayed completion may follow nested picks, but cannot belong to
            # another room or reload even if that source reuses a decision ID.
            rest = None
            for following in self.logs[index + 1:]:
                if following["t"] in {"header", "room", "room_exit", "end"}:
                    break
                if (following["t"] == "rest"
                        and following.get("decision_id") == event["decision_id"]
                        and self.room_position(following) == self.room_position(event)):
                    rest = following
                    break
            if rest is None:
                raise CompilationError("missing rest completion")
            choices = [c for c in frame["autospire"].get("choices", [])
                       if c["index"] == rest["option_index"] and c["enabled"]]
            chosen = self.choose(choices, "rest")
            self.action("choose_option", option_index=chosen["index"])
            self.rests.add(event["decision_id"])

    def capture(self, room: dict[str, Any], mode: str) -> None:
        key = (room["act"], room["floor"])
        name = f"{mode}:{room['act']}:{room['floor']}:{self.attempt}"
        self.emit(dict(op="capture", at=self.at, name=name, mode=mode, room=room))
        self.bookmarks[key] = dict(name=name, room=room, mode=mode, prefix=self.prefix,
                                   index=self.at["index"])

    def leave_room(self) -> dict[str, Any]:
        frame = self.executor.frame
        boundary_at = self.at
        if frame["decision"] == "reward_screen":
            # The recorder can flush a reward skip after map selection/room_exit.
            # Bind it before leaving, without scanning across another player input.
            for index in range(self.at["index"] + 1, len(self.logs)):
                event = self.logs[index]
                if (event["t"] == "outcome" and event.get("decision_type") == "card_reward"
                        and event.get("outcome") == "skip" and self.room_position(event) == (
                            frame["context"]["act"], frame["context"]["floor"])):
                    rewards = [r for r in frame["autospire"].get("rewards", []) if r["kind"] == "card"]
                    if len(rewards) != 1:
                        raise CompilationError("room reward skip is ambiguous")
                    at = self.at
                    boundary_at = self.at = location(event, index, self.attempt)
                    self.action("skip_reward", reward_index=rewards[0]["index"])
                    self.at = at
                    self.consumed.add(index)
                    break
                if (event["t"] in {"room", "header", "end"}
                        or classify_source(event, index).role in {"input", "choice_result"}):
                    break
            self.action("leave_rewards")
        elif frame["decision"] == "shop":
            self.action("leave_room")
        return boundary_at

    def enter_room(self, event: dict[str, Any]) -> None:
        frame = self.executor.frame
        context = frame["context"]
        if "floor" not in event or self.room_position(event) <= (
            context["act"], context["floor"]
        ):
            return
        if event["t"] == "outcome":
            return
        room = self.rooms.get(self.room_position(event))
        if room is None or "coord" not in room:
            raise CompilationError("missing room entry source")
        self.leave_room()
        if self.executor.frame["decision"] != "map_select":
            raise CompilationError("room entry has unfinished player choices")
        col, row = map(int, room["coord"].split(","))
        self.action("select_map_node", col=col, row=row)

    def observe(self, event: dict[str, Any], index: int) -> None:
        kind = event["t"]
        if kind in {"hit", "hp", "hp_loss", "max_hp"} and event.get("dst") == "player":
            if "hp" in event:
                self.facts["hp"] = event["hp"]
                self.evidence["hp"] = location(event, index, self.attempt)
            elif event.get("dmg", 0):
                self.facts.pop("hp", None)
                self.evidence.pop("hp", None)
        if kind == "max_hp" and event.get("dst") == "player":
            self.facts["max_hp"] = event["max_hp"]
            self.evidence["max_hp"] = location(event, index, self.attempt)
        if kind == "gold" and "gold" in event:
            self.facts["gold"] = event["gold"]
            self.evidence["gold"] = location(event, index, self.attempt)
        if kind == "buy":
            self.facts["gold"] = event["gold_on_hand"]
            self.evidence["gold"] = location(event, index, self.attempt)
        if kind in {"acquire", "remove", "upgrade", "transform", "enchant"}:
            self.deck_snapshot = None
        elif kind == "deck":
            self.deck_snapshot = (event, index)
        if kind == "relic":
            self.relics.append("RELIC." + event["id"])
        elif kind == "relic_lost":
            self.relics.remove("RELIC." + event["id"])
        if kind in {"relic", "relic_lost"}:
            self.relic_evidence = location(event, index, self.attempt)

    def inventory(self, expected: dict[str, Any], evidence: dict[str, Any]) -> list[str]:
        expected["relics"] = sorted(self.relics)
        evidence["relics"] = self.relic_evidence
        uncompared = ["potions", "relic_counters"]
        # Snapshot remains valid until a source mutation invalidates it, including
        # across room boundaries. Private per-card state is not part of this view.
        if self.deck_snapshot:
            deck, index = self.deck_snapshot
            expected["deck"] = sorted(("CARD." + c["id"], c["up"],
                                       "ENCHANTMENT." + c["enchantment"] if c.get("enchantment") else "",
                                       c.get("amount", 0)) for c in deck["cards"])
            evidence["deck"] = location(deck, index, self.attempt)
            if any("state" in c for c in deck["cards"]):
                uncompared.append("deck.state")
        else:
            uncompared.append("deck")
        return uncompared

    def checkpoint(self, event: dict[str, Any], index: int) -> None:
        identity = tuple(event.get(k) for k in ("act", "floor", "combat_id", "attempt_id"))
        if self.combat is None or identity != self.combat:
            raise CompilationError("source combat identity mismatch at combat_end")
        # End-of-combat healing is logged after combat_end but before the next
        # player decision. Only absolute source observations establish expectations.
        for offset in range(index + 1, len(self.logs)):
            following = self.logs[offset]
            if (classify_source(following, offset).role != "effect"
                    or (following.get("act"), following.get("floor")) != identity[:2]):
                break
            if following["t"] in {"hp", "max_hp", "gold"}:
                self.observe(following, offset)
        expected = dict(self.facts, act=event["act"], floor=self.room_position(event)[1])
        evidence = dict(self.evidence, act=self.at, floor=self.at)
        if event.get("result") not in {"victory", "death", "defeat"}:
            raise CompilationError("unsupported combat outcome")
        expected["decision"] = ["reward_screen", "map_select", "game_over"]
        expected["combat_result"] = "victory" if event["result"] == "victory" else "death"
        evidence["decision"] = self.at
        evidence["combat_result"] = self.at
        uncompared = self.inventory(expected, evidence)
        boundary_at = max(evidence.values(), key=lambda at: at["index"])
        self.emit(dict(op="checkpoint", at=boundary_at, boundary="combat", expected=expected,
                       evidence=evidence,
                       uncompared=uncompared + [k for k in ("hp", "gold",
                                                "rounds", "hp_lost_total") if k not in expected]))
        self.settled_combats.add(identity)
        self.combat = None
        self.commit_prefix()

    def finish(self, event: dict[str, Any]) -> None:
        frame = self.executor.frame
        native_over = frame["decision"] == "game_over"
        reason = event.get("terminal_reason")
        if reason not in {"left_run", "victory", "death"}:
            raise CompilationError("unsupported source ending")
        if (reason == "death" and (not native_over or frame.get("victory"))
                or reason == "victory" and (not native_over or not frame.get("victory"))):
            raise CompilationError("source terminal result mismatch")
        if not native_over and frame["decision"] not in {"map_select", "reward_screen"}:
            raise CompilationError("recording exit has unfinished player choices")
        if not {"hp", "max_hp", "final_deck", "final_relics"} <= event.keys():
            raise CompilationError("source_insufficient: final snapshot")
        expected = dict(hp=event["hp"], max_hp=event["max_hp"],
                        relics=sorted("RELIC." + r for r in event["final_relics"]),
                        decision=["game_over"] if reason in {"victory", "death"} else
                        ["map_select", "reward_screen", "game_over"], floor=event["floors"])
        # Source end supplies total floors; act comes from the final source room.
        room = next(e for e in reversed(self.logs[:self.at["index"]]) if e["t"] == "room")
        expected["act"] = room["act"]
        expected["floor"] -= self.act_starts[room["act"]]
        expected["deck"] = sorted(("CARD." + c["id"], c["up"],
                                   "ENCHANTMENT." + c["enchantment"] if c.get("enchantment") else "",
                                   c.get("amount", 0)) for c in event["final_deck"])
        if reason in {"victory", "death"}:
            expected["victory"] = reason == "victory"
        evidence = {key: self.at for key in expected}
        self.emit(dict(op="checkpoint", at=self.at, boundary="terminal" if native_over else "room",
                       expected=expected, evidence=evidence,
                       uncompared=["gold", "potions", "deck.state", "relic_counters"]))
        self.end_kind = ("victory" if frame["victory"] else "death") if native_over else "recording_exit"
        self.commit_prefix()

    def room_checkpoint(self, event: dict[str, Any]) -> None:
        frame = self.executor.frame
        if (frame["context"]["floor"] == 0 or frame["decision"] != "map_select"
                or self.room_position(event) != (
            frame["context"]["act"], frame["context"]["floor"]
        )):
            return  # Navigation already advanced; the next combat must validate.
        expected = dict(self.facts, act=event["act"], floor=self.room_position(event)[1], decision="map_select")
        evidence = dict(self.evidence, act=self.at, floor=self.at, decision=self.at)
        uncompared = self.inventory(expected, evidence) + [k for k in ("hp", "gold") if k not in expected]
        self.emit(dict(op="checkpoint", at=self.at, boundary="room", expected=expected,
                       evidence=evidence, uncompared=uncompared))
        self.commit_prefix()

    def run(self) -> None:
        for index, event in enumerate(self.logs):
            self.budget.check()
            if index in self.consumed:
                continue
            self.at = location(event, index, self.attempt)
            if event["t"] == "header" and index:
                if not self.recovery:
                    raise CompilationError("recovery_disabled")
                if self.attempt >= self.reload_limit:
                    raise BudgetExceeded("budget_exhausted: reload limit")
                key = self.room_position(event)
                bookmark = self.bookmarks.get(key)
                if bookmark is None:
                    raise CompilationError("unsupported_recovery: no owned native room bookmark")
                entry = next((e for e in self.logs[index + 1:]
                              if e["t"] in {"room", "decision", "combat_start", "header"}), {})
                valid_room = (entry.get("t") == "room" and entry.get("kind") == "combat"
                              and "ENCOUNTER." + entry.get("id", "") == bookmark["room"]["kind"])
                valid_reward = entry.get("decision_type") == "card_reward"
                if not (valid_room if bookmark["mode"] == "room" else valid_reward):
                    raise CompilationError("unsupported_recovery: source does not resume the captured room")
                self.budget.consume()
                self.attempt += 1
                self.at = location(event, index, self.attempt)
                self.emit(dict(op="restore", at=self.at, name=bookmark["name"], room=bookmark["room"]))
                self.bookmarks = {key: value for key, value in self.bookmarks.items()
                                  if value["index"] <= bookmark["index"]}
                self.prefix = bookmark["prefix"]
                self.prefixes = [p for p in self.prefixes
                                 if self.prefix and p.instruction_count <= self.prefix.instruction_count]
                self.cards.clear()
                self.deck.clear()
                self.enemies.clear()
                self.spawns.clear()
                self.selections.clear()
                self.rests.clear()
                self.reward_offers.clear()
                self.claimed_relics.clear()
                self.deck_snapshot = None
                self.facts = {"max_hp": event["starting_max_hp"]}
                self.evidence = {"max_hp": self.at}
                self.relics = ["RELIC." + r for r in event["starting_relics"]]
                self.relic_evidence = self.at
                self.combat = None
                self.settled_combats.clear()
                self.generated_cursor = 0
                continue
            self.enter_room(event)
            if event["t"] == "hp" and recording_exit_hp_cleanup(  # type: ignore[no-untyped-call]
                self.logs, index, self.executor.frame, recorder_version=7
            ):
                self.consumed.add(index + 1)
                continue
            self.observe(event, index)
            kind = event["t"]
            frame = self.executor.frame
            extension = frame["autospire"]
            if kind == "room":
                key = self.room_position(event)
                if self.reload_modes.get(key) == "room" and key not in self.bookmarks:
                    if event.get("kind") == "combat":
                        room = dict(act=key[0], floor=key[1],
                                    kind="ENCOUNTER." + event["id"])
                        if self.executor.can_capture(room, "room"):
                            self.capture(room, "room")
            if kind == "resume":
                for field in ("hp", "gold"):
                    if field in event:
                        self.facts[field], self.evidence[field] = event[field], self.at
            if kind == "deck":
                native_deck = [c for c in extension["cards"] if c["zone"] == "deck"]
                source_deck = event["cards"]
                if len(native_deck) == len(source_deck) and all(
                    (n["kind"], n["upgrade"]) == ("CARD." + s["id"], s["up"])
                    for n, s in zip(native_deck, source_deck, strict=True)
                ):
                    self.deck = {s["c"]: n["ref"] for s, n in zip(source_deck, native_deck,
                                                                 strict=True)}
            if kind == "outcome":
                decision = event.get("decision_type")
                if decision is None:
                    raise CompilationError("source_insufficient: outcome decision type")
                if decision == "treasure" and event["outcome"] == "select":
                    if not any(r["kind"] == "RELIC." + event["option_id"] for r in extension["relics"]):
                        raise CompilationError("native treasure grant differs from source choice")
                    continue
                if event["outcome"] == "select" and event.get("decision_id") in self.selections:
                    continue
                if decision == "card_reward" and event["outcome"] == "skip":
                    rewards = [r for r in extension.get("rewards", []) if r["kind"] == "card"]
                    if len(rewards) != 1:
                        raise CompilationError("card reward skip is ambiguous")
                    self.action("skip_reward", reward_index=rewards[0]["index"])
                    continue
                if event["outcome"] != "chosen":
                    raise CompilationError(f"unsupported outcome: {event['outcome']}")
                if decision == "event":
                    choices = extension.get("choices", [])
                    if (event["s"] in self.ending_dialogues and len(choices) == 1
                            and choices[0]["kind"] == "PROCEED" and choices[0]["enabled"]):
                        continue  # Cosmetic source dialogue; native PROCEED must still execute.
                    choices = [c for c in extension.get("choices", [])
                               if c["kind"] == event["option_id"] and c["enabled"]]
                    if len(choices) != 1:
                        raise CompilationError("event option binding is missing or ambiguous")
                    self.action("choose_option", option_index=choices[0]["index"])
                elif decision == "map_node":
                    self.leave_room()
                    col, row = map(int, event["option_id"].split(","))
                    self.action("select_map_node", col=col, row=row)
                else:
                    raise CompilationError(f"unsupported decision: {decision}")
            elif kind == "combat_start":
                identity = tuple(event.get(k) for k in ("act", "floor", "combat_id", "attempt_id"))
                if (self.combat is not None or identity in self.settled_combats
                        or not isinstance(identity[2], str) or not identity[2]
                        or type(identity[3]) is not int or identity[3] < 0):
                    raise CompilationError("source combat identity missing or repeated at combat_start")
                self.combat = identity
                self.generated_cursor = 0
                self.spawns.clear()
                native = frame.get("replay_evidence", {}).get("opening_enemies", [])
                source = event["enemies"]
                if len(native) != len(source) or any(
                    (n["kind"], n["hp"], n["max_hp"]) !=
                    ("MONSTER." + s["id"], s["hp"], s["max_hp"])
                    for n, s in zip(native, source, strict=True)
                ):
                    raise CompilationError("opening enemy identity mismatch")
                self.enemies = {s["cid"]: n["ref"] for s, n in zip(source, native, strict=True)}
            elif kind == "spawn" and event.get("side") == "enemy":
                if self.combat is None or (event["act"], event["floor"]) != self.combat[:2]:
                    raise CompilationError("source spawn outside active combat")
                if event["cid"] in self.enemies or event["cid"] in self.spawns:
                    raise CompilationError("spawned source enemy identity mismatch")
                # Turn-end effects can precede the recorded end_turn input. Bind
                # from immutable native creation evidence when a target is used.
                self.spawns[event["cid"]] = (len(self.spawns), event)
            elif kind == "draw_order":
                native = frame.get("replay_evidence", {}).get("opening_draw_order", [])
                if len(native) != len(event["order_c"]):
                    raise CompilationError("opening card identity mismatch")
                self.cards = dict(zip(event["order_c"], (n["ref"] for n in native), strict=True))
            elif kind == "generate":
                generated = frame.get("replay_evidence", {}).get("generated_cards", [])
                if (self.generated_cursor >= len(generated)
                        or generated[self.generated_cursor]["kind"] != "CARD." + event["id"]):
                    raise CompilationError("generated source card identity mismatch")
                self.cards[event["c"]] = generated[self.generated_cursor]["ref"]
                self.generated_cursor += 1
            elif kind == "draw":
                matches = [c for c in extension["cards"] if c["ref"] == self.cards.get(event["c"])]
                if len(matches) != 1 or matches[0]["kind"] != "CARD." + event["id"]:
                    raise CompilationError("drawn source card identity mismatch")
            elif kind == "play" and classify_source(event, index).kind == "manual_play":
                matches = [c for c in extension["cards"] if c["zone"] == "hand"
                           and c["ref"] == self.cards.get(event["c"])]
                if len(matches) != 1 or (matches[0]["kind"], matches[0]["upgrade"]) != (
                    "CARD." + event["id"], event["up"]
                ):
                    raise CompilationError("played source card identity mismatch")
                args = {"card_index": matches[0]["index"]}
                if "target_cid" in event:
                    args["target_index"] = self.target_index(event)
                self.action("play_card", **args)
            elif kind == "end_turn" and event["side"] == "player":
                self.action("end_turn")
            elif kind == "orb_passive" and frame["decision"] == "combat_play":
                end = next((i for i in range(index, len(self.logs))
                            if self.logs[i]["t"] in {"combat_end", "header", "room"}), None)
                tail = self.logs[index:end] if end is not None else []
                if (end is not None and self.logs[end]["t"] == "combat_end"
                        and tail and all(e["t"] in {"orb_passive", "hit", "death", "power_lost", "block"}
                                         for e in tail)
                        and any(e["t"] == "death" and e.get("killed_by") == event["id"] for e in tail)):
                    # Recorder may terminate before it writes end_turn. This is
                    # one source-constrained candidate; only the boundary can
                    # accept it, and the emitted IR contains the chosen action.
                    self.budget.consume()
                    self.action("end_turn")
            elif kind == "combat_end":
                self.checkpoint(event, index)
                key = self.room_position(event)
                if self.reload_modes.get(key) == "reward" and key not in self.bookmarks:
                    room = dict(act=key[0], floor=key[1],
                                kind="ENCOUNTER." + self.rooms[key]["id"])
                    self.capture(room, "reward")
            elif kind == "end" and index == len(self.logs) - 1:
                self.finish(event)
            elif kind == "pick" and event.get("selector") == "human":
                self.select_cards(event)
            elif kind == "relic" and any(r["kind"] == "relic" and r["model_id"] == "RELIC." + event["id"]
                                         for r in extension.get("rewards", [])):
                # Taking a relic can open a nested selection before its resolve
                # event is logged. The explicit grant identifies the reward.
                self.take_reward("relic", event["id"])
                self.claimed_relics.append(event["id"])
            elif kind == "resolve" and event.get("reward_kind") in {
                "GoldReward", "PotionReward", "RelicReward", "SpecialCardReward"
            }:
                if event["reward_kind"] == "RelicReward" and event.get("id") in self.claimed_relics:
                    self.claimed_relics.remove(event["id"])
                else:
                    self.take_reward({"GoldReward": "gold", "PotionReward": "potion",
                                      "RelicReward": "relic", "SpecialCardReward": "special_card"}[
                                          event["reward_kind"]], event.get("id"),
                                     amount=event.get("gold") if event["reward_kind"] == "GoldReward" else None)
            elif kind == "acquire" and (event.get("source") == "reward"
                                        or event.get("c") in self.reward_offers):
                if frame["decision"] == "reward_screen":
                    self.take_reward("card")
                prompt = self.executor.frame["autospire"].get("prompt", {})
                if prompt.get("kind") != "card_reward":
                    raise CompilationError("reward acquisition lacks native card reward prompt")
                options = card_candidates(self.executor.frame, event, {})
                chosen = self.choose(options, "reward_card")
                self.action("select_card_reward", card_index=chosen["index"])
                self.reward_offers.discard(event["c"])
            elif kind == "buy":
                if event["kind"] == "removal_service" and event.get("decision_id") in self.selections:
                    continue  # Payment is an effect of the completed card selection.
                name = "buy_" + event["kind"]
                choices = [c for c in extension.get("choices", [])
                           if c["action"] == name and c["enabled"]
                           and c["kind"].split(".")[-1] == event.get("id")
                           and ("slot" not in event or c["index"] == event["slot"])
                           and c["price"] == event["cost_current"]]
                chosen = self.choose(choices, "shop_choice")
                self.action(name, **{chosen["argument"]: chosen["index"]})
            elif kind in {"potion_start", "potion_dropped"}:
                name = "use_potion" if kind == "potion_start" else "discard_potion"
                target = self.target_index(event) if "target_cid" in event else None
                potions = potion_candidates(frame, event, name, target)
                chosen = self.choose(potions, "potion", action=name)
                args = {"potion_index": chosen["index"]}
                if target is not None:
                    args["target_index"] = target
                self.action(name, **args)
            elif kind == "room_exit":
                if self.room_position(event) != (frame["context"]["act"], frame["context"]["floor"]):
                    continue  # A delayed exit cannot close the newly entered room.
                self.at = self.leave_room()
                self.room_checkpoint(event)
            elif kind == "event_proceed" and frame["decision"] == "event_choice":
                commands = list(ActionSpace.from_response(frame).commands.values())
                if len(commands) != 1:
                    raise CompilationError("event continuation is ambiguous")
                self.action(commands[0]["action"], **commands[0]["args"])
            elif kind == "decision":
                self.prepare_selection(event, index)
                if event["decision_type"] == "card_reward":
                    self.reward_offers.update(c["instance_id"] for c in event["options"]
                                              if "instance_id" in c)
                elif event["decision_type"] not in {"event", "map_node", "rest", "relic_reward", "treasure"} and not event["decision_type"].startswith("deck_select_"):
                    raise CompilationError(f"unsupported decision: {event['decision_type']}")
            elif kind == "rest" and (event.get("decision_id") in self.rests
                                     or event.get("mimicked") is True):
                pass  # Mimicked rest is an effect of an already submitted event choice.
            elif classify_source(event, index).role in {"input", "choice_result"} and kind not in {
                "play", "resolve"
            }:
                raise CompilationError(f"unsupported input: {kind}")
            if (self.proof_after is not None and self.prefix
                    and self.prefix.source_index > self.proof_after):
                return


def compile_replay(source: dict[str, Any], engine: Path, *, timeout: float = 30,
                   search_limit: int = 32, time_budget: float = 180,
                   recovery: bool = True, reload_limit: int = 8) -> dict[str, Any]:
    started = time.monotonic()
    data = gzip.decompress(Path(source["path"]).read_bytes())
    if hashlib.sha256(data).hexdigest() != source["sha256"]:
        raise CompilationError("source hash mismatch")
    logs = [json.loads(line) for line in data.splitlines() if line.strip()]
    if any(e.get("replay_version") != 7 for e in logs if e.get("t") == "header"):
        raise CompilationError("unsupported_recorder_version: v7 required")
    if has_rune_identifier(logs):
        raise CompilationError("unsupported_mod_identifier: _RUNE")
    admission = admit_replay(logs, source.get("build_id"))
    if admission.reason:
        raise CompilationError(admission.reason)
    header = logs[0]
    if any(any(e.get(k) != header.get(k) for k in ("character", "seed", "ascension"))
           for e in logs if e["t"] == "header"):
        raise CompilationError("source run identity changes between headers")
    profile = replay_profile(source)
    if profile["unlock_profile"] != "all":
        raise CompilationError("unsupported unlock profile")
    reward_mode = any(resume_mode(logs, i) == "reward"
                      for i, e in enumerate(logs) if i and e["t"] == "header")
    start = dict(cmd="start_run", character=header["character"].title(),
                 ascension=header["ascension"], seed=header["seed"],
                 first_act=next(e["name"] for e in logs if e["t"] == "act"),
                 unlock_profile="all", replay_evidence=True,
                 replay_checkpoints=True, replay_reconstruction=not reward_mode,
                 replay_reward_checkpoints=reward_mode)
    program: dict[str, Any] = dict(format=FORMAT, source=dict(
        id=source["run_hash"], sha256=source["sha256"], version=7,
        environment=admission.environment, character=header["character"],
        ascension=header["ascension"], seed=header["seed"],
        player=source.get("player_token"), win_label=source.get("win")), start=start)
    budget = Budget(search_limit, time_budget)

    def attempt(plan: dict[str, int], proof_after: int | None = None) -> tuple[SourceCompiler, Exception | None]:
        executor = Executor(engine, start, timeout=timeout, retain_observations=False)
        compiler = SourceCompiler(logs, executor, budget, plan, proof_after,
                                  recovery=recovery, reload_limit=reload_limit)
        failure: Exception | None = None
        try:
            try:
                compiler.run()
            except (ValueError, EngineError) as exc:
                failure = exc
        finally:
            executor.close()
        return compiler, failure

    def resolve(choice: ChoiceRequired, plan: dict[str, int]) -> dict[str, int]:
        accepted: list[dict[str, int]] = []
        pending = [plan | {choice.key: option} for option in reversed(choice.options)]
        while pending:
            budget.consume()
            candidate = pending.pop()
            trial, failure = attempt(candidate, choice.index)
            if isinstance(failure, BudgetExceeded):
                raise failure
            if trial.prefix and trial.prefix.source_index > choice.index:
                accepted.append(candidate)
                if len(accepted) > 1:
                    break  # A shared checkpoint cannot prove candidate equivalence.
            elif isinstance(failure, ChoiceRequired):
                # Explore joint choices under the same budget. An unresolved
                # nested choice must not silently eliminate its parent branch.
                pending.extend(candidate | {failure.key: option}
                               for option in reversed(failure.options))
        if len(accepted) != 1:
            raise CompilationError("ambiguity_unresolved: " + choice.key +
                                   f" ({len(accepted)} candidates reach a source checkpoint)")
        return accepted[0]

    plan: dict[str, int] = {}
    while True:
        compiler, failure = attempt(plan)
        if not isinstance(failure, ChoiceRequired):
            break
        try:
            plan = resolve(failure, plan)
        except (CompilationError, BudgetExceeded) as exc:
            failure = exc
            break
    error = str(failure) if failure else "source_eof"
    if compiler.prefix is None:
        return dict(status="failed", completed_combats=0, error=error, at=compiler.at,
                    search_attempts=budget.used,
                    timings=dict(compile=time.monotonic() - started, verification=0))
    program["instructions"] = compiler.instructions[:compiler.prefix.instruction_count]
    program["end"] = dict(kind=compiler.end_kind, at=program["instructions"][-1]["at"], reason=error)
    compiled_seconds = time.monotonic() - started
    verification_started = time.monotonic()
    failure_at = compiler.at
    while True:
        try:
            verified = replay_program(program, engine, timeout=timeout)
            break
        except ReplayError as exc:
            earlier = [p for p in compiler.prefixes
                       if p.instruction_count <= exc.verified_instructions
                       and p.instruction_count < compiler.prefix.instruction_count]
            if not earlier:
                raise VerificationError(f"independent verification failed: {exc}") from exc
            # Retain only an actual source boundary, then replay that shorter IR
            # afresh. Runtime never accepts or hides a failed action guard.
            compiler.prefix = earlier[-1]
            compiler.end_kind = "prefix"
            error = f"independent verification stopped: {exc}"
            failure_at = exc.at
            program["instructions"] = compiler.instructions[:compiler.prefix.instruction_count]
            program["end"] = dict(kind="prefix", at=program["instructions"][-1]["at"], reason=error)
        except Exception as exc:
            raise VerificationError(f"independent verification failed: {exc}") from exc
    if verified["digest"] != compiler.prefix.digest:
        raise VerificationError("fresh replay digest mismatch")
    return dict(verified, program=program, error=error, failure_at=failure_at,
                status="verified_prefix" if compiler.end_kind == "prefix" else "verified_complete",
                search_attempts=budget.used,
                timings=dict(compile=compiled_seconds, verification=time.monotonic() - verification_started),
                validation=dict(structure=True, native_actions=True, source_checkpoints=True,
                                independent_replay=True))
