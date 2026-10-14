"""Coordinate source traversal, navigation and recovery in one compilation attempt."""

from dataclasses import dataclass
from typing import Any

from autospire.game.actions import ActionSpace
from autospire.replay.evidence.source_ending import architect_ending_dialogues
from autospire.replay.evidence.source_inputs import classify_source
from autospire.replay.evidence.terminal import recording_exit_hp_cleanup
from autospire.replay_next.alignment import SourceAlignment
from autospire.replay_next.budget import Budget, BudgetExceeded
from autospire.replay_next.candidates import CompilationError
from autospire.replay_next.compilation.actions import SourceActions
from autospire.replay_next.compilation.combat import CombatInputs
from autospire.replay_next.compilation.evidence import SourceEvidence, location
from autospire.replay_next.preparation import SourcePreparation
from autospire.replay_next.recovery import RecoveryPoint, SourceRecovery
from autospire.replay_next.runtime import Executor


@dataclass(frozen=True)
class VerifiedPrefix:
    instruction_count: int
    source_index: int
    digest: str


class SourceCompiler:
    def __init__(
        self,
        logs: list[dict[str, Any]],
        executor: Executor,
        budget: Budget,
        plan: dict[str, int] | None = None,
        proof_after: int | None = None,
        *,
        recovery: bool = True,
        reload_limit: int = 8,
        source_recovery: SourceRecovery | None = None,
        preparation: SourcePreparation | None = None,
    ) -> None:
        self.logs = logs
        self.executor = executor
        self.budget = budget
        self.plan = plan or {}
        self.proof_after = proof_after
        self.recovery = recovery
        self.reload_limit = reload_limit
        self.end_kind = "prefix"
        self.ending_dialogues = architect_ending_dialogues(logs)  # type: ignore[no-untyped-call]
        self.instructions: list[dict[str, Any]] = []
        self.deck: dict[int, str] = {}
        self.alignment = SourceAlignment(logs, preparation)
        self.consumed: set[int] = set()
        self.source = SourceEvidence(logs[0])
        self.actions = SourceActions(self)
        self.combat_inputs = CombatInputs(self)
        self.settled_combats: set[tuple[Any, ...]] = set()
        self.prefix: VerifiedPrefix | None = None
        self.prefixes: list[VerifiedPrefix] = []
        self.at = location(logs[0], 0)
        self.act_starts = {e["act"]: e["floor"] for e in logs if e["t"] == "act"}
        self.source_recovery = source_recovery or SourceRecovery(logs)
        self.bookmarks: dict[int, dict[str, Any]] = {}
        self.attempt = 0
        self.abandoned = self.source_recovery.abandoned
        self.discarded_attempts: list[dict[str, Any]] = []

    def emit(self, instruction: dict[str, Any]) -> None:
        self.executor.execute(instruction)
        self.instructions.append(instruction)

    def room_position(self, event: dict[str, Any]) -> tuple[int, int]:
        # Recorder floors are cumulative; native public/IR floors are act-local.
        return event["act"], event["floor"] - self.act_starts[event["act"]]

    def commit_prefix(self, *, deck_verified: bool = False) -> None:
        if not self.source.accept_checkpoint(deck_verified=deck_verified):
            return
        self.prefix = VerifiedPrefix(
            len(self.instructions),
            self.instructions[-1]["at"]["index"],
            self.executor.summary()["digest"],
        )
        self.prefixes.append(self.prefix)

    def action(self, name: str, *, source_index: int | None = None, **args: Any) -> None:
        at = (
            self.at
            if source_index is None
            else location(self.logs[source_index], source_index, self.attempt)
        )
        if (name in {'choose_option', 'select_map_node', 'leave_rewards'}
                and self.executor.available_automatic_command()
                == dict(cmd='action', action=name, args=args)):
            self.automatic(at=at, source='unique_action')
            return
        self.alignment.before_action()
        before = self.executor.frame
        instruction = self.executor.submit_action(
            name,
            args,
            at,
            canonical=not any(start <= at["index"] < end for start, end in self.abandoned),
        )
        self.instructions.append(instruction)
        self.alignment.record_action(name, before, self.executor.frame, at["index"])

    def automatic(self, *, at: dict[str, Any] | None = None,
                  source: str = 'event_proceed') -> None:
        """Consume one source-bound sole command without policy supervision."""
        at = self.at if at is None else at
        self.alignment.before_action()
        before = self.executor.frame
        receipt = self.executor.submit_automatic(at, source=source)
        committed = max((p.instruction_count for p in self.prefixes), default=0)
        last = self.instructions[-1] if self.instructions else None
        tail = ((last.get('automatic') or [last])[-1] if last is not None else None)
        if (len(self.instructions) > committed and last is not None and last['op'] == 'action'
                and tail is not None and tail['at']['attempt'] == at['attempt']
                and tail['at']['index'] <= at['index']):
            last.setdefault('automatic', []).append(receipt)
        else:
            self.instructions.append(dict(op='advance', at=at, automatic=[receipt]))
        self.alignment.record_action(receipt['action'], before, self.executor.frame,
                                     at['index'])

    def capture(self, point: RecoveryPoint) -> None:
        room = self.source_recovery.room(point)
        if not self.executor.can_capture(room, point.mode):
            return  # Fail at the actual reload, preserving the verified prefix.
        name = f"{point.mode}:{point.index}:{self.attempt}"
        self.emit(dict(op="capture", at=self.at, name=name, mode=point.mode, room=room))
        self.bookmarks[point.index] = dict(
            name=name,
            room=room,
            mode=point.mode,
            prefix=self.prefix,
            index=self.at["index"],
            source=self.source.snapshot(),
        )

    def restore(self, index: int, event: dict[str, Any]) -> None:
        if not self.recovery:
            raise CompilationError("recovery_disabled")
        point = self.source_recovery.intents[index].require_point()
        if self.attempt >= self.reload_limit:
            raise BudgetExceeded("budget_exhausted: reload limit")
        bookmark = self.bookmarks.get(point.index)
        if bookmark is None:
            raise CompilationError("unsupported_recovery: no owned native room bookmark")
        self.budget.consume()
        at = location(event, index, self.attempt + 1)
        saved, evidence = self.source_recovery.saved_expectations(index)
        self.emit(
            dict(
                op="restore",
                at=at,
                name=bookmark["name"],
                room=bookmark["room"],
                saved=saved,
                saved_evidence={
                    k: location(self.logs[i], i, self.attempt + 1) for k, i in evidence.items()
                },
            )
        )
        # Commit compiler progress only after native load and its receipt passed.
        self.attempt += 1
        self.at = at
        self.bookmarks = {
            key: value
            for key, value in self.bookmarks.items()
            if value["index"] <= bookmark["index"]
        }
        self.prefix = bookmark["prefix"]
        self.prefixes = [
            p
            for p in self.prefixes
            if self.prefix and p.instruction_count <= self.prefix.instruction_count
        ]
        self.combat_inputs.reset()
        self.deck.clear()
        self.alignment.reset(index)
        self.source = bookmark["source"].restored(event, index, self.attempt)
        self.settled_combats.clear()

    def close_rewards(self) -> dict[str, Any]:
        frame = self.executor.frame
        boundary_at = self.at
        if frame["decision"] == "reward_screen":
            act = frame["context"]["act"]
            floor = frame["context"]["floor"] + self.act_starts[act]
            for index in self.alignment.preparation.late_reward_skips(
                self.at["index"], self.consumed, act=act, floor=floor
            ):
                at = self.at
                boundary_at = self.at = location(self.logs[index], index, self.attempt)
                try:
                    self.actions.skip_rewards(index)
                finally:
                    self.at = at
            if self.executor.frame["decision"] == "reward_screen":
                self.action("leave_rewards")
        return boundary_at

    def leave_room(self) -> dict[str, Any]:
        boundary_at = self.close_rewards()
        if any(
            command["action"] == "leave_room"
            for command in ActionSpace.from_response(self.executor.frame).commands.values()
        ):
            self.action("leave_room")
        return boundary_at

    def select_map_node(self, coord: str) -> None:
        self.leave_room()
        if self.executor.frame["decision"] != "map_select":
            raise CompilationError("room entry has unfinished player choices")
        col, row = map(int, coord.split(","))
        self.action("select_map_node", col=col, row=row)

    def enter_room(self, event: dict[str, Any]) -> None:
        frame = self.executor.frame
        context = frame["context"]
        if "floor" not in event or self.room_position(event) <= (context["act"], context["floor"]):
            return
        if event["t"] == "outcome":
            return
        # Room telemetry can follow its initial decision. Never let a later
        # reloaded visit overwrite this visit's navigation evidence.
        room = None
        for position in range(self.at["index"], len(self.logs)):
            entry = self.logs[position]
            if position in self.source_recovery.intents or entry["t"] == "gap":
                break
            if entry["t"] == "room":
                if self.room_position(entry) == self.room_position(event):
                    room = entry
                break
        if room is None or "coord" not in room:
            raise CompilationError("missing room entry source")
        self.select_map_node(room["coord"])

    def checkpoint(self, event: dict[str, Any], index: int) -> None:
        identity = tuple(event.get(k) for k in ("act", "floor", "combat_id", "attempt_id"))
        if self.combat_inputs.active is None or identity != self.combat_inputs.active:
            raise CompilationError("source combat identity mismatch at combat_end")
        self.source.settle(
            self.logs, index, parent_returned=self.executor.frame["decision"] == "map_select"
        )
        expected = dict(self.source.facts, act=event["act"], floor=self.room_position(event)[1])
        evidence = dict(self.source.evidence, act=self.at, floor=self.at)
        if event.get("result") not in {"victory", "death", "defeat", "loss"}:
            raise CompilationError("unsupported combat outcome")
        expected["decision"] = ["reward_screen", "map_select", "game_over"]
        expected["combat_result"] = "victory" if event["result"] == "victory" else "death"
        evidence["decision"] = self.at
        evidence["combat_result"] = self.at
        uncompared = self.source.inventory(expected, evidence)
        boundary_at = max(evidence.values(), key=lambda at: at["index"])
        self.emit(
            dict(
                op="checkpoint",
                at=boundary_at,
                boundary="combat",
                expected=expected,
                evidence=evidence,
                uncompared=uncompared
                + [k for k in ("hp", "gold", "rounds", "hp_lost_total") if k not in expected],
            )
        )
        self.settled_combats.add(identity)
        self.combat_inputs.active = None
        self.commit_prefix(deck_verified="deck" in expected)

    def finish(self, event: dict[str, Any]) -> None:
        frame = self.executor.frame
        native_over = frame["decision"] == "game_over"
        reason = event.get("terminal_reason")
        if reason not in {"left_run", "victory", "death"}:
            raise CompilationError("unsupported source ending")
        if (
            reason == "death"
            and (not native_over or frame.get("victory"))
            or reason == "victory"
            and (not native_over or not frame.get("victory"))
        ):
            raise CompilationError("source terminal result mismatch")
        if not native_over and frame["decision"] not in {"map_select", "reward_screen"}:
            raise CompilationError("recording exit has unfinished player choices")
        if not {"hp", "max_hp", "final_deck", "final_relics"} <= event.keys():
            raise CompilationError("source_insufficient: final snapshot")
        expected = dict(
            hp=event["hp"],
            max_hp=event["max_hp"],
            relics=sorted("RELIC." + r for r in event["final_relics"]),
            decision=["game_over"]
            if reason in {"victory", "death"}
            else ["map_select", "reward_screen", "game_over"],
            floor=event["floors"],
        )
        # Source end supplies total floors; act comes from the final source room.
        room = next(e for e in reversed(self.logs[: self.at["index"]]) if e["t"] == "room")
        expected["act"] = room["act"]
        expected["floor"] -= self.act_starts[room["act"]]
        expected["deck"] = sorted(
            (
                "CARD." + c["id"],
                c["up"],
                "ENCHANTMENT." + c["enchantment"] if c.get("enchantment") else "",
                c.get("amount", 0),
            )
            for c in event["final_deck"]
        )
        if reason in {"victory", "death"}:
            expected["victory"] = reason == "victory"
        evidence = {key: self.at for key in expected}
        self.emit(
            dict(
                op="checkpoint",
                at=self.at,
                boundary="terminal" if native_over else "room",
                expected=expected,
                evidence=evidence,
                uncompared=["gold", "potions", "deck.state", "relic_counters"],
            )
        )
        self.end_kind = (
            ("victory" if frame["victory"] else "death") if native_over else "recording_exit"
        )
        self.commit_prefix(deck_verified="deck" in expected)

    def room_checkpoint(self, event: dict[str, Any]) -> None:
        frame = self.executor.frame
        if (
            frame["context"]["floor"] == 0
            or frame["decision"] != "map_select"
            or self.room_position(event) != (frame["context"]["act"], frame["context"]["floor"])
        ):
            return  # Navigation already advanced; the next combat must validate.
        self.source.settle(self.logs, self.at["index"])
        expected = dict(
            self.source.facts,
            act=event["act"],
            floor=self.room_position(event)[1],
            decision="map_select",
        )
        evidence = dict(self.source.evidence, act=self.at, floor=self.at, decision=self.at)
        uncompared = self.source.inventory(expected, evidence) + [
            k for k in ("hp", "gold") if k not in expected
        ]
        self.emit(
            dict(
                op="checkpoint",
                at=max(evidence.values(), key=lambda at: at["index"]),
                boundary="room",
                expected=expected,
                evidence=evidence,
                uncompared=uncompared,
            )
        )
        self.commit_prefix(deck_verified="deck" in expected)

    def abandoned_resume(self, failure: Exception) -> int | None:
        """An unbound discarded suffix need not execute before loading its save."""
        if (
            not self.recovery
            or not self.executor.reconstruction
            or not isinstance(failure, CompilationError)
            or self.executor.failed_load
            or self.executor.client.current is None
        ):
            return None
        index = self.at["index"]
        if index in self.source_recovery.intents:
            return None  # A rejected load is not a discarded gameplay suffix.
        intent = next(
            (intent for i, intent in self.source_recovery.intents.items() if i > index), None
        )
        if intent is None or intent.error or intent.point is None:
            return None
        point = intent.point
        if point.mode != "room" or point.index > index or point.index not in self.bookmarks:
            return None
        self.discarded_attempts.append(
            dict(
                start=dict(self.at),
                reload=location(self.logs[intent.index], intent.index, self.attempt + 1),
                reason=str(failure),
            )
        )
        return intent.index

    def run(self, start_index: int = 0) -> None:
        for index in range(start_index, len(self.logs)):
            event = self.logs[index]
            self.budget.check()
            if index in self.consumed:
                continue
            self.at = location(event, index, self.attempt)
            if index in self.source_recovery.intents:
                self.restore(index, event)
                continue
            context = self.executor.frame["context"]
            if event["t"] == "room_exit" and self.room_position(event) != (
                context["act"],
                context["floor"],
            ):
                continue  # A delayed exit cannot close or validate the newly entered room.
            if event["t"] in {"room", "room_exit", "combat_start", "combat_end", "end"}:
                self.alignment.boundary(
                    opening=self.room_position(event)
                    if event["t"] in {"room", "combat_start"}
                    else None
                )
            self.alignment.decision(index)
            self.enter_room(event)
            self.actions.prepare(index)
            if event["t"] == "hp" and recording_exit_hp_cleanup(  # type: ignore[no-untyped-call]
                self.logs, index, self.executor.frame, recorder_version=7
            ):
                self.consumed.add(index + 1)
                continue
            self.source.observe(event, index)
            kind = event["t"]
            frame = self.executor.frame
            extension = frame["autospire"]
            if kind == "room" and index in self.source_recovery.captures:
                self.capture(self.source_recovery.captures[index])
            if kind == "resume":
                for field in ("hp", "gold"):
                    if field in event:
                        self.source.facts[field], self.source.evidence[field] = (
                            event[field],
                            self.at,
                        )
            if kind == "deck":
                native_deck = [c for c in extension["cards"] if c["zone"] == "deck"]
                source_deck = event["cards"]
                if len(native_deck) == len(source_deck) and all(
                    (n["kind"], n["upgrade"]) == ("CARD." + s["id"], s["up"])
                    for n, s in zip(native_deck, source_deck, strict=True)
                ):
                    self.deck = {
                        s["c"]: n["ref"] for s, n in zip(source_deck, native_deck, strict=True)
                    }
            if kind == "outcome":
                self.actions.outcome(event, index)
            elif self.combat_inputs.process(event, index):
                pass
            elif kind == "combat_end":
                self.checkpoint(event, index)
                if index in self.source_recovery.captures:
                    self.capture(self.source_recovery.captures[index])
            elif kind == "end" and index == len(self.logs) - 1:
                self.finish(event)
            elif self.actions.process(event, index):
                pass
            elif kind == "room_exit":
                self.at = self.leave_room()
                self.room_checkpoint(event)
            elif classify_source(event, index).role in {"input", "choice_result"} and kind not in {
                "play",
                "resolve",
            }:
                raise CompilationError(f"unsupported input: {kind}")
            point = self.source_recovery.captures.get(index)
            if point is not None and point.mode == "event":
                self.capture(point)
            if (
                self.proof_after is not None
                and self.prefix
                and self.prefix.source_index > self.proof_after
            ):
                return
