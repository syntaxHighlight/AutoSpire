"""Coordinate source traversal, navigation and recovery in one compilation attempt."""

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from game.actions import ActionSpace
from game.automatic import automatic_command
from replay.compilation.actions import SourceActions
from replay.compilation.alignment import SourceAlignment
from replay.compilation.budget import Budget, BudgetExceeded
from replay.compilation.candidates import BindingError, ChoiceRequired, CompilationError
from replay.compilation.combat import CombatInputs
from replay.compilation.crystal import (
    Board,
    HybridCrystalSearch,
    card_order_hint,
    completed_items,
    requirements,
    visit_end,
)
from replay.compilation.crystal_rewards import consumed_offers, preview_conflicts, preview_matches
from replay.compilation.preparation import SourcePreparation
from replay.compilation.recovery import RecoveryPoint, SourceRecovery
from replay.playback.execution import Executor
from replay.playback.verification import Transcript
from replay.source.ending import architect_ending_dialogues
from replay.source.receipts import classify_source


def location(event: dict[str, Any], index: int, attempt: int = 0) -> dict[str, Any]:
    return dict(index=index, sequence=event['s'], attempt=attempt)


@dataclass(frozen=True)
class ExecutablePrefix:
    instruction_count: int
    source_index: int
    digest: str
    native_result: str | None
    execution: dict[str, Any]


class SourceCompiler:
    def __init__(
        self,
        logs: list[dict[str, Any]],
        executor: Executor,
        budget: Budget,
        plan: dict[str, int] | None = None,
        *,
        recovery: bool = True,
        reload_limit: int = 8,
        source_recovery: SourceRecovery | None = None,
        preparation: SourcePreparation | None = None,
        crystal_searches: dict[Any, HybridCrystalSearch] | None = None,
        cache_adjacent: bool = False,
        crystal_context: Any = None,
        search_capture: Callable[["SourceCompiler", int], None] | None = None,
    ) -> None:
        self.initialization_hints: dict[str, list[tuple[str, ...]]] = {}
        self.initialization_probes: list[dict[str, Any]] = []
        self.search_capture = search_capture
        self.resume_index = 0
        self.logs = logs
        self.executor = executor
        self.budget = budget
        self.plan = dict(plan or {})
        self.choices: list[ChoiceRequired] = []
        self.binding_choices: dict[str, str] = {}
        self.effect_choices: set[str] = set()
        self.recovery = recovery
        self.reload_limit = reload_limit
        self.end_kind = "prefix"
        self.ending_dialogues = architect_ending_dialogues(logs)  # type: ignore[no-untyped-call]
        self.instructions: list[dict[str, Any]] = []
        self.deck: dict[int, str] = {}
        self.alignment = SourceAlignment(logs, preparation)
        self.consumed: set[int] = set()
        self.transcript = Transcript(cache_adjacent=cache_adjacent)
        self.executor.observer = self.transcript.observe
        self.actions = SourceActions(self)
        self.combat_inputs = CombatInputs(self)
        self.settled_combats: set[tuple[Any, ...]] = set()
        self.prefix: ExecutablePrefix | None = None
        self.at = location(logs[0], 0)
        self.act_starts = {e["act"]: e["floor"] for e in logs if e["t"] == "act"}
        self.source_recovery = source_recovery or SourceRecovery(logs)
        self.bookmarks: dict[int, dict[str, Any]] = {}
        self.attempt = 0
        self.abandoned = self.source_recovery.abandoned
        self.discarded_attempts: list[dict[str, Any]] = []
        self.discarded_paths: list[dict[str, Any]] = []
        self.skip_until = 0
        self.crystal_context = crystal_context
        self.crystal_searches = crystal_searches if crystal_searches is not None else {}
        self.crystal_choice: tuple[str, int] | None = None
        self.crystal_runs: list[dict[str, Any]] = []

    def resolve_crystal(self, index: int) -> None:
        if self.executor.frame.get('minigame') != 'crystal_sphere':
            return
        board = Board.read(self.executor.frame)
        end = visit_end(self.logs, index)
        data = self.executor.frame['replay_evidence']['crystal_sphere']
        needs = requirements(self.logs, index, end, data['rarities'], self.alignment.preparation)
        hint = card_order_hint(self.logs, index, end, data['rarities'], self.alignment.preparation)
        potions = tuple('POTION.' + e['id'] for e in self.logs[index+1:end]
                        if e['t'] == 'resolve' and e.get('reward_kind') == 'PotionReward' and 'id' in e)
        cache_key = (board, tuple(sorted(needs.items())), potions, hint,
                     json.dumps(data.get('potion_previews'), sort_keys=True))
        if cache_key not in self.crystal_searches:
            self.crystal_searches[cache_key] = HybridCrystalSearch(board, needs,
                potion_previews=data.get('potion_previews'), required_potions=potions,
                preferred_card_order=hint, context=self.crystal_context)
        search = self.crystal_searches[cache_key]
        key = f'{index}:crystal_sphere'
        rank = self.plan.setdefault(key, 0)
        expected = consumed_offers(self.logs, index, end, self.alignment.preparation)
        relics = tuple('RELIC.' + e['id'] for e in self.logs[index+1:end]
                       if e['t'] == 'resolve' and e.get('reward_kind') == 'RelicReward' and 'id' in e)
        info: dict[str, Any] = dict(index=index, end=end, candidate=rank, required=needs, clicks=[],
                    preview_supported=None, preview_rejected=0, search=search.diagnostics)
        self.crystal_runs.append(info)
        conflicts: set[str] = set()
        preview_response: dict[str, Any] | None = None
        preview_start = rank
        preview_count = 0
        while True:
            info['candidate'] = rank
            try:
                path = search.candidate(rank, self.budget)
            except BindingError as error:
                error.initialization_domains.update(conflicts)
                raise
            info['clicks'] = list(path)
            if not (expected or relics) or data.get('reward_preview_version') != 1:
                break
            if preview_response is None or rank >= preview_start + preview_count:
                # Only page already generated paths. Filling a page must never
                # cause speculative SMT work or consume another search attempt.
                # Native previews clone once per order: avoid speculation on
                # the common first-hit path, then amortize rejected candidates.
                page_size = 1 if info['preview_rejected'] == 0 else 8
                paths = search.ready_candidates(rank, min(page_size, 128 - info['preview_rejected']))
                preview_start, preview_count = rank, len(paths)
                preview_response = self.executor.client.request(dict(cmd='replay_crystal_rewards',
                    orders=[list(completed_items(board, ready)) for ready in paths]))
            response = preview_response
            row_index = rank - preview_start
            matched = preview_matches(response, expected, relics,
                                      row_index=row_index, row_count=preview_count)
            info['preview_supported'] = matched is not None
            if matched is None:
                rows = response.get('rows')
                info['preview_reason'] = response.get('reason',
                    [rows[row_index]] if isinstance(rows, list) else rows)
            if matched is not False:
                break
            # Reject locally: no actions, checkpoint loads, or full-source rebuild.
            self.budget.check()
            conflicts.update(preview_conflicts(response, expected, relics,
                                              row_index=row_index, row_count=preview_count))
            info['preview_conflicts'] = sorted(conflicts)
            info['preview_rejected'] += 1
            rank += 1
            if info['preview_rejected'] >= 128:
                if conflicts:
                    mismatch = BindingError('source_insufficient: bounded crystal reward previews did not match')
                    mismatch.initialization_domains.update(conflicts)
                    raise mismatch
                raise BudgetExceeded('budget_exhausted: crystal reward preview candidate limit')
        self.plan[key] = rank
        # The first candidate is free; the existing scheduler charges every retry.
        self.choices.append(ChoiceRequired(key, index, list(range(rank + self.budget.limit + 1))))
        self.crystal_choice = (key, end)
        for option in path:
            self.budget.check()
            self.action('choose_option', option_index=option)
            self.instructions[-1]['metadata']['inference'] = 'crystal_constraints_v1'
        if self.executor.frame.get('minigame') == 'crystal_sphere':
            raise CompilationError('native crystal path did not consume its divinations')

    def emit(self, instruction: dict[str, Any]) -> None:
        self.executor.execute(instruction)
        self.instructions.append(instruction)

    def room_position(self, event: dict[str, Any]) -> tuple[int, int]:
        # Recorder floors are cumulative; native public/IR floors are act-local.
        return event["act"], event["floor"] - self.act_starts[event["act"]]

    def commit_prefix(self) -> None:
        if self.executor.parent is not None or not self.instructions:
            return
        frame = self.executor.frame
        native_result = (('victory' if frame.get('victory') else 'death')
                         if frame['decision'] == 'game_over' else None)
        self.prefix = ExecutablePrefix(len(self.instructions), self.at['index'],
                                       self.transcript.digest, native_result,
                                       {k: v for k, v in self.executor.result().items() if k != "records"})

    def action(self, name: str, *, source_index: int | None = None, **args: Any) -> None:
        at = (self.at if source_index is None
              else location(self.logs[source_index], source_index, self.attempt))
        command = dict(cmd='action', action=name, args=args)
        # This is a construction decision only. Playback never re-evaluates it.
        origin = 'automatic' if automatic_command(self.executor.frame) == command else 'source'
        self.alignment.before_action()
        before = self.executor.frame
        self.emit(dict(op='action', action=name, args=args,
                       metadata=dict(at=at, origin=origin)))
        self.commit_prefix()
        self.alignment.record_action(name, before, self.executor.frame, at['index'])
        self.effect_choices = {c.key for c in self.choices if c.index == at["index"]}

    def automatic(self, *, at: dict[str, Any] | None = None,
                  source: str = 'event_proceed') -> None:
        command = automatic_command(self.executor.frame)
        if command is None or source == 'event_proceed' and command['action'] != 'choose_option':
            raise CompilationError('source continuation has no eligible automatic command')
        self.action(command['action'], source_index=(at or self.at)['index'], **command['args'])

    def capture(self, point: RecoveryPoint) -> None:
        room = self.source_recovery.room(point)
        evidence = self.executor.frame.get('replay_evidence', {})
        cap = evidence.get('reconstruction_checkpoint')
        stage = {'room': 'pre_room', 'reward': 'pre_finished_combat', 'event': 'pre_finished_event'}
        if (not isinstance(cap, dict) or cap.get('stage') != stage[point.mode]
                or cap.get('epoch') != evidence.get('checkpoint_epoch')
                or (cap.get('entry_act'), cap.get('entry_act_floor'), cap.get('coord'))
                != (room['act'], room['floor'], room['coord'])):
            if self.recovery:
                raise CompilationError('unsupported_recovery: no owned native room bookmark')
            return
        name = f"{point.mode}:{point.index}:{self.attempt}"
        self.emit(dict(op="capture", name=name, mode=point.mode, metadata=dict(at=self.at)))
        self.bookmarks[point.index] = dict(
            name=name,
            room=room,
            mode=point.mode,
            prefix=self.prefix,
            choices=list(self.choices),
            index=self.at["index"],
        )
        # Only an actually acquired native save permits skipping source history.
        # Keep the last owned reload; earlier retries have no effective actions.
        reloads = [i for i, intent in self.source_recovery.intents.items()
                   if self.recovery and i > point.index and not intent.error and intent.point == point]
        if reloads:
            self.skip_until = max(reloads)
            self.discarded_paths.append(dict(start=point.index + 1, end=self.skip_until,
                                             capture=name, mode=point.mode))

    def restore(self, index: int, event: dict[str, Any]) -> None:
        if not self.recovery:
            raise CompilationError("recovery_disabled")
        point = self.source_recovery.intents[index].require_point()
        if self.budget.reloads >= self.reload_limit:
            raise BudgetExceeded("budget_exhausted: reload limit")
        bookmark = self.bookmarks.get(point.index)
        if bookmark is None:
            raise CompilationError("unsupported_recovery: no owned native room bookmark")
        self.budget.consume()
        self.budget.reloads += 1
        at = location(event, index, self.attempt + 1)
        self.emit(dict(op='restore', name=bookmark['name'], metadata=dict(at=at)))
        # Commit compiler progress only after native load and its receipt passed.
        self.attempt += 1
        self.at = at
        self.bookmarks = {
            key: value
            for key, value in self.bookmarks.items()
            if value["index"] <= bookmark["index"]
        }
        self.commit_prefix()
        # A successful native load discards choices made after this save.
        # Revisiting them cannot repair the retained continuation.
        self.choices = list(bookmark["choices"])
        self.binding_choices.clear()
        self.effect_choices.clear()
        self.initialization_hints.clear()
        self.crystal_choice = None
        self.combat_inputs.reset()
        self.deck.clear()
        self.alignment.reset(index)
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
            raise BindingError("room entry has unfinished player choices")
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
        # Source combat end locates scope; it imposes no native state expectation.
        if self.combat_inputs.active is not None:
            self.settled_combats.add(self.combat_inputs.active)
        self.combat_inputs.active = None

    def finish(self, event: dict[str, Any]) -> None:
        if self.executor.parent is None:
            self.end_kind = 'recording_exit'
            if self.executor.frame['decision'] == 'game_over':
                self.end_kind = 'victory' if self.executor.frame.get('victory') else 'death'

    def abandoned_resume(self, failure: Exception) -> int | None:
        """An unbound discarded suffix need not execute before loading its save."""
        if (
            not self.recovery
            or not self.executor.start["replay_reconstruction"]
            or not isinstance(failure, BindingError)
            or self.executor.failed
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
        try:
            self._run(start_index)
        except BindingError as error:
            if self.crystal_choice is not None and self.at['index'] <= self.crystal_choice[1]:
                error.choice_keys.add(self.crystal_choice[0])
            raise

    def _run(self, start_index: int) -> None:
        for index in range(start_index, len(self.logs)):
            event = self.logs[index]
            self.budget.check()
            if self.search_capture is not None:
                self.search_capture(self, index)
            if index < self.skip_until or index in self.consumed:
                continue
            self.at = location(event, index, self.attempt)
            if self.crystal_choice is not None and index > self.crystal_choice[1]:
                self.crystal_choice = None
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
            kind = event["t"]
            if kind == "room" and index in self.source_recovery.captures:
                self.capture(self.source_recovery.captures[index])
                if index < self.skip_until:
                    continue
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
            elif classify_source(event, index).role in {"input", "choice_result"} and kind not in {
                "play",
                "resolve",
            }:
                raise CompilationError(f"unsupported input: {kind}")
            point = self.source_recovery.captures.get(index)
            if point is not None and point.mode == "event":
                self.capture(point)
