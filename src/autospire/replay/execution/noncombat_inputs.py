"""Organize noncombat recorder inputs before resolving native references.

Source attribution, submission order and effect completion are independent.
Input generators resolve one native surface; this organizer alone submits their
commands and records their source ownership in the shared InputOrder.
"""

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, field, replace

from autospire.game.actions import ActionSpace
from autospire.replay.evidence.shop_relic import PunchDaggerPurchase
from autospire.replay.evidence.source_cards import closed_deck_selection_decline, deck_pick_indices
from autospire.replay.evidence.source_inputs import SourceRecord, classify_source
from autospire.replay.evidence.source_rewards import event_reward_instance_offer
from autospire.replay.evidence.terminal import recording_exit_hp_cleanup

from .boundaries import native_effects_drained
from .event_potion_space import EventPotionSpace
from .event_rewards import EventRewardWindow
from .input_choices import choose_input


def candidate_key(candidate, original, *fields):
    """Public position and description survive fresh native references."""
    position = candidate.get("index")
    if position is None:
        position = next(index for index, item in enumerate(original) if item is candidate)
    return (position, *(candidate.get(field) for field in fields))


@dataclass(frozen=True, init=False)
class InputCommand:
    prefix: tuple
    operation: str | None
    mechanical: bool
    completion_index: int | None
    parent: object
    options: dict

    def __init__(
        self,
        prefix,
        *,
        operation=None,
        mechanical=False,
        completion_index=None,
        parent=None,
        **options,
    ):
        object.__setattr__(self, "prefix", tuple(prefix))
        object.__setattr__(self, "operation", operation)
        object.__setattr__(self, "mechanical", mechanical)
        object.__setattr__(self, "completion_index", completion_index)
        object.__setattr__(self, "parent", parent)
        object.__setattr__(self, "options", options)


@dataclass(frozen=True)
class NoncombatInput:
    kind: str
    source_index: int
    submit_before: int
    completion_index: int
    parameters: dict = field(default_factory=dict)


class NoncombatInputs:
    def __init__(self, logs, input_order):
        self.logs = logs
        self.order = input_order
        self.errors = {}
        self.combat_entries = set()
        records = []
        for index, row in enumerate(logs):
            try:
                record = classify_source(
                    row,
                    index,
                    card_reward=row.get("t") == "acquire" and row.get("source") == "event",
                    special_card_reward=row.get("t") == "acquire"
                    and row.get("source") == "granted",
                )
            except ValueError as error:
                self.errors[index] = str(error)
                # An invalid row stops lookahead. Its error belongs to this
                # source position, after any earlier prefix has been checked.
                record = SourceRecord("control", "invalid", index, row.get("s"), row.get("t"))
            records.append(record)
        self.records = tuple(records)
        self.rest_ends = {}
        next_rest = None
        for index in range(len(logs) - 1, -1, -1):
            record = self.records[index]
            if record.kind == "rest":
                next_rest = index
            elif record.role == "control":
                next_rest = None
            elif next_rest is not None:
                self.rest_ends[index] = next_rest
        self.plans = self._organize()
        self.by_submission = {}
        for plan in self.plans:
            self.by_submission.setdefault(plan.submit_before, []).append(plan)
        self.submitted = set()
        self.active = []
        self.kinds = {}
        self.verified = set()
        self.consumed = set()
        self.handled = set()
        self.legacy_heal_before = None
        self.skips = {}

    def _organize(self):
        plans = []
        claimed_rewards = set()
        for index, row in enumerate(self.logs):
            if self.records[index].role == "offer" and row.get("decision_type") == "relic_reward":
                options = row.get("options", [])
                model = options[0].get("option_id") if len(options) == 1 else None
                completions = []
                for end in range(index + 1, len(self.logs)):
                    result = self.logs[end]
                    if self.records[end].role == "control" or any(
                        result.get(key, row.get(key)) != row.get(key) for key in ("act", "floor")
                    ):
                        break
                    if (
                        row.get("decision_id") is not None
                        and result.get("t") == "resolve"
                        and result.get("reward_kind") == "RelicReward"
                        and result.get("decision_id") == row["decision_id"]
                        and (model is None or result.get("id") == model)
                    ):
                        completions.append(end)
                if len(completions) > 1:
                    self.errors[index] = "ambiguous relic reward completion"
                    continue
                if completions:
                    end = completions[0]
                    claimed_rewards.add(end)
                    plans.append(NoncombatInput("relic", index, index, end))
        boundary = 0
        last_map = None
        room_kind = None
        event_parent = None
        event_effect_start = None
        for index, row in enumerate(self.logs):
            record = self.records[index]
            t = record.kind
            if record.role == "control":
                event_parent = None
            if (t == "event" and record.role == "choice_result" and room_kind == "event"
                    and self.logs[0].get("replay_version") == 6):
                event_parent, event_effect_start = index, index + 1
            if t in {"header", "act", "replay_resume"}:
                last_map = None
            if t in {"header", "replay_resume"}:
                room_kind = None
            elif t == "room":
                room_kind = row.get("kind")
            if t in {"room", "header", "act", "replay_resume", "replay_pause", "room_exit"}:
                boundary = index
            if record.role == "offer" and row.get("decision_type") in {
                "deck_select_upgrade",
                "deck_select_remove",
            }:
                pick = next(
                    (
                        i
                        for i in range(index + 1, len(self.logs))
                        if self.logs[i].get("t") == "pick"
                        and self.logs[i].get("decision_id") == row.get("decision_id")
                    ),
                    None,
                )
                if pick is not None:
                    completion = (
                        pick
                        if self.logs[pick].get("n_picked") == 0
                        else self.rest_ends.get(pick, pick)
                    )
                    plans.append(
                        NoncombatInput(
                            "rest_selection",
                            pick,
                            index,
                            completion,
                            {
                                "option": "smith"
                                if row["decision_type"] == "deck_select_upgrade"
                                else "cook",
                                "legacy": False,
                                "selection_count": row.get("min_select"),
                            },
                        )
                    )
            if record.role == "choice_result" and t in {"event", "map"}:
                if t in {"event", "map"}:
                    plans.append(NoncombatInput("outcome", index, index, index))
                    if t == "map":
                        last_map = row.get("option_id")
            elif t == "room" and row.get("coord") and row["coord"] != last_map:
                plans.append(NoncombatInput("room", index, index, index))
                last_map = row["coord"]
            elif t == "rest" and not row.get("mimicked"):
                begin = index
                legacy = False
                for prior in range(index - 1, boundary, -1):
                    candidate = self.logs[prior]
                    if (candidate["t"] == "outcome"
                            and closed_deck_selection_decline(self.logs, prior - 1) is not None):
                        break
                    if candidate["t"] == "rest":
                        break
                    decision = candidate.get("decision_type")
                    if candidate["t"] == "decision" and decision in {
                        "rest",
                        "deck_select_upgrade",
                        "deck_select_remove",
                    }:
                        begin, legacy = prior, False
                        break
                    if (
                        candidate["t"] == "hp"
                        and candidate.get("src") == "heal"
                        and row.get("option") == "heal"
                    ):
                        begin, legacy = prior, True
                    if candidate["t"] == "pick" and row.get("option") in {"smith", "cook"}:
                        begin = None  # The recorded selection owns the prompt entry.
                        break
                if begin is not None:
                    plans.append(
                        NoncombatInput(
                            "rest",
                            index,
                            begin,
                            index,
                            {
                                "legacy": legacy,
                                "option": row["option"],
                                "selection_count": self.logs[begin].get("min_select"),
                            },
                        )
                    )
            elif record.role == "offer" and row.get("decision_type") == "deck_select_remove":
                completion = index
                for end in range(index + 1, len(self.logs)):
                    future = self.logs[end]
                    if self.records[end].role == "control":
                        break
                    if (
                        future.get("t") == "pick"
                        and future.get("decision_id") == row.get("decision_id")
                        and future.get("n_picked") == 0
                    ):
                        completion = end
                        break
                    if future.get("t") == "buy" and future.get("kind") == "removal_service":
                        completion = end
                        break
                plans.append(NoncombatInput("removal_service", index, index, completion))
            elif record.role == "input" and t == "selection":
                plans.append(NoncombatInput("selection", index, index, index))
            elif t == "buy" and row.get("kind") != "removal_service":
                begin = index
                kind = "buy"
                if row.get("id") == "PUNCH_DAGGER":
                    for prior in range(index - 1, boundary, -1):
                        candidate = self.logs[prior]
                        if candidate["t"] == "relic" and candidate.get("id") == row["id"]:
                            begin, kind = prior, "punch_dagger"
                            break
                elif row.get("kind") == "relic":
                    effects = []
                    for prior in range(index - 1, boundary, -1):
                        previous = self.logs[prior]
                        if self.records[prior].role == "control" or previous.get("t") == "buy":
                            break
                        if (self.records[prior].role in {"input", "choice_result"}
                                and self.records[prior].kind not in {"selection", "card_reward"}):
                            break
                        if previous.get("t") == "relic":
                            if previous.get("id") != row.get("id"):
                                break
                            effects.append(prior)
                    if len(effects) == 1:
                        begin = effects[0]
                plans.append(NoncombatInput(kind, index, begin, index))
            elif (
                t == "reward"
                and row.get("reward_kind") in {"GoldReward", "PotionReward", "RelicReward"}
                and index not in claimed_rewards
            ):
                if row.get("reward_kind") == "RelicReward" and "id" not in row:
                    if (room_kind == "event" and event_parent is not None
                            and row.get("decision_id") == self.logs[event_parent].get("decision_id")
                            and row.get("decision_id") is not None):
                        effects = [i for i in range(event_effect_start, index)
                                   if self.logs[i].get("t") == "relic"]
                        intervening = self.records[event_effect_start:index]
                        if (effects and all(self.logs[i].get("decision_id", row["decision_id"])
                                            == row["decision_id"] for i in effects)
                                and not any(record.role in {"input", "choice_result"}
                                            and record.kind not in {"selection", "card_reward", "reward"}
                                            for record in intervening)):
                            plans.append(NoncombatInput(
                                "event_relic", index, effects[0], index,
                                {"event_parent": event_parent, "relic_effects": effects},
                            ))
                        event_effect_start = index + 1
                        continue
                    # Recorder v6 omitted the model from some completions.
                    # One preceding effect can identify the input, but only
                    # outside events where relics may be automatic grants.
                    if self.logs[0].get("replay_version") != 6 or room_kind in {None, "event"}:
                        continue
                    effects = []
                    for prior in range(index - 1, boundary, -1):
                        previous = self.logs[prior]
                        previous_record = self.records[prior]
                        if (previous.get("t") in {"remove", "acquire"}
                                or previous.get("decision_type") == "relic_reward"):
                            effects.clear()
                            break
                        if (previous_record.role in {"input", "choice_result", "control"}
                                or previous.get("t") == "resolve"):
                            if previous_record.role in {"input", "choice_result"} and previous_record.kind != "reward":
                                effects.clear()
                            break
                        if previous.get("t") == "relic":
                            effects.append(prior)
                    if (len(effects) == 1 and isinstance(self.logs[effects[0]].get("id"), str)
                            and (self.logs[effects[0]].get("decision_id") is None
                                 or row.get("decision_id") is None
                                 or self.logs[effects[0]]["decision_id"] == row["decision_id"])):
                        begin = effects[0]
                        plans.append(NoncombatInput(
                            "reward", index, begin, index,
                            {"id": self.logs[begin]["id"], "legacy_relic_effect": begin},
                        ))
                    continue
                plans.append(NoncombatInput("reward", index, index, index))
            elif t == "special_card":
                plans.append(NoncombatInput("special_card", index, index, index))
            elif t == "card_reward":
                plans.append(NoncombatInput("card_reward", index, index, index))
            elif t == "reward_skip":
                target = index
                mode = "reward"
                for prior in range(index - 1, -1, -1):
                    previous = self.logs[prior]
                    if self.records[prior].kind == "reward_skip":
                        owner = next((plan for plan in reversed(plans)
                                      if plan.kind == "reward_skip" and plan.source_index == prior), None)
                        if owner is not None and owner.parameters["mode"] in {"exit", "navigation"}:
                            target, mode = owner.submit_before, "navigation"
                            break
                    if self.records[prior].kind == "map":
                        target, mode = prior, "navigation"
                        break
                    if previous.get("t") == "room_exit":
                        mode = "exit"
                    elif self.records[prior].role == "control":
                        break
                for later in range(index + 1, len(self.logs)):
                    future = self.logs[later]
                    if mode == "navigation" or self.records[later].role == "control" or any(
                        future.get(key, row.get(key)) != row.get(key) for key in ("act", "floor")
                    ):
                        break
                    if (
                        future.get("t") == "outcome"
                        and future.get("decision_type") == "event"
                        and future.get("option_id") == "PROCEED"
                        and future.get("outcome") == "chosen"
                    ):
                        target, mode = later, "deferred"
                        break
                plans.append(NoncombatInput(
                    "reward_skip", index, target, index, {"mode": mode, "outcome": "skip"}
                ))
            elif t == "potion_discard":
                plans.append(NoncombatInput("potion_discard", index, index, index))
        return tuple(sorted(plans, key=lambda p: (p.submit_before, p.source_index)))

    def execute(self, run, plan, generator, *, context_index=None):
        original = run.e, run.index, run.seq, run.t
        source = self.logs[plan.source_index if context_index is None else context_index]
        run.e, run.index, run.seq, run.t = (
            source,
            plan.source_index if context_index is None else context_index,
            source["s"],
            source["t"],
        )
        executed = []
        try:
            while True:
                try:
                    command = next(generator)
                except StopIteration as done:
                    if plan.kind not in {
                        "rest",
                        "relic",
                        "reward",
                        "event_relic",
                        "punch_dagger",
                        "special_card",
                        "removal_service",
                        "rest_selection",
                    } and not (plan.kind == "outcome" and run.event_choice is not None):
                        self.verified.update(entry.key for entry in executed)
                    return done.value
                operation = command.operation or command.prefix[0]
                skipped = (
                    self.skips.get(plan.source_index, [])
                    if command.prefix == ("leave_rewards",)
                    else []
                )
                callbacks = (
                    [callback for callback in self.by_submission.get(plan.source_index, ())
                     if callback.kind == "reward_skip"
                     and callback.parameters.get("mode") == "navigation"]
                    if command.prefix == ("leave_rewards",) else []
                )
                participants = callbacks + ([plan] if command.prefix == ("leave_rewards",)
                                            and plan.kind == "reward_skip" else [])
                callback_proof = self._skip_navigation_proof(run, participants) if participants else {}
                entry = (
                    skipped[0]
                    if skipped
                    else self.order.prepare(
                        plan.source_index,
                        operation=operation,
                        submit_before_index=plan.submit_before,
                        completion_index=plan.completion_index
                        if command.completion_index is None
                        else command.completion_index,
                        parent=command.parent or self._parent(run, plan, executed),
                        mechanical=command.mechanical or plan.kind == "room",
                        parameters={
                            "choice": {
                                key: deepcopy(self.logs[plan.source_index][key])
                                for key in (
                                    "id",
                                    "option_id",
                                    "option_index",
                                    "decision_id",
                                    "decision_type",
                                    "cards",
                                    "n_picked",
                                    "c",
                                    "up",
                                    "option",
                                    "cost_current",
                                    "cost_resource",
                                    "gold",
                                )
                                if key in self.logs[plan.source_index]
                            },
                            **plan.parameters,
                            **callback_proof,
                            "kind": plan.kind,
                        },
                    )
                )
                run.index = original[1]
                event_entry = (
                    plan.kind == "outcome"
                    and source.get("decision_type") == "event"
                    and source.get("outcome") == "chosen"
                    and command.prefix[0] == "choose_option"
                    and run.state.get("decision") == "event_choice"
                    and "round" not in run.state
                )
                run.inputs.act(run, command.prefix, source_input=entry, **command.options)
                following = (self.logs[entry.completion_index + 1]
                             if entry.completion_index + 1 < len(self.logs) else {})
                if (event_entry and "round" in run.state
                        and run.state.get("decision") == "combat_play"
                        and following.get("t") == "room"
                        and following.get("kind") == "combat"
                        and all(source.get(key) is not None
                                and source[key] == following.get(key)
                                for key in ("act", "floor"))):
                    self.combat_entries.add(entry.key)
                if entry not in self.active:
                    self.active.append(entry)
                    self.kinds[entry.key] = plan.kind
                executed.append(entry)
                if command.prefix == ("leave_rewards",):
                    for callback in callbacks:
                        derived = self.order.prepare(
                            callback.source_index, operation="skip_card_reward",
                            submit_before_index=plan.source_index,
                            completion_index=callback.completion_index, parent=entry,
                            parameters={**callback.parameters,
                                        "decision_id": self.logs[callback.source_index].get("decision_id")},
                        )
                        self.order.satisfy_from_parent(derived, at_index=original[1])
                        self.active.append(derived)
                        self.kinds[derived.key] = "reward_skip_navigation"
                        executed.append(derived)
                if skipped:
                    for derived in skipped[1:]:
                        self.order.satisfy_from_parent(derived, at_index=original[1])
                        executed.append(derived)
                    proceed = self.order.prepare(
                        plan.source_index,
                        operation="event_navigation",
                        parent=entry,
                        mechanical=True,
                        parameters={"option_id": "PROCEED"},
                    )
                    self.order.satisfy_from_parent(proceed, at_index=original[1])
                    self.active.append(proceed)
                    self.kinds[proceed.key] = plan.kind
                    executed.append(proceed)
                run.index = plan.source_index if context_index is None else context_index
        finally:
            run.e, run.index, run.seq, run.t = original

    def submit_due(self, run):
        if run.index in self.errors:
            raise ValueError(self.errors[run.index])
        if run.event_choice is not None and recording_exit_hp_cleanup(
            self.logs, run.index, run.state, recorder_version=run.recorder_version
        ):
            run.check_completed_event_effects(run.event_choice, run.index)
        for skip in self.plans:
            if skip.kind != "reward_skip" or skip.source_index != run.index:
                continue
            if skip.parameters["mode"] == "navigation":
                run.check(self.order.lookup(skip.source_index, "skip_card_reward") is not None,
                          "reward skip lacks submitted reward navigation parent")
                continue
            event_skip = (run.event_choice is not None and run.event_reward_scope())
            if skip.parameters["mode"] != "deferred" and not event_skip:
                continue
            group = self.skips.setdefault(skip.submit_before, [])
            parent = group[0] if group else self._parent(run, skip, [])
            entry = self.order.prepare(
                skip.source_index,
                operation="leave_rewards" if not group else "skip_card_reward",
                submit_before_index=skip.submit_before,
                completion_index=skip.source_index,
                parent=parent,
                parameters={"decision_id": run.e.get("decision_id"), "outcome": "skip"},
            )
            group.append(entry)
            self.active.append(entry)
            self.kinds[entry.key] = "reward_skip"
        for plan in self.by_submission.get(run.index, ()):
            if (plan.kind, plan.source_index) in self.submitted:
                continue
            if plan.kind == "event_relic":
                _, remaining = self._event_relic_inventory(run, plan)
                if remaining[0] > run.index:
                    # Consume automatic callbacks in their original order
                    # before the pending reward reaches its input boundary.
                    deferred = replace(plan, submit_before=remaining[0])
                    self.by_submission.setdefault(remaining[0], []).append(deferred)
                    continue
            generator = self._resolve(run, plan)
            if generator is None:
                continue
            self.execute(
                run,
                plan,
                generator,
                context_index=plan.submit_before if plan.kind == "punch_dagger" else None,
            )
            self.submitted.add((plan.kind, plan.source_index))
            if plan.kind in {
                "outcome",
                "buy",
                "special_card",
                "card_reward",
                "selection",
                "potion_discard",
            }:
                self.handled.add(plan.source_index)
        return True if run.index in self.handled else None

    def _parent(self, run, plan, executed):
        if executed and executed[-1].operation == "take_reward":
            return executed[-1]
        if plan.kind == "selection":
            rewards = [entry for entry in self.active if self.kinds[entry.key] == "event_relic"
                       and entry.source_index >= plan.source_index]
            run.check(len(rewards) <= 1, "ambiguous nested event reward selection parent")
            if rewards:
                return rewards[0]
        if run.event_choice is not None and plan.kind != "outcome":
            source = run.event_choice.source_index
            return next(
                (
                    entry
                    for entry in reversed(self.active)
                    if entry.source_index == source and self.kinds[entry.key] == "outcome"
                ),
                None,
            )
        if plan.kind == "selection":
            if "round" in run.state:
                return run.combat_inputs.selection_parent
            parents = [
                entry
                for entry in self.active
                if self.kinds[entry.key]
                in {
                    "rest",
                    "rest_selection",
                    "removal_service",
                    "outcome",
                    "buy",
                    "punch_dagger",
                    "relic",
                    "reward",
                    "special_card",
                    "card_reward",
                    "selection",
                }
                and not any(child.parent == entry.key for child in self.order.pending())
            ]
            run.check(len(parents) <= 1, "ambiguous noncombat selection parent")
            return parents[0] if parents else None
        if plan.kind == "reward_skip":
            parents = [entry for entry in self.active
                       if self.kinds[entry.key] in {"relic", "reward"}
                       and entry.operation == "take_reward"
                       and entry.source_index < plan.source_index <= entry.completion_index]
            run.check(len(parents) <= 1, "ambiguous reward skip parent")
            return parents[0] if parents else None
        return None

    def complete_effects(self, run):
        self.verified.update(
            entry.key for entry in self.active if entry.completion_index == run.index
        )

    def complete_event(self, run, source_index):
        self.verified.update(
            entry.key
            for entry in self.active
            if entry.source_index == source_index and self.kinds[entry.key] == "outcome"
        )
        self._finish_verified(run, before_source=True)

    def _finish_verified(self, run, *, before_source=False):
        if not self.active:
            return
        drained = native_effects_drained(run, include_noncombat_selection=True)
        # Children close before their owning multi-stage input.
        for entry in reversed(tuple(self.active)):
            if entry.key in self.consumed and entry.key in self.verified:
                # Map travel or a source-confirmed event battle completes this
                # input. Opening draws and prompts
                # belong to the next room's combat, whose source rows follow.
                navigation = (self.records[entry.source_index].kind in {"map", "room"}
                              or self.kinds[entry.key] == "reward_skip_navigation"
                              or entry.key in self.combat_entries)
                if not navigation and not drained:
                    continue
                if any(child.parent == entry.key for child in self.order.pending()):
                    continue
                self.order.finish_effects(entry, at_index=run.index, before_source=before_source)
                self.active.remove(entry)

    def after_source(self, run):
        for entry in tuple(self.active):
            if entry.completion_index == run.index and entry.key not in self.consumed:
                self.order.consume_source(entry, at_index=run.index)
                self.consumed.add(entry.key)
        self._finish_verified(run)

    def consume_selection(self, run):
        from .card_selection import selection_input

        plan = NoncombatInput("selection", run.index, run.index, run.index)
        result = self.execute(run, plan, selection_input(run))
        self.handled.add(run.index)
        return result

    def _resolve(self, run, plan):
        if plan.kind == "outcome":
            return run.input_outcome()
        if (plan.kind == "reward_skip" and plan.parameters["mode"] in {"exit", "reward"}
                and not (run.event_choice is not None and run.event_reward_scope())):
            return self._reward_skip(run, plan)
        if plan.kind == "room":
            if (
                run.state["decision"] not in {"reward_screen", "map_select", "shop"}
                or run.current_coord == self.logs[plan.source_index]["coord"]
                or (
                    run.resumed_room
                    and run.resumed_room.get("resume_mode") == "continue_finished_event"
                )
            ):
                return None
            return self._room(run, self.logs[plan.source_index]["coord"])
        if plan.kind in {"rest", "rest_selection"}:
            if run.started_rest is not None or run.state["decision"] != "rest_site":
                return None
            return self._rest(run, plan)
        if plan.kind == "relic":
            if run.state["decision"] != "reward_screen":
                return None
            return self._relic(run, plan)
        if plan.kind == "removal_service":
            return self._removal_service(run) if run.state["decision"] == "shop" else None
        if plan.kind == "punch_dagger":
            return self._punch_dagger(run)
        if plan.kind == "buy":
            return run.input_buy()
        if plan.kind == "reward":
            if "legacy_relic_effect" in plan.parameters:
                run.check(run.recorder_version == 6 and run.current_room is not None
                          and run.current_room.get("kind") not in {None, "event"},
                          "relic reward completion without recorded input")
            return run.input_reward(reward_id=plan.parameters.get("id"))
        if plan.kind == "event_relic":
            return self._event_relic(run, plan)
        if plan.kind == "special_card":
            if run.state["decision"] == "reward_screen" and any(
                r["kind"] == "special_card" for r in run.state["autospire"].get("rewards", [])
            ):
                return run.input_special_card()
        if plan.kind == "card_reward":
            row = self.logs[plan.source_index]
            instance = event_reward_instance_offer(
                row, dict(enumerate(run.reward_offer_history)), run.current_room
            )
            adjacent = (
                plan.source_index + 1 < len(self.logs)
                and self.logs[plan.source_index + 1].get("reward_kind") == "CardReward"
            )
            if row.get("source") == "reward" or (
                run.state["decision"] == "reward_screen" and (instance is not None or adjacent)
            ):
                return run.input_card_reward()
        if plan.kind == "selection" and "round" not in run.state:
            from .card_selection import selection_input

            return selection_input(run)
        if plan.kind == "potion_discard" and "round" not in run.state:
            return self._potion_discard(run)
        return None

    def _event_relic_inventory(self, run, plan):
        stage = run.event_choice
        parent_index = plan.parameters["event_parent"]
        run.check(run.event_reward_scope() and stage.source_index == parent_index
                  and stage.decision_id == self.logs[plan.source_index].get("decision_id"),
                  "unproved event relic reward parent")
        run.check(any(entry.source_index == parent_index and entry.operation == "choose_option"
                      for entry in self.order.pending()), "event relic parent input already complete")
        effects = plan.parameters["relic_effects"]
        owned = Counter(relic["kind"].split(".", 1)[1] for relic in run.state["autospire"]["relics"])
        available = owned - stage.prior_relics
        earlier = Counter(row["id"] for row in self.logs[parent_index + 1:effects[0]]
                          if row.get("t") == "relic")
        run.check(all(available[kind] >= count for kind, count in earlier.items()),
                  "event relic automatic prefix mismatch")
        available.subtract(earlier)
        remaining = list(effects)
        while remaining and available[self.logs[remaining[0]]["id"]] > 0:
            available[self.logs[remaining.pop(0)]["id"]] -= 1
        run.check(not any(count > 0 for count in available.values()), "unrecorded automatic event relic")
        run.check(bool(remaining), "event relic completion lacks pending native input")
        return owned, remaining

    def _event_relic(self, run, plan):
        owned, remaining = self._event_relic_inventory(run, plan)
        stage = run.event_choice
        model = self.logs[remaining[0]]["id"]
        native = run.state["autospire"].get("rewards", [])
        legal = ActionSpace.from_response(run.state).commands
        matches = [reward for reward in native if reward.get("kind") == "relic"
                   and reward.get("model_id") == "RELIC." + model
                   and reward["ref"] in stage.rewards.native_reward_refs
                   and ("take_reward", reward["ref"]) in legal]
        chosen = choose_input(run, "take_reward", matches,
                              key=lambda item: candidate_key(item, native, "kind", "model_id", "amount"),
                              message="event relic reward origin mismatch", slot="reward")
        run.check(run.seq not in run.started_rewards, "duplicate event relic reward completion")
        run.started_rewards[run.seq] = {**chosen, "relic_inventory_before": owned,
            "relic_inventory_gain": Counter(self.logs[i]["id"] for i in remaining)}
        yield InputCommand(("take_reward", chosen["ref"]), event_reward_continuation=True,
                           reward_model=model, reward_completion_deferred=True)

    def _skip_navigation_proof(self, run, callbacks):
        """A late marker must describe cards abandoned by this actual leave."""
        space = ActionSpace.from_response(run.state)
        rewards = run.state["autospire"].get("rewards", [])
        cards = [reward for reward in rewards if reward.get("kind") == "card"]
        run.check(all(reward.get("enabled") and any(
            (operation, reward["ref"]) in space.commands for operation in ("take_reward", "skip_reward")
        ) for reward in cards), "reward navigation has unavailable skipped card")
        run.check(len(cards) == len(callbacks), "reward navigation skip callback count mismatch")
        offers = self._skip_source_offers(run, callbacks)
        signatures = [self._skip_offer_signature(run, offer) for offer in offers.values()]
        native = self._native_skip_offers(run)
        if any(signature is not None for signature in signatures):
            run.check(all(signature is not None for signature in signatures)
                      and all(card["ref"] in native for card in cards)
                      and Counter(signatures) == Counter(native[card["ref"]] for card in cards),
                      "reward navigation skipped card offer signature mismatch")
        return {"skipped_rewards": [candidate_key(card, rewards, "kind", "model_id")
                                    for card in cards], "skip_decision_ids": list(offers)}

    def _native_skip_offers(self, run):
        return {offer["ref"]: tuple((card["kind"], card["upgrade"]) for card in offer["cards"])
                for offer in run.state.get("replay_evidence", {}).get("reward_offers", [])}

    def _skip_offer_signature(self, run, offer):
        return (tuple(EventRewardWindow.offer_signature(offer, run.check))
                if "options" in offer else None)

    def _skip_source_offers(self, run, callbacks):
        offers = {}
        for callback in callbacks:
            row = self.logs[callback.source_index]
            decision = row.get("decision_id")
            run.check(decision is not None and decision not in offers,
                      "duplicate or missing reward skip decision")
            offer = None
            offer_index = None
            for prior in range(callback.source_index - 1, -1, -1):
                candidate = self.logs[prior]
                if candidate.get("t") in {"room", "header", "act", "replay_resume", "gap"}:
                    break
                if (candidate.get("t") == "decision"
                        and candidate.get("decision_id") == decision):
                    offer = candidate
                    offer_index = prior
                    break
            run.check(offer is not None and offer.get("decision_type") == "card_reward"
                      and offer.get("decline_available", True) is True
                      and all(offer.get(key, row.get(key)) == row.get(key)
                              for key in ("act", "floor")),
                      "reward skip callback offer mismatch")
            run.check(not any(
                earlier.get("decision_id") == decision
                and (earlier.get("t") == "outcome" or earlier.get("t") == "acquire")
                for earlier in self.logs[offer_index + 1:callback.source_index]
            ), "reward skip callback repeats completed reward")
            run.check(offer_index <= callback.submit_before, "reward skip offer follows native submission")
            offers[decision] = offer
        return offers

    def _reward_skip(self, run, plan):
        run.check(run.state["decision"] == "reward_screen", "reward skip outside reward screen")
        if plan.parameters["mode"] == "exit":
            yield InputCommand(("leave_rewards",))
            run.check(run.state["decision"] in {"map_select", "event_choice", "game_over"},
                      "reward skip navigation incomplete")
            return
        space = ActionSpace.from_response(run.state)
        offers = self._skip_source_offers(run, [plan])
        signature = self._skip_offer_signature(run, next(iter(offers.values())))
        native = self._native_skip_offers(run)
        rewards = run.state["autospire"].get("rewards", [])
        candidates = [reward for reward in rewards
                      if reward.get("kind") == "card" and reward.get("enabled")
                      and ("skip_reward", reward["ref"]) in space.commands]
        if signature is not None:
            candidates = [reward for reward in candidates if native.get(reward["ref"]) == signature]
        else:
            run.check(len(candidates) <= 1, "reward skip lacks source offer identity")
        if not candidates:
            run.check(("leave_rewards",) in space.commands
                      and all(reward.get("kind") == "card" for reward in rewards),
                      "recorded card reward skip has no legal native reward")
            # All-card decline is usable only with a complete source group;
            # execute applies the shared leave proof before native submission.
            yield InputCommand(("leave_rewards",))
            run.check(all(
                reward.get("ref") not in {item["ref"] for item in rewards}
                for reward in run.state["autospire"].get("rewards", [])
            ), "recorded reward skip did not remove declined reward set")
            return
        chosen = choose_input(
            run, "skip_reward", candidates,
            key=lambda reward: candidate_key(reward, rewards, "kind", "model_id"),
            message="ambiguous skipped card reward",
        )
        yield InputCommand(("skip_reward", chosen["ref"]))
        remaining = run.state["autospire"].get("rewards", [])
        def contents(items):
            return {reward["ref"]: {key: value for key, value in reward.items() if key != "index"}
                    for reward in items}
        run.check(run.state["decision"] == "reward_screen"
                  and contents(remaining) == contents(reward for reward in rewards if reward is not chosen),
                  "recorded card reward skip removal mismatch")

    def _room(self, run, coord):
        yield from self.leave_to_map(run)
        yield from run.map_input(coord)

    def leave_to_map(self, run):
        if run.state["decision"] == "reward_screen":
            yield InputCommand(("leave_rewards",), mechanical=True)
        if run.state["decision"] == "shop":
            space = ActionSpace.from_response(run.state)
            exits = [a for a in space.commands if a[0] == "leave_room"]
            run.check(len(exits) == 1, "ambiguous shop exit")
            yield InputCommand(exits[0], mechanical=True)
        if run.state["decision"] in {"event_choice", "rest_site"}:
            space = ActionSpace.from_response(run.state)
            run.check(len(space.commands) == 1, "ambiguous proceed")
            yield InputCommand(next(iter(space.commands)), mechanical=True)

    def _rest(self, run, plan):
        if plan.parameters["legacy"]:
            self.legacy_heal_before = {
                "player": deepcopy(run.state["player"]),
                "replay_evidence": deepcopy(run.state.get("replay_evidence", {})),
            }
        yield from run.start_rest_option(
            plan.parameters["option"],
            legacy=plan.parameters["legacy"],
            selection_count=plan.parameters["selection_count"],
        )
        if (
            plan.parameters["option"] == "heal"
            and not plan.parameters["legacy"]
            and plan.submit_before != plan.source_index
        ):
            run.checks["rest_before_effects"] += 1

    def _relic(self, run, plan):
        options = run.e.get("options", [])
        run.check(
            len(options) == run.e.get("n_presented") == run.e.get("n_selectable") == 1
            and options[0].get("option_kind") == "relic"
            and options[0].get("presented") is True
            and options[0].get("selectable") is True,
            "invalid relic reward offer",
        )
        native = run.state["autospire"]["rewards"]
        legal = ActionSpace.from_response(run.state).commands
        matches = [
            r
            for r in native
            if r["kind"] == "relic"
            and r["model_id"] == "RELIC." + options[0]["option_id"]
            and ("take_reward", r["ref"]) in legal
            and ("reward_index" not in run.e or r.get("index") == run.e["reward_index"])
        ]
        chosen = choose_input(
            run,
            "take_reward",
            matches,
            key=lambda item: candidate_key(item, native, "kind", "model_id", "amount"),
            message="relic reward offer mismatch",
            slot="reward",
        )
        completion = self.logs[plan.completion_index]["s"]
        run.check(completion not in run.started_rewards, "duplicate reward start")
        run.started_rewards[completion] = chosen
        yield InputCommand(("take_reward", chosen["ref"]))
        run.checks["early_relic_reward"] += 1

    def _removal_service(self, run):
        choices = [
            c for c in run.state["autospire"].get("choices", []) if c["action"] == "remove_card"
        ]
        run.check(len(choices) == 1, "missing shop removal service")
        run.resources.removal_cost = choices[0]["price"]
        if run.resources.gold_ledger is not None:
            run.resources.gold_removal_service = run.resources.bind_gold_removal_service(
                run, run.index, run.resources.removal_cost
            )
        yield InputCommand(("remove_card", choices[0]["ref"]))

    def _punch_dagger(self, run):
        run.check(run.resources.pending_shop_relic is None, "PUNCH_DAGGER purchase already pending")
        run.resources.pending_shop_relic = PunchDaggerPurchase(
            run.logs,
            run.index,
            run.state,
            run.current_room,
            run.resources.source_shop,
            run.resources.source_shop_room_sequence,
        )
        yield InputCommand(
            ("buy_relic", run.resources.pending_shop_relic.choice_ref),
            action_origin="native_punch_dagger_purchase_before_recorded_effect",
        )
        run.resources.pending_shop_relic.observe_purchase(run.state)
        space = ActionSpace.from_response(run.state)
        run.check(space.selection is not None, "PUNCH_DAGGER missing native selection surface")
        deck_pick_indices(
            run.resources.pending_shop_relic.trace[2],
            run.resources.pending_shop_relic.trace[1],
            space.selection.candidates,
            run.state["autospire"]["cards"],
        )
        run.checks["native_shop_relic_before_effect"] += 1

    def _potion_discard(self, run):
        candidates = [
            p for p in run.state["autospire"]["potions"] if p["kind"] == "POTION." + run.e["id"]
        ]
        before = run.resources.expected_potions[run.e["id"]]
        run.check(before > 0, "unexpected potion discard")
        if len(candidates) == before:
            native = run.state["autospire"]["potions"]
            legal = ActionSpace.from_response(run.state).commands
            matches = [
                p
                for p in candidates
                if ("discard_potion", p["ref"]) in legal
                and ("potion_index" not in run.e or p.get("index") == run.e["potion_index"])
            ]
            chosen = choose_input(
                run,
                "discard_potion",
                matches,
                key=lambda item: candidate_key(item, native, "kind", "target_type", "usage"),
                message="ambiguous potion discard",
                slot="potion",
            )
            space = (
                EventPotionSpace.prepare(
                    run.event_choice,
                    chosen,
                    state=run.state,
                    event=run.e,
                    sequence=run.seq,
                    logs=run.logs,
                    index=run.index,
                    expected_potions=run.resources.expected_potions,
                    check=run.check,
                )
                if run.event_reward_scope() and run.state["decision"] == "reward_screen"
                else None
            )
            yield InputCommand(
                ("discard_potion", chosen["ref"]),
                event_reward_continuation=space is not None,
            )
            if space is not None:
                run.check(
                    run.event_reward_scope() and run.state["decision"] == "reward_screen",
                    "event potion space changed room phase",
                )
                proof = space.after_discard(run.state, run.check)
                run.event_choice.rewards.pending_potion_space = proof
                run.recovered_event_potion_spaces.append(proof)
                run.checks["v6_event_potion_space"] += 1
        else:
            run.check(len(candidates) == before - 1, "potion removal effect mismatch")
            run.checks["potion_removal_effect"] += 1
        run.resources.expected_potions[run.e["id"]] -= 1
