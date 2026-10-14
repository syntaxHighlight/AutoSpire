"""One execution path for compilation and fresh-process playback; no source reader."""

import hashlib
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from autospire.game.actions import ActionSpace
from autospire.game.automatic import AUTOMATIC_POLICY_VERSION, advance, automatic_command
from autospire.game.engine import EngineClient, EngineError
from autospire.replay_next.projection import boundary_projection, sample_projection
from autospire.replay_next.schema import validate_program


class ReplayError(ValueError):
    """Strict playback failure with the last completely executed checkpoint."""

    def __init__(self, cause: Exception, verified_instructions: int, at: dict[str, Any]) -> None:
        super().__init__(str(cause))
        self.verified_instructions = verified_instructions
        self.at = at


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def visible(frame: dict[str, Any]) -> dict[str, Any]:
    """The authoritative public wire state excludes all reconstruction evidence."""
    extension = deepcopy(frame["autospire"])
    return {**extension["state"], "autospire": extension}


def action_guard(frame: dict[str, Any], command: dict[str, Any], ascension: int) -> str:
    space = ActionSpace.from_response(frame)
    tokens = space.tokens(command, revision=space.revision)
    # Reuse the existing pure graph projection: it preserves relations, handles
    # unordered draw piles, and replaces refs using physical decision positions.
    observation = visible(frame)
    return sample_projection([{"sequence": 0, "observation": observation,
                               "action": list(tokens)}], ascension=ascension)


def boundary_facts(frame: dict[str, Any]) -> dict[str, Any]:
    extension = frame["autospire"]
    return {
        "hp": frame["player"]["hp"], "max_hp": frame["player"]["max_hp"],
        "gold": frame["player"]["gold"], "act": frame["context"]["act"],
        "floor": frame["context"]["floor"], "decision": frame["decision"],
        "victory": frame.get("victory"),
        "combat_result": ("victory" if frame.get("victory") else "death")
        if frame["decision"] == "game_over" else (
            "victory" if frame["decision"] in {"reward_screen", "map_select"} else None),
        "deck": sorted((c["kind"], c["upgrade"],
                        (c.get("enchantment") or {}).get("kind", ""),
                        (c.get("enchantment") or {}).get("amount", 0))
                       for c in extension["cards"] if c["zone"] == "deck"),
        "relics": sorted(r["kind"] for r in extension["relics"]),
    }


def saved_facts(projection: dict[str, Any]) -> dict[str, Any]:
    """Compare source save telemetry at the save phase, before load-time effects."""
    player, = projection['players']
    return dict(hp=player['current_hp'], max_hp=player['max_hp'], gold=player['gold'],
                relics=sorted(r['id'] for r in player['relics']),
                deck=sorted((c['id'], c.get('current_upgrade_level', 0),
                             (c.get('enchantment') or {}).get('id', ''),
                             (c.get('enchantment') or {}).get('amount', 0)) for c in player['deck']))


class Executor:
    def __init__(self, engine: Path, start: dict[str, Any], *, timeout: float = 30,
                 retain_observations: bool = True) -> None:
        self.engine, self.timeout = engine, timeout
        self.start = deepcopy(start)
        self.client = EngineClient(engine, timeout=timeout, allow_replay_checkpoints=True,
                                   allow_replay_reconstruction=True)
        try:
            # Retain compatibility with older reward-only native startup commands.
            command = {k: v for k, v in start.items() if k != "replay_reconstruction" or v}
            self.frame = self.client.request(command)
        except BaseException:
            self.client.close()
            raise
        self.ascension = start["ascension"]
        self.retain_observations = retain_observations
        self.reconstruction = start["replay_reconstruction"]
        self.records: list[dict[str, Any]] = []
        self.hashes: list[str] = []
        self.completed_combats = 0
        self.parent: int | None = None
        self.bookmarks: dict[str, dict[str, Any]] = {}
        self.continuity = 0
        self.failed_load = False
        self.failed_automatic = False

    def close(self) -> None:
        self.client.close()

    def available_automatic_command(self) -> dict[str, Any] | None:
        return automatic_command(self.frame)

    def _require_live(self) -> None:
        if self.failed_load:
            raise ValueError('native load failed; discard this executor')
        if self.failed_automatic:
            raise ValueError('native automatic operation failed; discard this executor')

    def action(self, action: str, args: dict[str, Any], at: dict[str, Any]) -> dict[str, Any]:
        command = dict(cmd="action", action=action, args=args)
        return dict(op="action", at=at, action=action, args=args,
                    decision=self.frame["decision"],
                    guard=action_guard(self.frame, command, self.ascension), canonical=True)

    def submit_action(self, action: str, args: dict[str, Any], at: dict[str, Any],
                      *, canonical: bool = True) -> dict[str, Any]:
        """Compile and immediately submit against the same current native frame."""
        self._require_live()
        instruction = self.action(action, args, at)
        instruction['canonical'] = canonical
        self._execute_action(instruction)
        return instruction

    def _execute_action(self, instruction: dict[str, Any]) -> None:
        # Only freshly constructed or independently checked instructions enter here.
        command = {k: instruction[k] for k in ('action', 'args')} | {'cmd': 'action'}
        decision = self.frame['decision']
        before = visible(self.frame) if self.retain_observations else None
        self.frame = self.client.request(command)
        order = len(self.records)
        parent = self.parent if decision in {'card_select', 'card_reward', 'bundle_select'} else None
        self.records.append(dict(kind='action', order=order, at=instruction['at'],
                                 parent=parent, command=command, continuity=self.continuity,
                                 canonical=instruction['canonical'], supervised=False,
                                 guard=instruction['guard']))
        if before is not None:
            self.records[-1]['observation'] = before
        if parent is None:
            self.parent = order
        base = {k: v for k, v in instruction.items() if k != 'automatic'}
        self.hashes.append(digest([base, instruction['guard']]))

    def submit_automatic(self, at: dict[str, Any], *, source: str = 'event_proceed'
                         ) -> dict[str, Any]:
        """Bind one source continuation to its actual native automatic receipt."""
        return self._advance(at, source=source)

    def _advance(self, at: dict[str, Any], expected: dict[str, Any] | None = None,
                 *, source: str = 'event_proceed'
                 ) -> dict[str, Any]:
        self._require_live()
        if source not in {'event_proceed', 'unique_action'}:
            raise ValueError('unsupported automatic source binding')
        command = self.available_automatic_command()
        if command is None:
            raise ValueError('source continuation is not eligible for automatic advance')
        if source == 'event_proceed' and command['action'] != 'choose_option':
            raise ValueError('event continuation requires its recorded event command')
        guard = action_guard(self.frame, command, self.ascension)
        before_binding = dict(at=at, source=source, policy=AUTOMATIC_POLICY_VERSION,
                              action=command['action'], args=command['args'],
                              decision=self.frame['decision'], guard=guard)
        if expected is not None and any(digest(expected.get(k)) != digest(v)
                                        for k, v in before_binding.items()):
            raise ValueError('automatic action semantic binding mismatch')
        result = advance(self.client, self.frame, max_steps=1)
        if len(result.steps) != 1:
            raise ValueError('automatic advance did not execute exactly one source continuation')
        step, = result.steps
        if step.command != command or not step.executed or step.before != self.frame:
            raise ValueError('automatic native receipt mismatch')
        boundary = boundary_projection(visible(step.after), ascension=self.ascension)
        if step.after != result.state:
            raise ValueError('automatic final boundary differs from step receipt')
        receipt = before_binding | dict(boundary=boundary, executed=step.executed,
                                        completed=step.completed, stop=result.stop)
        if expected is not None and digest(receipt) != digest(expected):
            raise ValueError('automatic execution receipt or boundary mismatch')
        self.frame = result.state
        order = len(self.records)
        record = dict(kind='automatic', order=order, at=at, parent=None,
                      command=command, continuity=self.continuity, supervised=False,
                      executed=step.executed, completed=step.completed, stop=result.stop)
        if self.retain_observations:
            record['observation'] = visible(step.before)
        self.records.append(record)
        # A complete automatic command is a parent even when its IR storage is
        # fused with the preceding action. Nested choices belong to this command.
        self.parent = order
        # Chronological receipt hashing is independent of its IR container. A
        # compiler may fuse only an uncommitted parent without rewriting history.
        self.hashes.append(digest([receipt, guard, boundary]))
        if not step.completed and self.frame['decision'] == 'game_over':
            self.failed_automatic = True
            self.client.close()
            raise ValueError('automatic terminal operation did not complete; discard this executor')
        return receipt

    def _capture_point(self, room: dict[str, Any], mode: str) -> dict[str, Any] | None:
        stages = {"room": "pre_room", "reward": "pre_finished_combat", "event": "pre_finished_event"}
        key = "reconstruction_checkpoint" if self.reconstruction else "checkpoint"
        cap = self.frame.get("replay_evidence", {}).get(key)
        if (mode not in stages or not isinstance(cap, dict)
                or not isinstance(cap.get("id"), str) or not cap["id"]
                or cap.get("epoch") != self.frame.get("replay_evidence", {}).get("checkpoint_epoch")
                or cap.get("stage") != stages[mode]
                or (cap.get("entry_act"), cap.get("entry_act_floor"), cap.get("entry_room_kind"))
                != (room["act"], room["floor"], room["kind"])
                or cap.get("coord") != room["coord"] or cap.get("entry_room_depth") != room["depth"]):
            return None
        return cap

    def can_capture(self, room: dict[str, Any], mode: str) -> bool:
        """Whether the current native frame offers this room and recovery stage."""
        return self._capture_point(room, mode) is not None

    def _capture(self, instruction: dict[str, Any]) -> None:
        room = instruction["room"]
        cap = self._capture_point(room, instruction["mode"])
        if cap is None:
            raise ValueError("native bookmark does not match source room")
        if instruction["name"] in self.bookmarks:
            raise ValueError("logical bookmark already captured")
        self.bookmarks[instruction["name"]] = dict(
            id=cap["id"], room=deepcopy(room), order=len(self.records), mode=instruction["mode"],
            save_sha256=cap["save_sha256"], build_sha256=cap["build_sha256"],
            generation=cap['save_generation'],
            saved=saved_facts(cap['saved_projection']),
            completed_combats=self.completed_combats)
        self.records.append(dict(kind="capture", order=len(self.records), at=instruction["at"],
                                 name=instruction["name"], room=room))
        self.hashes.append(digest(instruction))

    def _restore(self, instruction: dict[str, Any]) -> None:
        bookmark = self.bookmarks.get(instruction["name"])
        if (bookmark is None or bookmark.get("abandoned")
                or bookmark["room"] != instruction["room"]):
            raise ValueError("missing or wrong logical bookmark")
        epoch = self.frame["replay_evidence"]["checkpoint_epoch"]
        for key, expected in instruction['saved'].items():
            if digest(bookmark['saved'][key]) != digest(expected):
                raise ValueError('source saved checkpoint mismatch: ' + key)
        restore = (self.client.reload_reconstruction_checkpoint if self.reconstruction
                   else self.client.restore_replay_checkpoint)
        self.failed_load = True
        frame = restore(bookmark["id"], expected_epoch=epoch)
        if frame.get('type') == 'reconstruction_transfer':
            replacement = EngineClient(self.engine, timeout=self.timeout, allow_replay_checkpoints=True,
                                       allow_replay_reconstruction=True)
            try:
                replacement.request(self.start)
                frame = replacement.import_reconstruction_reload(frame['payload'])
            except BaseException:
                replacement.close()
                raise
            self.client.close()
            self.client = replacement
        receipt_key = "restored_reconstruction_checkpoint" if self.reconstruction else "restored_checkpoint"
        receipt = frame.get("replay_evidence", {}).get(receipt_key) or {}
        stage = {"room": "pre_room", "reward": "pre_finished_combat",
                 "event": "pre_finished_event"}[bookmark["mode"]]
        if (receipt.get("id") != bookmark["id"] or receipt.get("stage") != stage
                or receipt.get("save_sha256") != bookmark["save_sha256"]
                or receipt.get("build_sha256") != bookmark["build_sha256"]
                or receipt.get("old_epoch") != epoch or receipt.get("epoch") != epoch + 1):
            raise ValueError("native restore receipt mismatch")
        room = instruction["room"]
        if (frame["context"]["act"], frame["context"]["floor"]) != (
            room["act"], room["floor"]
        ):
            raise ValueError("restored room mismatch")
        if bookmark["mode"] == "reward" and frame["decision"] != "reward_screen":
            raise ValueError("restored reward checkpoint is not ready")
        if bookmark["mode"] == "event" and frame["decision"] != "map_select":
            raise ValueError("restored completed event is not finished")
        self.frame = frame
        self.failed_load = False
        for record in self.records[bookmark["order"]:]:
            record["abandoned"] = True
            if record["kind"] == "action":
                record["supervised"] = False
        for candidate in self.bookmarks.values():
            if candidate["order"] > bookmark["order"]:
                candidate["abandoned"] = True
        self.completed_combats = bookmark["completed_combats"]
        self.continuity += 1
        self.parent = None
        self.records.append(dict(kind="restore", order=len(self.records), at=instruction["at"],
                                 name=instruction["name"], continuity=self.continuity))
        self.hashes.append(digest(instruction))

    def execute(self, instruction: dict[str, Any]) -> None:
        self._require_live()
        if instruction["op"] == "action":
            command = {k: instruction[k] for k in ("action", "args")} | {"cmd": "action"}
            if self.frame["decision"] != instruction["decision"]:
                raise ValueError("action decision mismatch")
            guard = action_guard(self.frame, command, self.ascension)
            if guard != instruction["guard"]:
                raise ValueError("action semantic binding mismatch")
            self._execute_action(instruction)
            for receipt in instruction.get('automatic', []):
                self._advance(receipt['at'], receipt, source=receipt['source'])
        elif instruction['op'] == 'advance':
            for receipt in instruction['automatic']:
                self._advance(receipt['at'], receipt, source=receipt['source'])
        elif instruction["op"] == "checkpoint":
            facts = boundary_facts(self.frame)
            for key, expected in instruction["expected"].items():
                if key == "decision" and isinstance(expected, list) and facts[key] in expected:
                    continue
                if key not in facts or digest(facts[key]) != digest(expected):
                    raise ValueError(f"source checkpoint mismatch: {key}: "
                                     f"expected {expected!r}, actual {facts.get(key)!r}")
            if instruction["boundary"] == "combat":
                if self.frame["decision"] not in {"reward_screen", "map_select", "game_over"}:
                    raise ValueError("combat checkpoint still has pending combat/choice")
                self.completed_combats += 1
            self.records.append(dict(kind="checkpoint", order=len(self.records),
                                     at=instruction["at"], facts=facts,
                                     expected=instruction['expected'],
                                     uncompared=instruction['uncompared']))
            for record in self.records:
                if (record["kind"] == "action" and record["canonical"]
                        and not record.get("abandoned")):
                    record["supervised"] = True
            self.hashes.append(digest([instruction, facts]))
        elif instruction["op"] == "capture":
            self._capture(instruction)
        elif instruction["op"] == "restore":
            self._restore(instruction)
        else:
            raise ValueError("unsupported instruction")

    def summary(self) -> dict[str, Any]:
        scopes = [{k: r[k] for k in ("kind", "at", "parent", "supervised", "abandoned", "continuity")
                   if k in r} for r in self.records]
        return dict(digest=digest([self.hashes, scopes]), completed_combats=self.completed_combats,
                    actions=sum(r['kind'] in {'action', 'automatic'} for r in self.records),
                    external_actions=sum(r['kind'] == 'action' for r in self.records),
                    automatic_actions=sum(r['kind'] == 'automatic' for r in self.records))

    def result(self) -> dict[str, Any]:
        return dict(self.summary(), records=self.records)


def replay_program(program: dict[str, Any], engine: Path, *, timeout: float = 30,
                   retain_observations: bool = True) -> dict[str, Any]:
    validate_program(program)
    executor = Executor(engine, program["start"], timeout=timeout,
                        retain_observations=retain_observations)
    try:
        verified_instructions = 0
        for count, instruction in enumerate(program["instructions"], 1):
            try:
                executor.execute(instruction)
            except (ValueError, EngineError) as exc:
                raise ReplayError(exc, verified_instructions, instruction["at"]) from exc
            if instruction["op"] == "checkpoint":
                verified_instructions = count
        kind = program["end"]["kind"]
        if kind in {"victory", "death"} and (
            executor.frame["decision"] != "game_over"
            or executor.frame.get("victory") != (kind == "victory")
        ):
            raise ValueError("terminal claim does not match native outcome")
        return executor.result()
    finally:
        executor.close()
