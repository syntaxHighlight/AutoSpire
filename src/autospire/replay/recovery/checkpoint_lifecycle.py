"""One owned pre-room capture and restore lifecycle shared by recovery strategies.

The immutable entry context freezes source location/deck/opening assertions.
This owner exclusively holds capture, sealed labels, client, actual input and
attempt/epoch state; native or validation failure consumes the restore attempt.
"""

import json
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Callable, cast

from autospire.game.actions import ActionSpace


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError("in-process checkpoint: " + message)


def frozen(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


@dataclass(frozen=True, slots=True)
class InProcessEpoch:
    header_json: str
    resources_json: str
    state_json: str
    resume_source_sequence: int
    start_source_sequence: int
    coordinate: str


@dataclass(frozen=True, slots=True)
class PreRoomEntryContext:
    rows_json: str
    original_room_json: str
    room_json: str
    opening_json: str
    target_json: str
    original_deck_json: str
    epoch_header_json: str
    entry_input_sequence: int
    resume_sequence: int
    build_sha256: str
    raw_sha256: str

    @property
    def rows(self) -> list[dict[str, Any]]:
        return json.loads(self.rows_json)

    @property
    def indices(self) -> dict[int, int]:
        return {r["s"]: i for i, r in enumerate(self.rows)}

    @property
    def original_room(self) -> dict[str, Any]:
        return json.loads(self.original_room_json)

    @property
    def room(self) -> dict[str, Any]:
        return json.loads(self.room_json)

    @property
    def opening(self) -> dict[str, Any]:
        return json.loads(self.opening_json)

    @property
    def target(self) -> dict[str, Any]:
        return json.loads(self.target_json)

    @property
    def original_deck(self) -> list[dict[str, Any]]:
        return json.loads(self.original_deck_json)

    @property
    def epoch_header(self) -> dict[str, Any]:
        return json.loads(self.epoch_header_json)


class PreRoomLifecycle:
    def __init__(
        self, context: PreRoomEntryContext, *,
        validate_source_save: Callable[[dict[str, Any]], None],
        validate_permanent_bindings: Callable[[dict[str, Any], dict[int, str], dict[int, str]], None],
        validate_restored_boundary: Callable[[dict[str, Any], dict[str, Any]], None],
        client: Any = None,
    ):
        self.context = context
        self._validate_source_save = validate_source_save
        self._validate_permanent_bindings = validate_permanent_bindings
        self._validate_restored_boundary = validate_restored_boundary
        self.capture: dict[str, Any] | None = None
        self.entry_json: str | None = None
        self.noncombat_json: str | None = None
        self.client = client
        self.loads: list[dict[str, Any]] = []
        self.epoch: InProcessEpoch | None = None
        self.last_input: dict[str, Any] | None = None

    def is_entry_map_input(self, sequence: int, command: dict[str, Any]) -> bool:
        # One source row can require several native actions, such as leaving
        # rewards before selecting the map node. Only the actual map action
        # produces the pre-room save that this owner may capture.
        return (self.capture is None and sequence == self.context.entry_input_sequence
                and command.get("action") == "select_map_node")


    def record_input(self, sequence: int, tokens: tuple[str, ...], before: dict[str, Any], after: dict[str, Any]) -> None:
        if self.capture is not None:
            require(self.context.original_room["s"] < sequence < self.context.target["s"] and self.epoch is None,
                    "old input crossed reload boundary")
            space = ActionSpace.from_response(before)
            command = space.command(tokens, revision=space.revision)
            self.last_input = {"sequence": sequence, "tokens": tuple(tokens), "command": command,
                               "before_json": frozen(before), "after_json": frozen(after)}
            return
        if sequence != self.context.entry_input_sequence:
            return
        command = ActionSpace.from_response(before).command(tokens, revision=before["autospire"]["revision"])
        if not self.is_entry_map_input(sequence, command):
            return
        col, row = map(int, self.context.original_room["coord"].split(","))
        require(command == {"cmd": "action", "action": "select_map_node", "args": {"col": col, "row": row}}, "entry is not actual map input")
        ev = after.get("replay_evidence", {})
        cap = ev.get("checkpoint")
        require(type(ev.get("checkpoint_version")) is int and ev["checkpoint_version"] == 2
                and isinstance(cap, dict) and cap.get("stage") == "pre_room", "missing v2 pre_room capture")
        require(all(type(cap.get(k)) is int and cap[k] > 0 for k in
                ("epoch", "save_generation", "capture_action_ordinal", "schema_version", "act", "floor", "act_floor",
                 "entry_act", "entry_floor", "entry_act_floor", "entry_room_depth"))
                and cap["schema_version"] == 20 and cap["entry_floor"] == cap["floor"] + 1
                and cap["entry_act"] == cap["act"] and cap["entry_act_floor"] == cap["act_floor"] == row + 1,
                "unsupported capture schema/location counters")
        require(all(isinstance(cap.get(k), str) and len(cap[k]) == 64 and
                all(c in "0123456789abcdef" for c in cap[k]) for k in ("build_sha256", "save_sha256"))
                and isinstance(cap.get("id"), str) and bool(cap["id"]), "invalid capture identity")
        require(type(cap.get("epoch")) is int and cap["epoch"] >= 1 and cap["epoch"] == ev.get("checkpoint_epoch")
                and cap.get("save_generation") == ev.get("checkpoint_save_generation"), "capture epoch or generation mismatch")
        require(cap.get("build_sha256") == self.context.build_sha256 and cap.get("coord") == {"col": col, "row": row}
                and cap.get("entry_room_kind") == "ENCOUNTER." + self.context.room["id"]
                and cap.get("entry_act") == self.context.room["act"] and cap.get("entry_floor") == self.context.room["floor"]
                and cap.get("entry_room_depth") == 1 and cap.get("point_type") in {"Monster", "Elite", "Boss"}, "capture source domain mismatch")
        old = before.get("replay_evidence", {}).get("checkpoint")
        require(old is None or cap.get("id") != old.get("id"), "entry reused prior save")
        saved = cap["saved_projection"]
        require(saved.get("schema_version") == 20 and saved.get("pre_finished_room") is None
                and saved.get("visited_map_coords", [])[-1] == cap["coord"]
                and len(saved.get("players", [])) == 1, "unsupported saved room")
        player = saved["players"][0]
        require(player.get("character_id") == "CHARACTER." + self.context.rows[0]["character"]
                and saved.get("ascension") == self.context.rows[0]["ascension"]
                and saved.get("rng", {}).get("seed") == self.context.rows[0]["seed"], "saved source run differs")
        self._validate_source_save(cap)
        self.capture = deepcopy(cap)
        self.entry_json = frozen(after)


    def enter(self, state: dict[str, Any], noncombat: list[dict[str, Any]], bindings: dict[int, str],
              ordered_bindings: dict[int, str], client: Any, *, source_deck: list[dict[str, Any]],
              source_deck_sequence: int) -> None:
        if self.capture is None or self.noncombat_json is not None:
            return
        require(frozen(state) == self.entry_json, "entry frame changed before sealing provisional labels")
        require(type(source_deck_sequence) is int and source_deck_sequence in self.context.indices
                and source_deck_sequence < self.context.original_room["s"], "source deck is not before entry")
        snapshot = self.context.rows[self.context.indices[source_deck_sequence]]
        require(snapshot.get("t") in {"deck", "header"} and frozen(source_deck) ==
                frozen(snapshot.get("cards") if snapshot["t"] == "deck" else snapshot.get("starting_deck")),
                "source deck snapshot is not owned")
        require(frozen(source_deck) == frozen(self.context.original_deck), "remap differs from prior active source deck")
        self._validate_permanent_bindings(state, bindings, ordered_bindings)
        require(all(label["sequence"] <= self.context.original_room["s"] for label in noncombat), "provisional labels follow entry")
        require(self.client is None or client is self.client, "entry client differs from owned handoff")
        self.noncombat_json = frozen(noncombat)
        self.client = client


    def restore(self, client: Any, state: dict[str, Any], *, noncombat: list[dict[str, Any]],
                discarded_pending: int, windows_idle: bool,
                abandoned_tail: tuple[str, str] | None = None) -> InProcessEpoch:
        require(self.capture is not None and self.noncombat_json is not None and client is self.client
                and not self.loads and self.epoch is None, "restore lacks owned unused entry")
        assert self.capture is not None and self.entry_json is not None
        require(windows_idle and frozen(noncombat) == self.noncombat_json, "old source obligations or provisional labels changed")
        cap = self.capture
        require(state["replay_evidence"].get("checkpoint") == cap and state["replay_evidence"].get("checkpoint_epoch") == cap["epoch"], "entry save stale")
        self.loads.append({"source_sequence": self.context.target["s"], "checkpoint_id": cap["id"], "expected_epoch": cap["epoch"],
                           "discarded_pending_samples": discarded_pending, "status": "attempted"})
        if abandoned_tail is not None:
            require(abandoned_tail[0] == frozen(state), "abandoned tail state changed")
            self.loads[-1]["abandoned_tail"] = json.loads(abandoned_tail[1])
        after = client.restore_replay_checkpoint(cap["id"], expected_epoch=cap["epoch"])
        ev = after["replay_evidence"]
        receipt = ev["restored_checkpoint"]
        require(ev.get("checkpoint_version") == 2 and ev.get("checkpoint") is None
                and receipt.get("id") == cap["id"] and receipt.get("save_sha256") == cap["save_sha256"]
                and receipt.get("saved_projection") == cap["saved_projection"] and receipt.get("stage") == "pre_room"
                and receipt.get("old_epoch") == cap["epoch"] and receipt.get("epoch") == ev.get("checkpoint_epoch") == cap["epoch"] + 1
                and receipt.get("native_reload_count") == cap["saved_projection"].get("num_reloads", 0) + 1, "own restore receipt mismatch")
        opening = ev["opening_rng"]
        require(after.get("decision") == "combat_play" and after.get("round") == 1
                and opening.get("stage") == "before_combat_start_prefix" and opening.get("capture_count") == 1
                and opening.get("error") is None and opening.get("rng_state") == self.context.opening["rng_state"]
                and opening.get("room_kind") == cap["entry_room_kind"] and opening.get("act") == self.context.room["act"]
                and opening.get("floor") == self.context.room["floor"], "restored opening RNG/domain differs")
        keys = ("energy_player_ref", "energy_combat_ref", "energy_pcs_ref", "potion_use_run_ref", "potion_use_owner_ref")
        require(all(isinstance(ev.get(k), str) and ev[k] for k in keys) and
                {ev[k] for k in keys}.isdisjoint(state["replay_evidence"].get(k) for k in keys), "old epoch domain reused")
        entry = json.loads(self.entry_json)
        # The receipt above verifies the pre-room save. This response is after
        # room-entry and combat-start effects, so compare the same phase.
        opening_resources = {k: entry["player"][k] for k in ("hp", "max_hp", "gold")}
        restored_resources = {k: after["player"][k] for k in opening_resources}
        require(restored_resources == opening_resources,
                f"restored opening resources differ: original={opening_resources}, restored={restored_resources}")
        require(frozen({k: v for k, v in entry.items() if k not in {"autospire", "replay_evidence"}}) ==
                frozen({k: v for k, v in after.items() if k not in {"autospire", "replay_evidence"}}),
                "restored public opening differs")
        from autospire.replay.recovery.checkpoint_execution import sample_projection
        checked_projection = cast(Callable[..., str], sample_projection)
        def projection(frame: dict[str, Any]) -> str:
            command = next(iter(ActionSpace.from_response(frame).commands))
            return checked_projection([{"sequence": self.context.opening["s"], "observation": frame, "action": list(command)}],
                                     ascension=self.context.rows[0]["ascension"])
        require(projection(entry) == projection(after), "restored model/legal opening differs")
        self._validate_restored_boundary(state, after)
        header = self.context.epoch_header
        player = cap["saved_projection"]["players"][0]
        epoch = InProcessEpoch(frozen(header), frozen(player), frozen(after), self.context.resume_sequence, self.context.room["s"], self.context.room["coord"])
        self.epoch = epoch
        self.loads[-1].update(status="validated_opening", new_epoch=ev["checkpoint_epoch"], preserved_noncombat=len(noncombat))
        return epoch


    def audit(self) -> dict[str, Any]:
        return {"enabled": True, "source_sha256": self.context.raw_sha256, "executed_reloads": deepcopy(self.loads),
                "permanent_combat_origin_relation_verified": False}
