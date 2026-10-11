"""Portable IR structure; native legality and source truth are separate checks."""

from typing import Any

from jsonschema import Draft202012Validator  # type: ignore[import-untyped]

FORMAT = "autospire-replay-ir-v1"


def object_schema(properties: dict[str, Any]) -> dict[str, Any]:
    return dict(type="object", properties=properties, required=list(properties),
                additionalProperties=False)


TEXT = {"type": "string", "minLength": 1}
INTEGER = {"type": "integer", "minimum": 0}
HASH = {"type": "string", "pattern": "^[a-f0-9]{64}$"}
LOCATION = object_schema({"index": INTEGER, "sequence": INTEGER, "attempt": INTEGER})
ACTION = object_schema({
    "op": {"const": "action"}, "at": LOCATION, "action": TEXT,
    "args": {"type": "object", "additionalProperties": {"type": ["integer", "string"]}},
    "decision": TEXT, "guard": HASH,
    "canonical": {"type": "boolean"},
})
CHECKPOINT = object_schema({
    "op": {"const": "checkpoint"}, "at": LOCATION,
    "boundary": {"enum": ["combat", "room", "terminal"]},
    "expected": {"type": "object", "minProperties": 1},
    "evidence": {"type": "object", "additionalProperties": LOCATION},
    "uncompared": {"type": "array", "items": TEXT},
})
ROOM = object_schema({"act": INTEGER, "floor": INTEGER, "kind": TEXT})
CAPTURE = object_schema({"op": {"const": "capture"}, "at": LOCATION, "name": TEXT,
                         "mode": {"enum": ["room", "reward"]}, "room": ROOM})
RESTORE = object_schema({"op": {"const": "restore"}, "at": LOCATION, "name": TEXT,
                         "room": ROOM})
SCHEMA = object_schema({
    "format": {"const": FORMAT},
    "source": object_schema({
        "id": TEXT, "sha256": HASH, "version": {"const": 7},
        "environment": {"const": "declared_unmodified"},
        "character": TEXT, "ascension": INTEGER, "seed": TEXT,
        "player": {"type": ["string", "null"]}, "win_label": {"type": ["integer", "null"]},
    }),
    "start": object_schema({
        "cmd": {"const": "start_run"}, "character": TEXT, "seed": TEXT,
        "ascension": {"type": "integer", "minimum": 0, "maximum": 10},
        "first_act": TEXT, "unlock_profile": {"const": "all"},
        "replay_evidence": {"const": True}, "replay_checkpoints": {"const": True},
        "replay_reconstruction": {"type": "boolean"},
        "replay_reward_checkpoints": {"type": "boolean"},
    }),
    "instructions": {"type": "array", "minItems": 1,
                     "items": {"oneOf": [ACTION, CHECKPOINT, CAPTURE, RESTORE]}},
    "end": object_schema({"kind": {"enum": ["prefix", "victory", "death", "recording_exit"]},
                          "at": LOCATION, "reason": TEXT}),
})
Draft202012Validator.check_schema(SCHEMA)
VALIDATOR = Draft202012Validator(SCHEMA)


def validate_program(program: dict[str, Any]) -> None:
    VALIDATOR.validate(program)
    source, start = program["source"], program["start"]
    if start["replay_reconstruction"] == start["replay_reward_checkpoints"]:
        raise ValueError("exactly one native checkpoint mode is required")
    if (source["character"].lower(), source["ascension"], source["seed"]) != (
        start["character"].lower(), start["ascension"], start["seed"]
    ):
        raise ValueError("IR source and startup identity disagree")
    last = program["instructions"][-1]
    if last["op"] != "checkpoint" or last["at"] != program["end"]["at"]:
        raise ValueError("IR must end at its declared source checkpoint")
    bookmarks: dict[str, Any] = {}
    attempt = 0
    for instruction in program["instructions"]:
        if instruction["op"] == "capture":
            if instruction["name"] in bookmarks:
                raise ValueError("duplicate logical bookmark")
            bookmarks[instruction["name"]] = instruction["room"]
        elif instruction["op"] == "restore":
            if bookmarks.get(instruction["name"]) != instruction["room"]:
                raise ValueError("missing or wrong logical bookmark")
            attempt += 1
        if instruction["at"]["attempt"] != attempt:
            raise ValueError("cross-attempt instruction")
        if instruction["op"] == "checkpoint":
            if instruction["expected"].keys() != instruction["evidence"].keys():
                raise ValueError("every expected field requires source evidence")
            if not {"act", "floor", "decision"} <= instruction["expected"].keys():
                raise ValueError("source checkpoint requires a located native phase")
            if any(at["index"] > instruction["at"]["index"]
                   for at in instruction["evidence"].values()):
                raise ValueError("checkpoint evidence exceeds its source coverage")
