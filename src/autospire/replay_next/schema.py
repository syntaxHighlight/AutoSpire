"""Portable IR structure; native legality and source truth are separate checks."""

from typing import Any

from jsonschema import Draft202012Validator  # type: ignore[import-untyped]

from autospire.game.automatic import AUTOMATIC_POLICY_VERSION, STOPS

FORMAT = "autospire-replay-ir-v4"


def object_schema(properties: dict[str, Any]) -> dict[str, Any]:
    return dict(type="object", properties=properties, required=list(properties),
                additionalProperties=False)


TEXT = {"type": "string", "minLength": 1}
INTEGER = {"type": "integer", "minimum": 0}
HASH = {"type": "string", "pattern": "^[a-f0-9]{64}$"}
LOCATION = object_schema({"index": INTEGER, "sequence": INTEGER, "attempt": INTEGER})
AUTOMATIC = object_schema({
    "at": LOCATION, "source": {"enum": ["event_proceed", "unique_action"]},
    "policy": {"type": "integer", "const": AUTOMATIC_POLICY_VERSION},
    "action": {"enum": ["choose_option", "select_map_node", "leave_rewards"]},
    "args": {"type": "object"},
    "decision": {"enum": ["event_choice", "map_select", "reward_screen"]},
    "guard": HASH, "boundary": HASH,
    "executed": {"const": True}, "completed": {"type": "boolean"},
    "stop": {"enum": sorted(STOPS)},
})
AUTOMATIC['oneOf'] = [
    {'properties': dict(action={'const': action}, args=args, decision={'const': decision})}
    for action, args, decision in [
        ('choose_option', object_schema({'option_index': INTEGER}), 'event_choice'),
        ('select_map_node', object_schema({'col': INTEGER, 'row': INTEGER}), 'map_select'),
        ('leave_rewards', object_schema({}), 'reward_screen'),
    ]
]
AUTOMATIC['allOf'] = [dict(
    **{'if': {'properties': {'source': {'const': 'event_proceed'}}}},
    then={'properties': {'action': {'const': 'choose_option'}}})]
AUTOMATICS = {"type": "array", "minItems": 1, "items": AUTOMATIC}
ACTION = object_schema({
    "op": {"const": "action"}, "at": LOCATION, "action": TEXT,
    "args": {"type": "object", "additionalProperties": {"type": ["integer", "string"]}},
    "decision": TEXT, "guard": HASH,
    "canonical": {"type": "boolean"},
})
ACTION["properties"]["automatic"] = AUTOMATICS
ADVANCE = object_schema({"op": {"const": "advance"}, "at": LOCATION,
                         "automatic": AUTOMATICS})
CHECKPOINT = object_schema({
    "op": {"const": "checkpoint"}, "at": LOCATION,
    "boundary": {"enum": ["combat", "room", "terminal"]},
    "expected": {"type": "object", "minProperties": 1},
    "evidence": {"type": "object", "additionalProperties": LOCATION},
    "uncompared": {"type": "array", "items": TEXT},
})
ROOM = object_schema({"act": INTEGER, "floor": INTEGER, "kind": TEXT,
                      "depth": {"const": 1}, "coord": object_schema({"col": INTEGER, "row": INTEGER})})
CAPTURE = object_schema({"op": {"const": "capture"}, "at": LOCATION, "name": TEXT,
                         "mode": {"enum": ["room", "reward", "event"]}, "room": ROOM})
RESTORE = object_schema({"op": {"const": "restore"}, "at": LOCATION, "name": TEXT,
                         "room": ROOM, "saved": {"type": "object", "properties": {
                             "hp": INTEGER, "max_hp": INTEGER, "gold": INTEGER,
                             "relics": {"type": "array", "items": TEXT},
                             "deck": {"type": "array", "items": {"type": "array"}},
                         }, "additionalProperties": False},
                         "saved_evidence": {"type": "object", "additionalProperties": LOCATION}})
SCHEMA = object_schema({
    "format": {"const": FORMAT},
    "automatic_policy": {"type": "integer", "const": AUTOMATIC_POLICY_VERSION},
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
                     "items": {"oneOf": [ACTION, ADVANCE, CHECKPOINT, CAPTURE, RESTORE]}},
    "end": object_schema({"kind": {"enum": ["prefix", "victory", "death", "recording_exit"]},
                          "at": LOCATION, "reason": TEXT}),
})
Draft202012Validator.check_schema(SCHEMA)
VALIDATOR = Draft202012Validator(SCHEMA)


def validate_program(program: dict[str, Any]) -> None:
    if program.get("format") != FORMAT:
        raise ValueError("unsupported replay IR version; v4 required")
    if (type(program.get("automatic_policy")) is not int
            or program.get("automatic_policy") != AUTOMATIC_POLICY_VERSION):
        raise ValueError("unsupported automatic policy version")
    VALIDATOR.validate(program)
    source, start = program["source"], program["start"]
    if not (start["replay_reconstruction"] or start["replay_reward_checkpoints"]):
        raise ValueError("a native checkpoint mode is required")
    if (source["character"].lower(), source["ascension"], source["seed"]) != (
        start["character"].lower(), start["ascension"], start["seed"]
    ):
        raise ValueError("IR source and startup identity disagree")
    last = program["instructions"][-1]
    if last["op"] != "checkpoint" or last["at"] != program["end"]["at"]:
        raise ValueError("IR must end at its declared source checkpoint")
    bookmarks: dict[str, Any] = {}
    captured: set[str] = set()
    attempt = 0
    for order, instruction in enumerate(program["instructions"]):
        if instruction["op"] == "capture":
            if instruction["name"] in captured:
                raise ValueError("duplicate logical bookmark")
            captured.add(instruction['name'])
            bookmarks[instruction["name"]] = (instruction["room"], order)
        elif instruction["op"] == "restore":
            if instruction["saved"].keys() != instruction["saved_evidence"].keys():
                raise ValueError("every saved expectation requires source evidence")
            bookmark = bookmarks.get(instruction["name"])
            if bookmark is None or bookmark[0] != instruction["room"]:
                raise ValueError("missing or wrong logical bookmark")
            bookmarks = {name: point for name, point in bookmarks.items() if point[1] <= bookmark[1]}
            attempt += 1
        if instruction["at"]["attempt"] != attempt:
            raise ValueError("cross-attempt instruction")
        if (instruction['op'] == 'advance'
                and instruction['at'] != instruction['automatic'][0]['at']):
            raise ValueError("automatic instruction must start at its source receipt")
        previous_index = instruction["at"]["index"]
        for automatic in instruction.get("automatic", []):
            if (automatic["at"]["attempt"] != attempt
                    or automatic["at"]["index"] < previous_index):
                raise ValueError("cross-attempt or unordered automatic receipt")
            if not automatic['completed'] and automatic['stop'] != 'pending':
                raise ValueError("incomplete automatic receipt requires pending boundary")
            previous_index = automatic["at"]["index"]
        if instruction["op"] == "checkpoint":
            if instruction["expected"].keys() != instruction["evidence"].keys():
                raise ValueError("every expected field requires source evidence")
            if not {"act", "floor", "decision"} <= instruction["expected"].keys():
                raise ValueError("source checkpoint requires a located native phase")
            if any(at["index"] > instruction["at"]["index"]
                   for at in instruction["evidence"].values()):
                raise ValueError("checkpoint evidence exceeds its source coverage")
