"""Private decision inputs for an explicitly recorded local Critic profile."""

from __future__ import annotations

import os
from base64 import b64decode, b64encode
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING

from autospire import public_decision_pb as wire
from autospire.critic_inputs import CriticInputs
from autospire.identity import canonical_json, digest_bytes, is_content_id
from autospire.json_types import JSONObject, JSONValue, json_object, load_json
from autospire.recipes import RecipeError

if TYPE_CHECKING:
    from autospire.rollouts.recipe_collection import RecipeEpisode

_TYPE = "critic_profile_inputs"


@dataclass(frozen=True, slots=True)
class CriticReplay:
    move_vocabulary_id: str
    move_count: int
    runs: Mapping[str, tuple[wire.CriticInputs, ...]] = field(repr=False)


def _encode(inputs: CriticInputs) -> str:
    draw, moves, rooms = inputs.draw_order, inputs.enemy_moves, inputs.unknown_rooms
    normal, elite = inputs.normal_definition_indices, inputs.elite_definition_indices
    message = wire.CriticInputs(
        revision=inputs.revision,
        normal_definition_indices_u32=None if normal is None else normal.astype("<u4", copy=False).tobytes(),
        elite_definition_indices_u32=None if elite is None else elite.astype("<u4", copy=False).tobytes(),
        draw_order=None if draw is None else wire.CriticDrawOrder(
            card_definition_index_u32=draw.card_definition_index.astype("<u4", copy=False).tobytes(),
            upgrade_level_u32=draw.upgrade_level.astype("<u4", copy=False).tobytes(),
        ),
        enemy_moves=None if moves is None else wire.CriticEnemyMoves(
            enemy_row_u32=moves.enemy_row.astype("<u4", copy=False).tobytes(),
            move_index_u32=moves.move_index.astype("<u4", copy=False).tobytes(),
        ),
        unknown_rooms=None if rooms is None else wire.CriticUnknownRooms(
            map_node_row_u32=rooms.map_node_row.astype("<u4", copy=False).tobytes(),
            room_kind_u8=rooms.room_kind.tobytes(),
        ),
    )
    return b64encode(message.to_binary()).decode("ascii")


def _validate_vocabulary(move_vocabulary_id: str, move_count: int) -> None:
    if not is_content_id(move_vocabulary_id) or type(move_count) is not int or not 0 <= move_count <= 2**32:
        raise RecipeError("Invalid private Critic move vocabulary")


def write_critic_replay(
    path: Path, episodes: Sequence[RecipeEpisode], *, move_vocabulary_id: str, move_count: int,
) -> str:
    """Write ordered inputs for settled actions and return the file's SHA-256."""
    _validate_vocabulary(move_vocabulary_id, move_count)
    runs: list[JSONValue] = []
    seen: set[str] = set()
    for episode in episodes:
        if not episode.run_id or episode.run_id in seen:
            raise RecipeError("Invalid or duplicate run ID in private Critic inputs")
        seen.add(episode.run_id)
        inputs = episode.critic_inputs
        if (episode.critic_move_vocabulary_id != move_vocabulary_id or episode.critic_move_count != move_count
                or inputs is None or len(inputs) != len(episode.steps)):
            raise RecipeError("Private Critic inputs do not cover the recorded episode")
        records: list[JSONValue] = []
        for step, item in zip(episode.steps, inputs, strict=True):
            if item is None or item.revision != step.decision.revision:
                raise RecipeError("Private Critic inputs do not match the recorded decision revision")
            records.append(_encode(item))
        runs.append({"run_id": episode.run_id, "inputs": records})
    document: JSONObject = {
        "type": _TYPE, "move_vocabulary_id": move_vocabulary_id, "move_count": move_count, "runs": runs,
    }
    payload = canonical_json(document)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(payload)
    return digest_bytes(payload)


def read_critic_replay(
    path: Path, digest: str, *, move_vocabulary_id: str, move_count: int,
) -> CriticReplay:
    """Authenticate the sidecar before decoding, for later binding to public decisions."""
    _validate_vocabulary(move_vocabulary_id, move_count)
    payload = path.read_bytes()
    if digest_bytes(payload) != digest:
        raise RecipeError("Private Critic input digest mismatch")
    document = json_object(load_json(payload), "private Critic inputs")
    if document.get("type") != _TYPE:
        raise RecipeError("Expected private Critic profile inputs")
    recorded_count = document.get("move_count")
    if (document.get("move_vocabulary_id") != move_vocabulary_id
            or type(recorded_count) is not int or recorded_count != move_count):
        raise RecipeError("Private Critic move vocabulary mismatch")
    rows = document.get("runs")
    if not isinstance(rows, list):
        raise RecipeError("Private Critic input runs must be an array")
    runs: dict[str, tuple[wire.CriticInputs, ...]] = {}
    for value in rows:
        row = json_object(value, "private Critic input run")
        run_id, records = row.get("run_id"), row.get("inputs")
        if not isinstance(run_id, str) or not run_id or run_id in runs:
            raise RecipeError("Invalid or duplicate run ID in private Critic inputs")
        if not isinstance(records, list):
            raise RecipeError("Private Critic decision inputs must be an array")
        inputs: list[wire.CriticInputs] = []
        revisions: set[str] = set()
        for record in records:
            if not isinstance(record, str):
                raise RecipeError("Invalid private Critic decision input")
            message = wire.CriticInputs.from_binary(b64decode(record, validate=True))
            if not message.revision or message.revision in revisions:
                raise RecipeError("Invalid or duplicate revision in private Critic inputs")
            revisions.add(message.revision)
            inputs.append(message)
        runs[run_id] = tuple(inputs)
    return CriticReplay(move_vocabulary_id, move_count, MappingProxyType(runs))
