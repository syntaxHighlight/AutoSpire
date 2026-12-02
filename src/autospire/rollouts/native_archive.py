"""Read the engine's confirmed exact-public packet stream."""

from collections.abc import Iterator
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from re import fullmatch
from typing import BinaryIO, Never

from protobuf.wkt import Struct

from autospire import public_decision_pb as wire
from autospire.engine.transport import MAX_PAYLOAD_BYTES
from autospire.recipe_wire import RecipeWireReply
from autospire.typed_publication import (
    PublicAssets,
    TypedActionAdvance,
    TypedAdvance,
    TypedDecision,
    decode_public_message,
)

type NativePublicReply = TypedDecision | TypedAdvance | TypedActionAdvance


class NativePublicArchiveError(ValueError):
    """The native archive disagrees with its independently bound prefix."""


@dataclass(frozen=True, slots=True)
class NativeArchiveAction:
    revision: str
    ordinal: int
    selection: tuple[int, ...] | None


def _frame_length(stream: BinaryIO, remaining: int) -> tuple[bytearray, int]:
    header = bytearray()
    size = 0
    while True:
        chunk = stream.read(1) if len(header) < remaining else b""
        if not chunk:
            raise NativePublicArchiveError("Native public archive has a truncated frame length")
        byte = chunk[0]
        shift = len(header) * 7
        if shift == 28 and byte > 0x0f:
            raise NativePublicArchiveError("Native public archive has an invalid frame length")
        header.append(byte)
        size |= (byte & 0x7f) << shift
        if size > MAX_PAYLOAD_BYTES:
            raise NativePublicArchiveError("Native public archive frame exceeds 64 MiB")
        if byte < 0x80:
            if size == 0:
                raise NativePublicArchiveError("Native public archive has an empty frame")
            if len(header) + size > remaining:
                raise NativePublicArchiveError("Native public archive frame crosses the confirmed prefix")
            return header, size


def _reject_control(_control: Struct) -> Never:
    raise NativePublicArchiveError("Native public archive contains a control reply")


def iter_native_public_archive(
    path: Path, *, byte_count: int, frame_count: int, prefix_sha256: str,
) -> Iterator[NativePublicReply]:
    for exact, _, _ in iter_native_archive_packets(
        path, byte_count=byte_count, frame_count=frame_count, prefix_sha256=prefix_sha256,
    ):
        yield exact


def _bind_archive_recipe(message: wire.PublicReply, attachment: wire.RecipeReply) -> RecipeWireReply:
    recipe = RecipeWireReply.read(attachment)
    body = message.body
    assert body is not None
    steps: list[tuple[wire.PublicDecision, bool | None, wire.ExecutionProgress | None]] = []
    failure = None
    if body.field == "decision":
        expected_kind = wire.RecipeReply.Kind.DECISION
        decision = body.value
        steps.append((decision, None, decision.execution_progress))
        advance = None
    elif body.field == "action_advance":
        expected_kind = wire.RecipeReply.Kind.ACTION_ADVANCE
        combined = body.value
        decision, outcome = combined.action_after, combined.outcome
        assert decision is not None and outcome is not None
        steps.append((decision, None, decision.execution_progress))
        advance = outcome.value if outcome.field == "advance" else None
        failure = outcome.value if outcome.field == "failure" else None
    else:
        assert body.field == "advance"
        expected_kind = wire.RecipeReply.Kind.ADVANCE
        advance = body.value
    if advance is not None:
        failure = advance.failure
        for forced in advance.steps:
            assert forced.after is not None
            steps.append((forced.after, forced.completed, forced.execution_progress))
    if (recipe.kind != expected_kind or len(recipe.successors) != len(steps)
            or recipe.start_revision != (advance.start_revision if advance is not None else None)
            or recipe.stop != (advance.stop if advance is not None else None)
            or recipe.failure != failure):
        raise NativePublicArchiveError("Native archive recipe disagrees with its exact execution boundaries")
    for successor, (decision, completed, progress) in zip(recipe.successors, steps, strict=True):
        scene = decision.autospire
        assert scene is not None
        if (successor.revision != scene.revision or successor.completed is not completed
                or successor.run_start != decision.run_start or successor.execution_progress != progress
                or successor.victory != (decision.victory if decision.has_field("victory") else None)
                or successor.outcome_source != (decision.outcome_source if decision.has_field("outcome_source") else None)
                or successor.recovered_from != (decision.recovered_from if decision.has_field("recovered_from") else None)
                or successor.collection_issues != tuple(scene.collection_issues)):
            raise NativePublicArchiveError("Native archive recipe disagrees with its exact execution evidence")
    return recipe


def _bind_archive_actions(
    recipe: RecipeWireReply, actions: list[wire.RecipeArchiveAction], previous: str | None,
) -> tuple[tuple[NativeArchiveAction, ...], str | None]:
    successors = recipe.successors
    if successors and successors[0].run_start is not None:
        if previous is not None or actions:
            raise NativePublicArchiveError("Native archive opening has recipe action witnesses")
        return (), successors[0].revision
    if previous is None and recipe.kind == wire.RecipeReply.Kind.DECISION and not actions:
        # Public diagnostics also accept exact archives that begin at a save.
        return (), successors[0].revision
    if recipe.kind == wire.RecipeReply.Kind.ADVANCE and recipe.start_revision != previous:
        raise NativePublicArchiveError("Native archive automatic reply does not follow the archived revision")
    if len(actions) != len(successors):
        raise NativePublicArchiveError("Native archive lacks a recipe action witness for a confirmed successor")
    bound: list[NativeArchiveAction] = []
    for action, successor in zip(actions, successors, strict=True):
        if (not action.revision or action.revision != previous or action.revision == successor.revision
                or not action.has_field("command_ordinal") or successor.completed is not None and action.selection is not None):
            raise NativePublicArchiveError("Native archive recipe action witness disagrees with its execution boundary")
        bound.append(NativeArchiveAction(action.revision, action.command_ordinal,
                                         tuple(action.selection.ordinals) if action.selection is not None else None))
        previous = successor.revision
    return tuple(bound), previous


def iter_native_archive_packets(
    path: Path, *, byte_count: int, frame_count: int, prefix_sha256: str,
) -> Iterator[tuple[NativePublicReply, RecipeWireReply | None, tuple[NativeArchiveAction, ...]]]:
    """Decode exact facts and optional recipe attachments in one pass; exhaust to verify the prefix."""
    if (type(byte_count) is not int or byte_count < 0 or type(frame_count) is not int or frame_count < 0
            or fullmatch(r"[0-9a-f]{64}", prefix_sha256) is None):
        raise NativePublicArchiveError("Invalid native public archive prefix identity")
    assets = PublicAssets()
    prefix = sha256()
    remaining = byte_count
    previous: str | None = None
    with path.open("rb") as stream:
        for frame_number in range(1, frame_count + 1):
            header, size = _frame_length(stream, remaining)
            payload = stream.read(size)
            if len(payload) != size:
                raise NativePublicArchiveError("Native public archive has a truncated frame body")
            remaining -= len(header) + size
            prefix.update(header)
            prefix.update(payload)
            try:
                message = wire.PublicReply.from_binary(payload)
                reply = decode_public_message(message, _reject_control, assets)
                if not isinstance(reply, (TypedDecision, TypedAdvance, TypedActionAdvance)):
                    raise NativePublicArchiveError("Native public archive requires exact public replies")
                attachment = message.archive_recipe
                recipe = _bind_archive_recipe(message, attachment) if attachment is not None else None
                if recipe is None:
                    if message.archive_actions:
                        raise NativePublicArchiveError("Native archive action witnesses lack their recipe attachment")
                    actions = ()
                else:
                    actions, previous = _bind_archive_actions(recipe, message.archive_actions, previous)
            except ValueError as error:
                raise NativePublicArchiveError(f"Invalid native public archive frame {frame_number}: {error}") from error
            yield reply, recipe, actions
    if remaining:
        raise NativePublicArchiveError("Native public archive byte count disagrees with the confirmed frame count")
    if prefix.hexdigest() != prefix_sha256:
        raise NativePublicArchiveError("Native public archive prefix SHA-256 disagrees with the confirmed prefix")


def recover_native_recipe_prefix(path: Path, *, frame_count: int, last_revision: str) -> tuple[int, str]:
    """Hash the acknowledged native packets after loss of the writer's seal."""
    if frame_count < 1:
        raise NativePublicArchiveError("Recipe prefix recovery requires a confirmed opening")
    prefix = sha256()
    byte_count = 0
    # On this failure path a partial or even complete unacknowledged packet may follow the cutoff.
    with path.open("rb", buffering=0) as stream:
        remaining = path.stat().st_size
        for _ in range(frame_count):
            header, size = _frame_length(stream, remaining)
            payload = stream.read(size)
            if len(payload) != size:
                raise NativePublicArchiveError("Truncated confirmed native recipe prefix")
            length = len(header) + size
            byte_count += length
            remaining -= length
            prefix.update(header)
            prefix.update(payload)
    message = wire.PublicReply.from_binary(payload)
    attachment = message.archive_recipe
    if attachment is None:
        raise NativePublicArchiveError("Confirmed native packet lacks its archived recipe")
    receipt = _bind_archive_recipe(message, attachment)
    if not receipt.successors or receipt.successors[-1].revision != last_revision:
        raise NativePublicArchiveError("Recovered native archive ends at another recipe revision")
    return byte_count, prefix.hexdigest()
