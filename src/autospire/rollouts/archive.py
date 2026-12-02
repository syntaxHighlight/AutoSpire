"""Diagnostic JSONL archives bound to independently trusted collection evidence."""

from __future__ import annotations

import hashlib
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path
from threading import Lock
from typing import BinaryIO, Self

from autospire.actions import ActionSpace, BoundActions, CompleteAction
from autospire.history import (
    ArchiveContinuity,
    DecisionRef,
    DecisionSnapshot,
    PolicyHistoryIssue,
    PolicyInput,
)
from autospire.identity import canonical_json, content_id, digest_bytes
from autospire.json_types import JSONObject, JSONValue, load_json
from autospire.observation import (
    ModelDeckProjection,
    project_disclosures,
    project_sections,
    validate_model_observation,
)
from autospire.publication import (
    AdvanceReceipt,
    AdvanceTransition,
    ExecutionEvidence,
    NativeMilestones,
    NativeProgress,
    Publication,
    PublicationError,
)
from autospire.rollouts.native_archive import (
    NativePublicArchiveError,
    NativePublicReply,
    iter_native_public_archive,
)
from autospire.rollouts.trajectory import (
    ASSETS_FILENAME,
    CATALOG_FILENAME,
    FRESH_PROCESS,
    GAME_BUILD,
    ORIGINAL_GAME_SHA256,
    REUSED_PROCESS,
    ArchiveBehavior,
    ArchiveScoreTarget,
    ArchiveTransition,
    LiveArchiveError,
    LiveArchiveIdentity,
    TrajectoryResult,
    VerifiedLiveRun,
    _add_eligibility,
    _array,
    _AutomaticBatch,
    _count,
    _id,
    _model_disclosures,
    _object,
    _start_sequence,
    _string,
    _ValidatedTrajectory,
)
from autospire.typed_publication import TypedActionAdvance, TypedAdvance, TypedDecision

_AVAILABILITY_KEYS = {"deck": "deck", "face": "public_face"}
_DIRECT_KEYS = {"layout": "map_layout", "content": "public_face"}
_ASSET_FIELDS = {
    "deck": {"groups", "display_order", "sequence"},
    "map_layout": {"act", "nodes"},
    "public_face": {"title", "description", "notes"},
}


def _decode(data: bytes, description: str) -> JSONObject:
    try:
        return _object(load_json(data.decode("utf-8")), description)
    except ValueError as error:
        raise LiveArchiveError(f"invalid UTF-8 JSON in {description}") from error


def _read_row(line: bytes, description: str) -> JSONObject:
    if not line.endswith(b"\n") or line.endswith(b"\r\n"):
        raise LiveArchiveError(f"{description} must end in LF")
    return _decode(line, description)


def _validated_catalog(catalog: JSONObject) -> str:
    catalog_id = _id(catalog.get("id"), "catalog ID")
    body = {key: value for key, value in catalog.items() if key != "id"}
    _id(body.get("parameter_sources_id"), "parameter sources ID")
    if (
        body.get("game_build") != GAME_BUILD
        or not all(isinstance(body.get(key), list) for key in ("accepted_tag_vocabulary", "categories", "definitions"))
        or content_id("definition_catalog", body) != catalog_id
    ):
        raise LiveArchiveError("definition catalog content disagrees with its identity")
    return catalog_id


def _availability(value: JSONValue) -> JSONObject:
    row = _object(value, "shared field availability")
    match row.get("state"):
        case "known" if row.keys() == {"state", "value"}:
            return row
        case ("unknown" | "not_applicable" | "not_provided") if row.keys() == {"state"}:
            return row
    raise LiveArchiveError("malformed shared field availability")


def _asset_value(value: JSONValue, kind: str) -> JSONObject:
    row = _object(value, f"{kind} asset")
    if row.keys() != _ASSET_FIELDS[kind]:
        raise LiveArchiveError(f"unexpected fields in {kind} asset")
    match kind:
        case "deck":
            _array(row.get("groups"), "deck groups")
        case "map_layout":
            if not 1 <= _count(row.get("act"), "map layout act") <= 3:
                raise LiveArchiveError("invalid map layout act")
            _array(row.get("nodes"), "map layout nodes")
        case "public_face":
            for key, field in row.items():
                known = _availability(field)
                if known.get("state") == "known":
                    _array(known.get("value"), f"public face {key}")
    return row


def _rewrite_shared(value: JSONValue, transform: Callable[[JSONValue, str], JSONValue]) -> JSONValue:
    # Rebuild only paths touched by an inline/reference wrapper. Most numeric
    # and structured observation data are transferred without another copy.
    if isinstance(value, list):
        updated: list[JSONValue] | None = None
        for index, original in enumerate(value):
            replacement = _rewrite_shared(original, transform)
            if replacement is not original:
                if updated is None:
                    updated = list(value)
                updated[index] = replacement
        return value if updated is None else updated
    if not isinstance(value, dict):
        return value
    if (value.get("kind") == "inline" and "value" in value) or (
        value.get("kind") == "reference" and "id" in value
    ):
        raise LiveArchiveError("shared wrapper appears outside a declared field")
    copied: JSONObject | None = None
    for key, field in value.items():
        replacement = field
        if key in _AVAILABILITY_KEYS:
            available = _availability(field)
            if available.get("state") == "known":
                sample = available["value"]
                replacement_value = transform(sample, _AVAILABILITY_KEYS[key])
                if replacement_value is not sample:
                    replacement = {"state": "known", "value": replacement_value}
        elif key in _DIRECT_KEYS:
            replacement = transform(field, _DIRECT_KEYS[key])
        else:
            replacement = _rewrite_shared(field, transform)
        if replacement is not field:
            if copied is None:
                copied = dict(value)
            copied[key] = replacement
    return value if copied is None else copied


def _reference(identifier: str) -> JSONObject:
    return {"kind": "reference", "id": identifier}


def _inline(value: JSONObject) -> JSONObject:
    return {"kind": "inline", "value": value}


def _snapshot_identity(snapshot: JSONObject) -> None:
    if snapshot.get("schema") != "scene-action-v2":
        raise LiveArchiveError("expected a scene-action-v2 snapshot")
    _object(snapshot.get("decision"), "archived decision reference")
    _object(snapshot.get("observation"), "archived observation")
    _object(snapshot.get("actions"), "archived action domain")


class ArchiveAssets:
    """One append-only shared asset sink for a diagnostic collection."""

    def __init__(self, sink: BinaryIO) -> None:
        self._sink = sink
        self._written: dict[str, str] = {}
        self._lock = Lock()

    @classmethod
    def open(cls, path: Path) -> Self:
        return cls(path.open("xb"))

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            self._sink.close()

    def pack(self, snapshot: JSONObject) -> JSONObject:
        _snapshot_identity(snapshot)

        def pack(value: JSONValue, kind: str) -> JSONValue:
            wrapper = _object(value, f"{kind} wrapper")
            if wrapper.get("kind") == "reference" and wrapper.keys() == {"kind", "id"}:
                identifier = _id(wrapper["id"], f"{kind} reference")
                if self._written.get(identifier) != kind:
                    raise LiveArchiveError(f"unresolved shared {kind} reference {identifier}")
                return value
            if wrapper.get("kind") != "inline" or wrapper.keys() != {"kind", "value"}:
                raise LiveArchiveError(f"expected a {kind} asset wrapper")
            raw = _asset_value(wrapper["value"], kind)
            packed = _object(_rewrite_shared(raw, pack), kind)
            identifier = content_id(kind, packed)
            if identifier not in self._written:
                row: JSONObject = {"id": identifier, "kind": kind, "value": packed}
                self._sink.write(canonical_json(row) + b"\n")
                self._written[identifier] = kind
            return _reference(identifier)

        with self._lock:
            if self._sink.closed:
                raise LiveArchiveError("shared asset sink is closed")
            return _object(_rewrite_shared(snapshot, pack), "packed snapshot")


class _AssetReader:
    def __init__(self, rows: Iterable[JSONObject]) -> None:
        self._stored: dict[str, JSONObject] = {}
        for row in rows:
            identifier = _id(row.get("id"), "shared asset ID")
            kind = _string(row.get("kind"), "shared asset kind")
            if row.keys() != {"id", "kind", "value"} or kind not in _ASSET_FIELDS or identifier in self._stored:
                raise LiveArchiveError("invalid or duplicate shared asset record")
            self._stored[identifier] = row
        self._expanded: dict[str, JSONObject] = {}
        self._resolving: set[str] = set()

    def _normalize(self, value: JSONValue, kind: str) -> JSONValue:
        wrapper = _object(value, f"{kind} wrapper")
        if wrapper.get("kind") == "reference" and wrapper.keys() == {"kind", "id"}:
            _id(wrapper["id"], "asset reference")
            return value
        if wrapper.get("kind") != "inline" or wrapper.keys() != {"kind", "value"}:
            raise LiveArchiveError(f"expected a {kind} asset wrapper")
        raw = _asset_value(wrapper["value"], kind)
        packed = _object(_rewrite_shared(raw, self._normalize), kind)
        identifier = content_id(kind, packed)
        if identifier not in self._stored:
            self._stored[identifier] = {"id": identifier, "kind": kind, "value": packed}
        return _reference(identifier)

    def _inline(self, value: JSONValue, kind: str) -> JSONValue:
        wrapper = _object(value, f"{kind} reference")
        identifier = _id(wrapper.get("id"), f"{kind} reference")
        asset = self._stored.get(identifier)
        if asset is None or asset.get("kind") != kind:
            raise LiveArchiveError(f"unresolved or mismatched {kind} reference {identifier}")
        cached = self._expanded.get(identifier)
        if cached is not None:
            return _inline(cached)
        if identifier in self._resolving:
            raise LiveArchiveError(f"cyclic shared asset {identifier}")
        self._resolving.add(identifier)
        try:
            raw = _asset_value(asset.get("value"), kind)
            normalized = _object(_rewrite_shared(raw, self._normalize), kind)
            if content_id(kind, normalized) != identifier:
                raise LiveArchiveError(f"content hash mismatch for asset {identifier}")
            expanded = _object(_rewrite_shared(normalized, self._inline), kind)
        finally:
            self._resolving.remove(identifier)
        self._expanded[identifier] = expanded
        return _inline(expanded)

    def expand(self, snapshot: JSONObject) -> JSONObject:
        _snapshot_identity(snapshot)
        normalized = _rewrite_shared(snapshot, self._normalize)
        return _object(_rewrite_shared(normalized, self._inline), "expanded snapshot")


def _decision_ref(value: JSONValue) -> DecisionRef:
    row = _object(value, "archived decision reference")
    return DecisionRef(_string(row.get("run_id"), "run ID"), _count(row.get("revision"), "revision"))


def _ref_json(ref: DecisionRef) -> JSONObject:
    return {"run_id": ref.run_id, "revision": ref.revision}


def project_snapshot(
    publication: Publication, ref: DecisionRef, catalog_id: str, publication_id: str,
    canonical_card_parameters: dict[str, JSONValue],
    previous_model_deck: ModelDeckProjection | None = None,
) -> tuple[DecisionSnapshot, BoundActions, ModelDeckProjection | None]:
    binding = BoundActions.bind(publication)
    sections = project_sections(
        publication, binding, canonical_card_parameters=canonical_card_parameters, model_view=True,
        index_scene=publication.is_typed and (binding.space is None or binding.space.has_choice),
        previous_model_deck=previous_model_deck,
    )
    scene_records = sections.scene_records
    if scene_records is not None:
        scene_records = publication.bind_public_scene(scene_records)
    snapshot = DecisionSnapshot(
        ref, publication.revision, catalog_id, publication_id, sections.canonical(), binding.space,
        publication.card_ref_scope, publication.inventory_values_source, publication.power_values_source,
        scene_records,
    )
    return snapshot, binding, sections.model_deck


def _snapshot_json(snapshot: DecisionSnapshot) -> JSONObject:
    row: JSONObject = {
        "schema": "scene-action-v2", "decision": _ref_json(snapshot.ref),
        "catalog_id": snapshot.catalog_id, "publication_id": snapshot.publication_id,
        "observation": snapshot.observation, "actions": snapshot.actions.json if snapshot.actions else {"kind": "terminal"},
    }
    for key in ("card_ref_scope", "inventory_values_source", "power_values_source"):
        value = getattr(snapshot, key)
        if value is not None:
            row[key] = value
    return row


def _read_snapshot(
    raw: JSONObject, native_revision: str, assets: _AssetReader, identity: LiveArchiveIdentity,
    catalog_id: str, publication_id: str,
) -> DecisionSnapshot:
    row = assets.expand(raw)
    ref = _decision_ref(row.get("decision"))
    if ref.run_id != identity.run_id or row.get("catalog_id") != catalog_id or row.get("publication_id") != publication_id:
        raise LiveArchiveError("archive snapshot disagrees with its bound run or publication")
    observation = _object(row.get("observation"), "observation")
    validate_model_observation(observation)
    scene_type = _string(_object(observation.get("scene"), "scene observation").get("type"), "scene type")
    action_row = row.get("actions")
    actions = None if action_row == {"kind": "terminal"} else ActionSpace.from_json(action_row, observation)
    if (actions is None) != (scene_type == "terminal"):
        raise LiveArchiveError("terminal observation disagrees with its action domain")
    sources: list[str | None] = []
    for key, expected in (
        ("card_ref_scope", "combat_decision_v1"),
        ("inventory_values_source", "native_inventory_tooltip_v1"),
        ("power_values_source", "native_power_tooltip_v2"),
    ):
        if key not in row:
            sources.append(None)
        elif row[key] == expected:
            sources.append(expected)
        else:
            raise LiveArchiveError(f"unexpected archived {key}")
    return DecisionSnapshot(
        ref, native_revision, catalog_id, publication_id, observation, actions, sources[0], sources[1], sources[2],
    )


def _check_exclusions(row: JSONObject) -> None:
    disposition = row.get("training_qualification")
    if (
        "collection_issues" in row or row.get("first_unscoped_combat_revision") is not None
        or row.get("first_unverified_shop_removal_revision") is not None
        or any(_count(row[key], key) != 0 for key in (
            "training_excluded_runs", "training_excluded_decisions",
        ) if key in row)
        or (isinstance(disposition, str) and disposition.startswith("excluded:"))
    ):
        raise LiveArchiveError("archive records a collection exclusion")


def _check_gaps(value: JSONValue) -> None:
    if value is not None and not isinstance(value, list):
        raise LiveArchiveError("invalid archive observation gaps")


def _read_progress(value: JSONValue) -> NativeMilestones | None:
    row = _object(value, "execution progress")
    if row == {"state": "unknown"}:
        return None
    if row.keys() != {"state", "value"} or row.get("state") != "known":
        raise LiveArchiveError("invalid archived execution progress")
    milestones = _object(row["value"], "native milestones")
    if milestones.keys() != {"floors_by_act", "bosses_by_act"}:
        raise LiveArchiveError("invalid archived native milestones")

    def count(key: str) -> tuple[int, int, int]:
        values = _array(milestones[key], key)
        if len(values) != 3:
            raise LiveArchiveError(f"{key} must contain the three native acts")
        return _count(values[0], key), _count(values[1], key), _count(values[2], key)

    return NativeMilestones(count("floors_by_act"), count("bosses_by_act"))


def _read_step(row: JSONObject, ledger: _ValidatedTrajectory, assets: _AssetReader) -> ArchiveTransition:
    receipt = _object(row.get("receipt"), "archived execution receipt")
    evidence = _object(row.get("evidence"), "archived execution evidence")
    _check_exclusions(evidence)
    _check_gaps(evidence.get("before_observation_gaps"))
    _check_gaps(evidence.get("after_observation_gaps"))
    current = ledger.history.current
    if (
        row.get("type") != "step" or "behavior" not in row or "observed" in receipt
        or current is None or current.ref != _decision_ref(receipt.get("before"))
        or current.native_revision != evidence.get("before_cli_revision")
    ):
        raise LiveArchiveError("expected a committed action bound to the current native revision")
    successor = _read_snapshot(
        _object(receipt.get("next"), "archived successor"),
        _string(evidence.get("after_cli_revision"), "successor native revision"), assets,
        ledger.identity, ledger.catalog_id, ledger.publication_id,
    )
    continuity = ArchiveContinuity()
    if "continuity" not in receipt:
        raise LiveArchiveError("missing archived entity continuity")
    if receipt["continuity"] is not None:
        try:
            continuity = ArchiveContinuity.from_receipt(
                receipt["continuity"], current.native_revision, successor.native_revision,
            )
        except PublicationError as error:
            raise LiveArchiveError(str(error)) from error
    if evidence.get("ordered_continuity") != ("native" if continuity != ArchiveContinuity() else "not_provided"):
        raise LiveArchiveError("invalid archived entity continuity provenance")
    outcome_source = receipt.get("outcome_source")
    disclosures = _array(receipt.get("disclosures"), "disclosures")
    if disclosures != project_disclosures(disclosures):
        raise LiveArchiveError("archived disclosures differ from the model projection")
    step = ArchiveTransition(
        before=current,
        after=successor,
        action=CompleteAction.from_json(row.get("action")),
        request_id=_string(receipt.get("request_id"), "request ID"),
        sequence=_count(row.get("sequence"), "command sequence"),
        producer_id=_id(evidence.get("producer_id"), "execution producer ID"),
        progress=_read_progress(receipt.get("progress")),
        disclosures=tuple(_object(item, "disclosure") for item in disclosures),
        behavior=ArchiveBehavior.from_json(row["behavior"]) if row["behavior"] is not None else None,
        automatic_index=_count(row["automatic_index"], "automatic index") if "automatic_index" in row else None,
        continuity=continuity,
        outcome_source=None if outcome_source is None else _string(outcome_source, "native outcome source"),
        disclosure_sources=tuple(_string(item, "disclosure source") for item in _array(
            evidence.get("disclosure_sources", []), "disclosure sources",
        )),
        disclosure_coverage=_string(evidence.get("disclosures"), "disclosure coverage"),
    )
    if receipt.get("status") != step.status or (step.status != "terminal" and "outcome_source" in receipt):
        raise LiveArchiveError("archived receipt status disagrees with its successor")
    return step


def _timeline(steps: Iterable[ArchiveTransition]) -> list[JSONValue]:
    rows: list[JSONValue] = []
    for step in steps:
        row: JSONObject = {"status": step.status.value, "history_result": "committed", "substantive": step.substantive}
        if step.automatic_index is None:
            row["wire"] = {"command": "action", "sequence": step.sequence}
        else:
            row.update({"automatic_index": step.automatic_index, "sequence": step.sequence})
        rows.append(row)
    return rows


def _native_filename(value: JSONValue) -> str:
    name = _string(value, "native archive filename")
    if Path(name).name != name or "/" in name or "\\" in name or name in {
        "..", CATALOG_FILENAME, ASSETS_FILENAME, "summary.json",
    } or name.endswith(".jsonl"):
        raise LiveArchiveError("invalid native archive filename")
    return name


@dataclass(frozen=True, slots=True)
class _NativeBinding:
    file: str
    byte_count: int
    frame_count: int
    prefix_sha256: str

    @classmethod
    def from_json(cls, value: JSONValue) -> _NativeBinding:
        row = _object(value, "native archive binding")
        if row.keys() != {"file", "byte_count", "frame_count", "prefix_sha256"}:
            raise LiveArchiveError("invalid native archive binding fields")
        byte_count = _count(row["byte_count"], "native archive byte count")
        frame_count = _count(row["frame_count"], "native archive frame count")
        if not 0 < frame_count <= byte_count:
            raise LiveArchiveError("invalid native archive length")
        return cls(
            _native_filename(row["file"]), byte_count, frame_count,
            _id(row["prefix_sha256"], "native archive prefix SHA-256"),
        )

    def to_json(self) -> JSONObject:
        return {
            "file": self.file, "byte_count": self.byte_count, "frame_count": self.frame_count,
            "prefix_sha256": self.prefix_sha256,
        }

    def replies(self, directory: Path) -> Iterator[NativePublicReply]:
        try:
            yield from iter_native_public_archive(
                directory / self.file, byte_count=self.byte_count,
                frame_count=self.frame_count, prefix_sha256=self.prefix_sha256,
            )
        except NativePublicArchiveError as error:
            raise LiveArchiveError(str(error)) from error


class _NativeReplay:
    """Resolve the evidence sidecar against the ordered native publication stream."""

    def __init__(
        self, replies: Iterator[NativePublicReply], initial: JSONObject,
        identity: LiveArchiveIdentity, canonical_card_parameters: dict[str, JSONValue],
        catalog_id: str, publication_id: str,
    ) -> None:
        self._replies = replies
        self._catalog_id = catalog_id
        self._publication_id = publication_id
        self._card_parameters = canonical_card_parameters
        body = next(replies, None)
        if not isinstance(body, TypedDecision):
            raise LiveArchiveError("native archive does not start with a decision")
        publication = Publication.from_typed(body)
        if publication.frame.get("run_start") != identity.start_receipt or publication.is_terminal or publication.is_recovered:
            raise LiveArchiveError("initial native decision disagrees with the run start")
        self._publication = publication
        self._deck: ModelDeckProjection | None = None
        self.initial = self._snapshot(publication, initial.get("snapshot"), initial.get("native_revision"))
        self._advance: TypedAdvance | JSONObject | None = None
        self._forced: deque[AdvanceTransition] = deque()
        self._batch: _AutomaticBatch | None = None
        self._sequence = 0

    def _snapshot(self, publication: Publication, ref: JSONValue, revision: JSONValue) -> DecisionSnapshot:
        if revision != publication.revision:
            raise LiveArchiveError("native decision revision disagrees with its archive binding")
        snapshot, self._actions, self._deck = project_snapshot(
            publication, _decision_ref(ref), self._catalog_id, self._publication_id, self._card_parameters, self._deck,
        )
        return snapshot

    def automatic_batch(self, row: JSONObject, current: DecisionSnapshot) -> _AutomaticBatch:
        batch = _AutomaticBatch.from_json(row)
        if self._forced or batch.revision != current.ref.revision:
            raise LiveArchiveError("native automatic reply disagrees with its archive boundary")
        if batch.command == "action":
            body = self._advance
            if batch.sequence != self._sequence or batch.response_type != "action_advance_result":
                raise LiveArchiveError("native fused reply disagrees with its archive command")
        else:
            if self._advance is not None or batch.sequence <= self._sequence or batch.response_type != "advance_result":
                raise LiveArchiveError("native automatic reply disagrees with its archive command")
            body = next(self._replies, None)
        if not isinstance(body, TypedAdvance):
            raise LiveArchiveError("archive binding requires a native automatic reply")
        receipt = AdvanceReceipt.parse(self._publication, body)
        if receipt.stop != batch.stop or len(receipt.transitions) != batch.steps:
            raise LiveArchiveError("native automatic receipt disagrees with its archive step count or stop")
        self._advance = None
        self._forced.extend(receipt.transitions)
        self._batch = batch
        self._sequence = batch.sequence
        return batch

    def step(self, row: JSONObject, before: DecisionSnapshot, producer_id: str) -> ArchiveTransition:
        receipt = _object(row.get("receipt"), "archived execution receipt")
        if (
            row.get("type") != "step" or "behavior" not in row or "observed" in receipt
            or before.ref != _decision_ref(receipt.get("before"))
            or before.native_revision != receipt.get("before_cli_revision")
        ):
            raise LiveArchiveError("expected a committed action bound to the current native revision")
        action = CompleteAction.from_json(row.get("action"))
        sequence = _count(row.get("sequence"), "command sequence")
        index = _count(row["automatic_index"], "automatic index") if "automatic_index" in row else None
        command = self._actions.route(action, before.native_revision)
        if command is None:
            raise LiveArchiveError("archived action has no native route at the bound revision")
        if index is None:
            if self._advance is not None or self._forced or sequence <= self._sequence:
                raise LiveArchiveError("native direct reply disagrees with its archive command order")
            body = next(self._replies, None)
            if isinstance(body, TypedActionAdvance):
                self._advance = body.advance
                body = body.after
            if not isinstance(body, TypedDecision):
                raise LiveArchiveError("archive binding requires a native direct reply")
            after = Publication.from_typed(body)
            if not self._publication.is_direct_successor(after) or "run_start" in after.frame:
                raise LiveArchiveError("native action has no unique direct successor")
            if self._advance is not None and (after.is_terminal or after.forced_command is None):
                raise LiveArchiveError("native fused reply continued from a nonautomatic boundary")
            after = after.carrying_issues_from(self._publication)
            evidence = ExecutionEvidence.from_receipt(self._publication, command, after)
            self._sequence = sequence
        else:
            batch = self._batch
            if not self._forced or batch is None or sequence != batch.sequence or index != batch.steps - len(self._forced):
                raise LiveArchiveError("native automatic step disagrees with its archive command order")
            step = self._forced.popleft()
            if step.command != command or step.before is not self._publication:
                raise LiveArchiveError("archived action differs from the native automatic command")
            after, evidence = step.after, step.evidence
        snapshot = self._snapshot(after, receipt.get("next"), receipt.get("after_cli_revision"))
        self._publication = after
        outcome = _string(after.frame.get("outcome_source"), "native outcome source") if after.is_terminal else None
        result = ArchiveTransition(
            before, snapshot, action, _string(receipt.get("request_id"), "request ID"), sequence, producer_id,
            progress=evidence.progress.milestones, disclosures=_model_disclosures(evidence.disclosures),
            behavior=ArchiveBehavior.from_json(row["behavior"]) if row["behavior"] is not None else None,
            automatic_index=index, continuity=evidence.continuity, outcome_source=outcome,
            disclosure_sources=evidence.disclosure_sources, disclosure_coverage=evidence.disclosure_coverage,
            collection_issues=evidence.collection_issues,
        )
        if receipt.get("status") != result.status or result.status == "terminal" and (
            (after.frame.get("victory") is True and outcome != "run_ended_victory")
            or (after.frame.get("victory") is False and outcome not in ("run_ended_defeat", "player_death_completed"))
            or not isinstance(after.frame.get("victory"), bool)
        ):
            raise LiveArchiveError("archived receipt status disagrees with its native successor")
        return result

    def finish(self) -> None:
        if self._advance is not None or self._forced or next(self._replies, None) is not None:
            raise LiveArchiveError("native archive prefix contains unbound decisions")


@dataclass(frozen=True, slots=True)
class _ArchiveSource:
    episode: JSONObject
    qualification: JSONObject
    file: str
    run_id: str
    prefix_sha256: str
    native: _NativeBinding | None

    @classmethod
    def from_episode(cls, episode: JSONObject) -> _ArchiveSource:
        proof = _object(episode.get("terminal_qualification"), "trusted terminal qualification")
        reuse = episode.get("reuse_started") is True
        file = _string(episode.get("file"), "trusted episode filename")
        if (
            Path(file).name != file or "/" in file or "\\" in file or not file.endswith(".jsonl")
            or _count(proof.get("version"), "qualification version") != 1
            or proof.get("target") != ArchiveScoreTarget.VICTORY_BINARY.value
            or proof.get("producer") != "local_fork_release_v1"
            or proof.get("game_build") != GAME_BUILD or proof.get("game_sha256") != ORIGINAL_GAME_SHA256
            or (episode.get("cold_process_ready") is True) == reuse
            or (reuse and proof.get("run_progress_scope") != "per_run_v1")
            or any(episode.get(source) != proof.get(target) for source, target in (
                ("run_id", "run_id"), ("start_id", "start_id"), ("engine", "engine_sha256"), ("game", "game_sha256"),
            ))
        ):
            raise LiveArchiveError("trusted episode lacks native startup qualification")
        return cls(
            episode, proof, file, _string(episode.get("run_id"), "run ID"),
            _id(proof.get("archive_prefix_sha256"), "archive prefix SHA-256"),
            _NativeBinding.from_json(episode["native_archive"]) if "native_archive" in episode else None,
        )

    def check_identity(self, identity: LiveArchiveIdentity, catalog_id: str) -> str:
        proof = self.qualification
        publication_id = identity.publication_id(catalog_id)
        if (
            identity.run_id != self.run_id or identity.start_id != proof.get("start_id")
            or identity.engine_sha256 != proof.get("engine_sha256") or identity.game_sha256 != proof.get("game_sha256")
            or identity.startup != (REUSED_PROCESS if self.episode.get("reuse_started") is True else FRESH_PROCESS)
            or self.episode.get("grpo_slot") != (identity.grpo_slot.to_json() if identity.grpo_slot else None)
            or catalog_id != proof.get("catalog_id") or publication_id != proof.get("publication_id")
        ):
            raise LiveArchiveError("archive identity disagrees with independent source")
        return publication_id


class ArchiveReader:
    def __init__(self, catalog: JSONObject) -> None:
        self.catalog = catalog
        self.catalog_id = _validated_catalog(catalog)

    @cached_property
    def _canonical_card_parameters(self) -> dict[str, JSONValue]:
        return {
            _string(row.get("id"), "canonical card ID"): _object(row.get("canonical_parameters"), "card parameters")
            for item in _array(self.catalog.get("definitions"), "catalog definitions")
            if (row := _object(item, "catalog definition")).get("native_kind") == "CARD"
        }

    @classmethod
    def load(
        cls, directory: Path, trusted_manifest_sha256: str, run_ids: Iterable[str],
    ) -> tuple[tuple[VerifiedLiveRun, ...], ArchiveReader]:
        manifest_data = (directory / "summary.json").read_bytes()
        if _id(trusted_manifest_sha256, "trusted manifest SHA-256") != digest_bytes(manifest_data):
            raise LiveArchiveError("manifest bytes disagree with the independently recorded digest")
        manifest = _decode(manifest_data, "trusted manifest")
        if manifest.get("type") != "online_group_summary" or not isinstance(manifest.get("assets"), dict):
            raise LiveArchiveError("replay requires an exported diagnostic capture")
        selected = tuple(run_ids)
        if not selected or len(set(selected)) != len(selected):
            raise LiveArchiveError("specify distinct run IDs")
        candidates: dict[str, list[JSONObject]] = {run_id: [] for run_id in selected}
        for lane in _array(manifest.get("lanes"), "trusted manifest lanes"):
            lane_row = _object(lane, "trusted lane")
            rows = _array(lane_row["episodes"], "trusted episodes") if "episodes" in lane_row else [lane_row]
            for episode in rows:
                episode_row = _object(episode, "trusted episode")
                run_id = episode_row.get("run_id")
                if isinstance(run_id, str) and run_id in candidates:
                    candidates[run_id].append(episode_row)
        sources: list[_ArchiveSource] = []
        for run_id, matches in candidates.items():
            if len(matches) != 1:
                raise LiveArchiveError(f"run ID does not identify exactly one archived episode: {run_id}")
            sources.append(_ArchiveSource.from_episode(matches[0]))
        if len({source.file for source in sources}) != len(sources):
            raise LiveArchiveError("selected episodes share the same archive file")
        native_files = [source.native.file for source in sources if source.native is not None]
        if len(native_files) != len(set(native_files)):
            raise LiveArchiveError("selected episodes share the same native archive file")

        catalog = _decode((directory / CATALOG_FILENAME).read_bytes(), "definition catalog")
        reader = cls(catalog)
        with (directory / ASSETS_FILENAME).open("rb") as assets:
            shared = _AssetReader(_read_row(line, "shared asset record") for line in assets)
        return tuple(reader._read(directory / source.file, source, shared) for source in sources), reader

    def _read(self, file: Path, source: _ArchiveSource, assets: _AssetReader) -> VerifiedLiveRun:
        prefix = hashlib.sha256()
        with file.open("rb") as stream:
            def record() -> JSONObject:
                line = stream.readline()
                if not line:
                    raise LiveArchiveError("archive ended before its terminal summary")
                result = _read_row(line, "archive row")
                if result.get("type") != "summary":
                    prefix.update(line)
                return result

            identity = LiveArchiveIdentity.from_json(record())
            publication_id = source.check_identity(identity, self.catalog_id)
            if record() != {
                "type": "definition_catalog_ref", "file": CATALOG_FILENAME, "catalog_id": self.catalog_id,
            }:
                raise LiveArchiveError("archive catalog reference disagrees with the trusted catalog")
            initial_row = record()
            if initial_row.get("type") != "initial" or initial_row.get("interruption") is not None:
                raise LiveArchiveError("archive is missing an uninterrupted initial decision")
            _check_exclusions(initial_row)
            _check_gaps(initial_row.get("observation_gaps"))
            row = record()
            native = source.native
            if native is None:
                if row.get("type") != "step":
                    raise LiveArchiveError("archive is missing its first committed action")
                initial_evidence = _object(row.get("evidence"), "first action evidence")
                initial = _read_snapshot(
                    _object(initial_row.get("snapshot"), "initial snapshot"),
                    _string(initial_evidence.get("before_cli_revision"), "initial native revision"),
                    assets, identity, self.catalog_id, publication_id,
                )
                ledger = _ValidatedTrajectory(identity, initial, self.catalog_id)
                while row.get("type") != "summary":
                    ledger.append(_read_step(row, ledger, assets))
                    row = record()
                for batch in _array(row.get("automatic_advance_batches"), "automatic advance batches"):
                    ledger.record_automatic(_AutomaticBatch.from_json(batch))
            else:
                if initial_row.get("native_file") != native.file:
                    raise LiveArchiveError("initial native archive filename disagrees with independent source")
                replay = _NativeReplay(
                    native.replies(file.parent),
                    initial_row, identity, self._canonical_card_parameters, self.catalog_id, publication_id,
                )
                ledger = _ValidatedTrajectory(identity, replay.initial, self.catalog_id)
                current = replay.initial
                while row.get("type") in ("step", "automatic"):
                    if row["type"] == "automatic":
                        ledger.record_automatic(replay.automatic_batch(row, current))
                    else:
                        step = replay.step(row, current, identity.engine_sha256)
                        ledger.append(step)
                        current = step.after
                    row = record()
                if row != {"type": "native_archive", **native.to_json()}:
                    raise LiveArchiveError("native archive binding disagrees with independent source")
                replay.finish()
                row = record()
                if (
                    row.get("type") != "summary" or row.get("native_archive") != native.to_json()
                    or row.get("automatic_advance_batches") != [batch.to_json() for batch in ledger.batches.values()]
                ):
                    raise LiveArchiveError("terminal summary disagrees with bound native execution")
            if stream.read(1):
                raise LiveArchiveError("archive has data after its terminal summary")

        _check_exclusions(row)
        if (
            prefix.hexdigest() != source.prefix_sha256
            or row.get("archive_prefix_sha256") != source.prefix_sha256
            or row.get("terminal_qualification") != source.qualification
        ):
            raise LiveArchiveError("archive digest or terminal qualification differs from independent source")
        if (
            row.get("stop") != "terminal" or "failure" not in row or row["failure"] is not None
            or row.get("policy_failure") is not None or row.get("failed") is True or row.get("failed_attempt") is not None
        ):
            raise LiveArchiveError("expected one confirmed terminal at the end")
        expected = ledger.outcome_summary("terminal", None)
        for key in ("counts", "terminal", "continuous_terminal_runs", "native_progress"):
            if canonical_json(row.get(key)) != canonical_json(expected[key]):
                raise LiveArchiveError(f"terminal summary has mismatched {key}")
        if canonical_json(row.get("steps")) != canonical_json(_timeline(ledger.transitions)):
            raise LiveArchiveError("terminal summary disagrees with the completed action stream")
        scope = source.qualification.get("run_progress_scope")
        proof = ledger.group_proof(
            _object(row.get("bootstrap"), "bootstrap"), source.qualification,
            scope if isinstance(scope, str) else None, digest=source.prefix_sha256,
        )
        if proof is None or canonical_json(proof) != canonical_json(source.qualification):
            raise LiveArchiveError("terminal qualification disagrees with verified native execution")
        return ledger.verified_run()


class ArchiveWriter:
    """Write diagnostic evidence without reading either stream back on completion."""

    def __init__(
        self, path: Path, assets: ArchiveAssets, identity: LiveArchiveIdentity, initial: DecisionSnapshot,
        *, catalog: JSONObject, bootstrap: JSONObject, validated_execution: bool = False, debug_validation: bool = False,
        native_file: str | None = None,
    ) -> None:
        self._check_timeline = not validated_execution or debug_validation
        self._ledger = _ValidatedTrajectory(
            identity, initial, _id(catalog.get("id"), "catalog ID"), start_sequence=_start_sequence(bootstrap, identity),
            check_projection=self._check_timeline,
        )
        self._bootstrap = bootstrap
        self._assets = assets
        self._native_file = _native_filename(native_file) if native_file is not None else None
        self._native_frames = 1
        self._native_remaining = 0
        self._prefix = hashlib.sha256()
        self._sink = path.open("xb")
        try:
            self._write(identity.to_json())
            self._write({"type": "definition_catalog_ref", "catalog_id": self._ledger.catalog_id, "file": CATALOG_FILENAME})
            if self._native_file is None:
                self._write({"type": "initial", "snapshot": assets.pack(_snapshot_json(initial)), "interruption": None})
            else:
                self._write({
                    "type": "initial", "snapshot": _ref_json(initial.ref), "interruption": None,
                    "native_revision": initial.native_revision, "native_file": self._native_file,
                })
        except (OSError, ValueError, OverflowError):
            self.close()
            raise

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._sink.close()

    def policy_input(self) -> PolicyInput | None:
        return self._ledger.history.policy_input()

    def has_seen_native_revision(self, revision: str) -> bool:
        return self._ledger.history.has_seen_native_revision(revision)

    @property
    def history_issue(self) -> PolicyHistoryIssue | None:
        return self._ledger.history.first_issue

    def _write(self, row: JSONObject, *, hash_prefix: bool = True) -> None:
        data = canonical_json(row) + b"\n"
        self._sink.write(data)
        if hash_prefix:
            self._prefix.update(data)

    def append(self, step: ArchiveTransition) -> DecisionSnapshot:
        if self._sink.closed:
            raise LiveArchiveError("archive writer is closed")
        try:
            disclosures = _model_disclosures(step.disclosures)
            if disclosures is not step.disclosures:
                step = replace(step, disclosures=disclosures)
            self._ledger.append(step)
            receipt: JSONObject = {
                "before": _ref_json(step.before.ref), "status": step.status.value,
                "request_id": step.request_id,
            }
            row: JSONObject = {
                "type": "step", "sequence": step.sequence, "action": step.action.json,
                "behavior": step.behavior.to_json() if step.behavior else None, "receipt": receipt,
            }
            if self._native_file is None:
                continuity = step.continuity
                has_continuity = continuity != ArchiveContinuity()
                receipt.update({
                    "next": self._assets.pack(_snapshot_json(step.after)),
                    "continuity": continuity.to_receipt(step.before.native_revision, step.after.native_revision)
                    if has_continuity else None,
                    "progress": NativeProgress(step.progress).value, "disclosures": list(disclosures),
                })
                if step.outcome_source is not None:
                    receipt["outcome_source"] = step.outcome_source
                evidence: JSONObject = {
                    "producer_id": step.producer_id, "before_cli_revision": step.before.native_revision,
                    "after_cli_revision": step.after.native_revision, "disclosures": step.effective_disclosure_coverage,
                    "ordered_continuity": "native" if has_continuity else "not_provided",
                }
                if step.disclosure_sources:
                    evidence["disclosure_sources"] = list(step.disclosure_sources)
                if step.collection_issues:
                    evidence["collection_issues"] = list(step.collection_issues)
                row["evidence"] = evidence
            else:
                receipt.update({
                    "next": _ref_json(step.after.ref), "before_cli_revision": step.before.native_revision,
                    "after_cli_revision": step.after.native_revision,
                })
                if (step.automatic_index is None) != (self._native_remaining == 0):
                    raise LiveArchiveError("archive step disagrees with its native automatic batch")
            if step.automatic_index is not None:
                row["automatic_index"] = step.automatic_index
            self._write(row)
            if self._native_file is not None:
                if step.automatic_index is None:
                    self._native_frames += 1
                else:
                    self._native_remaining -= 1
            return step.after
        except (OSError, ValueError, OverflowError):
            self.close()
            raise

    def record_automatic(
        self, sequence: int, revision: int, steps: int, stop: str, response_type: str, *, command: str = "advance",
    ) -> None:
        batch = _AutomaticBatch(sequence, revision, steps, stop, response_type, command)
        if self._native_file is not None and self._native_remaining:
            raise LiveArchiveError("archive began a native automatic batch before completing the preceding reply")
        self._ledger.record_automatic(batch)
        if self._native_file is not None:
            try:
                self._write({"type": "automatic", **batch.to_json()})
            except (OSError, ValueError, OverflowError):
                self.close()
                raise
            self._native_frames += int(command == "advance")
            self._native_remaining = steps

    def record_collection_issues(self, issues: tuple[str, ...]) -> None:
        self._ledger.collection_issues.update(issues)

    def matches_native_prefix(self, frame_count: JSONValue, revision: JSONValue) -> bool:
        return (self._native_file is not None and frame_count == self._native_frames
                and self._native_remaining == 0 and revision == self._ledger.history.current.native_revision)

    def finalize(
        self, stop: str, *, producer: JSONObject | None, failure: JSONValue = None,
        run_progress_scope: str | None = None, exit: JSONValue = None, process_retained: bool = False,
        native_archive: JSONObject | None = None,
    ) -> TrajectoryResult:
        ledger = self._ledger
        try:
            summary = ledger.outcome_summary(stop, failure)
            if native_archive is not None:
                binding = _NativeBinding.from_json(native_archive)
                if binding.file != self._native_file or binding.frame_count != self._native_frames or self._native_remaining:
                    raise LiveArchiveError("sealed native archive does not match the bound execution prefix")
                bound = binding.to_json()
                summary["native_archive"] = bound
                self._write({"type": "native_archive", **bound})
            elif self._native_file is not None and stop == "terminal":
                raise LiveArchiveError("terminal capture is missing its native archive seal")
            digest = self._prefix.hexdigest()
            summary.update({
                "type": "summary", "bootstrap": self._bootstrap, "exit": exit,
                "process_retained": process_retained,
                "archive_prefix_sha256": digest, "steps": _timeline(ledger.transitions),
                "automatic_advance_batches": [row.to_json() for _, row in sorted(ledger.batches.items())],
            })
            proof = ledger.group_proof(
                self._bootstrap, producer, run_progress_scope, digest=digest, check_timeline=self._check_timeline,
            ) if failure is None else None
            run = ledger.verified_run() if proof is not None else None
            if proof is not None:
                summary["terminal_qualification"] = proof
            _add_eligibility(summary, ledger, run is not None)
            self._write(summary, hash_prefix=False)
            return TrajectoryResult(summary, run)
        finally:
            self.close()
