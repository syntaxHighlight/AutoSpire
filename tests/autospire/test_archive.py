"""Archive source binding and online rollout qualification use the same evidence."""

import asyncio
from dataclasses import replace
from gc import collect
from pathlib import Path
from struct import pack
from weakref import ref

import pytest
from protobuf import Oneof

from autospire import public_decision_pb as wire
from autospire.actions import ActionSpace, CompleteAction
from autospire.history import ArchiveContinuity, DecisionRef, DecisionSnapshot
from autospire.identity import canonical_json, content_id, digest_bytes
from autospire.json_types import JSONObject, JSONValue
from autospire.publication import AdvanceReceipt, NativeMilestones, Publication
from autospire.rollouts.archive import (
    ArchiveAssets,
    ArchiveReader,
    ArchiveWriter,
    project_snapshot,
)
from autospire.rollouts.native_archive import iter_native_public_archive
from autospire.rollouts.qualification import (
    BoundSlotResult,
    GrpoGroupPlan,
    qualified_scores,
    qualify_group,
    qualify_slot,
)
from autospire.rollouts.trajectory import (
    ASSETS_FILENAME,
    CATALOG_FILENAME,
    FRESH_PROCESS,
    GAME_BUILD,
    ORIGINAL_GAME_SHA256,
    ArchiveBehavior,
    ArchiveScoreTarget,
    ArchiveTransition,
    LiveArchiveError,
    LiveArchiveIdentity,
    MemoryTrajectory,
    MemoryTrajectoryResult,
    VerifiedLiveRun,
)
from autospire.typed_publication import (
    TypedActionAdvance,
    TypedAdvance,
    TypedDecision,
    _layout_digest,
)

_ENGINE = "a" * 64
_POLICY = "frozen-policy"
_START = LiveArchiveIdentity(
    "a-native-run", _ENGINE, ORIGINAL_GAME_SHA256, "sample-seed", "Ironclad", 0, "legacy_default", "en",
    {"source": "isolated_default"}, policy_id=_POLICY,
)
_CATALOG_BODY: JSONObject = {
    "game_build": GAME_BUILD, "definitions": [], "categories": [],
    "accepted_tag_vocabulary": [], "parameter_sources_id": "b" * 64,
}
_CATALOG_ID = content_id("definition_catalog", _CATALOG_BODY)
_CATALOG: JSONObject = {"id": _CATALOG_ID, **_CATALOG_BODY}
_PRODUCER: JSONObject = {
    "engine_sha256": _ENGINE, "game_sha256": ORIGINAL_GAME_SHA256,
    "producer": "local_fork_release_v1", "game_build": GAME_BUILD,
}
_ZERO_PROGRESS = NativeMilestones((0, 0, 0), (0, 0, 0))
_BEHAVIOR = ArchiveBehavior(_POLICY, -0.5)
_TRAVEL = CompleteAction("travel", row=0, col=0)


def _known(value: JSONValue) -> JSONObject:
    return {"state": "known", "value": value}


def _snapshot(identity: LiveArchiveIdentity, revision: int, *, terminal: bool) -> DecisionSnapshot:
    observation: JSONObject = {
        "player": {
            "character": _known("CHARACTER.IRONCLAD"), "ascension": _known(0), "act": _known(1),
            "deck": _known({"kind": "inline", "value": {"groups": [], "display_order": [], "sequence": []}}),
        },
        "scene": {"type": "terminal", "result": "defeat"} if terminal else {"type": "map"},
    }
    actions: JSONObject = {"kind": "active", "rules": [{
        "kind": "finite", "legal": [_TRAVEL.json, CompleteAction("travel", row=0, col=1).json],
    }]}
    return DecisionSnapshot(
        DecisionRef(identity.run_id, revision), f"native-{revision}", _CATALOG_ID,
        identity.publication_id(_CATALOG_ID), observation, None if terminal else ActionSpace.from_json(actions, observation),
    )


def _bootstrap(identity: LiveArchiveIdentity) -> JSONObject:
    return {
        "ready": {"type": "ready"},
        "preflight": [{"command": "autospire_runtime_identity", "sequence": 1, "response_type": "runtime_identity"}],
        "start": {"command": "start_run", "sequence": 2, "response_type": "decision"},
        "run_start": identity.start_receipt,
    }


def _step(
    identity: LiveArchiveIdentity, initial: DecisionSnapshot, *,
    progress: NativeMilestones | None = _ZERO_PROGRESS,
    behavior: ArchiveBehavior | None = _BEHAVIOR,
) -> ArchiveTransition:
    return ArchiveTransition(
        initial, _snapshot(identity, 1, terminal=True), _TRAVEL, "native-request", 3, _ENGINE, progress,
        behavior=behavior, outcome_source="player_death_completed",
    )


def _finalize_memory(
    identity: LiveArchiveIdentity, *,
    progress: NativeMilestones | None = _ZERO_PROGRESS,
    behavior: ArchiveBehavior | None = _BEHAVIOR,
) -> MemoryTrajectoryResult:
    initial = _snapshot(identity, 0, terminal=False)
    memory = MemoryTrajectory(identity, initial, catalog=_CATALOG, bootstrap=_bootstrap(identity))
    memory.append(_step(identity, initial, progress=progress, behavior=behavior))
    return memory.finalize("terminal", producer=_PRODUCER)


def _with_enemies(snapshot: DecisionSnapshot, count: int) -> DecisionSnapshot:
    scene = snapshot.observation["scene"]
    assert isinstance(scene, dict)
    return replace(snapshot, observation={**snapshot.observation, "scene": {**scene, "battle": _known({
        "enemies": _known([{"key": f"{snapshot.native_revision}:enemy:{index}"} for index in range(count)]),
    })}})


def _write_archive(directory: Path, *, entity_continuity: bool = False) -> tuple[Path, str]:
    identity = _START
    initial = _snapshot(identity, 0, terminal=False)
    if entity_continuity:
        initial = _with_enemies(initial, 3)
    file = directory / "lane-1.jsonl"
    (directory / CATALOG_FILENAME).write_bytes(canonical_json(_CATALOG))
    with (
        ArchiveAssets.open(directory / ASSETS_FILENAME) as assets,
        ArchiveWriter(file, assets, identity, initial, catalog=_CATALOG, bootstrap=_bootstrap(identity)) as writer,
    ):
        input_ = writer.policy_input()
        assert input_ is not None and input_.decision is initial
        step = _step(identity, initial, behavior=replace(_BEHAVIOR, scene_keys=(b"transient-scene-key",)))
        if entity_continuity:
            middle = _with_enemies(_snapshot(identity, 1, terminal=False), 2)
            writer.append(replace(step, after=middle, outcome_source=None, continuity=ArchiveContinuity(
                enemy_pairs=((0, 1), (2, 0)), removed_enemies=(1,),
            )))
            terminal = _snapshot(identity, 2, terminal=True)
            step = replace(step, before=middle, after=terminal, request_id="native-terminal", sequence=4)
        writer.append(step)
        result = writer.finalize("terminal", producer=_PRODUCER, exit={"code": 0, "signal": None})
    assert result.run is not None
    manifest = canonical_json({
        "type": "online_group_summary",
        "assets": {"file": ASSETS_FILENAME},
        "lanes": [{"episodes": [
            {
                "file": file.name, "run_id": identity.run_id, "start_id": identity.start_id,
                "engine": _ENGINE, "game": ORIGINAL_GAME_SHA256, "cold_process_ready": True,
                "reuse_started": False, "terminal_qualification": result.summary["terminal_qualification"],
            },
            {"file": "unrelated-file-does-not-exist.jsonl", "run_id": "unrelated-run"},
        ]}],
    })
    (directory / "summary.json").write_bytes(manifest)
    return file, digest_bytes(manifest)


def test_archive_replays_only_selected_run_with_shared_assets(tmp_path: Path) -> None:
    file, manifest_sha = _write_archive(tmp_path)
    assert b'"scene_keys"' not in file.read_bytes()
    assert len((tmp_path / ASSETS_FILENAME).read_bytes().splitlines()) == 1
    runs, reader = ArchiveReader.load(tmp_path, manifest_sha, (_START.run_id,))
    assert len(runs) == 1
    assert reader.catalog_id == _CATALOG_ID
    assert runs[0].initial.observation == _snapshot(_START, 0, terminal=False).observation
    assert runs[0].score() == 0.0
    assert runs[0].outcome.source == "player_death_completed"
    assert runs[0].policy_decisions[0].behavior == ArchiveBehavior(_POLICY, -0.5)
    assert runs[0].settled_history.entries(0)[0].scene_keys is None


def test_archive_round_trips_revision_bound_entity_continuity(tmp_path: Path) -> None:
    file, manifest_sha = _write_archive(tmp_path, entity_continuity=True)
    runs, _ = ArchiveReader.load(tmp_path, manifest_sha, (_START.run_id,))
    proof = ArchiveContinuity(enemy_pairs=((0, 1), (2, 0)), removed_enemies=(1,))
    assert runs[0].transitions[0].continuity == runs[0].settled_history.entries(0)[0].continuity == proof
    assert runs[0].transitions[1].continuity == ArchiveContinuity()
    assert canonical_json(proof.to_receipt("native-0", "native-1")) in file.read_bytes()


@pytest.mark.parametrize(("old", "new", "error"), [
    (b'"from_revision":"native-0"', b'"from_revision":"wrong"', "bind the native revisions"),
    (b'"after":1,"before":0', b'"after":2,"before":0', "outside the published rows"),
    (b'"removed_enemies":[1]', b'"removed_enemies":[0]', "contradictory enemy removal"),
    (b'"ordered_continuity":"native"', b'"ordered_continuity":"not_provided"', "continuity provenance"),
])
def test_archive_rejects_unbound_entity_continuity(tmp_path: Path, old: bytes, new: bytes, error: str) -> None:
    file, manifest_sha = _write_archive(tmp_path, entity_continuity=True)
    original = file.read_bytes()
    assert old in original
    file.write_bytes(original.replace(old, new, 1))
    with pytest.raises(LiveArchiveError, match=error):
        ArchiveReader.load(tmp_path, manifest_sha, (_START.run_id,))


def _native_packets(*, fused: bool) -> tuple[bytes, ...]:
    from test_native_public_archive import _packet
    from test_typed_publication import _card_fixture, _reward

    initial, middle, terminal = (_reward(f"native-{index}") for index in range(3))
    for decision in (initial, middle, terminal):
        decision.description = "native observation"
    initial.run_start = wire.RunStart(
        seed=_START.seed, character=_START.character, ascension=_START.ascension, act_pool=_START.act_pool,
        rng_mode=_START.rng_mode, rng_implementation=_START.rng_implementation,
    )
    initial.decision, initial.context = "map_select", wire.PublicContext(room_type="Map")
    assert initial.autospire is not None and terminal.autospire is not None
    layout = wire.MapLayout(
        refs=["left", "right"], kinds=["Ancient", "Monster"], rows=[0, 0], cols=[0, 1],
        child_ends=[0, 0], encounter_ids=["", ""], ancient_icon_ids=["", ""],
    )
    layout_id = _layout_digest(layout)
    initial.autospire.map = wire.PublicMap(layout_id=layout_id)
    initial.autospire.legal_actions = [
        wire.LegalMove(
            command=wire.PublicCommand(action="select_map_node", args=wire.MoveArguments(row=0, col=col)),
            parameters=[wire.MoveParameter(role="map_node", argument=Oneof(field="ref", value=ref))],
        )
        for col, ref in enumerate(("left", "right"))
    ]
    terminal.decision, terminal.victory, terminal.outcome_source = "game_over", False, "player_death_completed"
    terminal.autospire.legal_actions.clear()
    terminal.autospire.empty_fields.append(8)
    progress = wire.ExecutionProgress(change=Oneof(field="zero", value=wire.EmptyFact()))
    middle.execution_progress = progress
    advance = wire.PublicAdvance(version=2, start_revision="native-1", stop="terminal", steps=[wire.DecisionStep(
        command=wire.PublicCommand(action="leave_rewards", args=wire.MoveArguments()), after=terminal, completed=True,
        execution_progress=progress,
    )])
    opening = wire.PublicReply(
        body=Oneof(field="decision", value=initial), public_column_epoch=1,
        layouts=[wire.InstalledMap(layout_id=layout_id, layout=layout)],
    )
    _card_fixture(opening, initial, ())
    replies = [opening]
    if fused:
        combined = wire.ActionAdvance(action_after=middle, outcome=Oneof(field="advance", value=advance))
        ending = wire.PublicReply(body=Oneof(field="action_advance", value=combined), public_column_epoch=1)
        _card_fixture(ending, middle, ())
    else:
        direct = wire.PublicReply(body=Oneof(field="decision", value=middle), public_column_epoch=1)
        _card_fixture(direct, middle, ())
        replies.append(direct)
        ending = wire.PublicReply(body=Oneof(field="advance", value=advance), public_column_epoch=1)
    _card_fixture(ending, terminal, ())
    replies.append(ending)
    installed = {asset.columns_id for asset in opening.scene_entity_columns}
    for reply in replies[1:]:
        reply.card_columns.clear()
        reply.scene_entity_columns = [asset for asset in reply.scene_entity_columns if asset.columns_id not in installed]
        installed.update(asset.columns_id for asset in reply.scene_entity_columns)
    return tuple(_packet(reply.to_binary()) for reply in replies)


def _write_native_capture(directory: Path, *, fused: bool) -> tuple[Path, Path, str, VerifiedLiveRun]:
    identity = _START
    file = directory / "lane-1.jsonl"
    native_file = directory / "lane-1.public.pb"
    packets = _native_packets(fused=fused)
    payload = b"".join(packets)
    native_file.write_bytes(payload)
    seal: JSONObject = {
        "file": native_file.name, "byte_count": len(payload), "frame_count": len(packets),
        "prefix_sha256": digest_bytes(payload),
    }
    replies = tuple(iter_native_public_archive(
        native_file, byte_count=len(payload), frame_count=len(packets), prefix_sha256=digest_bytes(payload),
    ))
    opening, direct = replies[:2]
    assert isinstance(opening, TypedDecision)
    if fused:
        assert isinstance(direct, TypedActionAdvance)
        direct, advance = direct.after, direct.advance
    else:
        advance = replies[2]
    assert isinstance(direct, TypedDecision) and isinstance(advance, TypedAdvance)
    initial = Publication.from_typed(opening)
    middle = Publication.from_typed(direct)
    force = AdvanceReceipt.parse(middle, advance)
    terminal = force.final
    publication_id = identity.publication_id(_CATALOG_ID)
    a, _, deck = project_snapshot(initial, DecisionRef(identity.run_id, 0), _CATALOG_ID, publication_id, {})
    b, _, deck = project_snapshot(middle, DecisionRef(identity.run_id, 1), _CATALOG_ID, publication_id, {}, deck)
    c, _, _ = project_snapshot(terminal, DecisionRef(identity.run_id, 2), _CATALOG_ID, publication_id, {}, deck)
    (directory / CATALOG_FILENAME).write_bytes(canonical_json(_CATALOG))
    with (
        ArchiveAssets.open(directory / ASSETS_FILENAME) as assets,
        ArchiveWriter(
            file, assets, identity, a, catalog=_CATALOG, bootstrap=_bootstrap(identity), native_file=native_file.name,
        ) as writer,
    ):
        writer.append(ArchiveTransition(
            a, b, _TRAVEL, "sample", 3, _ENGINE, _ZERO_PROGRESS, behavior=_BEHAVIOR,
            disclosure_coverage="not_provided",
        ))
        sequence = 3 if fused else 4
        command, reply_type = ("action", "action_advance_result") if fused else ("advance", "advance_result")
        writer.record_automatic(sequence, 1, 1, "terminal", reply_type, command=command)
        forced = CompleteAction("leave", scope="rewards")
        writer.append(ArchiveTransition(
            b, c, forced, "forced", sequence, _ENGINE, _ZERO_PROGRESS, automatic_index=0,
            outcome_source="player_death_completed", disclosure_coverage="not_provided",
        ))
        result = writer.finalize("terminal", producer=_PRODUCER, native_archive=seal)
    assert result.run is not None
    manifest = canonical_json({
        "type": "online_group_summary", "assets": {"file": ASSETS_FILENAME},
        "lanes": [{
            "file": file.name, "run_id": identity.run_id, "start_id": identity.start_id,
            "engine": _ENGINE, "game": ORIGINAL_GAME_SHA256, "cold_process_ready": True,
            "reuse_started": False, "terminal_qualification": result.summary["terminal_qualification"],
            "native_archive": result.summary["native_archive"],
        }],
    })
    (directory / "summary.json").write_bytes(manifest)
    return file, native_file, digest_bytes(manifest), result.run


@pytest.mark.parametrize("fused", [False, True])
def test_archive_reads_native_steps_and_python_evidence_through_one_prefix(tmp_path: Path, fused: bool) -> None:
    file, native_file, manifest_sha, live = _write_native_capture(tmp_path, fused=fused)
    sidecar = file.read_bytes()
    assert b'"observation"' not in sidecar and b"native observation" not in sidecar
    assert not (tmp_path / ASSETS_FILENAME).read_bytes()
    with native_file.open("ab") as stream:
        stream.write(b"\x80")  # A partial native packet after the agreed prefix does not contribute to replay.
    (run,), _ = ArchiveReader.load(tmp_path, manifest_sha, (_START.run_id,))
    assert run.score() == 0 and run.outcome.source == "player_death_completed"
    assert run.initial == live.initial
    assert run.transitions == live.transitions
    assert tuple(run.settled_history) == tuple(live.settled_history)
    assert [step.after.native_revision for step in run.transitions] == ["native-1", "native-2"]
    assert run.policy_decisions[0].behavior == _BEHAVIOR
    assert run.transitions[0].action == _TRAVEL
    assert run.transitions[1].automatic_index == 0
    assert run.initial.scene_records is not None and run.initial.scene_records.public_columns
    assert run.transitions[-1].after.scene_records is not None


def test_archive_rejects_native_prefix_and_revision_changes(tmp_path: Path) -> None:
    file, native_file, manifest_sha, _ = _write_native_capture(tmp_path, fused=True)
    raw = native_file.read_bytes()
    assert b"native observation" in raw
    native_file.write_bytes(raw.replace(b"native observation", b"untrue observation", 1))
    with pytest.raises(LiveArchiveError, match="native .*SHA-256|Native .*SHA-256"):
        ArchiveReader.load(tmp_path, manifest_sha, (_START.run_id,))
    native_file.write_bytes(raw)
    sidecar = file.read_bytes()
    assert b'"after_cli_revision":"native-1"' in sidecar
    file.write_bytes(sidecar.replace(b'"after_cli_revision":"native-1"', b'"after_cli_revision":"different"', 1))
    with pytest.raises(LiveArchiveError, match="revision disagrees with its archive binding"):
        ArchiveReader.load(tmp_path, manifest_sha, (_START.run_id,))


def test_archive_does_not_qualify_an_interrupted_unsealed_native_capture(tmp_path: Path) -> None:
    initial = _snapshot(_START, 0, terminal=False)
    with (
        ArchiveAssets.open(tmp_path / ASSETS_FILENAME) as assets,
        ArchiveWriter(
            tmp_path / "lane-1.jsonl", assets, _START, initial, catalog=_CATALOG,
            bootstrap=_bootstrap(_START), native_file="lane-1.public.pb",
        ) as writer,
    ):
        result = writer.finalize("interrupted", producer=_PRODUCER, failure="native reply was not confirmed")
    assert result.run is None
    assert "terminal_qualification" not in result.summary and "native_archive" not in result.summary


def test_archive_rejects_untrusted_manifest(tmp_path: Path) -> None:
    _write_archive(tmp_path)
    with pytest.raises(LiveArchiveError, match="independently recorded digest"):
        ArchiveReader.load(tmp_path, "0" * 64, (_START.run_id,))


@pytest.mark.parametrize(
    ("mutation", "error"),
    [
        ("prefix_whitespace", "digest or terminal qualification"),
        ("missing_summary", "ended before its terminal summary"),
        ("missing_lf", "must end in LF"),
        ("swapped_run", "bound run or publication"),
        ("ambiguous_outcome", "matching native outcome"),
        ("repeated_revision", "Successor did not bind a new decision"),
    ],
)
def test_archive_rejects_damaged_execution(tmp_path: Path, mutation: str, error: str) -> None:
    file, manifest_sha = _write_archive(tmp_path)
    lines = file.read_bytes().splitlines(keepends=True)
    match mutation:
        case "prefix_whitespace":
            lines[0] = b" " + lines[0]
        case "missing_summary":
            lines.pop()
        case "missing_lf":
            lines[-1] = lines[-1].removesuffix(b"\n")
        case "swapped_run":
            lines[2] = lines[2].replace(_START.run_id.encode(), b"another-run")
        case "ambiguous_outcome":
            lines[3] = lines[3].replace(b"player_death_completed", b"run_ended_victory")
        case "repeated_revision":
            lines[3] = lines[3].replace(b'"native-1"', b'"native-0"')
    file.write_bytes(b"".join(lines))
    with pytest.raises(ValueError, match=error):
        ArchiveReader.load(tmp_path, manifest_sha, (_START.run_id,))


def test_archive_detects_used_shared_asset_tampering(tmp_path: Path) -> None:
    _, manifest_sha = _write_archive(tmp_path)
    asset_file = tmp_path / ASSETS_FILENAME
    asset_file.write_bytes(asset_file.read_bytes().replace(b'"sequence":[]', b'"sequence":[0]'))
    with pytest.raises(LiveArchiveError, match="content hash mismatch"):
        ArchiveReader.load(tmp_path, manifest_sha, (_START.run_id,))


def test_archive_rejects_memory_only_group(tmp_path: Path) -> None:
    digest = canonical_json({"type": "online_group_summary", "lanes": []})
    (tmp_path / "summary.json").write_bytes(digest)
    with pytest.raises(LiveArchiveError, match="exported diagnostic capture"):
        ArchiveReader.load(tmp_path, digest_bytes(digest), (_START.run_id,))


def test_memory_closes_after_rejecting_discontinuous_execution() -> None:
    initial = _snapshot(_START, 0, terminal=False)
    memory = MemoryTrajectory(_START, initial, catalog=_CATALOG, bootstrap=_bootstrap(_START))
    assert memory.has_seen_native_revision(initial.native_revision)
    assert memory.history_issue is None
    with pytest.raises(LiveArchiveError, match="invalid native command sequence"):
        memory.append(replace(_step(_START, initial), sequence=2))
    with pytest.raises(LiveArchiveError, match="no longer owns evidence"):
        memory.policy_input()


def test_memory_rejects_invalid_preflight() -> None:
    initial = _snapshot(_START, 0, terminal=False)
    bootstrap = _bootstrap(_START)
    bootstrap["preflight"] = [{"command": "action", "sequence": 1, "response_type": "decision"}]
    with pytest.raises(LiveArchiveError, match="without verified preflight"):
        MemoryTrajectory(_START, initial, catalog=_CATALOG, bootstrap=bootstrap)


def test_memory_accepts_ordered_verified_preflight_before_start() -> None:
    initial = _snapshot(_START, 0, terminal=False)
    bootstrap = _bootstrap(_START)
    bootstrap["preflight"] = [
        {"command": "autospire_runtime_identity", "sequence": 1, "response_type": "runtime_identity"},
        {"command": "autospire_grpo_start", "sequence": 2, "response_type": "grpo_start"},
    ]
    bootstrap["start"] = {"command": "start_run", "sequence": 3, "response_type": "decision"}
    memory = MemoryTrajectory(_START, initial, catalog=_CATALOG, bootstrap=bootstrap)
    assert memory.has_seen_native_revision(initial.native_revision)
    assert memory.policy_input().decision is initial


def test_memory_rejects_rng_receipt_from_a_different_start() -> None:
    initial = _snapshot(_START, 0, terminal=False)
    bootstrap = _bootstrap(_START)
    bootstrap["run_start"] = {**_START.start_receipt, "rng_implementation": "native_v2"}
    with pytest.raises(LiveArchiveError, match="native start receipt disagrees"):
        MemoryTrajectory(_START, initial, catalog=_CATALOG, bootstrap=bootstrap)


def test_memory_reuses_the_retained_deck_across_separately_projected_snapshots() -> None:
    initial = _snapshot(_START, 0, terminal=False)
    step = _step(_START, initial)
    memory = MemoryTrajectory(_START, initial, catalog=_CATALOG, bootstrap=_bootstrap(_START))
    first = initial.observation["player"]
    projected = step.after.observation["player"]
    assert isinstance(first, dict) and isinstance(projected, dict)
    assert first["deck"] == projected["deck"] and first["deck"] is not projected["deck"]
    committed = memory.append(step).observation["player"]
    assert isinstance(committed, dict) and committed["deck"] is first["deck"]
    result = memory.finalize("terminal", producer=_PRODUCER)
    assert result.run is not None


def test_live_policy_history_and_training_share_one_exact_column_buffer() -> None:
    mx = pytest.importorskip("mlx.core", exc_type=ImportError)

    from autospire.config import ModelConfig
    from autospire.mlx_model.inputs import EntityVocabulary, SceneRecords
    from autospire.mlx_model.online import prepare_episode
    from autospire.mlx_model.policy import ScenePolicy
    from autospire.typed_publication import _column_block

    def make_plan():
        block = _column_block("cards", b"unchanged-deck", upgrade=("<i4", pack("<i", 16_777_217)))
        original = _snapshot(_START, 0, terminal=False)
        step = _step(_START, original)
        map_state = _known({"layout": {"act": 1, "nodes": [
            {"position": {"row": 0, "col": column}} for column in (0, 1)
        ]}})
        before = replace(SceneRecords.from_observation({
            "player": {"hp": _known(1)}, "scene": {"type": "map", "map": map_state},
        }), public_columns=(block,))
        after = replace(SceneRecords.from_observation({"player": {"hp": _known(0)}, "scene": {"type": "terminal"}}),
                        public_columns=(block,))
        start = replace(original, scene_records=before)
        memory = MemoryTrajectory(_START, start, catalog=_CATALOG, bootstrap=_bootstrap(_START))
        policy = memory.policy_input()
        assert policy is not None and policy.decision.scene_records is before
        memory.append(replace(step, before=start, after=replace(step.after, scene_records=after)))
        run = memory.finalize("terminal", producer=_PRODUCER).run
        assert run is not None
        settled = tuple(run.settled_history)
        assert settled[0].before_scene is before and settled[0].after_scene is after
        assert settled[0].after_scene.public_columns[0] is before.public_columns[0]
        steps = prepare_episode(run)
        model = ScenePolicy(EntityVocabulary.from_catalog(_CATALOG, _CATALOG_ID),
                            ModelConfig(16, 2, 2, 1, "A | A"))
        return model.prepare_training_batch(((steps, (0,), (True,), True),)), ref(block.numeric["upgrade"])

    with mx.stream(mx.cpu):
        plan, view = make_plan()
    columns = plan.rows[0][0].source.scene.public_columns[0]
    assert columns.nbytes == 4 and columns.numeric["upgrade"] is view()
    assert columns.numeric["upgrade"].tolist() == [16_777_217]
    del columns, plan
    collect()
    assert view() is None


def test_qualification_retains_unknown_progress_and_rejects_slot_swaps() -> None:
    plan = GrpoGroupPlan.create(_START, _CATALOG_ID, group_size=2, policy_seed=17)
    identities = tuple(plan.identity(slot, startup=FRESH_PROCESS) for slot in plan.slots)
    first, second = (
        _finalize_memory(identities[0]),
        _finalize_memory(identities[1], progress=None),
    )
    qualified = qualify_group(plan, (first, second))
    assert qualified.group is None
    assert len(qualified.complete_runs) == 2
    assert qualified.complete_runs[1].score(ArchiveScoreTarget.VICTORY_BINARY) == 0.0
    assert qualified.slots[1].failure_code == "unknown_score"
    swapped = qualify_group(plan, (second, first))
    assert not swapped.complete_runs
    assert [slot.failure_code for slot in swapped.slots] == ["slot_mismatch", "slot_mismatch"]
    binary_plan = replace(plan, score_target=ArchiveScoreTarget.VICTORY_BINARY)
    binary_results = tuple(
        _finalize_memory(binary_plan.identity(slot, startup=FRESH_PROCESS), progress=None)
        for slot in binary_plan.slots
    )
    binary_group = qualify_group(binary_plan, binary_results).group
    assert binary_group is not None and binary_group.scores == (0.0, 0.0)
    assert binary_group.runs == tuple(result.run for result in binary_results)


def test_qualification_keeps_ordered_survivors_in_a_partial_group() -> None:
    plan = GrpoGroupPlan.create(_START, _CATALOG_ID, group_size=3, policy_seed=17)
    results = tuple(
        _finalize_memory(plan.identity(slot, startup=FRESH_PROCESS), **({"progress": None} if index == 1 else {}))
        for index, slot in enumerate(plan.slots)
    )

    qualified = qualify_group(plan, results)

    assert qualified.group is not None and qualified.group.scores == (0.0, 0.0)
    assert qualified.group.runs == (results[0].run, results[2].run)
    assert qualified.complete_runs == tuple(result.run for result in results)
    assert qualified.slots[1].failure_code == "unknown_score"


def test_qualification_requires_frozen_behavior_at_every_policy_decision() -> None:
    plan = GrpoGroupPlan.create(_START, _CATALOG_ID, group_size=2, policy_seed=17)
    identities = tuple(plan.identity(slot, startup=FRESH_PROCESS) for slot in plan.slots)
    results = (
        _finalize_memory(identities[0]),
        _finalize_memory(identities[1], behavior=None),
    )
    qualified = qualify_group(plan, results)
    assert qualified.group is None
    assert qualified.slots[0].score == 0.0
    assert qualified.slots[1].failure_code == "missing_behavior_probability"
    assert len(qualified.complete_runs) == 2


def test_bound_slot_retains_auxiliary_history_when_behavior_is_missing() -> None:
    plan = GrpoGroupPlan.create(_START, _CATALOG_ID, group_size=2, policy_seed=17)
    planned, other = plan.slots
    settled = _finalize_memory(plan.identity(planned, startup=FRESH_PROCESS), behavior=None)
    result = BoundSlotResult(
        {}, settled.run, plan.plan_id, planned, "terminal", None,
        settled.steps, settled.policy_decisions, settled.missing_behavior,
    )

    report, run = qualify_slot(plan, planned, result)
    assert report.failure_code == "missing_behavior_probability" and report.score is None
    assert report.steps == 1 and report.policy_decisions == 1
    assert run is not None and run.settled_history.count == 1

    report, run = qualify_slot(plan, other, result)
    assert report.failure_code == "slot_mismatch" and run is None


def test_streaming_slot_qualification_keeps_one_trajectory_at_a_time() -> None:
    plan = GrpoGroupPlan.create(_START, _CATALOG_ID, group_size=256, policy_seed=77)
    reports = []
    for slot in plan.slots:
        result = _finalize_memory(plan.identity(slot, startup=FRESH_PROCESS))
        report, run = qualify_slot(plan, slot, result)
        assert run is not None and report.score == 0
        reports.append(report)
        del run, result

    assert qualified_scores(plan, reports) == (0.0,) * 256
    with pytest.raises(LiveArchiveError, match="original GRPO slot in order"):
        qualified_scores(plan, reports[::-1])
    with pytest.raises(LiveArchiveError, match="original GRPO slot in order"):
        qualified_scores(plan, reports[:-1])
    other_target = replace(plan, score_target=ArchiveScoreTarget.VICTORY_BINARY)
    with pytest.raises(LiveArchiveError, match="original GRPO slot in order"):
        qualified_scores(other_target, reports)


@pytest.mark.metal
@pytest.mark.parametrize(("budget", "history_budget", "handoff_capacity"), [
    (0, 64 * 1024 * 1024, 1024 * 1024), (1, 64 * 1024 * 1024, 1024 * 1024),
    (32, 64 * 1024 * 1024, 1024 * 1024),
    (32, 1024, 1024 * 1024), (32, 64 * 1024 * 1024, 0),
])
def test_verified_run_reuses_online_inputs_and_rebuilds_terminal_labels(
    budget: int, history_budget: int, handoff_capacity: int,
) -> None:
    import mlx.core as mx

    from autospire.actions import PENDING_CARDS, ActionRoot, CardSelection
    from autospire.config import ModelConfig
    from autospire.mlx_model.inputs import EntityAddress, EntityVocabulary
    from autospire.mlx_model.online import OnlinePolicy, prepare_episode
    from autospire.mlx_model.policy import ScenePolicy

    cards = ("a", "b", "c")
    finite = ActionSpace([ActionRoot(action=CompleteAction("leave", scope="room")),
                          ActionRoot(action=CompleteAction("end_turn"))])
    forced = ActionSpace([ActionRoot(action=CompleteAction("end_turn"))])
    combination = ActionSpace([ActionRoot(composition=PENDING_CARDS)], {
        PENDING_CARDS: CardSelection(cards, 2, 3, ordered=True),
    })

    def snapshot(revision: int, space: ActionSpace | None) -> DecisionSnapshot:
        initial = _snapshot(_START, revision, terminal=space is None)
        player = initial.observation["player"]
        assert isinstance(player, dict)
        scene = initial.observation["scene"]
        assert isinstance(scene, dict)
        if space is combination:
            scene = {"type": "card_select", "selection": {"candidates": [
                {"kind": "inline", "card": {"key": key}} for key in cards
            ]}}
        return replace(initial, actions=space, observation={
            "player": {
                **player, "hp": _known(30 - revision), "combat": {"state": "not_applicable"},
                "deck": _known({"kind": "inline", "value": {"groups": []}}),
            },
            "scene": {**scene, "battle": {"state": "not_applicable"}},
        })

    async def exercise() -> None:
        mx.random.seed(104)
        vocabulary = EntityVocabulary.from_catalog(_CATALOG, _CATALOG_ID)
        model = ScenePolicy(vocabulary, ModelConfig(16, 2, 2, 1, "A | A"))
        model.host.reset_training_cache(1024 * 1024)
        mx.eval(model.parameters())
        snapshots = [snapshot(index, space) for index, space in enumerate((finite, forced, combination, finite, None))]
        memory = MemoryTrajectory(_START, snapshots[0],
                                  catalog=_CATALOG, bootstrap=_bootstrap(_START))
        async with OnlinePolicy(
            model, wait_seconds=0, preparation_workers=0, episode_preparation_cache_entries=budget,
            history_cache_bytes=history_budget,
        ) as online:
            stale = memory.policy_input()
            assert stale is not None
            origin_keys: dict[int, tuple[bytes, ...]] = {}
            for index, successor in enumerate(snapshots[1:]):
                state = memory.policy_input()
                assert state is not None and state.decision.actions is not None
                if state.decision.actions.has_choice:
                    sample = await online.choose(state, index)
                    assert sample.scene_keys
                    origin_keys[state.decision.ref.revision] = sample.scene_keys
                    action = sample.action
                    behavior = ArchiveBehavior(_POLICY, sample.log_probability, scene_keys=sample.scene_keys)
                    cached = online._cache[_START.run_id]
                    assert cached.indexed is not None and cached.indexed.ref is state.decision.ref
                    assert online._cache_bytes <= history_budget
                else:
                    action, behavior = state.decision.actions.forced_action, None
                    assert action is not None
                memory.append(ArchiveTransition(
                    state.decision, successor, action, f"request-{index}", index + 3, _ENGINE, _ZERO_PROGRESS,
                    behavior=behavior, outcome_source="player_death_completed" if index == 3 else None,
                ))
            with pytest.raises(ValueError, match="older than the slot's cached revision"):
                await online.choose(stale, 0)
            assert online._cache[_START.run_id].boundary is snapshots[3].ref
            online.finish(_START.run_id)
            result = memory.finalize("terminal", producer=_PRODUCER)
            run = result.run
            assert run is not None and run.score(ArchiveScoreTarget.VICTORY_BINARY) == 0.0
            assert [(entry.before.revision, entry.after.revision) for entry in run.settled_history] == [(0, 2), (2, 3), (3, 4)]
            assert set(origin_keys) == {0, 2, 3}
            expected = prepare_episode(run)
            if not handoff_capacity:
                model.host.reset_training_cache(handoff_capacity)
            with online.episode_preparation(run.identity.run_id) as reuse:
                actual = prepare_episode(run, reuse=reuse)
                assert actual == expected
                final_hp = actual[-1].targets[EntityAddress("player", 0)].components[0].record.fields["hp"]
                assert final_hp == _known(26)
                retained_revisions: set[int] = set()
                for step, entry in zip(actual, run.settled_history, strict=True):
                    retained = reuse.boundary(entry.before)
                    if retained is not None and retained.decision is not None:
                        assert retained.decision.scene_tokens is None
                        retained_revisions.add(entry.before.revision)
                    if handoff_capacity and retained is not None and retained.settled is not None:
                        columns = model.host.history(step.history_tokens)
                        assert columns is retained.settled.columns
                        assert not columns.records.present.flags.writeable
                    del retained
                if budget > 1:
                    assert reuse.indexes_reused == 3
                    assert reuse.histories_reused == 2
                    assert reuse.columns_admitted == (2 if handoff_capacity else 0)
                    assert retained_revisions == {0, 2, 3}
                else:
                    assert reuse.indexes_reused < 3
                    assert retained_revisions == ({3} if budget else set())
                    if budget:
                        assert online._reuse["evictions"] > 0
                assert reuse.scene_keys_transferred == 3
            assert not reuse.boundaries
            for step, offline, entry in zip(actual, expected, run.settled_history, strict=True):
                assert step.scene_keys is offline.scene_keys is entry.scene_keys is origin_keys[entry.before.revision]
            assert not online._cache
            assert online._reuse["online_indexes_built"] == 3
            assert online._reuse["online_indexes_reused"] == 2

            policy, _ = model.training_losses(
                actual, positions=(0, 1, 2), include_policy=(True, True, True), include_difference=False,
            )
            for model_logp, row in zip(policy, run.policy_decisions, strict=True):
                assert model_logp is not None and row.behavior is not None
                assert model_logp.item() == pytest.approx(row.behavior.log_probability, abs=1e-5)

    asyncio.run(exercise())
