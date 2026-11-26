"""Archive source binding and online rollout qualification use the same evidence."""

import asyncio
from dataclasses import replace
from pathlib import Path

import pytest

from autospire.actions import ActionSpace, CompleteAction
from autospire.archive import ArchiveAssets, ArchiveReader, ArchiveWriter
from autospire.history import DecisionRef, DecisionSnapshot
from autospire.identity import canonical_json, content_id, digest_bytes
from autospire.json_types import JSONObject, JSONValue
from autospire.publication import NativeMilestones
from autospire.qualification import (
    BoundSlotResult,
    GrpoGroupPlan,
    qualified_scores,
    qualify_group,
    qualify_slot,
)
from autospire.trajectory import (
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


def _write_archive(directory: Path) -> tuple[Path, str]:
    identity = _START
    initial = _snapshot(identity, 0, terminal=False)
    file = directory / "lane-1.jsonl"
    (directory / CATALOG_FILENAME).write_bytes(canonical_json(_CATALOG))
    with (
        ArchiveAssets.open(directory / ASSETS_FILENAME) as assets,
        ArchiveWriter(file, assets, identity, initial, catalog=_CATALOG, bootstrap=_bootstrap(identity)) as writer,
    ):
        input_ = writer.policy_input()
        assert input_ is not None and input_.decision is initial
        writer.append(_step(identity, initial))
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
    _, manifest_sha = _write_archive(tmp_path)
    assert len((tmp_path / ASSETS_FILENAME).read_bytes().splitlines()) == 1
    runs, reader = ArchiveReader.load(tmp_path, manifest_sha, (_START.run_id,))
    assert len(runs) == 1
    assert reader.catalog_id == _CATALOG_ID
    assert runs[0].initial.observation == _snapshot(_START, 0, terminal=False).observation
    assert runs[0].score() == 0.0
    assert runs[0].outcome.source == "player_death_completed"
    assert runs[0].policy_decisions[0].behavior == ArchiveBehavior(_POLICY, -0.5)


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


def test_memory_accepts_verified_model_plan_install_before_start() -> None:
    initial = _snapshot(_START, 0, terminal=False)
    bootstrap = _bootstrap(_START)
    bootstrap["preflight"] = [
        {"command": "autospire_runtime_identity", "sequence": 1, "response_type": "runtime_identity"},
        {"command": "autospire_install_encoding_plan", "sequence": 2, "response_type": "encoding_plan_installed"},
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
@pytest.mark.parametrize(("budget", "history_budget"), [
    (1, 64 * 1024 * 1024), (32, 64 * 1024 * 1024), (32, 1024),
])
def test_verified_run_reuses_online_inputs_and_rebuilds_terminal_labels(budget: int, history_budget: int) -> None:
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
        model = ScenePolicy(vocabulary, ModelConfig(16, 2, 2, 1, 1, 1, history_architecture="gru"))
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
            for index, successor in enumerate(snapshots[1:]):
                state = memory.policy_input()
                assert state is not None and state.decision.actions is not None
                if state.decision.actions.has_choice:
                    sample = await online.choose(state, index)
                    action, behavior = sample.action, ArchiveBehavior(_POLICY, sample.log_probability)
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
            expected = prepare_episode(run)
            with online.episode_preparation(run.identity.run_id) as reuse:
                actual = prepare_episode(run, reuse=reuse)
                assert actual == expected
                final_hp = actual[-1].targets[EntityAddress("player", 0)].components[0].record.fields["hp"]
                assert final_hp == _known(26)
                if budget > 1:
                    assert reuse.indexes_reused == 3
                    assert reuse.histories_reused == reuse.columns_admitted == 2
                    for step, entry in zip(actual, run.settled_history, strict=True):
                        retained = reuse.boundary(entry.before)
                        if retained is not None and retained.settled is not None:
                            columns = model.host.history(step.history_tokens)
                            assert columns is retained.settled.columns
                            assert not columns.records.present.flags.writeable
                else:
                    assert online._reuse["evictions"] > 0
                    assert reuse.indexes_reused < 3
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
