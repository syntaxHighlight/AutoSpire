"""Final reports must reject stale or inconsistent dataset artifacts."""

import gzip
import hashlib
import json
from pathlib import Path

import pytest

from autospire.replay.validation.acceptance import build_report
from autospire.replay.validation.statistics import stop_category


@pytest.mark.parametrize("error", ["worker_timeout", "worker_error: crashed", "worker_output_error: missing"])
@pytest.mark.parametrize("only_failure", [False, True])
def test_report_counts_worker_without_committed_bundle(tmp_path, error, only_failure):
    test_report_validates_source_and_samples(tmp_path, None)
    manifest_path = tmp_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    failed_source = {**manifest["runs"][0], "run_hash": "b"}
    manifest["runs"] = [failed_source] if only_failure else [*manifest["runs"], failed_source]
    manifest_path.write_text(json.dumps(manifest))
    summary = tmp_path / "conversion-summary.json"
    rows = [] if only_failure else json.loads(summary.read_text())
    rows.append({"run_hash": "b", "samples": 0, "error": error})
    summary.write_text(json.dumps(rows))
    # A stale bundle is not evidence for this attempt and must not be read.
    (tmp_path / "converted/b.samples.jsonl.gz").write_bytes(b"stale")
    report = build_report(tmp_path)
    assert report["categories"]["execution_error"] == 1
    assert report["counts"]["input_runs"] == len(rows)
    assert report["counts"]["samples"] == (0 if only_failure else 1)
    assert report["counts"]["completed_combats"] == (0 if only_failure else 1)
    assert report["counts"]["full_runs"] == (0 if only_failure else 1)
    if only_failure:
        assert "converter_sha256" not in report
    Path(failed_source["path"]).write_bytes(gzip.compress(b"changed"))
    with pytest.raises(ValueError, match="Source evidence missing or changed"):
        build_report(tmp_path)


@pytest.mark.parametrize("extra", [{"samples": 1}, {"samples": False}, {"success": True},
                                  {"source_sha256": "wrong"}, {"error": "worker_unknown"}])
def test_worker_failure_cannot_bypass_result_validation(tmp_path, extra):
    test_report_validates_source_and_samples(tmp_path, None)
    row = {"run_hash": "a", "samples": 0, "error": "worker_timeout", **extra}
    (tmp_path / "conversion-summary.json").write_text(json.dumps([row]))
    with pytest.raises(ValueError):
        build_report(tmp_path)


@pytest.mark.parametrize("error", ["not terminal", "missing terminal"])
def test_restart_failure_is_not_classified_as_source_without_ending(error):
    assert (
        stop_category(
            {
                "error": error,
                "restart_error": "restart: unsupported room",
            }
        )
        == "restart_validation_failure"
    )
    assert stop_category({"error": error}) == "nonterminal_recording"


@pytest.mark.parametrize(
    "fault", [None, "source", "duplicate", "excluded", "profile", "noncombat_count", "boundary"]
)
def test_report_validates_source_and_samples(tmp_path, fault):
    raw = b'{"t":"header"}\n'
    source = tmp_path / "raw.gz"
    source.write_bytes(gzip.compress(raw))
    digest = hashlib.sha256(raw).hexdigest()
    (tmp_path / "manifest.json").write_text(
        json.dumps({"runs": [{"run_hash": "a", "path": str(source), "sha256": digest}]})
    )
    profile = {"unlock_profile": "all", "origin": "default"}
    row = {
        "run_hash": "a",
        "source_sha256": digest,
        "replay_eligibility_version": 1,
        "converter_sha256": "v1",
        "engine_fingerprint": {"engine": "a"},
        "samples": 1,
        "completed_combats": 1,
        "replay_profile": profile,
        "success": True,
        "victory": False,
    }
    sample = {"observation": {}, "replay_profile": profile}
    if fault == "source":
        row["source_sha256"] = "wrong"
    if fault == "excluded":
        row["excluded"] = True
    if fault == "profile":
        sample["replay_profile"] = {"unlock_profile": "other"}
    if fault in {"noncombat_count", "boundary"}:
        row.update(noncombat_samples=1, last_sequence=10)
        if fault == "boundary":
            sample.update(
                sample_scope="noncombat",
                validation_scope="following_checked_combat",
                sequence=5,
                validated_at_sequence=11,
            )
    (tmp_path / "converted").mkdir()
    (tmp_path / "converted/a.samples.jsonl.gz").write_bytes(
        gzip.compress((json.dumps(sample) + "\n").encode())
    )
    (tmp_path / "conversion-summary.json").write_text(
        json.dumps([row, row] if fault == "duplicate" else [row])
    )
    if fault:
        with pytest.raises(ValueError):
            build_report(tmp_path)
    else:
        report = build_report(tmp_path)
        assert report["counts"]["full_runs"] == 1
        assert report["counts"]["full_victory_runs"] == 0
        assert report["counts"]["full_death_runs"] == 1
        assert report["categories"] == {"complete": 1}


@pytest.mark.parametrize("fault", [None, "missing_metadata", "sample_metadata"])
def test_unknown_environment_report_is_explicit_and_checks_sample_tags(tmp_path, fault):
    test_report_validates_source_and_samples(tmp_path, None)
    summary_path = tmp_path / "conversion-summary.json"
    rows = json.loads(summary_path.read_text())
    admission = {
        "environment": "unknown",
        "unknown_environment_headers": [0],
        "recorder_versions": [6, 7],
    }
    rows[0].update(replay_eligibility_version=2, source_admission=admission)
    if fault == "missing_metadata":
        rows[0].pop("source_admission")
    summary_path.write_text(json.dumps(rows))
    sample_path = tmp_path / "converted/a.samples.jsonl.gz"
    sample = json.loads(gzip.decompress(sample_path.read_bytes()))
    if fault != "sample_metadata":
        sample["source_admission"] = admission
    sample_path.write_bytes(gzip.compress((json.dumps(sample) + "\n").encode()))
    with pytest.raises(ValueError, match="Unscreened"):
        build_report(tmp_path)
    if fault:
        with pytest.raises(ValueError):
            build_report(tmp_path, allow_unknown_environment=True)
    else:
        report = build_report(tmp_path, allow_unknown_environment=True)
        assert report["contains_unknown_environment_candidates"] is True


@pytest.mark.parametrize(
    "component",
    [
        "admission",
        "hp_adapter",
        "terminal_adapter",
        "gold_adapter",
        "energy_adapter",
        "shop_relic_adapter",
        "potion_selection_adapter",
        "creature_adapter",
        "potion_use_adapter",
        "power_potion_adapter",
        "preplay_adapter",
        "potion_marker_adapter",
        "effect_potion_adapter",
        "turn_end_card_adapter",
        "deck_identity_adapter",
        "reward_checkpoint_adapter",
        "in_process_checkpoint_adapter",
    ],
)
def test_report_rejects_mixed_admission_policies(tmp_path, component):
    test_report_validates_source_and_samples(tmp_path, None)
    manifest_path = tmp_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["runs"].append({**manifest["runs"][0], "run_hash": "b"})
    manifest_path.write_text(json.dumps(manifest))
    summary_path = tmp_path / "conversion-summary.json"
    rows = json.loads(summary_path.read_text())
    rows.append({**rows[0], "run_hash": "b"})
    for row, policy in zip(rows, ("old", "new")):
        row["source_admission"] = {"policy_sha256": policy if component == "admission" else "same"}
        row["legacy_hp_adapter_sha256"] = policy if component == "hp_adapter" else "same"
        row["terminal_adapter_sha256"] = policy if component == "terminal_adapter" else "same"
        row["gold_adapter_sha256"] = policy if component == "gold_adapter" else "same"
        row["energy_adapter_sha256"] = policy if component == "energy_adapter" else "same"
        row["shop_relic_adapter_sha256"] = policy if component == "shop_relic_adapter" else "same"
        row["potion_selection_adapter_sha256"] = (
            policy if component == "potion_selection_adapter" else "same"
        )
        row["creature_adapter_sha256"] = policy if component == "creature_adapter" else "same"
        row["potion_use_adapter_sha256"] = policy if component == "potion_use_adapter" else "same"
        row["power_potion_adapter_sha256"] = (
            policy if component == "power_potion_adapter" else "same"
        )
        row["preplay_adapter_sha256"] = policy if component == "preplay_adapter" else "same"
        row["potion_marker_adapter_sha256"] = (
            policy if component == "potion_marker_adapter" else "same"
        )
        row["effect_potion_adapter_sha256"] = (
            policy if component == "effect_potion_adapter" else "same"
        )
        row["turn_end_card_adapter_sha256"] = (
            policy if component == "turn_end_card_adapter" else "same"
        )
        row["deck_identity_adapter_sha256"] = (
            policy if component == "deck_identity_adapter" else "same"
        )
        if component == "reward_checkpoint_adapter":
            row["reward_checkpoint_execution_fingerprint"] = {
                name: ("a" if policy == "old" else "b") * 64
                for name in ("execution", "validator", "plan", "client")
            }
        if component == "in_process_checkpoint_adapter":
            row["in_process_checkpoint_execution_fingerprint"] = {
                name: ("a" if policy == "old" else "b") * 64 for name in ("execution", "client")
            }
        sample = {
            "observation": {},
            "replay_profile": row["replay_profile"],
            "source_admission": row["source_admission"],
        }
        (tmp_path / "converted" / f"{row['run_hash']}.samples.jsonl.gz").write_bytes(
            gzip.compress((json.dumps(sample) + "\n").encode())
        )
    summary_path.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="Mixed"):
        build_report(tmp_path)


@pytest.mark.parametrize("fault", [None, "missing", "partial", "invalid_sha", "bool_mode"])
def test_reward_recovery_report_requires_complete_version_evidence(tmp_path, fault):
    test_report_validates_source_and_samples(tmp_path, None)
    path = tmp_path / "conversion-summary.json"
    rows = json.loads(path.read_text())
    fingerprint = {name: "a" * 64 for name in ("execution", "validator", "plan", "client")}
    rows[0].update(
        reward_checkpoint_recovery=True, reward_checkpoint_execution_fingerprint=fingerprint
    )
    if fault == "missing":
        rows[0].pop("reward_checkpoint_execution_fingerprint")
    elif fault == "partial":
        fingerprint.pop("client")
    elif fault == "invalid_sha":
        fingerprint["validator"] = "unknown"
    elif fault == "bool_mode":
        rows[0]["reward_checkpoint_recovery"] = 1
    path.write_text(json.dumps(rows))
    if fault:
        with pytest.raises(ValueError, match="reward checkpoint"):
            build_report(tmp_path)
    else:
        report = build_report(tmp_path)
        assert report["reward_checkpoint_execution_fingerprint"] == fingerprint
        assert report["counts"]["full_runs"] == 1


@pytest.mark.parametrize("present", [False, True])
def test_saved_epoch_rebind_requires_candidate_module_fingerprint(tmp_path, present):
    test_reward_recovery_report_requires_complete_version_evidence(tmp_path, None)
    path = tmp_path / "conversion-summary.json"
    rows = json.loads(path.read_text())
    rows[0]["reward_checkpoint_execution"] = {
        "saved": {"source_lineage": {"mode": "saved_epoch_rebind"}}
    }
    if present:
        rows[0]["reward_checkpoint_execution_fingerprint"]["remap_candidates"] = "b" * 64
    path.write_text(json.dumps(rows))
    if present:
        assert (
            build_report(tmp_path)["reward_checkpoint_execution_fingerprint"]["remap_candidates"]
            == "b" * 64
        )
    else:
        with pytest.raises(ValueError, match="remap candidate fingerprint"):
            build_report(tmp_path)


@pytest.mark.parametrize(
    "fault", [None, "missing", "partial", "invalid_sha", "bool_mode", "without_reward"]
)
def test_in_process_recovery_report_requires_complete_version_evidence(tmp_path, fault):
    test_reward_recovery_report_requires_complete_version_evidence(tmp_path, None)
    path = tmp_path / "conversion-summary.json"
    rows = json.loads(path.read_text())
    fingerprint = {name: "a" * 64 for name in ("execution", "client")}
    rows[0].update(
        in_process_checkpoint_recovery=True, in_process_checkpoint_execution_fingerprint=fingerprint
    )
    if fault == "missing":
        rows[0].pop("in_process_checkpoint_execution_fingerprint")
    elif fault == "partial":
        fingerprint.pop("client")
    elif fault == "invalid_sha":
        fingerprint["execution"] = "unknown"
    elif fault == "bool_mode":
        rows[0]["in_process_checkpoint_recovery"] = 1
    elif fault == "without_reward":
        rows[0]["reward_checkpoint_recovery"] = False
    path.write_text(json.dumps(rows))
    if fault:
        with pytest.raises(ValueError, match="in-process checkpoint"):
            build_report(tmp_path)
    else:
        report = build_report(tmp_path)
        assert report["in_process_checkpoint_execution_fingerprint"] == fingerprint
        assert report["counts"]["full_runs"] == 1


@pytest.mark.parametrize(
    "fault",
    [None, "missing_chain", "default_limit", "bool_limit", "over_limit", "disabled", "extra_load"],
)
def test_reward_chain_report_binds_limit_and_implementation(tmp_path, fault):
    test_reward_recovery_report_requires_complete_version_evidence(tmp_path, None)
    path = tmp_path / "conversion-summary.json"
    rows = json.loads(path.read_text())
    row = rows[0]
    row["reward_checkpoint_reload_limit"] = 2
    row["reward_checkpoint_execution_fingerprint"].update(remap_candidates="b" * 64, chain="c" * 64)
    row["reward_checkpoint_execution"] = {"steps": [{}, {}], "executed_reloads": [{}, {}]}
    if fault == "missing_chain":
        row["reward_checkpoint_execution_fingerprint"].pop("chain")
    elif fault == "default_limit":
        row.pop("reward_checkpoint_reload_limit")
    elif fault == "bool_limit":
        row["reward_checkpoint_reload_limit"] = True
    elif fault == "over_limit":
        row["reward_checkpoint_reload_limit"] = 3
    elif fault == "disabled":
        row["reward_checkpoint_recovery"] = False
    elif fault == "extra_load":
        row["reward_checkpoint_execution"]["executed_reloads"].append({})
    path.write_text(json.dumps(rows))
    if fault:
        with pytest.raises(ValueError, match="reward checkpoint"):
            build_report(tmp_path)
    else:
        report = build_report(tmp_path)
        assert report["reward_checkpoint_reload_limit"] == 2
        assert report["reward_checkpoint_execution_fingerprint"]["chain"] == "c" * 64


def test_nested_saved_epoch_rebind_requires_candidate_fingerprint(tmp_path):
    test_reward_recovery_report_requires_complete_version_evidence(tmp_path, None)
    path = tmp_path / "conversion-summary.json"
    rows = json.loads(path.read_text())
    rows[0]["reward_checkpoint_execution"] = {
        "steps": [{"saved": {"source_lineage": {"mode": "saved_epoch_rebind"}}}]
    }
    path.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="remap candidate fingerprint"):
        build_report(tmp_path)


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "missing",
        "partial",
        "invalid_sha",
        "bool_mode",
        "without_reward",
        "wrong_limit",
        "with_in_process",
        "second_load",
        "disabled_load",
    ],
)
def test_external_combat_recovery_report_requires_mode_and_fingerprints(tmp_path, fault):
    test_reward_chain_report_binds_limit_and_implementation(tmp_path, None)
    path = tmp_path / "conversion-summary.json"
    rows = json.loads(path.read_text())
    row = rows[0]
    row.update(
        external_combat_checkpoint_recovery=True,
        external_combat_checkpoint_execution_fingerprint={
            "execution": "d" * 64,
            "client": "e" * 64,
        },
        external_combat_checkpoint_execution={"executed_reloads": [{}]},
    )
    if fault == "missing":
        row.pop("external_combat_checkpoint_execution_fingerprint")
    elif fault == "partial":
        row["external_combat_checkpoint_execution_fingerprint"].pop("client")
    elif fault == "invalid_sha":
        row["external_combat_checkpoint_execution_fingerprint"]["execution"] = "invalid"
    elif fault == "bool_mode":
        row["external_combat_checkpoint_recovery"] = 1
    elif fault in {"without_reward", "wrong_limit"}:
        row["reward_checkpoint_execution"] = {}
        row["reward_checkpoint_reload_limit"] = 1
        if fault == "without_reward":
            row["reward_checkpoint_recovery"] = False
    elif fault == "with_in_process":
        row["in_process_checkpoint_recovery"] = True
        row["in_process_checkpoint_execution_fingerprint"] = {
            "execution": "f" * 64,
            "client": "a" * 64,
        }
    elif fault == "second_load":
        row["external_combat_checkpoint_execution"]["executed_reloads"].append({})
    elif fault == "disabled_load":
        row["external_combat_checkpoint_recovery"] = False
    path.write_text(json.dumps(rows))
    if fault:
        with pytest.raises(ValueError, match="external combat checkpoint"):
            build_report(tmp_path)
    else:
        report = build_report(tmp_path)
        assert report["external_combat_checkpoint_recovery"] is True
        assert report["external_combat_checkpoint_execution_fingerprint"]["execution"] == "d" * 64


@pytest.mark.parametrize(
    "fault", [None, "over_budget", "bool_budget", "missing_helper", "disabled_external"]
)
def test_generic_checkpoint_report_checks_shared_budget_not_fixed_sequence(tmp_path, fault):
    test_external_combat_recovery_report_requires_mode_and_fingerprints(tmp_path, None)
    path = tmp_path / "conversion-summary.json"
    rows = json.loads(path.read_text())
    row = rows[0]
    row.update(recovery_session=True, checkpoint_reload_limit=5, reward_checkpoint_reload_limit=5)
    for key in (
        "reward_checkpoint_execution_fingerprint",
        "external_combat_checkpoint_execution_fingerprint",
    ):
        row[key].update(session="a" * 64, cleanup="b" * 64)
    row["external_combat_checkpoint_execution"]["executed_reloads"] = [{}, {}, {}]
    if fault == "over_budget":
        row["checkpoint_reload_limit"] = 4
    elif fault == "bool_budget":
        row["checkpoint_reload_limit"] = True
    elif fault == "missing_helper":
        row["external_combat_checkpoint_execution_fingerprint"].pop("cleanup")
    elif fault == "disabled_external":
        row["external_combat_checkpoint_recovery"] = False
    path.write_text(json.dumps(rows))
    if fault:
        with pytest.raises(ValueError, match="checkpoint"):
            build_report(tmp_path)
    else:
        report = build_report(tmp_path)
        assert report["checkpoint_reload_limit"] == 5
        assert report["recovery_session"] is True


def test_generic_checkpoint_report_allows_combat_first(tmp_path):
    test_generic_checkpoint_report_checks_shared_budget_not_fixed_sequence(tmp_path, None)
    path = tmp_path / "conversion-summary.json"
    rows = json.loads(path.read_text())
    row = rows[0]
    row.update(
        reward_checkpoint_recovery=False,
        reward_checkpoint_reload_limit=1,
        reward_checkpoint_execution={},
    )
    path.write_text(json.dumps(rows))
    assert build_report(tmp_path)["external_combat_checkpoint_recovery"] is True


def test_generic_budget_supersedes_legacy_reward_option(tmp_path):
    test_generic_checkpoint_report_checks_shared_budget_not_fixed_sequence(tmp_path, None)
    path = tmp_path / "conversion-summary.json"
    rows = json.loads(path.read_text())
    rows[0]["reward_checkpoint_reload_limit"] = 1
    path.write_text(json.dumps(rows))
    assert build_report(tmp_path)["checkpoint_reload_limit"] == 5


@pytest.mark.parametrize("kind", ["reward", "in_process"])
def test_generic_report_rejects_disabled_adapter_loads(tmp_path, kind):
    test_generic_checkpoint_report_checks_shared_budget_not_fixed_sequence(tmp_path, None)
    path = tmp_path / "conversion-summary.json"
    rows = json.loads(path.read_text())
    rows[0][f"{kind}_checkpoint_recovery"] = False
    rows[0][f"{kind}_checkpoint_execution"] = {"executed_reloads": [{}]}
    path.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="checkpoint"):
        build_report(tmp_path)


def test_new_reward_chain_supports_positive_budget_without_external_mode(tmp_path):
    test_reward_chain_report_binds_limit_and_implementation(tmp_path, None)
    path = tmp_path / "conversion-summary.json"
    rows = json.loads(path.read_text())
    row = rows[0]
    row["reward_checkpoint_reload_limit"] = 3
    row["reward_checkpoint_execution_fingerprint"].update(session="a" * 64, cleanup="b" * 64)
    row["reward_checkpoint_execution"]["executed_reloads"].append({})
    path.write_text(json.dumps(rows))
    assert build_report(tmp_path)["reward_checkpoint_reload_limit"] == 3


@pytest.mark.parametrize("fault", [None, "not_selected", "unified_disabled", "wrong_count"])
def test_unified_selected_legacy_execution_is_distinct_from_requested_cli_flag(tmp_path, fault):
    test_generic_checkpoint_report_checks_shared_budget_not_fixed_sequence(tmp_path, None)
    path = tmp_path / "conversion-summary.json"
    rows = json.loads(path.read_text())
    row = rows[0]
    row["recovery_session"] = True
    row["in_process_checkpoint_recovery"] = False
    row["in_process_checkpoint_execution"] = {"executed_reloads": [{}]}
    row["checkpoint_reload_limit"] = 8
    row["recovery_strategy"] = dict(
        selected="legacy_in_process",
        samples_spliced=False,
        attempts=[
            dict(
                strategy="legacy_in_process",
                samples=row["samples"],
                completed_combats=row["completed_combats"],
            )
        ],
    )
    if fault == "not_selected":
        row["recovery_strategy"]["selected"] = "reconstruction"
    elif fault == "unified_disabled":
        row["recovery_session"] = False
    elif fault == "wrong_count":
        row["recovery_strategy"]["attempts"][0]["samples"] += 1
    path.write_text(json.dumps(rows))
    if fault:
        with pytest.raises(ValueError):
            build_report(tmp_path)
    else:
        build_report(tmp_path)


@pytest.mark.parametrize("fault", [None, "later_source", "restart", "proof", "scope"])
def test_completed_exit_recording_is_separate_from_terminal_game(tmp_path, fault):
    end = dict(
        t="end", s=10, terminal_reason="left_run", capture_status="complete", is_game_over=False
    )
    if fault == "later_source":
        end["s"] = 12
    raw = (json.dumps(end) + "\n").encode()
    source = tmp_path / "raw.gz"
    source.write_bytes(gzip.compress(raw))
    digest = hashlib.sha256(raw).hexdigest()
    profile = {"unlock_profile": "all", "origin": "default"}
    row = dict(
        run_hash="a",
        source_sha256=digest,
        replay_eligibility_version=1,
        converter_sha256="v1",
        engine_fingerprint={"engine": "a"},
        samples=1,
        completed_combats=0,
        noncombat_samples=1,
        replay_profile=profile,
        success=False,
        victory=None,
        recording_complete=True,
        last_sequence=10,
        error="not terminal",
        recording_end=dict(sequence=10, decision="map_select", origin="checked_recording_exit_v1"),
    )
    if fault == "restart":
        row["restart_error"] = "room identity changed"
    if fault == "proof":
        row["recording_end"]["sequence"] = 9
    sample = dict(
        observation={},
        replay_profile=profile,
        sample_scope="noncombat",
        sequence=9,
        validation_scope="recording_end",
        validated_at_sequence=10,
    )
    if fault == "scope":
        sample["validation_scope"] = "full_run"
    (tmp_path / "manifest.json").write_text(
        json.dumps({"runs": [dict(run_hash="a", path=str(source), sha256=digest)]})
    )
    (tmp_path / "conversion-summary.json").write_text(json.dumps([row]))
    (tmp_path / "converted").mkdir()
    (tmp_path / "converted/a.samples.jsonl.gz").write_bytes(
        gzip.compress((json.dumps(sample) + "\n").encode())
    )
    if fault:
        with pytest.raises(ValueError):
            build_report(tmp_path)
    else:
        report = build_report(tmp_path)
        assert report["counts"]["complete_recording_runs"] == 1
        assert report["counts"]["complete_exit_runs"] == 1
        assert report["counts"]["full_runs"] == 0
        assert report["counts"]["full_victory_runs"] == 0
        assert report["categories"] == {"complete_recording_exit": 1}


@pytest.mark.parametrize("fault", [None, "not_selected", "fingerprint", "budget", "wrong_count"])
def test_unified_combat_checkpoint_requires_selected_strategy_and_budget(tmp_path, fault):
    test_generic_checkpoint_report_checks_shared_budget_not_fixed_sequence(tmp_path, None)
    path = tmp_path / "conversion-summary.json"
    rows = json.loads(path.read_text())
    row = rows[0]
    row.update(
        recovery_session=True,
        checkpoint_recovery=False,
        checkpoint_reload_limit=8,
        checkpoint_execution={"executed_reloads": [{}]},
        checkpoint_execution_fingerprint={
            k: "a" * 64 for k in ("execution", "checkpoint", "plan", "opening_rng", "client")
        },
        recovery_strategy=dict(
            selected="legacy_combat_checkpoint",
            samples_spliced=False,
            attempts=[
                dict(
                    strategy="legacy_combat_checkpoint",
                    samples=row["samples"],
                    completed_combats=row["completed_combats"],
                )
            ],
        ),
    )
    if fault == "not_selected":
        row["recovery_strategy"]["selected"] = "reconstruction"
    elif fault == "fingerprint":
        row.pop("checkpoint_execution_fingerprint")
    elif fault == "budget":
        row["checkpoint_execution"]["executed_reloads"] = [{}] * 9
    elif fault == "wrong_count":
        row["recovery_strategy"]["attempts"][0]["samples"] += 1
    path.write_text(json.dumps(rows))
    if fault:
        with pytest.raises(ValueError):
            build_report(tmp_path)
    else:
        assert build_report(tmp_path)["checkpoint_execution_fingerprint"]["execution"] == "a" * 64
