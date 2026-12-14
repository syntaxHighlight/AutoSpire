"""Summarize one fresh online training run without replaying any episodes."""

from collections import Counter
from math import isclose
from pathlib import Path
from typing import Any

from autospire.config import flag, integer, real, string
from autospire.json_types import json_object, load_json

type Row = dict[str, Any]

_SERVICE_MS = (
    "root_prepare_service_ms", "settled_prepare_service_ms", "settled_prepare_await_ms", "settled_prepare_overlap_ms",
    "sample_service_ms", "host_prepare_service_ms", "device_service_ms",
)


def _read(path: Path) -> Row:
    return json_object(load_json(path.read_bytes()), str(path))


def _events(experiment: Path) -> tuple[Row, list[Row], list[Row]]:
    with (experiment / "events.jsonl").open("rb") as stream:
        events: list[Row] = [json_object(load_json(line), "event") for line in stream]
    starts = [e for e in events if e["type"] == "rloo_started"]
    if len(starts) != 1 or starts[0]["completed_rounds"] != 0 or starts[0]["optimizer_updates"] != 0:
        raise ValueError("Expected one fresh training run")
    config = starts[0]
    count = integer(config, "rounds")
    expected = list(range(1, count + 1))
    for kind in ("rloo_round_started", "rloo_update_started", "rloo_round_committed"):
        if [integer(e, "round") for e in events if e["type"] == kind] != expected:
            raise ValueError(f"Incomplete or out-of-order {kind} series")
    commits = [e for e in events if e["type"] == "rloo_round_committed"]
    finals = [e for e in events if e["type"] == "rloo_checkpoint_saved" and e["reason"] == "final"]
    if len(finals) != 1 or finals[0]["round"] != count or finals[0]["policy_id"] != commits[-1]["policy_id"]:
        raise ValueError("Missing or inconsistent final checkpoint event")
    evaluations = [e for e in events if e["type"] == "rloo_evaluation"]
    # Character panels share the Actor and can finish in any order.
    pending: set[tuple[int, str | None]] = set()
    for event in events:
        if event["type"] in ("rloo_evaluation_started", "rloo_evaluation"):
            panel = (event["round"], event.get("character"))
            if event["type"] == "rloo_evaluation_started":
                if panel in pending:
                    raise ValueError("Duplicate evaluation start")
                pending.add(panel)
            elif panel not in pending:
                raise ValueError("Unexpected evaluation result")
            else:
                pending.remove(panel)
    if pending:
        raise ValueError("Incomplete evaluation")
    for event in events:
        if event["type"] == "rloo_stopping" or event["type"].endswith(("_failed", "_error")) or event.get("reason") == "interrupt":
            raise ValueError(f"Training stopped or failed: {event['type']}")
    if any(e["status"] != "completed" or e["attempts"] != e["verified_terminal_runs"] for e in evaluations):
        raise ValueError("Evaluation failed or did not reach terminal states")
    return config, commits, evaluations


def _slots(directory: Path, config: Row, policy: str) -> list[Row]:
    slots = []
    seen: set[str] = set()
    for i in range(1, integer(config, "groups_per_round") + 1):
        group = _read(directory / f"group-{i}" / "summary.json")
        grpo = group["grpo"]
        if group["model"]["policy_id"] != policy or len(grpo["slots"]) != integer(config, "group_size"):
            raise ValueError(f"Inconsistent group evidence in {directory}")
        if grpo["retried_slots"] or grpo["failures"]:
            raise ValueError(f"Failed or retried training slots in {directory}: {grpo['failures']} {grpo['retry_reasons']}")
        for index, slot in enumerate(grpo["slots"]):
            run = string(slot, "run_id")
            if run in seen or integer(slot, "group_slot", minimum=0) != index:
                raise ValueError("Duplicate or out-of-order training slot")
            seen.add(run)
            if slot["stop"] != "terminal" or slot["failure_code"] is not None:
                raise ValueError(f"Failed or truncated training slot in {directory}: {slot['stop']}")
            slots.append({"group": i, "slot": index, "run_id": run, "steps": integer(slot, "steps", minimum=0),
                          "policy_decisions": integer(slot, "policy_decisions", minimum=0)})
    return slots


def _round(experiment: Path, config: Row, event: Row, before: int) -> Row:
    # The event path may be relative to the training command's working directory.
    source = Path(string(event, "metrics"))
    if source.name != "metrics.json" or not source.parent.name.startswith("attempt-"):
        raise ValueError(f"Invalid metrics path: {source}")
    path = experiment / "rollouts" / source.parent.name / source.name
    data = _read(path)
    summary = event["summary"]
    index = event["round"]
    lag = integer(event, "policy_lag", minimum=0)
    if (data["round"] != index or data["summary"] != summary
            or data["behaviorPolicyID"] != event["behavior_policy_id"]
            or data["behaviorOptimizerUpdates"] != event["behavior_optimizer_updates"]
            or data["learnerOptimizerUpdatesBefore"] != before
            or lag != before - data["behaviorOptimizerUpdates"] or lag != data["policyLag"]
            or lag > config["max_policy_lag"]):
        raise ValueError(f"Inconsistent round or policy evidence in {path}")
    metric, = data["metrics"]
    updated = flag(metric, "didUpdate", None)
    eligible = integer(metric, "policyDecisionCount", minimum=0)
    active = integer(metric, "policyObjectiveDecisionCount", minimum=0)
    decisions = integer(event, "committed_policy_decisions", minimum=0)
    if (updated != summary["did_update"] or event["optimizer_updates"] != before + updated
            or active > eligible or decisions != (active if updated else 0)):
        raise ValueError(f"Inconsistent committed decisions or update in {path}")
    slots = _slots(path.parent, config, data["behaviorPolicyID"])
    if len(slots) != summary["planned_runs"] or len(slots) != summary["valid_runs"]:
        raise ValueError(f"Incomplete rollouts in {path}")
    substantive = sum(s["policy_decisions"] for s in slots)
    actor = data["onlineRecipeBatching"]
    prefixes = integer(actor, "prefix_requests", minimum=0)
    forced = integer(actor, "forced_prefixes", minimum=0)
    if (eligible != substantive or forced > prefixes or integer(actor, "requests") - prefixes + forced != substantive
            or any(s["steps"] < s["policy_decisions"] for s in slots)):
        raise ValueError(f"Inconsistent root decision counts in {path}")
    interval = real(event, "commit_interval_seconds")
    capture = real(summary, "capture_seconds")
    update = real(summary, "update_seconds")
    overlap = real(event, "capture_update_overlap_seconds")
    if (not interval or not capture or not update or overlap > capture
            or overlap != data["captureUpdateOverlapSeconds"] or capture != data["captureAndQualificationWallSeconds"]
            or update != data["updateWallSeconds"]):
        raise ValueError(f"Inconsistent timing in {path}")
    return {
        "round": index, "policy_lag": lag, "did_update": updated, "slots": slots,
        "trusted_successors": sum(s["steps"] for s in slots),
        "substantive_decisions": substantive,
        "eligible_policy_decisions": eligible, "committed_policy_decisions": decisions,
        "commit_interval_seconds": interval, "capture_seconds": capture, "update_seconds": update,
        "capture_update_overlap_seconds": overlap, "checkpoint_seconds": real(event, "checkpoint_wall_seconds"),
        "device_batches": integer(metric, "deviceBatchCount", minimum=0),
        "max_episode_batch_width": integer(metric, "maxEpisodeBatchWidth", minimum=0),
        "estimated_peak_active_bytes": integer(metric, "estimatedPeakActiveBytes", minimum=0),
        "round_peak_active_bytes": integer(event, "round_peak_mlx_active_bytes", minimum=0),
        "actor": data["onlineRecipeBatching"],
    }


def _actor(rows: list[Row]) -> Row:
    widths: Counter[str] = Counter()
    wait = 0.0
    for row in rows:
        actor = row["actor"]
        histogram = actor["batch_widths"]
        requests = integer(actor, "requests")
        batches = sum(integer(histogram, w) for w in histogram)
        if (any(int(w) <= 0 for w in histogram) or batches != integer(actor, "batches")
                or sum(int(w) * n for w, n in histogram.items()) != requests):
            raise ValueError("Inconsistent actor batch histogram")
        widths.update(histogram)
        wait += real(actor, "mean_queue_wait_ms") * requests
    total = sum(int(w) * n for w, n in widths.items())
    return {
        "requests": total, "batches": widths.total(), "batch_widths": dict(widths),
        "mean_batch_width": total / widths.total(), "mean_queue_wait_ms": wait / total,
        **{key: sum(real(r["actor"], key) for r in rows) for key in _SERVICE_MS},
    }


def summarize_online(experiment: Path, warmup: int, drain: int = 0) -> Row:
    """Measure completed policy work over consecutive commit intervals, including idle rounds."""
    setup = experiment / "setup.json"
    if setup.exists() and _read(setup)["args"].get("timeline"):
        raise ValueError("Diagnostic timeline runs cannot measure throughput")
    return _summarize(experiment, warmup, drain)


def _summarize(experiment: Path, warmup: int, drain: int = 0) -> Row:
    try:
        config, commits, evaluations = _events(experiment)
        if drain < 0 or not 0 <= warmup < len(commits) - drain or config["max_policy_lag"] not in (0, 1):
            raise ValueError("Require Lag 0 or 1 and at least one round after warmup and drain")
        rows: list[Row] = []
        before = 0
        previous_elapsed = None
        for event in commits:
            row = _round(experiment, config, event, before)
            elapsed = real(event, "elapsed_seconds")
            interval = row["commit_interval_seconds"]
            wall = real(event, "round_wall_seconds")
            rate = real(event, "committed_policy_decisions_per_second")
            if (wall < row["capture_seconds"] + row["update_seconds"] - 1e-6
                    or interval > elapsed or interval < row["update_seconds"]
                    or (previous_elapsed is not None and not isclose(elapsed - previous_elapsed, interval, abs_tol=1e-6))
                    or not isclose(rate, row["committed_policy_decisions"] / interval)):
                raise ValueError("Inconsistent commit clock or decision throughput")
            previous_elapsed = elapsed
            before = event["optimizer_updates"]
            previous = rows[-1]["update_seconds"] if rows and config["max_policy_lag"] else 0
            if row["capture_update_overlap_seconds"] > previous:
                raise ValueError("Capture overlap exceeds previous update")
            rows.append(row)
        measured = rows[warmup:len(rows) - drain]
        actor = _actor(measured)
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError(f"Malformed online evidence in {experiment}: {error}") from error
    totals = {key: sum(row[key] for row in measured) for key in (
        "trusted_successors", "substantive_decisions", "eligible_policy_decisions", "committed_policy_decisions",
        "commit_interval_seconds", "capture_seconds", "update_seconds", "capture_update_overlap_seconds",
        "checkpoint_seconds", "device_batches",
    )}
    decisions = totals["committed_policy_decisions"]
    updates = sum(row["did_update"] for row in measured)
    return {
        "configuration": config, "warmup_rounds": warmup, "drain_rounds": drain, "rounds": rows, "measured_rounds": len(measured),
        "updates": updates, "no_update_rounds": len(measured) - updates, **totals,
        "committed_policy_decisions_per_second": decisions / totals["commit_interval_seconds"],
        "update_decisions_per_second": decisions / totals["update_seconds"],
        "capture_decisions_per_second": totals["substantive_decisions"] / totals["capture_seconds"],
        "max_episode_batch_width": max(row["max_episode_batch_width"] for row in measured),
        "actor": actor, "evaluations": evaluations,
        "memory": {key: max(row[key] for row in measured) for key in ("round_peak_active_bytes", "estimated_peak_active_bytes")},
        "notes": [
            "Commit intervals exclude startup and post-final work. Intervening evaluations and checkpoints are included.",
            "Skipped updates contribute zero objective decisions and retain their full commit and learner intervals.",
            "Capture overlap belongs to the incoming round and may cross the warmup boundary.",
            "Actor services overlap. Device service includes scheduling and readback. GPU utilization is unmeasured.",
            "Peak active bytes are sampled on MPS, allocator peaks on CUDA and unavailable (zero) on CPU.",
            "Trusted successors count settled steps. Native pool steps include prefixes and are cumulative per pool.",
        ],
    }
