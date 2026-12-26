"""Summarize one fresh online training run without replaying any episodes."""

import hashlib
import json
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
    "native_take_ms", "native_wait_ms", "native_submit_ms",
)


def _read(path: Path) -> Row:
    return json_object(load_json(path.read_bytes()), str(path))


def _events(experiment: Path) -> tuple[Row, list[Row], list[Row]]:
    with (experiment / "events.jsonl").open("rb") as stream:
        events: list[Row] = [json_object(load_json(line), "event") for line in stream]
    starts = [e for e in events if e["type"] == "rloo_started"]
    if len(starts) != 1:
        raise ValueError("Expected one training run")
    config = starts[0]
    start_round = integer(config, "completed_rounds", minimum=0)
    count = integer(config, "rounds")
    expected = list(range(start_round + 1, count + 1))
    for kind in ("rloo_round_started", "rloo_update_started", "rloo_round_committed"):
        series = [e for e in events if e["type"] == kind]
        if [integer(e, "round") for e in series] != expected:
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


def _slots(
    directory: Path, config: Row, index: int, policy: str, seen: set[str], openings: dict[str, tuple[str, int]],
) -> list[Row]:
    slots = []
    groups = _read(directory / "groups.json")["groups"]
    if not isinstance(groups, list) or len(groups) != integer(config, "groups_per_round"):
        raise ValueError(f"Incomplete group evidence in {directory}")
    for i, manifest in enumerate(groups, 1):
        if not isinstance(manifest, dict):
            raise ValueError(f"Incomplete group {i} in {directory}")
        group = manifest["group"]
        lanes = manifest["lanes"]
        if (manifest["model"]["policy_id"] != policy or len(group["slots"]) != integer(config, "group_size", minimum=2)
                or len(lanes) != len(group["slots"])):
            raise ValueError(f"Inconsistent group evidence in {directory}")
        if group["retried_slots"] or group["retry_reasons"] or group["failures"]:
            raise ValueError(f"Failed or retried training slots in {directory}: {group['failures']} {group['retry_reasons']}")
        first = lanes[0]
        seed = string(first, "seed")
        opening = (string(first, "character"), integer(first, "ascension", minimum=0))
        if seed != f"GRP-{int(config['training_seed']):X}-{index}-{i}" or seed in openings:
            raise ValueError(f"Invalid group seed {seed}")
        openings[seed] = opening
        for position, (slot, lane) in enumerate(zip(group["slots"], lanes, strict=True)):
            run = string(slot, "run_id")
            if lane["run_id"] != run or lane["seed"] != seed or (lane["character"], lane["ascension"]) != opening:
                raise ValueError(f"Inconsistent group opening in {directory}")
            if run in seen or integer(slot, "group_slot", minimum=0) != position:
                raise ValueError("Duplicate or out-of-order training slot")
            seen.add(run)
            if (slot["stop"] != "terminal" or slot["failure_code"] is not None
                    or lane["stop"] != "terminal" or lane["failure"] is not None):
                raise ValueError(f"Failed or truncated training slot in {directory}: {slot['stop']}")
            steps = integer(slot, "steps", minimum=0)
            decisions = integer(slot, "policy_decisions", minimum=0)
            counts = lane.get("counts")
            if (not isinstance(counts, dict) or steps != integer(counts, "trusted_successors", minimum=0)
                    or decisions != integer(counts, "substantive", minimum=0) or decisions > steps):
                raise ValueError(f"Inconsistent slot counts in {directory}")
            slots.append({"group": i, "slot": position, "run_id": run, "steps": steps, "policy_decisions": decisions})
    return slots


def _round(
    experiment: Path, config: Row, event: Row, behavior_policy: str, behavior_updates: int,
    learner_before: int, ppo_epochs: int, seen: set[str], openings: dict[str, tuple[str, int]],
) -> Row:
    # The event path may be relative to the training command's working directory.
    source = Path(string(event, "metrics"))
    if source.name != "metrics.json" or not source.parent.name.startswith("attempt-"):
        raise ValueError(f"Invalid metrics path: {source}")
    path = experiment / "rollouts" / source.parent.name / source.name
    data = _read(path)
    summary = event["summary"]
    index = event["round"]
    if (data["round"] != index or data["summary"] != summary
            or data["behaviorPolicyID"] != behavior_policy or event["behavior_policy_id"] != behavior_policy
            or data["behaviorOptimizerUpdates"] != behavior_updates or event["behavior_optimizer_updates"] != behavior_updates
            or data["learnerOptimizerUpdatesBefore"] != learner_before):
        raise ValueError(f"Inconsistent round or policy evidence in {path}")
    updated = flag(summary, "did_update", None)
    eligible = integer(summary, "policy_decision_count", minimum=0)
    active = integer(summary, "policy_objective_decision_count", minimum=0)
    decisions = integer(event, "committed_policy_decisions", minimum=0)
    after_updates = integer(event, "optimizer_updates", minimum=0)
    delta = after_updates - learner_before
    valid_delta = (delta == 0) if not updated else (1 <= delta <= ppo_epochs)
    if (not valid_delta or active > eligible or decisions != (active if updated else 0)):
        raise ValueError(f"Inconsistent committed decisions or update in {path}")
    slots = _slots(path.parent, config, index, behavior_policy, seen, openings)
    if (len(slots) != summary["planned_runs"] or len(slots) != summary["terminal_runs"]
            or len(slots) != summary["valid_runs"] or summary["budget_exhausted"]):
        raise ValueError(f"Incomplete rollouts in {path}")
    substantive = sum(s["policy_decisions"] for s in slots)
    actor = data["onlineRecipeBatching"]
    if eligible != substantive or integer(actor, "requests", minimum=0) != substantive:
        raise ValueError(f"Inconsistent root decision counts in {path}")
    interval = real(event, "commit_interval_seconds")
    capture = real(summary, "capture_seconds")
    update = real(summary, "update_seconds")
    if (not interval or not capture or not update or capture != data["captureAndQualificationWallSeconds"]
            or update != data["updateWallSeconds"]):
        raise ValueError(f"Inconsistent timing in {path}")
    return {
        "round": index, "did_update": updated, "optimizer_updates": after_updates, "slots": slots,
        "terminal_runs": summary["terminal_runs"],
        "budget_exhausted": summary["budget_exhausted"], "valid_runs": summary["valid_runs"],
        "committed_policy_decisions_per_second": decisions / interval,
        "trusted_successors": sum(s["steps"] for s in slots),
        "substantive_decisions": substantive,
        "eligible_policy_decisions": eligible, "committed_policy_decisions": decisions,
        "commit_interval_seconds": interval, "capture_seconds": capture, "update_seconds": update,
        "checkpoint_seconds": real(event, "checkpoint_wall_seconds"),
        "device_batches": integer(summary, "device_batch_count", minimum=0),
        "max_episode_batch_width": integer(summary, "max_episode_batch_width", minimum=0),
        "estimated_peak_active_bytes": integer(summary, "estimated_peak_active_bytes", minimum=0),
        "round_peak_active_bytes": integer(event, "round_peak_device_active_bytes", minimum=0),
        "actor": data["onlineRecipeBatching"],
        **{k: summary[k] for k in (
            "critic_explained_variance", "policy_loss", "critic_value_loss", "mean_progress",
            "actor_gradient_norm", "actor_gradient_clip_scale", "critic_gradient_norm", "critic_gradient_clip_scale",
            
            "difference_loss", "difference_grad_cos", "difference_grad_conflict_fraction",
            "difference_grad_raw_ratio", "difference_grad_effective_ratio",
        )},
        "critic_visible": summary.get("critic_visible"),
        **({"memory_calibrator": summary["memory_calibrator"]} if "memory_calibrator" in summary else {}),
    }


def _actor(rows: list[Row]) -> Row:
    widths: Counter[str] = Counter()
    triggers: Counter[str] = Counter()
    replays: Counter[str] = Counter()
    valid: Counter[str] = Counter()
    capacity: Counter[str] = Counter()
    eager = 0
    wait: float | None = 0.0
    for row in rows:
        actor = row["actor"]
        histogram = actor["batch_widths"]
        requests = integer(actor, "requests", minimum=0)
        batches = sum(integer(histogram, w) for w in histogram)
        if (any(int(w) <= 0 for w in histogram) or batches != integer(actor, "batches", minimum=0)
                or sum(int(w) * n for w, n in histogram.items()) != requests):
            raise ValueError("Inconsistent actor batch histogram")
        if sum(actor["batch_triggers"].values()) != batches:
            raise ValueError("Inconsistent actor batch triggers")
        triggers.update(actor["batch_triggers"])
        widths.update(histogram)
        if actor["mean_queue_wait_ms"] is None:
            wait = None
        elif wait is not None:
            wait += real(actor, "mean_queue_wait_ms") * requests
        fallback = integer(actor, "resident_eager_batches", minimum=0)
        eager += fallback
        replay_count = 0
        for bucket, usage in actor["graph_buckets"].items():
            count = integer(usage, "replays")
            used = integer(usage, "valid_rows")
            slots = integer(usage, "capacity_rows")
            if not bucket.strip() or slots <= 0 or used > slots:
                raise ValueError("Inconsistent actor graph rows")
            replay_count += count
            replays[bucket] += count
            valid[bucket] += used
            capacity[bucket] += slots
        if replay_count + fallback > batches:
            raise ValueError("Inconsistent actor graph batch counts")
    total = sum(int(w) * n for w, n in widths.items())
    batches = widths.total()
    graph_rows = valid.total()
    graph_capacity = capacity.total()
    return {
        "requests": total, "batches": batches, "batch_widths": dict(widths),
        "batch_triggers": dict(triggers),
        "mean_batch_width": total / batches if batches else 0.0,
        "mean_queue_wait_ms": wait / total if wait is not None and total else None,
        "width_le_4_fraction": sum(n for w, n in widths.items() if int(w) <= 4) / batches if batches else 0.0,
        "resident_eager_batches": eager,
        "graph_replays": replays.total(), "graph_valid_rows": graph_rows, "graph_capacity_rows": graph_capacity,
        "graph_fill_fraction": graph_rows / graph_capacity if graph_capacity else None,
        "graph_buckets": {
            bucket: {
                "replays": count, "valid_rows": valid[bucket], "capacity_rows": capacity[bucket],
                "fill_fraction": valid[bucket] / capacity[bucket],
            }
            for bucket, count in replays.items()
        },
        **{
            key: sum(real(r["actor"], key) for r in rows) if all(r["actor"][key] is not None for r in rows) else None
            for key in _SERVICE_MS
        },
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
        if drain < 0 or not 0 <= warmup < len(commits) - drain:
            raise ValueError("Require at least one round after warmup and drain")
        rows: list[Row] = []
        initial_updates = integer(config, "optimizer_updates", minimum=0)
        async_lag = 1
        ppo_epochs = integer(config, "ppo_epochs") if "ppo_epochs" in config else 1
        policy_history: list[tuple[str, int]] = [(string(config, "policy_id"), initial_updates)]
        learner_updates = initial_updates
        seen: set[str] = set()
        openings: dict[str, tuple[str, int]] = {}
        eval_rounds = {integer(e, "round", minimum=0) for e in evaluations}
        previous_elapsed = None
        for k, event in enumerate(commits):
            if k > 0 and integer(commits[k - 1], "round", minimum=0) in eval_rounds:
                behavior_policy, behavior_updates = policy_history[-1]
            else:
                behavior_policy, behavior_updates = policy_history[max(0, k - async_lag)]
            row = _round(
                experiment, config, event, behavior_policy, behavior_updates,
                learner_updates, ppo_epochs, seen, openings,
            )
            elapsed = real(event, "elapsed_seconds")
            interval = row["commit_interval_seconds"]
            wall = real(event, "round_wall_seconds")
            rate = real(event, "committed_policy_decisions_per_second")
            min_wall = row["capture_seconds"] + row["update_seconds"]
            if (wall < min_wall - 1e-6
                    or interval > elapsed + 1e-6
                    or (previous_elapsed is not None and not isclose(elapsed - previous_elapsed, interval, abs_tol=1e-6))
                    or not isclose(rate, row["committed_policy_decisions"] / interval)):
                raise ValueError("Inconsistent commit clock or decision throughput")
            previous_elapsed = elapsed
            if row["did_update"]:
                learner_updates = row["optimizer_updates"]
                policy_history.append((string(event, "policy_id"), learner_updates))
            else:
                if event["policy_id"] != policy_history[-1][0]:
                    raise ValueError("Policy changed without an update")
                policy_history.append((policy_history[-1][0], learner_updates))
            rows.append(row)
        ordered = [(key, *opening) for key, opening in openings.items()]
        measured = rows[warmup:len(rows) - drain]
        actor = _actor(measured)
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError(f"Malformed online evidence in {experiment}: {error}") from error
    totals = {key: sum(row[key] for row in measured) for key in (
        "trusted_successors", "substantive_decisions", "eligible_policy_decisions", "committed_policy_decisions",
        "commit_interval_seconds", "capture_seconds", "update_seconds",
        "checkpoint_seconds", "device_batches",
    )}
    decisions = totals["committed_policy_decisions"]
    updates = sum(row["did_update"] for row in measured)
    visible_rows = [row["critic_visible"] for row in measured if isinstance(row.get("critic_visible"), dict)]
    critic_visible_summary = (
        {
            "reused_rows": sum(int(v["reused_rows"]) for v in visible_rows),
            "compared_rows": sum(int(v["compared_rows"]) for v in visible_rows),
            "max_stored_rows": max(int(v["stored_rows"]) for v in visible_rows),
            "max_capacity": max(int(v["capacity"]) for v in visible_rows),
            "rounds_with_reuse": sum(int(v["reused_rows"]) > 0 for v in visible_rows),
        }
        if visible_rows else None
    )
    return {
        "opening_sha256": hashlib.sha256(json.dumps(ordered).encode()).hexdigest(),
        "verification": {
            "terminal_runs": sum(r["terminal_runs"] for r in rows),
            "budget_exhausted": sum(r["budget_exhausted"] for r in rows),
        },
        "configuration": config, "warmup_rounds": warmup, "drain_rounds": drain, "rounds": rows, "measured_rounds": len(measured),
        "updates": updates, "no_update_rounds": len(measured) - updates, **totals,
        "critic_visible": critic_visible_summary,
        "committed_policy_decisions_per_second": decisions / totals["commit_interval_seconds"],
        "update_decisions_per_second": decisions / totals["update_seconds"],
        "capture_decisions_per_second": totals["substantive_decisions"] / totals["capture_seconds"],
        "max_episode_batch_width": max(row["max_episode_batch_width"] for row in measured),
        "actor": actor, "evaluations": evaluations,
        "memory": {key: max(row[key] for row in measured) for key in ("round_peak_active_bytes", "estimated_peak_active_bytes")},
        "notes": [
            "Commit intervals exclude startup and post-final work. Intervening evaluations and checkpoints are included.",
            "Skipped updates contribute zero objective decisions and retain their full commit and learner intervals.",
            "Actor timings are overlapping host intervals. Sample service is device-thread wall time. "
            "Native wait includes future waits and graph readback. Null timings are unmeasured. GPU kernel time is unmeasured.",
            "Graph fill counts used backbone rows including summaries over replayed bucket capacity. Eager batches are excluded.",
            "Peak active bytes are allocator peaks on CUDA and unavailable (zero) on CPU.",
            "Trusted successors count settled steps. Native pool steps include forced settlement and are cumulative per pool.",
        ],
    }


def _gpu_window(bench: Row, gpu: Row | None) -> Row:
    if gpu is None:
        return {}
    if gpu.get("measurement") != {k: bench[k] for k in ("warmup_rounds", "measured_rounds", "drain_rounds")}:
        raise ValueError("GPU telemetry does not match the benchmark window")
    return gpu["window"]


def format_run_summary(label: str, bench: Row, gpu_summary: Row | None = None, setup: Row | None = None) -> str:
    """Format one completed online benchmark run into a compact multi-line report."""
    env = (setup or {}).get("environment") or bench.get("environment") or {}
    device = env.get("device", "unknown")
    hardware = env.get("accelerator") or env.get("architecture")
    description = f"{device} ({hardware})" if hardware else device
    mem = bench.get("memory") or {}
    vis = bench.get("critic_visible")
    win = _gpu_window(bench, gpu_summary)
    upd_gpu = (gpu_summary or {}).get("updates") or {}
    gib = 1024**3
    lines = [
        f"=== {label} ===",
        f"  Device: {description} | rounds={bench.get('measured_rounds')} "
        f"(warmup={bench.get('warmup_rounds')}, drain={bench.get('drain_rounds')}) | "
        f"opening={str(bench.get('opening_sha256', ''))[:12]}",
        f"  Throughput: {bench['committed_policy_decisions_per_second']:.1f} dec/s "
        f"(update={bench['update_decisions_per_second']:.1f}/s, capture={bench['capture_decisions_per_second']:.1f}/s)",
        f"  Timing (sum): interval={bench['commit_interval_seconds']:.2f}s "
        f"capture={bench['capture_seconds']:.2f}s update={bench['update_seconds']:.2f}s",
    ]
    verified = bench["verification"]
    lines.append(
        f"  Verified runs: terminal={verified['terminal_runs']} budget_exhausted={verified['budget_exhausted']}"
    )
    if isinstance(vis, dict):
        lines.append(
            f"  VisibleRound: reused_rows={vis.get('reused_rows', 0)} "
            f"max_stored={vis.get('max_stored_rows', 0)} rounds_with_reuse={vis.get('rounds_with_reuse', 0)}"
        )
    if win:
        parts = []
        if win.get("utilization.gpu") is not None:
            parts.append(f"window_gpu={win['utilization.gpu']:.1f}%")
        if upd_gpu.get("utilization.gpu") is not None:
            parts.append(f"update_gpu={upd_gpu['utilization.gpu']:.1f}%")
        if win.get("power.draw") is not None:
            parts.append(f"power={win['power.draw']:.1f}W")
        if win.get("memory.used") is not None:
            parts.append(f"vram={win['memory.used']:.0f}MiB")
        if parts:
            lines.append("  Telemetry: " + " ".join(parts))
    memory = [f"peak_rss={bench.get('process_peak_rss_bytes', 0) / gib:.2f}GiB"]
    if device.partition(":")[0] == "cuda" and "round_peak_active_bytes" in mem:
        memory.append(f"peak_vram_alloc={mem['round_peak_active_bytes'] / gib:.2f}GiB")
    lines.append("  Memory: " + " ".join(memory))
    return "\n".join(lines)


def format_ab_summary(
    base_label: str,
    base_bench: Row,
    cand_label: str,
    cand_bench: Row,
    base_gpu: Row | None = None,
    cand_gpu: Row | None = None,
) -> str:
    """Compare identical opening sequences, measured commit windows and group sizes."""
    if string(base_bench, "opening_sha256") != string(cand_bench, "opening_sha256"):
        raise ValueError(
            f"A/B opening mismatch: base={base_bench['opening_sha256']} != cand={cand_bench['opening_sha256']}"
        )
    base_config = json_object(base_bench.get("configuration"), "base configuration")
    cand_config = json_object(cand_bench.get("configuration"), "candidate configuration")
    for field, minimum in (("groups_per_round", 1), ("group_size", 2)):
        if integer(base_config, field, minimum=minimum) != integer(cand_config, field, minimum=minimum):
            raise ValueError(f"A/B {field} mismatch: base={base_config[field]} != cand={cand_config[field]}")
    for field, minimum in (("warmup_rounds", 0), ("measured_rounds", 1), ("drain_rounds", 0)):
        if integer(base_bench, field, minimum=minimum) != integer(cand_bench, field, minimum=minimum):
            raise ValueError(f"A/B window mismatch for {field}: base={base_bench[field]} != cand={cand_bench[field]}")
    base_start = integer(base_config, "completed_rounds", minimum=0) if "completed_rounds" in base_config else 0
    cand_start = integer(cand_config, "completed_rounds", minimum=0) if "completed_rounds" in cand_config else 0
    if base_start != cand_start:
        raise ValueError(f"A/B start round mismatch: base={base_start} != cand={cand_start}")
    rounds = base_bench["warmup_rounds"] + base_bench["measured_rounds"] + base_bench["drain_rounds"]
    if any(
        integer(config, "rounds") - start != rounds
        for config, start in ((base_config, base_start), (cand_config, cand_start))
    ):
        raise ValueError("A/B window inconsistent with configured rounds")

    def pct(old: float, new: float) -> str:
        return f"{((new - old) / old) * 100:+.1f}%" if old else "n/a"

    rows = [
        ("dec/s (committed)", base_bench["committed_policy_decisions_per_second"], cand_bench["committed_policy_decisions_per_second"]),
        ("dec/s (update)", base_bench["update_decisions_per_second"], cand_bench["update_decisions_per_second"]),
        ("dec/s (capture)", base_bench["capture_decisions_per_second"], cand_bench["capture_decisions_per_second"]),
        ("interval_s (sum)", base_bench["commit_interval_seconds"], cand_bench["commit_interval_seconds"]),
        ("update_s (sum)", base_bench["update_seconds"], cand_bench["update_seconds"]),
        ("capture_s (sum)", base_bench["capture_seconds"], cand_bench["capture_seconds"]),
    ]
    b_gpu = _gpu_window(base_bench, base_gpu).get("utilization.gpu")
    c_gpu = _gpu_window(cand_bench, cand_gpu).get("utilization.gpu")
    if b_gpu is not None and c_gpu is not None:
        rows.append(("gpu_util % (window)", float(b_gpu), float(c_gpu)))

    lines = [
        f"=== A/B Comparison ({base_label} -> {cand_label}) | opening={str(cand_bench['opening_sha256'])[:12]} ===",
        f"  {'Metric':<22} {'Base':>10} {'Cand':>10} {'Delta':>9}",
    ]
    for name, b_val, c_val in rows:
        lines.append(f"  {name:<22} {b_val:>10.2f} {c_val:>10.2f} {pct(b_val, c_val):>9}")
    return "\n".join(lines)
