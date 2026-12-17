"""Summarize one fresh online training run without replaying any episodes."""

import hashlib
import json
from collections import Counter
from math import isclose
from pathlib import Path
from typing import Any

from autospire.config import credit_mode, flag, integer, real, string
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
        series = [e for e in events if e["type"] == kind]
        if [integer(e, "round") for e in series] != expected:
            raise ValueError(f"Incomplete or out-of-order {kind} series")
        for e in series:
            if e["credit_mode"] != credit_mode(e["round"], config["bootstrap_rounds"], config["rloo_every_rounds"]):
                raise ValueError(f"Incorrect credit mode in {kind} round {e['round']}")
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
    for i in range(1, integer(config, "groups_per_round") + 1):
        group = _read(directory / f"group-{i}" / "summary.json")
        grpo = group["grpo"]
        if (group["model"]["policy_id"] != policy or len(grpo["slots"]) != integer(config, "group_size")
                or len(group["lanes"]) != len(grpo["slots"])):
            raise ValueError(f"Inconsistent group evidence in {directory}")
        if grpo["retried_slots"] or grpo["failures"]:
            raise ValueError(f"Failed or retried training slots in {directory}: {grpo['failures']} {grpo['retry_reasons']}")
        first = group["lanes"][0]
        seed = string(first, "seed")
        opening = (string(first, "character"), integer(first, "ascension", minimum=0))
        if seed != f"GRP-{int(config['training_seed']):X}-{index}-{i}" or seed in openings:
            raise ValueError(f"Invalid group seed {seed}")
        openings[seed] = opening
        for position, (slot, lane) in enumerate(zip(grpo["slots"], group["lanes"], strict=True)):
            run = string(slot, "run_id")
            if lane["run_id"] != run or lane["seed"] != seed or (lane["character"], lane["ascension"]) != opening:
                raise ValueError(f"Inconsistent group opening in {directory}")
            if run in seen or integer(slot, "group_slot", minimum=0) != position:
                raise ValueError("Duplicate or out-of-order training slot")
            seen.add(run)
            if (slot["stop"] != "terminal" or slot["failure_code"] is not None
                    or lane["stop"] != "terminal" or lane["failure"] is not None):
                raise ValueError(f"Failed or truncated training slot in {directory}: {slot['stop']}")
            slots.append({"group": i, "slot": position, "run_id": run, "steps": integer(slot, "steps", minimum=0),
                          "policy_decisions": integer(slot, "policy_decisions", minimum=0)})
    return slots


def _segments(
    data: Row, config: Row, seen: set[str], openings: dict[str, tuple[str, int]], paused: dict[int, tuple[str, str]],
) -> list[Row]:
    """Reconcile one fixed horizon per slot, keeping unfinished games across RLOO rounds."""
    segments = data["segments"]
    summary = data["summary"]
    horizon = integer(config, "gae_horizon")
    terminal = exhausted = total = 0
    if not isinstance(segments, list) or len(segments) != integer(summary, "segment_count"):
        raise ValueError("Inconsistent GAE segment count")
    for piece in segments:
        lane, offset = divmod(total, horizon)
        steps = integer(piece, "steps")
        if steps + offset > horizon:
            raise ValueError("GAE segment crosses the slot horizon")
        run = string(piece, "run_id")
        seed = string(piece, "seed")
        opening = (string(piece, "character"), integer(piece, "ascension", minimum=0))
        previous = paused.pop(lane, None)
        if previous is None:
            if run in seen or seed in openings:
                raise ValueError("Repeated GAE opening")
            seen.add(run)
            openings[seed] = opening
        elif previous != (run, seed) or openings[seed] != opening:
            raise ValueError("GAE continuation changed games")
        if flag(piece, "terminal", None):
            if piece["bootstrap_value"] is not None or flag(piece, "budget_exhausted", None):
                raise ValueError("Invalid terminal GAE segment")
            terminal += 1
        else:
            if real(piece, "bootstrap_value") > 1:
                raise ValueError("GAE bootstrap value exceeds remaining-progress range")
            if flag(piece, "budget_exhausted", None):
                exhausted += 1
            elif steps + offset == horizon:
                paused[lane] = run, seed
            else:
                raise ValueError("GAE segment ended early")
        total += steps
    if (total != horizon * integer(config, "rollout_concurrency")
            or terminal != summary["terminal_runs"] or exhausted != summary["budget_exhausted"]
            or len(segments) - terminal != summary["truncated_segments"]):
        raise ValueError("Inconsistent GAE rollouts")
    return segments


def _round(
    experiment: Path, config: Row, event: Row, policies: list[str], seen: set[str],
    openings: dict[str, tuple[str, int]], paused: dict[int, tuple[str, str]],
) -> Row:
    before = len(policies) - 1
    # The event path may be relative to the training command's working directory.
    source = Path(string(event, "metrics"))
    if source.name != "metrics.json" or not source.parent.name.startswith("attempt-"):
        raise ValueError(f"Invalid metrics path: {source}")
    path = experiment / "rollouts" / source.parent.name / source.name
    data = _read(path)
    summary = event["summary"]
    index = event["round"]
    mode = event["credit_mode"]
    metric, = data["metrics"]
    if (data["round"] != index or data["summary"] != summary
            or data["behaviorPolicyID"] != policies[-1] or event["behavior_policy_id"] != policies[-1]
            or data["behaviorOptimizerUpdates"] != before or event["behavior_optimizer_updates"] != before
            or data["learnerOptimizerUpdatesBefore"] != before
            or data["credit_mode"] != mode or summary["credit_mode"] != mode or metric["mode"] != mode):
        raise ValueError(f"Inconsistent round or policy evidence in {path}")
    updated = flag(metric, "didUpdate", None)
    eligible = integer(metric, "policyDecisionCount", minimum=0)
    active = integer(metric, "policyObjectiveDecisionCount", minimum=0)
    decisions = integer(event, "committed_policy_decisions", minimum=0)
    if (updated != summary["did_update"] or event["optimizer_updates"] != before + updated
            or active > eligible or decisions != (active if updated else 0)):
        raise ValueError(f"Inconsistent committed decisions or update in {path}")
    if mode == "rloo":
        slots = _slots(path.parent, config, index, policies[-1], seen, openings)
        if len(slots) != summary["terminal_runs"] or summary["truncated_segments"] or summary["budget_exhausted"]:
            raise ValueError(f"Incomplete RLOO groups in {path}")
    else:
        slots = _segments(data, config, seen, openings, paused)
    if len(slots) != summary["planned_runs"] or summary["terminal_runs"] != summary["valid_runs"]:
        raise ValueError(f"Incomplete rollouts in {path}")
    substantive = sum(integer(s, "policy_decisions", minimum=0) for s in slots)
    actor = data["onlineRecipeBatching"]
    prefixes = integer(actor, "prefix_requests", minimum=0)
    forced = integer(actor, "forced_prefixes", minimum=0)
    roots = integer(actor, "requests", minimum=0) - prefixes + forced
    if (eligible != substantive or forced > prefixes or roots != substantive
            or any(s["steps"] < s["policy_decisions"] for s in slots)):
        raise ValueError(f"Inconsistent root decision counts in {path}")
    interval = real(event, "commit_interval_seconds")
    capture = real(summary, "capture_seconds")
    update = real(summary, "update_seconds")
    if (not interval or not capture or not update or capture != data["captureAndQualificationWallSeconds"]
            or update != data["updateWallSeconds"]):
        raise ValueError(f"Inconsistent timing in {path}")
    return {
        "round": index, "credit_mode": mode, "did_update": updated, "slots": slots,
        "terminal_runs": summary["terminal_runs"], "truncated_segments": summary["truncated_segments"],
        "budget_exhausted": summary["budget_exhausted"], "valid_runs": summary["valid_runs"],
        "committed_policy_decisions_per_second": decisions / interval,
        "trusted_successors": sum(s["steps"] for s in slots),
        "substantive_decisions": substantive,
        "eligible_policy_decisions": eligible, "committed_policy_decisions": decisions,
        "commit_interval_seconds": interval, "capture_seconds": capture, "update_seconds": update,
        "checkpoint_seconds": real(event, "checkpoint_wall_seconds"),
        "device_batches": integer(metric, "deviceBatchCount", minimum=0),
        "max_episode_batch_width": integer(metric, "maxEpisodeBatchWidth", minimum=0),
        "estimated_peak_active_bytes": integer(metric, "estimatedPeakActiveBytes", minimum=0),
        "round_peak_active_bytes": integer(event, "round_peak_device_active_bytes", minimum=0),
        "actor": data["onlineRecipeBatching"],
        **{k: summary[k] for k in (
            "critic_explained_variance", "policy_loss", "critic_value_loss", "mean_progress",
        )},
        "critic_visible": summary.get("critic_visible"),
        **({"memory_calibrator": summary["memory_calibrator"]} if "memory_calibrator" in summary else {}),
    }


def _actor(rows: list[Row]) -> Row:
    widths: Counter[str] = Counter()
    triggers: Counter[str] = Counter()
    wait = 0.0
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
        wait += real(actor, "mean_queue_wait_ms") * requests
    total = sum(int(w) * n for w, n in widths.items())
    batches = widths.total()
    return {
        "requests": total, "batches": batches, "batch_widths": dict(widths),
        "batch_triggers": dict(triggers),
        "mean_batch_width": total / batches if batches else 0.0,
        "mean_queue_wait_ms": wait / total if total else 0.0,
        "width_le_4_fraction": sum(n for w, n in widths.items() if int(w) <= 4) / batches if batches else 0.0,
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
        if drain < 0 or not 0 <= warmup < len(commits) - drain:
            raise ValueError("Require at least one round after warmup and drain")
        paused: dict[int, tuple[str, str]] = {}
        rows: list[Row] = []
        policies = [string(config, "policy_id")]
        seen: set[str] = set()
        openings: dict[str, tuple[str, int]] = {}
        previous_elapsed = None
        for event in commits:
            row = _round(experiment, config, event, policies, seen, openings, paused)
            elapsed = real(event, "elapsed_seconds")
            interval = row["commit_interval_seconds"]
            wall = real(event, "round_wall_seconds")
            rate = real(event, "committed_policy_decisions_per_second")
            min_wall = row["capture_seconds"] + row["update_seconds"]
            if (wall < min_wall - 1e-6
                    or interval > elapsed + 1e-6 or interval < wall - 1e-6
                    or (previous_elapsed is not None and not isclose(elapsed - previous_elapsed, interval, abs_tol=1e-6))
                    or not isclose(rate, row["committed_policy_decisions"] / interval)):
                raise ValueError("Inconsistent commit clock or decision throughput")
            previous_elapsed = elapsed
            if row["did_update"]:
                policies.append(string(event, "policy_id"))
            elif event["policy_id"] != policies[-1]:
                raise ValueError("Policy changed without an update")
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
    by_mode = {}
    for mode in ("rloo", "gae"):
        subset = [row for row in measured if row["credit_mode"] == mode]
        if subset:
            subtotals = {key: sum(row[key] for row in subset) for key in (
                "substantive_decisions", "committed_policy_decisions", "commit_interval_seconds",
                "capture_seconds", "update_seconds", "terminal_runs", "truncated_segments", "budget_exhausted",
            )}
            by_mode[mode] = {
                **subtotals, "rounds": len(subset),
                "committed_policy_decisions_per_second": (
                    subtotals["committed_policy_decisions"] / subtotals["commit_interval_seconds"]
                ),
            }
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
            "truncated_segments": sum(r["truncated_segments"] for r in rows),
            "budget_exhausted": sum(r["budget_exhausted"] for r in rows), "paused_games": len(paused),
        },
        "configuration": config, "warmup_rounds": warmup, "drain_rounds": drain, "rounds": rows, "measured_rounds": len(measured),
        "updates": updates, "no_update_rounds": len(measured) - updates, **totals,
        "by_credit_mode": by_mode,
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
            "Actor services overlap. Device service includes scheduling and readback. GPU utilization is unmeasured.",
            "Peak active bytes are allocator peaks on CUDA and unavailable (zero) on CPU.",
            "Trusted successors count settled steps. Native pool steps include prefixes and are cumulative per pool.",
        ],
    }


def format_run_summary(label: str, bench: Row, gpu_summary: Row | None = None, setup: Row | None = None) -> str:
    """Format one completed online benchmark run into a compact multi-line report."""
    env = (setup or {}).get("environment") or bench.get("environment") or {}
    device = env.get("device", "unknown")
    hardware = env.get("accelerator") or env.get("architecture")
    description = f"{device} ({hardware})" if hardware else device
    mem = bench.get("memory") or {}
    vis = bench.get("critic_visible")
    win = (gpu_summary or {}).get("window") or {}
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
    for mode, summary in bench["by_credit_mode"].items():
        lines.append(
            f"  {mode.upper()} rounds={summary['rounds']} decisions={summary['committed_policy_decisions']} "
            f"rate={summary['committed_policy_decisions_per_second']:.1f} dec/s "
            f"terminal={summary['terminal_runs']} truncated={summary['truncated_segments']} "
            f"budget_exhausted={summary['budget_exhausted']}"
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
    """Format a paired same-VM A/B comparison after checking identical opening sequences."""
    if base_bench.get("opening_sha256") != cand_bench.get("opening_sha256"):
        raise ValueError(
            f"A/B opening mismatch: base={base_bench.get('opening_sha256')} != cand={cand_bench.get('opening_sha256')}"
        )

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
    b_gpu = ((base_gpu or {}).get("window") or {}).get("utilization.gpu")
    c_gpu = ((cand_gpu or {}).get("window") or {}).get("utilization.gpu")
    if b_gpu is not None and c_gpu is not None:
        rows.append(("gpu_util % (window)", float(b_gpu), float(c_gpu)))

    lines = [
        f"=== A/B Comparison ({base_label} -> {cand_label}) | opening={str(cand_bench['opening_sha256'])[:12]} ===",
        f"  {'Metric':<22} {'Base':>10} {'Cand':>10} {'Delta':>9}",
    ]
    for name, b_val, c_val in rows:
        lines.append(f"  {name:<22} {b_val:>10.2f} {c_val:>10.2f} {pct(b_val, c_val):>9}")
    return "\n".join(lines)
