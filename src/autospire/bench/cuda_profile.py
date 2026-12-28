"""Drive and analyze NVIDIA Nsight Systems (nsys), Nsight Compute (ncu), and CUDA memory snapshots.

Always disables online dashboard and remote storage uploads so profiling runs stay local.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sqlite3
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

_COPY_KINDS: dict[int, str] = {
    1: "H2D",
    2: "D2H",
    3: "H2A",
    4: "A2H",
    5: "A2A",
    6: "A2D",
    7: "D2A",
    8: "D2D",
    9: "H2H",
    10: "P2P",
}


def _clean_profile_env() -> dict[str, str]:
    """Strip remote storage and dashboard env vars so profiling never uploads."""
    from autospire.launcher import _setup_env

    env = _setup_env()
    # Keep empty/none values set so child `load_dotenv(override=False)` cannot re-enable S3.
    env["AUTOSPIRE_STORAGE"] = ""
    env["AUTOSPIRE_DASHBOARD_STORAGE"] = "none"
    return env


def _merged_spans(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Return sorted non-overlapping [start, end] integer intervals."""
    valid = [(a, b) for a, b in intervals if b > a]
    if not valid:
        return []
    valid.sort()
    merged: list[tuple[int, int]] = []
    cur_s, cur_e = valid[0]
    for s, e in valid[1:]:
        if s <= cur_e:
            if e > cur_e:
                cur_e = e
        else:
            merged.append((cur_s, cur_e))
            cur_s, cur_e = s, e
    merged.append((cur_s, cur_e))
    return merged


def _merge_intervals(intervals: list[tuple[int, int]]) -> int:
    """Return total covered length of possibly overlapping [start, end] integer intervals."""
    return sum(e - s for s, e in _merged_spans(intervals))


def _multi_stream_overlap_ns(per_stream_spans: dict[int, list[tuple[int, int]]]) -> int:
    """Return wall-clock nanoseconds where at least two distinct streams are simultaneously active."""
    events: list[tuple[int, int]] = []
    for spans in per_stream_spans.values():
        for s, e in spans:
            if e > s:
                events.append((s, 1))
                events.append((e, -1))
    if not events:
        return 0
    events.sort()
    active = 0
    overlap_ns = 0
    prev_t = events[0][0]
    for t, delta in events:
        if t > prev_t and active >= 2:
            overlap_ns += t - prev_t
        active += delta
        prev_t = t
    return overlap_ns


def _table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
    return {str(row[1]) for row in rows}


def _tables(conn: sqlite3.Connection) -> set[str]:
    rows = conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    return {str(row[0]) for row in rows}


def analyze_nsys_sqlite(sqlite_path: Path) -> dict[str, Any]:
    """Extract true GPU busy %, NVTX breakdown, top kernels, CUDA API syncs, and memcpy stats."""
    conn = sqlite3.connect(str(sqlite_path))
    try:
        tables = _tables(conn)
        strings: dict[int, str] = {}
        if "StringIds" in tables:
            for sid, val in conn.execute("SELECT id, value FROM StringIds"):
                strings[int(sid)] = str(val)

        min_ts: int | None = None
        max_ts: int | None = None

        def _track_span(s: int, e: int) -> None:
            nonlocal min_ts, max_ts
            if e <= s:
                return
            min_ts = s if min_ts is None else min(min_ts, s)
            max_ts = e if max_ts is None else max(max_ts, e)

        kernel_intervals: list[tuple[int, int]] = []
        stream_intervals: dict[int, list[tuple[int, int]]] = defaultdict(list)
        unknown_stream_intervals: list[tuple[int, int]] = []
        memcpy_intervals: list[tuple[int, int]] = []
        kernel_stats: dict[str, dict[str, Any]] = {}
        total_kernel_ns = 0

        if "CUPTI_ACTIVITY_KIND_KERNEL" in tables:
            cols = _table_columns(conn, "CUPTI_ACTIVITY_KIND_KERNEL")
            name_col = "demangledName" if "demangledName" in cols else ("shortName" if "shortName" in cols else None)
            graph_col = "graphId" if "graphId" in cols else ("graphNodeId" if "graphNodeId" in cols else None)
            stream_col = "streamId" if "streamId" in cols else None
            select_parts = ["start", "end"]
            select_parts.append(name_col if name_col else "NULL")
            select_parts.append(graph_col if graph_col else "0")
            select_parts.append(stream_col if stream_col else "NULL")
            for start, end, name_id, graph_val, stream_val in conn.execute(
                f"SELECT {', '.join(select_parts)} FROM CUPTI_ACTIVITY_KIND_KERNEL"
            ):
                s, e = int(start), int(end)
                if e <= s:
                    continue
                dur = e - s
                _track_span(s, e)
                kernel_intervals.append((s, e))
                if stream_val is None:
                    unknown_stream_intervals.append((s, e))
                else:
                    stream_intervals[int(stream_val)].append((s, e))
                total_kernel_ns += dur
                name = strings.get(int(name_id), str(name_id)) if name_id is not None else "<unknown>"
                entry: dict[str, Any] | None = kernel_stats.get(name)
                if entry is None:
                    entry = {"name": name, "count": 0, "total_ns": 0, "min_ns": dur, "max_ns": dur, "graph_launches": 0}
                    kernel_stats[name] = entry
                entry["count"] += 1
                entry["total_ns"] += dur
                if dur < entry["min_ns"]:
                    entry["min_ns"] = dur
                if dur > entry["max_ns"]:
                    entry["max_ns"] = dur
                if graph_val and int(graph_val) != 0:
                    entry["graph_launches"] += 1

        memcpy_stats: dict[str, dict[str, Any]] = {}
        if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables:
            cols = _table_columns(conn, "CUPTI_ACTIVITY_KIND_MEMCPY")
            bytes_col = "bytes" if "bytes" in cols else "0"
            kind_col = "copyKind" if "copyKind" in cols else "0"
            for start, end, nbytes, kind in conn.execute(
                f"SELECT start, end, {bytes_col}, {kind_col} FROM CUPTI_ACTIVITY_KIND_MEMCPY"
            ):
                s, e = int(start), int(end)
                if e <= s:
                    continue
                _track_span(s, e)
                memcpy_intervals.append((s, e))
                label = _COPY_KINDS.get(int(kind), f"kind_{kind}")
                mentry: dict[str, Any] | None = memcpy_stats.get(label)
                if mentry is None:
                    mentry = {"kind": label, "count": 0, "bytes": 0, "total_ns": 0}
                    memcpy_stats[label] = mentry
                mentry["count"] += 1
                mentry["bytes"] += int(nbytes or 0)
                mentry["total_ns"] += e - s

        runtime_stats: dict[str, dict[str, Any]] = {}
        if "CUPTI_ACTIVITY_KIND_RUNTIME" in tables:
            cols = _table_columns(conn, "CUPTI_ACTIVITY_KIND_RUNTIME")
            if "nameId" in cols:
                for start, end, name_id in conn.execute("SELECT start, end, nameId FROM CUPTI_ACTIVITY_KIND_RUNTIME"):
                    s, e = int(start), int(end)
                    if e <= s:
                        continue
                    _track_span(s, e)
                    name = strings.get(int(name_id), str(name_id))
                    rentry: dict[str, Any] | None = runtime_stats.get(name)
                    if rentry is None:
                        rentry = {"name": name, "count": 0, "total_ns": 0, "max_ns": 0}
                        runtime_stats[name] = rentry
                    dur = e - s
                    rentry["count"] += 1
                    rentry["total_ns"] += dur
                    if dur > rentry["max_ns"]:
                        rentry["max_ns"] = dur

        nvtx_stats: dict[str, dict[str, Any]] = {}
        nvtx_spans: list[tuple[int, int, str]] = []
        if "NVTX_EVENTS" in tables:
            cols = _table_columns(conn, "NVTX_EVENTS")
            has_text = "text" in cols
            has_text_id = "textId" in cols
            text_expr = "text" if has_text else "NULL"
            tid_expr = "textId" if has_text_id else "NULL"
            if "start" in cols and "end" in cols:
                for start, end, text, text_id in conn.execute(
                    f"SELECT start, end, {text_expr}, {tid_expr} FROM NVTX_EVENTS WHERE end IS NOT NULL AND end > start"
                ):
                    s, e = int(start), int(end)
                    _track_span(s, e)
                    label = str(text) if text else (strings.get(int(text_id), "") if text_id is not None else "")
                    if not label:
                        continue
                    nvtx_spans.append((s, e, label))
                    nentry: dict[str, Any] | None = nvtx_stats.get(label)
                    if nentry is None:
                        nentry = {"name": label, "count": 0, "total_ns": 0, "max_ns": 0}
                        nvtx_stats[label] = nentry
                    dur = e - s
                    nentry["count"] += 1
                    nentry["total_ns"] += dur
                    if dur > nentry["max_ns"]:
                        nentry["max_ns"] = dur

        window_ns = (max_ts - min_ts) if (min_ts is not None and max_ts is not None and max_ts > min_ts) else 0
        merged_kernel_ns = _merge_intervals(kernel_intervals)
        merged_gpu_spans = _merged_spans(kernel_intervals + memcpy_intervals)
        merged_gpu_ns = sum(e - s for s, e in merged_gpu_spans)

        # Per-stream breakdown, wall-clock multi-stream overlap (>=2 streams active), and cumulative parallel saved time.
        stream_rows: list[dict[str, Any]] = []
        per_stream_spans: dict[int, list[tuple[int, int]]] = {}
        sum_stream_merged_ns = 0
        for sid, ivs in stream_intervals.items():
            spans = _merged_spans(ivs)
            per_stream_spans[sid] = spans
            s_merged = sum(e - s for s, e in spans)
            sum_stream_merged_ns += s_merged
            s_total = sum(e - s for s, e in ivs)
            stream_rows.append({
                "stream_id": sid,
                "kernel_launches": len(ivs),
                "total_ms": round(s_total / 1e6, 3),
                "merged_ms": round(s_merged / 1e6, 3),
            })
        if unknown_stream_intervals:
            unk_spans = _merged_spans(unknown_stream_intervals)
            unk_merged = sum(e - s for s, e in unk_spans)
            unk_total = sum(e - s for s, e in unknown_stream_intervals)
            stream_rows.append({
                "stream_id": None,
                "kernel_launches": len(unknown_stream_intervals),
                "total_ms": round(unk_total / 1e6, 3),
                "merged_ms": round(unk_merged / 1e6, 3),
            })
        stream_rows.sort(key=lambda x: x["merged_ms"], reverse=True)
        if unknown_stream_intervals:
            multi_stream_overlap_ms: float | None = None
            multi_stream_parallel_saved_ms: float | None = None
        else:
            multi_stream_overlap_ms = round(_multi_stream_overlap_ns(per_stream_spans) / 1e6, 3)
            multi_stream_parallel_saved_ms = round(max(0, sum_stream_merged_ns - merged_kernel_ns) / 1e6, 3)

        # Attribute GPU idle gaps (>100 us) to the innermost enclosing NVTX stage.
        gap_threshold_ns = 100_000
        idle_gap_by_stage: dict[str, dict[str, Any]] = {}
        idle_gap_count = 0
        idle_gap_total_ns = 0
        idle_gap_max_ns = 0
        if merged_gpu_spans:
            for idx in range(len(merged_gpu_spans) - 1):
                g_s = merged_gpu_spans[idx][1]
                g_e = merged_gpu_spans[idx + 1][0]
                g_dur = g_e - g_s
                if g_dur <= gap_threshold_ns:
                    continue
                idle_gap_count += 1
                idle_gap_total_ns += g_dur
                if g_dur > idle_gap_max_ns:
                    idle_gap_max_ns = g_dur
                mid = (g_s + g_e) // 2
                best_label = "<outside_nvtx>"
                best_span_len = 1 << 62
                for n_s, n_e, label in nvtx_spans:
                    if n_s <= mid <= n_e:
                        span_len = n_e - n_s
                        if span_len < best_span_len:
                            best_span_len = span_len
                            best_label = label
                gentry: dict[str, Any] | None = idle_gap_by_stage.get(best_label)
                if gentry is None:
                    gentry = {"stage": best_label, "count": 0, "total_ns": 0, "max_ns": 0}
                    idle_gap_by_stage[best_label] = gentry
                gentry["count"] += 1
                gentry["total_ns"] += g_dur
                if g_dur > gentry["max_ns"]:
                    gentry["max_ns"] = g_dur
        idle_by_nvtx = sorted(idle_gap_by_stage.values(), key=lambda x: x["total_ns"], reverse=True)[:15]
        for row in idle_by_nvtx:
            row["total_ms"] = round(row["total_ns"] / 1e6, 3)
            row["max_ms"] = round(row["max_ns"] / 1e6, 3)
        idle_gaps = {
            "threshold_us": 100,
            "count": idle_gap_count,
            "total_ms": round(idle_gap_total_ns / 1e6, 3),
            "max_ms": round(idle_gap_max_ns / 1e6, 3),
            "by_nvtx": idle_by_nvtx,
        }

        top_kernels = sorted(kernel_stats.values(), key=lambda x: x["total_ns"], reverse=True)[:25]
        for row in top_kernels:
            row["total_ms"] = round(row["total_ns"] / 1e6, 3)
            row["avg_us"] = round(row["total_ns"] / row["count"] / 1e3, 2)
            row["min_us"] = round(row["min_ns"] / 1e3, 2)
            row["max_us"] = round(row["max_ns"] / 1e3, 2)
            row["pct_kernel_time"] = round(row["total_ns"] / total_kernel_ns * 100, 2) if total_kernel_ns else 0.0

        top_runtime = sorted(runtime_stats.values(), key=lambda x: x["total_ns"], reverse=True)[:15]
        for row in top_runtime:
            row["total_ms"] = round(row["total_ns"] / 1e6, 3)
            row["avg_us"] = round(row["total_ns"] / row["count"] / 1e3, 2)
            row["max_ms"] = round(row["max_ns"] / 1e6, 3)

        top_nvtx = sorted(nvtx_stats.values(), key=lambda x: x["total_ns"], reverse=True)[:25]
        for row in top_nvtx:
            row["total_ms"] = round(row["total_ns"] / 1e6, 3)
            row["avg_ms"] = round(row["total_ns"] / row["count"] / 1e6, 3)
            row["max_ms"] = round(row["max_ns"] / 1e6, 3)

        memcpy_rows = sorted(memcpy_stats.values(), key=lambda x: x["total_ns"], reverse=True)
        for row in memcpy_rows:
            row["total_ms"] = round(row["total_ns"] / 1e6, 3)
            row["total_mib"] = round(row["bytes"] / 2**20, 3)

        has_window = window_ns > 0
        has_kernel_table = "CUPTI_ACTIVITY_KIND_KERNEL" in tables
        has_gpu_table = has_kernel_table or "CUPTI_ACTIVITY_KIND_MEMCPY" in tables
        return {
            "sqlite": str(sqlite_path),
            "window_ms": round(window_ns / 1e6, 3) if has_window else None,
            "kernel_launches": len(kernel_intervals),
            "total_kernel_ms": round(total_kernel_ns / 1e6, 3),
            "merged_kernel_ms": round(merged_kernel_ns / 1e6, 3),
            "merged_gpu_ms": round(merged_gpu_ns / 1e6, 3),
            "gpu_kernel_busy_pct": round(merged_kernel_ns / window_ns * 100, 2) if (has_window and has_kernel_table) else None,
            "gpu_total_busy_pct": round(merged_gpu_ns / window_ns * 100, 2) if (has_window and has_gpu_table) else None,
            "streams": stream_rows,
            "multi_stream_overlap_ms": multi_stream_overlap_ms,
            "multi_stream_parallel_saved_ms": multi_stream_parallel_saved_ms,
            "idle_gaps": idle_gaps,
            "nvtx_ranges": top_nvtx,
            "top_kernels": top_kernels,
            "top_runtime_api": top_runtime,
            "memcpy": memcpy_rows,
        }
    finally:
        conn.close()


def format_nsys_markdown(summary: dict[str, Any]) -> str:
    def _fmt(value: float | None, suffix: str = "") -> str:
        return f"{value:.2f}{suffix}" if value is not None else "n/a"

    lines = [
        "# Nsight Systems Summary",
        "",
        f"- Window: **{_fmt(summary['window_ms'], ' ms')}** | Kernel launches: **{summary['kernel_launches']}**",
        f"- True GPU Kernel Busy: **{_fmt(summary['gpu_kernel_busy_pct'], '%')}** ({summary['merged_kernel_ms']:.2f} ms merged / {summary['total_kernel_ms']:.2f} ms sum)",
        f"- True GPU Total Busy (Kernel + Memcpy): **{_fmt(summary['gpu_total_busy_pct'], '%')}** ({summary['merged_gpu_ms']:.2f} ms)",
        "",
    ]
    if summary.get("streams"):
        overlap_str = _fmt(summary.get("multi_stream_overlap_ms"), " ms")
        saved_str = _fmt(summary.get("multi_stream_parallel_saved_ms"), " ms")
        lines.extend([
            "## GPU Stream Concurrency",
            "",
            f"- Multi-stream overlap (>=2 streams wall time): **{overlap_str}** | "
            f"Cumulative parallel saved: **{saved_str}**",
            "",
            "| Stream ID | Launches | Merged (ms) | Sum (ms) |",
            "| ---: | ---: | ---: | ---: |",
        ])
        for row in summary["streams"]:
            stream_label = "unknown" if row["stream_id"] is None else str(row["stream_id"])
            lines.append(
                f"| {stream_label} | {row['kernel_launches']} | {row['merged_ms']:.2f} | {row['total_ms']:.2f} |"
            )
        lines.append("")

    idle = summary.get("idle_gaps")
    if isinstance(idle, dict) and idle.get("by_nvtx"):
        lines.extend([
            f"## GPU Idle Gaps (>{idle.get('threshold_us', 100)} us) by NVTX Stage",
            "",
            f"- Total gaps: **{idle['count']}** | Total idle: **{idle['total_ms']:.2f} ms** | Max gap: **{idle['max_ms']:.2f} ms**",
            "",
            "| NVTX Stage | Gaps | Total Idle (ms) | Max Gap (ms) |",
            "| --- | ---: | ---: | ---: |",
        ])
        for row in idle["by_nvtx"]:
            lines.append(f"| `{row['stage']}` | {row['count']} | {row['total_ms']:.2f} | {row['max_ms']:.2f} |")
        lines.append("")

    if summary["nvtx_ranges"]:
        lines.extend([
            "## NVTX Stages (Host Wall Time)",
            "",
            "| Stage | Calls | Total (ms) | Avg (ms) | Max (ms) |",
            "| --- | ---: | ---: | ---: | ---: |",
        ])
        for row in summary["nvtx_ranges"]:
            lines.append(f"| `{row['name']}` | {row['count']} | {row['total_ms']:.2f} | {row['avg_ms']:.3f} | {row['max_ms']:.2f} |")
        lines.append("")

    if summary["top_kernels"]:
        lines.extend([
            "## Top CUDA Kernels",
            "",
            "| % GPU | Total (ms) | Calls | Avg (us) | Max (us) | Graph | Kernel |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ])
        for row in summary["top_kernels"]:
            short = row["name"] if len(row["name"]) <= 88 else row["name"][:85] + "..."
            lines.append(
                f"| {row['pct_kernel_time']:.2f}% | {row['total_ms']:.2f} | {row['count']} | "
                f"{row['avg_us']:.1f} | {row['max_us']:.1f} | {row['graph_launches']} | `{short}` |"
            )
        lines.append("")

    if summary["top_runtime_api"]:
        lines.extend([
            "## Top CUDA Runtime API",
            "",
            "| API | Calls | Total (ms) | Avg (us) | Max (ms) |",
            "| --- | ---: | ---: | ---: | ---: |",
        ])
        for row in summary["top_runtime_api"]:
            lines.append(
                f"| `{row['name']}` | {row['count']} | {row['total_ms']:.2f} | {row['avg_us']:.1f} | {row['max_ms']:.2f} |"
            )
        lines.append("")

    if summary["memcpy"]:
        lines.extend([
            "## Memcpy Breakdown",
            "",
            "| Kind | Calls | Total (MiB) | Total (ms) |",
            "| --- | ---: | ---: | ---: |",
        ])
        for row in summary["memcpy"]:
            lines.append(f"| {row['kind']} | {row['count']} | {row['total_mib']:.2f} | {row['total_ms']:.2f} |")
        lines.append("")

    return "\n".join(lines)


def _parse_float(value: str) -> float | None:
    cleaned = value.strip().replace(",", "")
    if not cleaned:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def parse_ncu_csv(csv_text: str) -> dict[str, Any]:
    """Parse `ncu --csv` output (skipping `==PROF==` preamble lines) into per-kernel summaries."""
    lines = csv_text.splitlines()
    header_idx = next((i for i, line in enumerate(lines) if line.startswith('"ID",')), None)
    if header_idx is None:
        return {"kernels": [], "total_launches": 0}

    reader = csv.DictReader(io.StringIO("\n".join(lines[header_idx:])))
    launches: dict[tuple[str, str], dict[str, Any]] = {}
    for row in reader:
        launch_id = row.get("ID", "")
        kname = row.get("Kernel Name", "<unknown>")
        mname = row.get("Metric Name", "")
        mval = _parse_float(row.get("Metric Value", ""))
        munit = (row.get("Metric Unit") or "").strip()
        if mval is None:
            continue
        key = (launch_id, kname)
        rec: dict[str, Any] | None = launches.get(key)
        if rec is None:
            rec = {"kernel": kname, "metrics": {}, "typed": {}}
            launches[key] = rec
        rec["typed"][(mname, munit)] = mval
        if mname not in rec["metrics"]:
            rec["metrics"][mname] = (mval, munit)

    by_kernel: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in launches.values():
        by_kernel[rec["kernel"]].append(rec)

    summaries: list[dict[str, Any]] = []
    for kname, items in by_kernel.items():
        def _avg(metric: str, unit: str | None = None, rows: list[dict[str, Any]] = items) -> float | None:
            vals: list[float] = []
            for it in rows:
                if unit is not None:
                    if (metric, unit) in it["typed"]:
                        vals.append(it["typed"][(metric, unit)])
                elif metric in it["metrics"]:
                    vals.append(it["metrics"][metric][0])
            return round(sum(vals) / len(vals), 2) if vals else None

        dur_us_vals: list[float] = []
        for it in items:
            if "Duration" in it["metrics"]:
                val, unit = it["metrics"]["Duration"]
                if unit == "ns":
                    val /= 1e3
                elif unit == "ms":
                    val *= 1e3
                elif unit == "s":
                    val *= 1e6
                dur_us_vals.append(val)

        mem_bw_raw = _avg("Memory Throughput", "byte/s")
        mem_bw_gb_s = round(mem_bw_raw / 1e9, 1) if mem_bw_raw is not None else None
        blk_reg = _avg("Block Limit Registers")
        blk_smem = _avg("Block Limit Shared Mem")
        blk_lim = f"{int(blk_reg)}/{int(blk_smem)}" if (blk_reg is not None and blk_smem is not None) else ""

        summaries.append({
            "kernel": kname,
            "launches": len(items),
            "avg_duration_us": round(sum(dur_us_vals) / len(dur_us_vals), 2) if dur_us_vals else None,
            "sm_throughput_pct": _avg("Compute (SM) Throughput", "%"),
            "mem_throughput_pct": _avg("Memory Throughput", "%"),
            "mem_bandwidth_gb_s": mem_bw_gb_s,
            "dram_throughput_pct": _avg("DRAM Throughput", "%"),
            "l1_throughput_pct": _avg("L1/TEX Cache Throughput", "%"),
            "l2_throughput_pct": _avg("L2 Cache Throughput", "%"),
            "achieved_occupancy_pct": _avg("Achieved Occupancy", "%"),
            "theoretical_occupancy_pct": _avg("Theoretical Occupancy", "%"),
            "registers_per_thread": _avg("Registers Per Thread"),
            "static_smem_bytes": _avg("Static Shared Memory Per Block"),
            "block_limit_reg_smem": blk_lim,
            "no_eligible_pct": _avg("No Eligible", "%"),
            "cpi": _avg("Warp Cycles Per Issued Instruction"),
        })

    summaries.sort(key=lambda x: (x["avg_duration_us"] or 0.0) * x["launches"], reverse=True)
    return {"total_launches": len(launches), "kernels": summaries}


def format_ncu_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# Nsight Compute Summary",
        "",
        f"- Profiled kernel launches: **{summary['total_launches']}** | Distinct kernels: **{len(summary['kernels'])}**",
        "",
        "| Launches | Avg (us) | SM % | Mem % | BW (GB/s) | DRAM % | L2 % | Occ / Theo % | Regs | Blk(R/S) | NoElig % | Kernel |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- | ---: | --- |",
    ]

    def _fmt(v: float | None) -> str:
        return f"{v:.1f}" if v is not None else "-"

    for row in summary["kernels"]:
        short = row["kernel"] if len(row["kernel"]) <= 56 else row["kernel"][:53] + "..."
        occ = f"{_fmt(row['achieved_occupancy_pct'])}/{_fmt(row['theoretical_occupancy_pct'])}"
        lines.append(
            f"| {row['launches']} | {_fmt(row['avg_duration_us'])} | {_fmt(row['sm_throughput_pct'])} | "
            f"{_fmt(row['mem_throughput_pct'])} | {_fmt(row['mem_bandwidth_gb_s'])} | {_fmt(row['dram_throughput_pct'])} | "
            f"{_fmt(row['l2_throughput_pct'])} | {occ} | {_fmt(row['registers_per_thread'])} | "
            f"{row['block_limit_reg_smem'] or '-'} | {_fmt(row['no_eligible_pct'])} | `{short}` |"
        )
    lines.append("")
    return "\n".join(lines)


def _bench_cmd(args: argparse.Namespace, run_dir: Path) -> list[str]:
    cmd = [
        args.python, "-m", "autospire.cli",
        "bench", "online", str(run_dir),
        "--storage", "",
        "--dashboard-storage", "none",
        "--rounds", str(args.rounds),
        "--warmup", str(args.warmup),
        "--drain", str(args.drain),
        "--nvtx",
        "--cuda-profile-range", args.range,
    ]
    if args.cuda_profile_round is not None:
        cmd.extend(["--cuda-profile-round", str(args.cuda_profile_round)])
    if args.cuda_profile_end_round is not None:
        cmd.extend(["--cuda-profile-end-round", str(args.cuda_profile_end_round)])
    if args.groups is not None:
        cmd.extend(["--groups", str(args.groups)])
    if args.fixed_openings:
        cmd.append("--fixed-openings")
    if args.extra:
        cmd.extend(args.extra)
    return cmd


def _cmd_nsys(args: argparse.Namespace) -> int:
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    prefix = out / "profile"
    bench = _bench_cmd(args, out / "run")
    nsys_cmd = [
        "nsys", "profile",
        "--sample=none",
        "--cpuctxsw=none",
        "--trace=cuda,nvtx,osrt",
        "--cuda-graph-trace=node",
        "--capture-range=cudaProfilerApi",
        "--capture-range-end=stop",
        "--force-overwrite=true",
        "-o", str(prefix),
        *bench,
    ]
    print("[bench profile] running:", " ".join(nsys_cmd), file=sys.stderr, flush=True)
    subprocess.run(nsys_cmd, env=_clean_profile_env(), check=True)

    rep = out / "profile.nsys-rep"
    sqlite_path = out / "profile.sqlite"
    subprocess.run(
        ["nsys", "export", "--type=sqlite", "--force-overwrite=true", "-o", str(sqlite_path), str(rep)],
        env=_clean_profile_env(),
        check=True,
    )
    summary = analyze_nsys_sqlite(sqlite_path)
    (out / "nsys_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md = format_nsys_markdown(summary)
    (out / "nsys_summary.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


def _cmd_analyze_nsys(args: argparse.Namespace) -> int:
    sqlite_path = args.sqlite.resolve()
    out = (args.out_dir or sqlite_path.parent).resolve()
    out.mkdir(parents=True, exist_ok=True)
    summary = analyze_nsys_sqlite(sqlite_path)
    (out / "nsys_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md = format_nsys_markdown(summary)
    (out / "nsys_summary.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


def _cmd_ncu(args: argparse.Namespace) -> int:
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "ncu_raw.csv"
    bench = _bench_cmd(args, out / "run")
    ncu_cmd = [
        "ncu",
        "--profile-from-start", "off",
        "--target-processes", "all",
        "--section", "SpeedOfLight",
        "--section", "MemoryWorkloadAnalysis",
        "--section", "Occupancy",
        "--section", "LaunchStats",
        "--section", "ComputeWorkloadAnalysis",
        "--section", "WarpStateStats",
        "--section", "SchedulerStats",
        "--csv",
        "--log-file", str(csv_path),
    ]
    if args.kernel_regex:
        ncu_cmd.extend(["-k", f"regex:{args.kernel_regex}"])
    if args.launch_skip:
        ncu_cmd.extend(["--launch-skip", str(args.launch_skip)])
    if args.launch_count:
        ncu_cmd.extend(["--launch-count", str(args.launch_count)])
    ncu_cmd.extend(bench)
    print("[bench profile] running:", " ".join(ncu_cmd), file=sys.stderr, flush=True)
    subprocess.run(ncu_cmd, env=_clean_profile_env(), check=True)

    summary = parse_ncu_csv(csv_path.read_text(encoding="utf-8", errors="replace"))
    (out / "ncu_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md = format_ncu_markdown(summary)
    (out / "ncu_summary.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


def _add_common_bench_args(parser: argparse.ArgumentParser, *, default_range: str) -> None:
    parser.add_argument("output", type=Path)
    parser.add_argument("--range", choices=("round", "capture", "update"), default=default_range)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--drain", type=int, default=1)
    parser.add_argument("--cuda-profile-round", type=int, default=None)
    parser.add_argument("--cuda-profile-end-round", type=int, default=None)
    parser.add_argument("--groups", type=int, default=None)
    parser.add_argument("--fixed-openings", action="store_true")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--extra", nargs=argparse.REMAINDER, default=[])


def build_parser(*, prog: str | None = None) -> argparse.ArgumentParser:
    from autospire.cli.common import StrictArgumentParser

    parser = StrictArgumentParser(prog=prog, description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True, parser_class=StrictArgumentParser)

    p_nsys = sub.add_parser("nsys", help="capture and analyze one steady-state window with Nsight Systems")
    _add_common_bench_args(p_nsys, default_range="round")
    p_nsys.set_defaults(func=_cmd_nsys)

    p_an = sub.add_parser("analyze-nsys", help="analyze an exported Nsight Systems .sqlite file")
    p_an.add_argument("sqlite", type=Path)
    p_an.add_argument("--out-dir", type=Path, default=None)
    p_an.set_defaults(func=_cmd_analyze_nsys)

    p_ncu = sub.add_parser("ncu", help="profile targeted CUDA kernels with Nsight Compute")
    _add_common_bench_args(p_ncu, default_range="update")
    p_ncu.add_argument("--kernel-regex", default="", help="regex filter for kernel names")
    p_ncu.add_argument("--launch-skip", type=int, default=0)
    p_ncu.add_argument("--launch-count", type=int, default=60)
    p_ncu.set_defaults(func=_cmd_ncu)

    return parser


def main(argv: list[str] | None = None, *, prog: str | None = None) -> int:
    parser = build_parser(prog=prog)
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
