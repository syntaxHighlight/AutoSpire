import json
from collections import Counter
from pathlib import Path

root = Path.cwd()
local = root / ".local/data/replay"
base = local / "process-reuse-baseline-2026-10-16"
out = root / ".scratch/replay-performance/evidence/optimized"
fields = "actions automatic_actions external_actions completed_combats coverage end error failure_at failure_kind native_result search_attempts search_backtracks".split()


def read(p):
    return json.loads(p.read_text())


def summarize(name):
    p = local / ("process-reuse-" + name + "-2026-10-16")
    d = read(p / "result.json")
    old = {r["run_hash"]: r for r in d["reference"]["rows"]}
    rows = []
    latest = {}
    events = {}
    for r in d["rows"]:
        h = r["run_hash"]
        q = read(p / "build" / h / "package.json")
        v = q["verification"]
        ref = next((base / "packages").glob("*/" + h + ".json"))
        frozen = read(ref)
        b = r.get("process_reuse", {})
        latest[r.get("worker_pid")] = b
        for e in b.get("events", []):
            events[json.dumps(e, sort_keys=True)] = e
        rows.append(
            dict(
                run_hash=h,
                **{k: r.get(k) for k in fields},
                native_launches=r.get("native_launches"),
                digest=v["digest"],
                reload_attempts=q["compilation"].get("reload_attempts"),
                differences={
                    k: [old[h].get(k), r.get(k)] for k in fields if old[h].get(k) != r.get(k)
                },
                frozen_digest_equal=v["digest"] == frozen["verification"]["digest"],
                worker_peak_bytes=r.get("worker_memory_peak_bytes"),
            )
        )
    ev = list(events.values())
    ends = [e for e in ev if e["event"] == "end"]
    starts = [e for e in ev if e["event"] == "start"]
    rss = [e["working_set_bytes"] for e in ends if "working_set_bytes" in e]
    return dict(
        directory=str(p),
        identity=read(p / "identity.json"),
        wall_seconds=d["wall_seconds"],
        worker_seconds=d["worker_seconds"],
        build_wall_seconds=d["build_wall_seconds"],
        verified=sum(r["verification_status"] == "passed" for r in d["verified"]),
        counts=dict(Counter(r["end"] for r in rows)),
        build_native_launches=sum(r["native_launches"] for r in d["rows"])
        if all("native_launches" in r for r in d["rows"])
        else None,
        verification_native_launches=sum(r["native_launches"] for r in d["verified"])
        if all("native_launches" in r for r in d["verified"])
        else None,
        host_totals={
            k: sum(v.get(k, 0) for v in latest.values())
            for k in ["launches", "hits", "retirements"]
        },
        end_reasons=dict(Counter(e.get("reason") for e in ends)),
        native_rss_bytes_range=[min(rss), max(rss)] if rss else [],
        cold_start_seconds=[e["seconds"] for e in starts if e["cold"]],
        warm_start_seconds=[e["seconds"] for e in starts if not e["cold"]],
        end_seconds=sum(e.get("seconds", 0) for e in ends),
        rows=rows,
    )


results = {}
for name in ["fresh24", "final-counted40", "final-counted24", "order24"]:
    if (local / ("process-reuse-" + name + "-2026-10-16") / "result.json").exists():
        results[name] = summarize(name)
(out / "cohort-summary.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
for n, d in results.items():
    print(
        n,
        {
            k: v
            for k, v in d.items()
            if k not in ["rows", "cold_start_seconds", "warm_start_seconds", "identity"]
        },
        "differences",
        [
            (r["run_hash"], r["differences"], r["frozen_digest_equal"])
            for r in d["rows"]
            if r["differences"] or not r["frozen_digest_equal"]
        ],
    )
for fn in ["ablation.jsonl", "probe-cache.jsonl"]:
    rows = [json.loads(s) for s in (out / fn).read_text().splitlines()]
    print(fn)
    if fn.startswith("ablation"):
        for variant in dict.fromkeys(r["variant"] for r in rows):
            print(variant, [round(r["wall_seconds"], 3) for r in rows if r["variant"] == variant])
    else:
        print([(r["cache"], r["seconds"], r["digest"]) for r in rows])
