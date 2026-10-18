"""Condense local isolated probes; never changes replay inputs or engine state."""

import hashlib
import json
from pathlib import Path
from typing import Any

root = Path(__file__).resolve().parents[3]
local = root / ".local/diagnostics/unlock-evidence-audit"


def read(name: str) -> Any:
    return json.loads((local / name).read_text())


original, control = read("neow.json"), read("neow-character-control.json")
for baseline, row in zip(original, control, strict=True):
    assert baseline["run_hash"] == row["run_hash"]
    assert baseline["matches"] == [] and baseline["distinct_options"] == 1
    assert row["rows"][0] == row["rows"][3]
    assert row["rows"][1]["options"] == row["rows"][2]["options"] == row["source_options"]
pools = read("pools.json")
assert len(pools["epochs"]) == 57 and len(pools["colorless_pools"]) == 32
assert {len(row["ids"]) for row in pools["colorless_pools"]} == {38, 41, 44, 47, 50, 53}
for target in ("GOLD_AXE", "PROLONG", "OMNISLICE"):
    assert all(target in row["ids"] for row in pools["colorless_pools"])
assert sum("ENTROPY" in row["ids"] for row in pools["colorless_pools"]) == 16
rejections = read("domain-rejections.json")
assert all(not r["accepted"] for r in rejections)
files = [
    "src/replay/compilation/initialization.py",
    "src/replay/compilation/actions.py",
    "src/replay/compilation/candidates.py",
    "vendor/sts2-cli/lib/sts2.dll",
    "vendor/sts2-cli/src/Sts2Headless/AutoSpireInitializationCandidates.cs",
]
report = dict(
    date="2026-10-16",
    scope="audit only; no production fixes or full replay batch",
    hashes={p: hashlib.sha256((root / p).read_bytes()).hexdigest() for p in files},
    neow_existing_candidates=original,
    neow_character_controls=control,
    native_colorless_pools=pools,
    production_domain_rejections=rejections,
    normal_history_closure=read("closure.json"),
    caveats=[
        "Character controls bypass production epoch whitelist in an isolated diagnostic harness.",
        "Closing DEFECT1 is a sufficient control, not a unique recovered account state.",
        "Colorless pools enumerate independent native bits, not all normal-history reachable accounts.",
        "Probe matches are not completed source replays; original 399 statistics remain unchanged.",
    ],
)
(root / "docs/validation/evidence/replay-unlock-evidence-audit-2026-10-16.json").write_text(
    json.dumps(report, indent=2) + "\n"
)
print("Validated four A/B/branch/A controls, 32 pools, and two production rejections.")
