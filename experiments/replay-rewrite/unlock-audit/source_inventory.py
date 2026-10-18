"""Read-only inventory; counts available evidence, not proven causal failures."""

import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

from replay.compilation.initialization import (
    _content_evidence,
    _continuous_events,
    _opening_evidence,
)
from replay.compilation.preparation import SourcePreparation

ROOT = Path(__file__).resolve().parents[3]
BATCH = ROOT / ".local/data/replay/process-reuse/runs/20261016T112852.961409Z-15b0f26a"
manifest = json.loads(
    (ROOT / ".local/data/replay-regression-victories-v2/manifest.json").read_text()
)
sources = {s["run_hash"]: s for s in manifest["runs"]}
rows = []
for status in json.loads((BATCH / "status.json").read_text())["rows"]:
    source = sources[status["run_hash"]]
    raw = gzip.decompress(Path(source["path"]).read_bytes())
    assert hashlib.sha256(raw).hexdigest() == source["sha256"]
    logs = [json.loads(line) for line in raw.splitlines() if line.strip()]
    prep = SourcePreparation(logs)
    continuous = list(_continuous_events(logs))
    opening = _opening_evidence(logs, prep)
    neow = next(
        (
            (i, e)
            for i, e in continuous
            if e["t"] == "decision" and e.get("event_id") == "NEOW" and e.get("page_index") == 0
        ),
        None,
    )
    counts = Counter(e.get("decision_type") for _, e in continuous if e["t"] == "decision")
    content = _content_evidence(logs, prep)
    package = Path(status["package"]) if status.get("package") else None
    evidence = {}
    if package and package.exists():
        data = json.loads(package.read_text())
        evidence = data.get("program", {}).get("metadata", {}).get("initialization", {})
    rows.append(
        dict(
            run_hash=source["run_hash"],
            source_sha256=source["sha256"],
            baseline_status=status.get("compile_status"),
            failure_at=status.get("failure_at"),
            baseline_error=status.get("error"),
            baseline_candidates=len(evidence.get("candidates", [])),
            baseline_ambiguous=evidence.get("ambiguous"),
            header_rng=isinstance(logs[0].get("rng_state"), dict),
            neow_offer=neow[0] if neow else None,
            neow_option_count=len(neow[1].get("options", [])) if neow else 0,
            capsule_screen_eligible=opening is not None,
            continuous_records=len(continuous),
            total_records=len(logs),
            continuous_decisions=dict(counts),
            consumed_content_evidence=len(content),
            shops=sum(e["t"] == "shop" for _, e in continuous),
            colorless_potion_uses=sum(
                e["t"] == "potion_start" and e.get("id") == "COLORLESS_POTION"
                for _, e in continuous
            ),
        )
    )
summary = dict(
    sources=len(rows),
    header_rng=sum(r["header_rng"] for r in rows),
    neow_offers=sum(r["neow_offer"] is not None for r in rows),
    complete_three_option_neow=sum(r["neow_option_count"] == 3 for r in rows),
    capsule_screen_eligible=sum(r["capsule_screen_eligible"] for r in rows),
    ambiguous_baseline_packages=sum(r["baseline_ambiguous"] is True for r in rows),
    continuous_truncated=sum(r["continuous_records"] < r["total_records"] for r in rows),
    sources_with_card_reward_offers=sum(
        r["continuous_decisions"].get("card_reward", 0) > 0 for r in rows
    ),
    card_reward_offers=sum(r["continuous_decisions"].get("card_reward", 0) for r in rows),
    sources_with_shop_snapshots=sum(r["shops"] > 0 for r in rows),
    sources_with_colorless_potion=sum(r["colorless_potion_uses"] > 0 for r in rows),
)
output = ROOT / "docs/validation/evidence/replay-unlock-evidence-inventory-2026-10-16.json"
output.write_text(
    json.dumps(dict(baseline=BATCH.name, summary=summary, rows=rows), indent=2) + "\n"
)
print(json.dumps(summary))
