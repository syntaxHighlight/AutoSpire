"""Freeze a single-factor candidate-order experiment outside production sources.

Prediction: prefer candidates closer to their parent epoch configuration to reduce
reconstruction work. Keep all candidates and stable tie ordering. Reject unless
fixed-budget prefix coverage and wall cost both improve. This is not a default.
"""

import hashlib
import json
import shutil
from pathlib import Path

root = Path.cwd()
target = root / ".local/data/replay/process-reuse-order-experiment-src-v3"
if target.exists():
    raise ValueError("experiment snapshot already exists")
shutil.copytree(root / "src", target, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
p = target / "replay/compilation/compiler.py"
s = p.read_text()
old = "            return rank_content_candidates(candidates, evidence.get('content_support', {}))"
new = """            ranked = rank_content_candidates(candidates, evidence.get('content_support', {}))
            return sorted(ranked, key=lambda candidate: len(set(candidate) ^ set(locked)))"""
assert s.count(old) == 1
p.write_text(s.replace(old, new))
print(
    json.dumps(
        dict(
            source=str(target),
            compiler_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
            factor="epoch_symmetric_distance_to_parent",
            tie="existing stable order",
            prediction="lower reconstruction cost without executable-prefix loss",
        )
    )
)
