"""Publish and validate hash-bound result and sample bundles."""

import gzip
import hashlib
import json
from copy import deepcopy
from pathlib import Path


def write_conversion_bundle(output, run_hash, result, samples):
    """Publish samples first and a hash-bound result as the commit marker."""
    import tempfile

    output.mkdir(parents=True, exist_ok=True)
    result = deepcopy(result)
    with tempfile.NamedTemporaryFile(dir=output, delete=False) as temporary:
        sample_temp = Path(temporary.name)
    with tempfile.NamedTemporaryFile(dir=output, delete=False) as temporary:
        result_temp = Path(temporary.name)
    try:
        with gzip.open(sample_temp, "wt") as target:
            for sample in samples:
                target.write(json.dumps(sample) + "\n")
        result["samples_sha256"] = hashlib.sha256(sample_temp.read_bytes()).hexdigest()
        result_temp.write_text(json.dumps(result, indent=2) + "\n")
        sample_temp.replace(output / (run_hash + ".samples.jsonl.gz"))
        result_temp.replace(output / (run_hash + ".result.json"))
    finally:
        sample_temp.unlink(missing_ok=True)
        result_temp.unlink(missing_ok=True)
    return result


def read_conversion_bundle(output, run_hash):
    result = json.loads((output / (run_hash + ".result.json")).read_text())
    data = (output / (run_hash + ".samples.jsonl.gz")).read_bytes()
    if (
        result.get("run_hash") != run_hash
        or result.get("samples_sha256") != hashlib.sha256(data).hexdigest()
    ):
        raise ValueError("worker result/sample identity mismatch")
    samples = [json.loads(line) for line in gzip.decompress(data).splitlines() if line.strip()]
    if len(samples) != result["samples"]:
        raise ValueError("worker result/sample count mismatch")
    return result, samples


def conversion_bundle_reusable(output, run_hash, result):
    if result.get("recovery_strategy", {}).get("incomplete_attempt"):
        return False
    try:
        current, _ = read_conversion_bundle(output, run_hash)
    except (OSError, ValueError, KeyError, TypeError, EOFError):
        return False
    return current == result
