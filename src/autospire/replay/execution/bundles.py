"""Publish and validate hash-bound result and sample bundles."""

import gzip
import hashlib
import json
from copy import deepcopy
from pathlib import Path


def write_conversion_bundle(output, run_hash, result, samples):
    """Publish samples first and a hash-bound result as the commit marker."""
    def write_samples(path):
        with gzip.open(path, "wt", compresslevel=6) as target:
            for sample in samples:
                target.write(json.dumps(sample) + "\n")

    return _publish_bundle(output, run_hash, result, write_samples)


def copy_conversion_bundle(source, output, run_hash, result):
    """Republish a validated bundle without serializing or compressing it again."""
    original = json.loads((source / (run_hash + ".result.json")).read_text())
    data = (source / (run_hash + ".samples.jsonl.gz")).read_bytes()
    if (
        original.get("run_hash") != run_hash or result.get("run_hash") != run_hash
        or original.get("samples_sha256") != result.get("samples_sha256")
        or hashlib.sha256(data).hexdigest() != result.get("samples_sha256")
        or type(original.get("samples")) is not type(result.get("samples"))
        or original.get("samples") != result.get("samples")
    ):
        raise ValueError("worker result/sample identity mismatch")
    return _publish_bundle(output, run_hash, result, lambda path: path.write_bytes(data))


def _publish_bundle(output, run_hash, result, write_samples):
    import tempfile

    output.mkdir(parents=True, exist_ok=True)
    result = deepcopy(result)
    with tempfile.NamedTemporaryFile(dir=output, delete=False) as temporary:
        sample_temp = Path(temporary.name)
    with tempfile.NamedTemporaryFile(dir=output, delete=False) as temporary:
        result_temp = Path(temporary.name)
    try:
        write_samples(sample_temp)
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
