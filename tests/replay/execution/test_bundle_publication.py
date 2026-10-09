"""Publishing validated worker output must not recompress the sample payload."""

import gzip

import pytest

from autospire.replay.execution import bundles


def test_copy_keeps_exact_compressed_bytes_and_result_updates(tmp_path, monkeypatch):
    source, output = tmp_path / "source", tmp_path / "output"
    result = bundles.write_conversion_bundle(
        source, "run", {"run_hash": "run", "samples": 1}, [{"sequence": 3}]
    )
    original = (source / "run.samples.jsonl.gz").read_bytes()

    def no_recompression(*args, **kwargs):
        raise AssertionError("validated samples were recompressed")

    monkeypatch.setattr(gzip, "open", no_recompression)
    result["worker_exit_error"] = "worker_timeout"
    published = bundles.copy_conversion_bundle(source, output, "run", result)
    assert (output / "run.samples.jsonl.gz").read_bytes() == original
    actual, samples = bundles.read_conversion_bundle(output, "run")
    assert actual == published == result
    assert samples == [{"sequence": 3}]


@pytest.mark.parametrize("fault", ["payload", "count", "identity"])
def test_copy_rejects_changed_bundle_before_publication(tmp_path, fault):
    source, output = tmp_path / "source", tmp_path / "output"
    result = bundles.write_conversion_bundle(
        source, "run", {"run_hash": "run", "samples": 1}, [{"sequence": 3}]
    )
    if fault == "payload":
        (source / "run.samples.jsonl.gz").write_bytes(b"changed")
    elif fault == "count":
        result["samples"] = 2
    else:
        result["run_hash"] = "other"
    with pytest.raises(ValueError, match="identity mismatch"):
        bundles.copy_conversion_bundle(source, output, "run", result)
    assert not (output / "run.result.json").exists()
