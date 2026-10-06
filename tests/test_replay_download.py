"""Source screening must reject unsafe suffixes and preserve unknowns for review."""

import gzip
import hashlib
import importlib.util
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from autospire.replay_compatibility import LEGACY_BUILD_ALIAS

spec = importlib.util.spec_from_file_location(
    "download_replay_candidates",
    Path(__file__).parents[1] / "scripts/replays/download_replay_candidates.py",
)
assert spec and spec.loader
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def header():
    return dict(
        t="header",
        build_id_full=module.BUILD,
        replay_version=7,
        player_count=1,
        mods=[],
        modifiers=[],
        game_mode="standard",
        floor=0,
    )


def test_chunked_journal_checks_console_at_end():
    events = [
        header(),
        {"t": "deck"},
        {"t": "combat"},
        {"t": "console"},
        {"t": "end", "capture_status": "complete"},
    ]
    checker = module.Journal()
    raw = b"\n".join(json.dumps(e).encode() for e in events)
    for start in range(0, len(raw), 7):
        checker.feed(raw[start : start + 7])
    assert checker.finish() == "excluded_console_commands"


def test_unknown_mod_metadata_is_not_silently_accepted():
    h = header()
    h["mods"] = [{"id": "unknown"}]
    with pytest.raises(ValueError, match="unknown_mod_gameplay_status"):
        module.header_reason(h)


def test_old_recorder_rejected_even_when_mod_field_absent():
    h = header()
    h["replay_version"] = 6
    del h["mods"]
    assert module.header_reason(h) == "unsupported_version"


def test_download_screening_relaxes_build_suffix_but_retains_mod_gate():
    h = header()
    h["build_id_full"] = "v0.111.0+another-build"
    assert module.header_reason(h) is None
    h["mods"] = [{"affects_gameplay": True}]
    assert module.header_reason(h) == "declared_gameplay_mod"


def test_journal_passes_index_version_to_alias_check():
    h = header()
    h.update(build_id="0.1.0", build_id_full=LEGACY_BUILD_ALIAS)
    checker = module.Journal(listed_build="v0.111.0")
    checker.feed(json.dumps(h).encode() + b'\n{"t":"end","capture_status":"complete"}\n')
    assert checker.finish() is None


def test_missing_end_is_pending_not_ready():
    checker = module.Journal()
    checker.feed(json.dumps(header()).encode() + b"\n")
    with pytest.raises(ValueError, match="missing_end"):
        checker.finish()


def test_cache_integrity_checked_even_for_rejected_header(tmp_path):
    h = header()
    h["player_count"] = 2
    raw = json.dumps(h).encode() + b"\n" + b'{"t":"end"}\n'
    path = tmp_path / "source.gz"
    path.write_bytes(gzip.compress(raw))
    assert module.cached_journal(path, hashlib.sha256(raw).hexdigest()).reason == "multiplayer"
    with pytest.raises(ValueError, match="checksum_mismatch"):
        module.cached_journal(path, "incorrect")


def test_proxy_header_block_and_retry_after(tmp_path):
    path = tmp_path / "headers"
    path.write_bytes(
        b"HTTP/1.1 200 Connection established\r\n\r\nHTTP/2 429\r\nRetry-After: 120\r\n\r\n"
    )
    status, headers = module.response_headers(path)
    assert status == 429
    assert module.retry_delay(headers["retry-after"]) == 120


def test_endpoint_rate_and_header_injection(tmp_path):
    with pytest.raises(ValueError, match="exceeds_replay_endpoint_limit"):
        module.Client(tmp_path, requests_per_minute=121)
    with pytest.raises(ValueError, match="invalid_api_key_format"):
        module.Client(tmp_path, api_key="sk-codex-test\nOther: value")
    client = module.Client(tmp_path, api_key="sk-codex-test")
    assert client.rate == 110
    assert client.interval == pytest.approx(60 / 110)
    assert module.Client(tmp_path).rate == 110


def test_live_header_can_lower_but_not_raise_rate(tmp_path):
    client = module.Client(tmp_path)
    client.observe_limit({"x-ratelimit-limit": "60"})
    assert client.rate == pytest.approx(55.2)
    client.observe_limit({"x-ratelimit-limit": "300"})
    assert client.rate == pytest.approx(55.2)
    client.observe_limit({"x-ratelimit-limit": "invalid"})
    assert client.interval == pytest.approx(60 / 55.2)


def test_concurrent_workers_share_request_spacing_and_backoff(tmp_path):
    client = module.Client(tmp_path)
    client.interval = 0.03
    client.next_request = time.monotonic()
    start = time.monotonic()
    client.defer(0.04)

    def reserve(_):
        client.wait_for_slot()
        return time.monotonic()

    with ThreadPoolExecutor(max_workers=2) as pool:
        times = sorted(pool.map(reserve, range(4)))
    assert times[0] - start >= 0.035
    assert all(b - a >= 0.025 for a, b in zip(times, times[1:]))
