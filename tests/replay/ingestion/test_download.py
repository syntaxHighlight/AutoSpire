"""Source screening must reject unsafe suffixes and preserve unknowns for review."""

import gzip
import hashlib
import io
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest

from replay.ingestion import acquisition, download, journal
from replay.ingestion.store import DATABASE_NAME, Store
from replay.source.version import LEGACY_BUILD_ALIAS


def header():
    return dict(
        t="header",
        build_id_full=journal.BUILD,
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
    checker = journal.TrainingJournal()
    raw = b"\n".join(json.dumps(e).encode() for e in events)
    for start in range(0, len(raw), 7):
        checker.feed(raw[start : start + 7])
    assert checker.finish() == "excluded_console_commands"


def test_unknown_mod_metadata_is_not_silently_accepted():
    h = header()
    h["mods"] = [{"id": "unknown"}]
    with pytest.raises(ValueError, match="unknown_mod_gameplay_status"):
        journal.header_reason(h)


def test_old_recorder_rejected_even_when_mod_field_absent():
    h = header()
    h["replay_version"] = 6
    del h["mods"]
    assert journal.header_reason(h) == "unsupported_version"


def test_download_screening_relaxes_build_suffix_but_retains_mod_gate():
    h = header()
    h["build_id_full"] = "v0.111.0+another-build"
    assert journal.header_reason(h) is None
    h["mods"] = [{"affects_gameplay": True}]
    assert journal.header_reason(h) == "declared_gameplay_mod"


def test_journal_passes_index_version_to_alias_check():
    h = header()
    h.update(build_id="0.1.0", build_id_full=LEGACY_BUILD_ALIAS)
    checker = journal.TrainingJournal(listed_build="v0.111.0")
    checker.feed(json.dumps(h).encode() + b'\n{"t":"end","capture_status":"complete"}\n')
    assert checker.finish() is None


def test_missing_end_is_pending_not_ready():
    checker = journal.TrainingJournal()
    checker.feed(json.dumps(header()).encode() + b"\n")
    with pytest.raises(ValueError, match="missing_end"):
        checker.finish()


def test_stored_journal_rescreens_rejected_header_and_rejects_invalid_gzip():
    h = header()
    h["player_count"] = 2
    raw = json.dumps(h).encode() + b"\n" + b'{"t":"end"}\n'
    assert (
        journal.stored_journal(gzip.compress(raw), journal_factory=journal.TrainingJournal).reason
        == "multiplayer"
    )
    with pytest.raises(gzip.BadGzipFile):
        journal.stored_journal(b"bad gzip", journal_factory=journal.TrainingJournal)


def test_proxy_header_block_and_retry_after(tmp_path):
    path = tmp_path / "headers"
    path.write_bytes(
        b"HTTP/1.1 200 Connection established\r\n\r\nHTTP/2 429\r\nRetry-After: 120\r\n\r\n"
    )
    status, headers = acquisition.response_headers(path)
    assert status == 429
    assert acquisition.retry_delay(headers["retry-after"]) == 120


def test_endpoint_rate_and_header_injection(tmp_path):
    for rate in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="invalid_requested_rate"):
            acquisition.Client(tmp_path, requests_per_minute=rate)
    with pytest.raises(ValueError, match="invalid_api_key_format"):
        acquisition.Client(tmp_path, api_key="sk-codex-test\nOther: value")
    client = acquisition.Client(tmp_path, api_key="sk-codex-test")
    assert client.rate == 60
    assert client.interval == 1
    assert client.next_request <= time.monotonic()
    assert acquisition.Client(tmp_path).rate == 15


def test_live_header_tracks_actual_rate_in_both_directions(tmp_path):
    client = acquisition.Client(tmp_path)
    client.observe_limit({"x-ratelimit-limit": "60"})
    assert client.rate == 60
    client.observe_limit({"x-ratelimit-limit": "300"})
    assert client.rate == 300
    client.observe_limit({"x-ratelimit-limit": "invalid"})
    assert client.interval == pytest.approx(60 / 300)


def test_explicit_requested_rate_caps_advertised_rate(tmp_path):
    client = acquisition.Client(tmp_path, requests_per_minute=240)
    assert client.rate == 15
    client.observe_limit({"x-ratelimit-limit": "300"})
    assert client.rate == 240
    client.observe_limit({"x-ratelimit-limit": "60"})
    assert client.rate == 60


def test_exhausted_limit_waits_for_fractional_epoch_reset_once(tmp_path, monkeypatch):
    monkeypatch.setattr(acquisition.time, "time", lambda: 1_000)
    monkeypatch.setattr(acquisition.time, "monotonic", lambda: 100)
    client = acquisition.Client(tmp_path)
    client.observe_limit(
        {
            "x-ratelimit-limit": "120",
            "x-ratelimit-remaining": "0",
            "x-ratelimit-reset": "1043.75",
            "retry-after": "43",
        }
    )
    assert client.next_request == 143.75
    client.observe_limit({"x-ratelimit-limit": "300", "retry-after": "60"})
    assert client.next_request == 143.75


def test_retry_after_http_date_and_invalid_value(monkeypatch):
    monkeypatch.setattr(acquisition.time, "time", lambda: 1_000)
    assert acquisition.retry_delay("Thu, 01 Jan 1970 00:17:10 GMT") == 30
    assert acquisition.retry_delay("Thu, 01 Jan 1970 00:16:00 GMT") == 0
    assert acquisition.retry_delay("invalid") is None
    assert acquisition.retry_delay("nan") is None
    assert acquisition.retry_delay(None) is None


@pytest.mark.parametrize("empty_body", [False, True])
def test_request_observes_429_and_success_headers_once(tmp_path, monkeypatch, empty_body):
    responses = iter(
        [
            (429, {"x-ratelimit-limit": "60", "retry-after": "2"}, b"" if empty_body else b"busy"),
            (200, {"x-ratelimit-limit": "300", "retry-after": "60"}, b"x" * 20_000),
        ]
    )

    class Process:
        def __init__(self, args, **kwargs):
            status, headers, body = next(responses)
            Path(args[args.index("-D") + 1]).write_text(
                f"HTTP/1.1 {status}\n" + "".join(f"{k}: {v}\n" for k, v in headers.items()) + "\n"
            )
            self.stdout = io.BytesIO(body)
            self.returncode = None

        def wait(self, **kwargs):
            self.returncode = 0

        def poll(self):
            return self.returncode

        def terminate(self):
            self.returncode = -15

    client = acquisition.Client(tmp_path)
    observed = []
    deferred = []
    original_observe = client.observe_limit

    def observe(headers, status=200, **kwargs):
        observed.append((status, headers["x-ratelimit-limit"]))
        original_observe(headers, status, **kwargs)

    monkeypatch.setattr(acquisition.subprocess, "Popen", Process)
    monkeypatch.setattr(client, "wait_for_slot", lambda: None)
    monkeypatch.setattr(client, "observe_limit", observe)
    monkeypatch.setattr(client, "defer", deferred.append)
    body, _, _, _ = client.request("/api/replays")
    assert body == b"x" * 20_000
    assert observed == [(429, "60"), (200, "300")]
    assert deferred == [2]
    assert client.rate == 300


def test_server_error_backoff_is_finite_without_headers(tmp_path, monkeypatch):
    client = acquisition.Client(tmp_path)
    deferred = []
    monkeypatch.setattr(client, "defer", deferred.append)
    client.observe_limit({}, 503, retry_fallback=2)
    client.observe_limit({"retry-after": "invalid"}, 503, retry_fallback=4)
    client.observe_limit({"retry-after": "8"}, 503, retry_fallback=4)
    client.observe_limit({}, 429)
    assert deferred == [2, 4, 8, 60]


def test_concurrent_workers_share_request_spacing_and_backoff(tmp_path):
    client = acquisition.Client(tmp_path)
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


def replay_rows(count):
    return [
        dict(
            run_hash=f"{i:016x}",
            build_id="v0.111.0",
            floors_reached=i,
            was_abandoned=False,
            submitted_at=(datetime(2026, 10, 19, tzinfo=UTC) - timedelta(seconds=i)).isoformat(),
        )
        for i in range(1, count + 1)
    ]


def new_index():
    return dict(
        filters={"build_id": "v0.111.0", "players": 1},
        runs={},
        **{
            "pass": 0,
            "page": 1,
            "complete": False,
        },
    )


class IndexClient:
    def __init__(self, rows, lower_bound):
        self.rows = rows
        self.lower_bound = lower_bound
        self.pages = []

    def request(self, route):
        page = int(parse_qs(urlparse(route).query)["page"][0])
        self.pages.append(page)
        body = dict(
            runs=self.rows[(page - 1) * 2 : page * 2],
            total=2 if self.lower_bound else len(self.rows),
            total_is_lower_bound=self.lower_bound,
            per_page=2,
        )
        return json.dumps(body).encode(), None, {}, False


@pytest.mark.parametrize("lower_bound,count", [(True, 5), (True, 4), (False, 5)])
def test_enumeration_reaches_actual_end_and_reconciles_twice(lower_bound, count):
    client = IndexClient(replay_rows(count), lower_bound)
    index = new_index()
    acquisition.enumerate_index(client, index, 10, lambda: None)
    assert client.pages == [1, 2, 3, 1, 2, 3]
    assert len(index["runs"]) == count
    assert index["complete"] is True
    assert index["pass"] == 2
    assert index["runs"]["0000000000000001"]["floors_reached"] == 1
    assert index["runs"]["0000000000000001"]["was_abandoned"] is False


def test_lower_bound_enumeration_still_enforces_actual_candidate_budget():
    client = IndexClient(replay_rows(5), True)
    index = new_index()
    with pytest.raises(ValueError, match="candidate_budget_exceeded"):
        acquisition.enumerate_index(client, index, 4, lambda: None)
    assert client.pages == [1, 2, 3]
    assert index["complete"] is False


@pytest.mark.parametrize("gameplay_mod", [False, True])
def test_refresh_index_reuses_screening_and_records_source_metadata(
    tmp_path, monkeypatch, gameplay_mod
):
    rows = replay_rows(2)
    index = new_index()
    index.update({"runs": {rows[0]["run_hash"]: rows[0]}, "pass": 2, "complete": True})
    previous_raw = json.dumps(header()).encode() + b'\n{"t":"end","capture_status":"complete"}\n'
    previous_compressed = gzip.compress(previous_raw, mtime=0)
    retained = dict(
        status="ready",
        sha256=hashlib.sha256(previous_raw).hexdigest(),
        bytes=len(previous_raw),
    )
    with closing(Store(tmp_path / DATABASE_NAME)) as store:
        store.initialize(
            index,
            {rows[0]["run_hash"]: retained},
            "screening.json",
            journals=[(rows[0]["run_hash"], previous_compressed)],
        )
    source_header = header()
    source_header.update(build_id="v0.111.0", mods=[{"affects_gameplay": gameplay_mod}])

    class Client(IndexClient):
        rate = 60
        api_key = None

        def __init__(self, *args, **kwargs):
            super().__init__(rows, False)
            self.sources = []

        def request(self, route, **kwargs):
            if route.startswith("/api/replays?"):
                return super().request(route)
            self.sources.append(route)
            checker = journal.TrainingJournal(kwargs["listed_build"])
            raw = json.dumps(source_header).encode() + b"\n"
            if not gameplay_mod:
                raw += b'{"t":"end","capture_status":"complete"}\n'
            checker.feed(raw)
            checker.reason = checker.finish()
            return raw, checker, {}, gameplay_mod

    client = Client()
    monkeypatch.setattr(acquisition, "Client", lambda *args, **kwargs: client)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "download",
            "--output",
            str(tmp_path),
            "--refresh-index",
        ],
    )
    download.main()
    assert client.pages == [1]
    assert client.sources == ["/api/runs/0000000000000002/replay"]
    with closing(Store(tmp_path / DATABASE_NAME)) as store:
        refreshed, state = store.load("screening.json")
        assert store.read_journal(rows[0]["run_hash"]) == previous_compressed
    assert state[rows[0]["run_hash"]] == retained
    screened = state[rows[1]["run_hash"]]
    assert screened["build_id"] == "v0.111.0"
    assert screened["mods"] == source_header["mods"]
    assert screened["modifiers"] == []
    if gameplay_mod:
        assert screened["reason"] == "declared_gameplay_mod"
        assert "capture_status" not in screened
    else:
        assert screened["capture_status"] == "complete"
    assert refreshed["refreshed_at"]
    assert refreshed["runs"][rows[0]["run_hash"]]["floors_reached"] == 1
    assert not (tmp_path / "raw").exists()
    assert not list(tmp_path.glob("*.json"))


@pytest.mark.parametrize("policy", [journal.TrainingJournal, journal.ArchiveJournal])
@pytest.mark.parametrize("compressed", [False, True])
def test_transport_applies_selected_journal_policy(tmp_path, monkeypatch, policy, compressed):
    h = header()
    h.update(build_id="v0.111.0", mods=[{"affects_gameplay": True}])
    raw = (
        b"\n".join(
            json.dumps(event).encode()
            for event in (
                h,
                {"t": "console"},
                {"t": "end", "capture_status": "truncated"},
            )
        )
        + b"\n"
    )
    payload = gzip.compress(raw) if compressed else raw
    processes = []

    class Process:
        def __init__(self, args, **kwargs):
            Path(args[args.index("-D") + 1]).write_text("HTTP/1.1 200\n\n")
            self.stdout = io.BytesIO(payload)
            self.returncode = None
            processes.append(self)

        def wait(self, **kwargs):
            self.returncode = 0

        def poll(self):
            return self.returncode

        def terminate(self):
            self.returncode = -15

    monkeypatch.setattr(acquisition.subprocess, "Popen", Process)
    client = acquisition.Client(tmp_path, journal_factory=policy)
    body, checker, _, early = client.request(
        "/api/runs/example/replay",
        journal=True,
        listed_build="v0.111.0",
    )
    assert body == payload
    if policy is journal.TrainingJournal:
        assert early is True
        assert checker.reason == "declared_gameplay_mod"
    else:
        assert early is False
        assert checker.reason is None
        assert checker.console_events == 1
        assert checker.last["capture_status"] == "truncated"
        assert checker.digest.hexdigest() == hashlib.sha256(raw).hexdigest()
    assert processes[0].stdout.closed
    assert processes[0].poll() is not None


def test_journal_request_requires_scope_policy_before_starting_process(tmp_path, monkeypatch):
    def unexpected_process(*args, **kwargs):
        pytest.fail("A journal request without a scope policy must not start curl")

    monkeypatch.setattr(acquisition.subprocess, "Popen", unexpected_process)
    with pytest.raises(ValueError, match="missing_journal_policy"):
        acquisition.Client(tmp_path).request("/api/runs/example/replay", journal=True)
