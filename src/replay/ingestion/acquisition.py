"""Shared replay acquisition: paced requests, retry budgets and reconciled indexes."""

import json
import math
import re
import subprocess
import tempfile
import threading
import time
import zlib
from collections.abc import Callable
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

from replay.ingestion.journal import LIMIT

BASE = "https://spire-codex.com"
FIELDS = (
    "run_hash",
    "character",
    "win",
    "ascension",
    "build_id",
    "player_token",
    "game_mode",
    "submitted_at",
    "floors_reached",
    "was_abandoned",
)
_CURL_RETRYABLE = frozenset({5, 6, 7, 18, 28, 35, 52, 55, 56})
_CURL_REASONS = {
    5: "could_not_resolve_proxy",
    6: "could_not_resolve_host",
    7: "could_not_connect",
    18: "partial_file",
    23: "local_write_error",
    28: "operation_timed_out",
    35: "tls_connect_error",
    47: "too_many_redirects",
    52: "empty_reply",
    55: "send_error",
    56: "receive_error",
    60: "peer_certificate_verification_failed",
    63: "maximum_file_size_exceeded",
    97: "proxy_handshake_failed",
}


def response_headers(path: Path) -> tuple[int, dict[str, str]]:
    try:
        text = path.read_text(errors="replace")
    except FileNotFoundError:
        raise ValueError("missing_http_headers") from None
    blocks = []
    for block in text.split("\n\n"):
        if not block.startswith("HTTP/"):
            continue
        status = block.splitlines()[0].split(maxsplit=2)
        # curl can record a proxy tunnel acknowledgement before the origin
        # responds. It cannot establish the origin's HTTP status.
        if len(status) == 3 and status[2].lower() == "connection established":
            continue
        if 100 <= int(status[1]) < 200:
            continue
        blocks.append(block)
    if not blocks:
        raise ValueError("missing_http_headers")
    lines = blocks[-1].splitlines()
    return int(lines[0].split()[1]), {
        k.lower(): v.strip() for line in lines[1:] if ":" in line for k, v in [line.split(":", 1)]
    }


def retry_delay(value):
    try:
        delay = float(value)
    except (TypeError, ValueError):
        try:
            delay = parsedate_to_datetime(value).timestamp() - time.time()
        except (TypeError, ValueError, OverflowError):
            return None
    return max(0, delay) if math.isfinite(delay) else None


class Client:
    def __init__(self, output, *, api_key=None, requests_per_minute=None, journal_factory=None):
        self.output = output
        if api_key is not None and not re.fullmatch(r"sk-codex-[A-Za-z0-9_-]+", api_key):
            raise ValueError("invalid_api_key_format")
        # Start conservatively for the documented anonymous/registered tiers.
        # Response headers can advertise the actual tier; caller rate is a ceiling.
        if requests_per_minute is not None and (
            not math.isfinite(requests_per_minute) or requests_per_minute <= 0
        ):
            raise ValueError("invalid_requested_rate")
        self.requested_rate = requests_per_minute
        initial_rate = 60 if api_key else 15
        rate = min(initial_rate, requests_per_minute) if requests_per_minute else initial_rate
        self.api_key = api_key
        self.journal_factory = journal_factory
        self.interval = 60 / rate
        self.rate = rate
        now = time.monotonic()
        self.last_request = now - self.interval
        self.next_request = now
        self.blocked_until = now
        self.rate_lock = threading.Lock()
        self.body_bytes = 0
        self.active_requests = 0

    def snapshot(self):
        with self.rate_lock:
            return dict(
                rate=self.rate,
                body_bytes=self.body_bytes,
                active=self.active_requests,
                wait_seconds=max(0, self.next_request - time.monotonic()),
            )

    def wait_for_slot(self):
        while True:
            with self.rate_lock:
                delay = self.next_request - time.monotonic()
                if delay <= 0:
                    self.last_request = time.monotonic()
                    self.next_request = self.last_request + self.interval
                    return
            time.sleep(delay)

    def defer(self, delay):
        with self.rate_lock:
            self.blocked_until = max(self.blocked_until, time.monotonic() + delay)
            self.next_request = max(self.next_request, self.blocked_until)

    def observe_limit(self, headers, status=200, *, retry_fallback=60):
        advertised = headers.get("x-ratelimit-limit", "")
        if advertised.isdigit() and int(advertised) > 0:
            with self.rate_lock:
                self.rate = int(advertised)
                if self.requested_rate is not None:
                    self.rate = min(self.rate, self.requested_rate)
                self.interval = 60 / self.rate
                self.next_request = max(self.blocked_until, self.last_request + self.interval)
        if status == 429 or headers.get("x-ratelimit-remaining") == "0":
            delays = [retry_delay(headers.get("retry-after"))]
            try:
                reset = float(headers.get("x-ratelimit-reset", ""))
                if math.isfinite(reset):
                    delays.append(max(0, reset - time.time()))
            except ValueError:
                pass
            valid = [delay for delay in delays if delay is not None]
            self.defer(max(valid) if valid else retry_fallback)
        elif 500 <= status < 600:
            delay = retry_delay(headers.get("retry-after"))
            self.defer(delay if delay is not None else retry_fallback)

    def request(self, route, journal=False, listed_build=None):
        consumed = [0]
        with self.rate_lock:
            self.active_requests += 1
        try:
            result = self._request(route, journal, listed_build, consumed)
        except (ValueError, OSError, zlib.error, EOFError) as error:
            error.body_bytes = consumed[0]
            raise
        finally:
            with self.rate_lock:
                self.active_requests -= 1
        if result[1] is not None:
            result[1].response_body_bytes_read = consumed[0]
        return result

    def _request(self, route, journal, listed_build, consumed):
        if journal and self.journal_factory is None:
            raise ValueError("missing_journal_policy")
        for attempt in range(3):
            self.wait_for_slot()
            checker = self.journal_factory(listed_build) if journal else None
            with tempfile.TemporaryDirectory(dir=self.output) as directory:
                headers_path = Path(directory) / "headers"
                with tempfile.TemporaryFile() as errors:
                    process = subprocess.Popen(
                        [
                            "curl",
                            "--http1.1",
                            "--suppress-connect-headers",
                            "-sS",
                            "--max-time",
                            "90",
                            "--max-filesize",
                            str(LIMIT),
                            "-D",
                            str(headers_path),
                            *(["--header", "@-"] if self.api_key else []),
                            *(["-H", "Accept-Encoding: gzip"] if journal else []),
                            BASE + route,
                        ],
                        stdout=subprocess.PIPE,
                        stderr=errors,
                        stdin=subprocess.PIPE if self.api_key else subprocess.DEVNULL,
                    )
                    body = bytearray()
                    decoder = None
                    response_observed = False
                    try:
                        if self.api_key:
                            process.stdin.write(f"X-API-Key: {self.api_key}\n".encode())
                            process.stdin.close()
                        while chunk := process.stdout.read(8192):
                            consumed[0] += len(chunk)
                            with self.rate_lock:
                                self.body_bytes += len(chunk)
                            if not response_observed:
                                status, headers = response_headers(headers_path)
                                self.observe_limit(
                                    headers,
                                    status,
                                    retry_fallback=60 if status == 429 else 2**attempt,
                                )
                                response_observed = True
                            if status != 200:
                                # Do not wait on a producer blocked by a full stdout
                                # pipe after deciding not to consume its error body.
                                process.terminate()
                                break
                            body.extend(chunk)
                            if len(body) > LIMIT:
                                raise ValueError("compressed_size_limit")
                            if checker:
                                if len(body) == len(chunk) and chunk.startswith(b"\x1f\x8b"):
                                    decoder = zlib.decompressobj(16 + zlib.MAX_WBITS)
                                decoded = (
                                    decoder.decompress(chunk, LIMIT - checker.size + 1)
                                    if decoder
                                    else chunk
                                )
                                checker.feed(decoded)
                                if checker.reason:
                                    return bytes(body), checker, headers, True
                        process.wait(timeout=95)
                        try:
                            status, headers = response_headers(headers_path)
                        except ValueError as error:
                            if str(error) != "missing_http_headers" or not process.returncode:
                                raise
                        else:
                            if not response_observed:
                                self.observe_limit(
                                    headers, status, retry_fallback=60 if status == 429 else 2**attempt
                                )
                            response_observed = True
                            # A valid origin response takes precedence over curl's
                            # transport failure, including its advertised retry delay.
                            if status == 429 or 500 <= status < 600:
                                continue
                            if status != 200:
                                raise ValueError(f"http_{status}_curl_0")
                        if process.returncode:
                            # Never expose stderr: proxy URLs can contain credentials.
                            # Exit codes provide a stable, safe transport diagnostic.
                            code = process.returncode
                            reason = _CURL_REASONS.get(code, "transport_error")
                            prefix = f"http_{status}_" if response_observed else ""
                            failure = f"{prefix}curl_{code}_{reason}"
                            if code in _CURL_RETRYABLE:
                                if attempt < 2:
                                    self.defer(2**attempt)
                                    continue
                                failure += "_retry_budget_exhausted"
                            raise ValueError(failure)
                        if checker:
                            if decoder and (not decoder.eof or decoder.unused_data):
                                raise ValueError("incomplete_or_multistream_gzip")
                            checker.reason = checker.finish()
                        return bytes(body), checker, headers, False
                    finally:
                        if process.poll() is None:
                            process.terminate()
                        process.wait()
                        process.stdout.close()
        raise ValueError("retry_budget_exhausted")


def validate_source(key, row):
    if not isinstance(key, str) or not re.fullmatch(r"[a-f0-9]{16,64}", key):
        raise ValueError("invalid_run_hash")
    if row.get("run_hash") != key:
        raise ValueError("source_identity_mismatch")


def _submitted_at(value: object) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)


def enumerate_index(
    client: Client,
    index: dict[str, Any],
    max_candidates: int,
    checkpoint: Callable[[], None],
) -> None:
    # Only a completed census is a safe boundary. Keep this baseline fixed
    # across new pages and interrupted refreshes; newly seen duplicates are not one.
    refresh_known = set(index["refresh_known"]) if "refresh_known" in index else None
    boundary = _submitted_at(index.get("refresh_boundary"))
    full_scan = bool(index.get("refresh_full_scan", False))
    while not index["complete"]:
        updated_keys: list[str] = []
        index["_updated_keys"] = updated_keys
        route = "/api/replays?" + urlencode(dict(index["filters"], limit=100, page=index["page"]))
        body, _, _, _ = client.request(route)
        page = json.loads(body)
        index["latest_reported_total"] = page["total"]
        lower_bound = page.get("total_is_lower_bound", False)
        index["total_is_lower_bound"] = lower_bound
        if page["total"] > max_candidates:
            raise ValueError("candidate_budget_exceeded")
        crossed_boundary = False
        for row in page["runs"]:
            key = row["run_hash"]
            validate_source(key, row)
            index["runs"][key] = {k: row.get(k) for k in FIELDS}
            updated_keys.append(key)
            if refresh_known is not None:
                submitted = _submitted_at(row.get("submitted_at"))
                if submitted is None:
                    full_scan = True
                    index["refresh_full_scan"] = True
                elif boundary is None and key in refresh_known:
                    boundary = submitted
                    index["refresh_boundary"] = submitted.isoformat()
                elif boundary is not None and submitted < boundary:
                    crossed_boundary = True
        if len(index["runs"]) > max_candidates:
            raise ValueError("candidate_budget_exceeded")
        last_page = math.ceil(page["total"] / page["per_page"])
        # A timed-out count is only a lower bound; its total_pages cannot
        # terminate enumeration. The upstream query still returns full pages.
        pass_finished = (
            len(page["runs"]) < page["per_page"] if lower_bound else index["page"] >= last_page
        )
        if refresh_known is not None and (
            (crossed_boundary and not full_scan) or pass_finished
        ):
            # Consume the entire tied timestamp group, even across pages.
            # Missing timestamps disable the shortcut for this refresh.
            index["pass"] += 1
            index["complete"] = True
            index["page"] = 1
            index.pop("refresh_known")
            index.pop("refresh_boundary", None)
            index.pop("refresh_full_scan", None)
        elif pass_finished:
            index["pass"] += 1
            # A second enumeration reconciles insertions during offset pagination.
            # The API supplies no snapshot cursor, so this remains an observed census.
            index["complete"] = index["pass"] >= 2 and len(index["runs"]) >= page["total"]
            index["page"] = 1
        else:
            index["page"] += 1
        checkpoint()
        if pass_finished and not index["complete"] and index["pass"] >= 3:
            raise ValueError("index_count_gap_after_three_passes")
