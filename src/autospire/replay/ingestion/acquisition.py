"""Shared replay acquisition: paced requests, retry budgets and reconciled indexes."""

import json
import math
import re
import subprocess
import tempfile
import threading
import time
import zlib
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import urlencode

from autospire.replay.ingestion.journal import LIMIT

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


def save(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def response_headers(path):
    text = path.read_text(errors="replace")
    blocks = [b for b in text.split("\n\n") if b.startswith("HTTP/")]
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
        # Use the upstream default until response headers advertise the actual
        # configured limit. An explicit requested rate is an optional upper bound.
        if requests_per_minute is not None and (
            not math.isfinite(requests_per_minute) or requests_per_minute <= 0
        ):
            raise ValueError("invalid_requested_rate")
        self.requested_rate = requests_per_minute
        rate = min(120, requests_per_minute) if requests_per_minute is not None else 120
        self.api_key = api_key
        self.journal_factory = journal_factory
        self.interval = 60 / rate
        self.rate = rate
        now = time.monotonic()
        self.last_request = now - self.interval
        self.next_request = now
        self.blocked_until = now
        self.rate_lock = threading.Lock()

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
                            status, headers = response_headers(headers_path)
                            if not response_observed:
                                self.observe_limit(
                                    headers,
                                    status,
                                    retry_fallback=60 if status == 429 else 2**attempt,
                                )
                                response_observed = True
                            if status != 200:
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
                        status, headers = response_headers(headers_path)
                        if not response_observed:
                            self.observe_limit(
                                headers, status, retry_fallback=60 if status == 429 else 2**attempt
                            )
                        if status == 429 or 500 <= status < 600:
                            continue
                        if status != 200 or process.returncode:
                            raise ValueError(f"http_{status}_curl_{process.returncode}")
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


def enumerate_index(client, index, max_candidates, checkpoint):
    while not index["complete"]:
        route = "/api/replays?" + urlencode(dict(index["filters"], limit=100, page=index["page"]))
        body, _, _, _ = client.request(route)
        page = json.loads(body)
        index["latest_reported_total"] = page["total"]
        lower_bound = page.get("total_is_lower_bound", False)
        index["total_is_lower_bound"] = lower_bound
        if page["total"] > max_candidates:
            raise ValueError("candidate_budget_exceeded")
        for row in page["runs"]:
            key = row["run_hash"]
            if not re.fullmatch(r"[a-f0-9]{16,64}", key):
                raise ValueError("invalid_run_hash")
            index["runs"][key] = {k: row.get(k) for k in FIELDS}
        if len(index["runs"]) > max_candidates:
            raise ValueError("candidate_budget_exceeded")
        last_page = math.ceil(page["total"] / page["per_page"])
        # A timed-out count is only a lower bound; its total_pages cannot
        # terminate enumeration. The upstream query still returns full pages.
        pass_finished = (
            len(page["runs"]) < page["per_page"] if lower_bound else index["page"] >= last_page
        )
        print(
            f"Index pass {index['pass'] + 1} page {index['page']}/"
            f"{'unknown' if lower_bound else last_page}: {len(index['runs'])} unique",
            flush=True,
        )
        if pass_finished:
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
