"""Enumerate public replay candidates and screen journals before engine replay.

Resumable, globally paced requests. Output stays in the requested dataset;
ready means eligible for conversion, never that a replay has been validated.
"""

import argparse
import fcntl
import gzip
import hashlib
import json
import math
import re
import subprocess
import tempfile
import threading
import time
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import urlencode

from autospire.replay_compatibility import game_version_matches

BASE = "https://spire-codex.com"
BUILD = "v0.111.0+41cef1ea"
LIMIT = 16 * 1024 * 1024
FIELDS = (
    "run_hash",
    "character",
    "win",
    "ascension",
    "build_id",
    "player_token",
    "game_mode",
    "submitted_at",
)


def save(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def header_reason(header, listed_build=None):
    if header.get("t") != "header":
        raise ValueError("missing_header")
    if not game_version_matches(header, listed_build):
        return "unsupported_version"
    if "replay_version" in header and header["replay_version"] != 7:
        return "unsupported_version"
    required = (
        "build_id_full",
        "replay_version",
        "player_count",
        "mods",
        "modifiers",
        "game_mode",
        "floor",
    )
    if header.get("t") != "header" or any(k not in header for k in required):
        raise ValueError("missing_header_fields")
    if any(type(header[k]) is not int for k in ("replay_version", "player_count", "floor")):
        raise ValueError("invalid_header_numbers")
    if not isinstance(header["build_id_full"], str) or not isinstance(header["game_mode"], str):
        raise ValueError("invalid_header_strings")
    if not isinstance(header["mods"], list) or not isinstance(header["modifiers"], list):
        raise ValueError("invalid_mod_fields")
    if any(
        not isinstance(m, dict) or type(m.get("affects_gameplay")) is not bool
        for m in header["mods"]
    ):
        raise ValueError("unknown_mod_gameplay_status")
    if header["replay_version"] != 7:
        return "unsupported_version"
    if header["player_count"] != 1:
        return "multiplayer"
    if any(m["affects_gameplay"] for m in header["mods"]):
        return "declared_gameplay_mod"
    if header["modifiers"] or header["game_mode"] == "daily":
        return "unsupported_run_modifiers"
    if header["floor"] > 0:
        return "excluded_missing_run_start"
    return None


class Journal:
    def __init__(self, listed_build=None):
        self.listed_build = listed_build
        self.buffer = b""
        self.size = 0
        self.header = None
        self.first_event = None
        self.last = None
        self.reason = None
        self.digest = hashlib.sha256()

    def feed(self, data):
        self.size += len(data)
        if self.size > LIMIT:
            raise ValueError("uncompressed_size_limit")
        self.digest.update(data)
        self.buffer += data
        while b"\n" in self.buffer:
            line, self.buffer = self.buffer.split(b"\n", 1)
            self.line(line)
            if self.reason:
                return

    def line(self, line):
        if not line.strip():
            return
        event = json.loads(line)
        if not isinstance(event, dict) or "t" not in event:
            raise ValueError("invalid_event")
        if self.header is None:
            self.header = event
            self.reason = header_reason(event, self.listed_build)
        else:
            if self.first_event is None and event["t"] not in {"deck", "map"}:
                self.first_event = event
                if event["t"] == "resume":
                    self.reason = "excluded_missing_run_start"
            if event["t"] == "console":
                self.reason = "excluded_console_commands"
        self.last = event

    def finish(self):
        self.line(self.buffer)
        if self.reason:
            return self.reason
        if self.header is None or self.last.get("t") != "end":
            raise ValueError("missing_end")
        if "capture_status" not in self.last:
            raise ValueError("missing_capture_status")
        if self.last["capture_status"] != "complete":
            return "incomplete_capture"
        return None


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
        return max(0, float(value))
    except ValueError:
        return max(0, parsedate_to_datetime(value).timestamp() - time.time())


class Client:
    def __init__(self, output, *, api_key=None, requests_per_minute=None):
        self.output = output
        if api_key is not None and not re.fullmatch(r"sk-codex-[A-Za-z0-9_-]+", api_key):
            raise ValueError("invalid_api_key_format")
        # Both routes used by this downloader have explicit per-IP 120/minute
        # limits, overriding the blanket browse/key tiers. See replays.get and
        # replays.browse in the upstream routers; live headers may lower them.
        cap = 120
        rate = requests_per_minute if requests_per_minute is not None else 110
        if not 0 < rate <= cap:
            raise ValueError("requested_rate_exceeds_replay_endpoint_limit")
        self.api_key = api_key
        self.interval = 60 / rate
        self.rate = rate
        self.last_request = time.monotonic()
        self.next_request = time.monotonic() + 4.2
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
            self.next_request = max(self.next_request, time.monotonic() + delay)

    def observe_limit(self, headers):
        advertised = headers.get("x-ratelimit-limit", "")
        if advertised.isdigit() and int(advertised) > 0:
            with self.rate_lock:
                self.rate = min(self.rate, int(advertised) * 0.92)
                self.interval = 60 / self.rate
                self.next_request = max(self.next_request, self.last_request + self.interval)

    def request(self, route, journal=False, listed_build=None):
        for attempt in range(3):
            self.wait_for_slot()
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
                    checker = Journal(listed_build) if journal else None
                    decoder = None
                    try:
                        if self.api_key:
                            process.stdin.write(f"X-API-Key: {self.api_key}\n".encode())
                            process.stdin.close()
                        while chunk := process.stdout.read(8192):
                            status, headers = response_headers(headers_path)
                            if status != 200:
                                break
                            # Apply once per response, not once per body chunk.
                            if not body:
                                self.observe_limit(headers)
                            if headers.get("x-ratelimit-remaining") == "0":
                                self.defer(retry_delay(headers.get("retry-after", "60")))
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
                        if status == 429 or 500 <= status < 600:
                            delay = retry_delay(headers.get("retry-after", str(30 * (attempt + 1))))
                            self.defer(delay)
                            continue
                        if status != 200 or process.returncode:
                            raise ValueError(f"http_{status}_curl_{process.returncode}")
                        if headers.get("x-ratelimit-remaining") == "0":
                            self.defer(retry_delay(headers.get("retry-after", "60")))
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


def cached_journal(path, expected_hash, listed_build=None):
    checker = Journal(listed_build)
    digest = hashlib.sha256()
    # Validate the complete cached source hash even when screening rejects its header.
    with gzip.open(path, "rb") as source:
        size = 0
        while chunk := source.read(8192):
            size += len(chunk)
            if size > LIMIT:
                raise ValueError("cached_size_limit")
            digest.update(chunk)
            if not checker.reason:
                checker.feed(chunk)
    if digest.hexdigest() != expected_hash:
        raise ValueError("cached_checksum_mismatch")
    if not checker.reason:
        checker.reason = checker.finish()
    return checker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-manifest", type=Path, default=Path("data/replay-manifest-v1.json"))
    parser.add_argument("--max-candidates", type=int, default=6000)
    parser.add_argument("--max-downloads", type=int, default=6000)
    parser.add_argument("--max-body-bytes", type=int, default=1024 * 1024 * 1024)
    parser.add_argument("--api-key-file", type=Path, help="Private local key file; never logged")
    parser.add_argument("--requests-per-minute", type=float)
    parser.add_argument("--workers", type=int, choices=(1, 2, 4), default=2)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    lock = (args.output / "download.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (args.output / "raw").mkdir(exist_ok=True)
    index_path = args.output / "index.json"
    state_path = args.output / "screening.json"
    index = (
        json.loads(index_path.read_text())
        if index_path.exists()
        else {
            "filters": {"build_id": "v0.111.0", "players": 1},
            "runs": {},
            "pass": 0,
            "page": 1,
            "complete": False,
            "started_at": datetime.now(UTC).isoformat(),
        }
    )
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    cache = {r["run_hash"]: r for r in json.loads(args.cache_manifest.read_text())["runs"]}
    client = Client(
        args.output,
        api_key=args.api_key_file.read_text().strip() if args.api_key_file else None,
        requests_per_minute=args.requests_per_minute,
    )

    def checkpoint(phase):
        save(state_path, state)
        ready = [
            dict(index["runs"][key], **{k: value[k] for k in ("path", "sha256", "bytes")})
            for key, value in state.items()
            if value["status"] == "ready"
        ]
        save(
            args.output / "manifest.json",
            {
                "build_id": "v0.111.0",
                "sampling": "All discovered single-player candidates; "
                "source screening only, engine validation required",
                "runs": ready,
            },
        )
        counts = dict(Counter(v["status"] for v in state.values()))
        save(
            args.output / "progress.json",
            {
                "updated_at": datetime.now(UTC).isoformat(),
                "phase": phase,
                "authentication": "api_key" if client.api_key else "anonymous",
                "requests_per_minute": client.rate,
                "indexed": len(index["runs"]),
                "index_complete": index["complete"],
                "screened": len(state),
                "counts": counts,
                "reasons": dict(Counter(v.get("reason", "eligible") for v in state.values())),
                "response_body_bytes_read": sum(v.get("body_bytes", 0) for v in state.values()),
            },
        )

    while not index["complete"]:
        route = "/api/replays?" + urlencode(dict(index["filters"], limit=100, page=index["page"]))
        body, _, _, _ = client.request(route)
        page = json.loads(body)
        index["latest_reported_total"] = page["total"]
        if page["total"] > args.max_candidates:
            raise ValueError("candidate_budget_exceeded")
        for row in page["runs"]:
            key = row["run_hash"]
            if not re.fullmatch(r"[a-f0-9]{16,64}", key):
                raise ValueError("invalid_run_hash")
            index["runs"][key] = {k: row.get(k) for k in FIELDS}
        if len(index["runs"]) > args.max_candidates:
            raise ValueError("candidate_budget_exceeded")
        last_page = math.ceil(page["total"] / page["per_page"])
        print(
            f"Index pass {index['pass'] + 1} page {index['page']}/{last_page}: "
            f"{len(index['runs'])} unique",
            flush=True,
        )
        if index["page"] >= last_page:
            index["pass"] += 1
            # A second enumeration reconciles insertions during offset pagination.
            # The API supplies no snapshot cursor, so this remains an observed census.
            index["complete"] = index["pass"] >= 2 and len(index["runs"]) >= page["total"]
            if not index["complete"] and index["pass"] >= 3:
                save(index_path, index)
                raise ValueError("index_count_gap_after_three_passes")
            index["page"] = 1
        else:
            index["page"] += 1
        save(index_path, index)
        checkpoint("indexing")

    work = []
    for key, row in index["runs"].items():
        previous = state.get(key, {})
        version_recheck = (
            previous.get("reason") == "unsupported_version"
            and previous.get("replay_version") == 7
            and previous.get("screening_version", 1) < 2
        )
        if previous.get("status") in {"ready", "rejected", "unavailable"} and not version_recheck:
            continue
        work.append((key, row))

    def screen(item):
        key, row = item
        value = {"status": "pending", "screening_version": 2}
        try:
            cached = cache.get(key)
            if cached and Path(cached["path"]).is_file():
                checker = cached_journal(Path(cached["path"]), cached["sha256"], row["build_id"])
                value["cache_hit"] = True
                path = Path(cached["path"])
            else:
                body, checker, _, early = client.request(
                    f"/api/runs/{key}/replay", journal=True, listed_build=row["build_id"]
                )
                value.update(body_bytes=len(body), early_stop=early)
                path = args.output / "raw" / f"{key}.jsonl.gz"
                if not checker.reason:
                    temporary = path.with_suffix(".part")
                    temporary.write_bytes(
                        body if body.startswith(b"\x1f\x8b") else gzip.compress(body, mtime=0)
                    )
                    temporary.replace(path)
            value.update(
                status="rejected" if checker.reason else "ready",
                build_id_full=checker.header.get("build_id_full"),
                replay_version=checker.header.get("replay_version"),
            )
            if checker.reason:
                value["reason"] = checker.reason
            else:
                value.update(
                    path=str(path.resolve()), bytes=checker.size, sha256=checker.digest.hexdigest()
                )
        except (ValueError, OSError, zlib.error, EOFError) as error:
            value.update(reason=str(error), status="pending")
            if str(error) in {"http_404_curl_0", "http_410_curl_0"}:
                # Listed metadata may outlive a removed/private replay. Preserve
                # this distinction rather than treating it as invalid training data.
                value["status"] = "unavailable"
        return key, value

    downloads = 0
    consecutive_errors = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for offset in range(0, len(work), args.workers):
            if sum(v.get("body_bytes", 0) for v in state.values()) >= args.max_body_bytes:
                checkpoint("transfer_budget_reached")
                return
            batch = []
            for item in work[offset : offset + args.workers]:
                cached = cache.get(item[0])
                if not (cached and Path(cached["path"]).is_file()):
                    if downloads >= args.max_downloads:
                        break
                    downloads += 1
                batch.append(item)
            if not batch:
                break
            for key, value in pool.map(screen, batch):
                state[key] = value
                checkpoint("downloading")
                consecutive_errors = consecutive_errors + 1 if value["status"] == "pending" else 0
                if consecutive_errors >= 5:
                    checkpoint("paused_after_errors")
                    raise RuntimeError(
                        "Five consecutive errors; inspect pending records before resuming"
                    )
                if len(state) % 25 == 0 or value["status"] == "pending":
                    print(
                        f"Screened {len(state)}/{len(index['runs'])}: "
                        f"{dict(Counter(v['status'] for v in state.values()))}",
                        flush=True,
                    )
    phase = "download_budget_reached"
    if len(state) == len(index["runs"]):
        phase = (
            "finished_with_pending"
            if any(v["status"] == "pending" for v in state.values())
            else "finished"
        )
    checkpoint(phase)
    print((args.output / "progress.json").read_text(), flush=True)


if __name__ == "__main__":
    main()
