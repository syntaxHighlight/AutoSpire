"""Download a bounded, balanced public replay cohort without credentials."""

import argparse
import gzip
import hashlib
import json
import subprocess
import time
from pathlib import Path
from urllib.parse import urlencode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    raw = args.output / "raw"
    raw.mkdir(exist_ok=True)
    last_request = 0.0

    def get(url):
        nonlocal last_request
        for attempt in range(3):
            time.sleep(max(0, last_request + 4.2 - time.monotonic()))
            last_request = time.monotonic()
            result = subprocess.run(
                [
                    "curl",
                    "--http1.1",
                    "-L",
                    "--compressed",
                    "--fail",
                    "--max-time",
                    "30",
                    "--max-filesize",
                    "16777216",
                    "-sS",
                    url,
                ],
                capture_output=True,
            )
            if result.returncode == 0:
                return result.stdout
            # Conservative backoff also covers transient 429; no concurrent requests.
            time.sleep(30 * (attempt + 1))
        raise RuntimeError(f"Public download failed after bounded retries: {url}")

    manifest_path = args.output / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
    else:
        manifest = {
            "build_id": "v0.111.0",
            "sampling": "10 latest per character/outcome; 5 characters, 50 wins/50 losses; not population representative",
            "runs": [],
        }
        for character in ("IRONCLAD", "SILENT", "DEFECT", "NECROBINDER", "REGENT"):
            for win in ("true", "false"):
                url = "https://spire-codex.com/api/replays?" + urlencode(
                    {
                        "build_id": "v0.111.0",
                        "players": 1,
                        "character": character,
                        "win": win,
                        "limit": 10,
                    }
                )
                rows = json.loads(get(url))["runs"]
                if len(rows) != 10:
                    raise RuntimeError("Insufficient cohort stratum")
                for row in rows:
                    manifest["runs"].append(
                        {
                            k: row.get(k)
                            for k in (
                                "run_hash",
                                "character",
                                "win",
                                "ascension",
                                "build_id",
                                "player_token",
                            )
                        }
                    )
                print("Listed", character, win, len(rows), flush=True)
        assert len({r["run_hash"] for r in manifest["runs"]}) == 100
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    for i, row in enumerate(manifest["runs"]):
        path = raw / (row["run_hash"] + ".jsonl.gz")
        if path.exists():
            data = gzip.decompress(path.read_bytes())
            if row.get("sha256") and hashlib.sha256(data).hexdigest() != row["sha256"]:
                raise RuntimeError(f"Cached replay checksum mismatch: {row['run_hash']}")
        else:
            data = get("https://spire-codex.com/api/runs/" + row["run_hash"] + "/replay")
            if data[:2] == b"\x1f\x8b":
                data = gzip.decompress(data)
            if len(data) > 16 * 1024 * 1024:
                raise RuntimeError("Replay exceeds uncompressed bound")
            lines = [json.loads(line) for line in data.splitlines() if line.strip()]
            if not lines or lines[0].get("t") != "header" or lines[-1].get("t") != "end":
                raise RuntimeError("Incomplete journal response")
            path.write_bytes(gzip.compress(data, mtime=0))
        row.update(
            {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data), "path": str(path)}
        )
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        print("Downloaded", i + 1, "/ 100", row["character"], "win", row["win"], flush=True)


if __name__ == "__main__":
    main()
