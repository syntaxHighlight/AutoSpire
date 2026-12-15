"""Lightweight Google Drive helper for the Colab L4 Notebook workflow.

No SSH tunnels or background polling: Colab runs notebooks/colab_l4.ipynb directly
in the browser (syncing code via `git pull` or optional Drive tarball), writes
results to MyDrive/AutoSpire/bench/, and this script handles Drive sync & local
result retrieval via `gdrive`.

Usage:
    python3 scripts/colab_drive.py push-notebook
    python3 scripts/colab_drive.py push-src
    python3 scripts/colab_drive.py list-runs
    python3 scripts/colab_drive.py pull-run <run-id>
    python3 scripts/colab_drive.py summarize <run-dir> [--label LABEL]
    python3 scripts/colab_drive.py summarize-ab <base-dir> <cand-dir> [--base-label BASE] [--cand-label CAND]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = REPO / "notebooks" / "colab_l4.ipynb"
OUT_DIR = REPO / ".local" / "colab" / "bench"
COLAB_MIME = "application/vnd.google.colaboratory"

SYNC_PATHS = (
    "pyproject.toml",
    "uv.lock",
    ".python-version",
    "README.md",
    "src",
    "tests",
    "configs",
    "data",
    "scripts",
    "vendor/spire-sim",
)

SYNC_EXCLUDES = (
    "vendor/spire-sim/target",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    "*.pyc",
    "._*",
    ".DS_Store",
)


def _gdrive(args: list[str], *, timeout: int = 120, retries: int = 4) -> str:
    last_err = ""
    for attempt in range(1, retries + 1):
        try:
            proc = subprocess.run(["gdrive", *args], capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            last_err = f"timeout after {timeout}s"
            if attempt < retries:
                time.sleep(2 * attempt)
                continue
            raise RuntimeError(f"gdrive {' '.join(args)} timed out after {retries} attempts") from None
        if proc.returncode == 0:
            return proc.stdout
        last_err = (proc.stdout + "\n" + proc.stderr).strip()[-500:]
        if attempt < retries:
            delay = 5 * attempt if "RATE_LIMIT_EXCEEDED" in last_err or "rateLimitExceeded" in last_err else 2 * attempt
            time.sleep(delay)
    raise RuntimeError(f"gdrive {' '.join(args)} failed: {last_err}")


def _parse_files(raw: str) -> list[dict[str, Any]]:
    if not raw.strip():
        return []
    data = json.loads(raw)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        files = data.get("files", [])
        return files if isinstance(files, list) else []
    return []


def _find_entry(name: str, *, parent_id: str | None = None, entry_type: str | None = None) -> dict[str, Any] | None:
    cmd = ["readonly", "search", "--json", "--name-exact", name]
    if parent_id is not None:
        cmd.extend(["--parent-id", parent_id])
    if entry_type is not None:
        cmd.extend(["--type", entry_type])
    matches = _parse_files(_gdrive(cmd))
    return matches[0] if matches else None


def _extract_or_find_id(
    raw: str, name: str, *, parent_id: str | None = None, entry_type: str | None = None,
) -> str:
    text = raw.strip()
    if text.startswith("{"):
        parsed = json.loads(text)
        if isinstance(parsed, dict) and parsed.get("id"):
            return str(parsed["id"])
    for line in text.splitlines():
        if line.strip().lower().startswith("id:"):
            candidate = line.split(":", 1)[1].strip()
            if candidate:
                return candidate
    found = _find_entry(name, parent_id=parent_id, entry_type=entry_type)
    if found is not None and found.get("id"):
        return str(found["id"])
    raise RuntimeError(f"Uploaded/created {name!r} but could not resolve Drive file ID (output: {text[:200]!r})")


def _ensure_folder(name: str, parent_id: str | None = None) -> str:
    existing = _find_entry(name, parent_id=parent_id, entry_type="folder")
    if existing is not None:
        return str(existing["id"])
    cmd = ["mutate", "mkdir", name]
    if parent_id is not None:
        cmd.extend(["--parent", parent_id])
    raw = _gdrive(cmd)
    return _extract_or_find_id(raw, name, parent_id=parent_id, entry_type="folder")


def _upload_or_update(local_path: Path, *, parent_id: str, remote_name: str | None = None, mime_type: str | None = None) -> str:
    name = remote_name or local_path.name
    existing = _find_entry(name, parent_id=parent_id)
    if existing is not None:
        file_id = str(existing["id"])
        cmd = ["mutate", "update", file_id, str(local_path)]
        if mime_type is not None:
            cmd.extend(["--mime-type", mime_type])
        _gdrive(cmd, timeout=240)
        return file_id
    cmd = ["mutate", "upload", str(local_path), "--parent", parent_id]
    if mime_type is not None:
        cmd.extend(["--mime-type", mime_type])
    raw = _gdrive(cmd, timeout=240)
    return _extract_or_find_id(raw, name, parent_id=parent_id)


def build_source_tarball(src: Path, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    selected = [rel for rel in SYNC_PATHS if (src / rel).exists()]
    if not selected:
        raise ValueError(f"No source paths found under {src}")
    cmd = ["tar"]
    if sys.platform == "darwin":
        cmd.extend(["--no-xattrs", "--no-mac-metadata"])
    for pattern in SYNC_EXCLUDES:
        cmd.append(f"--exclude={pattern}")
    cmd.extend(["-czf", str(dest), *selected])
    env = dict(os.environ, COPYFILE_DISABLE="1")
    subprocess.run(cmd, cwd=str(src), env=env, check=True)
    return dest


def push_notebook(notebook: Path = NOTEBOOK_PATH) -> str:
    if not notebook.is_file():
        raise FileNotFoundError(f"Notebook not found: {notebook}")
    autospire_id = _ensure_folder("AutoSpire")
    file_id = _upload_or_update(notebook, parent_id=autospire_id, mime_type=COLAB_MIME)
    print(f"Uploaded {notebook.name} -> MyDrive/AutoSpire/{notebook.name}")
    print(f"File ID:   {file_id}")
    print(f"Colab URL: https://colab.research.google.com/drive/{file_id}")
    return file_id


def push_src(src: Path = REPO) -> str:
    tarball = OUT_DIR / "autospire-src.tar.gz"
    build_source_tarball(src, tarball)
    autospire_id = _ensure_folder("AutoSpire")
    bench_id = _ensure_folder("bench", autospire_id)
    sync_id = _ensure_folder("sync", bench_id)
    file_id = _upload_or_update(tarball, parent_id=sync_id)
    print(f"Uploaded {tarball.stat().st_size / 1024:.0f} KiB -> MyDrive/AutoSpire/bench/sync/{tarball.name} (id={file_id})")
    return file_id


def list_runs(limit: int = 20) -> list[dict[str, Any]]:
    autospire = _find_entry("AutoSpire", entry_type="folder")
    if autospire is None:
        print("No MyDrive/AutoSpire folder found.")
        return []
    bench = _find_entry("bench", parent_id=str(autospire["id"]), entry_type="folder")
    if bench is None:
        print("No MyDrive/AutoSpire/bench folder found.")
        return []
    entries = _parse_files(_gdrive(["readonly", "ls", str(bench["id"]), "--json", "--max", str(limit)]))
    runs = [e for e in entries if e.get("name") != "sync"]
    runs.sort(key=lambda e: str(e.get("modifiedTime") or e.get("name") or ""), reverse=True)
    for item in runs:
        print(f"{item.get('name', ''):<42} {item.get('id', '')}  {item.get('modifiedTime', '')}")
    return runs


def _download_folder(folder_id: str, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    entries = _parse_files(_gdrive(["readonly", "ls", folder_id, "--json", "--max", "100"]))
    for entry in entries:
        name = str(entry["name"])
        eid = str(entry["id"])
        if entry.get("mimeType") == "application/vnd.google-apps.folder":
            _download_folder(eid, dest / name)
        else:
            _gdrive(["readonly", "download", eid, "--out", str(dest / name)], timeout=180)


def pull_run(run_id: str, dest_root: Path = OUT_DIR) -> Path:
    autospire = _find_entry("AutoSpire", entry_type="folder")
    if autospire is None:
        raise FileNotFoundError("MyDrive/AutoSpire folder not found")
    bench = _find_entry("bench", parent_id=str(autospire["id"]), entry_type="folder")
    if bench is None:
        raise FileNotFoundError("MyDrive/AutoSpire/bench folder not found")
    target = _find_entry(run_id, parent_id=str(bench["id"]), entry_type="folder")
    if target is None:
        raise FileNotFoundError(f"Run folder not found in MyDrive/AutoSpire/bench/: {run_id}")
    local_dir = dest_root / run_id
    _download_folder(str(target["id"]), local_dir)
    print(f"Downloaded {run_id} -> {local_dir}")
    summary_file = local_dir / "ab-summary.txt"
    if summary_file.is_file():
        print("\n" + summary_file.read_text(encoding="utf-8").strip())
    elif (local_dir / "benchmark.json").is_file():
        print("\n" + summarize_run_dir(local_dir, label=run_id))
    return local_dir


def _load_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def summarize_run_dir(run_dir: Path, *, label: str | None = None) -> str:
    sys.path.insert(0, str(REPO / "src"))
    from autospire.bench_online import format_run_summary

    bench = json.loads((run_dir / "benchmark.json").read_text(encoding="utf-8"))
    gpu = _load_json_if_exists(run_dir / "gpu-summary.json")
    setup = _load_json_if_exists(run_dir / "setup.json")
    return format_run_summary(label or run_dir.name, bench, gpu, setup)


def summarize_ab_dirs(base_dir: Path, cand_dir: Path, *, base_label: str = "base", cand_label: str = "cand") -> str:
    sys.path.insert(0, str(REPO / "src"))
    from autospire.bench_online import format_ab_summary, format_run_summary

    base_bench = json.loads((base_dir / "benchmark.json").read_text(encoding="utf-8"))
    cand_bench = json.loads((cand_dir / "benchmark.json").read_text(encoding="utf-8"))
    base_gpu = _load_json_if_exists(base_dir / "gpu-summary.json")
    cand_gpu = _load_json_if_exists(cand_dir / "gpu-summary.json")
    base_setup = _load_json_if_exists(base_dir / "setup.json")
    cand_setup = _load_json_if_exists(cand_dir / "setup.json")
    parts = [
        format_run_summary(f"BASE ({base_label})", base_bench, base_gpu, base_setup),
        format_run_summary(f"CAND ({cand_label})", cand_bench, cand_gpu, cand_setup),
        format_ab_summary(base_label, base_bench, cand_label, cand_bench, base_gpu, cand_gpu),
    ]
    return "\n\n".join(parts)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_nb = sub.add_parser("push-notebook", help="Upload or update notebooks/colab_l4.ipynb on Google Drive")
    p_nb.add_argument("--notebook", type=Path, default=NOTEBOOK_PATH)

    sub.add_parser("push-src", help="Upload 1.9 MiB allowlist source tarball to Drive (optional fallback for uncommitted edits)")

    p_ls = sub.add_parser("list-runs", help="List benchmark runs saved in MyDrive/AutoSpire/bench/")
    p_ls.add_argument("--limit", type=int, default=20)

    p_pull = sub.add_parser("pull-run", help="Download a run folder from Drive and print its summary")
    p_pull.add_argument("run_id")
    p_pull.add_argument("--out", type=Path, default=OUT_DIR)

    p_sum = sub.add_parser("summarize", help="Format a local benchmark directory (used by Notebook and CLI)")
    p_sum.add_argument("run_dir", type=Path)
    p_sum.add_argument("--label", default=None)

    p_ab = sub.add_parser("summarize-ab", help="Format a paired A/B comparison from two local benchmark directories")
    p_ab.add_argument("base_dir", type=Path)
    p_ab.add_argument("cand_dir", type=Path)
    p_ab.add_argument("--base-label", default="base")
    p_ab.add_argument("--cand-label", default="cand")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "push-notebook":
        push_notebook(args.notebook)
    elif args.command == "push-src":
        push_src()
    elif args.command == "list-runs":
        list_runs(args.limit)
    elif args.command == "pull-run":
        pull_run(args.run_id, args.out)
    elif args.command == "summarize":
        print(summarize_run_dir(args.run_dir, label=args.label))
    elif args.command == "summarize-ab":
        print(summarize_ab_dirs(args.base_dir, args.cand_dir, base_label=args.base_label, cand_label=args.cand_label))


if __name__ == "__main__":
    main()
