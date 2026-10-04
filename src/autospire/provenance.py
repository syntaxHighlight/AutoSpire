"""Identify the actual engine checkout used to capture validation fixtures."""

import hashlib
import subprocess
from pathlib import Path
from typing import Any


def engine_provenance(engine: Path) -> dict[str, Any]:
    engine = engine.resolve()

    def git(*args: str) -> str:
        return subprocess.check_output(["git", "-C", str(engine), *args], text=True).strip()

    return {
        "engine_commit": git("rev-parse", "HEAD"),
        "engine_dirty": bool(git("status", "--porcelain", "--untracked-files=normal")),
        "sources_sha256": {
            str(path.relative_to(engine)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted((engine / "src").rglob("*.cs"))
            if not {"obj", "bin"} & set(path.relative_to(engine).parts)
        },
    }
