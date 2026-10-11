"""Copy explicit runtime files and fingerprint the frozen bytes."""

import hashlib
import shutil
from pathlib import Path


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def copy_files(destination: Path, files: dict[str, Path]) -> dict[str, str]:
    fingerprints = {}
    for relative, source in files.items():
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        fingerprints[relative] = file_hash(target)
    return fingerprints
