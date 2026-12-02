from pathlib import Path

import pytest

from autospire.cli import _run_directory


@pytest.mark.parametrize("category", ["train", "profile", "replay", "collect"])
def test_run_names_use_category_and_preserve_explicit_paths(category: str, tmp_path: Path) -> None:
    assert _run_directory(category, "sample") == Path(".local/runs") / category / "sample"
    for value in ("./sample", "runs/sample", "sample/", str(tmp_path / "sample"), ".", ".."):
        assert _run_directory(category, value) == Path(value)
