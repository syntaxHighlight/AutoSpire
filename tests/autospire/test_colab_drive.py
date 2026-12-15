"""Unit tests for the Colab L4 Notebook and lightweight Drive helper."""

from __future__ import annotations

import importlib.util
import json
import sys
import tarfile
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO / "scripts" / "colab_drive.py"
NOTEBOOK_PATH = REPO / "notebooks" / "colab_l4.ipynb"


def _load_colab_drive() -> Any:
    spec = importlib.util.spec_from_file_location("colab_drive_under_test", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_colab_l4_notebook_valid_schema_and_compiles_all_code_cells() -> None:
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert nb["metadata"]["colab"]["gpuType"] == "L4"
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 7
    joined = []
    for idx, cell in enumerate(code_cells):
        src = "".join(cell["source"])
        compile(src, f"colab_l4.ipynb#code-{idx}", "exec")
        joined.append(src)
    all_code = "\n".join(joined)
    assert "https://github.com/syntaxHighlight/AutoSpire.git" in all_code
    assert "scripts/prepare_colab.sh" in all_code
    assert "scripts/bench_gpu.py" in all_code
    assert "scripts/colab_drive.py summarize" in all_code
    assert "runtime.unassign()" in all_code


def test_build_source_tarball_uses_allowlist_and_skips_unrelated_dirs(tmp_path: Path) -> None:
    mod = _load_colab_drive()
    src = tmp_path / "repo"
    (src / "src").mkdir(parents=True)
    (src / "src" / "a.py").write_text("x = 1\n")
    (src / "vendor" / "spire-sim" / "target").mkdir(parents=True)
    (src / "vendor" / "spire-sim" / "tools.py").write_text("ok = True\n")
    (src / "vendor" / "spire-sim" / "target" / "huge.bin").write_bytes(b"0" * 16)
    (src / "vendor" / "sts2-cli").mkdir(parents=True)
    (src / "vendor" / "sts2-cli" / "legacy.dll").write_bytes(b"legacy")
    (src / "pyproject.toml").write_text("[project]\nname='autospire'\n")

    tar_path = tmp_path / "out.tar.gz"
    mod.build_source_tarball(src, tar_path)
    with tarfile.open(tar_path, "r:gz") as tf:
        names = set(tf.getnames())
    assert "src/a.py" in names
    assert "pyproject.toml" in names
    assert "vendor/spire-sim/tools.py" in names
    assert not any("sts2-cli" in n for n in names)
    assert not any("vendor/spire-sim/target" in n for n in names)


def test_summarize_run_and_ab_dirs(tmp_path: Path) -> None:
    mod = _load_colab_drive()
    base_dir = tmp_path / "base"
    cand_dir = tmp_path / "cand"
    base_dir.mkdir()
    cand_dir.mkdir()
    base = {
        "opening_sha256": "abcdef0123456789",
        "measured_rounds": 6, "warmup_rounds": 3, "drain_rounds": 1,
        "committed_policy_decisions_per_second": 1500.0,
        "update_decisions_per_second": 1600.0,
        "capture_decisions_per_second": 2100.0,
        "commit_interval_seconds": 15.0,
        "update_seconds": 14.0,
        "capture_seconds": 11.0,
        "capture_update_overlap_seconds": 10.0,
        "mean_group_lag": 1.5, "max_group_lag": 2, "vtrace_episodes": 180,
        "critic_visible": {"reused_rows": 100000, "max_stored_rows": 40000, "rounds_with_reuse": 6},
        "memory": {"round_peak_active_bytes": 7 * 1024**3},
        "process_peak_rss_bytes": 3 * 1024**3,
    }
    cand = {**base, "committed_policy_decisions_per_second": 1650.0, "update_decisions_per_second": 1760.0}
    (base_dir / "benchmark.json").write_text(json.dumps(base))
    (cand_dir / "benchmark.json").write_text(json.dumps(cand))
    (base_dir / "setup.json").write_text(json.dumps({"environment": {"accelerator": "NVIDIA L4"}}))
    (cand_dir / "setup.json").write_text(json.dumps({"environment": {"accelerator": "NVIDIA L4"}}))
    (base_dir / "gpu-summary.json").write_text(json.dumps({"window": {"utilization.gpu": 60.0}, "updates": {"utilization.gpu": 62.0}}))
    (cand_dir / "gpu-summary.json").write_text(json.dumps({"window": {"utilization.gpu": 66.0}, "updates": {"utilization.gpu": 68.0}}))

    single = mod.summarize_run_dir(cand_dir, label="l4-smoke")
    assert "NVIDIA L4" in single and "1650.0 dec/s" in single and "reused_rows=100000" in single

    ab = mod.summarize_ab_dirs(base_dir, cand_dir, base_label="old", cand_label="new")
    assert "+10.0%" in ab and "gpu_util % (window)" in ab

    (cand_dir / "benchmark.json").write_text(json.dumps({**cand, "opening_sha256": "mismatch"}))
    with pytest.raises(ValueError, match="opening mismatch"):
        mod.summarize_ab_dirs(base_dir, cand_dir)


def test_push_notebook_uses_colab_mime_and_updates_in_place(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load_colab_drive()
    nb = tmp_path / "colab_l4.ipynb"
    nb.write_text("{}\n")
    calls: list[list[str]] = []
    existing_nb: list[dict[str, str]] = []

    def fake_gdrive(args: list[str], **kw: Any) -> str:
        calls.append(args)
        if args[:2] == ["readonly", "search"]:
            name = args[args.index("--name-exact") + 1]
            if name == "AutoSpire":
                return json.dumps([{"id": "folder-autospire", "name": "AutoSpire"}])
            return json.dumps(existing_nb)
        if args[:2] == ["mutate", "upload"]:
            existing_nb.append({"id": "nb-file-123", "name": "colab_l4.ipynb"})
            return "Uploaded colab_l4.ipynb\n"
        if args[:2] == ["mutate", "update"]:
            return ""
        raise AssertionError(f"Unexpected gdrive call: {args}")

    monkeypatch.setattr(mod, "_gdrive", fake_gdrive)
    first_id = mod.push_notebook(nb)
    assert first_id == "nb-file-123"
    assert any(c[:2] == ["mutate", "upload"] and mod.COLAB_MIME in c for c in calls)

    calls.clear()
    second_id = mod.push_notebook(nb)
    assert second_id == "nb-file-123"
    assert any(c[:3] == ["mutate", "update", "nb-file-123"] and mod.COLAB_MIME in c for c in calls)
