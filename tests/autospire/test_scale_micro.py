"""Fixed native inputs must be comparable across dense and routed models."""

import json
from pathlib import Path

import pytest
import torch

from autospire.bench.scale_micro import main
from autospire.engine.native import default_extension_path

FORK = Path(__file__).resolve().parents[2] / "vendor" / "spire-sim"


def test_cuda_required_without_explicit_smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA"):
        main(["--model", "unused.yaml", "--output", str(tmp_path)])
    assert not (tmp_path / "micro.json").exists()


@pytest.mark.skipif(not default_extension_path(FORK).is_file(), reason="native simulator not built")
def test_micro_reuses_seeded_native_inputs_across_architectures(tmp_path: Path) -> None:
    def run(name: str, seed: int, extra: str = "") -> dict:
        config = tmp_path / f"{name}.yaml"
        config.write_text("width: 16\nheads: 2\nsceneLayers: AB\ncritic: {layers: 1}\n" + extra)
        output = tmp_path / name
        main([
            "--model", str(config), "--output", str(output), "--batches", "6", "16",
            "--repeats", "2", "--seed", str(seed), "--cpu-smoke",
        ])
        return json.loads((output / "micro.json").read_text())

    dense = run("dense", 123)
    routed = run("routed", 123, (
        "characterExperts: {layers: A, sharedWidth: 32, expertWidth: 16}\n"
        "sceneExperts: {layers: B, sharedWidth: 40, expertWidth: 8}\n"
    ))
    assert dense["input_sha256"] == routed["input_sha256"] != run("other", 124)["input_sha256"]
    assert len(dense["input_sha256"]) == 64
    assert dense["parameter_count"] < routed["parameter_count"]
    assert dense["active_parameter_count"] == routed["active_parameter_count"]
    assert routed["device"] == "cpu" and routed["repeats"] == 2
    assert [row["batch"] for row in routed["batches"]] == [6, 16]
    for row in routed["batches"]:
        assert row["private_records"] > 0
        assert len(row["characters"]) == 6
        assert sum(row["scenes"].values()) == row["batch"]
        assert all(row[key] > 0 for key in ("actor_ms", "critic_ms", "learner_ms"))
    assert set(routed["batches"][-1]["scenes"]) == {"combat", "meta", "map", "card_select"}
