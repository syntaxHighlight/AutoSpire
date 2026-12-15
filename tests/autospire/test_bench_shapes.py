from pathlib import Path
from runpy import run_path

import pytest

pytestmark = pytest.mark.slow

shapes = run_path(str(Path(__file__).resolve().parents[2] / "scripts/bench_shapes.py"))


def test_graph_keys_ignore_character_identity_and_group_count():
    a = dict(mode=("grouped", 2), order=[0], starts=[0, 33, 65], tiles=3)
    b = dict(a, mode=("single", "Silent"))
    c = dict(a, mode=("single", "Defect"))
    rows = [a, b, dict(a, mode=("grouped", 3), starts=[0, 32, 48, 65]), c, b]
    result = shapes["simulate"](rows, limit=2)
    assert result["hits"] == 4
    assert result["keys"] == 1
    assert result["row_extra"] == 128 / 65 - 1
    assert result["tile_extra"] == 6 / 3 - 1


def test_sampling_uses_dense_extent_not_sum_of_actions():
    rows = [dict(width=2, history=(0, 0, 0), actions=[1, 5], entities=30, terms=70)]
    result = shapes["segments"](rows)
    assert "history" not in result
    assert result["sampling"]["extra"] == 8 * 8 / (2 * 5) - 1
    assert result["actions"]["extra"] == 32 / 6 - 1


def test_compiler_replay_never_collects_its_own_inputs(monkeypatch, tmp_path):
    from dataclasses import dataclass
    from types import SimpleNamespace
    from unittest.mock import Mock

    import torch

    probe = run_path(str(Path(__file__).resolve().parents[2] / "scripts/bench_compile.py"))
    policy, actor = probe["RecipePolicy"], probe["ProbeActor"]
    model = SimpleNamespace(scene=SimpleNamespace())
    worker = SimpleNamespace(model=model)
    observed = []

    @dataclass
    class Pack:
        tokens: torch.Tensor
        character_slices: tuple[tuple[str, int, int], ...]

    def sample(groups, rows=32):
        slices = tuple((str(i), i, i + 1) for i in range(groups))
        policy._scene_forward_packed(model, Pack(torch.zeros(rows), slices))

    def main():
        sample(2)
        sample(3)
        actor.replay(worker)
        actor.replay(worker)

    def diagnose(model, batches, path):
        sample(4, rows=64)
        observed.append([len(batch.character_slices) for batch in batches])
        path.write_text("{}")

    monkeypatch.setattr(policy, "_scene_forward_packed", lambda *args: None)
    monkeypatch.setattr(actor, "replay", lambda *args: None)
    env = probe["run"].__globals__
    copies = Mock(wraps=env["replace"])
    monkeypatch.setitem(env, "replace", copies)
    monkeypatch.setitem(env, "diagnose", diagnose)
    monkeypatch.setitem(env, "main", main)
    monkeypatch.setattr(env["sys"], "argv", ["probe", "frozen", str(tmp_path)])
    probe["run"]()
    assert observed == [[2, 3]]
    assert copies.call_count == 2
