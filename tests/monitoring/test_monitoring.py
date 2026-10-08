import gzip
import json
import os
import random
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from autospire.encoding.tensors import Vocabulary, collate
from autospire.game.actions import ActionSpace
from autospire.game.observation import ObservationAdapter
from autospire.monitoring.metrics import DecisionMetrics, fixed_records, probe, sample_labels
from autospire.policy.model import PolicyConfig, PolicyModel


def example():
    sample = json.loads((Path(__file__).parents[1] / "fixtures/protocol/card-selection.json").read_text())
    obs = ObservationAdapter(game_build="24724944", ascension=0).encode(sample["before"])
    return obs, ActionSpace.from_response(sample["before"]), tuple(sample["action"])


@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "mps", marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="host GPU"),
)])
def test_metrics_match_training_loss_and_probe_preserves_state(device):
    torch.manual_seed(12)
    obs, space, action = example()
    vocab = Vocabulary.from_observations([obs])
    model = PolicyModel(PolicyConfig(vocabulary=vocab, dimension=32, encoder_layers=1)).to(device)
    batch = collate([obs], vocab)
    with torch.no_grad():
        memory = model.encode(batch)
        expected = model.loss(memory, [space], [action]).item()
        metrics = DecisionMetrics()
        metrics.add(model, memory, [space], [action], [sample_labels(obs)])
    assert abs(metrics.result()["token_ce"] - expected) < 1e-6
    with torch.no_grad():
        model.pointer_key.weight.zero_()
        model.symbol_head.weight.zero_()
        model.symbol_head.bias.zero_()
    rng = torch.get_rng_state().clone()
    gpu_rng = torch.mps.get_rng_state().clone() if device == "mps" else None
    python_rng = random.getstate()
    values, cases = probe(model, [(obs, space, action)], diagnostics=True)
    assert model.training
    assert torch.equal(rng, torch.get_rng_state())
    if device == "mps":
        assert torch.equal(gpu_rng, torch.mps.get_rng_state())
    assert python_rng == random.getstate()
    assert all(p.grad is None for p in model.parameters())
    assert values["candidates/entity_tie_fraction"] == 1
    assert values["candidates/normalized_entropy/median"] > 0.999
    assert cases
    assert values["choice/all/count"] > 0
    assert not model.entities._forward_hooks
    assert not model.encoder.layer[0]._forward_hooks


def test_fixed_sampling_does_not_consume_global_rng():
    before = random.getstate()
    a = fixed_records(range(1000), 32, 42)
    assert a == fixed_records(range(1000), 32, 42)
    assert len(set(a)) == 32
    assert any(x >= 32 for x in a)
    assert before == random.getstate()


def test_probe_does_not_compile_temporary_diagnostic_hooks():
    obs, space, action = example()
    model = PolicyModel(PolicyConfig(
        vocabulary=Vocabulary.from_observations([obs]), dimension=16, encoder_layers=1,
    ))

    def reject_compilation(graph, inputs):
        raise AssertionError("Probe must not compile hook-dependent graphs")

    model.encoder.compile(backend=reject_compilation)
    model.decoder.compile(backend=reject_compilation)
    values, rows = probe(model, [(obs, space, action)], diagnostics=True)
    assert rows and values["choice/all/count"] > 0
    assert model.training


@pytest.mark.parametrize("diagnostics", [False, True])
def test_trackio_training_and_resume_stay_local(tmp_path, diagnostics):
    root = Path(__file__).resolve().parents[2]
    dataset = tmp_path / "dataset"
    (dataset / "converted").mkdir(parents=True)
    sample = json.loads((root / "tests/fixtures/protocol/card-selection.json").read_text())
    rows = []
    for name in ("a", "b"):
        rows.append(dict(run_hash=name, player_group=name, seed_hash=name,
                         samples=1, replay_eligibility_version=1, ascension=0))
        with gzip.open(dataset / "converted" / f"{name}.samples.jsonl.gz", "wt") as f:
            f.write(json.dumps(dict(observation=sample["before"], action=sample["action"])) + "\n")
    (dataset / "conversion-summary.json").write_text(json.dumps(rows))
    env = dict(os.environ, TRACKIO_DIR=str(tmp_path / "trackio"),
               TRACKIO_SPACE_ID="must-not-upload/test", TRACKIO_SERVER_URL="http://127.0.0.1:1")
    output = tmp_path / "experiment"
    command = [sys.executable, "src/autospire/cli/imitation.py", "--dataset", str(dataset),
               "--output", str(output), "--epochs", "1", "--dimension", "32",
               "--encoder-layers", "1", "--threads", "2", "--trackio", "--no-dashboard", "--no-tensorboard",
               "--probe-every", "1", "--probe-samples", "1", "--checkpoint-every-epoch"]
    if diagnostics:
        command.append("--diagnostics")
    subprocess.run(command, cwd=root, env=env, check=True, capture_output=True, timeout=90)
    subprocess.run(command + ["--resume", "latest", "--epochs", "2"], cwd=root, env=env,
                   check=True, capture_output=True, timeout=90)
    report = json.loads((output / "bootstrap-metrics.json").read_text())
    assert len(report["epochs"]) == 2
    assert "choice/all/ce" in report["epochs"][-1]["validation"]
    databases = list((tmp_path / "trackio").glob("*.db"))
    assert databases
    with sqlite3.connect(databases[0]) as db:
        dump = "\n".join(json.dumps(json.loads(row[0]))
                         for row in db.execute("SELECT metrics FROM metrics"))
        assert db.execute("SELECT COUNT(DISTINCT run_id) FROM metrics").fetchone()[0] == 1
    assert "train/clipped_fraction" in dump
    if diagnostics:
        assert "probe/validation/representation/layer_1" in dump
        assert "cases/validation" in dump
        assert "update_ratio_sample/encoder" in dump
    else:
        assert "health/entity_collapse_fraction" in dump
        assert "cases/" not in dump
        assert "update_ratio_sample/" not in dump
        assert "validation/phase/" not in dump
        assert "probe/train" not in dump
    control = tmp_path / "control"
    subprocess.run(command + ["--output", str(control), "--epochs", "2", "--no-trackio"],
                   cwd=root, env=env, check=True, capture_output=True, timeout=90)
    monitored = torch.load(sorted((output / "checkpoints").glob("*.pt"))[-1],
                           weights_only=True, map_location="cpu")["model"]
    unmonitored = torch.load(sorted((control / "checkpoints").glob("*.pt"))[-1],
                             weights_only=True, map_location="cpu")["model"]
    assert all(torch.equal(value, unmonitored[name]) for name, value in monitored.items())


def test_dashboard_starts_without_blocking_and_reuses_existing_server(monkeypatch):
    import io
    from types import SimpleNamespace
    from urllib.error import URLError

    from autospire.monitoring import metrics as monitoring

    calls = []
    server = object()

    def show(**kwargs):
        calls.append(kwargs)
        return server, "http://127.0.0.1:7860", None, None

    def absent(*args, **kwargs):
        raise URLError("connection refused")

    monkeypatch.setattr(monitoring, "urlopen", absent)
    api = SimpleNamespace(show=show)
    assert monitoring.start_dashboard(api, "autospire-rl") is server
    assert calls[0]["project"] == "autospire-rl"
    assert calls[0]["block_thread"] is False
    assert calls[0]["share"] is False
    monkeypatch.setattr(monitoring, "urlopen", lambda *a, **kw: io.BytesIO(b"<title>Trackio</title>"))
    assert monitoring.start_dashboard(api) is None
    assert len(calls) == 1
    monkeypatch.setattr(monitoring, "urlopen", lambda *a, **kw: io.BytesIO(b"Other app"))
    assert monitoring.start_dashboard(api) is None
    assert len(calls) == 1
