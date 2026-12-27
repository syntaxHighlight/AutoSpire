"""Standalone checkpoint evaluation uses the training panels without touching the learner."""

import asyncio
import json
from pathlib import Path
from typing import Literal

import pytest
from test_online_training import _VICTORY, _install_stub_collector
from test_storage import FakeS3Client, _make_local_checkpoint

from autospire import storage
from autospire.cli import main
from autospire.config import CriticConfig, ModelConfig, TrainingConfig
from autospire.engine import RunTarget
from autospire.json_types import JSONObject, JSONValue
from autospire.rollouts.recipe_collection import RecipeEpisode, _Attempt
from autospire.rollouts.trajectory import NativeMilestones
from autospire.training.checkpoint import _MANIFEST, _WEIGHTS
from autospire.training.dashboard import RunStore
from autospire.training.online import train_configured_online


def _model_config() -> ModelConfig:
    return ModelConfig(16, 2, "A | B", critic=CriticConfig(layers=1, act_boss_heads=4))


def _training_fields(**overrides: JSONValue) -> JSONObject:
    fields: JSONObject = {
        "rounds": 1,
        "groupsPerRound": 2,
        "groupSize": 2,
        "rolloutConcurrency": 1,
        "rolloutBatchWorkLimit": 65536,
        "trainingSeed": 20261121,
        "learningRate": 0.0003,
        "engine": {
            "fork": "vendor/spire-sim",
            "character": "Ironclad",
            "ascension": 0,
            "decisionBudget": 1500,
            "timeoutSeconds": 120,
        },
        "evaluation": None,
    }
    fields.update(overrides)
    return fields


def test_eval_checkpoint_uses_fixed_panels_and_leaves_store_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    experiment, store, output = (tmp_path / name for name in ("train", "store", "eval"))
    calls: list[tuple[str, int | None, str, str]] = []

    async def capture(seed: str, run_id: str, policy_id: str, target: RunTarget | None) -> _Attempt:
        assert target is not None
        calls.append((target.character, target.ascension, seed, policy_id))
        progress = NativeMilestones((16, 16, 14), (1, 1, 1))
        episode = RecipeEpisode(run_id, (), (), _VICTORY, progress, target.ascension or 0, policy_id)
        return _Attempt({"seed": seed, "stop": "terminal"}, episode)

    _install_stub_collector(monkeypatch, checkpoints=experiment / "checkpoints", eval_attempt=capture)
    asyncio.run(train_configured_online(
        _model_config(), TrainingConfig.from_json(_training_fields()), experiment,
        emit=lambda _: None, checkpoint_store=store,
    ))
    (store / "round-2").mkdir()  # Unfinished upload.
    before = {file: file.stat().st_mtime_ns for file in store.rglob("*")}
    args = ["eval", "R1", "--checkpoint-store", str(store), "--ascension", "3", "--seed-prefix", "test-", "--count", "2",
            "--character", "Silent", "--character", "Ironclad"]
    assert main([*args, "--output", str(output)]) == 0
    summary = json.loads((output / "summary.json").read_text())
    assert summary["round"] == 1
    assert summary["policy_seed"] == 0
    assert summary["seeds"] == ["TEST-01", "TEST-02"]
    assert sorted(calls) == [
        (name, 3, seed, summary["policy_id"])
        for name in ("Ironclad", "Silent") for seed in summary["seeds"]
    ]
    events = [json.loads(line) for line in (output / "events.jsonl").read_text().splitlines()]
    assert [event["wins"] for event in events if event["type"] == "rloo_evaluation"] == [2, 2]
    assert RunStore(output).list_runs()[0]["eval_count"] == 1
    assert main([*args, "--output", str(output)]) == 1  # An existing result cannot be overwritten.
    assert {file: file.stat().st_mtime_ns for file in store.rglob("*")} == before
    assert len(calls) == 4

    greedy_out = tmp_path / "eval-greedy"
    assert main([*args, "--output", str(greedy_out), "--greedy"]) == 0
    greedy_summary = json.loads((greedy_out / "summary.json").read_text())
    assert summary["greedy"] is False
    assert greedy_summary["greedy"] is True


def test_remote_eval_and_resume_use_the_restored_round_and_configuration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    fake = FakeS3Client()
    monkeypatch.setattr(storage, "_make_s3_client", lambda *, timeout: fake)
    location = storage.parse_storage("s3://bucket/sub")
    assert location is not None
    source = tmp_path / "source"
    fields = _training_fields(trainingSeed=73, rolloutCharacters=["Silent"])
    from autospire.training import checkpoint_store

    store = checkpoint_store.S3CheckpointStore(storage.S3Backend(location, client=fake), "R1", fields)
    calls: list[tuple[str, str, str]] = []

    async def capture(seed: str, run_id: str, policy_id: str, target: RunTarget | None) -> _Attempt:
        assert target is not None
        calls.append((target.character, seed, policy_id))
        progress = NativeMilestones((16, 16, 14), (1, 1, 1))
        episode = RecipeEpisode(run_id, (), (), _VICTORY, progress, 0, policy_id)
        return _Attempt({"seed": seed, "stop": "terminal"}, episode)

    _install_stub_collector(monkeypatch, checkpoints=source / "checkpoints", eval_attempt=capture)
    asyncio.run(train_configured_online(
        _model_config(), TrainingConfig.from_json(fields), source, emit=lambda _: None, checkpoint_store=store,
    ))
    prefix = "sub/experiments/R1/checkpoints"
    manifest = json.loads(fake.objects[("bucket", f"{prefix}/round-1/{_MANIFEST}")])
    fake.objects[("bucket", f"{prefix}/round-2/{_WEIGHTS}")] = b"interrupted"
    # A stale manifest and model without optimizer.pt are not a committed round, even for inference.
    fake.objects[("bucket", f"{prefix}/round-2/{_MANIFEST}")] = json.dumps({**manifest, "completed_rounds": 2}).encode()
    before = fake.objects.copy()
    restored_dirs: list[Path] = []
    restored_files: list[set[str]] = []
    restore = checkpoint_store.restore_remote_checkpoint

    def restore_then_add_another_round(
        backend: storage.S3Backend, experiment: str, local_dir: Path,
        *, purpose: Literal["resume", "eval", "play"] = "resume",
    ) -> checkpoint_store.RestoredCheckpoint:
        result = restore(backend, experiment, local_dir, purpose=purpose)
        restored_dirs.append(local_dir)
        restored_files.append({path.name for path in local_dir.rglob("*") if path.is_file()})
        # A new local candidate must not change the version selected by the restore.
        _make_local_checkpoint(local_dir / "checkpoints", 9)
        return result

    monkeypatch.setattr(checkpoint_store, "restore_remote_checkpoint", restore_then_add_another_round)
    assert main(["eval", "R1", "--storage", location.display(), "--count", "1", "--seed-prefix", "set-", "--output", "eval"]) == 0
    summary = json.loads(Path("eval/summary.json").read_text())
    assert summary["round"] == 1 and summary["policy_id"] == manifest["online_policy_id"]
    assert calls == [("Silent", "SET-01", summary["policy_id"])]
    assert len(restored_dirs) == 1 and not restored_dirs[0].exists()
    assert restored_files[0] == {"checkpoint.json", "model.pt", "training.json"}
    archived, = (data for (_, key), data in fake.objects.items() if Path(key).match("sub/experiments/R1/eval/*/summary.json"))
    assert json.loads(archived) == summary
    assert {key: data for key, data in fake.objects.items() if key[1].startswith(prefix)} == before

    assert main(["resume", "R1", "--storage", location.display()]) == 0
    assert len(restored_dirs) == 2
    assert restored_files[1] == {"checkpoint.json", "model.pt", "optimizer.pt", "training.json", "model.json"}
    started = json.loads((restored_dirs[1] / "events.jsonl").read_text().splitlines()[0])
    assert started["type"] == "rloo_started" and started["completed_rounds"] == 1
    assert started["policy_id"] == summary["policy_id"]
    assert started["training_seed"] == "73" and started["rollout_characters"] == ["Silent"]


def test_greedy_sampling_picks_argmax_from_native_selection_actions() -> None:
    import torch

    from autospire.recipes import RecipeAction, RecipeOperand
    from autospire.representation.scene_schema import OPERATIONS, ROLES
    from autospire.torch_model.sampling_policy import SamplingPolicy
    from tests.autospire.conftest import native_decision

    torch.manual_seed(7)
    model = SamplingPolicy(8, 8, operations=OPERATIONS, roles=ROLES)
    frame = native_decision(
        "decision",
        [[0], [1], [2]],
        sections=(("player", 1), ("selection", 1), ("deck", 1)),
        actions=(
            RecipeAction("select_one", 0, (RecipeOperand("source", "row", 2),)),
            RecipeAction("finish_selection", 1, ()),
            RecipeAction("cancel", 2, ()),
        ),
    )
    prepared = model.prepare_decision(frame)
    decision = model.decisions((prepared,))[0]
    assert len(decision.root_log_probs) == 3
    expected_root = int(decision.root_log_probs.argmax().item())
    # Greedy must ignore RNG key and always return the argmax action with exact log-prob.
    for key in (0, 1, 999_999):
        ordinals, logps = model.sample_roots_arrays((decision,), (key,), greedy=True)
        assert int(ordinals[0].item()) == expected_root
        assert float(logps[0].item()) == pytest.approx(float(decision.root_log_probs[expected_root].item()))


def test_engine_options_from_config_requires_typed_engine_config() -> None:
    from autospire.config import EngineConfig
    from autospire.engine import EngineOptions

    cfg = EngineConfig.from_json({
        "fork": "vendor/spire-sim",
        "character": "Ironclad",
        "ascension": 2,
        "decisionBudget": 1500,
        "timeoutSeconds": 60,
    })
    opts = EngineOptions.from_config(cfg)
    assert opts.character == "Ironclad" and opts.ascension == 2 and opts.timeout == 60
    with pytest.raises(TypeError, match="Expected EngineConfig"):
        EngineOptions.from_config(cfg.to_json())  # type: ignore[arg-type]


def test_load_sampling_policy_validates_character_experts(
    tmp_path: Path, installed_vocab: object,
) -> None:
    from autospire.config import CharacterExpertsConfig
    from autospire.engine.training_vocabulary import InstalledVocabulary
    from autospire.torch_model.recipe_runtime import sampling_policy
    from autospire.training.checkpoint import save_checkpoint
    from autospire.training.evaluate import load_sampling_policy

    assert isinstance(installed_vocab, InstalledVocabulary)
    model_cfg = ModelConfig(
        16, 2, "A | B",
        character_experts=CharacterExpertsConfig(
            layers="A", shared_width=16, expert_width=16, characters=("Ironclad", "Silent"),
        ),
    )
    saved = save_checkpoint(
        tmp_path,
        1,
        model_configuration=model_cfg.to_json(),
        vocabulary={"recipeVocabularyID": installed_vocab.vocabulary_id, "tableSize": installed_vocab.table_size},
        weights=sampling_policy(installed_vocab.table_size, model_cfg, device="cpu").state_dict(),
        optimizer_configuration={},
        optimizer_state={},
    )
    loaded = load_sampling_policy(saved, installed_vocab, characters=("Ironclad",), device=None)
    assert loaded.has_character_experts
    with pytest.raises(ValueError, match="missing rollout characters: Defect"):
        load_sampling_policy(saved, installed_vocab, characters=("Defect",), device=None)
