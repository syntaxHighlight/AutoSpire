import asyncio
import errno
import json
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

import pytest

from autospire.config import (
    MOONLIGHT_MUON_KIND,
    ModelConfig,
    TrainingConfig,
    read_config,
)
from autospire.json_types import JSONObject, json_object
from autospire.training import checkpoint
from autospire.training.checkpoint import (
    CheckpointError,
    CheckpointExistsError,
    CheckpointMetadata,
    ExperimentLock,
    ExperimentLockedError,
    load_checkpoint,
    load_latest_checkpoint,
    prune_checkpoints,
    read_checkpoint_metadata,
    save_checkpoint,
    update_checkpoint_progress,
)

MODEL: JSONObject = ModelConfig(16, 2, 4, 1, "A | B").to_json()
_RLOO_FIXTURE = Path(__file__).with_name("fixtures") / "rloo.json"
OPTIMIZER: JSONObject = {"kind": MOONLIGHT_MUON_KIND, "learningRate": 0.01, "weightDecay": 0.01}
VOCABULARY: JSONObject = {
    "recipeVocabularyID": "vocab-fp-1",
    "tableSize": 5000,
    "criticMoveVocabularyID": "move-fp-1",
    "criticMoveCount": 12,
}


@pytest.fixture
def stub_tensor_io(monkeypatch: pytest.MonkeyPatch) -> None:
    def write(path: Path, arrays: Mapping[str, object]) -> None:
        assert not arrays
        path.write_bytes(path.name.encode("utf-8"))

    def load(path: Path) -> dict[str, object]:
        data = path.read_bytes()
        if data != path.name.encode("utf-8"):
            raise CheckpointError(f"Could not load checkpoint tensors: {path}")
        return {}

    monkeypatch.setattr(checkpoint, "_write_arrays", write)
    monkeypatch.setattr(checkpoint, "_load_arrays", load)


def _publish_without_tensors(
    directory: Path, completed_rounds: int, *, optimizer_updates: int = 0, curriculum_state: JSONObject | None = None,
) -> CheckpointMetadata:
    return save_checkpoint(
        directory, completed_rounds, model_configuration=MODEL, vocabulary=VOCABULARY,
        optimizer_configuration=OPTIMIZER, weights={}, optimizer_state={},
        optimizer_updates=optimizer_updates, curriculum_state=curriculum_state,
        online_policy_id=f"session:{optimizer_updates}",
    )


@pytest.mark.usefixtures("stub_tensor_io")
def test_checkpoint_persists_optimizer_updates_and_optional_curriculum_state(tmp_path: Path) -> None:
    state: JSONObject = {"sample_counts": {"seed-1": 2}, "promotions": [1]}
    saved = _publish_without_tensors(tmp_path, 4, optimizer_updates=2, curriculum_state=state)
    loaded = read_checkpoint_metadata(tmp_path, 4)
    assert loaded == saved
    assert loaded.optimizer_updates == 2
    assert loaded.curriculum_state == state
    assert loaded.online_policy_id == "session:2"

    without_state = _publish_without_tensors(tmp_path, 1)
    assert read_checkpoint_metadata(tmp_path, 1).curriculum_state is None
    assert "curriculum_state" not in json.loads((without_state.directory / "checkpoint.json").read_bytes())

    path = saved.directory / "checkpoint.json"
    manifest = json.loads(path.read_bytes())
    manifest["curriculum_state"] = []
    path.write_text(json.dumps(manifest))
    with pytest.raises(CheckpointError, match="Invalid checkpoint metadata"):
        read_checkpoint_metadata(tmp_path, 4)


def test_experiment_lock_is_exclusive_and_released_on_exception(tmp_path: Path) -> None:
    experiment = tmp_path / "experiment"
    with pytest.raises(RuntimeError, match="exercise exception"), ExperimentLock(experiment):
        with pytest.raises(ExperimentLockedError), ExperimentLock(experiment):
            pytest.fail("concurrent trainer acquired the same lock")
        raise RuntimeError("exercise exception")
    with ExperimentLock(experiment):
        assert (experiment / "train.lock").is_file()


def test_experiment_lock_rejects_a_symlink(tmp_path: Path) -> None:
    target = tmp_path / "other"
    target.write_bytes(b"original")
    (tmp_path / "train.lock").symlink_to(target)
    with pytest.raises(OSError) as caught, ExperimentLock(tmp_path):
        pytest.fail("trainer acquired a symlink lock")
    assert caught.value.errno in (errno.ELOOP, errno.EMLINK)
    assert target.read_bytes() == b"original"


@pytest.mark.usefixtures("stub_tensor_io")
def test_failed_publish_leaves_last_round_and_no_leftover_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = _publish_without_tensors(tmp_path, 0)
    real_replace = checkpoint.os.replace

    def fail_replace(source: Path, destination: Path) -> None:
        if destination != tmp_path / "round-1":
            real_replace(source, destination)
            return
        assert (source / "checkpoint.json").is_file()
        assert destination.name == "round-1"
        raise OSError(errno.EIO, "simulated rename failure")

    with monkeypatch.context() as context:
        context.setattr(checkpoint.os, "replace", fail_replace)
        with pytest.raises(OSError, match="simulated rename failure"):
            _publish_without_tensors(tmp_path, 1)
    assert sorted(item.name for item in tmp_path.iterdir()) == ["round-0"]
    assert read_checkpoint_metadata(tmp_path, 0) == original
    assert _publish_without_tensors(tmp_path, 1).completed_rounds == 1
    with pytest.raises(CheckpointExistsError):
        _publish_without_tensors(tmp_path, 1)


@pytest.mark.usefixtures("stub_tensor_io")
def test_prune_checkpoints_removes_only_earlier_rounds(tmp_path: Path) -> None:
    _publish_without_tensors(tmp_path, 0)
    _publish_without_tensors(tmp_path, 1)
    current = _publish_without_tensors(tmp_path, 2)
    _publish_without_tensors(tmp_path, 3)
    note = tmp_path / "notes.txt"
    note.write_text("keep")

    prune_checkpoints(current)
    assert sorted(item.name for item in tmp_path.iterdir()) == ["notes.txt", "round-2", "round-3"]
    assert read_checkpoint_metadata(tmp_path, 2) == current

    # Pruning again with no earlier rounds is a no-op.
    prune_checkpoints(current)
    assert sorted(item.name for item in tmp_path.iterdir()) == ["notes.txt", "round-2", "round-3"]


def test_checkpoint_progress_keeps_round_loadable_during_and_after_failed_replace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    original = save_checkpoint(
        tmp_path, 1, model_configuration=MODEL, vocabulary=VOCABULARY,
        optimizer_configuration=OPTIMIZER, weights={"w": torch.ones(2)}, optimizer_state={"optimizer.step": torch.tensor(1)},
        optimizer_updates=1, online_policy_id="session:1",
    )
    tensors = {file: file.stat() for file in original.directory.glob("*.safetensors")}
    manifest = original.directory / "checkpoint.json"
    state: JSONObject = {"progress": {"Ironclad": 1}}

    def update() -> CheckpointMetadata:
        return update_checkpoint_progress(
            tmp_path, 1, online_policy_id="session:1", optimizer_updates=1, curriculum_state=state, evaluated_round=1,
        )

    def verify_latest(expected: CheckpointMetadata) -> None:
        loaded = load_latest_checkpoint(tmp_path)
        assert loaded is not None and loaded.metadata == expected
        torch.testing.assert_close(loaded.weights["w"], torch.ones(2))
        assert loaded.optimizer_state["optimizer.step"].item() == 1
        for path, before in tensors.items():
            after = path.stat()
            assert (after.st_ino, after.st_mtime_ns) == (before.st_ino, before.st_mtime_ns)

    def fail_replace(source: Path, destination: Path) -> None:
        assert destination == manifest
        assert json.loads(source.read_bytes())["evaluated_round"] == 1
        verify_latest(original)
        raise OSError(errno.EIO, "simulated manifest failure")

    with monkeypatch.context() as context:
        context.setattr(checkpoint.os, "replace", fail_replace)
        with pytest.raises(OSError, match="simulated manifest failure"):
            update()

    assert set(original.directory.iterdir()) == {manifest, *tensors}
    verify_latest(original)
    updated = update()
    assert updated == replace(original, curriculum_state=state, evaluated_round=1)
    verify_latest(updated)


@pytest.mark.usefixtures("stub_tensor_io")
@pytest.mark.parametrize(("policy", "completed", "evaluated"), [
    ("discarded", 2, 1), ("session:1", 1, 1), ("session:1", 2, 2),
])
def test_checkpoint_rejects_receipts_outside_pending_evaluation(
    tmp_path: Path, policy: str, completed: int, evaluated: int,
) -> None:
    saved = _publish_without_tensors(tmp_path, 2, optimizer_updates=1)
    receipts: JSONObject = {"round-2-Ironclad": {"policy_id": policy, "round": completed, "status": "completed"}}
    with pytest.raises(CheckpointError, match="receipt"):
        update_checkpoint_progress(
            tmp_path, 2, online_policy_id="session:1", optimizer_updates=1, curriculum_state=None,
            evaluated_round=evaluated, evaluation_receipts=receipts,
        )
    assert read_checkpoint_metadata(tmp_path, 2) == saved

    path = saved.directory / "checkpoint.json"
    manifest = json.loads(path.read_bytes())
    manifest.update(evaluation_receipts=receipts, evaluated_round=evaluated)
    path.write_text(json.dumps(manifest))
    with pytest.raises(CheckpointError, match="receipt"):
        read_checkpoint_metadata(tmp_path, 2)


@pytest.mark.usefixtures("stub_tensor_io")
@pytest.mark.parametrize(("policy_id", "updates", "evaluated"), [
    ("different", 1, 2), ("session:1", 2, 2), ("session:1", 1, 0), ("session:1", 1, 3),
])
def test_checkpoint_progress_rejects_changed_identity_or_invalid_evaluation(
    tmp_path: Path, policy_id: str, updates: int, evaluated: int,
) -> None:
    _publish_without_tensors(tmp_path, 2, optimizer_updates=1)
    previous = update_checkpoint_progress(
        tmp_path, 2, online_policy_id="session:1", optimizer_updates=1, curriculum_state=None, evaluated_round=1,
    )
    with pytest.raises(CheckpointError):
        update_checkpoint_progress(
            tmp_path, 2, online_policy_id=policy_id, optimizer_updates=updates,
            curriculum_state=None, evaluated_round=evaluated,
        )
    assert read_checkpoint_metadata(tmp_path, 2) == previous


@pytest.mark.usefixtures("stub_tensor_io")
def test_changing_timeout_rounds_or_learning_rate_resumes_cleanly(tmp_path: Path) -> None:
    fields = read_config(_RLOO_FIXTURE)
    engine = json_object(fields["engine"], "engine")
    initial_training = TrainingConfig.from_json(fields)
    saved = save_checkpoint(
        tmp_path, 2,
        model_configuration=MODEL,
        vocabulary=VOCABULARY,
        optimizer_configuration=initial_training.optimizer_configuration(),
        weights={},
        optimizer_state={},
        optimizer_updates=2, online_policy_id="policy:2",
    )

    # Cross-machine / schedule adjustments do not block resume.
    updated_training = TrainingConfig.from_json({
        **fields,
        "rounds": 512,
        "learningRate": 0.0001,
        "engine": {**engine, "timeoutSeconds": 240},
    })
    resumed = load_latest_checkpoint(
        tmp_path,
        model_configuration=MODEL,
        optimizer_kind=str(updated_training.optimizer_configuration()["kind"]),
        vocabulary=VOCABULARY,
    )
    assert resumed is not None
    assert resumed.metadata == saved

    evaluated = update_checkpoint_progress(
        tmp_path, 2, online_policy_id="policy:2", optimizer_updates=2, curriculum_state=None, evaluated_round=2,
    )
    assert evaluated == replace(saved, evaluated_round=2)
    assert read_checkpoint_metadata(tmp_path, 2) == evaluated


@pytest.mark.usefixtures("stub_tensor_io")
def test_compatibility_checks_report_exact_differing_fields(tmp_path: Path) -> None:
    _publish_without_tensors(tmp_path, 0)

    with pytest.raises(CheckpointError, match=r"model configuration mismatch.*architecture"):
        load_checkpoint(tmp_path, 0, model_configuration={**MODEL, "architecture": "unrelated"})

    with pytest.raises(CheckpointError, match=r"model configuration mismatch.*width.*16.*32"):
        load_checkpoint(tmp_path, 0, model_configuration={**MODEL, "width": 32})

    with pytest.raises(CheckpointError, match=r"model configuration mismatch.*critic\.layers"):
        load_checkpoint(tmp_path, 0, model_configuration={**MODEL, "critic": {"layers": 2}})

    with pytest.raises(CheckpointError, match=r"optimizer kind mismatch.*moonlight-muon.*adam"):
        load_checkpoint(tmp_path, 0, optimizer_kind="adam")

    with pytest.raises(CheckpointError, match=r"vocabulary mismatch.*recipeVocabularyID"):
        load_checkpoint(tmp_path, 0, vocabulary={**VOCABULARY, "recipeVocabularyID": "vocab-fp-2"})

    with pytest.raises(CheckpointError, match=r"vocabulary mismatch.*tableSize"):
        load_checkpoint(tmp_path, 0, vocabulary={**VOCABULARY, "tableSize": 5001})

    with pytest.raises(CheckpointError, match=r"vocabulary mismatch.*criticMoveCount"):
        load_checkpoint(tmp_path, 0, vocabulary={**VOCABULARY, "criticMoveCount": 13})

    with pytest.raises(CheckpointError, match=r"vocabulary mismatch.*criticMoveVocabularyID"):
        load_checkpoint(tmp_path, 0, vocabulary={**VOCABULARY, "criticMoveVocabularyID": "move-fp-2"})


@pytest.mark.usefixtures("stub_tensor_io")
def test_latest_ignores_abandoned_stages(tmp_path: Path) -> None:
    stage = tmp_path / ".checkpoint-abandoned"
    stage.mkdir()
    assert load_latest_checkpoint(tmp_path) is None
    _publish_without_tensors(tmp_path, 0)
    _publish_without_tensors(tmp_path, 1)
    assert read_checkpoint_metadata(tmp_path, 0).completed_rounds == 0
    latest = load_latest_checkpoint(tmp_path)
    assert latest is not None and latest.metadata.completed_rounds == 1


@pytest.mark.parametrize(("bad_step", "restored"), [(None, False), (0, True)])
def test_online_resume_rejects_bad_optimizer_step_before_pruning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_step: int | None, restored: bool,
) -> None:
    from test_online_training import _EMPTY_CATALOG, _base_fields, _default_model_config, _install_stub_collector

    from autospire.torch_model.recipe_runtime import recipe_policy
    from autospire.training._support import _training_optimizer_state
    from autospire.training.online import train_configured_online
    from autospire.training.optimizing import OptimizerConfigError, make_optimizer

    experiment = tmp_path / "experiment"
    directory = experiment / "checkpoints"
    _install_stub_collector(monkeypatch, checkpoints=directory, critic_move_id=lambda: "moves")
    model = _default_model_config()
    training = TrainingConfig.from_json(_base_fields())
    policy = recipe_policy(_EMPTY_CATALOG.plan.table_size, model, critic_move_count=2, device="cpu")
    settings = training.optimizer_configuration()
    state = _training_optimizer_state(policy, make_optimizer(policy, settings))

    def publish(index: int) -> CheckpointMetadata:
        return save_checkpoint(
            directory, index, model_configuration=model.to_json(), optimizer_configuration=settings,
            vocabulary={
                "recipeVocabularyID": _EMPTY_CATALOG.vocabulary_id, "tableSize": _EMPTY_CATALOG.plan.table_size,
                "criticMoveVocabularyID": "moves", "criticMoveCount": 2,
            },
            weights=policy.state_dict(), optimizer_state=state, optimizer_updates=index, online_policy_id=f"policy:{index}",
        )

    publish(0)
    if bad_step is None:
        del state["optimizer.step"]
    else:
        state["optimizer.step"].fill_(bad_step)
    latest = publish(1)

    with pytest.raises(OptimizerConfigError, match=r"optimizer\.step"):
        asyncio.run(train_configured_online(model, training, experiment, emit=lambda _: None, restored=latest if restored else None))
    assert load_checkpoint(directory, 0).optimizer_state["optimizer.step"].item() == 0


def test_torch_checkpoint_resumes_moonlight_muon_update_exactly(tmp_path: Path) -> None:
    import torch
    from torch import nn

    from autospire.training.optimizing import make_optimizer

    configuration = TrainingConfig.from_json({
        **read_config(_RLOO_FIXTURE), "learningRate": 0.01, "weightDecay": 0.01,
    }).optimizer_configuration()

    def build_model() -> nn.Linear:
        layer = nn.Linear(2, 2)
        with torch.no_grad():
            layer.weight.copy_(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
            layer.bias.copy_(torch.tensor([0.1, -0.2]))
        return layer

    def assign_grads(layer: nn.Linear) -> None:
        layer.bias.grad = torch.tensor([0.07, -0.03])
        layer.weight.grad = torch.full((2, 2), 0.25)

    model = build_model()
    optimizer = make_optimizer(model, configuration)

    def save_round(current: int) -> CheckpointMetadata:
        return save_checkpoint(
            tmp_path, current, model_configuration=MODEL, vocabulary=VOCABULARY,
            optimizer_configuration=configuration, weights=model.state_dict(),
            optimizer_state=optimizer.state_tensors(),
            optimizer_updates=current,
        )

    save_round(0)
    assign_grads(model)
    optimizer.step()
    trained = save_round(1)
    with pytest.raises(CheckpointExistsError):
        save_round(1)

    latest = load_latest_checkpoint(
        tmp_path, model_configuration=MODEL, optimizer_kind=MOONLIGHT_MUON_KIND, vocabulary=VOCABULARY,
    )
    assert latest is not None
    assert latest.metadata == trained
    restored_model = nn.Linear(2, 2)
    restored_model.load_state_dict(latest.weights, strict=True)
    restored_optimizer = make_optimizer(restored_model, configuration)
    restored_optimizer.load_state_tensors(latest.optimizer_state)

    assign_grads(model)
    assign_grads(restored_model)
    optimizer.step()
    restored_optimizer.step()
    assert all(torch.equal(model.state_dict()[key], restored_model.state_dict()[key]) for key in model.state_dict())
    expected_state = optimizer.state_tensors()
    observed_state = restored_optimizer.state_tensors()
    assert expected_state.keys() == observed_state.keys()
    assert all(torch.equal(expected_state[key], observed_state[key]) for key in expected_state)

    (trained.directory / "optimizer.safetensors").write_bytes(b"corrupt")
    with pytest.raises(CheckpointError, match="SafeTensors"):
        load_checkpoint(tmp_path, 1)


def test_muon_qkv_checkpoint_restores_fp32_masters_without_training_copies(tmp_path: Path) -> None:
    import torch

    from autospire.torch_model.layers import refresh_training_weights
    from autospire.torch_model.recipe_policy import RecipePolicy
    from autospire.training.optimizing import make_optimizer

    def policy() -> RecipePolicy:
        return RecipePolicy(8, 16, operations=("end",), roles=(), heads=2, schedule="A | B", compute_dtype=torch.bfloat16)

    model = policy()
    config = TrainingConfig.from_json(read_config(_RLOO_FIXTURE)).optimizer_configuration()
    optimizer = make_optimizer(model, config)
    for p in model.parameters():
        p.grad = torch.randn_like(p)
    optimizer.step()
    refresh_training_weights(model)
    save_checkpoint(
        tmp_path, 1, model_configuration=MODEL, vocabulary=VOCABULARY, optimizer_configuration=config,
        weights=model.state_dict(), optimizer_state=optimizer.state_tensors(), optimizer_updates=1,
    )
    loaded = load_checkpoint(tmp_path, 1)
    name = "scene.blocks.0.self_attention.qkv_proj.weight"
    assert loaded.weights[name].shape == (48, 16)
    assert loaded.weights[name].dtype == torch.float32
    assert loaded.optimizer_state[f"muon.{name}.v"].shape == (48, 16)
    assert not any("training_weights" in key for key in loaded.weights)
    restored = policy()
    refresh_training_weights(restored)
    restored.load_weights(loaded.weights)
    block = restored.scene.blocks[0]
    assert block.training_weights is None
    resumed = make_optimizer(restored, config)
    resumed.load_state_tensors(loaded.optimizer_state)
    torch.testing.assert_close(restored.state_dict(), model.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(resumed.state_tensors(), optimizer.state_tensors(), rtol=0, atol=0)
