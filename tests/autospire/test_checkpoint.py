import asyncio
import errno
import json
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from autospire.config import (
    CriticConfig,
    ModelConfig,
    TrainingConfig,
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
    verify_checkpoint_compatibility,
    verify_checkpoint_progress_update,
    verify_checkpoint_tensors,
)
from tests.autospire._support_fields import base_training_fields as _base_training_fields

MODEL: JSONObject = ModelConfig(16, 2, "A | B").to_json()
OPTIMIZER: JSONObject = {"learningRate": 0.01, "weightDecay": 0.01}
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
    tensors = {file: file.stat() for file in original.directory.glob("*.pt")}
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
    fields = _base_training_fields()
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
    TrainingConfig.from_json({
        **fields,
        "rounds": 512,
        "learningRate": 0.0001,
        "engine": {**engine, "timeoutSeconds": 240},
    })
    resumed = load_latest_checkpoint(
        tmp_path,
        model_configuration=MODEL,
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
def test_checkpoint_compatibility_strictly_validates_format_model_and_vocabulary(tmp_path: Path) -> None:
    saved = _publish_without_tensors(tmp_path, 0)

    # Exact model + vocabulary match succeeds.
    loaded = load_checkpoint(
        tmp_path,
        0,
        model_configuration=MODEL,
        vocabulary=VOCABULARY,
    )
    assert loaded.metadata == saved

    # Wrong format version is rejected.
    with pytest.raises(CheckpointError, match=r"Checkpoint format mismatch"):
        verify_checkpoint_compatibility(replace(loaded.metadata, format="autospire-checkpoint-v3"))

    # Mismatched model_configuration is strictly rejected.
    with pytest.raises(CheckpointError, match=r"Checkpoint model configuration mismatch"):
        load_checkpoint(
            tmp_path,
            0,
            model_configuration={**MODEL, "width": 32},
            vocabulary=VOCABULARY,
        )

    # Mismatched vocabulary without embedded symbols is strictly rejected.
    with pytest.raises(CheckpointError, match=r"without embedded symbols"):
        load_checkpoint(
            tmp_path,
            0,
            model_configuration=MODEL,
            vocabulary={**VOCABULARY, "recipeVocabularyID": "vocab-fp-2", "tableSize": 5001},
        )

    # Mismatched critic move vocabulary without embedded moves is strictly rejected.
    with pytest.raises(CheckpointError, match=r"without embedded moves"):
        load_checkpoint(
            tmp_path,
            0,
            model_configuration=MODEL,
            vocabulary={**VOCABULARY, "criticMoveVocabularyID": "move-fp-2", "criticMoveCount": 13},
        )

    # When the source checkpoint carries embedded symbols / moves, vocabulary mismatch is allowed for migration.
    migratable_dir = tmp_path / "migratable"
    save_checkpoint(
        migratable_dir, 0,
        model_configuration=MODEL,
        vocabulary={**VOCABULARY, "symbols": ["def:CARD.A"], "moves": ["STUNNED"]},
        optimizer_configuration=OPTIMIZER,
        weights={}, optimizer_state={}, optimizer_updates=0, online_policy_id="session:0",
    )
    migratable = load_checkpoint(
        migratable_dir,
        0,
        model_configuration=MODEL,
        vocabulary={
            "recipeVocabularyID": "vocab-fp-2",
            "tableSize": 5001,
            "criticMoveVocabularyID": "move-fp-2",
            "criticMoveCount": 13,
        },
    )
    assert migratable.metadata.completed_rounds == 0

    # Tensor shape/dtype safety remains enforced by verify_checkpoint_tensors.
    with pytest.raises(CheckpointError, match=r"Checkpoint tensor w has"):
        verify_checkpoint_tensors({"w": torch.zeros(3)}, {"w": torch.zeros(2)})


@pytest.mark.usefixtures("stub_tensor_io")
def test_checkpoint_progress_update_rejects_mid_run_configuration_and_vocabulary_drift(tmp_path: Path) -> None:
    vocab_with_symbols: JSONObject = {**VOCABULARY, "symbols": ["def:CARD.A"], "moves": ["STUNNED"]}
    previous = save_checkpoint(
        tmp_path, 2,
        model_configuration=MODEL,
        vocabulary=vocab_with_symbols,
        optimizer_configuration=OPTIMIZER,
        weights={}, optimizer_state={}, optimizer_updates=2, online_policy_id="session:2",
    )

    # Valid evaluation progress update passes.
    valid_update = replace(previous, evaluated_round=2)
    verify_checkpoint_progress_update(previous, valid_update)

    # Mid-run model_configuration drift is rejected.
    with pytest.raises(CheckpointError, match=r"Checkpoint model configuration mismatch"):
        verify_checkpoint_progress_update(previous, replace(valid_update, model_configuration={**MODEL, "width": 32}))

    # Mid-run vocabulary drift is rejected even when embedded symbols are present.
    with pytest.raises(CheckpointError, match=r"Checkpoint vocabulary mismatch"):
        verify_checkpoint_progress_update(
            previous,
            replace(valid_update, vocabulary={**vocab_with_symbols, "recipeVocabularyID": "vocab-fp-2", "tableSize": 5001}),
        )

    # Mid-run vocabulary drift without embedded symbols is also rejected.
    previous_no_symbols = replace(previous, vocabulary=VOCABULARY)
    with pytest.raises(CheckpointError, match=r"without embedded symbols"):
        verify_checkpoint_progress_update(
            previous_no_symbols,
            replace(previous_no_symbols, evaluated_round=2, vocabulary={**VOCABULARY, "tableSize": 5001}),
        )

    # Mid-run optimizer_configuration drift is rejected.
    with pytest.raises(CheckpointError, match=r"Checkpoint optimizer configuration mismatch"):
        verify_checkpoint_progress_update(
            previous,
            replace(valid_update, optimizer_configuration={**OPTIMIZER, "learningRate": 0.001}),
        )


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


@pytest.mark.parametrize(("damage", "restored", "key"), [
    ("missing_step", False, "optimizer.step"),
    ("wrong_step", True, "optimizer.step"),
    ("missing_muon", False, "muon.scene.blocks.0.self_attention.qkv_proj.weight.momentum_buffer"),
    ("missing_adamw", True, "adamw.scene_summary"),
    ("missing_ema", False, "scene_encoder_ema"),
    ("incomplete_ema", True, "scene_encoder_ema.entities.embedding.weight"),
    ("extra_ema", False, "scene_encoder_ema.unexpected"),
    ("ema_dtype", True, "scene_encoder_ema.entities.embedding.weight"),
    ("ema_shape", False, "scene_encoder_ema.entities.embedding.weight"),
    ("weight_dtype", True, "entities.embedding.weight"),
    ("weight_shape", False, "entities.embedding.weight"),
    (float("nan"), False, "entities.embedding.weight"),
    (float("-inf"), True, "scene_encoder_ema.entities.embedding.weight"),
    (float("inf"), False, "muon.scene.blocks.0.self_attention.qkv_proj.weight.momentum_buffer"),
    (float("nan"), True, "adamw.scene_summary.exp_avg"),
    (float("inf"), False, "adamw.scene_summary.exp_avg_sq"),
    (-1.0, True, "adamw.scene_summary.exp_avg_sq"),
])
def test_online_resume_rejects_incomplete_training_state_before_loading_or_pruning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str | float, restored: bool, key: str,
) -> None:
    import torch
    from test_online_training import _EMPTY_CATALOG, _install_stub_collector

    from autospire.torch_model.recipe_runtime import recipe_policy
    from autospire.training import online
    from autospire.training._support import _training_optimizer_state
    from autospire.training.optimizing import OptimizerConfigError, make_optimizer

    experiment = tmp_path / "experiment"
    directory = experiment / "checkpoints"
    _install_stub_collector(monkeypatch, checkpoints=directory, critic_move_id=lambda: "moves")
    model = ModelConfig(16, 2, "A | B", critic=CriticConfig(layers=1, act_boss_heads=4))
    training = TrainingConfig.from_json(
        _base_training_fields(rounds=1, groupsPerRound=2, groupSize=2, rolloutConcurrency=1, evaluation=None),
    )
    policy = recipe_policy(_EMPTY_CATALOG.plan.table_size, model, critic_move_count=2, device="cpu")
    settings = training.optimizer_configuration()
    optimizer = make_optimizer(policy, settings)
    weights = policy.state_dict()
    state = _training_optimizer_state(policy, optimizer)

    def publish(index: int) -> CheckpointMetadata:
        return save_checkpoint(
            directory, index, model_configuration=model.to_json(), optimizer_configuration=settings,
            vocabulary={
                "recipeVocabularyID": _EMPTY_CATALOG.vocabulary_id, "tableSize": _EMPTY_CATALOG.plan.table_size,
                "criticMoveVocabularyID": "moves", "criticMoveCount": 2,
            },
            weights=weights, optimizer_state=state, optimizer_updates=index, online_policy_id=f"policy:{index}",
        )

    publish(0)
    for parameter in policy.parameters():
        parameter.grad = torch.ones_like(parameter)
    optimizer.step()
    policy.advance_scene_ema(0.9)
    state = _training_optimizer_state(policy, optimizer)
    if not isinstance(damage, str):
        tensors = weights if key in weights else state
        tensors[key].view(-1)[-1] = damage
    elif damage in ("missing_step", "missing_muon", "incomplete_ema"):
        del state[key]
    elif damage == "wrong_step":
        state[key].zero_()
    elif damage in ("missing_adamw", "missing_ema"):
        state = {name: value for name, value in state.items() if not name.startswith(f"{key}.")}
    elif damage == "extra_ema":
        state[key] = torch.zeros(1)
    else:
        tensors = weights if damage.startswith("weight") else state
        tensors[key] = tensors[key].half() if damage.endswith("dtype") else tensors[key].flatten()
    latest = publish(1)

    target = recipe_policy(_EMPTY_CATALOG.plan.table_size, model, critic_move_count=2, device="cpu")
    before = {name: value.clone() for name, value in target.state_dict().items()}
    monkeypatch.setattr(online, "recipe_policy", lambda *args, **kwargs: target)
    monkeypatch.setattr(online, "prune_checkpoints", lambda _: pytest.fail("Pruned before validating training state"))
    error = OptimizerConfigError if key.startswith(("optimizer.", "muon.", "adamw.")) else CheckpointError
    with pytest.raises(error, match=key):
        asyncio.run(online.train_configured_online(
            model, training, experiment, emit=lambda _: None, restored=latest if restored else None,
        ))
    torch.testing.assert_close(target.state_dict(), before, rtol=0, atol=0)
    assert target.successor_head._teacher is None
    assert load_checkpoint(directory, 0).optimizer_state["optimizer.step"].item() == 0


@pytest.mark.parametrize("updates", [0, 1])
def test_training_checkpoint_resumes_ema_and_expert_updates_exactly(tmp_path: Path, updates: int) -> None:
    import torch

    from autospire.config import CharacterExpertsConfig
    from autospire.torch_model.recipe_policy import RecipePolicy
    from autospire.torch_model.recipe_runtime import recipe_policy
    from autospire.training._support import _optimizer, _training_optimizer_state
    from autospire.training.optimizing import MoonlightOptimizer, make_optimizer

    config = ModelConfig(
        16, 2, "AB | C",
        character_experts=CharacterExpertsConfig("AB", 8, 8, ("Silent", "Ironclad")),
    )
    settings = TrainingConfig.from_json(_base_training_fields()).optimizer_configuration()

    def update(model: RecipePolicy, optimizer: MoonlightOptimizer, character: str) -> None:
        optimizer.zero_grad()
        for name, parameter in model.named_parameters():
            if ".character_experts." not in name or f".character_experts.{character}." in name:
                parameter.grad = torch.ones_like(parameter)
        optimizer.step()
        model.advance_scene_ema(0.75)

    policy = recipe_policy(8, config, device="cpu")
    optimizer = make_optimizer(policy, settings)
    policy.scene_ema_parameters()
    if updates:
        update(policy, optimizer, "Silent")
    state = _training_optimizer_state(policy, optimizer)
    assert state["optimizer.active_experts"].tolist() == [False, bool(updates), False, bool(updates)]
    assert state["optimizer.expert_steps"].tolist() == [0, updates, 0, updates]
    if updates:
        assert not torch.equal(state["scene_encoder_ema.entities.embedding.weight"], policy.entities.embedding.weight)
    save_checkpoint(
        tmp_path, updates, model_configuration=config.to_json(), vocabulary={"tableSize": 8},
        optimizer_configuration=settings, weights=policy.state_dict(), optimizer_state=state, optimizer_updates=updates,
    )
    loaded = load_checkpoint(tmp_path, updates, model_configuration=config.to_json())
    resumed = recipe_policy(8, config, device="cpu")
    restored_optimizer = _optimizer(resumed, settings, loaded.optimizer_state, expected_updates=loaded.metadata.optimizer_updates)
    resumed.load_weights(loaded.weights)
    torch.testing.assert_close(_training_optimizer_state(resumed, restored_optimizer), state, rtol=0, atol=0)

    update(policy, optimizer, "Ironclad")
    update(resumed, restored_optimizer, "Ironclad")
    torch.testing.assert_close(resumed.state_dict(), policy.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(
        _training_optimizer_state(resumed, restored_optimizer), _training_optimizer_state(policy, optimizer), rtol=0, atol=0,
    )


def test_task033_checkpoint_resumes_after_asymmetric_auxiliary_character_update(tmp_path: Path) -> None:
    import torch

    from autospire.config import CharacterExpertsConfig
    from autospire.torch_model.recipe_policy import RecipePolicy
    from autospire.torch_model.recipe_runtime import recipe_policy
    from autospire.training._support import _optimizer, _training_optimizer_state
    from autospire.training.optimizing import MoonlightOptimizer, expert_key_for_parameter, make_optimizer

    config = ModelConfig(
        16, 2, "AB | C",
        critic=CriticConfig(layers=1),
        character_experts=CharacterExpertsConfig("AB", 8, 8, ("Ironclad", "Silent")),
    )
    settings = TrainingConfig.from_json(_base_training_fields()).optimizer_configuration()

    def apply_step(
        model: RecipePolicy,
        optimizer: MoonlightOptimizer,
        active_experts: set[tuple[str, str, str]],
        grad_scale: float,
    ) -> None:
        optimizer.zero_grad()
        for name, parameter in model.named_parameters():
            key = expert_key_for_parameter(name)
            if key is None or key in active_experts:
                parameter.grad = torch.full_like(parameter, grad_scale)
        optimizer.step()
        model.advance_scene_ema(0.75)

    torch.manual_seed(17)
    policy = recipe_policy(8, config, critic_move_count=2, device="cpu")
    optimizer = make_optimizer(policy, settings)
    policy.scene_ema_parameters()

    # Round 1: Ironclad receives qualified actor+critic update; Silent only participates in auxiliary successor update
    # (actor expert receives gradients, critic expert receives none).
    round1_active = {
        ("actor", "character_experts", "Ironclad"),
        ("critic", "character_experts", "Ironclad"),
        ("actor", "character_experts", "Silent"),
    }
    apply_step(policy, optimizer, round1_active, grad_scale=0.5)
    state = _training_optimizer_state(policy, optimizer)
    assert state["optimizer.active_experts"].tolist() == [True, True, True, False]
    assert state["optimizer.expert_steps"].tolist() == [1, 1, 1, 0]

    save_checkpoint(
        tmp_path, 1,
        model_configuration=config.to_json(),
        vocabulary=VOCABULARY,
        optimizer_configuration=settings,
        weights=policy.state_dict(),
        optimizer_state=state,
        optimizer_updates=1,
        online_policy_id="session:1",
    )

    loaded = load_latest_checkpoint(tmp_path, model_configuration=config.to_json(), vocabulary=VOCABULARY)
    assert loaded is not None
    resumed = recipe_policy(8, config, critic_move_count=2, device="cpu")
    restored_optimizer = _optimizer(
        resumed, settings, loaded.optimizer_state, expected_updates=loaded.metadata.optimizer_updates,
    )
    resumed.load_weights(loaded.weights)
    torch.testing.assert_close(_training_optimizer_state(resumed, restored_optimizer), state, rtol=0, atol=0)

    # Round 2: First joint qualified update for both Ironclad and Silent across actor + critic.
    both_active = {
        ("actor", "character_experts", "Ironclad"),
        ("critic", "character_experts", "Ironclad"),
        ("actor", "character_experts", "Silent"),
        ("critic", "character_experts", "Silent"),
    }
    apply_step(policy, optimizer, both_active, grad_scale=0.25)
    apply_step(resumed, restored_optimizer, both_active, grad_scale=0.25)

    torch.testing.assert_close(resumed.state_dict(), policy.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(
        _training_optimizer_state(resumed, restored_optimizer),
        _training_optimizer_state(policy, optimizer),
        rtol=0, atol=0,
    )
    assert restored_optimizer.expert_steps == {
        ("actor", "character_experts", "Ironclad"): 2,
        ("actor", "character_experts", "Silent"): 2,
        ("critic", "character_experts", "Ironclad"): 2,
        ("critic", "character_experts", "Silent"): 1,
    }


@pytest.mark.usefixtures("stub_tensor_io")
def test_checkpoint_persists_optional_adaptive_lr_state_and_reads_legacy_v2_manifest(tmp_path: Path) -> None:
    from autospire.config import AdaptiveLrConfig
    from autospire.training.adaptive_lr import AdaptiveLrState

    cfg = AdaptiveLrConfig(plateau_patience=2)
    lr_state = AdaptiveLrState.initial(cfg).observe_round(0.01).observe_evaluation(0.35)
    saved = save_checkpoint(
        tmp_path, 4,
        model_configuration=MODEL, vocabulary=VOCABULARY, optimizer_configuration=OPTIMIZER,
        weights={}, optimizer_state={}, optimizer_updates=4, online_policy_id="session:4",
        adaptive_lr_state=lr_state.to_json(),
    )
    loaded = read_checkpoint_metadata(tmp_path, 4)
    assert loaded == saved
    assert loaded.adaptive_lr_state == lr_state.to_json()
    assert AdaptiveLrState.from_json(cfg, loaded.adaptive_lr_state) == lr_state

    # Progress update preserves adaptive_lr_state when omitted and updates it when provided.
    preserved = update_checkpoint_progress(
        tmp_path, 4, online_policy_id="session:4", optimizer_updates=4, curriculum_state=None, evaluated_round=4,
    )
    assert preserved.adaptive_lr_state == lr_state.to_json()

    cooled = lr_state.observe_evaluation(0.35).observe_evaluation(0.35)
    updated = update_checkpoint_progress(
        tmp_path, 4, online_policy_id="session:4", optimizer_updates=4, curriculum_state=None, evaluated_round=4,
        adaptive_lr_state=cooled.to_json(),
    )
    assert updated.adaptive_lr_state == cooled.to_json()
    assert read_checkpoint_metadata(tmp_path, 4).adaptive_lr_state == cooled.to_json()

    # Legacy V2 manifest without adaptiveLrState loads cleanly as None.
    legacy = _publish_without_tensors(tmp_path, 1, optimizer_updates=1)
    raw = json.loads((legacy.directory / "checkpoint.json").read_bytes())
    assert "adaptiveLrState" not in raw
    assert read_checkpoint_metadata(tmp_path, 1).adaptive_lr_state is None

    # Malformed adaptiveLrState is rejected.
    raw["adaptiveLrState"] = []
    (legacy.directory / "checkpoint.json").write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(CheckpointError, match="Invalid checkpoint metadata"):
        read_checkpoint_metadata(tmp_path, 1)


def test_torch_checkpoint_resumes_moonlight_muon_update_exactly(tmp_path: Path) -> None:
    import torch
    from torch import nn

    from autospire.training.optimizing import make_optimizer

    configuration = TrainingConfig.from_json(
        _base_training_fields(learningRate=0.01, weightDecay=0.01),
    ).optimizer_configuration()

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
        tmp_path, model_configuration=MODEL, vocabulary=VOCABULARY,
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

    (trained.directory / "optimizer.pt").write_bytes(b"corrupt")
    with pytest.raises(CheckpointError, match="Could not load checkpoint tensors"):
        load_checkpoint(tmp_path, 1)


def test_muon_qkv_checkpoint_restores_fp32_masters_without_training_copies(tmp_path: Path) -> None:
    import torch

    from autospire.torch_model.layers import refresh_training_weights
    from autospire.torch_model.recipe_policy import RecipePolicy
    from autospire.training.optimizing import make_optimizer

    def policy() -> RecipePolicy:
        return RecipePolicy(8, 16, operations=("end",), roles=(), heads=2, schedule="A | B", compute_dtype=torch.bfloat16)

    model = policy()
    config = TrainingConfig.from_json(_base_training_fields()).optimizer_configuration()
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
    assert loaded.optimizer_state[f"muon.{name}.momentum_buffer"].shape == (48, 16)
    assert not any("training_weights" in key for key in loaded.weights)
    restored = policy()
    refresh_training_weights(restored)
    restored.load_weights(loaded.weights)
    block = restored.scene.blocks[0]
    assert block.compute_weights is None
    resumed = make_optimizer(restored, config)
    resumed.load_state_tensors(loaded.optimizer_state)
    torch.testing.assert_close(restored.state_dict(), model.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(resumed.state_tensors(), optimizer.state_tensors(), rtol=0, atol=0)


def test_periodic_checkpoint_offloads_disk_write_and_drains_on_flush_and_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from autospire.torch_model.recipe_runtime import recipe_policy
    from autospire.training import publication
    from autospire.training._support import PolicyVersion
    from autospire.training.curriculum import CurriculumState
    from autospire.training.optimizing import make_optimizer
    from autospire.training.publication import CheckpointPublisher, TrainingState

    model = recipe_policy(8, ModelConfig.from_json(MODEL), device="cpu")
    config = TrainingConfig.from_json(_base_training_fields())
    opt_config = config.optimizer_configuration()
    optimizer = make_optimizer(model, opt_config)
    events: list[JSONObject] = []

    def update() -> None:
        for parameter in model.parameters():
            parameter.grad = torch.ones_like(parameter)
        optimizer.step()
        model.advance_scene_ema(0.75)

    update()
    expected_weights = {name: value.clone() for name, value in model.state_dict().items()}
    expected_state = optimizer.state_tensors()
    expected_state.update({f"scene_encoder_ema.{name}": value for name, value in model.scene_ema_parameters().items()})

    entered = threading.Event()
    release = threading.Event()
    save_threads: list[str] = []
    real_save = publication.save_checkpoint

    def blocking_save(*args, **kwargs):
        save_threads.append(threading.current_thread().name)
        entered.set()
        assert release.wait(timeout=5.0)
        return real_save(*args, **kwargs)

    monkeypatch.setattr(publication, "save_checkpoint", blocking_save)

    async def exercise() -> None:
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="learner") as learner:
            publisher = CheckpointPublisher(
                directory=tmp_path,
                mirror=None,
                learner=learner,
                emit=events.append,
                model=model,
                optimizer=optimizer,
                model_configuration=MODEL,
                vocabulary={"tableSize": 8},
                optimizer_configuration=opt_config,
                configuration=config,
                local=None,
                confirmed=None,
            )
            state = TrainingState(
                version=PolicyVersion(completed_rounds=1, optimizer_updates=1, policy_id="policy:1"),
                curriculum=CurriculumState.initial(config),
                ready=None,
                evaluated_round=0,
            )
            path, _ = await publisher.publish(state, "periodic")
            assert path == tmp_path / "round-1"
            assert publisher.local is None
            assert await asyncio.to_thread(entered.wait, 5.0)
            assert save_threads and save_threads[0].startswith("checkpoint-mirror")

            # The next committed update can run while the writer still holds round 1.
            try:
                await asyncio.get_running_loop().run_in_executor(learner, update)
            finally:
                release.set()
            await publisher.flush()
            assert publisher.local is not None
            assert publisher.local.completed_rounds == 1
            assert any(e.get("type") == "rloo_checkpoint_saved" and e.get("round") == 1 for e in events)

            await publisher.close()
            assert publisher._mirror_executor is None

    asyncio.run(exercise())
    assert optimizer.step_count == 2
    saved = load_checkpoint(tmp_path, 1)
    torch.testing.assert_close(saved.weights, expected_weights, rtol=0, atol=0)
    torch.testing.assert_close(saved.optimizer_state, expected_state, rtol=0, atol=0)


@pytest.mark.usefixtures("stub_tensor_io")
def test_checkpoint_archived_flag_persists_backward_compat_and_cannot_be_revoked(tmp_path: Path) -> None:
    archived = save_checkpoint(
        tmp_path, 512,
        model_configuration=MODEL, vocabulary=VOCABULARY, optimizer_configuration=OPTIMIZER,
        weights={}, optimizer_state={}, optimizer_updates=512, online_policy_id="session:512",
        archived=True,
    )
    assert archived.archived is True
    assert json.loads((archived.directory / "checkpoint.json").read_bytes())["archived"] is True
    assert read_checkpoint_metadata(tmp_path, 512) == archived

    # Same-round progress update preserves archived=True and rejects revoking it.
    updated = update_checkpoint_progress(
        tmp_path, 512, online_policy_id="session:512", optimizer_updates=512,
        curriculum_state=None, evaluated_round=512,
    )
    assert updated.archived is True
    with pytest.raises(CheckpointError, match="archive status cannot be revoked"):
        update_checkpoint_progress(
            tmp_path, 512, online_policy_id="session:512", optimizer_updates=512,
            curriculum_state=None, evaluated_round=512, archived=False,
        )

    # Unarchived manifests explicitly record "archived": false.
    unarchived = _publish_without_tensors(tmp_path, 6144, optimizer_updates=6144)
    raw_unarchived = json.loads((unarchived.directory / "checkpoint.json").read_bytes())
    assert raw_unarchived["archived"] is False
    assert read_checkpoint_metadata(tmp_path, 6144).archived is False

    # Non-boolean archived value is rejected.
    bad_manifest = dict(raw_unarchived, archived="yes")
    (unarchived.directory / "checkpoint.json").write_text(json.dumps(bad_manifest), encoding="utf-8")
    with pytest.raises(CheckpointError, match="Invalid checkpoint metadata"):
        read_checkpoint_metadata(tmp_path, 6144)


@pytest.mark.usefixtures("stub_tensor_io")
def test_checkpoint_persists_immutable_training_configuration(tmp_path: Path) -> None:
    training_cfg: JSONObject = {"rounds": 128, "learningRate": 0.0003}
    saved = save_checkpoint(
        tmp_path, 4,
        model_configuration=MODEL, vocabulary=VOCABULARY, optimizer_configuration=OPTIMIZER,
        weights={}, optimizer_state={}, optimizer_updates=4, online_policy_id="session:4",
        training_configuration=training_cfg,
    )
    raw = json.loads((saved.directory / "checkpoint.json").read_bytes())
    assert raw["trainingConfiguration"] == training_cfg
    loaded = read_checkpoint_metadata(tmp_path, 4)
    assert loaded == saved
    assert loaded.training_configuration == training_cfg

    # Progress updates preserve trainingConfiguration and reject mutating it.
    updated = update_checkpoint_progress(
        tmp_path, 4, online_policy_id="session:4", optimizer_updates=4,
        curriculum_state=None, evaluated_round=4,
    )
    assert updated.training_configuration == training_cfg
    with pytest.raises(CheckpointError, match="training configuration mismatch"):
        verify_checkpoint_progress_update(saved, replace(updated, training_configuration={"rounds": 256}))

    raw["trainingConfiguration"] = ["not-a-dict"]
    (saved.directory / "checkpoint.json").write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(CheckpointError, match="Invalid checkpoint metadata"):
        read_checkpoint_metadata(tmp_path, 4)


@pytest.mark.usefixtures("stub_tensor_io")
def test_prune_checkpoints_preserves_archived_rounds_by_default(tmp_path: Path) -> None:
    _publish_without_tensors(tmp_path, 64, optimizer_updates=64)
    save_checkpoint(
        tmp_path, 512,
        model_configuration=MODEL, vocabulary=VOCABULARY, optimizer_configuration=OPTIMIZER,
        weights={}, optimizer_state={}, optimizer_updates=512, online_policy_id="session:512",
        archived=True,
    )
    latest = _publish_without_tensors(tmp_path, 576, optimizer_updates=576)

    prune_checkpoints(latest)
    assert sorted(item.name for item in tmp_path.iterdir()) == ["round-512", "round-576"]

    # When mirror already confirmed the archive, local scratch pruning may reclaim it if not in keep_rounds.
    prune_checkpoints(latest, keep_rounds={512}, keep_archived=False)
    assert sorted(item.name for item in tmp_path.iterdir()) == ["round-512", "round-576"]
    prune_checkpoints(latest, keep_rounds=(), keep_archived=False)
    assert sorted(item.name for item in tmp_path.iterdir()) == ["round-576"]


@pytest.mark.usefixtures("stub_tensor_io")
def test_inspect_and_select_distinguish_complete_incomplete_corrupt_and_read_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    saved_64 = _publish_without_tensors(tmp_path, 64, optimizer_updates=64)
    (tmp_path / "round-128").mkdir()  # Empty incomplete directory.
    saved_192 = _publish_without_tensors(tmp_path, 192, optimizer_updates=192)
    (saved_192.directory / "checkpoint.json").write_text("{corrupt", encoding="utf-8")

    inspected = {item.completed_rounds: item for item in checkpoint.inspect_checkpoint_rounds(tmp_path)}
    assert inspected[64].status == "complete"
    assert inspected[64].metadata == saved_64
    assert inspected[128].status == "incomplete"
    assert set(inspected[128].missing_files) == {"model.pt", "optimizer.pt", "checkpoint.json"}
    assert inspected[192].status == "corrupt"

    # Corrupt newer round warns clearly and falls back to complete round-64; incomplete round-128 is skipped.
    selected = checkpoint.select_latest_complete_checkpoint(tmp_path)
    assert selected == saved_64
    err = capsys.readouterr().err
    assert "round-192" in err and "round-64" in err

    loaded = load_latest_checkpoint(tmp_path)
    assert loaded is not None and loaded.metadata == saved_64

    # Read error on a 3-file round must NOT be treated as incomplete or silently skipped.
    saved_256 = _publish_without_tensors(tmp_path, 256, optimizer_updates=256)
    real_open = checkpoint._open_regular

    def fail_open(path: Path):
        if path == saved_256.directory / "checkpoint.json":
            raise OSError(errno.EIO, "simulated disk read error")
        return real_open(path)

    with monkeypatch.context() as patch:
        patch.setattr(checkpoint, "_open_regular", fail_open)
        inspection = checkpoint.inspect_checkpoint_round(tmp_path, 256)
        assert inspection.status == "read_error"
        assert inspection.errno == errno.EIO
        with pytest.raises(OSError, match="simulated disk read error"):
            checkpoint.select_latest_complete_checkpoint(tmp_path)
        with pytest.raises(OSError, match="simulated disk read error"):
            load_latest_checkpoint(tmp_path)


@pytest.mark.usefixtures("stub_tensor_io")
def test_prune_preserves_corrupt_reclaims_incomplete_newer_and_surfaces_dir_io_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    # 1. Corrupt earlier round (originally archived=True with mutated negative updates) is never pruned.
    archived_512 = save_checkpoint(
        tmp_path, 512,
        model_configuration=MODEL, vocabulary=VOCABULARY, optimizer_configuration=OPTIMIZER,
        weights={}, optimizer_state={}, optimizer_updates=512, online_policy_id="session:512",
        archived=True,
    )
    manifest_512 = json.loads((archived_512.directory / "checkpoint.json").read_bytes())
    manifest_512["optimizer"]["updates"] = -1
    (archived_512.directory / "checkpoint.json").write_text(json.dumps(manifest_512), encoding="utf-8")
    before_512 = {
        name: (archived_512.directory / name).read_bytes()
        for name in ("model.pt", "optimizer.pt", "checkpoint.json")
    }
    saved_576 = _publish_without_tensors(tmp_path, 576, optimizer_updates=576)
    (tmp_path / "round-640").mkdir()  # Empty incomplete newer directory.
    corrupt_704 = _publish_without_tensors(tmp_path, 704, optimizer_updates=704)
    (corrupt_704.directory / "checkpoint.json").write_text("{broken", encoding="utf-8")
    before_704 = (corrupt_704.directory / "checkpoint.json").read_bytes()

    selected = checkpoint.select_latest_complete_checkpoint(tmp_path)
    assert selected == saved_576
    prune_checkpoints(saved_576, keep_archived=False)
    err = capsys.readouterr().err
    assert "round-512" in err
    assert {name: (archived_512.directory / name).read_bytes() for name in before_512} == before_512
    assert (corrupt_704.directory / "checkpoint.json").read_bytes() == before_704
    assert not (tmp_path / "round-640").exists()

    # 2. Even without calling prune_checkpoints, saving directly over a confirmed-incomplete directory succeeds.
    (tmp_path / "round-640").mkdir()
    (tmp_path / "round-640" / "model.pt").write_bytes(b"stale-partial")
    republished = _publish_without_tensors(tmp_path, 640, optimizer_updates=640)
    assert republished.completed_rounds == 640
    assert read_checkpoint_metadata(tmp_path, 640) == republished

    # Corrupt round-704 must still refuse overwrite and remain untouched.
    with pytest.raises(CheckpointError, match="corrupt"):
        _publish_without_tensors(tmp_path, 704, optimizer_updates=704)
    assert (corrupt_704.directory / "checkpoint.json").read_bytes() == before_704

    # 3. Directory-level OSError on round-800 is NOT hidden by is_dir() during enumeration.
    (tmp_path / "round-800").mkdir()
    real_lstat = Path.lstat

    def fail_dir_lstat(self: Path):
        if self == tmp_path / "round-800":
            raise OSError(errno.EIO, "simulated dir stat failure")
        return real_lstat(self)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "lstat", fail_dir_lstat)
        assert 800 in checkpoint.checkpoint_rounds(tmp_path)
        with pytest.raises(OSError, match="simulated dir stat failure"):
            checkpoint.select_latest_complete_checkpoint(tmp_path)
        with pytest.raises(OSError, match="simulated dir stat failure"):
            prune_checkpoints(republished)


def test_checkpoint_persists_evaluated_openings_and_ignores_legacy_act_clear_rates(tmp_path: Path) -> None:
    import torch

    from autospire.training.checkpoint import parse_checkpoint_metadata

    model_cfg = ModelConfig(16, 2, "A | B", critic=CriticConfig(layers=1, act_boss_heads=4)).to_json()
    opt_cfg = TrainingConfig.from_json(_base_training_fields()).optimizer_configuration()
    saved = save_checkpoint(
        tmp_path,
        2,
        model_configuration=model_cfg,
        vocabulary={"tableSize": 8},
        optimizer_configuration=opt_cfg,
        weights={"w": torch.zeros(1)},
        optimizer_state={"optimizer.step": torch.tensor(2, dtype=torch.int64)},
        optimizer_updates=2,
        online_policy_id="sess:2",
        evaluated_round=2,
        evaluated_openings=(("Ironclad", 0), ("Silent", 3)),
    )
    assert saved.evaluated_openings == (("Ironclad", 0), ("Silent", 3))
    reread = read_checkpoint_metadata(tmp_path, 2)
    assert reread.evaluated_openings == (("Ironclad", 0), ("Silent", 3))
    raw = json.loads((saved.directory / "checkpoint.json").read_text(encoding="utf-8"))
    assert "actClearRates" not in raw
    assert raw["evaluated_openings"] == [
        {"character": "Ironclad", "ascension": 0},
        {"character": "Silent", "ascension": 3},
    ]

    # Updating evaluated_openings on same round persists cleanly.
    updated = update_checkpoint_progress(
        tmp_path,
        2,
        online_policy_id="sess:2",
        optimizer_updates=2,
        curriculum_state=None,
        evaluated_round=2,
        evaluated_openings=(("Ironclad", 6),),
    )
    assert updated.evaluated_openings == (("Ironclad", 6),)
    assert read_checkpoint_metadata(tmp_path, 2).evaluated_openings == (("Ironclad", 6),)

    # Read-only V2 teacher manifest with legacy actClearRates parses without error.
    legacy_raw = {**raw, "actClearRates": {"window": 128, "history": {"Ironclad:0": [[True, False, False]]}}}
    parsed = parse_checkpoint_metadata(saved.directory, 2, legacy_raw)
    assert parsed.completed_rounds == 2

    # Invalid evaluated_openings when evaluated_round == 0 is rejected.
    with pytest.raises(CheckpointError, match="nonzero evaluated round"):
        save_checkpoint(
            tmp_path,
            3,
            model_configuration=model_cfg,
            vocabulary={"tableSize": 8},
            optimizer_configuration=opt_cfg,
            weights={"w": torch.zeros(1)},
            optimizer_state={"optimizer.step": torch.tensor(3, dtype=torch.int64)},
            optimizer_updates=3,
            online_policy_id="sess:3",
            evaluated_round=0,
            evaluated_openings=(("Ironclad", 0),),
        )
