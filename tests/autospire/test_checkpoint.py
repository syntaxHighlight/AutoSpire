import asyncio
import errno
import json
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
    load_checkpoint,
    load_latest_checkpoint,
    read_checkpoint_metadata,
    save_checkpoint,
    update_checkpoint_progress,
    verify_checkpoint_compatibility,
    verify_checkpoint_progress_update,
    verify_checkpoint_tensors,
)
from tests.autospire._builders import make_local_checkpoint, make_model_config
from tests.autospire._support_fields import base_training_fields as _base_training_fields

MODEL: JSONObject = make_model_config().to_json()
OPTIMIZER: JSONObject = {"learningRate": 0.01, "weightDecay": 0.01}
VOCABULARY: JSONObject = {
    "recipeVocabularyID": "vocab-fp-1",
    "tableSize": 5000,
    "criticMoveVocabularyID": "move-fp-1",
    "criticMoveCount": 12,
}


def _publish_without_tensors(
    directory: Path, completed_rounds: int, *, optimizer_updates: int = 0,
) -> CheckpointMetadata:
    return make_local_checkpoint(
        directory,
        completed_rounds,
        model_configuration=MODEL,
        vocabulary=VOCABULARY,
        optimizer_configuration=OPTIMIZER,
        optimizer_updates=optimizer_updates,
        online_policy_id=f"session:{optimizer_updates}",
    )


@pytest.mark.usefixtures("stub_tensor_io")
def test_checkpoint_without_curriculum_persists_optimizer_updates(tmp_path: Path) -> None:
    saved = _publish_without_tensors(tmp_path, 4, optimizer_updates=2)
    loaded = read_checkpoint_metadata(tmp_path, 4)
    assert loaded == saved
    assert loaded.optimizer_updates == 2
    assert loaded.online_policy_id == "session:2"
    manifest = json.loads((saved.directory / "checkpoint.json").read_bytes())
    assert manifest["format"] == "autospire-checkpoint-v10"
    assert not any(key.startswith(("adaptive", "curriculum")) for key in manifest)


@pytest.mark.usefixtures("stub_tensor_io")
def test_evaluation_only_update_preserves_curriculum(tmp_path: Path) -> None:
    progress: JSONObject = {"progress": {"Ironclad": {"ascension": 9}}}
    saved = save_checkpoint(
        tmp_path, 4, model_configuration=MODEL, vocabulary=VOCABULARY,
        optimizer_configuration=OPTIMIZER, weights={}, optimizer_state={},
        optimizer_updates=2, online_policy_id="session:2", curriculum_state=progress,
    )
    manifest = saved.directory / "checkpoint.json"
    assert read_checkpoint_metadata(tmp_path, 4).curriculum_state == progress
    update_checkpoint_progress(tmp_path, 4, online_policy_id="session:2", optimizer_updates=2, evaluated_round=4)
    assert json.loads(manifest.read_bytes())["curriculum_state"] == progress

    manifest.write_text(json.dumps({**json.loads(manifest.read_bytes()), "curriculum_state": []}))
    with pytest.raises(CheckpointError, match="Invalid checkpoint metadata"):
        read_checkpoint_metadata(tmp_path, 4)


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

    def update() -> CheckpointMetadata:
        return update_checkpoint_progress(
            tmp_path, 1, online_policy_id="session:1", optimizer_updates=1, evaluated_round=1,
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
    assert updated == replace(original, evaluated_round=1)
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
            tmp_path, 2, online_policy_id="session:1", optimizer_updates=1,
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
        tmp_path, 2, online_policy_id="session:1", optimizer_updates=1, evaluated_round=1,
    )
    with pytest.raises(CheckpointError):
        update_checkpoint_progress(
            tmp_path, 2, online_policy_id=policy_id, optimizer_updates=updates,
            evaluated_round=evaluated,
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
        tmp_path, 2, online_policy_id="policy:2", optimizer_updates=2, evaluated_round=2,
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


@pytest.mark.parametrize(("damage", "restored", "key"), [
    ("missing_step", False, "optimizer.step"),
    ("wrong_step", True, "optimizer.step"),
    ("missing_muon", False, "muon.scene.blocks.0.self_attention.qkv_proj.weight.momentum_buffer"),
    ("missing_adamw", True, "adamw.entities.scene_summary_embed.weight"),
    ("weight_dtype", True, "entities.embedding.weight"),
    ("weight_shape", False, "entities.embedding.weight"),
    (float("nan"), False, "entities.embedding.weight"),
    (float("inf"), False, "muon.scene.blocks.0.self_attention.qkv_proj.weight.momentum_buffer"),
    (float("nan"), True, "adamw.entities.scene_summary_embed.weight.exp_avg"),
    (float("inf"), False, "adamw.entities.scene_summary_embed.weight.exp_avg_sq"),
    (-1.0, True, "adamw.entities.scene_summary_embed.weight.exp_avg_sq"),
])
def test_online_resume_rejects_incomplete_training_state_before_loading_or_pruning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str | float, restored: bool, key: str,
) -> None:
    import torch

    from autospire.torch_model.recipe_runtime import recipe_policy
    from autospire.training import online
    from autospire.training._support import _training_optimizer_state
    from autospire.training.optimizing import OptimizerConfigError, make_optimizer
    from tests.autospire._online_helpers import _EMPTY_CATALOG, _install_stub_collector

    experiment = tmp_path / "experiment"
    directory = experiment / "checkpoints"
    _install_stub_collector(monkeypatch, checkpoints=directory, critic_move_id=lambda: "moves")
    model = ModelConfig(16, 2, "A", critic=CriticConfig(layers=1))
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
    state = _training_optimizer_state(policy, optimizer)
    if not isinstance(damage, str):
        tensors = weights if key in weights else state
        tensors[key].view(-1)[-1] = damage
    elif damage in ("missing_step", "missing_muon"):
        del state[key]
    elif damage == "wrong_step":
        state[key].zero_()
    elif damage == "missing_adamw":
        state = {name: value for name, value in state.items() if not name.startswith(f"{key}.")}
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
    assert load_checkpoint(directory, 0).optimizer_state["optimizer.step"].item() == 0


@pytest.mark.parametrize("updates", [0, 1])
def test_training_checkpoint_resumes_expert_updates_exactly(tmp_path: Path, updates: int) -> None:
    import torch

    from autospire.config import CharacterExpertsConfig
    from autospire.torch_model.recipe_policy import RecipePolicy
    from autospire.torch_model.recipe_runtime import recipe_policy
    from autospire.training._support import _optimizer, _training_optimizer_state
    from autospire.training.optimizing import MoonlightOptimizer, make_optimizer

    config = ModelConfig(
        16, 2, "AB",
        character_experts=CharacterExpertsConfig("AB", 8, 8, ("Silent", "Ironclad")),
    )
    settings = TrainingConfig.from_json(_base_training_fields()).optimizer_configuration()

    def update(model: RecipePolicy, optimizer: MoonlightOptimizer, character: str) -> None:
        from autospire.torch_model.layers import StaticMoEBranch

        optimizer.zero_grad()
        moe_params: dict[int, StaticMoEBranch] = {}
        for mod in model.modules():
            if isinstance(mod, StaticMoEBranch):
                moe_params[id(mod.w_in)] = mod
                moe_params[id(mod.w_out)] = mod
        for parameter in model.parameters():
            if id(parameter) in moe_params:
                branch = moe_params[id(parameter)]
                grad = torch.zeros_like(parameter)
                grad[branch.name_to_index[character]] = 1.0
                parameter.grad = grad
            else:
                parameter.grad = torch.ones_like(parameter)
        optimizer.step()

    policy = recipe_policy(8, config, device="cpu")
    optimizer = make_optimizer(policy, settings)
    if updates:
        update(policy, optimizer, "Silent")
    state = _training_optimizer_state(policy, optimizer)
    assert state["optimizer.active_experts"].tolist() == [False, bool(updates)]
    assert state["optimizer.expert_steps"].tolist() == [0, updates]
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


@pytest.mark.parametrize("joint_updates", [0, 1])
def test_checkpoint_after_calibration_restores_actor_and_critic_warmup_separately(
    tmp_path: Path, joint_updates: int,
) -> None:
    import torch

    from autospire.config import CharacterExpertsConfig
    from autospire.torch_model.recipe_policy import RecipePolicy
    from autospire.torch_model.recipe_runtime import recipe_policy
    from autospire.training._support import _optimizer, _training_optimizer_state
    from autospire.training.optimizing import MoonlightOptimizer, make_optimizer

    config = ModelConfig(
        16, 2, "AB", critic=CriticConfig(layers=1),
        character_experts=CharacterExpertsConfig("A", 8, 8, ("Ironclad", "Silent")),
    )
    settings = TrainingConfig.from_json(_base_training_fields(warmupUpdates=32)).optimizer_configuration()

    def update(model: RecipePolicy, opt: MoonlightOptimizer, *, critic_only: bool = False) -> None:
        opt.zero_grad()
        for name, parameter in model.named_parameters():
            if not critic_only or name.startswith("critic."):
                parameter.grad = torch.full_like(parameter, 0.25)
        opt.step()

    torch.manual_seed(17)
    model = recipe_policy(8, config, critic_move_count=2, device="cpu")
    optimizer = make_optimizer(model, settings)
    update(model, optimizer, critic_only=True)
    for _ in range(joint_updates):
        update(model, optimizer)
    state = _training_optimizer_state(model, optimizer)
    assert state["optimizer.actor_step"].item() == joint_updates
    assert state["optimizer.critic_step"].item() == joint_updates + 1
    save_checkpoint(
        tmp_path, 1, model_configuration=config.to_json(), vocabulary=VOCABULARY,
        optimizer_configuration=settings, weights=model.state_dict(), optimizer_state=state,
        optimizer_updates=1 + joint_updates, online_policy_id="session:1",
    )
    loaded = load_checkpoint(tmp_path, 1, model_configuration=config.to_json(), vocabulary=VOCABULARY)
    resumed = recipe_policy(8, config, critic_move_count=2, device="cpu")
    resumed.load_weights(loaded.weights)
    restored = _optimizer(resumed, settings, loaded.optimizer_state, expected_updates=1 + joint_updates)
    torch.testing.assert_close(_training_optimizer_state(resumed, restored), state, rtol=0, atol=0)
    update(model, optimizer)
    update(resumed, restored)
    torch.testing.assert_close(resumed.state_dict(), model.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(
        _training_optimizer_state(resumed, restored), _training_optimizer_state(model, optimizer), rtol=0, atol=0,
    )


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
        return RecipePolicy(8, 16, operations=("end",), roles=(), heads=2, schedule="A", compute_dtype=torch.bfloat16)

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
        evaluated_round=4,
    )
    assert updated.training_configuration == training_cfg
    with pytest.raises(CheckpointError, match="training configuration mismatch"):
        verify_checkpoint_progress_update(saved, replace(updated, training_configuration={"rounds": 256}))

    raw["trainingConfiguration"] = ["not-a-dict"]
    (saved.directory / "checkpoint.json").write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(CheckpointError, match="Invalid checkpoint metadata"):
        read_checkpoint_metadata(tmp_path, 4)


def test_checkpoint_persists_evaluated_openings(tmp_path: Path) -> None:
    import torch

    model_cfg = ModelConfig(16, 2, "A", critic=CriticConfig(layers=1)).to_json()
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
    assert saved.format == "autospire-checkpoint-v10"
    assert saved.evaluated_openings == (("Ironclad", 0), ("Silent", 3))
    reread = read_checkpoint_metadata(tmp_path, 2)
    assert reread.evaluated_openings == (("Ironclad", 0), ("Silent", 3))
    raw = json.loads((saved.directory / "checkpoint.json").read_text(encoding="utf-8"))
    assert raw["format"] == "autospire-checkpoint-v10"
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
        evaluated_round=2,
        evaluated_openings=(("Ironclad", 6),),
    )
    assert updated.evaluated_openings == (("Ironclad", 6),)
    assert read_checkpoint_metadata(tmp_path, 2).evaluated_openings == (("Ironclad", 6),)

    # Round 0 placement persists evaluated_openings cleanly with evaluated_round == 0.
    r0 = save_checkpoint(
        tmp_path,
        0,
        model_configuration=model_cfg,
        vocabulary={"tableSize": 8},
        optimizer_configuration=opt_cfg,
        weights={"w": torch.zeros(1)},
        optimizer_state={"optimizer.step": torch.tensor(0, dtype=torch.int64)},
        optimizer_updates=0,
        online_policy_id="sess:0",
        evaluated_round=0,
        evaluated_openings=(("Ironclad", 2),),
    )
    assert r0.evaluated_round == 0 and r0.evaluated_openings == (("Ironclad", 2),)
    assert read_checkpoint_metadata(tmp_path, 0).evaluated_openings == (("Ironclad", 2),)

    # Empty evaluated_openings is still rejected.
    with pytest.raises(CheckpointError, match="non-empty"):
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
            evaluated_round=3,
            evaluated_openings=(),
        )


def test_checkpoint_and_vocab_migration_import_without_cycles_or_torch() -> None:
    import subprocess
    import sys

    code = (
        "import sys; "
        "import autospire.training.vocab_migration; "
        "import autospire.training.checkpoint; "
        "assert 'torch' not in sys.modules and 'numpy' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
