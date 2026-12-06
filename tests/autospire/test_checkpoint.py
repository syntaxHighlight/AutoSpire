import errno
import hashlib
import json
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Barrier

import pytest

from autospire import config
from autospire.config import ModelConfig, TrainingConfig, read_config
from autospire.identity import content_id
from autospire.json_types import JSONObject, JSONValue, json_object
from autospire.training import checkpoint
from autospire.training.checkpoint import (
    CheckpointError,
    CheckpointExistsError,
    CheckpointMetadata,
    ExperimentLock,
    ExperimentLockedError,
    load_checkpoint,
    load_checkpoint_policy,
    load_latest_checkpoint,
    read_checkpoint_metadata,
    save_checkpoint,
)

CATALOG_ID = content_id("test-catalog", {"sample": 1})
MODEL: JSONObject = {"width": 2, "precision": "float32"}
_MODEL_CONFIG = ModelConfig(16, 2, 4, 1, "A | A")
_RLOO_FIXTURE = Path(__file__).with_name("fixtures") / "rloo.json"
OPTIMIZER: JSONObject = {"kind": "adam", "learningRate": 0.01}
VOCABULARY: JSONObject = {"definitionCatalogID": CATALOG_ID}


@pytest.fixture
def stub_tensor_io(monkeypatch: pytest.MonkeyPatch) -> None:
    def write(path: Path, arrays: Mapping[str, object]) -> str:
        assert not arrays
        blob = path.name.encode("utf-8")
        path.write_bytes(blob)
        return hashlib.sha256(blob).hexdigest()

    monkeypatch.setattr(checkpoint, "_write_arrays", write)


def _publish_without_tensors(directory: Path, completed_rounds: int) -> CheckpointMetadata:
    return save_checkpoint(
        directory, completed_rounds, experiment_id="experiment", model_configuration=MODEL,
        vocabulary=VOCABULARY, catalog_id=CATALOG_ID, optimizer_configuration=OPTIMIZER,
        weights={}, optimizer_state={},
    )


@pytest.mark.usefixtures("stub_tensor_io")
def test_checkpoint_binds_optimizer_update_count_separately_from_round(tmp_path: Path) -> None:
    saved = save_checkpoint(
        tmp_path, 4, experiment_id="experiment", model_configuration=MODEL,
        vocabulary=VOCABULARY, catalog_id=CATALOG_ID, optimizer_configuration=OPTIMIZER,
        weights={}, optimizer_state={}, optimizer_updates=2,
    )
    assert read_checkpoint_metadata(tmp_path, 4).optimizer_updates == 2

    path = saved.directory / "checkpoint.json"
    manifest = json.loads(path.read_bytes())
    manifest["optimizer"]["updates"] = 3
    path.write_text(json.dumps(manifest))
    with pytest.raises(CheckpointError, match="metadata or identity"):
        read_checkpoint_metadata(tmp_path, 4)


@pytest.mark.usefixtures("stub_tensor_io")
def test_checkpoint_persists_optional_curriculum_state(tmp_path: Path) -> None:
    state: JSONObject = {"sample_counts": {"seed-1": 2}, "promotions": [1]}
    saved = save_checkpoint(
        tmp_path, 2, experiment_id="experiment", model_configuration=MODEL,
        vocabulary=VOCABULARY, catalog_id=CATALOG_ID, optimizer_configuration=OPTIMIZER,
        weights={}, optimizer_state={}, curriculum_state=state,
    )
    assert saved.curriculum_state == state
    assert read_checkpoint_metadata(tmp_path, 2) == saved

    without_state = _publish_without_tensors(tmp_path, 1)
    assert read_checkpoint_metadata(tmp_path, 1).curriculum_state is None
    assert "curriculum_state" not in json.loads((without_state.directory / "checkpoint.json").read_bytes())
    assert (saved.policy_id, saved.optimizer_id) == (without_state.policy_id, without_state.optimizer_id)

    path = saved.directory / "checkpoint.json"
    manifest = json.loads(path.read_bytes())
    manifest["curriculum_state"] = []
    path.write_text(json.dumps(manifest))
    with pytest.raises(CheckpointError, match="metadata or identity"):
        read_checkpoint_metadata(tmp_path, 2)


def test_experiment_lock_is_exclusive_and_released_on_exception(tmp_path: Path) -> None:
    experiment = tmp_path / "experiment"
    with pytest.raises(RuntimeError, match="exercise exception"):
        with ExperimentLock(experiment):
            with pytest.raises(ExperimentLockedError):
                with ExperimentLock(experiment):
                    pytest.fail("concurrent trainer acquired the same lock")
            raise RuntimeError("exercise exception")
    with ExperimentLock(experiment):
        assert (experiment / "train.lock").is_file()


def test_experiment_lock_rejects_a_symlink(tmp_path: Path) -> None:
    target = tmp_path / "other"
    target.write_bytes(b"original")
    (tmp_path / "train.lock").symlink_to(target)
    with pytest.raises(OSError) as caught:
        with ExperimentLock(tmp_path):
            pytest.fail("trainer acquired a symlink lock")
    assert caught.value.errno in (errno.ELOOP, errno.EMLINK)
    assert target.read_bytes() == b"original"


@pytest.mark.usefixtures("stub_tensor_io")
def test_save_generates_each_identity_once_and_cold_read_verifies_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    def record_content_id(kind: str, value: JSONValue) -> str:
        calls.append(kind)
        return content_id(kind, value)

    monkeypatch.setattr(checkpoint, "content_id", record_content_id)
    written = _publish_without_tensors(tmp_path, 0)
    expected = ["python-policy-v1", "python-optimizer-v1"]
    assert calls == expected

    calls.clear()
    assert read_checkpoint_metadata(tmp_path, 0) == written
    assert calls == expected

    manifest_path = written.directory / "checkpoint.json"
    manifest = json.loads(manifest_path.read_bytes())
    manifest["optimizer"]["configuration"]["learningRate"] = 0.02
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(CheckpointError, match="metadata or identity"):
        read_checkpoint_metadata(tmp_path, 0)


@pytest.mark.usefixtures("stub_tensor_io")
def test_failed_publish_leaves_last_round_and_only_private_stages(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    original = _publish_without_tensors(tmp_path, 0)

    def fail_publication(source: Path, destination: Path) -> None:
        assert (source / "checkpoint.json").is_file()
        assert destination.name == "round-1"
        raise OSError(errno.EIO, "simulated rename failure")

    with monkeypatch.context() as context:
        context.setattr(checkpoint, "_rename_exclusive", fail_publication)
        with pytest.raises(OSError, match="simulated rename failure"):
            _publish_without_tensors(tmp_path, 1)
    assert sorted(item.name for item in tmp_path.iterdir()) == ["round-0"]
    assert read_checkpoint_metadata(tmp_path, 0) == original
    assert _publish_without_tensors(tmp_path, 1).policy_id == original.policy_id


@pytest.mark.usefixtures("stub_tensor_io")
def test_two_publishers_cannot_replace_same_round(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    barrier = Barrier(2, timeout=5)
    rename = checkpoint._rename_exclusive

    def race(source: Path, destination: Path) -> None:
        barrier.wait()
        rename(source, destination)

    monkeypatch.setattr(checkpoint, "_rename_exclusive", race)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = (pool.submit(_publish_without_tensors, tmp_path, 2) for _ in range(2))
    observed = [future.exception() for future in (first, second)]
    assert observed.count(None) == 1
    assert sum(isinstance(error, CheckpointExistsError) for error in observed) == 1
    assert read_checkpoint_metadata(tmp_path, 2).completed_rounds == 2
    assert sorted(item.name for item in tmp_path.iterdir()) == ["round-2"]


@pytest.mark.usefixtures("stub_tensor_io")
def test_identity_checks_precede_tensor_reads(tmp_path: Path) -> None:
    _publish_without_tensors(tmp_path, 0)
    with pytest.raises(CheckpointError, match="catalog disagrees"):
        load_checkpoint(tmp_path, 0, catalog_id=content_id("test-catalog", {"sample": 2}))
    with pytest.raises(CheckpointError, match="optimizer configuration disagrees"):
        load_checkpoint(tmp_path, 0, optimizer_configuration={"kind": "muon"})
    with pytest.raises(CheckpointError, match="experiment disagrees"):
        load_checkpoint(tmp_path, 0, experiment_id="other-experiment")
    manifest_path = tmp_path / "round-0" / "checkpoint.json"
    manifest = json.loads(manifest_path.read_bytes())
    manifest["policy"]["vocabulary"]["definitionCatalogID"] = "different"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(CheckpointError, match="metadata or identity"):
        read_checkpoint_metadata(tmp_path, 0)


@pytest.mark.usefixtures("stub_tensor_io")
@pytest.mark.parametrize("architecture", [None, "mismatched-architecture"], ids=["missing", "mismatched"])
def test_checkpoint_binds_recipe_model_architecture(tmp_path: Path, architecture: str | None) -> None:
    saved = _publish_without_tensors(tmp_path, 0)
    manifest_path = saved.directory / "checkpoint.json"
    manifest = json.loads(manifest_path.read_bytes())
    policy = manifest["policy"]
    assert policy.pop("model_architecture") == "recipe-swiglu-rmsnorm-mingru-scene-encoder-v7"
    assert policy["input_schema"] == "recipe-scene-input-v1"
    assert policy["configuration"] == MODEL
    if architecture is not None:
        policy["model_architecture"] = architecture
    manifest["policy_id"] = content_id("python-policy-v1", policy)
    assert manifest["policy_id"] != saved.policy_id
    manifest_path.write_text(json.dumps(manifest))

    with pytest.raises(CheckpointError, match="metadata or identity"):
        load_checkpoint_policy(tmp_path, 0)


@pytest.mark.usefixtures("stub_tensor_io")
def test_checkpoint_binds_effective_rng_mode_and_implementation(tmp_path: Path) -> None:
    fields = read_config(_RLOO_FIXTURE)
    native = json_object(fields["engine"], "engine")
    model = _MODEL_CONFIG
    default = TrainingConfig.from_json(fields)
    explicit = TrainingConfig.from_json({**fields, "engine": {**native, "rngMode": "exact"}})
    expected = explicit.experiment_id(model)
    assert default.experiment_id(model) == expected
    for key, value in (("rngMode", "distribution_equivalent"), ("rngImplementation", "native_v2")):
        with pytest.raises(ValueError, match="Unsupported RNG"):
            TrainingConfig.from_json({**fields, "engine": {**native, key: value}})

    # A previously written experiment uses different gameplay RNG semantics.
    other = replace(default, engine={**default.engine, "rngMode": "distribution_equivalent"})
    saved = save_checkpoint(
        tmp_path, 0, experiment_id=other.experiment_id(model), model_configuration=MODEL,
        vocabulary=VOCABULARY, catalog_id=CATALOG_ID, optimizer_configuration=OPTIMIZER, weights={}, optimizer_state={},
    )
    assert saved.experiment_id != expected
    assert replace(default, engine={**default.engine, "rngImplementation": "native_v2"}).experiment_id(model) != expected
    with pytest.raises(CheckpointError, match="experiment disagrees"):
        load_latest_checkpoint(tmp_path, experiment_id=expected)


@pytest.mark.usefixtures("stub_tensor_io")
def test_latest_ignores_stages_but_exposes_corruption(tmp_path: Path) -> None:
    stage = tmp_path / ".grpo-checkpoint-abandoned"
    stage.mkdir()
    assert load_latest_checkpoint(tmp_path) is None
    _publish_without_tensors(tmp_path, 0)
    _publish_without_tensors(tmp_path, 1)
    (tmp_path / "round-1" / "model.safetensors").write_bytes(b"corrupt")
    with pytest.raises(CheckpointError, match="tensors do not match their digest"):
        load_latest_checkpoint(tmp_path)
    assert read_checkpoint_metadata(tmp_path, 0).completed_rounds == 0


@pytest.mark.metal
@pytest.mark.parametrize("kind", ["adam", config.MOONLIGHT_MUON_KIND])
def test_mlx_checkpoint_resumes_next_update_and_keeps_optimizer_separate(tmp_path: Path, kind: str) -> None:
    from mlx import core as mx
    from mlx import optimizers as optim
    from mlx.utils import tree_flatten, tree_unflatten

    from autospire.training.optimizing import MoonlightMuon

    configuration: JSONObject = {"kind": kind, "learningRate": 0.01}
    if kind == config.MOONLIGHT_MUON_KIND:
        configuration["weightDecay"] = 0.01

    def make_optimizer() -> optim.Optimizer:
        if kind == "adam":
            return optim.Adam(learning_rate=0.01)
        return optim.MultiOptimizer(
            [MoonlightMuon(0.01, weight_decay=0.01), optim.AdamW(0.01, weight_decay=0.01)],
            [lambda name, _: name == "weight"],
        )

    weights = {"bias": mx.array([0.1, -0.2]), "weight": mx.array([[1.0, 2.0], [3.0, 4.0]])}
    gradients = {"bias": mx.array([0.07, -0.03]), "weight": mx.full((2, 2), 0.25)}
    optimizer = make_optimizer()

    def save_round(current: int, tensors: dict[str, mx.array]) -> CheckpointMetadata:
        return save_checkpoint(
            tmp_path, current, experiment_id="experiment", model_configuration=MODEL, vocabulary=VOCABULARY,
            catalog_id=CATALOG_ID, optimizer_configuration=configuration, weights=tensors,
            optimizer_state=dict(tree_flatten(optimizer.state)),
        )

    initial = save_round(0, weights)
    optimizer.update(weights, gradients)
    trained = save_round(1, weights)
    assert initial.policy_id != trained.policy_id
    duplicate_weights = save_round(2, dict(reversed(weights.items())))
    assert duplicate_weights.policy_id == trained.policy_id
    with pytest.raises(CheckpointExistsError):
        save_round(2, weights)

    latest = load_latest_checkpoint(
        tmp_path, experiment_id="experiment", model_configuration=MODEL,
        optimizer_configuration=configuration, catalog_id=CATALOG_ID,
    )
    assert latest is not None
    assert latest.metadata == duplicate_weights
    restored_optimizer = make_optimizer()
    restored_optimizer.state = tree_unflatten(list(latest.optimizer_state.items()))
    optimizer.update(weights, gradients)
    restored_optimizer.update(latest.weights, gradients)
    assert all(mx.array_equal(weights[key], latest.weights[key]).item() for key in weights)
    expected_state = dict(tree_flatten(optimizer.state))
    observed_state = dict(tree_flatten(restored_optimizer.state))
    assert expected_state.keys() == observed_state.keys()
    assert all(mx.array_equal(expected_state[key], observed_state[key]).item() for key in expected_state)

    (trained.directory / "optimizer.safetensors").write_bytes(b"corrupt")
    frozen = load_checkpoint_policy(tmp_path, 1)
    assert frozen.metadata.policy_id == trained.policy_id
    new_state = save_round(3, frozen.weights)
    assert new_state.policy_id == trained.policy_id
    assert new_state.optimizer_id != trained.optimizer_id
    with pytest.raises(CheckpointError, match="tensors do not match their digest"):
        load_checkpoint(tmp_path, 1)


def test_execution_budgets_do_not_change_experiment_identity() -> None:
    fields = read_config(_RLOO_FIXTURE)
    model = _MODEL_CONFIG
    expected = TrainingConfig.from_json(fields).experiment_id(model)
    changed = TrainingConfig.from_json({
        **fields, "rolloutConcurrency": 4, "rolloutBatchSize": 8, "rolloutBatchWorkLimit": 32768,
        "mlxCacheLimitMiB": 512, "profileDeviceMemory": True,
        "trainingMemoryBudgetMiB": 8192, "maxPolicyLag": 1,
    })
    assert changed.experiment_id(model) == expected
    assert changed.training_memory_budget_mib == 8192
    assert changed.max_policy_lag == 1
    assert TrainingConfig.from_json(fields).training_memory_budget_mib == 12288
    for key, value in (("rolloutBatchSize", 0), ("rolloutBatchWorkLimit", 0),
                       ("profileDeviceMemory", 1), ("mlxCacheLimitMiB", -1),
                       ("trainingMemoryBudgetMiB", 0), ("trainingMemoryBudgetMiB", True),
                       ("maxPolicyLag", -1), ("maxPolicyLag", True)):
        with pytest.raises(ValueError, match=key):
            TrainingConfig.from_json({**fields, key: value})


def test_scene_encoder_ema_decay_changes_the_experiment_identity() -> None:
    fields = read_config(_RLOO_FIXTURE)
    default = TrainingConfig.from_json(fields).experiment_id(_MODEL_CONFIG)
    assert TrainingConfig.from_json({**fields, "sceneEncoderEmaDecay": 0.98}).experiment_id(_MODEL_CONFIG) == default
    assert TrainingConfig.from_json({**fields, "sceneEncoderEmaDecay": 0.9}).experiment_id(_MODEL_CONFIG) != default
    with pytest.raises(ValueError, match="sceneEncoderEmaDecay"):
        TrainingConfig.from_json({**fields, "sceneEncoderEmaDecay": 1.0})


def test_model_architecture_changes_experiment_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    training = TrainingConfig.from_json(read_config(_RLOO_FIXTURE))
    model = _MODEL_CONFIG
    experiment_id = training.experiment_id(model)

    monkeypatch.setattr(config, "RECIPE_MODEL_ARCHITECTURE", "different-architecture")

    assert training.experiment_id(model) != experiment_id


def test_experiment_identity_binds_rloo_objective(monkeypatch: pytest.MonkeyPatch) -> None:
    training = TrainingConfig.from_json(read_config(_RLOO_FIXTURE))
    model = _MODEL_CONFIG
    kinds: list[str] = []

    def record_id(kind: str, payload: JSONValue) -> str:
        kinds.append(kind)
        return content_id(kind, payload)

    monkeypatch.setattr(config, "content_id", record_id)
    training.experiment_id(model)
    assert kinds == ["rloo-experiment-v1"]


def test_model_width_changes_experiment_identity() -> None:
    root = Path(__file__).resolve().parents[2]
    training = TrainingConfig.from_json(read_config(root / "configs/training/rloo-local-256.yaml"))
    model = _MODEL_CONFIG
    larger = replace(model, width=32)

    serialized = model.to_json()
    assert ModelConfig.from_json(serialized).to_json() == serialized
    assert training.experiment_id(model) != training.experiment_id(larger)
