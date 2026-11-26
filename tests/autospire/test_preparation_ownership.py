"""Round evidence ownership and consumer qualification without native games."""

from __future__ import annotations

import asyncio
import gc
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Self
from weakref import ReferenceType, ref

import mlx.core as mx
import pytest

from autospire.actions import ActionRoot, ActionSpace, CompleteAction
from autospire.config import ModelConfig, read_config
from autospire.grpo import (
    GRPOBehaviorAuditError,
    GRPOMetrics,
    GRPOOptions,
    Rollout,
    train_grpo,
)
from autospire.mlx_model.inputs import EntityVocabulary, SceneRecords, known
from autospire.mlx_model.policy import ScenePolicy
from autospire.mlx_model.transitions import PolicyTrainingStep


def _steps() -> tuple[PolicyTrainingStep, ...]:
    before = SceneRecords.from_observation({
        "player": {"hp": known(30), "combat": {"state": "not_applicable"}},
        "scene": {"type": "map", "battle": {"state": "not_applicable"}},
    })
    after = SceneRecords.from_observation({
        "player": {"hp": known(29), "combat": {"state": "not_applicable"}},
        "scene": {"type": "map", "battle": {"state": "not_applicable"}},
    })
    action = CompleteAction("leave", scope="room")
    space = ActionSpace((ActionRoot(action=action), ActionRoot(action=CompleteAction("end_turn"))))
    return (PolicyTrainingStep.from_transition(before, after, space, action),)


def _model() -> ScenePolicy:
    return ScenePolicy(EntityVocabulary.from_catalog({"definitions": [], "accepted_tag_vocabulary": []}, "a" * 64),
                       ModelConfig(16, 2, 2, 1, 1, 1, history_architecture="gru"))


def test_prepared_columns_can_serve_reference_and_auxiliary_subsets() -> None:
    with mx.stream(mx.cpu):
        model = _model()
    model.host.reset_training_cache(1 << 20)
    accepted, auxiliary = _steps(), _steps()
    full = model.host.step(accepted[0])
    reference = model.host.step(accepted[0], include_difference=False)
    assert reference.action is not None and full.action is not None
    assert reference.action.root_tokens is full.action.root_tokens and reference.difference is None
    model.host.step(auxiliary[0])
    assert model.host.step(accepted[0]).difference is full.difference
    aux = model.host.step(auxiliary[0], include_policy=False)
    assert aux.action is aux.route is None and aux.difference is not None


@pytest.mark.parametrize("difference,failure", [
    (0.0, None), (0.0, "cancel"), (0.0, "audit"), (0.0, "ineligible"),
    (0.5, None), (0.5, "cancel"), (0.5, "audit"),
])
def test_fake_collector_round_releases_rejected_and_failed_consumers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, difference: float, failure: str | None,
) -> None:
    from autospire import collector, training
    from autospire.checkpoint import CheckpointMetadata

    root = Path(__file__).resolve().parents[2]
    fields = read_config(root / "configs/training/grpo.json")
    fields.update({"rounds": 1, "groupsPerRound": 2, "groupSize": 2, "rolloutConcurrency": 1,
                   "trajectoryPreparationConcurrency": 1, "hostColumnCacheMiB": 1,
                   "differenceWeight": difference, "nativeModelColumns": True,
                   "klWeight": 0.1 if difference else 0.0, "evaluation": None,
                   "mlxCacheLimitMiB": None, "adaptiveRollout": None})
    model_config = ModelConfig(16, 2, 2, 1, 1, 1, history_architecture="gru")
    model_path, training_path = tmp_path / "model.json", tmp_path / "training.json"
    model_path.write_text(json.dumps(model_config.to_json()))
    training_path.write_text(json.dumps(fields))
    models: list[ScenePolicy] = []
    published: list[int] = []
    metadata: list[CheckpointMetadata] = []
    prepared_steps: list[ReferenceType[PolicyTrainingStep]] = []
    debug_validation = failure == "audit"
    catalog = {"definitions": [], "accepted_tag_vocabulary": []}

    def create_model(vocabulary: EntityVocabulary, configuration: ModelConfig) -> ScenePolicy:
        with mx.stream(mx.cpu):
            model = ScenePolicy(vocabulary, configuration)
        models.append(model)
        return model

    def save(model: ScenePolicy, optimizer: object, directory: Path, completed: int, experiment: str,
             config: ModelConfig, vocabulary: EntityVocabulary, catalog_id: str, settings: object) -> CheckpointMetadata:
        published.append(completed)
        result = CheckpointMetadata(directory / f"round-{completed}", completed, experiment, "p" * 64,
                                    "o" * 64, catalog_id, config.to_json(), vocabulary.to_json(), {}, "w" * 64, "s" * 64)
        metadata.append(result)
        return result

    class FakeCollector:
        def __init__(self, *args: object, **kwargs: object) -> None:
            self.count = 0

        async def __aenter__(self) -> Self:
            return self

        async def __aexit__(self, *args: object) -> None:
            pass

        async def load_catalog(self) -> SimpleNamespace:
            return SimpleNamespace(id="a" * 64, record=catalog)

        async def prepare_model_columns(self, vocabulary: EntityVocabulary) -> None:
            assert vocabulary.definition_catalog_id == "a" * 64

        async def prepare_grpo(self, *args: object, **kwargs: object) -> None:
            return None

        async def collect(self, *args: object, **kwargs: object) -> SimpleNamespace:
            self.count += 1
            if self.count == 2 and failure == "cancel":
                raise asyncio.CancelledError
            reports, runs = [], []
            for index in range(2):
                run_id = f"group-{self.count}-run-{index}"
                reports.append(SimpleNamespace(slot=SimpleNamespace(run_id=run_id), score=float(index)))
                runs.append(SimpleNamespace(identity=SimpleNamespace(run_id=run_id, seed=run_id,
                                           grpo_slot=SimpleNamespace(group_slot=index)), steps=_steps()))
            consume = kwargs.get("consume_grpo_run")
            assert callable(consume)
            for report, run in zip(reports, runs, strict=True):
                await consume(report, run)
            group = None if self.count == 1 or failure == "ineligible" else SimpleNamespace(scores=(0.0, 1.0))
            return SimpleNamespace(runs=runs, group=group, streamed_group=None, slot_reports=reports, manifest={})

    def prepare(run: SimpleNamespace, slot: SimpleNamespace, directory: Path, **kwargs: object) -> training._PreparedRun:
        assert kwargs["debug_validation"] == debug_validation
        source = training._run_source(run, directory) if debug_validation else None
        result = training._PreparedRun(source, run.steps, (-0.5,))
        host = models[0].host
        for step in result.steps:
            prepared_steps.append(ref(step))
            host.prepare_work(step, include_policy=False, include_difference=difference > 0)
        return result

    def probabilities(reference: ScenePolicy, steps: tuple[PolicyTrainingStep, ...], **kwargs: object) -> list[float]:
        assert reference.host is models[0].host
        reference.host.step(steps[0], include_difference=False)
        return [-0.5]

    def update(model: ScenePolicy, optimizer: object, groups: list[list[Rollout[PolicyTrainingStep]]],
               **kwargs: object) -> GRPOMetrics:
        assert kwargs["debug_validation"] == debug_validation
        assert len(groups) == 1 and len(groups[0]) == 2
        assert all(rollout.steps[0] is reference() for rollout, reference in zip(groups[0], prepared_steps[2:], strict=True))
        assert all(rollout.reference_log_probabilities == ([-0.5] if difference else None) for rollout in groups[0])
        auxiliary = kwargs["auxiliary"]
        assert len(auxiliary) == (2 if difference else 0)
        if difference:
            for steps, reference in zip(auxiliary, prepared_steps[:2], strict=True):
                assert steps[0] is reference()
                packed = model.host.step(steps[0], include_policy=False)
                assert packed.action is None and packed.difference is not None
        else:
            assert all(reference() is None for reference in prepared_steps[:2])
        if failure == "audit":
            raise GRPOBehaviorAuditError(0, 0, 0, 0.1, 0.005,
                                        batch_context={"members": [{"episode": 0, "positions": [0]}]})
        return GRPOMetrics(0, 0, 0, 0, None, 0, 1, 0, 2, 2, 2 if difference else 0, 0, True)

    monkeypatch.setattr(collector, "LiveCollector", FakeCollector)
    monkeypatch.setattr(training, "ScenePolicy", create_model)
    monkeypatch.setattr(training, "_save", save)
    monkeypatch.setattr(training, "_prepare_run", prepare)
    monkeypatch.setattr(training, "_probabilities", probabilities)
    monkeypatch.setattr(training, "train_grpo", update)
    monkeypatch.setattr(training, "make_optimizer", lambda *_: SimpleNamespace(state={}))
    monkeypatch.setattr(training, "load_latest_checkpoint", lambda *args, **kwargs: None)
    monkeypatch.setattr(training, "load_checkpoint_policy", lambda *args: SimpleNamespace(metadata=metadata[0], weights={}))
    monkeypatch.setattr(training, "_model", lambda meta, weights: create_model(EntityVocabulary.from_json(meta.vocabulary), model_config))
    for name in ("reset_peak_memory", "get_peak_memory", "get_active_memory", "get_cache_memory"):
        monkeypatch.setattr(mx, name, lambda: 0)
    operation = training.train_online(model_path, training_path, tmp_path / "experiment", emit=lambda _: None,
                                      debug_validation=debug_validation)
    with mx.stream(mx.cpu):
        if failure == "cancel":
            with pytest.raises(asyncio.CancelledError):
                asyncio.run(operation)
        elif failure == "audit":
            with pytest.raises(GRPOBehaviorAuditError):
                asyncio.run(operation)
        elif failure == "ineligible":
            with pytest.raises(ValueError, match="No eligible GRPO group or usable difference labels"):
                asyncio.run(operation)
        else:
            asyncio.run(operation)
    assert published == ([0] if failure else [0, 1])
    assert models[0].host.metrics()["resident_bytes"] == models[0].host.metrics()["work_entries"] == 0
    gc.collect()
    assert all(reference() is None for reference in prepared_steps)
    if failure == "audit":
        report = next((tmp_path / "experiment").rglob("behavior-audit.json"))
        captured = json.loads(report.read_text())
        assert captured["batch_context"]["members"] and len(captured["episode_sources"]) >= 2


def test_normal_scene_update_skips_debug_preparation_and_audit_probes(monkeypatch: pytest.MonkeyPatch) -> None:
    from mlx.optimizers import Adam

    from autospire import grpo

    def unexpected(*args: object, **kwargs: object) -> None:
        raise AssertionError("normal training called a diagnostic probe")

    with mx.stream(mx.cpu):
        model = _model()
        optimizer = Adam(0.001)
        monkeypatch.setattr(model.host, "preparation_checkpoint", unexpected)
        monkeypatch.setattr(model.host, "record_loss_preparation", unexpected)
        monkeypatch.setattr(grpo, "_batch_context", unexpected)
        monkeypatch.setattr(grpo, "_valid_logs", unexpected)
        groups = ((Rollout(_steps(), 1, (-2.0,)), Rollout(_steps(), 0, (-2.0,))),)
        metrics = train_grpo(model, optimizer, groups, options=GRPOOptions(), device_batch_budget={})
        assert metrics.did_update and optimizer.step.item() == 1
        assert metrics.policy_objective_decision_count == metrics.difference_decision_count == 2
        assert metrics.max_behavior_log_probability_error is None
