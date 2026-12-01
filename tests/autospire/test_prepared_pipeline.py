"""Production preparation is explicit and independent of the resident cache."""

from __future__ import annotations

import mlx.core as mx
import pytest
from mlx import nn
from mlx.utils import tree_flatten

from autospire.actions import ActionRoot, ActionSpace, CompleteAction
from autospire.config import ModelConfig
from autospire.mlx_model.inputs import EntityVocabulary, SceneRecords, known
from autospire.mlx_model.policy import ScenePolicy
from autospire.mlx_model.transitions import PolicyTrainingStep

pytestmark = pytest.mark.metal


def _episode() -> tuple[PolicyTrainingStep, ...]:
    before = SceneRecords.from_observation({"player": {"hp": known(30), "combat": {"state": "not_applicable"}}, "scene": {"type": "map", "battle": {"state": "not_applicable"}}})
    after = SceneRecords.from_observation({"player": {"hp": known(29), "combat": {"state": "not_applicable"}}, "scene": {"type": "map", "battle": {"state": "not_applicable"}}})
    action = CompleteAction("leave", scope="room")
    space = ActionSpace([ActionRoot(action=action), ActionRoot(action=CompleteAction("end_turn"))])
    first = PolicyTrainingStep.from_transition(before, after, space, action)
    second = PolicyTrainingStep.from_transition(after, before, space, action)
    return first, second


def _model(*, precision: str = "float32") -> ScenePolicy:
    vocabulary = EntityVocabulary.from_catalog({"definitions": [], "accepted_tag_vocabulary": []}, "a" * 64)
    config = ModelConfig.from_json({
        "width": 16, "heads": 2, "historySlots": 2, "historyLayers": 1,
        "sceneLayers": 1, "decoderLayers": 1, "historyArchitecture": "gru", "precision": precision,
    })
    return ScenePolicy(vocabulary, config)


def test_admitted_plan_has_no_field_or_target_preparation_inside_gradient(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _model()
    model.host.reset_training_cache(1 << 20)
    steps = _episode()
    requests = ((steps, (0, 1), (True, True), True),)
    plan = model.prepare_training_batch(requests)
    before = model.host.metrics()

    def failed(*args: object, **kwargs: object) -> None:
        raise AssertionError("numeric consumption attempted host preparation")

    monkeypatch.setattr(model.host.encoder, "prepare", failed)
    monkeypatch.setattr(model.encoder, "prepare_combined_batches", failed)
    monkeypatch.setattr(model.host, "_route_work", failed)
    model.training_device_work(steps, include_policy=(True, True), include_difference=(True, True))

    def objective(bound: ScenePolicy) -> mx.array:
        rows = bound.training_batch_losses(requests, plan=plan)
        return mx.sum(mx.stack([-value for value in rows[0][0] if value is not None]
                               + [value for value in rows[0][1] if value is not None]))

    value, gradients = nn.value_and_grad(model, objective)(model)
    assert mx.isfinite(value).item()
    assert all(mx.all(mx.isfinite(leaf)).item() for _, leaf in tree_flatten(gradients))
    after = model.host.metrics()
    for key in ("scene_builds", "root_builds", "target_scans", "step_builds", "history_builds", "batch_plans"):
        assert after.get(key, 0) == before.get(key, 0)


def test_prepared_long_ordered_route_keeps_each_complete_legal_denominator() -> None:
    from autospire.actions import PENDING_CARDS, CardSelection

    model = _model()
    scene = SceneRecords.from_observation({
        "player": {}, "scene": {"type": "card_select", "selection": {"candidates": [
            {"kind": "inline", "card": {"key": key}} for key in ("a", "b", "c", "d")
        ]}},
    })
    space = ActionSpace([ActionRoot(composition=PENDING_CARDS)], {
        PENDING_CARDS: CardSelection(("a", "b", "c", "d"), 2, 4, ordered=True),
    })
    action = CompleteAction("choose", selected=("d", "b", "a", "c"), control="submit")
    step = PolicyTrainingStep.from_transition(scene, scene, space, action)
    prepared = model.host.action(scene, space)
    readout = model.history.empty_history(model.compute_dtype)
    decision = model.decisions((prepared,), (readout,))[0]
    baseline = model.log_probability(action, decision).item()
    plan = model.prepare_training_batch((((step,), (0,), (True,), False),))
    assert plan.rows[0][0].route is not None
    assert len(plan.suffixes) == len(plan.rows[0][0].route.suffixes) >= 3
    scores = model.training_batch_losses(plan.requests, plan=plan)[0][0]
    assert scores[0] is not None
    assert scores[0].item() == pytest.approx(baseline, abs=1e-6)


def test_online_decisions_use_the_preplanned_nonempty_relation_routes() -> None:
    from dataclasses import replace

    from autospire.mlx_model.inputs import SceneRelation

    model = _model()
    step = _episode()[0]
    scene = replace(step.scene, attention_relations=(SceneRelation(0, 1, 0), SceneRelation(1, 0, 1)))
    prepared = model.host.action(scene, step.space)
    decisions = model.decisions((prepared,), (model.history.empty_history(model.compute_dtype),))
    assert len(decisions) == 1
    assert mx.all(mx.isfinite(decisions[0].root_logp)).item()
    assert model.host.metrics()["planned_scene_edges"] == 2


def test_optional_numba_plan_preserves_entity_outputs_and_gradients() -> None:
    pytest.importorskip("numba")
    from autospire.mlx_model.embedding import EntityTokenEncoder
    from autospire.mlx_model.inputs import EntityRecord, ModelToken

    vocabulary = EntityVocabulary.from_catalog({"definitions": [], "accepted_tag_vocabulary": []}, "a" * 64)
    encoder = EntityTokenEncoder(vocabulary, 8, compute_dtype="bfloat16")
    columns = encoder.prepare([ModelToken(EntityRecord("player", {"hp": known(30), "gold": known(8)}))] * 100)
    numpy_plan = encoder.prepare_combined_batches((columns,))
    encoder.preparation.set_backend("numba")
    numba_plan = encoder.prepare_combined_batches((columns,))
    assert numpy_plan is not None and numba_plan is not None
    assert numpy_plan.batch.compact is not None and numba_plan.batch.compact is not None
    expected_vectors, = encoder.encode_prepared_groups(numpy_plan)
    actual_vectors, = encoder.encode_prepared_groups(numba_plan)
    assert mx.array_equal(actual_vectors, expected_vectors).item()

    def objective(model: EntityTokenEncoder) -> mx.array:
        return model.encode_prepared_groups(numba_plan)[0].astype(mx.float32).mean()

    actual_value, actual = nn.value_and_grad(encoder, objective)(encoder)

    def baseline(model: EntityTokenEncoder) -> mx.array:
        return model.encode_prepared_groups(numpy_plan)[0].astype(mx.float32).mean()

    expected_value, expected = nn.value_and_grad(encoder, baseline)(encoder)
    assert mx.array_equal(actual_value, expected_value).item()
    for (name, value), (_, reference) in zip(tree_flatten(actual), tree_flatten(expected), strict=True):
        assert mx.allclose(value, reference, atol=2e-4, rtol=1e-4).item(), name
