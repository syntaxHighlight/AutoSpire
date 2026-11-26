"""Owner-held work metadata remains usable after numeric-column eviction."""

from __future__ import annotations

import gc
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, local
from types import SimpleNamespace

import mlx.core as mx
import pytest

from autospire.actions import (
    PENDING_CARDS,
    ActionRoot,
    ActionSpace,
    CardSelection,
    CompleteAction,
)
from autospire.config import ModelConfig
from autospire.history import DecisionRef, DecisionSnapshot, HistoryView, PolicyHistoryEntry, PolicyInput
from autospire.mlx_model.inputs import EntityVocabulary, ModelToken, SceneRecords, known
from autospire.mlx_model.policy import HostPreparer, ScenePolicy
from autospire.mlx_model.transitions import PolicyTrainingStep
from autospire.trajectory import ArchiveBehavior, ArchivePolicyDecision


def _step(*, composition: bool = False) -> PolicyTrainingStep:
    scene = {"type": "card_select", "selection": {"candidates": [
        {"kind": "inline", "card": {"key": key}} for key in ("a", "b", "c", "d")
    ]}} if composition else {"type": "map", "battle": {"state": "not_applicable"}}
    before = SceneRecords.from_observation({
        "player": {"hp": known(30), "combat": {"state": "not_applicable"}}, "scene": scene,
    })
    after = SceneRecords.from_observation({
        "player": {"hp": known(29), "combat": {"state": "not_applicable"}}, "scene": scene,
    })
    action = (CompleteAction("choose", selected=("d", "b", "a", "c"), control="submit") if composition
              else CompleteAction("leave", scope="room"))
    space = (ActionSpace([ActionRoot(composition=PENDING_CARDS)], {
        PENDING_CARDS: CardSelection(("a", "b", "c", "d"), 2, 4, ordered=True),
    }) if composition else ActionSpace([ActionRoot(action=action), ActionRoot(action=CompleteAction("end_turn"))]))
    return PolicyTrainingStep.from_transition(before, after, space, action)


def _model() -> ScenePolicy:
    with mx.stream(mx.cpu):
        return ScenePolicy(EntityVocabulary.from_catalog({"definitions": [], "accepted_tag_vocabulary": []}, "a" * 64),
                           ModelConfig(16, 2, 2, 1, 1, 1, history_architecture="gru"))


@pytest.mark.parametrize("policy,difference", [(False, False), (False, True), (True, False), (True, True)])
@pytest.mark.parametrize("composition", [False, True])
def test_count_metadata_matches_real_columns_for_every_view(policy: bool, difference: bool, composition: bool) -> None:
    model, step = _model(), _step(composition=composition)
    model.host.reset_training_cache(1)
    work = model.host.prepare_work(step, include_policy=policy, include_difference=difference)
    packed = model.host.step(step, include_policy=policy, include_difference=difference)
    assert work.history_rows == model.host.encoder.prepare(step.history_tokens).record_count
    if policy or (difference and step.targets):
        assert work.scene_rows == packed.scene.record_count
    if policy:
        assert work.roots is not None and work.route is not None and packed.action is not None and packed.route is not None
        assert work.roots.field_rows == packed.action.root_tokens.record_count
        assert work.route.root_index == packed.route.root_index
        assert [row.field_rows for row in work.route.suffixes] == [row.columns.record_count for row in packed.route.suffixes]
    if difference and step.targets:
        assert work.difference is not None and packed.difference is not None
        assert work.difference.locations == packed.difference.locations
        assert work.difference.action_count == packed.difference.action.count
        assert work.difference.action_rows == packed.difference.action.record_count
        assert work.difference.target_rows == packed.difference.targets.record_count


def test_work_reuses_prepared_history_scene_and_root_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    host, step = _model().host, _step()
    host.reset_training_cache(1 << 20)
    history = host.history(step.history_tokens)
    action = host.action(step.scene, step.space)

    def unexpected(*args: object, **kwargs: object) -> None:
        raise AssertionError("available columns did not supply their row count")

    monkeypatch.setattr(host.encoder, "count_rows", unexpected)
    work = host.prepare_work(step, include_difference=False)
    assert work.history_rows == history.record_count
    assert work.scene_rows == action.scene_tokens.record_count
    assert work.roots is not None and work.roots.field_rows == action.root_tokens.record_count


@pytest.mark.parametrize("capacity", [0, 1, 8192])
def test_budget_after_eviction_only_reads_metadata_and_keeps_lru(capacity: int, monkeypatch: pytest.MonkeyPatch) -> None:
    model, step = _model(), _step(composition=True)
    model.host.reset_training_cache(capacity)
    model.prepare_training_work((step,), include_policy=(True,), include_difference=(True,))
    expected = model.training_device_work((step,), include_policy=(True,), include_difference=(True,))
    if capacity:
        model.host.step(step)
        model.host._put(("pressure",), object(), capacity)
    order = tuple(model.host._training_columns)
    checkpoint = model.host.preparation_checkpoint()

    def unexpected(*args: object, **kwargs: object) -> None:
        raise AssertionError("budget reconstructed input fields or legal routes")

    monkeypatch.setattr(model.host, "step", unexpected)
    monkeypatch.setattr(model.host.encoder, "prepare", unexpected)
    monkeypatch.setattr(model.host.encoder, "count_rows", unexpected)
    monkeypatch.setattr(model.host, "_route_work", unexpected)
    assert model.training_device_work((step,), include_policy=(True,), include_difference=(True,)) == expected
    assert tuple(model.host._training_columns) == order
    assert model.host.preparation_checkpoint() == checkpoint
    model.host.reset_training_cache(0)
    assert model.host.metrics()["work_entries"] == 0


def test_work_registry_does_not_own_source_and_rejects_foreign_vocabulary() -> None:
    host = _model().host
    step = _step()
    result = host.prepare_work(step)
    vocabulary = host.encoder.vocabulary.to_json()
    vocabulary["fields"] = [*vocabulary["fields"], {"kind": "", "path": ["extra"]}]
    foreign = HostPreparer(EntityVocabulary.from_json(vocabulary))
    foreign._work[id(step)] = host._work[id(step)]
    with pytest.raises(ValueError, match="metadata"):
        foreign.work(step, include_policy=True, include_difference=True)
    reference = weakref.ref(step)
    del step
    gc.collect()
    assert reference() is None and result.history_rows > 0
    assert host.metrics()["work_entries"] == 0


def test_concurrent_subset_preparation_publishes_the_union(monkeypatch: pytest.MonkeyPatch) -> None:
    host, step = _model().host, _step()
    count = host.encoder.count_rows
    barrier, state = Barrier(2), local()

    def counted(tokens: tuple[ModelToken, ...]) -> int:
        if not getattr(state, "started", False):
            state.started = True
            barrier.wait(timeout=5)
        return count(tokens)

    monkeypatch.setattr(host.encoder, "count_rows", counted)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(host.prepare_work, step, include_policy=True, include_difference=False)
        second = pool.submit(host.prepare_work, step, include_policy=False, include_difference=True)
        first.result(timeout=5)
        second.result(timeout=5)
    work = host.work(step, include_policy=True, include_difference=True)
    assert work.roots is not None and work.difference is not None


def test_episode_preparation_counts_without_building_columns(monkeypatch: pytest.MonkeyPatch) -> None:
    from autospire import training

    host, step = _model().host, _step()
    host.reset_training_cache(0)
    monkeypatch.setattr(training, "prepare_episode", lambda *args, **kwargs: (step,))

    def unexpected(*args: object, **kwargs: object) -> None:
        raise AssertionError("post-run metadata built numeric columns")

    monkeypatch.setattr(host.encoder, "prepare", unexpected)
    monkeypatch.setattr(host, "step", unexpected)
    run = SimpleNamespace(identity=SimpleNamespace(run_id="test-run", seed="test", grpo_slot=None))
    prepared = training._prepare_run(run, SimpleNamespace(score=None), Path("unused"), debug_validation=False,
                                     host=host)
    work = host.work(prepared.steps[0], include_policy=False, include_difference=True)
    assert work.history_rows > 0 and work.roots is None
    assert prepared.source is None and host.metrics()["resident_bytes"] == 0


@pytest.mark.parametrize("debug_validation", [False, True])
def test_preparing_scored_run_reuses_verified_behavior(
    monkeypatch: pytest.MonkeyPatch, debug_validation: bool,
) -> None:
    from autospire import training

    step = _step()
    before, after = DecisionRef("test-run", 0), DecisionRef("test-run", 1)
    entry = PolicyHistoryEntry(before, {}, step.action, step.space, after, {},
                               before_scene=step.scene, after_scene=step.scene)
    decision = DecisionSnapshot(before, "native", "catalog", "publication", {}, step.space)
    behavior = ArchiveBehavior("policy", -0.75)
    settled = HistoryView.from_entries((entry,))
    run = SimpleNamespace(
        identity=SimpleNamespace(run_id="test-run", seed="test", grpo_slot=None), transitions=(object(),),
        settled_history=settled, policy_decisions=(ArchivePolicyDecision(PolicyInput(decision, HistoryView()),
                                                                        step.action, behavior),),
    )
    traversals = 0
    entries = HistoryView.entries

    def count_entries(history: HistoryView[PolicyHistoryEntry], after: int) -> list[PolicyHistoryEntry]:
        nonlocal traversals
        if history is settled:
            traversals += 1
        return entries(history, after)

    monkeypatch.setattr(HistoryView, "entries", count_entries)
    prepared = training._prepare_run(run, SimpleNamespace(score=0.5), Path("unused"), debug_validation=debug_validation)
    assert prepared.behavior == (behavior.log_probability,)
    assert prepared.steps[0].action == step.action
    if not debug_validation:
        assert traversals == 1
