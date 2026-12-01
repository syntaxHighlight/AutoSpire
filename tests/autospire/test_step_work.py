"""Owner-held work metadata remains usable after numeric-column eviction."""

from __future__ import annotations

import gc
import weakref
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, local

import mlx.core as mx
import numpy as np
import pytest

from autospire.actions import (
    PENDING_CARDS,
    ActionRoot,
    ActionSpace,
    CardSelection,
    CompleteAction,
)
from autospire.config import ModelConfig
from autospire.mlx_model.inputs import (
    EntityAddress,
    EntityVocabulary,
    ModelToken,
    PreparedEntityTokens,
    SceneRecords,
    known,
    prepared_token_key,
)
from autospire.mlx_model.policy import HostPreparer, ScenePolicy
from autospire.mlx_model.transitions import PolicyTrainingStep


def _step(*, composition: bool = False) -> PolicyTrainingStep:
    scene = {"type": "card_select", "battle": {"state": "not_applicable"}, "selection": {"candidates": [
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


@pytest.mark.parametrize("cache_bytes", [0, 1 << 20])
def test_training_action_suffix_borrows_scene_rows_without_episode_handoff(
    cache_bytes: int, monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, step = _model(), _step(composition=True)
    model.host.reset_training_cache(cache_bytes)
    prepare = model.host.encoder.prepare

    def without_repeated_card_features(tokens: Sequence[ModelToken]) -> PreparedEntityTokens:
        assert all(part.role is None or part.record.kind != "card" for token in tokens for part in token.components)
        return prepare(tokens)

    monkeypatch.setattr(model.host.encoder, "prepare", without_repeated_card_features)
    plan = model.prepare_training_batch((((step,), (0,), (True,), False),), include_history=False)
    route = plan.rows[0][0].route
    assert route is not None and route.suffixes


@pytest.mark.parametrize("composition", [False, True])
def test_difference_action_reuses_the_settled_history_prefix_without_holding_its_tail(composition: bool) -> None:
    host, step = _model().host, _step(composition=composition)
    host.reset_training_cache(1 << 20)
    expected = host.encoder.prepare(tuple(feature.token for feature in step.action_tokens))
    history = host.history(step.history_tokens)
    work = host.prepare_work(step, include_policy=False)
    prepared = host.step(step, include_policy=False).difference
    assert work.difference is not None and prepared is not None
    assert host.metrics()["difference_action_prefix_reuses"] == 1
    assert work.difference.action_rows == prepared.action.record_count == expected.record_count
    assert prepared.action.count == expected.count < history.count
    for index in range(expected.count):
        assert prepared_token_key(prepared.action, index) == prepared_token_key(expected, index)
    for prefix, original in zip(prepared.action.records.columns, history.records.columns, strict=True):
        assert not np.shares_memory(prefix, original)
        assert not prefix.flags.writeable


def test_scene_columns_are_reused_for_settled_history_and_covered_targets() -> None:
    host, step = _model().host, _step()
    host.reset_training_cache(1 << 20)
    before = step.scene
    # The successor's gold is newly public and therefore outside this target.
    after = SceneRecords.from_observation({
        "player": {"hp": known(29), "gold": known(87), "combat": {"state": "not_applicable"}},
        "scene": {"type": "map", "battle": {"state": "not_applicable"}},
    })
    step = PolicyTrainingStep.from_transition(before, after, step.space, step.action)
    host.scene(before)
    host.scene(after)
    history = host.history(step.history_tokens)
    expected_history = host.encoder.prepare(step.history_tokens)
    assert host.metrics()["history_scene_components_reused"] == 2
    assert [prepared_token_key(history, i) for i in range(history.count)] == [
        prepared_token_key(expected_history, i) for i in range(expected_history.count)
    ]
    difference = host.step(step, include_policy=False).difference
    assert difference is not None
    expected_target = host.encoder.prepare((step.targets[EntityAddress("player", 0)],))
    assert prepared_token_key(difference.targets, 0) == prepared_token_key(expected_target, 0)
    assert host.metrics().get("difference_scene_components_reused", 0) == 0


def test_typed_map_keys_preserve_layout_visit_tags_and_borrow_the_label_buffer() -> None:
    vocabulary = EntityVocabulary.from_catalog({
        "definitions": [{"id": "ENCOUNTER.TEST", "accepted_tags": known(["test"])}],
        "accepted_tag_vocabulary": ["test"],
    }, "a" * 64)
    host, step = HostPreparer(vocabulary), _step()
    host.reset_training_cache(1 << 20)
    position = {"row": 2, "col": 1}
    layout = {"act": 1, "nodes": [{"position": position, "kind": known("Boss"), "children": [],
                                  "encounter": known("ENCOUNTER.TEST")}]}
    identity = b"\x01" * 32

    def scene(visited: bool) -> SceneRecords:
        return SceneRecords.from_observation({"player": {}, "scene": {"type": "map", "map": known({
            "layout": layout, "visited": known([position] if visited else []),
        })}}, map_columns=(identity, frozenset({0}) if visited else frozenset()))

    before, after = scene(False), scene(True)
    host.scene(before)
    host.scene(after)
    step = PolicyTrainingStep.from_transition(before, after, step.space, step.action)
    address = EntityAddress("map.nodes", 0)
    successor = after.entity_at(address)
    assert successor is not None and successor.record.column_source is not None
    source = host.entity_columns(successor.record.column_source.key())
    assert source is not None
    label = step.targets[address]
    prepared = host.shared_components((label,), context="difference")
    expected = host.encoder.prepare((after.feature(successor),))
    assert len(expected.tag_rows) == 1
    assert prepared is source
    assert prepared_token_key(prepared, 0) == prepared_token_key(expected, 0)
    assert host.metrics()["difference_scene_components_reused"] == 1
    history = host.history(step.history_tokens)
    baseline = host.encoder.prepare(step.history_tokens)
    assert history.tag_rows.tolist() == [1, 1]
    assert history.tag_components.tolist() == [0, 1]
    assert history.tagged_token_positions.tolist() == [len(step.action_tokens)] * 2
    assert [prepared_token_key(history, i) for i in range(history.count)] == [
        prepared_token_key(baseline, i) for i in range(baseline.count)
    ]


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
