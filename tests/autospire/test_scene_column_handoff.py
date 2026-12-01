from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING
from weakref import ref

import numpy as np
import pytest

from autospire.mlx_model.inputs import (
    EntityRecord,
    EntityTokenPreparation,
    EntityVocabulary,
    KeyedSceneTokens,
    ModelToken,
    PreparedEntityGroups,
    PreparedEntityTokens,
    PreparedTokenSource,
    SceneEntity,
    SceneRecords,
    TokenComponent,
    known,
    prepared_token_key,
    prepared_token_segments,
    split_prepared_tokens,
)

if TYPE_CHECKING:
    from autospire.mlx_model.policy import HostPreparer


def _vocabulary() -> EntityVocabulary:
    return EntityVocabulary.from_catalog({
        "definitions": [
            {"id": "CARD.A", "accepted_tags": known(["draw", "retain"])},
            {"id": "CARD.B", "accepted_tags": known(["retain"])},
        ],
        "accepted_tag_vocabulary": ["draw", "retain"],
    }, "a" * 64)


def _tokens() -> tuple[ModelToken, ...]:
    first = EntityRecord("card", {"definition": known("CARD.A"), "cost": known(-0.0)})
    second = EntityRecord("card", {"definition": known("CARD.B"), "cost": known(0.0)})
    return (
        ModelToken(components=(TokenComponent(first, "source"), TokenComponent(second, "target"))),
        ModelToken(),
        ModelToken(second),
    )


def _assert_equal(actual: PreparedEntityTokens, expected: PreparedEntityTokens) -> None:
    assert actual.vocabulary_id == expected.vocabulary_id
    assert actual.count == expected.count and actual.record_count == expected.record_count
    arrays = [(actual.records.present, expected.records.present),
              *zip(actual.records.columns, expected.records.columns, strict=True),
              (actual.field_owners, expected.field_owners), (actual.field_counts, expected.field_counts),
              (actual.tag_rows, expected.tag_rows), (actual.tag_components, expected.tag_components),
              (actual.tag_counts, expected.tag_counts),
              (actual.tagged_token_positions, expected.tagged_token_positions)]
    for left, right in arrays:
        assert left.shape == right.shape and left.dtype == right.dtype
        assert left.tobytes() == right.tobytes()
        assert not left.flags.writeable


def _prepare_online_misses(host: HostPreparer, keys: Sequence[bytes], tokens: Sequence[ModelToken]) -> PreparedEntityTokens:
    segments = host.scene_segments(keys, tokens, context="online_column")
    combined = host.encoder._combine(segments)
    assert combined is not None
    return combined.tokens


def test_split_and_combine_keep_empty_owners_order_and_component_tags() -> None:
    encoder = EntityTokenPreparation(_vocabulary())
    tokens = _tokens()
    pieces = dict(split_prepared_tokens(encoder.prepare(tokens)))
    positions = [2, 1, 0, 2]
    combined = encoder.combine([pieces[index] for index in positions])
    assert combined is not None
    _assert_equal(combined.tokens, encoder.prepare([tokens[index] for index in positions]))
    assert list(split_prepared_tokens(encoder.prepare([]))) == []


def test_split_prepared_tokens_accounts_storage_before_owning_fragments() -> None:
    encoder = EntityTokenPreparation(_vocabulary())
    tokens = _tokens()
    batch = encoder.prepare(tokens)
    expected_sizes = {index: encoder.prepare([token]).estimated_packed_bytes for index, token in enumerate(tokens)}
    measured_sizes: dict[int, int] = {}

    def include(index: int, size: int) -> bool:
        measured_sizes[index] = size
        return index != 1

    fragments = list(split_prepared_tokens(batch, include=include))
    assert measured_sizes == expected_sizes
    assert [index for index, _ in fragments] == [0, 2]
    for index, fragment in fragments:
        _assert_equal(fragment, encoder.prepare([tokens[index]]))
        assert fragment.estimated_packed_bytes == expected_sizes[index]
        for array in (*fragment.records.columns, fragment.records.present, fragment.field_owners,
                      fragment.field_counts, fragment.tag_rows, fragment.tag_components,
                      fragment.tag_counts, fragment.tagged_token_positions):
            assert array.base is None


def test_online_scene_miss_columns_are_reused_in_new_order_and_with_a_fresh_token() -> None:
    pytest.importorskip("mlx.core")
    from autospire.mlx_model.policy import HostPreparer

    host = HostPreparer(_vocabulary())
    host.reset_training_cache(100_000)
    first, fresh, second = _tokens()
    initial = (first, second)
    initial_keys = tuple(token.content_key() for token in initial)
    columns = _prepare_online_misses(host, initial_keys, initial)
    _assert_equal(columns, host.encoder.prepare(initial))
    for index, key in enumerate(initial_keys):
        admitted = host.entity_columns(key)
        assert admitted is not None
        _assert_equal(admitted, host.encoder.prepare([initial[index]]))
    next_tokens = (second, fresh, first)
    next_columns = _prepare_online_misses(host, tuple(token.content_key() for token in next_tokens), next_tokens)
    _assert_equal(next_columns, host.encoder.prepare(next_tokens))
    metrics = host.metrics()
    assert metrics["online_column_tokens_prepared"] == 3
    assert metrics["online_column_tokens_reused"] == 2
    assert metrics["online_column_tokens_cached"] == 3
    assert metrics["online_column_bytes_copied"] == columns.estimated_packed_bytes


def test_oversize_scene_columns_skip_handoff_copies() -> None:
    pytest.importorskip("mlx.core")
    from autospire.mlx_model.policy import HostPreparer

    host = HostPreparer(_vocabulary())
    host.reset_training_cache(1)
    tokens = _tokens()
    keys = tuple(token.content_key() for token in tokens)
    _assert_equal(_prepare_online_misses(host, keys, tokens), host.encoder.prepare(tokens))
    metrics = host.metrics()
    assert metrics["online_column_tokens_prepared"] == len(tokens)
    assert metrics["online_column_tokens_cached"] == 0
    assert metrics["online_column_bytes_copied"] == 0
    assert metrics["resident_bytes"] == 0


def test_episode_handoff_prepares_only_scene_tokens_absent_from_online_columns() -> None:
    pytest.importorskip("mlx.core")
    from autospire.mlx_model.policy import HostPreparer

    def scene(hp: int) -> SceneRecords:
        return SceneRecords.from_observation({"player": {"hp": known(hp)}, "scene": {"type": "map"}})

    host = HostPreparer(_vocabulary())
    host.reset_training_cache(100_000)
    online = scene(30)
    online_tokens = online.tokens
    _prepare_online_misses(host, tuple(token.content_key() for token in online_tokens), online_tokens)

    successor = scene(31)
    prepared = host.scene(successor)
    _assert_equal(prepared, host.encoder.prepare(successor.tokens))
    assert host.scene(successor) is prepared
    counts = host.metrics()
    assert counts["deferred_scene_tokens_prepared"] == 1
    assert counts["deferred_scene_tokens_reused"] == 1


def test_all_fresh_handoff_only_copies_the_batch_parts_that_can_remain_resident() -> None:
    pytest.importorskip("mlx.core")
    from autospire.mlx_model.policy import HostPreparer

    host = HostPreparer(_vocabulary())
    tokens = tuple(ModelToken(EntityRecord("player", {"hp": known(value)})) for value in range(10))
    keys = tuple(token.content_key() for token in tokens)
    one = host.encoder.prepare([tokens[0]]).estimated_packed_bytes
    capacity = sum(one + len(key) + 128 for key in keys[:2])
    host.reset_training_cache(capacity)
    columns = _prepare_online_misses(host, keys, tokens)
    _assert_equal(columns, host.encoder.prepare(tokens))
    counts = host.metrics()
    assert counts["online_column_tokens_copied"] == counts["online_column_tokens_cached"] == 2
    assert counts.get("cache_evictions", 0) == 0
    assert counts["resident_bytes"] <= capacity


def _typed_map_scene(hp: int = 30) -> SceneRecords:
    position = {"row": 2, "col": 1}
    return SceneRecords.from_observation({
        "player": {"hp": known(hp)}, "scene": {"type": "map", "map": known({
            "layout": {"act": 1, "nodes": [{"position": position, "kind": known("Boss"), "children": []}]},
            "visited": known([position]),
        })},
    }, map_columns=(b"a" * 32, frozenset({0})))


@pytest.mark.parametrize("keep_host_columns", [True, False])
def test_training_and_online_consume_the_same_typed_scene_fragments(
    monkeypatch: pytest.MonkeyPatch, keep_host_columns: bool,
) -> None:
    mx = pytest.importorskip("mlx.core")
    from autospire.actions import ActionRoot, ActionSpace, CompleteAction
    from autospire.config import ModelConfig
    from autospire.mlx_model.policy import ScenePolicy
    from autospire.mlx_model.scene_entity_cache import SceneEntityCache
    from autospire.mlx_model.transitions import PolicyTrainingStep

    with mx.stream(mx.cpu):
        model = ScenePolicy(_vocabulary(), ModelConfig(16, 2, 2, 1, 1, 1, history_architecture="gru"))
        host = model.host
        host.reset_training_cache(1 << 20)
        host.scene(_typed_map_scene())
        successor = _typed_map_scene(31)
        expected = host.encoder.prepare(successor.tokens)
        feature = SceneRecords.feature
        prepare = host.encoder.prepare

        def checked_feature(scene: SceneRecords, entity: SceneEntity) -> ModelToken:
            assert entity.record.kind != "map_node"
            return feature(scene, entity)

        def checked_prepare(tokens: Sequence[ModelToken]) -> PreparedEntityTokens:
            assert all(part.record.kind != "map_node" for token in tokens for part in token.components)
            return prepare(tokens)

        monkeypatch.setattr(SceneRecords, "feature", checked_feature)
        monkeypatch.setattr(host.encoder, "prepare", checked_prepare)
        first, second = CompleteAction("leave", scope="room"), CompleteAction("end_turn")
        space = ActionSpace((ActionRoot(action=first), ActionRoot(action=second)))
        cache = SceneEntityCache(1 << 20)
        prepared = cache.prepare(host, successor, space)
        readout = model.history.empty_history(model.compute_dtype)
        cache.sample(model, (prepared,), (readout,), (1,), on_sample=lambda *_: None, timings=Counter(), started=0)
        host.remember_roots(prepared)
        assert cache.metrics()["encoded"] == len(successor.entities)
        assert host.metrics()["online_column_tokens_reused"] == len(successor.entities) - 1
        if not keep_host_columns:
            host.reset_training_cache(1 << 20)
            assert host.metrics()["resident_entries"] == 0
            monkeypatch.setattr(SceneRecords, "feature", feature)
            monkeypatch.setattr(host.encoder, "prepare", prepare)

        def unexpected_scene_projection(*args: object, **kwargs: object) -> ModelToken:
            raise AssertionError("training should use the scene keys carried by the step")

        monkeypatch.setattr(SceneRecords, "keyed_features", unexpected_scene_projection)
        if keep_host_columns:
            monkeypatch.setattr(SceneRecords, "feature", unexpected_scene_projection)
        assert isinstance(prepared.scene_tokens, KeyedSceneTokens)
        step = PolicyTrainingStep.from_transition(
            successor, successor, space, first, scene_keys=prepared.scene_tokens.keys,
        )
        work = host.prepare_work(step, include_difference=False)
        assert work.scene_rows == expected.record_count
        monkeypatch.setattr(SceneRecords, "feature", unexpected_scene_projection)

        def unexpected_scene_pack(*args: object, **kwargs: object) -> None:
            raise AssertionError("training assembled scene columns before assembling its batch")

        combined: list[PreparedEntityTokens] = []
        combine = model.encoder.preparation._combine

        def capture_pack(parts: Sequence[PreparedEntityTokens]) -> PreparedEntityGroups | None:
            packed = combine(parts)
            if packed is not None:
                combined.append(packed.tokens)
            return packed

        monkeypatch.setattr(host.encoder, "_combine", unexpected_scene_pack)
        monkeypatch.setattr(model.encoder.preparation, "_combine", capture_pack)
        requests = (((step,), (0,), (True,), False),)
        plan = model.prepare_training_batch(requests)
        assert plan.rows[0][0].scene == expected.count
        packed, = combined
        for index in range(expected.count):
            assert prepared_token_key(packed, index) == prepared_token_key(expected, index)
        counts = host.metrics()
        assert counts["training_scene_keys_reused"] == 1
        if keep_host_columns:
            assert counts["deferred_scene_tokens_reused"] >= len(successor.entities)
            assert counts["training_scene_field_rows_first_pack_avoided"] == expected.record_count
        else:
            assert counts["deferred_scene_tokens_prepared"] == len(successor.entities)
        policy, _ = model.training_batch_losses(requests, plan=plan)[0]
        monkeypatch.undo()
        host.reset_training_cache(0)
        reference_requests = (((replace(step, scene_keys=None),), (0,), (True,), False),)
        reference, _ = model.training_batch_losses(reference_requests)[0]
        assert policy[0] is not None and reference[0] is not None
        assert mx.array_equal(policy[0], reference[0]).item()


def test_single_scene_pack_preserves_mixed_training_losses_and_gradients() -> None:
    mx = pytest.importorskip("mlx.core")
    from mlx import nn
    from mlx.utils import tree_flatten

    from autospire.actions import ActionRoot, ActionSpace, CompleteAction
    from autospire.config import ModelConfig
    from autospire.mlx_model.policy import ScenePolicy, TrainingBatchPlan
    from autospire.mlx_model.transitions import PolicyTrainingStep

    with mx.stream(mx.cpu):
        model = ScenePolicy(_vocabulary(), ModelConfig(16, 2, 2, 1, 1, 1, history_architecture="gru"))
        before, after = _typed_map_scene(), _typed_map_scene(31)
        first, second = CompleteAction("leave", scope="room"), CompleteAction("end_turn")
        space = ActionSpace((ActionRoot(action=first), ActionRoot(action=second)))
        steps = (PolicyTrainingStep.from_transition(before, after, space, first),
                 PolicyTrainingStep.from_transition(after, before, space, second))
        requests = ((steps, (0, 1), (True, False), True), (steps, (1,), (True,), False))
        model.host.reset_training_cache(1 << 20)
        model.host.scene(before)
        model.host.scene(after)
        packed_scenes = model.prepare_training_batch(requests)
        model.host.reset_training_cache(1 << 20)
        model.host.training_scene_segments(before)
        fragments = model.prepare_training_batch(requests)
        assert model.host.metrics()["training_scene_field_rows_first_pack_avoided"] > 0
        assert fragments.entities is not None and packed_scenes.entities is not None
        assert fragments.entities.group_counts == packed_scenes.entities.group_counts
        assert fragments.geometry.work == packed_scenes.geometry.work
        for actual, expected in zip(fragments.geometry.packs, packed_scenes.geometry.packs, strict=True):
            assert actual.indices == expected.indices
            np.testing.assert_array_equal(actual.layout.offsets, expected.layout.offsets)
            np.testing.assert_array_equal(actual.layout.bias_offsets, expected.layout.bias_offsets)

        def losses(bound: ScenePolicy, plan: TrainingBatchPlan) -> list[mx.array]:
            (actor_policy, actor_difference), (reference_policy, reference_difference) = bound.training_batch_losses(
                requests, plan=plan,
            )
            assert actor_policy[0] is not None and actor_policy[1] is None
            assert actor_difference[0] is not None and actor_difference[1] is not None
            assert reference_policy[0] is not None and reference_difference[0] is None
            return [actor_policy[0], actor_difference[0], actor_difference[1], reference_policy[0]]

        for actual, expected in zip(losses(model, fragments), losses(model, packed_scenes), strict=True):
            assert mx.array_equal(actual, expected).item()

        def objective(bound: ScenePolicy, plan: TrainingBatchPlan) -> mx.array:
            return mx.sum(mx.stack(losses(bound, plan)))

        _, actual = nn.value_and_grad(model, lambda bound: objective(bound, fragments))(model)
        _, expected = nn.value_and_grad(model, lambda bound: objective(bound, packed_scenes))(model)
        for (name, gradient), (_, reference) in zip(tree_flatten(actual), tree_flatten(expected), strict=True):
            assert mx.array_equal(gradient, reference).item(), name


def test_source_segments_share_columns_and_rebase_tags_only_as_needed() -> None:
    encoder = EntityTokenPreparation(_vocabulary())
    tokens = _tokens()
    packed = encoder.prepare(tokens)
    sources = [PreparedTokenSource(packed, index) for index in range(len(tokens))]
    assert prepared_token_segments(sources)[0] is packed
    assert [source.record_count for source in sources] == [encoder.count_rows([token]) for token in tokens]
    shifted, = prepared_token_segments(sources[1:])
    _assert_equal(shifted, encoder.prepare(tokens[1:]))
    assert np.shares_memory(shifted.records.present, packed.records.present)
    assert all(np.shares_memory(column, expected) for column, expected in
               zip(shifted.records.columns, packed.records.columns, strict=True))
    assert np.shares_memory(shifted.tag_rows, packed.tag_rows)
    assert not np.shares_memory(shifted.tag_components, packed.tag_components)


def test_numeric_token_keys_cover_columns_and_ignore_batch_positions() -> None:
    encoder = EntityTokenPreparation(_vocabulary())
    tokens = _tokens()
    packed = encoder.prepare(tokens)
    reordered = encoder.prepare((tokens[2], tokens[0], tokens[1]))
    for index, token in enumerate(tokens):
        key = prepared_token_key(packed, index)
        assert key == prepared_token_key(encoder.prepare([token]), 0)
        assert key == prepared_token_key(reordered, (index + 1) % len(tokens))
        assert key != token.content_key()
    assert len({prepared_token_key(packed, index) for index in range(packed.count)}) == packed.count
    assert prepared_token_key(replace(packed, vocabulary_id="foreign"), 0) != prepared_token_key(packed, 0)


def test_host_columns_do_not_keep_public_assets_after_scene_release() -> None:
    pytest.importorskip("mlx.core")
    from autospire.mlx_model.policy import HostPreparer
    from autospire.typed_publication import PublicColumnBlock

    host = HostPreparer(_vocabulary())
    host.reset_training_cache(1 << 20)
    positions = np.asarray([2], dtype=np.int32)
    positions.setflags(write=False)
    asset = PublicColumnBlock("map_layout", b"a" * 32, {"row": positions})
    scene = replace(_typed_map_scene(), public_columns=(asset,))
    columns = host.scene(scene)
    asset_ref, scene_ref = ref(positions), ref(scene)
    del positions, asset, scene
    assert host.metrics()["resident_entries"] > 0
    assert columns.count and asset_ref() is None and scene_ref() is None
