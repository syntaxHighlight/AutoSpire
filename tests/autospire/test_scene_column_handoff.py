from collections import Counter
from collections.abc import Sequence
from dataclasses import replace
from weakref import ref

import numpy as np
import pytest

from autospire.mlx_model.inputs import (
    EntityRecord,
    EntityTokenPreparation,
    EntityVocabulary,
    ModelToken,
    PreparedEntityTokens,
    PreparedSceneColumns,
    PreparedTokenSource,
    SceneEntity,
    SceneRecords,
    TokenComponent,
    known,
    prepared_token_key,
    prepared_token_segments,
    split_prepared_tokens,
)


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
    from autospire.mlx_model.scene_entity_cache import _prepare_scene_misses

    host = HostPreparer(_vocabulary())
    host.reset_training_cache(100_000)
    first, fresh, second = _tokens()
    initial = (first, second)
    initial_keys = tuple(token.content_key() for token in initial)
    columns = _prepare_scene_misses(host, initial_keys, initial)
    _assert_equal(columns, host.encoder.prepare(initial))
    for index, key in enumerate(initial_keys):
        admitted = host.entity_columns(key)
        assert admitted is not None
        _assert_equal(admitted, host.encoder.prepare([initial[index]]))
    next_tokens = (second, fresh, first)
    next_columns = _prepare_scene_misses(host, tuple(token.content_key() for token in next_tokens), next_tokens)
    _assert_equal(next_columns, host.encoder.prepare(next_tokens))
    metrics = host.metrics()
    assert metrics["online_column_tokens_prepared"] == 3
    assert metrics["online_column_tokens_reused"] == 2
    assert metrics["online_column_tokens_cached"] == 3
    assert metrics["online_column_bytes_copied"] == columns.estimated_packed_bytes
    assert metrics["online_column_bytes_combined"] == next_columns.estimated_packed_bytes


def test_oversize_scene_columns_skip_handoff_copies() -> None:
    pytest.importorskip("mlx.core")
    from autospire.mlx_model.policy import HostPreparer
    from autospire.mlx_model.scene_entity_cache import _prepare_scene_misses

    host = HostPreparer(_vocabulary())
    host.reset_training_cache(1)
    tokens = _tokens()
    keys = tuple(token.content_key() for token in tokens)
    _assert_equal(_prepare_scene_misses(host, keys, tokens), host.encoder.prepare(tokens))
    metrics = host.metrics()
    assert metrics["online_column_tokens_prepared"] == len(tokens)
    assert metrics["online_column_tokens_cached"] == 0
    assert metrics["online_column_bytes_copied"] == 0
    assert metrics["resident_bytes"] == 0


def test_episode_handoff_prepares_only_scene_tokens_absent_from_online_columns() -> None:
    pytest.importorskip("mlx.core")
    from autospire.mlx_model.policy import HostPreparer
    from autospire.mlx_model.scene_entity_cache import _prepare_scene_misses

    def scene(hp: int) -> SceneRecords:
        return SceneRecords.from_observation({"player": {"hp": known(hp)}, "scene": {"type": "map"}})

    host = HostPreparer(_vocabulary())
    host.reset_training_cache(100_000)
    online = scene(30)
    online_tokens = online.tokens
    _prepare_scene_misses(host, tuple(token.content_key() for token in online_tokens), online_tokens)

    successor = scene(31)
    tokens = successor.tokens
    prepared = host.scene_from_tokens(successor, tokens, tuple(token.content_key() for token in tokens))
    _assert_equal(prepared, host.encoder.prepare(tokens))
    assert host.scene(successor) is prepared
    counts = host.metrics()
    assert counts["deferred_scene_tokens_prepared"] == 1
    assert counts["deferred_scene_tokens_reused"] == 1


def test_all_fresh_handoff_only_copies_the_batch_parts_that_can_remain_resident() -> None:
    pytest.importorskip("mlx.core")
    from autospire.mlx_model.policy import HostPreparer
    from autospire.mlx_model.scene_entity_cache import _prepare_scene_misses

    host = HostPreparer(_vocabulary())
    tokens = tuple(ModelToken(EntityRecord("player", {"hp": known(value)})) for value in range(10))
    keys = tuple(token.content_key() for token in tokens)
    one = host.encoder.prepare([tokens[0]]).estimated_packed_bytes
    capacity = sum(one + len(key) + 128 for key in keys[:2])
    host.reset_training_cache(capacity)
    columns = _prepare_scene_misses(host, keys, tokens)
    _assert_equal(columns, host.encoder.prepare(tokens))
    counts = host.metrics()
    assert counts["online_column_tokens_copied"] == counts["online_column_tokens_cached"] == 2
    assert counts.get("cache_evictions", 0) == 0
    assert counts["resident_bytes"] <= capacity


def _scene() -> SceneRecords:
    return SceneRecords.from_observation({"player": {"hp": known(30)}, "scene": {"type": "map"}})


def _source_scene(
    encoder: EntityTokenPreparation, scene: SceneRecords, positions: tuple[int, ...],
) -> tuple[SceneRecords, PreparedEntityTokens]:
    tokens = scene.tokens
    columns = encoder.prepare([tokens[position] for position in positions])
    sources = PreparedSceneColumns(columns.vocabulary_id, {
        position: PreparedTokenSource(columns, index) for index, position in enumerate(positions)
    })
    return replace(scene, prepared_columns=sources), columns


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


@pytest.mark.parametrize("capacity", [0, 1, 1 << 20])
@pytest.mark.parametrize("complete", [False, True])
def test_training_consumes_native_scene_columns_without_walking_covered_fields(
    monkeypatch: pytest.MonkeyPatch, capacity: int, complete: bool,
) -> None:
    mx = pytest.importorskip("mlx.core")
    from autospire.actions import ActionRoot, ActionSpace, CompleteAction
    from autospire.config import ModelConfig
    from autospire.mlx_model.policy import ScenePolicy
    from autospire.mlx_model.transitions import PolicyTrainingStep

    with mx.stream(mx.cpu):
        model = ScenePolicy(_vocabulary(), ModelConfig(16, 2, 2, 1, 1, 1, history_architecture="gru"))
        frozen = ScenePolicy(_vocabulary(), model.configuration)
        frozen.update(model.parameters())
        frozen.host = model.host
        host = model.host
        host.reset_training_cache(capacity)
        scene = _scene()
        positions = tuple(range(len(scene.entities))) if complete else (1,)
        source_scene, packed = _source_scene(host.encoder, scene, positions)
        packed_ref = ref(packed.records.present)
        expected = host.encoder.prepare(scene.tokens)
        covered = {scene.tokens[position].content_key() for position in positions}
        prepare, count_rows = host.encoder.prepare, host.encoder.count_rows

        def protect(tokens: Sequence[ModelToken]) -> None:
            assert covered.isdisjoint(token.content_key() for token in tokens)

        def checked_prepare(tokens: Sequence[ModelToken]) -> PreparedEntityTokens:
            protect(tokens)
            return prepare(tokens)

        def checked_count(tokens: Sequence[ModelToken]) -> int:
            protect(tokens)
            return count_rows(tokens)

        monkeypatch.setattr(host.encoder, "prepare", checked_prepare)
        monkeypatch.setattr(host.encoder, "count_rows", checked_count)
        action = CompleteAction("leave", scope="room")
        space = ActionSpace((ActionRoot(action=action), ActionRoot(action=CompleteAction("end_turn"))))
        step = PolicyTrainingStep.from_transition(source_scene, source_scene, space, action)
        work = host.prepare_work(step, include_difference=False)
        assert work.scene_rows == expected.record_count
        requests = (((step,), (0,), (True,), False),)
        plan = model.prepare_training_batch(requests)
        columns = plan.rows[0][0].scene
        _assert_equal(columns, expected)
        if complete:
            assert columns is packed
        current, _ = model.training_batch_losses(requests, plan=plan)[0]
        reference, _ = frozen.training_batch_losses(requests)[0]
        assert current[0] is not None and reference[0] is not None
        assert mx.array_equal(current[0], reference[0]).item()
        host.reset_training_cache(0)
        assert host.scene(source_scene).record_count == expected.record_count
        del source_scene, packed, plan, requests, step, columns
        assert packed_ref() is None


def test_online_cache_misses_prefer_available_native_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    mx = pytest.importorskip("mlx.core")
    from autospire.actions import ActionRoot, ActionSpace, CompleteAction
    from autospire.config import ModelConfig
    from autospire.mlx_model.policy import SampledAction, ScenePolicy
    from autospire.mlx_model.scene_entity_cache import SceneEntityCache

    with mx.stream(mx.cpu):
        model = ScenePolicy(_vocabulary(), ModelConfig(16, 2, 2, 1, 1, 1))
        cache = SceneEntityCache(1 << 20)
        scene = _scene()
        source_scene, packed = _source_scene(model.host.encoder, scene, (1,))
        native_key = scene.tokens[1].content_key()
        python_key = scene.tokens[0].content_key()
        prepare = model.host.encoder.prepare
        prepared_scene_keys: list[bytes] = []

        def checked_prepare(tokens: Sequence[ModelToken]) -> PreparedEntityTokens:
            for token in tokens:
                key = token.content_key()
                assert key != native_key
                if key == python_key:
                    prepared_scene_keys.append(key)
            return prepare(tokens)

        monkeypatch.setattr(model.host.encoder, "prepare", checked_prepare)
        first, second = CompleteAction("leave", scope="room"), CompleteAction("end_turn")
        space = ActionSpace((ActionRoot(action=first), ActionRoot(action=second)))
        # Put the Python-only view first to verify a later identical key can
        # supply native columns to the shared cache miss.
        readout = model.history.empty_history(model.compute_dtype)
        timings: Counter[str] = Counter()
        sampled: list[SampledAction] = []
        choices = (cache.prepare(model.host, scene, space), cache.prepare(model.host, source_scene, space))
        cache.sample(model, choices, (readout, readout), (1, 1),
                     on_sample=lambda _, result: sampled.append(result), timings=timings, started=0)
        assert sampled[0] == sampled[1]
        assert prepared_scene_keys == [python_key]
        assert cache.metrics()["encoded"] == len(scene.entities)
        cache.sample(model, (choices[1],), (readout,), (1,),
                     on_sample=lambda _, result: sampled.append(result), timings=timings, started=0)
        assert sampled[2] == sampled[1]
        assert prepared_scene_keys == [python_key]
        assert model.host.metrics()["online_column_tokens_native"] == packed.count


def test_online_native_keys_skip_python_projection_and_merge_with_roots_once(monkeypatch: pytest.MonkeyPatch) -> None:
    mx = pytest.importorskip("mlx.core")
    from autospire.actions import ActionRoot, ActionSpace, CompleteAction
    from autospire.config import ModelConfig
    from autospire.mlx_model.policy import ScenePolicy
    from autospire.mlx_model.scene_entity_cache import (
        KeyedSceneTokens,
        SceneEntityCache,
    )

    with mx.stream(mx.cpu):
        model = ScenePolicy(_vocabulary(), ModelConfig(16, 2, 2, 1, 1, 1))
        scene = _scene()
        packed = model.host.encoder.prepare((scene.tokens[1],))
        key = prepared_token_key(packed, 0)
        scene = replace(scene, prepared_columns=PreparedSceneColumns(packed.vocabulary_id, {
            1: PreparedTokenSource(packed, 0, key),
        }))
        feature = SceneRecords.feature

        def project(source: SceneRecords, entity: SceneEntity) -> ModelToken:
            assert source is not scene or entity is not scene.entities[1]
            return feature(source, entity)

        def double_copy(*args: object, **kwargs: object) -> None:
            raise AssertionError("host stitched native misses before the final encoder merge")

        def checked_batch_boundary(*args: object, **kwargs: object) -> None:
            raise AssertionError("online encoding rechecked columns already owned by its host preparer")

        monkeypatch.setattr(SceneRecords, "feature", project)
        monkeypatch.setattr(model.host.encoder, "_combine", double_copy)
        monkeypatch.setattr(model.encoder.preparation, "combine", checked_batch_boundary)
        monkeypatch.setattr(model.encoder, "prepare_batch", checked_batch_boundary)
        space = ActionSpace((ActionRoot(action=CompleteAction("leave", scope="room")),
                             ActionRoot(action=CompleteAction("end_turn"))))
        cache = SceneEntityCache(1 << 20)
        prepared = cache.prepare(model.host, scene, space)
        assert isinstance(prepared.scene_tokens, KeyedSceneTokens)
        assert prepared.scene_tokens.tokens[1] is None and prepared.scene_tokens.keys[1] == key
        readout = model.history.empty_history(model.compute_dtype)
        cache.sample(model, (prepared,), (readout,), (1,), on_sample=lambda *_: None, timings=Counter(), started=0)
        assert cache.metrics()["encoded"] == len(scene.entities)
        assert model.host.metrics()["online_column_tokens_native"] == 1


@pytest.mark.parametrize("full_slice", [False, True])
def test_host_cache_does_not_keep_native_assets_after_scene_consumers_release(full_slice: bool) -> None:
    pytest.importorskip("mlx.core")
    from autospire.actions import ActionRoot, ActionSpace, CompleteAction
    from autospire.mlx_model.policy import HostPreparer
    from autospire.mlx_model.transitions import PolicyTrainingStep

    host = HostPreparer(_vocabulary())
    host.reset_training_cache(1 << 20)
    base = _scene()
    positions = tuple(range(len(base.entities))) if full_slice else (1,)
    packed = host.encoder.prepare([ModelToken(), *(base.tokens[position] for position in positions), ModelToken()])
    source = replace(base, prepared_columns=PreparedSceneColumns(packed.vocabulary_id, {
        position: PreparedTokenSource(packed, index) for index, position in enumerate(positions, start=1)
    }))
    packed_ref, scene_ref = ref(packed.records.present), ref(source)
    action = CompleteAction("leave", scope="room")
    root = ActionRoot(action=action)
    space = ActionSpace((root, ActionRoot(action=CompleteAction("end_turn"))))
    step = PolicyTrainingStep.from_transition(source, source, space, action)
    host.suffix(source, (), root.prefix)
    prepared = host.step(step, include_difference=False)
    again = host.step(step, include_difference=False)
    assert prepared.action is not None and again.action is not None
    assert prepared.action.root_tokens is again.action.root_tokens
    assert again.scene.record_count == prepared.scene.record_count
    if full_slice:
        assert np.shares_memory(prepared.scene.records.present, packed.records.present)
    del source, packed, step, prepared, again
    assert host.metrics()["resident_entries"] >= 3
    assert packed_ref() is None and scene_ref() is None


def test_scene_columns_with_a_foreign_vocabulary_fail_before_online_keys() -> None:
    pytest.importorskip("mlx.core")
    from autospire.actions import ActionRoot, ActionSpace, CompleteAction
    from autospire.mlx_model.policy import HostPreparer
    from autospire.mlx_model.scene_entity_cache import SceneEntityCache

    host = HostPreparer(_vocabulary())
    foreign = EntityTokenPreparation(EntityVocabulary.from_catalog({
        "definitions": [], "accepted_tag_vocabulary": [],
    }, "b" * 64))
    scene, _ = _source_scene(foreign, _scene(), (1,))
    with pytest.raises(ValueError, match="different vocabulary"):
        host.scene(scene)
    space = ActionSpace((ActionRoot(action=CompleteAction("end_turn")),))
    with pytest.raises(ValueError, match="different vocabulary"):
        SceneEntityCache(1 << 20).prepare(host, scene, space)
