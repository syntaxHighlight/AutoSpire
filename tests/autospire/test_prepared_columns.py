import numpy as np
import pytest

from autospire.actions import ActionRoot, ActionSpace, CompleteAction
from autospire.mlx_model.inputs import (
    EntityRecord,
    EntityVocabulary,
    ModelToken,
    SceneRecords,
    TokenComponent,
    known,
)


def _vocabulary() -> EntityVocabulary:
    return EntityVocabulary.from_catalog({"definitions": [], "accepted_tag_vocabulary": []}, "a" * 64)


def test_content_key_uses_projected_fields_and_preserves_values_and_roles() -> None:
    record = EntityRecord("card", {"key": "one", "cost": known(-0.0), "values": [False, None], "group": 0})
    equivalent = EntityRecord("card", {"values": [False, None], "cost": known(-0.0), "key": "two", "group": 4})
    rows = [
        ModelToken(EntityRecord("card", {"cost": known(0.0), "values": [False, None]})),
        ModelToken(EntityRecord("card", {"values": [False, None]})),
        ModelToken(EntityRecord("card", {"cost": known(-0.0), "values": [None, False]})),
        ModelToken(EntityRecord("card", {"cost": known(-0.0), "values": [0, None]})),
        ModelToken(components=(TokenComponent(record, "source"),)),
        ModelToken(components=(TokenComponent(record, "target"),)),
    ]
    key = ModelToken(record).content_key()
    assert key == ModelToken(equivalent).content_key()
    assert len({key, *(row.content_key() for row in rows)}) == len(rows) + 1
    assert record.fields["key"] == "one" and record.fields["group"] == 0


def test_scene_cache_carries_normalized_tokens_with_reusable_keys() -> None:
    pytest.importorskip("mlx.core")
    from autospire.mlx_model.policy import HostPreparer
    from autospire.mlx_model.scene_entity_cache import (
        KeyedSceneTokens,
        SceneEntityCache,
    )

    def scene(key: str, position: int) -> SceneRecords:
        return SceneRecords.from_observation({
            "player": {"hp": known(30)},
            "scene": {"type": "combat", "battle": known({
                "enemies": [{"key": key, "position": position, "hp": known(10)}],
            })},
        })

    first = scene("one", 1)
    second = scene("two", 2)
    assert first.entity("one").record.fields["position"] == 1
    assert second.entity("two").record.fields["position"] == 2
    cache = SceneEntityCache(4096)
    host = HostPreparer(_vocabulary())
    space = ActionSpace([ActionRoot(action=CompleteAction("end_turn"))])
    left = cache.prepare(host, first, space).scene_tokens
    right = cache.prepare(host, second, space).scene_tokens
    assert isinstance(left, KeyedSceneTokens) and isinstance(right, KeyedSceneTokens)
    assert left.keys == right.keys
    assert left.tokens == first.tokens and right.tokens == second.tokens


def test_batch_plan_compacts_only_after_combining_and_preserves_exact_first_rows() -> None:
    mx = pytest.importorskip("mlx.core")
    from autospire.mlx_model.embedding import EntityTokenEncoder
    from autospire.mlx_model.inputs import PreparedRecordColumns

    negative = ModelToken(EntityRecord("card", {"cost": known(-0.0)}))
    positive = ModelToken(EntityRecord("card", {"cost": known(0.0)}))
    missing = ModelToken(EntityRecord("card", {}))
    with mx.stream(mx.cpu):
        encoder = EntityTokenEncoder(_vocabulary(), 8, "bfloat16")
        first = encoder.prepare([negative] * 64 + [ModelToken()])
        empty = encoder.prepare([])
        last = encoder.prepare([positive] * 64 + [missing] * 2)
        assert encoder.prepare_batch(first).compact is None
        assert encoder.prepare_batch(last).compact is None
        groups = encoder.prepare_combined_batches([first, empty, last])
        assert groups is not None
        assert groups.group_counts == (65, 0, 66)
        batch = groups.batch
        compact = batch.compact
        assert isinstance(compact, PreparedRecordColumns)
        assert compact.columns[7].view(np.uint32).tolist() == [0, 0x80000000, 0]
        assert compact.present[:, 7].tolist() == [False, True, True]
        assert batch.owner_recipes is not None
        assert batch.owner_recipes.tolist() == [0] * 64 + [1] + [2] * 64 + [3, 3]
        assert batch.field_counts.tolist() == [2.0, 1.0, 2.0, 1.0]
        chunk, = batch.chunks
        assert chunk.compact_rows is not None
        assert chunk.compact_rows.tolist() == [0, 1, 0, 2, 0]
        assert chunk.owners.tolist() == [0, 0, 2, 2, 3]
        routes = (batch.owner_recipes, batch.field_counts, chunk.compact_rows, chunk.owners)
        for array in routes:
            assert not array.flags.writeable
        combined = encoder.preparation.combine([first, empty, last])
        assert combined is not None
        distinct = combined.tokens.records.distinct_rows(limit=3)
        assert distinct is not None
        assert distinct[1].tolist() == [0, 1] * 64 + [0, 2] * 64 + [0, 0]
        fp32 = EntityTokenEncoder(_vocabulary(), 8)
        assert fp32.prepare_batch(combined.tokens).compact is None


def test_gather_plan_preselects_present_fields_in_field_then_row_order() -> None:
    mx = pytest.importorskip("mlx.core")
    from autospire.mlx_model.embedding import EntityTokenEncoder, _GatherProjection

    with mx.stream(mx.cpu):
        encoder = EntityTokenEncoder(_vocabulary(), 8, field_projection="gather")
        prepared = encoder.prepare([ModelToken(EntityRecord("card", {"cost": -0.0, "values": [True, 2]}))])
        plan = encoder.prepare_batch(prepared)
    assert plan.compact is None
    chunk, = plan.chunks
    projection = chunk.projection
    assert isinstance(projection, _GatherProjection)
    expected_fields: list[int] = []
    expected_records: list[int] = []
    expected_columns = dict(projection.columns)
    for field, column in enumerate(prepared.records.columns):
        rows = np.flatnonzero(prepared.records.present[:, field])
        if not len(rows):
            assert field not in expected_columns
            continue
        values = expected_columns[field]
        expected_fields.extend([field] * len(rows))
        expected_records.extend(rows.tolist())
        np.testing.assert_array_equal(values.view(np.uint32), column[rows].view(np.uint32))
        assert not values.flags.writeable
    assert projection.field_ids.tolist() == expected_fields
    assert projection.record_ids.tolist() == expected_records
    assert not projection.field_ids.flags.writeable and not projection.record_ids.flags.writeable


def test_prepared_groups_use_current_weights_without_preparing_again(monkeypatch: pytest.MonkeyPatch) -> None:
    mx = pytest.importorskip("mlx.core")
    from autospire.mlx_model.embedding import EntityTokenEncoder

    def unexpected_prepare(*args: object) -> None:
        pytest.fail("numeric consumption prepared the CPU batch again")

    with mx.stream(mx.cpu):
        encoder = EntityTokenEncoder(_vocabulary(), 8)
        columns = encoder.prepare([ModelToken(EntityRecord("card", {"cost": 2}))])
        empty = encoder.prepare([])
        plan = encoder.prepare_combined_batches([columns, empty])
        assert plan is not None
        monkeypatch.setattr(EntityTokenEncoder, "prepare_batch", unexpected_prepare)
        first, empty_values = encoder.encode_prepared_groups(plan)
        assert empty_values.shape == (0, 8)
        mx.eval(first)
        encoder.fields.projection.bias = encoder.fields.projection.bias + 2
        second, _ = encoder.encode_prepared_groups(plan)
        assert not mx.array_equal(first, second).item()


def test_raw_prepared_batches_still_reject_foreign_vocabulary() -> None:
    mx = pytest.importorskip("mlx.core")
    from autospire.mlx_model.embedding import EntityTokenEncoder
    from autospire.mlx_model.inputs import EntityTokenPreparation, ModelInputError

    foreign = EntityTokenPreparation(EntityVocabulary.from_catalog({
        "definitions": [], "accepted_tag_vocabulary": [],
    }, "b" * 64)).prepare([ModelToken()])
    with mx.stream(mx.cpu):
        encoder = EntityTokenEncoder(_vocabulary(), 8)
        local = encoder.prepare([ModelToken()])
        with pytest.raises(ModelInputError, match="different vocabulary"):
            encoder.prepare_batch(foreign)
        with pytest.raises(ModelInputError, match="different vocabulary"):
            encoder.encode_prepared(foreign)
        with pytest.raises(ModelInputError, match="different vocabulary"):
            encoder.prepare_combined_batches([local, foreign])
