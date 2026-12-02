from dataclasses import replace
from math import asinh

import numpy as np
import pytest

from autospire.actions import ActionRoot, ActionSpace, ActionToken, CompleteAction
from autospire.config import FieldProjection, ModelConfig
from autospire.json_types import JSONObject
from autospire.mlx_model.inputs import (
    EntityAddress,
    EntityRecord,
    EntityTokenPreparation,
    EntityVocabulary,
    ModelInputError,
    ModelToken,
    PreparedRecordColumns,
    PreparedTokenSource,
    SceneRecords,
    TokenComponent,
    action_feature,
    known,
)
from autospire.mlx_model.transitions import (
    CollectionChange,
    CombatLabelCoverage,
    PolicyTrainingStep,
    transition_records,
)
from autospire.publication import ArchiveContinuity


def test_swift_field_layout_prefers_exact_paths_and_retains_signed_zero() -> None:
    vocabulary = EntityVocabulary.from_json({
        "fields": [
            {"kind": "", "path": ["[]"]},
            {"kind": "", "path": ["effects"]},
            {"kind": "", "path": ["amount"]},
            {"kind": "card", "path": []},
            {"kind": "card", "path": ["effects", "value", "0", "amount"]},
        ],
        "categories": [], "definitions": [], "mechanismTagNames": [], "tagIDsByDefinition": {},
    })
    preparer = EntityTokenPreparation(vocabulary)
    token = ModelToken(EntityRecord("card", {
        "effects": known([
            {"amount": known({"kind": "decimal", "value": "-0"})},
            {"amount": 3},
        ]),
    }))
    records = preparer.prepare([token]).records
    assert records.columns[0].tolist() == [4, 2, 0, 0, 1, 5, 1, 3]
    assert records.columns[2].tolist() == [0, 0, 2, 2, 2, 2, 2, 2]
    np.testing.assert_array_equal(records.columns[3], np.float32([0, 0, 0, 0, 0, 0, asinh(1), asinh(1)]))
    assert np.signbit(records.columns[7][5])
    assert records.present[5, 7]
    assert not records.present[0, 7]


def test_distinct_field_rows_preserve_first_occurrence_and_exact_bits() -> None:
    numbers = np.array([1.0, -0.0, 0.0, -0.0, 1.0, 0.0], dtype=np.float32)
    present = np.array([[True], [True], [True], [True], [True], [False]])
    rows = PreparedRecordColumns((numbers,), present)
    assert rows.distinct_rows(3) is None
    compact = rows.distinct_rows(4)
    assert compact is not None
    representatives, inverse = compact
    assert inverse.tolist() == [0, 1, 2, 1, 0, 3]
    np.testing.assert_array_equal(representatives.columns[0][inverse].view(np.uint32), numbers.view(np.uint32))
    np.testing.assert_array_equal(representatives.present[inverse], present)


def test_field_projection_is_part_of_model_configuration() -> None:
    dense = ModelConfig(16, 2, 3, 1, "A | A")
    assert "fieldProjection" not in dense.to_json()
    gather = ModelConfig.from_json({**dense.to_json(), "fieldProjection": "gather"})
    assert gather.field_projection == "gather"
    assert ModelConfig.from_json(gather.to_json()) == gather
    with pytest.raises(ValueError, match="fieldProjection"):
        ModelConfig.from_json({**dense.to_json(), "fieldProjection": "auto"})


def _vocabulary() -> EntityVocabulary:
    return EntityVocabulary.from_catalog({
        "definitions": [
            {"id": "CARD.A", "accepted_tags": known(["draw", "draw", "retain"])},
            {"id": "CARD.B", "accepted_tags": known([])},
        ],
        "accepted_tag_vocabulary": ["retain", "draw"],
    }, "a" * 64)


def test_host_combination_rebases_fields_and_component_tags_across_empty_groups() -> None:
    preparer = EntityTokenPreparation(_vocabulary())
    card = EntityRecord("card", {"description": {"definition": known("CARD.A")}})
    pair = ModelToken(components=(TokenComponent(card, "source"), TokenComponent(card, "target")))
    single = ModelToken(card)
    first = preparer.prepare([pair])
    empty = preparer.prepare([])
    last = preparer.prepare([single])
    combined = preparer.combine([first, empty, last])
    assert combined is not None
    assert combined.group_counts == (1, 0, 1)
    assert combined.tokens.field_owners.tolist() == [0] * first.record_count + [1] * last.record_count
    assert combined.tokens.tag_components.tolist() == [0, 0, 1, 1, 2, 2]
    assert combined.tokens.tag_rows.tolist() == [1, 2, 1, 2, 1, 2]
    assert combined.tokens.tagged_token_positions.tolist() == [0, 0, 1]
    assert not combined.tokens.records.present.flags.writeable


def test_candidate_columns_match_individual_action_features_in_candidate_order() -> None:
    preparer = EntityTokenPreparation(_vocabulary())
    scene = SceneRecords.from_observation({
        "player": {"combat": known({"hand": [
            {"key": "a", "description": {"definition": known("CARD.A"), "cost": known(-0.0)}},
            {"key": "b", "description": {"definition": known("CARD.B")}},
        ]})},
        "scene": {
            "type": "crystal_sphere",
            "cells": [{"x": 2, "y": 3, "revealed": False}],
            "map": known({"layout": {"nodes": [{"position": {"row": 1, "col": 2}}]}}),
        },
    })
    source = ActionToken("object", role="source", key="a")
    target = ActionToken("object", role="target", key="a")
    operation = ActionToken("operation", operation="use")
    map_node = ActionToken("map_position", row=1, col=2)
    cell = ActionToken("crystal_cell", x=2, y=3)
    candidates = [
        target, operation, source, map_node, source, cell, ActionToken("object", role="source", key="b"),
        ActionToken("object", role="selected_card", key="a"), target, map_node, operation,
    ]
    scene_columns = preparer.prepare(scene.tokens)

    def source(position: int) -> PreparedTokenSource | None:
        return PreparedTokenSource(scene_columns, position) if scene.entities[position].native_reference != "b" else None

    for tokens in (candidates, candidates[::-1], candidates[:4], candidates[:1], []):
        features = [action_feature(token, scene) for token in tokens]
        expected = preparer.prepare([feature.token for feature in features])
        for scene_source in (None, source):
            actual, scene_positions = preparer.prepare_actions(tokens, scene, scene_source=scene_source)

            assert scene_positions == tuple(feature.scene_position for feature in features)
            assert actual.vocabulary_id == expected.vocabulary_id
            assert actual.count == expected.count
            pairs = [
                *zip(actual.records.columns, expected.records.columns, strict=True),
                (actual.records.present, expected.records.present),
                (actual.field_owners, expected.field_owners),
                (actual.field_counts, expected.field_counts),
                (actual.tag_rows, expected.tag_rows),
                (actual.tag_components, expected.tag_components),
                (actual.tag_counts, expected.tag_counts),
                (actual.tagged_token_positions, expected.tagged_token_positions),
            ]
            for result, baseline in pairs:
                np.testing.assert_array_equal(result, baseline, strict=True)
                if result.dtype == np.float32:
                    np.testing.assert_array_equal(result.view(np.uint32), baseline.view(np.uint32))
                assert not result.flags.writeable


def test_field_routes_preserve_order_empty_owners_and_recipe_ties() -> None:
    from autospire.mlx_model.embedding import _field_routes

    prepared = EntityTokenPreparation(_vocabulary()).prepare([ModelToken()] * 5)
    prepared = replace(prepared, field_owners=np.array([0, 0, 1, 1, 3, 3, 4, 4], dtype=np.int32))
    routes = _field_routes(prepared, np.array([0, 1, 1, 0, 0, 1, 0, 0], dtype=np.int32))
    assert routes is not None
    assert routes.owner_recipes.tolist() == [0, 1, 2, 0, 3]
    assert routes.rows.tolist() == [0, 1, 1, 0, 0, 0]
    assert routes.row_recipes.tolist() == [0, 0, 1, 1, 3, 3]
    assert routes.counts.tolist() == [2, 2, 1, 2]
    unique = replace(prepared, field_owners=np.array([0, 1], dtype=np.int32))
    assert _field_routes(unique, np.array([0, 1], dtype=np.int32)) is None


def _outside_scene(hp: int, *, gold: int = 8) -> SceneRecords:
    return SceneRecords.from_observation({
        "player": {"combat": {"state": "not_applicable"}, "hp": known(hp), "gold": known(gold)},
        "scene": {"type": "map", "battle": {"state": "not_applicable"}},
    })


def test_training_step_contains_only_settled_action_and_supported_successor_targets() -> None:
    before, after = _outside_scene(30), _outside_scene(31)
    action = CompleteAction("leave", scope="room")
    space = ActionSpace([ActionRoot(action=action)])
    training = PolicyTrainingStep.from_transition(before, after, space, action)
    assert [row.token.components[0].record.fields for row in training.action_tokens] == [
        {"kind": "operation", "operation": "leave"},
        {"kind": "leave_scope", "scope": "room"},
    ]
    assert len(training.history_tokens) == 3
    assert training.history_tokens[-1].components[0].record.kind == "difference.replace"
    target = training.targets[EntityAddress("player", 0)].components[0].record
    assert target.fields["hp"] == known(31)
    assert target.fields["gold"] == known(8)


def test_scene_action_and_history_share_published_records_without_sharing_bindings() -> None:
    description: JSONObject = {"definition": known("CARD.A"), "cost": known(-0.0)}

    def scene(cards: list[JSONObject]) -> SceneRecords:
        return SceneRecords.from_observation({
            "player": {"combat": known({"hand": [*cards]})},
            "scene": {"type": "combat"},
        })

    published: JSONObject = {"key": "card", "zone": "hand", "description": description, "cost": known(1)}
    before = scene([published])
    after = scene([{"key": "other", "zone": "hand"}, {**published, "cost": known(0)}])
    left = before.entity("card")
    right = after.entity("card")
    assert left.address.index == 0 and right.address.index == 1
    assert left.record.fields["description"] is description is right.record.fields["description"]
    assert published["key"] == "card"
    assert "key" not in left.record.fields
    assert before.feature(left).components[0].record is left.record

    action = CompleteAction("use", source="card")
    space = ActionSpace([ActionRoot(action=action)])
    training = PolicyTrainingStep.from_transition(before, after, space, action)
    reference = next(feature for feature in training.action_tokens if feature.scene_position is not None)
    assert reference.scene_position == before.position(left.address)
    assert reference.token.components[1].role == "source"
    assert reference.token.components[1].record is left.record
    assert training.history_tokens[:len(training.action_tokens)] == tuple(
        feature.token for feature in training.action_tokens
    )
    members = [component for token in training.history_tokens for component in token.components]
    assert any(part.record is left.record and part.role == "before" for part in members)
    assert any(part.record is right.record and part.role == "after" for part in members)


def test_enemy_references_are_observation_local_and_both_owner_edges_survive() -> None:
    observation: JSONObject = {
        "player": {"combat": known({"hand": [{"key": "a", "cost": known(1)}]})},
        "scene": {"type": "combat", "battle": known({
            "enemies": [{"key": "enemy", "hp": known(4), "powers": [{"key": "power", "amount": known(3)}]}],
        })},
    }
    scene = SceneRecords.from_observation(observation)
    enemy = scene.entity("enemy")
    power = scene.entity("power")
    assert power.owner == enemy.address
    owner_position, power_position = scene.position(enemy.address), scene.position(power.address)
    assert [(edge.source, edge.target, edge.kind) for edge in scene.attention_relations] == [
        (power_position, owner_position, 1), (owner_position, power_position, 0),
    ]
    token = action_feature(ActionToken("object", role="target", key="enemy"), scene)
    assert token.scene_position == owner_position and token.reference_role == 1
    assert token.token.components[1].role == "target"
    assert "key" not in token.token.components[1].record.fields
    with pytest.raises(ModelInputError, match="Unresolved"):
        action_feature(ActionToken("object", role="target", key="stale"), scene)
    after = SceneRecords.from_observation({
        "player": observation["player"], "scene": {
            "type": "combat", "battle": known({"enemies": [{"key": "enemy", "hp": known(3)}]}),
        },
    })
    changes = transition_records(
        scene, after, ArchiveContinuity(enemy_pairs=((0, 0),)), combat_coverage=CombatLabelCoverage(),
    )
    assert EntityAddress("enemies", 0) not in changes.labels
    uncertain = transition_records(scene, after)
    assert any(isinstance(row, CollectionChange) and row.collection == "enemies" for row in uncertain.changes)


@pytest.mark.metal
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_entity_encoder_packed_and_independent_share_weights_and_gradients(dtype: str) -> None:
    import mlx.core as mx
    from mlx import nn

    from autospire.mlx_model.embedding import EntityTokenEncoder

    encoder = EntityTokenEncoder(_vocabulary(), width=8, compute_dtype=dtype)
    card = ModelToken(EntityRecord("card", {"description": {"definition": known("CARD.A")}}))
    group_one = encoder.prepare([card] * 100)
    group_two = encoder.prepare([card])
    first, second = encoder.encode_prepared_batches([group_one, group_two])
    np.testing.assert_array_equal(np.asarray(first.astype(mx.float32)[0]), np.asarray(second.astype(mx.float32)[0]))
    vector, gradients = nn.value_and_grad(
        encoder, lambda model, rows: model.encode_prepared(rows).astype(mx.float32).sum(),
    )(encoder, group_one)
    assert mx.isfinite(vector).item()
    projection = gradients["fields"]["projection"]["weight"]
    tags = gradients["mechanismTags"]["weight"]
    assert projection.dtype == tags.dtype == mx.float32
    assert mx.all(mx.isfinite(projection)).item()
    assert mx.sum(mx.abs(tags[1:])).item() > 0


@pytest.mark.metal
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("copies", [1, 96])
def test_gather_field_projection_matches_dense_outputs_and_gradients(dtype: str, copies: int) -> None:
    import mlx.core as mx
    from mlx import nn
    from mlx.utils import tree_flatten

    from autospire.mlx_model.embedding import EntityTokenEncoder

    mx.random.seed(71)
    vocabulary = _vocabulary()
    dense = EntityTokenEncoder(vocabulary, width=16, compute_dtype=dtype)
    gather = EntityTokenEncoder(vocabulary, width=16, compute_dtype=dtype, field_projection="gather")
    gather.load_weights(tree_flatten(dense.parameters()))
    card = ModelToken(EntityRecord("card", {"cost": known(2), "description": {"definition": known("CARD.A")}}))
    hero = ModelToken(EntityRecord("player", {"hp": known(13), "combat": known({"cards": []})}))
    prepared = dense.prepare([card, hero, card] * copies)

    def objective(model: EntityTokenEncoder) -> mx.array:
        return model.encode_prepared(prepared).astype(mx.float32).sum() / copies

    dense_values, dense_grads = nn.value_and_grad(dense, objective)(dense)
    gather_values, gather_grads = nn.value_and_grad(gather, objective)(gather)
    assert mx.allclose(dense.encode_prepared(prepared), gather.encode_prepared(prepared), atol=0.002).item()
    assert mx.allclose(dense_values, gather_values, atol=0.01).item()
    dense_gradients, gather_gradients = dict(tree_flatten(dense_grads)), dict(tree_flatten(gather_grads))
    assert dense_gradients.keys() == gather_gradients.keys()
    absolute, relative = (0.002, 0.012) if dtype == "bfloat16" else (5e-6, 1e-5)
    for name, expected in dense_gradients.items():
        assert mx.allclose(expected, gather_gradients[name], atol=absolute, rtol=relative).item(), name


@pytest.mark.metal
@pytest.mark.parametrize("mode,dtype", [("dense", "bfloat16"), ("gather", "float32")])
def test_field_recipe_pooling_matches_unpooled_outputs_and_gradients(
    mode: FieldProjection, dtype: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import mlx.core as mx
    from mlx import nn
    from mlx.utils import tree_flatten

    from autospire.mlx_model import embedding

    encoder = embedding.EntityTokenEncoder(_vocabulary(), width=8, compute_dtype=dtype, field_projection=mode)
    card = ModelToken(EntityRecord("card", {"description": {"definition": known("CARD.A")}}))
    hero = ModelToken(EntityRecord("player", {"hp": known(13)}))
    prepared = encoder.prepare([card, ModelToken(), hero, card] * 80)
    compact = prepared.records.distinct_rows(min(encoder.field_projection_rows, prepared.record_count // 2))
    assert compact is not None and embedding._field_routes(prepared, compact[1]) is not None

    def objective(model: embedding.EntityTokenEncoder) -> mx.array:
        return model.encode_prepared(prepared).astype(mx.float32).sum() / prepared.count

    pooled = encoder.encode_prepared(prepared)
    pooled_value, pooled_grad = nn.value_and_grad(encoder, objective)(encoder)
    monkeypatch.setattr(embedding, "_field_routes", lambda *_: None)
    baseline = encoder.encode_prepared(prepared)
    baseline_value, baseline_grad = nn.value_and_grad(encoder, objective)(encoder)
    assert mx.allclose(pooled, baseline, atol=0.002).item()
    assert mx.allclose(pooled_value, baseline_value, atol=0.002).item()
    for (name, actual), (_, expected) in zip(tree_flatten(pooled_grad), tree_flatten(baseline_grad), strict=True):
        assert mx.allclose(actual, expected, atol=0.002, rtol=0.012).item(), name
