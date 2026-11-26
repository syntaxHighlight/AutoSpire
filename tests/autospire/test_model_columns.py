from dataclasses import replace
from gc import collect

import numpy as np
import pytest
from protobuf import Oneof

from autospire import model_columns
from autospire import preparation_pb as wire
from autospire import public_decision_pb as public
from autospire.encoding_plan import encoding_plan
from autospire.mlx_model.inputs import (
    EntityAddress,
    EntityRecord,
    EntityTokenPreparation,
    EntityVocabulary,
    ModelToken,
    PreparedEntityTokens,
    SceneRecords,
    known,
)
from autospire.model_columns import (
    ModelColumns,
    ModelColumnsError,
    columns_identity,
    read_columns,
)
from autospire.publication import Publication
from autospire.transport import _read_struct
from autospire.typed_publication import (
    MapLayouts,
    TypedDecision,
    TypedPublicationError,
    decode_public_reply,
)


def _fixture() -> tuple[wire.EncodingPlan, wire.PreparedModelColumns]:
    vocabulary = EntityVocabulary.from_catalog({
        "accepted_tag_vocabulary": ["attack"], "categories": [],
        "definitions": [{"id": "CARD.STRIKE", "accepted_tags": {"state": "known", "value": ["attack"]}}],
    }, "native-columns-test-catalog")
    plan = encoding_plan(vocabulary)
    columns = EntityTokenPreparation(vocabulary).prepare((ModelToken(EntityRecord("card", {
        "definition": {"state": "known", "value": "CARD.STRIKE"},
        "hp": {"state": "known", "value": 0}, "damage": [-0.0, 1e-300, 1e300],
    })), ModelToken(EntityRecord("scene", {}))))
    return plan, _asset(plan, columns)


def _asset(plan: wire.EncodingPlan, columns: PreparedEntityTokens) -> wire.PreparedModelColumns:
    arrays = (*columns.records.columns, columns.records.present, columns.field_owners, columns.field_counts,
              columns.tag_rows, columns.tag_components, columns.tag_counts, columns.tagged_token_positions)
    layouts, data = [], bytearray()
    for value in arrays:
        dtype = (wire.PackedColumn.DType.BOOL8 if value.dtype == np.dtype("bool") else
                 wire.PackedColumn.DType.FLOAT32_LE if value.dtype == np.dtype("float32") else
                 wire.PackedColumn.DType.INT32_LE)
        layouts.append(wire.PreparedArrayLayout(dtype=dtype, shape=list(value.shape),
                                               offset=len(data), byte_length=value.nbytes))
        data.extend(value.tobytes())
    asset = wire.PreparedModelColumns(plan_id=plan.plan_id, vocabulary_id=plan.vocabulary_id,
                                     token_count=columns.count, record_count=columns.record_count,
                                     arrays=layouts, data=bytes(data))
    asset.columns_id = columns_identity(asset)
    return asset


def test_native_columns_readonly_views_survive_reply_and_epoch() -> None:
    plan, asset = _fixture()
    registry = ModelColumns()
    registry.configure(plan)
    registry.receive([asset], 1)
    references = wire.PreparedModelEntities(revision="revision-1", plan_id=plan.plan_id, entities=[
        wire.PreparedEntityReference(collection="player", index=0, kind="card", columns_id=asset.columns_id, token_index=0),
    ])
    source = registry.resolve(references, "revision-1").entities[EntityAddress("player", 0)].source
    expected = source.tokens.records.columns[7].tobytes()
    del asset
    registry.receive([], 2)
    collect()
    assert source.tokens.records.columns[7].tobytes() == expected
    assert source.tokens.records.columns[7].flags.owndata is False
    with pytest.raises(ValueError):
        source.tokens.records.columns[7].setflags(write=True)
    with pytest.raises(ModelColumnsError, match="unknown"):
        registry.resolve(references, "revision-1")


@pytest.mark.parametrize("damage", [
    "offset", "shape", "dtype", "truncated", "trailing", "identity", "plan", "vocabulary", "owner",
])
def test_native_column_boundary_rejects_malformed_asset(damage: str) -> None:
    plan, asset = _fixture()
    if damage == "offset":
        asset.arrays[0].offset += 4
    elif damage == "shape":
        asset.arrays[8].shape[1] = 7
    elif damage == "dtype":
        asset.arrays[0].dtype = wire.PackedColumn.DType.FLOAT32_LE
    elif damage == "truncated":
        asset.data = asset.data[:-1]
    elif damage == "trailing":
        asset.data += b"\0"
    elif damage == "identity":
        asset.columns_id = b"x" * 32
    elif damage == "plan":
        asset.plan_id = "another-plan"
    elif damage == "vocabulary":
        asset.vocabulary_id = "another-vocabulary"
    else:
        data = bytearray(asset.data)
        offset = asset.arrays[9].offset
        data[offset:offset + 4] = (-1).to_bytes(4, "little", signed=True)
        asset.data = bytes(data)
    if damage != "identity":
        asset.columns_id = columns_identity(asset)
    with pytest.raises(ModelColumnsError):
        read_columns(plan, asset)


def test_native_references_bind_revision_and_reject_missing_or_duplicate_assets() -> None:
    plan, asset = _fixture()
    registry = ModelColumns()
    with pytest.raises(ModelColumnsError, match="Unsolicited"):
        registry.receive([asset], 1)
    registry.configure(plan)
    registry.receive([asset], 1)
    with pytest.raises(ModelColumnsError, match="Duplicate"):
        registry.receive([asset], 1)
    references = wire.PreparedModelEntities(revision="a", plan_id=plan.plan_id, entities=[
        wire.PreparedEntityReference(collection="player", index=0, kind="card", columns_id=asset.columns_id, token_index=0),
    ])
    with pytest.raises(ModelColumnsError, match="revision"):
        registry.resolve(references, "b")
    references.entities[0].token_index = asset.token_count
    with pytest.raises(ModelColumnsError, match="reference"):
        registry.resolve(references, "a")
    references.entities[0].token_index = 0
    references.entities.append(wire.PreparedEntityReference(
        collection="player", index=0, kind="scene", columns_id=asset.columns_id, token_index=1,
    ))
    with pytest.raises(ModelColumnsError, match="reference"):
        registry.resolve(references, "a")
    registry.receive([], 2)
    with pytest.raises(ModelColumnsError, match="stale"):
        registry.receive([], 1)


@pytest.mark.parametrize(("collection", "index", "kind"), [("missing", 0, "scene"), ("scene", 1, "scene"),
                                                           ("scene", 0, "card")])
def test_scene_binding_rejects_missing_position_and_wrong_kind(collection: str, index: int, kind: str) -> None:
    plan, asset = _fixture()
    registry = ModelColumns()
    registry.configure(plan)
    registry.receive([asset], 1)
    references = wire.PreparedModelEntities(revision="a", plan_id=plan.plan_id, entities=[
        wire.PreparedEntityReference(collection=collection, index=index, kind=kind,
                                     columns_id=asset.columns_id, token_index=1),
    ])
    bindings = registry.resolve(references, "a")
    scene = SceneRecords.from_observation({"scene": {"type": "map"}, "player": {}})
    with pytest.raises(ModelColumnsError, match="public scene binding"):
        bindings.bind(scene)


def test_mixed_wire_scene_meets_training_without_revalidating_asset(monkeypatch: pytest.MonkeyPatch) -> None:
    mx = pytest.importorskip("mlx.core")
    from autospire.actions import ActionRoot, ActionSpace, CompleteAction
    from autospire.config import ModelConfig
    from autospire.mlx_model.embedding import EntityTokenEncoder
    from autospire.mlx_model.policy import ScenePolicy
    from autospire.mlx_model.transitions import PolicyTrainingStep

    vocabulary = EntityVocabulary.from_catalog({"definitions": [], "accepted_tag_vocabulary": []}, "a" * 64)
    plan = encoding_plan(vocabulary)
    scene = SceneRecords.from_observation({
        "scene": {"type": "map"},
        "player": {"hp": known(30), "relics": [{"definition": known("RELIC.TEST"), "amount": known(2)}]},
    })
    positions = (2, 0)
    tokens = scene.tokens
    asset = _asset(plan, EntityTokenPreparation(vocabulary).prepare([tokens[position] for position in positions]))
    references = wire.PreparedModelEntities(revision="r1", plan_id=plan.plan_id, entities=[
        wire.PreparedEntityReference(collection=scene.entities[position].address.collection,
                                     index=scene.entities[position].address.index,
                                     kind=scene.entities[position].record.kind,
                                     columns_id=asset.columns_id, token_index=token_index)
        for token_index, position in enumerate(positions)
    ])
    decision = public.PublicDecision(decision="map_select", autospire=public.PublicScene(
        schema=Publication.schema, action_ir_schema=Publication.action_ir_schema,
        revision="r1", card_parameter_format="columns_v1",
    ), prepared_model=references)
    reply = public.PublicReply(body=Oneof(field="decision", value=decision), model_columns=[asset], model_columns_epoch=1)
    registry = ModelColumns()
    registry.configure(plan)
    validations = 0

    def validate(received_plan: wire.EncodingPlan, received: wire.PreparedModelColumns) -> PreparedEntityTokens:
        nonlocal validations
        validations += 1
        return read_columns(received_plan, received)

    def checked_batch_boundary(*args: object) -> None:
        pytest.fail("training rechecked columns already owned by its host preparer")

    monkeypatch.setattr(model_columns, "read_columns", validate)
    monkeypatch.setattr(EntityTokenPreparation, "combine", checked_batch_boundary)
    monkeypatch.setattr(EntityTokenEncoder, "prepare_batch", checked_batch_boundary)
    decoded = decode_public_reply(reply.to_binary(), _read_struct, MapLayouts(), registry)
    assert isinstance(decoded, TypedDecision) and decoded.model_columns is not None
    mixed = decoded.model_columns.bind(scene)
    assert mixed.prepared_columns is not None
    assert tuple(mixed.prepared_columns.by_position) == positions
    assert validations == registry.assets_received == 1

    action = CompleteAction("leave", scope="room")
    space = ActionSpace((ActionRoot(action=action), ActionRoot(action=CompleteAction("end_turn"))))
    with mx.stream(mx.cpu):
        model = ScenePolicy(vocabulary, ModelConfig(16, 2, 2, 1, 1, 1))

        def prepare(source: SceneRecords) -> tuple[PreparedEntityTokens, mx.array]:
            step = PolicyTrainingStep.from_transition(source, scene, space, action)
            requests = (((step,), (0,), (True,), False),)
            batch = model.prepare_training_batch(requests, debug_validation=False)
            probabilities, _ = model.training_batch_losses(requests, plan=batch, debug_validation=False)[0]
            assert probabilities[0] is not None
            return batch.rows[0][0].scene, probabilities[0]

        actual, mixed_probability = prepare(mixed)
        expected, python_probability = prepare(scene)
        assert _asset(plan, actual).columns_id == _asset(plan, expected).columns_id
        assert mx.array_equal(mixed_probability, python_probability).item()
    assert validations == registry.assets_received == 1


def test_typed_model_sidecar_stays_out_of_public_facts() -> None:
    plan, asset = _fixture()
    registry = ModelColumns()
    registry.configure(plan)
    decision = public.PublicDecision(decision="combat_play", autospire=public.PublicScene(
        schema=Publication.schema, action_ir_schema=Publication.action_ir_schema,
        revision="revision-1", card_parameter_format="columns_v1",
    ), prepared_model=wire.PreparedModelEntities(revision="revision-1", plan_id=plan.plan_id, entities=[
        wire.PreparedEntityReference(collection="scene", index=0, kind="scene", columns_id=asset.columns_id, token_index=1),
    ]))
    reply = public.PublicReply(body=Oneof(field="decision", value=decision), model_columns=[asset], model_columns_epoch=1)
    result = decode_public_reply(reply.to_binary(), _read_struct, MapLayouts(), registry)
    assert isinstance(result, TypedDecision) and result.model_columns is not None
    assert "prepared_model" not in result.fields and "prepared_model" not in result.diagnostic()
    plain = replace(result, _decision=public.PublicDecision.from_binary(decision.to_binary()))
    plain._decision.prepared_model = None
    assert plain.same_state(result)


def test_unknown_negative_dtype_is_a_classified_wire_failure() -> None:
    plan, asset = _fixture()
    asset.arrays[0].dtype = wire.PackedColumn.DType(-1)
    registry = ModelColumns()
    registry.configure(plan)
    decision = public.PublicDecision(decision="combat_play", autospire=public.PublicScene(
        schema=Publication.schema, action_ir_schema=Publication.action_ir_schema,
        revision="revision-1", card_parameter_format="columns_v1",
    ))
    reply = public.PublicReply(body=Oneof(field="decision", value=decision), model_columns=[asset], model_columns_epoch=1)
    with pytest.raises(TypedPublicationError, match="uint32"):
        decode_public_reply(reply.to_binary(), _read_struct, MapLayouts(), registry)


def test_configured_typed_reply_requires_epoch_even_for_existing_references() -> None:
    plan, asset = _fixture()
    registry = ModelColumns()
    registry.configure(plan)
    registry.receive([asset], 1)
    decision = public.PublicDecision(decision="combat_play", autospire=public.PublicScene(
        schema=Publication.schema, action_ir_schema=Publication.action_ir_schema,
        revision="revision-2", card_parameter_format="columns_v1",
    ), prepared_model=wire.PreparedModelEntities(revision="revision-2", plan_id=plan.plan_id, entities=[
        wire.PreparedEntityReference(collection="scene", index=0, kind="scene", columns_id=asset.columns_id, token_index=1),
    ]))
    reply = public.PublicReply(body=Oneof(field="decision", value=decision))
    with pytest.raises(TypedPublicationError, match="epoch"):
        decode_public_reply(reply.to_binary(), _read_struct, MapLayouts(), registry)
