import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from encoding.scene_encoder import SceneInputEncoder, SceneTransformerLayer, swiglu_dimension
from encoding.scene_input import SceneInputAdapter
from encoding.tensors import Vocabulary, collate
from game.observation import Observation, ObservationAdapter, ProtocolError, Relation


def observations() -> list[Observation]:
    raw = json.loads(
        (Path(__file__).parents[1] / "fixtures/protocol/combat-extended.json").read_text()
    )
    adapter = ObservationAdapter(game_build="24724944", ascension=0)
    return [adapter.encode(raw[key]) for key in ("before", "after")]


def test_record_encoder_batches_backpropagates_and_preserves_pointer_rows() -> None:
    obs = observations()
    scenes = [SceneInputAdapter().encode(o) for o in obs]
    model = SceneInputEncoder(Vocabulary.from_observations(obs), dimension=16, heads=2, layers=2,
                              summary_tokens=3)
    result = model(scenes)
    assert result.mask.sum(1).tolist() == [len(s.records) for s in scenes]
    assert result.references == tuple(tuple(r.entity.ref for r in s.records) for s in scenes)
    assert len(scenes[0].records) < len(obs[0].entities)
    assert torch.isfinite(result.records).all()
    assert torch.count_nonzero(result.records[~result.mask]) == 0
    assert result.summaries.shape == (2, 3, 16)
    assert not any(isinstance(m, (torch.nn.GRU, torch.nn.GRUCell)) for m in model.modules())
    result.summaries[..., 0].square().sum().backward()
    assert model.relation_bias.weight.grad is not None
    assert model.relation_bias.weight.grad.abs().sum() > 0
    assert model.fields.projections["attribute"].weight.grad is not None
    assert model.fields.relation_embedding.weight.grad is not None
    assert model.fields.relation_embedding.weight.grad.abs().sum() > 0
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_scene_encoding_is_independent_of_other_batch_scenes() -> None:
    obs = observations()
    adapter = SceneInputAdapter()
    model = SceneInputEncoder(Vocabulary.from_observations(obs), dimension=16, heads=2).eval()
    with torch.no_grad():
        alone = model([adapter.encode(obs[0])])
        together = model([adapter.encode(obs[0]), adapter.encode(obs[1])])
    torch.testing.assert_close(alone.records[0], together.records[0, :alone.records.shape[1]])
    torch.testing.assert_close(alone.summaries[0], together.summaries[0])
    torch.testing.assert_close(alone.maps[0], together.maps[0, :alone.maps.shape[1]])
    torch.testing.assert_close(alone.attachments[0],
                               together.attachments[0, :alone.attachments.shape[1]])


def test_reference_names_do_not_become_learned_features() -> None:
    obs = observations()[0]
    refs = {e.ref: f"renamed-{i}" for i, e in enumerate(obs.entities)}
    renamed = replace(
        obs,
        entities=tuple(replace(e, ref=refs[e.ref]) for e in obs.entities),
        relations=tuple(replace(r, source=refs[r.source], target=refs[r.target]) for r in obs.relations),
    )
    adapter = SceneInputAdapter()
    model = SceneInputEncoder(Vocabulary.from_observations([obs]), dimension=16, heads=2).eval()
    with torch.no_grad():
        a, b = model([adapter.encode(obs)]), model([adapter.encode(renamed)])
    rows = {ref: i for i, ref in enumerate(b.references[0])}
    order = [rows[refs[ref]] for ref in a.references[0]]
    torch.testing.assert_close(a.records[0], b.records[0, order])


def test_resource_limit_fails_without_truncating_records() -> None:
    obs = observations()[0]
    model = SceneInputEncoder(Vocabulary.from_observations([obs]), max_entities=1)
    with pytest.raises(ProtocolError, match="resource limit"):
        model([SceneInputAdapter().encode(obs)])


def test_map_vectors_remain_separate_and_headers_preserve_unknown_status() -> None:
    combat = observations()[0]
    raw = json.loads((Path(__file__).parents[1] / "fixtures/protocol/map.json").read_text())
    map_obs = ObservationAdapter(game_build="24724944", ascension=0).encode(raw["before"])
    scenes = [SceneInputAdapter().encode(o) for o in (combat, map_obs)]
    model = SceneInputEncoder(Vocabulary.from_observations([combat, map_obs]), dimension=16)
    output = model(scenes)
    assert output.map_mask.sum(1).tolist() == [len(s.map_block.records) for s in scenes]
    assert torch.count_nonzero(output.maps[~output.map_mask]) == 0
    assert all(not set(a) & set(b) for a, b in zip(output.references, output.map_references))
    assert output.block_headers.shape == (2, len(output.block_kinds), 16)
    map_index = output.block_kinds.index("map_node")
    assert not torch.equal(output.block_headers[0, map_index], output.block_headers[1, map_index])


def test_attachment_cross_links_are_encoded() -> None:
    obs = observations()[0]
    source = next(e.ref for e in obs.entities if e.entity_type == "attribute")
    target = next(e.ref for e in obs.entities if e.entity_type == "context")
    changed = replace(obs, relations=(*obs.relations, Relation(source, "owned_by", target)))
    model = SceneInputEncoder(Vocabulary.from_observations([changed]), dimension=16).eval()
    with torch.no_grad():
        original = model([SceneInputAdapter().encode(obs)])
        actual = model([SceneInputAdapter().encode(changed)])
    assert not torch.allclose(original.records, actual.records)


@pytest.mark.parametrize("change", ["direction", "type", "ownership"])
def test_attention_preserves_relation_direction_type_and_ownership(change: str) -> None:
    torch.manual_seed(17)
    obs = observations()[0]
    adapter = SceneInputAdapter()
    if change == "ownership":
        edge = next(edge for edge in obs.relations if edge.kind == "attribute_of")
        new_owner = next(e.ref for e in obs.entities if e.entity_type == "player")
        if new_owner == edge.target:
            new_owner = next(e.ref for e in obs.entities if e.entity_type == "card")
        changed = replace(obs, relations=tuple(
            replace(old, target=new_owner) if old == edge else old for old in obs.relations
        ))
        source = obs
    else:
        edge = Relation("player", "owned_by", "context")
        source = replace(obs, relations=(*obs.relations, edge))
        altered = (replace(edge, source=edge.target, target=edge.source) if change == "direction"
                   else replace(edge, kind="offered_by"))
        changed = replace(obs, relations=(*obs.relations, altered))
    model = SceneInputEncoder(Vocabulary.from_observations([source, changed]), dimension=16,
                              heads=2, layers=2).eval()
    with torch.no_grad():
        left, right = model([adapter.encode(source)]), model([adapter.encode(changed)])
    assert not torch.allclose(left.summaries, right.summaries)
    positions = {ref: i for i, ref in enumerate(right.references[0])}
    order = [positions[ref] for ref in left.references[0]]
    assert not torch.allclose(left.records[0], right.records[0, order])


def test_nested_attachments_remain_addressable_and_affect_summaries() -> None:
    torch.manual_seed(19)
    obs = observations()[0]
    parent = next(e for e in obs.entities if e.entity_type == "attribute")
    child = replace(parent, ref="nested-attribute")
    nested = replace(obs, entities=(*obs.entities, child), relations=(
        *obs.relations, Relation(child.ref, "attribute_of", parent.ref),
    ))
    adapter = SceneInputAdapter()
    scene = adapter.encode(nested)
    model = SceneInputEncoder(Vocabulary.from_observations([nested]), dimension=16,
                              heads=2, layers=2)
    result = model([scene])
    expected = tuple(e.ref for root in scene.records for e in root.entities[1:]
                     if e.entity_type != 'attribute' or e.ref == parent.ref)
    assert result.attachment_references == (expected,)
    assert child.ref not in expected and parent.ref in expected
    assert result.attachments.shape == (1, len(expected), 16)
    result.summaries[..., 0].sum().backward()
    gradient = model.fields.projections["attribute"].weight.grad
    assert isinstance(gradient, torch.Tensor)
    assert gradient.abs().sum() > 0
    with torch.no_grad():
        original = model([adapter.encode(obs)])
    assert not torch.allclose(result.summaries, original.summaries)


def test_relation_bias_accumulates_typed_edges_and_masks_padding() -> None:
    obs = observations()
    model = SceneInputEncoder(Vocabulary.from_observations(obs), dimension=16, heads=2)
    batch = collate(obs, model.vocabulary)
    offset = 4
    valid = torch.cat((batch.mask.new_ones((2, offset)), batch.mask), dim=1)
    bias = model._attention_bias(batch, valid, offset).reshape(2, 2, valid.shape[1], -1)
    expected = torch.zeros_like(bias)
    relation_values = model.relation_bias(model.fields.relation_embedding.weight)
    for b, source, kind, target in batch.relations.tolist():
        expected[b, :, source + offset, target + offset] += relation_values[kind, :2]
        expected[b, :, target + offset, source + offset] += relation_values[kind, 2:]
    expected = expected.masked_fill(~valid[:, None, None, :], float("-inf"))
    torch.testing.assert_close(bias, expected)


def test_shared_stack_loops_preserve_all_passes_in_gradient_graph() -> None:
    torch.manual_seed(23)
    obs = observations()[0]
    vocabulary = Vocabulary.from_observations([obs])
    single = SceneInputEncoder(vocabulary, dimension=16, heads=2, loops=1)
    looped = SceneInputEncoder(vocabulary, dimension=16, heads=2, loops=3)
    looped.load_state_dict(single.state_dict())
    intermediates: list[torch.Tensor] = []

    def capture(_module: torch.nn.Module, _inputs: tuple[torch.Tensor, ...],
                output: torch.Tensor) -> None:
        output.retain_grad()
        intermediates.append(output)

    handle = looped.interaction.register_forward_hook(capture)
    scenes = [SceneInputAdapter().encode(obs)]
    actual = looped(scenes)
    handle.remove()
    assert len(intermediates) == 3
    assert sum(p.numel() for p in single.parameters()) == sum(p.numel() for p in looped.parameters())
    assert not torch.allclose(single(scenes).summaries, actual.summaries)
    actual.summaries[..., 0].sum().backward()
    assert all(value.grad is not None and value.grad.abs().sum() > 0 for value in intermediates)
    assert looped.relation_bias.weight.grad is not None
    assert looped.relation_bias.weight.grad.abs().sum() > 0


def test_relation_attention_eval_fastpath_matches_training() -> None:
    obs = observations()
    scenes = [SceneInputAdapter().encode(o) for o in obs]
    model = SceneInputEncoder(Vocabulary.from_observations(obs), dimension=16,
                              heads=2, layers=2)
    training = model(scenes)
    model.eval()
    with torch.no_grad():
        inference = model(scenes)
    for name in ("records", "maps", "attachments", "block_headers", "summaries"):
        torch.testing.assert_close(getattr(training, name), getattr(inference, name))


def test_scene_gated_ffn_matches_explicit_swiglu_and_parameter_budget() -> None:
    assert swiglu_dimension(64) == 176
    assert swiglu_dimension(128) == 344
    layer = SceneTransformerLayer(16, 2, 48)
    inputs = torch.randn(2, 3, 16, requires_grad=True)
    actual = layer._ff_block(inputs)
    expected = layer.linear2(torch.nn.functional.silu(layer.linear1(inputs)) * layer.value(inputs))
    torch.testing.assert_close(actual, expected)
    assert not layer.norm_first
    assert layer.linear1.bias is layer.linear2.bias is layer.value.bias is None
    assert sum(p.numel() for p in layer.parameters()) == 4 * 16 * 16 + 3 * 16 * 48 + 2 * 16
    torch.autograd.backward(actual.square().sum())
    assert all(p.grad is not None for p in (layer.linear1.weight, layer.value.weight, layer.linear2.weight))
