import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from autospire.encoding.scene_encoder import SceneInputEncoder
from autospire.encoding.scene_input import SceneInputAdapter
from autospire.encoding.tensors import Vocabulary
from autospire.game.observation import ObservationAdapter, ProtocolError, Relation


def observations():
    raw = json.loads(
        (Path(__file__).parents[1] / "fixtures/protocol/combat-extended.json").read_text()
    )
    adapter = ObservationAdapter(game_build="24724944", ascension=0)
    return [adapter.encode(raw[key]) for key in ("before", "after")]


def test_record_encoder_batches_backpropagates_and_preserves_pointer_rows():
    obs = observations()
    scenes = [SceneInputAdapter().encode(o) for o in obs]
    model = SceneInputEncoder(Vocabulary.from_observations(obs), dimension=16, heads=2)
    result = model(scenes)
    assert result.mask.sum(1).tolist() == [len(s.records) for s in scenes]
    assert result.references == tuple(tuple(r.entity.ref for r in s.records) for s in scenes)
    assert len(scenes[0].records) < len(obs[0].entities)
    assert torch.isfinite(result.records).all()
    assert torch.count_nonzero(result.records[~result.mask]) == 0
    result.records[..., 0].square().sum().backward()
    assert model.message[0].weight.grad is not None
    assert model.message[0].weight.grad.abs().sum() > 0
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_scene_encoding_is_independent_of_other_batch_scenes():
    obs = observations()
    adapter = SceneInputAdapter()
    model = SceneInputEncoder(Vocabulary.from_observations(obs), dimension=16, heads=2).eval()
    with torch.no_grad():
        alone = model([adapter.encode(obs[0])])
        together = model([adapter.encode(obs[0]), adapter.encode(obs[1])])
    torch.testing.assert_close(alone.records[0], together.records[0, :alone.records.shape[1]])


def test_reference_names_do_not_become_learned_features():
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


def test_resource_limit_fails_without_truncating_records():
    obs = observations()[0]
    model = SceneInputEncoder(Vocabulary.from_observations([obs]), max_entities=1)
    with pytest.raises(ProtocolError, match="resource limit"):
        model([SceneInputAdapter().encode(obs)])


def test_map_vectors_remain_separate_and_headers_preserve_unknown_status():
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


def test_attachment_cross_links_are_rejected_rather_than_silently_ignored():
    obs = observations()[0]
    source = next(e.ref for e in obs.entities if e.entity_type == "attribute")
    target = next(e.ref for e in obs.entities if e.entity_type == "context")
    obs = replace(obs, relations=(*obs.relations, Relation(source, "owned_by", target)))
    model = SceneInputEncoder(Vocabulary.from_observations([obs]), dimension=16)
    with pytest.raises(ProtocolError, match="non-ownership attachment relation"):
        model([SceneInputAdapter().encode(obs)])


def test_manually_modified_scene_metadata_is_rejected():
    obs = observations()[0]
    scene = replace(SceneInputAdapter().encode(obs), scene_type="shop")
    model = SceneInputEncoder(Vocabulary.from_observations([obs]), dimension=16)
    with pytest.raises(ProtocolError, match="canonical input grouping"):
        model([scene])
