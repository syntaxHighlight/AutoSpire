import hashlib
import json
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch

from autospire.encoding.tensors import Vocabulary, collate, identity_key
from autospire.game.observation import Entity, Number, ProtocolError
from autospire.policy.artifacts import load_policy
from autospire.policy.migration import copy_semantic_weights, migrate_policy
from autospire.policy.model import PolicyConfig, PolicyModel
from tests.policy.test_policy import examples


def fixture_policy():
    observations, spaces, actions = examples()
    torch.set_num_threads(2)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(13)
        policy = PolicyModel(PolicyConfig(
            vocabulary=Vocabulary.from_observations(observations), dimension=16,
            encoder_layers=1, decoder_layers=1, heads=2,
        )).eval()
        with torch.no_grad():
            policy.relation_bias.edges.weight.normal_()
    return policy, observations, spaces, actions


def catalog():
    return {
        "schema": "autospire-catalog-v1", "game_build": "24724944",
        "categories": {
            "choice:kind": ["CARD.AAA_NEW", "crystal_reveal"],
            "choice:context": ["aaa_minigame", "crystal_sphere"],
            "attribute:kind": ["aaa_cell_revealed", "crystal_neighbors"],
        },
    }


def file_hashes(directory):
    return {str(path.relative_to(directory)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in directory.rglob("*") if path.is_file()}


def assert_old_scores_equal(old, new, observations, spaces, actions):
    with torch.no_grad():
        old_memory = old.encode(collate(observations, old.vocabulary))
        new_memory = new.encode(collate(observations, new.vocabulary))
        torch.testing.assert_close(old_memory.hidden, new_memory.hidden, atol=0, rtol=0)
        # Verify symbol and pointer distributions at every recorded prefix.
        for index, action in enumerate(actions):
            for step in range(len(action)):
                prefix = [action[:step]]
                original = old.score(old_memory.select([index]), prefix, [spaces[index]])
                migrated = new.score(new_memory.select([index]), prefix, [spaces[index]])
                assert original.tokens == migrated.tokens
                torch.testing.assert_close(original.logits, migrated.logits, atol=0, rtol=0)


@pytest.mark.parametrize("snapshot", [False, True])
def test_migration_preserves_source_rng_logits_and_loadable_export(tmp_path, snapshot):
    policy, observations, spaces, actions = fixture_policy()
    source = tmp_path / "source"
    source.mkdir()
    if snapshot:
        source = source / "initial.pt"
        torch.save({"policy_config": policy.policy_config.to_dict(),
                    "model": policy.state_dict()}, source)
    else:
        policy.save_pretrained(source)
    before = file_hashes(tmp_path / "source")
    rng = torch.get_rng_state().clone()
    output = tmp_path / "expanded"
    manifest = migrate_policy(source, catalog(), output, seed=37)
    assert torch.equal(rng, torch.get_rng_state())
    assert file_hashes(tmp_path / "source") == before
    assert manifest == json.loads((output / "migration.json").read_text())
    assert manifest["old_tensor_schema"] == manifest["new_tensor_schema"]
    assert manifest["old_vocabulary_fingerprint"] != manifest["new_vocabulary_fingerprint"]
    assert manifest["added_categories"]["choice:context"]["count"] == 2
    assert manifest["source_sha256"]
    assert manifest["optimizer_migrated"] is False
    assert manifest["old_max_entities"] == manifest["new_max_entities"]
    restored = load_policy(output)
    assert_old_scores_equal(policy, restored, observations, spaces, actions)
    old_observation = next(observation for observation in observations
                           if any(entity.entity_type == "choice"
                                  for entity in observation.entities))
    choice = next(entity for entity in old_observation.entities if entity.entity_type == "choice")
    new_choice = replace(choice, categories={**choice.categories,
                                            "kind": "crystal_reveal",
                                            "context": "crystal_sphere"})
    observation = replace(
        old_observation,
        entities=tuple(new_choice if entity.ref == choice.ref else entity
                       for entity in old_observation.entities)
        + (Entity("crystal/attribute", "attribute",
                  {"kind": "crystal_neighbors", "source": "visible"},
                  {"amount": Number(3)}),),
    )
    assert not restored.vocabulary.missing_categories(observation)
    assert torch.isfinite(restored.encode(collate([observation], restored.vocabulary)).hidden).all()
    assert policy.vocabulary.missing_categories(observation)


def test_semantic_reordering_shared_identity_and_directed_relations():
    policy, observations, spaces, actions = fixture_policy()
    old_vocab = policy.vocabulary
    categories = old_vocab.with_catalog(catalog()).categories
    target_vocab = Vocabulary(categories, tuple(sorted((*old_vocab.relations, "aaa", "zzz"))))
    config = policy.policy_config.to_dict()
    config["vocabulary"] = asdict(target_vocab)
    target = PolicyModel(PolicyConfig(**config)).train()
    copy_semantic_weights(policy, target)
    assert target.training  # Weight migration does not change caller's training mode.
    for field in ("choice:context", "attribute:kind"):
        old_weight = policy.entities.category_embeddings[field].weight
        new_weight = target.entities.category_embeddings[field].weight
        for i, value in enumerate(old_vocab.categories[field]):
            j = target_vocab.categories[field].index(value)
            torch.testing.assert_close(old_weight[i], new_weight[j], atol=0, rtol=0)
    for i, value in enumerate(old_vocab.identities):
        j = target_vocab.identities.index(value)
        torch.testing.assert_close(policy.entities.category_embeddings["identity"].weight[i],
                                   target.entities.category_embeddings["identity"].weight[j],
                                   atol=0, rtol=0)
    new_id = target_vocab.identities.index(identity_key("card:kind", "CARD.AAA_NEW"))
    assert target_vocab.category_indices["choice:kind"]["CARD.AAA_NEW"] == new_id
    assert target_vocab.category_indices["card:kind"]["CARD.AAA_NEW"] == new_id
    for i, value in enumerate(old_vocab.relations):
        j = target_vocab.relations.index(value)
        torch.testing.assert_close(policy.entities.relation_embedding.weight[i],
                                   target.entities.relation_embedding.weight[j], atol=0, rtol=0)
        torch.testing.assert_close(policy.relation_bias.edges.weight[2*i:2*i+2],
                                   target.relation_bias.edges.weight[2*j:2*j+2], atol=0, rtol=0)
    assert_old_scores_equal(policy, target, observations, spaces, actions)


def test_new_rows_follow_seeded_normal_initialization(tmp_path):
    policy, *_ = fixture_policy()
    source = tmp_path / "source"
    policy.save_pretrained(source)
    migrated = []
    for index, seed in enumerate((91, 91, 92)):
        output = tmp_path / str(index)
        migrate_policy(source, catalog(), output, seed)
        migrated.append(load_policy(output))
    field = "choice:context"
    row = migrated[0].vocabulary.categories[field].index("crystal_sphere")
    first = migrated[0].entities.category_embeddings[field].weight[row]
    second = migrated[1].entities.category_embeddings[field].weight[row]
    other = migrated[2].entities.category_embeddings[field].weight[row]
    torch.testing.assert_close(first, second, atol=0, rtol=0)
    assert not torch.equal(first, other)
    assert first.abs().sum() > 0
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(91)
        expected = PolicyModel(PolicyConfig(**migrated[0].policy_config.to_dict()))
    torch.testing.assert_close(first, expected.entities.category_embeddings[field].weight[row],
                               atol=0, rtol=0)


def test_nonsemantic_shape_change_is_rejected_without_partial_copy():
    policy, *_ = fixture_policy()
    config = policy.policy_config.to_dict()
    config["max_action_tokens"] += 1
    target = PolicyModel(PolicyConfig(**config))
    before = {key: value.clone() for key, value in target.state_dict().items()}
    with pytest.raises(ProtocolError, match="shape or dtype differs: positions.weight"):
        copy_semantic_weights(policy, target)
    for key, value in target.state_dict().items():
        torch.testing.assert_close(before[key], value, atol=0, rtol=0)


def test_entity_limit_increase_preserves_logits_weights_and_source(tmp_path):
    policy, observations, spaces, actions = fixture_policy()
    policy.policy_config.max_entities = 1024
    source = tmp_path / "source"
    policy.save_pretrained(source)
    before = file_hashes(source)
    output = tmp_path / "expanded"
    manifest = migrate_policy(source, catalog(), output, max_entities=4096)
    restored = load_policy(output)
    assert manifest["old_max_entities"] == 1024
    assert manifest["new_max_entities"] == restored.policy_config.max_entities == 4096
    assert manifest["old_tensor_schema"] == manifest["new_tensor_schema"]
    assert_old_scores_equal(policy, restored, observations, spaces, actions)
    assert file_hashes(source) == before
    assert load_policy(source).policy_config.max_entities == 1024
    # The lifted cap permits an observation larger than the original cap.
    base = observations[0]
    observation = replace(base, entities=base.entities + tuple(
        replace(base.entities[0], ref=f"extra/{i}") for i in range(1024)))
    with pytest.raises(ProtocolError, match="entity resource limit"):
        policy.encode(collate([observation], policy.vocabulary))
    assert torch.isfinite(restored.encode(collate([observation], restored.vocabulary)).hidden).all()


@pytest.mark.parametrize("cap", [1023, True, 0, 4096.0])
def test_migration_rejects_reduced_or_invalid_entity_limit(tmp_path, cap):
    policy, *_ = fixture_policy()
    policy.policy_config.max_entities = 1024
    source = tmp_path / "source"
    policy.save_pretrained(source)
    output = tmp_path / "failed"
    with pytest.raises(ValueError, match="max_entities"):
        migrate_policy(source, catalog(), output, max_entities=cap)
    assert not output.exists()


def test_nonempty_output_overlap_bad_catalog_and_actor_snapshot_rejected(tmp_path):
    policy, *_ = fixture_policy()
    source = tmp_path / "source"
    policy.save_pretrained(source)
    for output in (source, source / "child", tmp_path):
        with pytest.raises(ValueError, match="separate from the source"):
            migrate_policy(source, catalog(), output)
    occupied = tmp_path / "occupied"
    occupied.mkdir()
    (occupied / "marker").write_text("keep")
    with pytest.raises(ValueError, match="empty directory"):
        migrate_policy(source, catalog(), occupied)
    output = tmp_path / "failed"
    with pytest.raises(ProtocolError, match="incompatible static catalogue"):
        migrate_policy(source, {**catalog(), "game_build": "wrong"}, output)
    assert not output.exists()
    checkpoint = tmp_path / "ppo.pt"
    torch.save({"actor": {}, "policy_config": {}}, checkpoint)
    with pytest.raises(ProtocolError, match="export its policy"):
        migrate_policy(checkpoint, catalog(), output)
    assert not output.exists()
    assert (occupied / "marker").read_text() == "keep"


@pytest.mark.parametrize("yaml_text, message", [
    ("model: x\ncatalog: y\noutput: z\nunknown: 1", "unknown migration"),
    ("model: x\ncatalog: y\noutput: z\nseed: true", "seed must be"),
    ("model: 1\ncatalog: y\noutput: z", "model must be"),
    ("model: x\ncatalog: y", "output must be"),
    ("model: x\nmodel: y\ncatalog: y\noutput: z", "unique strings"),
    ("model: x\ncatalog: y\noutput: z\nmax_entities: true", "max_entities must be"),
])
def test_cli_validates_yaml_before_loading(tmp_path, yaml_text, message):
    config = tmp_path / "migration.yaml"
    config.write_text(yaml_text)
    result = subprocess.run(
        [sys.executable, "scripts/maintenance/migrate_policy.py", "--config", str(config)],
        cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert message in result.stderr


def test_cli_creates_export_from_yaml_without_training(tmp_path):
    policy, *_ = fixture_policy()
    source = tmp_path / "source"
    policy.save_pretrained(source)
    catalogue = tmp_path / "catalog.json"
    catalogue.write_text(json.dumps(catalog()))
    config = tmp_path / "migration.yaml"
    output = tmp_path / "expanded"
    config.write_text(f"model: {source}\ncatalog: {catalogue}\noutput: {output}\nseed: 42\n")
    result = subprocess.run(
        [sys.executable, "scripts/maintenance/migrate_policy.py", "--config", str(config)],
        cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["seed"] == 42
    assert (output / "migration.json").is_file()
    assert "crystal_sphere" in load_policy(output).vocabulary.categories["choice:context"]
