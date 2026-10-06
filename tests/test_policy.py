import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from autospire.actions import ActionSpace
from autospire.observation import ObservationAdapter, ProtocolError
from autospire.policy import SYMBOLS, PolicyConfig, PolicyModel
from autospire.tensors import Vocabulary, collate


def examples():
    root = Path(__file__).parent / "fixtures"
    samples = [
        json.loads((root / name).read_text())
        for name in ("protocol/card-selection.json", "protocol/card-bundles.json")
    ]
    samples += json.loads((root / "protocol/card-rewards.json").read_text())["steps"]
    samples += json.loads((root / "protocol/noncombat.json").read_text())["steps"]
    samples += json.loads((root / "protocol/reward-screen.json").read_text())["steps"]
    samples.append(json.loads((root / "protocol/map.json").read_text()))
    adapter = ObservationAdapter(game_build="24724944", ascension=0)
    observations = [adapter.encode(s["before"]) for s in samples]
    spaces = [ActionSpace.from_response(s["before"]) for s in samples]
    actions = [tuple(s["action"]) for s in samples]
    character_samples = json.loads((root / "protocol/characters.json").read_text())["characters"]
    adapter = ObservationAdapter(game_build="24724944", ascension=10)
    for sample in character_samples.values():
        observations.append(adapter.encode(sample["before"]))
        spaces.append(ActionSpace.from_response(sample["before"]))
        actions.append(tuple(sample["action"]))
    return observations, spaces, actions


@pytest.mark.parametrize("widths", [(8, 8, 8), (32, 12, 16)])
def test_policy_trains_and_decodes_legal_actions_from_one_encoding(tmp_path, widths):
    torch.manual_seed(7)
    observations, spaces, actions = examples()
    catalog = json.loads(
        (Path(__file__).resolve().parents[1] / "data/catalog-24724944.json").read_text()
    )
    vocabulary = Vocabulary.from_observations(observations).with_catalog(catalog)
    assert len(vocabulary.categories["card:kind"]) > 500
    model = PolicyModel(
        PolicyConfig(
            vocabulary=vocabulary, dimension=32, encoder_layers=1, decoder_layers=1, heads=4,
            identity_embedding_dim=widths[0], category_embedding_dim=widths[1],
            number_embedding_dim=widths[2],
        )
    )
    memory = model.encode(collate(observations, vocabulary))
    loss = model.loss(memory, spaces, actions)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert model.entities.relation_projection[0].weight.grad.abs().sum() > 0
    assert model.entities.relation_update.weight_hh.grad.abs().sum() > 0
    model.eval()
    with torch.no_grad():
        decoded = model.act(memory, spaces)
    for space, action in zip(spaces, decoded, strict=True):
        space.command(action, revision=space.revision)
    model.save_pretrained(tmp_path)
    saved = json.loads((tmp_path / "config.json").read_text())
    assert saved["tensor_schema"] == model.policy_config.tensor_schema
    assert saved["identity_embedding_dim"] == widths[0]
    assert saved["category_embedding_dim"] == widths[1]
    assert saved["number_embedding_dim"] == widths[2]
    restored = PolicyModel.from_pretrained(tmp_path)
    with torch.no_grad():
        other = restored.encode(collate(observations, restored.vocabulary))
    torch.testing.assert_close(memory.hidden, other.hidden)
    if widths == (8, 8, 8):
        # Historical model configs omitted all three fixed-width fields.
        for field in ("identity_embedding_dim", "category_embedding_dim", "number_embedding_dim"):
            saved.pop(field)
        (tmp_path / "config.json").write_text(json.dumps(saved))
        legacy = PolicyModel.from_pretrained(tmp_path).eval()
        with torch.no_grad():
            torch.testing.assert_close(memory.hidden, legacy.encode(collate(observations, vocabulary)).hidden)


def test_symbols_and_entities_with_same_representation_receive_same_score():
    observations, spaces, _ = examples()
    vocabulary = Vocabulary.from_observations(observations)
    model = PolicyModel(PolicyConfig(vocabulary=vocabulary, dimension=32, encoder_layers=1)).eval()
    space = spaces[0]
    memory = model.encode(collate([observations[0]], vocabulary))
    first = next(t for t in space.options(("select_cards",)) if t != "finish")
    prefix = ("select_cards", first)
    candidate = next(t for t in space.options(prefix) if t != "finish")
    hidden = memory.hidden.clone()
    hidden[0, memory.references[0].index(candidate)] = model.symbols.weight[SYMBOLS.index("finish")]
    scores = model.score(replace(memory, hidden=hidden), [prefix], [space])
    torch.testing.assert_close(
        scores.logits[0, scores.tokens[0].index(candidate)],
        scores.logits[0, scores.tokens[0].index("finish")],
    )


def test_entity_reordering_preserves_pointer_scores_and_prefix_changes_predictions():
    torch.manual_seed(12)
    observations, spaces, _ = examples()
    vocabulary = Vocabulary.from_observations(observations)
    model = PolicyModel(PolicyConfig(vocabulary=vocabulary, dimension=32, encoder_layers=1)).eval()
    observation, space = observations[0], spaces[0]
    reordered = replace(observation, entities=tuple(reversed(observation.entities)))
    original = model.encode(collate([observation], vocabulary))
    other = model.encode(collate([reordered], vocabulary))
    prefix = ("select_cards",)
    first = model.score(original, [prefix], [space])
    second = model.score(other, [prefix], [space])
    assert first.tokens == second.tokens
    torch.testing.assert_close(first.logits, second.logits, atol=2e-5, rtol=2e-5)
    refs = [t for t in first.tokens[0] if t != "finish"]
    a = model.score(original, [(*prefix, refs[0])], [space])
    b = model.score(original, [(*prefix, refs[1])], [space])
    assert not torch.allclose(
        a.logits[0, a.tokens[0].index("finish")], b.logits[0, b.tokens[0].index("finish")]
    )


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS requires host GPU access")
def test_mps_forward_backward_and_cpu_agreement():
    torch.manual_seed(21)
    observations, spaces, actions = examples()
    vocabulary = Vocabulary.from_observations(observations)
    cpu = PolicyModel(PolicyConfig(vocabulary=vocabulary, dimension=32, encoder_layers=1)).eval()
    mps = PolicyModel(cpu.policy_config).to("mps").eval()
    mps.load_state_dict(cpu.state_dict())
    batch = collate(observations, vocabulary)
    cpu_memory = cpu.encode(batch)
    memory = mps.encode(batch.to("mps"))
    torch.testing.assert_close(cpu_memory.hidden, memory.hidden.cpu(), atol=2e-4, rtol=2e-4)
    cpu_loss = cpu.loss(cpu_memory, spaces, actions)
    loss = mps.loss(memory, spaces, actions)
    torch.testing.assert_close(cpu_loss, loss.cpu(), atol=2e-4, rtol=2e-4)
    loss.backward()
    torch.mps.synchronize()
    gradients = [p.grad for p in mps.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(g).all().item() for g in gradients)


def test_policy_rejects_schema_vocabulary_and_resource_mismatches():
    observations, spaces, _ = examples()
    vocabulary = Vocabulary.from_observations(observations)
    with pytest.raises(ProtocolError, match="schema"):
        PolicyConfig(vocabulary=vocabulary, tensor_schema="old-schema")
    model = PolicyModel(PolicyConfig(vocabulary=vocabulary, max_entities=1))
    with pytest.raises(ProtocolError, match="resource"):
        model.encode(collate(observations, vocabulary))
    model = PolicyModel(PolicyConfig(vocabulary=vocabulary, max_action_tokens=2))
    altered = replace(vocabulary, relations=tuple(reversed(vocabulary.relations)))
    with pytest.raises(ProtocolError, match="vocabulary"):
        model.encode(collate(observations, altered))
    memory = model.encode(collate(observations[:1], vocabulary))
    selection = spaces[0].selection
    assert selection is not None
    with pytest.raises(ProtocolError, match="resource"):
        model.score(memory, [("select_cards", next(iter(selection.candidates)))], spaces[:1])


def test_terminal_observation_encodes_but_cannot_submit_an_action():
    fixture = json.loads((Path(__file__).parent / "fixtures/protocol/terminal.json").read_text())
    state = fixture["state"]
    observation = ObservationAdapter(game_build="24724944", ascension=0).encode(state)
    assert (
        next(e for e in observation.entities if e.ref == "terminal").categories["kind"] == "defeat"
    )
    vocabulary = Vocabulary.from_observations([observation])
    model = PolicyModel(PolicyConfig(vocabulary=vocabulary, dimension=32, encoder_layers=1))
    space = ActionSpace.from_response(state)
    memory = model.encode(collate([observation], vocabulary))
    assert model.act(memory, [space]) == [()]
    with pytest.raises(ProtocolError, match="terminal"):
        space.command((), revision=space.revision)
