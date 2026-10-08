import copy

import pytest
import torch

from autospire.encoding.tensors import Vocabulary, collate
from autospire.policy.artifacts import load_policy
from autospire.policy.model import PolicyConfig, PolicyModel
from autospire.training.rl.actor import ActorCritic
from tests.policy.test_policy import examples


def actor_fixture():
    observations, spaces, actions = examples()
    torch.set_num_threads(2)
    torch.manual_seed(31)
    vocabulary = Vocabulary.from_observations(observations)
    actor = ActorCritic(PolicyModel(PolicyConfig(
        vocabulary=vocabulary, dimension=16, encoder_layers=1, decoder_layers=1, heads=2,
    )))
    return actor, observations, spaces, actions


def test_imitation_load_sampling_probability_and_value_learning(tmp_path):
    actor, observations, spaces, actions = actor_fixture()
    original = copy.deepcopy(actor.policy).eval()
    source = tmp_path / 'imitation.pt'
    torch.save({'policy_config': actor.policy.policy_config.to_dict(),
                'model': actor.policy.state_dict()}, source)
    restored = ActorCritic(load_policy(source))
    batch = collate(observations[:2], actor.policy.vocabulary)
    torch.testing.assert_close(original.encode(batch).hidden, restored.policy.encode(batch).hidden)
    for observation, space in zip(observations[:5], spaces[:5]):
        action, sampled, value = restored.sample(observation, space)
        logp, entropy, values = restored.evaluate_actions([observation], [space], [action])
        torch.testing.assert_close(logp[0], torch.tensor(sampled))
        assert value == 0
        assert torch.isfinite(entropy).all() and torch.isfinite(values).all()
    optimizer = torch.optim.Adam(restored.parameters(), lr=1e-3)
    logp, _, values = restored.evaluate_actions(observations[:2], spaces[:2], actions[:2])
    (-logp.mean() + (values - 1).square().mean()).backward()
    assert restored.policy.pointer_query.weight.grad.abs().sum() > 0
    assert restored.policy.symbol_head.weight.grad.abs().sum() > 0
    assert restored.policy.relation_bias.edges.weight.grad.abs().sum() > 0
    assert restored.policy.encoder.layer[0].output.dense.gate_proj.weight.grad.abs().sum() > 0
    assert restored.value_head[-1].weight.grad.abs().sum() > 0
    optimizer.step()
    assert restored.value(restored.encode(observations[:2])).abs().sum() > 0
    for key, value in original.state_dict().items():
        torch.testing.assert_close(value, actor.policy.state_dict()[key], rtol=0, atol=0)


def test_all_representative_phases_sample_legal_complete_actions():
    actor, observations, spaces, _ = actor_fixture()
    sampled = actor.sample_many(observations, spaces)
    actions = [item[0] for item in sampled]
    log_prob, _, _ = actor.evaluate_actions(observations, spaces, actions)
    torch.testing.assert_close(log_prob, torch.tensor([item[1] for item in sampled]))
    # Independently sum the conditional log probabilities of one multi-token action.
    action, _, _ = sampled[0]
    assert len(action) > 1
    memory = actor.encode(observations[:1])
    expected = sum(actor.policy.score(memory, [action[:i]], spaces[:1]).logits[0].log_softmax(0)[
        spaces[0].options(action[:i]).index(token)] for i, token in enumerate(action))
    torch.testing.assert_close(log_prob[0], expected)


def test_imitation_checkpoint_with_previous_schema_is_rejected(tmp_path):
    actor, _, _, _ = actor_fixture()
    config = actor.policy.policy_config.to_dict()
    config['tensor_schema'] = 'previous-numeric-backbone-action-schema'
    source = tmp_path / 'old-imitation.pt'
    torch.save({'policy_config': config, 'model': actor.policy.state_dict()}, source)
    with pytest.raises(ValueError, match='incompatible tensor schema'):
        load_policy(source)
