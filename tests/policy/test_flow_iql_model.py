"""The shared model exposes complete Q predictions without workflow knowledge."""

from dataclasses import replace

import torch

from policy.flow_iql import FlowIQLModel
from tests.policy.test_complete_action_distribution import selection


def test_q_target_tracks_complete_history_without_policy_readouts() -> None:
    policy, step = selection()
    model = FlowIQLModel(replace(policy.policy_config, action_mode='flow')).eval()
    target = model.make_q_target(rate=.5)
    batch = [(step, step)]
    with torch.no_grad():
        expected = model.predict_q(model.features(batch))
        actual = target.target.predict_q(target.target.features(batch))
    torch.testing.assert_close(actual.q1, expected.q1)
    torch.testing.assert_close(actual.q2, expected.q2)
    assert not any(parameter.requires_grad for parameter in target.parameters())
    assert not any('flow_head' in name or 'value_head' in name
                   for name in target.state_dict())
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(.01)
    target.update(model, optimizer_step_succeeded=True)
    assert target.update_count == 1
    with torch.no_grad():
        updated = target.target.predict_q(target.target.features(batch))
    assert not torch.equal(updated.q1, actual.q1)
