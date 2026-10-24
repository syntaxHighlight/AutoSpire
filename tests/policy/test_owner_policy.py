"""The public policy rejects unsupported attachment action targets."""
from dataclasses import replace

import pytest

from game.actions import ActionSpace
from game.observation import ProtocolError
from tests.policy.test_scene_trace import example, policy


def test_policy_rejects_legal_action_pointing_to_attribute() -> None:
    original = example()
    attribute = next(entity.ref for entity in original.observation.entities
                     if entity.entity_type == 'attribute')
    refs = tuple(original.space.selection.candidates)
    space = ActionSpace('attribute-target', {
        ('choose_option', attribute): {'cmd': 'choose_option', 'option_index': 0},
        ('choose_option', refs[0]): {'cmd': 'choose_option', 'option_index': 1},
    })
    # Even when the demonstration selects a subject, all legal targets must be
    # validated; a different label cannot change the observation layout.
    model = policy(original).eval()
    for action in (('choose_option', attribute), ('choose_option', refs[0])):
        step = replace(original, space=space, action=action)
        with pytest.raises(ProtocolError, match='attachment'):
            model.encode([[step]])
