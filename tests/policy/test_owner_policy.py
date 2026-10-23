"""Owner layout is determined by all legal actions, never demonstration labels."""
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from game.actions import ActionSpace
from policy.scene_trace import SceneTracePolicy
from tests.policy.test_scene_trace import example, policy


@pytest.mark.parametrize('slots', [1, 2])
def test_owner_layout_keeps_legal_attribute_target_and_roundtrips(slots: int, tmp_path: Path) -> None:
    original = example()
    attribute = next(entity.ref for entity in original.observation.entities
                     if entity.entity_type == 'attribute')
    refs = tuple(original.space.selection.candidates)
    space = ActionSpace('attribute-target', {
        ('choose_option', attribute): {'cmd': 'choose_option', 'option_index': 0},
        ('choose_option', refs[0]): {'cmd': 'choose_option', 'option_index': 1},
    })
    step = replace(original, space=space, action=('choose_option', attribute))
    config = replace(policy(original).policy_config, owner_slots=slots, field_dimension=24)
    model = SceneTracePolicy(config).eval()
    memory = model.encode([[step]])
    alternate = model.encode([[replace(step, action=('choose_option', refs[0]))]])
    assert attribute in memory.references[0]
    torch.testing.assert_close(memory.summaries, alternate.summaries)
    torch.testing.assert_close(memory.objects[0], alternate.objects[0])
    loss = model.supervise(memory).loss
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    model.save_pretrained(tmp_path)
    restored = SceneTracePolicy.from_pretrained(tmp_path).eval()
    torch.testing.assert_close(model.log_prob(memory, [step.action]),
                               restored.log_prob(restored.encode([[step]]), [step.action]))
