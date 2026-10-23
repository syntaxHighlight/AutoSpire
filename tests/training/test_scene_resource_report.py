"""Scene resource estimates match the physical widths used by policy encoding."""

from unittest.mock import patch

import torch

from encoding.scene_input import BLOCK_ORDER
from tests.training.test_value_training import _case
from training.analysis import _scene_batch_report


def test_scene_resource_report_counts_actual_padded_execution() -> None:
    model, trajectories = _case()
    trajectory = trajectories[1]
    with patch.object(model.scene, 'forward_arrays', wraps=model.scene.forward_arrays) as encode:
        with torch.no_grad():
            model.encode([trajectory])
    physical = [(len(call.args[0]), call.kwargs['padded_entities'])
                for call in encode.call_args_list]
    assert physical
    report = _scene_batch_report(model, trajectory)
    offset = len(BLOCK_ORDER) + 1 + model.policy_config.summary_tokens
    assert report['padded_entity_slots_max'] == max(size * width for size, width in physical)
    assert report['attention_cells_max'] == max(
        size * model.policy_config.heads * (width + offset) ** 2 for size, width in physical)
