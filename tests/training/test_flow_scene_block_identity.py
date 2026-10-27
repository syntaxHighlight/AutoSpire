"""Reject checkpoints from the previous Flow architecture before restoring state."""

from pathlib import Path

import pytest
import torch

from monitoring.terminal import TrainingUI
from tests.training.test_flow_iql_workflow import _fixture
from training.flow_iql import train


@pytest.mark.parametrize('identity', ['version', 'signature'])
def test_resume_rejects_previous_flow_architecture_identity(tmp_path: Path, identity: str) -> None:
    args, inputs = _fixture(tmp_path)
    assert train(args, inputs, TrainingUI(), run_hashes=('closed', 'unknown'),
                 stop_after_updates=1) == 130
    path = args.output / 'checkpoints/flow-iql-latest.pt'
    state = torch.load(path, weights_only=True)
    if identity == 'version':
        state['version'] = 'shared-flow-iql-training-v1'
    else:
        state['signature']['workflow'] = 'shared-flow-iql-training-v1'
    # Validation must reject identity before trying to read model or optimizer state.
    del state['model']
    torch.save(state, path)
    original = path.read_bytes()
    args.resume = 'latest'
    with pytest.raises(ValueError, match='incompatible Flow/IQL checkpoint'):
        train(args, inputs, TrainingUI(), run_hashes=('closed', 'unknown'))
    assert path.read_bytes() == original
