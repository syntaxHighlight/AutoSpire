"""Scene attention is a validated execution choice, not saved model structure."""

from pathlib import Path

import pytest

from tests.training.test_value_training import _case
from training.config import parse_args, resolved_config
from training.model_setup import configure_model_runtime
from training.trainer import _training_signature


@pytest.mark.parametrize('backend', ['auto', 'sdpa', 'tilelang'])
def test_scene_attention_roundtrip(tmp_path: Path, backend: str) -> None:
    args = parse_args(['--set', f'data.dataset={tmp_path}',
                       '--set', f'runtime.scene_attention={backend}'])
    assert args.scene_attention == backend
    assert resolved_config(args)['runtime']['scene_attention'] == backend
    model, _ = _case()
    configure_model_runtime(model, args)
    assert model.scene.attention_backend == backend
    assert 'scene_attention' not in model.policy_config.to_dict()


def test_scene_attention_rejects_unknown_backend(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        parse_args(['--set', f'data.dataset={tmp_path}',
                    '--set', 'runtime.scene_attention=unknown'])


def test_attention_execution_choice_does_not_lock_resume() -> None:
    assert _training_signature({'scene_attention': 'sdpa'}) == _training_signature(
        {'scene_attention': 'tilelang'})
