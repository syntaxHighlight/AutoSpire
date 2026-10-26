"""GDN-2 selection and artifacts at the existing complete-policy boundary."""

from dataclasses import replace
from pathlib import Path

import torch

from encoding.tensors import Vocabulary
from policy.scene_trace import SceneTraceConfig, SceneTracePolicy
from tests.policy.test_policy_session import _step


def test_gdn2_policy_trains_and_roundtrips_without_changing_action_contract(tmp_path: Path) -> None:
    torch.set_num_threads(2)
    torch.manual_seed(83)
    step, terminal = _step('card-selection'), _step('terminal')
    assert step.space.selection is not None
    step = replace(step, action=('select_cards', next(iter(step.space.selection.candidates)), 'finish'))
    model = SceneTracePolicy(SceneTraceConfig(
        Vocabulary.from_observations([step.observation]), dimension=16, heads=2,
        trace_heads=2, scene_layers=1, scene_loops=1, trace_layers=1, trace_loops=2,
        trace_backend='gdn2', gdn2_heads=3, gdn2_key_dimension=5, gdn2_value_dimension=7,
    ))
    result = model.supervise(model.encode([[step, terminal]]))
    (result.loss + result.value_loss).backward()
    gradients = [parameter.grad for parameter in model.trace.parameters()]
    assert all(gradient is not None and torch.isfinite(gradient).all() for gradient in gradients)
    model.eval()
    with torch.no_grad():
        expected = model.supervise(model.encode([[step, terminal]]))
        action = model.act(model.encode([[step]]), [step.space])[0]
        step.space.command(action, revision=step.space.revision)
    model.save_pretrained(tmp_path)
    restored = SceneTracePolicy.from_pretrained(tmp_path).eval()
    with torch.no_grad():
        actual = restored.supervise(restored.encode([[step, terminal]]))
    torch.testing.assert_close(actual.loss, expected.loss)
    torch.testing.assert_close(actual.value_loss, expected.value_loss)
    assert restored.policy_config.trace_backend == 'gdn2'


def test_gdn2_training_cli_resolves_independent_internal_shapes(tmp_path: Path) -> None:
    from training.config import parse_args
    from training.model_setup import model_config

    args = parse_args(['--set', f'data.dataset={tmp_path}', '--set', 'model.trace.backend=gdn2',
                       '--set', 'model.trace.gdn2.heads=3', '--set', 'model.trace.gdn2.key_width=7',
                       '--set', 'model.trace.gdn2.value_width=11'])
    step = _step('card-selection')
    config = model_config(args, Vocabulary.from_observations([step.observation]))
    assert (config.gdn2_heads, config.gdn2_key_dimension, config.gdn2_value_dimension) == (3, 7, 11)
    assert config.trace_metadata()['name'] == 'gdn2-pre-rmsnorm-swiglu-v1'
    assert config.effective_trace_heads == 8


def test_gdn2_sessions_isolate_games_and_restore_failed_decision() -> None:
    import pytest
    from torch import nn

    from policy.scene_trace import PolicySession

    step = _step('card-selection')
    model = SceneTracePolicy(SceneTraceConfig(
        Vocabulary.from_observations([step.observation]), dimension=16, heads=2,
        trace_heads=2, scene_layers=1, scene_loops=1, trace_layers=2, trace_loops=2,
        trace_backend='gdn2', gdn2_heads=2, gdn2_key_dimension=5, gdn2_value_dimension=7,
    )).eval()
    first, second = PolicySession(model), PolicySession(model)
    action = first.act(step.observation, step.space)
    assert second.history_length == 0
    assert second.act(step.observation, step.space) == action
    committed = first.history_length

    def fail(module: nn.Module, args: tuple[object, ...], result: object) -> None:
        raise RuntimeError('failed complete-action encoding')

    hook = model.action_encoder.register_forward_hook(fail)
    try:
        with pytest.raises(RuntimeError, match='failed complete-action'):
            first.act(step.observation, step.space)
    finally:
        hook.remove()
    assert first.history_length == committed
    with torch.no_grad():
        memory = model.encode([[replace(step, action=action), step]])
        expected = model.act(memory, [step.space], use_cache=False)[0]
    assert first.act(step.observation, step.space) == expected
    assert second.history_length == committed
    assert PolicySession(model).act(step.observation, step.space) == action


def test_gdn2_mps_complete_policy_optimizer_update() -> None:
    import pytest

    from training.trainer import update

    if not torch.backends.mps.is_available():
        pytest.skip('MPS required')
    step, terminal = _step('card-selection'), _step('terminal')
    assert step.space.selection is not None
    step = replace(step, action=('select_cards', next(iter(step.space.selection.candidates)), 'finish'))
    for precision in ('fp32', 'bf16'):
        model = SceneTracePolicy(SceneTraceConfig(
            Vocabulary.from_observations([step.observation]), dimension=16, heads=2,
            trace_heads=2, scene_layers=1, scene_loops=1, trace_layers=2, trace_loops=2,
            trace_backend='gdn2', gdn2_heads=2, gdn2_key_dimension=7, gdn2_value_dimension=5,
        )).to('mps')
        model.set_activation_checkpointing(True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        before = model.trace.norm.weight.detach().clone()
        details = update(model, [optimizer], [[(step, step, terminal)]], precision=precision)
        assert details['updated'] == 1 and details['value_count'] == 1
        assert torch.isfinite(torch.tensor(details['loss']))
        assert not torch.equal(before, model.trace.norm.weight)
        assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
                   for parameter in model.trace.parameters())


def test_checkpoint_backend_metadata_rejects_reinterpreting_sdpa_weights(tmp_path: Path) -> None:
    import json

    import pytest

    from game.observation import ProtocolError

    step = _step('card-selection')
    model = SceneTracePolicy(SceneTraceConfig(
        Vocabulary.from_observations([step.observation]), dimension=16, heads=2,
        trace_heads=2, scene_layers=1, trace_layers=1,
    ))
    model.save_pretrained(tmp_path)
    path = tmp_path / 'config.json'
    original = json.loads(path.read_text())
    original['trace_backend'] = 'gdn2'
    path.write_text(json.dumps(original))
    with pytest.raises(ProtocolError, match='incompatible Scene/Trace checkpoint'):
        SceneTracePolicy.from_pretrained(tmp_path)
    original.pop('trace_backend')
    for name in ('gdn2_heads', 'gdn2_key_dimension', 'gdn2_value_dimension', 'gdn2_chunk_size'):
        original.pop(name)
    path.write_text(json.dumps(original))
    restored = SceneTracePolicy.from_pretrained(tmp_path)
    assert restored.policy_config.trace_backend == 'sdpa'


def test_session_rolls_back_without_reexecuting_a_persistently_failing_trace() -> None:
    import pytest
    from torch import nn

    from policy.scene_trace import PolicySession

    step = _step('card-selection')
    model = SceneTracePolicy(SceneTraceConfig(
        Vocabulary.from_observations([step.observation]), dimension=16, heads=2,
        trace_heads=2, scene_layers=1, scene_loops=1, trace_layers=1, trace_loops=1,
        trace_backend='gdn2', gdn2_heads=2, gdn2_key_dimension=5, gdn2_value_dimension=7,
    )).eval()
    session = PolicySession(model)
    session.act(step.observation, step.space)
    committed = session.history_length
    calls = 0

    def fail(module: nn.Module, args: tuple[object, ...], result: object) -> None:
        nonlocal calls
        calls += 1
        if calls >= 1:
            raise RuntimeError('persistent Trace failure')

    hook = model.trace.norm.register_forward_hook(fail)
    try:
        with pytest.raises(RuntimeError, match='persistent Trace failure'):
            session.act(step.observation, step.space)
    finally:
        hook.remove()
    assert session.history_length == committed


def test_session_invalidates_state_after_scene_or_action_weights_change() -> None:
    import pytest

    from game.observation import ProtocolError
    from policy.scene_trace import PolicySession

    step = _step('card-selection')
    for component in ('scene', 'action_encoder', 'action_head'):
        model = SceneTracePolicy(SceneTraceConfig(
            Vocabulary.from_observations([step.observation]), dimension=16, heads=2,
            trace_heads=2, scene_layers=1, scene_loops=1, trace_layers=1, trace_loops=1,
            trace_backend='gdn2', gdn2_heads=2, gdn2_key_dimension=5, gdn2_value_dimension=7,
        )).eval()
        session = PolicySession(model)
        session.act(step.observation, step.space)
        with torch.no_grad():
            next(getattr(model, component).parameters()).add_(0.01)
        with pytest.raises(ProtocolError, match='stale Trace cache'):
            session.act(step.observation, step.space)
