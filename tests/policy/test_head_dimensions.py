"""Head width choices preserve complete actions and Trace history contracts."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from torch import nn

from encoding.tensors import Vocabulary
from game.observation import ProtocolError
from policy.scene_trace import PolicySession, SceneTracePolicy, TraceStep
from tests.policy.test_complete_action_distribution import selection
from tests.policy.test_complete_action_value import terminal
from tests.policy.test_crystal_policy import crystal_step, model_for
from tests.policy.test_scene_trace import examples


def test_default_and_explicit_trace_width_preserve_identical_parameters() -> None:
    base, _ = selection()
    config = base.policy_config
    torch.manual_seed(7)
    default = SceneTracePolicy(config)
    torch.manual_seed(7)
    explicit = SceneTracePolicy(replace(
        config, trace_width=config.trace_dimension,
        action_head_dimension=config.trace_dimension,
        value_head_dimension=config.trace_dimension))
    assert isinstance(default.scene_to_trace, nn.Identity)
    assert isinstance(explicit.scene_to_trace, nn.Identity)
    assert isinstance(default.action_head.context, nn.Identity)
    assert isinstance(default.value_head.input, nn.Identity)
    assert isinstance(explicit.action_head.context, nn.Identity)
    assert isinstance(explicit.value_head.input, nn.Identity)
    assert default.state_dict().keys() == explicit.state_dict().keys()
    for name, value in default.state_dict().items():
        torch.testing.assert_close(value, explicit.state_dict()[name], rtol=0, atol=0)


def test_field_widths_preserve_actions_gradients_and_save_load(tmp_path: Path) -> None:
    base, step = selection()
    steps = [step, crystal_step()]
    config = replace(base.policy_config,
                     vocabulary=Vocabulary.from_observations([item.observation for item in steps]),
                     identity_embedding_dim=5, category_embedding_dim=7,
                     number_embedding_dim=6, attribute_dimension=11)
    model = SceneTracePolicy(config).eval()
    expected = model.supervise(model.encode([[item] for item in steps]))
    torch.autograd.backward(expected.loss)
    assert all(torch.isfinite(parameter.grad).all() for parameter in model.parameters()
               if parameter.grad is not None)
    model.save_pretrained(tmp_path)
    restored = SceneTracePolicy.from_pretrained(tmp_path).eval()
    assert restored.policy_config == config
    actual = restored.supervise(restored.encode([[item] for item in steps]))
    torch.testing.assert_close(actual.choice_log_probs, expected.choice_log_probs, rtol=0, atol=0)
    saved = json.loads((tmp_path / 'config.json').read_text())
    saved['architecture'] = 'scene-trace-v14'
    (tmp_path / 'config.json').write_text(json.dumps(saved))
    with pytest.raises(ProtocolError, match='incompatible Scene/Trace checkpoint'):
        SceneTracePolicy.from_pretrained(tmp_path)


@pytest.mark.parametrize('field', [
    'identity_embedding_dim', 'category_embedding_dim', 'number_embedding_dim',
    'attribute_dimension',
])
@pytest.mark.parametrize('invalid', [0, -1, True])
def test_field_widths_require_positive_integers(field: str, invalid: int) -> None:
    base, _ = selection()
    with pytest.raises(ProtocolError, match='positive integer Scene/Trace configuration'):
        if field == 'identity_embedding_dim':
            replace(base.policy_config, identity_embedding_dim=invalid)
        elif field == 'category_embedding_dim':
            replace(base.policy_config, category_embedding_dim=invalid)
        elif field == 'number_embedding_dim':
            replace(base.policy_config, number_embedding_dim=invalid)
        else:
            replace(base.policy_config, attribute_dimension=invalid)


@pytest.mark.parametrize('backend', ['sdpa', 'gdn2'])
def test_inherited_action_heads_preserve_model_identity_and_legacy_load(
    backend: str, tmp_path: Path,
) -> None:
    base, step = selection()
    config = replace(base.policy_config, trace_backend=backend, gdn2_heads=2,
                     gdn2_key_dimension=5, gdn2_value_dimension=7)
    explicit_config = replace(config, action_heads=config.effective_trace_heads)
    torch.manual_seed(7)
    inherited = SceneTracePolicy(config).eval()
    torch.manual_seed(7)
    explicit = SceneTracePolicy(explicit_config).eval()
    assert config.to_dict() == explicit_config.to_dict()
    assert 'action_heads' not in config.to_dict()
    for name, parameter in inherited.state_dict().items():
        torch.testing.assert_close(parameter, explicit.state_dict()[name], rtol=0, atol=0)
    inherited.save_pretrained(tmp_path / 'inherited')
    explicit.save_pretrained(tmp_path / 'explicit')
    assert (tmp_path / 'inherited/config.json').read_bytes() == (
        tmp_path / 'explicit/config.json').read_bytes()
    restored = SceneTracePolicy.from_pretrained(tmp_path / 'inherited').eval()
    assert restored.policy_config.effective_action_heads == config.effective_trace_heads
    assert step.action is not None
    expected = inherited.log_prob(inherited.encode([[step]]), [step.action])
    actual = restored.log_prob(restored.encode([[step]]), [step.action])
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize('backend', ['sdpa', 'gdn2'])
def test_action_heads_are_independent_of_trace_heads_and_roundtrip(
    backend: str, tmp_path: Path,
) -> None:
    base, step = selection()
    config = replace(base.policy_config, trace_backend=backend, trace_heads=4,
                     action_heads=2, gdn2_heads=3, gdn2_key_dimension=5,
                     gdn2_value_dimension=7)
    model = SceneTracePolicy(config).eval()
    assert model.action_head.read.num_heads == 2
    assert model.trace.config.num_attention_heads == (3 if backend == 'gdn2' else 4)
    assert step.action is not None
    memory = model.encode([[step]])
    expected = model.log_prob(memory, [step.action])
    torch.testing.assert_close(expected.sum(), model.supervise(memory).choice_log_probs.sum())
    model.save_pretrained(tmp_path)
    saved = json.loads((tmp_path / 'config.json').read_text())
    assert saved['action_heads'] == 2
    restored = SceneTracePolicy.from_pretrained(tmp_path).eval()
    assert restored.policy_config == config
    torch.testing.assert_close(restored.log_prob(restored.encode([[step]]), [step.action]),
                               expected, rtol=0, atol=0)


@pytest.mark.parametrize('backend,trace_width', [
    ('sdpa', 16), ('sdpa', 48), ('gdn2', 16), ('gdn2', 48), ('gdn2', 15),
])
def test_scene_width_adapter_preserves_actions_history_and_save_load(
    trace_width: int, backend: str, tmp_path: Path,
) -> None:
    base, ordinary = selection()
    crystal = crystal_step()
    steps = [ordinary, crystal]
    config = replace(base.policy_config,
        vocabulary=Vocabulary.from_observations([step.observation for step in steps]),
        trace_width=trace_width, trace_backend=backend,
        action_head_dimension=16 if trace_width == 15 else 0,
        gdn2_heads=2, gdn2_key_dimension=5, gdn2_value_dimension=7)
    model = SceneTracePolicy(config).eval()
    memory = model.encode([[step] for step in steps])
    assert memory.summaries.shape == (2, 1, trace_width)
    assert config.trace_dimension == trace_width
    result = model.supervise(memory)
    for index, step in enumerate(steps):
        assert step.action is not None
        view = memory.prefix(index, 1)
        torch.testing.assert_close(model.log_prob(view, [step.action])[0],
            result.choice_log_probs[[i for i, choice in enumerate(result.choices)
                                    if choice[0] == index]].sum())
        assert PolicySession(model).act(step.observation, step.space) == model.act(
            view, [step.space], use_cache=False)[0]
    (result.loss + result.value_loss).backward()
    assert isinstance(model.scene_to_trace, nn.Linear)
    assert model.scene_to_trace.bias is None
    assert model.scene_to_trace.weight.grad is not None
    assert model.scene_to_trace.weight.grad.count_nonzero() > 0
    model.save_pretrained(tmp_path)
    restored = SceneTracePolicy.from_pretrained(tmp_path).eval()
    assert restored.policy_config == config
    torch.testing.assert_close(restored.encode([[step] for step in steps]).summaries,
                               memory.summaries)


@pytest.mark.parametrize('field', ['action_head_dimension', 'value_head_dimension', 'trace_width',
                                   'action_heads'])
@pytest.mark.parametrize('invalid', [-1, True, 1.5])
def test_head_width_requires_nonnegative_integer(field: str, invalid: int | float) -> None:
    base, _ = selection()
    with pytest.raises(ProtocolError, match=f'{field} must be a nonnegative integer'):
        replace(base.policy_config, **{field: invalid})


def test_action_width_requires_divisibility_by_query_heads() -> None:
    base, _ = selection()
    with pytest.raises(ProtocolError, match='Action head dimension must be divisible'):
        replace(base.policy_config, action_head_dimension=7)
    config = replace(base.policy_config, action_head_dimension=8, value_head_dimension=7)
    assert config.effective_action_head_dimension == 8
    assert config.effective_value_head_dimension == 7
    assert replace(config, action_head_dimension=6, action_heads=3).effective_action_heads == 3
    with pytest.raises(ProtocolError, match='Action head dimension must be divisible'):
        replace(config, action_head_dimension=8, action_heads=3)


def test_trace_width_respects_backend_attention_constraints() -> None:
    base, _ = selection()
    with pytest.raises(ProtocolError, match='Trace dimension must be divisible'):
        replace(base.policy_config, trace_width=15)
    with pytest.raises(ProtocolError, match='must be even for RoPE'):
        replace(base.policy_config, trace_width=24)
    # GDN-2 has independent key/value state widths, so external heads may be odd.
    assert replace(base.policy_config, trace_backend='gdn2', trace_width=24).trace_dimension == 24
    assert replace(base.policy_config, trace_backend='gdn2', trace_width=15,
                   action_head_dimension=16).trace_dimension == 15


@pytest.mark.parametrize('action_dimension,value_dimension', [(8, 7), (64, 48)])
@pytest.mark.parametrize('amp', [False, True])
def test_independent_heads_match_prefix_scores_sampling_and_online_history(
    action_dimension: int, value_dimension: int, amp: bool,
) -> None:
    base, selected = selection()
    observations, spaces, actions = examples()
    ordinary = [TraceStep(o, s, a) for o, s, a in zip(observations, spaces, actions, strict=True)]
    steps = [*ordinary, selected]
    config = replace(base.policy_config,
        vocabulary=Vocabulary.from_observations([step.observation for step in steps]),
        action_head_dimension=action_dimension, value_head_dimension=value_dimension)
    model = SceneTracePolicy(config).eval()
    assert model.action_head.read.embed_dim == action_dimension
    assert model.action_encoder.input.in_features == action_dimension
    assert model.action_encoder.output.out_features == config.trace_dimension
    assert model.crystal_head.tools.embedding_dim == action_dimension
    assert model.value_head.output.in_features == value_dimension
    with torch.autocast('cpu', dtype=torch.bfloat16, enabled=amp):
        memory = model.encode([[step] for step in steps])
        supervision = model.supervise(memory)
        for i, step in enumerate(steps):
            assert step.action is not None
            view = memory.prefix(i, 1)
            hidden, queries = model._sequence(view, [step.action[:-1]])
            for request in queries:
                if request.prefix and request.prefix[0] == 'select_cards':
                    # Selection scores intentionally ignore the chosen subset.
                    continue
                expected = model._candidate_logits(
                    view, request.scene, hidden[request.batch, request.position],
                    request.prefix, request.options)
                actual = model._batch_candidate_logits(view, hidden, [request])[0]
                torch.testing.assert_close(actual, expected, rtol=0.03, atol=0.01)
            for j in range(len(step.action)):
                scores = model.score(view, [step.action[:j]], [step.space])
                row = supervision.choices.index((i, 0, j))
                torch.testing.assert_close(scores.logits[0].float(),
                    supervision.scores.logits[row, :len(scores.tokens[0])].float(),
                    rtol=0.03, atol=0.01)
            sampled, probability = model.sample(view, [step.space], use_cache=False)
            torch.testing.assert_close(probability, model.log_prob(view, sampled),
                                       rtol=0.03, atol=0.01)
            expected_action = model.act(view, [step.space], use_cache=False)[0]
            assert model.act(view, [step.space], use_cache=True)[0] == expected_action
            # Match the online Scene's inference path; duplicate card objects
            # can have tied scores sensitive to different kernel rounding.
            with torch.no_grad():
                online_memory = model.encode([[replace(step, action=None)]])
                expected_online = model.act(online_memory, [step.space], use_cache=False)[0]
                session = PolicySession(model, precision='bf16' if amp else 'fp32')
                assert session.act(step.observation, step.space) == expected_online
            assert session.history_length == 1


@pytest.mark.parametrize('backend', ['sdpa', 'gdn2'])
@pytest.mark.parametrize('amp', [False, True])
def test_projected_heads_backpropagate_and_roundtrip(
    backend: str, amp: bool, tmp_path: Path,
) -> None:
    base, step = selection()
    config = replace(base.policy_config, action_head_dimension=8, value_head_dimension=7,
        trace_backend=backend, gdn2_heads=2, gdn2_key_dimension=5, gdn2_value_dimension=7)
    model = SceneTracePolicy(config)
    model.set_activation_checkpointing(True)
    steps = [[step, terminal(True)], [step, step, terminal(False)]]
    with torch.autocast('cpu', dtype=torch.bfloat16, enabled=amp):
        memory = model.encode(steps)
        result = model.supervise(memory)
        predictions = model.predict_values(memory)
    for logits, prediction in zip(result.value_predictions, predictions, strict=True):
        torch.testing.assert_close(logits, prediction.values, rtol=0.03, atol=0.01)
    (result.loss + result.value_loss).backward()
    assert isinstance(model.action_head.context, nn.Linear)
    assert isinstance(model.value_head.input, nn.Linear)
    for projection in (model.action_head.context, model.value_head.input):
        assert projection.weight.grad is not None
        assert torch.isfinite(projection.weight.grad).all()
        assert projection.weight.grad.count_nonzero() > 0
    model.eval()
    model.save_pretrained(tmp_path)
    restored = SceneTracePolicy.from_pretrained(tmp_path).eval()
    assert restored.policy_config == config
    expected = model.supervise(model.encode(steps))
    actual = restored.supervise(restored.encode(steps))
    torch.testing.assert_close(actual.loss, expected.loss)
    torch.testing.assert_close(actual.value_predictions[0], expected.value_predictions[0])


@pytest.mark.parametrize('amp', [False, True])
def test_crystal_and_ordinary_branches_share_projected_head_width(amp: bool) -> None:
    step = crystal_step()
    base = model_for(step)
    model = SceneTracePolicy(replace(base.policy_config,
        action_head_dimension=8, value_head_dimension=7)).eval()
    discard = next(action for action in step.space.commands if action[0] == 'discard_potion')
    with torch.autocast('cpu', dtype=torch.bfloat16, enabled=amp):
        memory = model.encode([[step], [replace(step, action=discard)]])
        result = model.supervise(memory)
        for i, action in enumerate((step.action, discard)):
            assert action is not None
            view = memory.prefix(i, 1)
            torch.testing.assert_close(-model.log_prob(view, [action])[0],
                -result.choice_log_probs[[j for j, choice in enumerate(result.choices)
                                          if choice[0] == i]].sum(), rtol=0.03, atol=0.01)
            sampled, probabilities = model.sample(view, [step.space])
            torch.testing.assert_close(probabilities, model.log_prob(view, sampled),
                                       rtol=0.03, atol=0.01)
            expected = model.act(view, [step.space], use_cache=False)[0]
            assert PolicySession(model).act(step.observation, step.space) == expected
        assert [len(value.values) for value in model.predict_values(memory)] == [1, 1]
    result.loss.backward()
    # A single decision has no previous action, so its own label cannot train
    # the history encoder. A later decision must train both action contexts.
    assert model.action_encoder.input.weight.grad is None
    with torch.autocast('cpu', dtype=torch.bfloat16, enabled=amp):
        history = model.supervise(model.encode([[step, step], [replace(step, action=discard), step]]))
    history.loss.backward()
    assert model.action_encoder.input.weight.grad is not None
    assert model.crystal_head.coordinate[0].weight.grad is not None
