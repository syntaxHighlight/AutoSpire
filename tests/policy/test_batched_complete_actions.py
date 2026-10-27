"""Bounded conditional batches match the previous public policy distribution."""

from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import replace

import pytest
import torch
from torch import Tensor

from encoding.tensors import Vocabulary
from game.actions import ActionSpace
from policy.complete_action import ActionRole, CompleteAction
from policy.scene_trace import (
    PolicyStep,
    SceneTraceConfig,
    SceneTracePolicy,
    TraceMemory,
    TraceStep,
    _Query,
)
from tests.policy.test_complete_actions import ordinary_target_step
from tests.policy.test_policy_session import _step
from tests.policy.test_scene_trace import example


class ScalarReferencePolicy(SceneTracePolicy):
    """Pre-batching scoring retained in tests only, through public policy APIs."""

    def _action_components_many(
        self, memory: TraceMemory,
        actions: Sequence[tuple[int, PolicyStep, tuple[str, ...]]],
    ) -> tuple[list[Tensor], list[tuple[ActionRole, ...]]]:
        components: list[Tensor] = []
        roles: list[tuple[ActionRole, ...]] = []
        for scene, step, action in actions:
            complete = CompleteAction.from_tokens(action, step.structure or step.space.structure)
            tokens = (complete.operation, *(item.reference for item in complete.references))
            components.append(torch.stack([
                self._action_input(memory, scene, token, index)
                for index, token in enumerate(tokens)]))
            roles.append(('operation', *(item.role for item in complete.references)))
        return components, roles

    def _score_rows(self, memory: TraceMemory, hidden: Tensor,
                    queries: list[_Query]) -> list[Tensor]:
        rows = []
        selections: dict[tuple[int, int, int], tuple[tuple[str, ...], Tensor]] = {}
        for request in queries:
            if len(request.options) == 1:
                rows.append(hidden.new_zeros(1))
                continue
            if request.prefix and request.prefix[0] == 'select_cards':
                key = request.batch, request.position, request.scene
                if key not in selections:
                    selections[key] = self._selection_scores(
                        memory, request.scene, hidden[request.batch, request.position])
                options, scores = selections[key]
                indices = torch.tensor([options.index(token) for token in request.options],
                                       device=scores.device)
                rows.append(scores.index_select(0, indices))
                continue
            rows.append(self._candidate_logits(
                memory, request.scene, hidden[request.batch, request.position],
                request.prefix, request.options))
        return rows


def _examples() -> list[list[TraceStep]]:
    ordinary, _, _, _, _ = ordinary_target_step()
    selection = example()
    card = next(entity for entity in selection.observation.entities if entity.entity_type == 'card')
    larger = replace(selection, observation=replace(selection.observation, entities=(
        *selection.observation.entities, replace(card, ref='batch-extra-card'))))
    forced = replace(selection, space=ActionSpace('forced', {('end_turn',): {
        'cmd': 'action', 'action': 'end_turn', 'args': {}}}), action=('end_turn',))
    symbols = replace(selection, space=ActionSpace('symbols', {
        (operation,): {'cmd': 'action', 'action': operation, 'args': {}}
        for operation in ('end_turn', 'leave_room')
    }), action=('end_turn',))
    return [[ordinary, selection, forced, symbols, larger, _step('terminal')],
            [larger, ordinary, selection]]


def _models(rows: list[list[TraceStep]]) -> tuple[SceneTracePolicy, ScalarReferencePolicy]:
    torch.manual_seed(919)
    torch.set_num_threads(2)
    config = SceneTraceConfig(
        Vocabulary.from_observations([step.observation for row in rows for step in row]),
        dimension=16, heads=2, summary_tokens=2, trace_heads=2,
        scene_layers=1, trace_layers=1, scene_loops=1, trace_loops=1,
    )
    actual, reference = SceneTracePolicy(config), ScalarReferencePolicy(config)
    reference.load_state_dict(actual.state_dict())
    return actual, reference


@pytest.mark.parametrize('amp', [False, True])
@pytest.mark.parametrize('checkpointed', [False, True])
def test_batched_conditionals_match_scalar_scores_losses_and_all_parameter_gradients(
    amp: bool, checkpointed: bool,
) -> None:
    rows = _examples()
    actual, reference = _models(rows)
    actual.set_activation_checkpointing(checkpointed)
    reference.set_activation_checkpointing(checkpointed)
    with torch.autocast('cpu', dtype=torch.bfloat16) if amp else nullcontext():
        result = actual.supervise(actual.encode(rows))
        expected = reference.supervise(reference.encode(rows))
    assert result.scores.tokens == expected.scores.tokens
    assert result.choices == expected.choices
    torch.testing.assert_close(result.targets, expected.targets)
    tolerance = {'atol': 0.003, 'rtol': 0.02} if amp else {'atol': 3e-6, 'rtol': 3e-5}
    torch.testing.assert_close(result.scores.logits, expected.scores.logits, **tolerance)
    torch.testing.assert_close(result.loss, expected.loss, **tolerance)
    torch.testing.assert_close(result.value_loss, expected.value_loss, **tolerance)
    left = torch.autograd.grad(result.loss + result.value_loss, tuple(actual.parameters()),
                               allow_unused=True)
    right = torch.autograd.grad(expected.loss + expected.value_loss, tuple(reference.parameters()),
                                allow_unused=True)
    for (name, _), gradient, original in zip(actual.named_parameters(), left, right, strict=True):
        assert (gradient is None) == (original is None), name
        if gradient is not None and original is not None:
            torch.testing.assert_close(gradient, original, **tolerance,
                                       msg=lambda message: f'{name}: {message}')
    # Public prefix scoring must also retain the same distribution when the
    # current query has ancestors but no teacher-forced intermediate queries.
    with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16) if amp else nullcontext():
        for row in rows:
            for index, step in enumerate(row):
                if step.space.terminal:
                    continue
                assert step.action is not None
                prefix = step.action[:-1]
                actual_scores = actual.score(actual.encode([row[:index + 1]]), [prefix], [step.space])
                expected_scores = reference.score(reference.encode([row[:index + 1]]),
                                                   [prefix], [step.space])
                assert actual_scores.tokens == expected_scores.tokens
                torch.testing.assert_close(actual_scores.logits, expected_scores.logits, **tolerance)


def test_bounded_conditionals_reduce_small_linear_dispatches() -> None:
    rows = _examples()
    rows = [rows[0][:-1] * 5, rows[1] * 5]
    actual, reference = _models(rows)
    memory, original = actual.encode(rows), reference.encode(rows)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as scalar:
        reference.supervise(original)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as batched:
        actual.supervise(memory)
    baseline = sum(event.count for event in scalar.key_averages() if event.key == 'aten::linear')
    calls = sum(event.count for event in batched.key_averages() if event.key == 'aten::linear')
    assert calls < baseline * 0.65


def test_repeated_object_roles_keep_history_and_accumulate_all_gradients() -> None:
    ordinary, source, _, destination, _ = ordinary_target_step()
    space = ActionSpace('repeated-object-roles', {
        ('play_card', source, target): {'cmd': 'action', 'action': 'play_card',
                                      'args': {'card': source, 'target': target}}
        for target in (source, destination)
    })
    repeated = replace(ordinary, space=space, action=('play_card', source, source))
    rows = [[repeated, ordinary], [ordinary, repeated]]
    actual, reference = _models(rows)
    result = actual.supervise(actual.encode(rows))
    expected = reference.supervise(reference.encode(rows))
    torch.testing.assert_close(result.scores.logits, expected.scores.logits,
                               atol=3e-6, rtol=3e-5)
    torch.testing.assert_close(result.loss, expected.loss, atol=3e-6, rtol=3e-5)
    gradients = torch.autograd.grad(result.loss, tuple(actual.parameters()), allow_unused=True)
    originals = torch.autograd.grad(expected.loss, tuple(reference.parameters()), allow_unused=True)
    for gradient, original in zip(gradients, originals, strict=True):
        assert (gradient is None) == (original is None)
        if gradient is not None and original is not None:
            torch.testing.assert_close(gradient, original, atol=3e-6, rtol=3e-5)


def test_complete_action_rows_keep_order_across_multiple_bounded_head_batches() -> None:
    step = example()
    assert step.space.selection is not None
    refs = tuple(step.space.selection.candidates)
    row = [replace(step, action=('select_cards', refs[index % len(refs)], 'finish'))
           for index in range(140)]
    actual, reference = _models([row])
    # This exceeds the query and object-slot budgets after the first full-map
    # Scene. Every context must still use its own history and legal candidates.
    with torch.no_grad():
        result = actual.supervise(actual.encode([row]))
        expected = reference.supervise(reference.encode([row]))
    assert result.action_count == expected.action_count == 140
    assert result.choices == expected.choices
    assert result.scores.tokens == expected.scores.tokens
    torch.testing.assert_close(result.scores.logits, expected.scores.logits, atol=3e-6, rtol=3e-5)
    torch.testing.assert_close(result.loss, expected.loss, atol=3e-6, rtol=3e-5)


def test_empty_and_single_object_contexts_preserve_independent_scores_and_gradients() -> None:
    step = example()
    space = ActionSpace('object-free-operations', {
        (operation,): {'cmd': 'action', 'action': operation, 'args': {}}
        for operation in ('end_turn', 'leave_room')
    })
    rows = [[replace(step, space=space, action=('end_turn',))] for _ in range(2)]
    actual, reference = _models(rows)
    # TraceMemory is the public boundary for scoring. Ordinary Scene inputs
    # require context/player records; this object-free memory also exercises
    # the supported no-object conditional path independently of that adapter.
    def memory(model: SceneTracePolicy) -> TraceMemory:
        encoded = model.encode(rows)
        return replace(encoded, objects=tuple(item[:index] for index, item in enumerate(
            encoded.objects)), references=tuple(item[:index] for index, item in enumerate(
                encoded.references)))

    result = actual.supervise(memory(actual))
    expected = reference.supervise(memory(reference))
    torch.testing.assert_close(result.scores.logits, expected.scores.logits,
                               atol=3e-6, rtol=3e-5)
    left = torch.autograd.grad(result.loss, tuple(actual.parameters()), allow_unused=True)
    right = torch.autograd.grad(expected.loss, tuple(reference.parameters()), allow_unused=True)
    for (name, _), gradient, original in zip(actual.named_parameters(), left, right, strict=True):
        assert (gradient is None) == (original is None), name
        if gradient is not None and original is not None:
            torch.testing.assert_close(gradient, original, atol=3e-6, rtol=3e-5,
                                       msg=lambda message: f'{name}: {message}')


def test_generic_deep_prefixes_keep_independent_public_scores_and_probabilities() -> None:
    ordinary, first, second, target, other = ordinary_target_step()
    space = ActionSpace('deep-generic-structure', {
        ('choose_option', source, second, destination, tail): {
            'cmd': 'action', 'action': 'choose_option',
            'args': {'source': source, 'destination': destination, 'target': tail}}
        for source in (first, second)
        for destination in (target, other)
        for tail in (first, target)
    })
    step = replace(ordinary, space=space, action=None)
    actual, reference = _models([[step]])
    memory, original = actual.encode([[step]]), reference.encode([[step]])
    for source in (first, second):
        for prefix in (('choose_option', source, second),
                       ('choose_option', source, second, target)):
            result = actual.score(memory, [prefix], [space])
            expected = reference.score(original, [prefix], [space])
            assert result.tokens == expected.tokens
            torch.testing.assert_close(result.logits, expected.logits, atol=3e-6, rtol=3e-5)
        action = ('choose_option', source, second, target, first)
        torch.testing.assert_close(actual.log_prob(memory, [action]),
                                   reference.log_prob(original, [action]), atol=3e-6, rtol=3e-5)


def test_supervision_choice_statistics_agree_with_explicit_public_scores() -> None:
    rows = _examples()
    actual, _ = _models(rows)
    result = actual.supervise(actual.encode(rows))
    probabilities = result.choice_log_probs
    correct = result.choice_correct
    dense = result.scores.logits.float()
    expected = dense.log_softmax(-1).gather(1, result.targets[:, None]).squeeze(1)
    torch.testing.assert_close(probabilities, expected, atol=3e-6, rtol=3e-5)
    torch.testing.assert_close(correct, dense.argmax(-1).eq(result.targets))
    torch.testing.assert_close(result.loss_sum, -probabilities.sum(), atol=3e-6, rtol=3e-5)


def test_supervision_reduces_narrow_and_wide_candidates_in_separate_capacity_buckets() -> None:
    ordinary, _, _, _, _ = ordinary_target_step()
    card = next(entity for entity in ordinary.observation.entities if entity.entity_type == 'card')
    extras = tuple(replace(card, ref=f'wide-choice-{index}') for index in range(65))
    space = ActionSpace('wide-choices', {
        ('choose_option', entity.ref): {'cmd': 'choose_option', 'option_index': index}
        for index, entity in enumerate(extras)
    })
    wide = replace(ordinary, observation=replace(ordinary.observation, entities=(
        *ordinary.observation.entities, *extras)), space=space,
        action=('choose_option', extras[-1].ref))
    rows = [[ordinary] * 7 + [wide]]
    actual, reference = _models(rows)
    memory = actual.encode(rows)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],
                                record_shapes=True) as profile:
        result = actual.supervise(memory)
    # The public supervise call normalizes capacities 2 and 128.
    # A 65-wide global table would reveal the old cross-query padding path.
    shapes = [event.input_shapes[0] for event in profile.events()
              if event.name == 'aten::argmax' and len(event.input_shapes[0]) == 2]
    assert {shape[1] for shape in shapes} == {2, 128}
    assert all(shape[0] <= 128 and shape[0] & (shape[0] - 1) == 0 for shape in shapes)
    expected = reference.supervise(reference.encode(rows))
    torch.testing.assert_close(result.loss, expected.loss, atol=3e-6, rtol=3e-5)
    # Dense ActionScores remain available on explicit request, in query order.
    assert result.scores.logits.shape == (len(result.choices), 65)
    assert result.scores.tokens == expected.scores.tokens
    torch.testing.assert_close(result.scores.logits, expected.scores.logits, atol=3e-6, rtol=3e-5)


@pytest.mark.parametrize('dtype,amp', [(torch.float32, False), (torch.float32, True),
                                      (torch.bfloat16, True)])
def test_policy_supervision_supports_explicit_and_autocast_precision(
    dtype: torch.dtype, amp: bool,
) -> None:
    rows = _examples()
    actual, _ = _models(rows)
    # Explicit BF16 weights still use AMP: semantic numeric features are FP32.
    actual.to(dtype=dtype)
    with torch.autocast('cpu', dtype=torch.bfloat16, enabled=amp):
        result = actual.supervise(actual.encode(rows))
    assert torch.isfinite(result.loss)
    result.loss.backward()
    gradients = [parameter.grad for parameter in actual.parameters() if parameter.grad is not None]
    assert gradients and all(torch.isfinite(gradient).all() for gradient in gradients)


@pytest.mark.parametrize('scalar', [False, True])
def test_confident_policy_sampling_recomputation_and_supervision_agree(scalar: bool) -> None:
    step = _examples()[0][3]  # Two operation-only commands; no object-score ambiguity.
    models = _models([[step]])
    model = models[int(scalar)].eval()
    with torch.no_grad():
        memory = model.encode([[step]])
        scores = model.score(memory, [()], [step.space]).logits[0]
        margin = (scores.max() - scores.min()).item()
        model.action_head.score_key.weight.mul_(18. / margin)
        actions, sampled = model.sample(memory, [step.space], use_cache=False)
    selected = replace(step, action=actions[0])
    memory = model.encode([[selected]])
    result = model.supervise(memory)
    assert result.loss > 0
    assert sampled[0] < 0
    torch.testing.assert_close(sampled, model.log_prob(memory, actions), rtol=1e-5, atol=0)
    torch.testing.assert_close(result.loss, -sampled[0], rtol=1e-5, atol=0)
    gradient, = torch.autograd.grad(result.loss, model.action_head.score_key.weight)
    assert gradient.abs().max() > 0
