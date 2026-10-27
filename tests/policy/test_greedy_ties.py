"""Greedy deployment and supervision resolve exact ties by public commands."""

import copy
from collections.abc import Sequence
from dataclasses import replace
from unittest.mock import patch

import pytest
import torch
from torch import Tensor
from torch.nn import functional as F

from game.action_structure import ActionStructure
from game.actions import ActionSpace, CardSelection
from policy.greedy import greedy_argmax
from policy.inference_decode import decode_actions
from policy.query_buckets import QueryBucket, QueryScores, ScoreRow
from policy.scene_trace import TraceMemory, TraceStep, _Query
from tests.policy.test_batch_accuracy import zero_parameters
from tests.policy.test_complete_actions import ordinary_target_step
from tests.policy.test_inference_decode import _hidden
from tests.policy.test_scene_trace import example, policy


def _rename(step: TraceStep, refs: dict[str, str]) -> TraceStep:
    observation = replace(step.observation, entities=tuple(
        replace(entity, ref=refs.get(entity.ref, entity.ref))
        for entity in step.observation.entities), relations=tuple(
            replace(edge, source=refs.get(edge.source, edge.source),
                    target=refs.get(edge.target, edge.target)) for edge in step.observation.relations))
    selection = step.space.selection
    space = ActionSpace(step.space.revision, {
        tuple(refs.get(token, token) for token in tokens): command
        for tokens, command in step.space.commands.items()
    }, None if selection is None else replace(selection, candidates={
        refs.get(ref, ref): index for ref, index in selection.candidates.items()}))
    action = None if step.action is None else tuple(refs.get(token, token) for token in step.action)
    return TraceStep(observation, space, action)


def _ordinary() -> tuple[TraceStep, TraceStep]:
    step, first, second, target, other = ordinary_target_step()
    entities = {entity.ref: entity for entity in step.observation.entities}
    prototypes = {second: entities[first], other: entities[target]}
    observation = replace(step.observation, entities=tuple(
        replace(entity, categories=prototypes[entity.ref].categories,
                numbers={**prototypes[entity.ref].numbers, 'position': entity.numbers['position']})
        if entity.ref in prototypes else entity for entity in step.observation.entities))
    space = ActionSpace('ties', {
        ('play_card', source, destination): {
            'cmd': 'action', 'action': 'play_card',
            'args': {'card_index': source_index, 'target_index': target_index}}
        for source, source_index in ((first, 2), (second, 10))
        for destination, target_index in ((target, 2), (other, 10))})
    step = TraceStep(observation, space, ('play_card', first, target))
    return (_rename(step, {first: 'a-source', second: 'z-source',
                           target: 'a-target', other: 'z-target'}),
            _rename(step, {first: 'z-source', second: 'a-source',
                           target: 'z-target', other: 'a-target'}))


def _selection(minimum: int) -> tuple[TraceStep, TraceStep]:
    original = example()
    assert original.space.selection is not None
    first, second = tuple(original.space.selection.candidates)[:2]
    prototype = next(entity for entity in original.observation.entities if entity.ref == first)
    observation = replace(original.observation, entities=tuple(
        replace(entity, categories=prototype.categories,
                numbers={**prototype.numbers, 'position': entity.numbers['position']})
        if entity.ref == second else entity for entity in original.observation.entities))
    space = ActionSpace('ties', {}, CardSelection({first: 2, second: 10}, minimum, 2))
    step = TraceStep(observation, space, ('select_cards', first, second, 'finish'))
    return (_rename(step, {first: 'a-card', second: 'z-card'}),
            _rename(step, {first: 'z-card', second: 'a-card'}))


@pytest.mark.parametrize('kind', ['ordinary', 'selection', 'cancelable-selection'])
def test_refs_cannot_change_tied_scalar_batch_or_offline_greedy(kind: str) -> None:
    steps = _ordinary() if kind == 'ordinary' else _selection(1 if kind == 'selection' else 0)
    model = policy(steps[0]).eval()
    zero_parameters(model)
    # Existing grammar payloads and cached legal option positions remain intact.
    steps = tuple(replace(step, structure=ActionStructure.from_dict(step.space.structure.to_dict()))
                  for step in steps)
    memory = model.encode([[step] for step in steps])
    with torch.no_grad():
        hidden = _hidden(model, memory)
        actions, probabilities = decode_actions(
            model, memory, [indices[-1] for indices in memory.scene_indices], hidden,
            sample=False, generators=[None, None])
        scalar = [model._decode_action(memory.prefix(index, 1), 1, None,
                                      hidden[index:index + 1, None]) for index in range(2)]
        offline = model.act(memory, [step.space for step in steps])
    commands = [step.space.command(action, revision=step.space.revision)
                for step, action in zip(steps, actions, strict=True)]
    expected_args = {'card_index': 2, 'target_index': 2} if kind == 'ordinary' else {'indices': '2,10'}
    assert commands[0]['args'] == commands[1]['args'] == expected_args
    assert scalar == offline == actions
    torch.testing.assert_close(probabilities, model.log_prob(memory, actions))
    result = model.supervise(memory)
    assert result.choice_correct.all()
    if kind == 'ordinary':
        # Accuracy diagnostics reuse the deployed tie rule, while the raw first
        # argmax diagnostic still describes the uniform score table.
        assert result.action_head_collapse_counts[:, 4].tolist() == [1., 1.]
        assert result.action_head_collapse_counts[:, 3].tolist() == [2., 2.]


@pytest.mark.parametrize('layout', ['ragged', 'override'])
def test_custom_training_score_rows_follow_deployed_greedy_ranks(layout: str) -> None:
    steps = _ordinary()
    model = policy(steps[0])
    zero_parameters(model)
    original = model._score_rows

    def score_rows(memory: TraceMemory, hidden: Tensor,
                   queries: list[_Query]) -> Sequence[ScoreRow]:
        rows = original(memory, hidden, queries)
        if layout == 'ragged':
            return tuple(rows)
        return QueryScores(len(rows), (), overrides=dict(enumerate(rows)))

    with patch.object(model, '_score_rows', side_effect=score_rows):
        result = model.supervise(model.encode([[step] for step in steps]))
    assert result.choice_correct.all()


def test_strictly_larger_raw_logits_win_even_when_log_probabilities_round_to_a_tie() -> None:
    step = _ordinary()[1]
    model = policy(step).eval()
    zero_parameters(model)
    memory = model.encode([[step]])
    # This positive difference vanishes when log_softmax subtracts log(2).
    delta = torch.finfo(torch.float32).tiny

    def scalar_scores(query: Tensor, candidates: Tensor) -> Tensor:
        return query.new_tensor([delta, 0.])

    def batch_scores(query: Tensor, candidates: Tensor) -> Tensor:
        return query.new_tensor([[delta, 0.]]).expand(len(query), -1)

    assert F.log_softmax(torch.tensor([delta, 0.]), -1).unique().numel() == 1
    with torch.no_grad(), patch.object(model.action_head, 'scores', side_effect=scalar_scores), \
            patch.object(model.action_head, 'scores_batch', side_effect=batch_scores):
        hidden = _hidden(model, memory)
        scalar = model._decode_action(memory, 1, None, hidden[:, None])
        actions, _ = decode_actions(model, memory, [memory.scene_indices[0][-1]], hidden,
                                    sample=False, generators=[None])
    assert actions == [scalar]
    assert step.space.command(scalar, revision=step.space.revision)['args'] == {
        'card_index': 10, 'target_index': 10}


@pytest.mark.parametrize('device', ['cpu', 'mps'])
def test_ranked_bucket_changes_only_exact_tie_correctness_and_preserves_loss_gradients(
    device: str,
) -> None:
    if device == 'mps' and not torch.backends.mps.is_available():
        pytest.skip('MPS unavailable')
    values = torch.tensor([[1., 1., 8., 99.], [0., 0., 0., 0.],
                           [2., 2., 1., 99.]], device=device)
    actual = values.clone().requires_grad_()
    reference = values.clone().requires_grad_()
    targets = [1, 1, 2]
    ranks = [(2, 0, 1), (2, 0, 1), (2, 0, 1)]
    bucket = QueryBucket.create(actual, (2, -1, 0), (3, 0, 3))
    baseline = QueryBucket.create(reference, (2, -1, 0), (3, 0, 3))
    probabilities, correct = bucket.selected_statistics(targets, ranks=ranks)
    expected, old_correct = baseline.selected_statistics(targets)
    assert correct.tolist() == [True, True, True]
    assert old_correct.tolist() == [True, True, False]
    torch.testing.assert_close(probabilities, expected, atol=0, rtol=0)
    probabilities.sum().backward()
    expected.sum().backward()
    torch.testing.assert_close(actual.grad, reference.grad, atol=0, rtol=0)
    # A strict winner defeats rank; invalid padded logits are never contenders.
    assert greedy_argmax(torch.tensor([[1., 2., 2.]], device=device), [(0, 2, 1)]).item() == 2


@pytest.mark.parametrize('amp', [False, True])
def test_full_training_loss_and_gradients_equal_pre_fix_argmax(amp: bool) -> None:
    step = _ordinary()[1]
    model = policy(step)
    reference = copy.deepcopy(model)

    def previous_argmax(logits: Tensor, ranks: Sequence[Sequence[int]]) -> Tensor:
        return logits.argmax(-1)

    with torch.autocast('cpu', dtype=torch.bfloat16, enabled=amp):
        actual = model.supervise(model.encode([[step, step]]))
        with patch('policy.scene_trace.greedy_argmax', side_effect=previous_argmax), \
                patch('policy.query_buckets.greedy_argmax', side_effect=previous_argmax):
            expected = reference.supervise(reference.encode([[step, step]]))
    torch.testing.assert_close(actual.loss, expected.loss, atol=0, rtol=0)
    torch.testing.assert_close(actual.choice_log_probs, expected.choice_log_probs, atol=0, rtol=0)
    actual.loss.backward()
    expected.loss.backward()
    for (name, parameter), (_, original) in zip(model.named_parameters(),
                                                reference.named_parameters(), strict=True):
        assert (parameter.grad is None) == (original.grad is None), name
        if parameter.grad is not None:
            torch.testing.assert_close(parameter.grad, original.grad, atol=0, rtol=0)

