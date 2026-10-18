"""Legal-candidate scoring compared at public policy and evaluation boundaries."""

import json
import math
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from torch import Tensor, nn

from encoding.tensors import Vocabulary
from game.actions import ActionSpace, CardSelection
from game.observation import Entity, ObservationAdapter, Relation, integer
from policy.contracts import SYMBOLS, ActionScores
from policy.scene_trace import (
    SceneTraceConfig,
    SceneTracePolicy,
    TraceMemory,
    TraceStep,
    _Query,
)
from training.trainer import evaluate, update


class ScalarReferencePolicy(SceneTracePolicy):
    """The previous scoring formula, used only through the public policy API."""

    def _scores(self, memory: TraceMemory, hidden: Tensor,
                queries: list[_Query]) -> ActionScores:
        rows = []
        for request in queries:
            query = hidden[request.batch, request.position]
            if len(request.options) == 1:
                rows.append(query.new_zeros(1))
                continue
            values = torch.cat((self.symbol_head(query),
                                memory.keys[request.scene] @ self.pointer_query(query)
                                / math.sqrt(self.policy_config.dimension)))
            refs = memory.references[request.scene]
            indices = [SYMBOLS.index(token) if token in SYMBOLS
                       else len(SYMBOLS) + refs.index(token) for token in request.options]
            rows.append(values[indices])
        logits = nn.utils.rnn.pad_sequence(rows, batch_first=True, padding_value=-math.inf) if (
            rows) else hidden.new_empty((0, 0))
        return ActionScores(logits, tuple(request.options for request in queries))


def scoring_examples() -> tuple[tuple[TraceStep, ...], ...]:
    root = Path(__file__).parents[1] / 'fixtures/protocol'
    adapter = ObservationAdapter(game_build='24724944', ascension=0)
    raw = json.loads((root / 'card-selection.json').read_text())
    base = TraceStep(adapter.encode(raw['before']), ActionSpace.from_response(raw['before']),
                     tuple(raw['action']))
    power = Entity('selectable-power', 'power',
                   {'kind': 'POWER.TEST', 'stack_type': 'counter', 'power_type': 'buff'},
                   {'amount': integer(1)})
    attribute = Entity('nested-attribute', 'attribute', {'kind': 'strength', 'source': 'instance'},
                       {'amount': integer(2)})
    observation = replace(
        base.observation, entities=(*base.observation.entities, power, attribute),
        relations=(*base.observation.relations, Relation(power.ref, 'effect_of', 'player'),
                   Relation(attribute.ref, 'attribute_of', power.ref)),
    )
    selection = ActionSpace('test', {}, CardSelection({power.ref: 0, attribute.ref: 1}, 0, 2))
    attached = TraceStep(observation, selection,
                         ('select_cards', attribute.ref, power.ref, 'finish'))
    raw = json.loads((root / 'map.json').read_text())
    mapped = TraceStep(adapter.encode(raw['before']), ActionSpace.from_response(raw['before']),
                       tuple(raw['action']))
    forced = replace(base, space=ActionSpace('forced', {('end_turn',):
                     {'cmd': 'action', 'action': 'end_turn', 'args': {}}}), action=('end_turn',))
    card = next(entity for entity in base.observation.entities if entity.entity_type == 'card')
    extras = tuple(replace(card, ref=f'unrelated-card-{i}') for i in range(70))
    larger = replace(base, observation=replace(base.observation,
                                              entities=(*base.observation.entities, *extras)))
    return ((base, mapped, attached, forced), (larger, attached, base))


def scoring_policy(trajectories: Sequence[Sequence[TraceStep]], *, loops: int = 1,
                   reference: bool = False) -> SceneTracePolicy:
    torch.set_num_threads(2)
    config = SceneTraceConfig(
        Vocabulary.from_observations([step.observation for row in trajectories for step in row]),
        dimension=16, heads=2, scene_layers=1, trace_layers=1, summary_tokens=2,
        scene_loops=loops, trace_loops=loops,
    )
    return (ScalarReferencePolicy if reference else SceneTracePolicy)(config)


@pytest.mark.parametrize('loops', [1, 3])
def test_candidate_batches_preserve_scores_loss_gradients_actions_and_metrics(loops: int) -> None:
    trajectories = scoring_examples()
    torch.manual_seed(91)
    model = scoring_policy(trajectories, loops=loops)
    reference = scoring_policy(trajectories, loops=loops, reference=True)
    reference.load_state_dict(model.state_dict())
    actual = model.supervise(model.encode(trajectories))
    expected = reference.supervise(reference.encode(trajectories))
    assert actual.choices == expected.choices
    assert actual.scores.tokens == expected.scores.tokens
    assert actual.action_count == expected.action_count == 6
    torch.testing.assert_close(actual.targets, expected.targets)
    torch.testing.assert_close(actual.scores.logits, expected.scores.logits, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(actual.loss, expected.loss, atol=2e-6, rtol=2e-5)
    torch.autograd.backward(actual.loss)
    torch.autograd.backward(expected.loss)
    for (name, parameter), (other_name, other) in zip(
        model.named_parameters(), reference.named_parameters(), strict=True,
    ):
        assert name == other_name
        if parameter.grad is None or other.grad is None:
            assert parameter.grad is None and other.grad is None, name
        else:
            torch.testing.assert_close(parameter.grad, other.grad, atol=3e-6, rtol=2e-4,
                                       msg=lambda message: f'{name}: {message}')
    model.eval()
    reference.eval()
    with torch.no_grad():
        for row in trajectories:
            memory, original = model.encode([row]), reference.encode([row])
            for t, step in enumerate(row):
                assert step.action is not None
                for j in range(len(step.action)):
                    prefixes = [step.action[:j]]
                    actual_scores = model.score(memory.prefix(0, t + 1), prefixes, [step.space])
                    expected_scores = reference.score(original.prefix(0, t + 1), prefixes,
                                                       [step.space])
                    assert actual_scores.tokens == expected_scores.tokens
                    torch.testing.assert_close(actual_scores.logits, expected_scores.logits,
                                               atol=2e-6, rtol=2e-5)
            for use_cache in (True, False):
                assert model.act_trajectory(memory, use_cache=use_cache) == (
                    reference.act_trajectory(original, use_cache=use_cache))
    metrics, original_metrics = evaluate(model, trajectories), evaluate(reference, trajectories)
    assert metrics['effective_actions'] == original_metrics['effective_actions']
    assert metrics['loss'] == pytest.approx(original_metrics['loss'], rel=2e-5, abs=2e-6)
    assert metrics['by_scene'].keys() == original_metrics['by_scene'].keys()
    for kind in metrics['by_scene']:
        assert metrics['by_scene'][kind] == pytest.approx(original_metrics['by_scene'][kind],
                                                        rel=2e-5, abs=2e-6)


def test_candidate_batches_reduce_small_matrix_dispatches() -> None:
    trajectories = scoring_examples()
    model = scoring_policy(trajectories).eval()
    reference = scoring_policy(trajectories, reference=True).eval()
    reference.load_state_dict(model.state_dict())
    with torch.no_grad():
        memory, original = model.encode(trajectories), reference.encode(trajectories)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as scalar:
            reference.supervise(original)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as batched:
            model.supervise(memory)
    baseline = sum(event.count for event in scalar.key_averages()
                   if event.key in ('aten::mm', 'aten::mv', 'aten::addmm'))
    actual = sum(event.count for event in batched.key_averages()
                 if event.key in ('aten::mm', 'aten::mv', 'aten::addmm'))
    assert actual < baseline


@pytest.mark.parametrize('pointer_only', [True, False])
def test_candidate_gather_preserves_zero_gradients_and_adamw_updates(pointer_only: bool) -> None:
    rows = scoring_examples()
    step = rows[0][1]
    if not pointer_only:
        step = replace(step, space=ActionSpace('symbol-only', {
            (token,): {'cmd': 'action', 'action': token, 'args': {}}
            for token in ('end_turn', 'leave_room')
        }), action=('end_turn',))
    trajectories: list[tuple[TraceStep, ...]] = [(step,)]
    torch.manual_seed(31)
    model = scoring_policy(trajectories)
    reference = scoring_policy(trajectories, reference=True)
    reference.load_state_dict(model.state_dict())
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.1)
    original_optimizer = torch.optim.AdamW(reference.parameters(), lr=0.001, weight_decay=0.1)
    actual = update(model, [optimizer], [trajectories])
    expected = update(reference, [original_optimizer], [trajectories])
    assert actual == pytest.approx(expected, rel=2e-5, abs=2e-6)
    for (name, parameter), (other_name, other) in zip(
        model.named_parameters(), reference.named_parameters(), strict=True,
    ):
        assert name == other_name
        assert (parameter.grad is None) == (other.grad is None), name
        if parameter.grad is not None and other.grad is not None:
            torch.testing.assert_close(parameter.grad, other.grad, atol=3e-6, rtol=2e-4,
                                       msg=lambda message: f'{name}: {message}')
        # AdamW's epsilon amplifies roundoff in theoretically zero attention
        # bias gradients; allow that small step difference, but require exactly
        # the same gradient presence so decay cannot silently disappear.
        torch.testing.assert_close(parameter, other, atol=1e-5, rtol=2e-4,
                                   msg=lambda message: f'{name}: {message}')


def test_single_mixed_query_preserves_candidate_order_scores_and_gradients() -> None:
    step = scoring_examples()[0][2]
    trajectories = [(step,)]
    torch.manual_seed(37)
    model = scoring_policy(trajectories)
    reference = scoring_policy(trajectories, reference=True)
    reference.load_state_dict(model.state_dict())
    actual = model.score(model.encode(trajectories), [('select_cards',)], [step.space])
    expected = reference.score(reference.encode(trajectories), [('select_cards',)], [step.space])
    assert actual.tokens == expected.tokens
    assert actual.tokens[0][0] == 'finish'
    assert set(actual.tokens[0][1:]) == {'nested-attribute', 'selectable-power'}
    torch.testing.assert_close(actual.logits, expected.logits, atol=2e-6, rtol=2e-5)
    target = torch.tensor([actual.tokens[0].index('nested-attribute')])
    torch.autograd.backward(torch.nn.functional.cross_entropy(actual.logits, target))
    torch.autograd.backward(torch.nn.functional.cross_entropy(expected.logits, target))
    for (name, parameter), (other_name, other) in zip(
        model.named_parameters(), reference.named_parameters(), strict=True,
    ):
        assert name == other_name
        assert (parameter.grad is None) == (other.grad is None), name
        if parameter.grad is not None and other.grad is not None:
            torch.testing.assert_close(parameter.grad, other.grad, atol=3e-6, rtol=2e-4,
                                       msg=lambda message: f'{name}: {message}')


@pytest.mark.parametrize(('actions', 'candidates'), [(150, 4), (9, 1000)])
def test_candidate_batches_preserve_query_order_when_work_spans_multiple_groups(
    actions: int, candidates: int,
) -> None:
    base = scoring_examples()[0][0]
    card = next(entity for entity in base.observation.entities if entity.entity_type == 'card')
    cards = tuple(replace(card, ref=f'candidate-{i:04d}') for i in range(candidates))
    step = TraceStep(replace(base.observation, entities=(*base.observation.entities, *cards)),
                     ActionSpace('grouped', {}, CardSelection(
                         {entity.ref: index for index, entity in enumerate(cards)}, 0, 1)),
                     ('select_cards', cards[-1].ref, 'finish'))
    trajectories = [(step,) * actions]
    torch.manual_seed(51)
    model = scoring_policy(trajectories).eval()
    reference = scoring_policy(trajectories, reference=True).eval()
    reference.load_state_dict(model.state_dict())
    with torch.no_grad():
        actual = model.supervise(model.encode(trajectories))
        expected = reference.supervise(reference.encode(trajectories))
    assert actual.action_count == expected.action_count == actions
    assert actual.choices == expected.choices
    assert actual.scores.tokens == expected.scores.tokens
    torch.testing.assert_close(actual.targets, expected.targets)
    torch.testing.assert_close(actual.scores.logits, expected.scores.logits, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(actual.loss, expected.loss, atol=2e-6, rtol=2e-5)


def test_equal_candidate_logits_keep_first_legal_candidate_for_decoding() -> None:
    step = scoring_examples()[0][2]
    trajectories = [(step,)]
    model = scoring_policy(trajectories).eval()
    with torch.no_grad():
        model.pointer_query.weight.zero_()
        model.symbol_head.weight.zero_()
        assert model.symbol_head.bias is not None
        model.symbol_head.bias.zero_()
        memory = model.encode(trajectories)
        scores = model.score(memory, [('select_cards',)], [step.space])
        assert scores.tokens[0][0] == 'finish'
        torch.testing.assert_close(scores.logits, torch.zeros_like(scores.logits))
        assert model.act_trajectory(memory) == [('select_cards', 'finish')]
