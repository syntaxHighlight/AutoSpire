"""Complete-action probability behaviour through the public policy boundary."""

import json
from dataclasses import replace
from pathlib import Path

import torch

from encoding.tensors import Vocabulary
from game.actions import ActionSpace
from game.observation import ObservationAdapter
from policy.scene_trace import SceneTraceConfig, SceneTracePolicy, TraceStep


def selection() -> tuple[SceneTracePolicy, TraceStep]:
    raw = json.loads((Path(__file__).parents[1] / 'fixtures/protocol/card-selection.json').read_text())
    observation = ObservationAdapter(game_build='24724944', ascension=0).encode(raw['before'])
    space = ActionSpace.from_response(raw['before'])
    torch.manual_seed(91)
    torch.set_num_threads(2)
    model = SceneTracePolicy(SceneTraceConfig(
        Vocabulary.from_observations([observation]), dimension=16, heads=2,
        scene_layers=1, trace_layers=1, summary_tokens=2,
    )).eval()
    return model, TraceStep(observation, space, tuple(raw['action']))


def test_multiselect_keeps_object_and_stop_scores_fixed_after_selection() -> None:
    model, step = selection()
    memory = model.encode([[step]])
    first = model.score(memory, [('select_cards',)], [step.space])
    selected = next(token for token in first.tokens[0] if token != 'finish')
    following = model.score(memory, [('select_cards', selected)], [step.space])
    assert selected not in following.tokens[0]
    assert 'finish' in following.tokens[0]
    for token in following.tokens[0]:
        torch.testing.assert_close(
            following.logits[0, following.tokens[0].index(token)],
            first.logits[0, first.tokens[0].index(token)],
        )


def test_ordered_without_replacement_probability_includes_stop() -> None:
    model, step = selection()
    memory = model.encode([[step]])
    first = model.score(memory, [('select_cards',)], [step.space])
    refs = tuple(token for token in first.tokens[0] if token != 'finish')
    action = ('select_cards', refs[0], refs[1], 'finish')
    logits = {token: first.logits[0, i] for i, token in enumerate(first.tokens[0])}
    remaining = list(first.tokens[0])
    expected = first.logits.sum() * 0
    for token in action[1:]:
        expected = expected + logits[token] - torch.logsumexp(
            torch.stack([logits[item] for item in remaining]), dim=0)
        remaining.remove(token)
    actual = model.log_prob(memory, [action])[0]
    torch.testing.assert_close(actual, expected)
    supervision = model.supervise(model.encode([[replace(step, action=action)]]))
    assert supervision.action_count == 1
    torch.testing.assert_close(supervision.loss, -expected)


def test_sampling_reports_same_complete_action_probability_as_recomputation() -> None:
    model, step = selection()
    memory = model.encode([[step]])
    for _ in range(8):
        actions, probability = model.sample(memory, [step.space])
        step.space.command(actions[0], revision=step.space.revision)
        torch.testing.assert_close(probability, model.log_prob(memory, actions))


def test_cancellation_and_minimum_maximum_have_exact_uniform_probabilities() -> None:
    from game.actions import CardSelection

    model, original = selection()
    assert original.space.selection is not None
    candidates = dict(list(original.space.selection.candidates.items())[:2])
    refs = tuple(candidates)
    space = ActionSpace('bounded-cancel', {}, CardSelection(candidates, 2, 2, True))
    step = replace(original, space=space, action=('select_cards', *refs, 'finish'))
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    memory = model.encode([[step]])
    # At the beginning there are two objects and cancellation. After selecting
    # either object the second object is required; the maximum then forces stop.
    paths = [('select_cards', 'finish'), ('select_cards', *refs, 'finish'),
             ('select_cards', *reversed(refs), 'finish')]
    for path in paths:
        actual = model.log_prob(memory, [path])[0]
        torch.testing.assert_close(actual, -torch.log(torch.tensor(3.0)))
    assert 'finish' not in space.options(('select_cards', refs[0]))
    assert space.options(('select_cards', *refs)) == ('finish',)
    no_cancel = ActionSpace('required', {}, CardSelection(candidates, 2, 2, False))
    required = replace(step, space=no_cancel)
    result = model.supervise(model.encode([[required]]))
    torch.testing.assert_close(result.loss, torch.log(torch.tensor(2.0)))


def test_bf16_sampling_and_complete_probability_recomputation_agree() -> None:
    model, step = selection()
    with torch.autocast('cpu', dtype=torch.bfloat16):
        memory = model.encode([[step]])
        for _ in range(4):
            actions, probability = model.sample(memory, [step.space])
            recomputed = model.log_prob(memory, actions)
            assert probability.dtype == recomputed.dtype == torch.float32
            torch.testing.assert_close(probability, recomputed, atol=0.01, rtol=0.01)
