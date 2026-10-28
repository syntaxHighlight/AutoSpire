"""Complete decisions at the public policy and online session seams."""

from dataclasses import replace

import torch

from game.actions import ActionSpace
from policy.scene_trace import PolicySession, TraceStep
from tests.policy.test_scene_trace import example, policy


def test_ordinary_complete_action_occupies_one_history_position() -> None:
    step = example()
    cards = [entity.ref for entity in step.observation.entities if entity.entity_type == 'card']
    space = ActionSpace('ordinary', {
        ('play_card', ref): {'cmd': 'action', 'action': 'play_card', 'args': {'card': ref}}
        for ref in cards[:2]
    })
    step = replace(step, space=space, action=next(iter(space.commands)))
    model = policy(step).eval()
    session = PolicySession(model)
    for expected in (1, 2):
        action = session.act(step.observation, space)
        space.command(action, revision=space.revision)
        assert session.history_length == expected
    memory = model.encode([[step, step]])
    actual = model.supervise(memory)
    assert actual.action_count == 2
    assert torch.isfinite(actual.loss)


def ordinary_target_step() -> tuple[TraceStep, str, str, str, str]:
    from tests.policy.test_scene_trace import examples

    observations, spaces, _ = examples()
    observation, native = next((o, s) for o, s in zip(observations, spaces, strict=True)
                               if any(len(action) == 3 for action in s.commands))
    cards = list(dict.fromkeys(action[1] for action in native.commands if len(action) == 3))[:2]
    target = next(entity for entity in observation.entities if entity.entity_type == 'enemy')
    other = replace(target, ref='alternative-target', numbers={**target.numbers})
    from game.observation import integer
    other = replace(other, numbers={**other.numbers, 'hp': integer(7)})
    observation = replace(observation, entities=tuple(
        replace(entity, categories={**entity.categories, 'kind': 'CARD.BASH'})
        if entity.ref == cards[1] else entity for entity in observation.entities) + (other,))
    space = ActionSpace('conditioned', {
        ('play_card', source, destination): {'cmd': 'action', 'action': 'play_card',
                                            'args': {'card': source, 'target': destination}}
        for source in cards for destination in (target.ref, other.ref)
    })
    return (TraceStep(observation, space, ('play_card', cards[0], target.ref)),
            cards[0], cards[1], target.ref, other.ref)


def test_selected_source_changes_preferences_among_the_same_legal_targets() -> None:
    step, first, second, _, _ = ordinary_target_step()
    model = policy(step).eval()
    memory = model.encode([[step]])
    left = model.score(memory, [('play_card', first)], [step.space])
    right = model.score(memory, [('play_card', second)], [step.space])
    assert left.tokens == right.tokens
    # An additive prefix-dependent constant would leave these odds unchanged.
    assert not torch.allclose(left.logits[:, 0] - left.logits[:, 1],
                              right.logits[:, 0] - right.logits[:, 1], atol=1e-5, rtol=1e-5)


def test_ordinary_sample_probability_matches_teacher_forced_supervision() -> None:
    step, _, _, _, _ = ordinary_target_step()
    model = policy(step).eval()
    memory = model.encode([[step, step]])
    for _ in range(5):
        actions, log_probability = model.sample(memory, [step.space])
        step.space.command(actions[0], revision=step.space.revision)
        torch.testing.assert_close(log_probability, model.log_prob(memory, actions))
        labelled = replace(step, action=actions[0])
        result = model.supervise(model.encode([[labelled]]))
        # Use the matching one-step context for supervision's probability.
        expected = model.log_prob(model.encode([[labelled]]), actions)[0]
        torch.testing.assert_close(result.loss, -expected)


def test_different_complete_history_actions_change_later_scores_without_label_leakage() -> None:
    step, first, second, target, _ = ordinary_target_step()
    model = policy(step).eval()
    alternative = replace(step, action=('play_card', second, target))
    original = model.supervise(model.encode([[step, step]]))
    changed = model.supervise(model.encode([[alternative, step]]))
    own = model.supervise(model.encode([[step, alternative]]))
    first_source = original.choices.index((0, 0, 1))
    later_source = original.choices.index((0, 1, 1))
    torch.testing.assert_close(original.scores.logits[first_source],
                               changed.scores.logits[first_source])
    torch.testing.assert_close(original.scores.logits[later_source], own.scores.logits[later_source])
    assert not torch.allclose(original.scores.logits[later_source],
                              changed.scores.logits[later_source], atol=1e-6, rtol=1e-6)


def test_supervised_update_learns_source_dependent_targets_and_action_history() -> None:
    step, first, second, target, other_target = ordinary_target_step()
    alternative = replace(step, action=('play_card', second, other_target))
    previous = []
    for operation in ('end_turn', 'leave_room'):
        space = ActionSpace(operation, {(operation,): {
            'cmd': 'action', 'action': operation, 'args': {}}})
        previous.append(replace(step, space=space, action=(operation,)))
    trajectories = [[previous[0], step], [previous[1], alternative]]
    model = policy(step)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    initial_memory = model.encode(trajectories)
    before = model.loss(initial_memory).detach()
    previous_summary = initial_memory.summaries.detach().clone()
    previous_objects = initial_memory.objects[0].detach().clone()
    learned = False
    # Both current observations are identical. Predicting their different source
    # labels requires reading the completed action in their different histories.
    for _ in range(50):
        optimizer.zero_grad()
        result = model.supervise(model.encode(trajectories))
        result.loss.backward()
        optimizer.step()
        with torch.no_grad():
            memory = model.encode(trajectories)
            scores = model.score(memory, [('play_card',), ('play_card',)], [step.space] * 2)
            predicted = [options[int(logits.argmax())] for options, logits in zip(
                scores.tokens, scores.logits, strict=True)]
            if predicted == [first, second] and model.loss(memory) < before * 0.65:
                learned = True
                break
    assert learned
    assert not torch.allclose(previous_summary, memory.summaries, atol=1e-5, rtol=1e-5)
    assert not torch.allclose(previous_objects, memory.objects[0], atol=1e-5, rtol=1e-5)
    with torch.no_grad():
        conditioned = [model.score(memory.prefix(i, 2), [('play_card', source)], [step.space])
                       for i, source in enumerate((first, second))]
    assert [scores.tokens[0][int(scores.logits[0].argmax())] for scores in conditioned] == [
        target, other_target]


def test_complete_action_binds_public_selection_order_without_learning_wire_permutations() -> None:
    from game.actions import ActionSpace, CardSelection
    from policy.complete_action import CompleteAction

    unordered = ActionSpace('set', {}, CardSelection(
        {'a': 10, 'z': 2}, 0, 2, selection_order='unordered')).structure
    left = CompleteAction.from_tokens(('select_cards', 'a', 'z', 'finish'), unordered)
    right = CompleteAction.from_tokens(('select_cards', 'z', 'a', 'finish'), unordered)
    assert left == right
    assert left.selection_order == 'unordered'
    assert left.selected == ('z', 'a')
    unknown = ActionSpace('sequence', {}, CardSelection({'a': 10, 'z': 2}, 0, 2)).structure
    assert CompleteAction.from_tokens(('select_cards', 'a', 'z', 'finish'), unknown) != (
        CompleteAction.from_tokens(('select_cards', 'z', 'a', 'finish'), unknown))
