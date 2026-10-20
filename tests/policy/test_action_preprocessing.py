"""Preprocessed grammars preserve the policy's causal public behavior."""

from dataclasses import replace

import pytest
import torch

from game.actions import ActionSpace
from game.observation import ProtocolError
from policy.scene_trace import SceneTracePolicy, TraceStep
from tests.policy.test_scene_trace import example, policy


def test_forced_action_keeps_history_without_scoring_or_active_loss() -> None:
    original = example()
    space = ActionSpace('forced', {('end_turn',): {
        'cmd': 'action', 'action': 'end_turn', 'args': {}}})
    step = replace(original, space=space, action=('end_turn',))
    model = policy(step)
    memory = model.encode([[step, step]])
    supervised = model.supervise(memory)
    assert supervised.action_count == 0
    assert supervised.choices == ((0, 0, 0), (0, 1, 0))
    assert torch.equal(supervised.scores.logits, torch.zeros(2, 1))
    supervised.loss.backward()
    assert model.action_head.score_key.weight.grad is None
    assert model.action_head.score_query.weight.grad is None
    model.eval()
    assert model.act(memory, [space]) == [('end_turn',)]
    assert model.act(memory, [space], use_cache=False) == [('end_turn',)]
    limited = SceneTracePolicy(replace(model.policy_config, max_trace_tokens=3)).eval()
    with pytest.raises(ProtocolError, match='resource limit'):
        limited.act(limited.encode([[step, step]]), [space])


@pytest.mark.parametrize('loops', [1, 3])
def test_preprocessed_history_matches_public_per_token_reference_loss_gradients_and_actions(
    loops: int,
) -> None:
    import copy
    import json
    from pathlib import Path

    from torch.nn import functional as F

    from encoding.scene_input import SceneInputAdapter
    from encoding.tensors import Vocabulary
    from game.action_structure import ActionStructure
    from game.observation import ObservationAdapter
    from policy.scene_trace import SceneTraceConfig, scene_reference_table
    from tests.policy.test_scene_trace import examples

    observations, spaces, _ = examples()
    observation, ordinary_space = next((observation, space) for observation, space in zip(
        observations, spaces, strict=True) if any(len(tokens) == 3 for tokens in space.commands))
    action = next(tokens for tokens in ordinary_space.commands if len(tokens) == 3)
    adapter = ObservationAdapter(game_build='24724944', ascension=0)
    ordinary = TraceStep(observation, ordinary_space, action)
    raw = json.loads((Path(__file__).parents[1] / 'fixtures/protocol/map.json').read_text())
    map_step = TraceStep(adapter.encode(raw['before']), ActionSpace.from_response(raw['before']),
                         tuple(raw['action']))
    trajectory = [ordinary, example(), map_step, ordinary]
    prepared = []
    for step in trajectory:
        structure = ActionStructure.from_dict(step.space.structure.to_dict())
        assert step.action is not None
        prepared.append(replace(step, space=ActionSpace.from_structure(structure),
                                structure=structure,
                                demonstration=structure.align_demonstration(step.action),
                                reference_table=scene_reference_table(
                                    SceneInputAdapter().encode(step.observation))))
    torch.manual_seed(91)
    torch.set_num_threads(2)
    model = SceneTracePolicy(SceneTraceConfig(
        Vocabulary.from_observations([s.observation for s in trajectory]), dimension=16,
        heads=2, scene_layers=1, trace_layers=1, summary_tokens=2, trace_loops=loops,
        max_trace_tokens=312,
    ))
    reference = copy.deepcopy(model)
    actual_memory = model.encode([prepared])
    actual = model.supervise(actual_memory)
    memory = reference.encode([trajectory])
    losses = []
    active = set()
    for t, step in enumerate(trajectory):
        assert step.action is not None
        for j, token in enumerate(step.action):
            scores = reference.score(memory.prefix(0, t + 1), [step.action[:j]], [step.space])
            row = actual.choices.index((0, t, j))
            torch.testing.assert_close(actual.scores.logits[row, :len(scores.tokens[0])],
                                       scores.logits[0], atol=2e-6, rtol=2e-5)
            if len(scores.tokens[0]) > 1:
                active.add(t)
                target = torch.tensor([scores.tokens[0].index(token)])
                losses.append(F.cross_entropy(scores.logits, target))
    expected = torch.stack(losses).sum() / len(active)
    torch.testing.assert_close(actual.loss, expected)
    actual.loss.backward()
    expected.backward()
    for (name, parameter), (_, other) in zip(model.named_parameters(),
                                            reference.named_parameters(), strict=True):
        assert (parameter.grad is None) == (other.grad is None), name
        if parameter.grad is not None:
            torch.testing.assert_close(parameter.grad, other.grad, atol=2e-5, rtol=2e-4)
    model.eval()
    reference.eval()
    expected_actions = []
    with torch.no_grad():
        for t, step in enumerate(trajectory):
            prefix: tuple[str, ...] = ()
            while step.space.options(prefix):
                scores = reference.score(memory.prefix(0, t + 1), [prefix], [step.space])
                prefix += (scores.tokens[0][int(scores.logits[0].argmax())],)
            expected_actions.append(prefix)
    assert model.act_trajectory(actual_memory) == expected_actions


def test_preprocessed_bindings_reject_wrong_layout_and_demonstration() -> None:
    from game.action_structure import DemonstrationPath

    step = example()
    model = policy(step)
    with pytest.raises(ProtocolError, match='reference table'):
        model.encode([[replace(step, reference_table=('unrelated-observation',))]])
    with pytest.raises(ProtocolError, match='demonstration'):
        model.encode([[replace(step, demonstration=DemonstrationPath(('end_turn',), ()))]] )


def test_encode_rejects_forged_branch_labels_and_reuses_validated_demonstration() -> None:
    from game.action_structure import DemonstrationPath

    step = example()
    assert step.action is not None
    structure = step.space.structure
    path = structure.align_demonstration(step.action)
    assert path.branching_positions
    model = policy(step)
    for invalid in [DemonstrationPath(step.action, ()), replace(path, branching_positions=())]:
        with pytest.raises(ProtocolError, match='demonstration'):
            model.encode([[replace(step, structure=structure, demonstration=invalid)]])
    memory = model.encode([[replace(step, structure=structure, demonstration=path)]])
    assert memory.trajectories[0][0].demonstration is path
    supervised = model.supervise(memory)
    assert supervised.action_count == 1
    assert supervised.loss.item() > 0
