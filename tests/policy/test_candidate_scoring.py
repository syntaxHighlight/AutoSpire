"""Legal-prefix scoring through the complete-action policy boundary."""


import pytest
import torch
from torch.nn import functional as F

from encoding.tensors import Vocabulary
from game.actions import ActionSpace
from policy.scene_trace import SceneTraceConfig, SceneTracePolicy, TraceStep
from tests.policy.test_scene_trace import examples


@pytest.mark.parametrize('loops', [1, 3])
def test_supervision_matches_each_public_prefix_score_and_complete_log_probability(loops: int) -> None:
    observations, spaces, actions = examples()
    steps = [TraceStep(o, s, a) for o, s, a in zip(observations, spaces, actions, strict=True)]
    torch.manual_seed(91)
    torch.set_num_threads(2)
    model = SceneTracePolicy(SceneTraceConfig(
        Vocabulary.from_observations(observations), dimension=16, heads=2,
        scene_layers=1, trace_layers=1, summary_tokens=2, trace_loops=loops,
    )).eval()
    with torch.no_grad():
        memory = model.encode([[step] for step in steps])
        supervision = model.supervise(memory)
        loss_terms = []
        for i, step in enumerate(steps):
            assert step.action is not None
            view = memory.prefix(i, 1)
            for j, token in enumerate(step.action):
                scores = model.score(view, [step.action[:j]], [step.space])
                row = supervision.choices.index((i, 0, j))
                assert scores.tokens[0] == supervision.scores.tokens[row]
                torch.testing.assert_close(scores.logits[0],
                                           supervision.scores.logits[row, :len(scores.tokens[0])],
                                           atol=2e-6, rtol=2e-5)
                if len(scores.tokens[0]) > 1:
                    loss_terms.append(F.cross_entropy(scores.logits,
                        torch.tensor([scores.tokens[0].index(token)])))
            expected = model.log_prob(view, [step.action])[0]
            selected = [row for row, choice in enumerate(supervision.choices) if choice[0] == i]
            actual = sum(F.log_softmax(supervision.scores.logits[row], dim=-1)[
                supervision.targets[row]] for row in selected)
            torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(supervision.loss_sum, torch.stack(loss_terms).sum())
        for use_cache in (False, True):
            decoded = model.act(memory, spaces, use_cache=use_cache)
            for action, space in zip(decoded, spaces, strict=True):
                space.command(action, revision=space.revision)


def test_equal_candidate_scores_keep_first_legal_candidate_for_decoding() -> None:
    observations, _, _ = examples()
    space = ActionSpace('equal', {
        (token,): {'cmd': 'action', 'action': token, 'args': {}}
        for token in ('end_turn', 'leave_room')
    })
    step = TraceStep(observations[0], space, ('end_turn',))
    model = SceneTracePolicy(SceneTraceConfig(
        Vocabulary.from_observations([step.observation]), dimension=16, heads=2,
        scene_layers=1, trace_layers=1, summary_tokens=2,
    )).eval()
    with torch.no_grad():
        model.action_head.score_query.weight.zero_()
        memory = model.encode([[step]])
        scores = model.score(memory, [()], [space])
        torch.testing.assert_close(scores.logits, torch.zeros_like(scores.logits))
        assert model.act(memory, [space]) == [(scores.tokens[0][0],)]
