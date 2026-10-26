"""Inference boundaries reuse a bounded graph set across shape/layout changes."""

import os
from collections import Counter
from collections.abc import Callable

import pytest
import torch
from torch import Tensor

from policy.complete_action import CompleteActionEncoder, ConditionalActionHead
from policy.scene_trace import PolicySession, SceneTracePolicy
from tests.policy.test_inference_decode import _case


def test_inference_boundaries_reuse_specialized_graphs(monkeypatch: pytest.MonkeyPatch) -> None:
    torch._dynamo.reset()
    torch.set_num_threads(2)
    captures: Counter[str] = Counter()
    read_shapes: set[tuple[int, int]] = set()
    compile_tensor = torch.compile

    def compile_stage[**P, R](function: Callable[P, R], **options: object) -> Callable[P, R]:
        def backend(graph: torch.fx.GraphModule, inputs: list[Tensor]) -> Callable[..., object]:
            captures[function.__name__] += 1
            return graph.forward

        compiled: Callable[P, R] = compile_tensor(function, backend=backend,
                                                  fullgraph=True, dynamic=True)

        def invoke(*args: P.args, **kwargs: P.kwargs) -> R:
            if function.__name__ == '_read_batch':
                query, key = args[:2]
                assert isinstance(query, Tensor) and isinstance(key, Tensor)
                read_shapes.add((len(query), key.shape[2]))
            return compiled(*args, **kwargs)

        return invoke

    monkeypatch.setattr(torch, 'compile', compile_stage)
    head = ConditionalActionHead(16, 8, 2).eval()
    encoder = CompleteActionEncoder(16, 8).eval()
    model, _ = _case()
    head.set_inference_compilation(True)
    encoder.set_compilation(True)
    model.scene.set_compilation(True)
    original_keys = tuple(head.state_dict())
    cases = (
        (1, 1, 1, 1), (3, 4, 4, 4), (2, 2, 2, 2),
        (1, 0, 1, 1), (3, 0, 2, 2), (1, 4, 4, 4),
        (2, 1, 1, 1), (2, 0, 1, 1), (1, 2, 2, 2),
    )
    warmed: Counter[str] = Counter()
    try:
        with torch.inference_mode():
            for index, (batch, objects, candidates, length) in enumerate(
                (*cases, *reversed(cases)),
            ):
                # Online active-row selection also produces contiguous offset views.
                context = torch.randn(batch + 1, 16)[1:]
                raw = torch.randn(batch + 1, objects, 8)[1:]
                context_before = context.clone()
                expected = head._prepare_batch(context, raw)
                actual = head.prepare_batch(context, raw)
                for result, reference in zip(actual, expected, strict=True):
                    torch.testing.assert_close(result, reference)
                query, table, key, value, keys = actual
                valid = torch.ones(batch, objects, dtype=torch.bool)
                roles = torch.zeros(batch, dtype=torch.long)
                torch.testing.assert_close(head.read_batch(query, key, value, valid, roles),
                                           head._read_batch(query, key, value, valid, roles))
                candidate_keys = keys[:, :candidates]
                torch.testing.assert_close(head.scores_batch(query, candidate_keys),
                                           head._scores_batch(query, candidate_keys))
                # Both an offset view and a strided multi-row view occur online.
                selected = table[:, candidates]
                torch.testing.assert_close(head.advance_batch(query, selected),
                                           head.advance(query, selected))
                torch.testing.assert_close(context, context_before, rtol=0, atol=0)
                rows = [torch.randn(length, 8) for _ in range(batch)]
                role_rows = [('operation',) * length for _ in range(batch)]
                observed = encoder(rows, role_rows)
                raw_actions = torch.stack(rows)
                expected_actions = encoder._tensor_stack(
                    raw_actions, torch.zeros(batch, length, dtype=torch.long),
                    torch.full((batch,), length), torch.zeros(batch, length, dtype=torch.bool))
                torch.testing.assert_close(observed, expected_actions, atol=2e-6, rtol=2e-5)
                tokens = torch.randn(batch, length, model.scene.dimension)
                scene_valid = torch.ones(batch, length, dtype=torch.bool)
                torch.testing.assert_close(
                    model.scene._run_interaction(tokens, ~scene_valid, scene_valid),
                    model.scene._tensor_interaction(tokens, ~scene_valid, scene_valid),
                    atol=2e-6, rtol=2e-5)
                torch.testing.assert_close(
                    model.scene._run_interaction(tokens, None, None),
                    model.scene._tensor_interaction(tokens, None, None),
                    atol=2e-6, rtol=2e-5)
                if index == len(cases) - 1:
                    warmed = captures.copy()
            assert captures == warmed
            # Only query-head singleton batches and empty objects specialize.
            assert 2 <= captures['_prepare_batch'] <= 6
            assert 2 <= captures['_read_batch'] <= 4
            assert 2 <= captures['_scores_batch'] <= 3
            assert captures['advance'] == 2
            assert captures['_tensor_stack'] == captures['_tensor_interaction'] == 1
            assert {(1, 0), (3, 0), (1, 2), (1, 4)} <= read_shapes
            assert all(objects != 1 for _, objects in read_shapes)
            assert tuple(head.state_dict()) == original_keys
    finally:
        torch._dynamo.reset()


@pytest.mark.parametrize('precision', ['fp32', 'bf16'])
def test_compiled_sessions_match_eager_and_keep_inactive_state(
    precision: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Set AUTOSPIRE_INFERENCE_TEST_DEVICE=mps for real Inductor device validation."""
    device = torch.device(os.environ.get('AUTOSPIRE_INFERENCE_TEST_DEVICE', 'cpu'))
    if device.type == 'cpu':
        compile_tensor = torch.compile

        def compile_stage[**P, R](function: Callable[P, R], **options: object) -> Callable[P, R]:
            compiled: Callable[P, R] = compile_tensor(function, backend='aot_eager',
                                                      fullgraph=True, dynamic=True)
            return compiled

        monkeypatch.setattr(torch, 'compile', compile_stage)
    reference, steps = _case()
    reference = reference.to(device)
    compiled = SceneTracePolicy(reference.policy_config).to(device).eval()
    compiled.load_state_dict(reference.state_dict())
    compiled.set_compilation_targets(['scene', 'action_encoder', 'query_head'])
    expected = [PolicySession(reference, precision=precision, seed=index + 19)
                for index in range(2)]
    actual = [PolicySession(compiled, precision=precision, seed=index + 19)
              for index in range(2)]
    global_rng = torch.get_rng_state().clone()
    for order, step_indices in (([0], [0]), ([1, 0], [1, 2]),
                                ([0, 1], [3, 0]), ([1], [2])):
        inactive = [(session, session.history_length, session.generator.get_state().clone())
                    for index, session in enumerate(actual) if index not in order]
        observations = [steps[index].observation for index in step_indices]
        spaces = [steps[index].space for index in step_indices]
        expected_actions, expected_scores = PolicySession.act_batch(
            [expected[index] for index in order], observations, spaces, sample=True)
        actions, scores = PolicySession.act_batch(
            [actual[index] for index in order], observations, spaces, sample=True)
        assert actions == expected_actions
        tolerance = 0.02 if precision == 'bf16' else 2e-5
        torch.testing.assert_close(scores, expected_scores, atol=tolerance, rtol=tolerance)
        for observed, target in zip(actual, expected, strict=True):
            assert observed.history_length == target.history_length
            assert torch.equal(observed.generator.get_state(), target.generator.get_state())
        for session, length, random_state in inactive:
            assert session.history_length == length
            assert torch.equal(session.generator.get_state(), random_state)
    assert torch.equal(torch.get_rng_state(), global_rng)
