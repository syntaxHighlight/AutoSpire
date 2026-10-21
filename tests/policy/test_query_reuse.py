"""Shared-prefix reads match independent conditional queries and gradients."""

import math
from contextlib import nullcontext
from dataclasses import replace

import pytest
import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from game.actions import ActionSpace
from policy.complete_action import ROLES, ConditionalActionHead, action_role
from policy.contracts import SYMBOLS
from tests.policy.test_batched_complete_actions import _examples, _models


def _reference_logits(head: ConditionalActionHead, query: Tensor, raw_objects: Tensor,
                      valid: Tensor, roles: Tensor, prefixes: Tensor,
                      candidates: Tensor) -> Tensor:
    """Original independent-prefix batched production calculation."""
    objects = head.objects(raw_objects)
    operations = head.operations.weight.to(query.dtype)[None].expand(len(query), -1, -1)
    table = torch.cat((operations, objects.to(query.dtype)), dim=1)
    for depth in range(prefixes.shape[1] + 1):
        query = query + head.roles(roles[:, depth]).to(query.dtype)
        if objects.shape[1]:
            update, _ = head.read(head.read_norm(query)[:, None], objects, objects,
                                  key_padding_mask=~valid, need_weights=False)
            query = query + update[:, 0]
        query = query + head.ffn(head.ffn_norm(query))
        if depth < prefixes.shape[1]:
            selected = table.gather(1, prefixes[:, depth, None, None].expand(
                -1, 1, table.shape[-1]))[:, 0]
            query = head.advance(query, selected)
    selected = table.gather(1, candidates[..., None].expand(-1, -1, table.shape[-1]))
    result: Tensor = torch.bmm(head.score_key(selected), head.score_query(query)[..., None])
    return result.squeeze(-1) / math.sqrt(query.shape[-1])


def _tree() -> tuple[tuple[tuple[Tensor, bool], ...], Tensor,
                     list[tuple[int, tuple[str, ...]]]]:
    # One context has two source branches; a second shares no state with it.
    paths = [(0, ()), (1, ()), (0, ('play_card',)), (1, ('play_card',)),
             (0, ('play_card', 'first')), (0, ('play_card', 'second'))]
    operation = SYMBOLS.index('play_card')
    levels = ((torch.tensor([[0, 0, 0, 0], [1, 0, 0, 0]]), True),
              (torch.tensor([[0, 0, operation, 1], [1, 1, operation, 1]]), True),
              (torch.tensor([[0, 0, len(SYMBOLS), 2], [0, 0, len(SYMBOLS) + 1, 2]]), False))
    bindings = torch.tensor([(scene, node) for node, (scene, _) in enumerate(paths)])
    return levels, bindings, paths


@pytest.mark.parametrize('amp', [False, True])
@pytest.mark.parametrize('checkpointed', [False, True])
def test_tree_reuses_branches_without_changing_logits_or_any_gradient(
    amp: bool, checkpointed: bool,
) -> None:
    torch.set_num_threads(2)
    torch.manual_seed(402)
    actual, reference = ConditionalActionHead(32, 16, 4), ConditionalActionHead(32, 16, 4)
    reference.load_state_dict(actual.state_dict())
    contexts = torch.randn(2, 32, requires_grad=True)
    objects = torch.randn(2, 5, 16, requires_grad=True)
    original_contexts = contexts.detach().clone().requires_grad_()
    original_objects = objects.detach().clone().requires_grad_()
    valid = torch.tensor([[True] * 5, [True, True, True, False, False]])
    levels, bindings, paths = _tree()
    candidate_ids = torch.tensor([[0, 1, len(SYMBOLS), len(SYMBOLS) + 1]] * len(paths))
    options = {token: index for index, token in enumerate(SYMBOLS)} | {
        'first': len(SYMBOLS), 'second': len(SYMBOLS) + 1}
    with torch.autocast('cpu', dtype=torch.bfloat16) if amp else nullcontext():
        result: Tensor = (checkpoint(actual.prefix_tree_logits, contexts, objects, valid,
                                      levels, candidate_ids, bindings, use_reentrant=False)
                          if checkpointed else actual.prefix_tree_logits(
                              contexts, objects, valid, levels, candidate_ids, bindings))
        original_rows = []
        for node, (scene, prefix) in enumerate(paths):
            role_ids = torch.tensor([[ROLES.index(action_role(prefix[:depth]))
                                      for depth in range(len(prefix) + 1)]])
            prefixes = torch.tensor([[options[token] for token in prefix]], dtype=torch.long)
            original_rows.append(_reference_logits(
                reference, original_contexts[scene:scene + 1], original_objects[scene:scene + 1],
                valid[scene:scene + 1], role_ids, prefixes, candidate_ids[node:node + 1]))
        expected = torch.cat(original_rows)
    rtol, atol = (0.02, 0.003) if amp else (3e-5, 3e-7)
    torch.testing.assert_close(result, expected, rtol=rtol, atol=atol)
    weights = torch.randn_like(expected)
    gradients = torch.autograd.grad((result * weights).mean(),
                                    (*actual.parameters(), contexts, objects))
    original_gradients = torch.autograd.grad((expected * weights).mean(),
                                             (*reference.parameters(), original_contexts,
                                              original_objects))
    grad_rtol, grad_atol = (0.03, 0.003) if amp else (3e-5, 3e-7)
    for gradient, original in zip(gradients, original_gradients, strict=True):
        torch.testing.assert_close(gradient, original, rtol=grad_rtol, atol=grad_atol)
    assert actual.state_dict().keys() == reference.state_dict().keys()


@pytest.mark.parametrize('amp', [False, True])
@pytest.mark.parametrize('checkpointed', [False, True])
def test_public_policy_preserves_forced_prefixes_multiselect_and_legal_actions(
    amp: bool, checkpointed: bool,
) -> None:
    rows = _examples()
    ordinary = rows[0][0]
    # Include a genuine operation choice so all three ordinary stages are scored.
    space = ActionSpace('three-stages', {**ordinary.space.commands, ('end_turn',): {
        'cmd': 'action', 'action': 'end_turn', 'args': {}}})
    rows[0].insert(0, replace(ordinary, space=space))
    actual, reference = _models(rows)
    actual.set_activation_checkpointing(checkpointed)
    reference.set_activation_checkpointing(checkpointed)
    with torch.autocast('cpu', dtype=torch.bfloat16) if amp else nullcontext():
        result = actual.supervise(actual.encode(rows))
        expected = reference.supervise(reference.encode(rows))
    assert result.scores.tokens == expected.scores.tokens
    assert result.choices == expected.choices
    rtol, atol = (0.02, 0.003) if amp else (3e-5, 3e-6)
    torch.testing.assert_close(result.scores.logits, expected.scores.logits, rtol=rtol, atol=atol)
    torch.testing.assert_close(result.loss, expected.loss, rtol=rtol, atol=atol)
    gradients = torch.autograd.grad(result.loss + result.value_loss, tuple(actual.parameters()),
                                    allow_unused=True)
    originals = torch.autograd.grad(expected.loss + expected.value_loss,
                                    tuple(reference.parameters()), allow_unused=True)
    for gradient, original in zip(gradients, originals, strict=True):
        assert (gradient is None) == (original is None)
        if gradient is not None and original is not None:
            torch.testing.assert_close(gradient, original, rtol=rtol, atol=atol)
    actual.eval()
    with torch.autocast('cpu', dtype=torch.bfloat16) if amp else nullcontext():
        for step in (rows[0][0], rows[0][1], rows[0][2]):
            memory = actual.encode([[step]])
            actions, log_probability = actual.sample(memory, [step.space])
            step.space.command(actions[0], revision=step.space.revision)
            recomputed = actual.log_prob(memory, actions)
            torch.testing.assert_close(log_probability, recomputed, rtol=rtol, atol=atol)


def test_shared_three_stage_path_halves_reads_and_projects_objects_once() -> None:
    torch.set_num_threads(2)
    head = ConditionalActionHead(32, 16, 4)
    contexts = torch.randn(2, 32)
    objects = torch.randn(2, 5, 16)
    valid = torch.ones(2, 5, dtype=torch.bool)
    levels, bindings, _ = _tree()
    # Request root, operation and one source branch for a single context.
    levels = tuple((level[:1], True) for level, _ in levels)
    bindings = torch.tensor([[0, index] for index in range(3)])
    candidates = torch.tensor([[0, len(SYMBOLS)]] * 3)
    projected_shapes: list[torch.Size] = []

    def track_projection(_module: nn.Module, inputs: tuple[Tensor, ...], _output: Tensor) -> None:
        projected_shapes.append(inputs[0].shape)

    handle = head.objects.register_forward_hook(track_projection)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        head.prefix_tree_logits(contexts[:1], objects[:1], valid[:1], levels, candidates, bindings)
    handle.remove()
    calls = {event.key: event.count for event in profile.key_averages()}
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as gathered:
        head.prefix_tree_logits(contexts[:1], objects[:1], valid[:1],
                                tuple((level, False) for level, _ in levels), candidates, bindings)
    gathered_calls = {event.key: event.count for event in gathered.key_averages()}
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as scalar:
        for depth in range(3):
            prefixes = torch.tensor([[SYMBOLS.index('play_card'), len(SYMBOLS)][:depth]],
                                    dtype=torch.long)
            _reference_logits(head, contexts[:1], objects[:1], valid[:1],
                              torch.tensor([list(range(depth + 1))]), prefixes, candidates[:1])
    original = {event.key: event.count for event in scalar.key_averages()}
    assert calls['aten::scaled_dot_product_attention'] == 3
    assert original['aten::scaled_dot_product_attention'] == 6
    assert calls['aten::linear'] < original['aten::linear']
    assert gathered_calls['aten::index_select'] - calls['aten::index_select'] == 12
    assert calls['aten::masked_fill'] == 1
    assert projected_shapes == [torch.Size([1, 5, 16])]
