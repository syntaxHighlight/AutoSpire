"""V8 dense [B, K_max] hierarchical ActionHead keeps native leaf order and isolates groups, padding, and gradients."""

import math

import torch

from autospire.recipes import RecipeAction
from autospire.representation.scene_schema import OPERATIONS, ROLES, V8_ACTION_REF_SLOTS, V8_ACTION_SCALAR_DIM
from autospire.torch_model.action_head import ActionHead
from autospire.torch_model.recipe_policy import RecipePolicy
from tests.autospire.conftest import native_decision, native_step


def _zero_action_encoder(head: ActionHead) -> None:
    with torch.no_grad():
        head.operation_embeddings.weight.zero_()
        head.ref_role_embeddings.weight.zero_()
        head.scalar_proj.weight.zero_()


def test_equal_group_logits_split_mass_by_operation_and_keep_native_order() -> None:
    model = RecipePolicy(8, 32, operations=OPERATIONS, roles=ROLES)
    actions = tuple(RecipeAction(op, i, ()) for i, op in enumerate(("play_card", "end_turn", "play_card")))
    frame = native_decision("combat", [[0]], sections=(("hand", 1),), in_combat=1, actions=actions)
    item = model.prepare_decision(frame)
    with torch.no_grad():
        for param in model.action_head.parameters():
            param.zero_()
        decision, = model.decisions([item])
    expected = torch.tensor([0.25, 0.5, 0.25])
    torch.testing.assert_close(decision.root_log_probs.exp(), expected)
    ordinal, selected = model.sample_roots_arrays([decision], [7], greedy=True)
    assert ordinal.item() == 1
    torch.testing.assert_close(selected, expected[1:2].log())
    step = native_step(frame, native_decision("after", [[0]]), command_ordinal=2)
    losses = model.training_batch_losses([([step], (0,), (True,))])
    torch.testing.assert_close(losses.log_probs, expected[2:].log())
    # H(group) + P(play) * H(card | play), since end_turn has no further choice.
    torch.testing.assert_close(losses.entropies, torch.tensor([math.log(2) + 0.5 * math.log(2)]))


def test_group_and_leaf_projections_control_independent_odds_with_one_softcap() -> None:
    head = ActionHead(4, 1, num_operations=4, logit_softcap=1.0, group_logit_softcap=1.0)
    _zero_action_encoder(head)
    with torch.no_grad():
        head.scene_film.weight.zero_()
        head.scorer_in.weight.zero_()
        head.scorer_in.weight[0, 4] = 1.0
        head.scorer_in.weight[4, 0] = (1.0 + math.exp(-1.0)) * math.sqrt(1.0 + 1e-5)
        head.group_scorer_out_w.zero_()
        head.group_scorer_out_w[0, 0] = 2.0 * math.atanh(0.5 * math.log(1.5))
        head.scorer_out_w.zero_()

    # Context row 0 = summary (ones); rows 1, 2, 3 = action ref vectors (+1, -1, -1).
    context = torch.tensor([[1.0] * 4, [1.0] * 4, [-1.0] * 4, [-1.0] * 4])
    action_ops = torch.zeros((1, 3), dtype=torch.int32)
    action_groups = torch.tensor([[0, 1, 0]], dtype=torch.int32)
    action_refs = torch.tensor([[[1, -1, -1], [2, -1, -1], [3, -1, -1]]], dtype=torch.int32)
    action_scalars = torch.zeros((1, 3, V8_ACTION_SCALAR_DIM), dtype=torch.float32)
    scene_kinds = torch.zeros((1,), dtype=torch.int32)
    summary_indices = torch.zeros((1,), dtype=torch.int32)

    def log_probs() -> torch.Tensor:
        return head.score_dense(
            context,
            action_ops=action_ops,
            action_groups=action_groups,
            action_refs=action_refs,
            action_scalars=action_scalars,
            decision_scene_kinds=scene_kinds,
            summary_indices=summary_indices,
            compute_dtype=torch.float32,
            compute_entropy=False,
        ).log_probs[0]

    first = log_probs()
    torch.testing.assert_close(first.exp(), torch.tensor([0.3, 0.4, 0.3]))
    with torch.no_grad():
        head.scorer_out_w[0, 0] = math.atanh(math.log(3.0) / 2.0)
    second = log_probs()
    torch.testing.assert_close(second.exp(), torch.tensor([0.45, 0.4, 0.15]))

    contrast = second[0] - second[2]
    leaf_grad, group_grad = torch.autograd.grad(
        contrast, (head.scorer_out_w, head.group_scorer_out_w), retain_graph=True,
    )
    assert leaf_grad.abs().sum() > 0 and not group_grad.any()
    group_mass = second[[0, 2]].exp().sum()
    leaf_grad, group_grad = torch.autograd.grad(group_mass, (head.scorer_out_w, head.group_scorer_out_w))
    assert group_grad.abs().sum() > 0 and leaf_grad.abs().sum() < 1e-6


def test_single_group_forced_decisions_and_padding_isolate_gradients() -> None:
    torch.manual_seed(819)
    head = ActionHead(16, 2, num_operations=4)
    context = torch.randn((6, 16), requires_grad=True)
    # Decision 0: forced (1 valid action + 2 padded slots); Decision 1: 3 valid actions in 1 group.
    action_ops = torch.zeros((2, 3), dtype=torch.int32)
    action_groups = torch.tensor([[0, -1, -1], [0, 0, 0]], dtype=torch.int32)
    action_refs = torch.tensor([
        [[1, -1, -1], [-1, -1, -1], [-1, -1, -1]],
        [[3, -1, -1], [4, -1, -1], [5, -1, -1]],
    ], dtype=torch.int32)
    action_scalars = torch.zeros((2, 3, V8_ACTION_SCALAR_DIM), dtype=torch.float32)
    scores = head.score_dense(
        context,
        action_ops=action_ops,
        action_groups=action_groups,
        action_refs=action_refs,
        action_scalars=action_scalars,
        decision_scene_kinds=torch.zeros((2,), dtype=torch.int32),
        summary_indices=torch.tensor([0, 2], dtype=torch.int32),
        compute_dtype=torch.float32,
        compute_entropy=True,
    )
    assert scores.log_probs[0, 0].item() == 0.0
    assert torch.isneginf(scores.log_probs[0, 1:]).all()
    torch.testing.assert_close(scores.log_probs[1].exp().sum(), torch.tensor(1.0))
    valid_lp = torch.where(action_groups >= 0, scores.log_probs, torch.zeros_like(scores.log_probs))
    valid_lp.sum().backward()
    assert context.grad is not None
    assert torch.isfinite(context.grad).all()
    assert not context.grad[0].any() and not context.grad[1].any()
    assert context.grad[3:].any()
    assert head.group_scorer_out_w.grad is not None and not head.group_scorer_out_w.grad.any()


def test_group_attention_only_mixes_categories_of_the_same_decision() -> None:
    torch.manual_seed(612)
    head = ActionHead(16, 2, num_operations=4)
    with torch.no_grad():
        head.group_attn.out_proj.weight.normal_(std=0.1)
    context = torch.randn((7, 16), requires_grad=True)
    # Decision 0 has 3 groups (refs 1, 2, 3); Decision 1 has 2 groups (refs 5, 6) + 1 pad.
    action_ops = torch.zeros((2, 3), dtype=torch.int32)
    action_groups = torch.tensor([[0, 1, 2], [0, 1, -1]], dtype=torch.int32)
    action_refs = torch.tensor([
        [[1, -1, -1], [2, -1, -1], [3, -1, -1]],
        [[5, -1, -1], [6, -1, -1], [-1, -1, -1]],
    ], dtype=torch.int32)
    action_scalars = torch.zeros((2, 3, V8_ACTION_SCALAR_DIM), dtype=torch.float32)
    scores = head.score_dense(
        context,
        action_ops=action_ops,
        action_groups=action_groups,
        action_refs=action_refs,
        action_scalars=action_scalars,
        decision_scene_kinds=torch.zeros((2,), dtype=torch.int32),
        summary_indices=torch.tensor([0, 4], dtype=torch.int32),
        compute_dtype=torch.float32,
        compute_entropy=False,
    )
    gradient, = torch.autograd.grad(scores.log_probs[0, 0] - scores.log_probs[0, 1], context)
    assert gradient[3].abs().sum() > 1e-6
    assert not gradient[4:].any()


def test_second_cross_attention_and_learned_group_pooling_activate_cleanly() -> None:
    torch.manual_seed(404)
    head = ActionHead(16, 2, num_operations=4)
    with torch.no_grad():
        head.group_scorer_out_w[0].normal_(std=0.5)
    context = torch.randn((5, 16))
    action_ops = torch.zeros((1, 4), dtype=torch.int32)
    action_groups = torch.tensor([[0, 0, 1, 1]], dtype=torch.int32)
    action_refs = torch.tensor([[[1, -1, -1], [2, -1, -1], [3, -1, -1], [4, -1, -1]]], dtype=torch.int32)
    action_scalars = torch.zeros((1, 4, V8_ACTION_SCALAR_DIM), dtype=torch.float32)

    base = head.score_dense(
        context,
        action_ops=action_ops,
        action_groups=action_groups,
        action_refs=action_refs,
        action_scalars=action_scalars,
        decision_scene_kinds=torch.zeros((1,), dtype=torch.int32),
        summary_indices=torch.zeros((1,), dtype=torch.int32),
        compute_dtype=torch.float32,
        compute_entropy=False,
    ).log_probs[0]

    with torch.no_grad():
        head.group_pool_w[0].normal_(std=0.8)
    head.zero_grad(set_to_none=True)
    pooled = head.score_dense(
        context,
        action_ops=action_ops,
        action_groups=action_groups,
        action_refs=action_refs,
        action_scalars=action_scalars,
        decision_scene_kinds=torch.zeros((1,), dtype=torch.int32),
        summary_indices=torch.zeros((1,), dtype=torch.int32),
        compute_dtype=torch.float32,
        compute_entropy=False,
    ).log_probs[0]
    assert not torch.allclose(base, pooled, atol=1e-5)
    assert V8_ACTION_REF_SLOTS == 3
    pooled[0].backward()
    assert head.group_pool_w.grad is not None and head.group_pool_w.grad[0].abs().sum() > 0.0
