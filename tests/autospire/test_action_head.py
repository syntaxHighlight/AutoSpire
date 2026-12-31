"""V5 hierarchical scoring keeps the native leaf order throughout sampling."""

import math

import pytest
import torch

from autospire.recipes import RecipeAction
from autospire.representation.scene_schema import OPERATIONS, ROLES
from autospire.torch_model.action_head import ActionHead, _scene_film_rows
from autospire.torch_model.recipe_policy import RecipePolicy
from tests.autospire.conftest import native_decision, native_step


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable",
))])
def test_bf16_film_accumulates_all_actions_of_a_scene(device: str) -> None:
    table = torch.arange(4 * 32, device=device, dtype=torch.bfloat16).reshape(4, 32).requires_grad_()
    kinds = torch.tensor([2, 0, 2, 3] + [2] * 4094, device=device)
    scale, shift = _scene_film_rows(table, kinds)
    with torch.no_grad():
        torch.testing.assert_close(scale, table[kinds, :16], rtol=0, atol=0)
        torch.testing.assert_close(shift, table[kinds, 16:], rtol=0, atol=0)
    grad, = torch.autograd.grad((scale, shift), table, (torch.ones_like(scale), torch.full_like(shift, -0.5)))
    counts = table.new_tensor([1, 0, 4096, 1])[:, None]
    expected = counts * table.new_tensor([1.] * 16 + [-0.5] * 16)
    torch.testing.assert_close(grad, expected, rtol=0, atol=0)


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
    head = ActionHead(4, 1, logit_softcap=1.0)
    # Give the candidates a single signed feature (+1, -1, -1). Then the
    # two group means are 0 and -1, regardless of the leaf projection.
    with torch.no_grad():
        head.scorer_in.weight.zero_()
        head.scorer_in.weight[0, 4] = 1
        head.scorer_in.weight[4, 0] = (1 + math.exp(-1)) * math.sqrt(1 + 1e-5)
        head.group_scorer_out_w.zero_()
        # Centered softcap subtracts the 2-group mean (-w/2) before tanh, so raw gap w produces
        # capped gap 2 * tanh(w / 2); choose w = 2 * atanh(0.5 * ln(1.5)) for exact 0.6 : 0.4 odds.
        head.group_scorer_out_w[0, 0] = 2.0 * math.atanh(0.5 * math.log(1.5))
        head.scorer_out_w.zero_()

    actions = torch.tensor([[1.0] * 4, [-1.0] * 4, [-1.0] * 4])

    def log_probs() -> torch.Tensor:
        return head.score(
            actions, torch.ones_like(actions), torch.zeros(3, dtype=torch.long),
            root_starts=(0, 3), action_groups=torch.tensor([0, 1, 0]), group_starts=(0, 2),
            compute_dtype=torch.float32,
        )

    first = log_probs()
    # The highest mass group loses the global greedy decision.
    torch.testing.assert_close(first.exp(), torch.tensor([0.3, 0.4, 0.3]))
    with torch.no_grad():
        head.scorer_out_w[0, 0] = math.atanh(math.log(3) / 2)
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


def test_single_group_and_forced_decisions_isolate_gradients() -> None:
    torch.manual_seed(819)
    head = ActionHead(16, 2)
    vectors = torch.randn(4, 16, requires_grad=True)
    logp = head.score(
        vectors, torch.randn_like(vectors), torch.zeros(4, dtype=torch.long),
        root_starts=(0, 1, 4), action_groups=torch.tensor([0, 1, 1, 1]), group_starts=(0, 1, 2),
        compute_dtype=torch.float32,
    )
    assert logp[0].item() == 0
    torch.testing.assert_close(logp[1:].exp().sum(), torch.tensor(1.0))
    logp.sum().backward()
    assert vectors.grad is not None and not vectors.grad[0].any() and vectors.grad[1:].any()
    assert head.group_scorer_out_w.grad is not None and not head.group_scorer_out_w.grad.any()


def test_group_attention_only_mixes_categories_of_the_same_decision() -> None:
    torch.manual_seed(612)
    head = ActionHead(16, 2)
    # The candidate block starts as identity. Only the group block can change
    # the odds between groups 0 and 1 in response to a feature of group 2.
    with torch.no_grad():
        head.group_attn.out.weight.normal_(std=0.1)
    vectors = torch.randn(5, 16, requires_grad=True)
    logp = head.score(
        vectors, torch.randn_like(vectors), torch.zeros(5, dtype=torch.long),
        root_starts=(0, 3, 5), action_groups=torch.arange(5), group_starts=(0, 3, 5),
        compute_dtype=torch.float32,
    )
    gradient, = torch.autograd.grad(logp[0] - logp[1], vectors)
    assert gradient[2].abs().sum() > 1e-6
    assert not gradient[3:].any()


def test_score_static_clears_uninitialized_tail_before_group_pooling() -> None:
    torch.manual_seed(901)
    head = ActionHead(16, 2)
    inputs = torch.randn(6, 32, requires_grad=True)
    starts = torch.tensor([0, 3, 3], dtype=torch.int32)
    action_scene_kinds = torch.tensor([0, 0, 0, -1, -1, -1], dtype=torch.int32)
    action_groups = torch.tensor([0, 1, 1, -1, -1, -1], dtype=torch.int32)
    group_starts = torch.tensor([0, 2, 2], dtype=torch.int32)
    real_cross = head.cross_attn.forward_static

    def inject_nan_tail(
        hidden: torch.Tensor, seg_starts: torch.Tensor, *, max_choices: int, compute_dtype: torch.dtype,
    ) -> torch.Tensor:
        out = real_cross(hidden, seg_starts, max_choices=max_choices, compute_dtype=compute_dtype)
        # Simulate uninitialized varlen_self_attention tail memory containing NaNs.
        tail_mask = torch.arange(len(out)) >= int(seg_starts[-1])
        return torch.where(tail_mask[:, None], torch.full_like(out, float("nan")), out)

    head.cross_attn.forward_static = inject_nan_tail  # type: ignore[method-assign]
    logp = head.score_static(
        inputs, starts, action_scene_kinds, action_groups=action_groups, group_starts=group_starts,
        max_choices=6, compute_dtype=torch.float32,
    )
    assert torch.isfinite(logp).all()
    torch.testing.assert_close(logp[:3].exp().sum(), torch.tensor(1.0))
    assert torch.equal(logp[3:], torch.zeros(3))
    logp[:3].sum().backward()
    assert inputs.grad is not None
    assert torch.isfinite(inputs.grad).all()
    assert not inputs.grad[3:].any()


def test_second_cross_attention_and_learned_group_pooling_activate_cleanly() -> None:
    torch.manual_seed(404)
    head = ActionHead(16, 2)
    # Fix non-zero group scorer weights BEFORE baseline so group_pool_w sensitivity is isolated.
    with torch.no_grad():
        head.group_scorer_out_w[0].normal_(std=0.5)
    actions = torch.randn(4, 16)
    contexts = torch.randn(4, 16)
    scenes = torch.zeros(4, dtype=torch.long)
    groups = torch.tensor([0, 0, 1, 1])

    # Cold start: group_pool_w == 0 gives exact uniform attention (equivalent to mean pooling).
    base = head.score(
        actions, contexts, scenes, root_starts=(0, 4), action_groups=groups,
        group_starts=(0, 2), compute_dtype=torch.float32,
    )
    # Changing ONLY group_pool_w must shift group probabilities and receive non-zero gradient.
    with torch.no_grad():
        head.group_pool_w[0].normal_(std=0.8)
    head.zero_grad(set_to_none=True)
    pooled = head.score(
        actions, contexts, scenes, root_starts=(0, 4), action_groups=groups,
        group_starts=(0, 2), compute_dtype=torch.float32,
    )
    assert not torch.allclose(base, pooled, atol=1e-5)
    torch.testing.assert_close(pooled.exp().sum(), torch.tensor(1.0))
    (pooled[0] + pooled[1]).backward()
    assert head.group_pool_w.grad is not None and head.group_pool_w.grad[0].abs().sum().item() > 0.0

    # Enabling cross_attn2 mixes leaf candidates within each decision while keeping
    # separate decisions in the same packed batch strictly isolated.
    with torch.no_grad():
        head.cross_attn2.out.weight.normal_(std=0.25)
    deep = head.score(
        actions, contexts, scenes, root_starts=(0, 4), action_groups=groups,
        group_starts=(0, 2), compute_dtype=torch.float32,
    )
    assert not torch.allclose(pooled.detach(), deep, atol=1e-5)
    torch.testing.assert_close(deep.exp().sum(), torch.tensor(1.0))

    actions_b = torch.randn(2, 16)
    contexts_b = torch.randn(2, 16)
    packed_a_b = head.score(
        torch.cat((actions, actions_b), dim=0),
        torch.cat((contexts, contexts_b), dim=0),
        torch.zeros(6, dtype=torch.long),
        root_starts=(0, 4, 6),
        action_groups=torch.tensor([0, 0, 1, 1, 2, 2]),
        group_starts=(0, 2, 3),
        compute_dtype=torch.float32,
    )
    torch.testing.assert_close(packed_a_b[:4], deep, atol=1e-5, rtol=1e-5)
