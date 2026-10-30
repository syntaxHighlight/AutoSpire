"""Complete-action seams for the compact pointer denoiser."""

from policy.action_layout import ActionLayout
from policy.host_flow_inputs import END, PAD
from tests.policy.test_mlx_policy import decision
from tests.policy.test_mlx_special_actions import crystal_decision, selection_decision


def test_short_actions_and_crystal_use_three_fields_with_distinct_null_and_end() -> None:
    ordinary = decision()
    layout = ActionLayout.from_structure(ordinary.space.structure)
    assert layout.roles == ('operation', 'source', 'target')
    assert ordinary.action is not None
    assert len(layout.target(ordinary.action)) == 3
    assert '<flow:null>' in layout.domains[2]
    crystal = crystal_decision()
    board = ActionLayout.from_structure(crystal.space.structure)
    assert board.roles == ('operation', 'x', 'y')
    assert all(f'<flow:{axis}:{value}>' in domain
               for axis, domain in zip(('x', 'y'), board.domains[1:], strict=True)
               for value in range(11))
    assert crystal.action is not None
    target = board.target(crystal.action)
    assert board.domains[0][target[0]].startswith('<flow:tool:')
    selected = ActionLayout.from_structure(selection_decision('ordered').space.structure)
    assert END in selected.domains[1] and PAD in selected.domains[1]
    assert '<flow:null>' not in selected.domains[1]


def test_training_corruption_only_hides_fields_and_uses_masked_likelihood() -> None:
    import mlx.core as mx
    import numpy as np

    from policy.host_flow_inputs import MASK
    from policy.mlx_flow import endpoint_loss, training_noise

    step = decision()
    assert step.action is not None
    layout = ActionLayout.from_structure(step.space.structure)
    for seed in range(8):
        noise = training_noise(layout, step.action, mx.random.key(seed))
        assert bool(mx.all((noise.categories == MASK) | (noise.categories == noise.target)))
    # Two equally likely classes, only the first field masked at alpha=1/2:
    # masked CE/(1-alpha), normalized over both fields, equals log(2).
    logits = mx.zeros((2, 2))
    loss = endpoint_loss(logits, mx.array([0, 1]), noisy=mx.array([MASK, 1]), time=mx.array(.5))
    np.testing.assert_allclose(float(loss), np.log(2), atol=1e-6)


def test_masked_pointer_objective_updates_conditioning_and_action_transformer() -> None:
    import mlx.core as mx
    from mlx.nn.utils import value_and_grad
    from mlx.utils import tree_flatten

    from policy.mlx_flow import FlowNoise
    from tests.policy.test_mlx_special_actions import special_model

    step = decision()
    model = special_model((step,))
    layout = ActionLayout.from_structure(step.space.structure)
    assert step.action is not None
    target = mx.array(layout.target(step.action))
    noise = FlowNoise(target.at[0].add(-1 - target[0]), mx.array(.5), target)
    loss, gradients = value_and_grad(model, lambda online: online.bc_loss([step], [noise]))(model)
    assert bool(mx.isfinite(loss))
    by_name = dict(tree_flatten(gradients))
    for name in ('flow.candidate_ffn.up.weight', 'flow.layers.0.modulation.weight',
                 'flow.read.weight', 'flow.key.weight', 'scene_input.weight'):
        assert name in by_name and bool(mx.any(by_name[name] != 0)), name


def test_remasking_can_erase_a_visible_field_then_decode_a_different_value() -> None:
    import mlx.core as mx
    import numpy as np

    from policy.mlx_flow import remdm_probabilities

    # SUBS carry-over: known token 0 can only stay or become MASK, even though
    # the endpoint predicts token 1. It can change to 1 on the next decode.
    first = remdm_probabilities(mx.array([[0., 1.]]), mx.array([0]), .25, .5)
    np.testing.assert_allclose(np.array(first), [[.5, 0., .5]], atol=1e-6)
    final = remdm_probabilities(mx.array([[0., 1.]]), mx.array([-1]), .5, 1.)
    np.testing.assert_allclose(np.array(final), [[0., 1., 0.]], atol=1e-6)
    # Known and masked branches both preserve the prescribed alpha=.5 marginal.
    masked = remdm_probabilities(mx.array([[1., 0.]]), mx.array([-1]), .25, .5)
    np.testing.assert_allclose(.25 * np.array(first) + .75 * np.array(masked),
                               [[.5, 0., .5]], atol=1e-6)


def test_merged_pointer_scores_match_fixed_dynamic_split_loss_and_gradients() -> None:
    import mlx.core as mx
    import numpy as np

    from policy.mlx_flow import pointer_scores

    # Fixed table is shared across rows; dynamic instances remain row-local.
    queries = mx.array([[[1., 0.], [0., 2.]], [[-1., 2.], [3., 1.]]])
    fixed = mx.array([[1., 0.], [0., 1.]])
    dynamic = mx.array([[[2., 1.]], [[-1., 3.]]])
    keys = mx.concatenate([mx.broadcast_to(fixed[None], (2, 2, 2)), dynamic], axis=1)
    valid = mx.array([[[True, False, True], [False, True, True]],
                      [[True, True, False], [True, False, True]]])

    def objective(q: mx.array, k: mx.array, *, split: bool) -> mx.array:
        logits = (mx.concatenate([q @ k[0, :2].T, q @ k[:, 2:].swapaxes(-1, -2)], -1) / 2 ** .5
                  if split else pointer_scores(q, k))
        return mx.logsumexp(mx.where(valid, logits, -float('inf')), axis=-1).sum()

    actual = mx.value_and_grad(lambda q, k: objective(q, k, split=False), argnums=(0, 1))(queries, keys)
    # Shared fixed rows have tied gradients. Compare q/dynamic gradients and the
    # aggregate fixed gradient against the split table's broadcast derivative.
    expected = mx.value_and_grad(lambda q, k: objective(q, k, split=True), argnums=(0, 1))(queries, keys)
    np.testing.assert_allclose(np.array(actual[0]), np.array(expected[0]), atol=1e-6)
    np.testing.assert_allclose(np.array(actual[1][0]), np.array(expected[1][0]), atol=1e-6)
    np.testing.assert_allclose(np.array(actual[1][1][:, 2:]), np.array(expected[1][1][:, 2:]), atol=1e-6)
    np.testing.assert_allclose(np.array(actual[1][1][:, :2].sum(0)),
                               np.array(expected[1][1][:, :2].sum(0)), atol=1e-6)


def test_joint_projection_reports_repairs_separately_from_fallback() -> None:
    import mlx.core as mx

    from policy.action_layout import ProjectionDiagnostics

    step = decision()
    assert step.action is not None
    layout = ActionLayout.from_structure(step.space.structure)
    target = mx.array(layout.target(step.action))
    scores = mx.full((3, max(map(len, layout.domains))), -100.)
    scores = scores.at[mx.arange(3), target].add(200.)
    events: list[ProjectionDiagnostics] = []
    assert layout.project(scores, on_projection=events.append)[0] == step.action
    assert len(events) == 1 and not events[0].projected and not events[0].fallback
    # Independent argmax combines end_turn with a source/target. Joint grammar
    # projection repairs it as normal decoding, without taking a fallback path.
    scores = scores.at[0, layout.domains[0].index('end_turn')].add(500.)
    action, _ = layout.project(scores, on_projection=events.append)
    step.space.command(action, revision=step.space.revision)
    assert len(events) == 2 and events[-1].projected and not events[-1].fallback
    assert events[-1].method == 'enumerated_commands'


def test_terminal_scores_preserve_visible_fields_and_ignore_their_raw_logits() -> None:
    import mlx.core as mx
    import numpy as np

    from policy.mlx_flow import terminal_scores

    # Token 0 is already visible. Its untrained raw logits wrongly favor 1;
    # MASK's supervised logits favor 1. The endpoint must preserve the copy.
    logits = mx.array([[[0., 100.], [-4., 0.]]])
    current = mx.array([[0, -1]])
    valid = mx.ones(logits.shape, dtype=mx.bool_)
    score = terminal_scores(logits, current, valid)
    assert int(mx.argmax(score[0, 0])) == 0 and float(score[0, 0, 0]) == 0.
    assert int(mx.argmax(score[0, 1])) == 1
    changed = terminal_scores(logits.at[0, 0].add(mx.array([1000., -1000.])), current, valid)
    np.testing.assert_array_equal(np.array(score), np.array(changed))
    # Even extreme Gumbel perturbations on visible fields have no effect.
    perturbed = terminal_scores(logits, current, valid, gumbel=mx.array([[[0., 1e6], [0., 0.]]]))
    np.testing.assert_array_equal(np.array(score), np.array(perturbed))


def test_zero_masked_loss_has_correct_composite_endpoint_despite_arbitrary_visible_logits() -> None:
    import mlx.core as mx
    import numpy as np

    from policy.mlx_flow import endpoint_completion, endpoint_loss

    target, current = mx.array([0, 1]), mx.array([0, -1])
    logits = mx.array([[0., 100.], [-100., 0.]])
    assert float(endpoint_loss(logits, target, noisy=current, time=mx.array(.5))) == 0.
    np.testing.assert_array_equal(np.array(endpoint_completion(logits, current)), [0, 1])
    changed = logits.at[0].add(mx.array([1000., -1000.]))
    np.testing.assert_array_equal(np.array(endpoint_completion(changed, current)), [0, 1])
