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


def test_packed_pointer_joint_distribution_matches_explicit_dots_and_both_operand_gradients() -> None:
    import mlx.core as mx
    import numpy as np

    from policy.host_flow_inputs import OBJECT_OFFSET
    from policy.mlx_flow import packed_logsumexp, packed_pointer_scores

    mx.random.seed(73)
    q = mx.random.normal((3, 4, 8))
    fixed = mx.random.normal((OBJECT_OFFSET, 8))
    dynamic = mx.random.normal((4, 8))
    binary = mx.random.normal((2, 8))
    # Missing owner 1 and trailing invalid capacity exercise empty/padded segments.
    owners = mx.array([0, 0, 2, 2])
    score_owners = mx.array([row for row in range(3) for _ in range(OBJECT_OFFSET)]
                            + [0, 0, 2, 2] + [row for row in range(3) for _ in range(2)])
    valid = mx.zeros((3 * OBJECT_OFFSET + 4 + 6, 4), dtype=mx.bool_)
    valid = valid.at[mx.array([0, 1, OBJECT_OFFSET, 2 * OBJECT_OFFSET]), :3].add(True)
    valid = valid.at[3 * OBJECT_OFFSET:3 * OBJECT_OFFSET + 3, :3].add(True)
    # A single legal candidate in scene 2's final slot has exactly zero CE.
    valid = valid.at[2 * OBJECT_OFFSET, 3].add(True)
    target = mx.array([[0, 1, 3 * OBJECT_OFFSET, 0],
                       [OBJECT_OFFSET] * 4, [2 * OBJECT_OFFSET] * 4])
    weights = mx.array([[1., 1., 1., 0.], [1., 1., 1., 0.], [1., 1., 1., 1.]])

    def objective(q: mx.array, fixed: mx.array, dynamic: mx.array, binary: mx.array,
                  *, packed: bool) -> mx.array:
        if packed:
            scores = packed_pointer_scores(q, fixed, dynamic, binary, owners)
            rows = mx.where(valid, scores, -float('inf'))
            normalizer = packed_logsumexp(rows, score_owners, 3)
        else:
            # Independent explicit per-key/per-slot dots are deliberately tiny.
            keys = [fixed[index] for _ in range(3) for index in range(OBJECT_OFFSET)]
            keys += [dynamic[index] for index in range(4)]
            keys += [binary[index] for _ in range(3) for index in range(2)]
            scenes = [row for row in range(3) for _ in range(OBJECT_OFFSET)] + [0, 0, 2, 2]
            scenes += [row for row in range(3) for _ in range(2)]
            scores = mx.stack([mx.stack([mx.sum(q[owner, slot] * key) / 8 ** .5
                for slot in range(4)]) for owner, key in zip(scenes, keys, strict=True)])
            rows = mx.where(valid, scores, -float('inf'))
            normalizers = []
            for scene in range(3):
                own_valid = valid & (score_owners[:, None] == scene)
                dense = mx.where(own_valid, scores, -float('inf'))
                dense = mx.where(mx.any(own_valid, axis=0)[None], dense, 0.)
                normalizers.append(mx.logsumexp(dense, axis=0))
            normalizer = mx.stack(normalizers)
        losses = normalizer - rows[target, mx.arange(4)[None]]
        return mx.sum(mx.where(weights > 0, losses, 0.) * weights)

    actual = mx.value_and_grad(lambda *args: objective(*args, packed=True),
                               argnums=(0, 1, 2, 3))(q, fixed, dynamic, binary)
    expected = mx.value_and_grad(lambda *args: objective(*args, packed=False),
                                 argnums=(0, 1, 2, 3))(q, fixed, dynamic, binary)
    np.testing.assert_allclose(np.asarray(actual[0]), np.asarray(expected[0]), atol=3e-6)
    for left, right in zip(actual[1], expected[1], strict=True):
        np.testing.assert_allclose(np.asarray(left), np.asarray(right), atol=3e-6, rtol=3e-5)
    np.testing.assert_array_equal(np.asarray(actual[1][2][-1]), 0.)


def test_direct_set_binary_distribution_loss_and_gradients_drop_only_common_instance_score() -> None:
    import mlx.core as mx
    import numpy as np

    q = mx.array([[1., 2.], [-2., 1.]])
    instance = mx.array([[2., 1.], [3., -2.]])
    binary = mx.array([[1., 0.], [0., 1.]])
    target = mx.array([1, 0])

    def objective(q: mx.array, instance: mx.array, binary: mx.array, *, direct: bool) -> mx.array:
        scores = q @ binary.T
        if not direct:
            scores = scores + mx.sum(q * instance, axis=-1, keepdims=True)
        log_prob = scores - mx.logsumexp(scores, axis=-1, keepdims=True)
        return -mx.take_along_axis(log_prob, target[:, None], axis=-1).sum() + instance.sum() * 0

    left = mx.value_and_grad(lambda *args: objective(*args, direct=True), argnums=(0, 1, 2))(
        q, instance, binary)
    right = mx.value_and_grad(lambda *args: objective(*args, direct=False), argnums=(0, 1, 2))(
        q, instance, binary)
    np.testing.assert_allclose(float(left[0]), float(right[0]), atol=1e-6)
    for actual, expected in zip(left[1], right[1], strict=True):
        np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), atol=1e-6)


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


def test_packed_remdm_uses_one_joint_domain_and_preserves_visible_shared_ids() -> None:
    import mlx.core as mx
    import numpy as np

    from policy.mlx_flow import packed_remdm_log_probabilities

    rows = mx.array([[0., 0.], [0., 0.], [0., 0.]])
    owners = mx.array([0, 0, 1])
    current = mx.array([[0, -1], [2, -1]])
    probabilities = mx.exp(packed_remdm_log_probabilities(rows, current, owners, .25, .5))
    # Two token rows belong to scene 0, one to scene 1, followed by one
    # MASK row per scene. Visible shared IDs copy their own mass exactly.
    np.testing.assert_allclose(np.asarray(probabilities),
        [[.5, .25], [0., .25], [.5, .5], [.5, .5], [.5, .5]], atol=1e-6)


def test_packed_terminal_scores_match_local_minimum_edit_reference_with_joint_domains() -> None:
    import mlx.core as mx
    import numpy as np

    from policy.mlx_flow import packed_terminal_scores, terminal_scores

    rows = mx.array([[0., -4.], [100., 0.], [7., -2.]])
    owners = mx.array([0, 0, 1])
    current = mx.array([[0, -1], [2, -1]])
    valid = mx.ones(current.shape, dtype=mx.bool_)
    for gumbel in (None, mx.array([[1., 2.], [-3., 4.], [2., -2.]])):
        actual = packed_terminal_scores(rows, current, owners, valid, gumbel=gumbel)
        expected = []
        for start, stop, state in ((0, 2, [0, -1]), (2, 3, [0, -1])):
            local = rows[start:stop].T[None]
            noise = None if gumbel is None else gumbel[start:stop].T[None]
            expected.append(terminal_scores(local, mx.array([state]), mx.ones(local.shape, mx.bool_),
                                             gumbel=noise)[0].T)
        np.testing.assert_allclose(np.asarray(actual), np.asarray(mx.concatenate(expected)), atol=1e-6)
