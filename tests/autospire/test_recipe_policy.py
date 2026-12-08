from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from itertools import pairwise, product
from math import exp, log1p, prod
from struct import pack

import mlx.core as mx
import numpy as np
import pytest
from mlx import nn
from protobuf import Oneof

from autospire import public_decision_pb as wire
from autospire.mlx_model.recipe_policy import (
    RecipePolicy,
    RecipePolicyDecision,
    RecipePolicySample,
    RecipeSelection,
    RecipeStep,
    RecipeTargets,
)
from autospire.mlx_model.recipe_steps import (
    PreparedRecipeDecision,
    RecipeChoiceToken,
    ScoredChoicePrefix,
    bind_choice_prefixes,
)
from autospire.mlx_model.scene_layout import SceneEncoding, scene_layout
from autospire.recipes import DecisionRecipes, RecipeChoice, RecipeError, RecipeRows

pytestmark = pytest.mark.metal


def _rows(*ids: int) -> wire.RecipeRows:
    return wire.RecipeRows(
        row_count=len(ids),
        offsets_u32=pack(f"<{len(ids) + 1}I", *range(len(ids) + 1)),
        indices_u32=pack(f"<{len(ids)}I", *ids),
    )


def _decode(
    entities: wire.RecipeRows, routes: wire.RecipeRouteDomain, *relations: wire.RecipeRelation,
    sections: Sequence[tuple[str, int]] = (),
) -> DecisionRecipes:
    frame = wire.DecisionRecipes(revision="decision", vocabulary_id="test", entities=entities,
                                 relations=list(relations), routes=routes,
                                 sections=[wire.RecipeSection(collection=name, count=count) for name, count in sections])
    return DecisionRecipes.from_wire(wire.DecisionRecipes.from_binary(frame.to_binary()),
                                     revision="decision", vocabulary_id="test", table_size=8)


def _synthetic_domain(choice: RecipeChoice, picks: Sequence[int]) -> tuple[RecipeChoiceToken, ...]:
    count = len(picks)
    tokens: list[RecipeChoiceToken] = []
    if count == 0 and choice.cancelable:
        tokens.append("cancel")
    if count >= choice.minimum:
        tokens.append("submit")
    if count == choice.maximum:
        return tuple(tokens)

    needed = max(1, choice.minimum - count)
    size = len(choice.rows)
    if not choice.ordered:
        start = picks[-1] + int(not choice.allow_repeated) if picks else 0
        stop = size if choice.allow_repeated else size - needed + 1
        tokens.extend(range(start, stop))
        return tuple(tokens)

    used = set() if choice.allow_repeated else set(picks)
    available = [index for index in range(size) if index not in used]
    ranks = choice.order_groups
    if ranks:
        if picks:
            available = [index for index in available if ranks[index] >= ranks[picks[-1]]]
        if not choice.allow_repeated and needed > 1:
            # A viable prefix needs at least `needed` unused positions at its rank or higher.
            cutoff = sorted((ranks[index] for index in available), reverse=True)[needed - 1]
            available = [index for index in available if ranks[index] <= cutoff]
    tokens.extend(available)
    return tuple(tokens)


def _synthetic_trace(choice: RecipeChoice | None, selection: RecipeSelection) -> tuple[ScoredChoicePrefix, ...]:
    if choice is None:
        return ()
    selected = selection or ()
    domains = tuple(_synthetic_domain(choice, selected[:count]) for count in range(len(selected) + 1))
    return bind_choice_prefixes(selection, domains)


def _synthetic_step(
    frame: DecisionRecipes, ordinal: int, selection: RecipeSelection, targets: RecipeTargets,
    prepared: PreparedRecipeDecision | None = None,
) -> RecipeStep:
    assert frame.routes is not None
    choice = frame.routes.actions[ordinal].choice if ordinal < len(frame.routes.actions) else frame.routes.choice
    return RecipeStep(frame, ordinal, selection, targets, prepared, choice_prefixes=_synthetic_trace(choice, selection))


def _sample_synthetic_selector(
    model: RecipePolicy, state: RecipePolicyDecision, key: mx.array,
) -> tuple[RecipePolicySample, tuple[ScoredChoicePrefix, ...]]:
    key, root_key = mx.random.split(key)
    root, = model.sample_roots((state,), (root_key,))
    ordinal = root.command_ordinal
    choice = state.choices[ordinal]
    if choice is None:
        return root, ()
    picks: tuple[int, ...] = ()
    prefixes: list[ScoredChoicePrefix] = []
    probability = root.logp
    while True:
        key, draw = mx.random.split(key)
        legal = _synthetic_domain(choice, picks)
        (token, logp), = model.sample_prefixes(((state, ordinal, picks, legal, draw),))
        probability = probability + logp
        prefixes.append((picks, legal, token))
        if not isinstance(token, int):
            return RecipePolicySample(ordinal, None if token == "cancel" else picks, probability), tuple(prefixes)
        picks = (*picks, token)


def test_recipe_scene_reads_single_summary_and_independent_successor() -> None:
    shared = RecipePolicy(8, 8, operations=("wait",), roles=(), schedule="ABCABC DE | DE")
    assert shared.scene_summary.shape == (1, 8)
    assert len(shared.scene.blocks) == 5
    assert len(shared.successor_blocks) == 0
    assert shared._scene_programs.order == (0, 1, 2, 0, 1, 2, 3, 4)
    assert shared._successor_programs.order == (3, 4)

    independent = RecipePolicy(8, 8, operations=("wait",), roles=(), schedule="[A-D] | E")
    assert len(independent.scene.blocks) == 4
    assert len(independent.successor_blocks) == 1
    assert not independent._successor_uses_actor_blocks
    assert independent._successor_programs.order == (0,)


def test_recipe_policy_scores_legal_routes_with_swiglu_over_contextual_backbone() -> None:
    from autospire.mlx_model.recipe_policy import _swiglu_pair_score

    mx.random.seed(12)
    model = RecipePolicy(8, 8, operations=("use", "wait"), roles=("source", "target", "amount", "mode"),
                         categories=("normal",))
    frame = _decode(_rows(1, 3), wire.RecipeRouteDomain(actions=[
        wire.RecipeActionRoute(operation="wait"),
        wire.RecipeActionRoute(operation="use", command_ordinal=1, operands=[
            wire.RecipeActionOperand(role="source", value=Oneof(field="row", value=0)),
            wire.RecipeActionOperand(role="target", value=Oneof(field="row", value=1)),
            wire.RecipeActionOperand(role="amount", value=Oneof(field="scalar", value=-2)),
            wire.RecipeActionOperand(role="mode", value=Oneof(field="category", value="normal")),
        ], choice=wire.RecipeChoiceRoute(command_ordinal=1, rows=[0, 1], maximum=2, cancelable=True)),
    ]))
    state = model(frame)
    ctx = state.context_tokens.astype(mx.float32)
    summary = ctx[0]
    first, second = ctx[2], ctx[3]
    use, wait = model.operation_embeddings.weight.astype(mx.float32)
    source_role, target_role, amount_role, mode_role = model.role_embeddings.weight.astype(mx.float32)
    normal, = model.category_embeddings.weight.astype(mx.float32)
    scalar_w = model.scalar_weight.astype(mx.float32)

    use_vec = (
        use
        + mx.tanh(source_role + first)
        + mx.tanh(target_role + second)
        + mx.tanh(amount_role - 2.0 * scalar_w)
        + mx.tanh(mode_role + normal)
    )
    pair = mx.stack((mx.concatenate((wait, summary)), mx.concatenate((use_vec, summary))))
    logits = np.asarray(_swiglu_pair_score(model.action_scorer_in, model.action_scorer_out, pair))
    np.testing.assert_allclose(state.root_log_probs.tolist(), logits - np.logaddexp.reduce(logits), atol=1e-6)

    _, cancel, submit, add_target = model.controls.weight.astype(mx.float32)
    bounds = mx.array([log1p(0), log1p(2), log1p(0)], dtype=mx.float32)
    prefix = summary + use_vec + (bounds @ model.choice_bounds.weight.astype(mx.float32).T)
    selected_legal = (1, "cancel", "submit")
    legal, prefix_logp = model.prefix_distribution(state, 1, legal=selected_legal)
    assert legal == selected_legal
    cands = mx.stack((add_target + second, cancel, submit))
    c_pair = mx.concatenate((cands, mx.broadcast_to(prefix[None], cands.shape)), axis=-1)
    c_logits = np.asarray(_swiglu_pair_score(model.choice_scorer_in, model.choice_scorer_out, c_pair))
    np.testing.assert_allclose(prefix_logp.tolist(), c_logits - np.logaddexp.reduce(c_logits), atol=1e-6)


@pytest.mark.parametrize("key_dtype", [mx.float32, mx.bfloat16])
def test_training_root_readouts_match_per_decision_log_probs_and_vjp(key_dtype: mx.Dtype) -> None:
    from mlx.utils import tree_flatten

    from autospire.mlx_model.recipe_embedding import split_packed_rows
    from autospire.training.rloo import _ParameterTree

    mx.random.seed(168)
    model = RecipePolicy(8, 8, operations=("use", "wait", "unavailable"),
                         roles=("source", "target", "amount", "mode"), categories=("normal",))
    source = wire.RecipeActionOperand(role="source", value=Oneof(field="row", value=1))
    mixed = _decode(_rows(0, 1, 2), wire.RecipeRouteDomain(actions=[
        wire.RecipeActionRoute(operation="wait"),
        wire.RecipeActionRoute(operation="use", command_ordinal=1, operands=[
            source, source, wire.RecipeActionOperand(role="target", value=Oneof(field="row", value=2)),
            wire.RecipeActionOperand(role="amount", value=Oneof(field="scalar", value=-2)),
            wire.RecipeActionOperand(role="mode", value=Oneof(field="category", value="normal")),
        ], choice=wire.RecipeChoiceRoute(command_ordinal=1, rows=[0, 1, 2], minimum=1, maximum=2, ordered=True)),
        wire.RecipeActionRoute(operation="use", command_ordinal=2),
    ]))
    pending = _decode(_rows(3, 4), wire.RecipeRouteDomain(actions=[
        wire.RecipeActionRoute(operation="use", operands=[source]),
    ], choice=wire.RecipeChoiceRoute(command_ordinal=1, rows=[0, 1], maximum=1, cancelable=True)))
    forced = _decode(_rows(5), wire.RecipeRouteDomain(actions=[wire.RecipeActionRoute(operation="wait")]))
    prepared = [model.prepare_decision(frame) for frame in (mixed, pending, forced)]
    selections = ((1, (1,)), (1, None), (0, None))
    traces = [_synthetic_trace(item.choices[ordinal], selection)
              for item, (ordinal, selection) in zip(prepared, selections, strict=True)]

    # Each decision has _entity_offset (2) + token_count rows.
    out_lengths = tuple(model._entity_offset + item.scene.token_count for item in prepared)
    out_starts = (0, out_lengths[0], out_lengths[0] + out_lengths[1], sum(out_lengths))
    bounds = (0, 3, 7, 9, 10)
    outputs = mx.random.normal((out_starts[-1], 8))
    keys = mx.random.normal((bounds[-1], 8))
    params = model.trainable_parameters()

    def objective(
        parameters: _ParameterTree, packed_out: mx.array, keys: mx.array, *, batched: bool,
    ) -> tuple[mx.array, mx.array]:
        model.update(parameters)
        packed_keys = keys.astype(key_dtype)
        left, _, middle, right = split_packed_rows(packed_keys, bounds)
        out_slices = split_packed_rows(packed_out, out_starts)
        key_spans = ((0, 3), (7, 9), (9, 10))
        out_spans = tuple(pairwise(out_starts))
        if batched:
            states = model._read_training_decisions(
                prepared, packed_keys=packed_keys, key_spans=key_spans,
                packed_output=packed_out, output_spans=out_spans,
            )
        else:
            states = tuple(
                model._read_training_decisions(
                    (item,), packed_keys=key_slice, key_spans=((0, len(key_slice)),),
                    packed_output=out_slice, output_spans=((0, len(out_slice)),),
                )[0]
                for item, out_slice, key_slice in zip(prepared, out_slices, (left, middle, right), strict=True)
            )
        complete = [model.action_logp(state, ordinal, selection, choice_prefixes=trace)
                    for state, (ordinal, selection), trace in zip(states, selections, traces, strict=True)]
        values = mx.concatenate([*(state.root_log_probs for state in states), mx.stack(complete)])
        return mx.sum(values * mx.linspace(-0.75, 1.25, len(values))), values

    differentiate = mx.value_and_grad(objective, argnums=(0, 1, 2))
    (_, expected), (reference_params, reference_outputs, reference_keys) = differentiate(
        params, outputs, keys, batched=False,
    )
    (_, actual), (gradient_params, gradient_outputs, gradient_keys) = differentiate(params, outputs, keys, batched=True)
    model.update(params)
    np.testing.assert_allclose(actual.tolist(), expected.tolist(), atol=1e-6)
    np.testing.assert_allclose(gradient_outputs.tolist(), reference_outputs.tolist(), atol=1e-6)
    np.testing.assert_allclose(gradient_keys.tolist(), reference_keys.tolist(),
                               atol=2e-3 if key_dtype == mx.bfloat16 else 1e-6, rtol=1e-5)
    for (name, actual_leaf), (other, expected_leaf) in zip(
        tree_flatten(gradient_params), tree_flatten(reference_params), strict=True,
    ):
        assert name == other
        np.testing.assert_allclose(actual_leaf.tolist(), expected_leaf.tolist(), atol=1e-6, rtol=1e-5, err_msg=name)


def test_root_and_choice_heads_depend_on_post_backbone_context_and_non_operands(monkeypatch: pytest.MonkeyPatch) -> None:
    from autospire.mlx_model.layers import PackedStackParameters
    from autospire.mlx_model.recipe_policy import _swiglu_pair_score

    mx.random.seed(41)
    model = RecipePolicy(8, 8, operations=("use", "wait"), roles=("source", "target"), relation_kinds=("linked",))
    # Row 0 is a non-operand context/player row; rows 1, 2 are operands.
    routes = wire.RecipeRouteDomain(actions=[
        wire.RecipeActionRoute(operation="wait"),
        wire.RecipeActionRoute(operation="use", command_ordinal=1, operands=[
            wire.RecipeActionOperand(role="source", value=Oneof(field="row", value=1)),
            wire.RecipeActionOperand(role="target", value=Oneof(field="row", value=2)),
        ], choice=wire.RecipeChoiceRoute(command_ordinal=1, rows=[1, 2], maximum=2)),
    ])
    frame_a = _decode(_rows(0, 1, 2), routes)
    frame_b = _decode(_rows(5, 1, 2), routes)
    state_a, state_b = model(frame_a), model(frame_b)
    # Changing non-operand row 0 must change both root and choice-prefix distributions through backbone attention.
    assert not mx.allclose(state_a.root_log_probs, state_b.root_log_probs, atol=1e-5).item()
    _, prefix_a = model.prefix_distribution(state_a, 1, (0,), legal=(1, "submit"))
    _, prefix_b = model.prefix_distribution(state_b, 1, (0,), legal=(1, "submit"))
    assert not mx.allclose(prefix_a, prefix_b, atol=1e-5).item()

    # Perturbing post-backbone entity outputs directly must change both root and choice distributions.
    original = model._scene_forward_packed

    def perturb_entities(
        weights: PackedStackParameters, pack, *, count: int, online: bool,
    ) -> mx.array:
        output = original(weights, pack, count=count, online=online)
        return output.at[2:].add(mx.arange(8, dtype=output.dtype))

    with monkeypatch.context() as scoped:
        scoped.setattr(model, "_scene_forward_packed", perturb_entities)
        altered = model(frame_a)
    assert not mx.allclose(state_a.root_log_probs, altered.root_log_probs, atol=1e-5).item()
    _, prefix_alt = model.prefix_distribution(altered, 1, (0,), legal=(1, "submit"))
    assert not mx.allclose(prefix_a, prefix_alt, atol=1e-5).item()

    # The 2-layer SwiGLU action head expresses non-additive (source, target) interaction:
    # changing target shifts the relative preference between two distinct sources.
    s1, s2, t1, t2, summary = mx.random.normal((5, 8))
    role_s, role_t = model.role_embeddings.weight.astype(mx.float32)
    op = model.operation_embeddings.weight[0].astype(mx.float32)

    def score_pair(src: mx.array, tgt: mx.array) -> float:
        vec = op + mx.tanh(role_s + src) + mx.tanh(role_t + tgt)
        return _swiglu_pair_score(model.action_scorer_in, model.action_scorer_out,
                                  mx.concatenate((vec, summary))[None])[0].item()

    diff_t1 = score_pair(s1, t1) - score_pair(s2, t1)
    diff_t2 = score_pair(s1, t2) - score_pair(s2, t2)
    assert abs(diff_t1 - diff_t2) > 1e-4


@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
def test_combat_policy_and_successor_share_compact_rows_and_keep_action_addresses(precision: str) -> None:
    from autospire.mlx_model.recipe_policy import _unit_rms_norm

    model = RecipePolicy(8, 8, operations=("use",), roles=("source",), relation_kinds=("parameter",),
                         compute_dtype=precision)
    routes = wire.RecipeRouteDomain(actions=[wire.RecipeActionRoute(
        operation="use", command_ordinal=0,
        operands=[wire.RecipeActionOperand(role="source", value=Oneof(field="row", value=5))],
    )], choice=wire.RecipeChoiceRoute(rows=[8, 9], command_ordinal=1, minimum=1, maximum=2))
    sections = (("context", 1), ("combat", 1), ("deck", 4), ("hand", 1), ("draw", 3), ("enemies", 1), ("parameters", 3))
    entities = _rows(0, 0, 1, 2, 3, 4, 5, 6, 7, 2, 3, 1, 2, 3)
    edges = tuple(wire.RecipeRelation(source=source, target=target, kind="parameter")
                  for source, target in ((2, 11), (5, 12), (2, 13), (6, 13)))
    frame = _decode(entities, routes, *edges, sections=sections)
    item = model.prepare_decision(frame)
    target = RecipeTargets((13,), frame.entities, (13,))
    step = RecipeStep(frame, 0, None, target, prepared=item)
    state = model(item)
    # Combat hides deck(2,3,4) (5 stays as operand) and folded single-parent parameters(11,12);
    # live piles hand(6), draw(7,8,9), enemy(10), shared parameter(13) stay visible -> 9 tokens + 2 header = 11.
    assert item.scene.retained == (0, 1, 5, 6, 7, 8, 9, 10, 13)
    assert state.residuals.shape == (11, 8)
    assert {0, 1} == set(model.prefix_distribution(state, 1, legal=(0, 1))[0])
    work, = model.training_memory_work((step,), include_policy=(True,), include_difference=(True,))
    assert (work.scene_rows, work.successor_rows, work.public_rows) == (11, 13, 9)
    probability, difference, entropy = model.training_batch_losses([((step,), (0,), (True,), True)])[0]
    assert probability[0].item() == pytest.approx(model.action_logp(state, 0).item())
    assert entropy[0] is not None and entropy[0].item() >= 0.0
    forecast = model.predict_next_rows(state, 0, None, (13,))
    expected_target = _unit_rms_norm(model.entities(target.sparse_after).astype(mx.float32))
    assert difference[0].item() == pytest.approx(mx.square(forecast - expected_target).mean().item(), abs=1e-5)

    outside_combat = _decode(entities, routes, *edges, sections=(("context", 2), *sections[2:]))
    outside = model(outside_combat)
    # Outside combat retains deck(2,3,4,5) and folds single-parent parameters(11,12) -> 12 tokens + 2 header = 14.
    assert outside.prepared.scene.retained == (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 13)
    assert outside.residuals.shape == (14, 8)
    assert outside.prepared.scene.row_position(5) == 5


@pytest.mark.parametrize("ordered", [False, True])
def test_choice_prefix_retains_earlier_picks_and_replays_the_joint_probability(ordered: bool) -> None:
    mx.random.seed(42)
    model = RecipePolicy(8, 8, operations=(), roles=())
    frame = _decode(_rows(0, 1, 2, 3), wire.RecipeRouteDomain(choice=wire.RecipeChoiceRoute(
        rows=[0, 1, 2, 3], minimum=2, maximum=3, ordered=ordered, cancelable=True,
    )))
    state = model(frame)

    def remaining_card_log_odds(first: int) -> float:
        choice = state.choices[0]
        assert choice is not None
        picks = (first, 2)
        tokens, logp = model.prefix_distribution(state, 0, picks, legal=_synthetic_domain(choice, picks))
        return (logp[tokens.index(3)] - logp[tokens.index("submit")]).item()

    # A different earlier pick can change the odds of the same next two actions.
    assert remaining_card_log_odds(0) != pytest.approx(remaining_card_log_odds(1), abs=1e-6)
    selections = []
    for seed in range(64):
        sample, trace = _sample_synthetic_selector(model, state, mx.random.key(seed))
        selections.append(sample.selection)
        assert sample.logp.item() == pytest.approx(model.action_logp(state, 0, sample.selection, choice_prefixes=trace).item(), abs=1e-6)
        if not ordered and sample.selection is not None:
            assert sample.selection == tuple(sorted(sample.selection))
    assert any(selection is not None and len(selection) == 2 for selection in selections)
    assert any(selection is not None and len(selection) == 3 for selection in selections)
    if not ordered:
        with pytest.raises(RecipeError, match="published choice domain"):
            _synthetic_trace(state.choices[0], (2, 0))


def test_ordered_choice_prefixes_reuse_first_pass_and_score_published_domain(monkeypatch: pytest.MonkeyPatch) -> None:
    from typing import NoReturn


    mx.random.seed(97)
    model = RecipePolicy(8, 8, operations=(), roles=())
    frame = _decode(_rows(0, 1, 2), wire.RecipeRouteDomain(choice=wire.RecipeChoiceRoute(
        rows=[0, 1, 2], minimum=2, maximum=3, ordered=True,
    )))
    state = model(frame)
    picks = ((0, 1), (1, 0), (0, 1, 2))
    masks = (("submit", 2), (2, "submit"), ("submit",))
    expected = [model.prefix_distribution(state, 0, picked, legal=mask)
                for picked, mask in zip(picks, masks, strict=True)]
    assert not mx.allclose(expected[0][1], expected[1][1][::-1], atol=1e-6, rtol=0).item()

    def unexpected(*args: object, **kwargs: object) -> NoReturn:
        pytest.fail("scoring a choice prefix must reuse the first pass")

    keys = tuple(mx.random.key(i) for i in range(len(picks)))
    with monkeypatch.context() as scoped:
        scoped.setattr(model, "_scene_forward_packed", unexpected)
        sampled = model.sample_prefixes(tuple((state, 0, picked, mask, key)
                                              for picked, mask, key in zip(picks, masks, keys, strict=True)))
    for (token, logp), (legal, expected_logp), key in zip(sampled, expected, keys, strict=True):
        index = mx.random.categorical(expected_logp, key=key).item()
        assert token == legal[index]
        assert logp.item() == pytest.approx(expected_logp[index].item(), abs=1e-6)

    # The first two native stages narrow the legal domain compared with the root selector.
    trace = (((), (0, 2), 0), ((0,), (1,), 1), ((0, 1), ("submit",), "submit"))
    expected_logp = model.prefix_distribution(state, 0, legal=trace[0][1])[1][0]
    step = RecipeStep(frame, 0, (0, 1), RecipeTargets((), frame.entities, ()), choice_prefixes=trace)
    policy, _, _ = model.training_losses((step,), positions=(0,), include_policy=(True,), include_difference=False)
    assert policy[0].item() == pytest.approx(expected_logp.item())
    complete_domain = _synthetic_trace(state.choices[0], step.selection)
    assert model.action_logp(state, 0, step.selection, choice_prefixes=complete_domain).item() != pytest.approx(
        expected_logp.item(),
    )


def test_choice_likelihood_requires_a_trace_covering_each_pick_and_completion() -> None:
    model = RecipePolicy(8, 8, operations=(), roles=())
    frame = _decode(_rows(0, 1), wire.RecipeRouteDomain(choice=wire.RecipeChoiceRoute(
        rows=[0, 1], minimum=1, maximum=1,
    )))
    state = model(frame)
    with pytest.raises(RecipeError, match="complete published choice trace"):
        model.action_logp(state, 0, (1,), choice_prefixes=())
    with pytest.raises(RecipeError, match="complete published choice trace"):
        model.action_logp(state, 0, (1,), choice_prefixes=(((), (0, 1), 1),))


def test_prefix_log_probs_condition_on_parent_action_and_choice_bounds() -> None:
    mx.random.seed(916)
    model = RecipePolicy(8, 8, operations=("use", "buy"), roles=("source",))

    def state(operation: str, source: int, *, minimum: int, maximum: int) -> DecisionRecipes:
        return _decode(_rows(1, 2, 3), wire.RecipeRouteDomain(actions=[wire.RecipeActionRoute(
            operation=operation,
            operands=[wire.RecipeActionOperand(role="source", value=Oneof(field="row", value=source))],
            choice=wire.RecipeChoiceRoute(rows=[0, 1, 2], minimum=minimum, maximum=maximum, ordered=True),
        )]))

    baseline = model(state("use", 0, minimum=0, maximum=3))
    others = [model(state(op, row, minimum=lower, maximum=upper))
              for op, row, lower, upper in (("buy", 0, 0, 3), ("use", 1, 0, 3), ("use", 0, 1, 3), ("use", 0, 0, 2))]
    legal = ("submit", 1, 2)
    _, expected = model.prefix_distribution(baseline, 0, (0,), legal=legal)
    for alternative in others:
        assert mx.array_equal(baseline.residuals, alternative.residuals).item()
        _, got = model.prefix_distribution(alternative, 0, (0,), legal=legal)
        assert not mx.allclose(expected, got, atol=1e-6, rtol=0).item()


def test_settled_choices_keep_completion_and_pick_order() -> None:
    mx.random.seed(312)
    model = RecipePolicy(8, 8, operations=(), roles=())
    frame = _decode(_rows(0, 1), wire.RecipeRouteDomain(choice=wire.RecipeChoiceRoute(
        rows=[0, 1], maximum=2, ordered=True, cancelable=True,
    )))
    targets = RecipeTargets((), frame.entities, ())
    steps = tuple((RecipeStep(frame, 0, picks, targets),) for picks in (None, (), (0, 1), (1, 0)))
    cancel, empty, forward, reverse = model.advance_histories((None,) * len(steps), steps)
    assert cancel is not None and empty is not None and forward is not None and reverse is not None
    assert not mx.allclose(cancel.latest, empty.latest).item()
    assert not mx.allclose(forward.latest, reverse.latest).item()


def test_mixed_scene_batch_combines_relations_without_changing_public_tokens() -> None:
    model = RecipePolicy(8, 8, operations=("end",), roles=(), relation_kinds=("link",), compute_dtype="bfloat16")
    routes = wire.RecipeRouteDomain(actions=[wire.RecipeActionRoute(operation="end")])
    links = (wire.RecipeRelation(source=0, target=1, kind="link"),
             wire.RecipeRelation(source=0, target=2, kind="link", position=1))
    frames = (
        _decode(_rows(0, 1, 2, 3), routes, *links, sections=(("combat", 1), ("hand", 1), ("deck", 2))),
        _decode(_rows(4, 5), routes),
        _decode(_rows(4, 5, 6, 7, 1, 2), routes, *links,
                sections=(("combat", 1), ("hand", 2), ("draw", 1), ("discard", 2))),
    )
    prepared = tuple(map(model.prepare_decision, frames))
    readout = model.history.empty_history(mx.float32)
    raw = model._encoded_entities(prepared)
    expected = [model._scene_inputs((item,), model._encoded_entities((item,)), (readout,))[0][0]
                for item in prepared]
    result, _ = model._scene_inputs(prepared, raw, (readout,) * len(prepared))
    for actual, tokens in zip(result, expected, strict=True):
        assert mx.allclose(actual, tokens, atol=1e-5).item()


@pytest.mark.parametrize(("ordered", "repeated", "groups", "minimum", "maximum"), [
    (False, False, (), 2, 3),
    (False, True, (), 2, 3),
    (True, False, (), 2, 3),
    (True, True, (), 2, 3),
    (True, False, (1, 0, 1, 0), 3, 4),
    (True, True, (1, 0, 1, 0), 0, 3),
])
def test_recipe_model_distribution_matches_enumerated_complete_routes(
    ordered: bool, repeated: bool, groups: tuple[int, ...], minimum: int, maximum: int,
) -> None:
    policy = RecipePolicy(8, 4, operations=("finite", "nested"), roles=())
    policy.entities.embedding.weight = mx.zeros_like(policy.entities.embedding.weight)
    policy.operation_embeddings.weight = mx.zeros_like(policy.operation_embeddings.weight)
    policy.controls.weight = mx.zeros_like(policy.controls.weight)
    policy.action_scorer_out.weight = mx.zeros_like(policy.action_scorer_out.weight)
    policy.choice_scorer_out.weight = mx.zeros_like(policy.choice_scorer_out.weight)
    choice = wire.RecipeChoiceRoute(rows=[2, 0, 3, 1], minimum=minimum, maximum=maximum, command_ordinal=1,
                                   ordered=ordered, allow_repeated=repeated, order_groups=list(groups), cancelable=True)
    frame = _decode(_rows(0, 1, 2, 3), wire.RecipeRouteDomain(actions=[
        wire.RecipeActionRoute(operation="finite", command_ordinal=0),
        wire.RecipeActionRoute(operation="nested", command_ordinal=1, choice=choice),
    ]))
    state = policy(frame)
    assert tuple(state.command_ordinals) == (0, 1)
    assert exp(policy.action_logp(state, 0).item()) == pytest.approx(0.5)

    possible: set[tuple[int, ...]] = set()
    for count in range(minimum, maximum + 1):
        for picks in product(range(4), repeat=count):
            if not repeated and len(set(picks)) != count or not ordered and list(picks) != sorted(picks):
                continue
            ranks = [groups[pick] for pick in picks] if groups else []
            if ranks == sorted(ranks):
                possible.add(picks)

    prefixes = {picks[:end] for picks in possible for end in range(len(picks) + 1)}
    branch_sizes: dict[tuple[int, ...], int] = {}
    domain = state.choices[1]
    assert domain is not None
    for prefix in prefixes:
        expected = {picks[len(prefix)] for picks in possible
                    if len(picks) > len(prefix) and picks[:len(prefix)] == prefix}
        legal: set[int | str] = set(expected)
        if not prefix:
            legal.add("cancel")
        if prefix in possible:
            legal.add("submit")
        branch_sizes[prefix] = len(legal)
        tokens, logp = policy.prefix_distribution(state, 1, prefix, legal=_synthetic_domain(domain, prefix))
        assert set(tokens) == legal
        np.testing.assert_allclose(np.exp(np.asarray(logp)), np.full(len(legal), 1 / len(legal)), atol=1e-7)

    total = exp(policy.action_logp(state, 1, None, choice_prefixes=_synthetic_trace(domain, None)).item())
    assert total == pytest.approx(0.5 / branch_sizes[()])
    for complete in possible:
        observed = exp(policy.action_logp(state, 1, complete, choice_prefixes=_synthetic_trace(domain, complete)).item())
        reference = 0.5 / prod(branch_sizes[complete[:size]] for size in range(len(complete) + 1))
        assert observed == pytest.approx(reference, rel=1e-6)
        total += observed
    assert total == pytest.approx(0.5, rel=1e-6)
    with pytest.raises(RecipeError, match="disagrees with its published choice trace"):
        policy.action_logp(state, 1, (4,), choice_prefixes=(((), (0, 1), 0), ((0,), ("submit",), "submit")))
    with pytest.raises(RecipeError, match="Finite recipe route"):
        policy.action_logp(state, 0, ())

    for seed in range(3):
        draw, trace = _sample_synthetic_selector(policy, state, mx.random.key(seed))
        assert draw.logp.item() == pytest.approx(
            policy.action_logp(state, draw.command_ordinal, draw.selection, choice_prefixes=trace).item(),
        )
        if draw.command_ordinal == 1 and draw.selection is not None:
            assert draw.selection in possible


def test_pending_empty_submit_is_a_complete_route() -> None:
    model = RecipePolicy(8, 4, operations=(), roles=())
    frame = _decode(_rows(), wire.RecipeRouteDomain(choice=wire.RecipeChoiceRoute()))
    state = model(frame)
    tokens, probabilities = model.prefix_distribution(state, 0, legal=("submit",))
    assert tokens == ("submit",)
    assert probabilities.tolist() == [0.0]
    draw, _ = _sample_synthetic_selector(model, state, mx.random.key(1))
    assert draw.command_ordinal == 0
    assert draw.selection == ()
    assert draw.logp.item() == 0.0
    with pytest.raises(RecipeError, match="disagrees with its published choice trace"):
        model.action_logp(state, 0, None, choice_prefixes=(((), ("submit",), "submit"),))


@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
def test_recipe_policy_trains_entity_roles_relations_and_only_evidenced_next_rows(precision: str) -> None:
    from autospire.mlx_model.recipe_policy import _unit_rms_norm

    mx.random.seed(42)
    model = RecipePolicy(8, 4, operations=("move", "wait"), roles=("source", "target", "amount", "mode"),
                         categories=("normal",), relation_kinds=("linked",), compute_dtype=precision, schedule="AB | B")
    route = wire.RecipeActionRoute(
        operation="move", command_ordinal=0,
        operands=[wire.RecipeActionOperand(role="source", value=Oneof(field="row", value=0)),
                  wire.RecipeActionOperand(role="target", value=Oneof(field="row", value=1)),
                  wire.RecipeActionOperand(role="amount", value=Oneof(field="scalar", value=-2)),
                  wire.RecipeActionOperand(role="mode", value=Oneof(field="category", value="normal"))],
    )
    reversed_route = wire.RecipeActionRoute(
        operation="move", command_ordinal=1,
        operands=[wire.RecipeActionOperand(role="source", value=Oneof(field="row", value=1)),
                  wire.RecipeActionOperand(role="target", value=Oneof(field="row", value=0))],
    )
    frame = _decode(_rows(0, 1, 2), wire.RecipeRouteDomain(actions=[
        route, reversed_route, wire.RecipeActionRoute(operation="wait", command_ordinal=2),
    ]),
                    wire.RecipeRelation(source=1, target=2, kind="linked", position=0))
    after = RecipeRows.from_wire(_rows(6, 7), 8)
    state = model(frame)
    first = model.predict_next_rows(state, 0, None, (1,))
    second = model.predict_next_rows(state, 1, None, (1,))
    assert not np.allclose(np.asarray(first), np.asarray(second))
    expected_loss = mx.square(first - _unit_rms_norm(model.entities(after)[:1].astype(mx.float32))).mean()
    step = RecipeStep(frame, 0, None, RecipeTargets((1,), after, (0,)))

    def loss(policy: RecipePolicy) -> mx.array:
        (_, [difference], _), = policy.training_batch_losses([((step,), (0,), (False,), True)])
        assert difference is not None
        return difference

    actual_loss, detached = nn.value_and_grad(model, loss)(model)
    assert actual_loss.item() == pytest.approx(expected_loss.item(), abs=1e-5)
    detached_entities = np.asarray(detached["entities"]["embedding"]["weight"])
    assert np.any(detached_entities[:3])
    np.testing.assert_array_equal(detached_entities[6:], 0)
    assert mx.linalg.norm(detached["scene_summary"]).item() > 0
    assert mx.linalg.norm(detached["successor_out"]["weight"]).item() > 0
    for block in detached["scene"]["blocks"]:
        assert mx.linalg.norm(block["feed_forward_in"]["weight"]).item() > 0

    def action_loss(policy: RecipePolicy) -> mx.array:
        return -policy.action_logp(policy(frame), 0)

    _, policy_grad = nn.value_and_grad(model, action_loss)(model)
    for table in ("operation_embeddings", "role_embeddings", "category_embeddings"):
        assert np.any(np.asarray(policy_grad[table]["weight"])), table
    assert np.any(np.asarray(policy_grad["scene_encoder"]["relation_embeddings"]["weight"]))
    assert np.any(np.asarray(policy_grad["scalar_weight"]))
    assert mx.linalg.norm(policy_grad["scene_summary"]).item() > 0
    assert mx.linalg.norm(policy_grad["action_scorer_in"]["weight"]).item() > 0


@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
def test_causal_recipe_training_matches_frozen_sampling_and_updates_shared_parameters(
    precision: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mlx.optimizers import SGD

    from autospire.mlx_model.layers import PackedStackParameters
    from autospire.training.rloo import RLOOError, RLOOOptions, Rollout, train_rloo

    mx.random.seed(62)

    model = RecipePolicy(8, 16, operations=("rest", "move"), roles=("from",), compute_dtype=precision,
                         heads=2, schedule="AB | B", history_layers=2, history_slots=2)
    nested = wire.RecipeChoiceRoute(rows=[0, 1], minimum=2, maximum=2, ordered=True, command_ordinal=1)
    frame = _decode(_rows(0, 1, 2), wire.RecipeRouteDomain(actions=[
        wire.RecipeActionRoute(operation="rest"),
        wire.RecipeActionRoute(operation="move", command_ordinal=1, choice=nested, operands=[
            wire.RecipeActionOperand(role="from", value=Oneof(field="row", value=2))]),
    ]))
    prepared = model.prepare_decision(frame)
    after = RecipeRows.from_wire(_rows(5, 6, 7), 8)
    targets = RecipeTargets((0,), after, (1,), (2,))
    steps = tuple(_synthetic_step(frame, 1, selection, targets, prepared) for selection in ((1, 0), (0, 1)))
    zero = model(prepared)
    cache = model.commit_history(zero, 1, (1, 0), targets)
    with_history = model(prepared, cache)
    observed = tuple(model.action_logp(state, 1, step.selection, choice_prefixes=step.choice_prefixes).item()
                     for state, step in zip((zero, with_history), steps, strict=True))
    assert not np.allclose(zero.root_log_probs.tolist(), with_history.root_log_probs.tolist())
    # A different observed successor first affects the following decision.
    altered = RecipeTargets((0,), after, (0,), (2,))
    alternative = model.commit_history(zero, 1, (1, 0), altered)
    assert not np.allclose(cache.latest.tolist(), alternative.latest.tolist())
    readouts = model.training_history_readouts(((steps, 2),))[0]
    np.testing.assert_allclose(readouts[1].tolist(), cache.latest.tolist(), atol=3e-6)

    calls: list[tuple[str, list[int]]] = []
    actor = model._scene_forward_packed
    successor = model._successor_readout_packed

    def counted(
        weights: PackedStackParameters, pack, *, count: int, online: bool,
    ) -> mx.array:
        lengths = [pack.starts[i + 1] - pack.starts[i] for i in range(count)]
        calls.append(("actor", lengths))
        return actor(weights, pack, count=count, online=online)

    def counted_successor(
        weights: PackedStackParameters, pack, rows: Sequence[tuple[int, ...]],
    ) -> tuple[mx.array, tuple[int, ...]]:
        lengths = [pack.starts[i + 1] - pack.starts[i] for i in range(len(rows))]
        calls.append(("successor", lengths))
        assert rows == [(0, 2), (0, 2)]
        return successor(weights, pack, rows)

    with monkeypatch.context() as scoped:
        scoped.setattr(model, "_scene_forward_packed", counted)
        scoped.setattr(model, "_successor_readout_packed", counted_successor)
        scores, differences, _ = model.training_losses(steps, positions=(0, 1), include_policy=(True, True),
                                                       include_difference=True)
    assert calls == [("actor", [6, 6]), ("successor", [11, 11])]
    assert [value.item() for value in scores if value is not None] == pytest.approx(observed, abs=1e-4)
    from autospire.mlx_model.recipe_policy import _unit_rms_norm

    expected = model.predict_next_rows(zero, 1, (1, 0), (0, 2))
    truth = _unit_rms_norm(mx.stack((model.entities(after)[1].astype(mx.float32), model.removed)))
    assert differences[0] is not None
    assert differences[0].item() == pytest.approx(mx.square(expected - truth).mean().item(), abs=1e-4)

    batch_history = model.advance_histories((None, cache, cache), (steps[:1], (), steps[1:]))
    assert batch_history[0] is not None and batch_history[1] is cache and batch_history[2] is not None
    np.testing.assert_allclose(batch_history[0].latest.tolist(), cache.latest.tolist(), atol=3e-6)
    np.testing.assert_allclose(batch_history[2].latest.tolist(), readouts[2].tolist(), atol=3e-6)
    before = model.scene.blocks[0].feed_forward_in.weight
    group = (Rollout(steps, 1, observed), Rollout(steps[:1], 0, observed[:1]))
    optimizer = SGD(0.01)
    tied = (group[0], Rollout(steps[:1], 1, observed[:1]))
    noop = train_rloo(model, optimizer, (tied,), options=RLOOOptions(difference_weight=0),
                     training_memory_budget_bytes=1)
    assert noop.tied_group_count == 1 and noop.policy_decision_count == 3
    assert noop.policy_objective_decision_count == noop.difference_decision_count == noop.device_batch_count == 0
    assert not noop.did_update and optimizer.step.item() == 0
    assert model.scene.blocks[0].feed_forward_in.weight is before

    with pytest.raises(RLOOError, match="cannot fit the estimated optimizer peak"):
        train_rloo(model, optimizer, (group,), options=RLOOOptions(), training_memory_budget_bytes=1)
    assert optimizer.step.item() == 0
    assert model.scene.blocks[0].feed_forward_in.weight is before
    budget_bytes = mx.get_active_memory() + (128 << 20)
    metrics = train_rloo(model, optimizer, (group,), options=RLOOOptions(), debug_validation=True,
                         training_memory_budget_bytes=budget_bytes)
    assert metrics.did_update and metrics.difference_decision_count == 3
    assert metrics.policy_loss == pytest.approx(-observed[1] / 2, abs=1e-4)
    assert metrics.estimated_peak_active_bytes is not None and metrics.estimated_peak_active_bytes <= budget_bytes
    assert metrics.device_batch_count == 1 and metrics.max_episode_batch_width == 2
    assert metrics.max_behavior_log_probability_error is not None and metrics.max_behavior_log_probability_error < 1e-4
    assert not mx.array_equal(before, model.scene.blocks[0].feed_forward_in.weight).item()


@pytest.mark.parametrize(("history_width", "history_heads", "precision", "embedding_precision"), [
    (6, 2, "bfloat16", "float32"),
    (24, 3, "float32", "bfloat16"),
    (32, 4, "bfloat16", "float32"),
])
def test_configured_recipe_model_keeps_online_and_training_readouts_aligned(
    history_width: int, history_heads: int, precision: str, embedding_precision: str,
) -> None:
    from dataclasses import replace

    from mlx.utils import tree_flatten

    from autospire.config import ModelConfig
    from autospire.critic_inputs import CriticDrawOrder, CriticInputs
    from autospire.mlx_model.recipe_runtime import recipe_policy

    mx.random.seed(62)
    config = ModelConfig.from_json({
        "width": 16, "heads": 2, "historySlots": 2, "historyLayers": 2, "sceneLayers": "AB | B", "feedForwardWidth": 30,
        "precision": precision, "embeddingWidth": 12,
        "embeddingPrecision": embedding_precision, "embeddingNormalization": "rmsnorm",
        "historyWidth": history_width, "historyHeads": history_heads,
        "critic": {"layers": 2, "readoutHiddenWidth": 13, "readoutLayers": 2},
    })
    model = recipe_policy(8, config, critic_move_count=3)
    assert model.entities.embedding.weight.shape == (8, 12)
    assert isinstance(model.scene.final_norm, nn.RMSNorm)
    assert model.scene.blocks[0].feed_forward_in.weight.shape == (60, 16)
    assert model.history.pooling_attention.key_proj.weight.shape == (history_width, 16)
    assert model.history.pooling_attention.num_heads == history_heads
    assert model.history.readout is not None and model.history.readout.weight.shape == (16, history_width)
    assert model.critic is not None and model.critic.definition_projection.weight.shape == (16, 12)
    assert model.critic.transformer is not None
    for layer in model.critic.transformer.blocks:
        assert layer.feed_forward_in.weight.shape == model.scene.blocks[0].feed_forward_in.weight.shape
        assert layer.self_attention.num_heads == model.scene.blocks[0].self_attention.num_heads
        assert layer.feed_forward_in.weight is not model.scene.blocks[0].feed_forward_in.weight

    nested = wire.RecipeChoiceRoute(rows=[0, 1], minimum=2, maximum=2, ordered=True, command_ordinal=1)
    frame = _decode(_rows(0, 1, 2), wire.RecipeRouteDomain(actions=[
        wire.RecipeActionRoute(operation="leave"),
        wire.RecipeActionRoute(operation="use", command_ordinal=1, choice=nested, operands=[
            wire.RecipeActionOperand(role="source", value=Oneof(field="row", value=2)),
        ]),
    ]))
    targets = RecipeTargets((0,), RecipeRows.from_wire(_rows(5, 6, 7), 8), (1,), (2,))
    prepared = model.prepare_decision(frame)
    initial = model(prepared)
    samples = (_sample_synthetic_selector(model, initial, mx.random.key(i)) for i in range(16))
    first, first_trace = next((sample, trace) for sample, trace in samples if sample.command_ordinal == 1)
    history = model.commit_history(initial, first.command_ordinal, first.selection, targets)
    assert history.latest.shape == (2, 16)
    assert history.bytes == model.history.cache_bytes(mx.float32)
    continued = model(prepared, history)
    second, second_trace = _sample_synthetic_selector(model, continued, mx.random.key(42))
    steps = tuple(RecipeStep(frame, sample.command_ordinal, sample.selection, targets, prepared, choice_prefixes=trace)
                  for sample, trace in ((first, first_trace), (second, second_trace)))
    readouts = model.training_history_readouts(((steps, 2),))[0]
    np.testing.assert_allclose(readouts[1].tolist(), history.latest.tolist(), atol=3e-6)
    _, extended = model.advance_histories((None, history), (steps[:1], steps[1:]))
    assert extended is not None
    np.testing.assert_allclose(readouts[2].tolist(), extended.latest.tolist(), atol=3e-6)

    scores, successor, _ = model.training_losses(steps, positions=(0, 1), include_policy=(True, True),
                                                 include_difference=True)
    assert [value.item() for value in scores if value is not None] == pytest.approx(
        [first.logp.item(), second.logp.item()], abs=1e-4,
    )
    from autospire.mlx_model.recipe_policy import _unit_rms_norm

    expected = model.predict_next_rows(initial, first.command_ordinal, first.selection, (0, 2))
    truth = _unit_rms_norm(mx.stack((model.entities(targets.sparse_after)[0].astype(mx.float32), model.removed)))
    assert expected.shape == (2, 16) and successor[0] is not None
    assert successor[0].item() == pytest.approx(mx.square(expected - truth).mean().item(), abs=1e-4)

    private = CriticInputs(frame.revision, CriticDrawOrder(np.array([3], dtype=np.uint32),
                           np.array([0], dtype=np.uint32)), np.array([4], dtype=np.uint32), None, None, None)

    def loss(policy: RecipePolicy) -> mx.array:
        records, values = policy.training_batch_critic_losses(
            ((steps, (0, 1), (True, True), True),),
            readout_rows=policy.training_history_readouts(((steps, 1),))[0], critic_inputs=(private, private),
        )
        probabilities, successors, _ = records[0]
        return sum((value.sum() for value in (*probabilities, *successors, *values) if value is not None), mx.array(0.0))

    value, gradients = nn.value_and_grad(model, loss)(model)
    assert mx.isfinite(value).item()
    flattened = dict(tree_flatten(gradients))
    for name in ("entities.projection.weight", "history.pooling_attention.key_proj.weight",
                 "history.readout.weight", "scene_summary", "scene.blocks.1.feed_forward_in.weight",
                 "critic.definition_projection.weight", "critic.readout.weight"):
        assert mx.any(flattened[name] != 0).item(), name

    memory = model.training_memory(0, 0)
    shape, = model.training_memory_work(steps[:1], include_policy=(True,), include_difference=(True,))
    assert memory.history_width == history_width and memory.history_heads == history_heads
    assert (memory.critic_feed_forward, memory.critic_readout) == (30, 26)
    assert (memory.scene_layers, memory.successor_layers) == (2, 1)
    assert (shape.scene_rows, shape.successor_rows) == (6, 11)
    actor_only = memory.scene(1, shape.scene_rows, shape.scene_pairs, shape.scene_auxiliary_rows, 0)
    assert memory.plan_scenes((shape,), resident_bytes=0, budget_bytes=actor_only.peak_bytes) is None
    history_args = (2, 3, 60, 5, 7)
    baseline_peak, _ = memory.history_peak(*history_args, pool_rows=30)
    for larger in (replace(memory, history_width=history_width + 16), replace(memory, history_heads=history_heads + 1)):
        assert larger.history_peak(*history_args, pool_rows=30)[0] > baseline_peak
        assert larger.history_resident_bytes(2, 3) == memory.history_resident_bytes(2, 3)


def test_native_preview_operand_distinguishes_otherwise_identical_targets() -> None:
    mx.random.seed(734)
    model = RecipePolicy(8, 8, operations=("use",), roles=("source", "target", "target_preview"))

    def route(ordinal: int, target: int, preview: int) -> wire.RecipeActionRoute:
        return wire.RecipeActionRoute(operation="use", command_ordinal=ordinal, operands=[
            wire.RecipeActionOperand(role=name, value=Oneof(field="row", value=row))
            for name, row in (("source", 0), ("target", target), ("target_preview", preview))
        ])

    # Both enemies have the same public content. Only the two published preview rows differ.
    def decision(reverse: bool) -> DecisionRecipes:
        return _decode(_rows(0, 1, 1, 3, 4), wire.RecipeRouteDomain(actions=[
            route(0, 1, 4 if reverse else 3), route(1, 2, 3 if reverse else 4),
        ]))

    first, second = decision(False), decision(True)
    left, right = model(first), model(second)
    assert abs(left.root_log_probs[0].item() - left.root_log_probs[1].item()) > 1e-6
    np.testing.assert_allclose(left.root_log_probs.tolist(), list(reversed(right.root_log_probs.tolist())), atol=1e-6)
    targets = RecipeTargets((), first.entities, ())
    original = model.advance_history(None, RecipeStep(first, 0, None, targets))
    matched = model.advance_history(None, RecipeStep(second, 1, None, targets))
    np.testing.assert_allclose(original.latest.tolist(), matched.latest.tolist(), atol=1e-6)


@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
def test_map_travel_scores_use_native_ordinals_and_branch_keys(precision: str) -> None:
    mx.random.seed(654)
    model = RecipePolicy(8, 8, operations=("travel",), roles=("map_node", "row", "col"),
                         relation_kinds=("map_child",), compute_dtype=precision)

    def frame(ids: tuple[int, ...], destinations: Sequence[tuple[int, int, int]]) -> DecisionRecipes:
        routes = wire.RecipeRouteDomain(actions=[
            wire.RecipeActionRoute(operation="travel", command_ordinal=ordinal, operands=[
                wire.RecipeActionOperand(role=role, value=Oneof(field=kind, value=value))
                for role, kind, value in (("map_node", "row", node), ("row", "scalar", floor), ("col", "scalar", col))
            ]) for ordinal, (node, floor, col) in enumerate(destinations)
        ])
        edges = tuple(wire.RecipeRelation(source=source, target=target, kind="map_child")
                      for source, target in ((2, 3), (2, 4), (3, 6), (4, 7), (6, 8), (7, 9)))
        return _decode(_rows(*ids), routes, *edges, sections=(("context", 1), ("player", 1), ("map_nodes", 8)))

    # Native order is right, jump, left. The jump shares a column with the
    # left choice and is absent from the current node's children.
    destinations = ((4, 1, 5), (5, 3, 1), (3, 1, 1))
    original = frame((0, 1, 2, 3, 3, 3, 4, 4, 5, 5), destinations)
    changed = frame((0, 1, 2, 3, 3, 3, 4, 4, 6, 5), destinations)
    state, changed_state = model.decisions(tuple(map(model.prepare_decision, (original, changed))), (None, None))
    encoding = state.prepared.encoding
    assert state.prepared.scene.token_count == 10
    assert state.prepared.actions.position.owners == (2, 0, 1)
    assert state.prepared.actions.position.values == (0, 1, 0)
    left, right, jump = map(encoding.input_position, (3, 4, 5))
    assert mx.array_equal(state.entity_keys[left], state.entity_keys[right]).item()
    assert not mx.allclose(state.root_log_probs[0], state.root_log_probs[2], atol=1e-6).item()
    # Changing node 8 (a 2-hop descendant of node 3) propagates upward through map_up into node 3.
    assert not mx.array_equal(state.entity_keys[left], changed_state.entity_keys[left]).item()
    assert mx.array_equal(state.entity_keys[jump], changed_state.entity_keys[jump]).item()

    reversed_state = model(frame((0, 1, 2, 3, 3, 3, 4, 4, 5, 5), destinations[::-1]))
    np.testing.assert_allclose(state.root_log_probs.tolist(), reversed_state.root_log_probs.tolist()[::-1], atol=1e-6)
    requests = [((RecipeStep(original, i, None, RecipeTargets((), original.entities, ())),), (0,), (True,), False)
                for i in range(len(destinations))]
    scores = []
    for [score], _, _ in model.training_batch_losses(requests):
        assert score is not None
        scores.append(score.item())
    np.testing.assert_allclose(scores, state.root_log_probs.tolist(), atol=1e-6)

    def objective(policy: RecipePolicy) -> mx.array:
        [([score], _, _)] = policy.training_batch_losses(requests[:1])
        assert score is not None
        return -score

    loss, grads = nn.value_and_grad(model, objective)(model)
    assert mx.isfinite(loss).item()
    assert mx.any(grads["scene_encoder"]["map_up"]["weight"] != 0).item()
    assert mx.any(grads["scene_encoder"]["map_down"]["weight"] != 0).item()


def test_successor_ema_maps_visible_rows_with_unit_rms_normalization() -> None:
    from autospire.mlx_model.recipe_policy import _unit_rms_norm

    mx.random.seed(935)
    model = RecipePolicy(8, 8, operations=("end_turn",), roles=(), relation_kinds=("map_child",))
    routes = wire.RecipeRouteDomain(actions=[wire.RecipeActionRoute(operation="end_turn")])
    sections = (("context", 1), ("player", 1))
    no_map = _decode(_rows(0, 1), routes, sections=sections)
    edge = wire.RecipeRelation(source=2, target=3, kind="map_child")
    before = _decode(_rows(0, 1, 2, 3), routes, edge, sections=(*sections, ("map_nodes", 2)))
    visited = _decode(_rows(0, 1, 2, 4), routes, edge, sections=(*sections, ("map_nodes", 2)))
    frames = ((before, visited), (before, no_map), (no_map, visited))
    steps = tuple(RecipeStep(old, 0, None, RecipeTargets((1, 0), new.entities, (1, 0)), after=new)
                  for old, new in frames)

    model.scene_ema_parameters()
    actual = model._successor_targets(steps)
    for step, (_, new), values in zip(steps, frames, actual, strict=True):
        prepared = model.prepare_decision(new)
        tokens, = model.scene_encoder((prepared.encoding,), model._encoded_entities((prepared,))).tokens
        expected = _unit_rms_norm(tokens[mx.array([1, 0])].astype(mx.float32))
        assert mx.allclose(values, expected, atol=1e-6).item()
        rms = mx.sqrt(mx.mean(mx.square(values), axis=-1))
        np.testing.assert_allclose(np.asarray(rms), np.ones(2), atol=1e-5)
        predicted = model.predict_next_rows(model(step.decision), 0, None, (1, 0))
        assert predicted.shape == values.shape == (2, 8)
    observed = steps[0].observed
    assert observed is not None and observed.before == observed.after == (3,)


def test_noncombat_and_combat_apply_scene_scoped_visibility() -> None:
    mx.random.seed(853)
    model = RecipePolicy(8, 8, operations=("end_turn",), roles=(), relation_kinds=("map_child",))
    sections = (("context", 1), ("player", 1), ("deck", 3), ("map_nodes", 4))
    relations = (
        wire.RecipeRelation(source=0, target=6, kind="map_origin"),
        wire.RecipeRelation(source=5, target=6, kind="map_child"),
        wire.RecipeRelation(source=6, target=7, kind="map_child"),
        wire.RecipeRelation(source=7, target=8, kind="map_child"),
    )
    public_rows = (0, 1, 2, 3, 4, 0, 5, 6, 7)
    picker = _decode(_rows(*public_rows), wire.RecipeRouteDomain(choice=wire.RecipeChoiceRoute(
        rows=[2, 3, 4], minimum=1, maximum=1, cancelable=True,
    )), *relations, sections=sections)
    combat = _decode(_rows(*public_rows, 0), wire.RecipeRouteDomain(actions=[wire.RecipeActionRoute(operation="end_turn")]),
                     *relations, sections=(*sections, ("combat", 1)))
    items = tuple(map(model.prepare_decision, (picker, combat)))
    # Non-combat picker retains context(0), player(1), deck(2,3,4), and depth-2 map_nodes(6,7,8).
    assert items[0].scene.retained == (0, 1, 2, 3, 4, 6, 7, 8)
    # Combat hides deck(2,3,4) and map_nodes(5,6,7,8), retaining context(0), player(1), combat(9).
    assert items[1].scene.retained == (0, 1, 9)
    state = model(items[0])
    legal, logp = model.prefix_distribution(state, 0, legal=(0, 1, 2, "cancel"))
    assert legal == (0, 1, 2, "cancel") and mx.isfinite(logp).all().item()
    assert items[0].scene.row_position(2) == 2
    assert not mx.array_equal(state.context_tokens[model._entity_offset + 2],
                              state.context_tokens[model._entity_offset + 3]).item()


@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
def test_combat_folds_nested_details_and_excludes_preview_values_from_state(precision: str) -> None:
    mx.random.seed(912)
    model = RecipePolicy(8, 8, operations=("use",), roles=("source", "target", "target_preview"),
                         relation_kinds=("boss", "orb", "power", "parameter", "preview_target", "pet"),
                         compute_dtype=precision)
    routes = wire.RecipeRouteDomain(actions=[
        wire.RecipeActionRoute(operation="use", command_ordinal=ordinal, operands=[
            wire.RecipeActionOperand(role=role, value=Oneof(field="row", value=row))
            for role, row in (("source", 3), ("target", target), ("target_preview", preview))
        ], choice=wire.RecipeChoiceRoute(command_ordinal=ordinal, rows=[5, 6], maximum=2))
        for ordinal, (target, preview) in enumerate(((5, 10), (6, 11)))
    ])
    sections = (("context", 1), ("combat", 1), ("boss", 1), ("hand", 1), ("map_nodes", 1), ("enemies", 2),
                ("powers", 1), ("pets", 1), ("parameters", 4), ("draw", 0))
    edges = tuple(wire.RecipeRelation(source=source, target=target, kind=kind) for source, target, kind in (
        (0, 2, "boss"), (5, 7, "power"), (7, 9, "parameter"), (5, 8, "pet"),
        (3, 10, "parameter"), (3, 11, "parameter"), (10, 5, "preview_target"), (11, 6, "preview_target"),
    ))

    def frame(detail: int, previews: tuple[int, int]) -> DecisionRecipes:
        rows = _rows(0, 1, 2, 3, 4, 5, 5, 6, 7, detail, *previews, 0)
        return _decode(rows, routes, *edges, sections=sections)

    first = model(frame(0, (1, 2)))
    changed_detail = model(frame(4, (1, 2)))
    changed_preview = model(frame(0, (2, 1)))
    # Combat hides map_nodes(4), folded parameter(9->7), and preview targets(10,11).
    # Independent power(7), pet(8), boss(2), and unattached parameter(12) stay retained.
    assert first.prepared.scene.retained == (0, 1, 2, 3, 5, 6, 7, 8, 12)
    assert first.prepared.scene.row_position(5) == 4
    encoding = first.prepared.encoding
    assert first.prepared.entities.row_count == 12
    assert not mx.allclose(first.entity_keys[encoding.input_position(5)],
                           changed_detail.entity_keys[encoding.input_position(5)]).item()
    assert mx.array_equal(first.entity_keys[encoding.input_position(6)],
                          changed_detail.entity_keys[encoding.input_position(6)]).item()
    assert mx.array_equal(first.residuals, changed_preview.residuals).item()
    assert not mx.allclose(first.root_log_probs, changed_preview.root_log_probs).item()
    left = model.predict_next_rows(first, 0, (0,), (5, 6))
    right = model.predict_next_rows(changed_preview, 0, (0,), (5, 6))
    assert mx.array_equal(left, right).item()
    native = first.prepared.scene
    decision = first.prepared.decision
    assert decision.routes is not None
    dense_encoding = SceneEncoding(
        native.row_count, None, native.retained, native.folds, native.relations,
        native.owner_tags, native.map_edges, native.map_hops,
    )
    dense = model(replace(first.prepared, entities=model.entities.prepare_batch((decision.entities,)),
                          actions=model._routes(decision.routes.actions, scene=native, encoding=dense_encoding),
                          encoding=dense_encoding))
    assert mx.allclose(first.residuals, dense.residuals, atol=1e-6).item()
    assert mx.allclose(first.root_log_probs, dense.root_log_probs, atol=1e-6).item()
    _, compact_prefix = model.prefix_distribution(first, 0, (0,), legal=(1, "submit"))
    _, dense_prefix = model.prefix_distribution(dense, 0, (0,), legal=(1, "submit"))
    assert mx.allclose(compact_prefix, dense_prefix, atol=1e-6).item()


@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
def test_successor_ema_filters_visible_rows_unit_normalizes_and_detaches_target_side(precision: str) -> None:
    from autospire.mlx_model.recipe_policy import _unit_rms_norm

    mx.random.seed(563)
    model = RecipePolicy(8, 8, operations=("end_turn",), roles=(), relation_kinds=("intent",),
                         compute_dtype=precision)
    legal = wire.RecipeRouteDomain(actions=[wire.RecipeActionRoute(operation="end_turn")])
    before = _decode(_rows(0, 1, 2, 3, 4), legal,
                     sections=(("context", 1), ("combat", 1), ("enemies", 1), ("deck", 1), ("draw", 1)))
    after = _decode(_rows(0, 1, 2, 4, 5, 7), legal, wire.RecipeRelation(source=2, target=3, kind="intent"),
                    sections=(("context", 1), ("combat", 1), ("enemies", 1), ("intents", 1),
                              ("deck", 1), ("draw", 1)))
    # Include hidden deck row (3 -> 4) in targets: v8 filters it cleanly without asserting.
    target = RecipeTargets((1, 2, 3), after.entities, (1, 2, 4))
    step = RecipeStep(before, 0, None, target, after=after)
    assert step.visible_before_rows == (1, 2)
    assert step.visible_target_rows == (1, 2)
    model.scene_ema_parameters()
    original = model._successor_targets((step,))[0]
    assert original.shape == (2, 8)
    work, = model.training_memory_work((step,), include_policy=(False,), include_difference=(True,))
    assert (work.teacher_rows, work.successor_readout_rows) == (3, 2)
    assert step.target_encoding is not None and step.target_encoding.input_rows == (1, 2, 3)
    native = scene_layout(after)
    dense = SceneEncoding(native.row_count, None, native.retained, native.folds, native.relations, native.owner_tags)
    full, = model.scene_encoder((dense,), model.entities(after.entities)).tokens
    positions = tuple(native.row_position(row) for row in step.visible_target_rows)
    expected_targets = _unit_rms_norm(full[mx.array(positions)].astype(mx.float32))
    assert mx.allclose(original, expected_targets, atol=1e-6).item()

    def objective(policy: RecipePolicy) -> mx.array:
        _, losses, _ = policy.training_batch_losses([((step,), (0,), (False,), True)])[0]
        assert losses[0] is not None
        return losses[0]

    loss, gradients = nn.value_and_grad(model, objective)(model)
    assert mx.isfinite(loss).item()
    weights = gradients["entities"]["embedding"]["weight"]
    # Before scene uses tokens {0, 1, 2, 4} (deck row 3 is hidden); target rows {5, 7} are detached.
    assert mx.any(weights[2] != 0).item()
    assert mx.all(weights[5:] == 0).item()
    assert "_scene_teacher" not in model.trainable_parameters()
    snapshot = model.scene_ema_parameters()
    model.entities.embedding.weight = model.entities.embedding.weight + 0.25
    assert mx.array_equal(original, model._successor_targets((step,))[0]).item()
    model.advance_scene_ema(0.5)
    expected = snapshot["entities.embedding.weight"] + 0.125
    np.testing.assert_allclose(model.scene_ema_parameters()["entities.embedding.weight"].tolist(),
                               expected.tolist(), atol=1e-6)
    assert not mx.allclose(original, model._successor_targets((step,))[0]).item()
    model.load_scene_ema_parameters(snapshot)
    assert mx.array_equal(original, model._successor_targets((step,))[0]).item()


def test_noncombat_teacher_only_embeds_readout_rows_and_direct_relation_inputs() -> None:
    from autospire.mlx_model.recipe_policy import _unit_rms_norm

    model = RecipePolicy(8, 8, operations=("end_turn",), roles=(), relation_kinds=("link",))
    legal = wire.RecipeRouteDomain(actions=[wire.RecipeActionRoute(operation="end_turn")])
    before = _decode(_rows(1, 2), legal)
    after = _decode(_rows(1, 2, 3, 4), legal, wire.RecipeRelation(source=0, target=1, kind="link"),
                    wire.RecipeRelation(source=1, target=2, kind="link"))
    target = RecipeTargets((0, 1), after.entities, (0, 0))
    step = RecipeStep(before, 0, None, target, after=after)
    assert step.target_encoding is not None and step.target_encoding.input_rows == (0, 1)
    assert step.target_encoding.message_count == 2
    target_values, = model._successor_targets((step,))
    full, = model.scene_encoder((scene_layout(after).actor_encoding(),), model.entities(after.entities)).tokens
    expected = _unit_rms_norm(mx.broadcast_to(full[0], (2, 8)).astype(mx.float32))
    assert mx.allclose(target_values, expected, atol=1e-6).item()


def test_successor_extends_residuals_with_actual_choice_and_reads_entity_outputs(monkeypatch: pytest.MonkeyPatch) -> None:
    from autospire.mlx_model.layers import PackedStackParameters

    mx.random.seed(123)
    model = RecipePolicy(8, 16, operations=(), roles=(), schedule="AB | B")
    frame = _decode(_rows(1, 2, 3), wire.RecipeRouteDomain(choice=wire.RecipeChoiceRoute(
        rows=[0, 1, 2], minimum=0, maximum=3, ordered=True, allow_repeated=True, cancelable=True,
    )))
    state = model(frame)
    original = model._successor_readout
    inputs: list[mx.array] = []
    expected: list[mx.array] = []

    def record(
        weights: PackedStackParameters, tokens: Sequence[mx.array], rows: Sequence[tuple[int, ...]],
    ) -> list[mx.array]:
        inputs.extend(tokens)
        packed = model._scene_pack(tokens)
        program = model._successor_programs
        dense = program.run(packed.tokens, packed.offsets, weights, program.attention_for(packed.starts))
        expected.append(model.successor_out(model.successor_norm(dense[mx.array((2, 4))])))
        return original(weights, tokens, rows)

    selections = ((0, 1), (1, 0), (0, 0), (0,), (), None)
    with monkeypatch.context() as scoped:
        scoped.setattr(model, "_successor_readout", record)
        rows = [model.predict_next_rows(state, 0, picks, (0, 2)) for picks in selections]
    assert [len(tokens) for tokens in inputs] == [9, 9, 9, 8, 7, 7]
    for tokens, reference, prediction in zip(inputs, expected, rows, strict=True):
        assert mx.array_equal(tokens[:5], state.residuals).item()
        np.testing.assert_allclose(prediction.tolist(), reference.tolist(), atol=1e-6)
    for i, j in ((0, 1), (2, 3), (4, 5)):
        assert not mx.allclose(rows[i], rows[j], rtol=0, atol=1e-6).item()
    # Identical unordered selections can arrive in either candidate order.
    unordered = [_decode(_rows(1, 2, 3), wire.RecipeRouteDomain(choice=wire.RecipeChoiceRoute(
        rows=candidates, minimum=0, maximum=2,
    ))) for candidates in ([0, 2, 1], [2, 0, 1])]
    first, second = [model.predict_next_rows(model(item), 0, (0, 1), (1,)) for item in unordered]
    np.testing.assert_allclose(first.tolist(), second.tolist(), atol=1e-6)
    with pytest.raises(RecipeError, match="outside the recipe choice"):
        model.predict_next_rows(state, 0, (-1,), (1,))
    with pytest.raises(RecipeError, match="cannot be canceled"):
        model.predict_next_rows(model(unordered[0]), 0, None, (1,))


def test_bf16_frozen_batches_reuse_traces_with_different_boundaries_and_match_single_scores() -> None:
    mx.random.seed(43)
    model = RecipePolicy(8, 352, operations=("use",), roles=("source", "target"), relation_kinds=("preview_target",),
                         compute_dtype="bfloat16", heads=11, schedule="ABCD | D")
    frames = []
    routes = wire.RecipeRouteDomain(actions=[
        wire.RecipeActionRoute(operation="use", command_ordinal=i, operands=[
            wire.RecipeActionOperand(role="source", value=Oneof(field="row", value=i)),
            wire.RecipeActionOperand(role="target", value=Oneof(field="row", value=i + 1)),
        ]) for i in range(6)
    ])
    for length in (73, 112):
        frame = _decode(_rows(*(i % 8 for i in range(length))), routes, *(
            wire.RecipeRelation(source=i % 8, target=i, kind="preview_target", position=i % 5) for i in range(length)
        ))
        frames.append(model.prepare_decision(frame))
    prepared = [frames[i % 2] for i in range(32)]
    states = model.decisions(prepared, [None] * 32)
    actor = model.sample_roots(states, [mx.random.key(i) for i in range(32)])
    batched = model.scene_compile_metrics()
    reversed_states = model.decisions(prepared[::-1], [None] * 32)[::-1]
    # Reversing the order changes the offsets while keeping both capacities fixed.
    assert model.scene_compile_metrics()["traces"] == batched["traces"] == 1
    single = [model(frame) for frame in frames]
    for i, sample in enumerate(actor):
        reference = model.action_logp(single[i % 2], sample.command_ordinal, sample.selection)
        reordered = model.action_logp(reversed_states[i], sample.command_ordinal, sample.selection)
        assert sample.logp.item() == pytest.approx(reference.item(), abs=0.005)
        assert reordered.item() == pytest.approx(reference.item(), abs=0.005)
    metrics = model.scene_compile_metrics()
    assert metrics["traces"] == metrics["cache_entries"] == 3
    assert metrics["online_input_buckets"] == {"rows=3072,segments=32": 2, "rows=96,segments=1": 1,
                                               "rows=128,segments=1": 1}


def test_training_memory_matches_the_shared_capacity_tail_across_a_bucket_boundary() -> None:
    from autospire.mlx_model.recipe_batching import scene_capacity

    model = RecipePolicy(8, 16, operations=("end",), roles=(), heads=2)
    routes = wire.RecipeRouteDomain(actions=[wire.RecipeActionRoute(operation="end")])
    frames = [_decode(_rows(*(0,) * length), routes) for length in (254, 255)]
    prepared = [model.prepare_decision(frame) for frame in frames]
    steps = [RecipeStep(frame, 0, None, RecipeTargets((), frame.entities, ()), item)
             for frame, item in zip(frames, prepared, strict=True)]
    work = model.training_memory_work(steps, include_policy=(True, True), include_difference=(False, False))
    tokens, _ = model._scene_inputs(prepared, model._encoded_entities(prepared),
                                    [model.history.empty_history(mx.float32)] * 2)
    pack = model._scene_pack(tokens)
    assert pack.starts == (0, 256, 513)
    assert tuple(item.scene_rows for item in work) == (256, 257)
    assert len(pack.tokens) == scene_capacity(sum(item.scene_rows for item in work)) == 576


def test_successor_scene_estimate_matches_finite_nested_and_top_level_routes() -> None:
    def choice(ordinal: int) -> wire.RecipeChoiceRoute:
        return wire.RecipeChoiceRoute(rows=[1, 2], minimum=0, maximum=2, cancelable=True, command_ordinal=ordinal)

    operands = [wire.RecipeActionOperand(role="arg", value=Oneof(field="row", value=1)),
                wire.RecipeActionOperand(role="arg", value=Oneof(field="scalar", value=3)),
                wire.RecipeActionOperand(role="arg", value=Oneof(field="category", value="preview"))]
    decision = _decode(_rows(*(0,) * 28), wire.RecipeRouteDomain(actions=[
        wire.RecipeActionRoute(operation="use"),
        wire.RecipeActionRoute(operation="use", command_ordinal=1, operands=operands[:1]),
        wire.RecipeActionRoute(operation="use", command_ordinal=2, operands=operands),
        wire.RecipeActionRoute(operation="use", command_ordinal=3, choice=choice(3)),
        wire.RecipeActionRoute(operation="use", command_ordinal=4, operands=operands, choice=choice(4)),
    ], choice=choice(5)))
    model = RecipePolicy(8, 16, operations=("use",), roles=("arg",), categories=("preview",), heads=2)
    targets = RecipeTargets((0,), decision.entities, (0,))
    steps = tuple(_synthetic_step(decision, i, selection, targets)
                  for i, selection in enumerate((None, None, None, (), (0, 1), None)))
    policies = (False,) * len(steps)
    state = model(decision)
    rows = tuple(len(model._successor_tokens(state.prepared, step.command_ordinal, step.selection, state.residuals))
                 for step in steps)
    estimated = model.training_memory_work(steps, include_policy=policies, include_difference=(True,) * len(steps))
    assert tuple(shape.scene_rows for shape in estimated) == (30,) * 6
    assert rows == tuple(shape.successor_rows for shape in estimated) == (31, 32, 34, 32, 37, 32)
    assert tuple(shape.successor_pairs for shape in estimated) == (1024, 1024, 4096, 1024, 4096, 1024)


def test_memory_plan_counts_choice_scoring_without_repeating_backbone() -> None:
    frame = _decode(_rows(0, 1, 2, 3), wire.RecipeRouteDomain(choice=wire.RecipeChoiceRoute(
        rows=[0, 1, 2, 3], minimum=2, maximum=3, ordered=True, order_groups=[1, 0, 1, 0],
    )))
    model = RecipePolicy(8, 8, operations=(), roles=())
    targets = RecipeTargets((), frame.entities, ())
    ranked, flexible = (_synthetic_step(frame, 0, picks, targets) for picks in ((0, 2), (1, 0)))
    estimated = model.training_memory_work((ranked, flexible), include_policy=(True, True),
                                           include_difference=(False, False))
    first, second = estimated
    assert [(work.scene_rows, work.scene_pairs, work.scene_auxiliary_rows, work.successor_rows)
            for work in estimated] == [(6, 32**2, 11, 0), (6, 32**2, 27, 0)]
    memory = model.training_memory(0, 0)
    budget = memory.scene(1, first.scene_rows, first.scene_pairs, first.scene_auxiliary_rows, 0,
                          root_score_bytes=first.root_score_bytes).peak_bytes
    assert first.root_score_bytes == second.root_score_bytes >= 8 * (model.scene_summary.size + 1)
    assert memory.plan_scenes((first,), resident_bytes=0, budget_bytes=budget) is not None
    assert memory.plan_scenes((first,), resident_bytes=0, budget_bytes=budget - 1) is None
    assert memory.plan_scenes((second,), resident_bytes=0, budget_bytes=budget) is None


def test_critic_reuses_visible_relation_encoded_scene_with_stop_gradient_and_hidden_room_anchors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from typing import NoReturn

    from autospire.config import CriticConfig
    from autospire.critic_inputs import CriticInputs, CriticUnknownRooms
    from autospire.mlx_model.critic import CriticHead

    mx.random.seed(901)
    model = RecipePolicy(8, 8, operations=(), roles=(), relation_kinds=("power",), critic=CriticConfig(layers=1))
    assert model.critic is not None
    # Amplify readout weights so small relation-encoded differences are clearly resolved.
    model.critic.readout.weight = 50.0 * model.critic.readout.weight

    # Combat hides map_nodes(4,5) from scene tokens while unknown_rooms still references them.
    frame = _decode(_rows(0, 1, 2, 3, 4, 5), wire.RecipeRouteDomain(choice=wire.RecipeChoiceRoute(
        rows=[0, 1, 2, 3], minimum=1, maximum=3, ordered=True, cancelable=True,
    )), sections=(("context", 1), ("combat", 1), ("hand", 2), ("map_nodes", 2)))
    step = _synthetic_step(frame, 0, (0, 1), RecipeTargets((2,), frame.entities, (2,)))
    private = CriticInputs(
        frame.revision, None, None, None, None,
        CriticUnknownRooms(np.array([0, 1], dtype=np.uint32), np.array([1, 2], dtype=np.uint8)),
    )
    readout = model.history.empty_history(mx.float32)
    requests = (((step,), (0,), (False,), False),)
    assert step.scene.token_count == 4
    expected_visible, = model.scene_encoder(
        (step.encoding,), model._encoded_entities((model.prepare_decision(frame),)),
    ).tokens
    evaluate_packed = CriticHead.forward_packed
    seen_visible_rows: list[bool] = []

    def inspect_packed_inputs(
        head: CriticHead, packed_visible: mx.array, visible_starts: Sequence[int],
        enemy_anchors: mx.array | None, room_anchors: mx.array | None,
        packed_histories: mx.array, history_count_per_decision: int,
        inputs: Sequence[CriticInputs], definitions: nn.Embedding,
    ) -> mx.array:
        for lo, hi in zip(visible_starts[:-1], visible_starts[1:], strict=True):  # noqa: RUF007
            assert hi - lo == 4
            assert mx.allclose(packed_visible[lo:hi], expected_visible, atol=1e-6).item()
            seen_visible_rows.append(True)
        # Hidden map_nodes(4, 5) were still embedded on demand as Critic room anchors.
        assert room_anchors is not None and room_anchors.shape == (2, 8)
        return evaluate_packed(
            head, packed_visible, visible_starts, enemy_anchors, room_anchors,
            packed_histories, history_count_per_decision, inputs, definitions,
        )

    def unexpected(*args: object, **kwargs: object) -> NoReturn:
        pytest.fail("a critic-only request must bypass the policy backbone")

    with monkeypatch.context() as scoped:
        scoped.setattr(CriticHead, "forward_packed", inspect_packed_inputs)
        scoped.setattr(model, "_scene_forward_packed", unexpected)
        terms, values = model.training_batch_critic_losses(
            requests * 2, readout_rows=(readout, readout), critic_inputs=(None, private),
        )
    assert seen_visible_rows == [True]
    assert terms == [([None], [None], [None])] * 2
    expected = model.training_critic_values(requests, readout_rows=(readout,), critic_inputs=(private,))
    assert expected.shape == (1, model.critic.bins)
    missing, prediction = values
    assert missing is None
    assert prediction is not None and prediction.shape == (model.critic.bins,)
    assert prediction.tolist() == pytest.approx(expected[0].tolist())
    mixed = (((step,), (0,), (True,), False),)
    [([probability], _, _)], [joint] = model.training_batch_critic_losses(
        mixed, readout_rows=(readout,), critic_inputs=(private,),
    )
    [([actor], _, _)] = model.training_batch_losses(mixed, readout_rows=(readout,))
    assert probability is not None and actor is not None and mx.allclose(probability, actor).item()
    assert joint is not None and mx.allclose(joint, expected[0]).item()
    work, = model.training_memory_work((step,), include_policy=(False,), include_difference=(False,), include_critic=(True,))
    assert (work.scene_rows, work.scene_pairs, work.scene_auxiliary_rows, work.public_rows) == (0, 0, 0, 4)

    # Critic gradients must be stopped at scene_encoder output (zero grad into scene_encoder).
    def critic_only_loss(policy: RecipePolicy) -> mx.array:
        return mx.sum(policy.training_critic_values(requests, readout_rows=(readout,), critic_inputs=(private,)))

    _, critic_grads = nn.value_and_grad(model, critic_only_loss)(model)
    from mlx.utils import tree_flatten
    for name, grad in tree_flatten(critic_grads["scene_encoder"]):
        assert mx.all(grad == 0).item(), name
    assert mx.any(critic_grads["critic"]["readout"]["weight"] != 0).item()

    # Swapping a power relation between two identical enemies must change the Critic value!
    base_routes = wire.RecipeRouteDomain(actions=[wire.RecipeActionRoute(operation="end_turn")])
    swap_model = RecipePolicy(8, 8, operations=("end_turn",), roles=(), relation_kinds=("power",),
                              critic=CriticConfig(layers=1))
    assert swap_model.critic is not None
    swap_model.critic.readout.weight = 100.0 * swap_model.critic.readout.weight
    # Player(0), Enemy A(1)=id2, Enemy B(2)=id2, Power X(3)=id5, Power Y(4)=id6
    f1 = _decode(_rows(0, 2, 2, 5, 6), base_routes,
                 wire.RecipeRelation(source=0, target=3, kind="power"),
                 wire.RecipeRelation(source=1, target=4, kind="power"),
                 sections=(("combat", 1), ("enemies", 2), ("powers", 2)))
    f2 = _decode(_rows(0, 2, 2, 5, 6), base_routes,
                 wire.RecipeRelation(source=0, target=4, kind="power"),
                 wire.RecipeRelation(source=1, target=3, kind="power"),
                 sections=(("combat", 1), ("enemies", 2), ("powers", 2)))
    s1 = RecipeStep(f1, 0, None, RecipeTargets((), f1.entities, ()))
    s2 = RecipeStep(f2, 0, None, RecipeTargets((), f2.entities, ()))
    c_in = CriticInputs("r", None, None, None, None, None)
    v1 = swap_model.training_critic_values((((s1,), (0,), (False,), False),), readout_rows=(readout,), critic_inputs=(c_in,))
    v2 = swap_model.training_critic_values((((s2,), (0,), (False,), False),), readout_rows=(readout,), critic_inputs=(c_in,))
    assert not mx.allclose(v1, v2, atol=1e-5).item()


@pytest.mark.parametrize(("choice", "credit", "audit_tie", "branches"), [
    (False, 0.0, False, [{"critic"}, {"history"}]),
    (True, 0.0, False, [{"critic"}, {"scene"}, {"history"}]),
    (True, 0.6, False, [{"critic"}, {"scene"}, {"history"}]),
    (True, 0.0, True, [{"critic"}, {"history"}]),
])
def test_recipe_branch_vjps_match_all_parameter_update(
    choice: bool, credit: float, audit_tie: bool, branches: list[set[str]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    from collections.abc import Callable

    from mlx.optimizers import AdamW
    from mlx.utils import tree_flatten, tree_map

    from autospire.config import CriticConfig
    from autospire.critic_inputs import CriticInputs
    from autospire.training.critic_credit import CriticCreditStep
    from autospire.training.rloo import (
        RLOOMetrics,
        RLOOOptions,
        Rollout,
        TrainingParameterGroups,
        _ParameterTree,
        train_rloo,
    )

    mx.random.seed(236)
    model = RecipePolicy(8, 8, operations=("end", "use"), roles=(), critic=CriticConfig(layers=1))
    routes = wire.RecipeRouteDomain(actions=[wire.RecipeActionRoute(operation="end")])
    if choice:
        routes.actions.append(wire.RecipeActionRoute(operation="use", command_ordinal=1))
    frame = _decode(_rows(1, 2, 3), routes)
    targets = RecipeTargets((0,), frame.entities, (1,), (2,)) if choice else RecipeTargets((), frame.entities, ())
    step = RecipeStep(frame, 0, None, targets)
    steps = (step, step) if choice else (step,)
    private = CriticInputs(frame.revision, None, None, None, None, None)
    behavior = (-1.0,) * len(steps)
    if audit_tie:
        scores, _, _ = model.training_losses(steps, positions=tuple(range(len(steps))),
                                             include_policy=(True,) * len(steps), include_difference=False)
        behavior = tuple(score.item() for score in scores if score is not None)
    episodes = tuple(Rollout(
        steps, reward, behavior, critic_inputs=(private,) * len(steps),
        critic_credit=(CriticCreditStep(0.0, False, 0),) * len(steps),
    ) for reward in ((0.7, 0.7) if audit_tie else (0.7, 0.3)))
    params = model.trainable_parameters()
    teacher = model.scene_ema_parameters()
    options = RLOOOptions(difference_weight=0.0 if audit_tie else 0.5, critic_value_weight=0.5,
                          critic_credit_weight=credit, max_grad_norm=0.04)

    def update() -> tuple[RLOOMetrics, tuple[_ParameterTree, ...]]:
        optimizer = AdamW(0.01, weight_decay=0.1)
        # Seed momentum on every parameter so omitted branches still receive an optimizer update.
        optimizer.apply_gradients(tree_map(mx.ones_like, params), params)
        metrics = train_rloo(
            model, optimizer, (episodes,), options=options, debug_validation=audit_tie,
            training_memory_budget_bytes=mx.get_active_memory() + (128 << 20),
        )
        return metrics, (model.trainable_parameters(), optimizer.state, model.scene_ema_parameters())

    value_and_grad = mx.value_and_grad
    observed: list[set[str]] = []

    def record(
        objective: Callable[..., object], argnums: int | Sequence[int] = 0,
    ) -> Callable[..., object]:
        transformed = value_and_grad(objective, argnums)

        def evaluate(parameters: _ParameterTree, *arguments: object) -> object:
            assert "entities" in parameters
            observed.append(set(parameters) & {"scene", "critic", "history"})
            return transformed(parameters, *arguments)

        return evaluate

    with monkeypatch.context() as scoped:
        scoped.setattr(mx, "value_and_grad", record)
        actual, actual_trees = update()
    assert observed == branches
    if audit_tie:
        assert actual.policy_objective_decision_count == 0
        assert actual.max_behavior_log_probability_error is not None

    def all_parameters(_model: RecipePolicy, params: _ParameterTree) -> TrainingParameterGroups:
        return TrainingParameterGroups(params, params, params, params)

    model.update(params)
    model.load_scene_ema_parameters(teacher)
    with monkeypatch.context() as scoped:
        scoped.setattr(RecipePolicy, "training_parameter_groups", all_parameters)
        expected, expected_trees = update()
    assert actual.loss == pytest.approx(expected.loss)
    assert actual.gradient_norm == pytest.approx(expected.gradient_norm)
    assert actual.gradient_clip_scale is not None and actual.gradient_clip_scale < 1
    assert actual.gradient_clip_scale == pytest.approx(expected.gradient_clip_scale)
    for actual_tree, expected_tree in zip(actual_trees, expected_trees, strict=True):
        leaves, reference = dict(tree_flatten(actual_tree)), dict(tree_flatten(expected_tree))
        assert leaves.keys() == reference.keys()
        for name, array in leaves.items():
            np.testing.assert_allclose(np.asarray(array), np.asarray(reference[name]), atol=1e-7, rtol=2e-6, err_msg=name)


def test_recipe_critic_update_with_frozen_history() -> None:
    from mlx.optimizers import AdamW
    from mlx.utils import tree_flatten

    from autospire.config import CriticConfig
    from autospire.critic_inputs import CriticInputs
    from autospire.training.critic_credit import CriticCreditStep
    from autospire.training.rloo import RLOOOptions, Rollout, train_rloo

    model = RecipePolicy(8, 8, operations=("end",), roles=(), critic=CriticConfig(layers=1))
    assert model.critic is not None
    model.freeze()
    model.critic.unfreeze()
    frozen = dict(tree_flatten(model.parameters()))
    frame = _decode(_rows(1, 2), wire.RecipeRouteDomain(actions=[wire.RecipeActionRoute(operation="end")]))
    step = RecipeStep(frame, 0, None, RecipeTargets((), frame.entities, ()))
    private = CriticInputs(frame.revision, None, None, None, None, None)
    group = tuple(Rollout(
        (step, step), reward, (0.0, 0.0), critic_inputs=(private, private),
        critic_credit=(CriticCreditStep(0.0, False, 0),) * 2,
    ) for reward in (0.7, 0.3))

    metrics = train_rloo(
        model, AdamW(0.01), (group,), options=RLOOOptions(difference_weight=0, critic_value_weight=0.5),
        training_memory_budget_bytes=mx.get_active_memory() + (128 << 20),
    )
    assert metrics.did_update and metrics.critic_decisions == 4
    assert metrics.history_adjoint_cohort_count == 0
    updated = dict(tree_flatten(model.parameters()))
    assert not mx.array_equal(updated["critic.readout.bias"], frozen["critic.readout.bias"]).item()
    for name, value in frozen.items():
        if not name.startswith("critic."):
            assert mx.array_equal(updated[name], value).item(), name


def test_mingru_history_budget_admits_heavy_prefix_and_rejects_larger_one() -> None:
    from autospire.training.rloo import RLOOError, _Episode, _plan_recipe_update

    routes = wire.RecipeRouteDomain(actions=[wire.RecipeActionRoute(operation="wait"),
                                           wire.RecipeActionRoute(operation="wait", command_ordinal=1)])
    before = _decode(_rows(*(1,) * 32), routes)
    after = _decode(_rows(*((2,) * 16 + (1,) * 16)), routes)
    step = RecipeStep(before, 0, None, RecipeTargets((), after.entities, ()), after=after)
    assert step.observed is not None and len(step.observed.before) == len(step.observed.after) == 16
    model = RecipePolicy(8, 352, operations=("wait",), roles=(), heads=11, schedule="ABCD | D", history_slots=4,
                         compute_dtype=mx.bfloat16)
    memory = model.training_memory(96 << 20, 64 << 20)
    budget = 768 << 20
    optimizer_peak = memory.optimizer_peak(muon=False)

    def episode(prefix_length: int) -> _Episode[RecipeStep]:
        return _Episode(index=0, steps=(step,) * (prefix_length + 1), choices=(False,) * prefix_length + (True,),
                        covered=(False,) * (prefix_length + 1), behavior_logs=(0.0,) * (prefix_length + 1),
                        advantage=1.0, policy_scale=1.0, policy_signal=True)

    plan = _plan_recipe_update(model, (episode(160),), memory=memory, budget_bytes=budget,
                               optimizer_peak_bytes=optimizer_peak, separate_critic=False)
    assert len(plan.cohorts) == 1 and plan.cohorts[0].batches[0][0].positions == (160,)
    assert plan.peak_bytes <= budget
    with pytest.raises(RLOOError, match="cannot fit episode 0 with its causal history"):
        _plan_recipe_update(model, (episode(640),), memory=memory, budget_bytes=budget,
                            optimizer_peak_bytes=optimizer_peak, separate_critic=False)


@pytest.mark.parametrize("include_changes", [False, True])
def test_settled_history_batch_matches_single_step_pooling_through_prefix_vjp(include_changes: bool) -> None:
    from mlx.utils import tree_flatten


    mx.random.seed(735)
    model = RecipePolicy(8, 16, operations=("end",), roles=(), compute_dtype=mx.bfloat16, heads=2,
                         history_slots=2, history_layers=2)
    routes = wire.RecipeRouteDomain(actions=[wire.RecipeActionRoute(operation="end")],
                                   choice=wire.RecipeChoiceRoute(rows=[0, 1], minimum=0, maximum=2,
                                                                 ordered=True, cancelable=True, command_ordinal=1))
    before = _decode(_rows(1, 2, 3), routes)
    after = _decode(_rows(4, 2, 5, 6), routes)
    empty = RecipeTargets((), before.entities, ())
    quiet = RecipeStep(before, 0, None, empty, after=before)
    cancel = RecipeStep(before, 1, None, empty, after=before)
    picks = RecipeStep(before, 1, (1, 0), empty, after=before)
    changed = RecipeStep(before, 1, (1,), RecipeTargets((0,), after.entities, (0,), (2,)), after=after)
    evidence_only = RecipeStep(before, 0, None, RecipeTargets((0,), after.entities, (0,), (2,)))
    first = (quiet, changed, cancel, evidence_only) if include_changes else (quiet, picks, cancel, quiet)
    episodes = ((first, 4), ((), 0), ((picks, changed if include_changes else quiet), 2))

    def readouts(policy: RecipePolicy, *, batched: bool) -> list[mx.array]:
        if batched:
            return policy.training_history_readouts(episodes)
        return [policy.history.read_all(mx.concatenate([policy._settled_vectors((step,)) for step in steps]))
                if length else policy.history.empty_history(mx.float32)[None] for steps, length in episodes]

    for actual, expected in zip(readouts(model, batched=True), readouts(model, batched=False), strict=True):
        assert actual.dtype == expected.dtype == mx.float32
        np.testing.assert_allclose(actual.tolist(), expected.tolist(), atol=3e-6, rtol=3e-6)

    def objective(policy: RecipePolicy, *, batched: bool) -> mx.array:
        long, _, short = readouts(policy, batched=batched)
        return mx.square(long[-1]).sum() + mx.sum(short[-1])

    evaluate = nn.value_and_grad(model, objective)
    _, batch_grads = evaluate(model, batched=True)
    _, single_grads = evaluate(model, batched=False)
    for (name, actual), (_, expected) in zip(tree_flatten(batch_grads), tree_flatten(single_grads), strict=True):
        np.testing.assert_allclose(actual.tolist(), expected.tolist(), atol=8e-6, rtol=5e-5, err_msg=name)


def test_actual_block_changes_enter_only_settled_history_without_instance_supervision() -> None:
    from dataclasses import replace


    mx.random.seed(124)
    model = RecipePolicy(8, 16, operations=("use", "end"), roles=())
    routes = wire.RecipeRouteDomain(actions=[
        wire.RecipeActionRoute(operation="use"), wire.RecipeActionRoute(operation="end", command_ordinal=1),
    ])
    before = replace(_decode(_rows(0, 2, 3), routes), sections=(("player", 1), ("hand", 1), ("map", 1)))
    # Draw an unpaired card. The map shifted as a whole but its content stayed the same.
    after = replace(_decode(_rows(0, 2, 5, 3), routes), sections=(("player", 1), ("hand", 2), ("map", 1)))
    targets = RecipeTargets((), after.entities, ())
    draw = RecipeStep(before, 0, None, targets, after=after)
    quiet = RecipeStep(before, 0, None, targets, after=before)
    assert draw.observed is not None and draw.observed.before == () and draw.observed.after == (2,)
    assert draw.history_after.row_count == 1
    assert quiet.history_after.row_count == quiet.history_before.row_count == 0
    assert not draw.targets and not quiet.targets
    current, auxiliary, _ = model.training_losses((draw,), positions=(0,), include_policy=(True,), include_difference=True)
    quiet_scores, _, _ = model.training_losses((quiet,), positions=(0,), include_policy=(True,), include_difference=True)
    assert auxiliary == [None] and current[0] is not None and quiet_scores[0] is not None
    assert current[0].item() == quiet_scores[0].item()
    actual, unchanged = model.advance_histories((None, None), ((draw,), (quiet,)))
    assert actual is not None and unchanged is not None
    assert not np.allclose(actual.latest.tolist(), unchanged.latest.tolist())
    train_history = model.training_history_readouts((((draw,), 1),))[0][1]
    np.testing.assert_allclose(actual.latest.tolist(), train_history.tolist(), atol=3e-6)
    swapped = replace(_decode(_rows(0, 5, 2, 3), routes), sections=after.sections)
    reordered = RecipeStep(after, 0, None, targets, after=swapped)
    assert reordered.observed is not None and reordered.observed.before == reordered.observed.after == (1, 2)


def test_history_compares_logical_row_values_across_offsets_and_coefficient_layouts() -> None:
    from dataclasses import replace

    from autospire.recipes import SegmentedRecipeRows

    routes = wire.RecipeRouteDomain(actions=[wire.RecipeActionRoute(operation="use")])
    dense = _rows(1, 3, 5)
    dense.coefficients_f32 = pack("<3f", 1, 2, 0)
    old = _decode(dense, routes)
    sparse = _rows(7, 1, 3, 5)
    sparse.coefficients_f32 = pack("<2f", 2, 0)
    sparse.coefficient_positions_u32 = pack("<2I", 2, 3)
    supplied = RecipeRows.from_wire(sparse, 8)
    step = RecipeStep(old, 0, None, RecipeTargets((), old.entities, ()), after=replace(
        old, entities=SegmentedRecipeRows(3, (supplied._slice(1, 2), supplied._slice(2, 4))),
    ))
    assert step.observed is not None and step.observed.before == step.observed.after == ()
    # A different term count cannot align the following row at its old absolute term offset.
    replacement = wire.RecipeRows(row_count=3, offsets_u32=pack("<4I", 0, 2, 2, 3),
                                  indices_u32=pack("<3I", 1, 4, 5), coefficients_f32=pack("<3f", 1, 1, 0))
    changed = RecipeStep(old, 0, None, step.targets, after=_decode(replacement, routes))
    assert changed.observed is not None and changed.observed.before == changed.observed.after == (0, 1)


@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
def test_joint_recipe_gradients_match_single_steps_with_settled_history(precision: str) -> None:
    from mlx.utils import tree_flatten

    from autospire.training.rloo import _ParameterTree

    mx.random.seed(42)
    model = RecipePolicy(8, 16, operations=("end", "use"), roles=("source", "amount", "mode"),
                         categories=("normal",), compute_dtype=precision, heads=2, schedule="AB | B")
    routes = wire.RecipeRouteDomain(actions=[
        wire.RecipeActionRoute(operation="end"), wire.RecipeActionRoute(operation="use", command_ordinal=1, operands=[
            wire.RecipeActionOperand(role="source", value=Oneof(field="row", value=1)),
            wire.RecipeActionOperand(role="amount", value=Oneof(field="scalar", value=2)),
            wire.RecipeActionOperand(role="mode", value=Oneof(field="category", value="normal")),
        ], choice=wire.RecipeChoiceRoute(command_ordinal=1, rows=[0, 2], minimum=1, maximum=2, ordered=True)),
    ])
    frames = [_decode(_rows(*(1 + i % 7 for i in range(count))), routes) for count in (11, 12)]
    prepared = [model.prepare_decision(frame) for frame in frames]
    steps = tuple(
        _synthetic_step(frame, 1, selection, RecipeTargets((0,), frame.entities, (1,)), item)
        for frame, item, selection in (
            (frames[0], prepared[0], (1, 0)), (frames[1], prepared[1], (0,)),
            (frames[0], prepared[0], (1,)), (frames[1], prepared[1], (0, 1)),
            (frames[0], prepared[0], (0, 1)),
        )
    )
    positions = tuple(range(len(steps)))
    # The first pass and the action-conditioned tail have independently padded capacities.
    work = model.training_memory_work(steps, include_policy=(True,) * len(steps),
                                      include_difference=(True,) * len(steps))
    assert [(item.scene_rows, item.successor_rows) for item in work] == [
        (step.decision.entities.row_count + 2, step.decision.entities.row_count + 7 + len(step.selection)) for step in steps
    ]
    readout = model.training_history_readouts(((steps, positions[-1]),))[0]

    def terms(rows: mx.array, *, batched: bool) -> list[tuple[mx.array | None, mx.array | None]]:
        if batched:
            [(policy, difference, _)] = model.training_batch_losses(
                ((steps, positions, (True,) * len(steps), True),), readout_rows=list(rows),
            )
            return list(zip(policy, difference, strict=True))
        result = []
        for position in positions:
            [(policy, difference, _)] = model.training_batch_losses(
                ((steps, (position,), (True,), True),), readout_rows=[rows[position]],
            )
            result.append((policy[0], difference[0]))
        return result

    def objective(parameters: _ParameterTree, rows: mx.array, *, batched: bool) -> tuple[mx.array, mx.array]:
        model.update(parameters)
        components = []
        for probability, difference in terms(rows, batched=batched):
            assert probability is not None and difference is not None
            components.extend((-probability, difference))
        values = mx.stack(components)
        return mx.sum(values * mx.linspace(0.2, 1.0, len(components))), values

    evaluate = mx.value_and_grad(objective, argnums=(0, 1))
    params = model.parameters()
    (expected, expected_terms), (expected_grads, expected_readout) = evaluate(params, readout, batched=False)
    (actual, actual_terms), (actual_grads, actual_readout) = evaluate(params, readout, batched=True)
    model.update(params)
    assert actual.item() == pytest.approx(expected.item(), abs=2e-3)
    np.testing.assert_allclose(actual_terms.tolist(), expected_terms.tolist(), atol=2e-3, rtol=0.015)
    for (name, left), (other_name, right) in zip(tree_flatten(actual_grads), tree_flatten(expected_grads), strict=True):
        assert name == other_name
        reference = np.asarray(right)
        if precision == "bfloat16" and reference.size:
            # A batched projection rounds its full cotangent once. Separate passes
            # round before summing, so cancellation inherits the scale of the tensor.
            tolerance = 2e-3 + np.max(np.abs(reference)) * 2**-8
            np.testing.assert_allclose(np.asarray(left), reference, atol=tolerance, rtol=0.015, err_msg=name)
            assert np.linalg.norm(np.asarray(left) - reference) <= 0.015 * np.linalg.norm(reference) + 1e-5, name
        else:
            np.testing.assert_allclose(np.asarray(left), reference, atol=1e-5, rtol=1e-4, err_msg=name)
    assert mx.all(mx.linalg.norm(expected_readout[1:], axis=-1) > 0).item()
    np.testing.assert_allclose(actual_readout.tolist(), expected_readout.tolist(), atol=1e-3, rtol=0.015)


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_recipe_scene_keeps_fp32_residuals_and_packed_weight_cotangents(dtype: mx.Dtype) -> None:
    from autospire.mlx_model.layers import PackedStackParameters

    mx.random.seed(57)
    model = RecipePolicy(8, 16, operations=("end_turn",), roles=(), heads=2, schedule="ABA | B", compute_dtype=dtype)
    lengths = (9, 3, 16)
    tokens = mx.random.normal((len(lengths), 16, 16)).astype(dtype)
    weights = model.scene.packed_parameters([block.fused_projection(mx.float32) for block in model.scene.blocks])
    valid = mx.arange(tokens.shape[1])[None, :] < mx.array(lengths)[:, None]

    def rms(value: mx.array, scale: mx.array, epsilon: float) -> mx.array:
        return value * mx.rsqrt(mx.mean(mx.square(value), -1, keepdims=True) + epsilon) * scale

    def project(value: mx.array, layer: nn.Linear) -> mx.array:
        return mx.addmm(layer.bias.astype(dtype), value, layer.weight.astype(dtype).T)

    expected = tokens.astype(mx.float32)
    for index in (0, 1, 0):
        block = model.scene.blocks[index]
        assert isinstance(block.self_norm, nn.RMSNorm)
        assert isinstance(block.feed_forward_norm, nn.RMSNorm)
        norm = rms(expected, block.self_norm.weight, block.self_norm.eps).astype(dtype)
        q, k, v = [
            (norm @ projection.weight.astype(dtype).T).reshape(len(lengths), 16, 2, 8).transpose(0, 2, 1, 3)
            for projection in (block.self_attention.query_proj, block.self_attention.key_proj,
                               block.self_attention.value_proj)
        ]
        attended = mx.fast.scaled_dot_product_attention(q, k, v, scale=8**-0.5, mask=valid[:, None, None, :])
        attended = mx.where(valid[:, :, None], attended.transpose(0, 2, 1, 3).reshape(tokens.shape), 0)
        expected = expected + attended @ block.self_attention.out_proj.weight.astype(dtype).T
        norm = rms(expected, block.feed_forward_norm.weight, block.feed_forward_norm.eps).astype(dtype)
        gate, value = mx.split(project(norm, block.feed_forward_in), 2, -1)
        expected = expected + project(nn.silu(gate) * value, block.feed_forward_out)
    packed_tokens = mx.concatenate([*(row[:length] for row, length in zip(tokens, lengths, strict=True)),
                                    mx.zeros((32 - sum(lengths), 16), dtype=dtype)])
    # Odd boundaries split SIMD tiles, and repeating the end leaves one unused segment.
    offsets = mx.array([0, 9, 12, 28, 28], dtype=mx.int32)
    program = model._scene_programs
    attention = program.attention_for((0, 9, 12, 28))
    forward = program.lookup(32, 4, attention)
    actual = forward(packed_tokens, offsets, weights)
    cotangent = mx.broadcast_to((mx.arange(32) < sum(lengths))[:, None], actual.shape).astype(mx.float32)

    def scene(tokens: mx.array, packed_weights: PackedStackParameters) -> tuple[mx.array, mx.array]:
        output = program.run(tokens, offsets, packed_weights, attention)
        return mx.sum(output * cotangent), output

    (_, eager), (token_gradient, (blocks, _)) = mx.value_and_grad(scene, argnums=(0, 1))(packed_tokens, weights)
    tolerance = 0.015 if dtype == mx.bfloat16 else 1e-5
    np.testing.assert_allclose(eager.tolist(), actual.tolist(), atol=tolerance, rtol=tolerance)
    assert token_gradient.dtype == dtype
    assert mx.linalg.norm(token_gradient[:sum(lengths)].astype(mx.float32)).item() > 0
    assert actual.dtype == mx.float32
    for block_gradient in blocks:
        assert block_gradient[0].dtype == mx.float32
        assert mx.linalg.norm(block_gradient[0]).item() > 0
    np.testing.assert_array_equal(np.asarray(token_gradient[sum(lengths):].astype(mx.float32)), 0)
    expected_rows = mx.concatenate([row[:length] for row, length in zip(expected, lengths, strict=True)])
    np.testing.assert_allclose(np.asarray(actual[:sum(lengths)]), np.asarray(expected_rows), atol=tolerance, rtol=tolerance)


def test_frozen_cache_matches_uncached_decisions_and_refreshes_on_load_weights() -> None:
    mx.random.seed(123)
    model = RecipePolicy(16, 16, operations=("play", "end"), roles=("source", "target"),
                         relation_kinds=("linked",), compute_dtype=mx.bfloat16, heads=2, schedule="AB | B")
    frame = _decode(_rows(1, 2, 3, 4), wire.RecipeRouteDomain(actions=[
        wire.RecipeActionRoute(operation="end"),
        wire.RecipeActionRoute(operation="play", command_ordinal=1, operands=[
            wire.RecipeActionOperand(role="source", value=Oneof(field="row", value=0)),
            wire.RecipeActionOperand(role="target", value=Oneof(field="row", value=2)),
        ]),
    ]), wire.RecipeRelation(source=0, target=1, kind="linked"))
    prepared = model.prepare_decision(frame)
    uncached = model.decisions((prepared, prepared), (None, None))
    model.enable_frozen_cache()
    cached = model.decisions((prepared, prepared), (None, None))
    for left, right in zip(uncached, cached, strict=True):
        np.testing.assert_allclose(np.asarray(left.root_log_probs), np.asarray(right.root_log_probs), atol=1e-6)

    # Updating weights via load_weights must automatically refresh the frozen cache.
    from mlx.utils import tree_flatten

    updated = [(name, value * 0.5) for name, value in tree_flatten(model.parameters())]
    model.load_weights(updated, strict=True)
    after_cached = model.decisions((prepared,), (None,))[0].root_log_probs
    model.disable_frozen_cache()
    after_uncached = model.decisions((prepared,), (None,))[0].root_log_probs
    np.testing.assert_allclose(np.asarray(after_cached), np.asarray(after_uncached), atol=1e-6)
    assert not np.allclose(np.asarray(cached[0].root_log_probs), np.asarray(after_cached))

    # Calling module.update() (e.g. during value_and_grad) must invalidate frozen caches so gradients flow.
    model.enable_frozen_cache()
    def loss(params: dict[str, object]) -> mx.array:
        model.update(params)
        return mx.sum(model.decisions((prepared,), (None,))[0].root_log_probs)
    grads = mx.grad(loss)(model.trainable_parameters())
    assert mx.any(grads["scene"]["blocks"][0]["self_attention"]["query_proj"]["weight"] != 0).item()
    assert mx.any(grads["operation_embeddings"]["weight"] != 0).item()


def test_independent_successor_block_isolates_final_norm_from_difference_loss() -> None:
    mx.random.seed(811)
    model = RecipePolicy(8, 16, operations=("move", "wait"), roles=("source",), heads=2, schedule="AB | C")
    frame = _decode(_rows(0, 1, 2), wire.RecipeRouteDomain(actions=[
        wire.RecipeActionRoute(operation="wait"),
        wire.RecipeActionRoute(operation="move", command_ordinal=1, operands=[
            wire.RecipeActionOperand(role="source", value=Oneof(field="row", value=0)),
        ]),
    ]))
    after = RecipeRows.from_wire(_rows(4, 5, 6), 8)
    step = RecipeStep(frame, 1, None, RecipeTargets((1,), after, (1,)))

    def diff_only(policy: RecipePolicy) -> mx.array:
        (_, [difference], _), = policy.training_batch_losses([((step,), (0,), (False,), True)])
        assert difference is not None
        return difference

    loss, grads = nn.value_and_grad(model, diff_only)(model)
    assert mx.isfinite(loss).item()
    # scene.final_norm belongs exclusively to policy heads; difference loss must never touch it.
    assert mx.all(grads["scene"]["final_norm"]["weight"] == 0).item()
    assert mx.any(grads["successor_blocks"][0]["self_attention"]["query_proj"]["weight"] != 0).item()
    assert mx.any(grads["successor_norm"]["weight"] != 0).item()
    assert mx.any(grads["successor_out"]["weight"] != 0).item()
    # Shared trunk blocks A and B still receive gradients through the successor input path.
    assert mx.any(grads["scene"]["blocks"][0]["feed_forward_in"]["weight"] != 0).item()
    assert mx.any(grads["scene"]["blocks"][1]["feed_forward_in"]["weight"] != 0).item()


def test_pcgrad_split_projects_conflicting_gradients_caps_norm_and_emits_telemetry() -> None:
    from mlx.optimizers import SGD

    from autospire.mlx_model.recipe_policy import _pcgrad_split
    from autospire.training.rloo import RLOOOptions, Rollout, train_rloo

    # Direct mathematical verification of Asymmetric PCGrad + Relative Gradient Norm Cap.
    base = mx.array([[1.0, 2.0, 3.0, 4.0]])
    g_pol = mx.array([[3.0, 4.0, 0.0, 0.0]])  # ||g_pol|| = 5.0
    # Conflicting g_aux with large magnitude (dot = -15 - 16 = -31 < 0, ||g_aux|| >> 5).
    g_aux = mx.array([[-5.0, -4.0, 6.0, 8.0]])
    cap = mx.array(0.2, dtype=mx.float32)
    stats = mx.zeros((5,), dtype=mx.float32)

    def probe(x: mx.array, s: mx.array) -> mx.array:
        stacked = _pcgrad_split(x, cap, s)
        return mx.sum(stacked[0] * g_pol) + mx.sum(stacked[1] * g_aux)

    g_base, g_stats = mx.grad(probe, argnums=(0, 1))(base, stats)
    g_eff = g_base - g_pol
    # 1. Conflict removed: dot(g_eff, g_pol) >= 0.
    assert mx.sum(g_eff * g_pol).item() >= -1e-5
    # 2. Norm capped: ||g_eff|| <= cap * ||g_pol||.
    pol_norm = mx.linalg.norm(g_pol).item()
    eff_norm = mx.linalg.norm(g_eff).item()
    assert eff_norm == pytest.approx(0.2 * pol_norm, rel=1e-4)
    # 3. Telemetry recorded: [cos, conflict, raw_ratio, eff_ratio, count].
    s_vals = np.asarray(g_stats)
    assert s_vals[0] < 0.0  # negative raw cosine
    assert s_vals[1] == pytest.approx(1.0)  # conflict occurred
    assert s_vals[2] > 2.0  # raw ratio > 2
    assert s_vals[3] == pytest.approx(0.2, rel=1e-4)  # effective ratio capped
    assert s_vals[4] == pytest.approx(1.0)  # active batch count

    # When g_pol == 0, trunk receives zero push from g_aux.
    g_zero_pol, g_zero_stats = mx.grad(
        lambda x, s: mx.sum(_pcgrad_split(x, cap, s)[1] * g_aux), argnums=(0, 1),
    )(base, stats)
    assert mx.all(g_zero_pol == 0).item()
    assert np.asarray(g_zero_stats)[4] == pytest.approx(0.0)

    # End-to-end RLOO update populates PCGrad telemetry and respects difference_grad_cap=0.
    mx.random.seed(812)
    model = RecipePolicy(8, 16, operations=("wait", "move"), roles=(), heads=2, schedule="AB | C")
    frame = _decode(_rows(0, 1, 2), wire.RecipeRouteDomain(actions=[
        wire.RecipeActionRoute(operation="wait"),
        wire.RecipeActionRoute(operation="move", command_ordinal=1),
    ]))
    after = RecipeRows.from_wire(_rows(4, 5, 6), 8)
    step0 = RecipeStep(frame, 0, None, RecipeTargets((1,), after, (1,)))
    step1 = RecipeStep(frame, 1, None, RecipeTargets((1,), after, (1,)))
    state = model(frame)
    lp0, lp1 = state.root_log_probs[0].item(), state.root_log_probs[1].item()
    group = (Rollout((step0,), 1.0, (lp0,)), Rollout((step1,), 0.0, (lp1,)))
    budget = mx.get_active_memory() + (128 << 20)

    metrics = train_rloo(
        model, SGD(0.01), (group,),
        options=RLOOOptions(difference_weight=1.0, difference_grad_cap=0.2),
        training_memory_budget_bytes=budget,
    )
    assert metrics.did_update and metrics.difference_decision_count == 2
    assert metrics.difference_grad_cos is not None
    assert metrics.difference_grad_conflict_fraction is not None
    assert metrics.difference_grad_raw_ratio is not None
    assert metrics.difference_grad_effective_ratio is not None
    assert metrics.difference_grad_effective_ratio <= 0.2001

    # difference_grad_cap=0 disables successor pass and skips EMA advance.
    ema_before = model.scene_ema_parameters()
    disabled = train_rloo(
        model, SGD(0.01), (group,),
        options=RLOOOptions(difference_weight=1.0, difference_grad_cap=0.0),
        training_memory_budget_bytes=budget,
    )
    assert disabled.did_update and disabled.difference_decision_count == 0
    assert disabled.difference_loss == 0.0
    assert disabled.difference_grad_cos is None
    ema_after = model.scene_ema_parameters()
    for key in ema_before:
        assert mx.array_equal(ema_before[key], ema_after[key]).item(), key


def test_sample_roots_arrays_is_batch_width_invariant(monkeypatch: pytest.MonkeyPatch) -> None:
    import autospire.mlx_model.recipe_policy as rp

    mx.random.seed(909)
    model = RecipePolicy(8, 16, operations=("wait", "move", "use"), roles=(), heads=2, schedule="A | B")
    frames = [
        _decode(_rows(0, 1), wire.RecipeRouteDomain(actions=[
            wire.RecipeActionRoute(operation="wait"),
            wire.RecipeActionRoute(operation="move", command_ordinal=1),
        ])),
        _decode(_rows(0, 1, 2), wire.RecipeRouteDomain(actions=[
            wire.RecipeActionRoute(operation="wait"),
            wire.RecipeActionRoute(operation="move", command_ordinal=1),
            wire.RecipeActionRoute(operation="use", command_ordinal=2),
        ])),
        _decode(_rows(0), wire.RecipeRouteDomain(actions=[
            wire.RecipeActionRoute(operation="wait"),
        ])),
    ]
    prepared = [model.prepare_decision(frame) for frame in frames]
    keys = [mx.random.key(100 + i) for i in range(len(prepared))]
    batched_states = model.decisions(prepared, [None] * len(prepared))
    batched_idx, batched_lp = model.sample_roots_arrays(batched_states, keys)
    mx.eval(batched_idx, batched_lp)
    singles: list[RecipePolicyDecision] = []
    for i, (item, key) in enumerate(zip(prepared, keys, strict=True)):
        single_state = model.decisions((item,), (None,))
        singles.append(single_state[0])
        single_idx, single_lp = model.sample_roots_arrays(single_state, (key,))
        mx.eval(single_idx, single_lp)
        assert int(batched_idx[i].item()) == int(single_idx[0].item())
        assert float(batched_lp[i].item()) == pytest.approx(float(single_lp[0].item()), abs=1e-5)

    # Non-shared `_packed_log_probs` path across separately produced decisions must agree too.
    mixed_idx, mixed_lp = model.sample_roots_arrays(singles, keys)
    mx.eval(mixed_idx, mixed_lp)
    assert mixed_idx.tolist() == batched_idx.tolist()
    np.testing.assert_allclose(mixed_lp.tolist(), batched_lp.tolist(), atol=1e-5)

    # Mismatched key counts must fail fast (including empty, single-action, and broadcast shapes).
    with pytest.raises(ValueError, match="RNG key"):
        model.sample_roots_arrays((), (keys[0],))
    with pytest.raises(ValueError, match="RNG key"):
        model.sample_roots_arrays((singles[2],), ())
    with pytest.raises(ValueError, match="RNG key"):
        model.sample_roots_arrays(batched_states, (keys[0],))

    # Strict `cdf > u` must never pick a zero-probability / -inf leading action when u == 0.0.
    zero_lead = replace(
        batched_states[0],
        _packed_log_probs=mx.array([-float("inf"), 0.0], dtype=mx.float32),
        _root_start=0,
        _root_stop=2,
    )
    monkeypatch.setattr(rp, "_vmap_uniform", lambda ks: mx.zeros((len(ks),), dtype=mx.float32))
    idx_zero, lp_zero = model.sample_roots_arrays((zero_lead,), (keys[0],))
    mx.eval(idx_zero, lp_zero)
    assert int(idx_zero[0].item()) == 1
    assert float(lp_zero[0].item()) == pytest.approx(0.0)


def test_logit_softcap_and_exact_policy_entropy_match_across_sampling_and_training() -> None:
    mx.random.seed(2026)
    uncapped = RecipePolicy(8, 8, operations=("wait", "move"), roles=())
    mx.random.seed(2026)
    capped = RecipePolicy(8, 8, operations=("wait", "move"), roles=(), logit_softcap=1.5)
    # Inflate action scorer output weights to produce large raw logits that test softcap saturation.
    for model in (uncapped, capped):
        model.action_scorer_out.weight = 40.0 * model.action_scorer_out.weight
        model.choice_scorer_out.weight = 40.0 * model.choice_scorer_out.weight

    frame = _decode(
        _rows(0, 1, 2),
        wire.RecipeRouteDomain(
            actions=[
                wire.RecipeActionRoute(operation="wait"),
                wire.RecipeActionRoute(operation="move", command_ordinal=1),
            ],
            choice=wire.RecipeChoiceRoute(
                rows=[0, 1, 2], minimum=1, maximum=2, ordered=False, cancelable=True, command_ordinal=2,
            ),
        ),
    )
    uncapped_state = uncapped(frame)
    capped_state = capped(frame)
    # Softcap limits maximum logit spread to 2 * cap = 3.0, so min log-prob >= -3.0 - log(3) > -4.2.
    assert float(mx.min(capped_state.root_log_probs).item()) > -4.2
    assert float(mx.min(capped_state.root_log_probs).item()) > float(mx.min(uncapped_state.root_log_probs).item()) - 1e-6

    # Sampling and training must agree identically under logit_softcap, and entropy matches -sum(p * log p).
    key = mx.random.key(7)
    ordinal_arr, sampled_lp = capped.sample_roots_arrays((capped_state,), (key,))
    mx.eval(ordinal_arr, sampled_lp)
    ordinal = int(ordinal_arr[0].item())
    if capped_state.choices[ordinal] is not None:
        legal_0: tuple[int | str, ...] = (0, 1, 2, "cancel")
        _, prefix_lp = capped.prefix_distribution(capped_state, ordinal, (), legal=legal_0)
        token_0 = 0
        legal_1: tuple[int | str, ...] = (1, 2, "submit")
        _, prefix_lp_1 = capped.prefix_distribution(capped_state, ordinal, (0,), legal=legal_1)
        selection = (0,)
        prefixes = (((), legal_0, token_0), ((0,), legal_1, "submit"))
        expected_lp = float(sampled_lp[0].item() + prefix_lp[0].item() + prefix_lp_1[2].item())
        prefix_ent = (
            float(-mx.sum(mx.exp(prefix_lp) * prefix_lp).item())
            + float(-mx.sum(mx.exp(prefix_lp_1) * prefix_lp_1).item())
        )
    else:
        selection = None
        prefixes = ()
        expected_lp = float(sampled_lp[0].item())
        prefix_ent = 0.0

    step = RecipeStep(frame, ordinal, selection, RecipeTargets((), frame.entities, ()), choice_prefixes=prefixes)
    ([train_lp], _, [train_ent]), = capped.training_batch_losses([((step,), (0,), (True,), False)])
    assert train_lp is not None and train_ent is not None
    assert float(train_lp.item()) == pytest.approx(expected_lp, abs=1e-5)
    root_lp = capped_state.root_log_probs
    expected_ent = float(-mx.sum(mx.exp(root_lp) * root_lp).item()) + prefix_ent
    assert float(train_ent.item()) == pytest.approx(expected_ent, abs=1e-5)
