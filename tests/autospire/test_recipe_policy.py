from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from itertools import product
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


def test_recipe_scene_reads_three_learned_policy_queries() -> None:
    model = RecipePolicy(8, 8, operations=("wait",), roles=(), schedule="ABCABC DE | DE")
    assert model.scene_query.shape == (3, 8)
    assert len(model.scene.blocks) == 5
    assert model._scene_programs.order == (0, 1, 2, 0, 1, 2, 3, 4)
    assert model._successor_programs.order == (3, 4)


def test_recipe_policy_scores_only_legal_operations_and_typed_operands_by_dot_product() -> None:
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
    operation, source, target = np.asarray(state.query_outputs)
    first, second = np.asarray(model.entities(frame.entities))
    use, wait = np.asarray(model.operation_embeddings.weight)
    source_role, target_role, amount_role, mode_role = np.asarray(model.role_embeddings.weight)
    normal, = np.asarray(model.category_embeddings.weight)
    logits = np.array([
        operation @ wait,
        operation @ use + source @ np.tanh(source_role + first) + target @ np.tanh(target_role + second)
        + target @ np.tanh(amount_role - 2 * np.asarray(model.scalar_weight)) + target @ np.tanh(mode_role + normal),
    ]) / np.sqrt(3 * 8)
    np.testing.assert_allclose(state.root_log_probs.tolist(), logits - np.logaddexp.reduce(logits), atol=1e-6)

    _, cancel, submit, add_target = np.asarray(model.controls.weight)
    parent = np.mean([use, np.tanh(source_role + first), np.tanh(target_role + second),
                      np.tanh(amount_role - 2 * np.asarray(model.scalar_weight)), np.tanh(mode_role + normal)], axis=0)
    operation = operation + parent
    target = target + parent + log1p(2) * np.asarray(model.scalar_weight)
    selected_legal = (1, "cancel", "submit")
    legal, prefix = model.prefix_distribution(state, 1, legal=selected_legal)
    assert legal == selected_legal
    logits = np.array([operation @ add_target + target @ second, operation @ cancel, operation @ submit]) / np.sqrt(3 * 8)
    np.testing.assert_allclose(prefix.tolist(), logits - np.logaddexp.reduce(logits), atol=1e-6)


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

    # Leave four rows between two active scenes, as in a joint actor/successor batch.
    bounds = (0, 3, 7, 9, 10)
    starts = (0, 7, 9)
    outputs = mx.random.normal((3, 5, 8))
    keys = mx.random.normal((bounds[-1], 8))
    params = model.trainable_parameters()

    def objective(
        parameters: _ParameterTree, front: mx.array, keys: mx.array, *, batched: bool,
    ) -> tuple[mx.array, mx.array]:
        model.update(parameters)
        packed_keys = keys.astype(key_dtype)
        left, _, middle, right = split_packed_rows(packed_keys, bounds)
        cases = tuple(zip(prepared, front, (left, middle, right), strict=True))
        if batched:
            states = model._read_training_decisions(cases, packed_keys=packed_keys, key_starts=starts)
        else:
            states = tuple(model._read_decision(*case, None) for case in cases)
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


def test_root_and_choice_keys_are_independent_of_backbone_entity_outputs(monkeypatch: pytest.MonkeyPatch) -> None:
    from autospire.mlx_model.layers import PackedStackParameters

    mx.random.seed(41)
    model = RecipePolicy(8, 8, operations=("use", "wait"), roles=("source", "target"), relation_kinds=("linked",))
    frame = _decode(_rows(1, 2, 3), wire.RecipeRouteDomain(actions=[
        wire.RecipeActionRoute(operation="wait"),
        wire.RecipeActionRoute(operation="use", command_ordinal=1, operands=[
            wire.RecipeActionOperand(role="source", value=Oneof(field="row", value=0)),
            wire.RecipeActionOperand(role="target", value=Oneof(field="row", value=1)),
        ], choice=wire.RecipeChoiceRoute(command_ordinal=1, rows=[0, 1, 2], maximum=2)),
    ]), wire.RecipeRelation(source=0, target=2, kind="linked"))
    original = model._scene_forward
    baseline = model(frame)

    def perturb_entities(
        weights: PackedStackParameters, tokens: Sequence[mx.array], *, online: bool,
    ) -> list[mx.array]:
        return [output.at[4:].add(mx.arange(8)) for output in original(weights, tokens, online=online)]

    monkeypatch.setattr(model, "_scene_forward", perturb_entities)
    altered = model(frame)
    assert not mx.array_equal(baseline.residuals, altered.residuals).item()
    assert mx.array_equal(baseline.entity_keys, altered.entity_keys).item()
    assert not mx.array_equal(baseline.entity_keys, model.entities(frame.entities)).item()
    assert mx.array_equal(baseline.root_log_probs, altered.root_log_probs).item()
    legal = (1, 2, "submit")
    _, expected = model.prefix_distribution(baseline, 1, (0,), legal=legal)
    _, actual = model.prefix_distribution(altered, 1, (0,), legal=legal)
    assert mx.array_equal(expected, actual).item()
    original_body = model._successor_tokens(baseline.prepared, 1, (0,), baseline.residuals, baseline.entity_keys)
    altered_body = model._successor_tokens(altered.prepared, 1, (0,), altered.residuals, altered.entity_keys)
    assert mx.array_equal(original_body[len(baseline.residuals):], altered_body[len(altered.residuals):]).item()


@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
def test_combat_policy_and_successor_share_compact_rows_and_keep_action_addresses(precision: str) -> None:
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
    assert state.residuals.shape == (17, 8)
    assert state.entity_keys.shape == (14, 8)
    assert item.scene.retained == (0, 1, 6, 10, 13)
    assert {0, 1} == set(model.prefix_distribution(state, 1, legal=(0, 1))[0])
    work, = model.training_memory_work((step,), include_policy=(True,), include_difference=(True,))
    assert (work.scene_rows, work.successor_rows, work.public_rows) == (17, 19, 14)
    assert (work.scene_compression.groups, work.scene_compression.rows, work.scene_compression.queries) == (2, 11, 4)
    probability, difference = model.training_batch_losses([((step,), (0,), (True,), True)])[0]
    assert probability[0].item() == pytest.approx(model.action_logp(state, 0).item())
    forecast = model.predict_next_rows(state, 0, None, (13,))
    assert difference[0].item() == pytest.approx(mx.square(forecast - model.entities(target.sparse_after)).mean().item())

    outside_combat = _decode(entities, routes, *edges, sections=(("context", 2), *sections[2:]))
    outside = model(outside_combat)
    assert outside.residuals.shape == (14, 8)
    assert outside.prepared.scene.piles == (range(2, 6),)
    assert outside.prepared.scene.row_position(5) == -1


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
        scoped.setattr(model, "_scene_forward", unexpected)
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
    policy, _ = model.training_losses((step,), positions=(0,), include_policy=(True,), include_difference=False)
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


def test_mixed_scene_batch_combines_relations_without_changing_public_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autospire.mlx_model import scene_encoder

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

    calls: list[mx.Dtype] = []
    reduce_rows = scene_encoder.segmented_embedding

    def counted(dtype: mx.Dtype) -> object:
        calls.append(dtype)
        return reduce_rows(dtype)

    monkeypatch.setattr(scene_encoder, "segmented_embedding", counted)
    result, _ = model._scene_inputs(prepared, raw, (readout,) * len(prepared))
    assert calls == [mx.float32]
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
    expected_loss = mx.square(first - model.entities(after)[:1]).mean()
    step = RecipeStep(frame, 0, None, RecipeTargets((1,), after, (0,)))

    def loss(policy: RecipePolicy) -> mx.array:
        (_, [difference]), = policy.training_batch_losses([((step,), (0,), (False,), True)])
        assert difference is not None
        return difference

    actual_loss, detached = nn.value_and_grad(model, loss)(model)
    assert actual_loss.item() == pytest.approx(expected_loss.item())
    detached_entities = np.asarray(detached["entities"]["embedding"]["weight"])
    assert np.any(detached_entities[:3])
    np.testing.assert_array_equal(detached_entities[6:], 0)
    assert mx.linalg.norm(detached["scene_query"]).item() > 0
    for block in detached["scene"]["blocks"]:
        assert mx.linalg.norm(block["feed_forward_in"]["weight"]).item() > 0

    def action_loss(policy: RecipePolicy) -> mx.array:
        return -policy.action_logp(policy(frame), 0)

    _, policy_grad = nn.value_and_grad(model, action_loss)(model)
    for table in ("operation_embeddings", "role_embeddings", "category_embeddings"):
        assert np.any(np.asarray(policy_grad[table]["weight"])), table
    assert np.any(np.asarray(policy_grad["scene_encoder"]["relation_embeddings"]["weight"]))
    assert np.any(np.asarray(policy_grad["scalar_weight"]))
    assert mx.all(mx.linalg.norm(policy_grad["scene_query"], axis=-1) > 0).item()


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
    actor = model._scene_forward
    successor = model._successor_readout

    def counted(
        weights: PackedStackParameters, tokens: Sequence[mx.array], *, online: bool,
    ) -> list[mx.array]:
        calls.append(("actor", list(map(len, tokens))))
        return actor(weights, tokens, online=online)

    def counted_successor(
        weights: PackedStackParameters, tokens: Sequence[mx.array], rows: Sequence[tuple[int, ...]],
    ) -> list[mx.array]:
        calls.append(("successor", list(map(len, tokens))))
        assert rows == [(0, 2), (0, 2)]
        return successor(weights, tokens, rows)

    with monkeypatch.context() as scoped:
        scoped.setattr(model, "_scene_forward", counted)
        scoped.setattr(model, "_successor_readout", counted_successor)
        scores, differences = model.training_losses(steps, positions=(0, 1), include_policy=(True, True),
                                                    include_difference=True)
    assert calls == [("actor", [8, 8]), ("successor", [13, 13])]
    assert [value.item() for value in scores if value is not None] == pytest.approx(observed, abs=1e-4)
    expected = model.predict_next_rows(zero, 1, (1, 0), (0, 2))
    truth = mx.stack((model.entities(after)[1].astype(mx.float32), model.removed))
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

    scores, successor = model.training_losses(steps, positions=(0, 1), include_policy=(True, True),
                                              include_difference=True)
    assert [value.item() for value in scores if value is not None] == pytest.approx(
        [first.logp.item(), second.logp.item()], abs=1e-4,
    )
    expected = model.predict_next_rows(initial, first.command_ordinal, first.selection, (0, 2))
    truth = mx.stack((model.entities(targets.sparse_after)[0].astype(mx.float32), model.removed))
    assert expected.shape == (2, 16) and successor[0] is not None
    assert successor[0].item() == pytest.approx(mx.square(expected - truth).mean().item(), abs=1e-4)

    private = CriticInputs(frame.revision, CriticDrawOrder(np.array([3], dtype=np.uint32),
                           np.array([0], dtype=np.uint32)), np.array([4], dtype=np.uint32), None, None, None)

    def loss(policy: RecipePolicy) -> mx.array:
        records, values = policy.training_batch_critic_losses(
            ((steps, (0, 1), (True, True), True),),
            readout_rows=policy.training_history_readouts(((steps, 1),))[0], critic_inputs=(private, private),
        )
        probabilities, successors = records[0]
        return sum((value.sum() for value in (*probabilities, *successors, *values) if value is not None), mx.array(0.0))

    value, gradients = nn.value_and_grad(model, loss)(model)
    assert mx.isfinite(value).item()
    flattened = dict(tree_flatten(gradients))
    for name in ("entities.projection.weight", "history.pooling_attention.key_proj.weight",
                 "history.readout.weight", "scene_query", "scene.blocks.1.feed_forward_in.weight",
                 "critic.definition_projection.weight", "critic.readout.weight", "critic.survival_readout.weight"):
        assert mx.any(flattened[name] != 0).item(), name

    memory = model.training_memory(0, 0)
    shape, = model.training_memory_work(steps[:1], include_policy=(True,), include_difference=(True,))
    assert memory.history_width == history_width and memory.history_heads == history_heads
    assert (memory.critic_feed_forward, memory.critic_readout) == (30, 26)
    assert (memory.scene_layers, memory.successor_layers) == (2, 1)
    assert (shape.scene_rows, shape.successor_rows) == (8, 13)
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
    assert state.prepared.scene.token_count == 2
    assert state.prepared.actions.position.owners == (2, 0, 1)
    assert state.prepared.actions.position.values == (0, 1, 0)
    left, right, jump = map(encoding.input_position, (3, 4, 5))
    assert mx.array_equal(state.entity_keys[left], state.entity_keys[right]).item()
    assert not mx.allclose(state.root_log_probs[0], state.root_log_probs[2], atol=1e-6).item()
    assert not mx.array_equal(state.entity_keys[left], changed_state.entity_keys[left]).item()
    assert mx.array_equal(state.entity_keys[right], changed_state.entity_keys[right]).item()
    assert mx.array_equal(state.entity_keys[jump], changed_state.entity_keys[jump]).item()

    reversed_state = model(frame((0, 1, 2, 3, 3, 3, 4, 4, 5, 5), destinations[::-1]))
    np.testing.assert_allclose(state.root_log_probs.tolist(), reversed_state.root_log_probs.tolist()[::-1], atol=1e-6)
    requests = [((RecipeStep(original, i, None, RecipeTargets((), original.entities, ())),), (0,), (True,), False)
                for i in range(len(destinations))]
    scores = []
    for [score], _ in model.training_batch_losses(requests):
        assert score is not None
        scores.append(score.item())
    np.testing.assert_allclose(scores, state.root_log_probs.tolist(), atol=1e-6)

    def objective(policy: RecipePolicy) -> mx.array:
        [([score], _)] = policy.training_batch_losses(requests[:1])
        assert score is not None
        return -score

    loss, grads = nn.value_and_grad(model, objective)(model)
    assert mx.isfinite(loss).item()
    compression = grads["scene_encoder"]["compression_stacks"]["shared"]["blocks"]
    assert mx.any(compression[0]["self_attention"]["out_proj"]["weight"] != 0).item()


def test_successor_ema_maps_context_across_map_visits_and_presence_changes() -> None:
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
    assert not mx.array_equal(actual[0][1], actual[1][1]).item()
    for step, (_, new), values in zip(steps, frames, actual, strict=True):
        prepared = model.prepare_decision(new)
        tokens, = model.scene_encoder((prepared.encoding,), model._encoded_entities((prepared,))).tokens
        assert mx.allclose(values, tokens[mx.array([1, 0])], atol=1e-6).item()
        predicted = model.predict_next_rows(model(step.decision), 0, None, (1, 0))
        assert predicted.shape == values.shape == (2, 8)
    observed = steps[0].observed
    assert observed is not None and observed.before == observed.after == (3,)


def test_public_route_and_deck_summaries_agree_across_scene_types() -> None:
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
    packed = model.scene_encoder(tuple(item.encoding for item in items), model._encoded_entities(items))
    left, right = packed.tokens
    assert len(left) == 4 and len(right) == 11
    assert mx.allclose(left[0], right[0], atol=1e-6).item()
    left_deck, right_deck = (item.scene.pile_positions((0,)) for item in items)
    assert mx.allclose(left[mx.array(left_deck)], right[mx.array(right_deck)], atol=1e-6).item()
    state = model(items[0])
    legal, logp = model.prefix_distribution(state, 0, legal=(0, 1, 2, "cancel"))
    assert legal == (0, 1, 2, "cancel") and mx.isfinite(logp).all().item()
    assert items[0].scene.row_position(2) == -1
    assert not mx.array_equal(state.entity_keys[items[0].encoding.input_position(2)],
                              state.entity_keys[items[0].encoding.input_position(3)]).item()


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

    def frame(detail: int, previews: tuple[int, int], *, draw_observed: bool = True) -> DecisionRecipes:
        rows = _rows(0, 1, 2, 3, 4, 5, 5, 6, 7, detail, *previews, 0)
        return _decode(rows, routes, *edges, sections=sections if draw_observed else sections[:-1])

    first = model(frame(0, (1, 2)))
    changed_detail = model(frame(4, (1, 2)))
    changed_preview = model(frame(0, (2, 1)))
    unavailable = model(frame(0, (1, 2), draw_observed=False))
    assert first.prepared.scene.retained == (0, 1, 3, 5, 6, 8, 12)
    assert first.prepared.scene.row_position(5) == 3
    encoding = first.prepared.encoding
    assert any(read.owner == 0 and read.nodes == ((encoding.input_position(4), 0),) for read in encoding.map_reads)
    assert first.prepared.entities.row_count == 13
    assert not mx.allclose(first.entity_keys[encoding.input_position(5)],
                           changed_detail.entity_keys[encoding.input_position(5)]).item()
    assert mx.array_equal(first.entity_keys[encoding.input_position(6)],
                          changed_detail.entity_keys[encoding.input_position(6)]).item()
    assert mx.array_equal(first.residuals, changed_preview.residuals).item()
    assert not mx.allclose(first.root_log_probs, changed_preview.root_log_probs).item()
    assert not mx.allclose(first.residuals, unavailable.residuals).item()
    left = model.predict_next_rows(first, 0, (0,), (5, 6))
    right = model.predict_next_rows(changed_preview, 0, (0,), (5, 6))
    assert mx.array_equal(left, right).item()
    native = first.prepared.scene
    decision = first.prepared.decision
    assert decision.routes is not None
    dense_encoding = SceneEncoding(native.row_count, None, native.retained, native.piles, native.folds, native.relations,
                                    native.map_reads)
    dense = model(replace(first.prepared, entities=model.entities.prepare_batch((decision.entities,)),
                          actions=model._routes(decision.routes.actions), encoding=dense_encoding))
    assert mx.allclose(first.residuals, dense.residuals, atol=1e-6).item()
    assert mx.allclose(first.root_log_probs, dense.root_log_probs, atol=1e-6).item()
    _, compact_prefix = model.prefix_distribution(first, 0, (0,), legal=(1, "submit"))
    _, dense_prefix = model.prefix_distribution(dense, 0, (0,), legal=(1, "submit"))
    assert mx.allclose(compact_prefix, dense_prefix, atol=1e-6).item()


@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
def test_successor_ema_uses_observed_dynamic_piles_and_detaches_target_side(precision: str) -> None:
    mx.random.seed(563)
    model = RecipePolicy(8, 8, operations=("end_turn",), roles=(), relation_kinds=("intent",),
                         compute_dtype=precision)
    legal = wire.RecipeRouteDomain(actions=[wire.RecipeActionRoute(operation="end_turn")])
    before = _decode(_rows(0, 1, 2, 3), legal, sections=(("context", 1), ("combat", 1), ("enemies", 1), ("draw", 1)))
    after = _decode(_rows(0, 1, 2, 4, 5, 7), legal, wire.RecipeRelation(source=2, target=3, kind="intent"),
                    sections=(("context", 1), ("combat", 1), ("enemies", 1), ("intents", 1),
                              ("deck", 1), ("draw", 1), ("exhaust", 0)))
    target = RecipeTargets((1, 2), after.entities, (1, 2))
    step = RecipeStep(before, 0, None, target, after=after)
    interrupted = RecipeStep(before, 0, None, RecipeTargets((2,), after.entities, (2,)), after=after)
    assert step.target_piles == (1, 3)
    assert interrupted.target_piles == ()
    model.scene_ema_parameters()
    original = model._successor_targets((step,))[0]
    assert original.shape == (6, 8)
    work, = model.training_memory_work((step,), include_policy=(False,), include_difference=(True,))
    assert (work.teacher_rows, work.teacher_compression.groups, work.successor_readout_rows) == (4, 1, len(original))
    assert (work.teacher_compression.rows, work.teacher_compression.queries) == (3, 2)
    assert step.target_encoding is not None and step.target_encoding.input_rows == (1, 2, 3, 5)
    native = scene_layout(after)
    piles = tuple(rows if i in step.target_piles else None for i, rows in enumerate(native.piles))
    dense = SceneEncoding(native.row_count, None, native.retained, piles, native.folds, native.relations)
    full, = model.scene_encoder((dense,), model.entities(after.entities)).tokens
    positions = (*(native.row_position(row) for row in target.target_rows), *native.pile_positions(step.target_piles))
    assert mx.allclose(original, full[mx.array(positions)], atol=1e-6).item()

    def objective(policy: RecipePolicy) -> mx.array:
        _, losses = policy.training_batch_losses([((step,), (0,), (False,), True)])[0]
        assert losses[0] is not None
        return losses[0]

    loss, gradients = nn.value_and_grad(model, objective)(model)
    assert mx.isfinite(loss).item()
    weights = gradients["entities"]["embedding"]["weight"]
    assert mx.any(weights[3] != 0).item()
    assert mx.all(weights[4:] == 0).item()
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
    model = RecipePolicy(8, 8, operations=("end_turn",), roles=(), relation_kinds=("link",))
    legal = wire.RecipeRouteDomain(actions=[wire.RecipeActionRoute(operation="end_turn")])
    before = _decode(_rows(1, 2), legal)
    after = _decode(_rows(1, 2, 3, 4), legal, wire.RecipeRelation(source=0, target=1, kind="link"),
                    wire.RecipeRelation(source=1, target=2, kind="link"))
    target = RecipeTargets((0, 1), after.entities, (0, 0))
    step = RecipeStep(before, 0, None, target, after=after)
    assert step.target_encoding is not None and step.target_encoding.input_rows == (0, 1)
    assert step.target_encoding.message_count == 1
    target_values, = model._successor_targets((step,))
    full, = model.scene_encoder((scene_layout(after).actor_encoding(),), model.entities(after.entities)).tokens
    assert mx.allclose(target_values, mx.broadcast_to(full[0], (2, 8)), atol=1e-6).item()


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
        expected.append(model.scene.final_norm(dense[mx.array((4, 6))]))
        return original(weights, tokens, rows)

    selections = ((0, 1), (1, 0), (0, 0), (0,), (), None)
    with monkeypatch.context() as scoped:
        scoped.setattr(model, "_successor_readout", record)
        rows = [model.predict_next_rows(state, 0, picks, (0, 2)) for picks in selections]
    assert [len(tokens) for tokens in inputs] == [11, 11, 11, 10, 9, 9]
    for tokens, reference, prediction in zip(inputs, expected, rows, strict=True):
        assert mx.array_equal(tokens[:7], state.residuals).item()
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
    assert metrics["online_input_buckets"] == {"rows=3328,segments=32": 2, "rows=96,segments=1": 1,
                                              "rows=128,segments=1": 1}


def test_training_memory_matches_the_shared_capacity_tail_across_a_bucket_boundary() -> None:
    from autospire.mlx_model.recipe_batching import scene_capacity

    model = RecipePolicy(8, 16, operations=("end",), roles=(), heads=2)
    routes = wire.RecipeRouteDomain(actions=[wire.RecipeActionRoute(operation="end")])
    frames = [_decode(_rows(*(0,) * length), routes) for length in (252, 253)]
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
    rows = tuple(len(model._successor_tokens(state.prepared, step.command_ordinal, step.selection,
                                            state.residuals, state.entity_keys))
                 for step in steps)
    estimated = model.training_memory_work(steps, include_policy=policies, include_difference=(True,) * len(steps))
    assert tuple(shape.scene_rows for shape in estimated) == (32,) * 6
    assert rows == tuple(shape.successor_rows for shape in estimated) == (33, 34, 36, 34, 39, 34)
    assert tuple(shape.successor_pairs for shape in estimated) == (4096,) * 6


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
            for work in estimated] == [(8, 32**2, 6, 0), (8, 32**2, 14, 0)]
    memory = model.training_memory(0, 0)
    budget = memory.scene(1, first.scene_rows, first.scene_pairs, first.scene_auxiliary_rows, 0,
                          root_score_bytes=first.root_score_bytes).peak_bytes
    assert first.root_score_bytes == second.root_score_bytes >= 8 * (model.scene_query.size + 1)
    assert memory.plan_scenes((first,), resident_bytes=0, budget_bytes=budget) is not None
    assert memory.plan_scenes((first,), resident_bytes=0, budget_bytes=budget - 1) is None
    assert memory.plan_scenes((second,), resident_bytes=0, budget_bytes=budget) is None


def test_critic_only_reuses_raw_entities_and_history_without_scene_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    from typing import NoReturn

    from autospire.config import CriticConfig
    from autospire.critic_inputs import CriticInputs
    from autospire.mlx_model.critic import CriticHead
    from autospire.mlx_model.recipe_policy import _CriticScene

    model = RecipePolicy(8, 8, operations=(), roles=(), critic=CriticConfig(layers=1))
    frame = _decode(_rows(0, 1, 2, 3, 4, 5), wire.RecipeRouteDomain(choice=wire.RecipeChoiceRoute(
        rows=[0, 1, 2, 3], minimum=1, maximum=3, ordered=True, cancelable=True,
    )), sections=(("context", 1), ("combat", 1), ("hand", 2), ("map_nodes", 2)))
    step = _synthetic_step(frame, 0, (0, 1), RecipeTargets((2,), frame.entities, (2,)))
    private = CriticInputs(frame.revision, None, None, None, None, None)
    readout = model.history.empty_history(mx.float32)
    requests = (((step,), (0,), (False,), False),)
    assert step.encoding.row_count == 6
    full = model.entities(frame.entities)
    critic = model._critic_values
    evaluate = CriticHead.__call__

    def inspect_full_rows(scenes: Sequence[_CriticScene]) -> mx.array:
        for _, public, _, _ in scenes:
            assert mx.array_equal(public, full).item()
        return critic(scenes)

    def inspect_value_inputs(
        head: CriticHead, public: Sequence[mx.array], histories: Sequence[mx.array], enemies: Sequence[mx.array],
        nodes: Sequence[mx.array], inputs: Sequence[CriticInputs], definitions: nn.Embedding,
    ) -> mx.array:
        for rows, anchors in zip(public, nodes, strict=True):
            assert rows.shape[0] == 5
            assert mx.array_equal(rows[:4], full[:4]).item()
            assert mx.allclose(rows[4], nn.silu(full[4:]).mean(axis=0)).item()
            assert mx.array_equal(anchors, full[4:]).item()
        return evaluate(head, public, histories, enemies, nodes, inputs, definitions)

    def unexpected(*args: object, **kwargs: object) -> NoReturn:
        pytest.fail("a critic-only request must bypass the policy backbone")

    monkeypatch.setattr(model, "_critic_values", inspect_full_rows)
    monkeypatch.setattr(CriticHead, "__call__", inspect_value_inputs)
    with monkeypatch.context() as scoped:
        scoped.setattr(model, "_scene_forward", unexpected)
        terms, values = model.training_batch_critic_losses(
            requests * 2, readout_rows=(readout, readout), critic_inputs=(None, private),
        )
    assert terms == [([None], [None])] * 2
    expected = model.training_critic_values(requests, readout_rows=(readout,), critic_inputs=(private,))
    assert expected.shape == (1, 2)
    missing, prediction = values
    assert missing is None
    assert prediction is not None and prediction.shape == (2,)
    assert prediction.tolist() == pytest.approx(expected[0].tolist())
    mixed = (((step,), (0,), (True,), False),)
    [([probability], _)], [joint] = model.training_batch_critic_losses(
        mixed, readout_rows=(readout,), critic_inputs=(private,),
    )
    [([actor], _)] = model.training_batch_losses(mixed, readout_rows=(readout,))
    assert probability is not None and actor is not None and mx.allclose(probability, actor).item()
    assert joint is not None and mx.allclose(joint, expected[0]).item()
    work, = model.training_memory_work((step,), include_policy=(False,), include_difference=(False,), include_critic=(True,))
    assert (work.scene_rows, work.scene_pairs, work.scene_auxiliary_rows, work.public_rows) == (0, 0, 0, 6)
    assert work.critic_map_rows == 2


@pytest.mark.parametrize(("choice", "credit", "audit_tie", "branches"), [
    (False, 0.0, False, [{"critic"}, {"history"}]),
    (True, 0.0, False, [{"scene", "critic"}, {"history"}]),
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
        scores, _ = model.training_losses(steps, positions=tuple(range(len(steps))),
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
    current, auxiliary = model.training_losses((draw,), positions=(0,), include_policy=(True,), include_difference=True)
    quiet_scores, _ = model.training_losses((quiet,), positions=(0,), include_policy=(True,), include_difference=True)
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
        (step.decision.entities.row_count + 4, step.decision.entities.row_count + 9 + len(step.selection)) for step in steps
    ]
    readout = model.training_history_readouts(((steps, positions[-1]),))[0]

    def terms(rows: mx.array, *, batched: bool) -> list[tuple[mx.array | None, mx.array | None]]:
        if batched:
            [(policy, difference)] = model.training_batch_losses(
                ((steps, positions, (True,) * len(steps), True),), readout_rows=list(rows),
            )
            return list(zip(policy, difference, strict=True))
        result = []
        for position in positions:
            [(policy, difference)] = model.training_batch_losses(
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
