from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from itertools import product
from math import exp, prod
from struct import pack

import mlx.core as mx
import numpy as np
import pytest
from mlx import nn
from protobuf import Oneof

from autospire import public_decision_pb as wire
from autospire.mlx_model.history import CausalCache
from autospire.mlx_model.recipe_embedding import split_packed_rows
from autospire.mlx_model.recipe_policy import (
    RecipePolicy,
    RecipePolicyDecision,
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
from autospire.recipes import DecisionRecipes, RecipeChoice, RecipeError, RecipeRowGroup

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
                                     revision="decision", table_size=8)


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


@dataclass(frozen=True, slots=True)
class _Sample:
    command_ordinal: int
    selection: RecipeSelection
    logp: mx.array


def _decide(
    model: RecipePolicy, decision: DecisionRecipes | PreparedRecipeDecision, history: CausalCache | None = None,
) -> RecipePolicyDecision:
    item = decision if isinstance(decision, PreparedRecipeDecision) else model.prepare_decision(decision)
    return model.decisions((item,), (history,))[0]


def _action_logp(
    model: RecipePolicy, state: RecipePolicyDecision, command_ordinal: int, selection: RecipeSelection = None,
    *, choice_prefixes: Sequence[ScoredChoicePrefix] = (),
) -> mx.array:
    return model.action_logp_and_entropy(state, command_ordinal, selection, choice_prefixes=choice_prefixes)[0]


def _prefix_distribution(
    model: RecipePolicy, state: RecipePolicyDecision, command_ordinal: int, picks: tuple[int, ...] = (),
    *, legal: tuple[RecipeChoiceToken, ...],
) -> tuple[tuple[RecipeChoiceToken, ...], mx.array]:
    if len(legal) == 1:
        return legal, mx.zeros((1,), dtype=mx.float32)
    return legal, model._prefix_log_probs(model._choice_context(state, command_ordinal), picks, legal)


def _sample_roots(
    model: RecipePolicy, states: Sequence[RecipePolicyDecision], keys: Sequence[mx.array],
) -> tuple[_Sample, ...]:
    indices, logps = model.sample_roots_arrays(states, keys)
    mx.eval(indices, logps)
    return tuple(_Sample(int(indices[i].item()), None, logps[i]) for i in range(len(states)))


def _training_losses(
    model: RecipePolicy, steps: Sequence[RecipeStep], *, positions: Sequence[int],
    include_policy: Sequence[bool], include_difference: bool,
) -> tuple[list[mx.array | None], list[mx.array | None], list[mx.array | None]]:
    return model.training_batch_losses(((steps, tuple(positions), tuple(include_policy), include_difference),))[0]


def _advance_history(model: RecipePolicy, history: CausalCache | None, step: RecipeStep) -> CausalCache:
    result = model.advance_histories((history,), ((step,),))[0]
    assert result is not None
    return result


def _encode_entities(model: RecipePolicy, rows: RecipeRowGroup) -> mx.array:
    return model.entities.encode_prepared(model.entities.prepare_batch((rows,)))


def _encode_scene_tokens(
    model: RecipePolicy, layouts: Sequence[SceneEncoding], entities: mx.array,
) -> list[mx.array]:
    raw, starts = model.scene_encoder.encode_raw(layouts, entities)
    tokens: list[mx.array] = []
    for i, layout in enumerate(layouts):
        segment = raw[starts[i]:starts[i + 1]]
        tokens.append(segment if layout.output_rows is None else segment[mx.array(layout.output_rows, dtype=mx.int32)])
    return tokens


def _successor_targets(model: RecipePolicy, steps: Sequence[RecipeStep]) -> list[mx.array]:
    packed, bounds = model._successor_targets_packed(steps)
    return split_packed_rows(packed, bounds)


def _synthetic_step(
    frame: DecisionRecipes, ordinal: int, selection: RecipeSelection, targets: RecipeTargets,
    prepared: PreparedRecipeDecision | None = None, *, after: DecisionRecipes | None = None,
) -> RecipeStep:
    assert frame.routes is not None
    choice = frame.routes.actions[ordinal].choice if ordinal < len(frame.routes.actions) else frame.routes.choice
    return RecipeStep(
        frame, ordinal, selection, targets, prepared,
        after=frame if after is None else after,
        choice_prefixes=_synthetic_trace(choice, selection),
    )


def _sample_synthetic_selector(
    model: RecipePolicy, state: RecipePolicyDecision, key: mx.array,
) -> tuple[_Sample, tuple[ScoredChoicePrefix, ...]]:
    key, root_key = mx.random.split(key)
    root, = _sample_roots(model, (state,), (root_key,))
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
            return _Sample(ordinal, None if token == "cancel" else picks, probability), tuple(prefixes)
        picks = (*picks, token)


def test_recipe_policy_scores_legal_routes_over_all_operand_kinds() -> None:
    mx.random.seed(12)
    model = RecipePolicy(8, 8, operations=("use", "wait"), roles=("source", "target", "amount", "mode"),
                         categories=("normal", "special"))

    def build(amount: int, mode: str) -> DecisionRecipes:
        return _decode(_rows(1, 3), wire.RecipeRouteDomain(actions=[
            wire.RecipeActionRoute(operation="wait"),
            wire.RecipeActionRoute(operation="use", command_ordinal=1, operands=[
                wire.RecipeActionOperand(role="source", value=Oneof(field="row", value=0)),
                wire.RecipeActionOperand(role="target", value=Oneof(field="row", value=1)),
                wire.RecipeActionOperand(role="amount", value=Oneof(field="scalar", value=amount)),
                wire.RecipeActionOperand(role="mode", value=Oneof(field="category", value=mode)),
            ], choice=wire.RecipeChoiceRoute(command_ordinal=1, rows=[0, 1], maximum=2, cancelable=True)),
        ]))

    base = _decide(model, build(-2, "normal"))
    diff_scalar = _decide(model, build(3, "normal"))
    diff_category = _decide(model, build(-2, "special"))
    assert mx.logsumexp(base.root_log_probs).item() == pytest.approx(0.0, abs=1e-6)
    assert not mx.allclose(base.root_log_probs, diff_scalar.root_log_probs, atol=1e-5).item()
    assert not mx.allclose(base.root_log_probs, diff_category.root_log_probs, atol=1e-5).item()

    selected_legal = (1, "cancel", "submit")
    legal, base_prefix = _prefix_distribution(model, base, 1, legal=selected_legal)
    assert legal == selected_legal
    assert mx.logsumexp(base_prefix).item() == pytest.approx(0.0, abs=1e-6)
    _, scalar_prefix = _prefix_distribution(model, diff_scalar, 1, legal=selected_legal)
    _, category_prefix = _prefix_distribution(model, diff_category, 1, legal=selected_legal)
    assert not mx.allclose(base_prefix, scalar_prefix, atol=1e-5).item()
    assert not mx.allclose(base_prefix, category_prefix, atol=1e-5).item()


def test_root_and_choice_heads_depend_on_post_backbone_context_and_non_operands() -> None:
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
    state_a, state_b = _decide(model, frame_a), _decide(model, frame_b)
    # Changing non-operand row 0 must change both root and choice-prefix distributions through backbone attention.
    assert not mx.allclose(state_a.root_log_probs, state_b.root_log_probs, atol=1e-5).item()
    _, prefix_a = _prefix_distribution(model, state_a, 1, (0,), legal=(1, "submit"))
    _, prefix_b = _prefix_distribution(model, state_b, 1, (0,), legal=(1, "submit"))
    assert not mx.allclose(prefix_a, prefix_b, atol=1e-5).item()

    # The 2-layer SwiGLU action head expresses non-additive (source, target) interaction:
    # changing target shifts the relative preference between two distinct sources in the same frame.
    interaction_routes = wire.RecipeRouteDomain(actions=[
        wire.RecipeActionRoute(operation="use", command_ordinal=ordinal, operands=[
            wire.RecipeActionOperand(role="source", value=Oneof(field="row", value=src)),
            wire.RecipeActionOperand(role="target", value=Oneof(field="row", value=tgt)),
        ]) for ordinal, (src, tgt) in enumerate(((0, 2), (1, 2), (0, 3), (1, 3)))
    ])
    lp = _decide(model, _decode(_rows(0, 1, 2, 3), interaction_routes)).root_log_probs
    diff_t1 = (lp[0] - lp[1]).item()
    diff_t2 = (lp[2] - lp[3]).item()
    assert abs(diff_t1 - diff_t2) > 1e-4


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
    step = RecipeStep(frame, 0, None, target, prepared=item, after=frame)
    state = _decide(model, item)
    # Combat hides deck(2,3,4) (5 stays as operand) and folded single-parent parameters(11,12);
    # live piles hand(6), draw(7,8,9), enemy(10), shared parameter(13) stay visible -> 9 tokens + 2 header = 11.
    assert item.scene.retained == (0, 1, 5, 6, 7, 8, 9, 10, 13)
    assert state.context_tokens.shape == (11, 8)
    assert {0, 1} == set(_prefix_distribution(model, state, 1, legal=(0, 1))[0])
    work, = model.training_memory_work((step,), include_policy=(True,), include_difference=(True,))
    assert (work.scene_rows, work.successor_rows, work.public_rows) == (11, 13, 10)
    probability, difference, entropy = model.training_batch_losses([((step,), (0,), (True,), True)])[0]
    assert probability[0] is not None and probability[0].item() == pytest.approx(_action_logp(model, state, 0).item())
    assert entropy[0] is not None and entropy[0].item() >= 0.0
    assert difference[0] is not None and mx.isfinite(difference[0]).item() and difference[0].item() > 0.0

    outside_combat = _decode(entities, routes, *edges, sections=(("context", 2), *sections[2:]))
    outside = _decide(model, outside_combat)
    # Outside combat retains deck(2,3,4,5) and folds single-parent parameters(11,12) -> 12 tokens + 2 header = 14.
    assert outside.prepared.scene.retained == (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 13)
    assert outside.context_tokens.shape == (14, 8)
    assert outside.prepared.scene.row_position(5) == 5


@pytest.mark.parametrize("ordered", [False, True])
def test_choice_prefix_retains_earlier_picks_and_replays_the_joint_probability(ordered: bool) -> None:
    mx.random.seed(42)
    model = RecipePolicy(8, 8, operations=(), roles=())
    frame = _decode(_rows(0, 1, 2, 3), wire.RecipeRouteDomain(choice=wire.RecipeChoiceRoute(
        rows=[0, 1, 2, 3], minimum=2, maximum=3, ordered=ordered, cancelable=True,
    )))
    state = _decide(model, frame)

    def remaining_card_log_odds(first: int) -> float:
        choice = state.choices[0]
        assert choice is not None
        picks = (first, 2)
        tokens, logp = _prefix_distribution(model, state, 0, picks, legal=_synthetic_domain(choice, picks))
        return (logp[tokens.index(3)] - logp[tokens.index("submit")]).item()

    # A different earlier pick can change the odds of the same next two actions.
    assert remaining_card_log_odds(0) != pytest.approx(remaining_card_log_odds(1), abs=1e-6)
    selections = []
    for seed in range(64):
        sample, trace = _sample_synthetic_selector(model, state, mx.random.key(seed))
        selections.append(sample.selection)
        assert sample.logp.item() == pytest.approx(_action_logp(model, state, 0, sample.selection, choice_prefixes=trace).item(), abs=1e-6)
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
    state = _decide(model, frame)
    picks = ((0, 1), (1, 0), (0, 1, 2))
    masks = (("submit", 2), (2, "submit"), ("submit",))
    expected = [_prefix_distribution(model, state, 0, picked, legal=mask)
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
    expected_logp = _prefix_distribution(model, state, 0, legal=trace[0][1])[1][0]
    step = RecipeStep(frame, 0, (0, 1), RecipeTargets((), frame.entities, ()), after=frame, choice_prefixes=trace)
    policy, _, _ = _training_losses(model, (step,), positions=(0,), include_policy=(True,), include_difference=False)
    assert policy[0].item() == pytest.approx(expected_logp.item())
    complete_domain = _synthetic_trace(state.choices[0], step.selection)
    assert _action_logp(model, state, 0, step.selection, choice_prefixes=complete_domain).item() != pytest.approx(
        expected_logp.item(),
    )


def test_choice_likelihood_requires_a_trace_covering_each_pick_and_completion() -> None:
    model = RecipePolicy(8, 8, operations=(), roles=())
    frame = _decode(_rows(0, 1), wire.RecipeRouteDomain(choice=wire.RecipeChoiceRoute(
        rows=[0, 1], minimum=1, maximum=1,
    )))
    state = _decide(model, frame)
    with pytest.raises(RecipeError, match="complete published choice trace"):
        _action_logp(model, state, 0, (1,), choice_prefixes=())
    with pytest.raises(RecipeError, match="complete published choice trace"):
        _action_logp(model, state, 0, (1,), choice_prefixes=(((), (0, 1), 1),))


def test_prefix_log_probs_condition_on_parent_action_and_choice_bounds() -> None:
    mx.random.seed(916)
    model = RecipePolicy(8, 8, operations=("use", "buy"), roles=("source",))

    def state(operation: str, source: int, *, minimum: int, maximum: int) -> DecisionRecipes:
        return _decode(_rows(1, 2, 3), wire.RecipeRouteDomain(actions=[wire.RecipeActionRoute(
            operation=operation,
            operands=[wire.RecipeActionOperand(role="source", value=Oneof(field="row", value=source))],
            choice=wire.RecipeChoiceRoute(rows=[0, 1, 2], minimum=minimum, maximum=maximum, ordered=True),
        )]))

    baseline = _decide(model, state("use", 0, minimum=0, maximum=3))
    others = [_decide(model, state(op, row, minimum=lower, maximum=upper))
              for op, row, lower, upper in (("buy", 0, 0, 3), ("use", 1, 0, 3), ("use", 0, 1, 3), ("use", 0, 0, 2))]
    legal = ("submit", 1, 2)
    _, expected = _prefix_distribution(model, baseline, 0, (0,), legal=legal)
    for alternative in others:
        assert mx.array_equal(baseline.context_tokens, alternative.context_tokens).item()
        _, got = _prefix_distribution(model, alternative, 0, (0,), legal=legal)
        assert not mx.allclose(expected, got, atol=1e-6, rtol=0).item()


def test_settled_choices_keep_completion_and_pick_order() -> None:
    mx.random.seed(312)
    model = RecipePolicy(8, 8, operations=(), roles=())
    frame = _decode(_rows(0, 1), wire.RecipeRouteDomain(choice=wire.RecipeChoiceRoute(
        rows=[0, 1], maximum=2, ordered=True, cancelable=True,
    )))
    targets = RecipeTargets((), frame.entities, ())
    steps = tuple((RecipeStep(frame, 0, picks, targets, after=frame),) for picks in (None, (), (0, 1), (1, 0)))
    cancel, empty, forward, reverse = model.advance_histories((None,) * len(steps), steps)
    assert cancel is not None and empty is not None and forward is not None and reverse is not None
    assert not mx.allclose(cancel.latest, empty.latest).item()
    assert not mx.allclose(forward.latest, reverse.latest).item()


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
    state = _decide(policy, frame)
    assert tuple(state.command_ordinals) == (0, 1)
    assert exp(_action_logp(policy, state, 0).item()) == pytest.approx(0.5)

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
        tokens, logp = _prefix_distribution(policy, state, 1, prefix, legal=_synthetic_domain(domain, prefix))
        assert set(tokens) == legal
        np.testing.assert_allclose(np.exp(np.asarray(logp)), np.full(len(legal), 1 / len(legal)), atol=1e-7)

    total = exp(_action_logp(policy, state, 1, None, choice_prefixes=_synthetic_trace(domain, None)).item())
    assert total == pytest.approx(0.5 / branch_sizes[()])
    for complete in possible:
        observed = exp(_action_logp(policy, state, 1, complete, choice_prefixes=_synthetic_trace(domain, complete)).item())
        reference = 0.5 / prod(branch_sizes[complete[:size]] for size in range(len(complete) + 1))
        assert observed == pytest.approx(reference, rel=1e-6)
        total += observed
    assert total == pytest.approx(0.5, rel=1e-6)
    with pytest.raises(RecipeError, match="disagrees with its published choice trace"):
        _action_logp(policy, state, 1, (4,), choice_prefixes=(((), (0, 1), 0), ((0,), ("submit",), "submit")))
    with pytest.raises(RecipeError, match="Finite recipe route"):
        _action_logp(policy, state, 0, ())

    for seed in range(3):
        draw, trace = _sample_synthetic_selector(policy, state, mx.random.key(seed))
        assert draw.logp.item() == pytest.approx(
            _action_logp(policy, state, draw.command_ordinal, draw.selection, choice_prefixes=trace).item(),
        )
        if draw.command_ordinal == 1 and draw.selection is not None:
            assert draw.selection in possible


def test_pending_empty_submit_is_a_complete_route() -> None:
    model = RecipePolicy(8, 4, operations=(), roles=())
    frame = _decode(_rows(), wire.RecipeRouteDomain(choice=wire.RecipeChoiceRoute()))
    state = _decide(model, frame)
    tokens, probabilities = _prefix_distribution(model, state, 0, legal=("submit",))
    assert tokens == ("submit",)
    assert probabilities.tolist() == [0.0]
    draw, _ = _sample_synthetic_selector(model, state, mx.random.key(1))
    assert draw.command_ordinal == 0
    assert draw.selection == ()
    assert draw.logp.item() == 0.0
    with pytest.raises(RecipeError, match="disagrees with its published choice trace"):
        _action_logp(model, state, 0, None, choice_prefixes=(((), ("submit",), "submit"),))


@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
def test_recipe_policy_trains_entity_roles_relations_and_only_evidenced_next_rows(precision: str) -> None:
    mx.random.seed(42)
    model = RecipePolicy(8, 4, operations=("move", "wait"), roles=("source", "target", "amount", "mode"),
                         categories=("normal",), relation_kinds=("linked",), compute_dtype=precision, schedule="AB | C")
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
    after_frame = _decode(_rows(6, 7), wire.RecipeRouteDomain(actions=[wire.RecipeActionRoute(operation="wait")]))
    targets = RecipeTargets((1,), after_frame.entities, (0,))
    step = RecipeStep(frame, 0, None, targets, after=after_frame)
    reversed_step = RecipeStep(frame, 1, None, targets, after=after_frame)

    def loss(policy: RecipePolicy) -> mx.array:
        (_, [difference], _), = policy.training_batch_losses([((step,), (0,), (False,), True)])
        assert difference is not None
        return difference

    actual_loss, detached = nn.value_and_grad(model, loss)(model)
    (_, [reversed_loss], _), = model.training_batch_losses([((reversed_step,), (0,), (False,), True)])
    assert mx.isfinite(actual_loss).item() and actual_loss.item() > 0.0
    assert reversed_loss is not None and mx.isfinite(reversed_loss).item()
    assert actual_loss.item() != pytest.approx(reversed_loss.item(), abs=1e-5)
    detached_entities = np.asarray(detached["entities"]["embedding"]["weight"])
    assert np.any(detached_entities[:3])
    np.testing.assert_array_equal(detached_entities[6:], 0)
    assert mx.linalg.norm(detached["scene_summary"]).item() > 0
    assert mx.linalg.norm(detached["successor_out"]["weight"]).item() > 0
    for block in detached["scene"]["blocks"]:
        assert mx.linalg.norm(block["feed_forward_in"]["weight"]).item() > 0

    def action_loss(policy: RecipePolicy) -> mx.array:
        return -_action_logp(policy, _decide(policy, frame), 0)

    _, policy_grad = nn.value_and_grad(model, action_loss)(model)
    for table in ("operation_embeddings", "role_embeddings", "category_embeddings"):
        assert np.any(np.asarray(policy_grad[table]["weight"])), table
    assert np.any(np.asarray(policy_grad["scene_encoder"]["relation_embeddings"]["weight"]))
    assert np.any(np.asarray(policy_grad["scalar_weight"]))
    assert mx.linalg.norm(policy_grad["scene_summary"]).item() > 0
    assert mx.linalg.norm(policy_grad["action_scorer_in"]["weight"]).item() > 0


@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
def test_causal_recipe_training_matches_frozen_sampling_and_updates_shared_parameters(precision: str) -> None:
    from mlx.optimizers import SGD

    from autospire.training.rloo import RLOOOptions, Rollout, train_rloo

    mx.random.seed(62)

    model = RecipePolicy(8, 16, operations=("rest", "move"), roles=("from",), compute_dtype=precision,
                         heads=2, schedule="AB | C", history_layers=2, history_slots=2)
    nested = wire.RecipeChoiceRoute(rows=[0, 1], minimum=2, maximum=2, ordered=True, command_ordinal=1)
    frame = _decode(_rows(0, 1, 2), wire.RecipeRouteDomain(actions=[
        wire.RecipeActionRoute(operation="rest"),
        wire.RecipeActionRoute(operation="move", command_ordinal=1, choice=nested, operands=[
            wire.RecipeActionOperand(role="from", value=Oneof(field="row", value=2))]),
    ]))
    prepared = model.prepare_decision(frame)
    after_frame = _decode(_rows(5, 6, 7), wire.RecipeRouteDomain(actions=[wire.RecipeActionRoute(operation="rest")]))
    targets = RecipeTargets((0,), after_frame.entities, (1,), (2,))
    steps = tuple(_synthetic_step(frame, 1, selection, targets, prepared, after=after_frame)
                  for selection in ((1, 0), (0, 1)))
    zero = _decide(model, prepared)
    cache = _advance_history(model, None, steps[0])
    with_history = _decide(model, prepared, cache)
    observed = tuple(_action_logp(model, state, 1, step.selection, choice_prefixes=step.choice_prefixes).item()
                     for state, step in zip((zero, with_history), steps, strict=True))
    assert not np.allclose(zero.root_log_probs.tolist(), with_history.root_log_probs.tolist())
    # A different observed successor first affects the following decision.
    altered_frame = _decode(_rows(4, 6, 7), wire.RecipeRouteDomain(actions=[wire.RecipeActionRoute(operation="rest")]))
    altered_step = _synthetic_step(frame, 1, (1, 0), RecipeTargets((0,), altered_frame.entities, (0,), (2,)),
                                   prepared, after=altered_frame)
    alternative = _advance_history(model, None, altered_step)
    assert not np.allclose(cache.latest.tolist(), alternative.latest.tolist())
    readouts = model.training_history_readouts(((steps, 2),))[0]
    np.testing.assert_allclose(readouts[1].tolist(), cache.latest.tolist(), atol=3e-6)

    scores, differences, _ = _training_losses(model, steps, positions=(0, 1), include_policy=(True, True),
                                              include_difference=True)
    assert [value.item() for value in scores if value is not None] == pytest.approx(observed, abs=1e-4)
    assert differences[0] is not None and differences[1] is not None
    assert mx.isfinite(differences[0]).item() and differences[0].item() > 0.0
    assert mx.isfinite(differences[1]).item() and differences[1].item() > 0.0
    assert differences[0].item() != pytest.approx(differences[1].item(), abs=1e-5)

    batch_history = model.advance_histories((None, cache, cache), (steps[:1], (), steps[1:]))
    assert batch_history[0] is not None and batch_history[1] is cache and batch_history[2] is not None
    np.testing.assert_allclose(batch_history[0].latest.tolist(), cache.latest.tolist(), atol=3e-6)
    np.testing.assert_allclose(batch_history[2].latest.tolist(), readouts[2].tolist(), atol=3e-6)
    before = model.scene.blocks[0].feed_forward_in.weight
    group = (Rollout(steps, 1, observed), Rollout(steps[:1], 0, observed[:1]))
    optimizer = SGD(0.01)
    budget_bytes = mx.get_active_memory() + (128 << 20)
    metrics = train_rloo(model, optimizer, (group,), options=RLOOOptions(), debug_validation=True,
                         training_memory_budget_bytes=budget_bytes)
    assert metrics.did_update and metrics.difference_decision_count == 3
    assert metrics.policy_loss == pytest.approx(-observed[1] / 3, abs=1e-4)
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
    from mlx.utils import tree_flatten

    from autospire.config import ModelConfig
    from autospire.critic_inputs import CriticDrawOrder, CriticInputs
    from autospire.mlx_model.recipe_runtime import recipe_policy

    mx.random.seed(62)
    config = ModelConfig.from_json({
        "width": 16, "heads": 2, "historySlots": 2, "historyLayers": 2, "sceneLayers": "AB | C", "feedForwardWidth": 30,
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
    after_frame = _decode(_rows(5, 6, 7), wire.RecipeRouteDomain(actions=[wire.RecipeActionRoute(operation="leave")]))
    targets = RecipeTargets((0,), after_frame.entities, (1,), (2,))
    prepared = model.prepare_decision(frame)
    initial = _decide(model, prepared)
    samples = (_sample_synthetic_selector(model, initial, mx.random.key(i)) for i in range(16))
    first, first_trace = next((sample, trace) for sample, trace in samples if sample.command_ordinal == 1)
    first_step = RecipeStep(frame, first.command_ordinal, first.selection, targets, prepared,
                            after=after_frame, choice_prefixes=first_trace)
    history = _advance_history(model, None, first_step)
    assert history.latest.shape == (2, 16)
    continued = _decide(model, prepared, history)
    second, second_trace = _sample_synthetic_selector(model, continued, mx.random.key(42))
    steps = (
        first_step,
        RecipeStep(frame, second.command_ordinal, second.selection, targets, prepared,
                   after=after_frame, choice_prefixes=second_trace),
    )
    readouts = model.training_history_readouts(((steps, 2),))[0]
    np.testing.assert_allclose(readouts[1].tolist(), history.latest.tolist(), atol=3e-6)
    _, extended = model.advance_histories((None, history), (steps[:1], steps[1:]))
    assert extended is not None
    np.testing.assert_allclose(readouts[2].tolist(), extended.latest.tolist(), atol=3e-6)

    scores, successor, _ = _training_losses(model, steps, positions=(0, 1), include_policy=(True, True),
                                            include_difference=True)
    assert [value.item() for value in scores if value is not None] == pytest.approx(
        [first.logp.item(), second.logp.item()], abs=1e-4,
    )
    assert successor[0] is not None and mx.isfinite(successor[0]).item() and successor[0].item() > 0.0
    assert successor[1] is not None and mx.isfinite(successor[1]).item() and successor[1].item() > 0.0

    private = CriticInputs(frame.revision, CriticDrawOrder(np.array([3], dtype=np.uint32),
                           np.array([0], dtype=np.uint32)), np.array([4], dtype=np.uint32), None, None, None)

    def loss(policy: RecipePolicy) -> mx.array:
        history_rows = policy.training_history_readouts(((steps, 1),))[0]
        records = policy.training_batch_losses(
            ((steps, (0, 1), (True, True), True),), readout_rows=history_rows,
        )
        values = policy.training_critic_values(
            ((steps, (0, 1), (False, False), False),), readout_rows=history_rows, critic_inputs=(private, private),
        )
        probabilities, successors, _ = records[0]
        return sum((value.sum() for value in (*probabilities, *successors) if value is not None), values.sum())

    value, gradients = nn.value_and_grad(model, loss)(model)
    assert mx.isfinite(value).item()
    flattened = dict(tree_flatten(gradients))
    for name in ("entities.projection.weight", "history.pooling_attention.key_proj.weight",
                 "history.readout.weight", "scene_summary", "scene.blocks.1.feed_forward_in.weight",
                 "critic.definition_projection.weight", "critic.readout.weight"):
        assert mx.any(flattened[name] != 0).item(), name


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
    left, right = _decide(model, first), _decide(model, second)
    assert abs(left.root_log_probs[0].item() - left.root_log_probs[1].item()) > 1e-6
    np.testing.assert_allclose(left.root_log_probs.tolist(), list(reversed(right.root_log_probs.tolist())), atol=1e-6)
    targets = RecipeTargets((), first.entities, ())
    original = _advance_history(model, None, RecipeStep(first, 0, None, targets, after=first))
    matched = _advance_history(model, None, RecipeStep(second, 1, None, targets, after=second))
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

    reversed_state = _decide(model, frame((0, 1, 2, 3, 3, 3, 4, 4, 5, 5), destinations[::-1]))
    np.testing.assert_allclose(state.root_log_probs.tolist(), reversed_state.root_log_probs.tolist()[::-1], atol=1e-6)
    requests = [((RecipeStep(original, i, None, RecipeTargets((), original.entities, ()), after=original),),
                 (0,), (True,), False)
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

    first = _decide(model, frame(0, (1, 2)))
    changed_detail = _decide(model, frame(4, (1, 2)))
    changed_preview = _decide(model, frame(0, (2, 1)))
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
    assert mx.array_equal(first.context_tokens, changed_preview.context_tokens).item()
    assert not mx.allclose(first.root_log_probs, changed_preview.root_log_probs).item()
    target_rows = RecipeTargets((5, 6), first.prepared.decision.entities, (5, 6))
    left_step = RecipeStep(first.prepared.decision, 0, (0,), target_rows, first.prepared, after=first.prepared.decision)
    right_step = RecipeStep(changed_preview.prepared.decision, 0, (0,), target_rows, changed_preview.prepared,
                            after=first.prepared.decision)
    (_, [left_diff], _), = model.training_batch_losses([((left_step,), (0,), (False,), True)])
    (_, [right_diff], _), = model.training_batch_losses([((right_step,), (0,), (False,), True)])
    assert left_diff is not None and right_diff is not None
    assert left_diff.item() == pytest.approx(right_diff.item(), abs=1e-6)
    native = first.prepared.scene
    decision = first.prepared.decision
    assert decision.routes is not None
    dense_encoding = SceneEncoding(
        native.row_count, None, native.retained, native.folds, native.relations,
        native.owner_tags, native.map_edges, native.map_hops,
    )
    dense = _decide(model, replace(first.prepared, entities=model.entities.prepare_batch((decision.entities,)),
                                   actions=model._routes(decision.routes.actions, scene=native, encoding=dense_encoding),
                                   encoding=dense_encoding))
    assert mx.allclose(first.context_tokens, dense.context_tokens, atol=1e-6).item()
    assert mx.allclose(first.root_log_probs, dense.root_log_probs, atol=1e-6).item()
    _, compact_prefix = _prefix_distribution(model, first, 0, (0,), legal=(1, "submit"))
    _, dense_prefix = _prefix_distribution(model, dense, 0, (0,), legal=(1, "submit"))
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
    original = _successor_targets(model, (step,))[0]
    assert original.shape == (2, 8)
    rms = mx.sqrt(mx.mean(mx.square(original), axis=-1))
    np.testing.assert_allclose(np.asarray(rms), np.ones(original.shape[0]), atol=1e-5)
    work, = model.training_memory_work((step,), include_policy=(False,), include_difference=(True,))
    assert (work.teacher_rows, work.successor_readout_rows) == (3, 2)
    assert step.target_encoding is not None and step.target_encoding.input_rows == (1, 2, 3)
    native = scene_layout(after)
    dense = SceneEncoding(native.row_count, None, native.retained, native.folds, native.relations, native.owner_tags)
    full, = _encode_scene_tokens(model, (dense,), _encode_entities(model, after.entities))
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
    assert mx.array_equal(original, _successor_targets(model, (step,))[0]).item()
    model.advance_scene_ema(0.5)
    expected = snapshot["entities.embedding.weight"] + 0.125
    np.testing.assert_allclose(model.scene_ema_parameters()["entities.embedding.weight"].tolist(),
                               expected.tolist(), atol=1e-6)
    assert not mx.allclose(original, _successor_targets(model, (step,))[0]).item()
    model.load_scene_ema_parameters(snapshot)
    assert mx.array_equal(original, _successor_targets(model, (step,))[0]).item()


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
    target_values, = _successor_targets(model, (step,))
    full, = _encode_scene_tokens(model, (scene_layout(after).actor_encoding(),), _encode_entities(model, after.entities))
    expected = _unit_rms_norm(mx.broadcast_to(full[0], (2, 8)).astype(mx.float32))
    assert mx.allclose(target_values, expected, atol=1e-6).item()


def test_successor_extends_residuals_with_actual_choice_and_reads_entity_outputs() -> None:
    mx.random.seed(123)
    model = RecipePolicy(8, 16, operations=(), roles=(), schedule="AB | C")
    routes = wire.RecipeRouteDomain(choice=wire.RecipeChoiceRoute(
        rows=[0, 1, 2], minimum=0, maximum=3, ordered=True, allow_repeated=True, cancelable=True,
    ))
    frame = _decode(_rows(1, 2, 3), routes)
    after_frame = _decode(_rows(4, 5, 6), routes)
    prepared = model.prepare_decision(frame)
    targets = RecipeTargets((0, 2), after_frame.entities, (0, 2))
    selections: tuple[RecipeSelection, ...] = ((0, 1), (1, 0), (0, 0), (0,), (), None)
    losses = []
    for picks in selections:
        step = RecipeStep(frame, 0, picks, targets, prepared, after=after_frame)
        (_, [difference], _), = model.training_batch_losses([((step,), (0,), (False,), True)])
        assert difference is not None and mx.isfinite(difference).item() and difference.item() > 0.0
        losses.append(difference.item())
    for i, j in ((0, 1), (2, 3), (4, 5)):
        assert losses[i] != pytest.approx(losses[j], abs=1e-6)

    # Identical unordered selections can arrive in either candidate order.
    unordered = [_decode(_rows(1, 2, 3), wire.RecipeRouteDomain(choice=wire.RecipeChoiceRoute(
        rows=candidates, minimum=0, maximum=2,
    ))) for candidates in ([0, 2, 1], [2, 0, 1])]
    unordered_losses = []
    for item in unordered:
        step = RecipeStep(item, 0, (0, 1), RecipeTargets((1,), after_frame.entities, (1,)), after=after_frame)
        (_, [difference], _), = model.training_batch_losses([((step,), (0,), (False,), True)])
        assert difference is not None
        unordered_losses.append(difference.item())
    assert unordered_losses[0] == pytest.approx(unordered_losses[1], abs=1e-6)


def test_bf16_frozen_batches_reuse_traces_with_different_boundaries_and_match_single_scores() -> None:
    mx.random.seed(43)
    model = RecipePolicy(8, 352, operations=("use",), roles=("source", "target"), relation_kinds=("preview_target",),
                         compute_dtype="bfloat16", heads=11, schedule="ABCD | E")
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
    actor = _sample_roots(model, states, [mx.random.key(i) for i in range(32)])
    batched = model.scene_compile_metrics()
    reversed_states = model.decisions(prepared[::-1], [None] * 32)[::-1]
    # Reversing the order changes the offsets while keeping both capacities fixed.
    assert model.scene_compile_metrics()["traces"] == batched["traces"] == 1
    single = [_decide(model, frame) for frame in frames]
    for i, sample in enumerate(actor):
        reference = _action_logp(model, single[i % 2], sample.command_ordinal, sample.selection)
        reordered = _action_logp(model, reversed_states[i], sample.command_ordinal, sample.selection)
        assert sample.logp.item() == pytest.approx(reference.item(), abs=0.005)
        assert reordered.item() == pytest.approx(reference.item(), abs=0.005)
    metrics = model.scene_compile_metrics()
    assert metrics["traces"] == metrics["cache_entries"] == 3
    assert metrics["online_input_buckets"] == {"rows=3072,segments=32": 2, "rows=96,segments=1": 1,
                                               "rows=128,segments=1": 1}


def test_cuda_online_scene_forward_bypasses_compile_cache_without_thrashing(monkeypatch: pytest.MonkeyPatch) -> None:
    import kernels.mlx_scene_attention as scene_attention

    mx.random.seed(71)
    monkeypatch.setattr(scene_attention, "metal_active", lambda: False)
    monkeypatch.setattr(scene_attention, "cuda_active", lambda: True)
    model = RecipePolicy(8, 16, operations=("use",), roles=("source",), compute_dtype="bfloat16",
                         heads=2, schedule="AB | C")
    routes = wire.RecipeRouteDomain(actions=[
        wire.RecipeActionRoute(operation="use", command_ordinal=i, operands=[
            wire.RecipeActionOperand(role="source", value=Oneof(field="row", value=i)),
        ]) for i in range(3)
    ])
    prepared = [model.prepare_decision(_decode(_rows(*(i % 8 for i in range(length))), routes))
                for length in (5, 7, 9)]
    # All three pairs share capacity=32 and segments=2 while varying exact segment starts.
    first_pair = model.decisions((prepared[0], prepared[2]), (None, None))
    model.decisions((prepared[1], prepared[1]), (None, None))
    swapped_pair = model.decisions((prepared[2], prepared[0]), (None, None))
    metrics = model.scene_compile_metrics()
    assert metrics["traces"] == 0
    assert metrics["cache_entries"] == 0
    assert metrics["online_input_buckets"] == {"rows=32,segments=2": 3}

    single = model.decisions((prepared[0],), (None,))[0]
    np.testing.assert_allclose(first_pair[0].root_log_probs.tolist(), single.root_log_probs.tolist(), atol=5e-3)
    np.testing.assert_allclose(swapped_pair[1].root_log_probs.tolist(), single.root_log_probs.tolist(), atol=5e-3)
    assert model.scene_compile_metrics()["traces"] == 0
    assert model.scene_compile_metrics()["cache_entries"] == 0


@pytest.mark.parametrize(("choice", "credit", "audit_tie"), [
    (False, 0.0, False),
    (True, 0.0, False),
    (True, 0.6, False),
    (True, 0.0, True),
])
def test_recipe_branch_vjps_match_all_parameter_update(
    choice: bool, credit: float, audit_tie: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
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
    step = RecipeStep(frame, 0, None, targets, after=frame)
    steps = (step, step) if choice else (step,)
    private = CriticInputs(frame.revision, None, None, None, None, None)
    behavior = (-1.0,) * len(steps)
    if audit_tie:
        scores, _, _ = _training_losses(model, steps, positions=tuple(range(len(steps))),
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

    actual, actual_trees = update()
    if audit_tie:
        assert actual.policy_objective_decision_count == 0
        assert actual.max_behavior_log_probability_error is not None

    def all_parameters(_model: RecipePolicy, params: _ParameterTree) -> TrainingParameterGroups:
        return TrainingParameterGroups(params, params, params)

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
    evidence_only = RecipeStep(before, 0, None, RecipeTargets((0,), after.entities, (0,), (2,)), after=after)
    first = (quiet, changed, cancel, evidence_only) if include_changes else (quiet, picks, cancel, quiet)
    episodes = ((first, 4), ((), 0), ((picks, changed if include_changes else quiet), 2))

    def readouts(policy: RecipePolicy, *, batched: bool) -> list[mx.array]:
        if batched:
            return policy.training_history_readouts(episodes)
        return [policy.history.read_packed((mx.concatenate([policy._settled_vectors((step,)) for step in steps]),))[0]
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


@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
def test_joint_recipe_gradients_match_single_steps_with_settled_history(precision: str) -> None:
    from mlx.utils import tree_flatten

    from autospire.training.rloo import _ParameterTree

    mx.random.seed(42)
    model = RecipePolicy(8, 16, operations=("end", "use", "wait"), roles=("source", "target", "amount", "mode"),
                         categories=("normal",), compute_dtype=precision, heads=2, schedule="AB | C")
    source = wire.RecipeActionOperand(role="source", value=Oneof(field="row", value=1))
    routes = wire.RecipeRouteDomain(actions=[
        wire.RecipeActionRoute(operation="end"), wire.RecipeActionRoute(operation="use", command_ordinal=1, operands=[
            source, source,
            wire.RecipeActionOperand(role="target", value=Oneof(field="row", value=2)),
            wire.RecipeActionOperand(role="amount", value=Oneof(field="scalar", value=-2)),
            wire.RecipeActionOperand(role="mode", value=Oneof(field="category", value="normal")),
        ], choice=wire.RecipeChoiceRoute(command_ordinal=1, rows=[0, 2], minimum=1, maximum=2, ordered=True)),
    ])
    frames = [_decode(_rows(*(1 + i % 7 for i in range(count))), routes) for count in (11, 12)]
    pending = _decode(_rows(3, 4), wire.RecipeRouteDomain(actions=[
        wire.RecipeActionRoute(operation="use", operands=[source]),
    ], choice=wire.RecipeChoiceRoute(command_ordinal=1, rows=[0, 1], maximum=1, cancelable=True)))
    forced = _decode(_rows(5), wire.RecipeRouteDomain(actions=[wire.RecipeActionRoute(operation="wait")]))
    prepared = [model.prepare_decision(frame) for frame in (*frames, pending, forced)]
    steps = (
        _synthetic_step(frames[0], 1, (1, 0), RecipeTargets((0,), frames[0].entities, (1,)), prepared[0]),
        _synthetic_step(frames[1], 1, (0,), RecipeTargets((0,), frames[1].entities, (1,)), prepared[1]),
        _synthetic_step(frames[0], 1, (0, 1), RecipeTargets((0,), frames[0].entities, (1,)), prepared[0]),
        _synthetic_step(pending, 1, None, RecipeTargets((0,), pending.entities, (1,)), prepared[2]),
        _synthetic_step(forced, 0, None, RecipeTargets((0,), forced.entities, (0,)), prepared[3]),
    )
    positions = tuple(range(len(steps)))
    # The first pass and the action-conditioned tail have independently padded capacities.
    work = model.training_memory_work(steps, include_policy=(True,) * len(steps),
                                      include_difference=(True,) * len(steps))
    assert [(item.scene_rows, item.successor_rows) for item in work] == [
        (13, 22), (14, 22), (13, 22), (4, 6), (3, 4),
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
    model = RecipePolicy(8, 16, operations=("end_turn",), roles=(), heads=2, schedule="ABA | C", compute_dtype=dtype)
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
    if attention._static_starts is None:
        actual = program.lookup(32, 4)(packed_tokens, offsets, weights)
    else:
        actual = program.run(packed_tokens, offsets, weights, attention)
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
                         relation_kinds=("linked",), compute_dtype=mx.bfloat16, heads=2, schedule="AB | C")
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
    after_frame = _decode(_rows(4, 5, 6), wire.RecipeRouteDomain(actions=[wire.RecipeActionRoute(operation="wait")]))
    step = RecipeStep(frame, 1, None, RecipeTargets((1,), after_frame.entities, (1,)), after=after_frame)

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
    after_frame = _decode(_rows(4, 5, 6), wire.RecipeRouteDomain(actions=[wire.RecipeActionRoute(operation="wait")]))
    step0 = RecipeStep(frame, 0, None, RecipeTargets((1,), after_frame.entities, (1,)), after=after_frame)
    step1 = RecipeStep(frame, 1, None, RecipeTargets((1,), after_frame.entities, (1,)), after=after_frame)
    state = _decide(model, frame)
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
    uncapped_state = _decide(uncapped, frame)
    capped_state = _decide(capped, frame)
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
        _, prefix_lp = _prefix_distribution(capped, capped_state, ordinal, (), legal=legal_0)
        token_0 = 0
        legal_1: tuple[int | str, ...] = (1, 2, "submit")
        _, prefix_lp_1 = _prefix_distribution(capped, capped_state, ordinal, (0,), legal=legal_1)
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

    step = RecipeStep(frame, ordinal, selection, RecipeTargets((), frame.entities, ()),
                      after=frame, choice_prefixes=prefixes)
    ([train_lp], _, [train_ent]), = capped.training_batch_losses([((step,), (0,), (True,), False)])
    assert train_lp is not None and train_ent is not None
    assert float(train_lp.item()) == pytest.approx(expected_lp, abs=1e-5)
    root_lp = capped_state.root_log_probs
    expected_ent = float(-mx.sum(mx.exp(root_lp) * root_lp).item()) + prefix_ent
    assert float(train_ent.item()) == pytest.approx(expected_ent, abs=1e-5)


@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
def test_character_experts_zero_init_isolation_and_mixed_online_vs_single_training_parity(precision: str) -> None:
    from autospire.config import CharacterExpertsConfig
    from autospire.training.optimizing import muon_parameter_names

    mx.random.seed(4242)
    characters = ("Ironclad", "Silent", "Defect", "Regent", "Necrobinder", "SixthHero")
    experts = CharacterExpertsConfig(layers="[C-D]", shared_width=16, expert_width=16, characters=characters)
    model = RecipePolicy(
        16, 32, operations=("wait", "move", "use"), roles=(), heads=4, schedule="[A-D] | E",
        compute_dtype=precision, character_experts=experts,
    )
    muon_names = muon_parameter_names(model)
    for block_idx in (2, 3):
        for char in characters:
            assert f"scene.blocks.{block_idx}.character_experts.{char}.feed_forward_in.weight" in muon_names
            assert f"scene.blocks.{block_idx}.character_experts.{char}.feed_forward_out.weight" in muon_names
            assert f"scene.blocks.{block_idx}.character_experts.{char}.feed_forward_in.bias" not in muon_names
            assert f"scene.blocks.{block_idx}.character_experts.{char}.feed_forward_out.bias" not in muon_names

    frames = [
        _decode(_rows(0, 1, 2), wire.RecipeRouteDomain(actions=[
            wire.RecipeActionRoute(operation="wait"),
            wire.RecipeActionRoute(operation="move", command_ordinal=1),
        ])),
        _decode(_rows(2, 3, 4, 5), wire.RecipeRouteDomain(actions=[
            wire.RecipeActionRoute(operation="wait"),
            wire.RecipeActionRoute(operation="move", command_ordinal=1),
            wire.RecipeActionRoute(operation="use", command_ordinal=2),
        ])),
        _decode(_rows(5, 6), wire.RecipeRouteDomain(actions=[
            wire.RecipeActionRoute(operation="wait"),
            wire.RecipeActionRoute(operation="use", command_ordinal=1),
        ])),
        _decode(_rows(1, 4, 7), wire.RecipeRouteDomain(actions=[
            wire.RecipeActionRoute(operation="wait"),
            wire.RecipeActionRoute(operation="move", command_ordinal=1),
        ])),
    ]

    with pytest.raises(RecipeError, match="requires a character"):
        model.prepare_decision(frames[0])
    with pytest.raises(RecipeError, match="Unknown character"):
        model.prepare_decision(frames[0], character="CHARACTER.UNKNOWN")

    # Round 0 zero-init: all characters share identical initial logits.
    p_iron_0 = model.prepare_decision(frames[0], character="CHARACTER.IRONCLAD")
    p_silent_0 = model.prepare_decision(frames[0], character="Silent")
    p_sixth_0 = model.prepare_decision(frames[0], character="SixthHero")
    s_iron_0, s_silent_0, s_sixth_0 = model.decisions((p_iron_0, p_silent_0, p_sixth_0), (None, None, None))
    mx.eval(s_iron_0.root_log_probs, s_silent_0.root_log_probs, s_sixth_0.root_log_probs)
    np.testing.assert_allclose(s_iron_0.root_log_probs.tolist(), s_silent_0.root_log_probs.tolist(), atol=1e-6)
    np.testing.assert_allclose(s_iron_0.root_log_probs.tolist(), s_sixth_0.root_log_probs.tolist(), atol=1e-6)

    # Perturb Ironclad and Defect experts while leaving Silent untouched -> strict character isolation.
    for block_idx in (2, 3):
        iron = model.scene.blocks[block_idx].character_experts["Ironclad"]
        iron.feed_forward_out.weight = mx.full(iron.feed_forward_out.weight.shape, 0.25, dtype=mx.float32)
        iron.feed_forward_out.bias = mx.full(iron.feed_forward_out.bias.shape, 0.1, dtype=mx.float32)
        defect = model.scene.blocks[block_idx].character_experts["Defect"]
        defect.feed_forward_out.weight = mx.full(defect.feed_forward_out.weight.shape, -0.2, dtype=mx.float32)
    mx.eval(model.parameters())

    model.enable_frozen_cache()
    batch_chars = ("CHARACTER.SILENT", "CHARACTER.IRONCLAD", "CHARACTER.DEFECT", "Silent")
    prepared = [
        model.prepare_decision(frame, character=char)
        for frame, char in zip(frames, batch_chars, strict=True)
    ]
    mixed_states = model.decisions(prepared, [None] * len(prepared))
    mx.eval([state.root_log_probs for state in mixed_states])

    # Silent output must be completely unaffected by Ironclad/Defect perturbations, while Ironclad changes.
    np.testing.assert_allclose(mixed_states[0].root_log_probs.tolist(), s_silent_0.root_log_probs.tolist(), atol=1e-6)
    perturbed_iron, = model.decisions((p_iron_0,), (None,))
    mx.eval(perturbed_iron.root_log_probs)
    assert not np.allclose(perturbed_iron.root_log_probs.tolist(), s_iron_0.root_log_probs.tolist(), atol=1e-4)

    # Every item in a frozen mixed-character online batch must match single-character training forward.
    model.disable_frozen_cache()
    tol = 1e-5 if precision == "float32" else 2e-3
    for i, (frame, item, online_state) in enumerate(zip(frames, prepared, mixed_states, strict=True)):
        step = RecipeStep(
            frame, 0, None, RecipeTargets((0,), frame.entities, (0,)), item, after=frame, character=batch_chars[i],
        )
        ([train_lp], _, _), = model.training_batch_losses([((step,), (0,), (True,), False)])
        assert train_lp is not None
        mx.eval(train_lp)
        assert float(train_lp.item()) == pytest.approx(float(online_state.root_log_probs[0].item()), abs=tol)


def test_rloo_character_experts_skip_weight_and_momentum_decay_for_absent_characters(tmp_path: Path) -> None:
    from mlx.utils import tree_flatten

    from autospire.config import MOONLIGHT_MUON_KIND, CharacterExpertsConfig
    from autospire.critic_inputs import CriticInputs
    from autospire.training._support import _optimizer, _training_optimizer_state
    from autospire.training.checkpoint import load_latest_checkpoint, save_checkpoint
    from autospire.training.critic_credit import CriticCreditStep
    from autospire.training.optimizing import make_optimizer
    from autospire.training.rloo import RLOOOptions, Rollout, train_rloo

    mx.random.seed(777)
    experts = CharacterExpertsConfig(
        layers="[C-D]", shared_width=16, expert_width=16, characters=("Ironclad", "Silent", "Defect"),
    )
    model = RecipePolicy(
        16, 32, operations=("wait", "move"), roles=(), heads=4, schedule="[A-D] | E",
        compute_dtype="bfloat16", character_experts=experts,
    )
    # Give all experts non-zero initial weights so weight decay would visibly shrink any untouched expert!
    for block_idx in (2, 3):
        for char in ("Ironclad", "Silent", "Defect"):
            branch = model.scene.blocks[block_idx].character_experts[char]
            branch.feed_forward_out.weight = mx.full(branch.feed_forward_out.weight.shape, 0.2, dtype=mx.float32)
            branch.feed_forward_out.bias = mx.full(branch.feed_forward_out.bias.shape, 0.05, dtype=mx.float32)
    mx.eval(model.parameters())

    opt_config: dict[str, object] = {
        "kind": MOONLIGHT_MUON_KIND, "learningRate": 0.05, "beta1": 0.9, "beta2": 0.999,
        "epsilon": 1e-8, "biasCorrection": False, "weightDecay": 0.2,
        "momentum": 0.95, "nesterov": True, "nsSteps": 5,
    }
    optimizer = make_optimizer(model, opt_config)

    frame_a = _decode(_rows(0, 1, 2), wire.RecipeRouteDomain(actions=[
        wire.RecipeActionRoute(operation="wait"),
        wire.RecipeActionRoute(operation="move", command_ordinal=1),
    ]))
    frame_b = _decode(_rows(2, 3, 4), wire.RecipeRouteDomain(actions=[
        wire.RecipeActionRoute(operation="wait"),
        wire.RecipeActionRoute(operation="move", command_ordinal=1),
    ]))

    def make_group(character: str, rewards: tuple[float, float]) -> list[Rollout[RecipeStep]]:
        rollouts = []
        for idx, (frame, reward) in enumerate(zip((frame_a, frame_b), rewards, strict=True)):
            prep = model.prepare_decision(frame, character=character)
            state, = model.decisions((prep,), (None,))
            mx.eval(state.root_log_probs)
            step = RecipeStep(
                frame, idx % 2, None, RecipeTargets((0,), frame.entities, (0,)), prep,
                after=frame, character=character,
            )
            rollouts.append(Rollout(
                (step,), reward, (float(state.root_log_probs[idx % 2].item()),),
                critic_inputs=(CriticInputs(frame.revision, None, None, None, None, None),),
                critic_credit=(CriticCreditStep(0.0, True, 1),),
            ))
        return rollouts

    def snapshot_expert(char: str) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        marker = f".character_experts.{char}."
        weights = {k: np.array(v) for k, v in tree_flatten(model.parameters()) if marker in k}
        opt_state = {k: np.array(v) for k, v in tree_flatten(optimizer.state) if marker in k}
        return weights, opt_state

    defect_w0, _ = snapshot_expert("Defect")
    iron_w0, _ = snapshot_expert("Ironclad")

    # Round 1: Ironclad + Silent only (Defect is completely absent).
    metrics1 = train_rloo(
        model, optimizer, [make_group("CHARACTER.IRONCLAD", (1.0, 0.0)), make_group("CHARACTER.SILENT", (0.8, 0.2))],
        options=RLOOOptions(difference_weight=0.5, critic_value_weight=0.5, behavior_log_probability_tolerance=5e-3),
        training_memory_budget_bytes=2 * 1024**3, debug_validation=True,
    )
    assert metrics1.did_update
    defect_w1, defect_s1 = snapshot_expert("Defect")
    iron_w1, _ = snapshot_expert("Ironclad")
    silent_w1, silent_s1 = snapshot_expert("Silent")

    # Defect weights must be bit-for-bit unchanged (zero weight decay) and optimizer state all-zero.
    for k in defect_w0:
        np.testing.assert_array_equal(defect_w1[k], defect_w0[k])
    assert defect_s1 and all(np.all(arr == 0) for arr in defect_s1.values())
    # Active characters must have updated weights and non-zero optimizer momentum.
    assert any(not np.array_equal(iron_w1[k], iron_w0[k]) for k in iron_w0)
    assert any(np.any(arr != 0) for arr in silent_s1.values())

    # Save & restore checkpoint after partial-character Round 1, then run Round 2 with Defect present & Silent absent!
    saved = save_checkpoint(
        tmp_path, 1, model_configuration={"test": True}, vocabulary={"id": "v"},
        optimizer_configuration=opt_config,
        weights=dict(tree_flatten(model.parameters())),
        optimizer_state=_training_optimizer_state(model, optimizer),
        optimizer_updates=1,
    )
    restored = load_latest_checkpoint(tmp_path, model_configuration={"test": True}, optimizer_kind=MOONLIGHT_MUON_KIND)
    assert restored is not None and restored.metadata.directory == saved.directory
    model.load_weights(list(restored.weights.items()), strict=True)
    optimizer = _optimizer(model, opt_config, restored.optimizer_state)
    mx.eval(model.parameters(), optimizer.state)

    # Round 2: Ironclad + Defect (Silent is now absent, with NON-ZERO momentum from Round 1!).
    metrics2 = train_rloo(
        model, optimizer, [make_group("CHARACTER.IRONCLAD", (1.0, 0.0)), make_group("CHARACTER.DEFECT", (0.9, 0.1))],
        options=RLOOOptions(difference_weight=0.5, critic_value_weight=0.5, behavior_log_probability_tolerance=5e-3),
        training_memory_budget_bytes=2 * 1024**3, debug_validation=True,
    )
    assert metrics2.did_update
    silent_w2, silent_s2 = snapshot_expert("Silent")
    defect_w2, defect_s2 = snapshot_expert("Defect")

    # Silent's weights AND non-zero Round-1 momentum must be 100% bit-for-bit preserved!
    for k in silent_w1:
        np.testing.assert_array_equal(silent_w2[k], silent_w1[k])
    for k in silent_s1:
        np.testing.assert_array_equal(silent_s2[k], silent_s1[k])
    # Defect's weights and momentum must now have updated!
    assert any(not np.array_equal(defect_w2[k], defect_w1[k]) for k in defect_w1)
    assert any(np.any(arr != 0) for arr in defect_s2.values())

    # Round 3: Critic-only round (tied rewards, difference_weight=0) -> ALL 3 character experts stay untouched!
    before_r3 = {char: snapshot_expert(char) for char in ("Ironclad", "Silent", "Defect")}
    metrics3 = train_rloo(
        model, optimizer, [make_group("CHARACTER.IRONCLAD", (0.5, 0.5))],
        options=RLOOOptions(difference_weight=0.0, critic_value_weight=0.5, behavior_log_probability_tolerance=5e-3),
        training_memory_budget_bytes=2 * 1024**3, debug_validation=True,
    )
    assert metrics3.did_update
    for char in ("Ironclad", "Silent", "Defect"):
        after_w, after_s = snapshot_expert(char)
        prev_w, prev_s = before_r3[char]
        for k in prev_w:
            np.testing.assert_array_equal(after_w[k], prev_w[k])
        for k in prev_s:
            np.testing.assert_array_equal(after_s[k], prev_s[k])

    # Round 4: Multi-epoch PPO update (update_epochs=2) with absent Defect keeps Defect untouched across both epochs.
    defect_before_r4, defect_state_before_r4 = snapshot_expert("Defect")
    metrics4 = train_rloo(
        model, optimizer, [make_group("CHARACTER.IRONCLAD", (1.0, 0.0)), make_group("CHARACTER.SILENT", (0.2, 0.9))],
        options=RLOOOptions(
            difference_weight=0.5, critic_value_weight=0.5, ppo_clip_epsilon=0.2, update_epochs=2,
            behavior_log_probability_tolerance=5e-3,
        ),
        training_memory_budget_bytes=2 * 1024**3, debug_validation=True,
    )
    assert metrics4.did_update
    defect_after_r4, defect_state_after_r4 = snapshot_expert("Defect")
    for k in defect_before_r4:
        np.testing.assert_array_equal(defect_after_r4[k], defect_before_r4[k])
    for k in defect_state_before_r4:
        np.testing.assert_array_equal(defect_state_after_r4[k], defect_state_before_r4[k])


def test_fused_character_expert_ffn_matches_unfused_two_branch_reference_forward_and_backward() -> None:
    from autospire.mlx_model.layers import TransformerLayer, _affine, _swiglu

    mx.random.seed(1234)
    layer = TransformerLayer(32, 4, 16, expert_hidden=24, characters=("Ironclad", "Silent"))
    expert = layer.character_experts["Ironclad"]
    expert.feed_forward_out.weight = mx.random.normal(expert.feed_forward_out.weight.shape, scale=0.1)
    expert.feed_forward_out.bias = mx.random.normal(expert.feed_forward_out.bias.shape, scale=0.05)
    x = mx.random.normal((7, 32), dtype=mx.float32)
    upstream = mx.random.normal((7, 32), dtype=mx.float32)
    mx.eval(layer.parameters(), x, upstream)

    def fused_loss(params: dict[str, object]) -> mx.array:
        layer.update(params)
        ffn_in, ffn_out = layer.fused_ffn_parameters("Ironclad")
        out = _affine(ffn_out, _swiglu(_affine(ffn_in, x)))
        return mx.sum(out * upstream)

    def unfused_loss(params: dict[str, object]) -> mx.array:
        layer.update(params)
        shared_out = _affine(
            (layer.feed_forward_out.weight, layer.feed_forward_out.bias),
            _swiglu(_affine((layer.feed_forward_in.weight, layer.feed_forward_in.bias), x)),
        )
        branch = layer.character_experts["Ironclad"]
        expert_out = _affine(
            (branch.feed_forward_out.weight, branch.feed_forward_out.bias),
            _swiglu(_affine((branch.feed_forward_in.weight, branch.feed_forward_in.bias), x)),
        )
        return mx.sum((shared_out + expert_out) * upstream)

    params = layer.trainable_parameters()
    val_fused, grad_fused = mx.value_and_grad(fused_loss)(params)
    layer.update(params)
    val_unfused, grad_unfused = mx.value_and_grad(unfused_loss)(params)
    mx.eval(val_fused, grad_fused, val_unfused, grad_unfused)

    assert float(val_fused.item()) == pytest.approx(float(val_unfused.item()), abs=1e-5)
    from mlx.utils import tree_flatten

    fused_flat = dict(tree_flatten(grad_fused))
    unfused_flat = dict(tree_flatten(grad_unfused))
    assert set(fused_flat) == set(unfused_flat)
    for key in fused_flat:
        np.testing.assert_allclose(np.array(fused_flat[key]), np.array(unfused_flat[key]), rtol=1e-5, atol=1e-5)
