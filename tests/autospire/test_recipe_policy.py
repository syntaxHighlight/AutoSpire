from __future__ import annotations

from collections.abc import Sequence
from itertools import accumulate, pairwise, product
from math import exp, prod
from struct import pack

import mlx.core as mx
import numpy as np
import pytest
from mlx import nn
from numpy.typing import NDArray
from protobuf import Oneof

from autospire import public_decision_pb as wire
from autospire.mlx_model.recipe_policy import RecipePolicy
from autospire.recipes import DecisionRecipes, RecipeError, RecipeRows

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


@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
def test_combat_policy_pools_passive_piles_and_keeps_legal_route_rows(precision: str) -> None:
    from autospire.mlx_model.recipe_steps import RecipeStep, RecipeTargets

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
    chosen = model._successor_action(item, 0, None)
    readout = model.history.empty_history(mx.float32)
    _, pack = model._scene_inputs((item,), (readout,), online=False, views=((0, None), (0, chosen)))
    # Three passive deck rows and a parameter unique to them become one token.
    # Parameters belonging to the addressed card or shared with the hand stay separate.
    assert tuple(end - start for start, end in pairwise(pack.starts)) == (13, 18)
    work, = model.training_memory_work((step,), include_policy=(True,), include_difference=(True,))
    assert work.scene_rows == 31
    # Two roots, one operand, two successor rows, four relations and all raw rows.
    assert work.scene_auxiliary_rows == 2 + 1 + 2 + len(edges) + frame.entities.row_count
    state = model(item)
    assert {0, 1} == set(model.prefix_distribution(state, 1)[0])
    assert item.policy_scene is not None
    kept = item.policy_scene.kept
    assert 8 in kept and 9 in kept
    prefix = model._prefix_action(item, 1, (0,), ("submit", 1))
    successor = model._successor_action(item, 1, (0,))
    _, marked = model._scene_inputs((item,), (readout,), online=False,
                                    views=((0, None), (0, prefix), (0, successor)))
    root_tokens, prefix_tokens, successor_tokens = model._unpack_views(marked, marked.tokens)
    selected = 1 + model.history.slots + item.policy_scene.positions[8]
    assert mx.array_equal(prefix_tokens[selected], successor_tokens[2 + 8]).item()
    assert not mx.array_equal(root_tokens[selected], prefix_tokens[selected]).item()
    assert mx.array_equal(root_tokens[:selected], prefix_tokens[:selected]).item()
    assert mx.array_equal(root_tokens[selected + 1:], prefix_tokens[selected + 1:13]).item()
    probability, difference = model.training_batch_losses([((step,), (0,), (True,), True)])[0]
    assert probability[0].item() == pytest.approx(model.action_logp(state, 0).item())
    assert difference[0].item() == pytest.approx(model.next_row_loss(state, 0, None, (13,), frame.entities, (13,)).item())

    outside_combat = _decode(entities, routes, *edges, sections=(("context", 2), *sections[2:]))
    _, outside_pack = model._scene_inputs((model.prepare_decision(outside_combat),), (readout,), online=False)
    assert outside_pack.starts == (0, 16)


@pytest.mark.parametrize("ordered", [False, True])
def test_choice_prefix_retains_earlier_picks_and_replays_the_joint_probability(ordered: bool) -> None:
    mx.random.seed(42)
    model = RecipePolicy(8, 8, operations=(), roles=())
    frame = _decode(_rows(0, 1, 2, 3), wire.RecipeRouteDomain(choice=wire.RecipeChoiceRoute(
        rows=[0, 1, 2, 3], minimum=2, maximum=3, ordered=ordered, cancelable=True,
    )))
    state = model(frame)

    def remaining_card_log_odds(first: int) -> float:
        tokens, logp = model.prefix_distribution(state, 0, (first, 2))
        return (logp[tokens.index(3)] - logp[tokens.index("submit")]).item()

    # A different earlier pick can change the odds of the same next two actions.
    assert remaining_card_log_odds(0) != pytest.approx(remaining_card_log_odds(1), abs=1e-6)
    selections = []
    for seed in range(12):
        sample = model.sample(state, mx.random.key(seed))
        selections.append(sample.selection)
        assert sample.logp.item() == pytest.approx(model.action_logp(state, 0, sample.selection).item(), abs=1e-6)
        if not ordered and sample.selection is not None:
            assert sample.selection == tuple(sorted(sample.selection))
    assert any(selection is not None and len(selection) == 2 for selection in selections)
    assert any(selection is not None and len(selection) == 3 for selection in selections)
    if not ordered:
        with pytest.raises(RecipeError, match="legal action prefix"):
            model.action_logp(state, 0, (2, 0))


def test_ordered_choice_prefix_batch_matches_individual_scene_distributions(monkeypatch: pytest.MonkeyPatch) -> None:
    from autospire.mlx_model.layers import PackedStackParameters
    from autospire.mlx_model.recipe_policy import _ScenePack

    mx.random.seed(97)
    model = RecipePolicy(8, 8, operations=(), roles=())
    frame = _decode(_rows(0, 1, 2), wire.RecipeRouteDomain(choice=wire.RecipeChoiceRoute(
        rows=[0, 1, 2], minimum=2, maximum=3, ordered=True,
    )))
    state = model(frame)
    picks = ((0, 1), (1, 0), (0, 1, 2))
    expected = [model.prefix_distribution(state, 0, picked) for picked in picks]
    assert [tokens for tokens, _ in expected] == [("submit", 2), ("submit", 2), ("submit",)]
    assert not mx.allclose(expected[0][1], expected[1][1], atol=1e-6, rtol=0).item()
    forward = model._scene_forward
    calls: list[tuple[int, ...]] = []

    def record(weights: PackedStackParameters, pack: _ScenePack) -> mx.array:
        calls.append(pack.starts)
        return forward(weights, pack)

    keys = tuple(mx.random.key(i) for i in range(len(picks)))
    monkeypatch.setattr(model, "_scene_forward", record)
    sampled = model.sample_prefixes(tuple((state.prepared, state.history, 0, picked, key)
                                          for picked, key in zip(picks, keys, strict=True)))
    assert calls == [(0, 7, 14)]  # Two packed scenes and a forced submit.
    for (token, logp), (legal, expected_logp), key in zip(sampled, expected, keys, strict=True):
        index = mx.random.categorical(expected_logp, key=key).item()
        assert token == legal[index]
        assert logp.item() == pytest.approx(expected_logp[index].item(), abs=1e-6)


def test_settled_choices_keep_completion_and_pick_order() -> None:
    from autospire.mlx_model.recipe_policy import RecipeStep, RecipeTargets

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


def test_mixed_scene_batch_combines_relations_and_piles_without_changing_packed_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autospire.mlx_model import recipe_policy

    model = RecipePolicy(8, 8, operations=("end",), roles=(), relation_kinds=("link",), compute_dtype="bfloat16")
    routes = wire.RecipeRouteDomain(actions=[wire.RecipeActionRoute(operation="end")])
    links = (wire.RecipeRelation(source=0, target=1, kind="link"),
             wire.RecipeRelation(source=0, target=2, kind="link", position=1))
    frames = (
        _decode(_rows(0, 1, 2, 3), routes, *links, sections=(("combat", 1), ("deck", 3))),
        _decode(_rows(4, 5), routes),
        _decode(_rows(4, 5, 6, 7, 1, 2), routes, *links, sections=(("combat", 1), ("draw", 2), ("discard", 3))),
    )
    prepared = tuple(map(model.prepare_decision, frames))
    readout = model.history.empty_history(mx.float32)
    chosen = model._successor_action(prepared[0], 0, None)
    views = ((0, None), (0, chosen), (1, None), (2, None))
    expected = []
    for index, action in views:
        _, pack = model._scene_inputs((prepared[index],), (readout,), online=False, views=((0, action),))
        expected.append(pack.tokens[:pack.starts[-1]])

    calls: list[mx.Dtype] = []
    reduce_rows = recipe_policy.segmented_embedding

    def counted(dtype: mx.Dtype) -> object:
        calls.append(dtype)
        return reduce_rows(dtype)

    monkeypatch.setattr(recipe_policy, "segmented_embedding", counted)
    _, result = model._scene_inputs(prepared, (readout,) * len(prepared), online=False, views=views)
    assert calls == [mx.float32, mx.float32]
    for tokens, start, stop in zip(expected, result.starts[:-1], result.starts[1:], strict=True):
        assert mx.array_equal(result.tokens[start:stop], tokens).item()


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
    policy.score.weight = mx.zeros_like(policy.score.weight)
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
    for prefix in prefixes:
        expected = {picks[len(prefix)] for picks in possible
                    if len(picks) > len(prefix) and picks[:len(prefix)] == prefix}
        legal: set[int | str] = set(expected)
        if not prefix:
            legal.add("cancel")
        if prefix in possible:
            legal.add("submit")
        branch_sizes[prefix] = len(legal)
        tokens, logp = policy.prefix_distribution(state, 1, prefix)
        assert set(tokens) == legal
        np.testing.assert_allclose(np.exp(np.asarray(logp)), np.full(len(legal), 1 / len(legal)), atol=1e-7)

    total = exp(policy.action_logp(state, 1, None).item())
    assert total == pytest.approx(0.5 / branch_sizes[()])
    for complete in possible:
        observed = exp(policy.action_logp(state, 1, complete).item())
        reference = 0.5 / prod(branch_sizes[complete[:size]] for size in range(len(complete) + 1))
        assert observed == pytest.approx(reference, rel=1e-6)
        total += observed
    assert total == pytest.approx(0.5, rel=1e-6)
    with pytest.raises(RecipeError, match="legal action prefix"):
        policy.action_logp(state, 1, (4,))
    with pytest.raises(RecipeError, match="Finite recipe route"):
        policy.action_logp(state, 0, ())

    for seed in range(3):
        draw = policy.sample(state, mx.random.key(seed))
        assert draw.logp.item() == pytest.approx(policy.action_logp(state, draw.command_ordinal, draw.selection).item())
        if draw.command_ordinal == 1 and draw.selection is not None:
            assert draw.selection in possible


def test_pending_empty_submit_is_a_complete_route() -> None:
    model = RecipePolicy(8, 4, operations=(), roles=())
    frame = _decode(_rows(), wire.RecipeRouteDomain(choice=wire.RecipeChoiceRoute()))
    state = model(frame)
    tokens, probabilities = model.prefix_distribution(state, 0)
    assert tokens == ("submit",)
    assert probabilities.tolist() == [0.0]
    draw = model.sample(state, mx.random.key(1))
    assert draw.command_ordinal == 0
    assert draw.selection == ()
    assert draw.logp.item() == 0.0
    with pytest.raises(RecipeError, match="legal action prefix"):
        model.action_logp(state, 0, None)


@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
def test_recipe_policy_trains_entity_roles_relations_and_only_evidenced_next_rows(precision: str) -> None:
    mx.random.seed(42)
    model = RecipePolicy(8, 4, operations=("move",), roles=("from", "to", "amount", "mode"),
                         categories=("normal",), relation_kinds=("linked",), compute_dtype=precision)
    route = wire.RecipeActionRoute(
        operation="move", command_ordinal=0,
        operands=[wire.RecipeActionOperand(role="from", value=Oneof(field="row", value=0)),
                  wire.RecipeActionOperand(role="to", value=Oneof(field="row", value=1)),
                  wire.RecipeActionOperand(role="amount", value=Oneof(field="scalar", value=-2)),
                  wire.RecipeActionOperand(role="mode", value=Oneof(field="category", value="normal"))],
    )
    reversed_route = wire.RecipeActionRoute(
        operation="move", command_ordinal=1,
        operands=[wire.RecipeActionOperand(role="from", value=Oneof(field="row", value=1)),
                  wire.RecipeActionOperand(role="to", value=Oneof(field="row", value=0))],
    )
    frame = _decode(_rows(0, 1, 2), wire.RecipeRouteDomain(actions=[route, reversed_route]),
                    wire.RecipeRelation(source=1, target=2, kind="linked", position=0))
    after = RecipeRows.from_wire(_rows(6, 7), 8)
    state = model(frame)
    first = model.predict_next_rows(state, 0, None, (1,))
    second = model.predict_next_rows(state, 1, None, (1,))
    assert not np.allclose(np.asarray(first), np.asarray(second))
    expected_loss = mx.square(first - model.entities(after)[:1]).mean()
    actual_loss = model.next_row_loss(state, 0, None, (1,), after, (0,))
    assert actual_loss.item() == pytest.approx(expected_loss.item())

    def loss(policy: RecipePolicy, stop_gradient: bool) -> mx.array:
        encoded = policy(frame)
        return policy.next_row_loss(encoded, 0, None, (1,), after, (0,), stop_gradient=stop_gradient)

    _, detached = nn.value_and_grad(model, loss)(model, True)
    _, attached = nn.value_and_grad(model, loss)(model, False)
    detached_entities = np.asarray(detached["entities"]["embedding"]["weight"])
    attached_entities = np.asarray(attached["entities"]["embedding"]["weight"])
    assert np.any(detached_entities[:3])
    np.testing.assert_array_equal(detached_entities[6:], 0)
    assert np.any(attached_entities[6])
    np.testing.assert_array_equal(attached_entities[7], 0)
    assert np.any(np.asarray(detached["next_row"]["weight"]))
    assert model.next_row_loss(state, 0, None, (), after, ()).item() == 0.0

    def action_loss(policy: RecipePolicy) -> mx.array:
        return -policy.action_logp(policy(frame), 0)

    _, policy_grad = nn.value_and_grad(model, action_loss)(model)
    for table in ("operation_embeddings", "role_embeddings", "category_embeddings", "relation_embeddings"):
        assert np.any(np.asarray(policy_grad[table]["weight"])), table
    assert np.any(np.asarray(policy_grad["scalar_weight"]))


@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
def test_causal_recipe_training_matches_frozen_sampling_and_updates_shared_parameters(
    precision: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mlx.optimizers import SGD

    from autospire.mlx_model.layers import PackedStackParameters
    from autospire.mlx_model.recipe_policy import (
        RecipeStep,
        RecipeTargets,
        _ScenePack,
        _SceneView,
    )
    from autospire.mlx_model.recipe_steps import PreparedRecipeDecision
    from autospire.training.rloo import RLOOError, RLOOOptions, Rollout, train_rloo

    mx.random.seed(62)

    model = RecipePolicy(8, 16, operations=("rest", "move"), roles=("from",), compute_dtype=precision,
                         heads=2, layers=2, history_layers=2, history_slots=2)
    nested = wire.RecipeChoiceRoute(rows=[0, 1], minimum=2, maximum=2, ordered=True, command_ordinal=1)
    frame = _decode(_rows(0, 1, 2), wire.RecipeRouteDomain(actions=[
        wire.RecipeActionRoute(operation="rest"),
        wire.RecipeActionRoute(operation="move", command_ordinal=1, choice=nested, operands=[
            wire.RecipeActionOperand(role="from", value=Oneof(field="row", value=2))]),
    ]))
    prepared = model.prepare_decision(frame)
    after = RecipeRows.from_wire(_rows(5, 6, 7), 8)
    targets = RecipeTargets((0,), after, (1,), (2,))
    steps = (RecipeStep(frame, 1, (1, 0), targets, prepared), RecipeStep(frame, 1, (0, 1), targets, prepared))
    zero = model(prepared)
    cache = model.commit_history(zero, 1, (1, 0), targets)
    with_history = model(prepared, cache)
    observed = (model.action_logp(zero, 1, (1, 0)).item(), model.action_logp(with_history, 1, (0, 1)).item())
    assert not np.allclose(zero.root_log_probs.tolist(), with_history.root_log_probs.tolist())
    # A different observed successor first affects the following decision.
    altered = RecipeTargets((0,), after, (0,), (2,))
    alternative = model.commit_history(zero, 1, (1, 0), altered)
    assert not np.allclose(cache.latest.tolist(), alternative.latest.tolist())
    readouts = model.training_history_readouts(((steps, 2),))[0]
    np.testing.assert_allclose(readouts[1].tolist(), cache.latest.tolist(), atol=3e-6)

    calls: list[list[int]] = []
    original = model._scene_inputs

    def counted(
        prepared: Sequence[PreparedRecipeDecision], readouts: Sequence[mx.array], *, online: bool,
        views: Sequence[_SceneView] | None = None,
    ) -> tuple[PackedStackParameters, _ScenePack]:
        weights, scene_pack = original(prepared, readouts, online=online, views=views)
        calls.append([end - start for start, end in pairwise(scene_pack.starts)])
        return weights, scene_pack

    with monkeypatch.context() as scoped:
        scoped.setattr(model, "_scene_inputs", counted)
        scores, differences = model.training_losses(steps, positions=(0, 1), include_policy=(True, True),
                                                    include_difference=True)
    # Each step packs the root, the only scored prefix, and the completed action.
    assert calls == [[6, 9, 9, 6, 9, 9]]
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
    from autospire.mlx_model.recipe_policy import RecipeStep, RecipeTargets
    from autospire.mlx_model.recipe_runtime import recipe_policy

    mx.random.seed(62)
    config = ModelConfig.from_json({
        "width": 16, "heads": 2, "historySlots": 2, "historyLayers": 2, "sceneLayers": 2, "feedForwardWidth": 30,
        "precision": precision, "embeddingWidth": 12,
        "embeddingPrecision": embedding_precision, "embeddingNormalization": "rmsnorm",
        "historyWidth": history_width, "historyHeads": history_heads, "historyFeedForwardWidth": 30,
        "policyHeadHiddenWidth": 19, "policyHeadLayers": 2, "successorHeadHiddenWidth": 21,
        "critic": {"width": 16, "heads": 2, "layers": 1, "transformerFeedForwardWidth": 23,
                   "readoutHiddenWidth": 13, "readoutLayers": 2},
    })
    model = recipe_policy(8, config, critic_move_count=3)
    assert model.entities.embedding.weight.shape == (8, 12)
    assert isinstance(model.scene.final_norm, nn.RMSNorm)
    assert model.scene.blocks[0].feed_forward_in.weight.shape == (60, 16)
    assert model.history.pooling_attention.key_proj.weight.shape == (history_width, 16)
    assert model.history.pooling_attention.num_heads == history_heads
    assert model.history.pool_in.weight.shape == (30, 2 * history_width)
    assert model.history.readout.weight.shape == (32, history_width)
    assert model.score.weight.shape == (1, 19)
    assert model.next_row.weight.shape == (16, 21)
    assert model.critic is not None and model.critic.definition_projection.weight.shape == (16, 12)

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
    samples = model.sample_batch((initial,) * 16, tuple(mx.random.key(i) for i in range(16)))
    first = next(sample for sample in samples if sample.command_ordinal == 1)
    history = model.commit_history(initial, first.command_ordinal, first.selection, targets)
    assert history.latest.shape == (2, 16)
    assert history.bytes == model.history.cache_bytes(mx.float32)
    continued = model(prepared, history)
    second = model.sample(continued, mx.random.key(42))
    steps = tuple(RecipeStep(frame, sample.command_ordinal, sample.selection, targets, prepared)
                  for sample in (first, second))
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
                           np.array([0], dtype=np.uint32)), 4, None, None, None)

    def loss(policy: RecipePolicy) -> mx.array:
        records, values = policy.training_batch_critic_losses(
            ((steps, (0, 1), (True, True), True),),
            readout_rows=policy.training_history_readouts(((steps, 1),))[0], critic_inputs=(private, private),
        )
        probabilities, successors = records[0]
        return sum((value for value in (*probabilities, *successors, *values) if value is not None), mx.array(0.0))

    value, gradients = nn.value_and_grad(model, loss)(model)
    assert mx.isfinite(value).item()
    flattened = dict(tree_flatten(gradients))
    for name in ("entities.projection.weight", "history.pooling_attention.key_proj.weight",
                 "history.readout.weight", "policy_head_hidden.1.weight", "successor_head_hidden.0.weight",
                 "critic.definition_projection.weight", "critic.readout.weight"):
        assert mx.any(flattened[name] != 0).item(), name

    memory = model.training_memory(0, 0)
    shape, = model.training_memory_work(steps[:1], include_policy=(True,), include_difference=(True,))
    assert memory.history_width == history_width and memory.history_heads == history_heads
    assert (memory.critic_feed_forward, memory.critic_readout) == (23, 26)
    assert (memory.policy_readout, memory.successor_readout) == (38, 21)
    assert (shape.policy_head_rows, shape.successor_head_rows) == (4, 2)
    without_heads = memory.scene(1, shape.scene_rows, shape.scene_pairs, shape.scene_auxiliary_rows, 0)
    assert memory.plan_scenes((shape,), resident_bytes=0, budget_bytes=without_heads.peak_bytes) is None
    history_args = (2, 3, 60, 5, 7)
    baseline_peak, _ = memory.history_peak(*history_args)
    for larger in (replace(memory, history_width=history_width + 16), replace(memory, history_heads=history_heads + 1)):
        assert larger.history_peak(*history_args)[0] > baseline_peak
        assert larger.history_resident_bytes(2, 3) == memory.history_resident_bytes(2, 3)


def test_native_preview_operand_distinguishes_otherwise_identical_targets() -> None:
    from autospire.mlx_model.recipe_policy import RecipeStep, RecipeTargets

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


def test_selection_marks_are_shared_by_prefix_and_successor_scenes(monkeypatch: pytest.MonkeyPatch) -> None:
    from autospire.mlx_model.layers import PackedStackParameters
    from autospire.mlx_model.recipe_policy import (
        RecipeStep,
        RecipeTargets,
        _ScenePack,
        _SceneView,
    )
    from autospire.mlx_model.recipe_steps import PreparedRecipeDecision

    mx.random.seed(123)
    model = RecipePolicy(8, 16, operations=(), roles=(), layers=2)

    def frame(rows: list[int], *, ordered: bool) -> DecisionRecipes:
        return _decode(_rows(1, 1, 3), wire.RecipeRouteDomain(choice=wire.RecipeChoiceRoute(
            rows=rows, minimum=0, maximum=3, ordered=ordered, allow_repeated=True, cancelable=True,
        )))

    ordered = frame([0, 1, 2], ordered=True)
    targets = RecipeTargets((0,), ordered.entities, (2,))
    steps = [RecipeStep(ordered, 0, picks, targets) for picks in ((0, 1), (1, 0), (0, 0), (0,), (), None)]
    # Canonical unordered picks bind the same two rows even if the engine permutes its candidates.
    steps.extend(RecipeStep(frame(rows, ordered=False), 0, (0, 1), targets) for rows in ([0, 2, 1], [2, 0, 1]))
    no_targets = RecipeStep(ordered, 0, (1,), RecipeTargets((), ordered.entities, ()))
    online = model(ordered)
    original = model._scene_inputs
    policy_inputs: list[NDArray[np.float32]] = []
    prefix_inputs: list[NDArray[np.float32]] = []
    conditioned: list[NDArray[np.float32]] = []
    packed_layouts: list[tuple[int, list[int]]] = []

    def record(
        prepared: Sequence[PreparedRecipeDecision], readouts: Sequence[mx.array], *, online: bool,
        views: Sequence[_SceneView] | None = None,
    ) -> tuple[PackedStackParameters, _ScenePack]:
        weights, scene_pack = original(prepared, readouts, online=online, views=views)
        packed_layouts.append((len(scene_pack.tokens), scene_pack.offsets.tolist()))
        assert views is not None
        for (_, action), (start, end) in zip(views, pairwise(scene_pack.starts), strict=True):
            value = np.asarray(scene_pack.tokens[start:end])
            if action is None:
                policy_inputs.append(value)
            elif action.legal is not None:
                prefix_inputs.append(value)
            else:
                conditioned.append(value)
        return weights, scene_pack

    requests = [((step,), (0,), (i < 2,), True) for i, step in enumerate(steps)]
    requests.append(((no_targets,), (0,), (True,), True))
    with monkeypatch.context() as scoped:
        scoped.setattr(model, "_scene_inputs", record)
        losses = model.training_batch_losses(requests)
    assert (len(policy_inputs), len(prefix_inputs), len(conditioned)) == (3, 8, 8)
    lengths = (5, 7, 7, 7, 7) * 2 + (7,) * 6 + (5, 7, 7)
    assert packed_layouts == [(128, [*accumulate(lengths, initial=0), *([127] * 13)])]
    for value in policy_inputs:
        np.testing.assert_array_equal(value, policy_inputs[0])
    for i in (0, 1):
        score = losses[i][0][0]
        assert score is not None
        assert score.item() == pytest.approx(model.action_logp(online, 0, steps[i].selection).item())
    assert all(block[0][0] is None for block in losses[2:-1])
    assert losses[-1][1] == [None]

    # Equal world rows have no intrinsic instance ID. Swapping picks swaps the marks,
    # and repeating a pick changes only the row selected twice.
    first, reverse, repeated, single, empty, canceled, unordered, permuted = conditioned
    np.testing.assert_array_equal(prefix_inputs[0][:-1], empty[:-1])
    np.testing.assert_array_equal(prefix_inputs[2][:-1], first[:-1])
    np.testing.assert_array_equal(prefix_inputs[5][:-1], reverse[:-1])
    assert not np.array_equal(prefix_inputs[0][-1], prefix_inputs[2][-1])
    assert not np.array_equal(prefix_inputs[2][-1], first[-1])
    np.testing.assert_array_equal(first[[2, 3]], reverse[[3, 2]])
    assert not np.array_equal(first[2], first[3])
    assert not np.array_equal(repeated[2], single[2])
    np.testing.assert_array_equal(repeated[3:], single[3:])
    np.testing.assert_array_equal(empty[:-1], canceled[:-1])
    assert not np.array_equal(empty[-1], canceled[-1])
    np.testing.assert_array_equal(unordered, permuted)
    assert losses[0][1][0] is not None and losses[1][1][0] is not None
    assert losses[0][1][0].item() != pytest.approx(losses[1][1][0].item())


def test_bf16_frozen_batches_reuse_traces_with_different_boundaries_and_match_single_scores() -> None:
    mx.random.seed(43)
    model = RecipePolicy(8, 352, operations=("use",), roles=("source", "target"), relation_kinds=("preview_target",),
                         compute_dtype="bfloat16", heads=11, layers=4)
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
    actor = model.sample_batch(states, [mx.random.key(i) for i in range(32)])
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
    from autospire.mlx_model.recipe_policy import RecipeStep, RecipeTargets

    model = RecipePolicy(8, 16, operations=("end",), roles=(), heads=2)
    routes = wire.RecipeRouteDomain(actions=[wire.RecipeActionRoute(operation="end")])
    frames = [_decode(_rows(*(0,) * length), routes) for length in (254, 255)]
    prepared = [model.prepare_decision(frame) for frame in frames]
    steps = [RecipeStep(frame, 0, None, RecipeTargets((), frame.entities, ()), item)
             for frame, item in zip(frames, prepared, strict=True)]
    work = model.training_memory_work(steps, include_policy=(True, True), include_difference=(False, False))
    _, pack = model._scene_inputs(prepared, [model.history.empty_history(mx.float32)] * 2, online=False)
    assert pack.starts == (0, 256, 513)
    assert tuple(item.scene_rows for item in work) == (256, 257)
    assert len(pack.tokens) == scene_capacity(sum(item.scene_rows for item in work)) == 576


def test_successor_scene_estimate_matches_finite_nested_and_top_level_routes() -> None:
    from autospire.mlx_model.recipe_policy import RecipeStep, RecipeTargets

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
    steps = tuple(RecipeStep(decision, i, selection, targets)
                  for i, selection in enumerate((None, None, None, (), (0, 1), None)))
    policies = (False,) * len(steps)
    requests = tuple(((step,), (0,), (policy,), True) for step, policy in zip(steps, policies, strict=True))
    _, _, prepared, views = model._training_plan(requests)
    _, packed = model._scene_inputs(prepared, [model.history.empty_history(mx.float32)] * len(steps),
                                    online=False, views=views)
    estimated = model.training_memory_work(steps, include_policy=policies, include_difference=(True,) * len(steps))
    rows = tuple(end - start for start, end in pairwise(packed.starts))
    assert rows == tuple(shape.scene_rows for shape in estimated) == (31, 32, 33, 32, 33, 32)
    assert tuple(shape.scene_pairs for shape in estimated) == (1024, 1024, 4096, 1024, 4096, 1024)


def test_memory_plan_counts_only_scored_ranked_choice_prefixes() -> None:
    from autospire.mlx_model.recipe_policy import RecipeStep, RecipeTargets

    frame = _decode(_rows(0, 1, 2, 3), wire.RecipeRouteDomain(choice=wire.RecipeChoiceRoute(
        rows=[0, 1, 2, 3], minimum=2, maximum=3, ordered=True, order_groups=[1, 0, 1, 0],
    )))
    model = RecipePolicy(8, 8, operations=(), roles=(), policy_head_layers=1)
    targets = RecipeTargets((), frame.entities, ())
    ranked, flexible = (RecipeStep(frame, 0, picks, targets) for picks in ((0, 2), (1, 0)))
    estimated = model.training_memory_work((ranked, flexible), include_policy=(True, True),
                                           include_difference=(False, False))
    first, second = estimated
    assert [(work.scene_rows, work.scene_pairs, work.policy_head_rows) for work in estimated] == [
        (14, 2 * 32**2, 5), (30, 4 * 32**2, 10),
    ]
    for step, work in zip((ranked, flexible), estimated, strict=True):
        _, _, prepared, views = model._training_plan((((step,), (0,), (True,), False),))
        readout = model.history.empty_history(mx.float32)
        _, pack = model._scene_inputs(prepared, (readout,), online=False, views=views)
        assert pack.starts[-1] == work.scene_rows
        assert len(pack.starts) - 1 == work.scene_pairs // 32**2
    memory = model.training_memory(0, 0)
    budget = memory.scene(1, first.scene_rows, first.scene_pairs, first.scene_auxiliary_rows, 0,
                          policy_head_rows=first.policy_head_rows).peak_bytes
    assert memory.plan_scenes((first,), resident_bytes=0, budget_bytes=budget) is not None
    assert memory.plan_scenes((second,), resident_bytes=0, budget_bytes=budget) is None


def test_critic_only_memory_budgets_public_scene_without_policy_prefixes() -> None:
    from autospire.critic_inputs import CriticInputs
    from autospire.mlx_model.recipe_policy import RecipeStep, RecipeTargets

    model = RecipePolicy(8, 8, operations=(), roles=(), policy_head_layers=1, successor_head_layers=1)
    frame = _decode(_rows(0, 1, 2, 3), wire.RecipeRouteDomain(choice=wire.RecipeChoiceRoute(
        rows=[0, 1, 2, 3], minimum=1, maximum=3, ordered=True, cancelable=True,
    )))
    step = RecipeStep(frame, 0, (0, 1), RecipeTargets((2,), frame.entities, (2,)))
    private = CriticInputs(frame.revision, None, None, None, None, None)
    for difference, lengths in ((False, (6,)), (True, (6, 8))):
        work, = model.training_memory_work((step,), include_policy=(False,), include_difference=(difference,),
                                            include_critic=(True,))
        assert (work.scene_rows, work.scene_pairs, work.scene_auxiliary_rows) == (
            sum(lengths), len(lengths) * 32**2, 4 if difference else 0,
        )
        assert (work.policy_head_rows, work.successor_head_rows) == (0, int(difference))
        _, _, prepared, views = model._training_plan((((step,), (0,), (False,), difference),), (private,))
        readout = model.history.empty_history(mx.float32)
        _, pack = model._scene_inputs(prepared, (readout,), online=False, views=views)
        assert tuple(end - start for start, end in pairwise(pack.starts)) == lengths


def test_mingru_history_budget_admits_heavy_prefix_and_rejects_larger_one() -> None:
    from autospire.mlx_model.recipe_policy import RecipeStep, RecipeTargets
    from autospire.training.rloo import RLOOError, _Episode, _plan_recipe_update

    routes = wire.RecipeRouteDomain(actions=[wire.RecipeActionRoute(operation="wait"),
                                           wire.RecipeActionRoute(operation="wait", command_ordinal=1)])
    before = _decode(_rows(*(1,) * 32), routes)
    after = _decode(_rows(*((2,) * 16 + (1,) * 16)), routes)
    step = RecipeStep(before, 0, None, RecipeTargets((), after.entities, ()), after=after)
    assert step.observed is not None and len(step.observed.before) == len(step.observed.after) == 16
    model = RecipePolicy(8, 352, operations=("wait",), roles=(), heads=11, layers=4, history_slots=4,
                         compute_dtype=mx.bfloat16)
    memory = model.training_memory(96 << 20, 64 << 20)
    budget = 768 << 20
    optimizer_peak = memory.optimizer_peak(muon=False)

    def episode(prefix_length: int) -> _Episode[RecipeStep]:
        return _Episode(index=0, steps=(step,) * (prefix_length + 1), choices=(False,) * prefix_length + (True,),
                        covered=(False,) * (prefix_length + 1), behavior_logs=(0.0,) * (prefix_length + 1),
                        advantage=1.0, policy_scale=1.0, policy_signal=True)

    plan = _plan_recipe_update(model, (episode(160),), memory=memory, budget_bytes=budget,
                               optimizer_peak_bytes=optimizer_peak)
    assert len(plan.cohorts) == 1 and plan.cohorts[0].batches[0][0].positions == (160,)
    assert plan.peak_bytes <= budget
    with pytest.raises(RLOOError, match="cannot fit episode 0 with its causal history"):
        _plan_recipe_update(model, (episode(640),), memory=memory, budget_bytes=budget,
                            optimizer_peak_bytes=optimizer_peak)


@pytest.mark.parametrize("include_changes", [False, True])
def test_settled_history_batch_matches_single_step_pooling_through_prefix_vjp(include_changes: bool) -> None:
    from mlx.utils import tree_flatten

    from autospire.mlx_model.recipe_policy import RecipeStep, RecipeTargets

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

    from autospire.mlx_model.recipe_policy import RecipeStep, RecipeTargets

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

    from autospire.mlx_model.recipe_policy import RecipeStep, RecipeTargets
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


def test_joint_recipe_gradients_match_single_views_with_settled_history() -> None:
    from mlx.utils import tree_flatten

    from autospire.mlx_model.recipe_policy import RecipeStep, RecipeTargets
    from autospire.training.rloo import _ParameterTree

    mx.random.seed(42)
    model = RecipePolicy(8, 16, operations=("end", "use"), roles=("source", "amount", "mode"),
                         categories=("normal",), compute_dtype="bfloat16", heads=2, layers=2)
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
        RecipeStep(frame, 1, selection, RecipeTargets((0,), frame.entities, (1,)), item)
        for frame, item, selection in (
            (frames[0], prepared[0], (1, 0)), (frames[1], prepared[1], (0,)),
            (frames[0], prepared[0], (1,)), (frames[1], prepared[1], (0, 1)),
            (frames[0], prepared[0], (0, 1)),
        )
    )
    positions = tuple(range(len(steps)))
    # Four views per step cover uneven segments and the shared capacity tail.
    work = model.training_memory_work(steps, include_policy=(True,) * len(steps),
                                      include_difference=(True,) * len(steps))
    assert [(item.scene_rows, item.scene_pairs) for item in work] == [
        (4 * step.decision.entities.row_count + 17, 4 * 32**2) for step in steps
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
            [(policy, _)] = model.training_batch_losses(
                ((steps, (position,), (True,), False),), readout_rows=[rows[position]],
            )
            [(_, difference)] = model.training_batch_losses(
                ((steps, (position,), (False,), True),), readout_rows=[rows[position]],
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
        np.testing.assert_allclose(left.tolist(), right.tolist(), atol=2e-3, rtol=0.015, err_msg=name)
    assert mx.all(mx.linalg.norm(expected_readout[1:], axis=-1) > 0).item()
    np.testing.assert_allclose(actual_readout.tolist(), expected_readout.tolist(), atol=1e-3, rtol=0.015)


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_recipe_scene_keeps_fp32_residuals_and_packed_weight_cotangents(dtype: mx.Dtype) -> None:
    from autospire.mlx_model.layers import PackedStackParameters

    mx.random.seed(57)
    model = RecipePolicy(8, 16, operations=("end_turn",), roles=(), heads=2, layers=2, compute_dtype=dtype)
    lengths = (9, 3, 16)
    tokens = mx.random.normal((len(lengths), 16, 16)).astype(dtype)
    weights = model.scene.packed_parameters([block.fused_projection(mx.float32) for block in model.scene.blocks])
    valid = mx.arange(tokens.shape[1])[None, :] < mx.array(lengths)[:, None]

    def rms(value: mx.array, scale: mx.array, epsilon: float) -> mx.array:
        return value * mx.rsqrt(mx.mean(mx.square(value), -1, keepdims=True) + epsilon) * scale

    def project(value: mx.array, layer: nn.Linear) -> mx.array:
        return mx.addmm(layer.bias.astype(dtype), value, layer.weight.astype(dtype).T)

    expected = tokens.astype(mx.float32)
    for block in model.scene.blocks:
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
    assert isinstance(model.scene.final_norm, nn.RMSNorm)
    expected = rms(expected, model.scene.final_norm.weight, model.scene.final_norm.eps)

    packed_tokens = mx.concatenate([*(row[:length] for row, length in zip(tokens, lengths, strict=True)),
                                    mx.zeros((32 - sum(lengths), 16), dtype=dtype)])
    # Odd boundaries split SIMD tiles, and repeating the end leaves one unused segment.
    offsets = mx.array([0, 9, 12, 28, 28], dtype=mx.int32)
    forward = model._scene_programs.lookup(32, 4, ())
    actual = forward(packed_tokens, offsets, weights)
    cotangent = mx.broadcast_to((mx.arange(32) < sum(lengths))[:, None], actual.shape).astype(mx.float32)

    def scene(tokens: mx.array, packed_weights: PackedStackParameters) -> tuple[mx.array, mx.array]:
        output = model._scene_programs.run(tokens, offsets, packed_weights, ())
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
