from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from struct import pack

import numpy as np
import pytest
import torch
from protobuf import Oneof
from torch import nn

from autospire import public_decision_pb as wire
from autospire.critic_inputs import CriticInputs
from autospire.recipes import DecisionRecipes, RecipeError, RecipeRowGroup
from autospire.representation.recipe_steps import PreparedRecipeDecision
from autospire.representation.scene_layout import SceneEncoding, scene_layout
from autospire.torch_model.history import CausalCache
from autospire.torch_model.layers import TransformerLayer
from autospire.torch_model.recipe_embedding import split_packed_rows
from autospire.torch_model.recipe_policy import (
    RecipePolicy,
    RecipePolicyDecision,
    RecipeStep,
    RecipeTargets,
)


def _np(tensor: torch.Tensor) -> np.ndarray:
    cpu = tensor.detach().cpu()
    return (cpu.float() if cpu.dtype == torch.bfloat16 else cpu).numpy().copy()


def _value_and_grads(
    model: nn.Module, loss_fn: Callable[[], torch.Tensor],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    model.zero_grad(set_to_none=True)
    value = loss_fn()
    value.backward()
    grads = {
        name: (torch.zeros_like(param) if param.grad is None else param.grad.detach().clone())
        for name, param in model.named_parameters() if param.requires_grad
    }
    model.zero_grad(set_to_none=True)
    return value.detach(), grads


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


@dataclass(frozen=True, slots=True)
class _Sample:
    command_ordinal: int
    logp: torch.Tensor


def _decide(
    model: RecipePolicy, decision: DecisionRecipes | PreparedRecipeDecision, history: CausalCache | None = None,
) -> RecipePolicyDecision:
    item = decision if isinstance(decision, PreparedRecipeDecision) else model.prepare_decision(decision)
    return model.decisions((item,), (history,))[0]


def _action_logp(model: RecipePolicy, state: RecipePolicyDecision, command_ordinal: int) -> torch.Tensor:
    return model.action_logp_and_entropy(state, command_ordinal)[0]


def _sample_roots(
    model: RecipePolicy, states: Sequence[RecipePolicyDecision], keys: Sequence[int],
) -> tuple[_Sample, ...]:
    indices, logps = model.sample_roots_arrays(states, keys)
    return tuple(_Sample(int(indices[i].item()), logps[i]) for i in range(len(states)))


def _training_losses(
    model: RecipePolicy, steps: Sequence[RecipeStep], *, positions: Sequence[int],
    include_policy: Sequence[bool], include_difference: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    losses = model.training_batch_losses(((steps, tuple(positions), tuple(include_policy), include_difference),))
    return losses.log_probs, losses.differences, losses.entropies


def _advance_history(model: RecipePolicy, history: CausalCache | None, step: RecipeStep) -> CausalCache:
    result = model.advance_histories((history,), ((step,),))[0]
    assert result is not None
    return result


def _encode_entities(model: RecipePolicy, rows: RecipeRowGroup) -> torch.Tensor:
    return model.entities.encode_prepared(model.entities.prepare_batch((rows,)))


def _encode_scene_tokens(
    model: RecipePolicy, layouts: Sequence[SceneEncoding], entities: torch.Tensor,
) -> list[torch.Tensor]:
    raw, starts = model.scene_encoder.encode_raw(layouts, entities)
    tokens: list[torch.Tensor] = []
    for i, layout in enumerate(layouts):
        segment = raw[starts[i]:starts[i + 1]]
        tokens.append(
            segment if layout.output_rows is None
            else segment[torch.tensor(layout.output_rows, dtype=torch.long, device=raw.device)]
        )
    return tokens


def _successor_targets(model: RecipePolicy, steps: Sequence[RecipeStep]) -> list[torch.Tensor]:
    teacher = model._prepare_teacher_targets(steps)
    return split_packed_rows(model._successor_targets_from_prepared(teacher), teacher.bounds)


def test_recipe_policy_scores_legal_routes_over_all_operand_kinds() -> None:
    torch.manual_seed(12)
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
            ]),
        ]))

    base = _decide(model, build(-2, "normal"))
    diff_scalar = _decide(model, build(3, "normal"))
    diff_category = _decide(model, build(-2, "special"))
    assert torch.logsumexp(base.root_log_probs, dim=0).item() == pytest.approx(0.0, abs=1e-6)
    assert not torch.allclose(base.root_log_probs, diff_scalar.root_log_probs, atol=1e-5)
    assert not torch.allclose(base.root_log_probs, diff_category.root_log_probs, atol=1e-5)


def test_action_head_depends_on_post_backbone_context_and_non_operands() -> None:
    torch.manual_seed(40)
    model = RecipePolicy(8, 8, operations=("use", "wait"), roles=("source", "target"), relation_kinds=("linked",))
    # Row 0 is a non-operand context/player row; rows 1, 2 are operands.
    routes = wire.RecipeRouteDomain(actions=[
        wire.RecipeActionRoute(operation="wait"),
        wire.RecipeActionRoute(operation="use", command_ordinal=1, operands=[
            wire.RecipeActionOperand(role="source", value=Oneof(field="row", value=1)),
            wire.RecipeActionOperand(role="target", value=Oneof(field="row", value=2)),
        ]),
    ])
    frame_a = _decode(_rows(0, 1, 2), routes)
    frame_b = _decode(_rows(5, 1, 2), routes)
    state_a, state_b = _decide(model, frame_a), _decide(model, frame_b)
    # Changing non-operand row 0 must change the action distribution through backbone attention.
    assert not torch.allclose(state_a.root_log_probs, state_b.root_log_probs, atol=1e-5)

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
    ), *[
        wire.RecipeActionRoute(
            operation="use", command_ordinal=i, operands=[wire.RecipeActionOperand(role="source", value=Oneof(field="row", value=row))],
        ) for i, row in enumerate((8, 9), 1)
    ]])
    sections = (("context", 1), ("combat", 1), ("deck", 4), ("hand", 1), ("draw", 3), ("enemies", 1), ("parameters", 3))
    entities = _rows(0, 0, 1, 2, 3, 4, 5, 6, 7, 2, 3, 1, 2, 3)
    edges = tuple(wire.RecipeRelation(source=source, target=target, kind="parameter")
                  for source, target in ((2, 11), (5, 12), (2, 13), (6, 13)))
    frame = _decode(entities, routes, *edges, sections=sections)
    item = model.prepare_decision(frame)
    target = RecipeTargets((13,), frame.entities, (13,))
    step = RecipeStep(frame, 0, target, prepared=item, after=frame)
    state = _decide(model, item)
    # Combat hides deck(2,3,4) (5 stays as operand) and folded single-parent parameters(11,12);
    # live piles hand(6), draw(7,8,9), enemy(10), shared parameter(13) stay visible -> 9 tokens + 2 header = 11.
    assert item.scene.retained == (0, 1, 5, 6, 7, 8, 9, 10, 13)
    assert state.context_tokens.shape == (11, 8)
    assert tuple(state.command_ordinals) == (0, 1, 2)
    work, = model.training_memory_work((step,), include_policy=(True,), include_difference=(True,))
    assert (work.scene_rows, work.successor_rows, work.public_rows) == (11, 13, 10)
    probability, difference, entropy, _ = model.training_batch_losses([((step,), (0,), (True,), True)])
    assert probability[0] is not None and probability[0].item() == pytest.approx(_action_logp(model, state, 0).item())
    assert entropy[0] is not None and entropy[0].item() >= 0.0
    assert difference[0] is not None and bool(torch.isfinite(difference[0]).item()) and difference[0].item() > 0.0

    outside_combat = _decode(entities, routes, *edges, sections=(("context", 2), *sections[2:]))
    outside = _decide(model, outside_combat)
    # Outside combat retains deck(2,3,4,5) and folds single-parent parameters(11,12) -> 12 tokens + 2 header = 14.
    assert outside.prepared.scene.retained == (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 13)
    assert outside.context_tokens.shape == (14, 8)
    assert outside.prepared.scene.row_position(5) == 5


@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
def test_recipe_policy_trains_entity_roles_relations_and_only_evidenced_next_rows(precision: str) -> None:
    torch.manual_seed(42)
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
    step = RecipeStep(frame, 0, targets, after=after_frame)
    reversed_step = RecipeStep(frame, 1, targets, after=after_frame)

    def loss() -> torch.Tensor:
        _, [difference], _, _ = model.training_batch_losses([((step,), (0,), (False,), True)])
        assert difference is not None
        return difference

    actual_loss, detached = _value_and_grads(model, loss)
    _, [reversed_loss], _, _ = model.training_batch_losses([((reversed_step,), (0,), (False,), True)])
    assert bool(torch.isfinite(actual_loss).item()) and actual_loss.item() > 0.0
    assert reversed_loss is not None and bool(torch.isfinite(reversed_loss).item())
    assert actual_loss.item() != pytest.approx(reversed_loss.item(), abs=1e-5)
    detached_entities = _np(detached["entities.embedding.weight"])
    assert np.any(detached_entities[:3])
    np.testing.assert_array_equal(detached_entities[6:], 0)
    assert torch.linalg.vector_norm(detached["scene_summary"]).item() > 0
    assert torch.linalg.vector_norm(detached["successor_out.weight"]).item() > 0
    for block_idx in range(len(model.scene.blocks)):
        assert torch.linalg.vector_norm(detached[f"scene.blocks.{block_idx}.feed_forward_in.weight"]).item() > 0

    _, policy_grad = _value_and_grads(model, lambda: -_action_logp(model, _decide(model, frame), 0))
    for table in ("operation_embeddings", "role_embeddings", "category_embeddings"):
        assert np.any(_np(policy_grad[f"{table}.weight"])), table
    assert np.any(_np(policy_grad["scene_encoder.relation_embeddings.weight"]))
    assert np.any(_np(policy_grad["scalar_weight"]))
    assert torch.linalg.vector_norm(policy_grad["scene_summary"]).item() > 0
    assert torch.linalg.vector_norm(policy_grad["action_scorer_in.weight"]).item() > 0


@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
def test_causal_recipe_training_matches_frozen_sampling_and_updates_shared_parameters(precision: str) -> None:
    from torch.optim import SGD

    from autospire.training._support import memory_active
    from autospire.training.rloo import RLOOOptions, Rollout, train_rloo

    torch.manual_seed(62)

    model = RecipePolicy(8, 16, operations=("rest", "move"), roles=("from",), compute_dtype=precision,
                         heads=2, schedule="AB | C", history_layers=2, history_slots=2)
    frame = _decode(_rows(0, 1, 2), wire.RecipeRouteDomain(actions=[
        wire.RecipeActionRoute(operation="rest"),
        wire.RecipeActionRoute(operation="move", command_ordinal=1, operands=[
            wire.RecipeActionOperand(role="from", value=Oneof(field="row", value=2))]),
    ]))
    prepared = model.prepare_decision(frame)
    after_frame = _decode(_rows(5, 6, 7), wire.RecipeRouteDomain(actions=[wire.RecipeActionRoute(operation="rest")]))
    targets = RecipeTargets((0,), after_frame.entities, (1,), (2,))
    steps = tuple(RecipeStep(frame, ordinal, targets, prepared, after=after_frame) for ordinal in (1, 0))
    zero = _decide(model, prepared)
    cache = _advance_history(model, None, steps[0])
    with_history = _decide(model, prepared, cache)
    observed = tuple(_action_logp(model, state, step.command_ordinal).item()
                     for state, step in zip((zero, with_history), steps, strict=True))
    assert not np.allclose(zero.root_log_probs.tolist(), with_history.root_log_probs.tolist())
    # A different observed successor first affects the following decision.
    altered_frame = _decode(_rows(4, 6, 7), wire.RecipeRouteDomain(actions=[wire.RecipeActionRoute(operation="rest")]))
    altered_step = RecipeStep(frame, 1, RecipeTargets((0,), altered_frame.entities, (0,), (2,)),
                              prepared, after=altered_frame)
    alternative = _advance_history(model, None, altered_step)
    assert not np.allclose(cache.latest.tolist(), alternative.latest.tolist())
    readouts = model.training_history_readouts(((steps, 2),))[0]
    np.testing.assert_allclose(readouts[1].tolist(), cache.latest.tolist(), atol=3e-6)

    scores, differences, _ = _training_losses(model, steps, positions=(0, 1), include_policy=(True, True),
                                              include_difference=True)
    assert [value.item() for value in scores if value is not None] == pytest.approx(observed, abs=1e-4)
    assert differences[0] is not None and differences[1] is not None
    assert bool(torch.isfinite(differences[0]).item()) and differences[0].item() > 0.0
    assert bool(torch.isfinite(differences[1]).item()) and differences[1].item() > 0.0
    assert differences[0].item() != pytest.approx(differences[1].item(), abs=1e-5)

    batch_history = model.advance_histories((None, cache, cache), (steps[:1], (), steps[1:]))
    assert batch_history[0] is not None and batch_history[1] is cache and batch_history[2] is not None
    np.testing.assert_allclose(batch_history[0].latest.tolist(), cache.latest.tolist(), atol=3e-6)
    np.testing.assert_allclose(batch_history[2].latest.tolist(), readouts[2].tolist(), atol=3e-6)
    first_block = model.scene.blocks[0]
    before = first_block.feed_forward_in.weight.detach().clone()
    group = (Rollout(steps, 1, observed), Rollout(steps[:1], 0, observed[:1]))
    optimizer = SGD(model.parameters(), lr=0.01)
    budget_bytes = memory_active() + (128 << 20)
    metrics = train_rloo(model, optimizer, (group,), options=RLOOOptions(difference_weight=1.0), debug_validation=True,
                         training_memory_budget_bytes=budget_bytes)
    assert metrics.did_update and metrics.difference_decision_count == 3
    assert metrics.policy_loss == pytest.approx(-observed[1] / 3, abs=1e-4)
    assert metrics.estimated_peak_active_bytes is not None and metrics.estimated_peak_active_bytes <= budget_bytes
    assert metrics.device_batch_count == 1 and metrics.max_episode_batch_width == 2
    assert metrics.max_behavior_log_probability_error is not None and metrics.max_behavior_log_probability_error < 1e-4
    assert not torch.equal(before, first_block.feed_forward_in.weight)


@pytest.mark.parametrize(("history_width", "history_heads", "precision", "embedding_precision"), [
    (6, 2, "bfloat16", "float32"),
    (24, 3, "float32", "bfloat16"),
    (32, 4, "bfloat16", "float32"),
])
def test_configured_recipe_model_keeps_online_and_training_readouts_aligned(
    history_width: int, history_heads: int, precision: str, embedding_precision: str,
) -> None:
    from autospire.config import ModelConfig
    from autospire.critic_inputs import CriticDrawOrder
    from autospire.torch_model.recipe_runtime import recipe_policy

    torch.manual_seed(62)
    config = ModelConfig.from_json({
        "width": 16, "heads": 2, "historySlots": 2, "historyLayers": 2, "sceneLayers": "AB | C", "feedForwardWidth": 30,
        "precision": precision, "embeddingWidth": 12,
        "embeddingPrecision": embedding_precision,
        "historyWidth": history_width, "historyHeads": history_heads,
        "critic": {"layers": 2, "readoutHiddenWidth": 13, "readoutLayers": 2},
    })
    model = recipe_policy(8, config, critic_move_count=3)
    assert model.entities.embedding.weight.shape == (8, 12)
    assert isinstance(model.scene.final_norm, nn.RMSNorm)
    first_scene_block = model.scene.blocks[0]
    assert first_scene_block.feed_forward_in.weight.shape == (60, 16)
    assert model.history.pooling_attention.key_proj.weight.shape == (history_width, 16)
    assert model.history.pooling_attention.num_heads == history_heads
    assert model.history.readout is not None and model.history.readout.weight.shape == (16, history_width)
    assert model.critic is not None and isinstance(model.critic.definition_projection, nn.Linear)
    assert model.critic.definition_projection.weight.shape == (16, 12)
    assert model.critic.transformer is not None
    for layer in model.critic.transformer.blocks:
        assert layer.feed_forward_in.weight.shape == first_scene_block.feed_forward_in.weight.shape
        assert layer.self_attention.num_heads == first_scene_block.self_attention.num_heads
        assert layer.feed_forward_in.weight is not first_scene_block.feed_forward_in.weight

    frame = _decode(_rows(0, 1, 2), wire.RecipeRouteDomain(actions=[
        wire.RecipeActionRoute(operation="leave_room"),
        wire.RecipeActionRoute(operation="play_card", command_ordinal=1, operands=[
            wire.RecipeActionOperand(role="source", value=Oneof(field="row", value=2)),
        ]),
    ]))
    after_frame = _decode(_rows(5, 6, 7), wire.RecipeRouteDomain(actions=[wire.RecipeActionRoute(operation="leave_room")]))
    targets = RecipeTargets((0,), after_frame.entities, (1,), (2,))
    prepared = model.prepare_decision(frame)
    initial = _decide(model, prepared)
    samples = _sample_roots(model, [initial] * 16, range(16))
    first = next(sample for sample in samples if sample.command_ordinal == 1)
    first_step = RecipeStep(frame, first.command_ordinal, targets, prepared, after=after_frame)
    history = _advance_history(model, None, first_step)
    assert history.latest.shape == (2, 16)
    continued = _decide(model, prepared, history)
    second, = _sample_roots(model, (continued,), (42,))
    steps = (first_step, RecipeStep(frame, second.command_ordinal, targets, prepared, after=after_frame))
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
    assert successor[0] is not None and bool(torch.isfinite(successor[0]).item()) and successor[0].item() > 0.0
    assert successor[1] is not None and bool(torch.isfinite(successor[1]).item()) and successor[1].item() > 0.0

    private = CriticInputs(frame.revision, CriticDrawOrder(np.array([3], dtype=np.uint32),
                           np.array([0], dtype=np.uint32)), np.array([4], dtype=np.uint32), None, None, None)

    def loss() -> torch.Tensor:
        history_rows = model.training_history_readouts(((steps, 1),))[0]
        records = model.training_batch_losses(
            ((steps, (0, 1), (True, True), True),), readout_rows=list(history_rows), critic_inputs=(private, private),
        )
        assert records.critic_logits is not None
        return records.critic_logits.sum() + records.log_probs.sum() + records.differences.sum()

    value, flattened = _value_and_grads(model, loss)
    assert bool(torch.isfinite(value).item())
    for name in ("entities.projection.weight", "history.pooling_attention.key_proj.weight",
                 "history.readout.weight", "scene_summary", "scene.blocks.1.feed_forward_in.weight",
                 "critic.definition_projection.weight", "critic.readout.weight"):
        assert bool(torch.any(flattened[name] != 0).item()), name


def test_native_preview_operand_distinguishes_otherwise_identical_targets() -> None:
    torch.manual_seed(734)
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
    original = _advance_history(model, None, RecipeStep(first, 0, targets, after=first))
    matched = _advance_history(model, None, RecipeStep(second, 1, targets, after=second))
    np.testing.assert_allclose(original.latest.tolist(), matched.latest.tolist(), atol=1e-6)


@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
def test_map_travel_scores_use_native_ordinals_and_branch_keys(precision: str) -> None:
    torch.manual_seed(655)
    model = RecipePolicy(8, 8, operations=("travel",), roles=("map_node", "row", "col"),
                         relation_kinds=("map_child",), compute_dtype=precision)

    def frame(ids: tuple[int, ...], destinations: Sequence[tuple[int, int, int]]) -> DecisionRecipes:
        routes = wire.RecipeRouteDomain(actions=[
            wire.RecipeActionRoute(operation="travel", command_ordinal=ordinal, operands=[
                wire.RecipeActionOperand(role="map_node", value=Oneof(field="row", value=node)),
                wire.RecipeActionOperand(role="row", value=Oneof(field="scalar", value=floor)),
                wire.RecipeActionOperand(role="col", value=Oneof(field="scalar", value=col)),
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
    assert torch.equal(state.entity_keys[left], state.entity_keys[right])
    assert not torch.allclose(state.root_log_probs[0], state.root_log_probs[2], atol=1e-6)
    # Changing node 8 (a 2-hop descendant of node 3) propagates upward through map_up into node 3.
    assert not torch.equal(state.entity_keys[left], changed_state.entity_keys[left])
    assert torch.equal(state.entity_keys[jump], changed_state.entity_keys[jump])

    reversed_state = _decide(model, frame((0, 1, 2, 3, 3, 3, 4, 4, 5, 5), destinations[::-1]))
    np.testing.assert_allclose(state.root_log_probs.tolist(), reversed_state.root_log_probs.tolist()[::-1], atol=1e-6)
    requests = [((RecipeStep(original, i, RecipeTargets((), original.entities, ()), after=original),),
                 (0,), (True,), False)
                for i in range(len(destinations))]
    scores = model.training_batch_losses(requests).log_probs
    np.testing.assert_allclose(scores.tolist(), state.root_log_probs.tolist(), atol=1e-6)

    def objective() -> torch.Tensor:
        [score], _, _, _ = model.training_batch_losses(requests[:1])
        assert score is not None
        return -score

    loss, grads = _value_and_grads(model, objective)
    assert bool(torch.isfinite(loss).item())
    assert bool(torch.any(grads["scene_encoder.map_up.weight"] != 0).item())
    assert bool(torch.any(grads["scene_encoder.map_down.weight"] != 0).item())


@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
def test_combat_folds_nested_details_and_excludes_preview_values_from_state(precision: str) -> None:
    torch.manual_seed(912)
    model = RecipePolicy(8, 8, operations=("use",), roles=("source", "target", "target_preview"),
                         relation_kinds=("boss", "orb", "power", "parameter", "preview_target", "pet"),
                         compute_dtype=precision)
    routes = wire.RecipeRouteDomain(actions=[
        wire.RecipeActionRoute(operation="use", command_ordinal=ordinal, operands=[
            wire.RecipeActionOperand(role=role, value=Oneof(field="row", value=row))
            for role, row in (("source", 3), ("target", target), ("target_preview", preview))
        ])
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
    assert not torch.allclose(first.entity_keys[encoding.input_position(5)],
                              changed_detail.entity_keys[encoding.input_position(5)])
    assert torch.equal(first.entity_keys[encoding.input_position(6)],
                       changed_detail.entity_keys[encoding.input_position(6)])
    assert torch.equal(first.context_tokens, changed_preview.context_tokens)
    assert not torch.allclose(first.root_log_probs, changed_preview.root_log_probs)
    target_rows = RecipeTargets((5, 6), first.prepared.decision.entities, (5, 6))
    left_step = RecipeStep(first.prepared.decision, 0, target_rows, first.prepared, after=first.prepared.decision)
    right_step = RecipeStep(changed_preview.prepared.decision, 0, target_rows, changed_preview.prepared,
                            after=first.prepared.decision)
    _, [left_diff], _, _ = model.training_batch_losses([((left_step,), (0,), (False,), True)])
    _, [right_diff], _, _ = model.training_batch_losses([((right_step,), (0,), (False,), True)])
    assert left_diff is not None and right_diff is not None
    assert left_diff.item() == pytest.approx(right_diff.item(), abs=1e-6)
    native = first.prepared.scene
    decision = first.prepared.decision
    assert decision.routes is not None
    dense_encoding = SceneEncoding(
        native.row_count, None, native.retained, native.folds, native.relations,
        native.owner_tags, native.map_edges, native.map_hops,
    )
    dense = _decide(model, model.prepare_decision(decision, layout=native, encoding=dense_encoding))
    assert torch.allclose(first.context_tokens, dense.context_tokens, atol=1e-6)
    assert torch.allclose(first.root_log_probs, dense.root_log_probs, atol=1e-6)


@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
def test_successor_ema_filters_visible_rows_unit_normalizes_and_detaches_target_side(precision: str) -> None:
    from autospire.torch_model.recipe_policy import _unit_rms_norm

    torch.manual_seed(563)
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
    step = RecipeStep(before, 0, target, after=after)
    assert step.visible_before_rows == (1, 2)
    assert step.visible_target_rows == (1, 2)
    model.scene_ema_parameters()
    original = _successor_targets(model, (step,))[0]
    assert original.shape == (2, 8)
    rms = torch.sqrt(torch.mean(original * original, dim=-1))
    np.testing.assert_allclose(_np(rms), np.ones(original.shape[0]), atol=1e-5)
    work, = model.training_memory_work((step,), include_policy=(False,), include_difference=(True,))
    assert (work.teacher_rows, work.successor_readout_rows) == (3, 2)
    assert step.target_encoding is not None and step.target_encoding.input_rows == (1, 2, 3)
    native = scene_layout(after)
    dense = SceneEncoding(native.row_count, None, native.retained, native.folds, native.relations, native.owner_tags)
    full, = _encode_scene_tokens(model, (dense,), _encode_entities(model, after.entities))
    positions = tuple(native.row_position(row) for row in step.visible_target_rows)
    expected_targets = _unit_rms_norm(full[torch.tensor(positions, dtype=torch.long, device=full.device)].float())
    assert torch.allclose(original, expected_targets, atol=1e-6)

    def objective() -> torch.Tensor:
        _, losses, _, _ = model.training_batch_losses([((step,), (0,), (False,), True)])
        assert losses[0] is not None
        return losses[0]

    loss, gradients = _value_and_grads(model, objective)
    assert bool(torch.isfinite(loss).item())
    weights = gradients["entities.embedding.weight"]
    # Before scene uses tokens {0, 1, 2, 4} (deck row 3 is hidden); target rows {5, 7} are detached.
    assert bool(torch.any(weights[2] != 0).item())
    assert bool(torch.all(weights[5:] == 0).item())
    assert not any("_scene_teacher" in name for name, _ in model.named_parameters())
    snapshot = model.scene_ema_parameters()
    with torch.no_grad():
        model.entities.embedding.weight.add_(0.25)
    assert torch.equal(original, _successor_targets(model, (step,))[0])
    model.advance_scene_ema(0.5)
    expected = snapshot["entities.embedding.weight"] + 0.125
    np.testing.assert_allclose(model.scene_ema_parameters()["entities.embedding.weight"].tolist(),
                               expected.tolist(), atol=1e-6)
    assert not torch.allclose(original, _successor_targets(model, (step,))[0])
    model.load_scene_ema_parameters(snapshot)
    assert torch.equal(original, _successor_targets(model, (step,))[0])


def test_noncombat_teacher_only_embeds_readout_rows_and_direct_relation_inputs() -> None:
    from autospire.torch_model.recipe_policy import _unit_rms_norm

    model = RecipePolicy(8, 8, operations=("end_turn",), roles=(), relation_kinds=("link",))
    legal = wire.RecipeRouteDomain(actions=[wire.RecipeActionRoute(operation="end_turn")])
    before = _decode(_rows(1, 2), legal)
    after = _decode(_rows(1, 2, 3, 4), legal, wire.RecipeRelation(source=0, target=1, kind="link"),
                    wire.RecipeRelation(source=1, target=2, kind="link"))
    target = RecipeTargets((0, 1), after.entities, (0, 0))
    step = RecipeStep(before, 0, target, after=after)
    assert step.target_encoding is not None and step.target_encoding.input_rows == (0, 1)
    assert step.target_encoding.message_count == 2
    target_values, = _successor_targets(model, (step,))
    full, = _encode_scene_tokens(model, (scene_layout(after).actor_encoding(),), _encode_entities(model, after.entities))
    expected = _unit_rms_norm(full[0].expand(2, 8).float())
    assert torch.allclose(target_values, expected, atol=1e-6)


def test_single_step_selections_use_the_action_head_history_and_successor() -> None:
    torch.manual_seed(123)
    model = RecipePolicy(8, 16, operations=("SELECT_ONE", "FINISH_SELECTION", "CANCEL"), roles=("target",), schedule="AB | C")
    routes = wire.RecipeRouteDomain(actions=[
        wire.RecipeActionRoute(operation="SELECT_ONE", command_ordinal=ordinal, operands=[
            wire.RecipeActionOperand(role="target", value=Oneof(field="row", value=ordinal)),
        ]) for ordinal in (0, 1)
    ] + [
        wire.RecipeActionRoute(operation="FINISH_SELECTION", command_ordinal=2),
        wire.RecipeActionRoute(operation="CANCEL", command_ordinal=3),
    ])
    frame = _decode(_rows(1, 2, 3), routes)
    after_frame = _decode(_rows(4, 5, 6), routes)
    prepared = model.prepare_decision(frame)
    state = _decide(model, prepared)
    targets = RecipeTargets((0, 2), after_frame.entities, (0, 2))
    steps = [RecipeStep(frame, ordinal, targets, prepared, after=after_frame) for ordinal in state.command_ordinals]
    assert len(steps) == 4
    requests = [((step,), (0,), (True,), True) for step in steps]
    losses = model.training_batch_losses(requests)
    torch.testing.assert_close(losses.log_probs, state.root_log_probs)
    entropy = -torch.sum(state.root_log_probs.exp() * state.root_log_probs)
    torch.testing.assert_close(losses.entropies, entropy.expand(4))
    assert torch.isfinite(losses.differences).all() and (losses.differences > 0).all()
    vectors = model._settled_vectors(steps)
    for i, j in ((0, 1), (2, 3)):
        assert losses.differences[i].item() != pytest.approx(losses.differences[j].item(), abs=1e-6)
        assert not torch.allclose(vectors[i], vectors[j])
    with pytest.raises(RecipeError, match="outside the decision routes"):
        model.action_logp_and_entropy(state, 4)


def test_bf16_frozen_batches_match_single_scores_across_reordered_boundaries() -> None:
    torch.manual_seed(43)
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
    actor = _sample_roots(model, states, list(range(32)))
    reversed_states = model.decisions(prepared[::-1], [None] * 32)[::-1]
    single = [_decide(model, frame) for frame in frames]
    for i, sample in enumerate(actor):
        reference = _action_logp(model, single[i % 2], sample.command_ordinal)
        reordered = _action_logp(model, reversed_states[i], sample.command_ordinal)
        assert sample.logp.item() == pytest.approx(reference.item(), abs=0.005)
        assert reordered.item() == pytest.approx(reference.item(), abs=0.005)
    metrics = model.scene_compile_metrics()
    assert metrics["online_input_buckets"] == {"rows=3072,segments=32": 2, "rows=128,segments=1": 2}


@pytest.mark.parametrize(("choice", "in_combat", "audit_tie"), [
    (False, False, False),
    (True, False, False),
    (True, True, False),
    (True, False, True),
])
def test_policy_updates_non_expert_parameters_with_clipping_and_audit_tie(
    choice: bool, in_combat: bool, audit_tie: bool,
) -> None:
    from torch.optim import AdamW

    from autospire.config import CriticConfig
    from autospire.training._support import memory_active
    from autospire.training.critic_credit import CriticCreditStep
    from autospire.training.rloo import RLOOOptions, Rollout, train_rloo

    torch.manual_seed(236)
    model = RecipePolicy(8, 8, operations=("end", "use"), roles=(), critic=CriticConfig(layers=1))
    routes = wire.RecipeRouteDomain(actions=[wire.RecipeActionRoute(operation="end")])
    if choice:
        routes.actions.append(wire.RecipeActionRoute(operation="use", command_ordinal=1))
    frame = _decode(_rows(1, 2, 3), routes)
    targets = RecipeTargets((0,), frame.entities, (1,), (2,)) if choice else RecipeTargets((), frame.entities, ())
    step = RecipeStep(frame, 0, targets, after=frame)
    steps = (step, step) if choice else (step,)
    private = CriticInputs(frame.revision, None, None, None, None, None)
    behavior = (-1.0,) * len(steps)
    if audit_tie:
        scores, _, _ = _training_losses(model, steps, positions=tuple(range(len(steps))),
                                        include_policy=(True,) * len(steps), include_difference=False)
        behavior = tuple(score.item() for score in scores if score is not None)
    episodes = tuple(Rollout(
        steps, reward, behavior, critic_inputs=(private,) * len(steps),
        critic_credit=(CriticCreditStep(0.0, in_combat, int(in_combat)),) * len(steps),
    ) for reward in ((0.7, 0.7) if audit_tie else (0.7, 0.3)))
    options = RLOOOptions(difference_weight=0.0 if audit_tie else 0.5, critic_value_weight=0.5,
                          max_grad_norm=0.00001, critic_max_grad_norm=0.04)

    optimizer = AdamW(model.parameters(), lr=0.01, weight_decay=0.1)
    # Seed momentum on every parameter without altering model weights so omitted branches still receive an update.
    before = {name: param.detach().clone() for name, param in model.named_parameters() if param.requires_grad}
    for param in model.parameters():
        if param.requires_grad:
            param.grad = torch.ones_like(param)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.requires_grad:
                param.copy_(before[name])

    metrics = train_rloo(
        model, optimizer, (episodes,), options=options, debug_validation=audit_tie,
        training_memory_budget_bytes=memory_active() + (128 << 20),
    )
    assert metrics.did_update
    assert options.max_grad_norm is not None
    assert metrics.actor_gradient_norm is not None and metrics.actor_gradient_norm > options.max_grad_norm
    assert metrics.critic_gradient_norm is not None and metrics.critic_gradient_norm > options.critic_max_grad_norm
    assert metrics.actor_gradient_clip_scale == pytest.approx(options.max_grad_norm / metrics.actor_gradient_norm)
    assert metrics.critic_gradient_clip_scale == pytest.approx(options.critic_max_grad_norm / metrics.critic_gradient_norm)
    if audit_tie:
        assert metrics.policy_objective_decision_count == 0
        assert metrics.max_behavior_log_probability_error is not None
    # Non-expert parameters (including omitted policy/successor branches) receive zero-filled AdamW updates.
    for name, param in model.named_parameters():
        if param.requires_grad and param.numel() > 0:
            assert not torch.equal(before[name], param), name


@pytest.mark.parametrize("include_changes", [False, True])
def test_settled_history_batch_matches_single_step_pooling_through_prefix_vjp(include_changes: bool) -> None:
    torch.manual_seed(735)
    model = RecipePolicy(8, 16, operations=("end", "cancel", "select_one"), roles=("target",),
                         compute_dtype=torch.bfloat16, heads=2, history_slots=2, history_layers=2)
    routes = wire.RecipeRouteDomain(actions=[
        wire.RecipeActionRoute(operation="end"),
        wire.RecipeActionRoute(operation="cancel", command_ordinal=1),
        wire.RecipeActionRoute(operation="select_one", command_ordinal=2, operands=[
            wire.RecipeActionOperand(role="target", value=Oneof(field="row", value=1)),
        ]),
    ])
    before = _decode(_rows(1, 2, 3), routes)
    after = _decode(_rows(4, 2, 5, 6), routes)
    empty = RecipeTargets((), before.entities, ())
    quiet = RecipeStep(before, 0, empty, after=before)
    cancel = RecipeStep(before, 1, empty, after=before)
    picked = RecipeStep(before, 2, empty, after=before)
    changed = RecipeStep(before, 2, RecipeTargets((0,), after.entities, (0,), (2,)), after=after)
    evidence_only = RecipeStep(before, 0, RecipeTargets((0,), after.entities, (0,), (2,)), after=after)
    first = (quiet, changed, cancel, evidence_only) if include_changes else (quiet, picked, cancel, quiet)
    episodes = ((first, 4), ((), 0), ((picked, changed if include_changes else quiet), 2))

    def readouts(*, batched: bool) -> list[torch.Tensor]:
        if batched:
            return model.training_history_readouts(episodes)
        return [
            model.history.read_packed((torch.cat([model._settled_vectors((step,)) for step in steps], dim=0),))[0]
            if length else model.history.empty_history(torch.float32, device=model.device)[None]
            for steps, length in episodes
        ]

    for actual, expected in zip(readouts(batched=True), readouts(batched=False), strict=True):
        assert actual.dtype == expected.dtype == torch.float32
        np.testing.assert_allclose(actual.tolist(), expected.tolist(), atol=3e-6, rtol=3e-6)

    def objective(*, batched: bool) -> torch.Tensor:
        long, _, short = readouts(batched=batched)
        return torch.square(long[-1]).sum() + torch.sum(short[-1])

    _, batch_grads = _value_and_grads(model, lambda: objective(batched=True))
    _, single_grads = _value_and_grads(model, lambda: objective(batched=False))
    for name, actual in batch_grads.items():
        actual_arr, expected_arr = _np(actual), _np(single_grads[name])
        if name == "entities.embedding.weight":
            # F.embedding_bag computes bfloat16 weight gradients per call: one batched call rounds once vs per step.
            tol = 8e-6 + np.max(np.abs(expected_arr)) * 2**-8
            np.testing.assert_allclose(actual_arr, expected_arr, atol=tol, rtol=5e-3, err_msg=name)
            assert np.linalg.norm(actual_arr - expected_arr) <= 5e-3 * np.linalg.norm(expected_arr) + 1e-5, name
        else:
            np.testing.assert_allclose(actual_arr, expected_arr, atol=8e-6, rtol=5e-5, err_msg=name)


@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
def test_joint_recipe_gradients_match_single_steps_with_settled_history(precision: str) -> None:
    torch.manual_seed(42)
    model = RecipePolicy(8, 16, operations=("end", "use", "wait"), roles=("source", "target", "amount", "mode"),
                         categories=("normal",), compute_dtype=precision, heads=2, schedule="AB | C")
    source = wire.RecipeActionOperand(role="source", value=Oneof(field="row", value=1))
    routes = wire.RecipeRouteDomain(actions=[
        wire.RecipeActionRoute(operation="end"), wire.RecipeActionRoute(operation="use", command_ordinal=1, operands=[
            source, source,
            wire.RecipeActionOperand(role="target", value=Oneof(field="row", value=2)),
            wire.RecipeActionOperand(role="amount", value=Oneof(field="scalar", value=-2)),
            wire.RecipeActionOperand(role="mode", value=Oneof(field="category", value="normal")),
        ]),
    ])
    frames = [_decode(_rows(*(1 + i % 7 for i in range(count))), routes) for count in (11, 12)]
    pending = _decode(_rows(3, 4), wire.RecipeRouteDomain(actions=[
        wire.RecipeActionRoute(operation="use", operands=[source]),
        wire.RecipeActionRoute(operation="end", command_ordinal=1),
    ]))
    forced = _decode(_rows(5), wire.RecipeRouteDomain(actions=[wire.RecipeActionRoute(operation="wait")]))
    prepared = [model.prepare_decision(frame) for frame in (*frames, pending, forced)]
    steps = (
        RecipeStep(frames[0], 1, RecipeTargets((0,), frames[0].entities, (1,)), prepared[0], after=frames[0]),
        RecipeStep(frames[1], 1, RecipeTargets((0,), frames[1].entities, (1,)), prepared[1], after=frames[1]),
        RecipeStep(frames[0], 0, RecipeTargets((0,), frames[0].entities, (1,)), prepared[0], after=frames[0]),
        RecipeStep(pending, 1, RecipeTargets((0,), pending.entities, (1,)), prepared[2], after=pending),
        RecipeStep(forced, 0, RecipeTargets((0,), forced.entities, (0,)), prepared[3], after=forced),
    )
    positions = tuple(range(len(steps)))
    # The first pass and the action-conditioned tail have independently padded capacities.
    work = model.training_memory_work(steps, include_policy=(True,) * len(steps),
                                      include_difference=(True,) * len(steps))
    assert [(item.scene_rows, item.successor_rows) for item in work] == [
        (13, 19), (14, 20), (13, 14), (4, 5), (3, 4),
    ]
    readout = model.training_history_readouts(((steps, positions[-1]),))[0].detach()

    def terms(rows: torch.Tensor, *, batched: bool) -> list[tuple[torch.Tensor | None, torch.Tensor | None]]:
        if batched:
            policy, difference, _, _ = model.training_batch_losses(
                ((steps, positions, (True,) * len(steps), True),), readout_rows=list(rows),
            )
            return list(zip(policy, difference, strict=True))
        result = []
        for position in positions:
            policy, difference, _, _ = model.training_batch_losses(
                ((steps, (position,), (True,), True),), readout_rows=[rows[position]],
            )
            result.append((policy[0], difference[0]))
        return result

    def evaluate(
        rows: torch.Tensor, *, batched: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor], torch.Tensor]:
        model.zero_grad(set_to_none=True)
        rows_leaf = rows.detach().clone().requires_grad_(True)
        components = []
        for probability, difference in terms(rows_leaf, batched=batched):
            assert probability is not None and difference is not None
            components.extend((-probability, difference))
        values = torch.stack(components)
        weights = torch.linspace(0.2, 1.0, len(components), device=values.device)
        total = torch.sum(values * weights)
        total.backward()
        param_grads = {
            name: (torch.zeros_like(param) if param.grad is None else param.grad.detach().clone())
            for name, param in model.named_parameters() if param.requires_grad
        }
        assert rows_leaf.grad is not None
        rows_grad = rows_leaf.grad.detach().clone()
        model.zero_grad(set_to_none=True)
        return total.detach(), values.detach(), param_grads, rows_grad

    expected, expected_terms, expected_grads, expected_readout = evaluate(readout, batched=False)
    actual, actual_terms, actual_grads, actual_readout = evaluate(readout, batched=True)
    assert actual.item() == pytest.approx(expected.item(), abs=2e-3)
    np.testing.assert_allclose(actual_terms.tolist(), expected_terms.tolist(), atol=2e-3, rtol=0.015)
    for name, left in actual_grads.items():
        reference = _np(expected_grads[name])
        if precision == "bfloat16" and reference.size:
            # A batched projection rounds its full cotangent once. Separate passes
            # round before summing, so cancellation inherits the scale of the tensor.
            tolerance = 2e-3 + np.max(np.abs(reference)) * 2**-8
            np.testing.assert_allclose(_np(left), reference, atol=tolerance, rtol=0.015, err_msg=name)
            assert np.linalg.norm(_np(left) - reference) <= 0.015 * np.linalg.norm(reference) + 1e-5, name
        else:
            np.testing.assert_allclose(_np(left), reference, atol=1e-5, rtol=1e-4, err_msg=name)
    assert bool(torch.all(torch.linalg.vector_norm(expected_readout[1:], dim=(-2, -1)) > 0).item())
    np.testing.assert_allclose(actual_readout.tolist(), expected_readout.tolist(), atol=1e-3, rtol=0.015)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_recipe_scene_keeps_fp32_residuals_and_packed_weight_cotangents(dtype: torch.dtype) -> None:
    import torch.nn.functional as F

    from kernels.torch_scene_attention import PackedSceneAttention

    torch.manual_seed(57)
    model = RecipePolicy(8, 16, operations=("end_turn",), roles=(), heads=2, schedule="ABA | C", compute_dtype=dtype)
    lengths = (9, 3, 16)
    tokens = torch.randn((len(lengths), 16, 16), dtype=dtype)
    valid = torch.arange(tokens.shape[1])[None, :] < torch.tensor(lengths)[:, None]

    def rms(value: torch.Tensor, scale: torch.Tensor, epsilon: float) -> torch.Tensor:
        return value * torch.rsqrt(torch.mean(value * value, dim=-1, keepdim=True) + epsilon) * scale

    def project(value: torch.Tensor, layer: nn.Linear) -> torch.Tensor:
        return F.linear(value, layer.weight.to(dtype), layer.bias.to(dtype))

    with torch.no_grad():
        expected = tokens.float()
        for index in (0, 1, 0):
            block = model.scene.blocks[index]
            assert isinstance(block.self_norm, nn.RMSNorm)
            assert isinstance(block.feed_forward_norm, nn.RMSNorm)
            assert block.self_norm.eps is not None and block.feed_forward_norm.eps is not None
            norm = rms(expected, block.self_norm.weight, block.self_norm.eps).to(dtype)
            q, k, v = [
                (norm @ matrix.to(dtype).T).reshape(len(lengths), 16, 2, 8).transpose(1, 2)
                for matrix in block.self_attention.qkv_proj.weight.chunk(3)
            ]
            attended = F.scaled_dot_product_attention(q, k, v, attn_mask=valid[:, None, None, :], scale=8**-0.5)
            attended = torch.where(valid[:, :, None], attended.transpose(1, 2).reshape(tokens.shape), 0)
            expected = expected + attended @ block.self_attention.out_proj.weight.to(dtype).T
            norm = rms(expected, block.feed_forward_norm.weight, block.feed_forward_norm.eps).to(dtype)
            gate, value = project(norm, block.feed_forward_in).chunk(2, dim=-1)
            expected = expected + project(F.silu(gate) * value, block.feed_forward_out)

    packed_tokens = torch.cat([
        *(row[:length] for row, length in zip(tokens, lengths, strict=True)),
        torch.zeros((32 - sum(lengths), 16), dtype=dtype),
    ], dim=0).detach().requires_grad_(True)
    # Odd boundaries split SIMD tiles, and repeating the end leaves one unused segment.
    starts = (0, 9, 12, 28, 28)
    attention = PackedSceneAttention.for_layout(
        starts, head_width=8, dtype=dtype, device=packed_tokens.device,
    ).bind()
    model.zero_grad(set_to_none=True)
    actual = model.scene.packed(packed_tokens, attention, compute_dtype=dtype, normalize=False, layer_order=(0, 1, 0))
    cotangent = (torch.arange(32) < sum(lengths))[:, None].expand_as(actual).float()
    torch.sum(actual * cotangent).backward()

    assert packed_tokens.grad is not None
    token_gradient = packed_tokens.grad.detach()
    tolerance = 0.015 if dtype == torch.bfloat16 else 1e-5
    assert token_gradient.dtype == dtype
    assert torch.linalg.vector_norm(token_gradient[:sum(lengths)].float()).item() > 0
    assert actual.dtype == torch.float32
    for block in model.scene.blocks:
        weight_grad = block.self_attention.qkv_proj.weight.grad
        assert weight_grad is not None and weight_grad.dtype == torch.float32
        assert all(torch.linalg.vector_norm(grad).item() > 0 for grad in weight_grad.chunk(3))
    np.testing.assert_array_equal(_np(token_gradient[sum(lengths):].float()), 0)
    expected_rows = torch.cat([row[:length] for row, length in zip(expected, lengths, strict=True)], dim=0)
    np.testing.assert_allclose(_np(actual[:sum(lengths)]), _np(expected_rows), atol=tolerance, rtol=tolerance)


def test_frozen_cache_matches_uncached_decisions_and_refreshes_on_load_weights() -> None:
    torch.manual_seed(123)
    model = RecipePolicy(16, 16, operations=("play", "end"), roles=("source", "target"),
                         relation_kinds=("linked",), compute_dtype=torch.bfloat16, heads=2, schedule="AB | C")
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
        np.testing.assert_allclose(_np(left.root_log_probs), _np(right.root_log_probs), atol=1e-6)

    # Updating weights via load_weights must automatically refresh the frozen cache.
    updated = [(name, value.detach().clone() * 0.5) for name, value in model.state_dict().items()]
    model.load_weights(updated, strict=True)
    after_cached = model.decisions((prepared,), (None,))[0].root_log_probs
    model.disable_frozen_cache()
    after_uncached = model.decisions((prepared,), (None,))[0].root_log_probs
    np.testing.assert_allclose(_np(after_cached), _np(after_uncached), atol=1e-6)
    assert not np.allclose(_np(cached[0].root_log_probs), _np(after_cached))

    # Disabling frozen caches restores autograd flow through both attention and operation embeddings.
    model.enable_frozen_cache()
    model.disable_frozen_cache()
    _, grads = _value_and_grads(model, lambda: torch.sum(model.decisions((prepared,), (None,))[0].root_log_probs))
    assert bool(torch.any(grads["scene.blocks.0.self_attention.qkv_proj.weight"].chunk(3)[0] != 0).item())
    assert bool(torch.any(grads["operation_embeddings.weight"] != 0).item())


@pytest.mark.parametrize("schedule", ["AB | C", "AB | CD"])
def test_independent_successor_block_isolates_final_norm_from_difference_loss(schedule: str) -> None:
    torch.manual_seed(811)
    model = RecipePolicy(8, 16, operations=("move", "wait"), roles=("source",), heads=2, schedule=schedule)
    frame = _decode(_rows(0, 1, 2), wire.RecipeRouteDomain(actions=[
        wire.RecipeActionRoute(operation="wait"),
        wire.RecipeActionRoute(operation="move", command_ordinal=1, operands=[
            wire.RecipeActionOperand(role="source", value=Oneof(field="row", value=0)),
        ]),
    ]))
    after_frame = _decode(_rows(4, 5, 6), wire.RecipeRouteDomain(actions=[wire.RecipeActionRoute(operation="wait")]))
    step = RecipeStep(frame, 1, RecipeTargets((1,), after_frame.entities, (1,)), after=after_frame)

    def diff_only() -> torch.Tensor:
        _, [difference], _, _ = model.training_batch_losses([((step,), (0,), (False,), True)])
        assert difference is not None
        return difference

    loss, grads = _value_and_grads(model, diff_only)
    assert bool(torch.isfinite(loss).item())
    # scene.final_norm belongs exclusively to policy heads; difference loss must never touch it.
    assert bool(torch.all(grads["scene.final_norm.weight"] == 0).item())
    for index in range(len(model.successor_blocks)):
        query_grad = grads[f"successor_blocks.{index}.self_attention.qkv_proj.weight"].chunk(3)[0]
        assert bool(torch.any(query_grad != 0).item())
    assert bool(torch.any(grads["successor_norm.weight"] != 0).item())
    assert bool(torch.any(grads["successor_out.weight"] != 0).item())
    # Shared trunk blocks A and B still receive gradients through the successor input path.
    assert bool(torch.any(grads["scene.blocks.0.feed_forward_in.weight"] != 0).item())
    assert bool(torch.any(grads["scene.blocks.1.feed_forward_in.weight"] != 0).item())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA row gather required")
def test_repeated_cuda_rows_preserve_pcgrad_and_embedding_gradients() -> None:
    from autospire.torch_model.layers import select_rows
    from autospire.torch_model.recipe_policy import _embedding_rows, _PCGradSplit

    base = torch.arange(32, device="cuda", dtype=torch.float32).reshape(8, 4).requires_grad_()
    table = nn.Embedding(3, 4, device="cuda")
    rows = torch.tensor([2, 1, 2, 6, 5, 6], dtype=torch.int32, device="cuda")
    roles = torch.tensor([0, 1, 0, 2, 2, 2], dtype=torch.long, device="cuda")
    policy = torch.tensor([1., 2., 3., 4.], device="cuda")
    auxiliary = torch.tensor([-3., -4., -1., 2.], device="cuda")

    def evaluate(use_cuda_gather: bool) -> tuple[torch.Tensor, ...]:
        stats: list[torch.Tensor] = []
        split = _PCGradSplit.apply(base, 0.2, stats, ((4, True), (4, True)))
        assert isinstance(split, tuple)
        left, right, _ = split
        if use_cuda_gather:
            values = select_rows(left, rows) + _embedding_rows(table, roles)
            targets = select_rows(right, rows)
        else:
            values = left[rows] + table(roles)
            targets = right[rows]
        loss = (values * policy + targets * auxiliary).sum()
        gradients = torch.autograd.grad(loss, (base, table.weight))
        return loss, *gradients, torch.stack(stats)

    torch.testing.assert_close(evaluate(True), evaluate(False))


def test_critic_trunk_scale_preserves_forward_values_and_head_gradients() -> None:
    from autospire.torch_model.critic import hl_gauss_cross_entropy

    torch.manual_seed(20261218)
    model = RecipePolicy(8, 16, operations=("wait",), roles=(), heads=2, schedule="AB | C")
    frame = _decode(_rows(1, 2), wire.RecipeRouteDomain(actions=[wire.RecipeActionRoute(operation="wait")]))
    step = RecipeStep(frame, 0, RecipeTargets((), frame.entities, ()), after=frame)
    assert not step.has_choice
    requests = (((step,), (0,), (False,), False),)
    inputs = (CriticInputs(frame.revision, None, None, None, None, None),)
    rows = (model.history.empty_history(torch.float32),)
    frozen = model.training_critic_values(requests, readout_rows=rows, critic_inputs=inputs)
    assert not frozen.requires_grad

    forward = partial(model.training_batch_losses, requests, readout_rows=rows, critic_inputs=inputs)

    def objective(critic_trunk_grad_scale: float | None = None) -> torch.Tensor:
        losses = forward() if critic_trunk_grad_scale is None else forward(critic_trunk_grad_scale=critic_trunk_grad_scale)
        assert not len(losses.log_probs) and not len(losses.differences)
        assert losses.critic_logits is not None
        torch.testing.assert_close(losses.critic_logits, frozen)
        return hl_gauss_cross_entropy(losses.critic_logits, torch.tensor([0.2])).sum()

    _, full = _value_and_grads(model, lambda: objective(critic_trunk_grad_scale=1.0))
    _, half = _value_and_grads(model, objective)
    _, disabled = _value_and_grads(model, lambda: objective(critic_trunk_grad_scale=0.0))
    for name in ("scene_summary", "scene.final_norm.weight", "entities.embedding.weight",
                 "scene.blocks.0.feed_forward_in.weight", "scene.blocks.1.feed_forward_in.weight"):
        assert full[name].count_nonzero(), name
        torch.testing.assert_close(half[name], full[name] * 0.5, atol=1e-10, rtol=1e-5)
        assert disabled[name].count_nonzero() == 0, name
    assert full["critic.readout.weight"].count_nonzero()
    for name, gradient in full.items():
        if name.startswith("critic."):
            torch.testing.assert_close(half[name], gradient)
            torch.testing.assert_close(disabled[name], gradient)


def test_joint_pcgrad_excludes_critic_from_projection_and_reports_scaled_gradient() -> None:
    from autospire.torch_model.recipe_policy import _PCGradSplit, _ScaleGrad

    base = torch.tensor([[2., 3.]], requires_grad=True)
    stats, critic_stats = [], []
    policy, successor, critic = _PCGradSplit.apply(base, 0.2, stats, (), critic_stats)
    scaled = _ScaleGrad.apply(critic, 0.5)
    assert scaled.data_ptr() == base.data_ptr()
    torch.autograd.backward(
        (policy, successor, scaled),
        (torch.tensor([[5., 0.]]), torch.tensor([[-8., 8.]]), torch.tensor([[-10., 20.]])),
    )
    # PCGrad removes the conflicting x component and caps y at 1. The scaled
    # Critic gradient (-5, 10) then cancels policy x, without changing the cap.
    torch.testing.assert_close(base.grad, torch.tensor([[0., 11.]]))
    torch.testing.assert_close(critic_stats[0], torch.tensor([-25., 25., 125.]))
    assert stats[0][1] == 1 and stats[0][3].item() == pytest.approx(0.2)

    # A forced decision in its own batch still receives Critic supervision.
    base.grad = None
    _, successor, critic = _PCGradSplit.apply(base, 0.2, stats, (), critic_stats)
    (successor.sum() + _ScaleGrad.apply(critic, 0.5).sum()).backward()
    torch.testing.assert_close(base.grad, torch.full_like(base, 0.5))
    torch.testing.assert_close(critic_stats[1], torch.tensor([0., 0., 0.5]))


@pytest.mark.parametrize("scale", [1e-8, 1e-7, 1., 1e3])
def test_pcgrad_projection_and_telemetry_are_scale_invariant_for_active_groups(scale: float) -> None:
    from autospire.torch_model.recipe_policy import _PCGradSplit

    policy = torch.tensor([[3., 4.], [5., 0.], [10., 0.], [0., 0.], [3., 4.]]) * scale
    successor = torch.tensor([[-3., -4.], [-3., 4.], [1.5, 0.], [3., 4.], [0., 0.]]) * scale
    base = torch.zeros_like(policy, requires_grad=True)
    reports: list[torch.Tensor] = []
    branches = _PCGradSplit.apply(base, 0.2, reports, ((1, True),) * len(base))
    torch.autograd.backward(branches[:2], (policy, successor))

    # The antiparallel component vanishes. The oblique vector keeps only y, capped at 1.
    # The aligned vector is already below the cap. Compare in units of the input scale.
    assert base.grad is not None
    expected = torch.tensor([[3., 4.], [5., 1.], [11.5, 0.], [0., 0.], [3., 4.]])
    torch.testing.assert_close(base.grad / scale, expected, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(torch.stack(reports), torch.tensor([
        [-1., 1., 1., 0., 1.], [-0.6, 1., 1., 0.2, 1.], [1., 0., 0.15, 0.15, 1.],
        [0.] * 5, [0.] * 5,
    ]), rtol=1e-6, atol=1e-6)


def test_pcgrad_distinguishes_roundoff_from_orthogonal_signal_at_unequal_scales() -> None:
    from autospire.torch_model.recipe_policy import _PCGradSplit

    policy = torch.zeros(7, 256)
    policy[:, 0] = torch.tensor([3e-7, 1e-7, 3e-7, 3e-7, 3e-7, 1.5e-8, 1.5e-8])
    policy[4, 1] = 4e-7
    successor = torch.zeros_like(policy)
    successor[:, 0] = torch.tensor([-1.5, -0.3, -1.5, -1.5, -1.5000006, -1e-8, 1e-8])
    successor[2:4, 1] = torch.tensor([3e-8, 1.5e-6])
    successor[4, 1] = -1.9999996
    base = torch.zeros_like(policy, requires_grad=True)
    reports: list[torch.Tensor] = []
    branches = _PCGradSplit.apply(base, 0.2, reports, ((1, True),) * len(base))
    torch.autograd.backward(branches[:2], (policy, successor))

    # Resolve even a y component below one ULP of x. The reporting threshold
    # does not permit a weak opposing gradient to push against the policy.
    expected = policy.clone()
    expected[2:4, 1] = torch.tensor([3e-8, 6e-8])
    # For the oblique policy, keep both components of the capped (-4, 3) direction.
    expected[4, :2] += torch.tensor([-8e-8, 6e-8])
    expected[6, 0] *= 1.2
    torch.testing.assert_close(base.grad, expected, rtol=1e-6, atol=0.)
    stats = torch.stack(reports)
    torch.testing.assert_close(stats[:5, 3], torch.tensor([0., 0., 0.1, 0.2, 0.2]), rtol=1e-6, atol=0.)
    torch.testing.assert_close(stats[5:], torch.zeros(2, 5))


def test_pcgrad_split_projects_conflicting_gradients_caps_norm_and_emits_telemetry() -> None:
    from torch.optim import SGD

    from autospire.torch_model.recipe_policy import _PCGradSplit
    from autospire.training._support import memory_active
    from autospire.training.rloo import RLOOOptions, Rollout, train_rloo

    # Direct mathematical verification of Asymmetric PCGrad + Relative Gradient Norm Cap.
    base = torch.tensor([[1.0, 2.0, 3.0, 4.0]], requires_grad=True)
    g_pol = torch.tensor([[3.0, 4.0, 0.0, 0.0]])  # ||g_pol|| = 5.0
    # Conflicting g_aux with large magnitude (dot = -15 - 16 = -31 < 0, ||g_aux|| >> 5).
    g_aux = torch.tensor([[-5.0, -4.0, 6.0, 8.0]])
    stats_sink: list[torch.Tensor] = []
    split = _PCGradSplit.apply(base, 0.2, stats_sink)
    assert isinstance(split, tuple)
    (torch.sum(split[0] * g_pol) + torch.sum(split[1] * g_aux)).backward()
    assert base.grad is not None
    g_base = base.grad.detach()
    g_eff = g_base - g_pol
    # 1. Conflict removed: dot(g_eff, g_pol) >= 0.
    assert torch.sum(g_eff * g_pol).item() >= -1e-5
    # 2. Norm capped: ||g_eff|| <= cap * ||g_pol||.
    pol_norm = torch.linalg.vector_norm(g_pol).item()
    eff_norm = torch.linalg.vector_norm(g_eff).item()
    assert eff_norm == pytest.approx(0.2 * pol_norm, rel=1e-4)
    # 3. Telemetry recorded: [cos, conflict, raw_ratio, eff_ratio, count].
    assert len(stats_sink) == 1
    s_vals = _np(stats_sink[0])
    assert s_vals[0] < 0.0  # negative raw cosine
    assert s_vals[1] == pytest.approx(1.0)  # conflict occurred
    assert s_vals[2] > 2.0  # raw ratio > 2
    assert s_vals[3] == pytest.approx(0.2, rel=1e-4)  # effective ratio capped
    assert s_vals[4] == pytest.approx(1.0)  # active batch count

    # When g_pol == 0, trunk receives zero push from g_aux.
    base_zero = torch.tensor([[1.0, 2.0, 3.0, 4.0]], requires_grad=True)
    zero_sink: list[torch.Tensor] = []
    split_zero = _PCGradSplit.apply(base_zero, 0.2, zero_sink)
    assert isinstance(split_zero, tuple)
    torch.sum(split_zero[1] * g_aux).backward()
    assert base_zero.grad is not None
    assert bool(torch.all(base_zero.grad == 0).item())
    assert len(zero_sink) == 1 and _np(zero_sink[0])[4] == pytest.approx(0.0)

    # End-to-end RLOO update populates PCGrad telemetry and respects difference_grad_cap=0.
    torch.manual_seed(812)
    model = RecipePolicy(8, 16, operations=("wait", "move"), roles=(), heads=2, schedule="AB | C")
    frame = _decode(_rows(0, 1, 2), wire.RecipeRouteDomain(actions=[
        wire.RecipeActionRoute(operation="wait"),
        wire.RecipeActionRoute(operation="move", command_ordinal=1),
    ]))
    after_frame = _decode(_rows(4, 5, 6), wire.RecipeRouteDomain(actions=[wire.RecipeActionRoute(operation="wait")]))
    step0 = RecipeStep(frame, 0, RecipeTargets((1,), after_frame.entities, (1,)), after=after_frame)
    step1 = RecipeStep(frame, 1, RecipeTargets((1,), after_frame.entities, (1,)), after=after_frame)
    state = _decide(model, frame)
    lp0, lp1 = state.root_log_probs[0].item(), state.root_log_probs[1].item()
    group = (Rollout((step0,), 1.0, (lp0,)), Rollout((step1,), 0.0, (lp1,)))
    budget = memory_active() + (128 << 20)

    metrics = train_rloo(
        model, SGD(model.parameters(), lr=0.01), (group,),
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
        model, SGD(model.parameters(), lr=0.01), (group,),
        options=RLOOOptions(difference_weight=1.0, difference_grad_cap=0.0),
        training_memory_budget_bytes=budget,
    )
    assert disabled.did_update and disabled.difference_decision_count == 0
    assert disabled.difference_loss == 0.0
    assert disabled.difference_grad_cos is None
    ema_after = model.scene_ema_parameters()
    for key in ema_before:
        assert torch.equal(ema_before[key], ema_after[key]), key


def test_sample_roots_arrays_is_batch_width_invariant(monkeypatch: pytest.MonkeyPatch) -> None:
    import autospire.torch_model.recipe_policy as rp

    torch.manual_seed(909)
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
    keys = [100 + i for i in range(len(prepared))]
    batched_states = model.decisions(prepared, [None] * len(prepared))
    batched_idx, batched_lp = model.sample_roots_arrays(batched_states, keys)
    singles: list[RecipePolicyDecision] = []
    for i, (item, key) in enumerate(zip(prepared, keys, strict=True)):
        single_state = model.decisions((item,), (None,))
        singles.append(single_state[0])
        single_idx, single_lp = model.sample_roots_arrays(single_state, (key,))
        assert int(batched_idx[i].item()) == int(single_idx[0].item())
        assert float(batched_lp[i].item()) == pytest.approx(float(single_lp[0].item()), abs=1e-5)

    # Non-shared `_packed_log_probs` path across separately produced decisions must agree too.
    mixed_idx, mixed_lp = model.sample_roots_arrays(singles, keys)
    assert mixed_idx.tolist() == batched_idx.tolist()
    np.testing.assert_allclose(mixed_lp.tolist(), batched_lp.tolist(), atol=1e-5)

    # Dense sampling must respect nonzero starts and repeated segments.
    for i in (0, 1, 2):
        repeated = [batched_states[i]] * 2
        idx, lp = model.sample_roots_arrays(repeated, [keys[i]] * 2)
        assert idx.tolist() == [batched_idx[i].item()] * 2
        assert lp.tolist() == [batched_lp[i].item()] * 2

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
        _packed_log_probs=torch.tensor([-float("inf"), 0.0], dtype=torch.float32, device=model.device),
        _root_start=0,
        _root_stop=2,
    )
    monkeypatch.setattr(rp, "uniform_from_key", lambda _k: 0.0)
    idx_zero, lp_zero = model.sample_roots_arrays((zero_lead,), (keys[0],))
    assert int(idx_zero[0].item()) == 1
    assert float(lp_zero[0].item()) == pytest.approx(0.0)
    monkeypatch.setattr(rp, "uniform_from_key", lambda _k: 1.0)
    for batch in (batched_states, [batched_states[1]]):
        fallback, _ = model.sample_roots_arrays(batch, keys[:len(batch)])
        assert fallback.tolist() == [len(state.command_ordinals) - 1 for state in batch]



def test_logit_softcap_and_exact_policy_entropy_match_across_sampling_and_training() -> None:
    torch.manual_seed(2026)
    uncapped = RecipePolicy(8, 8, operations=("wait", "move"), roles=())
    torch.manual_seed(2026)
    capped = RecipePolicy(8, 8, operations=("wait", "move"), roles=(), logit_softcap=1.5)
    # Inflate action scorer output weights to produce large raw logits that test softcap saturation.
    with torch.no_grad():
        for model in (uncapped, capped):
            model.action_scorer_out.weight.mul_(40.0)

    frame = _decode(
        _rows(0, 1, 2),
        wire.RecipeRouteDomain(
            actions=[
                wire.RecipeActionRoute(operation="wait"),
                wire.RecipeActionRoute(operation="move", command_ordinal=1),
            ],
        ),
    )
    uncapped_state = _decide(uncapped, frame)
    capped_state = _decide(capped, frame)
    # Softcap limits maximum logit spread to 2 * cap = 3.0, so min log-prob >= -3.0 - log(3) > -4.2.
    assert float(torch.min(capped_state.root_log_probs).item()) > -4.2
    assert float(torch.min(capped_state.root_log_probs).item()) > float(torch.min(uncapped_state.root_log_probs).item()) - 1e-6

    # Sampling and training must agree identically under logit_softcap, and entropy matches -sum(p * log p).
    key = 7
    ordinal_arr, sampled_lp = capped.sample_roots_arrays((capped_state,), (key,))
    ordinal = int(ordinal_arr[0].item())
    expected_lp = sampled_lp[0].item()
    step = RecipeStep(frame, ordinal, RecipeTargets((), frame.entities, ()), after=frame)
    [train_lp], _, [train_ent], _ = capped.training_batch_losses([((step,), (0,), (True,), False)])
    assert train_lp is not None and train_ent is not None
    assert float(train_lp.item()) == pytest.approx(expected_lp, abs=1e-5)
    root_lp = capped_state.root_log_probs
    expected_ent = float(-torch.sum(torch.exp(root_lp) * root_lp).item())
    assert float(train_ent.item()) == pytest.approx(expected_ent, abs=1e-5)


@pytest.mark.parametrize("precision", ["float32", "bfloat16"])
def test_character_experts_zero_init_isolation_and_mixed_online_vs_single_training_parity(precision: str) -> None:
    from autospire.config import CharacterExpertsConfig
    from autospire.training.optimizing import muon_parameter_names

    torch.manual_seed(4242)
    experts = CharacterExpertsConfig(layers="[C-D]", shared_width=16, expert_width=16)
    model = RecipePolicy(
        16, 32, operations=("wait", "move", "use"), roles=(), heads=4, schedule="[A-D] | E",
        compute_dtype=precision, character_experts=experts,
    )
    muon_names = muon_parameter_names(model)
    for block_idx in (2, 3):
        for char in experts.characters:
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
    p_fool_0 = model.prepare_decision(frames[0], character="CHARACTER.FOOL")
    s_iron_0, s_silent_0, s_fool_0 = model.decisions((p_iron_0, p_silent_0, p_fool_0), (None, None, None))
    np.testing.assert_allclose(s_iron_0.root_log_probs.tolist(), s_silent_0.root_log_probs.tolist(), atol=1e-6)
    np.testing.assert_allclose(s_iron_0.root_log_probs.tolist(), s_fool_0.root_log_probs.tolist(), atol=1e-6)

    # Perturb Ironclad and Defect experts while leaving Silent untouched -> strict character isolation.
    with torch.no_grad():
        for block_idx in (2, 3):
            block = model.scene.blocks[block_idx]
            iron = block.character_experts["Ironclad"]
            iron.feed_forward_out.weight.fill_(0.25)
            iron.feed_forward_out.bias.copy_(torch.linspace(-1.0, 1.0, model.entities.width))
            defect = block.character_experts["Defect"]
            defect.feed_forward_out.weight.fill_(-0.2)

    model.enable_frozen_cache()
    batch_chars = ("CHARACTER.SILENT", "CHARACTER.IRONCLAD", "CHARACTER.DEFECT", "Fool")
    prepared = [
        model.prepare_decision(frame, character=char)
        for frame, char in zip(frames, batch_chars, strict=True)
    ]
    mixed_states = model.decisions(prepared, [None] * len(prepared))

    # Silent output must be completely unaffected by Ironclad/Defect perturbations, while Ironclad changes.
    np.testing.assert_allclose(mixed_states[0].root_log_probs.tolist(), s_silent_0.root_log_probs.tolist(), atol=1e-6)
    perturbed_iron, = model.decisions((p_iron_0,), (None,))
    assert not np.allclose(perturbed_iron.root_log_probs.tolist(), s_iron_0.root_log_probs.tolist(), atol=1e-4)

    # Every item in a frozen mixed-character online batch must match single-character training forward.
    model.disable_frozen_cache()
    tol = 1e-5 if precision == "float32" else 2e-3
    for i, (frame, item, online_state) in enumerate(zip(frames, prepared, mixed_states, strict=True)):
        step = RecipeStep(
            frame, 0, RecipeTargets((0,), frame.entities, (0,)), item, after=frame, character=batch_chars[i],
        )
        [train_lp], _, _, _ = model.training_batch_losses([((step,), (0,), (True,), False)])
        assert train_lp is not None
        assert float(train_lp.item()) == pytest.approx(float(online_state.root_log_probs[0].item()), abs=tol)


def test_rloo_character_experts_skip_weight_and_momentum_decay_for_absent_characters(tmp_path: Path) -> None:
    from autospire.config import MOONLIGHT_MUON_KIND, CharacterExpertsConfig
    from autospire.json_types import JSONObject
    from autospire.training._support import _optimizer, _training_optimizer_state
    from autospire.training.checkpoint import load_latest_checkpoint, save_checkpoint
    from autospire.training.critic_credit import CriticCreditStep
    from autospire.training.optimizing import make_optimizer
    from autospire.training.rloo import RLOOOptions, Rollout, train_rloo

    torch.manual_seed(777)
    experts = CharacterExpertsConfig(
        layers="[C-D]", shared_width=16, expert_width=16, characters=("Ironclad", "Silent", "Defect"),
    )
    model = RecipePolicy(
        16, 32, operations=("wait", "move"), roles=(), heads=4, schedule="[A-D] | E",
        compute_dtype="bfloat16", character_experts=experts,
    )
    # Give all experts non-zero initial weights so weight decay would visibly shrink any untouched expert!
    with torch.no_grad():
        for block_idx in (2, 3):
            block = model.scene.blocks[block_idx]
            for char in ("Ironclad", "Silent", "Defect"):
                branch = block.character_experts[char]
                branch.feed_forward_out.weight.fill_(0.2)
                branch.feed_forward_out.bias.fill_(0.05)

    opt_config: JSONObject = {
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
            step = RecipeStep(
                frame, idx % 2, RecipeTargets((0,), frame.entities, (0,)), prep,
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
        weights = {k: _np(v) for k, v in model.state_dict().items() if marker in k}
        opt_state = {k: _np(v) for k, v in optimizer.state_tensors().items() if marker in k}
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

    # Defect weights must be bit-for-bit unchanged (zero weight decay) and optimizer state absent/all-zero.
    for k in defect_w0:
        np.testing.assert_array_equal(defect_w1[k], defect_w0[k])
    assert all(np.all(arr == 0) for arr in defect_s1.values())
    # Active characters must have updated weights and non-zero optimizer momentum.
    assert any(not np.array_equal(iron_w1[k], iron_w0[k]) for k in iron_w0)
    assert silent_s1 and any(np.any(arr != 0) for arr in silent_s1.values())

    # Save & restore checkpoint after partial-character Round 1, then run Round 2 with Defect present & Silent absent!
    saved = save_checkpoint(
        tmp_path, 1, model_configuration={"test": True}, vocabulary={"id": "v"},
        optimizer_configuration=opt_config,
        weights=model.state_dict(),
        optimizer_state=_training_optimizer_state(model, optimizer),
        optimizer_updates=1,
    )
    restored = load_latest_checkpoint(tmp_path, model_configuration={"test": True}, optimizer_kind=MOONLIGHT_MUON_KIND)
    assert restored is not None and restored.metadata.directory == saved.directory
    model.load_weights(list(restored.weights.items()), strict=True)
    optimizer = _optimizer(model, opt_config, restored.optimizer_state)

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
    assert silent_s2.keys() == silent_s1.keys()
    for k in silent_s1:
        np.testing.assert_array_equal(silent_s2[k], silent_s1[k])
    # Defect's weights and momentum must now have updated!
    assert any(not np.array_equal(defect_w2[k], defect_w1[k]) for k in defect_w1)
    assert defect_s2 and any(np.any(arr != 0) for arr in defect_s2.values())

    # Tied terminal scores still train the active character on combat credit and MC value targets.
    before_r3 = {char: snapshot_expert(char) for char in ("Ironclad", "Silent", "Defect")}
    metrics3 = train_rloo(
        model, optimizer, [make_group("CHARACTER.IRONCLAD", (0.5, 0.5))],
        options=RLOOOptions(difference_weight=0.0, critic_value_weight=0.5, behavior_log_probability_tolerance=5e-3),
        training_memory_budget_bytes=2 * 1024**3, debug_validation=True,
    )
    assert metrics3.did_update
    iron_w3, _ = snapshot_expert("Ironclad")
    assert any(not np.array_equal(iron_w3[k], prev) for k, prev in before_r3["Ironclad"][0].items())
    for char in ("Silent", "Defect"):
        after_w, after_s = snapshot_expert(char)
        prev_w, prev_s = before_r3[char]
        for k in prev_w:
            np.testing.assert_array_equal(after_w[k], prev_w[k])
        assert after_s.keys() == prev_s.keys()
        for k in prev_s:
            np.testing.assert_array_equal(after_s[k], prev_s[k])

    # A later mixed round must leave the absent Defect expert untouched.
    defect_before_r4, defect_state_before_r4 = snapshot_expert("Defect")
    groups = [make_group("CHARACTER.IRONCLAD", (1.0, 0.0)), make_group("CHARACTER.SILENT", (0.2, 0.9))]
    metrics4 = train_rloo(
        model, optimizer, groups,
        options=RLOOOptions(
            difference_weight=0.5, critic_value_weight=0.5,
            behavior_log_probability_tolerance=5e-3,
        ),
        training_memory_budget_bytes=2 * 1024**3, debug_validation=True,
    )
    assert metrics4.did_update
    defect_after_r4, defect_state_after_r4 = snapshot_expert("Defect")
    for k in defect_before_r4:
        np.testing.assert_array_equal(defect_after_r4[k], defect_before_r4[k])
    assert defect_state_after_r4.keys() == defect_state_before_r4.keys()
    for k in defect_state_before_r4:
        np.testing.assert_array_equal(defect_state_after_r4[k], defect_state_before_r4[k])


def test_fused_character_expert_ffn_matches_unfused_two_branch_reference_forward_and_backward() -> None:
    from autospire.torch_model.layers import _run_affine, _swiglu

    torch.manual_seed(1234)
    layer = TransformerLayer(32, 4, 16, expert_hidden=24, characters=("Ironclad", "Silent"))
    expert = layer.character_experts["Ironclad"]
    with torch.no_grad():
        expert.feed_forward_out.weight.copy_(torch.randn_like(expert.feed_forward_out.weight) * 0.1)
        expert.feed_forward_out.bias.copy_(torch.randn_like(expert.feed_forward_out.bias) * 0.05)
    x = torch.randn((7, 32), dtype=torch.float32)
    upstream = torch.randn((7, 32), dtype=torch.float32)

    def fused_loss() -> torch.Tensor:
        ffn_in, ffn_out = layer.fused_ffn_parameters("Ironclad")
        out = _run_affine(ffn_out, _swiglu(_run_affine(ffn_in, x)))
        return torch.sum(out * upstream)

    def unfused_loss() -> torch.Tensor:
        shared_out = _run_affine(
            (layer.feed_forward_out.weight, layer.feed_forward_out.bias),
            _swiglu(_run_affine((layer.feed_forward_in.weight, layer.feed_forward_in.bias), x)),
        )
        branch = layer.character_experts["Ironclad"]
        expert_out = _run_affine(
            (branch.feed_forward_out.weight, branch.feed_forward_out.bias),
            _swiglu(_run_affine((branch.feed_forward_in.weight, branch.feed_forward_in.bias), x)),
        )
        return torch.sum((shared_out + expert_out) * upstream)

    val_fused, grad_fused = _value_and_grads(layer, fused_loss)
    val_unfused, grad_unfused = _value_and_grads(layer, unfused_loss)

    assert float(val_fused.item()) == pytest.approx(float(val_unfused.item()), abs=1e-5)
    assert set(grad_fused) == set(grad_unfused)
    for key, value in grad_fused.items():
        np.testing.assert_allclose(_np(value), _np(grad_unfused[key]), rtol=1e-5, atol=1e-5, err_msg=key)


@pytest.mark.parametrize("backend", ["cpu", "cuda"])
@torch.inference_mode()
def test_root_batch_shares_one_column_upload_and_rebinds_on_replay(backend: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import Mock

    import autospire.torch_model.recipe_policy as rp
    from kernels import torch_device

    if backend == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(601)
    model = RecipePolicy(
        8, 32, operations=("wait", "move"), roles=("source",), relation_kinds=("linked",),
        compute_dtype=torch.bfloat16 if backend == "cuda" else torch.float32,
    ).to(backend)
    model.enable_frozen_cache()
    frame = _decode(
        wire.RecipeRows(row_count=2, offsets_u32=pack("<3I", 0, 1, 2), indices_u32=pack("<2I", 2, 4),
                        coefficients_f32=pack("<2f", 0.25, 1.5)),
        wire.RecipeRouteDomain(actions=[
            wire.RecipeActionRoute(operation="wait"),
            wire.RecipeActionRoute(operation="move", command_ordinal=1, operands=[
                wire.RecipeActionOperand(role="source", value=Oneof(field="row", value=1)),
            ]),
        ]),
        wire.RecipeRelation(source=0, target=1, kind="linked"),
    )
    forced = _decode(_rows(1), wire.RecipeRouteDomain(actions=[wire.RecipeActionRoute(operation="wait")]))
    items = [model.prepare_decision(item) for item in (frame, forced, frame)]
    keys = (43, 66, 78)
    step = RecipeStep(frame, 1, RecipeTargets((0,), frame.entities, (1,)), after=frame)
    settled = ([0], [1], model.prepare_settled_steps((step,)))
    if backend == "cpu":
        # Exercise the real staging, split and downstream views without requiring CUDA.
        monkeypatch.setattr(rp, "use_scene_kernels", lambda _: True)
        monkeypatch.setattr(torch.cuda, "current_stream", lambda _: None)
        monkeypatch.setattr(torch_device._pinned, "acquire", lambda target: (torch.empty_like(target), Mock()))

    plan = model.prepare_root_batch(items, keys, settled)
    histories = model._advance_histories_prepared((None,) * 3, *settled, plan.history)
    baseline = model.decisions(items, histories, root=plan)
    expected = model.sample_roots_arrays(baseline, keys)
    acquire = Mock(wraps=torch_device._pinned.acquire)
    monkeypatch.setattr(torch_device._pinned, "acquire", acquire)
    for _ in range(2):
        acquire.reset_mock()
        with monkeypatch.context() as binding:
            if backend == "cpu":
                binding.setattr(rp, "use_actor_kernels", lambda _: True)
            root = plan.bind(model.device)
        assert plan.transfer is not None
        assert acquire.call_count == (1 if plan.transfer._slab is None else 0)
        assert root.history is not None and root.history.records is not None
        columns = root.uploaded
        assert columns is not None and columns is root.history.uploaded
        assert root.actions is not None and root.sampling.draws is not None
        uniforms, starts = root.sampling.draws
        assert starts.tolist() == list(root.actions.root_starts)
        assert uniforms.tolist() == plan.sampling.uniforms.tolist()
        records = root.history.records.indices
        assert columns[records].tolist() == records.tolist()
        assert columns[records].untyped_storage().data_ptr() == uniforms.untyped_storage().data_ptr()
        if backend == "cuda":
            histories = model._advance_histories_prepared((None,) * 3, *settled, root.history)
        else:
            torch.testing.assert_close(
                model.entities.encode_prepared(settled[2].batch, columns), model.entities.encode_prepared(settled[2].batch),
            )
        states = model.decisions(items, histories, root=root)
        torch.testing.assert_close(states[0]._packed_log_probs, baseline[0]._packed_log_probs)
        if backend == "cuda":
            result = model.sample_roots_arrays(states, keys, prepared=root.sampling)
            assert acquire.call_count <= 3
            torch.testing.assert_close(result, expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("counts", [(1, 1), (3, 3), (1, 2, 3, 129)])
def test_cuda_root_sampler_matches_strict_cdf_and_roundoff_fallback(counts: tuple[int, ...]) -> None:
    from kernels._triton_actor import sample_roots

    starts = torch.tensor([0, *np.cumsum(counts)], device="cuda")
    segments = [torch.linspace(-2., 1., n, device="cuda").log_softmax(0) for n in counts]
    if len(segments[-1]) > 1:
        segments[-1][0] = -float("inf")
    logp = torch.cat(segments)
    padded = torch.nn.utils.rnn.pad_sequence(segments, batch_first=True, padding_value=-float("inf"))
    cdf = torch.cumsum(torch.exp(padded), dim=-1)
    for uniforms in (torch.zeros_like(cdf[:, 0]), torch.ones_like(cdf[:, 0]), cdf[:, 0].contiguous()):
        indices, values = sample_roots(logp, uniforms, starts, max(counts))
        expected = torch.minimum((cdf <= uniforms[:, None]).sum(1), starts.diff() - 1)
        assert indices.tolist() == expected.tolist()
        assert values.tolist() == logp[starts[:-1] + expected].tolist()


def test_prepare_training_batch_matches_direct_losses_and_gradients() -> None:
    from unittest.mock import patch

    torch.manual_seed(314)
    model = RecipePolicy(
        8, 8, operations=("end", "use"), roles=("source",), categories=("card",),
        relation_kinds=("preview_target",),
    )
    model.advance_scene_ema(0.5)
    routes = wire.RecipeRouteDomain(
        actions=[
            wire.RecipeActionRoute(operation="end", command_ordinal=0),
            wire.RecipeActionRoute(
                operation="use",
                command_ordinal=1,
                operands=[wire.RecipeActionOperand(role="source", value=Oneof(field="row", value=0))],
            ),
        ],
    )
    frame = _decode(_rows(1, 2, 3), routes)
    targets = RecipeTargets((0, 1), frame.entities, (1, 2), (2,))
    forced = _decode(_rows(4, 5), wire.RecipeRouteDomain(actions=[wire.RecipeActionRoute(operation="end")]))
    steps = (
        RecipeStep(frame, 1, targets, after=frame),
        RecipeStep(forced, 0, RecipeTargets((), forced.entities, ()), after=forced),
        RecipeStep(forced, 0, RecipeTargets((0,), forced.entities, (1,)), after=forced),
        RecipeStep(frame, 0, targets, after=frame),
    )
    requests = ((steps, (0, 1, 2, 3), tuple(step.has_choice for step in steps), True),)
    private = (CriticInputs(frame.revision, None, None, None, None, None),) * len(steps)
    with torch.no_grad():
        rows = model.training_history_readouts(((steps, len(steps) - 1),))
        frozen = model.training_critic_values(requests, readout_rows=rows, critic_inputs=private)
        actor = model.training_batch_losses(requests, readout_rows=rows)
        assert len(actor.log_probs) == len(actor.entropies) == 2
        assert len(actor.differences) == 3

    def run_once(*, use_prepared: bool) -> tuple[tuple[torch.Tensor, ...], dict[str, torch.Tensor]]:
        model.zero_grad(set_to_none=True)
        stats_sink: list[torch.Tensor] = []
        critic_stats: list[torch.Tensor] = []
        prepared = model.prepare_training_batch(requests, critic_inputs=private) if use_prepared else None
        with patch.object(model.scene, "packed", wraps=model.scene.packed) as forward:
            losses = model.training_batch_losses(
                requests, pcgrad_cap=0.5, pcgrad_stats_sink=stats_sink, prepared=prepared,
                critic_inputs=private, critic_stats_sink=critic_stats,
            )
            assert forward.call_count == 1
        log_probs, differences, entropies, logits = losses
        assert logits is not None
        torch.testing.assert_close(logits, frozen)
        torch.testing.assert_close(log_probs, actor.log_probs)
        torch.testing.assert_close(differences, actor.differences)
        torch.testing.assert_close(entropies, actor.entropies)
        total = log_probs.sum() + differences.sum() + entropies.sum() + logits.square().mean()
        total.backward()
        grads = {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None}
        outputs = (
            log_probs.detach().clone(),
            differences.detach().clone(),
            entropies.detach().clone(),
            torch.stack(stats_sink).detach().clone(), logits.detach(), torch.stack(critic_stats),
        )
        return outputs, grads

    direct_out, direct_grads = run_once(use_prepared=False)
    prep_out, prep_grads = run_once(use_prepared=True)
    for actual, expected in zip(prep_out, direct_out, strict=True):
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    assert set(prep_grads) == set(direct_grads)
    for name in direct_grads:
        torch.testing.assert_close(prep_grads[name], direct_grads[name], rtol=1e-5, atol=1e-6)
