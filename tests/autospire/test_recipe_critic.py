from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from itertools import accumulate
from struct import pack

import mlx.core as mx
import numpy as np
import pytest
from mlx import nn
from mlx.optimizers import AdamW
from mlx.utils import tree_flatten
from numpy.typing import NDArray

from autospire import public_decision_pb as wire
from autospire.config import DEFAULT_CRITIC_BINS, CriticConfig
from autospire.critic_inputs import (
    CriticDrawOrder,
    CriticEnemyMoves,
    CriticInputs,
    CriticUnknownRooms,
)
from autospire.mlx_model.critic import (
    CriticHead,
    hl_gauss_bin_centers,
    hl_gauss_cross_entropy,
    hl_gauss_expected_value,
    hl_gauss_targets,
)
from autospire.mlx_model.recipe_policy import RecipePolicy, RecipeStep, RecipeTargets
from autospire.recipes import DecisionRecipes
from autospire.representation.packing import (
    critic_private_record_count,
    critic_token_count,
)
from autospire.representation.scene_layout import SceneEncoding
from autospire.training.critic_credit import CriticCreditStep
from autospire.training.rloo import RLOOOptions, Rollout, train_rloo

pytestmark = pytest.mark.metal


def _draw(cards: tuple[int, ...], upgrades: tuple[int, ...]) -> CriticDrawOrder:
    return CriticDrawOrder(np.array(cards, dtype=np.uint32), np.array(upgrades, dtype=np.uint32))


def _encounters(*definitions: int) -> NDArray[np.uint32]:
    return np.array(definitions, dtype=np.uint32)


def _moves(rows: tuple[int, ...], moves: tuple[int, ...]) -> CriticEnemyMoves:
    return CriticEnemyMoves(np.array(rows, dtype=np.uint32), np.array(moves, dtype=np.uint32))


def _rooms(rows: tuple[int, ...], kinds: tuple[int, ...]) -> CriticUnknownRooms:
    return CriticUnknownRooms(np.array(rows, dtype=np.uint32), np.array(kinds, dtype=np.uint8))


def _forward_critic(
    model: CriticHead,
    public_entities: Sequence[mx.array],
    history_rows: Sequence[mx.array],
    enemy_sections: Sequence[mx.array],
    map_sections: Sequence[mx.array],
    inputs: Sequence[CriticInputs],
    definition_embedding: nn.Embedding,
) -> mx.array:
    starts = tuple(accumulate((len(rows) for rows in public_entities), initial=0))
    packed_visible = mx.concatenate(public_entities)
    packed_histories = mx.concatenate(history_rows)
    history_count = len(history_rows[0])
    assert all(len(rows) == history_count for rows in history_rows)
    enemy_anchors = [
        enemies[mx.array(entry.enemy_moves.enemy_row)]
        for entry, enemies in zip(inputs, enemy_sections, strict=True)
        if entry.enemy_moves is not None and entry.enemy_moves.enemy_row.size
    ]
    room_anchors = [
        nodes[mx.array(entry.unknown_rooms.map_node_row)]
        for entry, nodes in zip(inputs, map_sections, strict=True)
        if entry.unknown_rooms is not None and entry.unknown_rooms.map_node_row.size
    ]
    return model.forward_packed(
        packed_visible, starts,
        mx.concatenate(enemy_anchors) if enemy_anchors else None,
        mx.concatenate(room_anchors) if room_anchors else None,
        packed_histories, history_count, inputs, definition_embedding,
    )


def test_critic_token_count_counts_populated_types_instead_of_records() -> None:
    missing = CriticInputs("d0", None, None, None, None, None)
    assert critic_token_count(missing) == 2
    assert critic_token_count(replace(missing, draw_order=_draw((), ()))) == 2
    present = replace(missing, draw_order=_draw((4097,) * 8, (0,) * 8),
                      normal_definition_indices=_encounters(4100, 4101, 4102),
                      elite_definition_indices=_encounters(4103, 4104),
                      enemy_moves=_moves((0, 1, 2), (0, 1, 2)), unknown_rooms=_rooms((2, 4, 6), (1, 2, 5)))
    assert critic_token_count(present) == 7
    assert critic_private_record_count(present) == 19


def test_critic_pools_each_type_per_decision_and_retains_private_signals() -> None:
    mx.random.seed(42)
    model = CriticHead(32, 8, heads=2, layers=1, feed_forward_width=24, definition_width=12)
    # Use an unscaled readout to resolve individual token effects in this test.
    model.readout.weight = 100 * model.readout.weight
    definitions = nn.Embedding(4104, 12)
    history = mx.random.normal((2, 32)).astype(mx.bfloat16)
    # Even when public embeddings match, changing the referenced row should matter.
    enemies = mx.broadcast_to(mx.random.normal((1, 32)), (3, 32))
    nodes = mx.broadcast_to(mx.random.normal((1, 32)), (4, 32))
    public = mx.concatenate((enemies, nodes, mx.random.normal((5, 32))))
    missing = CriticInputs("d0", None, None, None, None, None)
    empty = replace(missing, draw_order=_draw((), ()))
    present = replace(missing, draw_order=_draw((4097, 4098), (0, 2)),
                      normal_definition_indices=_encounters(4101, 4102, 4103),
                      elite_definition_indices=_encounters(4102, 4100),
                      enemy_moves=_moves((2, 1), (0, 2)), unknown_rooms=_rooms((3, 1), (5, 1)))
    changed = {
        "draw order": replace(present, draw_order=_draw((4098, 4097), (2, 0))),
        "draw upgrade": replace(present, draw_order=_draw((4097, 4098), (0, 0))),
        "encounter type": replace(present, normal_definition_indices=present.elite_definition_indices,
                                  elite_definition_indices=present.normal_definition_indices),
        "normal order": replace(present, normal_definition_indices=_encounters(4102, 4101, 4103)),
        "normal definition": replace(present, normal_definition_indices=_encounters(4101, 4102, 4100)),
        "elite order": replace(present, elite_definition_indices=_encounters(4100, 4102)),
        "elite count": replace(present, elite_definition_indices=_encounters(4102)),
        "enemy move": replace(present, enemy_moves=_moves((2, 1), (7, 2))),
        "room kind": replace(present, unknown_rooms=_rooms((3, 1), (3, 1))),
        "enemy row": replace(present, enemy_moves=_moves((1, 2), (0, 2))),
        "room row": replace(present, unknown_rooms=_rooms((1, 3), (5, 1))),
    }
    inputs = (
        missing,
        empty,
        replace(missing, enemy_moves=_moves((), ())),
        replace(missing, unknown_rooms=_rooms((), ())),
        present,
        *changed.values(),
        replace(present, enemy_moves=_moves((1, 2), (2, 0)), unknown_rooms=_rooms((1, 3), (1, 5))),
        present,
        present,
    )
    histories = (history,) * (len(inputs) - 1) + (-history,)
    public_rows = (public,) * (len(inputs) - 2) + (public[:7], public)
    enemy_sections = (enemies,) * len(inputs)
    map_sections = (nodes,) * len(inputs)
    batch = _forward_critic(model, public_rows, histories, enemy_sections, map_sections, inputs, definitions)
    assert batch.shape == (len(inputs), DEFAULT_CRITIC_BINS)
    assert batch.dtype == mx.float32
    values = batch.tolist()
    missing_value, empty_draw, empty_enemies, empty_rooms, present_value, *variants = values
    reordered, changed_public, changed_history = variants[-3:]
    assert all(value != pytest.approx(missing_value, abs=1e-6) for value in (empty_draw, empty_enemies, empty_rooms))
    for name, value in zip((*changed, "public rows", "history"),
                           (*variants[:-3], changed_public, changed_history), strict=True):
        assert value != pytest.approx(present_value, abs=1e-6), name
    assert reordered == pytest.approx(present_value, abs=1e-6)
    for rows, history_rows, item, value in zip(public_rows, histories, inputs, values, strict=True):
        alone = _forward_critic(model, (rows,), (history_rows,), (enemies,), (nodes,), (item,), definitions)
        assert alone[0].tolist() == pytest.approx(value, abs=1e-6)


def test_critic_gradients_reach_public_rows_history_and_pooled_private_records() -> None:
    mx.random.seed(17)
    history = mx.random.normal((2, 32))
    enemies, nodes = mx.random.normal((3, 32)), mx.random.normal((4, 32))
    public = mx.concatenate((enemies, nodes, mx.random.normal((5, 32))))
    inputs = CriticInputs("d0", _draw((4097, 4098), (0, 1)), _encounters(4101, 4102), _encounters(4103),
                          _moves((2, 0), (0, 1)), _rooms((3, 2), (1, 5)))

    class Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.definitions = nn.Embedding(4104, 8)
            self.critic = CriticHead(32, 2, heads=2, layers=2, feed_forward_width=24,
                                     definition_width=8, compute_dtype=mx.bfloat16)

        def __call__(self, public: mx.array, history: mx.array, enemies: mx.array, nodes: mx.array) -> mx.array:
            logits = _forward_critic(self.critic, (public,), (history,), (enemies,), (nodes,), (inputs,), self.definitions)
            return hl_gauss_cross_entropy(logits, mx.array([0.75], dtype=mx.float32)).sum()

    model = Model()
    loss, gradients = nn.value_and_grad(model, model.__call__)(public, history, enemies, nodes)
    assert mx.isfinite(loss).item()
    assert mx.any(gradients["critic"]["query"] != 0).item()
    assert mx.any(gradients["critic"]["readout"]["weight"] != 0).item()
    definition_rows = mx.any(gradients["definitions"]["weight"] != 0, axis=1)
    assert np.flatnonzero(np.asarray(definition_rows)).tolist() == [4097, 4098, 4101, 4102, 4103]
    public_grad, history_grad, enemy_grad, node_grad = mx.grad(model, argnums=(0, 1, 2, 3))(
        public, history, enemies, nodes,
    )
    assert mx.all(mx.any(public_grad != 0, axis=1)).item()
    assert mx.all(mx.any(history_grad != 0, axis=1)).item()
    assert mx.any(enemy_grad != 0, axis=1).tolist() == [True, False, True]
    assert mx.any(node_grad != 0, axis=1).tolist() == [False, False, True, True]


@pytest.mark.parametrize("readout_layers", [0, 1, 3])
def test_critic_has_independent_definition_transformer_and_readout_widths(readout_layers: int) -> None:
    mx.random.seed(5)
    model = CriticHead(16, 4, heads=2, layers=1, feed_forward_width=28, definition_width=6,
                       readout_hidden_width=12, readout_layers=readout_layers)
    definitions = nn.Embedding(16, 6)
    history = mx.ones((2, 16), dtype=mx.bfloat16)
    enemies, nodes = mx.ones((2, 16)), mx.ones((2, 16))
    public = mx.concatenate((enemies, nodes))
    inputs = CriticInputs("d0", _draw((0, 1), (0, 1)), _encounters(2), _encounters(3),
                          _moves((1,), (0,)), _rooms((1,), (1,)))

    block = model.transformer.blocks[0]
    assert block.feed_forward_in.weight.shape == (2 * 28, 16)
    assert block.feed_forward_out.weight.shape == (16, 28)
    assert model.definition_projection.weight.shape == (16, 6)
    assert model.query.shape == (1, 16)
    assert model.history_projection.weight.shape == model.entity_projection.weight.shape == (16, 16)
    assert model.readout.weight.shape == (DEFAULT_CRITIC_BINS, 12 if readout_layers else 16)
    assert mx.all(model.readout.bias == 0.0).item()
    assert mx.abs(model.readout.weight).max().item() <= 0.01 * model.readout.weight.shape[1] ** -0.5

    def loss(head: CriticHead) -> mx.array:
        logits = _forward_critic(head, (public,), (history,), (enemies,), (nodes,), (inputs,), definitions)
        return hl_gauss_cross_entropy(logits, mx.array([0.8], dtype=mx.float32)).sum()

    value, gradients = nn.value_and_grad(model, loss)(model)
    assert value.dtype == mx.float32 and mx.isfinite(value).item() and value.item() > 0.0
    hidden_gradients = [array for path, array in tree_flatten(gradients) if path.startswith("readout_hidden")]
    assert len(hidden_gradients) == 2 * readout_layers
    assert all(mx.any(gradient != 0).item() for gradient in hidden_gradients)
    assert mx.any(gradients["definition_projection"]["weight"] != 0).item()


def test_explicit_critic_defaults_preserve_parameters_and_output() -> None:
    mx.random.seed(19)
    default = CriticHead(16, 4, heads=2, layers=1, feed_forward_width=24)
    mx.random.seed(19)
    explicit = CriticHead(16, 4, heads=2, layers=1, feed_forward_width=24, definition_width=16,
                          readout_hidden_width=24, readout_layers=1)
    shapes = dict(tree_flatten(default.parameters()))
    assert isinstance(default.definition_projection, nn.Identity)
    assert "definition_projection.weight" not in shapes
    assert shapes["readout_hidden.weight"].shape == (24, 16)
    assert shapes["readout.weight"].shape == (DEFAULT_CRITIC_BINS, 24)
    assert shapes["transformer.blocks.0.feed_forward_in.weight"].shape == (2 * 24, 16)
    for (name, left), (other_name, right) in zip(shapes.items(), tree_flatten(explicit.parameters()), strict=True):
        assert name == other_name
        assert mx.array_equal(left, right).item()

    history = (mx.random.normal((1, 16), dtype=mx.bfloat16),)
    sections = (mx.zeros((0, 16)),)
    inputs = (CriticInputs("d0", _draw((1,), (1,)), _encounters(0), None, None, None),)
    definitions = nn.Embedding(4, 16)
    assert mx.array_equal(
        _forward_critic(default, sections, history, sections, sections, inputs, definitions),
        _forward_critic(explicit, sections, history, sections, sections, inputs, definitions),
    ).item()


@pytest.mark.parametrize("layers", [1, 2])
@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_critic_forward_packed_matches_per_frame_call_and_gradients(layers: int, dtype: mx.Dtype) -> None:
    mx.random.seed(91)
    model = CriticHead(32, 8, heads=2, layers=layers, feed_forward_width=48, definition_width=16, compute_dtype=dtype)
    definitions = nn.Embedding(4104, 16)
    e0 = mx.random.normal((7, 32)).astype(dtype)  # visible scene rows (7)
    e1 = mx.random.normal((5, 32)).astype(dtype)  # visible scene rows (5)
    e2 = mx.random.normal((6, 32)).astype(dtype)  # visible scene rows (6)
    h0 = mx.random.normal((2, 32)).astype(mx.float32)
    h1 = mx.random.normal((2, 32)).astype(mx.float32)
    h2 = mx.random.normal((2, 32)).astype(mx.float32)
    inputs = (
        CriticInputs("d0", _draw((4097, 4098), (0, 1)), _encounters(4100), None,
                     _moves((1, 0), (2, 3)), _rooms((2, 0), (1, 5))),
        CriticInputs("d1", None, None, _encounters(4101, 4102), _moves((0,), (1,)), None),
        CriticInputs("d2", _draw((4099,), (2,)), None, None, None, _rooms((3, 1), (2, 4))),
    )

    def ref_fn(all_ent: mx.array, all_hist: mx.array) -> mx.array:
        return mx.concatenate([
            model.forward_packed(all_ent[:7], (0, 7), mx.stack((all_ent[1], all_ent[0])),
                                 mx.stack((all_ent[4], all_ent[2])), all_hist[:2], 2, inputs[:1], definitions),
            model.forward_packed(all_ent[7:12], (0, 5), all_ent[8:9], None, all_hist[2:4], 2, inputs[1:2], definitions),
            model.forward_packed(all_ent[12:], (0, 6), None, mx.stack((all_ent[15], all_ent[13])),
                                 all_hist[4:], 2, inputs[2:], definitions),
        ])

    def packed_fn(all_ent: mx.array, all_hist: mx.array) -> mx.array:
        packed_enemies = mx.stack((all_ent[1], all_ent[0], all_ent[8]))
        packed_rooms = mx.stack((all_ent[4], all_ent[2], all_ent[15], all_ent[13]))
        return model.forward_packed(all_ent, (0, 7, 12, 18), packed_enemies, packed_rooms, all_hist, 2, inputs, definitions)

    packed_ent = mx.concatenate((e0, e1, e2))
    packed_hist = mx.concatenate((h0, h1, h2))
    expected = ref_fn(packed_ent, packed_hist)
    actual = packed_fn(packed_ent, packed_hist)
    tol = 1e-5 if dtype == mx.float32 else 1e-3
    np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), atol=tol, rtol=tol)

    g_ref = mx.grad(lambda e, h: mx.sum(ref_fn(e, h)), argnums=(0, 1))(packed_ent, packed_hist)
    g_act = mx.grad(lambda e, h: mx.sum(packed_fn(e, h)), argnums=(0, 1))(packed_ent, packed_hist)
    for left, right in zip(g_act, g_ref, strict=True):
        np.testing.assert_allclose(np.asarray(left.astype(mx.float32)), np.asarray(right.astype(mx.float32)), atol=tol, rtol=tol)


def test_hl_gauss_targets_expected_value_and_cross_entropy_properties() -> None:
    targets = mx.array([-0.2, 0.0, 0.25, 0.5, 0.75, 1.0, 1.3], dtype=mx.float32)
    probs = hl_gauss_targets(targets, bins=51)
    assert probs.shape == (7, 51)
    np.testing.assert_allclose(np.asarray(mx.sum(probs, axis=-1)), np.ones(7, dtype=np.float32), atol=1e-6)
    assert mx.all(probs >= 0.0).item()
    # Out-of-range targets clamp cleanly to [0, 1].
    np.testing.assert_allclose(np.asarray(probs[0]), np.asarray(probs[1]), atol=1e-6)
    np.testing.assert_allclose(np.asarray(probs[5]), np.asarray(probs[6]), atol=1e-6)
    # Interior targets have expected value matching target closely.
    centers = hl_gauss_bin_centers(51)
    means = mx.sum(probs * centers, axis=-1).tolist()
    assert means[2] == pytest.approx(0.25, abs=1e-4)
    assert means[3] == pytest.approx(0.50, abs=1e-4)
    assert means[4] == pytest.approx(0.75, abs=1e-4)
    # Zero logits yield uniform expected value 0.5; exact log-target logits minimize cross-entropy.
    zero_logits = mx.zeros((3, 51), dtype=mx.float32)
    np.testing.assert_allclose(np.asarray(hl_gauss_expected_value(zero_logits)), np.full(3, 0.5), atol=1e-6)
    interior = mx.array([0.25, 0.5, 0.75], dtype=mx.float32)
    optimal_logits = mx.log(mx.maximum(hl_gauss_targets(interior, 51), 1e-12))
    ce_opt = hl_gauss_cross_entropy(optimal_logits, interior)
    ce_unif = hl_gauss_cross_entropy(zero_logits, interior)
    assert mx.all(ce_opt < ce_unif).item()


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


def _encode_scene_tokens(
    model: RecipePolicy, layouts: Sequence[SceneEncoding], entities: mx.array,
) -> list[mx.array]:
    raw, starts = model.scene_encoder.encode_raw(layouts, entities)
    tokens: list[mx.array] = []
    for i, layout in enumerate(layouts):
        segment = raw[starts[i]:starts[i + 1]]
        tokens.append(segment if layout.output_rows is None else segment[mx.array(layout.output_rows, dtype=mx.int32)])
    return tokens


def test_critic_reuses_visible_relation_encoded_scene_with_stop_gradient_and_hidden_room_anchors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mx.random.seed(901)
    model = RecipePolicy(8, 8, operations=(), roles=(), relation_kinds=("power",), critic=CriticConfig(layers=1))
    assert model.critic is not None
    # Amplify readout weights so small relation-encoded differences are clearly resolved.
    model.critic.readout.weight = 50.0 * model.critic.readout.weight

    # Combat hides map_nodes(4,5) from scene tokens while unknown_rooms still references them.
    frame = _decode(_rows(0, 1, 2, 3, 4, 5), wire.RecipeRouteDomain(choice=wire.RecipeChoiceRoute(
        rows=[0, 1, 2, 3], minimum=1, maximum=3, ordered=True, cancelable=True,
    )), sections=(("context", 1), ("combat", 1), ("hand", 2), ("map_nodes", 2)))
    step = RecipeStep(
        frame, 0, (0, 1), RecipeTargets((2,), frame.entities, (2,)), after=frame,
        choice_prefixes=(((), ("cancel", 0, 1, 2, 3), 0), ((0,), ("submit", 1, 2, 3), 1), ((0, 1), ("submit", 2, 3), "submit")),
    )
    private = CriticInputs(
        frame.revision, None, None, None, None,
        CriticUnknownRooms(np.array([0, 1], dtype=np.uint32), np.array([1, 2], dtype=np.uint8)),
    )
    readout = model.history.empty_history(mx.float32)
    requests = (((step,), (0,), (False,), False),)
    assert step.scene.token_count == 4
    item = model.prepare_decision(frame)
    pack, _, _ = model._scene_pack_encoded((item,), model._encoded_entities((item,)), readout)
    expected_context = model.scene.final_norm(
        model._scene_forward_packed(pack, count=1, online=False),
    ).astype(mx.float32)
    out_start, out_stop = pack.output_spans[0]
    expected_visible = mx.concatenate((
        expected_context[out_start:out_start + 1],
        expected_context[out_start + model._entity_offset:out_stop],
    ))
    evaluate_packed = CriticHead.forward_packed
    seen_visible_rows: list[bool] = []

    def inspect_packed_inputs(
        head: CriticHead, packed_visible: mx.array, visible_starts: Sequence[int],
        enemy_anchors: mx.array | None, room_anchors: mx.array | None,
        packed_histories: mx.array, history_count_per_decision: int,
        inputs: Sequence[CriticInputs], definitions: nn.Embedding,
    ) -> mx.array:
        for lo, hi in zip(visible_starts[:-1], visible_starts[1:], strict=True):  # noqa: RUF007
            assert hi - lo == 5
            assert mx.allclose(packed_visible[lo:hi], expected_visible, atol=1e-5).item()
            seen_visible_rows.append(True)
        # Hidden map_nodes(4, 5) were still embedded on demand as Critic room anchors.
        assert room_anchors is not None and room_anchors.shape == (2, 8)
        return evaluate_packed(
            head, packed_visible, visible_starts, enemy_anchors, room_anchors,
            packed_histories, history_count_per_decision, inputs, definitions,
        )

    with monkeypatch.context() as scoped:
        scoped.setattr(CriticHead, "forward_packed", inspect_packed_inputs)
        prediction = model.training_critic_values(requests, readout_rows=(readout,), critic_inputs=(private,))
    assert seen_visible_rows == [True]
    assert prediction.shape == (1, model.critic.bins)
    work, = model.training_memory_work((step,), include_policy=(False,), include_difference=(False,))
    assert (work.scene_rows, work.scene_pairs, work.scene_auxiliary_rows, work.public_rows) == (0, 0, 0, 5)

    # Critic gradients must be stopped at Actor trunk exit H (zero grad into scene_encoder, scene_summary, and scene).
    def critic_only_loss(policy: RecipePolicy) -> mx.array:
        return mx.sum(policy.training_critic_values(requests, readout_rows=(readout,), critic_inputs=(private,)))

    _, critic_grads = nn.value_and_grad(model, critic_only_loss)(model)
    for subtree in ("scene_encoder", "scene", "scene_summary"):
        for name, grad in tree_flatten(critic_grads[subtree]):
            assert mx.all(grad == 0).item(), f"{subtree}.{name}"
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
    s1 = RecipeStep(f1, 0, None, RecipeTargets((), f1.entities, ()), after=f1)
    s2 = RecipeStep(f2, 0, None, RecipeTargets((), f2.entities, ()), after=f2)
    c_in = CriticInputs("r", None, None, None, None, None)
    v1 = swap_model.training_critic_values((((s1,), (0,), (False,), False),), readout_rows=(readout,), critic_inputs=(c_in,))
    v2 = swap_model.training_critic_values((((s2,), (0,), (False,), False),), readout_rows=(readout,), critic_inputs=(c_in,))
    assert not mx.allclose(v1, v2, atol=1e-5).item()


def test_recipe_critic_update_with_frozen_history() -> None:
    model = RecipePolicy(8, 8, operations=("end",), roles=(), critic=CriticConfig(layers=1))
    assert model.critic is not None
    model.freeze()
    model.critic.unfreeze()
    frozen = dict(tree_flatten(model.parameters()))
    frame = _decode(_rows(1, 2), wire.RecipeRouteDomain(actions=[wire.RecipeActionRoute(operation="end")]))
    step = RecipeStep(frame, 0, None, RecipeTargets((), frame.entities, ()), after=frame)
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


def test_cached_critic_inputs_match_uncached_logits_and_gradients() -> None:
    mx.random.seed(902)
    model = RecipePolicy(8, 8, operations=("end",), roles=(), critic=CriticConfig(layers=2, readout_layers=2))
    assert model.critic is not None
    frame = _decode(
        _rows(0, 1, 2, 3, 4), wire.RecipeRouteDomain(actions=[wire.RecipeActionRoute(operation="end")]),
        sections=(("context", 1), ("combat", 1), ("enemies", 2), ("map_nodes", 1)),
    )
    step = RecipeStep(frame, 0, None, RecipeTargets((), frame.entities, ()), after=frame)
    private = CriticInputs(
        frame.revision, None, None, None, None,
        CriticUnknownRooms(np.array([0], dtype=np.uint32), np.array([1], dtype=np.uint8)),
    )
    readout = model.history.empty_history(mx.float32) + 0.1
    requests = (((step,), (0,), (False,), False),)
    params = model.trainable_parameters()

    uncached_logits = model.training_critic_values(requests, readout_rows=(readout,), critic_inputs=(private,))
    cached_logits, cached = model.training_critic_values_and_cache(
        requests, readout_rows=(readout,), critic_inputs=(private,),
    )
    mx.eval(uncached_logits, cached_logits, *model.critic_cache_arrays(cached))
    assert mx.allclose(uncached_logits, cached_logits, atol=1e-6).item()

    def loss_uncached(p: dict[str, object], r: tuple[mx.array, ...]) -> mx.array:
        model.update(p)
        return mx.sum(model.training_critic_values(requests, readout_rows=r, critic_inputs=(private,)) ** 2)

    def loss_cached(p: dict[str, object], r: tuple[mx.array, ...]) -> mx.array:
        model.update(p)
        return mx.sum(model.training_critic_values_cached(cached, requests, readout_rows=r, critic_inputs=(private,)) ** 2)

    try:
        v_u, (g_u, dr_u) = mx.value_and_grad(loss_uncached, argnums=(0, 1))(params, (readout,))
        v_c, (g_c, dr_c) = mx.value_and_grad(loss_cached, argnums=(0, 1))(params, (readout,))
        mx.eval(v_u, v_c, g_u, g_c, dr_u, dr_c)
    finally:
        model.update(params)

    assert v_u.item() == pytest.approx(v_c.item(), abs=1e-6)
    assert mx.allclose(dr_u[0], dr_c[0], atol=1e-6).item()
    flat_u = dict(tree_flatten(g_u))
    flat_c = dict(tree_flatten(g_c))
    for key, val_u in flat_u.items():
        assert mx.allclose(val_u, flat_c[key], atol=1e-6).item(), key
