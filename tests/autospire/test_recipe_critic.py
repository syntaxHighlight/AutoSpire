from __future__ import annotations

from dataclasses import replace

import mlx.core as mx
import numpy as np
import pytest
from mlx import nn
from mlx.utils import tree_flatten
from numpy.typing import NDArray

from autospire.config import DEFAULT_CRITIC_BINS
from autospire.critic_inputs import (
    CriticDrawOrder,
    CriticEnemyMoves,
    CriticInputs,
    CriticUnknownRooms,
)
from autospire.mlx_model.critic import (
    CriticHead,
    critic_private_record_count,
    critic_token_count,
    hl_gauss_bin_centers,
    hl_gauss_cross_entropy,
    hl_gauss_expected_value,
    hl_gauss_targets,
)

pytestmark = pytest.mark.metal


def _draw(cards: tuple[int, ...], upgrades: tuple[int, ...]) -> CriticDrawOrder:
    return CriticDrawOrder(np.array(cards, dtype=np.uint32), np.array(upgrades, dtype=np.uint32))


def _encounters(*definitions: int) -> NDArray[np.uint32]:
    return np.array(definitions, dtype=np.uint32)


def _moves(rows: tuple[int, ...], moves: tuple[int, ...]) -> CriticEnemyMoves:
    return CriticEnemyMoves(np.array(rows, dtype=np.uint32), np.array(moves, dtype=np.uint32))


def _rooms(rows: tuple[int, ...], kinds: tuple[int, ...]) -> CriticUnknownRooms:
    return CriticUnknownRooms(np.array(rows, dtype=np.uint32), np.array(kinds, dtype=np.uint8))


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


@pytest.mark.parametrize("layers", [0, 1])
def test_critic_pools_each_type_per_decision_and_retains_private_signals(layers: int) -> None:
    mx.random.seed(42)
    model = CriticHead(32, 8, heads=2, layers=layers, feed_forward_width=24, definition_width=12)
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
    histories = (history,) * (len(inputs) - 1) + (-history[:1],)
    public_rows = (public,) * (len(inputs) - 2) + (public[:7], public)
    enemy_sections = (enemies,) * len(inputs)
    map_sections = (nodes,) * len(inputs)
    batch = model(public_rows, histories, enemy_sections, map_sections, inputs, definitions)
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
        alone = model((rows,), (history_rows,), (enemies,), (nodes,), (item,), definitions)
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
            logits = self.critic((public,), (history,), (enemies,), (nodes,), (inputs,), self.definitions)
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


def test_zero_layer_critic_width_one_preserves_the_public_entity_signal() -> None:
    mx.random.seed(13)
    model = CriticHead(1, 2, heads=1, layers=0, feed_forward_width=4, readout_layers=0, bins=5)
    model.query = mx.zeros((1, 1))
    model.entity_projection.weight = mx.ones((1, 1))
    model.availability.bias = mx.zeros((1,))
    model.readout.weight = mx.arange(5, dtype=mx.float32)[:, None]
    model.readout.bias = mx.zeros((5,))
    sections = (mx.zeros((0, 1)),) * 2
    inputs = (CriticInputs("d0", None, None, None, None, None),) * 2
    definitions = nn.Embedding(2, 1)

    baseline, positive = hl_gauss_expected_value(model(
        (mx.array([[0.0]]), mx.array([[1.0]])), sections, sections, sections, inputs, definitions,
    )).tolist()

    assert baseline == pytest.approx(0.5)
    assert positive > baseline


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

    assert model.transformer is not None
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
        logits = head((public,), (history,), (enemies,), (nodes,), (inputs,), definitions)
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
    assert "survival_readout.weight" not in shapes
    assert shapes["transformer.blocks.0.feed_forward_in.weight"].shape == (2 * 24, 16)
    for (name, left), (other_name, right) in zip(shapes.items(), tree_flatten(explicit.parameters()), strict=True):
        assert name == other_name
        assert mx.array_equal(left, right).item()

    history = (mx.random.normal((1, 16), dtype=mx.bfloat16),)
    sections = (mx.zeros((0, 16)),)
    inputs = (CriticInputs("d0", _draw((1,), (1,)), _encounters(0), None, None, None),)
    definitions = nn.Embedding(4, 16)
    assert mx.array_equal(default(sections, history, sections, sections, inputs, definitions),
                          explicit(sections, history, sections, sections, inputs, definitions)).item()


@pytest.mark.parametrize("layers", [0, 2])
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
        ent_list = [all_ent[:7], all_ent[7:12], all_ent[12:]]
        hist_list = [all_hist[:2], all_hist[2:4], all_hist[4:]]
        enemies = [all_ent[:2], all_ent[8:10], all_ent[:0]]
        rooms = [all_ent[2:5], all_ent[:0], all_ent[12:16]]
        return model(ent_list, hist_list, enemies, rooms, inputs, definitions)

    def packed_fn(all_ent: mx.array, all_hist: mx.array) -> mx.array:
        # Gather enemy anchors matching inputs: d0 -> rows (1, 0) of e0[:2]; d1 -> row (0,) of e1[1:3] (all_ent[8]).
        packed_enemies = mx.stack((all_ent[1], all_ent[0], all_ent[8]))
        # Gather room anchors matching inputs: d0 -> rows (2, 0) of e0[2:5] (4, 2); d2 -> rows (3, 1) of e2[:4] (15, 13).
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
