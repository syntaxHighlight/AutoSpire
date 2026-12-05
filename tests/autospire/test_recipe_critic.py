from __future__ import annotations

from dataclasses import replace

import mlx.core as mx
import numpy as np
import pytest
from mlx import nn
from mlx.utils import tree_flatten

from autospire.critic_inputs import (
    CriticDrawOrder,
    CriticEnemyMoves,
    CriticInputs,
    CriticUnknownRooms,
)
from autospire.mlx_model.critic import CriticHead

pytestmark = pytest.mark.metal


def _draw(cards: tuple[int, ...], upgrades: tuple[int, ...]) -> CriticDrawOrder:
    return CriticDrawOrder(np.array(cards, dtype=np.uint32), np.array(upgrades, dtype=np.uint32))


def _moves(rows: tuple[int, ...], moves: tuple[int, ...]) -> CriticEnemyMoves:
    return CriticEnemyMoves(np.array(rows, dtype=np.uint32), np.array(moves, dtype=np.uint32))


def _rooms(rows: tuple[int, ...], kinds: tuple[int, ...]) -> CriticUnknownRooms:
    return CriticUnknownRooms(np.array(rows, dtype=np.uint32), np.array(kinds, dtype=np.uint8))


@pytest.mark.parametrize("layers", [0, 1])
def test_critic_uses_available_values_and_masks_padding(layers: int) -> None:
    mx.random.seed(42)
    model = CriticHead(32, 8, heads=2, layers=layers, feed_forward_width=24, definition_width=12)
    # Use an unscaled readout to resolve individual token effects in this test.
    model.readout.weight = 100 * model.readout.weight
    definitions = nn.Embedding(4104, 12)
    history = mx.random.normal((2, 32)).astype(mx.bfloat16)
    enemies, nodes = mx.random.normal((3, 32)), mx.random.normal((4, 32))
    public = mx.concatenate((enemies, nodes, mx.random.normal((5, 32))))
    missing = CriticInputs("d0", None, None, None, None, None)
    empty = replace(missing, draw_order=_draw((), ()))
    present = replace(missing, draw_order=_draw((4097, 4098), (0, 2)), normal_definition_index=4101,
                      enemy_moves=_moves((2, 1), (0, 2)), unknown_rooms=_rooms((3, 1), (5, 1)))
    inputs = (
        missing,
        empty,
        replace(missing, enemy_moves=_moves((), ())),
        replace(missing, unknown_rooms=_rooms((), ())),
        present,
        replace(present, draw_order=_draw((4098, 4097), (2, 0))),
        replace(present, draw_order=_draw((4097, 4098), (0, 0))),
        replace(present, normal_definition_index=None, elite_definition_index=4101),
        replace(present, normal_definition_index=4102),
        replace(present, enemy_moves=_moves((2, 1), (7, 2))),
        replace(present, unknown_rooms=_rooms((3, 1), (3, 1))),
        replace(present, enemy_moves=_moves((1, 2), (0, 2))),
        replace(present, unknown_rooms=_rooms((1, 3), (5, 1))),
        replace(present, enemy_moves=_moves((1, 2), (2, 0)), unknown_rooms=_rooms((1, 3), (1, 5))),
        present,
        present,
    )
    histories = (history,) * (len(inputs) - 1) + (-history,)
    public_rows = (public,) * (len(inputs) - 2) + (public[:7], public)
    enemy_sections = (enemies,) * len(inputs)
    map_sections = (nodes,) * len(inputs)
    batch = model(public_rows, histories, enemy_sections, map_sections, inputs, definitions)
    assert batch.shape == (len(inputs), 2)
    assert batch.dtype == mx.float32
    values = batch[:, 0].tolist()
    missing_value, empty_draw, empty_enemies, empty_rooms, present_value, *variants = values
    reordered, changed_public, changed_history = variants[-3:]
    assert all(value != pytest.approx(missing_value, abs=1e-6) for value in (empty_draw, empty_enemies, empty_rooms))
    assert all(value != pytest.approx(present_value, abs=1e-6)
               for value in (*variants[:-3], changed_public, changed_history))
    assert reordered == pytest.approx(present_value, abs=1e-6)
    for rows, history_rows, item, value in zip(public_rows, histories, inputs, batch.tolist(), strict=True):
        alone = model((rows,), (history_rows,), (enemies,), (nodes,), (item,), definitions)
        assert alone[0].tolist() == pytest.approx(value, abs=1e-6)


def test_critic_gradients_reach_public_rows_history_and_definition_embeddings() -> None:
    mx.random.seed(17)
    history = mx.random.normal((2, 32))
    enemies, nodes = mx.random.normal((3, 32)), mx.random.normal((4, 32))
    public = mx.concatenate((enemies, nodes, mx.random.normal((5, 32))))
    inputs = CriticInputs("d0", _draw((4097, 4098), (0, 1)), 4101, None, _moves((2,), (0,)), _rooms((3,), (1,)))

    class Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.definitions = nn.Embedding(4104, 8)
            self.critic = CriticHead(32, 2, heads=2, layers=2, feed_forward_width=24,
                                     definition_width=8, compute_dtype=mx.bfloat16)

        def __call__(self, public: mx.array, history: mx.array, enemies: mx.array, nodes: mx.array) -> mx.array:
            value = self.critic((public,), (history,), (enemies,), (nodes,), (inputs,), self.definitions)[0]
            return mx.square(value - mx.array([2.0, 1.0])).sum()

    model = Model()
    loss, gradients = nn.value_and_grad(model, model.__call__)(public, history, enemies, nodes)
    assert mx.isfinite(loss).item()
    assert mx.any(gradients["critic"]["query"] != 0).item()
    assert mx.any(gradients["critic"]["readout"]["weight"] != 0).item()
    assert mx.any(gradients["critic"]["survival_readout"]["weight"] != 0).item()
    definition_rows = mx.any(gradients["definitions"]["weight"] != 0, axis=1)
    assert np.flatnonzero(np.asarray(definition_rows)).tolist() == [4097, 4098, 4101]
    public_grad, history_grad, enemy_grad, node_grad = mx.grad(model, argnums=(0, 1, 2, 3))(
        public, history, enemies, nodes,
    )
    assert mx.all(mx.any(public_grad != 0, axis=1)).item()
    assert mx.all(mx.any(history_grad != 0, axis=1)).item()
    assert mx.any(enemy_grad != 0, axis=1).tolist() == [False, False, True]
    assert mx.any(node_grad != 0, axis=1).tolist() == [False, False, False, True]


def test_zero_layer_critic_width_one_preserves_the_public_entity_signal() -> None:
    mx.random.seed(13)
    model = CriticHead(1, 2, heads=1, layers=0, feed_forward_width=4, readout_layers=0)
    model.query = mx.zeros((1, 1))
    model.entity_projection.weight = mx.ones((1, 1))
    model.availability.bias = mx.zeros((1,))
    model.readout.weight = mx.ones((1, 1))
    model.survival_readout.weight = -model.readout.weight
    model.survival_readout.bias = mx.ones((1,))
    sections = (mx.zeros((0, 1)),) * 2
    inputs = (CriticInputs("d0", None, None, None, None, None),) * 2
    definitions = nn.Embedding(2, 1)

    baseline, positive = model(
        (mx.array([[0.0]]), mx.array([[1.0]])), sections, sections, sections, inputs, definitions,
    ).tolist()

    assert baseline == [0.0, 1.0]
    assert positive[0] > 0.0
    assert positive[1] == pytest.approx(1.0 - positive[0])


@pytest.mark.parametrize("readout_layers", [0, 1, 3])
def test_critic_has_independent_definition_transformer_and_readout_widths(readout_layers: int) -> None:
    mx.random.seed(5)
    model = CriticHead(16, 4, heads=2, layers=1, feed_forward_width=28, definition_width=6,
                       readout_hidden_width=12, readout_layers=readout_layers)
    definitions = nn.Embedding(16, 6)
    history = mx.ones((2, 16), dtype=mx.bfloat16)
    enemies, nodes = mx.ones((2, 16)), mx.ones((2, 16))
    public = mx.concatenate((enemies, nodes))
    inputs = CriticInputs("d0", _draw((0, 1), (0, 1)), 2, 3, _moves((1,), (0,)), _rooms((1,), (1,)))

    assert model.transformer is not None
    block = model.transformer.blocks[0]
    assert block.feed_forward_in.weight.shape == (2 * 28, 16)
    assert block.feed_forward_out.weight.shape == (16, 28)
    assert model.definition_projection.weight.shape == (16, 6)
    assert model.query.shape == (1, 16)
    assert model.history_projection.weight.shape == model.entity_projection.weight.shape == (16, 16)
    for readout in (model.readout, model.survival_readout):
        assert readout.weight.shape == (1, 12 if readout_layers else 16)
        assert readout.bias.item() == 0.0
        assert mx.abs(readout.weight).max().item() <= 0.01 * readout.weight.shape[1] ** -0.5

    def loss(head: CriticHead) -> mx.array:
        return head((public,), (history,), (enemies,), (nodes,), (inputs,), definitions)[0].sum()

    value, gradients = nn.value_and_grad(model, loss)(model)
    assert value.dtype == mx.float32 and abs(value.item()) < 0.05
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
    assert shapes["readout_hidden.weight"].shape == (24, 16)
    assert shapes["readout.weight"].shape == (1, 24)
    assert shapes["survival_readout.weight"].shape == (1, 24)
    assert shapes["transformer.blocks.0.feed_forward_in.weight"].shape == (2 * 24, 16)
    for (name, left), (other_name, right) in zip(shapes.items(), tree_flatten(explicit.parameters()), strict=True):
        assert name == other_name
        assert mx.array_equal(left, right).item()

    history = (mx.random.normal((1, 16), dtype=mx.bfloat16),)
    sections = (mx.zeros((0, 16)),)
    inputs = (CriticInputs("d0", _draw((1,), (1,)), 0, None, None, None),)
    definitions = nn.Embedding(4, 16)
    assert mx.array_equal(default(sections, history, sections, sections, inputs, definitions),
                          explicit(sections, history, sections, sections, inputs, definitions)).item()
