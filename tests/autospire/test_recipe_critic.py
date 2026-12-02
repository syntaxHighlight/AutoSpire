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
    model = CriticHead(12, 8, width=32, heads=2, layers=layers, hidden_width=24)
    definitions = nn.Embedding(4104, 12)
    query = mx.random.normal((12,)).astype(mx.bfloat16)
    enemies, nodes = mx.random.normal((3, 12)), mx.random.normal((4, 12))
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
        replace(present, enemy_moves=_moves((1, 2), (2, 0)), unknown_rooms=_rooms((1, 3), (1, 5))),
        present,
    )
    queries = (query,) * (len(inputs) - 1) + (-query,)
    enemy_sections = (enemies,) * (len(inputs) - 1) + (-enemies,)
    map_sections = (nodes,) * (len(inputs) - 1) + (-nodes,)
    batch = model(queries, enemy_sections, map_sections, inputs, definitions)
    assert batch.shape == (len(inputs),)
    assert batch.dtype == mx.float32
    values = batch.tolist()
    missing_value, empty_draw, empty_enemies, empty_rooms, present_value, *variants, reordered, changed_public = values
    assert all(value != pytest.approx(missing_value, abs=1e-6) for value in (empty_draw, empty_enemies, empty_rooms))
    assert all(value != pytest.approx(present_value, abs=1e-6) for value in (*variants, changed_public))
    assert reordered == pytest.approx(present_value, abs=1e-6)
    for query, enemies, nodes, item, value in zip(queries, enemy_sections, map_sections, inputs, values, strict=True):
        alone = model((query,), (enemies,), (nodes,), (item,), definitions)
        assert alone.item() == pytest.approx(value, abs=1e-6)


def test_critic_gradients_reach_shared_scene_rows_and_definition_embeddings() -> None:
    mx.random.seed(17)
    query = mx.random.normal((8,))
    enemies, nodes = mx.random.normal((3, 8)), mx.random.normal((4, 8))
    inputs = CriticInputs("d0", _draw((4097, 4098), (0, 1)), 4101, None, _moves((2,), (0,)), _rooms((3,), (1,)))

    class Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.definitions = nn.Embedding(4104, 8)
            self.scene = nn.Linear(8, 8)
            self.critic = CriticHead(8, 2, width=32, heads=2, layers=1, hidden_width=24)

        def __call__(self, query: mx.array, enemies: mx.array, nodes: mx.array) -> mx.array:
            value = self.critic((self.scene(query),), (self.scene(enemies),), (self.scene(nodes),), (inputs,),
                                self.definitions)[0]
            return mx.square(value - 2)

    model = Model()
    loss, gradients = nn.value_and_grad(model, model.__call__)(query, enemies, nodes)
    assert mx.isfinite(loss).item()
    assert mx.any(gradients["scene"]["weight"] != 0).item()
    definition_rows = mx.any(gradients["definitions"]["weight"] != 0, axis=1)
    assert np.flatnonzero(np.asarray(definition_rows)).tolist() == [4097, 4098, 4101]
    query_grad, enemy_grad, node_grad = mx.grad(model, argnums=(0, 1, 2))(query, enemies, nodes)
    assert mx.any(query_grad != 0).item()
    assert mx.any(enemy_grad != 0, axis=1).tolist() == [False, False, True]
    assert mx.any(node_grad != 0, axis=1).tolist() == [False, False, False, True]


def test_critic_width_one_preserves_the_public_query_signal() -> None:
    mx.random.seed(13)
    model = CriticHead(1, 2, width=1, heads=1, layers=2, hidden_width=4, readout_layers=0)
    model.query_projection.weight = mx.ones((1, 1))
    model.query_projection.bias = mx.zeros((1,))
    model.readout.weight = mx.ones((1, 1))
    sections = (mx.zeros((0, 1)),) * 2
    inputs = (CriticInputs("d0", None, None, None, None, None),) * 2
    definitions = nn.Embedding(2, 1)

    positive, negative = model((mx.array([100.0]), mx.array([-100.0])), sections, sections, inputs, definitions).tolist()

    assert positive > 0 > negative


@pytest.mark.parametrize("readout_layers", [0, 1, 3])
def test_critic_has_independent_definition_transformer_and_readout_widths(readout_layers: int) -> None:
    mx.random.seed(5)
    model = CriticHead(8, 4, width=16, heads=2, layers=1, hidden_width=24, definition_width=6,
                       transformer_feed_forward_width=28, readout_hidden_width=12, readout_layers=readout_layers)
    definitions = nn.Embedding(16, 6)
    query = mx.ones((8,), dtype=mx.bfloat16)
    enemies, nodes = mx.ones((2, 8)), mx.ones((2, 8))
    inputs = CriticInputs("d0", _draw((0, 1), (0, 1)), 2, 3, _moves((1,), (0,)), _rooms((1,), (1,)))

    assert model.transformer is not None
    block = model.transformer.blocks[0]
    assert block.feed_forward_in.weight.shape == (2 * 28, 16)
    assert block.feed_forward_out.weight.shape == (16, 28)
    assert model.definition_projection.weight.shape == (16, 6)
    assert model.query_projection.weight.shape == model.entity_projection.weight.shape == (16, 8)
    assert model.readout.weight.shape == (1, 12 if readout_layers else 16)
    assert model.readout.bias.item() == 0.0
    assert mx.abs(model.readout.weight).max().item() <= 0.01 * model.readout.weight.shape[1] ** -0.5

    def loss(head: CriticHead) -> mx.array:
        return head((query,), (enemies,), (nodes,), (inputs,), definitions)[0]

    value, gradients = nn.value_and_grad(model, loss)(model)
    assert value.dtype == mx.float32 and abs(value.item()) < 0.05
    hidden_gradients = [array for path, array in tree_flatten(gradients) if path.startswith("readout_hidden")]
    assert len(hidden_gradients) == 2 * readout_layers
    assert all(mx.any(gradient != 0).item() for gradient in hidden_gradients)
    assert mx.any(gradients["definition_projection"]["weight"] != 0).item()


def test_explicit_critic_defaults_preserve_parameters_and_output() -> None:
    mx.random.seed(19)
    default = CriticHead(8, 4, width=16, heads=2, layers=1, hidden_width=24)
    mx.random.seed(19)
    explicit = CriticHead(8, 4, width=16, heads=2, layers=1, hidden_width=24, definition_width=8,
                          transformer_feed_forward_width=24, readout_hidden_width=24, readout_layers=1)
    shapes = dict(tree_flatten(default.parameters()))
    assert shapes["readout_hidden.weight"].shape == (24, 16)
    assert shapes["readout.weight"].shape == (1, 24)
    assert shapes["transformer.blocks.0.feed_forward_in.weight"].shape == (2 * 24, 16)
    for (name, left), (other_name, right) in zip(shapes.items(), tree_flatten(explicit.parameters()), strict=True):
        assert name == other_name
        assert mx.array_equal(left, right).item()

    query = (mx.random.normal((8,), dtype=mx.bfloat16),)
    sections = (mx.zeros((0, 8)),)
    inputs = (CriticInputs("d0", _draw((1,), (1,)), 0, None, None, None),)
    definitions = nn.Embedding(4, 8)
    assert mx.array_equal(default(query, sections, sections, inputs, definitions),
                          explicit(query, sections, sections, inputs, definitions)).item()
