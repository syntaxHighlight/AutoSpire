from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from itertools import accumulate

import numpy as np
import pytest
import torch
from numpy.typing import NDArray
from torch import nn

from autospire.config import CharacterExpertsConfig, CriticConfig
from autospire.recipes import (
    DecisionRecipes,
    RecipeAction,
    RecipeOperand,
    RecipeRelation,
    RecipeRoutes,
    RecipeRows,
)
from autospire.representation.critic_inputs import (
    CriticDrawOrder,
    CriticEnemyMoves,
    CriticInputs,
    CriticUnknownRooms,
)
from autospire.representation.packing import CriticTokenKind, pack_critic_batch
from autospire.representation.recipe_steps import PreparedRecipeDecision
from autospire.representation.scene_schema import OPERATIONS, ROLES
from autospire.torch_model.critic import (
    CriticHead,
    PreparedCriticBatch,
)
from autospire.torch_model.recipe_policy import RecipePolicy, RecipeStep
from kernels.torch_device import default_device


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
    public_entities: Sequence[torch.Tensor],
    enemy_sections: Sequence[torch.Tensor],
    map_sections: Sequence[torch.Tensor],
    inputs: Sequence[CriticInputs],
    definition_embedding: nn.Embedding,
) -> torch.Tensor:
    device = model.query.device
    starts = tuple(accumulate((len(rows) for rows in public_entities), initial=0))
    packed_visible = torch.cat(list(public_entities), dim=0)
    enemy_anchors = [
        enemies[torch.as_tensor(entry.enemy_moves.enemy_row.astype(np.int64), device=device)]
        for entry, enemies in zip(inputs, enemy_sections, strict=True)
        if entry.enemy_moves is not None and entry.enemy_moves.enemy_row.size
    ]
    room_anchors = [
        nodes[torch.as_tensor(entry.unknown_rooms.map_node_row.astype(np.int64), device=device)]
        for entry, nodes in zip(inputs, map_sections, strict=True)
        if entry.unknown_rooms is not None and entry.unknown_rooms.map_node_row.size
    ]
    layout = model.plan_batch(
        starts, inputs, characters=("Ironclad",) * len(inputs), scene_kinds=(0,) * len(inputs),
        ascensions=(9,) * len(inputs), acts=(1,) * len(inputs),
    )
    transfer = layout.stage(device)
    batch = layout.bind(device, None if transfer is None else transfer.bind(device))
    return model.forward_prepared(
        batch, packed_visible,
        torch.cat(enemy_anchors, dim=0) if enemy_anchors else None,
        torch.cat(room_anchors, dim=0) if room_anchors else None,
        definition_embedding,
    )


def test_critic_pools_each_type_per_decision_and_retains_private_signals() -> None:
    device = default_device()
    torch.manual_seed(42)
    model = CriticHead(32, 8, heads=2, layers=1, feed_forward_width=24, definition_width=12).to(device)
    # Use an unscaled readout to resolve individual token effects in this test.
    with torch.no_grad():
        model.readout.weight.mul_(100.0)
    definitions = nn.Embedding(4104, 12).to(device)
    # Even when public embeddings match, changing the referenced row should matter.
    enemies = torch.randn((1, 32), device=device).expand(3, 32)
    nodes = torch.randn((1, 32), device=device).expand(4, 32)
    public = torch.cat((enemies, nodes, torch.randn((5, 32), device=device)), dim=0)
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
    )
    public_rows = (public,) * (len(inputs) - 1) + (public[:7],)
    enemy_sections = (enemies,) * len(inputs)
    map_sections = (nodes,) * len(inputs)
    batch = _forward_critic(model, public_rows, enemy_sections, map_sections, inputs, definitions)
    assert batch.value_logits.shape == (len(inputs), model.hl_gauss_bins)
    assert batch.win_logit.shape == (len(inputs),)
    assert batch.value_logits.dtype == torch.float32
    expected_v = model.expected_value(batch)
    assert expected_v.shape == (len(inputs),)
    values = expected_v.detach().cpu().tolist()
    missing_value, empty_draw, empty_enemies, empty_rooms, present_value, *variants = values
    reordered, changed_public = variants[-2:]
    assert all(value != pytest.approx(missing_value, abs=1e-6) for value in (empty_draw, empty_enemies, empty_rooms))
    for name, value in zip((*changed, "public rows"),
                           (*variants[:-2], changed_public), strict=True):
        assert value != pytest.approx(present_value, abs=1e-6), name
    assert reordered == pytest.approx(present_value, abs=1e-6)
    for rows, item, value in zip(public_rows, inputs, values, strict=True):
        alone = model.expected_value(_forward_critic(model, (rows,), (enemies,), (nodes,), (item,), definitions))
        assert alone[0].detach().cpu().tolist() == pytest.approx(value, abs=1e-6)


def test_critic_stop_gradient_switch_controls_shared_trunk_and_embeddings() -> None:
    device = default_device()
    torch.manual_seed(17)
    inputs = CriticInputs("d0", _draw((4097, 4098), (0, 1)), _encounters(4101, 4102), _encounters(4103),
                          _moves((2, 0), (0, 1)), _rooms((3, 2), (1, 5)))

    # 1. stop_gradient=True isolates public/enemies/nodes/definitions from Critic gradients.
    enemies = torch.randn((3, 32), device=device, requires_grad=True)
    nodes = torch.randn((4, 32), device=device, requires_grad=True)
    public = torch.cat((enemies.detach(), nodes.detach(), torch.randn((5, 32), device=device)), dim=0).requires_grad_(True)
    definitions = nn.Embedding(4104, 8).to(device)
    critic_stopped = CriticHead(
        32, 2, heads=2, layers=2, feed_forward_width=24, definition_width=8,
        compute_dtype=torch.bfloat16, config=CriticConfig(layers=2, stop_gradient=True),
    ).to(device)
    out = _forward_critic(critic_stopped, (public,), (enemies,), (nodes,), (inputs,), definitions)
    assert out.value_logits.shape == (1, critic_stopped.hl_gauss_bins)
    assert out.win_logit.shape == (1,) and out.floors_logit.shape == (1,) and out.hp_logit.shape == (1,)
    loss = (
        critic_stopped.hl_gauss_loss(out.value_logits, torch.tensor([2.5], device=device)).mean()
        + torch.nn.functional.binary_cross_entropy_with_logits(out.win_logit, torch.tensor([1.0], device=device))
        + out.floors_logit.square().mean() + out.hp_logit.square().mean()
    )
    assert torch.isfinite(loss).item()
    loss.backward()
    assert critic_stopped.query.grad is not None and torch.any(critic_stopped.query.grad != 0).item()
    assert definitions.weight.grad is None
    assert public.grad is None and enemies.grad is None and nodes.grad is None
    for layer in (critic_stopped.readout, critic_stopped.win_head, critic_stopped.floors_head, critic_stopped.hp_head,
                  critic_stopped.entity_projection, critic_stopped.definition_projection,
                  critic_stopped.enemy_move, critic_stopped.room_kind):
        assert layer.weight.grad is not None and torch.any(layer.weight.grad != 0).item()

    # 2. stop_gradient=False (V6 default) flows Critic gradients into shared public representations.
    enemies2 = torch.randn((3, 32), device=device, requires_grad=True)
    nodes2 = torch.randn((4, 32), device=device, requires_grad=True)
    public2 = torch.cat((enemies2.detach(), nodes2.detach(), torch.randn((5, 32), device=device)), dim=0).requires_grad_(True)
    definitions2 = nn.Embedding(4104, 8).to(device)
    critic_shared = CriticHead(
        32, 2, heads=2, layers=2, feed_forward_width=24, definition_width=8,
        compute_dtype=torch.bfloat16, config=CriticConfig(layers=2, stop_gradient=False),
    ).to(device)
    out2 = _forward_critic(critic_shared, (public2,), (enemies2,), (nodes2,), (inputs,), definitions2)
    (critic_shared.hl_gauss_loss(out2.value_logits, torch.tensor([3.0], device=device)).mean()
     + out2.win_logit.square().mean()).backward()
    assert public2.grad is not None and torch.any(public2.grad != 0).item()
    assert enemies2.grad is not None and torch.any(enemies2.grad != 0).item()
    assert nodes2.grad is not None and torch.any(nodes2.grad != 0).item()
    # Privileged-only definition lookups stay detached so private info never leaks into Actor embeddings.
    assert definitions2.weight.grad is None

    # 3. Zero-init per-(character, ascension) residual causes zero perturbation at initialization.
    assert torch.count_nonzero(critic_shared.character_ascension_residual.weight).item() == 0


@pytest.mark.parametrize("readout_layers", [0, 1, 3])
def test_critic_has_independent_definition_transformer_and_readout_widths(readout_layers: int) -> None:
    device = default_device()
    torch.manual_seed(5)
    model = CriticHead(
        16, 4, heads=2, layers=1, feed_forward_width=28, definition_width=6,
        readout_hidden_width=12, readout_layers=readout_layers,
    ).to(device)
    definitions = nn.Embedding(16, 6).to(device)
    enemies, nodes = torch.ones((2, 16), device=device), torch.ones((2, 16), device=device)
    public = torch.cat((enemies, nodes), dim=0)
    inputs = CriticInputs("d0", _draw((0, 1), (0, 1)), _encounters(2), _encounters(3),
                          _moves((1,), (0,)), _rooms((1,), (1,)))

    block = model.transformer.blocks[0]
    assert block.feed_forward_in.weight.shape == (28, 16)
    assert block.feed_forward_out.weight.shape == (16, 28)
    assert isinstance(model.definition_projection, nn.Linear)
    assert model.definition_projection.weight.shape == (16, 6)
    assert model.query.shape == (1, 16)
    assert model.entity_projection.weight.shape == (16, 16)
    assert model.readout.weight.shape == (model.hl_gauss_bins, 12 if readout_layers else 16)
    assert torch.all(model.readout.bias == 0.0).item()
    assert model.readout.weight.abs().max().item() <= 0.01 * model.readout.weight.shape[1] ** -0.5

    model.zero_grad()
    out = _forward_critic(model, (public,), (enemies,), (nodes,), (inputs,), definitions)
    value = model.hl_gauss_loss(out.value_logits, torch.tensor([2.0], dtype=torch.float32, device=device)).mean()
    assert value.dtype == torch.float32 and torch.isfinite(value).item() and value.item() > 0.0
    value.backward()
    hidden_gradients = [
        param.grad for name, param in model.named_parameters() if name.startswith("readout_blocks")
    ]
    assert len(hidden_gradients) == readout_layers
    assert all(grad is not None and torch.any(grad != 0).item() for grad in hidden_gradients)
    assert model.definition_projection.weight.grad is not None
    assert torch.any(model.definition_projection.weight.grad != 0).item()


def test_explicit_critic_defaults_preserve_parameters_and_output() -> None:
    device = default_device()
    torch.manual_seed(19)
    default = CriticHead(16, 4, heads=2, feed_forward_width=24).to(device)
    torch.manual_seed(19)
    explicit = CriticHead(
        16, 4, heads=2, layers=4, feed_forward_width=24, definition_width=16,
        readout_hidden_width=24, readout_layers=1,
    ).to(device)
    shapes = dict(default.named_parameters())
    assert default.character_embedding.embedding_dim == 16
    assert isinstance(default.definition_projection, nn.Identity)
    assert "definition_projection.weight" not in shapes
    assert shapes["readout_blocks.0.weight"].shape == (24, 16)
    assert shapes["readout.weight"].shape == (128, 24)
    assert shapes["transformer.blocks.0.feed_forward_in.weight"].shape == (24, 16)
    for (name, left), (other_name, right) in zip(shapes.items(), explicit.named_parameters(), strict=True):
        assert name == other_name
        assert torch.equal(left, right)

    sections = (torch.zeros((0, 16), device=device),)
    inputs = (CriticInputs("d0", _draw((1,), (1,)), _encounters(0), None, None, None),)
    definitions = nn.Embedding(4, 16).to(device)
    out_def = _forward_critic(default, sections, sections, sections, inputs, definitions)
    out_exp = _forward_critic(explicit, sections, sections, sections, inputs, definitions)
    assert torch.equal(out_def.value_logits, out_exp.value_logits)
    assert torch.equal(out_def.win_logit, out_exp.win_logit)


@pytest.mark.parametrize("layers", [1, 2])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_critic_forward_packed_matches_per_frame_call_and_gradients(layers: int, dtype: torch.dtype) -> None:
    device = default_device()
    torch.manual_seed(91)
    model = CriticHead(
        32, 8, heads=2, layers=layers, feed_forward_width=48, definition_width=16, compute_dtype=dtype,
    ).to(device)
    definitions = nn.Embedding(4104, 16).to(device)
    e0 = torch.randn((7, 32), device=device).to(dtype)  # visible scene rows (7)
    e1 = torch.randn((5, 32), device=device).to(dtype)  # visible scene rows (5)
    e2 = torch.randn((6, 32), device=device).to(dtype)  # visible scene rows (6)
    inputs = (
        CriticInputs("d0", _draw((4097, 4098), (0, 1)), _encounters(4100), None,
                     _moves((1, 0), (2, 3)), _rooms((2, 0), (1, 5))),
        CriticInputs("d1", None, None, _encounters(4101, 4102), _moves((0,), (1,)), None),
        CriticInputs("d2", _draw((4099,), (2,)), None, None, None, _rooms((3, 1), (2, 4))),
    )

    def _run(
        vis: torch.Tensor, starts: tuple[int, ...], enemies: torch.Tensor | None,
        rooms: torch.Tensor | None, inp: Sequence[CriticInputs],
    ) -> torch.Tensor:
        layout = model.plan_batch(
            starts, inp, characters=("Ironclad",) * len(inp), scene_kinds=(0,) * len(inp),
            ascensions=(9,) * len(inp), acts=(1,) * len(inp),
        )
        transfer = layout.stage(device)
        batch = layout.bind(device, None if transfer is None else transfer.bind(device))
        return model.forward_prepared(batch, vis, enemies, rooms, definitions).value_logits

    def ref_fn(all_ent: torch.Tensor) -> torch.Tensor:
        return torch.cat([
            _run(all_ent[:7], (0, 7), torch.stack((all_ent[1], all_ent[0])),
                 torch.stack((all_ent[4], all_ent[2])), inputs[:1]),
            _run(all_ent[7:12], (0, 5), all_ent[8:9], None, inputs[1:2]),
            _run(all_ent[12:], (0, 6), None, torch.stack((all_ent[15], all_ent[13])),
                 inputs[2:]),
        ], dim=0)

    def packed_fn(all_ent: torch.Tensor) -> torch.Tensor:
        packed_enemies = torch.stack((all_ent[1], all_ent[0], all_ent[8]))
        packed_rooms = torch.stack((all_ent[4], all_ent[2], all_ent[15], all_ent[13]))
        return _run(all_ent, (0, 7, 12, 18), packed_enemies, packed_rooms, inputs)

    packed_ent = torch.cat((e0, e1, e2), dim=0)
    params = (model.query, model.entity_projection.weight, model.readout.weight)
    expected = ref_fn(packed_ent)
    g_ref = torch.autograd.grad(expected.sum(), params)
    actual = packed_fn(packed_ent)
    g_act = torch.autograd.grad(actual.sum(), params)

    tol = 1e-5 if dtype == torch.float32 else 1e-3
    np.testing.assert_allclose(actual.detach().cpu().numpy(), expected.detach().cpu().numpy(), atol=tol, rtol=tol)
    for left, right in zip(g_act, g_ref, strict=True):
        np.testing.assert_allclose(
            left.detach().float().cpu().numpy(), right.detach().float().cpu().numpy(), atol=tol, rtol=tol,
        )


def test_pack_critic_batch_unpacks_individual_tokens_including_hidden_map_nodes() -> None:
    entry0 = CriticInputs(
        "d0",
        _draw((10, 11), (0, 1)),
        _encounters(20, 21),
        _encounters(30),
        _moves((0, 1), (2, 3)),
        _rooms((0,), (1,)),
    )
    entry1 = CriticInputs("d1", None, None, None, None, None)
    assert entry0.planning(hidden_map_count=0) == (2 + 8, 8)
    assert entry0.planning(hidden_map_count=2) == (2 + 8 + 2, 8 + 2)
    packed = pack_critic_batch(
        (0, 3, 5),
        (entry0, entry1),
        hidden_map_counts=np.array([2, 1], dtype=np.int32),
        hidden_map_local_rows=np.array([1, 2, 0], dtype=np.uint32),
    )
    # Decision 0: 3 public + 2 (query+avail) + 8 records + 2 hidden_map = 15
    # Decision 1: 2 public + 2 (query+avail) + 0 records + 1 hidden_map = 5
    assert packed.lengths.tolist() == [15, 5]
    assert packed.starts.tolist() == [0, 15, 20]
    assert packed.availability.shape == (2, 2 * len(CriticTokenKind))
    assert packed.private_slots.size == 11
    assert packed.private_kinds.tolist() == [
        CriticTokenKind.DRAW, CriticTokenKind.DRAW,
        CriticTokenKind.NORMAL_ENCOUNTER, CriticTokenKind.NORMAL_ENCOUNTER,
        CriticTokenKind.ELITE_ENCOUNTER,
        CriticTokenKind.ENEMY_MOVE, CriticTokenKind.ENEMY_MOVE,
        CriticTokenKind.UNKNOWN_ROOM,
        CriticTokenKind.HIDDEN_MAP_NODE, CriticTokenKind.HIDDEN_MAP_NODE,
        CriticTokenKind.HIDDEN_MAP_NODE,
    ]
    assert packed.private_slots.tolist() == [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 19]
    assert packed.hidden_map_local_rows is not None
    assert packed.hidden_map_local_rows.tolist() == [1, 2, 0]


def _rows(*ids: int) -> RecipeRows:
    return RecipeRows(
        len(ids),
        np.arange(len(ids) + 1, dtype=np.uint32),
        np.array(ids, dtype=np.uint32),
        None,
    )


def _decode(
    entities: RecipeRows, routes: RecipeRoutes, *relations: RecipeRelation,
    sections: Sequence[tuple[str, int]] = (),
    critic: Sequence[tuple[int, int, int]] | None = None,
) -> DecisionRecipes:
    from autospire.engine.training_vocabulary import SECTIONS
    from tests.autospire._native_support import native_decision

    valid_sec = frozenset(SECTIONS)
    op_alias = {"end": "end_turn", "play": "play_card", "use": "play_card", "wait": "end_turn", "leave": "leave_room"}
    actions = tuple(
        RecipeAction(op_alias.get(a.operation, a.operation), a.command_ordinal, a.operands)
        for a in routes.actions
    )
    return native_decision(
        "decision",
        entities,
        sections=tuple((name if name in valid_sec else "other", count) for name, count in sections),
        relations=relations,
        actions=actions,
        critic=critic,
    )


def _self_step(
    frame: DecisionRecipes,
    command_ordinal: int = 0,
    *,
    character: str | None = None,
    prepared: PreparedRecipeDecision | None = None,
) -> RecipeStep:
    from tests.autospire._native_support import native_decision, native_step

    after = native_decision(
        f"{frame.revision}_after",
        frame.entities,
        sections=frame.sections,
        relations=tuple(frame.relations),
        actions=frame.routes.actions if frame.routes is not None else (),
    )
    return native_step(frame, after, command_ordinal, prepared=prepared, character=character)


def test_critic_uses_current_step_metadata_even_when_actor_has_no_experts() -> None:
    from autospire.engine.native import load_native_extension
    from autospire.engine.native_frame import BorrowedFrame
    from autospire.representation.scene_schema import SECTIONS
    from tests.autospire._native_support import test_vocab

    torch.manual_seed(31)
    model = RecipePolicy(8, 16, operations=OPERATIONS, roles=ROLES, heads=2)
    frame = BorrowedFrame(load_native_extension().make_test_frame(
        test_vocab()._raw, sections=[(SECTIONS.index("player"), 1)], offsets=[0, 1], indices=[1],
        operations=[OPERATIONS.index("end_turn")], scene_kind=3, act=2, ascension=10,
    ))
    decision = frame.decision("before")
    # Cached public Actor features are character-independent. The Critic still needs the run identity.
    prepared = model.prepare_decision(decision)
    steps = tuple(_self_step(decision, character=ch, prepared=prepared) for ch in ("Silent", "Defect"))
    private = (frame.critic("before"),) * 2
    requests = ((steps, (1, 0), (False, False)),)
    packed = model._prepare_critic_inputs(steps, private)
    assert packed.batch.character_ids.tolist() == [1, 2]
    assert packed.batch.scene_kinds.tolist() == [3, 3]
    assert packed.batch.ascensions.tolist() == [10, 10]
    assert packed.batch.acts.tolist() == [2, 2]
    frozen, _ = model.training_critic_values(requests, critic_inputs=private)
    out = model.training_batch_losses(requests, critic_inputs=private).critic_output
    assert out is not None
    expected_v = model.critic.expected_value(out)
    assert not torch.isclose(expected_v[0], expected_v[1])
    torch.testing.assert_close(expected_v, frozen)
    torch.testing.assert_close(expected_v, model.critic.expected_value(model._critic_from_prepared(packed)).flip(0))


def test_critic_conditions_query_on_character_in_original_batch_order() -> None:
    from autospire.representation.scene_schema import OPERATIONS, ROLES

    torch.manual_seed(322)
    model = RecipePolicy(
        8, 16, operations=OPERATIONS, roles=ROLES, heads=2,
        character_experts=CharacterExpertsConfig("A", 8, 8, ("Ironclad", "Silent", "Defect")),
    )
    assert len(model.critic.transformer.blocks) == 4
    embedding = model.critic.character_embedding
    assert embedding.weight.shape == (4, 16)
    frame = _decode(_rows(1, 2), RecipeRoutes((RecipeAction("end_turn", 0, ()),)))
    names = ("Silent", "Ironclad", "SILENT")
    steps = tuple(_self_step(frame, 0, character=name) for name in names)
    requests = ((steps, (0, 1, 2), (False,) * 3),)
    inputs = (CriticInputs(frame.revision, None, None, None, None, None),) * 3
    frozen, _ = model.training_critic_values(requests, critic_inputs=inputs)
    assert not frozen.requires_grad
    out = model.training_batch_losses(requests, critic_inputs=inputs).critic_output
    assert out is not None
    expected_v = model.critic.expected_value(out)
    torch.testing.assert_close(expected_v, frozen)
    torch.testing.assert_close(expected_v[0], expected_v[2])
    assert not torch.allclose(expected_v[0], expected_v[1])
    # Only Silent contributes to this loss. Its additive embedding receives
    # exactly the same adjoint as the global value query.
    expected_v[2].square().sum().backward()
    assert embedding.weight.grad is not None and model.critic.query.grad is not None
    assert embedding.weight.grad.count_nonzero(dim=1).bool().tolist() == [False, True, False, False]
    torch.testing.assert_close(embedding.weight.grad[1], model.critic.query.grad[0])


def test_critic_reuses_visible_relation_encoded_scene_and_hidden_room_anchors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    device = default_device()
    torch.manual_seed(901)
    model = RecipePolicy(8, 8, operations=OPERATIONS, roles=ROLES, critic=CriticConfig(layers=1)).to(device)
    # Amplify readout weights so small relation-encoded differences are clearly resolved.
    with torch.no_grad():
        model.critic.readout.weight.mul_(50.0)

    # Combat hides map_nodes(4,5) from scene tokens while unknown_rooms still references them.
    frame = _decode(
        _rows(0, 1, 2, 3, 4, 5), RecipeRoutes((RecipeAction("end", 0, ()),)),
        sections=(("context", 1), ("combat", 1), ("hand", 2), ("map_nodes", 2)),
        critic=[(4, 0, 1), (4, 1, 2)],
    )
    step = _self_step(frame, 0)
    private = CriticInputs(
        frame.revision, None, None, None, None,
        CriticUnknownRooms(np.array([0, 1], dtype=np.uint32), np.array([1, 2], dtype=np.uint8)),
    )
    requests = (((step,), (0,), (False,)),)
    assert step.scene.token_count == 4
    item = model.prepare_decision(frame)
    expected_visible = model.decisions((item,), online=False)[0].context_tokens
    evaluate_packed = CriticHead.forward_prepared
    seen_visible_rows: list[bool] = []

    def inspect_packed_inputs(
        head: CriticHead, batch: PreparedCriticBatch, packed_visible: torch.Tensor,
        enemy_anchors: torch.Tensor | None, room_anchors: torch.Tensor | None,
        definitions: nn.Embedding, **kwargs,
    ) -> torch.Tensor:
        assert batch.packed.public_slots is not None and len(batch.packed.public_slots) == 5
        assert packed_visible.shape == expected_visible.shape
        assert torch.allclose(packed_visible, expected_visible, atol=1e-5)
        seen_visible_rows.append(True)
        # Hidden map_nodes(4, 5) were still embedded on demand as Critic room anchors.
        assert room_anchors is not None and room_anchors.shape == (2, 8)
        return evaluate_packed(
            head, batch, packed_visible, enemy_anchors, room_anchors, definitions, **kwargs,
        )

    with monkeypatch.context() as scoped:
        scoped.setattr(CriticHead, "forward_prepared", inspect_packed_inputs)
        prediction = model.training_batch_losses(
            requests, critic_inputs=(private,), critic_trunk_grad=False,
        ).critic_output
    assert seen_visible_rows == [True]
    assert prediction is not None and prediction.value_logits.shape == (1, model.critic.hl_gauss_bins)
    work, = model.training_memory_work((step,), include_policy=(False,))
    assert (work.scene_rows, work.scene_pairs, work.root_score_bytes, work.public_rows) == (0, 0, 0, 5)
    assert work.critic_tokens == work.critic_pool_records == 0

    # With critic_trunk_grad=False, a forced decision trains only the Critic.
    prediction.value_logits.sum().backward()
    assert all(p.grad is None for name, p in model.named_parameters() if not name.startswith("critic."))
    assert model.critic.readout.weight.grad is not None
    assert torch.any(model.critic.readout.weight.grad != 0).item()

    # Swapping a power relation between two identical enemies must change the Critic value!
    base_routes = RecipeRoutes((RecipeAction("end_turn", 0, ()),))
    swap_model = RecipePolicy(
        8, 8, operations=OPERATIONS, roles=ROLES, critic=CriticConfig(layers=1),
    ).to(device)
    with torch.no_grad():
        swap_model.critic.readout.weight.mul_(100.0)
    # Player(0), Enemy A(1)=id2, Enemy B(2)=id2, Power X(3)=id5, Power Y(4)=id6
    f1 = _decode(_rows(0, 2, 2, 5, 6), base_routes,
                 RecipeRelation(0, 3, "power", None),
                 RecipeRelation(1, 4, "power", None),
                 sections=(("combat", 1), ("enemies", 2), ("powers", 2)))
    f2 = _decode(_rows(0, 2, 2, 5, 6), base_routes,
                 RecipeRelation(0, 4, "power", None),
                 RecipeRelation(1, 3, "power", None),
                 sections=(("combat", 1), ("enemies", 2), ("powers", 2)))
    s1 = _self_step(f1, 0)
    s2 = _self_step(f2, 0)
    c_in = CriticInputs("r", None, None, None, None, None)
    v1, _ = swap_model.training_critic_values((((s1,), (0,), (False,)),), critic_inputs=(c_in,))
    v2, _ = swap_model.training_critic_values((((s2,), (0,), (False,)),), critic_inputs=(c_in,))
    assert not torch.allclose(v1, v2, atol=1e-5)


def test_critic_keeps_unknown_room_preview_and_omits_unpreviewed_hidden_map_nodes() -> None:
    device = default_device()
    torch.manual_seed(905)
    model = RecipePolicy(8, 8, operations=OPERATIONS, roles=ROLES, critic=CriticConfig(layers=1)).to(device)
    # Combat hides all 3 map_nodes(3, 4, 5). unknown_rooms references local row 0 (kept);
    # unpreviewed local rows 1 and 2 are omitted by lean V8 Critic.
    frame = _decode(
        _rows(0, 1, 2, 3, 4, 5), RecipeRoutes((RecipeAction("end", 0, ()),)),
        sections=(("context", 1), ("combat", 1), ("hand", 1), ("map_nodes", 3)),
        critic=[(4, 0, 1)],
    )
    step = _self_step(frame, 0)
    private = CriticInputs(
        frame.revision, None, None, None, None,
        CriticUnknownRooms(np.array([0], dtype=np.uint32), np.array([1], dtype=np.uint8)),
    )
    prepared = model._prepare_critic_inputs((step,), (private,))
    assert prepared.hidden_map_nodes is None
    assert prepared.room_hidden is not None and prepared.room_hidden.shape == (1, 8)
    packed = prepared.batch.packed
    assert packed.hidden_map_local_rows is None
    assert packed.private_kinds.tolist() == [CriticTokenKind.UNKNOWN_ROOM]
    out = model._critic_from_prepared(prepared)
    assert out.value_logits.shape == (1, model.critic.hl_gauss_bins) and out.value_logits.dtype == torch.float32
    assert torch.isfinite(out.value_logits).all()


def test_forced_decision_critic_loss_leaves_all_actor_gradients_absent() -> None:
    torch.manual_seed(902)
    model = RecipePolicy(
        8, 8, operations=OPERATIONS, roles=ROLES,
        critic=CriticConfig(layers=2, readout_layers=2, stop_gradient=True), critic_move_count=2,
    )
    frame = _decode(
        _rows(0, 1, 2, 3, 4), RecipeRoutes((RecipeAction("end", 0, ()),)),
        sections=(("context", 1), ("combat", 1), ("enemies", 2), ("map_nodes", 1)),
        critic=[(3, 1, 0), (3, 0, 1), (4, 0, 1)],
    )
    step = _self_step(frame, 0)
    inputs = (
        CriticInputs(
            frame.revision, _draw((5,), (1,)), _encounters(6), _encounters(7),
            _moves((1, 0), (0, 1)), _rooms((0,), (1,)),
        ),
    )
    requests = (((step,), (0,), (False,)),)
    frozen, _ = model.training_critic_values(requests, critic_inputs=inputs)
    assert not frozen.requires_grad

    out = model.training_batch_losses(requests, critic_inputs=inputs).critic_output
    assert out is not None
    torch.testing.assert_close(model.critic.expected_value(out), frozen)
    model.critic.hl_gauss_loss(out.value_logits, torch.tensor([2.0])).mean().backward()
    assert model.critic.query.grad is not None and model.critic.query.grad.count_nonzero()
    assert all(p.grad is None for name, p in model.named_parameters() if not name.startswith("critic."))


def test_joint_critic_and_policy_loss_preserves_actor_gradients_for_shared_definitions() -> None:
    torch.manual_seed(904)
    model = RecipePolicy(8, 8, operations=OPERATIONS, roles=ROLES, critic=CriticConfig(layers=1, stop_gradient=True))
    frame = _decode(
        _rows(0, 1, 2, 3),
        RecipeRoutes((RecipeAction("end_turn", 0, ()), RecipeAction("leave_room", 1, ()))),
        sections=(("context", 1), ("combat", 1), ("enemies", 2)),
    )
    step = _self_step(frame, 0)
    private = (CriticInputs(frame.revision, _draw((2, 5), (0, 1)), _encounters(6), None, None, None),)
    requests = (((step,), (0,), (True,)),)
    target = torch.tensor([1.0])

    def run_grads(include_policy: bool, include_critic: bool) -> dict[str, torch.Tensor]:
        model.zero_grad()
        losses = model.training_batch_losses(
            requests, critic_inputs=private if include_critic else None,
        )
        total = torch.tensor(0.0)
        if include_policy:
            total = total - losses.log_probs.sum()
        if include_critic:
            assert losses.critic_output is not None
            total = total + torch.nn.functional.binary_cross_entropy_with_logits(losses.critic_output.win_logit, target)
        total.backward()
        return {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None}

    actor_only = run_grads(True, False)
    critic_only = run_grads(False, True)
    joint = run_grads(True, True)
    assert actor_only["entities.embedding.weight"][2].count_nonzero()
    assert not joint["entities.embedding.weight"][5:7].count_nonzero()
    assert critic_only and all(name.startswith("critic.") for name in critic_only)
    assert joint.keys() == actor_only.keys() | critic_only.keys()
    for key, expected in (actor_only | critic_only).items():
        torch.testing.assert_close(joint[key], expected, rtol=1e-5, atol=1e-7, msg=key)


def test_frozen_critic_restores_mixed_hidden_and_visible_anchors() -> None:
    device = default_device()
    model = RecipePolicy(
        8, 16, operations=OPERATIONS, roles=ROLES, heads=2, compute_dtype=torch.bfloat16,
        critic=CriticConfig(layers=2), critic_move_count=3,
    ).to(device)
    # Only map node 1 is a legal choice. Nodes 0 and 2 are hidden during combat.
    frame = _decode(
        _rows(0, 1, 2, 3, 4, 5),
        RecipeRoutes((RecipeAction("use", 0, (RecipeOperand("target", "row", 4),)),)),
        sections=(("combat", 1), ("enemies", 2), ("map_nodes", 3)),
        critic=[(3, 1, 1), (3, 0, 2), (4, 2, 1), (4, 1, 3), (4, 0, 4)],
    )
    step = _self_step(frame, 0)
    private = CriticInputs(
        frame.revision, None, None, None, _moves((1, 0), (1, 2)), _rooms((2, 1, 0), (1, 3, 4)),
    )
    with model.frozen_weights():
        packed = model._prepare_critic_inputs((step,), (private,))
        cat_ids = torch.zeros((6, 32), device=device, dtype=torch.int32)
        cat_ids[:, 0] = torch.arange(6, device=device, dtype=torch.int32)
        zeros_id = torch.zeros((6, 32), device=device, dtype=torch.int32)
        zeros_val = torch.zeros((6, 32), device=device, dtype=torch.float32)
        entities = model.entities.encode_flat(cat_ids, zeros_id, zeros_val)
    visible = packed.packed_visible
    entities = entities.to(visible.dtype)
    assert visible.shape == (5, 16)
    assert packed.enemy_indices is not None and packed.room_visible_src is not None
    assert packed.room_hidden is not None and packed.room_order is not None
    torch.testing.assert_close(visible.index_select(0, packed.enemy_indices), torch.stack((visible[3], visible[2])))
    rooms = torch.cat((visible.index_select(0, packed.room_visible_src), packed.room_hidden)).index_select(0, packed.room_order)
    torch.testing.assert_close(rooms, torch.stack((entities[5], visible[4], entities[3])))
    assert not visible.requires_grad and not model.scene.cuda_graph_stats()["captures"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Critic BF16 fusion requires CUDA")
def test_cuda_frozen_critic_projection_norm_matches_eager(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(587)
    model = RecipePolicy(
        8, 64, operations=OPERATIONS, roles=ROLES, heads=2, schedule="AB",
        compute_dtype=torch.bfloat16, critic=CriticConfig(layers=2),
    ).cuda()
    frame = _decode(_rows(1, 2, 3, 4), RecipeRoutes((RecipeAction("end", 0, ()),)))
    step = _self_step(frame, 0)
    private = CriticInputs(frame.revision, None, None, None, None, None)

    def evaluate() -> tuple[torch.Tensor, torch.Tensor]:
        prepared = model._prepare_critic_inputs((step,), (private,))
        return prepared.packed_visible, model._critic_from_prepared(prepared)

    monkeypatch.setenv("AUTOSPIRE_CUDA_TRITON_KERNELS", "1")
    with model.frozen_weights():
        with monkeypatch.context() as patch:
            patch.setattr("autospire.torch_model.layers.use_scene_kernels", lambda device: False)
            expected = evaluate()
        actual = evaluate()
    torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("layers", [1, 2, 3])
def test_cross_attention_critic_skips_public_ffn_and_propagates_kv_gradients(layers: int) -> None:
    torch.manual_seed(601 + layers)
    critic = CriticHead(16, 4, heads=2, layers=layers, feed_forward_width=32, trunk_grad_scale=1.0)
    definitions = nn.Embedding(8, 16)
    visible = torch.randn((10, 16), requires_grad=True)  # 6 public rows for d0, 4 for d1
    inputs = (
        CriticInputs("d0", _draw((0, 1), (0, 1)), None, None, None, None),  # 2 header + 2 private = 4 priv rows
        CriticInputs("d1", None, _encounters(2), None, None, None),          # 2 header + 1 private = 3 priv rows
    )
    layout = critic.plan_batch(
        (0, 6, 10), inputs,
        characters=("Ironclad", "Silent"), scene_kinds=(0, 1), ascensions=(0, 1), acts=(1, 2),
    )
    batch = layout.bind(torch.device("cpu"), None)
    ffn_row_counts: list[int] = []
    for block in critic.transformer.blocks:
        orig_fb = block.forward_branches

        def _wrap(orig=orig_fb):
            def _wrapped(*args, **kwargs):
                toks, delta = orig(*args, **kwargs)
                ffn_row_counts.append(toks.shape[0])
                return toks, delta
            return _wrapped

        block.forward_branches = _wrap()  # type: ignore[method-assign]

    out = critic.forward_prepared(batch, visible, None, None, definitions, stop_gradient=False)
    assert out.value_logits.shape == (2, 128)
    out.value_logits.sum().backward()
    assert visible.grad is not None and torch.any(visible.grad != 0).item()
    if layers == 1:
        assert ffn_row_counts == [2]
    elif layers == 2:
        # Layer 0 runs FFN on only 7 privileged rows (NOT 17 total rows!), Layer 1 on 2 query rows.
        assert ffn_row_counts == [7, 2]
    else:
        assert ffn_row_counts == [7, 7, 2]
