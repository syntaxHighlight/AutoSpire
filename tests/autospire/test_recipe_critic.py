from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from itertools import accumulate
from struct import pack

import numpy as np
import pytest
import torch
from numpy.typing import NDArray
from protobuf import Oneof
from torch import nn
from torch.optim import AdamW

from autospire import public_decision_pb as wire
from autospire.config import DEFAULT_CRITIC_BINS, CharacterExpertsConfig, CriticConfig
from autospire.critic_inputs import (
    CriticDrawOrder,
    CriticEnemyMoves,
    CriticInputs,
    CriticUnknownRooms,
)
from autospire.recipes import DecisionRecipes
from autospire.representation.packing import (
    critic_private_record_count,
    critic_token_count,
)
from autospire.torch_model.critic import (
    CriticHead,
    PreparedCriticBatch,
    hl_gauss_bin_centers,
    hl_gauss_cross_entropy,
    hl_gauss_expected_value,
    hl_gauss_targets,
)
from autospire.torch_model.layers import policy_norm
from autospire.torch_model.recipe_policy import RecipePolicy, RecipeStep, RecipeTargets
from autospire.training._support import memory_active
from autospire.training.critic_credit import CriticCreditStep
from autospire.training.rloo import RLOOOptions, Rollout, train_rloo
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
    history_rows: Sequence[torch.Tensor],
    enemy_sections: Sequence[torch.Tensor],
    map_sections: Sequence[torch.Tensor],
    inputs: Sequence[CriticInputs],
    definition_embedding: nn.Embedding,
) -> torch.Tensor:
    device = model.query.device
    starts = tuple(accumulate((len(rows) for rows in public_entities), initial=0))
    packed_visible = torch.cat(list(public_entities), dim=0)
    packed_histories = torch.cat(list(history_rows), dim=0)
    history_count = len(history_rows[0])
    assert all(len(rows) == history_count for rows in history_rows)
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
    return model.forward_packed(
        packed_visible, starts,
        torch.cat(enemy_anchors, dim=0) if enemy_anchors else None,
        torch.cat(room_anchors, dim=0) if room_anchors else None,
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
    device = default_device()
    torch.manual_seed(42)
    model = CriticHead(32, 8, heads=2, layers=1, feed_forward_width=24, definition_width=12).to(device)
    # Use an unscaled readout to resolve individual token effects in this test.
    with torch.no_grad():
        model.readout.weight.mul_(100.0)
    definitions = nn.Embedding(4104, 12).to(device)
    history = torch.randn((2, 32), device=device).to(torch.bfloat16)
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
        present,
    )
    histories = (history,) * (len(inputs) - 1) + (-history,)
    public_rows = (public,) * (len(inputs) - 2) + (public[:7], public)
    enemy_sections = (enemies,) * len(inputs)
    map_sections = (nodes,) * len(inputs)
    batch = _forward_critic(model, public_rows, histories, enemy_sections, map_sections, inputs, definitions)
    assert batch.shape == (len(inputs), DEFAULT_CRITIC_BINS)
    assert batch.dtype == torch.float32
    values = batch.detach().cpu().tolist()
    missing_value, empty_draw, empty_enemies, empty_rooms, present_value, *variants = values
    reordered, changed_public, changed_history = variants[-3:]
    assert all(value != pytest.approx(missing_value, abs=1e-6) for value in (empty_draw, empty_enemies, empty_rooms))
    for name, value in zip((*changed, "public rows", "history"),
                           (*variants[:-3], changed_public, changed_history), strict=True):
        assert value != pytest.approx(present_value, abs=1e-6), name
    assert reordered == pytest.approx(present_value, abs=1e-6)
    for rows, history_rows, item, value in zip(public_rows, histories, inputs, values, strict=True):
        alone = _forward_critic(model, (rows,), (history_rows,), (enemies,), (nodes,), (item,), definitions)
        assert alone[0].detach().cpu().tolist() == pytest.approx(value, abs=1e-6)


def test_critic_gradients_reach_public_rows_history_and_pooled_private_records() -> None:
    device = default_device()
    torch.manual_seed(17)
    history = torch.randn((2, 32), device=device, requires_grad=True)
    enemies = torch.randn((3, 32), device=device, requires_grad=True)
    nodes = torch.randn((4, 32), device=device, requires_grad=True)
    public = torch.cat((enemies.detach(), nodes.detach(), torch.randn((5, 32), device=device)), dim=0).requires_grad_(True)
    inputs = CriticInputs("d0", _draw((4097, 4098), (0, 1)), _encounters(4101, 4102), _encounters(4103),
                          _moves((2, 0), (0, 1)), _rooms((3, 2), (1, 5)))

    definitions = nn.Embedding(4104, 8).to(device)
    critic = CriticHead(
        32, 2, heads=2, layers=2, feed_forward_width=24, definition_width=8, compute_dtype=torch.bfloat16,
    ).to(device)

    logits = _forward_critic(critic, (public,), (history,), (enemies,), (nodes,), (inputs,), definitions)
    loss = hl_gauss_cross_entropy(logits, torch.tensor([0.75], dtype=torch.float32, device=device)).sum()
    assert torch.isfinite(loss).item()
    loss.backward()

    assert critic.query.grad is not None and torch.any(critic.query.grad != 0).item()
    assert critic.readout.weight.grad is not None and torch.any(critic.readout.weight.grad != 0).item()
    assert definitions.weight.grad is not None
    definition_rows = torch.any(definitions.weight.grad != 0, dim=1)
    assert np.flatnonzero(definition_rows.detach().cpu().numpy()).tolist() == [4097, 4098, 4101, 4102, 4103]
    assert public.grad is not None and torch.all(torch.any(public.grad != 0, dim=1)).item()
    assert history.grad is not None and torch.all(torch.any(history.grad != 0, dim=1)).item()
    assert enemies.grad is not None and torch.any(enemies.grad != 0, dim=1).detach().cpu().tolist() == [True, False, True]
    assert nodes.grad is not None and torch.any(nodes.grad != 0, dim=1).detach().cpu().tolist() == [False, False, True, True]


@pytest.mark.parametrize("readout_layers", [0, 1, 3])
def test_critic_has_independent_definition_transformer_and_readout_widths(readout_layers: int) -> None:
    device = default_device()
    torch.manual_seed(5)
    model = CriticHead(
        16, 4, heads=2, layers=1, feed_forward_width=28, definition_width=6,
        readout_hidden_width=12, readout_layers=readout_layers,
    ).to(device)
    definitions = nn.Embedding(16, 6).to(device)
    history = torch.ones((2, 16), dtype=torch.bfloat16, device=device)
    enemies, nodes = torch.ones((2, 16), device=device), torch.ones((2, 16), device=device)
    public = torch.cat((enemies, nodes), dim=0)
    inputs = CriticInputs("d0", _draw((0, 1), (0, 1)), _encounters(2), _encounters(3),
                          _moves((1,), (0,)), _rooms((1,), (1,)))

    block = model.transformer.blocks[0]
    assert block.feed_forward_in.weight.shape == (2 * 28, 16)
    assert block.feed_forward_out.weight.shape == (16, 28)
    assert isinstance(model.definition_projection, nn.Linear)
    assert model.definition_projection.weight.shape == (16, 6)
    assert model.query.shape == (1, 16)
    assert model.history_projection.weight.shape == model.entity_projection.weight.shape == (16, 16)
    assert model.readout.weight.shape == (DEFAULT_CRITIC_BINS, 12 if readout_layers else 16)
    assert torch.all(model.readout.bias == 0.0).item()
    assert model.readout.weight.abs().max().item() <= 0.01 * model.readout.weight.shape[1] ** -0.5

    model.zero_grad()
    logits = _forward_critic(model, (public,), (history,), (enemies,), (nodes,), (inputs,), definitions)
    value = hl_gauss_cross_entropy(logits, torch.tensor([0.8], dtype=torch.float32, device=device)).sum()
    assert value.dtype == torch.float32 and torch.isfinite(value).item() and value.item() > 0.0
    value.backward()
    hidden_gradients = [
        param.grad for name, param in model.named_parameters() if name.startswith("readout_hidden")
    ]
    assert len(hidden_gradients) == 2 * readout_layers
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
    assert default.character_embedding is None
    assert default.hl_gauss_sigma_ratio == 1.25
    assert isinstance(default.definition_projection, nn.Identity)
    assert "definition_projection.weight" not in shapes
    assert shapes["readout_hidden.weight"].shape == (24, 16)
    assert shapes["readout.weight"].shape == (DEFAULT_CRITIC_BINS, 24)
    assert shapes["transformer.blocks.0.feed_forward_in.weight"].shape == (2 * 24, 16)
    for (name, left), (other_name, right) in zip(shapes.items(), explicit.named_parameters(), strict=True):
        assert name == other_name
        assert torch.equal(left, right)

    history = (torch.randn((1, 16), device=device).to(torch.bfloat16),)
    sections = (torch.zeros((0, 16), device=device),)
    inputs = (CriticInputs("d0", _draw((1,), (1,)), _encounters(0), None, None, None),)
    definitions = nn.Embedding(4, 16).to(device)
    assert torch.equal(
        _forward_critic(default, sections, history, sections, sections, inputs, definitions),
        _forward_critic(explicit, sections, history, sections, sections, inputs, definitions),
    )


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
    h0 = torch.randn((2, 32), dtype=torch.float32, device=device)
    h1 = torch.randn((2, 32), dtype=torch.float32, device=device)
    h2 = torch.randn((2, 32), dtype=torch.float32, device=device)
    inputs = (
        CriticInputs("d0", _draw((4097, 4098), (0, 1)), _encounters(4100), None,
                     _moves((1, 0), (2, 3)), _rooms((2, 0), (1, 5))),
        CriticInputs("d1", None, None, _encounters(4101, 4102), _moves((0,), (1,)), None),
        CriticInputs("d2", _draw((4099,), (2,)), None, None, None, _rooms((3, 1), (2, 4))),
    )

    def ref_fn(all_ent: torch.Tensor, all_hist: torch.Tensor) -> torch.Tensor:
        return torch.cat([
            model.forward_packed(all_ent[:7], (0, 7), torch.stack((all_ent[1], all_ent[0])),
                                 torch.stack((all_ent[4], all_ent[2])), all_hist[:2], 2, inputs[:1], definitions),
            model.forward_packed(all_ent[7:12], (0, 5), all_ent[8:9], None, all_hist[2:4], 2, inputs[1:2], definitions),
            model.forward_packed(all_ent[12:], (0, 6), None, torch.stack((all_ent[15], all_ent[13])),
                                 all_hist[4:], 2, inputs[2:], definitions),
        ], dim=0)

    def packed_fn(all_ent: torch.Tensor, all_hist: torch.Tensor) -> torch.Tensor:
        packed_enemies = torch.stack((all_ent[1], all_ent[0], all_ent[8]))
        packed_rooms = torch.stack((all_ent[4], all_ent[2], all_ent[15], all_ent[13]))
        return model.forward_packed(all_ent, (0, 7, 12, 18), packed_enemies, packed_rooms, all_hist, 2, inputs, definitions)

    packed_ent = torch.cat((e0, e1, e2), dim=0)
    packed_hist = torch.cat((h0, h1, h2), dim=0)
    ent_r = packed_ent.detach().clone().requires_grad_(True)
    hist_r = packed_hist.detach().clone().requires_grad_(True)
    expected = ref_fn(ent_r, hist_r)
    g_ref = torch.autograd.grad(expected.sum(), (ent_r, hist_r))

    ent_a = packed_ent.detach().clone().requires_grad_(True)
    hist_a = packed_hist.detach().clone().requires_grad_(True)
    actual = packed_fn(ent_a, hist_a)
    g_act = torch.autograd.grad(actual.sum(), (ent_a, hist_a))

    tol = 1e-5 if dtype == torch.float32 else 1e-3
    np.testing.assert_allclose(actual.detach().cpu().numpy(), expected.detach().cpu().numpy(), atol=tol, rtol=tol)
    for left, right in zip(g_act, g_ref, strict=True):
        np.testing.assert_allclose(
            left.detach().float().cpu().numpy(), right.detach().float().cpu().numpy(), atol=tol, rtol=tol,
        )


def test_hl_gauss_targets_expected_value_and_cross_entropy_properties() -> None:
    device = default_device()
    targets = torch.tensor([-0.2, 0.0, 0.25, 0.5, 0.75, 1.0, 1.3], dtype=torch.float32, device=device)
    probs = hl_gauss_targets(targets, bins=51)
    torch.testing.assert_close(probs, hl_gauss_targets(targets, bins=51, sigma_ratio=1.25))
    assert probs[3, 25] < hl_gauss_targets(targets, bins=51, sigma_ratio=0.75)[3, 25]
    assert probs.shape == (7, 51)
    np.testing.assert_allclose(torch.sum(probs, dim=-1).detach().cpu().numpy(), np.ones(7, dtype=np.float32), atol=1e-6)
    assert torch.all(probs >= 0.0).item()
    # Out-of-range targets clamp cleanly to [0, 1].
    np.testing.assert_allclose(probs[0].detach().cpu().numpy(), probs[1].detach().cpu().numpy(), atol=1e-6)
    np.testing.assert_allclose(probs[5].detach().cpu().numpy(), probs[6].detach().cpu().numpy(), atol=1e-6)
    # Interior targets have expected value matching target closely.
    centers = hl_gauss_bin_centers(51, device=device)
    means = torch.sum(probs * centers, dim=-1).detach().cpu().tolist()
    assert means[2] == pytest.approx(0.25, abs=1e-4)
    assert means[3] == pytest.approx(0.50, abs=1e-4)
    assert means[4] == pytest.approx(0.75, abs=1e-4)
    # Zero logits yield uniform expected value 0.5; exact log-target logits minimize cross-entropy.
    zero_logits = torch.zeros((3, 51), dtype=torch.float32, device=device)
    np.testing.assert_allclose(hl_gauss_expected_value(zero_logits).detach().cpu().numpy(), np.full(3, 0.5), atol=1e-6)
    interior = torch.tensor([0.25, 0.5, 0.75], dtype=torch.float32, device=device)
    optimal_logits = torch.log(torch.clamp(hl_gauss_targets(interior, 51), min=1e-12))
    ce_opt = hl_gauss_cross_entropy(optimal_logits, interior)
    ce_unif = hl_gauss_cross_entropy(zero_logits, interior)
    assert torch.all(ce_opt < ce_unif).item()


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


def test_critic_conditions_query_on_character_in_original_batch_order() -> None:
    torch.manual_seed(322)
    model = RecipePolicy(
        8, 16, operations=("end",), roles=(), heads=2,
        character_experts=CharacterExpertsConfig("A", 8, 8, ("Ironclad", "Silent", "Defect")),
    )
    assert len(model.critic.transformer.blocks) == 4
    embedding = model.critic.character_embedding
    assert embedding is not None and embedding.weight.shape == (3, 16)
    frame = _decode(_rows(1, 2), wire.RecipeRouteDomain(actions=[wire.RecipeActionRoute(operation="end")]))
    names = ("Silent", "Ironclad", "SILENT")
    steps = tuple(
        RecipeStep(frame, 0, RecipeTargets((), frame.entities, ()), after=frame, character=name) for name in names
    )
    requests = ((steps, (0, 1, 2), (False,) * 3, False),)
    inputs = (CriticInputs(frame.revision, None, None, None, None, None),) * 3
    histories = (model.history.empty_history(torch.float32).repeat(3, 1),)
    frozen = model.training_critic_values(requests, readout_rows=histories, critic_inputs=inputs)
    assert not frozen.requires_grad
    logits = model.training_batch_losses(requests, readout_rows=histories, critic_inputs=inputs).critic_logits
    assert logits is not None
    torch.testing.assert_close(logits, frozen)
    torch.testing.assert_close(logits[0], logits[2])
    assert not torch.allclose(logits[0], logits[1])
    # Only Silent contributes to this loss. Its additive embedding receives
    # exactly the same adjoint as the global value query.
    logits[2].square().sum().backward()
    assert embedding.weight.grad is not None and model.critic.query.grad is not None
    assert embedding.weight.grad.count_nonzero(dim=1).bool().tolist() == [False, True, False]
    torch.testing.assert_close(embedding.weight.grad[1], model.critic.query.grad[0])


def test_critic_reuses_visible_relation_encoded_scene_and_hidden_room_anchors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    device = default_device()
    torch.manual_seed(901)
    model = RecipePolicy(8, 8, operations=("end",), roles=(), relation_kinds=("power",), critic=CriticConfig(layers=1)).to(device)
    # Amplify readout weights so small relation-encoded differences are clearly resolved.
    with torch.no_grad():
        model.critic.readout.weight.mul_(50.0)

    # Combat hides map_nodes(4,5) from scene tokens while unknown_rooms still references them.
    frame = _decode(
        _rows(0, 1, 2, 3, 4, 5), wire.RecipeRouteDomain(actions=[wire.RecipeActionRoute(operation="end")]),
        sections=(("context", 1), ("combat", 1), ("hand", 2), ("map_nodes", 2)),
    )
    step = RecipeStep(frame, 0, RecipeTargets((2,), frame.entities, (2,)), after=frame)
    private = CriticInputs(
        frame.revision, None, None, None, None,
        CriticUnknownRooms(np.array([0, 1], dtype=np.uint32), np.array([1, 2], dtype=np.uint8)),
    )
    readout = model.history.empty_history(torch.float32)
    requests = (((step,), (0,), (False,), False),)
    assert step.scene.token_count == 4
    item = model.prepare_decision(frame)
    pack_data, _, _ = model._scene_pack_encoded((item,), model._encoded_entities((item,)), readout)
    expected_context = policy_norm(
        model.scene.final_norm, model._scene_forward_packed(pack_data, count=1, online=False).float(),
    )
    out_start, out_stop = pack_data.output_spans[0]
    expected_visible = torch.cat((
        expected_context[out_start:out_start + 1],
        expected_context[out_start + model._entity_offset:out_stop],
    ), dim=0)
    evaluate_packed = CriticHead.forward_prepared
    seen_visible_rows: list[bool] = []

    def inspect_packed_inputs(
        head: CriticHead, batch: PreparedCriticBatch, packed_visible: torch.Tensor,
        enemy_anchors: torch.Tensor | None, room_anchors: torch.Tensor | None,
        packed_histories: torch.Tensor, definitions: nn.Embedding,
    ) -> torch.Tensor:
        assert batch.packed.public_slots is not None and len(batch.packed.public_slots) == 5
        assert packed_visible.shape == expected_visible.shape
        assert torch.allclose(packed_visible, expected_visible, atol=1e-5)
        seen_visible_rows.append(True)
        # Hidden map_nodes(4, 5) were still embedded on demand as Critic room anchors.
        assert room_anchors is not None and room_anchors.shape == (2, 8)
        return evaluate_packed(
            head, batch, packed_visible, enemy_anchors, room_anchors, packed_histories, definitions,
        )

    with monkeypatch.context() as scoped:
        scoped.setattr(CriticHead, "forward_prepared", inspect_packed_inputs)
        prediction = model.training_batch_losses(requests, readout_rows=(readout,), critic_inputs=(private,)).critic_logits
    assert seen_visible_rows == [True]
    assert prediction is not None and prediction.shape == (1, model.critic.bins)
    work, = model.training_memory_work((step,), include_policy=(False,), include_difference=(False,))
    assert (work.scene_rows, work.scene_pairs, work.scene_auxiliary_rows, work.public_rows) == (0, 0, 0, 5)

    # A forced step receives value supervision through the shared Actor trunk.
    prediction.sum().backward()
    assert model.scene_summary.grad is not None and model.scene_summary.grad.count_nonzero()
    assert any(p.grad is not None and p.grad.count_nonzero() for p in model.scene_encoder.parameters())
    assert any(p.grad is not None and p.grad.count_nonzero() for p in model.scene.blocks[0].parameters())
    assert model.critic.readout.weight.grad is not None
    assert torch.any(model.critic.readout.weight.grad != 0).item()

    # Swapping a power relation between two identical enemies must change the Critic value!
    base_routes = wire.RecipeRouteDomain(actions=[wire.RecipeActionRoute(operation="end_turn")])
    swap_model = RecipePolicy(
        8, 8, operations=("end_turn",), roles=(), relation_kinds=("power",), critic=CriticConfig(layers=1),
    ).to(device)
    with torch.no_grad():
        swap_model.critic.readout.weight.mul_(100.0)
    # Player(0), Enemy A(1)=id2, Enemy B(2)=id2, Power X(3)=id5, Power Y(4)=id6
    f1 = _decode(_rows(0, 2, 2, 5, 6), base_routes,
                 wire.RecipeRelation(source=0, target=3, kind="power"),
                 wire.RecipeRelation(source=1, target=4, kind="power"),
                 sections=(("combat", 1), ("enemies", 2), ("powers", 2)))
    f2 = _decode(_rows(0, 2, 2, 5, 6), base_routes,
                 wire.RecipeRelation(source=0, target=4, kind="power"),
                 wire.RecipeRelation(source=1, target=3, kind="power"),
                 sections=(("combat", 1), ("enemies", 2), ("powers", 2)))
    s1 = RecipeStep(f1, 0, RecipeTargets((), f1.entities, ()), after=f1)
    s2 = RecipeStep(f2, 0, RecipeTargets((), f2.entities, ()), after=f2)
    c_in = CriticInputs("r", None, None, None, None, None)
    v1 = swap_model.training_critic_values((((s1,), (0,), (False,), False),), readout_rows=(readout,), critic_inputs=(c_in,))
    v2 = swap_model.training_critic_values((((s2,), (0,), (False,), False),), readout_rows=(readout,), critic_inputs=(c_in,))
    assert not torch.allclose(v1, v2, atol=1e-5)


def test_recipe_critic_update_with_frozen_history_uses_configured_mc_targets() -> None:
    device = default_device()
    config = CriticConfig(layers=1, hl_gauss_sigma_ratio=2.5)
    model = RecipePolicy(8, 8, operations=("end",), roles=(), critic=config).to(device)
    model.requires_grad_(False)
    model.critic.requires_grad_(True)
    # A fixed, sharp peak at one of the two outcomes separates narrow and
    # wide HL-Gauss targets without relying on the random initial logits.
    with torch.no_grad():
        model.critic.readout.weight.zero_()
        model.critic.readout.bias[15] = 4.0
        expected = hl_gauss_cross_entropy(
            model.critic.readout.bias.expand(2, -1), torch.tensor([0.7, 0.3], device=device),
            sigma_ratio=config.hl_gauss_sigma_ratio,
        ).mean()
    frozen = {name: param.detach().clone() for name, param in model.named_parameters()}
    frame = _decode(_rows(1, 2), wire.RecipeRouteDomain(actions=[wire.RecipeActionRoute(operation="end")]))
    step = RecipeStep(frame, 0, RecipeTargets((), frame.entities, ()), after=frame)
    private = CriticInputs(frame.revision, None, None, None, None, None)
    group = tuple(Rollout(
        (step, step), reward, (0.0, 0.0), critic_inputs=(private, private),
        critic_credit=(CriticCreditStep(0.0, False, 0),) * 2,
    ) for reward in (0.7, 0.3))

    optimizer = AdamW([param for param in model.parameters() if param.requires_grad], lr=0.01)
    metrics = train_rloo(
        model, optimizer, (group,), options=RLOOOptions(difference_weight=0, critic_value_weight=0.5),
        training_memory_budget_bytes=memory_active() + (128 << 20),
    )
    assert metrics.did_update and metrics.critic_decisions == 4
    assert metrics.critic_between_combat_value_loss == pytest.approx(expected.item(), abs=1e-6)
    assert metrics.critic_device_batch_count == 1
    assert metrics.history_adjoint_cohort_count == 0
    updated = dict(model.named_parameters())
    assert not torch.equal(updated["critic.readout.bias"], frozen["critic.readout.bias"])
    for name, value in frozen.items():
        if not name.startswith("critic."):
            assert torch.equal(updated[name], value), name


def test_critic_scale_controls_only_shared_trunk_gradients() -> None:
    torch.manual_seed(902)
    model = RecipePolicy(
        8, 8, operations=("end",), roles=(), critic=CriticConfig(layers=2, readout_layers=2), critic_move_count=2,
    )
    frame = _decode(
        _rows(0, 1, 2, 3, 4), wire.RecipeRouteDomain(actions=[wire.RecipeActionRoute(operation="end")]),
        sections=(("context", 1), ("combat", 1), ("enemies", 2), ("map_nodes", 1)),
    )
    step = RecipeStep(frame, 0, RecipeTargets((), frame.entities, ()), after=frame)
    inputs = (CriticInputs(frame.revision, None, None, None, _moves((1, 0), (0, 1)), _rooms((0,), (1,))),)
    readout = (model.history.empty_history(torch.float32) + 0.1).requires_grad_()
    requests = (((step,), (0,), (False,), False),)
    frozen = model.training_critic_values(requests, readout_rows=(readout,), critic_inputs=inputs)
    assert not frozen.requires_grad

    def gradients(scale: float) -> dict[str, torch.Tensor]:
        model.zero_grad()
        readout.grad = None
        logits = model.training_batch_losses(
            requests, readout_rows=(readout,), critic_inputs=inputs, critic_trunk_grad_scale=scale,
        ).critic_logits
        assert logits is not None
        torch.testing.assert_close(logits, frozen)
        hl_gauss_cross_entropy(logits, torch.tensor([0.75])).sum().backward()
        # Explicit history readouts have their own path into the value head.
        assert readout.grad is not None and readout.grad.count_nonzero()
        return {
            name: p.grad.detach().clone() for name, p in model.named_parameters()
            if p.grad is not None
        }

    full = gradients(1.0)
    assert full["scene_summary"].count_nonzero()
    assert full["critic.query"].count_nonzero()
    assert full["entities.embedding.weight"][:4].count_nonzero()
    assert not full["entities.embedding.weight"][4].count_nonzero()  # Hidden room lookup.
    for scale in (0.5, 0.0):
        actual = gradients(scale)
        assert actual.keys() == full.keys()
        for key, reference in full.items():
            expected = reference if key.startswith("critic.") else reference * scale
            torch.testing.assert_close(actual[key], expected, rtol=1e-5, atol=1e-9, msg=key)


def test_frozen_critic_restores_mixed_hidden_and_visible_anchors() -> None:
    device = default_device()
    model = RecipePolicy(
        8, 16, operations=("use",), roles=("target",), heads=2, history_slots=2, compute_dtype=torch.bfloat16,
        critic=CriticConfig(layers=2), critic_move_count=3,
    ).to(device)
    # Only map node 1 is a legal choice. Nodes 0 and 2 are hidden during combat.
    frame = _decode(
        _rows(0, 1, 2, 3, 4, 5),
        wire.RecipeRouteDomain(actions=[wire.RecipeActionRoute(operation="use", operands=[
            wire.RecipeActionOperand(role="target", value=Oneof(field="row", value=4)),
        ])]),
        sections=(("combat", 1), ("enemies", 2), ("map_nodes", 3)),
    )
    step = RecipeStep(frame, 0, RecipeTargets((), frame.entities, ()), after=frame)
    private = CriticInputs(
        frame.revision, None, None, None, _moves((1, 0), (1, 2)), _rooms((2, 1, 0), (1, 3, 4)),
    )
    history = model.history.empty_history(torch.float32)
    with model.frozen_weights():
        packed = model._prepare_critic_inputs((step,), (private,), history)
        entities = model.entities.encode_prepared(model.entities.prepare_batch((frame.entities,))).float()
    visible = packed.packed_visible
    assert visible.shape == (5, 16)
    torch.testing.assert_close(packed.packed_enemy_anchors, torch.stack((visible[3], visible[2])))
    torch.testing.assert_close(packed.packed_room_anchors, torch.stack((entities[5], visible[4], entities[3])))
    assert not visible.requires_grad and not model.scene.cuda_graph_stats()["captures"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Critic BF16 fusion requires CUDA")
def test_cuda_frozen_critic_projection_norm_matches_eager(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(587)
    model = RecipePolicy(
        8, 64, operations=("end",), roles=(), heads=2, schedule="AB | C",
        compute_dtype=torch.bfloat16, critic=CriticConfig(layers=2),
    ).cuda()
    frame = _decode(_rows(1, 2, 3, 4), wire.RecipeRouteDomain(actions=[wire.RecipeActionRoute(operation="end")]))
    step = RecipeStep(frame, 0, RecipeTargets((), frame.entities, ()), after=frame)
    private = CriticInputs(frame.revision, None, None, None, None, None)
    history = model.history.empty_history(torch.float32)

    def evaluate() -> tuple[torch.Tensor, torch.Tensor]:
        prepared = model._prepare_critic_inputs((step,), (private,), history)
        return prepared.packed_visible, model._critic_from_prepared(prepared, history)

    monkeypatch.setenv("AUTOSPIRE_CUDA_TRITON_KERNELS", "1")
    with model.frozen_weights():
        with monkeypatch.context() as patch:
            patch.setattr("autospire.torch_model.layers.use_scene_kernels", lambda device: False)
            expected = evaluate()
        actual = evaluate()
    torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-3)
