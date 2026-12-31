"""Architecture regression tests: QK-Norm, bias-free MoE, Dense Critic, dual-channel EntityEncoder, owner_tag perm, ActionHead."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from autospire.config import ModelConfig, read_config
from autospire.representation.critic_inputs import CriticDrawOrder, CriticInputs
from autospire.representation.scene_schema import OPERATIONS, ROLES
from autospire.torch_model.critic import CriticHead
from autospire.torch_model.recipe_policy import RecipePolicy
from autospire.torch_model.token_encoder import StructuredTokenEncoder

ROOT = Path(__file__).resolve().parents[2]


def test_dual_channel_structured_token_encoder_isolates_numeric_from_discrete_cardinality() -> None:
    torch.manual_seed(11)
    encoder = StructuredTokenEncoder(32, 16, torch.float32)
    with torch.no_grad():
        encoder.entity_ffn_out.weight.normal_(std=0.05)

    cat_ids = torch.zeros((3, 32), dtype=torch.int32)
    cat_ids[0, :1] = torch.tensor([1], dtype=torch.int32)
    cat_ids[1, :8] = torch.arange(1, 9, dtype=torch.int32)
    num_ids = torch.zeros((3, 32), dtype=torch.int32)
    num_vals = torch.zeros((3, 32), dtype=torch.float32)
    num_ids[0, 0] = 20
    num_vals[0, 0] = 0.75
    num_ids[1, 0] = 20
    num_vals[1, 0] = 0.75

    out = encoder.encode_flat(cat_ids, num_ids, num_vals)
    assert out.shape == (3, 16)
    # Empty row remains identically zero even with non-zero entity_ffn_out.
    assert torch.equal(out[2], torch.zeros(16))

    # Numeric channel norm is completely unaffected by how many discrete tags are present.
    with torch.no_grad():
        encoder.discrete_norm.weight.zero_()
    out_num_only = encoder.encode_flat(cat_ids, num_ids, num_vals)
    torch.testing.assert_close(out_num_only[0], out_num_only[1], atol=1e-6, rtol=1e-6)


def test_structured_token_encoder_owner_tags_permutation_and_canonical_restore() -> None:
    torch.manual_seed(23)
    encoder = StructuredTokenEncoder(16, 128)
    # Orthogonal initialization: gram matrix is (width/2) * I = 64 * I -> row variance = 0.5.
    w = encoder.owner_tag_embedding.weight.detach()
    gram = w @ w.T
    torch.testing.assert_close(gram, torch.eye(128) * 64.0, atol=1e-3, rtol=1e-3)

    ptr = encoder.owner_tag_perm.data_ptr()
    gen = torch.Generator(device="cpu").manual_seed(99)
    perm = encoder.shuffle_owner_tag_perm(gen)
    assert encoder.owner_tag_perm.data_ptr() == ptr
    assert sorted(perm.tolist()) == list(range(128))
    assert not torch.equal(perm, torch.arange(128))

    cat_ids = torch.zeros((3, 32), dtype=torch.int32)
    cat_ids[:, 0] = torch.tensor([1, 2, 3], dtype=torch.int32)
    num_ids = torch.zeros((3, 32), dtype=torch.int32)
    num_vals = torch.zeros((3, 32), dtype=torch.float32)
    owner_tags = torch.full((3, 4), -1, dtype=torch.int32)
    owner_slots = torch.full((3, 4), -1, dtype=torch.int32)
    owner_pos = torch.zeros((3, 4), dtype=torch.float32)
    owner_tags[0, 0], owner_slots[0, 0] = 0, 0
    owner_tags[1, 0], owner_slots[1, 0] = 0, 1
    owner_tags[2, 0], owner_slots[2, 0] = 1, 0
    summary_scene_kinds = torch.full((3,), -1, dtype=torch.int32)

    out_perm = encoder(cat_ids, num_ids, num_vals, owner_tags, owner_slots, owner_pos, summary_scene_kinds)
    with encoder.canonical_owner_tags():
        assert encoder.owner_tag_perm.data_ptr() == ptr
        assert torch.equal(encoder.owner_tag_perm, torch.arange(128))
        out_canon = encoder(cat_ids, num_ids, num_vals, owner_tags, owner_slots, owner_pos, summary_scene_kinds)
    assert torch.equal(encoder.owner_tag_perm, perm)
    assert not torch.allclose(out_perm, out_canon)


def test_dense_critic_conditions_hl_gauss_and_aux_on_opening_scene_and_act() -> None:
    torch.manual_seed(41)
    critic = CriticHead(32, 8, heads=4, layers=2, feed_forward_width=64)
    assert all(b.character_experts is None for b in critic.transformer.blocks)
    assert critic.readout.out_features == critic.hl_gauss_bins == 128
    definitions = nn.Embedding(8, 32)
    visible = torch.randn(3, 32)
    private = CriticInputs("same", None, None, None, None, None)
    # Each decision differs from the first by exactly one of the four explicit conditions.
    layout = critic.plan_batch(
        tuple(range(0, 16, 3)), (private,) * 5,
        characters=("Ironclad", "Silent", "Ironclad", "Ironclad", "Ironclad"),
        scene_kinds=(0, 0, 1, 0, 0), ascensions=(9, 9, 9, 10, 9), acts=(1, 1, 1, 1, 3),
    )
    batch = layout.bind(torch.device("cpu"), None)
    out = critic.forward_prepared(batch, visible.repeat(5, 1), None, None, definitions)
    assert out.value_logits.shape == (5, 128)
    assert out.win_logit.shape == (5,)
    expected_v = critic.expected_value(out)
    assert not torch.isclose(expected_v[1:], expected_v[0], rtol=0.0, atol=1e-6).any()
    expected_v[0].backward()
    for embedding, slot in (
        (critic.character_embedding, 0), (critic.scene_embedding, 0),
        (critic.ascension_embedding, 9), (critic.act_embedding, 1),
    ):
        assert embedding.weight.grad is not None
        assert embedding.weight.grad.any(dim=1).nonzero().flatten().tolist() == [slot]


def test_v8_config_builds_character_expert_layers_dense_action_head_and_hl_gauss_critic() -> None:
    from autospire.representation.preview_parameters import parameter_breakdown
    from autospire.representation.scene_schema import V8_ACTION_SCALAR_DIM
    from autospire.torch_model.layers import StaticMoEBranch
    from autospire.torch_model.recipe_runtime import recipe_policy
    from autospire.training.optimizing import muon_parameter_names

    cfg = ModelConfig.from_json(read_config(ROOT / "configs/models/scene-l12-d512-v8.yaml"))
    with torch.device("meta"):
        model = recipe_policy(4096, cfg, critic_move_count=256, device=torch.device("meta"))

    assert model.action_head.scorer_out_w.shape == (4, cfg.width)
    assert model.action_head.scorer_out_b.shape == (4,)
    assert model.action_head.scene_embed.weight.shape == (4, cfg.width)
    assert model.action_head.scene_film.weight.shape == (2 * cfg.width, cfg.width)
    assert model.action_head.scalar_proj.weight.shape == (cfg.width, V8_ACTION_SCALAR_DIM)
    assert model.action_head.group_scorer_out_w.shape == (4, cfg.width)
    assert model.action_head.group_scorer_out_b.shape == (4,)
    assert model.action_head.group_pool_w.shape == (4, cfg.width)
    assert model.action_head.cross_attn2.qkv_proj.weight.shape == (3 * cfg.width, cfg.width)
    assert len(model.scene.blocks) == 12
    assert all(isinstance(b.character_experts, StaticMoEBranch) for b in model.scene.blocks[:8])
    assert len(model.critic.transformer.blocks) == 2
    assert all(b.character_experts is None for b in (*model.scene.blocks[8:], *model.critic.transformer.blocks))
    assert [b.feed_forward_out.in_features for b in model.scene.blocks] == [1024] * 8 + [2048] * 4
    assert all(b.active_feed_forward_width == 2048 for b in (*model.scene.blocks, *model.critic.transformer.blocks))
    assert model.critic.readout.out_features == 128

    total = sum(p.numel() for p in model.parameters())
    active = model.active_parameter_count()
    pb_total = parameter_breakdown(cfg, training=True, vocabulary_size=4096, critic_move_count=256)
    pb_active = parameter_breakdown(cfg, training=True, vocabulary_size=4096, critic_move_count=256, active_only=True)
    assert sum(pb_total.values()) == total
    assert sum(pb_active.values()) == active

    muon_names = muon_parameter_names(model)
    assert "scene.blocks.0.self_attention.qkv_proj.weight" in muon_names
    assert "scene.blocks.0.self_attention.out_proj.weight" in muon_names
    assert "scene.blocks.0.feed_forward_in.weight" in muon_names
    assert "scene.blocks.0.feed_forward_out.weight" in muon_names
    assert "scene.blocks.0.character_experts.w_in" in muon_names
    assert "scene.blocks.0.character_experts.w_out" in muon_names
    assert not any(name.startswith(("critic.", "entities.", "action_head.")) for name in muon_names)


@pytest.mark.parametrize("split", [False, True])
def test_v8_static_moe_and_dense_action_head_routing_isolation_and_backward(split: bool) -> None:
    from autospire.config import CharacterExpertsConfig, CriticConfig
    from autospire.recipes import RecipeAction, RecipeOperand
    from autospire.representation.scene_schema import SCENE_KINDS
    from tests.autospire.conftest import native_decision

    torch.manual_seed(77)
    chars = ("Ironclad", "Silent", "Defect")
    model = RecipePolicy(
        32, 32,
        operations=OPERATIONS, roles=ROLES,
        compute_dtype=torch.float32, heads=2, schedule="ABCD" if split else "AB",
        critic=CriticConfig(layers=1, readout_layers=1),
        critic_move_count=8,
        character_experts=CharacterExpertsConfig(
            layers="A" if split else "AB", shared_width=64 if split else 16, expert_width=32 if split else 16, characters=chars,
        ),
    )
    with torch.no_grad():
        for b in model.scene.blocks:
            if b.character_experts is not None:
                b.character_experts.w_out.normal_(std=0.2)
        model.action_head.scorer_out_w.normal_(std=0.3)
        model.action_head.group_scorer_out_w.normal_(std=0.3)
        model.action_head.scene_film.weight.normal_(std=0.1)

    d_combat = native_decision(
        "c0", [[1], [2], [3]],
        actions=(RecipeAction("end_turn", 0, ()), RecipeAction("play_card", 1, ())),
        sections=(("combat", 1), ("hand", 2)),
    )
    d_map = native_decision(
        "m0", [[4], [5], [6]],
        actions=(
            RecipeAction("travel", 0, (
                RecipeOperand("map_node", "row", 0),
                RecipeOperand("row", "scalar", 1),
                RecipeOperand("col", "scalar", 0),
            )),
            RecipeAction("travel", 1, (
                RecipeOperand("map_node", "row", 1),
                RecipeOperand("row", "scalar", 1),
                RecipeOperand("col", "scalar", 1),
            )),
        ),
        sections=(("map_nodes", 3),),
    )
    d_card = native_decision(
        "s0", [[7], [8]],
        actions=(
            RecipeAction("select_one", 0, (RecipeOperand("target", "row", 0),)),
            RecipeAction("select_one", 1, (RecipeOperand("target", "row", 1),)),
        ),
        sections=(("selection", 2),),
    )
    p_combat = model.prepare_decision(d_combat, character="Ironclad")
    p_map = model.prepare_decision(d_map, character="Ironclad" if split else "Silent")
    p_card = model.prepare_decision(d_card, character="Silent" if split else "Ironclad")
    assert (p_combat.scene_kind, p_map.scene_kind, p_card.scene_kind) == (0, 2, 1)

    batch_out = model.decisions((p_combat, p_map, p_card), online=False)
    for item, out in zip((p_combat, p_map, p_card), batch_out, strict=True):
        single = model.decisions((item,), online=False)[0]
        torch.testing.assert_close(out.root_log_probs, single.root_log_probs, atol=1e-5, rtol=1e-5)

    from tests.autospire._native_support import native_step

    items = (p_combat, p_map, p_card)
    steps = tuple(native_step(item.decision, item.decision, prepared=item) for item in items)
    losses = model.training_batch_losses(((steps, (0, 1, 2), (True, True, True)),))
    torch.testing.assert_close(losses.log_probs, torch.stack([o.root_log_probs[0] for o in batch_out]))

    # Perturb inactive Defect expert and meta output head: zero effect on (combat, map, card_select).
    baseline = [o.root_log_probs.detach().clone() for o in batch_out]
    character_branch = model.scene.blocks[0].character_experts
    assert character_branch is not None
    with torch.no_grad():
        character_branch.w_out[character_branch.name_to_index["Defect"]].fill_(5.0)
        model.action_head.scorer_out_w[SCENE_KINDS.index("meta")].fill_(5.0)
        model.action_head.group_scorer_out_w[SCENE_KINDS.index("meta")].fill_(5.0)
        model.action_head.scene_embed.weight[SCENE_KINDS.index("meta")].fill_(5.0)
    after_inactive = model.decisions((p_combat, p_map, p_card), online=False)
    for before, after in zip(baseline, after_inactive, strict=True):
        torch.testing.assert_close(after.root_log_probs, before, atol=1e-6, rtol=1e-6)

    # Perturbing card_select's output head meaningfully changes p_card while leaving p_combat and p_map untouched.
    with torch.no_grad():
        model.action_head.scorer_out_w[SCENE_KINDS.index("card_select")].add_(2.5)
        model.action_head.group_scorer_out_w[SCENE_KINDS.index("card_select")].add_(2.5)
    after_card = model.decisions((p_combat, p_map, p_card), online=False)
    torch.testing.assert_close(after_card[0].root_log_probs, baseline[0], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(after_card[1].root_log_probs, baseline[1], atol=1e-6, rtol=1e-6)
    assert not torch.allclose(after_card[2].root_log_probs, baseline[2], atol=1e-3)
    assert abs(float((after_card[2].root_log_probs[0] - after_card[2].root_log_probs[1]).detach())) > 1e-2

    # Perturbing map's output head affects ONLY p_map, not p_combat or p_card.
    card_after_edit = after_card[2].root_log_probs.detach().clone()
    with torch.no_grad():
        model.action_head.scorer_out_w[SCENE_KINDS.index("map")].add_(2.0)
        model.action_head.group_scorer_out_w[SCENE_KINDS.index("map")].add_(2.0)
    after_map = model.decisions((p_combat, p_map, p_card), online=False)
    torch.testing.assert_close(after_map[0].root_log_probs, baseline[0], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(after_map[2].root_log_probs, card_after_edit, atol=1e-6, rtol=1e-6)
    assert not torch.allclose(after_map[1].root_log_probs, baseline[1])

    # Backward populates non-zero grads ONLY on active slices (Ironclad, Silent; combat, map, card_select).
    model.zero_grad()
    loss = sum(o.root_log_probs[0] for o in after_map)
    loss.backward()
    assert character_branch.w_out.grad is not None
    assert torch.count_nonzero(character_branch.w_out.grad[character_branch.name_to_index["Ironclad"]]) > 0
    assert torch.count_nonzero(character_branch.w_out.grad[character_branch.name_to_index["Defect"]]) == 0
    assert model.action_head.scorer_out_w.grad is not None
    assert model.action_head.group_scorer_out_w.grad is not None
    assert torch.count_nonzero(model.action_head.group_scorer_out_w.grad[SCENE_KINDS.index("combat")]) > 0
    assert torch.count_nonzero(model.action_head.group_scorer_out_w.grad[SCENE_KINDS.index("meta")]) == 0
    assert torch.count_nonzero(model.action_head.scorer_out_w.grad[SCENE_KINDS.index("card_select")]) > 0
    assert torch.count_nonzero(model.action_head.scorer_out_w.grad[SCENE_KINDS.index("meta")]) == 0


def test_critic_packed_mixed_scenes_draw_next_turn_and_room_event_ids() -> None:
    from autospire.config import CriticConfig
    from autospire.representation.critic_inputs import CriticUnknownRooms

    torch.manual_seed(88)
    critic = CriticHead(
        32, 8, heads=2, layers=3, feed_forward_width=48,
        readout_hidden_width=32, readout_layers=1,
        config=CriticConfig(layers=3, readout_layers=1, stop_gradient=True),
    )
    with torch.no_grad():
        critic.readout.weight.normal_(std=0.2)
        critic.win_head.weight.normal_(std=0.2)
    defs = nn.Embedding(16, 32)
    # Interleaved 4 scenes x 2 characters = 8 decisions.
    interleaved = (
        ("Ironclad", 2), ("Silent", 0), ("Ironclad", 3), ("Silent", 1),
        ("Silent", 2), ("Ironclad", 0), ("Silent", 3), ("Ironclad", 1),
    )
    vis = torch.randn(3 * len(interleaved), 32)
    per_item_rooms = [torch.randn(2, 32) if sk == 2 else None for _, sk in interleaved]
    inputs_all: list[CriticInputs] = []
    for idx, (_ch, sk) in enumerate(interleaved):
        if sk == 0:
            inputs_all.append(CriticInputs(
                f"d{idx}",
                CriticDrawOrder(
                    np.array([2 + (idx % 3), 5], np.uint32),
                    np.array([0, 1], np.uint32),
                    next_turn_draw=np.array([1, 0], np.uint8),
                ),
                None, None, None, None,
            ))
        elif sk == 2:
            inputs_all.append(CriticInputs(
                f"d{idx}", None, None, None, None,
                CriticUnknownRooms(
                    np.array([0, 1], np.uint32),
                    np.array([1, 2], np.uint8),
                    event_definition_index=np.array([7 + (idx % 2), 0], np.uint32),
                ),
            ))
        else:
            inputs_all.append(CriticInputs(
                f"d{idx}",
                CriticDrawOrder(
                    np.array([1 + sk], np.uint32),
                    np.array([0], np.uint32),
                    next_turn_draw=np.array([sk % 2], np.uint8),
                ),
                None, None, None, None,
            ))
    starts_all = tuple(range(0, 3 * len(interleaved) + 1, 3))
    chars_all = tuple(ch for ch, _ in interleaved)
    scenes_all = tuple(sk for _, sk in interleaved)
    rooms_concat = torch.cat([r for r in per_item_rooms if r is not None], dim=0)

    layout = critic.plan_batch(
        starts_all, inputs_all, characters=chars_all, scene_kinds=scenes_all,
        ascensions=(9,) * len(interleaved), acts=(1,) * len(interleaved),
    )
    batch = layout.bind(torch.device("cpu"), None)
    weights_loss = torch.randn(len(interleaved))

    # Batch forward + backward across all 4 scenes and both characters interleaved.
    critic.zero_grad()
    defs.zero_grad()
    vis_batch = vis.clone().requires_grad_(True)
    out_batch = critic.forward_prepared(batch, vis_batch, None, rooms_concat, defs)
    logits = out_batch.win_logit
    assert out_batch.value_logits.shape == (len(interleaved), critic.hl_gauss_bins)
    assert logits.shape == (len(interleaved),)
    ((logits + out_batch.value_logits.mean(dim=-1)) * weights_loss).sum().backward()
    assert vis_batch.grad is None and defs.weight.grad is None
    batch_param_grads = {
        name: param.grad.detach().clone()
        for name, param in critic.named_parameters()
        if param.grad is not None
    }

    # Single-item forward + accumulated backward parity for every decision, output, and parameter gradient.
    single_outputs: list[torch.Tensor] = []
    acc_param_grads: dict[str, torch.Tensor] = {}
    for i, (ch, sk) in enumerate(interleaved):
        critic.zero_grad()
        defs.zero_grad()
        v_i = vis[3 * i:3 * i + 3].clone().requires_grad_(True)
        l_i = critic.plan_batch((0, 3), (inputs_all[i],), characters=(ch,), scene_kinds=(sk,), ascensions=(9,), acts=(1,))
        out_i = critic.forward_prepared(
            l_i.bind(torch.device("cpu"), None), v_i, None, per_item_rooms[i], defs,
        )
        single_outputs.append(out_i.win_logit.detach())
        ((out_i.win_logit + out_i.value_logits.mean(dim=-1)) * weights_loss[i:i + 1]).sum().backward()
        assert v_i.grad is None and defs.weight.grad is None
        for name, param in critic.named_parameters():
            if param.grad is not None:
                acc_param_grads[name] = acc_param_grads.get(name, torch.zeros_like(param)) + param.grad.detach()

    torch.testing.assert_close(logits.detach(), torch.cat(single_outputs, dim=0), atol=1e-5, rtol=1e-5)
    assert set(batch_param_grads) == set(acc_param_grads)
    for name, grad in batch_param_grads.items():
        torch.testing.assert_close(grad, acc_param_grads[name], atol=1e-4, rtol=1e-4)

    # One shared bias shifts the win logit for every character and scene equally.
    with torch.no_grad():
        critic.win_head.bias.add_(1.0)
    shifted = critic.forward_prepared(batch, vis, None, rooms_concat, defs).win_logit
    torch.testing.assert_close(shifted, logits + 1.0)

    # Toggling draw_next_turn changes combat output.
    combat_idx = next(i for i, (_ch, sk) in enumerate(interleaved) if sk == 0)
    combat_ch = interleaved[combat_idx][0]
    in_combat_flip = CriticInputs(
        "c_flip",
        CriticDrawOrder(
            np.array([2 + (combat_idx % 3), 5], np.uint32),
            np.array([0, 1], np.uint32),
            next_turn_draw=np.array([0, 1], np.uint8),
        ),
        None, None, None, None,
    )
    l_flip = critic.plan_batch((0, 3), (in_combat_flip,), characters=(combat_ch,), scene_kinds=(0,), ascensions=(9,), acts=(1,))
    out_flip = critic.forward_prepared(
        l_flip.bind(torch.device("cpu"), None), vis[3 * combat_idx:3 * combat_idx + 3], None, None, defs,
    ).win_logit
    assert not torch.allclose(out_flip, shifted[combat_idx:combat_idx + 1])

    # Event 0 is padding. A known event changes the value while its embedding stays detached.
    map_idx = next(i for i, (_ch, sk) in enumerate(interleaved) if sk == 2)
    map_ch = interleaved[map_idx][0]
    l_m = critic.plan_batch(
        (0, 3), (inputs_all[map_idx],), characters=(map_ch,), scene_kinds=(2,), ascensions=(9,), acts=(1,),
    )
    event_id = int(inputs_all[map_idx].unknown_rooms.event_definition_index[0])  # type: ignore[union-attr]

    def map_logits() -> torch.Tensor:
        return critic.forward_prepared(
            l_m.bind(torch.device("cpu"), None), vis[3 * map_idx:3 * map_idx + 3], None,
            per_item_rooms[map_idx], defs,
        ).win_logit

    with torch.no_grad():
        defs.weight[0].add_(10)
        torch.testing.assert_close(map_logits(), shifted[map_idx:map_idx + 1])
        defs.weight[event_id].add_(10)
    changed = map_logits()
    assert not torch.allclose(changed, shifted[map_idx:map_idx + 1])
    changed.sum().backward()
    assert defs.weight.grad is None


@pytest.mark.parametrize("split", [False, True])
def test_frozen_cache_refresh_keeps_character_tables_in_place(split: bool) -> None:
    from autospire.config import CharacterExpertsConfig, CriticConfig

    torch.manual_seed(91)
    chars = ("Ironclad", "Silent", "Defect")
    model = RecipePolicy(
        16, 16,
        operations=("play", "end"), roles=("source",),
        compute_dtype=torch.bfloat16, heads=2, schedule="AB",
        critic=CriticConfig(layers=1, readout_layers=1),
        character_experts=CharacterExpertsConfig(layers="A" if split else "AB", shared_width=16, expert_width=8, characters=chars),
    )
    model.enable_frozen_cache()
    character_branch = model.scene.blocks[0].character_experts
    assert character_branch is not None and character_branch.frozen_w_in is not None
    assert character_branch.frozen_w_in.shape[0] == len(chars)
    char_ptr = character_branch.frozen_w_in.data_ptr()

    model.disable_frozen_cache()
    ic_idx = character_branch.name_to_index["Ironclad"]
    with torch.no_grad():
        character_branch.w_out[ic_idx].fill_(0.25)
    model.enable_frozen_cache()
    assert character_branch.frozen_w_in.data_ptr() == char_ptr
    assert character_branch.frozen_w_out is not None
    wo = character_branch.frozen_w_out[ic_idx]
    torch.testing.assert_close(wo, torch.full_like(wo, 0.25), atol=0, rtol=0)


def test_v8_dense_scalar_projection_distinguishes_permuted_end_turn_scalars() -> None:
    from autospire.config import CharacterExpertsConfig, CriticConfig
    from autospire.recipes import RecipeAction, RecipeOperand
    from autospire.representation.scene_schema import V8_ACTION_SCALAR_DIM
    from tests.autospire.conftest import native_decision

    torch.manual_seed(303)
    width = 32
    chars = ("Ironclad", "Silent")
    model = RecipePolicy(
        32, width,
        operations=OPERATIONS, roles=ROLES,
        compute_dtype=torch.float32, heads=2, schedule="AB",
        critic=CriticConfig(layers=1, readout_layers=1),
        character_experts=CharacterExpertsConfig(layers="AB", shared_width=16, expert_width=16, characters=chars),
    )
    assert model.action_head.scalar_proj.weight.shape == (width, V8_ACTION_SCALAR_DIM)
    with torch.no_grad():
        model.action_head.scorer_out_w.normal_(std=0.35)
        model.action_head.group_scorer_out_w.normal_(std=0.35)

    def _decision_with_scalars(vals: tuple[int, int, int, int]) -> object:
        ops = tuple(
            RecipeOperand(name, "scalar", val)
            for name, val in zip(
                ("incoming_total_damage", "incoming_unblocked_hp_loss", "hp_after_end_turn", "lethal_if_end_turn"),
                vals,
                strict=True,
            )
        )
        return native_decision(
            f"et_{vals}",
            [[1], [2]],
            actions=(RecipeAction("end_turn", 0, ops), RecipeAction("play_card", 1, ())),
            sections=(("combat", 1), ("hand", 1)),
        )

    p_a = model.prepare_decision(_decision_with_scalars((16, 1, 15, 0)), character="Ironclad")  # type: ignore[arg-type]
    p_b = model.prepare_decision(_decision_with_scalars((16, 15, 1, 0)), character="Ironclad")  # type: ignore[arg-type]
    out_a = model.decisions((p_a,), online=False)[0].root_log_probs
    out_b = model.decisions((p_b,), online=False)[0].root_log_probs
    assert not torch.allclose(out_a, out_b, atol=1e-3)
    assert not torch.equal(out_a.bfloat16(), out_b.bfloat16())

    model.zero_grad()
    out_a[0].backward()
    assert model.action_head.scalar_proj.weight.grad is not None
    # End-turn scalars live at dense slots 11..14; slot 14 (lethal=0) has signed_log1p(0)=0 -> zero grad.
    grad = model.action_head.scalar_proj.weight.grad
    for slot in (11, 12, 13):
        assert grad[:, slot].abs().sum().item() > 0.0
    assert grad[:, 14].abs().sum().item() == 0.0
