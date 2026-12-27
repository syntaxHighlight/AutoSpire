"""V2 architecture regression tests: QK-Norm, bias-free MoE, Critic MoE, dual-channel EntityEncoder, owner_tag perm, ActionHead."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from autospire.config import ModelConfig, TrainingConfig, read_config
from autospire.critic_inputs import CriticDrawOrder, CriticInputs
from autospire.recipes import RecipeRows
from autospire.representation.scene_layout import SceneEncoding
from autospire.representation.scene_schema import OPERATIONS, ROLES
from autospire.torch_model.critic import CriticHead
from autospire.torch_model.recipe_embedding import EntityRecipeEncoder
from autospire.torch_model.recipe_policy import RecipePolicy
from autospire.torch_model.scene_encoder import SceneEncoder

ROOT = Path(__file__).resolve().parents[2]


def test_v2_configs_load_and_build_all_moe_bias_free_model() -> None:
    model_cfg = ModelConfig.from_json(read_config(ROOT / "configs/models/scene-l12-d512-v2.yaml"))
    train_cfg = TrainingConfig.from_json(read_config(ROOT / "configs/training/rloo-48x4-g4-v2.yaml"))
    assert model_cfg.width == 512 and model_cfg.heads == 8
    assert model_cfg.character_experts is not None
    assert len(model_cfg.character_experts.layers) == 12
    assert model_cfg.character_experts.shared_width == 384
    assert model_cfg.character_experts.expert_width == 896
    assert train_cfg.groups_per_round == 48

    with torch.device("meta"):
        model = RecipePolicy(
            128, model_cfg.width, operations=OPERATIONS, roles=ROLES,
            compute_dtype=model_cfg.precision, heads=model_cfg.heads,
            schedule=model_cfg.scene_schedule, critic=model_cfg.critic,
            character_experts=model_cfg.character_experts,
            logit_softcap=model_cfg.logit_softcap,
            numeric_symbol_ids=(1, 2, 3),
        )
    assert all(b.has_character_experts for b in model.scene.blocks)
    assert all(b.feed_forward_in.bias is None and b.feed_forward_out.bias is None for b in model.scene.blocks)
    assert all(b.has_character_experts for b in model.critic.transformer.blocks)
    assert all(b.feed_forward_in.bias is None and b.feed_forward_out.bias is None for b in model.critic.transformer.blocks)
    assert model.critic.readout.out_features == 3 * len(model_cfg.character_experts.characters)


def test_dual_channel_entity_encoder_isolates_numeric_from_discrete_cardinality() -> None:
    torch.manual_seed(11)
    encoder = EntityRecipeEncoder(32, 16, torch.float32, numeric_symbol_ids=(20, 21, 22))
    with torch.no_grad():
        encoder.entity_ffn_out.weight.normal_(std=0.05)

    # Row 0: 1 discrete symbol + 1 numeric symbol; Row 1: 8 discrete symbols + SAME numeric symbol; Row 2: empty.
    rows = RecipeRows(
        3,
        np.array([0, 2, 11, 11], dtype=np.uint32),
        np.array([1, 20, 1, 2, 3, 4, 5, 6, 7, 8, 20], dtype=np.uint32),
        np.array([1.0, 0.75, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.75], dtype=np.float32),
    )
    out = encoder.encode_prepared(encoder.prepare_batch((rows,)))
    assert out.shape == (3, 16)
    # Empty row remains identically zero even with non-zero entity_ffn_out.
    assert torch.equal(out[2], torch.zeros(16))

    # Numeric channel norm is completely unaffected by how many discrete tags are present.
    with torch.no_grad():
        encoder.discrete_norm.weight.zero_()
    out_num_only = encoder.encode_prepared(encoder.prepare_batch((rows,)))
    torch.testing.assert_close(out_num_only[0], out_num_only[1], atol=1e-6, rtol=1e-6)


def test_scene_encoder_learnable_owner_tags_permutation_and_canonical_restore() -> None:
    torch.manual_seed(23)
    encoder = SceneEncoder(128, heads=4)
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

    # Encoding uses permuted tags and canonical_owner_tags temporarily restores identity in-place.
    layout = SceneEncoding(
        row_count=3,
        input_rows=np.array([0, 1, 2], dtype=np.int32),
        output_rows=np.array([0, 1, 2], dtype=np.int32),
        _folds=(), _owner_tags=((0, 0, 0, 0), (1, 0, 1, 0), (2, 1, 0, 0)),
        _cold_groups=(),
    )
    prep = encoder.prepare((layout,))
    entities = torch.randn(3, 128)
    out_perm, _, _ = encoder.encode_scene_prepared(prep, entities)
    with encoder.canonical_owner_tags():
        assert encoder.owner_tag_perm.data_ptr() == ptr
        assert torch.equal(encoder.owner_tag_perm, torch.arange(128))
        out_canon, _, _ = encoder.encode_scene_prepared(prep, entities)
    assert torch.equal(encoder.owner_tag_perm, perm)
    assert not torch.allclose(out_perm, out_canon)


def test_critic_full_moe_and_per_character_readout_isolation() -> None:
    torch.manual_seed(41)
    chars = ("Ironclad", "Silent", "Defect")
    critic = CriticHead(
        32, 8, heads=4, layers=2, feed_forward_width=64,
        readout_hidden_width=48, readout_layers=1,
        characters=chars, shared_hidden=16, expert_hidden=32,
    )
    assert all(b.has_character_experts for b in critic.transformer.blocks)
    assert critic.readout.out_features == 3 * len(chars)

    with torch.no_grad():
        critic.transformer.blocks[0].character_experts["Ironclad"].feed_forward_out.weight.normal_(std=0.2)
        critic.readout.weight.normal_(std=0.1)

    vis = torch.randn(6, 32)
    defs = nn.Embedding(8, 32)
    inp = (
        CriticInputs("d0", CriticDrawOrder(np.array([1], np.uint32), np.array([0], np.uint32)), None, None, None, None),
        CriticInputs("d1", CriticDrawOrder(np.array([2], np.uint32), np.array([0], np.uint32)), None, None, None, None),
    )
    layout = critic.plan_batch((0, 3, 6), inp, characters=("Ironclad", "Silent"))
    batch = layout.bind(torch.device("cpu"), None)
    logits = critic.forward_prepared(batch, vis, None, None, defs)
    assert logits.shape == (2, 3)

    # Perturbing Defect's expert & Defect's readout slice must NOT affect Ironclad or Silent.
    with torch.no_grad():
        critic.transformer.blocks[0].character_experts["Defect"].feed_forward_out.weight.fill_(1.0)
        critic.readout.weight[6:9].fill_(2.0)
    logits_after = critic.forward_prepared(batch, vis, None, None, defs)
    torch.testing.assert_close(logits_after, logits, atol=1e-6, rtol=1e-6)

    # Interleaved characters (> len(chars) runs) must group into <= len(chars) contiguous slices and match per-item order.
    vis_many = torch.randn(14, 32)
    interleaved_chars = ("Ironclad", "Silent", "Defect", "Ironclad", "Silent", "Defect", "Ironclad")
    inps_many = tuple(
        CriticInputs(f"m{i}", CriticDrawOrder(np.array([1], np.uint32), np.array([0], np.uint32)), None, None, None, None)
        for i in range(len(interleaved_chars))
    )
    starts_many = tuple(range(0, 2 * len(interleaved_chars) + 1, 2))
    layout_many = critic.plan_batch(starts_many, inps_many, characters=interleaved_chars)
    assert layout_many.body_character_slices is not None
    assert len(layout_many.body_character_slices) == len(chars)
    logits_many = critic.forward_prepared(layout_many.bind(torch.device("cpu"), None), vis_many, None, None, defs)
    assert logits_many.shape == (len(interleaved_chars), 3)
    for i, ch in enumerate(interleaved_chars):
        single_layout = critic.plan_batch((0, 2), (inps_many[i],), characters=(ch,))
        single_out = critic.forward_prepared(
            single_layout.bind(torch.device("cpu"), None), vis_many[2 * i:2 * i + 2], None, None, defs,
        )
        torch.testing.assert_close(logits_many[i:i + 1], single_out, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_qk_rms_norm_and_dual_embedding_bag_and_root_pairs_parity() -> None:
    from kernels._triton_actor import root_pairs, static_dual_embedding_bag
    from kernels._triton_learner import qk_rms_norm

    device = torch.device("cuda")
    torch.manual_seed(55)

    # 1) Fused packed QK-RMSNorm forward + backward parity
    qkv = torch.randn(512, 3, 8, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
    q_norm = nn.RMSNorm(64, eps=1e-5).to(device)
    k_norm = nn.RMSNorm(64, eps=1e-5).to(device)
    with torch.no_grad():
        q_norm.weight.uniform_(0.5, 1.5)
        k_norm.weight.uniform_(0.5, 1.5)
    out = qk_rms_norm(qkv, q_norm, k_norm)
    grad_out = torch.randn_like(out)
    out.backward(grad_out)
    dqkv_tri = qkv.grad.detach().clone()
    dqw_tri = q_norm.weight.grad.detach().clone()
    dkw_tri = k_norm.weight.grad.detach().clone()

    qkv_ref = qkv.detach().clone().requires_grad_(True)
    q_w_ref = q_norm.weight.detach().clone().requires_grad_(True)
    k_w_ref = k_norm.weight.detach().clone().requires_grad_(True)
    qr, kr, vr = qkv_ref.unbind(1)
    out_ref = torch.stack((
        F.rms_norm(qr.float(), (64,), q_w_ref, 1e-5).to(torch.bfloat16),
        F.rms_norm(kr.float(), (64,), k_w_ref, 1e-5).to(torch.bfloat16),
        vr,
    ), dim=1)
    out_ref.backward(grad_out)
    torch.testing.assert_close(out, out_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(dqkv_tri, qkv_ref.grad, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(dqw_tri, q_w_ref.grad, atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(dkw_tri, k_w_ref.grad, atol=5e-2, rtol=5e-2)

    # 2) static_dual_embedding_bag vs PyTorch dual F.embedding_bag parity
    w = torch.randn(32, 128, device=device, dtype=torch.bfloat16)
    mask = torch.zeros(32, device=device, dtype=torch.uint8)
    mask[16:] = 1
    indices = torch.tensor([1, 17, 3, 20, 25, 2], device=device, dtype=torch.int32)
    offsets = torch.tensor([0, 3, 3, 6, 6], device=device, dtype=torch.int32)
    coeffs = torch.tensor([1.0, 0.5, 1.0, 2.0, -0.25, 1.0], device=device, dtype=torch.float32)
    disc_s, num_s = static_dual_embedding_bag(indices, w, offsets, mask, coeffs)
    assert torch.equal(disc_s[1], torch.zeros(128, device=device, dtype=torch.bfloat16))
    assert torch.equal(num_s[3], torch.zeros(128, device=device, dtype=torch.bfloat16))
    enc = EntityRecipeEncoder(32, 128, torch.bfloat16, numeric_symbol_ids=tuple(range(16, 32))).to(device)
    with torch.no_grad():
        enc.embedding.weight.copy_(w.float())
        enc.entity_ffn_out.weight.normal_(std=0.05)
    enc.publish_compute_weights()
    out_static = enc.encode_static(indices, offsets, coeffs)
    rows = RecipeRows(4, offsets.cpu().numpy().astype(np.uint32), indices.cpu().numpy().astype(np.uint32), coeffs.cpu().numpy())
    out_prep = enc.encode_prepared(enc.prepare_batch((rows,)))
    torch.testing.assert_close(out_static, out_prep, atol=2e-2, rtol=2e-2)

    # 3) _root_pairs non-saturating + signed log1p parity vs encode_action_routes (1D V2 + 2D V3)
    from autospire.representation.recipe_steps import ActionRoutes, OperandRoutes
    from autospire.torch_model.action_head import encode_action_routes

    ctx = torch.randn(4, 64, device=device, dtype=torch.float32)
    keys = torch.randn(4, 64, device=device, dtype=torch.float32)
    op_emb = nn.Embedding(4, 64).to(device)
    role_emb = nn.Embedding(4, 64).to(device)
    sc_w_1d = torch.randn(64, device=device)
    sc_w_2d = torch.randn(4, 64, device=device)
    pos_w = torch.randn(64, device=device)
    routes = ActionRoutes(
        operations=(0, 1),
        row=OperandRoutes(owners=(0,), roles=(0,), values=(2,)),
        scalar=OperandRoutes(owners=(0, 0, 1), roles=(1, 2, 1), values=(15, 3, -7)),
    )
    pairs = torch.tensor([0, 0, 0, 3, 1, 0, 3, 4], device=device, dtype=torch.int32)
    args = torch.tensor([0, 0, 2, 2, 1, 15, 2, 2, 3, 2, 1, -7], device=device, dtype=torch.int32)
    for sc_w in (sc_w_1d, sc_w_2d):
        eager_vecs = encode_action_routes(
            routes, device=device, width=64, operation_embeddings=op_emb, role_embeddings=role_emb,
            scalar_weight=sc_w, position_weight=pos_w, row_source=ctx, preview_source=keys,
        )
        static_out = root_pairs(ctx, keys, op_emb.weight, role_emb.weight, sc_w, pos_w, pairs, args)
        torch.testing.assert_close(static_out[:, :64], eager_vecs, atol=1e-5, rtol=1e-5)


def test_v3_config_builds_three_way_moe_four_action_heads_and_dual_domain_four_head_critic() -> None:
    from autospire.representation.preview_parameters import parameter_breakdown
    from autospire.representation.scene_schema import SCENE_KINDS
    from autospire.torch_model.recipe_runtime import recipe_policy
    from autospire.training.optimizing import muon_parameter_names

    cfg = ModelConfig.from_json(read_config(ROOT / "configs/models/scene-l8-d256-v3.yaml"))
    with torch.device("meta"):
        model = recipe_policy(4096, cfg, critic_move_count=256, device=torch.device("meta"))

    assert model.successor_head is None
    assert model.removed is None
    assert model.action_head is None
    assert model.scene_action_heads is not None
    assert tuple(model.scene_action_heads.keys()) == SCENE_KINDS
    assert model.scalar_weight.shape == (len(ROLES), cfg.width)
    assert len(model.scene.blocks) == 8
    assert all(b.has_character_experts and b.has_scene_experts for b in model.scene.blocks)
    assert all(b.active_feed_forward_width == 256 + 384 + 256 for b in model.scene.blocks)
    assert len(model.critic.transformer.blocks) == 3
    assert all(b.has_character_experts and b.has_scene_experts for b in model.critic.transformer.blocks)
    assert model.critic.act_boss_heads == 4
    assert model.critic.has_domain_readouts
    assert model.critic.readout is None
    assert model.critic.readout_combat is not None and model.critic.readout_combat.out_features == 24
    assert model.critic.readout_between is not None and model.critic.readout_between.out_features == 24
    assert model.critic.draw_next_turn is not None

    total = sum(p.numel() for p in model.parameters())
    active = model.active_parameter_count()
    assert 35_000_000 <= total <= 39_500_000
    assert 12_000_000 <= active <= 14_000_000
    pb_total = parameter_breakdown(cfg, training=True, vocabulary_size=4096, critic_move_count=256)
    pb_active = parameter_breakdown(cfg, training=True, vocabulary_size=4096, critic_move_count=256, active_only=True)
    assert pb_total["successor_scene"] == 0
    assert sum(pb_total.values()) == total
    assert sum(pb_active.values()) == active

    muon_names = muon_parameter_names(model)
    assert "critic.readout_combat.weight" not in muon_names
    assert "critic.readout_between.weight" not in muon_names
    assert "critic.readout_blocks_combat.0.weight" in muon_names
    assert "critic.readout_blocks_between.0.weight" in muon_names
    assert "scene.blocks.0.scene_experts.combat.feed_forward_in.weight" in muon_names
    assert "scene_action_heads.combat.scorer_in.weight" in muon_names
    assert "scene_action_heads.combat.scorer_out.weight" not in muon_names
    assert "scalar_weight" not in muon_names


def test_v3_three_way_moe_and_scene_action_heads_routing_isolation_and_backward() -> None:
    from autospire.config import CharacterExpertsConfig, CriticConfig, SceneExpertsConfig
    from autospire.recipes import RecipeAction, RecipeOperand
    from autospire.representation.scene_schema import SCENE_KINDS
    from tests.autospire.conftest import native_decision

    torch.manual_seed(77)
    chars = ("Ironclad", "Silent", "Defect")
    model = RecipePolicy(
        32, 32,
        operations=OPERATIONS, roles=ROLES,
        compute_dtype=torch.float32, heads=2, schedule="AB",
        critic=CriticConfig(layers=1, readout_layers=1, act_boss_heads=4, domain_readouts=True),
        critic_move_count=8,
        character_experts=CharacterExpertsConfig(layers="AB", shared_width=16, expert_width=16, characters=chars),
        scene_experts=SceneExpertsConfig(layers="AB", expert_width=16, scenes=SCENE_KINDS),
        scene_action_heads=True,
    )
    assert model.successor_head is None and model.removed is None
    with torch.no_grad():
        for b in model.scene.blocks:
            for exp in b.character_experts.values():
                exp.feed_forward_out.weight.normal_(std=0.2)
            for exp in b.scene_experts.values():
                exp.feed_forward_out.weight.normal_(std=0.2)
        assert model.scene_action_heads is not None
        for head in model.scene_action_heads.values():
            head.scorer_out.weight.normal_(std=0.3)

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
    p_map = model.prepare_decision(d_map, character="Silent")
    p_card = model.prepare_decision(d_card, character="Ironclad")
    assert (p_combat.scene_kind, p_map.scene_kind, p_card.scene_kind) == (0, 2, 1)

    batch_out = model.decisions((p_combat, p_map, p_card), online=False)
    for item, out in zip((p_combat, p_map, p_card), batch_out, strict=True):
        single = model.decisions((item,), online=False)[0]
        torch.testing.assert_close(out.root_log_probs, single.root_log_probs, atol=1e-5, rtol=1e-5)

    # Perturb inactive Defect expert, meta scene expert, and meta ActionHead: zero effect on (combat, map, card_select).
    baseline = [o.root_log_probs.detach().clone() for o in batch_out]
    with torch.no_grad():
        model.scene.blocks[0].character_experts["Defect"].feed_forward_out.weight.fill_(5.0)
        model.scene.blocks[0].scene_experts["meta"].feed_forward_out.weight.fill_(5.0)
        model.scene_action_heads["meta"].scorer_out.weight.fill_(5.0)
    after_inactive = model.decisions((p_combat, p_map, p_card), online=False)
    for before, after in zip(baseline, after_inactive, strict=True):
        torch.testing.assert_close(after.root_log_probs, before, atol=1e-6, rtol=1e-6)

    # Perturbing card_select's ActionHead meaningfully changes p_card probabilities while leaving p_combat and p_map untouched.
    with torch.no_grad():
        model.scene_action_heads["card_select"].scorer_out.weight.add_(2.5)
    after_card = model.decisions((p_combat, p_map, p_card), online=False)
    torch.testing.assert_close(after_card[0].root_log_probs, baseline[0], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(after_card[1].root_log_probs, baseline[1], atol=1e-6, rtol=1e-6)
    assert not torch.allclose(after_card[2].root_log_probs, baseline[2], atol=1e-3)
    assert abs(float((after_card[2].root_log_probs[0] - after_card[2].root_log_probs[1]).detach())) > 1e-2

    # Perturbing map's ActionHead affects ONLY p_map, not p_combat or p_card.
    card_after_edit = after_card[2].root_log_probs.detach().clone()
    with torch.no_grad():
        model.scene_action_heads["map"].scorer_out.weight.add_(2.0)
    after_map = model.decisions((p_combat, p_map, p_card), online=False)
    torch.testing.assert_close(after_map[0].root_log_probs, baseline[0], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(after_map[2].root_log_probs, card_after_edit, atol=1e-6, rtol=1e-6)
    assert not torch.allclose(after_map[1].root_log_probs, baseline[1])

    # Backward populates grads ONLY on active experts (Ironclad, Silent; combat, map, card_select).
    model.zero_grad()
    loss = sum(o.root_log_probs[0] for o in after_map)
    loss.backward()
    assert model.scene.blocks[0].character_experts["Ironclad"].feed_forward_out.weight.grad is not None
    assert model.scene.blocks[0].character_experts["Defect"].feed_forward_out.weight.grad is None
    assert model.scene.blocks[0].scene_experts["combat"].feed_forward_out.weight.grad is not None
    assert model.scene.blocks[0].scene_experts["meta"].feed_forward_out.weight.grad is None
    assert model.scene_action_heads["combat"].scorer_out.weight.grad is not None
    assert model.scene_action_heads["meta"].scorer_out.weight.grad is None


def test_v3_critic_dual_domain_four_heads_draw_next_turn_and_room_event_ids() -> None:
    from autospire.critic_inputs import CriticUnknownRooms
    from autospire.representation.scene_schema import SCENE_KINDS

    torch.manual_seed(88)
    chars = ("Ironclad", "Silent")
    critic = CriticHead(
        32, 8, heads=2, layers=2, feed_forward_width=48,
        readout_hidden_width=32, readout_layers=1,
        act_boss_heads=4, domain_readouts=True,
        characters=chars, shared_hidden=16, expert_hidden=16,
        scenes=SCENE_KINDS, scene_expert_hidden=16,
    )
    assert critic.act_boss_heads == 4 and critic.has_domain_readouts and critic.has_scene_experts
    assert critic.readout_combat is not None and critic.readout_between is not None
    assert critic.draw_next_turn is not None
    with torch.no_grad():
        for b in critic.transformer.blocks:
            for exp in b.character_experts.values():
                exp.feed_forward_out.weight.normal_(std=0.2)
            for exp in b.scene_experts.values():
                exp.feed_forward_out.weight.normal_(std=0.2)
        critic.readout_combat.weight.normal_(std=0.2)
        critic.readout_between.weight.normal_(std=0.2)

    defs = nn.Embedding(16, 32)
    # Interleaved 4 scenes x 2 characters = 8 decisions (non-sorted order forces permutation & restoration).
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

    layout = critic.plan_batch(starts_all, inputs_all, characters=chars_all, scene_kinds=scenes_all)
    batch = layout.bind(torch.device("cpu"), None)
    weights_loss = torch.randn(len(interleaved), 4)

    # Batch forward + backward across all 4 scenes and both characters interleaved.
    critic.zero_grad()
    defs.zero_grad()
    vis_batch = vis.clone().requires_grad_(True)
    logits = critic.forward_prepared(batch, vis_batch, None, rooms_concat, defs, definition_grad_scale=0.5)
    assert logits.shape == (len(interleaved), 4)
    (logits * weights_loss).sum().backward()
    batch_vis_grad = vis_batch.grad.detach().clone()
    batch_defs_grad = defs.weight.grad.detach().clone()
    batch_param_grads = {
        name: param.grad.detach().clone()
        for name, param in critic.named_parameters()
        if param.grad is not None
    }

    # Single-item forward + accumulated backward parity for every decision, output, and parameter gradient.
    single_outputs: list[torch.Tensor] = []
    acc_param_grads: dict[str, torch.Tensor] = {}
    acc_defs_grad = torch.zeros_like(defs.weight)
    acc_vis_grads: list[torch.Tensor] = []
    for i, (ch, sk) in enumerate(interleaved):
        critic.zero_grad()
        defs.zero_grad()
        v_i = vis[3 * i:3 * i + 3].clone().requires_grad_(True)
        l_i = critic.plan_batch((0, 3), (inputs_all[i],), characters=(ch,), scene_kinds=(sk,))
        out_i = critic.forward_prepared(
            l_i.bind(torch.device("cpu"), None), v_i, None, per_item_rooms[i], defs, definition_grad_scale=0.5,
        )
        single_outputs.append(out_i.detach())
        (out_i * weights_loss[i:i + 1]).sum().backward()
        acc_vis_grads.append(v_i.grad.detach().clone())
        if defs.weight.grad is not None:
            acc_defs_grad.add_(defs.weight.grad)
        for name, param in critic.named_parameters():
            if param.grad is not None:
                acc_param_grads[name] = acc_param_grads.get(name, torch.zeros_like(param)) + param.grad.detach()

    torch.testing.assert_close(logits.detach(), torch.cat(single_outputs, dim=0), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(batch_vis_grad, torch.cat(acc_vis_grads, dim=0), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(batch_defs_grad, acc_defs_grad, atol=1e-5, rtol=1e-5)
    assert set(batch_param_grads) == set(acc_param_grads)
    for name, grad in batch_param_grads.items():
        torch.testing.assert_close(grad, acc_param_grads[name], atol=1e-4, rtol=1e-4)

    # Domain readout isolation: perturbing combat readout changes ONLY scene_kind==0, and between readout ONLY scene_kind!=0.
    saved = logits.detach().clone()
    with torch.no_grad():
        critic.readout_combat.weight.add_(3.0)
    after_combat_edit = critic.forward_prepared(batch, vis, None, rooms_concat, defs)
    for i, (_ch, sk) in enumerate(interleaved):
        if sk == 0:
            assert not torch.allclose(after_combat_edit[i], saved[i])
        else:
            torch.testing.assert_close(after_combat_edit[i], saved[i], atol=1e-6, rtol=1e-6)

    saved_after_combat = after_combat_edit.detach().clone()
    with torch.no_grad():
        critic.readout_between.weight.add_(3.0)
    after_between_edit = critic.forward_prepared(batch, vis, None, rooms_concat, defs)
    for i, (_ch, sk) in enumerate(interleaved):
        if sk == 0:
            torch.testing.assert_close(after_between_edit[i], saved_after_combat[i], atol=1e-6, rtol=1e-6)
        else:
            assert not torch.allclose(after_between_edit[i], saved_after_combat[i])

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
    l_flip = critic.plan_batch((0, 3), (in_combat_flip,), characters=(combat_ch,), scene_kinds=(0,))
    out_flip = critic.forward_prepared(
        l_flip.bind(torch.device("cpu"), None), vis[3 * combat_idx:3 * combat_idx + 3], None, None, defs,
    )
    assert not torch.allclose(out_flip, after_between_edit[combat_idx:combat_idx + 1])

    # room_event_ids: backward touches ONLY nonzero event ID (7), never 0, scaled strictly by definition_grad_scale.
    map_idx = next(i for i, (_ch, sk) in enumerate(interleaved) if sk == 2)
    map_ch = interleaved[map_idx][0]
    l_m = critic.plan_batch((0, 3), (inputs_all[map_idx],), characters=(map_ch,), scene_kinds=(2,))
    event_id = int(inputs_all[map_idx].unknown_rooms.event_definition_index[0])  # type: ignore[union-attr]
    defs.zero_grad()
    logits_full = critic.forward_prepared(
        l_m.bind(torch.device("cpu"), None), vis[3 * map_idx:3 * map_idx + 3], None,
        per_item_rooms[map_idx], defs, definition_grad_scale=1.0,
    )
    logits_full.sum().backward()
    assert defs.weight.grad is not None
    grad_full_ev = defs.weight.grad[event_id].clone()
    assert grad_full_ev.abs().sum().item() > 0.0
    assert defs.weight.grad[0].abs().sum().item() == 0.0

    defs.zero_grad()
    logits_half = critic.forward_prepared(
        l_m.bind(torch.device("cpu"), None), vis[3 * map_idx:3 * map_idx + 3], None,
        per_item_rooms[map_idx], defs, definition_grad_scale=0.5,
    )
    logits_half.sum().backward()
    torch.testing.assert_close(defs.weight.grad[event_id], grad_full_ev * 0.5, atol=1e-5, rtol=1e-5)


def test_v3_frozen_cache_refresh_keeps_separate_char_and_scene_tables_in_place() -> None:
    from autospire.config import CharacterExpertsConfig, CriticConfig, SceneExpertsConfig
    from autospire.representation.scene_schema import SCENE_KINDS

    torch.manual_seed(91)
    chars = ("Ironclad", "Silent", "Defect")
    model = RecipePolicy(
        16, 16,
        operations=("play", "end"), roles=("source",),
        compute_dtype=torch.bfloat16, heads=2, schedule="AB",
        critic=CriticConfig(layers=1, readout_layers=1, act_boss_heads=4, domain_readouts=True),
        character_experts=CharacterExpertsConfig(layers="AB", shared_width=16, expert_width=8, characters=chars),
        scene_experts=SceneExpertsConfig(layers="AB", expert_width=8, scenes=SCENE_KINDS),
        scene_action_heads=True,
    )
    model.enable_frozen_cache()
    block = model.scene.blocks[0]
    assert block.compute_weights is not None
    assert block.compute_weights.frozen_ffn is not None
    assert block.compute_weights.frozen_scene_ffn is not None
    # Verify NO 6x4 Cartesian product: character table has len(chars)=3, scene table has len(SCENE_KINDS)=4.
    assert block.compute_weights.frozen_ffn.inputs.shape[0] == len(chars)
    assert block.compute_weights.frozen_scene_ffn.inputs.shape[0] == len(SCENE_KINDS)
    char_ptr = block.compute_weights.frozen_ffn.inputs.data_ptr()
    scene_ptr = block.compute_weights.frozen_scene_ffn.inputs.data_ptr()

    model.disable_frozen_cache()
    with torch.no_grad():
        block.scene_experts["combat"].feed_forward_out.weight.fill_(0.25)
    model.enable_frozen_cache()
    assert block.compute_weights.frozen_ffn.inputs.data_ptr() == char_ptr
    assert block.compute_weights.frozen_scene_ffn.inputs.data_ptr() == scene_ptr
    _, wo = block.compute_weights.frozen_scene_ffn.for_scene("combat")
    torch.testing.assert_close(wo, torch.full_like(wo, 0.25), atol=0, rtol=0)

    # Confirm V2 state_dict has zero V3 keys (read-only V2 teacher loading compatibility).
    v2_cfg = ModelConfig.from_json(read_config(ROOT / "configs/models/scene-l8-d384-v2.yaml"))
    from autospire.torch_model.recipe_runtime import recipe_policy

    with torch.device("meta"):
        v2 = recipe_policy(128, v2_cfg, critic_move_count=16, device=torch.device("meta"))
    v2_keys = set(v2.state_dict())
    assert not any("scene_experts" in k or "scene_action_heads" in k or "draw_next_turn" in k for k in v2_keys)
    assert not any("readout_combat" in k or "readout_between" in k for k in v2_keys)
    assert "action_head.scorer_out.weight" in v2_keys
    assert "critic.readout.weight" in v2_keys
    assert "successor_head.out.weight" in v2_keys and "removed" in v2_keys
    assert v2.scalar_weight.shape == (v2_cfg.width,)


def test_v3_role_conditioned_scalar_weight_distinguishes_permuted_end_turn_scalars() -> None:
    from autospire.config import CharacterExpertsConfig, CriticConfig, SceneExpertsConfig
    from autospire.recipes import RecipeAction, RecipeOperand
    from autospire.representation.recipe_steps import ActionRoutes, OperandRoutes
    from autospire.representation.scene_schema import SCENE_KINDS
    from autospire.torch_model.action_head import encode_action_routes, score_static_scene_heads
    from tests.autospire.conftest import native_decision

    torch.manual_seed(303)
    width = 32
    chars = ("Ironclad", "Silent")
    v3 = RecipePolicy(
        32, width,
        operations=OPERATIONS, roles=ROLES,
        compute_dtype=torch.float32, heads=2, schedule="AB",
        critic=CriticConfig(layers=1, readout_layers=1, act_boss_heads=4, domain_readouts=True),
        character_experts=CharacterExpertsConfig(layers="AB", shared_width=16, expert_width=16, characters=chars),
        scene_experts=SceneExpertsConfig(layers="AB", expert_width=16, scenes=SCENE_KINDS),
        scene_action_heads=True,
    )
    assert v3.scalar_weight.shape == (len(ROLES), width)
    assert v3.scene_action_heads is not None
    with torch.no_grad():
        for head in v3.scene_action_heads.values():
            head.scorer_out.weight.normal_(std=0.35)

    op_id = OPERATIONS.index("end_turn")
    end_turn_roles = tuple(
        ROLES.index(name)
        for name in (
            "incoming_total_damage",
            "incoming_unblocked_hp_loss",
            "hp_after_end_turn",
            "lethal_if_end_turn",
        )
    )
    ctx = torch.randn(3, width, dtype=torch.float32)
    keys = torch.randn(3, width, dtype=torch.float32)

    # Permute END_TURN's 4 scalar operands: [16, 1, 15, 0] vs [16, 15, 1, 0].
    routes = ActionRoutes(
        operations=(op_id, op_id),
        row=OperandRoutes((), (), ()),
        scalar=OperandRoutes(
            owners=(0, 0, 0, 0, 1, 1, 1, 1),
            roles=(*end_turn_roles, *end_turn_roles),
            values=(16, 1, 15, 0, 16, 15, 1, 0),
        ),
    )
    vecs = encode_action_routes(
        routes, device=torch.device("cpu"), width=width,
        operation_embeddings=v3.operation_embeddings, role_embeddings=v3.role_embeddings,
        scalar_weight=v3.scalar_weight, position_weight=v3.position_weight,
        row_source=ctx, preview_source=keys,
    )
    fp32_diff = (vecs[0] - vecs[1]).abs().max().item()
    bf16_diff = (vecs[0].bfloat16() - vecs[1].bfloat16()).abs().max().item()
    assert fp32_diff > 0.2, f"Expected significant FP32 separation, got {fp32_diff}"
    assert bf16_diff > 0.2, f"Expected significant BF16 separation, got {bf16_diff}"
    assert not torch.equal(vecs[0].bfloat16(), vecs[1].bfloat16())

    # Dynamic vs static head parity (both mixed gather and single-scene fixed_scene).
    summaries = ctx[:1].expand(2, width)
    dynamic_scores = v3.scene_action_heads["combat"].score_raw(
        vecs, summaries, root_starts=(0, 2), compute_dtype=torch.float32,
    )
    static_inputs = torch.cat((vecs, summaries), dim=-1)
    starts = torch.tensor([0, 2], dtype=torch.int32)
    scene_ids = torch.zeros(2, dtype=torch.int32)
    static_scores = score_static_scene_heads(
        v3.scene_action_heads, static_inputs, starts, scene_ids, max_choices=4, compute_dtype=torch.float32,
    )
    static_fixed = score_static_scene_heads(
        v3.scene_action_heads, static_inputs, starts, scene_ids, max_choices=4, compute_dtype=torch.float32,
        fixed_scene="combat",
    )
    torch.testing.assert_close(static_scores, dynamic_scores, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(static_fixed, dynamic_scores, atol=1e-5, rtol=1e-5)
    assert abs(float((dynamic_scores[0] - dynamic_scores[1]).detach())) > 1e-2

    # End-to-end decision logits also separate the two scalar permutations and isolate scalar_weight gradients by role.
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

    p_a = v3.prepare_decision(_decision_with_scalars((16, 1, 15, 0)), character="Ironclad")  # type: ignore[arg-type]
    p_b = v3.prepare_decision(_decision_with_scalars((16, 15, 1, 0)), character="Ironclad")  # type: ignore[arg-type]
    out_a = v3.decisions((p_a,), online=False)[0].root_log_probs
    out_b = v3.decisions((p_b,), online=False)[0].root_log_probs
    assert not torch.allclose(out_a, out_b, atol=1e-3)
    assert not torch.equal(out_a.bfloat16(), out_b.bfloat16())

    v3.zero_grad()
    out_a[0].backward()
    assert v3.scalar_weight.grad is not None
    active_roles = set(end_turn_roles[:3])  # lethal_if_end_turn == 0 has signed_log1p(0) == 0
    for r_idx in range(len(ROLES)):
        row_norm = v3.scalar_weight.grad[r_idx].abs().sum().item()
        if r_idx in active_roles:
            assert row_norm > 0.0
        else:
            assert row_norm == 0.0

    # V2 read-only teacher compatibility: 1D scalar_weight state_dict loads strictly and scores identically.
    v2 = RecipePolicy(
        32, width,
        operations=OPERATIONS, roles=ROLES,
        compute_dtype=torch.float32, heads=2, schedule="AB | C",
        scene_action_heads=False,
    )
    assert v2.scalar_weight.shape == (width,)
    v2_state = {k: v.detach().clone() for k, v in v2.state_dict().items()}
    assert v2_state["scalar_weight"].ndim == 1
    v2_reloaded = RecipePolicy(
        32, width,
        operations=OPERATIONS, roles=ROLES,
        compute_dtype=torch.float32, heads=2, schedule="AB | C",
        scene_action_heads=False,
    )
    v2_reloaded.load_weights(v2_state, strict=True)
    p_v2 = v2_reloaded.prepare_decision(_decision_with_scalars((16, 1, 15, 0)))  # type: ignore[arg-type]
    torch.testing.assert_close(
        v2_reloaded.decisions((p_v2,), online=False)[0].root_log_probs,
        v2.decisions((p_v2,), online=False)[0].root_log_probs,
        atol=1e-6, rtol=1e-6,
    )
