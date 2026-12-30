"""Architecture regression tests: QK-Norm, bias-free MoE, Dense Critic, dual-channel EntityEncoder, owner_tag perm, ActionHead."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from autospire.config import ModelConfig, read_config
from autospire.recipes import RecipeRows
from autospire.representation.critic_inputs import CriticDrawOrder, CriticInputs
from autospire.representation.scene_layout import SceneEncoding
from autospire.representation.scene_schema import OPERATIONS, ROLES
from autospire.torch_model.critic import CriticHead
from autospire.torch_model.recipe_embedding import EntityRecipeEncoder
from autospire.torch_model.recipe_policy import RecipePolicy
from autospire.torch_model.scene_encoder import SceneEncoder

ROOT = Path(__file__).resolve().parents[2]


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
    encoder = SceneEncoder(128)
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
    )
    prep = encoder.prepare((layout,))
    entities = torch.randn(3, 128)
    out_perm, _ = encoder.encode_prepared(prep, entities)
    with encoder.canonical_owner_tags():
        assert encoder.owner_tag_perm.data_ptr() == ptr
        assert torch.equal(encoder.owner_tag_perm, torch.arange(128))
        out_canon, _ = encoder.encode_prepared(prep, entities)
    assert torch.equal(encoder.owner_tag_perm, perm)
    assert not torch.allclose(out_perm, out_canon)


def test_dense_critic_conditions_hl_gauss_and_aux_on_opening_scene_and_act() -> None:
    torch.manual_seed(41)
    critic = CriticHead(32, 8, heads=4, layers=2, feed_forward_width=64)
    assert all(b.character_experts is None and b.scene_experts is None for b in critic.transformer.blocks)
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
    assert not torch.isclose(expected_v[1:], expected_v[0]).any()
    expected_v[0].backward()
    for embedding, slot in (
        (critic.character_embedding, 0), (critic.scene_embedding, 0),
        (critic.ascension_embedding, 9), (critic.act_embedding, 1),
    ):
        assert embedding.weight.grad is not None
        assert embedding.weight.grad.any(dim=1).nonzero().flatten().tolist() == [slot]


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

    # 3) _root_pairs non-saturating + signed log1p parity vs encode_action_routes (2D role-conditioned scalar_weight)
    from autospire.representation.recipe_steps import ActionRoutes, OperandRoutes
    from autospire.torch_model.action_head import encode_action_routes

    ctx = torch.randn(4, 64, device=device, dtype=torch.float32)
    keys = torch.randn(4, 64, device=device, dtype=torch.float32)
    op_emb = nn.Embedding(4, 64).to(device)
    role_emb = nn.Embedding(4, 64).to(device)
    sc_w_2d = torch.randn(4, 64, device=device)
    pos_w = torch.randn(64, device=device)
    routes = ActionRoutes(
        group_ids=(0, 0),
        operations=(0, 1),
        row=OperandRoutes(owners=(0,), roles=(0,), values=(2,)),
        scalar=OperandRoutes(owners=(0, 0, 1), roles=(1, 2, 1), values=(15, 3, -7)),
    )
    pairs = torch.tensor([0, 0, 0, 3, 1, 0, 3, 4], device=device, dtype=torch.int32)
    args = torch.tensor([0, 0, 2, 2, 1, 15, 2, 2, 3, 2, 1, -7], device=device, dtype=torch.int32)
    eager_vecs = encode_action_routes(
        routes, device=device, width=64, operation_embeddings=op_emb, role_embeddings=role_emb,
        scalar_weight=sc_w_2d, position_weight=pos_w, row_source=ctx, preview_source=keys,
    )
    static_out = root_pairs(ctx, keys, op_emb.weight, role_emb.weight, sc_w_2d, pos_w, pairs, args)
    torch.testing.assert_close(static_out[:, :64], eager_vecs, atol=1e-5, rtol=1e-5)


def test_v6_config_builds_separate_expert_layers_hierarchical_actor_and_hl_gauss_critic() -> None:
    from autospire.representation.preview_parameters import parameter_breakdown
    from autospire.torch_model.layers import StaticMoEBranch
    from autospire.torch_model.recipe_runtime import recipe_policy
    from autospire.training.optimizing import muon_parameter_names

    cfg = ModelConfig.from_json(read_config(ROOT / "configs/models/scene-l12-d384-v6.yaml"))
    with torch.device("meta"):
        model = recipe_policy(4096, cfg, critic_move_count=256, device=torch.device("meta"))

    assert model.action_head.scorer_out_w.shape == (4, cfg.width)
    assert model.action_head.scorer_out_b.shape == (4,)
    assert model.action_head.scene_embed.weight.shape == (4, cfg.width)
    assert model.action_head.scene_film.weight.shape == (2 * cfg.width, cfg.width)
    assert model.scalar_weight.shape == (len(ROLES), cfg.width)
    assert model.action_head.group_scorer_out_w.shape == (4, cfg.width)
    assert model.action_head.group_scorer_out_b.shape == (4,)
    assert model.action_head.group_pool_w.shape == (4, cfg.width)
    assert model.action_head.cross_attn2.qkv.weight.shape == (3 * cfg.width, cfg.width)
    assert len(model.scene.blocks) == 12
    assert all(
        isinstance(b.character_experts, StaticMoEBranch) and b.scene_experts is None
        for b in model.scene.blocks[:4]
    )
    assert all(
        b.character_experts is None and isinstance(b.scene_experts, StaticMoEBranch)
        for b in model.scene.blocks[8:]
    )
    assert len(model.critic.transformer.blocks) == 4
    assert all(
        b.character_experts is None and b.scene_experts is None
        for b in (*model.scene.blocks[4:8], *model.critic.transformer.blocks)
    )
    assert [b.feed_forward_out.in_features for b in model.scene.blocks] == [640] * 4 + [1152] * 4 + [896] * 4
    assert all(b.active_feed_forward_width == 1152 for b in (*model.scene.blocks, *model.critic.transformer.blocks))
    assert model.critic.readout.out_features == 128

    total = sum(p.numel() for p in model.parameters())
    active = model.active_parameter_count()
    pb_total = parameter_breakdown(cfg, training=True, vocabulary_size=4096, critic_move_count=256)
    pb_active = parameter_breakdown(cfg, training=True, vocabulary_size=4096, critic_move_count=256, active_only=True)
    assert sum(pb_total.values()) == total
    assert sum(pb_active.values()) == active

    muon_names = muon_parameter_names(model)
    # Only Actor hidden Transformer backbone blocks use Muon; encoders, action_head, and all of Critic use AdamW.
    assert "scene.blocks.0.self_attention.qkv_proj.weight" in muon_names
    assert "scene.blocks.0.self_attention.out_proj.weight" in muon_names
    assert "scene.blocks.0.feed_forward_in.weight" in muon_names
    assert "scene.blocks.0.feed_forward_out.weight" in muon_names
    assert "scene.blocks.0.character_experts.w_in" in muon_names
    assert "scene.blocks.0.character_experts.w_out" in muon_names
    assert "scene.blocks.8.scene_experts.w_in" in muon_names
    assert "scene.blocks.11.scene_experts.w_out" in muon_names
    assert not any(name.startswith(("critic.", "entities.", "scene_encoder.", "action_head.")) for name in muon_names)
    assert "scalar_weight" not in muon_names


@pytest.mark.parametrize("split", [False, True])
def test_v5_static_moe_and_hierarchical_action_head_routing_isolation_and_backward(split: bool) -> None:
    from autospire.config import CharacterExpertsConfig, CriticConfig, SceneExpertsConfig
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
        scene_experts=SceneExpertsConfig(
            layers="CD" if split else "AB", shared_width=80 if split else None, expert_width=16, scenes=SCENE_KINDS,
        ),
    )
    with torch.no_grad():
        for b in model.scene.blocks:
            if b.character_experts is not None:
                b.character_experts.w_out.normal_(std=0.2)
            if b.scene_experts is not None:
                b.scene_experts.w_out.normal_(std=0.2)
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

    # Perturb inactive Defect expert, meta scene expert, and meta output head: zero effect on (combat, map, card_select).
    baseline = [o.root_log_probs.detach().clone() for o in batch_out]
    character_branch = model.scene.blocks[0].character_experts
    scene_branch = model.scene.blocks[-1 if split else 0].scene_experts
    assert character_branch is not None and scene_branch is not None
    with torch.no_grad():
        character_branch.w_out[character_branch.name_to_index["Defect"]].fill_(5.0)
        scene_branch.w_out[scene_branch.name_to_index["meta"]].fill_(5.0)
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
    assert scene_branch.w_out.grad is not None
    assert torch.count_nonzero(scene_branch.w_out.grad[scene_branch.name_to_index["combat"]]) > 0
    assert torch.count_nonzero(scene_branch.w_out.grad[scene_branch.name_to_index["meta"]]) == 0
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
def test_frozen_cache_refresh_keeps_separate_char_and_scene_tables_in_place(split: bool) -> None:
    from autospire.config import CharacterExpertsConfig, CriticConfig, SceneExpertsConfig
    from autospire.representation.scene_schema import SCENE_KINDS

    torch.manual_seed(91)
    chars = ("Ironclad", "Silent", "Defect")
    model = RecipePolicy(
        16, 16,
        operations=("play", "end"), roles=("source",),
        compute_dtype=torch.bfloat16, heads=2, schedule="AB",
        critic=CriticConfig(layers=1, readout_layers=1),
        character_experts=CharacterExpertsConfig(layers="A" if split else "AB", shared_width=16, expert_width=8, characters=chars),
        scene_experts=SceneExpertsConfig(
            layers="B" if split else "AB", shared_width=24 if split else None, expert_width=8, scenes=SCENE_KINDS,
        ),
    )
    model.enable_frozen_cache()
    character_branch = model.scene.blocks[0].character_experts
    scene_branch = model.scene.blocks[-1 if split else 0].scene_experts
    assert character_branch is not None and scene_branch is not None
    assert character_branch.frozen_w_in is not None and scene_branch.frozen_w_in is not None
    # Verify NO 6x4 Cartesian product: character table has len(chars)=3, scene table has len(SCENE_KINDS)=4.
    assert character_branch.frozen_w_in.shape[0] == len(chars)
    assert scene_branch.frozen_w_in.shape[0] == len(SCENE_KINDS)
    char_ptr = character_branch.frozen_w_in.data_ptr()
    scene_ptr = scene_branch.frozen_w_in.data_ptr()

    model.disable_frozen_cache()
    combat_idx = scene_branch.name_to_index["combat"]
    with torch.no_grad():
        scene_branch.w_out[combat_idx].fill_(0.25)
    model.enable_frozen_cache()
    assert character_branch.frozen_w_in.data_ptr() == char_ptr
    assert scene_branch.frozen_w_in.data_ptr() == scene_ptr
    assert scene_branch.frozen_w_out is not None
    wo = scene_branch.frozen_w_out[combat_idx]
    torch.testing.assert_close(wo, torch.full_like(wo, 0.25), atol=0, rtol=0)


def test_v3_role_conditioned_scalar_weight_distinguishes_permuted_end_turn_scalars() -> None:
    from autospire.config import CharacterExpertsConfig, CriticConfig, SceneExpertsConfig
    from autospire.recipes import RecipeAction, RecipeOperand
    from autospire.representation.recipe_steps import ActionRoutes, OperandRoutes
    from autospire.representation.scene_schema import SCENE_KINDS
    from autospire.torch_model.action_head import encode_action_routes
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
        scene_experts=SceneExpertsConfig(layers="AB", expert_width=16, scenes=SCENE_KINDS),
    )
    assert model.scalar_weight.shape == (len(ROLES), width)
    with torch.no_grad():
        model.action_head.scorer_out_w.normal_(std=0.35)
        model.action_head.group_scorer_out_w.normal_(std=0.35)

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
        group_ids=(0, 0),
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
        operation_embeddings=model.operation_embeddings, role_embeddings=model.role_embeddings,
        scalar_weight=model.scalar_weight, position_weight=model.position_weight,
        row_source=ctx, preview_source=keys,
    )
    fp32_diff = (vecs[0] - vecs[1]).abs().max().item()
    bf16_diff = (vecs[0].bfloat16() - vecs[1].bfloat16()).abs().max().item()
    assert fp32_diff > 0.2, f"Expected significant FP32 separation, got {fp32_diff}"
    assert bf16_diff > 0.2, f"Expected significant BF16 separation, got {bf16_diff}"
    assert not torch.equal(vecs[0].bfloat16(), vecs[1].bfloat16())

    # Dynamic vs static shared ActionHead parity.
    summaries = ctx[:1].expand(2, width)
    scene_ids = torch.zeros(2, dtype=torch.int32)
    dynamic_scores = model.action_head.score(
        vecs, summaries, scene_ids, root_starts=(0, 2), compute_dtype=torch.float32,
        action_groups=torch.zeros(2, dtype=torch.long), group_starts=(0, 1),
    )
    static_inputs = torch.cat((vecs, summaries), dim=-1)
    starts = torch.tensor([0, 2], dtype=torch.int32)
    static_scores = model.action_head.score_static(
        static_inputs, starts, scene_ids, max_choices=4, compute_dtype=torch.float32,
        action_groups=torch.zeros(2, dtype=torch.long), group_starts=torch.tensor([0, 1], dtype=torch.int32),
    )
    torch.testing.assert_close(static_scores, dynamic_scores, atol=1e-5, rtol=1e-5)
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

    p_a = model.prepare_decision(_decision_with_scalars((16, 1, 15, 0)), character="Ironclad")  # type: ignore[arg-type]
    p_b = model.prepare_decision(_decision_with_scalars((16, 15, 1, 0)), character="Ironclad")  # type: ignore[arg-type]
    out_a = model.decisions((p_a,), online=False)[0].root_log_probs
    out_b = model.decisions((p_b,), online=False)[0].root_log_probs
    assert not torch.allclose(out_a, out_b, atol=1e-3)
    assert not torch.equal(out_a.bfloat16(), out_b.bfloat16())

    model.zero_grad()
    out_a[0].backward()
    assert model.scalar_weight.grad is not None
    active_roles = set(end_turn_roles[:3])  # lethal_if_end_turn == 0 has signed_log1p(0) == 0
    for r_idx in range(len(ROLES)):
        row_norm = model.scalar_weight.grad[r_idx].abs().sum().item()
        if r_idx in active_roles:
            assert row_norm > 0.0
        else:
            assert row_norm == 0.0
