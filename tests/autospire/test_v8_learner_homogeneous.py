"""Verify V8 single-character homogeneous Learner microbatching (pure dense GEMM) and `autospire play` parity."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from autospire.cli.play import score_public_frame
from autospire.config import CharacterExpertsConfig, CriticConfig, ModelConfig, OptimizerConfig
from autospire.engine.native import default_extension_path, load_native_extension
from autospire.engine.training_vocabulary import InstalledVocabulary, numeric_symbol_ids
from autospire.recipes import RecipeAction, RecipeRoutes
from autospire.representation.critic_inputs import CriticInputs
from autospire.representation.scene_schema import OPERATIONS, ROLES
from autospire.torch_model.layers import StaticMoEBranch
from autospire.torch_model.recipe_policy import RecipePolicy
from autospire.torch_model.recipe_runtime import sampling_policy
from autospire.training import rloo
from autospire.training.critic_credit import CriticCreditStep
from autospire.training.optimizing import make_optimizer
from autospire.training.rloo_math import RLOOOptions, Rollout
from autospire.training.rloo_plan import plan_recipe_update

ROOT = Path(__file__).resolve().parents[2]
FORK = ROOT / "vendor/spire-sim"
FROZEN_FIXTURE = Path(__file__).resolve().parent / "fixtures" / "bridge_public_states.json"


def test_learner_character_moe_batches_merge_across_characters_for_grouped_mm() -> None:
    """When characterExperts is enabled and budget allows, Learner merges characters into one canonical grouped_mm batch."""
    from test_recipe_batching import _decode, _rows, _step

    torch.manual_seed(808)
    chars = ("Ironclad", "Silent", "Fool")
    model = RecipePolicy(
        8, 16,
        operations=OPERATIONS, roles=ROLES, heads=2, schedule="AB",
        critic=CriticConfig(layers=1),
        character_experts=CharacterExpertsConfig("AB", 8, 8, chars),
    )
    opt = make_optimizer(model, OptimizerConfig(learning_rate=1e-3, weight_decay=0.0))

    frame = _decode(
        _rows(1, 2),
        RecipeRoutes((RecipeAction("end_turn", 0, ()), RecipeAction("leave_room", 1, ()))),
        sections=(("combat", 1), ("hand", 1)),
    )
    priv = CriticInputs(frame.revision, None, None, None, None, None)

    groups: list[tuple[Rollout, ...]] = []
    sampled_critic: dict[int, tuple[float, float]] = {}
    vis_key = 100
    for idx, ch in enumerate(chars):
        s0 = replace(_step(frame, frame, 0, character=ch), visible_key=vis_key)
        s1 = replace(_step(frame, frame, 1, character=ch), visible_key=vis_key + 1)
        sampled_critic[vis_key] = (0.5, 0.5)
        sampled_critic[vis_key + 1] = (0.5, 0.5)
        vis_key += 2
        with torch.no_grad():
            lps = model.training_batch_losses((((s0, s1), (0, 1), (True, True)),)).log_probs.tolist()
        groups.append((
            Rollout(
                (s0, s1), float(idx % 2), tuple(lps),
                critic_inputs=(priv, priv),
                critic_credit=(CriticCreditStep(True, 1), CriticCreditStep(True, 1)),
                character=ch,
            ),
            Rollout(
                (s1, s0), float((idx + 1) % 2), tuple(reversed(lps)),
                critic_inputs=(priv, priv),
                critic_credit=(CriticCreditStep(True, 1), CriticCreditStep(True, 1)),
                character=ch,
            ),
        ))

    grouped_calls = 0
    real_grouped = StaticMoEBranch.forward_grouped

    def count_grouped(self: StaticMoEBranch, *args: object, **kwargs: object) -> torch.Tensor:
        nonlocal grouped_calls
        grouped_calls += 1
        return real_grouped(self, *args, **kwargs)  # type: ignore[arg-type]

    with patch.object(StaticMoEBranch, "forward_grouped", autospec=True, side_effect=count_grouped):
        metrics = rloo.train_rloo(
            model,
            opt,
            tuple(groups),
            options=RLOOOptions(update_minibatches=1),
            training_memory_budget_bytes=256 << 20,
            sampled_critic_values=sampled_critic,
        )
    assert metrics.did_update
    assert metrics.device_batch_count == 1
    assert grouped_calls > 0

    # Verify the planner itself merges all 3 characters into 1 batch when budget allows.
    prepared_eps, _, _ = rloo._prepare(tuple(groups), RLOOOptions(update_minibatches=1), debug_validation=False)
    plan = plan_recipe_update(
        model, prepared_eps, memory=model.training_memory(0, 0), budget_bytes=256 << 20, optimizer_peak_bytes=0,
    )
    assert len(plan.shared_batches) == 1
    batch_chars = {blk.episode.character for blk in plan.shared_batches[0].blocks}
    assert batch_chars == set(chars)


@pytest.mark.skipif(not default_extension_path(FORK).is_file(), reason="compiled Rust simulator not present")
def test_autospire_play_score_public_frame_runs_v8_dense_model_with_public_previews() -> None:
    ext = load_native_extension(FORK)
    vocab = InstalledVocabulary.load(ext, ROOT, FORK)
    bundle = json.loads(FROZEN_FIXTURE.read_text(encoding="utf-8"))
    combat_state = bundle["combat_decision"]
    map_state = bundle["map_decision"]

    cfg = ModelConfig(width=32, heads=4, scene_schedule="AB", precision="float32")
    model = sampling_policy(
        vocab.table_size, cfg, device="cpu", numeric_symbol_ids=numeric_symbol_ids(vocab),
    ).eval()

    for state in (combat_state, map_state):
        frame = ext.encode_public_frame(vocab._raw, json.dumps(state))
        character = (state.get("progress") or {}).get("character")
        logits, value = score_public_frame(model, frame, character, ext=ext)
        assert value is None
        assert len(logits) == len(state["candidates"])
        assert np.all(np.isfinite(logits))
        assert np.isclose(np.exp(logits).sum(), 1.0, atol=1e-5)
