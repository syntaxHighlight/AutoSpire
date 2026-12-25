"""Tests for symbol-aligned vocabulary expansion, checkpoint migration, and v0.115 Fool/tag modeling."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from autospire.config import ModelConfig, OptimizerConfig
from autospire.engine.native import default_extension_path, load_native_extension
from autospire.engine.training_vocabulary import InstalledVocabulary, vocabulary_symbols
from autospire.recipes import RecipeRows
from autospire.torch_model.recipe_embedding import EntityRecipeEncoder
from autospire.torch_model.recipe_runtime import recipe_policy
from autospire.training._support import _optimizer, _training_optimizer_state
from autospire.training.checkpoint import CheckpointError, remap_checkpoint_vocabulary, verify_checkpoint_tensors
from autospire.training.optimizing import make_optimizer

ROOT = Path(__file__).resolve().parents[2]
FORK = ROOT / "vendor/spire-sim"
EXT_PATH = default_extension_path(FORK)


def _tiny_model_config() -> ModelConfig:
    return ModelConfig.from_json({
        "width": 16,
        "heads": 2,
        "sceneLayers": "A | B",
        "critic": {"layers": 1, "readoutLayers": 1},
    })


def test_remap_checkpoint_vocabulary_preserves_shifted_rows_and_zero_shock_forward() -> None:
    old_symbols = ["cat:card_family:Defend", "cat:card_family:Strike", "def:CARD.FOOLISH_SHOT", "num:cost:bin:1"]
    # Insert "cat:card_family:Shoot" in the middle (shifting subsequent IDs!) and drop "num:cost:bin:1"
    new_symbols = [
        "cat:card_family:Defend",
        "cat:card_family:Shoot",
        "cat:card_family:Strike",
        "def:CARD.FOOLISH_SHOT",
        "num:stats.TunePower",
    ]
    old_moves = ["MOVE:A.HIT", "MOVE:C.BUFF"]
    new_moves = ["MOVE:A.HIT", "MOVE:B.BLOCK", "MOVE:C.BUFF"]

    cfg = _tiny_model_config()
    opt_cfg = OptimizerConfig.from_json({"learningRate": 1e-3, "learningRateSchedule": "constant", "warmupUpdates": 0})

    torch.manual_seed(7)
    old_model = recipe_policy(len(old_symbols) + 1, cfg, critic_move_count=len(old_moves))
    old_opt = make_optimizer(old_model, opt_cfg)
    # Run one dummy backward + step so AdamW moments are populated and non-zero.
    loss = old_model.entities.embedding.weight.pow(2).sum() + old_model.critic.enemy_move.weight.pow(2).sum()
    loss.backward()
    old_opt.step()
    old_opt.zero_grad()

    old_weights = {k: v.detach().clone() for k, v in old_model.state_dict().items()}
    old_opt_state = old_opt.state_tensors()

    new_model = recipe_policy(len(new_symbols) + 1, cfg, critic_move_count=len(new_moves))
    remapped_w, remapped_opt, report = remap_checkpoint_vocabulary(
        old_weights,
        old_opt_state,
        old_vocabulary={
            "recipeVocabularyID": "old-id",
            "tableSize": len(old_symbols) + 1,
            "symbols": old_symbols,
            "moves": old_moves,
        },
        new_symbols=new_symbols,
        new_moves=new_moves,
        expected_weights=new_model.state_dict(),
    )
    assert remapped_opt is not None
    assert report.migrated is True
    assert report.old_table_size == 5
    assert report.new_table_size == 6
    assert report.preserved == 3
    assert report.added == ("cat:card_family:Shoot", "num:stats.TunePower")
    assert report.dropped == ("num:cost:bin:1",)
    assert report.moves_preserved == 2
    assert report.moves_added == ("MOVE:B.BLOCK",)
    assert report.moves_dropped == ()

    # Row-level verification for shifted entity embedding and AdamW moments
    old_emb = old_weights["entities.embedding.weight"]
    new_emb = remapped_w["entities.embedding.weight"]
    assert torch.equal(new_emb[0], old_emb[0])  # PAD
    assert torch.equal(new_emb[1], old_emb[1])  # Defend
    assert torch.count_nonzero(new_emb[2]) == 0  # Shoot (new -> zero-init)
    assert torch.equal(new_emb[3], old_emb[2])  # Strike (shifted 2 -> 3)
    assert torch.equal(new_emb[4], old_emb[3])  # FOOLISH_SHOT (shifted 3 -> 4)
    assert torch.count_nonzero(new_emb[5]) == 0  # TunePower (new -> zero-init)

    assert torch.equal(
        remapped_opt["adamw.entities.embedding.weight.exp_avg"][4],
        old_opt_state["adamw.entities.embedding.weight.exp_avg"][3],
    )
    assert torch.count_nonzero(remapped_opt["adamw.entities.embedding.weight.exp_avg"][2]) == 0

    # Critic move remapping
    assert torch.equal(remapped_w["critic.enemy_move.weight"][0], old_weights["critic.enemy_move.weight"][0])
    assert torch.count_nonzero(remapped_w["critic.enemy_move.weight"][1]) == 0
    assert torch.equal(remapped_w["critic.enemy_move.weight"][2], old_weights["critic.enemy_move.weight"][1])

    # Zero-shock forward pass equivalence: entity with FOOLISH_SHOT + new Shoot tag has identical embedding!
    old_enc = EntityRecipeEncoder(len(old_symbols) + 1, 16)
    old_enc.load_state_dict({"embedding.weight": old_emb}, strict=False)
    new_enc = EntityRecipeEncoder(len(new_symbols) + 1, 16)
    new_enc.load_state_dict({"embedding.weight": new_emb, "normalization.weight": old_enc.normalization.weight.detach()}, strict=False)
    old_rows = RecipeRows(1, np.array([0, 2], np.uint32), np.array([2, 3], np.uint32), np.array([1.0, 1.0], np.float32))
    new_rows = RecipeRows(1, np.array([0, 3], np.uint32), np.array([2, 3, 4], np.uint32), np.array([1.0, 1.0, 1.0], np.float32))
    out_old = old_enc.encode_prepared(old_enc.prepare_batch([old_rows]))
    out_new = new_enc.encode_prepared(new_enc.prepare_batch([new_rows]))
    assert torch.allclose(out_old, out_new, atol=1e-6)

    # Load into new model + optimizer and confirm new Shoot row receives non-zero gradient & updates
    new_model.load_weights(remapped_w)
    new_opt = make_optimizer(new_model, opt_cfg)
    new_opt.load_state_tensors(remapped_opt, expected_updates=1)
    y = new_model.entities.encode_prepared(new_model.entities.prepare_batch([new_rows]))
    y.sum().backward()
    assert new_model.entities.embedding.weight.grad is not None
    assert torch.count_nonzero(new_model.entities.embedding.weight.grad[2]) > 0
    new_opt.step()
    assert torch.count_nonzero(new_model.entities.embedding.weight[2]) > 0


def test_remap_checkpoint_vocabulary_requires_embedded_symbols_and_moves() -> None:
    w = {
        "entities.embedding.weight": torch.arange(12, dtype=torch.float32).view(3, 4),
        "critic.enemy_move.weight": torch.arange(8, dtype=torch.float32).view(2, 4),
    }
    remapped, _, report = remap_checkpoint_vocabulary(
        w,
        None,
        old_vocabulary={
            "recipeVocabularyID": "abc123",
            "tableSize": 3,
            "criticMoveCount": 2,
            "symbols": ["def:CARD.A", "def:CARD.B"],
            "moves": ["STUNNED", "HIT"],
        },
        new_symbols=["def:CARD.A", "def:CARD.A2", "def:CARD.B"],
        new_moves=["STUNNED", "BLOCK", "HIT"],
    )
    assert report.migrated is True
    assert report.added == ("def:CARD.A2",)
    assert report.moves_added == ("BLOCK",)
    assert torch.equal(remapped["entities.embedding.weight"][3], w["entities.embedding.weight"][2])
    assert torch.equal(remapped["critic.enemy_move.weight"][2], w["critic.enemy_move.weight"][1])

    # Source checkpoints without embedded symbols are rejected (legacy v4 baseline files are removed).
    with pytest.raises(CheckpointError, match="embedded 'symbols' list"):
        remap_checkpoint_vocabulary(
            w,
            None,
            old_vocabulary={"recipeVocabularyID": "missing-id", "tableSize": 3},
            new_symbols=["def:CARD.A", "def:CARD.A2", "def:CARD.B"],
        )

    # Remapping critic moves without embedded moves is also rejected.
    with pytest.raises(CheckpointError, match="missing critic move symbols"):
        remap_checkpoint_vocabulary(
            w,
            None,
            old_vocabulary={
                "recipeVocabularyID": "abc123",
                "tableSize": 3,
                "criticMoveVocabularyID": "old-moves",
                "criticMoveCount": 2,
                "symbols": ["def:CARD.A", "def:CARD.B"],
            },
            new_symbols=["def:CARD.A", "def:CARD.B"],
            new_moves=["STUNNED", "BLOCK", "HIT"],
            new_move_id="new-moves",
        )


@pytest.mark.skipif(not EXT_PATH.is_file(), reason="requires Rust campaign build")
def test_v0115_fool_tags_tune_and_embedded_symbol_migration() -> None:
    ext = load_native_extension(FORK)
    vocab = InstalledVocabulary.load(ext, ROOT, FORK)
    ids = json.loads(vocab.plan.payload.decode("utf-8"))["ids"]
    new_syms = list(vocabulary_symbols(vocab))

    fool_tags = ("cat:card_family:Shoot", "cat:card_family:OstyAttack", "cat:card_family:Minion", "cat:card_family:Shiv")
    for tag in fool_tags:
        assert tag in ids
    assert "num:stats.TunePower" in ids

    # Verify CARD.TUNE effect uses POWER.TUNE_POWER (not stale upgrade_card)
    tune_rows = vocab.inspect({"entity_type": "card", "content_id": "CARD.TUNE", "cost": 2, "stats": {"TunePower": 8}})
    eff_ids = set(int(x) for x in tune_rows.indices[int(tune_rows.offsets[1]):int(tune_rows.offsets[2])])
    assert ids["effect:operation:apply_power"] in eff_ids
    assert ids["def:POWER.TUNE_POWER"] in eff_ids

    # Verify a prior checkpoint with embedded symbols migrates cleanly when Fool tags are added.
    removed = set(fool_tags)
    old_syms = [sym for sym in new_syms if sym not in removed]
    dummy_w = {"entities.embedding.weight": torch.randn(len(old_syms) + 1, 8)}
    remapped, _, report = remap_checkpoint_vocabulary(
        dummy_w,
        None,
        old_vocabulary={
            "recipeVocabularyID": "prev-vocab",
            "tableSize": len(old_syms) + 1,
            "criticMoveCount": len(vocab.moves),
            "symbols": old_syms,
            "moves": list(vocab.moves),
        },
        new_symbols=new_syms,
        new_moves=vocab.moves,
    )
    assert report.migrated is True
    assert report.old_table_size == len(old_syms) + 1
    assert report.new_table_size == vocab.table_size
    assert report.preserved == len(old_syms)
    assert set(report.added) == removed
    assert report.dropped == ()
    assert remapped["entities.embedding.weight"].shape == (vocab.table_size, 8)


def test_remap_checkpoint_vocabulary_migrates_training_optimizer_state_with_scene_ema() -> None:
    old_symbols = ["cat:card_family:Defend", "cat:card_family:Strike", "def:CARD.FOOLISH_SHOT"]
    new_symbols = ["cat:card_family:Defend", "cat:card_family:Shoot", "cat:card_family:Strike", "def:CARD.FOOLISH_SHOT"]
    old_moves = ["MOVE:A.HIT", "MOVE:C.BUFF"]
    new_moves = ["MOVE:A.HIT", "MOVE:B.BLOCK", "MOVE:C.BUFF"]

    cfg = _tiny_model_config()
    opt_cfg = OptimizerConfig.from_json({"learningRate": 1e-3, "learningRateSchedule": "constant", "warmupUpdates": 0})

    torch.manual_seed(11)
    old_model = recipe_policy(len(old_symbols) + 1, cfg, critic_move_count=len(old_moves))
    old_opt = make_optimizer(old_model, opt_cfg)
    loss = sum(p.pow(2).sum() for p in old_model.parameters())
    loss.backward()
    old_opt.step()
    old_opt.zero_grad()
    old_model.advance_scene_ema(0.98)

    old_weights = {k: v.detach().clone() for k, v in old_model.state_dict().items()}
    old_opt_state = _training_optimizer_state(old_model, old_opt)
    assert "scene_encoder_ema.entities.embedding.weight" in old_opt_state

    new_model = recipe_policy(len(new_symbols) + 1, cfg, critic_move_count=len(new_moves))
    remapped_w, remapped_opt, report = remap_checkpoint_vocabulary(
        old_weights,
        old_opt_state,
        old_vocabulary={
            "recipeVocabularyID": "old-ema",
            "tableSize": len(old_symbols) + 1,
            "symbols": old_symbols,
            "moves": old_moves,
        },
        new_symbols=new_symbols,
        new_moves=new_moves,
        expected_weights=new_model.state_dict(),
    )
    assert report.migrated is True
    assert remapped_opt is not None
    ema_new = remapped_opt["scene_encoder_ema.entities.embedding.weight"]
    ema_old = old_opt_state["scene_encoder_ema.entities.embedding.weight"]
    assert ema_new.shape == (len(new_symbols) + 1, 16)
    assert torch.equal(ema_new[0], ema_old[0])
    assert torch.equal(ema_new[1], ema_old[1])
    assert torch.count_nonzero(ema_new[2]) == 0  # Shoot (new -> zero-init)
    assert torch.equal(ema_new[3], ema_old[2])  # Strike (shifted 2 -> 3)
    assert torch.equal(ema_new[4], ema_old[3])  # FOOLISH_SHOT (shifted 3 -> 4)

    verify_checkpoint_tensors(remapped_w, new_model.state_dict())
    restored_opt = _optimizer(new_model, opt_cfg.to_json(), remapped_opt, expected_updates=1)
    assert restored_opt.step_count == 1
    assert torch.equal(new_model.scene_ema_parameters()["entities.embedding.weight"], ema_new)

