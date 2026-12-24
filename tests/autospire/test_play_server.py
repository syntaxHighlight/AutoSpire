"""Tests for Rust encode_public_frame slow path and `autospire play` local spectator server."""

from __future__ import annotations

import json
import threading
import urllib.request
from pathlib import Path

from autospire.cli import build_parser
from autospire.cli.play import LivePlayController, make_play_server, score_public_frame
from autospire.config import ModelConfig
from autospire.engine import critic_move_vocabulary
from autospire.engine.native import load_native_extension
from autospire.engine.training_vocabulary import InstalledVocabulary
from autospire.torch_model.recipe_runtime import recipe_policy

FORK = Path("vendor/spire-sim")


def _sample_public_state(monster_id: str = "MONSTER.BYRDONIS") -> dict:
    return {
        "type": "decision",
        "phase": "combat",
        "in_combat": True,
        "terminal": False,
        "victory": None,
        "progress": {
            "character": "CHARACTER.FOOL",
            "ascension": 0,
            "act": 1,
            "floor": 1,
            "hp": 77,
            "max_hp": 77,
            "gold": 99,
        },
        "entities": [
            {"ref": "player", "entity_type": "player", "content_id": "CHARACTER.FOOL", "hp": 77, "max_hp": 77, "block": 0, "energy": 3, "max_energy": 3},
            {"ref": "enemy:0", "entity_type": "enemy", "content_id": monster_id, "hp": 42, "max_hp": 42, "block": 0},
            {"ref": "hand:0", "entity_type": "card", "content_id": "CARD.STRIKE_FOOL", "pile": "hand", "cost": 1, "playable": True},
        ],
        "relations": [],
        "selection": None,
        "candidates": [
            {"index": 0, "kind": "play_card", "label": f"Play CARD.STRIKE_FOOL -> {monster_id}", "card_ref": "hand:0", "target_ref": "enemy:0"},
            {"index": 1, "kind": "end_turn", "label": "End Turn"},
        ],
        "deck": [],
        "map": None,
    }


def test_encode_public_frame_preserves_table_size_and_encodes_state() -> None:
    ext = load_native_extension(FORK)
    vocab = InstalledVocabulary.load(ext, Path("."), FORK)
    _, move_count = critic_move_vocabulary(vocab)
    assert vocab.table_size == 4302
    assert move_count == 330

    monster_id = next(d for d in vocab.definitions if d.startswith("MONSTER."))
    frame = ext.encode_public_frame(vocab._raw, json.dumps(_sample_public_state(monster_id)))
    assert frame.act == 1
    assert frame.floor == 1
    assert frame.in_combat == 1

    # Real RecipePolicy end-to-end forward on the encoded public frame
    model_cfg = ModelConfig.from_json({"width": 64, "heads": 2, "sceneLayers": "[A-B] | C", "precision": "float32"})
    model = recipe_policy(vocab.table_size, model_cfg, critic_move_count=move_count)
    model.eval()
    logits, _ = score_public_frame(model, frame, "CHARACTER.FOOL")
    assert len(logits) == 2
    assert all(abs(x) < 1e6 for x in logits)


def test_play_cli_parser_and_http_spectator_server() -> None:
    parser = build_parser()
    args = parser.parse_args(["play", "exp1", "--storage", "s3://autospire", "--port", "8765", "--paused"])
    assert args.command == "play"
    assert args.checkpoint == "exp1"
    assert args.paused is True

    ext = load_native_extension(FORK)
    vocab = InstalledVocabulary.load(ext, Path("."), FORK)
    monster_id = next(d for d in vocab.definitions if d.startswith("MONSTER."))
    controller = LivePlayController(
        ext,
        vocab,
        lambda _frame, n, _char: ([2.0] + [0.0] * (n - 1), 0.72),
        greedy=True,
        step_delay_ms=250,
        paused=False,
    )
    server = make_play_server(controller, "127.0.0.1", 0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        # 1. GET / returns spectator HTML
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/") as resp:
            assert resp.status == 200
            assert "AutoSpire Live Spectator" in resp.read().decode("utf-8")

        # 2. POST /decide returns argmax action + top_k + critic
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/decide",
            data=json.dumps(_sample_public_state(monster_id)).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            dec = json.loads(resp.read().decode("utf-8"))
        assert dec["action_index"] == 0
        assert len(dec["top_k"]) == 2
        assert dec["top_k"][0]["prob"] > 0.8
        assert abs(dec["critic"]["value"] - 0.72) < 1e-5

        # 3. POST /control updates delay & paused state
        creq = urllib.request.Request(
            f"http://127.0.0.1:{port}/control",
            data=json.dumps({"paused": True, "step_delay_ms": 900}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(creq) as resp:
            st = json.loads(resp.read().decode("utf-8"))
        assert st["paused"] is True
        assert st["step_delay_ms"] == 900
    finally:
        server.shutdown()
        server.server_close()
