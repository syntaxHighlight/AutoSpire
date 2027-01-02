"""Tests for Rust encode_public_frame slow path and `autospire play` local spectator server."""

from __future__ import annotations

import argparse
import http.client
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import patch

import pytest

from autospire.cli import build_parser
from autospire.cli.play import (
    _SPECTATOR_HTML,
    LivePlayController,
    _run_play,
    make_play_server,
    score_public_frame,
)
from autospire.config import ModelConfig
from autospire.engine import critic_move_vocabulary
from autospire.engine.native import load_native_extension
from autospire.engine.training_vocabulary import InstalledVocabulary
from autospire.live import (
    SPECTATOR_HTML,
)
from autospire.live import (
    LivePlayController as LiveControllerDirect,
)
from autospire.live import (
    make_play_server as make_play_server_direct,
)
from autospire.live import (
    score_public_frame as score_public_frame_direct,
)
from autospire.torch_model.recipe_runtime import sampling_policy
from autospire.torch_model.sampling_policy import SamplingPolicy

FORK = Path("vendor/spire-sim")


def _sample_public_state(monster_id: str = "MONSTER.BYRDONIS") -> dict:
    return {
        "type": "decision",
        "phase": "combat",
        "in_combat": True,
        "terminal": False,
        "victory": None,
        "paused": False,
        "pause_reason": None,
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
            {
                "ref": "player",
                "entity_type": "player",
                "character": "FOOL",
                "ascension": 0,
                "act": 1,
                "floor": 1,
                "hp": 77,
                "max_hp": 77,
                "block": 0,
                "gold": 99,
                "energy": 3,
                "max_energy": 3,
                "stars": 0,
                "round": 1,
            },
            {
                "ref": "enemy:0",
                "entity_type": "enemy",
                "content_id": monster_id,
                "hp": 42,
                "max_hp": 42,
                "block": 0,
                "position": 0,
                "known": True,
            },
            {
                "ref": "hand:0",
                "entity_type": "card",
                "content_id": "CARD.STRIKE_FOOL",
                "zone": "hand",
                "card_type": "Attack",
                "target_type": "AnyEnemy",
                "cost": 1,
                "playable": True,
                "stats": {"Damage": 6},
            },
        ],
        "relations": [],
        "selection": None,
        "candidates": [
            {
                "index": 0,
                "kind": "PLAY_CARD",
                "label": f"Play CARD.STRIKE_FOOL -> {monster_id}",
                "source_ref": "hand:0",
                "target_ref": "enemy:0",
            },
            {"index": 1, "kind": "END_TURN", "label": "End Turn"},
        ],
        "deck": [],
        "map": None,
    }


def test_encode_public_frame_preserves_table_size_and_encodes_state() -> None:
    ext = load_native_extension(FORK)
    vocab = InstalledVocabulary.load(ext, Path("."), FORK)
    _, move_count = critic_move_vocabulary(vocab)
    assert vocab.table_size > 0
    assert move_count == 330

    monster_id = next(d for d in vocab.definitions if d.startswith("MONSTER."))
    frame = ext.encode_public_frame(vocab._raw, json.dumps(_sample_public_state(monster_id)))
    assert frame.act == 1
    assert frame.floor == 1
    assert frame.in_combat == 1

    # Real SamplingPolicy end-to-end forward on the encoded public frame
    model_cfg = ModelConfig.from_json({"width": 64, "heads": 2, "sceneLayers": "[A-B]", "precision": "float32"})
    model = sampling_policy(vocab.table_size, model_cfg)
    assert type(model) is SamplingPolicy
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
        assert dec["execute"] is True
        assert dec["step_granted"] is False
        assert dec["paused"] is False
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


def test_spectator_html_escapes_interpolated_fields() -> None:
    assert _SPECTATOR_HTML == SPECTATOR_HTML
    assert LivePlayController is LiveControllerDirect
    assert make_play_server is make_play_server_direct
    assert score_public_frame is score_public_frame_direct
    assert "function esc(" in _SPECTATOR_HTML
    assert "${esc(p.character" in _SPECTATOR_HTML
    assert "${esc(d.latest.action_label)}" in _SPECTATOR_HTML
    assert "${esc(it.label)}" in _SPECTATOR_HTML


def test_play_server_security_guards_and_step_token_recovery() -> None:
    ext = load_native_extension(FORK)
    vocab = InstalledVocabulary.load(ext, Path("."), FORK)
    controller = LivePlayController(
        ext,
        vocab,
        lambda _frame, n, _char: ([1.0] * n, 0.5),
        paused=True,
    )
    # Step token should be restored if decide() fails before completing
    controller.control({"step": True})
    with pytest.raises(ValueError, match="no legal candidates"):
        controller.decide({"candidates": []})
    assert controller._step_tokens == 1

    server = make_play_server(controller, "127.0.0.1", 0)
    assert server.daemon_threads is True
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        # Cross-origin POST rejected with 403
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request(
            "POST",
            "/control",
            body=b'{"paused": false}',
            headers={"Content-Type": "application/json", "Origin": "https://evil.example"},
        )
        assert conn.getresponse().status == 403
        conn.close()

        # Same-origin POST allowed
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request(
            "POST",
            "/control",
            body=b'{"paused": true}',
            headers={"Content-Type": "application/json", "Origin": f"http://127.0.0.1:{port}"},
        )
        assert conn.getresponse().status == 200
        conn.close()

        # Malformed Content-Length -> 400
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.putrequest("POST", "/control")
        conn.putheader("Content-Length", "not-a-number")
        conn.endheaders()
        assert conn.getresponse().status == 400
        conn.close()

        # Negative Content-Length -> 400
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.putrequest("POST", "/control")
        conn.putheader("Content-Length", "-5")
        conn.endheaders()
        assert conn.getresponse().status == 400
        conn.close()

        # Oversized Content-Length -> 413
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.putrequest("POST", "/control")
        conn.putheader("Content-Length", str(5 * 1024 * 1024))
        conn.endheaders()
        assert conn.getresponse().status == 413
        conn.close()
    finally:
        server.shutdown()
        server.server_close()


def test_run_play_remote_restore_validates_name_and_uses_subdir() -> None:
    bad_args = argparse.Namespace(
        checkpoint="../escape",
        storage="s3://autospire",
        host="127.0.0.1",
        port=0,
        greedy=True,
        temperature=1.0,
        step_delay_ms=0,
        paused=False,
        device="cpu",
    )
    with pytest.raises(ValueError):
        _run_play(bad_args)

    captured_calls: list[tuple[str, Path, str, int | None]] = []

    def fake_restore(
        _backend: object, experiment: str, destination: Path, *, purpose: str, round_number: int | None = None,
    ) -> object:
        captured_calls.append((experiment, destination, purpose, round_number))
        raise RuntimeError("stop-after-restore-check")

    good_args = argparse.Namespace(**{**vars(bad_args), "checkpoint": "exp1/round-7"})
    with (
        patch("autospire.storage.S3Backend"),
        patch("autospire.training.checkpoint_store.restore_remote_checkpoint", side_effect=fake_restore),
        pytest.raises(RuntimeError, match="stop-after-restore-check"),
    ):
        _run_play(good_args)

    assert len(captured_calls) == 1
    exp_name, dest, purpose, rnd = captured_calls[0]
    assert exp_name == "exp1"
    assert purpose == "play"
    assert rnd == 7
    assert dest.name == "ckpt"
    assert not dest.exists()


@pytest.mark.parametrize("remote", [False, True])
def test_play_loads_only_manifest_and_model(
    tmp_path: Path, installed_vocab: InstalledVocabulary, remote: bool,
) -> None:
    from autospire.training.checkpoint import OPTIMIZER_NAME, save_checkpoint
    from tests.autospire._builders import InMemoryS3Client

    model = ModelConfig(16, 2, "A")
    saved = save_checkpoint(
        tmp_path, 1, model_configuration=model.to_json(),
        vocabulary={"recipeVocabularyID": installed_vocab.vocabulary_id, "tableSize": installed_vocab.table_size},
        weights=sampling_policy(installed_vocab.table_size, model, device="cpu").state_dict(),
        optimizer_configuration={}, optimizer_state={},
    )
    # Presence still matters for round selection, but inference must not deserialize this file.
    (saved.directory / OPTIMIZER_NAME).write_bytes(b"unreadable optimizer")
    fake = InMemoryS3Client()
    if remote:
        for path in saved.directory.iterdir():
            fake.objects["bucket", f"experiments/R1/checkpoints/round-1/{path.name}"] = path.read_bytes()
    args = build_parser().parse_args(["play", "R1", "--storage", "s3://bucket"] if remote else ["play", str(tmp_path)])
    with (
        patch("autospire.storage._make_s3_client", return_value=fake),
        patch.object(fake, "download_file", wraps=fake.download_file) as download,
        patch.object(InstalledVocabulary, "load", return_value=installed_vocab),
        patch("autospire.cli.play.make_play_server") as server,
    ):
        assert _run_play(args) == 0
        server.return_value.serve_forever.assert_called_once()
        assert sorted(Path(call.args[1]).name for call in download.call_args_list) == (
            ["checkpoint.json", "model.pt"] if remote else []
        )


def test_play_resolves_bare_name_explicit_dot_path_and_local_storage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, installed_vocab: InstalledVocabulary,
) -> None:
    from autospire.training.checkpoint import save_checkpoint

    ext = load_native_extension(FORK)
    monkeypatch.chdir(tmp_path)
    model = ModelConfig(16, 2, "A")
    weights = sampling_policy(installed_vocab.table_size, model, device="cpu").state_dict()
    vocab_meta = {"recipeVocabularyID": installed_vocab.vocabulary_id, "tableSize": installed_vocab.table_size}

    def _save_at(ckpt_dir: Path, round_number: int) -> Path:
        saved = save_checkpoint(
            ckpt_dir,
            round_number,
            model_configuration=model.to_json(),
            vocabulary=vocab_meta,
            weights=weights,
            optimizer_configuration={},
            optimizer_state={},
        )
        return saved.directory

    # Populate three distinct roots with the same name "R1":
    # 1) Bare default run dir: .local/runs/train/R1/checkpoints (round 1)
    # 2) Explicit ./R1/checkpoints (round 2)
    # 3) Local --storage archive/R1/checkpoints (rounds 3 and 4)
    bare_dir = tmp_path / ".local/runs/train/R1/checkpoints"
    explicit_dir = tmp_path / "R1/checkpoints"
    archive_root = tmp_path / "archive"
    archive_dir = archive_root / "R1/checkpoints"
    _save_at(bare_dir, 1)
    _save_at(explicit_dir, 2)
    _save_at(archive_dir, 3)
    _save_at(archive_dir, 4)

    # Verify _run_play end-to-end picks the right round for bare, ./R1, --storage <local>, and <exp>/round-N.
    for argv, expected_round in (
        (["play", "R1"], 1),
        (["play", "./R1"], 2),
        (["play", "R1", "--storage", str(archive_root)], 4),
        (["play", "R1/round-3", "--storage", str(archive_root)], 3),
    ):
        args = build_parser().parse_args(argv)
        seen_rounds: list[int] = []
        from autospire.training.evaluate import load_sampling_policy as real_load

        def _capture_load(
            meta: object,
            vocab: InstalledVocabulary,
            *,
            device: object = None,
            sink: list[int] = seen_rounds,
        ) -> object:
            sink.append(meta.completed_rounds)  # type: ignore[attr-defined]
            return real_load(meta, vocab, device=device)  # type: ignore[arg-type]

        with (
            patch("autospire.engine.native.load_native_extension", return_value=ext),
            patch("autospire.training.evaluate.load_sampling_policy", side_effect=_capture_load),
            patch.object(InstalledVocabulary, "load", return_value=installed_vocab),
            patch("autospire.cli.play.make_play_server") as server,
        ):
            assert _run_play(args) == 0
            server.return_value.serve_forever.assert_called_once()
        assert seen_rounds == [expected_round]

    # Invalid experiment name with --storage fails cleanly.
    bad_local = build_parser().parse_args(["play", "../escape", "--storage", str(archive_root)])
    with (
        patch("autospire.engine.native.load_native_extension", return_value=ext),
        pytest.raises(ValueError),
    ):
        _run_play(bad_local)


def test_play_unavailable_critic_value_renders_dash_without_privileged_inputs(
    installed_vocab: InstalledVocabulary,
) -> None:
    import re
    import subprocess

    ext = load_native_extension(FORK)
    monster_id = next(d for d in installed_vocab.definitions if d.startswith("MONSTER."))
    model_cfg = ModelConfig.from_json({"width": 32, "heads": 2, "sceneLayers": "[A-B]", "precision": "float32"})
    model = sampling_policy(installed_vocab.table_size, model_cfg, device="cpu")
    # Critic weights from a full training checkpoint must still be filtered out without error.
    weights_with_critic = dict(model.state_dict())
    weights_with_critic["critic.head.weight"] = model.state_dict()[next(iter(model.state_dict()))]
    model.load_weights(weights_with_critic)
    model.eval()

    frame = ext.encode_public_frame(installed_vocab._raw, json.dumps(_sample_public_state(monster_id)))
    logits, value = score_public_frame(model, frame, "CHARACTER.FOOL", ext=ext)
    assert len(logits) == 2
    assert value is None

    controller = LivePlayController(
        ext,
        installed_vocab,
        lambda f, _n, ch: score_public_frame(model, f, ch, ext=ext),
        greedy=True,
    )
    decision = controller.decide(_sample_public_state(monster_id))
    assert decision["critic"] == {"value": None}

    # Verify the spectator frontend formats missing critic value as "—" rather than "0.000".
    assert "(c.value ?? 0)" not in _SPECTATOR_HTML
    script_match = re.search(r"<script>([\s\S]*?)</script>", _SPECTATOR_HTML)
    assert script_match is not None
    js_check = (
        "const fn = ("
        + re.search(r"function fmtCriticValue\(v\)\s*\{[\s\S]*?\}", script_match.group(1)).group(0)  # type: ignore[union-attr]
        + ");\n"
        + "console.log(JSON.stringify(["
        + "fn(null), fn(undefined), fn(NaN), fn(0), fn(0.72)"
        + "]));"
    )
    out = subprocess.check_output(["node", "-e", js_check], text=True).strip()
    assert json.loads(out) == ["—", "—", "—", "0.000", "0.720"]


def test_play_pause_single_step_state_machine_and_refund_protocol() -> None:
    ext = load_native_extension(FORK)
    vocab = InstalledVocabulary.load(ext, Path("."), FORK)
    monster_id = next(d for d in vocab.definitions if d.startswith("MONSTER."))
    state = _sample_public_state(monster_id)
    controller = LivePlayController(
        ext,
        vocab,
        lambda _frame, n, _char: ([3.0] + [0.0] * (n - 1), None),
        greedy=True,
        step_delay_ms=0,
        paused=True,
    )

    # 1. Paused with 0 tokens -> do not execute
    r0 = controller.decide(state)
    assert r0["action_index"] == -1
    assert r0["paused"] is True
    assert r0["execute"] is False
    assert r0["step_granted"] is False
    assert r0["step_id"] is None
    assert controller.status()["history_count"] == 0

    # 2. Grant single step -> executes ONCE while keeping paused=True for subsequent polls
    st = controller.control({"step": True})
    assert st["paused"] is True
    assert st["pending_step_tokens"] == 1

    # Bridge-paused payload must not consume the granted step token
    bridge_paused = {
        "type": "decision",
        "phase": "shop",
        "in_combat": False,
        "terminal": False,
        "paused": True,
        "pause_reason": "unsupported_phase:shop",
        "candidates": [],
        "progress": state["progress"],
    }
    r_bridge = controller.decide(bridge_paused)
    assert r_bridge["action_index"] == -1
    assert r_bridge["execute"] is False
    assert r_bridge["step_granted"] is False
    assert r_bridge["paused"] is True
    assert r_bridge["pause_reason"] == "unsupported_phase:shop"
    assert controller.status()["pending_step_tokens"] == 1

    r1 = controller.decide(state)
    assert r1["action_index"] == 0
    assert r1["paused"] is True
    assert r1["execute"] is True
    assert r1["step_granted"] is True
    assert isinstance(r1["step_id"], str) and r1["step_id"].startswith("step-")
    assert controller.status()["history_count"] == 1
    assert controller.status()["pending_step_tokens"] == 0

    # 3. Poll again -> paused=True, execute=False, history unchanged
    r2 = controller.decide(state)
    assert r2["action_index"] == -1
    assert r2["paused"] is True
    assert r2["execute"] is False
    assert r2["step_granted"] is False
    assert controller.status()["history_count"] == 1

    # 4. Client-side failure/stale refund returns token once (idempotent)
    st_ref1 = controller.control({"refund_step_id": r1["step_id"]})
    assert st_ref1["pending_step_tokens"] == 1
    st_ref2 = controller.control({"refund_step_id": r1["step_id"]})
    assert st_ref2["pending_step_tokens"] == 1

    r3 = controller.decide(state)
    assert r3["action_index"] == 0
    assert r3["execute"] is True
    assert r3["step_granted"] is True
    assert r3["step_id"] != r1["step_id"]
    assert controller.status()["pending_step_tokens"] == 0

    # 5. Server-side encode error refunds token automatically
    controller.control({"step": True})
    bad_state = {**state, "candidates": [{"index": 0, "kind": "PLAY_CARD", "source_ref": "hand:99", "target_ref": "enemy:0"}]}
    with pytest.raises(ValueError, match="Unresolved public reference hand:99"):
        controller.decide(bad_state)
    assert controller.status()["pending_step_tokens"] == 1


def test_play_step_tokens_and_refunds_are_scoped_to_pause_generation() -> None:
    ext = load_native_extension(FORK)
    vocab = InstalledVocabulary.load(ext, Path("."), FORK)
    monster_id = next(d for d in vocab.definitions if d.startswith("MONSTER."))
    state = _sample_public_state(monster_id)
    controller = LivePlayController(
        ext,
        vocab,
        lambda _frame, n, _char: ([3.0] + [0.0] * (n - 1), None),
        greedy=True,
        step_delay_ms=0,
        paused=False,
    )

    # 1. Clicking Step while running must NOT accumulate a stale token that leaks into a later Pause.
    st_running = controller.control({"step": True})
    assert st_running["paused"] is False
    assert st_running["pending_step_tokens"] == 0
    r_run = controller.decide(state)
    assert r_run["execute"] is True
    assert r_run["paused"] is False
    assert r_run["step_granted"] is False

    st_paused = controller.control({"paused": True})
    assert st_paused["paused"] is True
    assert st_paused["pending_step_tokens"] == 0
    r_paused = controller.decide(state)
    assert r_paused["paused"] is True
    assert r_paused["step_granted"] is False
    assert r_paused["execute"] is False

    # 2. Resume invalidates outstanding step_ids; a stale refund cannot grant a token in a new pause generation.
    controller.control({"step": True})
    r_step = controller.decide(state)
    assert r_step["step_granted"] is True
    old_step_id = r_step["step_id"]
    assert isinstance(old_step_id, str)

    controller.control({"paused": False})
    assert controller.status()["pending_step_tokens"] == 0
    controller.control({"paused": True})
    st_after_stale_refund = controller.control({"refund_step_id": old_step_id})
    assert st_after_stale_refund["pending_step_tokens"] == 0
    r_still_paused = controller.decide(state)
    assert r_still_paused["paused"] is True
    assert r_still_paused["execute"] is False
    assert r_still_paused["step_granted"] is False

    # 3. Bridge-paused status is recorded and cleared when active decisions resume.
    bridge_paused = {
        "type": "decision",
        "phase": "combat",
        "in_combat": True,
        "terminal": False,
        "paused": True,
        "pause_reason": "action_running",
        "candidates": [],
        "progress": state["progress"],
    }
    r_bp = controller.decide(bridge_paused)
    assert r_bp["paused"] is True
    assert r_bp["pause_reason"] == "action_running"
    assert controller.status()["bridge_paused"] is True
    assert controller.status()["bridge_pause_reason"] == "action_running"

    controller.control({"paused": False})
    r_active = controller.decide(state)
    assert r_active["execute"] is True
    assert controller.status()["bridge_paused"] is False
    assert controller.status()["bridge_pause_reason"] is None

    # 4. If Pause -> Resume -> Pause happens mid-inference, the old generation's step grant is invalidated.
    entered = threading.Event()
    release = threading.Event()

    def slow_decide(_frame: object, n: int, _char: str | None) -> tuple[list[float], float | None]:
        entered.set()
        release.wait(timeout=5.0)
        return [2.0] + [0.0] * (n - 1), None

    race_ctrl = LivePlayController(ext, vocab, slow_decide, greedy=True, step_delay_ms=0, paused=True)
    race_ctrl.control({"step": True})
    result_box: list[dict] = []
    worker = threading.Thread(target=lambda: result_box.append(race_ctrl.decide(state)))
    worker.start()
    assert entered.wait(timeout=5.0)
    race_ctrl.control({"paused": False})
    race_ctrl.control({"paused": True})
    release.set()
    worker.join(timeout=5.0)
    assert len(result_box) == 1
    assert result_box[0]["paused"] is True
    assert result_box[0]["execute"] is False
    assert result_box[0]["step_granted"] is False
    assert result_box[0]["step_id"] is None
