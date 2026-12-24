"""Integration tests for tools/sts2-bridge (v0.115.0 static catalog & same-seed parity)."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
BRIDGE_DLL = ROOT / "tools/sts2-bridge/src/Sts2Bridge.Headless/bin/Release/net9.0/Sts2Bridge.Headless.dll"
STS2_DLL = ROOT / "tools/sts2-bridge/lib/sts2.dll"
MOD_MANIFEST = ROOT / "tools/sts2-bridge/src/Sts2Bridge.LiveMod/mod_manifest.json"

_HAS_BRIDGE = shutil.which("dotnet") is not None and STS2_DLL.is_file() and BRIDGE_DLL.is_file()


def test_live_mod_manifest_schema() -> None:
    manifest = json.loads(MOD_MANIFEST.read_text(encoding="utf-8"))
    assert manifest["has_dll"] is True
    assert manifest["has_pck"] is False
    assert manifest["affects_gameplay"] is False
    assert "assembly" not in manifest


@pytest.mark.skipif(not _HAS_BRIDGE, reason="Requires local dotnet + tools/sts2-bridge/lib/sts2.dll")
def test_sts2_bridge_static_catalog_matches_v0115() -> None:
    proc = subprocess.run(
        ["dotnet", str(BRIDGE_DLL), "--static-catalog"],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    catalog = json.loads(proc.stdout)
    assert catalog["type"] == "static_catalog"
    assert catalog["model_count"] >= 1800
    expected_playable = {
        "CHARACTER.IRONCLAD",
        "CHARACTER.SILENT",
        "CHARACTER.DEFECT",
        "CHARACTER.REGENT",
        "CHARACTER.NECROBINDER",
        "CHARACTER.FOOL",
    }
    assert expected_playable.issubset(set(catalog["characters"]))
    assert "CHARACTER.DEPRIVED" not in catalog["characters"]
    assert catalog["cards"]["CARD.FEAR"]["card_type"] == "Skill"
    assert catalog["cards"]["CARD.STEADY_CADENCE"]["card_type"] == "Skill"
    assert catalog["cards"]["CARD.STEADY_CADENCE"]["energy_cost"] == 0
    assert catalog["cards"]["CARD.BLOSSOM_SHOT"]["stats"]["Damage"] == 14


@pytest.mark.skipif(not _HAS_BRIDGE, reason="Requires local dotnet + tools/sts2-bridge/lib/sts2.dll")
@pytest.mark.parametrize("character", ["Ironclad", "Fool"])
def test_sts2_bridge_headless_start_run_parity(character: str) -> None:
    payload = json.dumps({"cmd": "start_run", "character": character, "ascension": 0, "seed": "PARITY-1"}) + "\n"
    payload += json.dumps({"cmd": "quit"}) + "\n"
    proc = subprocess.run(
        ["dotnet", str(BRIDGE_DLL)],
        input=payload,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    lines = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    assert len(lines) == 1
    state = lines[0]
    assert state["type"] == "decision"
    assert state["progress"]["character"] == f"CHARACTER.{character.upper()}"
    assert state["progress"]["act"] == 1
    assert state["progress"]["hp"] == state["progress"]["max_hp"] > 0
    assert state["progress"]["gold"] == 99
    assert len(state["deck"]) == 10
    assert all(card["zone"] == "deck" for card in state["deck"])

    player_ents = [e for e in state["entities"] if e["entity_type"] == "player"]
    assert len(player_ents) == 1
    assert player_ents[0]["character"] == character.upper()
    assert player_ents[0]["act"] == 1
    assert player_ents[0]["ascension"] == 0

    map_obj = state.get("map") or {}
    assert len(map_obj.get("entities", [])) > 0
    rel_kinds = {r[2] for r in map_obj.get("relations", [])}
    assert "map_child" in rel_kinds

    move_cands = [c for c in state["candidates"] if c["kind"] == "MOVE_TO_NODE"]
    assert len(move_cands) > 0
    assert all(len(c["coord"]) == 2 and c["map_node_ref"].startswith("map:") for c in move_cands)


@pytest.mark.skipif(not _HAS_BRIDGE, reason="Requires local dotnet + tools/sts2-bridge/lib/sts2.dll")
def test_sts2_bridge_headless_move_to_node_and_encode_public_frame() -> None:
    payload = json.dumps({"cmd": "start_run", "character": "Ironclad", "ascension": 0, "seed": "PARITY-1"}) + "\n"
    payload += json.dumps({"cmd": "action", "index": 0}) + "\n"
    payload += json.dumps({"cmd": "quit"}) + "\n"
    proc = subprocess.run(
        ["dotnet", str(BRIDGE_DLL)],
        input=payload,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    lines = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    assert len(lines) == 2
    initial_state, next_state = lines
    assert initial_state["type"] == "decision"
    assert next_state["type"] == "decision"
    if next_state["in_combat"]:
        kinds = {c["kind"] for c in next_state["candidates"]}
        assert "END_TURN" in kinds
        assert all(c["kind"] in {"PLAY_CARD", "END_TURN", "USE_POTION", "DISCARD_POTION"} for c in next_state["candidates"])
