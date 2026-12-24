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

_HAS_BRIDGE = shutil.which("dotnet") is not None and STS2_DLL.is_file() and BRIDGE_DLL.is_file()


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
    for char in ("CHARACTER.IRONCLAD", "CHARACTER.SILENT", "CHARACTER.DEFECT", "CHARACTER.REGENT", "CHARACTER.NECROBINDER", "CHARACTER.FOOL"):
        assert char in catalog["characters"]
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
    assert len((state.get("map") or {}).get("entities", [])) > 0
