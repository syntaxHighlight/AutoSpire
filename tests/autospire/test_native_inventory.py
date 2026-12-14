import json
import sys
from pathlib import Path

import pytest

from autospire.engine.native_inventory import main, native_inventory

ROOT = Path(__file__).resolve().parents[2]
FORK = ROOT / "vendor/spire-sim"


def test_native_sources_and_unknown_rule_changes_are_independent_of_old_catalog() -> None:
    old = set(json.loads((ROOT / "data/catalog-24724944.json").read_bytes())["model_ids"])
    inventory = native_inventory(FORK, old)
    assert inventory["version"] == "v0.114.0"
    diff = inventory["comparison"]
    assert diff["CHARACTER"]["observed"] == 6
    assert "CARD.DEFEND_FOOL" in diff["CARD"]["missing_from_catalog"]
    assert "CARD.BASH" in diff["CARD"]["shared_rule_change_unknown"]
    assert "POWER.AMBERGRIS_POWER" in diff["POWER"]["catalog_only_unverified"]
    assert inventory["card_parameters"]["CARD.BASH"][0] == ["Damage", "VulnerablePower"]
    assert inventory["sources"]["CARD.DEFEND_FOOL"] == ["cards", "characters.deck", "rewards.cards"]
    assert "MOVE:CORPSE_SLUG.WHIP_SLAP_MOVE" in inventory["critic_moves"]
    assert "STUNNED" not in inventory["sources"]
    assert "Damage" not in inventory["sources"]
    assert "RELIC.SONG_BOW" in inventory["sources"]
    assert "POTION.BOTTLED_SONG" in inventory["sources"]
    assert "EVENT.WUPPY_IN_TROUBLE" in inventory["sources"]
    assert "ENCOUNTER.CORPSE_SLUGS_WEAK" in inventory["sources"]
    assert "MONSTER.CORPSE_SLUG" in inventory["sources"]


def test_catalog_omission_is_detected_even_when_other_ids_match() -> None:
    full = set(native_inventory(FORK, set())["sources"])
    report = native_inventory(FORK, full - {"CARD.DEFEND_FOOL"})
    missing = [key for group in report["comparison"].values() for key in group["missing_from_catalog"]]
    assert missing == ["CARD.DEFEND_FOOL"]


def test_saved_packet_must_match_adapter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    packet = tmp_path / "frame.json"
    game = native_inventory(FORK, set())["game"]
    packet.write_text(json.dumps({"contract": {"game_assembly_sha256": game, "adapter_assembly_sha256": "other"}}))
    monkeypatch.setattr(sys, "argv", ["inventory", "--packet", str(packet), "--fork", str(FORK),
                                     "--catalog", str(ROOT / "data/catalog-24724944.json")])
    with pytest.raises(ValueError, match="adapter mismatch"):
        main()
