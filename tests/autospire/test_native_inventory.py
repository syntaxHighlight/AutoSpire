from pathlib import Path

from autospire.engine.training_vocabulary import native_inventory

ROOT = Path(__file__).resolve().parents[2]
FORK = ROOT / "vendor/spire-sim"


def test_native_inventory_extracts_rust_snapshot_definitions_and_moves() -> None:
    inventory = native_inventory(FORK)
    assert inventory["version"] == "v0.115.0+5b7e59a8"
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
