import json
from pathlib import Path

import pytest

from autospire.engine.training_vocabulary import native_inventory, reviewed_effects

ROOT = Path(__file__).resolve().parents[2]
FORK = ROOT / "vendor/spire-sim"
REVIEW = Path("data/static/v115-mechanisms.json")


def test_partial_review_and_full_coverage_publish_expected_effects() -> None:
    records = json.loads((ROOT / REVIEW).read_bytes())["reviews"]
    published = reviewed_effects(ROOT)
    assert len(published) == 1407
    assert records["CARD.WOUND"]["status"] == "reviewed"
    assert published["CARD.WOUND"] == []
    assert [e["operation"] for e in published["CARD.GO_FOR_THE_EYES"]] == ["damage", "apply_power"]
    assert published["CARD.GO_FOR_THE_EYES"][1].get("condition") == "enemy_intends_attack"
    assert [effect["operation"] for effect in published["CARD.OFFERING"]] == ["lose_hp", "gain_energy", "draw"]


def test_numeric_change_reuses_roles_but_trigger_change_requires_new_binding() -> None:
    effects = reviewed_effects(ROOT)
    game = json.loads((ROOT / REVIEW).read_bytes())["game"]
    cards = json.loads((FORK / "versions" / f"{game}.cards.json").read_bytes())
    assert effects["CARD.DEFEND_FOOL"] == [
        {"operation": "gain_block", "target": "self", "trigger": "on_play", "parameter": "Block"}
    ]
    assert [form["values"]["Block"] for form in cards["CARD.DEFEND_FOOL"]["forms"]] == [5, 8]
    assert effects["CARD.THE_EMPEROR"] == [
        {"operation": "gain_energy", "target": "self", "trigger": "on_play", "parameter": "Energy"}
    ]
    assert [form["values"]["Energy"] for form in cards["CARD.THE_EMPEROR"]["forms"]] == [3, 4]
    bash = effects["CARD.BASH"]
    assert [effect["operation"] for effect in bash] == ["damage", "apply_power"]
    assert bash[1]["object"] == "POWER.VULNERABLE_POWER"
    assert [[form["values"][effect["parameter"]] for effect in bash] for form in cards["CARD.BASH"]["forms"]] == [
        [8, 2],
        [10, 3],
    ]
    assert effects["RELIC.PANTOGRAPH"] == [
        {"operation": "heal", "trigger": "before_combat", "condition": "boss_and_alive", "target": "self", "parameter": "Heal"}
    ]


@pytest.mark.parametrize("change", ["game", "rule", "bad_condition", "hidden_field"])
def test_untrusted_review_is_rejected(tmp_path: Path, change: str) -> None:
    data = json.loads((ROOT / REVIEW).read_bytes())
    record = data["reviews"]["CARD.BASH"]
    if change == "game":
        data["game"] = "another build"
    elif change == "rule":
        record["rule"] = ""
    elif change == "bad_condition":
        record["effects"][0]["condition"] = "Bad Condition!"
    else:
        record["effects"][0][change] = "future_roll"
    (tmp_path / REVIEW).parent.mkdir(parents=True)
    (tmp_path / REVIEW).write_text(json.dumps(data))
    (tmp_path / "vendor").symlink_to(ROOT / "vendor", target_is_directory=True)
    with pytest.raises(ValueError, match="game|CARD.BASH"):
        reviewed_effects(tmp_path)


def test_parameterless_effect_and_general_condition_are_accepted(tmp_path: Path) -> None:
    data = json.loads((ROOT / REVIEW).read_bytes())
    data["reviews"]["CARD.BASH"]["effects"] = [
        {"operation": "exhaust", "trigger": "on_play", "target": "self", "condition": "enemy_intends_attack"},
    ]
    (tmp_path / REVIEW).parent.mkdir(parents=True)
    (tmp_path / REVIEW).write_text(json.dumps(data))
    (tmp_path / "vendor").symlink_to(ROOT / "vendor", target_is_directory=True)
    published = reviewed_effects(tmp_path)
    assert published["CARD.BASH"] == [
        {"operation": "exhaust", "trigger": "on_play", "target": "self", "condition": "enemy_intends_attack"},
    ]


def test_published_references_and_card_parameter_keys_exist_in_native_inventory() -> None:
    inventory = native_inventory(FORK)
    for key, effects in reviewed_effects(ROOT).items():
        if key.startswith("CARD."):
            assert key in inventory["sources"], key
        for effect in effects:
            if effect["operation"] == "apply_power" and "object" in effect:
                assert effect["object"] in inventory["power_parameters"] or effect["object"].startswith("POWER."), (key, effect)
            if key.startswith("CARD.") and "parameter" in effect:
                assert all(effect["parameter"] in form for form in inventory["card_parameters"][key]), key


def test_review_matches_built_handlers_and_public_templates() -> None:
    data = json.loads((ROOT / REVIEW).read_bytes())
    build = FORK / "target/campaign-build" / data["build"]
    if not build.exists():
        pytest.skip("requires the audited local campaign build")
    prefix = build / "versions" / f"{data['game']}.{data['adapter']}"
    cards = json.loads(Path(f"{prefix}.public-cards.json").read_bytes())["cards"]
    items = json.loads(Path(f"{prefix}.public-items.json").read_bytes())["items"]
    for key, record in data["reviews"].items():
        rule = record["rule"]
        if rule.startswith("spire-codex:"):
            assert rule == f"spire-codex:{data['version']}#{key}", key
        else:
            filename, handler = rule.split("#")
            assert f"fn {handler}(" in (build / "crates" / filename).read_text(), key
        if key.startswith("ORB."):
            continue
        forms = cards[key] if key.startswith("CARD.") else ([items[key]] if key in items else [])
        for effect in record["effects"]:
            if "parameter" in effect and forms:
                assert all(effect["parameter"] in form["stats"] for form in forms), key


def test_direct_effects_follow_v114_order_targets_and_shared_parameters() -> None:
    effects = reviewed_effects(ROOT)
    assert [e["operation"] for e in effects["CARD.WAH_CHO_KI"]] == ["damage", "gain_block", "draw"]
    assert [(e["parameter"], e["target"]) for e in effects["CARD.FIGHT_ME"]] == [
        ("Damage", "enemy"), ("StrengthPower", "self"), ("EnemyStrength", "enemy"),
    ]
    assert [(e["parameter"], e["object"]) for e in effects["CARD.PUTREFY"]] == [
        ("Power", "POWER.WEAK_POWER"), ("Power", "POWER.VULNERABLE_POWER"),
    ]
    assert [e["operation"] for e in effects["CARD.SUNDER"]] == ["damage", "gain_energy"] or [
        e["operation"] for e in effects["CARD.SUNDER"]
    ] == ["damage"]
    assert len(effects["CARD.THE_STAR"]) == 2
    assert [e["operation"] for e in effects["ORB.LIGHTNING_ORB"]] == ["damage", "damage"]
    assert effects["POWER.VULNERABLE_POWER"] == [
        {"operation": "modify_damage_taken", "trigger": "passive", "target": "self"},
    ]
