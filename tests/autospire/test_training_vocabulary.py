import json
from pathlib import Path

import numpy as np
import pytest
import torch

from autospire.engine.native import default_extension_path, load_native_extension
from autospire.engine.rollout import NativeRollout
from autospire.engine.training_vocabulary import FrozenVocabulary, InstalledVocabulary
from autospire.recipes import RecipeRelation
from autospire.representation.packing import pack_v8_decisions
from autospire.representation.scene_layout import LEAF_FOLD_KINDS, scene_layout
from autospire.representation.scene_schema import OPERATIONS, RELATIONS, ROLES
from autospire.torch_model.token_encoder import StructuredTokenEncoder
from tests.autospire._vocab_audit import native_inventory

ROOT = Path(__file__).resolve().parents[2]
FORK = ROOT / "vendor/spire-sim"
EXT_PATH = default_extension_path(FORK)
pytestmark = pytest.mark.skipif(not EXT_PATH.is_file(), reason="requires Rust campaign build")


@pytest.fixture(scope="module")
def installed() -> InstalledVocabulary:
    return InstalledVocabulary.load(load_native_extension(FORK), ROOT, FORK)


def test_plan_binds_semantics_and_validates_overrides() -> None:
    ext = load_native_extension(FORK)
    base = InstalledVocabulary.load(ext, ROOT, FORK)
    same = InstalledVocabulary.load(ext, ROOT, FORK)
    assert base.vocabulary_id == same.vocabulary_id
    changed = InstalledVocabulary.load(ext, ROOT, FORK, overrides={"transforms": {"cost": "linear"}})
    assert changed.vocabulary_id != base.vocabulary_id
    no_mech = InstalledVocabulary.load(ext, ROOT, FORK, overrides={"mechanisms_enabled": False})
    assert no_mech.vocabulary_id != base.vocabulary_id
    bad_plan = json.loads(base.plan.payload)
    bad_plan["rules"] = "different"
    with pytest.raises(ValueError, match="ruleset"):
        InstalledVocabulary(
            ext,
            FrozenVocabulary("bad", json.dumps(bad_plan).encode(), base.table_size, (), ()),
        )


def test_native_fields_preserve_distinct_public_facts(installed: InstalledVocabulary) -> None:
    ids = json.loads(installed.plan.payload)["ids"]
    card = {"entity_type": "card", "content_id": "CARD.DEFEND_FOOL"}
    for patch, key in (({}, "state:cost:na"), ({"cost": None}, "state:cost:unknown"),
                       ({"cost": 0}, "state:cost:zero"), ({"cost": -1}, "num:cost")):
        rows = installed.inspect({**card, **patch})
        assert {ids["def:CARD.DEFEND_FOOL"], ids[key]} <= set(rows.indices)
    assert ids["cat:source:hand"] != ids["cat:destination:hand"]
    for reward in ("CARD.BASH", "CARD.DEFEND_FOOL"):
        row = installed.inspect({"entity_type": "displayed_variable", "content_id": "Card", "names": reward})
        assert ids["def:" + reward] in row.indices
    with pytest.raises(ValueError, match="MISSING"):
        installed.inspect({**card, "content_id": "CARD.MISSING"})


def test_effect_amounts_fold_into_one_trainable_token(installed: InstalledVocabulary) -> None:
    ids = json.loads(installed.plan.payload)["ids"]
    card = {"entity_type": "card", "content_id": "CARD.BASH", "cost": 2}
    encoder = StructuredTokenEncoder(installed.plan.table_size, 16)
    for damage, vulnerable in ((8, 2), (2, 8), (10, 3)):
        rows = installed.inspect({**card, "stats": {"Damage": damage, "VulnerablePower": vulnerable}})
        assert rows.row_count == 3
        assert rows.coefficients is not None
        for i, (op, value) in enumerate((("damage", damage), ("apply_power", vulnerable)), 1):
            segment = slice(*rows.offsets[i:i+2])
            terms = dict(zip(rows.indices[segment], rows.coefficients[segment], strict=True))
            assert ids["effect:operation:" + op] in terms
            if value == 2:
                assert terms[ids["num:effect.amount:bin:2"]] == pytest.approx(1.0)
            elif value == 3:
                assert terms[ids["num:effect.amount:bin:3"]] == pytest.approx(1.0)
            elif value == 8:
                assert terms[ids["num:effect.amount:bin:5"]] == pytest.approx(1.0)
            elif value == 10:
                assert terms[ids["num:effect.amount:bin:5"]] == pytest.approx(0.5)
                assert terms[ids["num:effect.amount:bin:6"]] == pytest.approx(0.5)
        from tests.autospire._native_support import native_decision

        edges = (RecipeRelation(0, 1, "effect", 0), RecipeRelation(0, 2, "effect", 1))
        dec = native_decision("r", rows, sections=(("hand", 1), ("effects", 2)), relations=edges)
        layout = scene_layout(dec)
        assert layout.token_count == 1
        packed, _ = pack_v8_decisions([dec], [False])
        assert packed.total_tokens == 2  # CLS + 1 folded card token
        encoder.zero_grad(set_to_none=True)
        out = encoder(
            torch.tensor(packed.cat_ids),
            torch.tensor(packed.num_ids),
            torch.tensor(packed.num_vals),
            torch.tensor(packed.owner_tags),
            torch.tensor(packed.owner_slots),
            torch.tensor(packed.owner_pos),
            torch.tensor(packed.summary_scene_kinds),
        )
        out[1, 0].backward()
        grad = encoder.embedding.weight.grad
        assert grad is not None
        assert torch.count_nonzero(grad[ids["effect:operation:damage"]])
        assert torch.count_nonzero(grad[ids["effect:operation:apply_power"]])
    assert installed.inspect({**card, "content_id": "CARD.WOUND"}).row_count == 1


def test_version_extensions_and_shared_operation(installed: InstalledVocabulary) -> None:
    ids = json.loads(installed.plan.payload)["ids"]
    pet = installed.inspect({"entity_type": "summon", "content_id": "MONSTER.WUPPY", "known": True})
    assert ids["def:MONSTER.WUPPY"] in pet.indices
    assert ids["def:RELIC.WUPPY"] not in pet.indices
    for kind, source, trigger in (("card", "CARD.BASH", "on_play"), ("potion", "POTION.FIRE_POTION", "on_use")):
        rows = installed.inspect({"entity_type": kind, "content_id": source, "stats": {"Damage": 9}})
        effect = rows.indices[rows.offsets[1]:rows.offsets[2]]
        assert {ids["effect:operation:damage"], ids["effect:trigger:" + trigger]} <= set(effect)
        assert ids["def:" + source] not in effect


def test_tier1_enums_and_fields_avoid_unknown_fallbacks(installed: InstalledVocabulary) -> None:
    ids = json.loads(installed.plan.payload)["ids"]
    inv = {v: k for k, v in ids.items()}

    def symbols(record: dict[str, object]) -> set[str]:
        rows = installed.inspect(record)
        return {inv[int(idx)] for idx in rows.indices[:int(rows.offsets[1])]}

    # 1. history_probability scopes are distinct and never collapse to cat:scope:?
    for scope in ("Monster", "Elite", "Boss", "Event", "shop_allowed:Monster", "shop_blocked:Shop"):
        syms = symbols({"entity_type": "history_probability", "content_id": "question_room", "scope": scope, "probability": 0.25})
        assert f"cat:scope:{scope}" in syms
        assert "cat:scope:?" not in syms

    # 2. history_rule supports both HistoryCourse card defs and question_previous_shop
    hc = symbols({"entity_type": "history_rule", "content_id": "CARD.STRIKE_IRONCLAD", "scope": "history_course_this_turn"})
    assert {"def:CARD.STRIKE_IRONCLAD", "cat:scope:history_course_this_turn"} <= hc

    # 3. event_option resolves Neow/Ancient relic options to def:RELIC.*, plus PROCEED and Doll Room titles
    neow = symbols({"entity_type": "event_option", "content_id": "NEOW.pages.INITIAL.options.SILVER_CRUCIBLE"})
    assert "def:RELIC.SILVER_CRUCIBLE" in neow and "cat:option:?" not in neow
    assert "cat:option:PROCEED" in symbols({"entity_type": "event_option", "content_id": "PROCEED"})
    assert "cat:option:Bing Bong" in symbols({"entity_type": "event_option", "content_id": "Bing Bong"})

    # 4. relic status, treasure zone, shop removal
    for status in ("Active", "Disabled"):
        relic = symbols({"entity_type": "relic", "content_id": "RELIC.BURNING_BLOOD", "relic_status": status, "zone": "treasure"})
        assert {f"cat:relic_status:{status}", "cat:zone:treasure"} <= relic
    removal = symbols({"entity_type": "shop_item", "content_id": "MerchantCardRemovalEntry", "price": 75})
    assert "cat:shop_item:MerchantCardRemovalEntry" in removal and "cat:shop_item:?" not in removal

    # 5. card enchantment, affliction, live block, rider, growth, melodies
    card = symbols({
        "entity_type": "card", "content_id": "CARD.BASH", "cost": 2,
        "enchantment": "ENCHANTMENT.SHARP", "enchantment_amount": 3, "enchantment_status": "Normal",
        "affliction": "AFFLICTION.BOUND", "affliction_amount": 1,
        "displayed_block": 7, "enchantment_block": 4,
        "rider_effect": "Violence", "growth_scope": "combat", "melodies": ["Wah", "Ki"], "turn_end_in_hand": True,
    })
    assert {
        "def:ENCHANTMENT.SHARP", "def:AFFLICTION.BOUND", "cat:enchantment_status:Normal",
        "num:displayed_block:bin:4", "num:displayed_block:bin:5",
        "num:enchantment_block:bin:3", "num:enchantment_block:bin:4",
        "cat:rider_effect:Violence", "cat:growth_scope:combat",
        "cat:melodies:Wah", "cat:melodies:Ki", "cat:turn_end_in_hand:true",
    } <= card

    # 6. reward_alternative, known_draw_position, power.saved_card
    for alt in ("Skip", "SACRIFICE", "REROLL"):
        assert f"cat:reward_alternative:{alt}" in symbols({"entity_type": "reward_alternative", "content_id": alt})
    assert {"num:min_position:bin:1", "num:max_position:bin:3", "num:max_position:bin:4"} <= symbols(
        {"entity_type": "known_draw_position", "min_position": 1, "max_position": 4, "draw_order": 0},
    )
    assert {"def:CARD.BASH", "cat:used:true", "cat:facing:Right"} <= symbols({
        "entity_type": "power", "content_id": "POWER.NIGHTMARE_POWER",
        "used": True, "facing": "Right", "saved_card": {"content_id": "CARD.BASH"},
    })

    # 7. Dead legacy & unreachable state/template symbols removed; effects reuse def:* and drop parameter:*
    assert not any(d.startswith("ACT.") for d in installed.definitions)
    assert len(OPERATIONS) == 19
    assert len(ROLES) == 19
    assert {
        "actual_damage_to_target", "actual_hp_loss_to_target", "kills_target",
        "total_aoe_hp_loss", "kills_count", "gained_block", "net_energy_delta",
        "cards_drawn", "player_hp_delta", "incoming_total_damage",
        "incoming_unblocked_hp_loss", "hp_after_end_turn", "lethal_if_end_turn",
    } <= set(ROLES)
    for field in (
        "deck_size", "deck_attack_count", "deck_skill_count", "deck_power_count",
        "deck_curse_status_count", "deck_mean_cost", "floors_to_boss",
        "reachable_elites", "reachable_rests", "reachable_shops",
    ):
        assert f"num:{field}" in ids
    assert len(RELATIONS) == 19
    assert len(LEAF_FOLD_KINDS) == 4
    memory = {k.removeprefix("num:") for k in ids if k.startswith("num:memory.")}
    assert len(memory) == 33
    assert {k for k in ids if k.startswith("state:") and k.endswith(":na")} == {
        "state:cost:na", *(f"state:{field}:na" for field in memory),
    }
    assert {k for k in ids if k.startswith("state:") and k.endswith(":unknown")} == {
        "state:cost:unknown", "state:hp:unknown", "state:max_hp:unknown",
        "state:counter:unknown", "state:effect.amount:unknown", *(f"state:{field}:unknown" for field in memory),
    }
    assert "cat:available:true" not in ids and "cat:playable:true" not in ids and "cat:zone:offer" not in ids
    assert not any(k.startswith("effect:object:") or k.startswith("effect:parameter:") for k in ids)
    bash_rows = installed.inspect({"entity_type": "card", "content_id": "CARD.BASH", "cost": 2, "stats": {"Damage": 8, "VulnerablePower": 2}})
    apply_row = bash_rows.indices[int(bash_rows.offsets[2]):int(bash_rows.offsets[3])]
    assert ids["def:POWER.VULNERABLE_POWER"] in set(apply_row.tolist())


def test_live_rollout_has_no_unexpected_unknown_category_fallbacks(installed: InstalledVocabulary) -> None:
    inv = {v: k for k, v in json.loads(installed.plan.payload)["ids"].items()}
    allowed_masked_cats = {
        "cat:order_matters:?",
        "cat:operation:?",
        "cat:source:?",
        "cat:destination:?",
    }
    allowed_unknown_states = {
        "state:cost:unknown",
        "state:hp:unknown",
        "state:max_hp:unknown",
        "state:counter:unknown",
        "state:effect.amount:unknown",
    }
    from autospire.config import DEFAULT_NONCOMBAT_MAP_DEPTH
    from autospire.representation.scene_layout import unpack_native_eager_batch

    chars = ("Ironclad", "Silent", "Defect", "Regent", "Necrobinder", "Fool")
    starts = [(c, f"vocab-audit-test-{c}-{i}", 0) for c in chars for i in range(2)]
    batched_starts = [
        (c, seed, asc, f"r-{idx}", idx, 100 + idx, False, False)
        for idx, (c, seed, asc) in enumerate(starts)
    ]
    rng = np.random.default_rng(123)
    unexpected_cats: set[str] = set()
    unexpected_unknowns: set[str] = set()
    decisions_by_slot: dict[int, int] = dict.fromkeys(range(len(starts)), 0)
    symbols_by_slot: dict[int, int] = dict.fromkeys(range(len(starts)), 0)
    combat_by_char: dict[str, int] = dict.fromkeys(chars, 0)
    end_reason_by_slot: dict[int, str] = {}
    rollout = NativeRollout.new_batched(
        installed, batched_starts, workers=2, privileged=True,
        timeout_ms=10000, max_steps=80, retries=0, capacity=6,
    )
    try:
        while True:
            batch, ended, done = rollout.take_batch(6, 1, 1 << 30, 5000)
            for finished in ended:
                slot = int(finished.slot)
                char = starts[slot][0]
                if finished.failure:
                    assert finished.failure == "budget", f"Unexpected rollout failure on slot {slot} ({char}): {finished.failure}"
                    end_reason_by_slot[slot] = "budget"
                else:
                    end_reason_by_slot[slot] = "terminal"
            if batch is None:
                if done:
                    break
                continue
            ordinals: list[int] = []
            for eager in unpack_native_eager_batch(batch, scene_depth=DEFAULT_NONCOMBAT_MAP_DEPTH):
                slot = eager.slot
                char = starts[slot][0]
                decision = eager.decision
                decisions_by_slot[slot] += 1
                if "combat" in dict(decision.sections):
                    combat_by_char[char] += 1
                for part in decision.entities.parts:
                    for sid in np.asarray(part.indices).tolist():
                        symbols_by_slot[slot] += 1
                        sym = inv[sid]
                        if sym.startswith("cat:") and sym.endswith(":?") and sym not in allowed_masked_cats:
                            unexpected_cats.add(sym)
                        elif sym.startswith("state:") and sym.endswith(":unknown") and sym not in allowed_unknown_states:
                            unexpected_unknowns.add(sym)
                assert decision.routes is not None and len(decision.routes.actions) > 0
                ordinals.append(int(rng.integers(0, len(decision.routes.actions))))
            rollout.submit_batch(batch, ordinals, None, None)
    finally:
        rollout.close()

    assert set(end_reason_by_slot) == set(range(len(starts))), "Not all rollout slots reached a legal end reason"
    for slot, (char, _, _) in enumerate(starts):
        assert end_reason_by_slot[slot] in {"terminal", "budget"}, (slot, char, end_reason_by_slot[slot])
        assert decisions_by_slot[slot] > 0, f"Slot {slot} ({char}) observed zero decisions"
        assert symbols_by_slot[slot] > 0, f"Slot {slot} ({char}) observed zero symbols"
    for char in chars:
        assert combat_by_char[char] > 0, f"Character {char} never entered a combat section"
    assert unexpected_cats == set(), f"Unexpected unknown category fallbacks: {sorted(unexpected_cats)}"
    assert unexpected_unknowns == set(), f"Unexpected state:*:unknown fallbacks: {sorted(unexpected_unknowns)}"


def test_stratified_two_hot_and_scaled_signed_log_numeric_encoding(installed: InstalledVocabulary) -> None:
    plan = json.loads(installed.plan.payload)
    ids = plan["ids"]

    def terms(record: dict[str, object]) -> dict[int, float]:
        rows = installed.inspect(record)
        assert rows.coefficients is not None
        end = int(rows.offsets[1])
        return dict(zip(rows.indices[:end].tolist(), rows.coefficients[:end].tolist(), strict=True))

    # small_cost: exact anchor hit cost=2 -> 1-hot bin:2
    card = terms({"entity_type": "card", "content_id": "CARD.BASH", "cost": 2})
    assert card[ids["num:cost:bin:2"]] == pytest.approx(1.0)
    assert ids["num:cost"] not in card

    # economy: interior interpolation gold=150 between 100 (bin:4) and 200 (bin:5)
    player = terms({"entity_type": "player", "gold": 150, "hp": 600})
    assert player[ids["num:gold:bin:4"]] == pytest.approx(0.5)
    assert player[ids["num:gold:bin:5"]] == pytest.approx(0.5)
    # combat_val overflow: hp=600 > 500 (bin:13) -> bin:13 (1.0) + num:hp (ln1p(100))
    assert player[ids["num:hp:bin:13"]] == pytest.approx(1.0)
    assert player[ids["num:hp"]] == pytest.approx(np.log1p(100.0))

    # combat_val negative underflow: amount=-2 -> bin:0 (1.0) + num:amount (-ln1p(2))
    power = terms({"entity_type": "power", "content_id": "POWER.STRENGTH_POWER", "amount": -2})
    assert power[ids["num:amount:bin:0"]] == pytest.approx(1.0)
    assert power[ids["num:amount"]] == pytest.approx(-np.log1p(2.0))

    # long-tail stats.* uses scaled_signed_log: ln1p(x) / 4.0
    long_tail = next(k for k, v in plan["transforms"].items() if k.startswith("stats.") and v == "scaled_signed_log")
    stat_name = long_tail.removeprefix("stats.")
    stat_terms = terms({"entity_type": "card", "content_id": "CARD.BASH", "stats": {stat_name: 15}})
    assert stat_terms[ids[f"num:{long_tail}"]] == pytest.approx(np.log1p(15.0) / 4.0)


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


def test_rust_schema_metadata_and_default_vocabulary_transforms() -> None:
    ext = load_native_extension(FORK)
    meta = json.loads(ext.schema_metadata())
    assert meta["version"] == 1
    assert meta["count_fold_sections"] == ["deck", "draw_pile", "discard_pile", "exhaust_pile"]
    assert len(meta["digest"]) == 64

    vocab = InstalledVocabulary.load(ext, ROOT, FORK)
    plan = json.loads(vocab.plan.payload)
    assert plan["scaled_log_divisor"] == 4.0
    assert plan["transforms"]["probability"] == "linear"
    assert plan["transforms"]["cost"] == "two_hot:small_cost"
    assert plan["transforms"]["hp"] == "two_hot:combat_val"
    assert plan["transforms"]["gold"] == "two_hot:economy"
    assert vocab.table_size == len(plan["ids"]) + 1


def test_pyvocabulary_overrides_ablation_and_validation() -> None:
    ext = load_native_extension(FORK)
    base = InstalledVocabulary.load(ext, ROOT, FORK)

    ablated = InstalledVocabulary.load(
        ext,
        ROOT,
        FORK,
        overrides={
            "transforms": {"cost": "linear"},
            "scaled_log_divisor": 2.0,
            "mechanisms_enabled": False,
        },
    )
    assert ablated.vocabulary_id != base.vocabulary_id
    plan = json.loads(ablated.plan.payload)
    assert plan["transforms"]["cost"] == "linear"
    assert plan["scaled_log_divisor"] == 2.0
    assert plan["effects"] == {}

    with pytest.raises(ValueError, match="unknown field"):
        InstalledVocabulary.load(ext, ROOT, FORK, overrides={"unexpected_key": 1})
    with pytest.raises(ValueError, match="scaled_log_divisor"):
        InstalledVocabulary.load(ext, ROOT, FORK, overrides={"scaled_log_divisor": 0.0})
    with pytest.raises(ValueError, match="anchor profile"):
        InstalledVocabulary.load(ext, ROOT, FORK, overrides={"anchors": {"small_cost": [0.0, 2.0, 2.0]}})
    with pytest.raises(ValueError, match="Unknown numeric fields"):
        InstalledVocabulary.load(ext, ROOT, FORK, overrides={"transforms": {"not_a_field": "linear"}})


def test_run_memory_binds_each_value_to_its_scope(installed: InstalledVocabulary) -> None:
    ext = load_native_extension(FORK)
    names = {v: k for k, v in json.loads(installed.plan.payload)["ids"].items()}
    sections = json.loads(ext.schema_metadata())["sections"]

    def fact(content: str, scope: str, value: object) -> dict[str, object]:
        return dict(entity_type="history_probability", content_id=content, scope=scope, probability=value)

    def encode(facts: list[dict[str, object]]) -> list[dict[str, float]]:
        payload = {
            "entities": [dict(ref="player", entity_type="player", act=1, floor=2), *facts],
            "candidates": [dict(index=0, kind="CANCEL")],
        }
        frame = ext.encode_public_frame(installed._raw, json.dumps(payload))
        offsets, ids, weights = (frame.column(i) for i in range(3))
        start = 0
        for section, count in frame.sections_raw():
            if sections[section] == "run_memory":
                return [
                    {names[int(ids[k])]: float(weights[k]) for k in range(offsets[i], offsets[i + 1])}
                    for i in range(start, start + count)
                ]
            start += count
        raise AssertionError("missing run memory")

    facts = [
        fact("potion_drop", "Monster", 0.25), fact("potion_drop", "Elite", 0.75),
        fact("question_room", "shop_allowed:Shop", 0.125),
        fact("question_room", "shop_blocked:Shop", 0),
        fact("run_counter", "monster_combats_this_act", 7),
        fact("card_rarity_odds", "pity_offset", -0.125),
        fact("act1_variant", "Overgrowth", 1),
        dict(entity_type="history_rule", content_id="question_previous_shop", enabled={"value": False}),
    ]
    rows = encode(facts)
    assert len(rows) == 4
    assert rows == encode(facts[::-1])
    assert rows[0]["num:memory.Monster"] == 0.25
    assert rows[1]["num:memory.shop_allowed:Shop"] == 0.125
    assert "state:memory.shop_blocked:Shop:zero" in rows[2]
    assert rows[3]["num:memory.monster_combats_this_act"] > 0
    assert rows[3]["num:memory.pity_offset"] == -0.125
    assert rows[3]["num:memory.Overgrowth"] == 1
    assert "state:memory.question_previous_shop:zero" in rows[3]
    facts[0]["probability"], facts[1]["probability"] = 0.75, 0.25
    swapped = encode(facts)
    assert swapped[0] != rows[0] and swapped[1:] == rows[1:]
    facts[0]["probability"] = {"known": False, "value": 0.5}
    facts[1]["probability"] = {"applicable": False, "value": 0.5}
    masked = encode(facts)[0]
    assert "state:memory.Monster:unknown" in masked and "num:memory.Monster" not in masked
    assert "state:memory.Elite:na" in masked and "num:memory.Elite" not in masked
