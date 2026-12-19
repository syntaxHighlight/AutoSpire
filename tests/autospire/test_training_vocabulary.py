import json
from pathlib import Path

import numpy as np
import pytest
import torch

from autospire.engine.mechanism_review import reviewed_effects
from autospire.engine.native_rollout import NativeRollout
from autospire.engine.native_rollout import install as install_rollout
from autospire.engine.rust_session import _library_filename, _load_rust_library
from autospire.engine.training_vocabulary import InstalledVocabulary, compile_vocabulary, native_catalog
from autospire.engine.vocab_policy import load_vocab_policy
from autospire.recipes import DecisionRecipes, RecipeRelation
from autospire.representation.scene_layout import LEAF_FOLD_KINDS, scene_layout
from autospire.representation.symbols import NATIVE_OPERATIONS, OPERATIONS, RELATIONS, ROLES
from autospire.torch_model.recipe_embedding import EntityRecipeEncoder
from autospire.torch_model.scene_encoder import SceneEncoder

ROOT = Path(__file__).resolve().parents[2]
FORK = ROOT / "vendor/spire-sim"
LIB = FORK / "target/campaign/release" / _library_filename()
pytestmark = pytest.mark.skipif(not LIB.is_file(), reason="requires Rust campaign build")


@pytest.fixture(scope="module")
def installed() -> InstalledVocabulary:
    return InstalledVocabulary.load(_load_rust_library(str(LIB)), ROOT, FORK)


def test_plan_binds_semantics_not_source_order(monkeypatch: pytest.MonkeyPatch) -> None:
    lib = _load_rust_library(str(LIB))
    catalog = native_catalog(lib, FORK)
    effects = reviewed_effects(ROOT)
    policy = load_vocab_policy(ROOT)
    plan = compile_vocabulary(catalog, effects, policy)
    catalog["definitions"].reverse()
    assert plan == compile_vocabulary(catalog, dict(reversed(effects.items())), policy)
    with monkeypatch.context() as patch:
        patch.setitem(NATIVE_OPERATIONS, "CANCEL", "finish_selection")
        assert plan.vocabulary_id != compile_vocabulary(catalog, effects, policy).vocabulary_id
    changed = compile_vocabulary(catalog, effects, policy, transforms={"cost": "linear"})
    assert changed.vocabulary_id != plan.vocabulary_id
    effects["CARD.BASH"][0]["parameter"] = "VulnerablePower"
    assert compile_vocabulary(catalog, effects, policy).vocabulary_id != plan.vocabulary_id
    with pytest.raises(ValueError, match="ruleset"):
        InstalledVocabulary(lib, compile_vocabulary({**catalog, "rules": "different"}, effects, policy))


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
    encoder = EntityRecipeEncoder(installed.plan.table_size, 16)
    scene = SceneEncoder(16)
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
        edges = (RecipeRelation(0, 1, "effect", 0), RecipeRelation(0, 2, "effect", 1))
        layout = scene_layout(DecisionRecipes("r", rows, (("hand", 1), ("effects", 2)), edges))
        assert layout.token_count == 1
        encoded = encoder.encode_prepared(encoder.prepare_batch([rows]))
        result, _ = scene.encode_raw([layout.actor_encoding()], encoded)
        result[0, 0].backward()
        grad = encoder.embedding.weight.grad
        assert grad is not None
        assert torch.count_nonzero(grad[ids["effect:operation:damage"]])
        assert torch.count_nonzero(grad[ids["effect:operation:apply_power"]])
    assert installed.inspect({**card, "content_id": "CARD.UPROOT"}).row_count == 1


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

    # 6. tools, board_cell, reward_alternative, event_state, known_draw_position, power.saved_card
    for tool in ("Small", "Big"):
        assert f"cat:tool:{tool}" in symbols({"entity_type": "tool", "content_id": tool})
    assert "cat:board_cell:CrystalSphereRelic" in symbols({"entity_type": "board_cell", "content_id": "CrystalSphereRelic"})
    for alt in ("Skip", "SACRIFICE", "REROLL"):
        assert f"cat:reward_alternative:{alt}" in symbols({"entity_type": "reward_alternative", "content_id": alt})
    assert {"cat:event_state:CRYSTAL_SPHERE", "num:remaining_steps:bin:3"} <= symbols(
        {"entity_type": "event_state", "content_id": "CRYSTAL_SPHERE", "remaining_steps": 3},
    )
    assert {"num:min_position:bin:1", "num:max_position:bin:3", "num:max_position:bin:4"} <= symbols(
        {"entity_type": "known_draw_position", "min_position": 1, "max_position": 4, "draw_order": 0},
    )
    assert {"def:CARD.BASH", "cat:used:true", "cat:facing:Right"} <= symbols({
        "entity_type": "power", "content_id": "POWER.NIGHTMARE_POWER",
        "used": True, "facing": "Right", "saved_card": {"content_id": "CARD.BASH"},
    })

    # 7. Dead legacy & unreachable state/template symbols removed; effects reuse def:* and drop parameter:*
    assert not any(d.startswith("ACT.") for d in installed.definitions)
    assert len(OPERATIONS) == 20
    assert len(ROLES) == 6
    assert len(RELATIONS) == 19
    assert len(LEAF_FOLD_KINDS) == 4
    assert {k for k in ids if k.startswith("state:") and k.endswith(":na")} == {"state:cost:na"}
    assert {k for k in ids if k.startswith("state:") and k.endswith(":unknown")} == {
        "state:cost:unknown", "state:hp:unknown", "state:max_hp:unknown",
        "state:counter:unknown", "state:effect.amount:unknown",
    }
    assert "cat:available:true" not in ids and "cat:playable:true" not in ids and "cat:zone:offer" not in ids
    assert not any(k.startswith("effect:object:") or k.startswith("effect:parameter:") for k in ids)
    bash_rows = installed.inspect({"entity_type": "card", "content_id": "CARD.BASH", "cost": 2, "stats": {"Damage": 8, "VulnerablePower": 2}})
    apply_row = bash_rows.indices[int(bash_rows.offsets[2]):int(bash_rows.offsets[3])]
    assert ids["def:POWER.VULNERABLE_POWER"] in set(apply_row.tolist())


def test_live_rollout_has_no_unexpected_unknown_category_fallbacks(installed: InstalledVocabulary) -> None:
    install_rollout(installed.lib)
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
    chars = ("Ironclad", "Silent", "Defect", "Regent", "Necrobinder", "Fool")
    starts = [(c, f"vocab-audit-test-{c}-{i}", 0) for c in chars for i in range(2)]
    rng = np.random.default_rng(123)
    unexpected_cats: set[str] = set()
    unexpected_unknowns: set[str] = set()
    rollout = NativeRollout(
        installed, starts, workers=2, privileged=True,
        timeout_ms=10000, max_steps=80, retries=0, capacity=6,
    )
    try:
        while not rollout.done:
            roots = rollout.take(6, wait_ms=5000, wait_for_first=True)
            if not roots:
                break
            submit_roots, submit_samples = [], []
            for root in roots:
                if root.failure and root.failure != "budget":
                    raise AssertionError(f"Unexpected rollout failure: {root.failure}")
                if root.failure or root.view.outcome:
                    continue
                decision = root.decision()
                for part in decision.entities.parts:
                    for sid in np.asarray(part.indices).tolist():
                        sym = inv[sid]
                        if sym.startswith("cat:") and sym.endswith(":?") and sym not in allowed_masked_cats:
                            unexpected_cats.add(sym)
                        elif sym.startswith("state:") and sym.endswith(":unknown") and sym not in allowed_unknown_states:
                            unexpected_unknowns.add(sym)
                submit_roots.append(root)
                submit_samples.append((int(rng.integers(0, len(decision.routes.actions))), 0.0))
            if submit_roots:
                rollout.submit(submit_roots, submit_samples)
    finally:
        rollout.close()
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
