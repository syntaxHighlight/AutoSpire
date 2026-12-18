//! The pile-less clone witnessed when Nightmare commits a hand selection.
use super::{instance, modifiers};
use serde_json::{json, Value};
use std::sync::OnceLock;
use sts2_core::cards::{Card, CardId, VarKey};
use sts2_core::{CombatState, PowerUid};

pub(crate) fn nightmare(state: &CombatState, power: PowerUid) -> Value {
    let Some((_, card)) = state
        .combat_log
        .nightmare_snapshots
        .iter()
        .find(|(uid, _)| *uid == power)
    else {
        return json!({"known": false});
    };
    json!([snapshot(state, card)])
}

fn snapshot(state: &CombatState, card: &Card) -> Value {
    static FACES: OnceLock<Value> = OnceLock::new();
    let faces = FACES.get_or_init(|| serde_json::from_str(include_str!("../../../versions/ddceb87905b6096deb7be975922e24a53992453675df26df545b1c46b1826c5d.acd8967f9c9303beae7c2bc06f4bdc557d5d995b688f8c1807b85ee2c865f205.saved-cards.json")).expect("invalid saved card faces"));
    let row = instance(card, state.game_version);
    let forms = faces[row["id"].as_str().expect("card identifier")]
        .as_array()
        .expect("missing saved card forms");
    let upgraded = card.upgrade_level() > 0;
    let mut saved = forms
        .get(usize::from(upgraded))
        .or_else(|| forms.first())
        .expect("empty saved card forms")
        .clone();
    let fields = saved.as_object_mut().expect("missing saved card face");
    if fields.get("rider_effect").is_some_and(Value::is_null) {
        fields.remove("rider_effect");
    }
    if fields.contains_key("growth_scope") {
        fields.insert("growth_scope".into(), json!("combat"));
    }
    saved["upgrade_level"] = row["level"].clone();
    saved["upgraded"] = json!(upgraded);
    if !card.is_x_cost() {
        saved["cost"] = json!(if card.base_cost() < 0 {
            i32::from(card.base_cost())
        } else {
            card.local_cost().max(0)
        });
    }
    if let Some(star) = card.cost.star_mods().last() {
        if star.amount() != 0 || saved["base_star_cost"].as_i64().unwrap_or(-1) >= 0 {
            saved["star_cost"] = json!(star.amount());
        }
    }
    let mut keys = row["keywords"]
        .as_array()
        .expect("instance keywords")
        .clone();
    if card.combat_var(VarKey::CloneTurnFlags) & 4 != 0 && !keys.contains(&json!("Sly")) {
        keys.push(json!("Sly"));
        keys.sort_by(|a, b| a.as_str().cmp(&b.as_str()));
    }
    saved["retain"] = json!(keys.contains(&json!("Retain")));
    saved["keywords"] = Value::Array(keys);
    saved["exhaust_on_next_play"] = json!(card.combat_var(VarKey::ExhaustOnNextPlay) != 0);
    let extra_damage = if card.card_id == CardId::Wither {
        3 * card.combat_var(VarKey::WitherFakeUpgradeLevel)
    } else {
        card.combat_var(VarKey::RampageDamage)
    };
    for (field, delta) in [
        (
            "Damage",
            row["damage_delta"].as_i64().unwrap_or(0) + i64::from(extra_damage),
        ),
        ("Block", row["block_delta"].as_i64().unwrap_or(0)),
    ] {
        if let Some(base) = saved["stats"][field].as_i64() {
            saved["stats"][field] = json!(base + delta);
        }
    }
    if !row["remaining_combats"].is_null() {
        saved["stats"]["Combats"] = row["remaining_combats"].clone();
    }
    if let Some(variant) = row["mad_science"].as_array() {
        saved["card_type"] = variant[0].clone();
        saved["target_type"] = json!(if variant[0] == "Attack" {
            "AnyEnemy"
        } else {
            "Self"
        });
        saved["rider_effect"] = variant[1].clone();
    }
    if let Some(enchantment) = row["enchantments"]
        .as_array()
        .and_then(|items| items.first())
    {
        saved["enchantment"] = enchantment[0].clone();
        saved["enchantment_amount"] = enchantment[1].clone();
        saved["enchantment_status"] = json!(if card.combat_var(VarKey::EnchantmentUsed) == 0 {
            "Normal"
        } else {
            "Disabled"
        });
    }
    let replays =
        card.base_replay_count + sts2_core::enchantment_hooks::enchant_play_count_bonus(card);
    if replays > 0 {
        saved["replay_count"] = json!(replays);
    }
    let mods: Vec<_> = modifiers(card)
        .into_iter()
        .enumerate()
        .map(|(index, (scope, amount, mode, until, reduce))| {
            json!({"scope":scope,"amount":amount,"mode":mode,"valid_until":until,"reduce_only":reduce,"step_index":index})
        })
        .collect();
    if !mods.is_empty() {
        saved["modifiers"] = Value::Array(mods);
    }
    saved
}
