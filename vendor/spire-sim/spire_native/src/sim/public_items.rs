use crate::sim::catalogs;
use serde_json::{json, Value};
use crate::sim::campaign::items_public;
use std::collections::HashMap;
use sts2_core::{runstate::RoomType, RunManager};

fn period(name: &str) -> Option<i64> {
    match name {
        "BOOK_OF_FIVE_RINGS" | "FAKE_HAPPY_FLOWER" => Some(5),
        "HAPPY_FLOWER" | "KUNAI" | "KUSARIGAMA" | "PENDULUM" | "LETTER_OPENER"
        | "ORNAMENTAL_FAN" | "SHURIKEN" => Some(3),
        "IRON_CLUB" | "POLLINOUS_CORE" => Some(4),
        "TUNING_FORK" | "NUNCHAKU" | "PEN_NIB" => Some(10),
        "LASTING_CANDY" => Some(2),
        _ => None,
    }
}

fn is_combat_counter(name: &str) -> bool {
    matches!(
        name,
        "KUNAI" | "KUSARIGAMA" | "LETTER_OPENER" | "ORNAMENTAL_FAN" | "POCKETWATCH" | "SHURIKEN"
    )
}

/// Zero-JSON typed owned items (relics + potions) for the hot training path.
pub fn training_owned_typed(game: &RunManager) -> Vec<crate::sim::typed::TypedEntity> {
    use crate::sim::typed::{TypedEntity, TypedPotion};
    let facts = items_public::facts(game);
    let context = RelicContext::from_facts(&facts);
    let relics = facts.relics();
    let mut rows = Vec::with_capacity(relics.len() + facts.potions.len());
    rows.extend(relics.filter_map(|r| {
        let (combat, round) = r.flashes.unwrap_or_default();
        context
            .row_typed(
                r.content_id(),
                i64::from(r.counter),
                i64::from(r.run_counter),
                (i64::from(combat), i64::from(round)),
                r.melted,
            )
            .map(TypedEntity::Relic)
    }));
    let items = &catalogs().items;
    rows.extend(facts.potions.into_iter().filter_map(|(slot, potion)| {
        let content_id = items_public::potion_id(potion);
        if !items.contains_key(&content_id) {
            return None;
        }
        let slot = i64::from(slot);
        Some(TypedEntity::Potion(TypedPotion {
            reference: format!("potion:{slot}"),
            content_id,
            slot,
        }))
    }));
    rows
}

/// Project a diagnostic JSON observation with the same display rules as training.
struct RelicContext {
    round_number: Option<i64>,
    turn: i64,
    side_started: bool,
    reloaded_lava: bool,
    reloaded_poll: bool,
    ripple_active: bool,
    next_boss: bool,
    rested: bool,
    at_rest_site: bool,
    at_boss: bool,
    hp_lost: i64,
}

impl RelicContext {
    fn from_facts(facts: &items_public::Inventory<'_>) -> Self {
        Self {
            round_number: facts.round.map(i64::from),
            turn: i64::from(facts.turn.unwrap_or_default()),
            side_started: facts.side_started,
            reloaded_lava: facts.reloaded_lava_rock,
            reloaded_poll: facts.reloaded_pollinous,
            ripple_active: facts.ripple_basin_active,
            next_boss: facts.next_is_first_boss,
            rested: facts.rested,
            at_rest_site: facts.room == Some(RoomType::RestSite),
            at_boss: facts.room == Some(RoomType::Boss),
            hp_lost: i64::from(facts.hp_lost_this_turn.unwrap_or_default()),
        }
    }

    fn row_typed(
        &self,
        item: String,
        raw: i64,
        run_counter: i64,
        flashes: (i64, i64),
        is_melted: bool,
    ) -> Option<crate::sim::typed::TypedRelic> {
        let name = item.split_once('.').map_or(item.as_str(), |(_, b)| b);
        let face = catalogs().items.get(&item)?;
        let face_stats = face["stats"].as_object().unwrap();
        let mut visible = face["counter_visible"].as_bool().unwrap_or(false)
            || (is_combat_counter(name) && self.round_number.is_some());
        let mut count = match period(name) {
            Some(p) => raw.rem_euclid(p),
            None => raw,
        };
        if name == "PAELS_WING" {
            let s = face_stats["Sacrifices"].as_i64().unwrap_or(1);
            count = run_counter.rem_euclid(s);
        }
        if name == "SWORD_OF_STONE" {
            count = face_stats["Elites"].as_i64().unwrap_or(5) - raw;
        }
        if name == "FISHING_ROD" {
            let c = face_stats["Combats"].as_i64().unwrap_or(1);
            count = raw.rem_euclid(c);
        }
        if name == "POCKETWATCH" {
            count = raw & 255;
        }
        let mut status: &'static str = match face["relic_status"].as_str().unwrap_or("Normal") {
            "Active" => "Active",
            "Disabled" => "Disabled",
            _ => "Normal",
        };
        if matches!(name, "LIZARD_TAIL" | "LAVA_ROCK" | "SILKEN_TRESS")
            && raw > 0
            && !(name == "LAVA_ROCK" && self.reloaded_lava)
        {
            status = "Disabled";
        } else if matches!(name, "VENERABLE_TEA_SET" | "FAKE_VENERABLE_TEA_SET") && raw != 0 {
            status = "Active";
        } else if name == "PAELS_LEGION" && self.round_number.is_some() {
            visible = raw > 0;
            if !visible && self.side_started {
                status = "Active";
            }
        } else if matches!(name, "EMBER_TEA" | "TEA_OF_DISCOURTESY" | "BONE_TEA") && raw <= 0 {
            status = "Disabled";
        } else if name == "PAELS_FLESH" && self.round_number.is_some() {
            let active = flashes.0 != 0;
            status = if active { "Active" } else { "Normal" };
            visible = !active;
            count = self.turn;
        } else if name == "STONE_CALENDAR" && self.round_number.is_some() {
            let dt = face_stats["DamageTurn"].as_i64().unwrap_or(7);
            count = self.turn;
            visible = count < dt;
            if count == dt && self.side_started {
                status = "Active";
            }
        } else if name == "RED_SKULL" && self.round_number.is_some() && raw != 0 {
            status = "Active";
        } else if name == "UNSETTLING_LAMP" && self.round_number.is_some() && raw != 2 {
            status = "Active";
        } else if name == "POLLINOUS_CORE"
            && self.reloaded_poll
            && count == period(name).unwrap() - 1
        {
            status = "Active";
        } else if name == "JOSS_PAPER"
            && raw == face_stats["ExhaustAmount"].as_i64().unwrap_or(5) - 1
        {
            status = "Active";
        } else if let Some(p) = period(name) {
            if !matches!(name, "LASTING_CANDY" | "BOOK_OF_FIVE_RINGS")
                && count == p - 1
                && visible
                && (self.round_number.is_some()
                    || matches!(name, "NUNCHAKU" | "PEN_NIB" | "IRON_CLUB" | "TUNING_FORK"))
            {
                status = "Active";
            }
        } else if name == "POCKETWATCH" && visible {
            let before_side = !self.side_started && count == 0;
            let shown = if before_side { raw >> 8 } else { count };
            let thresh = face_stats["CardThreshold"].as_i64().unwrap_or(3);
            if (!before_side || self.round_number.unwrap_or(0) > 1) && shown <= thresh {
                status = "Active";
            }
        } else if name == "VAMBRACE" && self.round_number.is_some() && flashes.0 == 0 {
            status = "Active";
        } else if name == "RAINBOW_RING" && (raw & 8) != 0 {
            status = "Active";
        } else if name == "MEAT_ON_THE_BONE" && raw != 0 {
            status = "Active";
        } else if name == "RIPPLE_BASIN" && self.ripple_active {
            status = "Active";
        } else if name == "ART_OF_WAR" && self.round_number.is_some() && raw == 0 {
            status = "Active";
        } else if name == "PANTOGRAPH" && self.next_boss {
            status = "Active";
        } else if name == "REGAL_PILLOW" && self.at_rest_site && !self.rested {
            status = "Active";
        }

        if is_melted {
            status = "Disabled";
            visible = false;
        }

        let mut stat_override = None;
        if name == "WINGED_BOOTS" {
            let rooms = face_stats["Rooms"].as_i64().unwrap_or(3);
            count = (rooms - run_counter).max(0);
            visible = !is_melted && count > 0;
            stat_override = Some(("Rooms", count));
            if !visible {
                status = "Disabled";
            }
        }
        if name == "SILVER_CRUCIBLE" {
            let cap = face_stats["Cards"].as_i64().unwrap_or(3);
            let used = raw & 255;
            count = (cap - used).max(0);
            stat_override = Some(("Cards", count));
            if count == 0 {
                visible = false;
                status = "Disabled";
            }
        }
        if name == "WONGOS_MYSTERY_TICKET" {
            if raw < 0 {
                count = 0;
                visible = false;
                stat_override = Some(("RemainingCombats", 0));
                status = "Disabled";
            } else {
                let cap = face_stats["RemainingCombats"].as_i64().unwrap_or(5);
                count = (cap - raw).max(0);
                stat_override = Some(("RemainingCombats", count));
            }
        }
        if matches!(name, "EMBER_TEA" | "TEA_OF_DISCOURTESY" | "BONE_TEA") {
            stat_override = Some(("Combats", raw));
        }

        let mut flashes_this_combat = None;
        let mut flashes_this_round = None;
        let mut remaining = None;
        let mut needs_attack = None;
        let mut needs_skill = None;
        let mut needs_power = None;

        if let Some(rn) = self.round_number {
            if name == "PANTOGRAPH" && self.at_boss {
                flashes_this_combat = Some(1);
                flashes_this_round = Some(i64::from(rn == 1));
            } else {
                flashes_this_combat = Some(flashes.0);
                flashes_this_round = Some(flashes.1);
            }
            if name == "DEMON_TONGUE" {
                remaining = Some(i64::from(self.hp_lost == 0));
            } else if name == "BEATING_REMNANT" {
                let max_loss = face_stats["MaxHpLoss"].as_i64().unwrap_or(20);
                remaining = Some((max_loss - self.hp_lost).max(0));
            }
            if name == "RAINBOW_RING" {
                needs_attack = Some((raw & 1) == 0);
                needs_skill = Some((raw & 2) == 0);
                needs_power = Some((raw & 4) == 0);
            }
        }

        Some(crate::sim::typed::TypedRelic {
            content_id: item,
            relic_status: status,
            counter_visible: visible,
            is_melted,
            counter: visible.then_some(count),
            stat_override,
            flashes_this_combat,
            flashes_this_round,
            remaining,
            needs_attack,
            needs_skill,
            needs_power,
        })
    }
}

pub fn offered(frame: &Value) -> Vec<Value> {
    let mut rows = Vec::new();
    let mut rewards: HashMap<i64, &Value> = HashMap::new();
    if let Some(arr) = frame.get("rewards").and_then(|v| v.as_array()) {
        for g in arr {
            if let Some(idx) = g["index"].as_i64() {
                rewards.insert(idx, &g["content"]);
            }
        }
    }
    let options: Option<Vec<String>> = if let Some(neow) = frame.get("neow").and_then(|v| v.as_array()) {
        Some(
            neow.iter()
                .filter_map(|e| e.as_str().map(|s| format!("RELIC.{s}")))
                .collect(),
        )
    } else if let Some(ao) = frame.get("ancient_offers").and_then(|v| v.as_array()) {
        Some(
            ao.iter()
                .filter_map(|e| e.as_str().map(str::to_owned))
                .collect(),
        )
    } else if frame.get("event").and_then(|v| v.as_str()) == Some("HungryForMushrooms") {
        Some(vec![
            "RELIC.BIG_MUSHROOM".into(),
            "RELIC.FRAGRANT_MUSHROOM".into(),
        ])
    } else {
        None
    };

    if let Some(legal) = frame.get("legal").and_then(|v| v.as_array()) {
        for (index, action) in legal.iter().enumerate() {
            let Some(obj) = action.as_object() else {
                continue;
            };
            if let Some(choice) = obj.get("event").and_then(|v| v.as_u64()) {
                if let Some(opts) = &options {
                    if (choice as usize) < opts.len() {
                        let item = &opts[choice as usize];
                        let mut row = json!({
                            "entity_type": "relic",
                            "owner_ref": format!("option:{index}"),
                            "zone": "reward",
                            "content_id": item
                        });
                        if let Some(stats) = catalogs().items.get(item.as_str()).and_then(|f| f.get("stats")) {
                            row["stats"] = stats.clone();
                        }
                        rows.push(row);
                    }
                }
            } else if let Some(slot) = obj.get("chest_relic").and_then(|v| v.as_i64()) {
                if let Some(item) = rewards.get(&slot).and_then(|c| c.get("relic")).and_then(|v| v.as_str()) {
                    let mut row = json!({
                        "entity_type": "relic",
                        "ref": format!("treasure:{index}"),
                        "content_id": item,
                        "zone": "treasure"
                    });
                    if let Some(stats) = catalogs().items.get(item).and_then(|f| f.get("stats")) {
                        row["stats"] = stats.clone();
                    }
                    rows.push(row);
                }
            } else if let Some(group) = obj.get("reward").and_then(|v| v.as_i64()) {
                if !obj.contains_key("card") {
                    if let Some(contents) = rewards.get(&group) {
                        if let Some(item) = contents
                            .get("relic")
                            .or_else(|| contents.get("potion"))
                            .and_then(|v| v.as_str())
                        {
                            let mut row = json!({
                                "entity_type": "reward",
                                "ref": format!("reward:{group}"),
                                "content_id": item
                            });
                            if let Some(stats) = catalogs().items.get(item).and_then(|f| f.get("stats")) {
                                row["stats"] = stats.clone();
                            }
                            rows.push(row);
                        }
                    }
                }
            } else if obj.contains_key("buy_relic") || obj.contains_key("buy_potion") {
                if let Some(item) = obj.get("item").and_then(|v| v.as_str()) {
                    let mut row = json!({
                        "entity_type": "shop_item",
                        "ref": format!("shop:{index}"),
                        "content_id": item,
                        "price": obj["price"]
                    });
                    if let Some(stats) = catalogs().items.get(item).and_then(|f| f.get("stats")) {
                        row["stats"] = stats.clone();
                    }
                    rows.push(row);
                }
            }
        }
    }
    rows
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::typed::TypedEntity;
    use std::num::NonZeroU32;
    use sts2_core::{CharacterId, CombatState, PotionKind, Relic, RelicId, RelicKind};

    #[test]
    fn training_inventory_preserves_run_counters_and_slot_order() {
        crate::sim::campaign::init_registries();
        let mut game = RunManager::new(1, CharacterId::Ironclad);
        game.debug_set_room_type(RoomType::RestSite);
        let run = &mut game.run_state;
        run.relics = vec![RelicId::WingedBoots, RelicId::RegalPillow];
        run.winged_boots_off_path_used = 2;
        run.potions = vec![PotionKind::FirePotion, PotionKind::FruitJuice];
        run.potion_slot_indices = vec![2, 0];

        let audit = items_public::facts(&game);
        let potions: Vec<_> = audit
            .potions
            .iter()
            .map(|&(slot, p)| (slot, items_public::potion_id(p)))
            .collect();
        assert_eq!(
            potions,
            vec![
                (0, "POTION.FRUIT_JUICE".to_owned()),
                (2, "POTION.FIRE_POTION".to_owned())
            ]
        );
        assert_eq!(audit.relics().next().unwrap().run_counter, 2);
        let rows = training_owned_typed(&game);
        assert_eq!(rows.len(), 4);
        match &rows[0] {
            TypedEntity::Relic(r) => {
                assert_eq!(r.content_id, "RELIC.WINGED_BOOTS");
                assert_eq!(r.counter, Some(1));
                assert_eq!(r.stat_override, Some(("Rooms", 1)));
                assert_eq!(r.flashes_this_combat, None);
                assert!(r.counter_visible);
            }
            other => panic!("expected WingedBoots relic, got {other:?}"),
        }
        match &rows[1] {
            TypedEntity::Relic(r) => {
                assert_eq!(r.content_id, "RELIC.REGAL_PILLOW");
                assert_eq!(r.relic_status, "Active");
            }
            other => panic!("expected RegalPillow relic, got {other:?}"),
        }
        match &rows[2] {
            TypedEntity::Potion(p) => {
                assert_eq!(p.reference, "potion:0");
                assert_eq!(p.slot, 0);
                assert_eq!(p.content_id, "POTION.FRUIT_JUICE");
            }
            other => panic!("expected slot 0 potion, got {other:?}"),
        }
        match &rows[3] {
            TypedEntity::Potion(p) => {
                assert_eq!(p.reference, "potion:2");
                assert_eq!(p.slot, 2);
                assert_eq!(p.content_id, "POTION.FIRE_POTION");
            }
            other => panic!("expected slot 2 potion, got {other:?}"),
        }
    }

    #[test]
    fn training_inventory_uses_combat_counters_flashes_and_potions() {
        crate::sim::campaign::init_registries();
        let mut game = RunManager::new(1, CharacterId::Ironclad);
        game.run_state.relics = vec![
            RelicId::PenNib,
            RelicId::BeatingRemnant,
            RelicId::Pantograph,
        ];
        game.run_state.relic_counters.insert(RelicId::PenNib, 3);
        game.run_state.potions = vec![PotionKind::FruitJuice];
        game.run_state.potion_slot_indices = vec![1];
        let mut combat = CombatState::default();
        combat.round = 2;
        combat.combat_log.hp_lost_this_turn = 7;
        let mut nib = Relic::new(NonZeroU32::MIN, RelicKind::PenNib);
        nib.counter = 9;
        combat.relics.push(nib);
        combat.relics.record_public_flash(RelicKind::PenNib, 1);
        combat.relics.record_public_flash(RelicKind::PenNib, 2);
        combat.player.potions.push(PotionKind::FirePotion);
        combat.player.potion_slot_indices.push(0);
        game.debug_enter_combat(combat, RoomType::Boss);

        let audit = items_public::facts(&game);
        let first_relic = audit.relics().next().unwrap();
        assert_eq!(first_relic.run_counter, 3);
        assert_eq!(first_relic.counter, 9);
        let rows = training_owned_typed(&game);
        assert_eq!(rows.len(), 4);
        match &rows[0] {
            TypedEntity::Relic(r) => {
                assert_eq!(r.content_id, "RELIC.PEN_NIB");
                assert_eq!(r.counter, Some(9));
                assert_eq!(r.relic_status, "Active");
                assert_eq!(r.flashes_this_combat, Some(2));
                assert_eq!(r.flashes_this_round, Some(1));
            }
            other => panic!("expected PenNib relic, got {other:?}"),
        }
        match &rows[1] {
            TypedEntity::Relic(r) => {
                assert_eq!(r.content_id, "RELIC.BEATING_REMNANT");
                assert_eq!(r.remaining, Some(13));
            }
            other => panic!("expected BeatingRemnant relic, got {other:?}"),
        }
        match &rows[2] {
            TypedEntity::Relic(r) => {
                assert_eq!(r.content_id, "RELIC.PANTOGRAPH");
                assert_eq!(r.flashes_this_combat, Some(1));
                assert_eq!(r.flashes_this_round, Some(0));
            }
            other => panic!("expected Pantograph relic, got {other:?}"),
        }
        match &rows[3] {
            TypedEntity::Potion(p) => {
                assert_eq!(p.content_id, "POTION.FIRE_POTION");
                assert_eq!(p.reference, "potion:0");
                assert_eq!(p.slot, 0);
            }
            other => panic!("expected combat potion, got {other:?}"),
        }
    }
}
