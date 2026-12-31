#[cfg(test)]
use serde_json::json;
use serde_json::Value;
use sts2_core::{Phase, RelicId, RunManager};

#[cfg(test)]
fn probability(kind: &str, scope: &str, value: f32) -> Value {
    let rounded = f64::from(value);
    let value = if rounded.fract() == 0.0 {
        json!(rounded as i32)
    } else {
        json!(rounded)
    };
    json!({"entity_type":"history_probability","content_id":kind,"scope":scope,
           "probability":{"value":value,"known":true,"applicable":true}})
}

pub fn intents(c: &sts2_core::CombatState, uid: sts2_core::CreatureUid) -> Vec<Value> {
    let Some(e) = sts2_core::creature_by_id(&c.creatures, uid.0) else {
        return vec![];
    };
    super::actors_public::intents(c, e, "")
}

fn slot(
    c: &sts2_core::CombatState,
    uid: sts2_core::CreatureUid,
    encounter: &str,
) -> Option<&'static str> {
    let pos = c
        .enemy_slot(uid)
        .map(usize::from)
        .or_else(|| c.enemy_uids.iter().position(|e| *e == uid))?;
    let names: &[&str] = match encounter {
        "MYTES_NORMAL"
        | "KNIGHTS_ELITE"
        | "SLUMBERING_BEETLE_NORMAL"
        | "EXOSKELETONS_NORMAL"
        | "EXOSKELETONS_WEAK"
        | "PHANTASMAL_GARDENERS_ELITE"
        | "TWO_TAILED_RATS_NORMAL" => &["first", "second", "third", "fourth"],
        "BOWLBUGS_NORMAL" => &["first"],
        "PHROG_PARASITE_ELITE" => &["", "wriggler1", "wriggler2", "wriggler3", "wriggler4"],
        "DENSE_VEGETATION_EVENT_ENCOUNTER" => &["wriggler1", "wriggler2", "wriggler3", "wriggler4"],
        _ => return None,
    };
    names.get(pos).copied().filter(|s| !s.is_empty())
}

fn named_event(event: sts2_core::events::EventEncounter) -> &'static str {
    use sts2_core::events::{BattlewornDummySetting, EventEncounter::*};
    match event {
        BattlewornDummy(setting) => match setting {
            BattlewornDummySetting::Setting1 => "BATTLEWORN_DUMMY_EVENT_V1_ENCOUNTER",
            BattlewornDummySetting::Setting2 => "BATTLEWORN_DUMMY_EVENT_V2_ENCOUNTER",
            BattlewornDummySetting::Setting3 => "BATTLEWORN_DUMMY_EVENT_V3_ENCOUNTER",
        },
        MysteriousKnight => "MYSTERIOUS_KNIGHT_EVENT_ENCOUNTER",
        FakeMerchant => "FAKE_MERCHANT_EVENT_ENCOUNTER",
        DenseVegetation => "DENSE_VEGETATION_EVENT_ENCOUNTER",
        PunchOff => "PUNCH_OFF_EVENT_ENCOUNTER",
    }
}

#[cfg(test)]
pub(super) fn public_rows(game: &RunManager) -> (Vec<Value>, Vec<Value>) {
    let rs = &game.run_state;
    let mut rows = vec![
        json!({"entity_type":"history_rule","content_id":"question_previous_shop",
        "enabled":{"value":rs.previous_point_had_shop,"known":true,"applicable":true}}),
    ];
    for kind in ["Monster", "Elite", "Boss", "Event"] {
        let forced = kind != "Event" && rs.relics.contains(&RelicId::WhiteBeastStatue);
        let chance = if forced {
            1.0
        } else {
            (rs.observed_potion_chance + if kind == "Elite" { 0.125 } else { 0.0 }).clamp(0.0, 1.0)
        };
        rows.push(probability("potion_drop", kind, chance));
    }
    let chances = if rs.observed_question_act == rs.act_index {
        rs.observed_question_chances
    } else {
        [0.1, -1., 0.02, 0.03]
    };
    let event_only = rs.public_question_event_only();
    for blocked in [false, true] {
        let mut remaining = 1.0_f32;
        for (i, kind) in ["Monster", "Elite", "Treasure", "Shop", "Event"]
            .iter()
            .enumerate()
        {
            let mass = if *kind == "Event" {
                remaining
            } else if event_only
                || (blocked && *kind == "Shop")
                || (*kind == "Monster" && rs.relics.contains(&RelicId::JuzuBracelet))
            {
                0.0
            } else {
                let mass = chances[i].clamp(0.0, remaining);
                remaining -= mass;
                mass
            };
            let scope = format!(
                "{}:{kind}",
                if blocked {
                    "shop_blocked"
                } else {
                    "shop_allowed"
                }
            );
            rows.push(probability("question_room", &scope, mass));
        }
    }
    if rs.card_rarity_odds.current_value != 0.0 {
        rows.push(probability(
            "card_rarity_odds",
            "pity_offset",
            rs.card_rarity_odds.current_value,
        ));
    }
    if rs.card_shop_removals_used > 0 {
        rows.push(probability(
            "run_counter",
            "card_shop_removals_used",
            rs.card_shop_removals_used as f32,
        ));
    }
    if rs.monster_combats_this_act > 0 {
        rows.push(probability(
            "run_counter",
            "monster_combats_this_act",
            rs.monster_combats_this_act as f32,
        ));
    }
    if rs.elite_combats_this_act > 0 {
        rows.push(probability(
            "run_counter",
            "elite_combats_this_act",
            rs.elite_combats_this_act as f32,
        ));
        if let Some(act_rooms) = rs
            .generated_rooms
            .get(usize::from(rs.act_index.saturating_sub(1)))
        {
            let seen_n = (rs.elite_combats_this_act as usize).min(act_rooms.elite_encounters.len());
            if seen_n > 0 {
                let last_enc = act_rooms.elite_encounters[seen_n - 1];
                let mut emitted = Vec::new();
                for &enc in &act_rooms.elite_encounters[..seen_n] {
                    if !emitted.contains(&enc) {
                        emitted.push(enc);
                        rows.push(json!({
                            "entity_type": "history_rule",
                            "content_id": "seen_elite_this_act",
                            "encounter": format!("ENCOUNTER.{enc}"),
                            "last": enc == last_enc,
                        }));
                    }
                }
            }
        }
    }
    if rs.pael_state.level > 0 {
        rows.push(probability(
            "run_counter",
            "pael_level",
            rs.pael_state.level as f32,
        ));
    }
    if rs.pael_state.sacrificed_count > 0 {
        rows.push(probability(
            "run_counter",
            "pael_sacrificed_count",
            rs.pael_state.sacrificed_count as f32,
        ));
    }
    if rs.pael_state.fed_count > 0 {
        rows.push(probability(
            "run_counter",
            "pael_fed_count",
            rs.pael_state.fed_count as f32,
        ));
    }
    if rs.wuppy_max_hp > 0 {
        rows.push(probability(
            "run_counter",
            "wuppy_max_hp",
            rs.wuppy_max_hp as f32,
        ));
    }
    if let Some(act) = rs.fur_coat_act_index {
        rows.push(probability("run_counter", "fur_coat_act_index", f32::from(act)));
    }
    if rs.winged_boots_off_path_used > 0 {
        rows.push(probability(
            "run_counter",
            "winged_boots_off_path_used",
            rs.winged_boots_off_path_used as f32,
        ));
    }
    if rs.has_double_boss {
        rows.push(probability("run_counter", "has_double_boss", 1.0));
    }
    if rs.act_index == 1 {
        rows.push(probability("act1_variant", &format!("{:?}", rs.act1), 1.0));
    }
    if !rs.visited_event_ids.is_empty() {
        rows.push(probability(
            "run_counter",
            "visited_event_count",
            rs.visited_event_ids.len() as f32,
        ));
    }
    if !rs.paels_tooth_stored.is_empty() {
        rows.push(probability(
            "run_counter",
            "paels_tooth_stored_count",
            rs.paels_tooth_stored.len() as f32,
        ));
    }
    if !rs.rest_site_taken.is_empty() {
        rows.push(probability(
            "run_counter",
            "rest_site_taken_count",
            rs.rest_site_taken.len() as f32,
        ));
    }
    if !rs.wax_relics.is_empty() {
        rows.push(probability(
            "run_counter",
            "wax_relic_count",
            rs.wax_relics.len() as f32,
        ));
    }
    if !rs.melted_relics.is_empty() {
        rows.push(probability(
            "run_counter",
            "melted_relic_count",
            rs.melted_relics.len() as f32,
        ));
    }
    if let Some(c) = game
        .combat
        .as_ref()
        .filter(|_| game.phase() == Phase::Combat)
    {
        if rs.relics.contains(&RelicId::HistoryCourse) {
            for (scope, record) in [
                (
                    "history_course_this_turn",
                    c.combat_log.last_attack_skill_played,
                ),
                (
                    "history_course_last_player_turn",
                    c.combat_log.prev_round_last_attack_skill_played,
                ),
            ] {
                let card = record
                    .and_then(|(_, _, uid)| uid)
                    .and_then(|uid| c.cards.get(uid.0.get() as usize - 1));
                let mut row = json!({"entity_type":"history_rule","scope":scope,"known":true,"applicable":card.is_some()});
                if let Some(card) = card {
                    let view = super::cards_public::instance(card, c.game_version);
                    row["content_id"] = view["id"].clone();
                    row["upgrade_level"] = view["level"].clone();
                    row["enchantment"] = view["enchantments"][0][0].clone();
                    row["enchantment_amount"] = view["enchantments"][0][1].clone();
                    row["affliction"] = view["affliction"][0].clone();
                    row["affliction_amount"] = view["affliction"][1].clone();
                }
                rows.push(row);
            }
        }
        let memory = &c.combat_log.public_enemy_memory;
        for (position, (uid, enemy_index)) in super::actors_public::public_creatures(c)
            .into_iter()
            .enumerate()
        {
            if enemy_index.is_none() {
                continue;
            }
            let owner = format!("creature:{}", position + 1);
            let first = rows.len();
            if let Some(recent) = memory.recent_turns.get(&uid).filter(|t| !t.is_empty()) {
                for (turns_ago, turn_intents) in recent.iter().take(3).enumerate() {
                    for intent in turn_intents {
                        let mut item = intent.clone();
                        item["entity_type"] = json!("previous_intent");
                        item["owner_ref"] = json!(owner);
                        item["known"] = json!(true);
                        item["applicable"] = json!(true);
                        item["position"] = json!(turns_ago);
                        rows.push(item);
                    }
                }
            } else if let Some(previous) = memory.previous.get(&uid) {
                for intent in previous {
                    let mut item = intent.clone();
                    item["entity_type"] = json!("previous_intent");
                    item["owner_ref"] = json!(owner);
                    item["known"] = json!(true);
                    item["applicable"] = json!(true);
                    item["position"] = json!(0);
                    rows.push(item);
                }
            }
            if first == rows.len() {
                rows.push(json!({"entity_type":"previous_intent","owner_ref":owner,"known":true,"applicable":false}));
            }
            let head = &mut rows[first];
            head["history_from_start"] = json!(true);
            let encounter = match &rs.event_combat {
                Some(req) => Some(named_event(req.encounter)),
                None => rs
                    .current_encounter_idx
                    .and_then(sts2_content::encounters::by_index)
                    .map(|enc| enc.id),
            };
            if let Some(slot) = encounter.and_then(|enc| slot(c, uid, enc)) {
                head["intent_origin_slot"] = json!(slot);
            }
            if let Some(old) = memory.replaced.get(&uid) {
                head["replaced_intent"] = json!(old);
            }
            if let Some(sources) = memory.causes.get(&uid) {
                head["stun_sources"] = json!(sources);
            }
            if let Some(history) = memory.displays.get(&uid) {
                head["intent_history"] = json!(history);
            }
        }
    }
    let known_draw=game.combat.as_ref().filter(|_|game.phase()==Phase::Combat).map(|c|
        c.player.public_draw.ranges(c.player.draw.len()).iter().enumerate().map(|(order,&(uid,lo,hi))|{
            let mut row=json!({"entity_type":"known_draw_position","uid":uid.0.get(),"min_position":lo,"max_position":hi,"draw_order":order,"known":true});
            if lo==hi {row["position"]=json!(lo);}
            row
        }).collect::<Vec<_>>()).unwrap_or_default();
    (rows, known_draw)
}

pub(super) fn public_rows_typed(
    game: &RunManager,
) -> (Vec<crate::sim::typed::TypedEntity>, Vec<(u64, usize, usize)>) {
    use crate::sim::typed::{
        TypedEntity, TypedHistoryProbability, TypedHistoryRule, TypedPreviousIntent, TypedSeenElite,
    };
    let rs = &game.run_state;
    let mut rows = Vec::with_capacity(20);
    rows.push(TypedEntity::HistoryRule(TypedHistoryRule {
        content_id: Some("question_previous_shop".to_owned()),
        scope: None,
        enabled: Some(rs.previous_point_had_shop),
        known: None,
        applicable: None,
        upgrade_level: None,
        enchantment: None,
        enchantment_amount: None,
        affliction: None,
        affliction_amount: None,
    }));
    for kind in ["Monster", "Elite", "Boss", "Event"] {
        let forced = kind != "Event" && rs.relics.contains(&RelicId::WhiteBeastStatue);
        let chance = if forced {
            1.0
        } else {
            (rs.observed_potion_chance + if kind == "Elite" { 0.125 } else { 0.0 }).clamp(0.0, 1.0)
        };
        rows.push(TypedEntity::HistoryProbability(TypedHistoryProbability {
            content_id: "potion_drop",
            scope: kind.to_owned(),
            probability: f64::from(chance),
        }));
    }
    let chances = if rs.observed_question_act == rs.act_index {
        rs.observed_question_chances
    } else {
        [0.1, -1., 0.02, 0.03]
    };
    let event_only = rs.public_question_event_only();
    for blocked in [false, true] {
        let mut remaining = 1.0_f32;
        for (i, kind) in ["Monster", "Elite", "Treasure", "Shop", "Event"]
            .iter()
            .enumerate()
        {
            let mass = if *kind == "Event" {
                remaining
            } else if event_only
                || (blocked && *kind == "Shop")
                || (*kind == "Monster" && rs.relics.contains(&RelicId::JuzuBracelet))
            {
                0.0
            } else {
                let mass = chances[i].clamp(0.0, remaining);
                remaining -= mass;
                mass
            };
            let scope = format!(
                "{}:{kind}",
                if blocked {
                    "shop_blocked"
                } else {
                    "shop_allowed"
                }
            );
            rows.push(TypedEntity::HistoryProbability(TypedHistoryProbability {
                content_id: "question_room",
                scope,
                probability: f64::from(mass),
            }));
        }
    }
    if rs.card_rarity_odds.current_value != 0.0 {
        rows.push(TypedEntity::HistoryProbability(TypedHistoryProbability {
            content_id: "card_rarity_odds",
            scope: "pity_offset".to_owned(),
            probability: f64::from(rs.card_rarity_odds.current_value),
        }));
    }
    if rs.card_shop_removals_used > 0 {
        rows.push(TypedEntity::HistoryProbability(TypedHistoryProbability {
            content_id: "run_counter",
            scope: "card_shop_removals_used".to_owned(),
            probability: f64::from(rs.card_shop_removals_used),
        }));
    }
    if rs.monster_combats_this_act > 0 {
        rows.push(TypedEntity::HistoryProbability(TypedHistoryProbability {
            content_id: "run_counter",
            scope: "monster_combats_this_act".to_owned(),
            probability: f64::from(rs.monster_combats_this_act),
        }));
    }
    if rs.elite_combats_this_act > 0 {
        rows.push(TypedEntity::HistoryProbability(TypedHistoryProbability {
            content_id: "run_counter",
            scope: "elite_combats_this_act".to_owned(),
            probability: f64::from(rs.elite_combats_this_act),
        }));
        if let Some(act_rooms) = rs
            .generated_rooms
            .get(usize::from(rs.act_index.saturating_sub(1)))
        {
            let seen_n = (rs.elite_combats_this_act as usize).min(act_rooms.elite_encounters.len());
            if seen_n > 0 {
                let last_enc = act_rooms.elite_encounters[seen_n - 1];
                let mut emitted = Vec::new();
                for &enc in &act_rooms.elite_encounters[..seen_n] {
                    if !emitted.contains(&enc) {
                        emitted.push(enc);
                        rows.push(TypedEntity::SeenElite(TypedSeenElite {
                            encounter_id: format!("ENCOUNTER.{enc}"),
                            is_last: enc == last_enc,
                        }));
                    }
                }
            }
        }
    }
    if rs.pael_state.level > 0 {
        rows.push(TypedEntity::HistoryProbability(TypedHistoryProbability {
            content_id: "run_counter",
            scope: "pael_level".to_owned(),
            probability: f64::from(rs.pael_state.level),
        }));
    }
    if rs.pael_state.sacrificed_count > 0 {
        rows.push(TypedEntity::HistoryProbability(TypedHistoryProbability {
            content_id: "run_counter",
            scope: "pael_sacrificed_count".to_owned(),
            probability: f64::from(rs.pael_state.sacrificed_count),
        }));
    }
    if rs.pael_state.fed_count > 0 {
        rows.push(TypedEntity::HistoryProbability(TypedHistoryProbability {
            content_id: "run_counter",
            scope: "pael_fed_count".to_owned(),
            probability: f64::from(rs.pael_state.fed_count),
        }));
    }
    if rs.wuppy_max_hp > 0 {
        rows.push(TypedEntity::HistoryProbability(TypedHistoryProbability {
            content_id: "run_counter",
            scope: "wuppy_max_hp".to_owned(),
            probability: f64::from(rs.wuppy_max_hp),
        }));
    }
    if let Some(act) = rs.fur_coat_act_index {
        rows.push(TypedEntity::HistoryProbability(TypedHistoryProbability {
            content_id: "run_counter",
            scope: "fur_coat_act_index".to_owned(),
            probability: f64::from(act),
        }));
    }
    if rs.winged_boots_off_path_used > 0 {
        rows.push(TypedEntity::HistoryProbability(TypedHistoryProbability {
            content_id: "run_counter",
            scope: "winged_boots_off_path_used".to_owned(),
            probability: f64::from(rs.winged_boots_off_path_used),
        }));
    }
    if rs.has_double_boss {
        rows.push(TypedEntity::HistoryProbability(TypedHistoryProbability {
            content_id: "run_counter",
            scope: "has_double_boss".to_owned(),
            probability: 1.0,
        }));
    }
    if rs.act_index == 1 {
        rows.push(TypedEntity::HistoryProbability(TypedHistoryProbability {
            content_id: "act1_variant",
            scope: format!("{:?}", rs.act1),
            probability: 1.0,
        }));
    }
    if !rs.visited_event_ids.is_empty() {
        rows.push(TypedEntity::HistoryProbability(TypedHistoryProbability {
            content_id: "run_counter",
            scope: "visited_event_count".to_owned(),
            probability: rs.visited_event_ids.len() as f64,
        }));
    }
    if !rs.paels_tooth_stored.is_empty() {
        rows.push(TypedEntity::HistoryProbability(TypedHistoryProbability {
            content_id: "run_counter",
            scope: "paels_tooth_stored_count".to_owned(),
            probability: rs.paels_tooth_stored.len() as f64,
        }));
    }
    if !rs.rest_site_taken.is_empty() {
        rows.push(TypedEntity::HistoryProbability(TypedHistoryProbability {
            content_id: "run_counter",
            scope: "rest_site_taken_count".to_owned(),
            probability: rs.rest_site_taken.len() as f64,
        }));
    }
    if !rs.wax_relics.is_empty() {
        rows.push(TypedEntity::HistoryProbability(TypedHistoryProbability {
            content_id: "run_counter",
            scope: "wax_relic_count".to_owned(),
            probability: rs.wax_relics.len() as f64,
        }));
    }
    if !rs.melted_relics.is_empty() {
        rows.push(TypedEntity::HistoryProbability(TypedHistoryProbability {
            content_id: "run_counter",
            scope: "melted_relic_count".to_owned(),
            probability: rs.melted_relics.len() as f64,
        }));
    }
    if let Some(c) = game
        .combat
        .as_ref()
        .filter(|_| game.phase() == Phase::Combat)
    {
        if rs.relics.contains(&RelicId::HistoryCourse) {
            for (scope, record) in [
                (
                    "history_course_this_turn",
                    c.combat_log.last_attack_skill_played,
                ),
                (
                    "history_course_last_player_turn",
                    c.combat_log.prev_round_last_attack_skill_played,
                ),
            ] {
                let card = record
                    .and_then(|(_, _, uid)| uid)
                    .and_then(|uid| c.cards.get(uid.0.get() as usize - 1));
                let mut rule = TypedHistoryRule {
                    content_id: None,
                    scope: Some(scope),
                    enabled: None,
                    known: Some(true),
                    applicable: Some(card.is_some()),
                    upgrade_level: None,
                    enchantment: None,
                    enchantment_amount: None,
                    affliction: None,
                    affliction_amount: None,
                };
                if let Some(card) = card {
                    let view = super::cards_public::instance(card, c.game_version);
                    rule.content_id = view["id"].as_str().map(str::to_owned);
                    rule.upgrade_level = view["level"].as_u64().map(|n| n as u32);
                    rule.enchantment = view["enchantments"][0][0].as_str().map(str::to_owned);
                    rule.enchantment_amount = view["enchantments"][0][1].as_i64().map(|n| n as i32);
                    rule.affliction = view["affliction"][0].as_str().map(str::to_owned);
                    rule.affliction_amount = view["affliction"][1].as_i64().map(|n| n as i32);
                }
                rows.push(TypedEntity::HistoryRule(rule));
            }
        }
        let memory = &c.combat_log.public_enemy_memory;
        for (position, (uid, enemy_index)) in super::actors_public::public_creatures(c)
            .into_iter()
            .enumerate()
        {
            if enemy_index.is_none() {
                continue;
            }
            let owner = format!("creature:{}", position + 1);
            let first = rows.len();
            if let Some(recent) = memory.recent_turns.get(&uid).filter(|t| !t.is_empty()) {
                for (turns_ago, turn_intents) in recent.iter().take(3).enumerate() {
                    for intent in turn_intents {
                        rows.push(TypedEntity::PreviousIntent(TypedPreviousIntent {
                            owner_ref: owner.clone(),
                            known: true,
                            applicable: true,
                            position: Some(turns_ago),
                            intent: intent.get("intent").and_then(Value::as_str).map(str::to_owned),
                            damage: intent.get("damage").and_then(Value::as_i64).map(|n| n as i32),
                            hits: intent.get("hits").and_then(Value::as_i64).map(|n| n as i32),
                            total_damage: intent
                                .get("total_damage")
                                .and_then(Value::as_i64)
                                .map(|n| n as i32),
                            history_from_start: false,
                            intent_origin_slot: None,
                            replaced_intent: None,
                            stun_sources: Vec::new(),
                            intent_history: Vec::new(),
                        }));
                    }
                }
            } else if let Some(previous) = memory.previous.get(&uid) {
                for intent in previous {
                    rows.push(TypedEntity::PreviousIntent(TypedPreviousIntent {
                        owner_ref: owner.clone(),
                        known: true,
                        applicable: true,
                        position: Some(0),
                        intent: intent.get("intent").and_then(Value::as_str).map(str::to_owned),
                        damage: intent.get("damage").and_then(Value::as_i64).map(|n| n as i32),
                        hits: intent.get("hits").and_then(Value::as_i64).map(|n| n as i32),
                        total_damage: intent
                            .get("total_damage")
                            .and_then(Value::as_i64)
                            .map(|n| n as i32),
                        history_from_start: false,
                        intent_origin_slot: None,
                        replaced_intent: None,
                        stun_sources: Vec::new(),
                        intent_history: Vec::new(),
                    }));
                }
            }
            if first == rows.len() {
                rows.push(TypedEntity::PreviousIntent(TypedPreviousIntent {
                    owner_ref: owner,
                    known: true,
                    applicable: false,
                    position: None,
                    intent: None,
                    damage: None,
                    hits: None,
                    total_damage: None,
                    history_from_start: false,
                    intent_origin_slot: None,
                    replaced_intent: None,
                    stun_sources: Vec::new(),
                    intent_history: Vec::new(),
                }));
            }
            let Some(TypedEntity::PreviousIntent(head)) = rows.get_mut(first) else {
                unreachable!()
            };
            head.history_from_start = true;
            let encounter = match &rs.event_combat {
                Some(req) => Some(named_event(req.encounter)),
                None => rs
                    .current_encounter_idx
                    .and_then(sts2_content::encounters::by_index)
                    .map(|enc| enc.id),
            };
            if let Some(slot) = encounter.and_then(|enc| slot(c, uid, enc)) {
                head.intent_origin_slot = Some(slot);
            }
            if let Some(old) = memory.replaced.get(&uid) {
                head.replaced_intent = Some(old.clone());
            }
            if let Some(sources) = memory.causes.get(&uid) {
                head.stun_sources = sources.clone();
            }
            if let Some(history) = memory.displays.get(&uid) {
                head.intent_history = history.clone();
            }
        }
    }
    let known_draw = game
        .combat
        .as_ref()
        .filter(|_| game.phase() == Phase::Combat)
        .map(|c| {
            c.player
                .public_draw
                .ranges(c.player.draw.len())
                .iter()
                .map(|&(uid, lo, hi)| (u64::from(uid.0.get()), lo, hi))
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    (rows, known_draw)
}

#[cfg(test)]
mod tests {
    use sts2_core::runstate::RunState;

    /// Compile-time exhaustive audit of every field on `sts2_core::RunState`.
    ///
    /// Adding any field to `sts2_core::RunState` breaks compilation here until
    /// it is explicitly classified as:
    /// 1. Exposed public observation (`actors_public` / `items_public` / `memory_public` / `engine`),
    /// 2. Hidden / RNG / unrevealed pool order (MUST NEVER be leaked to the policy), or
    /// 3. Internal / transient / host-configuration / non-decision state.
    #[test]
    fn runstate_exhaustive_public_observation_audit() {
        let rs = RunState::default();
        let RunState {
            // === 1. Exposed public observations ===
            relics: _,
            reloaded_lava_rock: _,
            reloaded_pollinous: _,
            current_room: _,
            in_ancient_room: _,
            current_hp: _,
            max_hp: _,
            gold: _,
            relic_counters: _,
            wax_relics: _,
            melted_relics: _,
            wuppy_max_hp: _,
            current_event: _,
            event_state: _,
            event_combat: _,
            max_potion_slots: _,
            potions: _,
            potion_slot_indices: _,
            master_deck: _,
            card_shop_removals_used: _,
            act_index: _,
            fur_coat_act_index: _,
            winged_boots_off_path_used: _,
            visited_map_coords: _,
            map_point_history: _,
            act_floor: _,
            total_floor: _,
            monster_combats_this_act: _,
            elite_combats_this_act: _,
            rest_site_taken: _,
            public_rested_here: _,
            ascension_level: _,
            current_act_map: _,
            spoils_quest_coord: _,
            pinned_act_boss: _,
            visited_event_ids: _,
            card_rarity_odds: _,
            observed_potion_chance: _,
            observed_question_act: _,
            observed_question_chances: _,
            previous_point_had_shop: _,
            pael_state: _,
            paels_tooth_stored: _,
            is_over: _,
            player_won: _,
            has_double_boss: _,
            act1: _,
            character_id: _,

            // === 2. Hidden / RNG / unrevealed pool order (NEVER expose) ===
            rewards_rng_seed: _,
            rng: _,
            crystal_sphere_reward_rng: _,
            relic_grab_bag: _,
            relic_grab_bag_by_rarity: _,
            relic_grab_bag_fallback: _,
            boss_relic_pool: _,
            shared_relic_grab_bag_by_rarity: _,
            generated_rooms: _,
            unknown_map_point_odds: _,
            potion_reward_odds: _,
            dusty_tome_setup_card: _,
            neow_offers: _,

            // === 3. Internal / transient / host-flag / non-decision ===
            pending_rewards: _,
            relic_rewards: _,
            pending_card_selects: _,
            pending_card_grants: _,
            pending_bundles: _,
            card_reward_upgraded_flags: _,
            card_reward_enchantments: _,
            card_slate_not_card_reward: _,
            relic_floors: _,
            archaic_cards: _,
            orobas_relics: _,
            last_obtained_relic: _,
            last_combat_gold_proportion: _,
            pending_extra_reward_gold: _,
            combat_gold_bounds_override: _,
            defer_followup_rewards: _,
            interactive_card_removal: _,
            pending_planisphere_combat_flash: _,
            pending_deck_removals: _,
            pending_removal_basic_tag: _,
            pending_removal_paels_tooth: _,
            pending_paels_tooth_picks: _,
            pending_post_removal_cards: _,
            pending_post_removal_hp_loss: _,
            pending_post_removal_max_hp_gain: _,
            pending_post_removal_gold_loss: _,
            pending_post_upgrade_hp_loss: _,
            deck_pick_manual_confirm: _,
            pending_post_pick_cards: _,
            pending_swipe_returns: _,
            pending_neows_bones_curses: _,
            pending_post_pick_relic_grants: _,
            interactive_card_upgrade: _,
            pending_deck_upgrades: _,
            interactive_card_transform: _,
            pending_deck_transforms: _,
            pending_claws_selection: _,
            pending_deck_enchants: _,
            interactive_potion_swap: _,
            direct_card_selector: _,
            pending_potion_swaps: _,
            potions_overflow_dropped: _,
            direct_event_relic_grant: _,
            crystal_sphere_digger: _,
            withhold_abandon_run_options: _,
            offer_lethal_event_options: _,
            ooc_potion_actions: _,
            deck_select_screens: _,
            deck_select_picked: _,
            cook_select_open: _,
            reward_screen: _,
            reward_capture: _,
            reward_set_must_take: _,
            rooms_generated: _,
            game_version: _,
            game_mode: _,
            acts: _,
            coop_maps: _,
            pending_choice: _,
            current_encounter_idx: _,
            rest_site_offered: _,
            crystal_sphere_screen: _,
            pending_crystal_sphere: _,
            pending_reward_set: _,
            offer_abandon_run_options: _,
            card_reward_skip_returns: _,
            smith_single_card_screen: _,
            architect_epilogue: _,
            card_reward_reroll: _,
        } = rs;
    }
}
