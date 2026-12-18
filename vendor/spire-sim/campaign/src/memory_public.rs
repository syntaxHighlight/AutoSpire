use serde_json::{json, Value};
use sts2_core::{Phase, RelicId, RunManager};

fn probability(kind: &str, scope: &str, value: f32) -> Value {
    // System.Text.Json prints Single at its shortest round-trippable precision.
    let rounded: f64 = value
        .to_string()
        .parse()
        .expect("finite public probability");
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
    crate::actors_public::intents(c, e, "")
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

pub fn snapshot(game: &RunManager) -> Value {
    if game.phase() == Phase::RunOver {
        return json!({"memory":[],"relations":[]});
    }
    let (rows, known_draw) = public_rows(game);
    let mut snapshot = json!({"relations":[]});
    snapshot["memory"] = Value::Array(rows);
    snapshot["known_draw"] = Value::Array(known_draw);
    snapshot
}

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
                    let view = crate::cards_public::instance(card, c.game_version);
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
        for (position, (uid, enemy_index)) in crate::actors_public::public_creatures(c)
            .into_iter()
            .enumerate()
        {
            if enemy_index.is_none() {
                continue;
            }
            let owner = format!("creature:{}", position + 1);
            let first = rows.len();
            if let Some(previous) = memory.previous.get(&uid) {
                for intent in previous {
                    let mut item = intent.clone();
                    item["entity_type"] = json!("previous_intent");
                    item["owner_ref"] = json!(owner);
                    item["known"] = json!(true);
                    item["applicable"] = json!(true);
                    rows.push(item);
                }
            }
            if first == rows.len() {
                rows.push(json!({"entity_type":"previous_intent","owner_ref":owner,"known":true,"applicable":false}));
            }
            let last = rows.last_mut().unwrap();
            last["history_from_start"] = json!(true);
            let encounter = match &rs.event_combat {
                Some(req) => Some(crate::milestones::named_event(req.encounter)),
                None => rs
                    .current_encounter_idx
                    .and_then(sts2_content::encounters::by_index)
                    .map(|enc| enc.id),
            };
            if let Some(slot) = encounter.and_then(|enc| slot(c, uid, enc)) {
                last["intent_origin_slot"] = json!(slot);
            }
            if let Some(old) = memory.replaced.get(&uid) {
                last["replaced_intent"] = json!(old);
            }
            if let Some(sources) = memory.causes.get(&uid) {
                last["stun_sources"] = json!(sources);
            }
            if let Some(history) = memory.displays.get(&uid) {
                last["intent_history"] = json!(history);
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
