use crate::sim::catalogs;
use serde_json::{json, Map, Value};
use std::collections::HashMap;

pub const SELECTION_FIELDS: &[&str] = &[
    "entity_type",
    "content_id",
    "cost",
    "card_type",
    "rarity",
    "upgraded",
    "upgrade_level",
    "x_cost",
    "star_cost",
    "base_star_cost",
    "stars_x",
    "retain",
    "exhaust_on_next_play",
    "rider_effect",
    "keywords",
    "stats",
    "enchantment",
    "enchantment_amount",
    "affliction",
    "affliction_amount",
    "target_type",
    "effect_coverage",
    "semantic_program",
    "turn_end_in_hand",
    "card_family",
    "melodies",
];

const EXTRA_PILE_FIELDS: &[&str] = &[
    "growth_scope",
    "enchantment_status",
    "replay_count",
    "displayed_block",
    "enchantment_block",
    "modifiers",
    "instance_plays_this_turn",
    "instance_plays_last_player_turn",
    "remaining_replays",
    "resolving_post_play",
];

const SEMANTIC_PROGRAM_FIELDS: &[&str] = &["kind", "op", "content_id", "coverage"];
const MODIFIER_FIELDS: &[&str] = &[
    "scope",
    "amount",
    "mode",
    "valid_until",
    "reduce_only",
    "step_index",
];

fn write_json_str(out: &mut String, s: &str) {
    out.push_str(&serde_json::to_string(s).unwrap());
}

fn write_ordered_obj(out: &mut String, obj: &Map<String, Value>, order: &[&str]) {
    out.push('{');
    let mut first = true;
    for &k in order {
        if let Some(v) = obj.get(k) {
            if !first {
                out.push(',');
            }
            first = false;
            write_json_str(out, k);
            out.push(':');
            out.push_str(&serde_json::to_string(v).unwrap());
        }
    }
    for (k, v) in obj {
        if !order.contains(&k.as_str()) {
            if !first {
                out.push(',');
            }
            first = false;
            write_json_str(out, k);
            out.push(':');
            out.push_str(&serde_json::to_string(v).unwrap());
        }
    }
    out.push('}');
}

fn write_stats_obj(out: &mut String, obj: &Map<String, Value>, key_order: &[String]) {
    out.push('{');
    let mut first = true;
    for k in key_order {
        if let Some(v) = obj.get(k) {
            if !first {
                out.push(',');
            }
            first = false;
            write_json_str(out, k);
            out.push(':');
            out.push_str(&serde_json::to_string(v).unwrap());
        }
    }
    for (k, v) in obj {
        if !key_order.iter().any(|x| x == k) {
            if !first {
                out.push(',');
            }
            first = false;
            write_json_str(out, k);
            out.push(':');
            out.push_str(&serde_json::to_string(v).unwrap());
        }
    }
    out.push('}');
}

fn write_card_field(
    out: &mut String,
    key: &str,
    val: &Value,
    stats_order: &[String],
) {
    match key {
        "semantic_program" => {
            if let Some(m) = val.as_object() {
                write_ordered_obj(out, m, SEMANTIC_PROGRAM_FIELDS);
            } else {
                out.push_str(&serde_json::to_string(val).unwrap());
            }
        }
        "stats" => {
            if let Some(m) = val.as_object() {
                write_stats_obj(out, m, stats_order);
            } else {
                out.push_str(&serde_json::to_string(val).unwrap());
            }
        }
        "modifiers" => {
            if let Some(arr) = val.as_array() {
                out.push('[');
                for (idx, item) in arr.iter().enumerate() {
                    if idx > 0 {
                        out.push(',');
                    }
                    if let Some(m) = item.as_object() {
                        write_ordered_obj(out, m, MODIFIER_FIELDS);
                    } else {
                        out.push_str(&serde_json::to_string(item).unwrap());
                    }
                }
                out.push(']');
            } else {
                out.push_str(&serde_json::to_string(val).unwrap());
            }
        }
        _ => out.push_str(&serde_json::to_string(val).unwrap()),
    }
}

pub fn selection_sort_key(face: &Map<String, Value>) -> String {
    let cid = face.get("content_id").and_then(|v| v.as_str()).unwrap_or("");
    let upg = usize::from(face.get("upgraded").and_then(|v| v.as_bool()).unwrap_or(false));
    let empty: Vec<String> = Vec::new();
    let stats_order = catalogs()
        .cards
        .get(cid)
        .map(|forms| forms[upg].stats_key_order.as_slice())
        .unwrap_or(&empty);
    let mut out = String::with_capacity(256);
    out.push('{');
    let mut first = true;
    for &k in SELECTION_FIELDS {
        if let Some(v) = face.get(k) {
            if !first {
                out.push(',');
            }
            first = false;
            write_json_str(&mut out, k);
            out.push(':');
            write_card_field(&mut out, k, v, stats_order);
        }
    }
    out.push('}');
    out
}

pub fn pile_sort_key(face: &Map<String, Value>, stats_order: &[String]) -> Vec<u8> {
    let mut out = String::with_capacity(320);
    out.push('{');
    let mut first = true;
    for &k in SELECTION_FIELDS.iter().chain(EXTRA_PILE_FIELDS.iter()) {
        if let Some(v) = face.get(k) {
            if !first {
                out.push(',');
            }
            first = false;
            write_json_str(&mut out, k);
            out.push(':');
            write_card_field(&mut out, k, v, stats_order);
        }
    }
    for (k, v) in face {
        if !SELECTION_FIELDS.contains(&k.as_str()) && !EXTRA_PILE_FIELDS.contains(&k.as_str()) {
            if !first {
                out.push(',');
            }
            first = false;
            write_json_str(&mut out, k);
            out.push(':');
            write_card_field(&mut out, k, v, stats_order);
        }
    }
    out.push('}');
    out.into_bytes()
}

pub fn describe(instance: &Value) -> Result<(Map<String, Value>, &'static [String]), String> {
    let card_id = instance["id"].as_str().ok_or("Missing card id")?;
    let level = instance["level"].as_i64().unwrap_or(0);
    let forms = catalogs()
        .cards
        .get(card_id)
        .ok_or_else(|| format!("Unknown card id {card_id}"))?;
    let template = &forms[usize::from(level > 0)];
    let mut face = template.face.clone();
    face.insert("upgrade_level".into(), json!(level));
    let base_cost = face["cost"].as_i64().unwrap_or(0);
    let cost_delta = instance["cost_delta"].as_i64().unwrap_or(0);
    face.insert("cost".into(), json!(base_cost + cost_delta));
    face.insert("keywords".into(), instance["keywords"].clone());

    if let Some(stats) = face.get_mut("stats").and_then(|v| v.as_object_mut()) {
        for (field, change) in [("Damage", "damage_delta"), ("Block", "block_delta")] {
            if let (Some(cur), Some(delta)) = (
                stats.get(field).and_then(|v| v.as_i64()),
                instance.get(change).and_then(|v| v.as_i64()),
            ) {
                stats.insert(field.into(), json!(cur + delta));
            }
        }
        if let Some(rc) = instance.get("remaining_combats").and_then(|v| v.as_i64()) {
            stats.insert("Combats".into(), json!(rc));
        }
    }

    if let Some(enchants) = instance["enchantments"].as_array() {
        if enchants.len() > 1 {
            return Err(format!("Cannot encode multiple native enchantments on {card_id}"));
        }
        if let Some(first) = enchants.first().and_then(|v| v.as_array()) {
            face.insert("enchantment".into(), first[0].clone());
            face.insert("enchantment_amount".into(), first[1].clone());
            face.insert("enchantment_status".into(), json!("Normal"));
        }
    }
    if let Some(aff) = instance["affliction"].as_array() {
        face.insert("affliction".into(), aff[0].clone());
        face.insert("affliction_amount".into(), aff[1].clone());
    }
    let mut repeats = instance["base_replays"].as_i64().unwrap_or(0);
    if matches!(
        face.get("enchantment").and_then(|v| v.as_str()),
        Some("ENCHANTMENT.GLAM" | "ENCHANTMENT.SPIRAL")
    ) {
        repeats += 1;
    }
    if repeats != 0 {
        face.insert("replay_count".into(), json!(repeats));
    }
    if let Some(ms) = instance["mad_science"].as_array() {
        let ct = ms[0].clone();
        let rider = ms[1].clone();
        let target = if ct.as_str() == Some("Attack") {
            "AnyEnemy"
        } else {
            "Self"
        };
        face.insert("card_type".into(), ct);
        face.insert("rider_effect".into(), rider);
        face.insert("target_type".into(), json!(target));
    }
    Ok((face, template.stats_key_order.as_slice()))
}

type PileCard = (usize, Map<String, Value>, &'static [String]);

fn order_pile(cards: &mut [PileCard]) {
    // These two fields are the leading fields of every card sort key.
    // Serialize the full face only to break ties within an identical prefix.
    if cards.len() < 2 {
        return;
    }
    cards.sort_by_cached_key(|(_, face, _)| {
        serde_json::to_vec(&(&face["entity_type"], &face["content_id"])).unwrap()
    });
    for group in cards.chunk_by_mut(|(_, a, _), (_, b, _)| {
        a["entity_type"] == b["entity_type"] && a["content_id"] == b["content_id"]
    }) {
        if group.len() > 1 {
            group.sort_by_cached_key(|(_, face, stats)| pile_sort_key(face, stats));
        }
    }
}

pub fn build_pile(
    instances: &[Value],
    zone: &str,
    offset: usize,
) -> Result<(Vec<Value>, Vec<String>), String> {
    let ordered = matches!(zone, "hand" | "play");
    let mut described = Vec::with_capacity(instances.len());
    for (position, instance) in instances.iter().enumerate() {
        let (mut face, stats_order) = describe(instance)?;
        if let Some(live) = instance.get("live").and_then(|v| v.as_object()) {
            face.insert("cost".into(), live["cost"].clone());
            face.insert("retain".into(), live["retain"].clone());
            face.insert(
                "exhaust_on_next_play".into(),
                live["exhaust_on_next_play"].clone(),
            );
            if live["ethereal"].as_bool().unwrap_or(false) {
                let mut kws: Vec<String> = face["keywords"]
                    .as_array()
                    .map(|a| {
                        a.iter()
                            .filter_map(|x| x.as_str().map(str::to_owned))
                            .collect()
                    })
                    .unwrap_or_default();
                if !kws.iter().any(|k| k == "Ethereal") {
                    kws.push("Ethereal".into());
                    kws.sort();
                    face.insert("keywords".into(), json!(kws));
                }
            }
            if live["star_free"].as_bool().unwrap_or(false)
                && face["star_cost"].as_i64().unwrap_or(-1) >= 0
            {
                face.insert("star_cost".into(), json!(0));
            }
            if let Some(extra) = live["extra_damage"].as_i64().filter(|&x| x != 0) {
                if let Some(stats) = face.get_mut("stats").and_then(|v| v.as_object_mut()) {
                    if let Some(cur) = stats.get("Damage").and_then(|v| v.as_i64()) {
                        stats.insert("Damage".into(), json!(cur + extra));
                    }
                }
            }
            if live["all_enemies_override"].as_bool().unwrap_or(false) {
                face.insert("target_type".into(), json!("AllEnemies"));
            }
            if live["generated"].as_bool().unwrap_or(false)
                && face.get("growth_scope").and_then(|v| v.as_str()) == Some("run")
            {
                face.insert("growth_scope".into(), json!("combat"));
            }
            if live["enchantment_used"].as_bool().unwrap_or(false)
                && !face
                    .get("enchantment")
                    .map_or(true, |v| v.is_null())
            {
                face.insert("enchantment_status".into(), json!("Disabled"));
            }
            let replays = live["replays"].as_i64().unwrap_or(0);
            if replays != 0 {
                face.insert("replay_count".into(), json!(replays));
            } else {
                face.remove("replay_count");
            }
            if live["sly_keyword"].as_bool().unwrap_or(false) {
                let mut kws: Vec<String> = face["keywords"]
                    .as_array()
                    .map(|a| {
                        a.iter()
                            .filter_map(|x| x.as_str().map(str::to_owned))
                            .collect()
                    })
                    .unwrap_or_default();
                if !kws.iter().any(|k| k == "Sly") {
                    kws.push("Sly".into());
                    kws.sort();
                    face.insert("keywords".into(), json!(kws));
                }
            }
            let cid = face["content_id"].as_str().unwrap_or("").to_owned();
            let show_block = zone == "hand"
                || live
                    .get("automatic_pile_preview")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false)
                || (matches!(zone, "draw_pile" | "discard_pile")
                    && cid == "CARD.I_AM_INVINCIBLE");
            let has_block_stat = face
                .get("stats")
                .and_then(|v| v.as_object())
                .is_some_and(|s| s.contains_key("Block") || s.contains_key("CalculatedBlock"));
            if show_block && (has_block_stat || cid == "CARD.ENTRENCH") {
                if cid != "CARD.MAD_SCIENCE"
                    || face.get("card_type").and_then(|v| v.as_str()) == Some("Skill")
                {
                    face.insert("displayed_block".into(), live["displayed_block"].clone());
                }
            }
            if (show_block || zone == "play") && !live["enchantment_block"].is_null() {
                face.insert(
                    "enchantment_block".into(),
                    live["enchantment_block"].clone(),
                );
            }
            if let Some(mods) = live["modifiers"].as_array().filter(|a| !a.is_empty()) {
                let rows: Vec<Value> = mods
                    .iter()
                    .enumerate()
                    .map(|(i, m)| {
                        let a = m.as_array().unwrap();
                        json!({
                            "scope": a[0],
                            "amount": a[1],
                            "mode": a[2],
                            "valid_until": a[3],
                            "reduce_only": a[4],
                            "step_index": i
                        })
                    })
                    .collect();
                face.insert("modifiers".into(), Value::Array(rows));
            }
            if let Some(plays) = live["instance_plays"].as_array() {
                face.insert("instance_plays_this_turn".into(), plays[0].clone());
                if cid != "CARD.FETCH" {
                    face.insert("instance_plays_last_player_turn".into(), plays[1].clone());
                }
            }
            if zone == "play" {
                if !live["remaining_replays"].is_null() {
                    face.insert("remaining_replays".into(), live["remaining_replays"].clone());
                }
                face.insert("resolving_post_play".into(), json!(false));
            }
        }
        described.push((position, face, stats_order));
    }
    if !ordered {
        order_pile(&mut described);
    }
    let mut refs = vec![String::new(); instances.len()];
    let mut entities = Vec::with_capacity(instances.len() + 1);
    for (index, (position, mut face, _)) in described.into_iter().enumerate() {
        let reference = format!("card:{}", offset + index);
        refs[position] = reference.clone();
        face.insert("ref".into(), json!(reference));
        face.insert("zone".into(), json!(zone));
        face.insert("owner_ref".into(), json!("player"));
        if let Some(previews) = instances[position]
            .get("live")
            .and_then(|l| l.get("pile_attack_previews"))
        {
            face.insert("public_previews".into(), previews.clone());
        }
        if ordered {
            face.insert("position".into(), json!(position));
        }
        entities.push(Value::Object(face));
    }
    entities.push(json!({
        "entity_type": "pile_summary",
        "zone": zone,
        "count": refs.len(),
        "complete": true,
        "order_known": ordered
    }));
    Ok((entities, refs))
}

#[derive(Clone)]
pub struct DeckSnapshot {
    pub entities: Vec<Value>,
    pub deck_refs: Vec<String>,
}

pub fn deck(instances: &[Value]) -> Result<DeckSnapshot, String> {
    let (entities, deck_refs) = build_pile(instances, "deck", 0)?;
    Ok(DeckSnapshot {
        entities,
        deck_refs,
    })
}

pub struct CombatPilesSnapshot {
    pub entities: Vec<Value>,
    pub uid_refs: HashMap<u64, String>,
    pub relations: Vec<Value>,
}

pub fn combat_piles(
    piles: &Value,
    mut offset: usize,
    hand_bindings: &[Value],
) -> Result<CombatPilesSnapshot, String> {
    let mut entities = Vec::new();
    let mut uid_refs = HashMap::new();
    let Some(map) = piles.as_object() else {
        return Ok(CombatPilesSnapshot {
            entities,
            uid_refs,
            relations: Vec::new(),
        });
    };
    for zone in ["hand", "draw_pile", "discard_pile", "exhaust_pile", "play"] {
        let Some(instances) = map.get(zone).and_then(|v| v.as_array()) else {
            continue;
        };
        let (mut rows, refs) = build_pile(instances, zone, offset)?;
        if zone == "hand" {
            for (row, binding) in rows.iter_mut().zip(hand_bindings.iter()) {
                if let Some(previews) = binding.get("public_previews") {
                    if let Some(obj) = row.as_object_mut() {
                        obj.insert("public_previews".into(), previews.clone());
                    }
                }
            }
        }
        entities.extend(rows);
        for (card, r) in instances.iter().zip(refs.iter()) {
            if let Some(uid) = card["uid"].as_u64() {
                uid_refs.insert(uid, r.clone());
            }
        }
        offset += refs.len();
    }
    let mut relations = Vec::new();
    if let Some(targets) = map.get("targets").and_then(|v| v.as_array()) {
        for pair in targets {
            if let Some(arr) = pair.as_array() {
                if let (Some(uid), Some(target)) = (arr[0].as_u64(), arr[1].as_str()) {
                    if let Some(source) = uid_refs.get(&uid) {
                        relations.push(json!({"source": source, "target": target, "role": "target"}));
                    }
                }
            }
        }
    }
    Ok(CombatPilesSnapshot {
        entities,
        uid_refs,
        relations,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pile_prefix_sort_matches_full_keys_and_retains_equal_card_order() {
        let mut cards: Vec<PileCard> = vec![
            ("CARD.A_PLUS", 0), ("CARD.A", 2), ("CARD.B", 0), ("CARD.A", 1), ("CARD.A", 1),
        ].into_iter().enumerate().map(|(i, (id, cost))| {
            let row = json!({"entity_type":"card", "content_id":id, "cost":cost});
            (i, row.as_object().unwrap().clone(), &[][..])
        }).collect();
        let mut reference = cards.clone();
        reference.sort_by_cached_key(|(_, face, stats)| pile_sort_key(face, stats));
        order_pile(&mut cards);
        assert_eq!(cards, reference);
    }
}
