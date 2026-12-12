use crate::enc::programs::Effect;
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::sync::Arc;

pub fn number(entity: &Map<String, Value>, name: &str) -> Option<f64> {
    if entity.get("known").and_then(|v| v.as_bool()) == Some(false)
        || entity
            .get("known_masks")
            .and_then(|m| m.get(name))
            .and_then(|v| v.as_bool())
            == Some(false)
        || entity
            .get("applicable_masks")
            .and_then(|m| m.get(name))
            .and_then(|v| v.as_bool())
            == Some(false)
    {
        return None;
    }
    let mut val = entity.get(name)?;
    if let Some(m) = val.as_object() {
        if m.get("known").and_then(|v| v.as_bool()) == Some(false)
            || m.get("applicable").and_then(|v| v.as_bool()) == Some(false)
        {
            return None;
        }
        val = m.get("value")?;
    }
    val.as_f64()
}

fn turn_power_progress(cid: &str) -> Option<(&'static [&'static str], Option<f64>)> {
    match cid {
        "POWER.JUGGLING_POWER" => Some((&["attacks_played_this_turn"], Some(3.0))),
        "POWER.NOSTALGIA_POWER" => {
            Some((&["attacks_played_this_turn", "skills_played_this_turn"], None))
        }
        "POWER.ECHO_FORM_POWER" => Some((&["play_series_this_turn"], None)),
        "POWER.PHANTOM_BLADES_POWER" => Some((&["shivs_finished_this_turn"], Some(1.0))),
        "POWER.LETHALITY_POWER" => Some((&["attacks_played_this_turn"], Some(1.0))),
        "POWER.SMOGGY_POWER" => Some((&["skills_played_this_turn"], Some(1.0))),
        "POWER.RINGING_POWER" => Some((&["cards_played_this_turn"], Some(1.0))),
        "POWER.ITERATION_POWER" => Some((&["status_cards_drawn_this_turn"], Some(1.0))),
        "POWER.CHAINS_OF_BINDING_POWER" => Some((&["cards_bound_this_turn"], None)),
        "POWER.UNMOVABLE_POWER" => Some((&["card_block_gains_this_turn"], None)),
        "POWER.PALE_BLUE_DOT_POWER" => Some((&["cards_finished_this_turn"], Some(5.0))),
        _ => None,
    }
}

fn f64_to_json_num(v: f64) -> Value {
    if v.fract() == 0.0 && v >= (i64::MIN as f64) && v <= (i64::MAX as f64) {
        json!(v as i64)
    } else {
        json!(v)
    }
}

fn counter_progress(entity: &mut Map<String, Value>, player: Option<&Map<String, Value>>) {
    let cid = entity
        .get("content_id")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_owned();
    if let (Some((keys, fixed_thresh)), Some(pl)) = (turn_power_progress(&cid), player) {
        if entity.get("owner_ref").and_then(|v| v.as_str())
            == pl.get("ref").and_then(|v| v.as_str())
        {
            let mut sum = 0.0f64;
            let mut all_ok = true;
            for &k in keys {
                if let Some(v) = number(pl, k) {
                    sum += v;
                } else {
                    all_ok = false;
                    break;
                }
            }
            let thresh = fixed_thresh.or_else(|| number(entity, "stacks"));
            if all_ok {
                entity.insert("count".into(), f64_to_json_num(sum));
            } else {
                entity.insert("count".into(), json!({"known": false}));
            }
            if let (true, Some(t)) = (all_ok, thresh) {
                entity.insert("remaining".into(), f64_to_json_num((t - sum).max(0.0)));
            } else {
                entity.insert("remaining".into(), json!({"known": false}));
            }
            return;
        }
    }
    if cid == "POWER.FERAL_POWER" {
        match number(entity, "counter") {
            Some(rem) => {
                entity.insert("remaining".into(), f64_to_json_num(rem));
            }
            None => {
                entity.insert("remaining".into(), json!({"known": false}));
            }
        }
    } else if cid == "RELIC.METRONOME"
        && player.and_then(|pl| number(pl, "round")).is_some()
    {
        let thresh = entity
            .get("stats")
            .and_then(|v| v.as_object())
            .and_then(|s| number(s, "OrbCount"));
        let prog = number(entity, "counter");
        if entity.get("counter_visible").and_then(|v| v.as_bool()) == Some(false) {
            entity.insert("remaining".into(), json!(0));
        } else if let (Some(t), Some(p)) = (thresh, prog) {
            entity.insert("remaining".into(), f64_to_json_num((t - p).max(0.0)));
        } else {
            entity.insert("remaining".into(), json!({"known": false}));
        }
    }
}

fn is_skip_comp_key(k: &str) -> bool {
    matches!(
        k,
        "semantic_program" | "program" | "known_masks" | "applicable_masks"
    ) || k.ends_with("_refs")
}

fn extract_components(
    container: &mut Map<String, Value>,
    owner_ref: &mut Option<String>,
    entity_index: usize,
    additions: &mut Vec<Map<String, Value>>,
    added_effects: &mut Vec<Arc<Effect>>,
    empty: &Arc<Effect>,
    prefix: &str,
) {
    let mut to_modify: Vec<(String, bool)> = Vec::new();
    for (k, v) in container.iter() {
        if is_skip_comp_key(k) {
            continue;
        }
        match v {
            Value::Object(m) => {
                if !m.contains_key("value")
                    && m.get("known").and_then(|x| x.as_bool()) != Some(false)
                {
                    to_modify.push((k.clone(), true));
                }
            }
            Value::Array(arr) if !arr.is_empty() => {
                if arr.iter().any(|x| x.is_object()) {
                    to_modify.push((k.clone(), false));
                }
            }
            _ => {}
        }
    }
    for (key, is_dict) in to_modify {
        let path = if prefix.is_empty() {
            key.clone()
        } else {
            format!("{prefix}.{key}")
        };
        if is_dict {
            if let Some(Value::Object(sub)) = container.get_mut(&key) {
                extract_components(
                    sub,
                    owner_ref,
                    entity_index,
                    additions,
                    added_effects,
                    empty,
                    &path,
                );
            }
        } else if let Some(Value::Array(arr)) = container.remove(&key) {
            let mut scalars = Vec::new();
            let mut dicts = Vec::new();
            for item in arr {
                if let Value::Object(m) = item {
                    dicts.push(m);
                } else {
                    scalars.push(item);
                }
            }
            if !scalars.is_empty() {
                container.insert(key.clone(), Value::Array(scalars));
            }
            let owner = owner_ref
                .get_or_insert_with(|| format!("encoding-owner:{entity_index}"))
                .clone();
            for mut child in dicts {
                if let Some(et) = child.remove("entity_type") {
                    child.insert("component_type".into(), et);
                }
                child.insert("entity_type".into(), json!("entity_component"));
                child.insert("component_kind".into(), json!(path));
                child.insert("owner_ref".into(), json!(owner));
                child.insert("ref".into(), json!(format!("encoding-child:{}", additions.len())));
                let mut child_owner = Some(owner.clone());
                let idx = additions.len();
                additions.push(Map::new());
                added_effects.push(Arc::clone(empty));
                extract_components(
                    &mut child,
                    &mut child_owner,
                    entity_index,
                    additions,
                    added_effects,
                    empty,
                    &path,
                );
                additions[idx] = child;
            }
        }
    }
}

pub fn enrich(
    mut entities: Vec<Map<String, Value>>,
    mut effects: Vec<Arc<Effect>>,
    aliases: &HashMap<String, usize>,
    single_stack: bool,
    complex_summaries: usize,
    empty: &Arc<Effect>,
) -> (Vec<Map<String, Value>>, Vec<Arc<Effect>>) {
    let mut zone_counts: HashMap<String, f64> = HashMap::new();
    for e in &entities {
        if e.get("entity_type").and_then(|v| v.as_str()) == Some("card") {
            if let Some(z) = e.get("zone").and_then(|v| v.as_str()) {
                let c = number(e, "copies").unwrap_or(1.0);
                *zone_counts.entry(z.to_owned()).or_insert(0.0) += c;
            }
        }
    }
    let player_indices: Vec<usize> = entities
        .iter()
        .enumerate()
        .filter(|(_, e)| e.get("entity_type").and_then(|v| v.as_str()) == Some("player"))
        .map(|(i, _)| i)
        .collect();
    let player_snap: Option<Map<String, Value>> = if player_indices.len() == 1 {
        Some(entities[player_indices[0]].clone())
    } else {
        None
    };

    // Snapshot immutable lookup by ref (mirrors Python `by_ref` before loop mutations on other entities,
    // note Python's `by_ref` points to dicts in `entities` which only mutate hp_ratio/etc., not cost/price/energy/gold)
    let mut ref_to_idx: HashMap<String, usize> = aliases.clone();
    for (i, e) in entities.iter().enumerate() {
        if let Some(rf) = e.get("ref").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
            ref_to_idx.insert(rf.to_owned(), i);
        }
    }

    // Snapshot minimal card/item fields needed for action energy_margin / gold_margin
    let card_info: HashMap<usize, (Option<f64>, bool)> = entities
        .iter()
        .enumerate()
        .filter(|(_, e)| e.get("entity_type").and_then(|v| v.as_str()) == Some("card"))
        .map(|(i, e)| {
            let cost = number(e, "cost");
            let x_cost = e.get("x_cost").and_then(|v| v.as_bool()).unwrap_or(false);
            (i, (cost, x_cost))
        })
        .collect();
    let item_price: HashMap<usize, f64> = entities
        .iter()
        .enumerate()
        .filter_map(|(i, e)| Some((i, number(e, "price")?)))
        .collect();

    let player_energy = player_snap.as_ref().and_then(|p| number(p, "energy"));
    let player_gold = player_snap.as_ref().and_then(|p| number(p, "gold"));
    let player_ref = player_snap
        .as_ref()
        .and_then(|p| p.get("ref"))
        .and_then(|v| v.as_str())
        .map(str::to_owned);

    let mut additions: Vec<Map<String, Value>> = Vec::new();
    let mut added_effects: Vec<Arc<Effect>> = Vec::new();

    for i in 0..entities.len() {
        let e = &mut entities[i];
        let hp = number(e, "hp");
        let maximum = number(e, "max_hp");
        if e.contains_key("hp") || e.contains_key("max_hp") {
            if let (Some(h), Some(m)) = (hp, maximum) {
                if m > 0.0 {
                    e.insert("hp_ratio".into(), json!(h / m));
                    e.insert("missing_hp".into(), f64_to_json_num(m - h));
                } else {
                    e.insert("hp_ratio".into(), json!({"known": false}));
                    e.insert("missing_hp".into(), json!({"known": false}));
                }
            } else {
                e.insert("hp_ratio".into(), json!({"known": false}));
                e.insert("missing_hp".into(), json!({"known": false}));
            }
        }
        let etype = e
            .get("entity_type")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_owned();
        if etype == "pile_summary" && !e.contains_key("pile_count") {
            let z = e.get("zone").and_then(|v| v.as_str()).unwrap_or("");
            let cnt = zone_counts.get(z).copied().unwrap_or(0.0);
            e.insert("pile_count".into(), f64_to_json_num(cnt));
        }
        if etype == "power" || etype == "relic" {
            counter_progress(e, player_snap.as_ref());
        }
        if single_stack
            && e.get("content_id").and_then(|v| v.as_str()) == Some("RELIC.WINGED_BOOTS")
        {
            let rem = if e.get("counter_visible").and_then(|v| v.as_bool()) == Some(false) {
                json!(0)
            } else {
                number(e, "counter")
                    .map(f64_to_json_num)
                    .unwrap_or(Value::Null)
            };
            e.insert("remaining".into(), rem);
        }
        if etype == "action" {
            let mut target_indices: Vec<usize> = Vec::new();
            for role in ["source", "target", "option"] {
                let one = format!("{role}_ref");
                let many = format!("{role}_refs");
                if let Some(r) = e.get(&one).and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
                    if let Some(&ti) = ref_to_idx.get(r) {
                        target_indices.push(ti);
                    }
                } else if let Some(arr) = e.get(&many).and_then(|v| v.as_array()) {
                    for rv in arr {
                        if let Some(r) = rv.as_str() {
                            if let Some(&ti) = ref_to_idx.get(r) {
                                target_indices.push(ti);
                            }
                        }
                    }
                }
            }
            let card_match = target_indices
                .iter()
                .find_map(|ti| card_info.get(ti).copied());
            let energy_margin = match (card_match, player_energy) {
                (Some((Some(cost), false)), Some(en)) if cost >= 0.0 => f64_to_json_num(en - cost),
                _ => json!({"known": false}),
            };
            e.insert("energy_margin".into(), energy_margin);

            let price_match = target_indices
                .iter()
                .find_map(|ti| item_price.get(ti).copied());
            let gold_margin = match (price_match, player_gold) {
                (Some(price), Some(gold)) => f64_to_json_num(gold - price),
                _ => json!({"known": false}),
            };
            e.insert("gold_margin".into(), gold_margin);
        }

        let mut owner_ref = e
            .get("ref")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        extract_components(
            e,
            &mut owner_ref,
            i,
            &mut additions,
            &mut added_effects,
            empty,
            "",
        );
        if let Some(ref o) = owner_ref {
            if !e.contains_key("ref") {
                e.insert("ref".into(), json!(o));
            }
        }

        if single_stack && etype == "map_node" && !effects[i].is_empty_sentinel() {
            let prog = std::mem::replace(&mut effects[i], Arc::clone(empty));
            let node_ref = e["ref"].as_str().unwrap_or("").to_owned();
            for slot in 0..complex_summaries {
                let mut rs = Map::new();
                rs.insert("entity_type".into(), json!("route_summary"));
                rs.insert("owner_ref".into(), json!(node_ref));
                rs.insert("ref".into(), json!(format!("encoding-route:{i}:{slot}")));
                rs.insert("route_slot".into(), json!(slot + 1));
                let srcs: Vec<Value> = player_ref.iter().map(|s| json!(s)).collect();
                rs.insert("source_refs".into(), Value::Array(srcs));
                additions.push(rs);
                added_effects.push(Arc::clone(&prog));
            }
        }
    }

    for item in &mut entities {
        item.remove("intent_history");
        item.remove("history_from_start");
        item.remove("intent_origin_slot");
        item.remove("replaced_intent");
    }
    entities.extend(additions);
    effects.extend(added_effects);
    (entities, effects)
}
