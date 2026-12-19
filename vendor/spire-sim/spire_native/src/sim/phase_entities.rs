use crate::sim::catalogs;
use crate::sim::public_cards::{describe, CombatPilesSnapshot, SELECTION_FIELDS};
use crate::sim::public_items::{offered as offered_items, opaque};
use crate::sim::training_actions::ActionIndex;
use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet};

fn row(kind: &str, reference: String, content: &str) -> Map<String, Value> {
    let mut m = Map::new();
    m.insert("entity_type".into(), json!(kind));
    m.insert("ref".into(), json!(reference));
    m.insert("content_id".into(), json!(content));
    m.insert("semantic_program".into(), opaque(content));
    m
}

pub(crate) fn offered_face(card: &Value, zone: &str, reference: String) -> Result<Map<String, Value>, String> {
    let mut face = if card.get("level").is_some() {
        describe(card)?.0
    } else {
        let cid = card["id"].as_str().ok_or("Missing card id")?;
        let upg = usize::from(card["upgraded"].as_bool().unwrap_or(false));
        catalogs()
            .cards
            .get(cid)
            .ok_or_else(|| format!("Unknown card {cid}"))?[upg]
            .face
            .clone()
    };
    face.insert("ref".into(), json!(reference));
    face.insert("zone".into(), json!(zone));
    face.insert("owner_ref".into(), json!("player"));
    Ok(face)
}

fn reward_face(card: &Value, reference: String, enchants: &[Value]) -> Result<Map<String, Value>, String> {
    let mut entity = offered_face(card, "reward", reference)?;
    if enchants.is_empty() {
        return Ok(entity);
    }
    if enchants.len() != 1 {
        return Err("Multiple reward-card enchantments".into());
    }
    let arr = enchants[0].as_array().ok_or("Invalid enchant entry")?;
    let key = arr[0].as_str().unwrap_or("");
    entity.insert("enchantment".into(), arr[0].clone());
    entity.insert("enchantment_amount".into(), arr[1].clone());
    entity.insert("enchantment_status".into(), json!("Normal"));
    if matches!(key, "ENCHANTMENT.GLAM" | "ENCHANTMENT.SPIRAL") {
        let cur = entity
            .get("replay_count")
            .and_then(|v| v.as_i64())
            .unwrap_or(0);
        entity.insert("replay_count".into(), json!(cur + 1));
    }
    Ok(entity)
}

fn camel_to_upper_snake(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 6);
    let chars: Vec<char> = s.chars().collect();
    for (i, &c) in chars.iter().enumerate() {
        if i > 0 && c.is_ascii_uppercase() && (chars[i - 1].is_ascii_lowercase() || chars[i - 1].is_ascii_digit()) {
            out.push('_');
        }
        out.push(c.to_ascii_uppercase());
    }
    out
}

/// Exact decimal addition matching Python `float(Decimal(a) + Decimal(b))` for event override pairs.
fn decimal_add_str(a: &str, b: &str) -> f64 {
    fn parse_scaled(s: &str) -> (i128, i32) {
        let s = s.trim();
        let (mantissa, exp): (&str, i32) = if let Some((m, e)) = s.split_once(['e', 'E']) {
            (m, e.parse().unwrap_or(0))
        } else {
            (s, 0)
        };
        let neg = mantissa.starts_with('-');
        let clean = mantissa.trim_start_matches('-').trim_start_matches('+');
        let (digits, frac_len) = if let Some((i, f)) = clean.split_once('.') {
            (format!("{i}{f}"), f.len() as i32)
        } else {
            (clean.to_owned(), 0)
        };
        let v: i128 = digits.parse().unwrap_or(0);
        // value = (if neg {-v} else {v}) * 10^(exp - frac_len)
        (if neg { -v } else { v }, exp - frac_len)
    }
    let (va, ea) = parse_scaled(a);
    let (vb, eb) = parse_scaled(b);
    let e = ea.min(eb);
    let sum = va * 10i128.pow((ea - e) as u32) + vb * 10i128.pow((eb - e) as u32);
    if e >= 0 {
        return (sum * 10i128.pow(e as u32)) as f64;
    }
    let s = (-e) as u32;
    let neg = sum < 0;
    let abs = sum.unsigned_abs();
    let div = 10u128.pow(s);
    let int_p = abs / div;
    let frac_p = abs % div;
    let formatted = format!(
        "{}{}.{:0width$}",
        if neg { "-" } else { "" },
        int_p,
        frac_p,
        width = s as usize
    );
    formatted.parse::<f64>().unwrap_or(0.0)
}

fn event_rows(frame: &Value, facts: &Value) -> Result<Vec<Value>, String> {
    let cat = catalogs();
    let items = &cat.items;
    let options: Option<Vec<String>> = if let Some(ao) = frame.get("ancient_offers").and_then(|v| v.as_array()) {
        Some(ao.iter().filter_map(|v| v.as_str().map(str::to_owned)).collect())
    } else if let Some(neow) = frame.get("neow").and_then(|v| v.as_array()).filter(|a| !a.is_empty()) {
        Some(neow.iter().filter_map(|v| v.as_str().map(|s| format!("RELIC.{s}"))).collect())
    } else {
        None
    };
    let has_neow = frame.get("neow").and_then(|v| v.as_array()).is_some_and(|a| !a.is_empty());
    let event = if has_neow {
        "NEOW".to_owned()
    } else {
        camel_to_upper_snake(frame["event"].as_str().unwrap_or(""))
    };
    let details = facts.get("event").filter(|v| v.is_object());
    let empty_vec = Vec::new();
    let regular = details
        .and_then(|d| d.get("options"))
        .and_then(|v| v.as_array())
        .unwrap_or(&empty_vec);
    let stage = details
        .and_then(|d| d.get("page"))
        .and_then(|v| v.as_i64())
        .unwrap_or(0);

    let mut page = format!("{event}.pages.INITIAL");
    if stage > 0 && !regular.is_empty() {
        if let Some(k) = regular[0]["key"].as_str() {
            if let Some((prefix, _)) = k.split_once(".options.") {
                page = prefix.to_owned();
            }
        }
    }
    if stage != 0 && event == "SLIPPERY_BRIDGE" {
        let suffix = if stage <= 7 {
            (stage - 1).to_string()
        } else {
            "LOOP".to_owned()
        };
        page = format!("{event}.pages.HOLD_ON_{suffix}");
    } else if stage != 0 && event == "ENDLESS_CONVEYOR" {
        page = format!("{event}.pages.GRAB_SOMETHING_OFF_THE_BELT");
    } else if stage != 0 && event == "DOLL_ROOM" {
        page = format!("{event}.pages.TAKE_SOME_TIME");
    } else if stage == 1 && event == "ABYSSAL_BATHS" {
        page = format!("{event}.pages.IMMERSE");
    } else if stage != 0 && event == "TRIAL" {
        page = format!("{event}.trialFormat");
    } else if stage != 0 && event == "ABYSSAL_BATHS" {
        let mut damage = stage + 3;
        for o in regular {
            if let Some(vars) = o.get("vars").and_then(|v| v.as_array()) {
                if let Some(d) = vars.iter().find_map(|pair| {
                    let a = pair.as_array()?;
                    (a[0].as_str() == Some("Damage")).then(|| a[1].as_i64()).flatten()
                }) {
                    damage = d;
                    break;
                }
            }
        }
        let hp = frame["hp"].as_i64().unwrap_or(0);
        page = format!(
            "{event}.pages.{}",
            if hp <= damage - 2 {
                "DEATH_WARNING".to_owned()
            } else {
                format!("LINGER{}", (stage - 1).min(9))
            }
        );
    } else if stage != 0 && event == "COLOSSAL_FLOWER" {
        page = format!("{event}.pages.REACH_DEEPER_{stage}");
    }

    let event_id = format!("EVENT.{event}");
    let baselines = cat.event_baselines.get(&event_id);
    let mut rows = vec![json!({
        "ref": "current_event",
        "entity_type": "event",
        "content_id": event_id,
        "page_key": page
    })];
    let mut items_by_ref: HashMap<String, Vec<Value>> = HashMap::new();
    for item in offered_items(frame) {
        if let Some(owner) = item.get("owner_ref").and_then(|v| v.as_str()) {
            items_by_ref.entry(owner.to_owned()).or_default().push(item);
        }
    }

    let push_variables = |rows: &mut Vec<Value>, owner: &str, keys: &[String], vals: &[(String, Value)]| {
        let mut shown: HashSet<String> = HashSet::new();
        for template in keys {
            let Some(tmpl_vars) = cat.event_templates.get(template) else {
                continue;
            };
            for (k, v) in vals {
                if shown.contains(k) || !tmpl_vars.iter().any(|x| x == k) {
                    continue;
                }
                shown.insert(k.clone());
                if v.is_number() {
                    rows.push(json!({
                        "entity_type": "displayed_variable",
                        "owner_ref": owner,
                        "content_id": k,
                        "amount": v,
                        "known": true
                    }));
                } else if let Some(s) = v.as_str() {
                    let mut name = cat.event_names.get(s).cloned();
                    if name.is_none() && cat.event_name_values.iter().any(|x| x == s) {
                        name = Some(s.to_owned());
                    }
                    if name.is_none() && s.ends_with(".title") {
                        let stem = &s[..s.len() - 6];
                        let ids: Vec<&String> = cat
                            .event_name_values
                            .iter()
                            .filter(|cid| cid.split_once('.').map_or(cid.as_str(), |(_, b)| b) == stem)
                            .collect();
                        if ids.len() == 1 {
                            name = Some(ids[0].clone());
                        }
                    }
                    if let Some(nm) = name {
                        rows.push(json!({
                            "entity_type": "displayed_variable",
                            "owner_ref": owner,
                            "content_id": k,
                            "names": nm,
                            "known": true
                        }));
                    }
                }
            }
        }
    };

    // Preserve insertion-order dict semantics for `vals` (exact Python dict merge order!)
    fn set_val(vals: &mut Vec<(String, Value)>, k: String, v: Value) {
        if let Some(entry) = vals.iter_mut().find(|(key, _)| *key == k) {
            entry.1 = v;
        } else {
            vals.push((k, v));
        }
    }

    let mut position = 0usize;
    let legal = frame["legal"].as_array().map(|a| a.as_slice()).unwrap_or(&[]);
    for (i, action) in legal.iter().enumerate() {
        let Some(choice) = action.get("event").and_then(|v| v.as_u64()) else {
            continue;
        };
        let rf = format!("option:{i}");
        let mut vals: Vec<(String, Value)> = Vec::new();
        let (key, templates_used): (String, Vec<String>) = if let Some(opts) = &options {
            let relic = &opts[choice as usize];
            let entry = relic.strip_prefix("RELIC.").unwrap_or(relic);
            let k = format!("{event}.pages.INITIAL.options.{entry}");
            let ed = format!("{entry}.eventDescription");
            let desc = if cat.event_templates.contains_key(&ed) {
                ed
            } else {
                format!("{entry}.description")
            };
            let tmpls = vec![format!("{entry}.title"), desc];
            if let Some(item_face) = items.get(relic) {
                if let Some(stats) = item_face["stats"].as_object() {
                    if let Some(ord) = cat.item_stats_order.get(relic) {
                        for sk in ord {
                            if let Some(sv) = stats.get(sk) {
                                set_val(&mut vals, sk.clone(), sv.clone());
                            }
                        }
                    }
                    for (sk, sv) in stats {
                        set_val(&mut vals, sk.clone(), sv.clone());
                    }
                }
            }
            if let Some(rs) = cat.event_relic_strings.get(relic) {
                for (rk, rv) in rs {
                    set_val(&mut vals, rk.clone(), rv.clone());
                }
            }
            if let Some(bl) = baselines {
                for (bk, bv) in bl {
                    set_val(&mut vals, bk.clone(), bv.clone());
                }
            }
            if entry == "DUSTY_TOME" {
                if let Some(dc) = facts.get("dusty_card") {
                    set_val(&mut vals, "AncientCard".into(), dc.clone());
                }
            }
            if entry == "TOUCH_OF_OROBAS" {
                let repl = |r: &str| match r {
                    "BURNING_BLOOD" => Some("BLACK_BLOOD"),
                    "RING_OF_THE_SNAKE" => Some("RING_OF_THE_DRAKE"),
                    "DIVINE_RIGHT" => Some("DIVINE_DESTINY"),
                    "BOUND_PHYLACTERY" => Some("PHYLACTERY_UNBOUND"),
                    "CRACKED_CORE" => Some("INFUSED_CORE"),
                    "SONG_BOW" => Some("STORYTELLER"),
                    _ => None,
                };
                if let Some(relics) = frame["relics"].as_array() {
                    if let Some((orig, upg)) = relics.iter().find_map(|v| {
                        let s = v.as_str()?;
                        let u = repl(s.strip_prefix("RELIC.")?)?;
                        Some((s, u))
                    }) {
                        set_val(&mut vals, "StarterRelic".into(), json!(orig));
                        set_val(&mut vals, "UpgradedRelic".into(), json!(format!("RELIC.{upg}")));
                    }
                }
            }
            if entry == "ARCHAIC_TOOTH" {
                let repl = |c: &str| match c {
                    "BASH" => Some("BREAK"),
                    "NEUTRALIZE" => Some("SUPPRESS"),
                    "UNLEASH" => Some("PROTECTOR"),
                    "FALLING_STAR" => Some("METEOR_SHOWER"),
                    "DUALCAST" => Some("QUADCAST"),
                    "FOOLISH_SHOT" => Some("DIVINE_SHOT"),
                    _ => None,
                };
                if let Some(deck) = frame["deck"].as_array() {
                    if let Some((cid, upg)) = deck.iter().find_map(|c| {
                        if c["upgraded"].as_bool().unwrap_or(false) {
                            return None;
                        }
                        let id = c["id"].as_str()?;
                        let u = repl(id.strip_prefix("CARD.")?)?;
                        Some((id, u))
                    }) {
                        set_val(&mut vals, "StarterCard".into(), json!(cid));
                        set_val(&mut vals, "AncientCard".into(), json!(format!("CARD.{upg}")));
                    }
                }
            }
            (k, tmpls)
        } else {
            let o = &regular[position];
            position += 1;
            let mut k = o["key"].as_str().unwrap_or("").to_owned();
            let oid = o["id"].as_str().unwrap_or("");
            if stage != 0 && event == "SLIPPERY_BRIDGE" && oid == "hold_on" {
                k = format!(
                    "{page}.options.HOLD_ON_{}",
                    if stage < 7 {
                        stage.to_string()
                    } else {
                        "LOOP".to_owned()
                    }
                );
            } else if stage != 0 && event == "COLOSSAL_FLOWER" {
                if stage >= 2 {
                    k = format!(
                        "{page}.options.{}",
                        if oid == "extract" {
                            "EXTRACT_INSTEAD"
                        } else {
                            "POLLINOUS_CORE"
                        }
                    );
                } else {
                    k = format!(
                        "{page}.options.{}{}",
                        if oid == "extract" {
                            "EXTRACT_CURRENT_PRIZE_"
                        } else {
                            "REACH_DEEPER_"
                        },
                        stage + 1
                    );
                }
            } else if stage != 0 && event == "DOLL_ROOM" {
                let doll = match oid {
                    "doll_bingbong" => Some("BING_BONG"),
                    "doll_mr_struggles" => Some("MR_STRUGGLES"),
                    "doll_daughter" => Some("DAUGHTER_OF_THE_WIND"),
                    _ => None,
                };
                if let Some(d) = doll {
                    let target = format!("RELIC.{d}");
                    k = cat
                        .event_names
                        .iter()
                        .find_map(|(nm, cid)| (cid == &target).then(|| nm.clone()))
                        .unwrap_or_else(|| o["label"].as_str().unwrap_or("").to_owned());
                }
            }
            let mut tmpls = vec![format!("{k}.title"), format!("{k}.description")];
            if let Some(bl) = baselines {
                for (bk, bv) in bl {
                    set_val(&mut vals, bk.clone(), bv.clone());
                }
            }
            if let Some(ov) = o.get("vars").and_then(|v| v.as_array()) {
                for pair in ov {
                    if let Some(a) = pair.as_array() {
                        if let Some(vk) = a[0].as_str() {
                            set_val(&mut vals, vk.to_owned(), a[1].clone());
                        }
                    }
                }
            }
            if let Some(tv) = o.get("title_vars").and_then(|v| v.as_array()) {
                for pair in tv {
                    if let Some(a) = pair.as_array() {
                        if let Some(vk) = a[0].as_str() {
                            set_val(&mut vals, vk.to_owned(), a[1].clone());
                        }
                    }
                }
            }
            if event == "THE_FUTURE_OF_POTIONS" {
                vals.clear();
            }
            if event == "HUNGRY_FOR_MUSHROOMS" {
                if let Some(rid) = items_by_ref
                    .get(&rf)
                    .and_then(|v| v.first())
                    .and_then(|x| x["content_id"].as_str())
                {
                    let entry = rid.strip_prefix("RELIC.").unwrap_or(rid);
                    let ed = format!("{entry}.eventDescription");
                    let desc = if cat.event_templates.contains_key(&ed) {
                        ed
                    } else {
                        format!("{entry}.description")
                    };
                    tmpls = vec![format!("{entry}.title"), desc];
                    let prev = std::mem::take(&mut vals);
                    if let Some(item_face) = items.get(rid) {
                        if let Some(stats) = item_face["stats"].as_object() {
                            if let Some(ord) = cat.item_stats_order.get(rid) {
                                for sk in ord {
                                    if let Some(sv) = stats.get(sk) {
                                        set_val(&mut vals, sk.clone(), sv.clone());
                                    }
                                }
                            }
                            for (sk, sv) in stats {
                                set_val(&mut vals, sk.clone(), sv.clone());
                            }
                        }
                    }
                    for (pk, pv) in prev {
                        set_val(&mut vals, pk, pv);
                    }
                }
            }
            if let Some(ov) = details.and_then(|d| d.get("overrides")).and_then(|v| v.as_object()) {
                for (ok, ov_val) in ov {
                    let final_v = if let Some(pair) = ov_val.as_array() {
                        let a = pair[0]
                            .as_str()
                            .map(str::to_owned)
                            .unwrap_or_else(|| pair[0].to_string());
                        let b = pair[1]
                            .as_str()
                            .map(str::to_owned)
                            .unwrap_or_else(|| pair[1].to_string());
                        json!(decimal_add_str(&a, &b))
                    } else {
                        ov_val.clone()
                    };
                    set_val(&mut vals, ok.clone(), final_v);
                }
            }
            (k, tmpls)
        };
        if key.is_empty() {
            return Err(format!("No event presentation key for {event} page {stage}"));
        }
        let mut opt_row = row("event_option", rf.clone(), &key);
        opt_row.insert("enabled".into(), json!(true));
        rows.push(Value::Object(opt_row));
        if let Some(extra) = items_by_ref.get(&rf) {
            rows.extend(extra.iter().cloned());
        }
        push_variables(&mut rows, &rf, &templates_used, &vals);
    }
    Ok(rows)
}

pub struct PhaseEntities {
    pub entities: Vec<Value>,
    pub relations: Vec<Value>,
}

pub fn phase_entities(
    frame: &Value,
    bindings: &Value,
    combat_snapshot: &CombatPilesSnapshot,
    room_inputs: &Value,
    index: &ActionIndex,
) -> Result<PhaseEntities, String> {
    let phase = frame["phase"].as_str().unwrap_or("");
    let deck_len = frame["deck"].as_array().map_or(0, Vec::len);
    project(phase, deck_len, frame, bindings.get("selection"), combat_snapshot, room_inputs, index)
}

pub(super) fn project(
    phase: &str,
    deck_len: usize,
    frame: &Value,
    selection: Option<&Value>,
    combat_snapshot: &CombatPilesSnapshot,
    room_inputs: &Value,
    index: &ActionIndex,
) -> Result<PhaseEntities, String> {
    if matches!(phase, "map" | "combat" | "terminal") {
        return Ok(PhaseEntities {
            entities: Vec::new(),
            relations: Vec::new(),
        });
    }
    let mut entities = Vec::new();
    let mut relations = Vec::new();
    if phase == "card_select" {
        if let Some(sel) = selection.filter(|v| v.is_object()) {
            let mut options: HashMap<usize, &Value> = HashMap::new();
            if let Some(nc) = sel.get("new_cards").and_then(|v| v.as_array()) {
                for pair in nc {
                    if let Some(a) = pair.as_array() {
                        if let Some(i) = a[0].as_u64() {
                            options.insert(i as usize, &a[1]);
                        }
                    }
                }
            } else if let Some(insts) = sel.get("instances").and_then(|v| v.as_array()) {
                for (i, o) in insts.iter().enumerate() {
                    let uid = o["uid"].as_u64().unwrap_or(0);
                    if !combat_snapshot.uid_refs.contains_key(&uid) {
                        options.insert(i, o);
                    }
                }
            }
            if !options.is_empty() {
                let mut by_ref: HashMap<&str, &Value> = HashMap::new();
                for (opt_i, face) in options {
                    if let Some(r) = index.selection_by_option.get(&opt_i) {
                        by_ref.insert(r.as_str(), face);
                    }
                }
                let kind = sel.get("kind").and_then(|v| v.as_str()).unwrap_or("");
                let kd_counter = if kind == "MonsterCurseSelect" {
                    room_inputs["knowledge_demon_curse"].as_i64()
                } else {
                    None
                };
                if let Some(bank) = &index.selection_bank {
                    for r in bank {
                        if let Some(&src) = by_ref.get(r.as_str()) {
                            let mut face = offered_face(src, "selection", r.clone())?;
                            if kind == "AddGeneratedRetainedToHand" {
                                face.insert("retain".into(), json!(true));
                                let mut kws: Vec<String> = face["keywords"]
                                    .as_array()
                                    .map(|a| {
                                        a.iter()
                                            .filter_map(|x| x.as_str().map(str::to_owned))
                                            .collect()
                                    })
                                    .unwrap_or_default();
                                if !kws.iter().any(|k| k == "Retain") {
                                    kws.push("Retain".into());
                                    kws.sort();
                                    face.insert("keywords".into(), json!(kws));
                                }
                            }
                            if kind == "MonsterCurseSelect"
                                && face["content_id"].as_str() == Some("CARD.DISINTEGRATION")
                            {
                                if let Some(cnt) = kd_counter {
                                    if let Some(stats) = face.get_mut("stats").and_then(|v| v.as_object_mut()) {
                                        stats.insert("DisintegrationPower".into(), json!(6 + cnt));
                                    }
                                }
                            }
                            entities.push(Value::Object(face));
                        }
                    }
                }
            }
        }
        if frame["legal"]
            .as_array()
            .is_some_and(|arr| arr.iter().any(|a| a.as_str() == Some("sacrifice_card_reward")))
        {
            entities.push(Value::Object(row(
                "reward_alternative",
                "reward:alternative:SACRIFICE".into(),
                "SACRIFICE",
            )));
        }
    } else if phase == "card_reward" {
        let open = room_inputs.get("open_reward_cards").and_then(|v| v.as_array());
        for action in frame["legal"].as_array().unwrap() {
            if let Some(idx) = action.get("reward_card").and_then(|v| v.as_u64()) {
                let open = open.ok_or("Missing open_reward_cards")?;
                let face = &open[idx as usize];
                let enchants = face["enchants"].as_array().map(|a| a.as_slice()).unwrap_or(&[]);
                entities.push(Value::Object(reward_face(
                    face,
                    format!("card:{}", deck_len + idx as usize),
                    enchants,
                )?));
            } else if action.get("reward_card").is_some_and(Value::is_null) {
                entities.push(Value::Object(row(
                    "reward_alternative",
                    "reward:alternative:Skip".into(),
                    "Skip",
                )));
            } else if action.as_str() == Some("sacrifice_card_reward") {
                entities.push(Value::Object(row(
                    "reward_alternative",
                    "reward:alternative:SACRIFICE".into(),
                    "SACRIFICE",
                )));
            } else if action.as_str() == Some("take_relic") {
                let relic_id = room_inputs
                    .get("relic_reward")
                    .and_then(|v| v.as_str())
                    .unwrap_or("RelicReward");
                entities.push(Value::Object(row("reward", "reward:relic".into(), relic_id)));
            }
        }
    } else if phase == "bundle_select" {
        let bundles = room_inputs["bundles"].as_array().ok_or("Missing bundles")?;
        let cards_cat = &catalogs().cards;
        for action in frame["legal"].as_array().unwrap() {
            let Some(idx) = action.get("bundle").and_then(|v| v.as_u64()) else {
                continue;
            };
            let idx = idx as usize;
            let cids = bundles[idx].as_array().ok_or("Invalid bundle")?;
            let faces: Vec<Value> = cids
                .iter()
                .map(|cid| {
                    let tmpl = &cards_cat[cid.as_str().unwrap()][0].face;
                    let mut m = Map::new();
                    for &k in SELECTION_FIELDS {
                        if let Some(v) = tmpl.get(k) {
                            m.insert(k.into(), v.clone());
                        }
                    }
                    Value::Object(m)
                })
                .collect();
            let mut r = row("bundle", format!("bundle:{idx}"), "bundle");
            r.insert("cards".into(), Value::Array(faces));
            entities.push(Value::Object(r));
        }
    } else if phase == "crystal_sphere" {
        let s = &frame["sphere"];
        entities.push(json!({
            "entity_type": "event_state",
            "content_id": "CRYSTAL_SPHERE",
            "remaining_steps": s["remaining"]
        }));
        for name in ["Small", "Big"] {
            entities.push(json!({
                "ref": format!("tool:{name}"),
                "entity_type": "tool",
                "content_id": name
            }));
        }
        if let Some(cells) = s["cells"].as_array() {
            entities.extend(cells.iter().cloned());
        }
    } else if phase == "event" {
        entities = event_rows(frame, room_inputs)?;
    } else if matches!(phase, "shop" | "rewards" | "rest_site" | "treasure") {
        let items = offered_items(frame);
        let named: HashMap<String, Value> = items
            .into_iter()
            .filter_map(|r| {
                let rf = r.get("ref")?.as_str()?.to_owned();
                Some((rf, r))
            })
            .collect();
        let mut rewards: HashMap<i64, &Value> = HashMap::new();
        if let Some(arr) = frame.get("rewards").and_then(|v| v.as_array()) {
            for g in arr {
                if let Some(idx) = g["index"].as_i64() {
                    rewards.insert(idx, &g["content"]);
                }
            }
        }
        let mut used: HashSet<i64> = HashSet::new();
        let mut next_card = deck_len;
        let legal = frame["legal"].as_array().unwrap();
        for (i, action) in legal.iter().enumerate() {
            if action.as_str() == Some("buy_removal") {
                let rf = format!("shop:{i}");
                let mut r = row("shop_item", rf, "MerchantCardRemovalEntry");
                r.insert("price".into(), room_inputs["shop"][i.to_string()]["price"].clone());
                entities.push(Value::Object(r));
                continue;
            }
            let Some(obj) = action.as_object() else {
                continue;
            };
            if let Some(ri) = obj.get("rest").and_then(|v| v.as_u64()) {
                let opt = frame["rest_options"][ri as usize].as_str().unwrap_or("");
                entities.push(Value::Object(row("rest_option", format!("rest:{i}"), opt)));
            }
            if obj.contains_key("chest_relic") {
                let key = format!("treasure:{i}");
                if let Some(v) = named.get(&key) {
                    entities.push(v.clone());
                }
            }
            if let Some(alt) = obj.get("alternative").and_then(|v| v.as_str()) {
                let n = obj["reward"].as_i64().unwrap_or(0);
                let src = format!("reward:{n}");
                let rf = format!("{src}:alternative:{alt}");
                entities.push(Value::Object(row("reward_alternative", rf.clone(), alt)));
                relations.push(json!({"source": src, "target": rf, "role": "offers"}));
                continue;
            }
            if let Some(n) = obj.get("reward").and_then(|v| v.as_i64()) {
                if used.insert(n) {
                    let rf = format!("reward:{n}");
                    let group = rewards[&n];
                    if let Some(v) = named.get(&rf) {
                        entities.push(v.clone());
                    } else if let Some(gold) = group.get("gold") {
                        let mut r = row("reward", rf, "GoldReward");
                        r.insert("gold".into(), gold.clone());
                        entities.push(Value::Object(r));
                    } else if let Some(cards) = group.get("cards").and_then(|v| v.as_array()) {
                        entities.push(Value::Object(row("reward", rf.clone(), "CardReward")));
                        let ench_list = room_inputs["reward_enchants"]
                            .get(n.to_string())
                            .and_then(|v| v.as_array());
                        for (k, c) in cards.iter().enumerate() {
                            let cref = format!("card:{next_card}");
                            next_card += 1;
                            let ench = ench_list
                                .and_then(|el| el.get(k))
                                .and_then(|v| v.as_array())
                                .map(|a| a.as_slice())
                                .unwrap_or(&[]);
                            entities.push(Value::Object(reward_face(c, cref.clone(), ench)?));
                            relations.push(json!({"source": rf, "target": cref, "role": "offers"}));
                        }
                    } else if let Some(card) = group.get("special_card") {
                        // Taking a returned card selects the reward itself. Keep its face
                        // outside the ordinal space of individually selectable cards.
                        let cref = format!("{rf}:card");
                        entities.push(Value::Object(row(
                            "reward",
                            rf.clone(),
                            "SpecialCardReward",
                        )));
                        entities.push(Value::Object(offered_face(card, "reward", cref.clone())?));
                        relations.push(json!({"source": rf, "target": cref, "role": "offers"}));
                    } else if group.get("remove_cards").is_some() {
                        entities.push(Value::Object(row("reward", rf, "CardRemovalReward")));
                    } else {
                        return Err(format!("Unknown reward group {group}"));
                    }
                }
            }
            if obj.contains_key("buy_card")
                || obj.contains_key("buy_relic")
                || obj.contains_key("buy_potion")
            {
                let rf = format!("shop:{i}");
                let offer = &room_inputs["shop"][i.to_string()];
                let mut out = if let Some(v) = named.get(&rf) {
                    v.as_object().cloned().unwrap_or_default()
                } else {
                    row("shop_item", rf.clone(), obj["item"].as_str().unwrap_or(""))
                };
                out.insert("price".into(), offer["price"].clone());
                entities.push(Value::Object(out));
                if !offer["card"].is_null() {
                    let cref = format!("card:{next_card}");
                    next_card += 1;
                    entities.push(Value::Object(offered_face(&offer["card"], "shop", cref.clone())?));
                    relations.push(json!({"source": rf, "target": cref, "role": "offers"}));
                }
            }
        }
        if phase == "rewards" {
            if let Some(arr) = frame.get("rewards").and_then(|v| v.as_array()) {
                for g in arr {
                    if let Some(n) = g["index"].as_i64() {
                        if used.insert(n) {
                            if let Some(item) = g["content"].get("potion").and_then(|v| v.as_str()) {
                                entities.push(Value::Object(row("reward", format!("reward:{n}"), item)));
                            }
                        }
                    }
                }
            }
        }
    } else {
        return Err(format!("Unsupported decision-specific entity phase {phase}"));
    }

    Ok(PhaseEntities {
        entities,
        relations,
    })
}

#[cfg(test)]
mod reward_tests {
    use super::*;

    #[test]
    fn returned_cards_expose_their_faces_without_shifting_card_choices() {
        let frame = json!({
            "phase": "rewards",
            "deck": [{}],
            "legal": [{"reward": 2}, {"reward": 3}, {"reward": 4, "card": 0}],
            "rewards": [
                {"index": 2, "content": {"special_card": {"id":"CARD.BASH", "upgraded": true}}},
                {"index": 3, "content": {"special_card": {"id":"CARD.BASH", "upgraded": false}}},
                {"index": 4, "content": {"cards": [{"id":"CARD.STRIKE_IRONCLAD", "upgraded": false}]}}
            ]
        });
        let index = ActionIndex::from_projection(&frame, &Value::Null, None, None).unwrap();
        let rows = phase_entities(
            &frame,
            &Value::Null,
            &CombatPilesSnapshot::default(),
            &Value::Null,
            &index,
        )
        .unwrap();
        let face = |group: i64| {
            let owner = format!("reward:{group}");
            let edge = rows
                .relations
                .iter()
                .find(|e| e["role"] == "offers" && e["source"] == owner)
                .unwrap();
            rows.entities
                .iter()
                .find(|e| e["ref"] == edge["target"])
                .unwrap()
        };
        assert_eq!(face(2)["content_id"], "CARD.BASH");
        assert_eq!(face(2)["upgraded"], true);
        assert_eq!(face(3)["upgraded"], false);
        assert_ne!(face(2)["ref"], face(3)["ref"]);
        assert_eq!(face(4)["content_id"], "CARD.STRIKE_IRONCLAD");
        assert_eq!(face(4)["ref"], index.groups[&(4, 0)]);
    }
}
