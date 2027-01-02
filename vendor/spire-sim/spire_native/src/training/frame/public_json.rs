//! Public state JSON bridge (`encode_public_json`) for `tools/sts2-bridge` / `autospire play`.
//!
//! Reuses the exact same `SectionGroups`, count-folding, owner/bundle emission, attachment,
//! and candidate encoding kernel as `frame::encode_after`.

use super::cache::{Record, Refs};
use super::{number, section, Entity, Frame, PinnedRefCollector, SectionGroups};
use crate::sim::engine::classify_scene_kind;
use crate::sim::training_actions::{Candidate, CandidateConsequence, PlayCardConsequence};
use crate::training::{rows::Rows, Vocabulary};
use serde_json::Value;
use std::collections::HashSet;

fn validate_public_candidate(
    i: usize,
    cand: &Candidate,
    coord: Option<(i64, i64)>,
    refs: &Refs<'_>,
    records: &[Record<'_>],
) -> Result<(), String> {
    let verb = cand.verb.as_str();
    let is_control = matches!(
        verb,
        "END_TURN"
            | "FINISH_SELECTION"
            | "CANCEL"
            | "OPEN_CHEST"
            | "LEAVE_REWARDS"
            | "LEAVE_ROOM"
    );
    if is_control {
        if cand.target.is_some() {
            return Err(format!("Candidate {i}: {verb} does not accept a target"));
        }
        return Ok(());
    }

    let Some(src_ref) = cand.source.as_deref() else {
        return Ok(());
    };
    let src_row = refs
        .resolve(src_ref)
        .map_err(|err| format!("Candidate {i}: {err}"))?;
    let src_entity = refs
        .entity_ref(records, src_row as usize)
        .ok_or_else(|| format!("Candidate {i}: Missing source entity for {src_ref}"))?;
    let src_type = src_entity
        .get("entity_type")
        .and_then(Value::as_str)
        .unwrap_or("");

    let tgt_info = match cand.target.as_deref() {
        Some(tgt_ref) => {
            let tgt_row = refs
                .resolve(tgt_ref)
                .map_err(|err| format!("Candidate {i}: {err}"))?;
            let tgt_entity = refs
                .entity_ref(records, tgt_row as usize)
                .ok_or_else(|| format!("Candidate {i}: Missing target entity for {tgt_ref}"))?;
            let tgt_type = tgt_entity
                .get("entity_type")
                .and_then(Value::as_str)
                .unwrap_or("");
            Some((tgt_ref, tgt_type))
        }
        None => None,
    };

    match verb {
        "PLAY_CARD" => {
            if src_type != "card" {
                return Err(format!(
                    "Candidate {i}: PLAY_CARD source {src_ref} must have entity_type 'card', got '{src_type}'"
                ));
            }
            let zone = src_entity
                .get("zone")
                .and_then(Value::as_str)
                .unwrap_or("");
            if zone != "hand" {
                return Err(format!(
                    "Candidate {i}: PLAY_CARD source {src_ref} must be in zone 'hand', got '{zone}'"
                ));
            }
            match refs.target_type(records, src_row as usize) {
                Some("AnyEnemy") => match tgt_info {
                    Some((_, "enemy")) => {}
                    Some((tr, tt)) => {
                        return Err(format!(
                            "Candidate {i}: PLAY_CARD with target_type AnyEnemy requires enemy target, got {tr} ('{tt}')"
                        ));
                    }
                    None => {
                        return Err(format!(
                            "Candidate {i}: PLAY_CARD requires one enemy target"
                        ));
                    }
                },
                Some("Osty") => match tgt_info {
                    Some((_, "summon")) => {}
                    Some((tr, tt)) => {
                        return Err(format!(
                            "Candidate {i}: PLAY_CARD with target_type Osty requires summon target, got {tr} ('{tt}')"
                        ));
                    }
                    None => {
                        return Err(format!(
                            "Candidate {i}: PLAY_CARD requires a target for Osty"
                        ));
                    }
                },
                Some("AnyAlly") => match tgt_info {
                    Some((_, "player" | "summon")) => {}
                    Some((tr, tt)) => {
                        return Err(format!(
                            "Candidate {i}: PLAY_CARD with target_type AnyAlly requires player or summon target, got {tr} ('{tt}')"
                        ));
                    }
                    None => {
                        return Err(format!(
                            "Candidate {i}: PLAY_CARD requires a target for AnyAlly"
                        ));
                    }
                },
                Some("AnyPlayer") => match tgt_info {
                    Some((_, "player")) => {}
                    Some((tr, tt)) => {
                        return Err(format!(
                            "Candidate {i}: PLAY_CARD with target_type AnyPlayer requires player target, got {tr} ('{tt}')"
                        ));
                    }
                    None => {
                        return Err(format!(
                            "Candidate {i}: PLAY_CARD requires a target for AnyPlayer"
                        ));
                    }
                },
                Some("Self") => {
                    if let Some((tr, tt)) = tgt_info {
                        if tt != "player" {
                            return Err(format!(
                                "Candidate {i}: PLAY_CARD with target_type Self only allows player target, got {tr} ('{tt}')"
                            ));
                        }
                    }
                }
                other => {
                    if let Some((tr, tt)) = tgt_info {
                        return Err(format!(
                            "Candidate {i}: PLAY_CARD with target_type {:?} does not accept target {tr} ('{tt}')",
                            other.unwrap_or("None")
                        ));
                    }
                }
            }
        }
        "USE_POTION" => {
            if src_type != "potion" {
                return Err(format!(
                    "Candidate {i}: USE_POTION source {src_ref} must have entity_type 'potion', got '{src_type}'"
                ));
            }
            match refs.target_type(records, src_row as usize) {
                Some("AnyEnemy") => match tgt_info {
                    Some((_, "enemy")) => {}
                    Some((tr, tt)) => {
                        return Err(format!(
                            "Candidate {i}: USE_POTION with target_type AnyEnemy requires enemy target, got {tr} ('{tt}')"
                        ));
                    }
                    None => {
                        return Err(format!(
                            "Candidate {i}: USE_POTION requires one enemy target"
                        ));
                    }
                },
                Some("AnyAlly") => {
                    if let Some((tr, tt)) = tgt_info {
                        if !matches!(tt, "player" | "summon") {
                            return Err(format!(
                                "Candidate {i}: USE_POTION with target_type AnyAlly requires player or summon target, got {tr} ('{tt}')"
                            ));
                        }
                    }
                }
                Some("AnyPlayer" | "Self") => {
                    if let Some((tr, tt)) = tgt_info {
                        if tt != "player" {
                            return Err(format!(
                                "Candidate {i}: USE_POTION with self/player target_type requires player target, got {tr} ('{tt}')"
                            ));
                        }
                    }
                }
                other => {
                    if let Some((tr, tt)) = tgt_info {
                        return Err(format!(
                            "Candidate {i}: USE_POTION with target_type {:?} does not accept target {tr} ('{tt}')",
                            other.unwrap_or("None")
                        ));
                    }
                }
            }
        }
        "DISCARD_POTION" => {
            if src_type != "potion" {
                return Err(format!(
                    "Candidate {i}: DISCARD_POTION source {src_ref} must have entity_type 'potion', got '{src_type}'"
                ));
            }
            if tgt_info.is_some() {
                return Err(format!(
                    "Candidate {i}: DISCARD_POTION does not accept a target"
                ));
            }
        }
        "MOVE_TO_NODE" => {
            if src_type != "map_node" {
                return Err(format!(
                    "Candidate {i}: MOVE_TO_NODE source {src_ref} must have entity_type 'map_node', got '{src_type}'"
                ));
            }
            if tgt_info.is_some() {
                return Err(format!(
                    "Candidate {i}: MOVE_TO_NODE does not accept a target"
                ));
            }
            if let Some((col, row)) = coord {
                let node_col = src_entity.get("col").and_then(Value::as_i64);
                let node_floor = src_entity.get("floor").and_then(Value::as_i64);
                if node_col != Some(col) || node_floor != Some(row) {
                    return Err(format!(
                        "Candidate {i}: coord [{col}, {row}] mismatches map_node ({node_col:?}, {node_floor:?})"
                    ));
                }
            }
        }
        "CHOOSE_EVENT_OPTION" => {
            if src_type != "event_option" {
                return Err(format!(
                    "Candidate {i}: CHOOSE_EVENT_OPTION source {src_ref} must have entity_type 'event_option', got '{src_type}'"
                ));
            }
            if tgt_info.is_some() {
                return Err(format!(
                    "Candidate {i}: CHOOSE_EVENT_OPTION does not accept a target"
                ));
            }
        }
        "CHOOSE_REST_OPTION" => {
            if src_type != "rest_option" {
                return Err(format!(
                    "Candidate {i}: CHOOSE_REST_OPTION source {src_ref} must have entity_type 'rest_option', got '{src_type}'"
                ));
            }
            if tgt_info.is_some() {
                return Err(format!(
                    "Candidate {i}: CHOOSE_REST_OPTION does not accept a target"
                ));
            }
        }
        "BUY_ITEM" => {
            if src_type != "shop_item" {
                return Err(format!(
                    "Candidate {i}: BUY_ITEM source {src_ref} must have entity_type 'shop_item', got '{src_type}'"
                ));
            }
            if tgt_info.is_some() {
                return Err(format!("Candidate {i}: BUY_ITEM does not accept a target"));
            }
        }
        "TAKE_CARD_REWARD" => {
            if src_type != "card" {
                return Err(format!(
                    "Candidate {i}: TAKE_CARD_REWARD source {src_ref} must have entity_type 'card', got '{src_type}'"
                ));
            }
            if tgt_info.is_some() {
                return Err(format!(
                    "Candidate {i}: TAKE_CARD_REWARD does not accept a target"
                ));
            }
        }
        "TAKE_REWARD" | "CHOOSE_REWARD_ALTERNATIVE" => {
            if src_type != "reward"
                && !(verb == "CHOOSE_REWARD_ALTERNATIVE" && src_type == "reward_alternative")
            {
                return Err(format!(
                    "Candidate {i}: {verb} source {src_ref} must have entity_type 'reward', got '{src_type}'"
                ));
            }
            if tgt_info.is_some() {
                return Err(format!("Candidate {i}: {verb} does not accept a target"));
            }
        }
        "SELECT_ENTITY" | "TOGGLE_ENTITY" => {
            if !matches!(
                src_type,
                "card"
                    | "relic"
                    | "potion"
                    | "reward"
                    | "event_option"
                    | "rest_option"
                    | "shop_item"
                    | "bundle"
            ) {
                return Err(format!(
                    "Candidate {i}: {verb} source {src_ref} has invalid entity_type '{src_type}'"
                ));
            }
            if tgt_info.is_some() {
                return Err(format!("Candidate {i}: {verb} does not accept a target"));
            }
        }
        _ => {}
    }
    Ok(())
}

fn parse_rels<'a>(
    raw: Option<&'a Value>,
    field: &str,
    dst_vec: &mut Vec<(&'a str, &'a str, &'a str, Option<i32>)>,
) -> Result<(), String> {
    let Some(val) = raw else { return Ok(()) };
    if val.is_null() {
        return Ok(());
    }
    let arr = val
        .as_array()
        .ok_or_else(|| format!("Public state '{field}' must be a JSON array"))?;
    for (idx, item) in arr.iter().enumerate() {
        let tuple = item
            .as_array()
            .ok_or_else(|| format!("{field}[{idx}] must be a JSON array"))?;
        if tuple.len() < 3 || tuple.len() > 4 {
            return Err(format!("{field}[{idx}] must have 3 or 4 elements"));
        }
        let src = tuple[0]
            .as_str()
            .ok_or_else(|| format!("{field}[{idx}][0] must be a string"))?;
        let dst = tuple[1]
            .as_str()
            .ok_or_else(|| format!("{field}[{idx}][1] must be a string"))?;
        let role = tuple[2]
            .as_str()
            .ok_or_else(|| format!("{field}[{idx}][2] must be a string"))?;
        let pos = if tuple.len() == 4 && !tuple[3].is_null() {
            let p = tuple[3]
                .as_i64()
                .and_then(|n| i32::try_from(n).ok())
                .ok_or_else(|| format!("{field}[{idx}][3] must be an i32"))?;
            Some(p)
        } else {
            None
        };
        dst_vec.push((src, dst, role, pos));
    }
    Ok(())
}

/// Encode a canonical public state JSON payload (from `tools/sts2-bridge`) using the exact same
/// section layout, combat marker, count folding, effect attachment, and strict candidate/reference
/// resolution as training frames (`encode_after`).
pub(crate) fn encode_public_json(payload_json: &str, v: &Vocabulary) -> Result<Frame, String> {
    let root: Value = serde_json::from_str(payload_json)
        .map_err(|e| format!("Invalid public state JSON: {e}"))?;
    let obj = root
        .as_object()
        .ok_or_else(|| "Public state payload must be a JSON object".to_string())?;

    let terminal = obj
        .get("terminal")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let victory = obj.get("victory").and_then(Value::as_bool);
    let raw_candidates = match obj.get("candidates") {
        None | Some(Value::Null) => &[][..],
        Some(Value::Array(arr)) => arr.as_slice(),
        Some(_) => return Err("Public state 'candidates' must be a JSON array".into()),
    };

    let mut out = Frame {
        player_hp_fraction: -1.0,
        ..Frame::default()
    };
    if terminal || victory.is_some() {
        if !raw_candidates.is_empty() {
            return Err("Terminal with legal candidates".into());
        }
        out.outcome = if victory == Some(true) { 1 } else { 2 };
        out.cleared_act3_first_boss = obj
            .get("cleared_act3_first_boss")
            .and_then(Value::as_bool)
            .unwrap_or(victory == Some(true));
        return Ok(out);
    }
    if raw_candidates.is_empty() {
        return Err("Empty legal domain at a decision".into());
    }

    // Parse candidates strictly (canonical uppercase verbs and canonical source_ref/target_ref).
    let mut candidates: Vec<(Candidate, Option<(i64, i64)>)> =
        Vec::with_capacity(raw_candidates.len());
    for (idx, cand) in raw_candidates.iter().enumerate() {
        let cm = cand
            .as_object()
            .ok_or_else(|| format!("Candidate {idx}: must be a JSON object"))?;
        let verb = cm
            .get("kind")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("Candidate {idx}: missing string 'kind'"))?;
        let source = match cm.get("source_ref") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) if !s.is_empty() => Some(s.clone()),
            Some(_) => return Err(format!("Candidate {idx}: invalid 'source_ref'")),
        };
        let target = match cm.get("target_ref") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) if !s.is_empty() => Some(s.clone()),
            Some(_) => return Err(format!("Candidate {idx}: invalid 'target_ref'")),
        };
        let previews = match cm.get("previews") {
            None | Some(Value::Null) => None,
            Some(Value::Array(arr)) => Some(arr.clone()),
            Some(_) => return Err(format!("Candidate {idx}: invalid 'previews'")),
        };
        let coord = match cm.get("coord") {
            None | Some(Value::Null) => None,
            Some(Value::Array(arr)) if arr.len() == 2 => {
                let c = arr[0]
                    .as_i64()
                    .ok_or_else(|| format!("Candidate {idx}: invalid coord[0]"))?;
                let r = arr[1]
                    .as_i64()
                    .ok_or_else(|| format!("Candidate {idx}: invalid coord[1]"))?;
                Some((c, r))
            }
            Some(_) => return Err(format!("Candidate {idx}: invalid 'coord'")),
        };
        // Derive approximate dense scalar consequence from public previews on live-bridge JSON
        // so `autospire play` shares the exact V8 [K, 15] scalar ActionHead interface.
        let consequence = if verb == "PLAY_CARD" {
            let mut dmg = 0i32;
            if let Some(ref arr) = previews {
                for p in arr {
                    if let Some(td) = p.get("total_damage").and_then(Value::as_i64) {
                        dmg += td as i32;
                    } else if let Some(d) = p.get("damage").and_then(Value::as_i64) {
                        let hits = p.get("hits").and_then(Value::as_i64).unwrap_or(1).max(1);
                        dmg += (d * hits) as i32;
                    }
                }
            }
            if dmg > 0 {
                CandidateConsequence::PlayCard(PlayCardConsequence {
                    actual_damage_to_target: dmg,
                    actual_hp_loss_to_target: 0,
                    kills_target: 0,
                    total_aoe_hp_loss: 0,
                    kills_count: 0,
                    gained_block: 0,
                    net_energy_delta: None,
                    cards_drawn: None,
                    player_hp_delta: 0,
                })
            } else {
                CandidateConsequence::None
            }
        } else {
            CandidateConsequence::None
        };
        candidates.push((
            Candidate {
                verb: verb.to_owned(),
                slot: format!("cand:{idx}"),
                source,
                target,
                previews,
                hits: None,
                consequence,
            },
            coord,
        ));
    }

    let mut parsed_relations: Vec<(&str, &str, &str, Option<i32>)> = Vec::new();
    parse_rels(obj.get("relations"), "relations", &mut parsed_relations)?;
    let map_obj = match obj.get("map") {
        None | Some(Value::Null) => None,
        Some(Value::Object(m)) => Some(m),
        Some(_) => return Err("Public state 'map' must be a JSON object or null".into()),
    };
    if let Some(m) = map_obj {
        parse_rels(m.get("relations"), "map.relations", &mut parsed_relations)?;
    }

    let selection_obj = match obj.get("selection") {
        None | Some(Value::Null) => None,
        Some(Value::Object(s)) => Some(s),
        Some(_) => return Err("Public state 'selection' must be a JSON object or null".into()),
    };

    // Group entities preserving first-seen section order and native order within each section.
    let mut groups = SectionGroups::new();
    let mut all_entities: Vec<&Entity> = Vec::new();

    if let Some(val) = obj.get("entities") {
        if !val.is_null() {
            let arr = val
                .as_array()
                .ok_or("Public state 'entities' must be a JSON array")?;
            for (idx, ent) in arr.iter().enumerate() {
                let map = ent
                    .as_object()
                    .ok_or_else(|| format!("entities[{idx}] must be a JSON object"))?;
                groups.push(Record::Json(map, None))?;
                all_entities.push(map);
            }
        }
    }
    if let Some(val) = obj.get("deck") {
        if !val.is_null() {
            let arr = val
                .as_array()
                .ok_or("Public state 'deck' must be a JSON array")?;
            for (idx, card) in arr.iter().enumerate() {
                let map = card
                    .as_object()
                    .ok_or_else(|| format!("deck[{idx}] must be a JSON object"))?;
                let sec = section(map)?;
                if sec != "deck" {
                    return Err(format!(
                        "Entity in 'deck' collection resolved to section '{sec}'"
                    ));
                }
                groups.push(Record::Json(map, None))?;
                all_entities.push(map);
            }
        }
    }
    if let Some(m) = map_obj {
        if let Some(val) = m.get("entities") {
            if !val.is_null() {
                let arr = val
                    .as_array()
                    .ok_or("Public state 'map.entities' must be a JSON array")?;
                for (idx, ent) in arr.iter().enumerate() {
                    let map = ent
                        .as_object()
                        .ok_or_else(|| format!("map.entities[{idx}] must be a JSON object"))?;
                    let sec = section(map)?;
                    if sec != "map_nodes" && sec != "map_summary" {
                        return Err(format!(
                            "map.entities[{idx}] resolved to unexpected section '{sec}'"
                        ));
                    }
                    groups.push(Record::Json(map, None))?;
                    all_entities.push(map);
                }
            }
        }
    }

    let policy = v.scene_policy();
    let pinned_refs = if policy.count_fold_sections.is_empty() {
        HashSet::default()
    } else {
        let mut collector = PinnedRefCollector::new();
        for (c, _) in &candidates {
            collector.add_candidate(c);
        }
        for &(src, dst, _, _) in &parsed_relations {
            collector.add_relation(src, dst);
        }
        collector.add_selection(selection_obj);
        for &e in &all_entities {
            collector.add_entity(e);
        }
        collector.into_set()
    };

    let progress = obj.get("progress").and_then(Value::as_object);
    let in_combat = obj
        .get("in_combat")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let mut refs = Refs::default();
    let mut records: Vec<Record<'_>> = Vec::with_capacity(all_entities.len() + 1);
    let mut scratch = Rows::default();
    let mut saw_player = false;

    for (name, items) in groups.into_vec() {
        if name == "run_memory" {
            out.run_memory(v, items, &mut records)?;
            continue;
        }
        let first_player = (name == "player").then(|| items[0].as_entity()).flatten();
        out.emit_section_records(
            v,
            &policy,
            name,
            items,
            &pinned_refs,
            &mut refs,
            &mut records,
            &mut scratch,
        )?;
        if let Some(player) = first_player {
            saw_player = true;
            out.ascension = number(player, "ascension").unwrap_or(0);
            out.act = number(player, "act").or_else(|_| {
                progress
                    .ok_or_else(|| "Expected unsigned act".to_string())
                    .and_then(|p| number(p, "act"))
            })?;
            out.floor = number(player, "floor").or_else(|_| {
                progress
                    .ok_or_else(|| "Expected unsigned floor".to_string())
                    .and_then(|p| number(p, "floor"))
            })?;
            let hp = player
                .get("hp")
                .and_then(Value::as_f64)
                .or_else(|| progress.and_then(|p| p.get("hp")).and_then(Value::as_f64));
            let max_hp = player
                .get("max_hp")
                .and_then(Value::as_f64)
                .or_else(|| progress.and_then(|p| p.get("max_hp")).and_then(Value::as_f64));
            out.player_hp_fraction = match (hp, max_hp) {
                (Some(h), Some(m)) if m > 0.0 => (h / m).clamp(0.0, 1.0) as f32,
                _ => -1.0,
            };
            out.in_combat = in_combat;
            if out.in_combat {
                out.emit_combat_marker(v, &mut records, None)?;
            }
        }
    }

    if !saw_player {
        return Err("Missing player entity".into());
    }

    let player_row = refs.resolve("player")?;
    let mut explicit_pet_rows = HashSet::new();
    for &(src, dst, role, _) in &parsed_relations {
        if role == "pet" && src == "player" {
            if let Ok(r) = refs.resolve(dst) {
                explicit_pet_rows.insert(r);
            }
        }
    }

    out.emit_owner_and_bundle_edges(
        v,
        &refs,
        &mut records,
        player_row,
        None,
        Some(&explicit_pet_rows),
    )?;

    for (src, dst, role, pos) in parsed_relations {
        out.relation(v, &refs, src, dst, role, pos)?;
    }

    if let Some(context) = selection_obj {
        out.selection(v, &refs, context)?;
    }

    out.attachments(v, &refs, &records, &scratch)?;
    for (i, (cand, coord)) in candidates.iter().enumerate() {
        out.candidate(v, &refs, &records, cand)
            .map_err(|err| format!("Candidate {i}: {err}"))?;
        validate_public_candidate(i, cand, *coord, &refs, &records)?;
    }

    let explicit_scene_kind = obj
        .get("scene_kind")
        .and_then(Value::as_u64)
        .filter(|&k| k <= 3)
        .map(|k| k as u8);
    out.scene_kind = explicit_scene_kind.unwrap_or_else(|| {
        if in_combat {
            0
        } else {
            let phase = obj.get("phase").and_then(Value::as_str).unwrap_or("");
            if phase == "map" || candidates.iter().any(|(c, _)| c.verb == "MOVE_TO_NODE") {
                2
            } else if selection_obj.is_some() {
                1
            } else {
                let cands: Vec<Candidate> = candidates.iter().map(|(c, _)| c.clone()).collect();
                classify_scene_kind(false, phase, &cands)
            }
        }
    });

    Ok(out)
}
