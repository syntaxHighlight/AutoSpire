use crate::enc::behavior;
use crate::enc::entities::{self, number};
use crate::enc::fields::{encode_entity_map, encode_row, field_row_key, fields_of, EncodedRow, Field};
use crate::enc::frames::{clean_entity, clean_public, CleanPublic};
use crate::enc::maps;
use crate::enc::mechanisms;
use crate::enc::operations;
use crate::enc::programs::{
    collect_program_binding_refs, entity_program, referenced_entities, shared_power_rule, Effect,
    EncodedEffect, REFERENCE_KEYS,
};
use crate::enc::vocab::{EncAssets, ALPHA_GAME};
use crate::enc::EncCache;
use crate::sim::engine::SplitFrame;
use ahash::{AHashMap, AHashSet};
use serde_json::{json, Map, Value};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

pub static OBS_PROF_CLONE_NS: AtomicU64 = AtomicU64::new(0);
pub static OBS_PROF_HORIZON_NS: AtomicU64 = AtomicU64::new(0);
pub static OBS_PROF_TP_NS: AtomicU64 = AtomicU64::new(0);
pub static OBS_PROF_PROG_NS: AtomicU64 = AtomicU64::new(0);
pub static OBS_PROF_MAP_NS: AtomicU64 = AtomicU64::new(0);
pub static OBS_PROF_EDGES_NS: AtomicU64 = AtomicU64::new(0);
pub static OBS_PROF_ENCODE_NS: AtomicU64 = AtomicU64::new(0);

pub fn reset_obs_prof() {
    OBS_PROF_CLONE_NS.store(0, Ordering::Relaxed);
    OBS_PROF_HORIZON_NS.store(0, Ordering::Relaxed);
    OBS_PROF_TP_NS.store(0, Ordering::Relaxed);
    OBS_PROF_PROG_NS.store(0, Ordering::Relaxed);
    OBS_PROF_MAP_NS.store(0, Ordering::Relaxed);
    OBS_PROF_EDGES_NS.store(0, Ordering::Relaxed);
    OBS_PROF_ENCODE_NS.store(0, Ordering::Relaxed);
}

pub struct RustObservation {
    pub tokens: Vec<Vec<Field>>,
    pub encoded_tokens: Vec<EncodedRow>,
    pub effects: Vec<Arc<Effect>>,
    pub encoded_effects: Vec<Arc<EncodedEffect>>,
    pub action_indices: Vec<usize>,
    pub slot_refs: Vec<String>,
    pub slot_aliases: HashMap<String, String>,
    pub edges: Vec<(usize, usize, String)>,
    /// Pre-encoded `[q, k, rel_id, ref_fid]` (computed on worker threads; zero main-thread hashing!)
    pub encoded_edges: Vec<[i32; 4]>,
    /// Pre-encoded `[tok_local, node, target_local, bfid]`
    pub encoded_bindings: Vec<[i32; 4]>,
    pub max_tok_w: usize,
    pub refs: HashMap<String, usize>,
    pub in_combat: bool,
    pub capacity_tokens_val: usize,
}

impl RustObservation {
    pub fn candidate_layout(&self, candidates: &[Value]) -> Result<Vec<usize>, String> {
        let place: HashMap<&str, usize> = self
            .slot_refs
            .iter()
            .enumerate()
            .map(|(i, s)| (s.as_str(), i))
            .collect();
        let mut indices = Vec::with_capacity(candidates.len());
        for c in candidates {
            let slot = c["decoder_slot_ref"]
                .as_str()
                .ok_or("Missing decoder_slot_ref")?;
            let key = self
                .slot_aliases
                .get(slot)
                .map(String::as_str)
                .unwrap_or(slot);
            let &i = place
                .get(key)
                .ok_or_else(|| format!("Unrepresented legal candidate {key}"))?;
            indices.push(i);
        }
        Ok(indices)
    }

    /// Returns `(indices, members_cand_idx)` where `members_cand_idx[slot]` holds indices into `candidates`.
    pub fn candidate_layout_grouped(
        &self,
        candidates: &[Value],
    ) -> Result<(Vec<usize>, Vec<Vec<usize>>), String> {
        let indices = self.candidate_layout(candidates)?;
        let mut members: Vec<Vec<usize>> = vec![Vec::new(); self.slot_refs.len()];
        for (ci, &slot) in indices.iter().enumerate() {
            members[slot].push(ci);
        }
        Ok((indices, members))
    }

    pub fn capacity_tokens(&self) -> usize {
        self.capacity_tokens_val
    }
}

fn is_combat_zone(z: &str) -> bool {
    matches!(z, "hand" | "draw_pile" | "discard_pile" | "exhaust_pile" | "play")
}

fn is_history_kind(k: &str) -> bool {
    matches!(k, "history_probability" | "history_rule" | "known_draw_position")
}

fn owned_history(entities: &mut [Map<String, Value>], memory: Vec<Map<String, Value>>) -> Vec<Map<String, Value>> {
    let mut owner_idx: HashMap<String, usize> = HashMap::new();
    let mut player_idx: Option<usize> = None;
    for (i, e) in entities.iter().enumerate() {
        if let Some(r) = e.get("ref").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
            owner_idx.insert(r.to_owned(), i);
        }
        if player_idx.is_none() && e.get("entity_type").and_then(|v| v.as_str()) == Some("player") {
            player_idx = Some(i);
        }
    }
    let mut residual = Vec::new();
    for fact in memory {
        let kind = fact.get("entity_type").and_then(|v| v.as_str()).unwrap_or("");
        let has_ref = fact.get("ref").and_then(|v| v.as_str()).is_some_and(|s| !s.is_empty());
        if !has_ref && kind == "history_probability" {
            if let Some(pi) = player_idx {
                let cid = fact.get("content_id").and_then(|v| v.as_str()).unwrap_or("");
                let scope = fact.get("scope").and_then(|v| v.as_str()).unwrap_or("");
                let name = format!("{cid}.{scope}");
                let prob = fact
                    .get("probability")
                    .cloned()
                    .unwrap_or_else(|| json!({"known": false}));
                entities[pi].insert(name, prob);
                continue;
            }
        } else if !has_ref
            && kind == "history_rule"
            && fact.get("content_id").and_then(|v| v.as_str()) == Some("question_previous_shop")
        {
            if let Some(pi) = player_idx {
                let en = fact
                    .get("enabled")
                    .cloned()
                    .unwrap_or_else(|| json!({"known": false}));
                entities[pi].insert("question_previous_shop".into(), en);
                continue;
            }
        } else if kind == "known_draw_position"
            && !has_ref
            && fact.get("known").and_then(|v| v.as_bool()) == Some(true)
        {
            if let Some(oref) = fact.get("owner_ref").and_then(|v| v.as_str()) {
                if let Some(&ci) = owner_idx.get(oref) {
                    let pos = fact.get("position").cloned().unwrap_or(Value::Null);
                    for k in ["min_position", "max_position"] {
                        let v = fact.get(k).cloned().unwrap_or_else(|| pos.clone());
                        entities[ci].insert(k.into(), v);
                    }
                    continue;
                }
            }
        }
        residual.push(fact);
    }
    residual
}

fn bind_displayed_variables(assets: &EncAssets, entities: &mut [Map<String, Value>]) {
    let mut ref_to_idx: HashMap<String, usize> = HashMap::new();
    for (i, e) in entities.iter().enumerate() {
        if let Some(r) = e.get("ref").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
            ref_to_idx.insert(r.to_owned(), i);
        }
    }
    // Collect updates first to avoid borrow conflict
    enum VarUpdate {
        Named(usize, String, String),
        Stat(usize, String, Value),
    }
    let mut updates: Vec<VarUpdate> = Vec::new();
    for item in entities.iter() {
        if item.get("entity_type").and_then(|v| v.as_str()) != Some("displayed_variable") {
            continue;
        }
        let Some(oref) = item.get("owner_ref").and_then(|v| v.as_str()) else {
            continue;
        };
        let Some(&oidx) = ref_to_idx.get(oref) else {
            continue;
        };
        let owner = &entities[oidx];
        if owner.get("known").and_then(|v| v.as_bool()) == Some(false)
            || owner.get("revealed").and_then(|v| v.as_bool()) == Some(false)
        {
            continue;
        }
        if let (Some(names), Some(cid)) = (
            item.get("names").and_then(|v| v.as_str()),
            item.get("content_id").and_then(|v| v.as_str()),
        ) {
            updates.push(VarUpdate::Named(oidx, cid.to_owned(), names.to_owned()));
            continue;
        }
        let flist = fields_of(assets, &Value::Object(item.clone()));
        let name_f = flist.iter().find(|f| f.name == "content_id");
        let amt_f = flist.iter().find(|f| f.name == "amount");
        if let (Some(nf), Some(af)) = (name_f, amt_f) {
            if nf.number[1] != 0.0 {
                let cid = item.get("content_id").and_then(|v| v.as_str()).unwrap_or("");
                let [value, known, applicable, numeric] = af.number;
                let item_app = item
                    .get("applicable")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true);
                // Preserve exact original JSON number if numeric (avoids f32 precision drift for large floats)
                let exact_v = item
                    .get("amount")
                    .and_then(|v| {
                        if v.is_number() {
                            Some(v.clone())
                        } else {
                            v.as_object().and_then(|m| m.get("value")).cloned()
                        }
                    })
                    .unwrap_or_else(|| json!(value));
                let stat_obj = json!({
                    "value": if numeric != 0.0 { exact_v } else { json!(value) },
                    "known": known != 0.0 && numeric != 0.0,
                    "applicable": applicable != 0.0 && item_app
                });
                updates.push(VarUpdate::Stat(oidx, cid.to_owned(), stat_obj));
            }
        }
    }
    for u in updates {
        match u {
            VarUpdate::Named(idx, k, v) => {
                let entry = entities[idx]
                    .entry("named")
                    .or_insert_with(|| Value::Object(Map::new()));
                if let Some(m) = entry.as_object_mut() {
                    m.insert(k, json!(v));
                }
            }
            VarUpdate::Stat(idx, k, v) => {
                let entry = entities[idx]
                    .entry("stats")
                    .or_insert_with(|| Value::Object(Map::new()));
                if let Some(m) = entry.as_object_mut() {
                    m.insert(k, v);
                }
            }
        }
    }
}

fn combat_card_view(
    mut entities: Vec<Map<String, Value>>,
    relations: &[(String, String, String)],
    selected: &[String],
) -> Vec<Map<String, Value>> {
    let mut deck_indices: AHashSet<usize> = AHashSet::new();
    for (i, e) in entities.iter_mut().enumerate() {
        if e.get("zone").and_then(|v| v.as_str()) == Some("deck") {
            match e.get("entity_type").and_then(|v| v.as_str()) {
                Some("card") => {
                    deck_indices.insert(i);
                }
                Some("pile_summary") => {
                    let sz = number(e, "count");
                    e.insert(
                        "pile_count".into(),
                        match sz {
                            Some(n) if n.fract() == 0.0 => json!(n as i64),
                            Some(n) => json!(n),
                            None => json!({"known": false}),
                        },
                    );
                }
                _ => {}
            }
        }
    }
    if deck_indices.is_empty() {
        return entities;
    }
    let mut deck_by_ref: AHashMap<String, usize> = AHashMap::with_capacity(deck_indices.len());
    for &i in &deck_indices {
        if let Some(r) = entities[i].get("ref").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
            deck_by_ref.insert(r.to_owned(), i);
        }
    }
    let mut pending: Vec<String> = selected.to_vec();
    for (s, t, _) in relations {
        if deck_by_ref.contains_key(s) {
            pending.push(s.clone());
        }
        if deck_by_ref.contains_key(t) {
            pending.push(t.clone());
        }
    }
    let push_refs_of = |item: &Map<String, Value>, out: &mut Vec<String>| {
        for &(_, many, one) in REFERENCE_KEYS {
            if let Some(arr) = item.get(many).and_then(|v| v.as_array()) {
                for r in arr {
                    if let Some(s) = r.as_str() {
                        out.push(s.to_owned());
                    }
                }
            }
            if let Some(s) = item.get(one).and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
                out.push(s.to_owned());
            }
        }
        let raw = item
            .get("semantic_program")
            .filter(|v| !v.is_null())
            .or_else(|| item.get("program").filter(|v| !v.is_null()));
        if let Some(p) = raw.filter(|p| p.get("op").and_then(|v| v.as_str()) != Some("OPAQUE_RULE"))
        {
            collect_program_binding_refs(p, out);
        }
    };
    for (i, e) in entities.iter().enumerate() {
        if !deck_indices.contains(&i) {
            push_refs_of(e, &mut pending);
        }
    }
    while let Some(r) = pending.pop() {
        if let Some(i) = deck_by_ref.remove(&r) {
            deck_indices.remove(&i);
            push_refs_of(&entities[i], &mut pending);
        }
    }
    entities
        .into_iter()
        .enumerate()
        .filter(|(i, _)| !deck_indices.contains(i))
        .map(|(_, e)| e)
        .collect()
}

fn merge_cards(
    assets: &EncAssets,
    entities: Vec<Map<String, Value>>,
    effects: Vec<Arc<Effect>>,
    edges: Vec<(usize, usize, String)>,
    action_start: usize,
    protect: bool,
) -> (Vec<Map<String, Value>>, Vec<Arc<Effect>>, Vec<(usize, usize, String)>, Vec<usize>) {
    let n = entities.len();
    let mut protected: AHashSet<&str> = AHashSet::new();
    if protect {
        for eff in &effects[..action_start] {
            for (_, r, _) in &eff.bindings {
                protected.insert(r.as_str());
            }
        }
    }

    // Fast pre-bucket by (zone, content_id, upgraded) to skip unique cards completely!
    let mut pre_buckets: AHashMap<(&str, &str, i64), Vec<usize>> = AHashMap::new();
    for i in 0..action_start {
        let e = &entities[i];
        if e.get("entity_type").and_then(|v| v.as_str()) != Some("card") {
            continue;
        }
        let zone = e.get("zone").and_then(|v| v.as_str()).unwrap_or("");
        if protect {
            if zone == "hand" {
                continue;
            }
            if let Some(rf) = e.get("ref").and_then(|v| v.as_str()) {
                if protected.contains(rf) {
                    continue;
                }
            }
        }
        let cid = e.get("content_id").and_then(|v| v.as_str()).unwrap_or("");
        let upg = e
            .get("upgrade_level")
            .and_then(|v| v.as_i64())
            .unwrap_or_else(|| i64::from(e.get("upgraded").and_then(|v| v.as_bool()).unwrap_or(false)));
        pre_buckets.entry((zone, cid, upg)).or_default().push(i);
    }

    let has_candidates = pre_buckets.values().any(|v| v.len() > 1);
    if !has_candidates {
        return (entities, effects, edges, (0..n).collect());
    }

    let mut is_cand = vec![false; action_start];
    for v in pre_buckets.values() {
        if v.len() > 1 {
            for &i in v {
                is_cand[i] = true;
            }
        }
    }

    let mut neighbours: Vec<Vec<(u8, &str, bool, String)>> = vec![Vec::new(); action_start];
    for (q, k, role) in &edges {
        if *q < action_start && *k < action_start {
            if is_cand[*q] {
                let k_ref = entities[*k].get("ref").and_then(|v| v.as_str());
                neighbours[*q].push((
                    0,
                    role.as_str(),
                    k_ref.is_none(),
                    k_ref.map(str::to_owned).unwrap_or_else(|| format!("{k:09}")),
                ));
            }
            if is_cand[*k] {
                let q_ref = entities[*q].get("ref").and_then(|v| v.as_str());
                neighbours[*k].push((
                    1,
                    role.as_str(),
                    q_ref.is_none(),
                    q_ref.map(str::to_owned).unwrap_or_else(|| format!("{q:09}")),
                ));
            }
        }
    }

    let mut representative: Vec<usize> = (0..n).collect();
    let mut counts: AHashMap<usize, usize> = AHashMap::new();
    for bucket in pre_buckets.values() {
        if bucket.len() <= 1 {
            continue;
        }
        let mut groups: AHashMap<
            ([u8; 16], [u8; 16], &[(usize, String, String)], Vec<(u8, &str, bool, String)>),
            Vec<usize>,
        > = AHashMap::new();
        for &i in bucket {
            let rk = encode_entity_map(assets, &entities[i]).0.digest;
            let ek = effects[i].encoded(assets).digest;
            let mut nb = std::mem::take(&mut neighbours[i]);
            nb.sort();
            groups
                .entry((rk, ek, effects[i].bindings.as_slice(), nb))
                .or_default()
                .push(i);
        }
        for members in groups.values() {
            if members.len() > 1 {
                let first = members[0];
                counts.insert(first, members.len());
                for &idx in &members[1..] {
                    representative[idx] = first;
                }
            }
        }
    }
    if counts.is_empty() {
        return (entities, effects, edges, representative);
    }
    let kept: Vec<usize> = (0..n).filter(|&i| representative[i] == i).collect();
    let mut place = vec![0usize; n];
    for (new_i, &old_i) in kept.iter().enumerate() {
        place[old_i] = new_i;
    }
    let moved: Vec<usize> = (0..n).map(|i| place[representative[i]]).collect();
    let mut out_entities = Vec::with_capacity(kept.len());
    let mut out_effects = Vec::with_capacity(kept.len());
    let mut ent_opt: Vec<Option<Map<String, Value>>> = entities.into_iter().map(Some).collect();
    let mut eff_opt: Vec<Option<Arc<Effect>>> = effects.into_iter().map(Some).collect();
    for &i in &kept {
        let mut e = ent_opt[i].take().unwrap();
        if let Some(&cnt) = counts.get(&i) {
            e.insert("copies".into(), json!(cnt));
        }
        out_entities.push(e);
        out_effects.push(eff_opt[i].take().unwrap());
    }
    let mut seen: AHashSet<(usize, usize, String)> = AHashSet::with_capacity(edges.len());
    let mut merged = Vec::with_capacity(edges.len());
    for (q, k, role) in edges {
        let e = (moved[q], moved[k], role);
        if seen.insert(e.clone()) {
            merged.push(e);
        }
    }
    (out_entities, out_effects, merged, moved)
}

fn is_uncertain(v: &Value) -> bool {
    match v {
        Value::Object(m) => {
            if m.get("known").and_then(|x| x.as_bool()) == Some(false)
                || m.get("growth_scope").and_then(|x| x.as_str()) == Some("unknown")
            {
                return true;
            }
            if let Some(km) = m.get("known_masks").and_then(|x| x.as_object()) {
                if km.values().any(|x| x.as_bool() == Some(false)) {
                    return true;
                }
            }
            m.values().any(|child| (child.is_object() || child.is_array()) && is_uncertain(child))
        }
        Value::Array(arr) => arr.iter().any(is_uncertain),
        _ => false,
    }
}

fn collect_nested_refs(
    val: &Value,
    refs: &HashMap<String, usize>,
    out: &mut Vec<(String, Vec<String>)>,
) {
    match val {
        Value::Object(m) => {
            for (k, v) in m {
                if k.ends_with("_refs")
                    || (k.ends_with("_ref") && k != "candidate_ref" && k != "decoder_slot_ref")
                {
                    let ids: Vec<String> = if let Some(arr) = v.as_array() {
                        arr.iter()
                            .map(|x| {
                                let s = x.as_str().unwrap_or("");
                                refs.get(s)
                                    .map(|i| format!("#{i}"))
                                    .unwrap_or_else(|| s.to_owned())
                            })
                            .collect()
                    } else {
                        let s = v.as_str().unwrap_or("");
                        vec![refs
                            .get(s)
                            .map(|i| format!("#{i}"))
                            .unwrap_or_else(|| s.to_owned())]
                    };
                    out.push((k.clone(), ids));
                } else if v.is_object() || v.is_array() {
                    collect_nested_refs(v, refs, out);
                }
            }
        }
        Value::Array(arr) => {
            for child in arr {
                collect_nested_refs(child, refs, out);
            }
        }
        _ => {}
    }
}

fn group_picks(
    assets: &EncAssets,
    entities: Vec<Map<String, Value>>,
    effects: Vec<Arc<Effect>>,
    edges: Vec<(usize, usize, String)>,
    refs: HashMap<String, usize>,
    action_start: usize,
    bank: Vec<Map<String, Value>>,
) -> (
    Vec<Map<String, Value>>,
    Vec<Arc<Effect>>,
    Vec<(usize, usize, String)>,
    HashMap<String, usize>,
    Vec<Map<String, Value>>,
    HashMap<String, String>,
) {
    let mut neighbours: HashMap<usize, Vec<(String, usize)>> = HashMap::new();
    for (q, k, role) in &edges {
        if *q >= action_start {
            neighbours.entry(*q).or_default().push((role.clone(), *k));
        }
    }
    let mut grouped: HashMap<(Vec<usize>, Vec<u8>, Vec<(String, usize)>, Vec<(String, Vec<String>)>, Vec<u8>, Vec<(usize, usize, String)>), usize> = HashMap::new();
    let mut representatives: HashMap<usize, usize> = HashMap::new();
    let mut aliases: HashMap<String, String> = HashMap::new();
    let mut keep: Vec<usize> = (0..action_start).collect();
    let mut keep_bank: Vec<Map<String, Value>> = Vec::new();

    for (bi, candidate) in bank.iter().enumerate() {
        let i = action_start + bi;
        let slot = candidate["decoder_slot_ref"].as_str().unwrap_or("");
        let card_refs = referenced_entities(candidate, &effects[i]);
        let targets: Vec<usize> = card_refs
            .iter()
            .filter_map(|r| refs.get(r).copied())
            .collect();
        let all_same = !targets.is_empty() && targets.iter().all(|&t| t == targets[0]);
        let can_group = candidate.get("verb").and_then(|v| v.as_str()) == Some("SELECT_ONE")
            && all_same
            && entities[targets[0]].get("entity_type").and_then(|v| v.as_str()) == Some("card")
            && entities[targets[0]].get("zone").and_then(|v| v.as_str()) != Some("hand")
            && entities[targets[0]]
                .get("content_id")
                .and_then(|v| v.as_str())
                .is_some_and(|s| !s.is_empty())
            && entities[targets[0]]
                .get("copies")
                .and_then(|v| v.as_i64())
                .unwrap_or(1)
                > 1
            && !is_uncertain(&Value::Object(entities[targets[0]].clone()));

        if can_group {
            let row = fields_of(assets, &Value::Object(entities[i].clone()));
            let rk = field_row_key(&row);
            let mut nb = neighbours.get(&i).cloned().unwrap_or_default();
            nb.sort();
            let mut nrefs = Vec::new();
            collect_nested_refs(&Value::Object(candidate.clone()), &refs, &mut nrefs);
            let ek = effects[i].content_key();
            let binds: Vec<(usize, usize, String)> = effects[i]
                .bindings
                .iter()
                .filter_map(|(n, r, role)| Some((*n, *refs.get(r)?, role.clone())))
                .collect();
            let key = (targets, rk, nb, nrefs, ek, binds);
            if let Some(&prev) = grouped.get(&key) {
                let prev_slot = bank[prev - action_start]["decoder_slot_ref"]
                    .as_str()
                    .unwrap_or("")
                    .to_owned();
                aliases.insert(slot.to_owned(), prev_slot);
                representatives.insert(i, prev);
                continue;
            }
            grouped.insert(key, i);
        }
        keep.push(i);
        keep_bank.push(candidate.clone());
    }
    if aliases.is_empty() {
        return (entities, effects, edges, refs, bank, aliases);
    }
    let mut places: HashMap<usize, usize> = keep
        .iter()
        .enumerate()
        .map(|(new_i, &old_i)| (old_i, new_i))
        .collect();
    for (&old_i, &rep) in &representatives {
        places.insert(old_i, places[&rep]);
    }
    let mut ent_opt: Vec<Option<Map<String, Value>>> = entities.into_iter().map(Some).collect();
    let mut eff_opt: Vec<Option<Arc<Effect>>> = effects.into_iter().map(Some).collect();
    let out_entities: Vec<_> = keep.iter().map(|&i| ent_opt[i].take().unwrap()).collect();
    let out_effects: Vec<_> = keep.iter().map(|&i| eff_opt[i].take().unwrap()).collect();
    let mut seen_e = HashSet::new();
    let mut out_edges = Vec::new();
    for (a, b, r) in edges {
        let e = (places[&a], places[&b], r);
        if seen_e.insert(e.clone()) {
            out_edges.push(e);
        }
    }
    let out_refs: HashMap<String, usize> = refs
        .into_iter()
        .map(|(k, v)| (k, places[&v]))
        .collect();
    (out_entities, out_effects, out_edges, out_refs, keep_bank, aliases)
}

pub fn observation(
    assets: &EncAssets,
    frame: &Value,
    cache: &mut EncCache,
    turn_preview_override: Option<(&Map<String, Value>, &[Map<String, Value>])>,
) -> Result<RustObservation, String> {
    observation_fast(assets, frame, cache, false, true, turn_preview_override)
}

pub fn observation_split(
    assets: &EncAssets,
    sf: &SplitFrame,
    cache: &mut EncCache,
) -> Result<RustObservation, String> {
    let t_obs0 = Instant::now();
    let frame = &sf.frame;
    let pub_v = &frame["public"];
    let phase = pub_v
        .get("phase")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown")
        .to_owned();
    let dyn_entities: Vec<Map<String, Value>> = pub_v
        .get("entities")
        .and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_object().cloned()).collect())
        .unwrap_or_default();
    let memory: Vec<Map<String, Value>> = pub_v
        .get("memory")
        .and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_object().cloned()).collect())
        .unwrap_or_default();
    let dyn_relations: Vec<(String, String, String)> = pub_v
        .get("relations")
        .and_then(|v| v.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|x| {
                    Some((
                        x.get("source")?.as_str()?.to_owned(),
                        x.get("target")?.as_str()?.to_owned(),
                        x.get("role")?.as_str()?.to_owned(),
                    ))
                })
                .collect()
        })
        .unwrap_or_default();
    let selection_context = pub_v
        .get("selection_context")
        .and_then(|v| v.as_object())
        .cloned();
    let event_context = pub_v
        .get("event_context")
        .and_then(|v| v.as_object())
        .cloned();
    let decoder_bank: Option<Vec<Map<String, Value>>> = pub_v
        .get("decoder_bank")
        .and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_object().cloned()).collect());

    let in_combat = phase == "combat"
        || dyn_entities.iter().any(|e| {
            matches!(
                e.get("entity_type").and_then(|v| v.as_str()),
                Some("card" | "pile_summary")
            ) && e
                .get("zone")
                .and_then(|v| v.as_str())
                .is_some_and(is_combat_zone)
        });

    let selected_refs: Vec<&str> = selection_context
        .as_ref()
        .and_then(|ctx| ctx.get("selected_refs"))
        .and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_str()).collect())
        .unwrap_or_default();

    // Check if we can skip cloning all 25 static deck cards (when in_combat && combat_piles_only && unreferenced)
    let skip_deck_cards = if let Some(ref sdeck) = sf.deck {
        if in_combat && assets.combat_piles_only && !sdeck.card_refs.is_empty() {
            let mut any_ref = selected_refs.iter().any(|&r| sdeck.card_refs.contains(r));
            if !any_ref {
                any_ref = dyn_relations
                    .iter()
                    .any(|(s, t, _)| sdeck.card_refs.contains(s.as_str()) || sdeck.card_refs.contains(t.as_str()));
            }
            if !any_ref {
                let mut tmp_refs = Vec::new();
                let check_map = |m: &Map<String, Value>, tmp: &mut Vec<String>| -> bool {
                    for &(_, many, one) in REFERENCE_KEYS {
                        if let Some(arr) = m.get(many).and_then(|v| v.as_array()) {
                            for r in arr {
                                if r.as_str().is_some_and(|s| sdeck.card_refs.contains(s)) {
                                    return true;
                                }
                            }
                        }
                        if m.get(one).and_then(|v| v.as_str()).is_some_and(|s| sdeck.card_refs.contains(s)) {
                            return true;
                        }
                    }
                    if let Some(p) = m.get("semantic_program").filter(|v| !v.is_null()).or_else(|| m.get("program").filter(|v| !v.is_null())) {
                        if p.get("op").and_then(|v| v.as_str()) != Some("OPAQUE_RULE") {
                            tmp.clear();
                            collect_program_binding_refs(p, tmp);
                            if tmp.iter().any(|r| sdeck.card_refs.contains(r.as_str())) {
                                return true;
                            }
                        }
                    }
                    false
                };
                for e in &dyn_entities {
                    if check_map(e, &mut tmp_refs) {
                        any_ref = true;
                        break;
                    }
                }
                if !any_ref {
                    if let Some(ref db) = decoder_bank {
                        for c in db {
                            if check_map(c, &mut tmp_refs) {
                                any_ref = true;
                                break;
                            }
                        }
                    }
                }
            }
            !any_ref
        } else {
            false
        }
    } else {
        false
    };

    // Pre-compress static map via O(1) cache lookup (zero cloning of 58 map_nodes & 90 map_edges!)
    let mut pre_map_ents: Vec<Map<String, Value>> = Vec::new();
    let mut pre_map_rels: Vec<(String, String, String)> = Vec::new();
    let mut pre_map_progs: Option<AHashMap<String, Arc<Effect>>> = None;

    if let Some(ref smap) = sf.map {
        let single_stack = assets.single_stack;
        let free_travel = dyn_entities
            .iter()
            .any(|x| x.get("free_travel").and_then(|v| v.as_bool()) == Some(true));
        let unlimited = dyn_entities
            .iter()
            .any(|x| x.get("unlimited_travel").and_then(|v| v.as_bool()) == Some(true));
        let boots = dyn_entities.iter().find(|e| {
            e.get("content_id").and_then(|v| v.as_str()) == Some("RELIC.WINGED_BOOTS")
                && e.get("owner_ref").and_then(|v| v.as_str()) == Some("player")
        });
        let budget: Option<i64> = if single_stack && free_travel && boots.is_some() && !unlimited {
            Some(boots.unwrap().get("counter").and_then(|v| v.as_i64()).unwrap_or(1))
        } else {
            None
        };
        let mut markers: BTreeSet<String> = BTreeSet::new();
        if single_stack {
            for e in &dyn_entities {
                if e.get("owner_ref").and_then(|v| v.as_str()) == Some("player")
                    && (e.get("entity_type").and_then(|v| v.as_str()) == Some("relic")
                        || e.get("zone").and_then(|v| v.as_str()) == Some("deck"))
                {
                    if let Some(cid) = e.get("content_id").and_then(|v| v.as_str()) {
                        if matches!(cid, "CARD.SPOILS_MAP" | "RELIC.FUR_COAT") {
                            markers.insert(cid.to_owned());
                        }
                    }
                }
            }
            if !skip_deck_cards {
                if let Some(ref sdeck) = sf.deck {
                    for e in &sdeck.entities_maps {
                        if e.get("owner_ref").and_then(|v| v.as_str()) == Some("player")
                            && e.get("zone").and_then(|v| v.as_str()) == Some("deck")
                        {
                            if let Some(cid) = e.get("content_id").and_then(|v| v.as_str()) {
                                if matches!(cid, "CARD.SPOILS_MAP" | "RELIC.FUR_COAT") {
                                    markers.insert(cid.to_owned());
                                }
                            }
                        }
                    }
                }
            }
        }
        let mut ref_map_nodes: Vec<&str> = Vec::new();
        for &r in &selected_refs {
            if smap.node_refs.contains(r) {
                ref_map_nodes.push(r);
            }
        }
        for (s, t, _) in &dyn_relations {
            if smap.node_refs.contains(s.as_str()) {
                ref_map_nodes.push(s.as_str());
            }
            if smap.node_refs.contains(t.as_str()) {
                ref_map_nodes.push(t.as_str());
            }
        }
        let scan_refs = |m: &Map<String, Value>, out: &mut Vec<&'static str>, tmp_s: &mut Vec<String>| {
            let _ = out;
            for &(_, many, one) in REFERENCE_KEYS {
                if let Some(arr) = m.get(many).and_then(|v| v.as_array()) {
                    for r in arr {
                        if let Some(s) = r.as_str() {
                            if smap.node_refs.contains(s) {
                                tmp_s.push(s.to_owned());
                            }
                        }
                    }
                }
                if let Some(s) = m.get(one).and_then(|v| v.as_str()) {
                    if smap.node_refs.contains(s) {
                        tmp_s.push(s.to_owned());
                    }
                }
            }
        };
        let mut extra_ref_owned: Vec<String> = Vec::new();
        let mut dummy_out: Vec<&'static str> = Vec::new();
        for e in &dyn_entities {
            scan_refs(e, &mut dummy_out, &mut extra_ref_owned);
        }
        if let Some(ref db) = decoder_bank {
            for c in db {
                scan_refs(c, &mut dummy_out, &mut extra_ref_owned);
            }
        } else if let Some(arr) = frame["legal"]["candidates"].as_array() {
            for c in arr {
                if let Some(cm) = c.as_object() {
                    scan_refs(cm, &mut dummy_out, &mut extra_ref_owned);
                }
            }
        }
        for s in &extra_ref_owned {
            ref_map_nodes.push(s.as_str());
        }
        ref_map_nodes.sort_unstable();
        ref_map_nodes.dedup();

        let cached = maps::compress_static_map(
            assets,
            smap,
            free_travel,
            budget,
            &markers,
            &ref_map_nodes,
            single_stack,
            &mut cache.routes,
            &mut cache.static_maps,
        );
        pre_map_ents = cached.kept_entities.clone();
        pre_map_rels = cached.kept_relations.clone();
        pre_map_progs = Some(
            cached
                .node_programs
                .iter()
                .map(|(k, v)| (k.clone(), Arc::clone(v)))
                .collect(),
        );
    }

    // Splice (deck_or_pile_summary) at deck_insert_pos and (1..4 kept map nodes) at map_insert_pos!
    let d_pos = sf.deck_insert_pos.min(dyn_entities.len());
    let m_pos = sf.map_insert_pos.min(dyn_entities.len());
    let orig_len = dyn_entities.len();
    let deck_add_len = sf.deck.as_ref().map_or(0, |d| {
        if skip_deck_cards {
            usize::from(d.pile_summary.is_some())
        } else {
            d.entities_maps.len()
        }
    });
    let mut entities = Vec::with_capacity(orig_len + deck_add_len + pre_map_ents.len());
    let push_deck = |out: &mut Vec<Map<String, Value>>| {
        if let Some(ref d) = sf.deck {
            if skip_deck_cards {
                if let Some(ref ps) = d.pile_summary {
                    out.push(ps.clone());
                }
            } else {
                out.extend(d.entities_maps.iter().cloned());
            }
        }
    };
    for (i, item) in dyn_entities.into_iter().enumerate() {
        if i == d_pos {
            push_deck(&mut entities);
        }
        if i == m_pos {
            entities.extend(pre_map_ents.drain(..));
        }
        entities.push(item);
    }
    if d_pos == orig_len {
        push_deck(&mut entities);
    }
    if m_pos == orig_len {
        entities.extend(pre_map_ents.drain(..));
    }

    let r_pos = sf.map_rel_insert_pos.min(dyn_relations.len());
    let rel_orig_len = dyn_relations.len();
    let mut relations = Vec::with_capacity(rel_orig_len + pre_map_rels.len());
    for (i, item) in dyn_relations.into_iter().enumerate() {
        if i == r_pos {
            relations.extend(pre_map_rels.drain(..));
        }
        relations.push(item);
    }
    if r_pos == rel_orig_len {
        relations.extend(pre_map_rels.drain(..));
    }

    let clean = CleanPublic {
        phase,
        entities,
        memory,
        relations,
        selection_context,
        event_context,
        decoder_bank,
    };
    OBS_PROF_CLONE_NS.fetch_add(t_obs0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    observation_from_clean(assets, frame, clean, pre_map_progs, cache, true, false, None)
}

pub fn observation_fast(
    assets: &EncAssets,
    frame: &Value,
    cache: &mut EncCache,
    cleaned: bool,
    keep_debug_tokens: bool,
    turn_preview_override: Option<(&Map<String, Value>, &[Map<String, Value>])>,
) -> Result<RustObservation, String> {
    let game_hash = frame["contract"]["game_assembly_sha256"]
        .as_str()
        .unwrap_or(ALPHA_GAME);
    let alpha = game_hash == ALPHA_GAME;

    let t_obs0 = Instant::now();
    let clean = if cleaned {
        let pub_v = &frame["public"];
        CleanPublic {
            phase: pub_v
                .get("phase")
                .and_then(|v| v.as_str())
                .unwrap_or("unknown")
                .to_owned(),
            entities: pub_v
                .get("entities")
                .and_then(|v| v.as_array())
                .map(|a| a.iter().filter_map(|x| x.as_object().cloned()).collect())
                .unwrap_or_default(),
            memory: pub_v
                .get("memory")
                .and_then(|v| v.as_array())
                .map(|a| a.iter().filter_map(|x| x.as_object().cloned()).collect())
                .unwrap_or_default(),
            relations: pub_v
                .get("relations")
                .and_then(|v| v.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|x| {
                            Some((
                                x.get("source")?.as_str()?.to_owned(),
                                x.get("target")?.as_str()?.to_owned(),
                                x.get("role")?.as_str()?.to_owned(),
                            ))
                        })
                        .collect()
                })
                .unwrap_or_default(),
            selection_context: pub_v
                .get("selection_context")
                .and_then(|v| v.as_object())
                .cloned(),
            event_context: pub_v
                .get("event_context")
                .and_then(|v| v.as_object())
                .cloned(),
            decoder_bank: pub_v.get("decoder_bank").and_then(|v| v.as_array()).map(|a| {
                a.iter().filter_map(|x| x.as_object().cloned()).collect()
            }),
        }
    } else {
        clean_public(assets, &frame["public"], alpha)
    };
    OBS_PROF_CLONE_NS.fetch_add(t_obs0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    observation_from_clean(assets, frame, clean, None, cache, cleaned, keep_debug_tokens, turn_preview_override)
}

fn observation_from_clean(
    assets: &EncAssets,
    frame: &Value,
    mut clean: CleanPublic,
    precompressed_map_progs: Option<AHashMap<String, Arc<Effect>>>,
    cache: &mut EncCache,
    cleaned: bool,
    keep_debug_tokens: bool,
    turn_preview_override: Option<(&Map<String, Value>, &[Map<String, Value>])>,
) -> Result<RustObservation, String> {
    let game_hash = frame["contract"]["game_assembly_sha256"]
        .as_str()
        .unwrap_or(ALPHA_GAME);
    let alpha = game_hash == ALPHA_GAME;
    let single_stack = assets.single_stack;
    let shared_effects = assets.shared_effects;
    let t_obs0_tail = Instant::now();
    let has_hist = clean
        .memory
        .iter()
        .any(|e| is_history_kind(e.get("entity_type").and_then(|v| v.as_str()).unwrap_or("")));
    if !has_hist {
        // Fallback unknown_memory if absent (normally always present from TrainingEngine)
        for kind in ["potion_drop", "question_monster", "question_elite", "question_treasure", "question_shop"] {
            let mut m = Map::new();
            m.insert("entity_type".into(), json!("history_probability"));
            m.insert("content_id".into(), json!(kind));
            m.insert("scope".into(), json!(if kind == "potion_drop" { "run" } else { "act" }));
            m.insert("probability".into(), json!({"known": false}));
            clean.memory.push(m);
        }
        let mut qm = Map::new();
        qm.insert("entity_type".into(), json!("history_rule"));
        qm.insert("content_id".into(), json!("question_previous_shop"));
        qm.insert("enabled".into(), json!({"known": false}));
        clean.memory.push(qm);
    }

    let residual_mem = if single_stack {
        owned_history(&mut clean.entities, clean.memory)
    } else {
        clean.memory
    };

    let mut global = Map::new();
    let mut selected: Vec<String> = Vec::new();
    let mut ordered = false;
    if let Some(ctx) = &clean.selection_context {
        for (k, v) in ctx {
            if k == "selected_refs" {
                if let Some(arr) = v.as_array() {
                    selected = arr
                        .iter()
                        .filter_map(|x| x.as_str().map(str::to_owned))
                        .collect();
                }
            } else {
                global.insert(k.clone(), v.clone());
            }
        }
        let order_known = ctx
            .get("known_masks")
            .and_then(|m| m.get("order_matters"))
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        ordered = ctx
            .get("order_matters")
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
            && order_known;
    }
    global.insert("entity_type".into(), json!("global"));
    global.insert("phase".into(), json!(clean.phase));
    if alpha {
        let mode = frame
            .get("episode_mode")
            .and_then(|v| v.as_str())
            .unwrap_or("run");
        global.insert("episode_mode".into(), json!(mode));
    }

    let in_combat = clean.phase == "combat"
        || clean.entities.iter().any(|e| {
            matches!(
                e.get("entity_type").and_then(|v| v.as_str()),
                Some("card" | "pile_summary")
            ) && e
                .get("zone")
                .and_then(|v| v.as_str())
                .is_some_and(is_combat_zone)
        });

    let need_native_tp = alpha
        && single_stack
        && matches!(clean.phase.as_str(), "combat" | "card_select")
        && turn_preview_override.is_none();
    let tp_intents: Vec<Map<String, Value>> = if need_native_tp {
        clean
            .entities
            .iter()
            .filter(|e| e.get("entity_type").and_then(|v| v.as_str()) == Some("intent"))
            .cloned()
            .collect()
    } else {
        Vec::new()
    };
    let tp_memory: Vec<Map<String, Value>> = if need_native_tp {
        residual_mem.clone()
    } else {
        Vec::new()
    };

    let mut entities = Vec::with_capacity(1 + clean.entities.len() + residual_mem.len() + 32);
    entities.push(global);
    entities.extend(clean.entities);
    entities.extend(residual_mem);

    // Note: keep a reference to cleaned public entities/memory for turn_preview BEFORE horizon_entities removes intents
    OBS_PROF_CLONE_NS.fetch_add(t_obs0_tail.elapsed().as_nanos() as u64, Ordering::Relaxed);
    let t_obs1 = Instant::now();
    let mut intent_programs: HashMap<usize, Arc<Effect>> = HashMap::new();
    if single_stack {
        let (out_ents, ip) =
            behavior::horizon_entities(assets, entities, alpha, &mut cache.forecasts);
        entities = out_ents;
        intent_programs = ip;
    }

    bind_displayed_variables(assets, &mut entities);
    if !selected.is_empty() {
        let mut by_ref: HashMap<String, usize> = HashMap::new();
        for (i, e) in entities.iter().enumerate() {
            if let Some(r) = e.get("ref").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
                by_ref.insert(r.to_owned(), i);
            }
        }
        for (idx, r) in selected.iter().enumerate() {
            let &ei = by_ref
                .get(r)
                .ok_or_else(|| format!("Selected reference {r} is not a public entity"))?;
            entities[ei].insert("selected".into(), json!(true));
            if ordered {
                entities[ei].insert("selected_order".into(), json!(idx + 1));
            }
        }
    }
    if let Some(mut ec) = clean.event_context {
        ec.insert("entity_type".into(), json!("event_context"));
        entities.push(ec);
    }
    // Expand bundle cards
    let cur_len = entities.len();
    for idx in 0..cur_len {
        if let Some(Value::Array(cards)) = entities[idx].remove("cards") {
            let owner = entities[idx]["ref"].as_str().unwrap_or("").to_owned();
            for (ci, c) in cards.into_iter().enumerate() {
                if let Value::Object(mut cm) = c {
                    let rf = format!("bundle-child:{}:{ci}", entities.len());
                    cm.insert("ref".into(), json!(rf));
                    cm.insert("owner_ref".into(), json!(owner));
                    entities.push(cm);
                }
            }
        }
    }

    let mut bank: Vec<Map<String, Value>> = match clean.decoder_bank {
        Some(b) => b,
        None => frame["legal"]["candidates"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter_map(|c| c.as_object())
                    .map(|m| {
                        if cleaned {
                            m.clone()
                        } else {
                            clean_entity(assets, m, true, alpha)
                        }
                    })
                    .collect()
            })
            .unwrap_or_default(),
    };

    OBS_PROF_HORIZON_NS.fetch_add(t_obs1.elapsed().as_nanos() as u64, Ordering::Relaxed);
    let t_obs2 = Instant::now();
    if alpha && single_stack && matches!(clean.phase.as_str(), "combat" | "card_select") {
        if let Some((end_turn, bank_ov)) = turn_preview_override {
            for (k, v) in end_turn {
                entities[0].insert(k.clone(), v.clone());
            }
            bank = bank_ov.to_vec();
        } else {
            let (end_turn, bank_new) = crate::enc::turn_preview::compute(
                assets,
                &clean.phase,
                &entities[1..],
                &tp_intents,
                &tp_memory,
                clean.selection_context.as_ref(),
                &bank,
            );
            for (k, v) in end_turn {
                entities[0].insert(k, v);
            }
            bank = bank_new;
        }
    }
    if single_stack {
        operations::deck_entry_previews(&entities, &clean.relations, &mut bank);
    }
    OBS_PROF_TP_NS.fetch_add(t_obs2.elapsed().as_nanos() as u64, Ordering::Relaxed);
    let t_obs3 = Instant::now();

    let verified = shared_effects >= 3 && assets.mech_assemblies.contains(game_hash);
    let bank_len = bank.len();
    for c in &bank {
        let mut a = c.clone();
        a.insert("entity_type".into(), json!("action"));
        entities.push(a);
    }
    let text_version = shared_effects.min(2);
    if single_stack {
        entities[0].insert("in_combat".into(), json!(in_combat));
    }

    // Tag entities with their original index before combat_card_view so `intent_programs` maps accurately!
    // Actually `combat_card_view` ONLY drops `zone == "deck"` cards, never `intent_summary`!
    // Still, track `orig_idx` cleanly:
    let mut orig_indices: Vec<usize> = (0..entities.len()).collect();
    if assets.combat_piles_only && in_combat {
        // Preserve intent_programs mapping across filtering
        let mut tagged_ip: HashMap<String, Arc<Effect>> = HashMap::new();
        for (&idx, eff) in &intent_programs {
            let tag = format!("__ip_{idx}");
            entities[idx].insert("__ip_tag".into(), json!(tag));
            tagged_ip.insert(tag, Arc::clone(eff));
        }
        entities = combat_card_view(entities, &clean.relations, &selected);
        intent_programs.clear();
        for (new_i, e) in entities.iter_mut().enumerate() {
            if let Some(Value::String(tag)) = e.remove("__ip_tag") {
                if let Some(eff) = tagged_ip.remove(&tag) {
                    intent_programs.insert(new_i, eff);
                }
            }
        }
        orig_indices = (0..entities.len()).collect();
    }
    let _ = orig_indices;

    let empty = Arc::clone(&cache.empty_effect);
    let mut effects: Vec<Arc<Effect>> = Vec::with_capacity(entities.len() + 16);
    for (i, x) in entities.iter().enumerate() {
        if let Some(ip) = intent_programs.get(&i) {
            effects.push(Arc::clone(ip));
        } else {
            let et = x.get("entity_type").and_then(|v| v.as_str()).unwrap_or("");
            if et == "map_node" {
                if let Some(ref mp) = precompressed_map_progs {
                    let rf = x.get("ref").and_then(|v| v.as_str()).unwrap_or("");
                    if let Some(p) = mp.get(rf) {
                        effects.push(Arc::clone(p));
                    } else {
                        effects.push(Arc::clone(&empty));
                    }
                    continue;
                }
            }
            let se = if verified && mechanisms::is_model_entity(et) {
                shared_effects
            } else {
                text_version
            };
            effects.push(entity_program(
                assets,
                x,
                se,
                single_stack,
                &empty,
                &mut cache.rules,
            ));
        }
    }

    if single_stack && verified {
        let non_action_end = entities.len() - bank_len;
        let mut shared_order: Vec<String> = Vec::new();
        let mut shared_map: HashMap<String, Map<String, Value>> = HashMap::new();
        let mut new_rels: Vec<(String, String, String)> = Vec::new();
        for idx in 0..non_action_end {
            let kind = entities[idx]
                .get("entity_type")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_owned();
            let content = mechanisms::visible_id(&entities[idx], "content_id").map(str::to_owned);
            let power: Option<String> = match (kind.as_str(), content.as_deref()) {
                ("card", Some(c)) => assets
                    .mech_applications
                    .get(c)
                    .map(|b| b.power.clone()),
                ("power", Some(c)) => Some(c.to_owned()),
                _ => None,
            };
            let Some(pwr) = power else { continue };
            let rule_ref = format!("encoding-rule:{pwr}");
            if !shared_map.contains_key(&pwr) {
                let mut rm = Map::new();
                rm.insert("entity_type".into(), json!("power_rule"));
                rm.insert("ref".into(), json!(rule_ref));
                rm.insert("content_id".into(), json!(pwr));
                shared_map.insert(pwr.clone(), rm);
                shared_order.push(pwr.clone());
            }
            if kind == "power" {
                let raw_p = entities[idx]
                    .get("semantic_program")
                    .or_else(|| entities[idx].get("program"));
                let is_opaque = raw_p.is_none()
                    || raw_p
                        .and_then(|v| v.get("op"))
                        .and_then(|v| v.as_str())
                        == Some("OPAQUE_RULE");
                if is_opaque {
                    effects[idx] = Arc::clone(&empty);
                }
            }
            let obj_ref = if let Some(r) = entities[idx].get("ref").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
                r.to_owned()
            } else {
                let r = format!("encoding-power:{}", new_rels.len());
                entities[idx].insert("ref".into(), json!(r));
                r
            };
            new_rels.push((obj_ref, rule_ref, "uses_power_rule".into()));
        }
        let insert_at = entities.len() - bank_len;
        let rule_ents: Vec<Map<String, Value>> = shared_order
            .iter()
            .map(|p| shared_map.remove(p).unwrap())
            .collect();
        let rule_effs: Vec<Arc<Effect>> = shared_order
            .iter()
            .map(|p| shared_power_rule(assets, p, &empty, &mut cache.rules))
            .collect();
        entities.splice(insert_at..insert_at, rule_ents);
        effects.splice(insert_at..insert_at, rule_effs);
        clean.relations.extend(new_rels);
    }

    OBS_PROF_PROG_NS.fetch_add(t_obs3.elapsed().as_nanos() as u64, Ordering::Relaxed);
    let t_obs4 = Instant::now();
    let (mut entities, mut effects, relations) = if precompressed_map_progs.is_some() {
        (entities, effects, clean.relations)
    } else {
        maps::compress_map(
            assets,
            entities,
            effects,
            clean.relations,
            &selected,
            single_stack,
            &mut cache.routes,
            &mut cache.map_compress,
        )
    };
    OBS_PROF_MAP_NS.fetch_add(t_obs4.elapsed().as_nanos() as u64, Ordering::Relaxed);
    let t_obs5 = Instant::now();

    let mut action_start = entities.len() - bank_len;
    let mut refs: HashMap<String, usize> = HashMap::new();
    for (i, item) in entities.iter().enumerate() {
        if let Some(rf) = item.get("ref").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
            if refs.insert(rf.to_owned(), i).is_some() {
                return Err(format!("Duplicate public entity reference {rf}"));
            }
        }
    }

    let mut edges: Vec<(usize, usize, String)> = Vec::new();
    for (i, item) in entities.iter().enumerate() {
        for &(role, many, one) in REFERENCE_KEYS {
            if let Some(arr) = item.get(many).and_then(|v| v.as_array()) {
                for rv in arr {
                    let r = rv.as_str().unwrap_or("");
                    let &ti = refs
                        .get(r)
                        .ok_or_else(|| format!("Unresolved public {role} reference {r}"))?;
                    edges.push((i, ti, role.to_owned()));
                    edges.push((ti, i, format!("reverse_{role}")));
                }
            }
            if let Some(r) = item.get(one).and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
                let &ti = refs
                    .get(r)
                    .ok_or_else(|| format!("Unresolved public {role} reference {r}"))?;
                edges.push((i, ti, role.to_owned()));
                edges.push((ti, i, format!("reverse_{role}")));
            }
        }
    }
    for (src, card) in mechanisms::card_family_matches(&entities) {
        edges.push((src, card, "matches_card_family".into()));
        edges.push((card, src, "reverse_matches_card_family".into()));
    }
    for (s, t, role) in &relations {
        let &si = refs
            .get(s)
            .ok_or_else(|| format!("Unresolved relation source {s}"))?;
        let &ti = refs
            .get(t)
            .ok_or_else(|| format!("Unresolved relation target {t}"))?;
        edges.push((si, ti, role.clone()));
        edges.push((ti, si, format!("reverse_{role}")));
    }

    if assets.merge_cards {
        let (me, mf, mg, moved) =
            merge_cards(assets, entities, effects, edges, action_start, single_stack);
        entities = me;
        effects = mf;
        edges = mg;
        for v in refs.values_mut() {
            *v = moved[*v];
        }
        action_start = entities
            .iter()
            .position(|e| e.get("entity_type").and_then(|v| v.as_str()) == Some("action"))
            .unwrap_or(entities.len());
    }

    let mut aliases: HashMap<String, String> = HashMap::new();
    if single_stack
        && !in_combat
        && bank
            .iter()
            .any(|c| c.get("verb").and_then(|v| v.as_str()) == Some("SELECT_ONE"))
    {
        let (ge, gf, gg, gr, gb, ga) =
            group_picks(assets, entities, effects, edges, refs, action_start, bank);
        entities = ge;
        effects = gf;
        edges = gg;
        refs = gr;
        bank = gb;
        aliases = ga;
    }

    let old_count = entities.len();
    let (mut entities, effects) = entities::enrich(
        entities,
        effects,
        &refs,
        single_stack,
        assets.complex_summaries,
        &empty,
    );
    for (i, item) in entities.iter().enumerate() {
        if let Some(rf) = item.get("ref").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
            refs.entry(rf.to_owned()).or_insert(i);
        }
    }
    for i in old_count..entities.len() {
        let owner = refs[entities[i]["owner_ref"].as_str().unwrap()];
        edges.push((i, owner, "owner".into()));
        edges.push((owner, i, "reverse_owner".into()));
        for role in ["source", "target"] {
            let key = format!("{role}_refs");
            if let Some(arr) = entities[i].get(&key).and_then(|v| v.as_array()) {
                for rv in arr {
                    if let Some(r) = rv.as_str() {
                        if let Some(&ti) = refs.get(r) {
                            edges.push((i, ti, role.to_owned()));
                            edges.push((ti, i, format!("reverse_{role}")));
                        }
                    }
                }
            }
        }
    }
    if single_stack {
        let mut route_slots: HashMap<usize, Vec<usize>> = HashMap::new();
        for i in old_count..entities.len() {
            if entities[i].get("entity_type").and_then(|v| v.as_str()) == Some("route_summary") {
                let owner = refs[entities[i]["owner_ref"].as_str().unwrap()];
                route_slots.entry(owner).or_default().push(i);
            }
        }
        let mut route_links: Vec<(usize, usize)> = Vec::new();
        for (action, node, role) in &edges {
            if entities[*action].get("entity_type").and_then(|v| v.as_str()) == Some("action")
                && matches!(role.as_str(), "source" | "target" | "option")
            {
                if let Some(slots) = route_slots.get(node) {
                    for &s in slots {
                        route_links.push((*action, s));
                    }
                }
            }
        }
        for &(action, slot) in &route_links {
            edges.push((action, slot, "route_summary".into()));
        }
        for &(action, slot) in &route_links {
            edges.push((slot, action, "reverse_route_summary".into()));
        }
    }

    if verified {
        for entity in &mut entities {
            mechanisms::add_labels(assets, entity);
        }
    }

    let action_indices: Vec<usize> = entities
        .iter()
        .enumerate()
        .filter(|(_, item)| item.get("entity_type").and_then(|v| v.as_str()) == Some("action"))
        .map(|(i, _)| i)
        .collect();
    let slot_refs: Vec<String> = bank
        .iter()
        .map(|c| c["decoder_slot_ref"].as_str().unwrap_or("").to_owned())
        .collect();

    OBS_PROF_EDGES_NS.fetch_add(t_obs5.elapsed().as_nanos() as u64, Ordering::Relaxed);
    let t_obs6 = Instant::now();
    let mut tokens = if keep_debug_tokens {
        Vec::with_capacity(entities.len())
    } else {
        Vec::new()
    };
    let mut encoded_tokens = Vec::with_capacity(entities.len());
    let mut extra_cap: usize = 0;
    if keep_debug_tokens {
        for e in &entities {
            let frow = fields_of(assets, &Value::Object(e.clone()));
            for f in &frow {
                if f.name == "summary_count" && f.number[1] != 0.0 {
                    extra_cap += f.number[0] as usize;
                }
            }
            let erow = encode_row(assets, &frow);
            tokens.push(frow);
            encoded_tokens.push(erow);
        }
    } else {
        for e in &entities {
            let (erow, ex) = encode_entity_map(assets, e);
            extra_cap += ex;
            encoded_tokens.push(erow);
        }
    }
    let capacity_tokens_val = encoded_tokens.len() + extra_cap;

    let mut encoded_effects = Vec::with_capacity(effects.len());
    for eff in &effects {
        encoded_effects.push(eff.encoded(assets));
    }

    let max_tok_w = encoded_tokens.iter().map(|r| r.ids.len()).max().unwrap_or(0);
    let mut encoded_edges = Vec::with_capacity(edges.len());
    for (q, k, role) in &edges {
        let rel_id = assets.encode_relation(role);
        let ref_fid = assets.ref_field_id(role);
        encoded_edges.push([*q as i32, *k as i32, rel_id, ref_fid]);
    }
    let mut encoded_bindings = Vec::new();
    for (ti, eff) in effects.iter().enumerate() {
        for (node, ref_str, role) in &eff.bindings {
            if let Some(&src_local) = refs.get(ref_str) {
                let bfid = assets.encode_field(&format!("binding.{role}")) as i32;
                encoded_bindings.push([ti as i32, *node as i32, src_local as i32, bfid]);
            }
        }
    }
    OBS_PROF_ENCODE_NS.fetch_add(t_obs6.elapsed().as_nanos() as u64, Ordering::Relaxed);

    Ok(RustObservation {
        tokens,
        encoded_tokens,
        effects,
        encoded_effects,
        action_indices,
        slot_refs,
        slot_aliases: aliases,
        edges: if keep_debug_tokens { edges } else { Vec::new() },
        encoded_edges,
        encoded_bindings,
        max_tok_w,
        refs: if keep_debug_tokens { refs } else { HashMap::new() },
        in_combat,
        capacity_tokens_val,
    })
}
