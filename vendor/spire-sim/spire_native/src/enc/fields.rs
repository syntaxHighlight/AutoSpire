use crate::enc::blake2b::Blake2b16;
use crate::enc::vocab::EncAssets;
use serde_json::{Map, Value};

pub const NUMBER_WIDTH: usize = 8;

#[derive(Clone, Debug, PartialEq)]
pub struct Field {
    pub name: String,
    pub symbol: String,
    pub number: [f32; 4],
}

#[derive(Clone, Debug)]
pub struct EncodedRow {
    pub ids: Vec<i32>,
    pub kinds: Vec<i16>,
    pub numbers: Vec<[f32; NUMBER_WIDTH]>,
    pub digest: [u8; 16],
    pub route_slot: i32,
}

pub fn is_skip_field(k: &str) -> bool {
    matches!(
        k,
        "ref"
            | "source_ref"
            | "owner_ref"
            | "source_refs"
            | "target_refs"
            | "option_refs"
            | "selected_refs"
            | "decoder_slot_ref"
            | "candidate_ref"
            | "semantic_program"
            | "program"
            | "cards"
            | "known_masks"
            | "applicable_masks"
            | "named"
    )
}

pub fn is_stable_field(name: &str) -> bool {
    matches!(
        name,
        "entity_type"
            | "content_id"
            | "character"
            | "card_type"
            | "rarity"
            | "target_type"
            | "rule_kind"
            | "component_kind"
            | "mechanism"
    )
}

pub fn is_count_field(name: &str) -> bool {
    matches!(
        name,
        "cards_played_this_turn"
            | "attacks_played_this_turn"
            | "skills_played_this_turn"
            | "powers_played_this_turn"
            | "cards_finished_this_turn"
            | "cards_drawn_this_turn"
            | "cards_discarded_this_turn"
            | "cards_exhausted_this_turn"
            | "energy_spent_this_turn"
            | "orbs_channeled_this_combat"
            | "melody_wah_this_turn"
            | "melody_cho_this_turn"
            | "melody_ki_this_turn"
            | "available_arrows"
            | "arrow_capacity"
            | "play_series_this_turn"
            | "attacks_finished_this_turn"
            | "skills_finished_this_turn"
            | "shivs_finished_this_turn"
            | "manual_plays_finished_this_turn"
            | "extra_draws_this_turn"
            | "stars_gained_this_turn"
            | "osty_attacks_this_turn"
            | "doom_applications_this_turn"
            | "cards_finished_this_combat"
            | "ethereal_cards_finished_this_combat"
            | "status_cards_drawn_this_turn"
            | "cards_bound_this_turn"
            | "card_block_gains_this_turn"
            | "lightning_channeled_this_combat"
            | "cards_generated_this_combat"
            | "cards_drawn_this_combat"
            | "cards_exhausted_this_combat"
            | "hp_loss_events_this_combat"
            | "unblocked_hits_last_player_turn"
            | "instance_plays_this_turn"
            | "instance_plays_last_player_turn"
            | "hits_from_player_this_turn"
            | "hits_from_allies_this_turn"
            | "flashes_this_combat"
            | "flashes_this_round"
            | "counter"
            | "cost"
            | "base_cost"
            | "energy"
            | "hits"
            | "stacks"
            | "count"
            | "copies"
            | "charges"
            | "remaining"
            | "quantity"
            | "slot"
            | "position"
            | "summary_count"
    )
}

#[inline]
pub fn scalar_field(
    assets: &EncAssets,
    name: &str,
    value: &Value,
    known: bool,
    applicable: bool,
) -> Field {
    if !(known && !value.is_null() && applicable) {
        return Field {
            name: name.to_owned(),
            symbol: "<unknown>".to_owned(),
            number: [0.0, 0.0, if applicable { 1.0 } else { 0.0 }, 0.0],
        };
    }
    match value {
        Value::Number(n) => {
            let v = n.as_f64().unwrap_or(0.0) as f32;
            let mut sym = String::with_capacity(name.len() + 9);
            sym.push_str(name);
            sym.push_str("=<number>");
            Field {
                name: name.to_owned(),
                symbol: sym,
                number: [v, 1.0, 1.0, 1.0],
            }
        }
        Value::Bool(b) => {
            let sym_name =
                if name == "enchantment.mechanism" || name == "affliction.mechanism" {
                    "mechanism"
                } else {
                    name
                };
            let mut sym = String::with_capacity(sym_name.len() + 6);
            sym.push_str(sym_name);
            sym.push('=');
            sym.push_str(if *b { "True" } else { "False" });
            Field {
                name: name.to_owned(),
                symbol: sym,
                number: [0.0, 1.0, 1.0, 0.0],
            }
        }
        Value::String(s) => {
            let val_str = if name == "content_id" {
                assets.canonical_content_id(s)
            } else {
                s.as_str()
            };
            let sym_name =
                if name == "enchantment.mechanism" || name == "affliction.mechanism" {
                    "mechanism"
                } else {
                    name
                };
            let mut sym = String::with_capacity(sym_name.len() + 1 + val_str.len());
            sym.push_str(sym_name);
            sym.push('=');
            sym.push_str(val_str);
            Field {
                name: name.to_owned(),
                symbol: sym,
                number: [0.0, 1.0, 1.0, 0.0],
            }
        }
        _ => Field {
            name: name.to_owned(),
            symbol: format!("{name}={value}"),
            number: [0.0, 1.0, 1.0, 0.0],
        },
    }
}

pub fn fields_of_into(assets: &EncAssets, value: &Value, prefix: &str, out: &mut Vec<Field>) {
    let start_len = out.len();
    match value {
        Value::Object(map) => {
            let known_masks = map.get("known_masks").and_then(|v| v.as_object());
            let app_masks = map.get("applicable_masks").and_then(|v| v.as_object());
            // serde_json::Map is a BTreeMap, so keys are already sorted alphabetically!
            for (key, item) in map {
                if is_skip_field(key) {
                    continue;
                }
                let name = if prefix.is_empty() {
                    key.clone()
                } else {
                    format!("{prefix}.{key}")
                };
                let km_false = known_masks
                    .and_then(|m| m.get(key))
                    .and_then(|v| v.as_bool())
                    == Some(false);
                let am_val = app_masks.and_then(|m| m.get(key)).and_then(|v| v.as_bool());
                if am_val == Some(false) {
                    out.push(scalar_field(assets, &name, &Value::Null, false, false));
                    continue;
                }
                if km_false {
                    out.push(scalar_field(
                        assets,
                        &name,
                        &Value::Null,
                        false,
                        am_val.unwrap_or(true),
                    ));
                    continue;
                }
                match item {
                    Value::Object(sub) => {
                        let is_wrapped = sub.contains_key("value")
                            || sub.get("known").and_then(|v| v.as_bool()) == Some(false)
                            || sub.get("applicable").and_then(|v| v.as_bool()) == Some(false);
                        if is_wrapped {
                            let v = sub.get("value").unwrap_or(&Value::Null);
                            let k = sub.get("known").and_then(|x| x.as_bool()).unwrap_or(true);
                            let a = sub
                                .get("applicable")
                                .and_then(|x| x.as_bool())
                                .unwrap_or(true);
                            out.push(scalar_field(assets, &name, v, k, a));
                        } else {
                            fields_of_into(assets, item, &name, out);
                        }
                    }
                    Value::Array(_) => {
                        fields_of_into(assets, item, &name, out);
                    }
                    _ => {
                        out.push(scalar_field(assets, &name, item, true, true));
                    }
                }
            }
            if known_masks.is_some() || app_masks.is_some() {
                let mut missing: Vec<&str> = Vec::new();
                if let Some(km) = known_masks {
                    for k in km.keys() {
                        if !map.contains_key(k) {
                            missing.push(k.as_str());
                        }
                    }
                }
                if let Some(am) = app_masks {
                    for k in am.keys() {
                        if !map.contains_key(k) && !missing.contains(&k.as_str()) {
                            missing.push(k.as_str());
                        }
                    }
                }
                missing.sort_unstable();
                for key in missing {
                    let name = if prefix.is_empty() {
                        key.to_owned()
                    } else {
                        format!("{prefix}.{key}")
                    };
                    let k_flag = known_masks
                        .and_then(|m| m.get(key))
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false);
                    let a_flag = app_masks
                        .and_then(|m| m.get(key))
                        .and_then(|v| v.as_bool())
                        .unwrap_or(true);
                    let v = if k_flag { Value::Bool(true) } else { Value::Null };
                    out.push(scalar_field(assets, &name, &v, k_flag, a_flag));
                }
            }
        }
        Value::Array(arr) => {
            for item in arr {
                match item {
                    Value::Object(_) | Value::Array(_) => fields_of_into(assets, item, prefix, out),
                    _ => out.push(scalar_field(assets, prefix, item, true, true)),
                }
            }
        }
        _ => {}
    }
    if out.len() == start_len {
        let fallback = if prefix.is_empty() { "empty" } else { prefix };
        out.push(scalar_field(assets, fallback, &Value::Null, true, true));
    }
}

pub fn fields_of(assets: &EncAssets, value: &Value) -> Vec<Field> {
    let mut out = Vec::with_capacity(16);
    fields_of_into(assets, value, "", &mut out);
    out
}

#[inline]
pub fn compute_attributes(path: &str, num: [f32; 4]) -> [f32; NUMBER_WIDTH] {
    let name = path.rsplit('.').next().unwrap_or(path);
    let family = if name.contains("probability") || name.contains("ratio") {
        2.0f32
    } else if is_count_field(name) {
        1.0f32
    } else {
        0.0f32
    };
    let stable = if is_stable_field(name) { 1.0f32 } else { 0.0f32 };
    let is_etype = if name == "entity_type" { 1.0f32 } else { 0.0f32 };
    let special = if (name == "summary_count" || name == "route_slot" || name == "move_probability")
        && num[1] != 0.0
    {
        num[0]
    } else {
        0.0f32
    };
    [
        num[0], num[1], num[2], num[3], stable, family, is_etype, special,
    ]
}

/// Canonical content key for deduplicating `FieldRow` (matches `row_digest` / `_merge_cards`).
pub fn field_row_key(row: &[Field]) -> Vec<u8> {
    let mut buf = Vec::with_capacity(row.len() * 24);
    for f in row {
        buf.extend_from_slice(&(f.name.len() as u32).to_le_bytes());
        buf.extend_from_slice(f.name.as_bytes());
        buf.extend_from_slice(&(f.symbol.len() as u32).to_le_bytes());
        buf.extend_from_slice(f.symbol.as_bytes());
        for &x in &f.number {
            let clean = if x == 0.0 { 0.0f32 } else { x };
            buf.extend_from_slice(&clean.to_bits().to_le_bytes());
        }
    }
    buf
}

/// Encode a `Field` slice into `(ids: i32, kinds: i16, nums: [f32; 8])` AND exact 16-byte
/// `obs-cache` / `SharedBank` BLAKE2b digest!
pub fn encode_row(assets: &EncAssets, row: &[Field]) -> EncodedRow {
    let m = row.len();
    let mut ids = Vec::with_capacity(m);
    let mut kinds = Vec::with_capacity(m);
    let mut numbers = Vec::with_capacity(m);
    let mut route_slot = 0i32;

    for f in row {
        ids.push(assets.encode_symbol(&f.symbol));
        kinds.push(assets.encode_field(&f.name));
        numbers.push(compute_attributes(&f.name, f.number));
        if assets.single_stack && f.name == "route_slot" && route_slot == 0 {
            route_slot = f.number[0] as i32;
        }
    }

    let mut h = Blake2b16::new();
    for &id in &ids {
        h.update(&id.to_le_bytes());
    }
    for &k in &kinds {
        h.update(&k.to_le_bytes());
    }
    for arr in &numbers {
        for &v in arr {
            let clean = if v == 0.0 { 0.0f32 } else { v };
            h.update(&clean.to_le_bytes());
        }
    }
    EncodedRow {
        ids,
        kinds,
        numbers,
        digest: h.finalize(),
        route_slot,
    }
}

/// Zero-allocation fast path: encode an entity `Map<String, Value>` directly into `(EncodedRow, summary_count_extra)`
/// without cloning the map or allocating intermediate `Vec<Field>` / per-field `String`s!
pub fn encode_entity_map(assets: &EncAssets, map: &Map<String, Value>) -> (EncodedRow, usize) {
    struct EncBuf<'a> {
        assets: &'a EncAssets,
        ids: Vec<i32>,
        kinds: Vec<i16>,
        numbers: Vec<[f32; NUMBER_WIDTH]>,
        route_slot: i32,
        summary_extra: usize,
        sym_scratch: String,
    }
    impl<'a> EncBuf<'a> {
        #[inline]
        fn push_scalar(&mut self, name: &str, value: &Value, known: bool, applicable: bool) {
            let (sym_id, num4) = if !(known && !value.is_null() && applicable) {
                (
                    self.assets.encode_symbol("<unknown>"),
                    [0.0f32, 0.0, if applicable { 1.0 } else { 0.0 }, 0.0],
                )
            } else {
                match value {
                    Value::Number(n) => {
                        let v = n.as_f64().unwrap_or(0.0) as f32;
                        self.sym_scratch.clear();
                        self.sym_scratch.push_str(name);
                        self.sym_scratch.push_str("=<number>");
                        (
                            self.assets.encode_symbol(&self.sym_scratch),
                            [v, 1.0, 1.0, 1.0],
                        )
                    }
                    Value::Bool(b) => {
                        let sym_name =
                            if name == "enchantment.mechanism" || name == "affliction.mechanism" {
                                "mechanism"
                            } else {
                                name
                            };
                        self.sym_scratch.clear();
                        self.sym_scratch.push_str(sym_name);
                        self.sym_scratch.push('=');
                        self.sym_scratch.push_str(if *b { "True" } else { "False" });
                        (
                            self.assets.encode_symbol(&self.sym_scratch),
                            [0.0, 1.0, 1.0, 0.0],
                        )
                    }
                    Value::String(s) => {
                        let val_str = if name == "content_id" {
                            self.assets.canonical_content_id(s)
                        } else {
                            s.as_str()
                        };
                        let sym_name =
                            if name == "enchantment.mechanism" || name == "affliction.mechanism" {
                                "mechanism"
                            } else {
                                name
                            };
                        self.sym_scratch.clear();
                        self.sym_scratch.push_str(sym_name);
                        self.sym_scratch.push('=');
                        self.sym_scratch.push_str(val_str);
                        (
                            self.assets.encode_symbol(&self.sym_scratch),
                            [0.0, 1.0, 1.0, 0.0],
                        )
                    }
                    _ => {
                        self.sym_scratch.clear();
                        use std::fmt::Write;
                        let _ = write!(&mut self.sym_scratch, "{name}={value}");
                        (
                            self.assets.encode_symbol(&self.sym_scratch),
                            [0.0, 1.0, 1.0, 0.0],
                        )
                    }
                }
            };
            self.ids.push(sym_id);
            self.kinds.push(self.assets.encode_field(name));
            self.numbers.push(compute_attributes(name, num4));
            if self.assets.single_stack && name == "route_slot" && self.route_slot == 0 {
                self.route_slot = num4[0] as i32;
            }
            if name == "summary_count" && num4[1] != 0.0 {
                self.summary_extra += num4[0] as usize;
            }
        }

        fn visit_map(&mut self, map: &Map<String, Value>, prefix: &mut String) {
            let start_len = self.ids.len();
            let known_masks = map.get("known_masks").and_then(|v| v.as_object());
            let app_masks = map.get("applicable_masks").and_then(|v| v.as_object());
            let base_len = prefix.len();
            for (key, item) in map {
                if is_skip_field(key) {
                    continue;
                }
                prefix.truncate(base_len);
                if base_len > 0 {
                    prefix.push('.');
                }
                prefix.push_str(key);

                let km_false = known_masks
                    .and_then(|m| m.get(key))
                    .and_then(|v| v.as_bool())
                    == Some(false);
                let am_val = app_masks.and_then(|m| m.get(key)).and_then(|v| v.as_bool());
                if am_val == Some(false) {
                    self.push_scalar(prefix, &Value::Null, false, false);
                    continue;
                }
                if km_false {
                    self.push_scalar(prefix, &Value::Null, false, am_val.unwrap_or(true));
                    continue;
                }
                match item {
                    Value::Object(sub) => {
                        let is_wrapped = sub.contains_key("value")
                            || sub.get("known").and_then(|v| v.as_bool()) == Some(false)
                            || sub.get("applicable").and_then(|v| v.as_bool()) == Some(false);
                        if is_wrapped {
                            let v = sub.get("value").unwrap_or(&Value::Null);
                            let k = sub.get("known").and_then(|x| x.as_bool()).unwrap_or(true);
                            let a = sub
                                .get("applicable")
                                .and_then(|x| x.as_bool())
                                .unwrap_or(true);
                            self.push_scalar(prefix, v, k, a);
                        } else {
                            self.visit_map(sub, prefix);
                        }
                    }
                    Value::Array(arr) => {
                        self.visit_arr(arr, prefix);
                    }
                    _ => {
                        self.push_scalar(prefix, item, true, true);
                    }
                }
            }
            if known_masks.is_some() || app_masks.is_some() {
                let mut missing: Vec<&str> = Vec::new();
                if let Some(km) = known_masks {
                    for k in km.keys() {
                        if !map.contains_key(k) {
                            missing.push(k.as_str());
                        }
                    }
                }
                if let Some(am) = app_masks {
                    for k in am.keys() {
                        if !map.contains_key(k) && !missing.contains(&k.as_str()) {
                            missing.push(k.as_str());
                        }
                    }
                }
                missing.sort_unstable();
                for key in missing {
                    prefix.truncate(base_len);
                    if base_len > 0 {
                        prefix.push('.');
                    }
                    prefix.push_str(key);
                    let k_flag = known_masks
                        .and_then(|m| m.get(key))
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false);
                    let a_flag = app_masks
                        .and_then(|m| m.get(key))
                        .and_then(|v| v.as_bool())
                        .unwrap_or(true);
                    let v = if k_flag { Value::Bool(true) } else { Value::Null };
                    self.push_scalar(prefix, &v, k_flag, a_flag);
                }
            }
            prefix.truncate(base_len);
            if self.ids.len() == start_len {
                let fallback = if prefix.is_empty() { "empty" } else { prefix.as_str() };
                self.push_scalar(fallback, &Value::Null, true, true);
            }
        }

        fn visit_arr(&mut self, arr: &[Value], prefix: &mut String) {
            let start_len = self.ids.len();
            for item in arr {
                match item {
                    Value::Object(sub) => self.visit_map(sub, prefix),
                    Value::Array(sub) => self.visit_arr(sub, prefix),
                    _ => self.push_scalar(prefix, item, true, true),
                }
            }
            if self.ids.len() == start_len {
                let fallback = if prefix.is_empty() { "empty" } else { prefix.as_str() };
                self.push_scalar(fallback, &Value::Null, true, true);
            }
        }
    }

    let mut buf = EncBuf {
        assets,
        ids: Vec::with_capacity(map.len() + 4),
        kinds: Vec::with_capacity(map.len() + 4),
        numbers: Vec::with_capacity(map.len() + 4),
        route_slot: 0,
        summary_extra: 0,
        sym_scratch: String::with_capacity(64),
    };
    let mut prefix = String::with_capacity(32);
    buf.visit_map(map, &mut prefix);

    let mut h = Blake2b16::new();
    for &id in &buf.ids {
        h.update(&id.to_le_bytes());
    }
    for &k in &buf.kinds {
        h.update(&k.to_le_bytes());
    }
    for arr in &buf.numbers {
        for &v in arr {
            let clean = if v == 0.0 { 0.0f32 } else { v };
            h.update(&clean.to_le_bytes());
        }
    }
    (
        EncodedRow {
            ids: buf.ids,
            kinds: buf.kinds,
            numbers: buf.numbers,
            digest: h.finalize(),
            route_slot: buf.route_slot,
        },
        buf.summary_extra,
    )
}
