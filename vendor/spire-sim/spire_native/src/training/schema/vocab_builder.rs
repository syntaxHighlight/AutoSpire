//! Default Vocabulary Builder (Rust SSOT + Optional Ablation Overrides).
//!
//! Structured in 4 sequential stages:
//! 1. Snapshot reading & catalog merging (`load_snapshots_and_catalog`)
//! 2. Mechanism review parsing & validation (`resolve_mechanisms`)
//! 3. Numeric/category feature generation & 1-indexed ID allocation (`allocate_feature_indices`)
//! 4. Policy compilation, canonical JSON serialization & Vocabulary assembly (`serialize_and_assemble_vocabulary`)

use super::symbols::{
    DEFAULT_ANCHORS, DEFAULT_NUMERIC_RULES, DEFAULT_SCALED_LOG_DIVISOR, DEFAULT_TRANSFORM,
    ENTITY_KINDS, ENUM_CATEGORIES, FLAGS, MEMORY_FIELDS, NATIVE_VERBS, NA_FIELDS, NUMERIC_FIELDS,
    UNKNOWN_FIELDS, Operation, Relation, Role, Section,
};
use super::{default_scene_policy_json, sha256_hex};
use crate::sim::{catalogs, ADAPTER, GAME};
use crate::training::scene::ScenePolicy;
use crate::training::{SymbolHasher, Vocabulary};
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::Path;
use std::sync::{Arc, OnceLock};

#[cfg_attr(not(feature = "python"), allow(dead_code))]
pub(crate) struct VocabularySummary {
    pub vocabulary_id: String,
    pub table_size: usize,
    pub definitions: Vec<String>,
    pub moves: Vec<String>,
    pub metadata_json: String,
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct ScenePolicyOverrides {
    combat_hidden_sections: Option<Vec<String>>,
    noncombat_hidden_sections: Option<Vec<String>>,
    count_fold_sections: Option<Vec<String>>,
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct VocabOverrides {
    transforms: Option<HashMap<String, String>>,
    anchors: Option<HashMap<String, Vec<f64>>>,
    scaled_log_divisor: Option<f64>,
    scene_policy: Option<ScenePolicyOverrides>,
    mechanisms_enabled: Option<bool>,
}

fn resolve_section_names(names: &[String], field: &str) -> Result<Vec<u32>, String> {
    let mut ids = Vec::with_capacity(names.len());
    for name in names {
        let Some(idx) = Section::NAMES.iter().position(|&s| s == name.as_str()) else {
            return Err(format!(
                "Unknown section {name:?} in scene_policy.{field}; valid sections: {:?}",
                Section::NAMES
            ));
        };
        let id = idx as u32;
        if !ids.contains(&id) {
            ids.push(id);
        }
    }
    Ok(ids)
}

fn read_snapshot(fork_dir: &Path, suffix: &str) -> Result<Value, String> {
    let path = fork_dir
        .join("versions")
        .join(format!("{GAME}{suffix}.json"));
    let bytes = std::fs::read(&path)
        .map_err(|e| format!("Failed to read snapshot {}: {e}", path.display()))?;
    serde_json::from_slice(&bytes)
        .map_err(|e| format!("Failed to parse snapshot {}: {e}", path.display()))
}

fn require_prefix(kind: &str, key: &str, origin: &str) -> Result<(), String> {
    if !key.starts_with(kind) || !key[kind.len()..].starts_with('.') {
        return Err(format!("{origin}: expected {kind} ID, got {key:?}"));
    }
    Ok(())
}

fn is_valid_identifier(s: &str) -> bool {
    let mut chars = s.chars();
    match chars.next() {
        Some(c) if c.is_ascii_lowercase() => {}
        _ => return false,
    }
    chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
}

fn parse_mechanisms(
    bytes: &[u8],
) -> Result<HashMap<String, Vec<BTreeMap<String, String>>>, String> {
    let data: Value =
        serde_json::from_slice(bytes).map_err(|e| format!("Invalid mechanisms JSON: {e}"))?;
    let obj = data
        .as_object()
        .ok_or_else(|| "Mechanisms payload must be a JSON object".to_string())?;
    if obj.get("game").and_then(Value::as_str) != Some(GAME) {
        return Err("Mechanism review game does not match the Rust simulator".into());
    }
    if obj.get("adapter").and_then(Value::as_str) != Some(ADAPTER) {
        return Err("Mechanism review adapter does not match the Rust simulator".into());
    }
    let reviews = obj
        .get("reviews")
        .and_then(Value::as_object)
        .ok_or_else(|| "Mechanisms payload missing reviews object".to_string())?;

    let mut result: HashMap<String, Vec<BTreeMap<String, String>>> = HashMap::new();
    for (key, review_val) in reviews {
        let review = review_val
            .as_object()
            .ok_or_else(|| format!("{key}: review entry must be an object"))?;
        let status = review
            .get("status")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("{key}: missing review status"))?;
        if status == "unreviewed" {
            continue;
        }
        let rule = review
            .get("rule")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let effects_arr = review
            .get("effects")
            .and_then(Value::as_array)
            .ok_or_else(|| format!("{key}: missing effects array"))?;
        if (status != "partial" && status != "reviewed")
            || rule.is_empty()
            || (status == "partial" && effects_arr.is_empty())
        {
            return Err(format!("{key}: incomplete mechanism review"));
        }
        let mut parsed_effects = Vec::with_capacity(effects_arr.len());
        for eff_val in effects_arr {
            let eff_obj = eff_val
                .as_object()
                .ok_or_else(|| format!("{key}: invalid public effect"))?;
            for req in ["operation", "trigger", "target"] {
                if !eff_obj.contains_key(req) {
                    return Err(format!("{key}: invalid public effect"));
                }
            }
            let mut map = BTreeMap::new();
            for (field, val) in eff_obj {
                if !matches!(
                    field.as_str(),
                    "operation" | "trigger" | "target" | "parameter" | "object" | "condition"
                ) {
                    return Err(format!("{key}: invalid public effect"));
                }
                let s = val
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| format!("{key}: invalid public effect field {field:?}"))?;
                if matches!(
                    field.as_str(),
                    "operation" | "trigger" | "target" | "condition"
                ) && !is_valid_identifier(s)
                {
                    return Err(format!("{key}: invalid mechanism tag {field}={s:?}"));
                }
                map.insert(field.clone(), s.to_string());
            }
            parsed_effects.push(map);
        }
        result.insert(key.clone(), parsed_effects);
    }
    Ok(result)
}

struct SnapshotCatalog {
    def_set: BTreeSet<String>,
    definitions: Vec<String>,
    moves: Vec<String>,
    stat_names: BTreeSet<String>,
    categories: BTreeMap<String, BTreeSet<String>>,
}

/// Stage 1: Read & verify pinned Rust snapshots in `fork_dir/versions/` and merge with embedded catalogs.
fn load_snapshots_and_catalog(fork_dir: &Path) -> Result<SnapshotCatalog, String> {
    let manifest = read_snapshot(fork_dir, "")?;
    let cards = read_snapshot(fork_dir, ".cards")?;
    let actors = read_snapshot(fork_dir, ".actors")?;
    let characters = read_snapshot(fork_dir, ".characters")?;
    let rooms = read_snapshot(fork_dir, ".rooms")?;
    let rewards = read_snapshot(fork_dir, ".rewards")?;

    if manifest.get("assembly_sha256").and_then(Value::as_str) != Some(GAME)
        || actors.get("game").and_then(Value::as_str) != Some(GAME)
        || rooms.get("game").and_then(Value::as_str) != Some(GAME)
    {
        return Err("Rust GAME and inventory snapshot identities disagree".into());
    }

    let chars_obj = characters
        .as_object()
        .ok_or_else(|| "characters snapshot must be an object".to_string())?;
    let rewards_obj = rewards
        .as_object()
        .ok_or_else(|| "rewards snapshot must be an object".to_string())?;
    let rooms_relics_obj = rooms
        .get("relics")
        .and_then(Value::as_object)
        .ok_or_else(|| "rooms.relics must be an object".to_string())?;
    let char_keys: BTreeSet<&str> = chars_obj.keys().map(String::as_str).collect();
    let reward_keys: BTreeSet<&str> = rewards_obj.keys().map(String::as_str).collect();
    let room_relic_keys: BTreeSet<&str> = rooms_relics_obj.keys().map(String::as_str).collect();
    if char_keys != reward_keys || char_keys != room_relic_keys {
        return Err("Character, reward and relic pools disagree".into());
    }

    let mut inv_sources: BTreeSet<String> = BTreeSet::new();
    let mut add_source = |kind: &str, key: &str, origin: &str| -> Result<(), String> {
        require_prefix(kind, key, origin)?;
        inv_sources.insert(key.to_string());
        Ok(())
    };

    if let Some(cards_obj) = cards.as_object() {
        for key in cards_obj.keys() {
            add_source("CARD", key, "cards")?;
        }
    }
    let mut power_stats: BTreeSet<String> = BTreeSet::new();
    if let Some(powers_obj) = actors.get("powers").and_then(Value::as_object) {
        for (key, power) in powers_obj {
            if power.get("id").and_then(Value::as_str) != Some(key.as_str()) {
                return Err(format!("Inconsistent power ID: {key}"));
            }
            add_source("POWER", key, "actors.powers")?;
            if let Some(stats_obj) = power.get("stats").and_then(Value::as_object) {
                for (k, v) in stats_obj {
                    if v.is_number() {
                        power_stats.insert(k.clone());
                    }
                }
            }
        }
    }
    let mut moves_set: BTreeSet<String> = BTreeSet::from(["STUNNED".to_string()]);
    let mut intents_set: BTreeSet<String> = BTreeSet::new();
    if let Some(moves_obj) = actors.get("moves").and_then(Value::as_object) {
        for (monster, skills_val) in moves_obj {
            add_source("MONSTER", monster, "actors.moves")?;
            let short = monster.strip_prefix("MONSTER.").unwrap_or(monster);
            if let Some(skills) = skills_val.as_object() {
                for (name, intent_list) in skills {
                    moves_set.insert(format!("MOVE:{short}.{name}"));
                    if let Some(arr) = intent_list.as_array() {
                        for intent in arr.iter().filter_map(Value::as_str) {
                            intents_set.insert(intent.to_string());
                        }
                    }
                }
            }
        }
    }
    for (character, start) in chars_obj {
        add_source("CHARACTER", character, "characters")?;
        if let Some(deck) = start.get("deck").and_then(Value::as_array) {
            for card in deck.iter().filter_map(Value::as_str) {
                add_source("CARD", card, "characters.deck")?;
            }
        }
        if let Some(relics) = start.get("relics").and_then(Value::as_array) {
            for relic in relics.iter().filter_map(Value::as_str) {
                add_source("RELIC", relic, "characters.relics")?;
            }
        }
        if let Some(items) = rooms_relics_obj.get(character).and_then(Value::as_array) {
            for item in items {
                if let Some(id) = item.get("id").and_then(Value::as_str) {
                    add_source("RELIC", id, "rooms.relics")?;
                }
            }
        }
        if let Some(rew) = rewards_obj.get(character) {
            for (pool, kind) in [("cards", "CARD"), ("potions", "POTION")] {
                if let Some(arr) = rew.get(pool).and_then(Value::as_array) {
                    for item in arr {
                        if let Some(id) = item.get("id").and_then(Value::as_str) {
                            add_source(kind, id, &format!("rewards.{pool}"))?;
                        }
                    }
                }
            }
        }
    }
    if let Some(arr) = rooms.get("shared_relics").and_then(Value::as_array) {
        for item in arr {
            if let Some(id) = item.get("id").and_then(Value::as_str) {
                add_source("RELIC", id, "rooms.shared_relics")?;
            }
        }
    }
    if let Some(arr) = rooms.get("shared_ancients").and_then(Value::as_array) {
        for event in arr.iter().filter_map(Value::as_str) {
            add_source("EVENT", event, "rooms.shared_ancients")?;
        }
    }
    if let Some(acts) = rooms.get("acts").and_then(Value::as_object) {
        for (act, pools) in acts {
            add_source("ACT", act, "rooms.acts")?;
            for pool in ["ancients", "events"] {
                if let Some(arr) = pools.get(pool).and_then(Value::as_array) {
                    for event in arr.iter().filter_map(Value::as_str) {
                        add_source("EVENT", event, &format!("rooms.{pool}"))?;
                    }
                }
            }
            for pool in ["weak", "normal", "elite"] {
                if let Some(arr) = pools.get(pool).and_then(Value::as_array) {
                    for enc in arr {
                        if let Some(id) = enc.get("id").and_then(Value::as_str) {
                            add_source("ENCOUNTER", id, &format!("rooms.{pool}"))?;
                        }
                    }
                }
            }
            if let Some(arr) = pools.get("bosses").and_then(Value::as_array) {
                for enc in arr.iter().filter_map(Value::as_str) {
                    add_source("ENCOUNTER", enc, "rooms.bosses")?;
                }
            }
        }
    }

    let c = catalogs();
    let mut def_set: BTreeSet<String> = c
        .cards
        .keys()
        .chain(c.items.keys())
        .chain(c.event_baselines.keys())
        .chain(c.event_names.values())
        .cloned()
        .collect();
    def_set.extend(crate::sim::campaign::training_model_ids());
    for key in inv_sources {
        if !key.starts_with("ACT.") {
            def_set.insert(key);
        }
    }
    let definitions: Vec<String> = def_set.iter().cloned().collect();
    let moves: Vec<String> = moves_set.into_iter().collect();

    let mut stat_names: BTreeSet<String> = BTreeSet::from(["passive".into(), "evoke".into()]);
    stat_names.extend(power_stats);
    let mut categories: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    categories.insert("intent".into(), intents_set);

    for face in c
        .cards
        .values()
        .flatten()
        .map(|t| &t.face)
        .chain(c.items.values())
    {
        if let Some(values) = face.get("stats").and_then(Value::as_object) {
            for (k, v) in values {
                if v.is_number() {
                    stat_names.insert(k.clone());
                }
            }
        }
        for field in [
            "card_type",
            "rarity",
            "target_type",
            "keywords",
            "card_family",
            "growth_scope",
            "melodies",
            "rider_effect",
            "usage",
            "relic_status",
        ] {
            match face.get(field) {
                Some(Value::String(s)) => {
                    categories.entry(field.into()).or_default().insert(s.clone());
                }
                Some(Value::Array(a)) => {
                    categories
                        .entry(field.into())
                        .or_default()
                        .extend(a.iter().filter_map(Value::as_str).map(String::from));
                }
                _ => {}
            }
        }
    }
    for (key, vars) in &c.event_templates {
        categories
            .entry("variable".into())
            .or_default()
            .extend(vars.iter().cloned());
        if key == "PROCEED.title" || key == "PROCEED.description" {
            categories
                .entry("option".into())
                .or_default()
                .insert("PROCEED".into());
        }
        if key == "TRIAL.trialFormat" {
            categories
                .entry("page_key".into())
                .or_default()
                .insert("TRIAL.trialFormat".into());
        }
        if let Some((name, _)) = key.rsplit_once('.') {
            if name.contains(".options.") {
                categories
                    .entry("option".into())
                    .or_default()
                    .insert(name.into());
            } else if name.contains(".pages.") {
                categories
                    .entry("page_key".into())
                    .or_default()
                    .insert(name.into());
            }
        }
    }
    for (title, cid) in &c.event_names {
        if matches!(
            cid.as_str(),
            "RELIC.BING_BONG" | "RELIC.MR_STRUGGLES" | "RELIC.DAUGHTER_OF_THE_WIND"
        ) {
            categories
                .entry("option".into())
                .or_default()
                .insert(title.clone());
        }
    }
    for def in &def_set {
        if def.starts_with("ENCOUNTER.") {
            categories
                .entry("last_elite".into())
                .or_default()
                .insert(def.clone());
        }
    }

    Ok(SnapshotCatalog {
        def_set,
        definitions,
        moves,
        stat_names,
        categories,
    })
}

/// Stage 2: Parse & validate mechanisms against native catalog definitions, collecting effect stat names.
fn resolve_mechanisms(
    mechanisms_enabled: bool,
    mechanisms_json: Option<&[u8]>,
    def_set: &BTreeSet<String>,
    stat_names: &mut BTreeSet<String>,
) -> Result<HashMap<String, Vec<BTreeMap<String, String>>>, String> {
    let effects = if mechanisms_enabled {
        match mechanisms_json {
            Some(bytes) => parse_mechanisms(bytes)?,
            None => HashMap::new(),
        }
    } else {
        HashMap::new()
    };

    let mut missing_sources = Vec::new();
    for (source, records) in &effects {
        if !def_set.contains(source) {
            missing_sources.push(source.clone());
        }
        for record in records {
            if let Some(obj) = record.get("object") {
                if !def_set.contains(obj) {
                    return Err(format!(
                        "Effect object {obj:?} on {source} absent from native catalog"
                    ));
                }
            }
            if let Some(param) = record.get("parameter") {
                stat_names.insert(param.clone());
            }
        }
    }
    if !missing_sources.is_empty() {
        missing_sources.sort();
        return Err(format!(
            "Effect sources absent from native catalog: {missing_sources:?}"
        ));
    }
    Ok(effects)
}

struct AllocatedIndices {
    anchors: BTreeMap<String, Vec<f64>>,
    scaled_log_divisor: f64,
    numeric: BTreeMap<String, String>,
    categories: BTreeMap<String, BTreeSet<String>>,
    ids_map: HashMap<String, u32, SymbolHasher>,
    ids_json: Map<String, Value>,
    table_size: usize,
}

/// Stage 3: Build numeric rules, complete categories & features, and assign deterministic 1-indexed IDs.
fn allocate_feature_indices(
    definitions: &[String],
    stat_names: &BTreeSet<String>,
    mut categories: BTreeMap<String, BTreeSet<String>>,
    effects: &HashMap<String, Vec<BTreeMap<String, String>>>,
    overrides: &mut VocabOverrides,
) -> Result<AllocatedIndices, String> {
    let mut anchors: BTreeMap<String, Vec<f64>> = DEFAULT_ANCHORS
        .iter()
        .map(|(k, v)| ((*k).to_string(), v.to_vec()))
        .collect();
    if let Some(override_anchors) = overrides.anchors.take() {
        for (name, vals) in override_anchors {
            anchors.insert(name, vals);
        }
    }
    for (name, values) in &anchors {
        if values.len() < 2
            || values.iter().any(|x| !x.is_finite())
            || values.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return Err(format!("Invalid two_hot anchor profile {name}"));
        }
    }

    let scaled_log_divisor = overrides
        .scaled_log_divisor
        .unwrap_or(DEFAULT_SCALED_LOG_DIVISOR);
    if !scaled_log_divisor.is_finite() || scaled_log_divisor <= 0.0 {
        return Err("Invalid scaled_log_divisor".into());
    }

    let default_rules: HashMap<&str, &str> = DEFAULT_NUMERIC_RULES.iter().copied().collect();
    let mut numeric: BTreeMap<String, String> = BTreeMap::new();
    for &field in NUMERIC_FIELDS {
        let transform = default_rules
            .get(field)
            .copied()
            .unwrap_or(DEFAULT_TRANSFORM);
        numeric.insert(field.to_string(), transform.to_string());
    }
    for &(_, content, scope) in MEMORY_FIELDS {
        let transform = if content == "run_counter" {
            DEFAULT_TRANSFORM
        } else {
            "linear"
        };
        numeric.insert(format!("memory.{scope}"), transform.to_string());
    }
    for name in stat_names {
        let field = format!("stats.{name}");
        let transform = default_rules
            .get(field.as_str())
            .copied()
            .unwrap_or(DEFAULT_TRANSFORM);
        numeric.insert(field, transform.to_string());
    }
    if let Some(override_transforms) = overrides.transforms.take() {
        let mut unknown = Vec::new();
        for key in override_transforms.keys() {
            if !numeric.contains_key(key) {
                unknown.push(key.clone());
            }
        }
        if !unknown.is_empty() {
            unknown.sort();
            return Err(format!("Unknown numeric fields: {unknown:?}"));
        }
        for (k, v) in override_transforms {
            numeric.insert(k, v);
        }
    }
    for (field, transform) in &numeric {
        if let Some(profile) = transform.strip_prefix("two_hot:") {
            if !anchors.contains_key(profile) {
                return Err(format!(
                    "Unknown two_hot anchor profile {profile} for {field}"
                ));
            }
        } else if !matches!(
            transform.as_str(),
            "linear" | "signed_log" | "scaled_signed_log"
        ) {
            return Err(format!("Unknown numeric transform {field}: {transform}"));
        }
    }

    {
        let page_keys = categories.entry("page_key".into()).or_default();
        for def in definitions {
            if let Some(ev) = def.strip_prefix("EVENT.") {
                page_keys.insert(format!("{ev}.pages.INITIAL"));
            }
        }
    }
    for &(cat, vals) in ENUM_CATEGORIES {
        let entry = categories.entry(cat.into()).or_default();
        for &v in vals {
            entry.insert(v.into());
        }
    }
    for &flag in FLAGS {
        let entry = categories.entry(flag.into()).or_default();
        entry.clear();
        entry.insert("true".into());
        entry.insert("false".into());
    }

    let na_set: HashSet<&str> = NA_FIELDS.iter().copied().collect();
    let unknown_set: HashSet<&str> = UNKNOWN_FIELDS.iter().copied().collect();

    let mut features: BTreeSet<String> = ENTITY_KINDS
        .iter()
        .map(|k| format!("kind:{k}"))
        .collect();
    for &(kind, _, _) in MEMORY_FIELDS {
        features.insert(format!("kind:{kind}"));
    }
    for (key, vals) in &categories {
        features.insert(format!("cat:{key}:?"));
        for v in vals {
            features.insert(format!("cat:{key}:{v}"));
        }
    }
    for (field, transform) in &numeric {
        features.insert(format!("num:{field}"));
        features.insert(format!("state:{field}:zero"));
        if na_set.contains(field.as_str()) || field.starts_with("memory.") {
            features.insert(format!("state:{field}:na"));
        }
        if unknown_set.contains(field.as_str()) || field.starts_with("memory.") {
            features.insert(format!("state:{field}:unknown"));
        }
        if let Some(profile) = transform.strip_prefix("two_hot:") {
            if let Some(bins) = anchors.get(profile) {
                for k in 0..bins.len() {
                    features.insert(format!("num:{field}:bin:{k}"));
                }
            }
        }
    }
    for records in effects.values() {
        for record in records {
            for (k, v) in record {
                if k != "parameter" && k != "object" {
                    features.insert(format!("effect:{k}:{v}"));
                }
            }
        }
    }

    // Assign 1-indexed IDs (def:* then sorted features)
    let mut ids_map: HashMap<String, u32, SymbolHasher> = HashMap::with_capacity_and_hasher(
        definitions.len() + features.len(),
        SymbolHasher::default(),
    );
    let mut ids_json: Map<String, Value> = Map::new();
    let mut next_id: u32 = 1;
    for def in definitions {
        let sym = format!("def:{def}");
        ids_map.insert(sym.clone(), next_id);
        ids_json.insert(sym, json!(next_id));
        next_id += 1;
    }
    for feat in &features {
        ids_map.insert(feat.clone(), next_id);
        ids_json.insert(feat.clone(), json!(next_id));
        next_id += 1;
    }
    let table_size = next_id as usize;

    Ok(AllocatedIndices {
        anchors,
        scaled_log_divisor,
        numeric,
        categories,
        ids_map,
        ids_json,
        table_size,
    })
}

/// Stage 4: Compile ScenePolicy, serialize canonical metadata JSON, and assemble `Vocabulary`.
fn serialize_and_assemble_vocabulary(
    definitions: Vec<String>,
    moves: Vec<String>,
    effects: HashMap<String, Vec<BTreeMap<String, String>>>,
    allocated: AllocatedIndices,
    scene_policy_overrides: Option<ScenePolicyOverrides>,
) -> Result<(Vocabulary, VocabularySummary), String> {
    let mut scene_policy = default_scene_policy_json();
    if let Some(sp) = scene_policy_overrides {
        if let Some(secs) = sp.combat_hidden_sections {
            scene_policy.combat_hidden_sections =
                resolve_section_names(&secs, "combat_hidden_sections")?;
        }
        if let Some(secs) = sp.noncombat_hidden_sections {
            scene_policy.noncombat_hidden_sections =
                resolve_section_names(&secs, "noncombat_hidden_sections")?;
        }
        if let Some(secs) = sp.count_fold_sections {
            scene_policy.count_fold_sections =
                resolve_section_names(&secs, "count_fold_sections")?;
        }
    }
    let mut compiled_policy = ScenePolicy::try_from_json(&scene_policy)?;

    let sections_map: HashMap<String, u32, SymbolHasher> = Section::ALL
        .iter()
        .map(|s| (s.as_str().to_string(), s.as_u32()))
        .collect();
    let roles_map: HashMap<String, u32, SymbolHasher> = Role::ALL
        .iter()
        .map(|r| (r.as_str().to_string(), r.as_u32()))
        .collect();
    let relations_map: HashMap<String, u32, SymbolHasher> = Relation::ALL
        .iter()
        .map(|r| (r.as_str().to_string(), r.as_u32()))
        .collect();
    let moves_map: HashMap<String, u32, SymbolHasher> = moves
        .iter()
        .enumerate()
        .map(|(i, m)| (m.clone(), i as u32))
        .collect();
    let verbs_map: HashMap<String, u32, SymbolHasher> = NATIVE_VERBS
        .iter()
        .map(|(v, op)| ((*v).to_string(), op.as_u32()))
        .collect();

    let transforms_map: HashMap<String, String, SymbolHasher> = allocated
        .numeric
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let anchors_map: HashMap<String, Vec<f64>, SymbolHasher> = allocated
        .anchors
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let categories_set: HashSet<String, SymbolHasher> =
        allocated.categories.keys().cloned().collect();

    // Canonical metadata JSON (same format as install() payload)
    let effects_btree: BTreeMap<&String, &Vec<BTreeMap<String, String>>> =
        effects.iter().collect();
    let sections_btree: BTreeMap<&str, u32> = Section::ALL
        .iter()
        .map(|s| (s.as_str(), s.as_u32()))
        .collect();
    let roles_btree: BTreeMap<&str, u32> = Role::ALL
        .iter()
        .map(|r| (r.as_str(), r.as_u32()))
        .collect();
    let relations_btree: BTreeMap<&str, u32> = Relation::ALL
        .iter()
        .map(|r| (r.as_str(), r.as_u32()))
        .collect();
    let moves_btree: BTreeMap<&String, u32> = moves
        .iter()
        .enumerate()
        .map(|(i, m)| (m, i as u32))
        .collect();
    let verbs_btree: BTreeMap<&str, u32> = NATIVE_VERBS
        .iter()
        .map(|(v, op)| (*v, op.as_u32()))
        .collect();
    let scene_policy_val = json!({
        "version": scene_policy.version,
        "combat_section": scene_policy.combat_section,
        "map_nodes_section": scene_policy.map_nodes_section,
        "combat_hidden_sections": scene_policy.combat_hidden_sections,
        "noncombat_hidden_sections": scene_policy.noncombat_hidden_sections,
        "map_origin_relation": scene_policy.map_origin_relation,
        "map_child_relation": scene_policy.map_child_relation,
        "target_preview_role": scene_policy.target_preview_role,
        "leaf_fold_kinds": scene_policy.leaf_fold_kinds,
        "owner_bind_kinds": scene_policy.owner_bind_kinds,
        "preview_source_edges": scene_policy.preview_source_edges,
        "preview_target_edges": scene_policy.preview_target_edges,
        "count_fold_sections": scene_policy.count_fold_sections,
        "travel_operation": scene_policy.travel_operation,
        "row_role": scene_policy.row_role,
        "col_role": scene_policy.col_role,
    });
    let plan_val = json!({
        "game": GAME,
        "adapter": ADAPTER,
        "rules": env!("SPIRE_RULESET_SHA256"),
        "ids": Value::Object(allocated.ids_json),
        "transforms": allocated.numeric,
        "anchors": allocated.anchors,
        "scaled_log_divisor": allocated.scaled_log_divisor,
        "categories": allocated.categories.keys().collect::<Vec<_>>(),
        "effects": effects_btree,
        "sections": sections_btree,
        "roles": roles_btree,
        "relations": relations_btree,
        "moves": moves_btree,
        "verbs": verbs_btree,
        "operations": Operation::NAMES,
        "scene_policy": scene_policy_val,
    });
    let metadata_json =
        serde_json::to_string(&plan_val).map_err(|e| format!("Failed to serialize vocab: {e}"))?;
    let vocabulary_id = sha256_hex(metadata_json.as_bytes());

    compiled_policy.set_vocab_tables(&allocated.ids_map, &roles_map, &relations_map);
    let role_ids = OnceLock::new();
    let _ = role_ids.set(Vocabulary::resolve_role_ids(&roles_map));
    let vocab = Vocabulary {
        identity: Arc::new(()),
        projection: OnceLock::new(),
        compiled_scene_policy: OnceLock::new(),
        role_ids,
        game: GAME.to_string(),
        adapter: ADAPTER.to_string(),
        rules: env!("SPIRE_RULESET_SHA256").to_string(),
        ids: allocated.ids_map,
        transforms: transforms_map,
        anchors: anchors_map,
        scaled_log_divisor: allocated.scaled_log_divisor,
        categories: categories_set,
        effects,
        sections: sections_map,
        roles: roles_map,
        relations: relations_map,
        moves: moves_map,
        verbs: verbs_map,
        scene_policy,
    };
    let _ = vocab.compiled_scene_policy.set(Arc::new(compiled_policy));
    vocab.compile_projection()?;

    let summary = VocabularySummary {
        vocabulary_id,
        table_size: allocated.table_size,
        definitions,
        moves,
        metadata_json,
    };
    Ok((vocab, summary))
}

#[cfg_attr(not(feature = "python"), allow(dead_code))]
pub(crate) fn build_default_vocabulary(
    fork_dir: &Path,
    mechanisms_json: Option<&[u8]>,
    overrides_json: Option<&[u8]>,
) -> Result<(Vocabulary, VocabularySummary), String> {
    let mut overrides: VocabOverrides = match overrides_json {
        Some(bytes) if !bytes.is_empty() => serde_json::from_slice(bytes)
            .map_err(|e| format!("Invalid vocabulary overrides JSON: {e}"))?,
        _ => VocabOverrides::default(),
    };

    let mut catalog = load_snapshots_and_catalog(fork_dir)?;
    let mechanisms_enabled = overrides.mechanisms_enabled.unwrap_or(true);
    let effects = resolve_mechanisms(
        mechanisms_enabled,
        mechanisms_json,
        &catalog.def_set,
        &mut catalog.stat_names,
    )?;
    let allocated = allocate_feature_indices(
        &catalog.definitions,
        &catalog.stat_names,
        catalog.categories,
        &effects,
        &mut overrides,
    )?;
    serialize_and_assemble_vocabulary(
        catalog.definitions,
        catalog.moves,
        effects,
        allocated,
        overrides.scene_policy,
    )
}
