//! AutoSpire training ABI. Installation and inspection stay off the rollout path.
pub(crate) mod critic_pack;
pub(crate) mod frame;
mod pool;
pub(crate) mod rollout;
pub(crate) mod routes;
pub(crate) mod rows;
pub(crate) mod scene;
pub(crate) mod schema;
pub(crate) mod session;
pub(crate) mod settle;
pub(crate) mod slab;
pub(crate) mod trajectory;
pub(crate) mod v8_pack;

use crate::sim::{catalogs, ADAPTER, GAME};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::OnceLock;

type SymbolHasher = std::hash::BuildHasherDefault<ahash::AHasher>;

fn default_scaled_log_divisor() -> f64 {
    4.0
}

#[derive(Default, Deserialize)]
pub struct Vocabulary {
    #[serde(skip)]
    pub(crate) identity: std::sync::Arc<()>,
    #[serde(skip)]
    projection: OnceLock<rows::Projection>,
    #[serde(skip)]
    pub(crate) compiled_scene_policy: OnceLock<std::sync::Arc<scene::ScenePolicy>>,
    #[serde(skip)]
    pub(crate) role_ids: OnceLock<[i32; schema::Role::COUNT]>,
    pub game: String,
    pub adapter: String,
    pub rules: String,
    pub ids: HashMap<String, u32, SymbolHasher>,
    pub transforms: HashMap<String, String, SymbolHasher>,
    #[serde(default)]
    pub anchors: HashMap<String, Vec<f64>, SymbolHasher>,
    #[serde(default = "default_scaled_log_divisor")]
    pub scaled_log_divisor: f64,
    pub categories: HashSet<String, SymbolHasher>,
    pub effects: HashMap<String, Vec<BTreeMap<String, String>>>,
    pub sections: HashMap<String, u32, SymbolHasher>,
    pub roles: HashMap<String, u32, SymbolHasher>,
    pub relations: HashMap<String, u32, SymbolHasher>,
    pub moves: HashMap<String, u32, SymbolHasher>,
    pub verbs: HashMap<String, u32, SymbolHasher>,
    pub scene_policy: scene::ScenePolicyJson,
}

impl Vocabulary {
    pub(crate) fn resolve_role_ids(
        roles: &HashMap<String, u32, SymbolHasher>,
    ) -> [i32; schema::Role::COUNT] {
        let mut table = [-1i32; schema::Role::COUNT];
        for &role in schema::Role::ALL {
            if let Some(&id) = roles.get(role.as_str()) {
                table[role as usize] = id as i32;
            }
        }
        table
    }

    #[inline]
    pub(crate) fn role_id(&self, role: schema::Role) -> Option<i32> {
        let table = self
            .role_ids
            .get_or_init(|| Self::resolve_role_ids(&self.roles));
        let id = table[role as usize];
        (id >= 0).then_some(id)
    }

    #[inline]
    pub(crate) fn role_id_required(&self, role: schema::Role) -> Result<i32, String> {
        self.role_id(role)
            .ok_or_else(|| format!("Unknown training role {}", role.as_str()))
    }

    pub(crate) fn scene_policy(&self) -> std::sync::Arc<scene::ScenePolicy> {
        std::sync::Arc::clone(self.compiled_scene_policy.get_or_init(|| {
            let mut compiled = scene::ScenePolicy::try_from_json(&self.scene_policy)
                .expect("Vocabulary::scene_policy called with invalid or uninstalled scene_policy");
            compiled.set_vocab_tables(&self.ids, &self.roles, &self.relations);
            std::sync::Arc::new(compiled)
        }))
    }
}

fn catalog() -> Value {
    let c = catalogs();
    let mut definitions: BTreeSet<_> = c
        .cards
        .keys()
        .chain(c.items.keys())
        .chain(c.event_baselines.keys())
        .chain(c.event_names.values())
        .cloned()
        .collect();
    definitions.extend(crate::sim::campaign::training_model_ids());
    let mut stats = BTreeSet::new();
    let mut categories: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for face in c
        .cards
        .values()
        .flatten()
        .map(|t| &t.face)
        .chain(c.items.values())
    {
        if let Some(values) = face.get("stats").and_then(Value::as_object) {
            stats.extend(
                values
                    .iter()
                    .filter(|(_, v)| v.is_number())
                    .map(|(k, _)| k.as_str()),
            );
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
                    categories.entry(field).or_default().insert(s);
                }
                Some(Value::Array(a)) => categories
                    .entry(field)
                    .or_default()
                    .extend(a.iter().filter_map(Value::as_str)),
                _ => {}
            }
        }
    }
    for (key, vars) in &c.event_templates {
        categories
            .entry("variable")
            .or_default()
            .extend(vars.iter().map(String::as_str));
        if key == "PROCEED.title" || key == "PROCEED.description" {
            categories.entry("option").or_default().insert("PROCEED");
        }
        if key == "TRIAL.trialFormat" {
            categories
                .entry("page_key")
                .or_default()
                .insert("TRIAL.trialFormat");
        }
        if let Some((name, _)) = key.rsplit_once('.') {
            if name.contains(".options.") {
                categories.entry("option").or_default().insert(name);
            } else if name.contains(".pages.") {
                categories.entry("page_key").or_default().insert(name);
            }
        }
    }
    for (title, cid) in &c.event_names {
        if matches!(
            cid.as_str(),
            "RELIC.BING_BONG" | "RELIC.MR_STRUGGLES" | "RELIC.DAUGHTER_OF_THE_WIND"
        ) {
            categories.entry("option").or_default().insert(title.as_str());
        }
    }
    json!({"game":GAME, "adapter":ADAPTER,"rules":env!("SPIRE_RULESET_SHA256"),
           "definitions":definitions,"stats":stats,"categories":categories})
}

pub(crate) fn catalog_json() -> &'static str {
    static DATA: OnceLock<String> = OnceLock::new();
    DATA.get_or_init(|| catalog().to_string()).as_str()
}

pub(crate) fn install(value: &[u8]) -> Result<Vocabulary, String> {
    let v: Vocabulary = serde_json::from_slice(value).map_err(|e| e.to_string())?;
    if v.game != GAME || v.adapter != ADAPTER || v.rules != env!("SPIRE_RULESET_SHA256") {
        return Err("Training vocabulary does not match game, adapter or ruleset".into());
    }
    let n = v.ids.len();
    if v.ids.values().any(|&id| id == 0 || id as usize > n)
        || v.ids.values().collect::<HashSet<_>>().len() != n
    {
        return Err("Invalid embedding indices".into());
    }
    if !v.scaled_log_divisor.is_finite() || v.scaled_log_divisor <= 0.0 {
        return Err("Invalid scaled_log_divisor".into());
    }
    for (name, values) in &v.anchors {
        if values.len() < 2
            || values.iter().any(|x| !x.is_finite())
            || values.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return Err(format!("Invalid two_hot anchor profile {name}"));
        }
    }
    for (field, transform) in &v.transforms {
        if let Some(profile) = transform.strip_prefix("two_hot:") {
            if !v.anchors.contains_key(profile) {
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
    let mut compiled = scene::ScenePolicy::try_from_json(&v.scene_policy)?;
    compiled.set_vocab_tables(&v.ids, &v.roles, &v.relations);
    let _ = v.compiled_scene_policy.set(std::sync::Arc::new(compiled));
    let _ = v.role_ids.set(Vocabulary::resolve_role_ids(&v.roles));
    v.compile_projection()?;
    Ok(v)
}

// Diagnostic projection for one public record, using exactly the runtime encoder.
pub(crate) fn inspect_entity(v: &Vocabulary, data: &[u8]) -> Result<String, String> {
    let record = serde_json::from_slice(data).map_err(|e| e.to_string())?;
    let mut r = rows::Rows::default();
    r.entity(v, &record)?;
    r.effects(v, &record)?;
    Ok(json!([r.offsets, r.indices, r.weights]).to_string())
}
