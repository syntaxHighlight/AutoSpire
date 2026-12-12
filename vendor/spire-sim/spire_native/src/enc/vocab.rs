use ahash::{AHashMap, AHashSet};
use serde::Deserialize;
use serde_json::Value;
use std::collections::HashMap;
use std::sync::Arc;

pub const ALPHA_GAME: &str = "ddceb87905b6096deb7be975922e24a53992453675df26df545b1c46b1826c5d";

#[derive(Deserialize)]
pub struct AssetsInit {
    pub symbols: HashMap<String, i32>,
    pub fields: HashMap<String, i16>,
    pub field_count: usize,
    pub field_spare: usize,
    pub relations: HashMap<String, i32>,
    pub relation_count: usize,
    pub relation_spare: usize,
    pub private_symbols: HashMap<String, i32>,
    pub single_stack: bool,
    pub merge_cards: bool,
    pub monster_behavior: bool,
    pub combat_piles_only: bool,
    pub shared_effects: i32,
    pub complex_threshold: usize,
    pub complex_summaries: usize,
    /// Localization tables: table_name -> (key -> text)
    pub loc_tables: HashMap<String, HashMap<String, String>>,
    /// reviewed_mechanisms.json
    pub mechanisms: Value,
    /// Merged monster_behaviors catalog for ALPHA_GAME (v114)
    pub monsters: HashMap<String, Value>,
    /// turn_effects_v114.json
    pub turn_effects: Value,
    #[serde(default)]
    pub vocab_digest: String,
}

pub struct ApplicationBinding {
    pub power: String,
    pub variable: Option<String>,
    pub integer: bool,
    pub amount: Option<Value>,
}

pub struct EncAssets {
    pub symbols: AHashMap<String, i32>,
    pub fields: AHashMap<String, i16>,
    pub field_count: usize,
    pub field_spare: usize,
    pub relations: AHashMap<String, i32>,
    pub relation_count: usize,
    pub relation_spare: usize,
    pub private_symbols: AHashMap<String, i32>,
    pub single_stack: bool,
    pub merge_cards: bool,
    pub monster_behavior: bool,
    pub combat_piles_only: bool,
    pub shared_effects: i32,
    pub complex_threshold: usize,
    pub complex_summaries: usize,
    pub loc_tables: HashMap<String, HashMap<String, String>>,
    /// Precomputed `canonical_content_id` -> localization template text (avoids per-call `format!`)
    pub template_map: AHashMap<String, String>,
    /// Precomputed `canonical_content_id` -> set of `{Var}` names in its template
    pub template_vars: AHashMap<String, AHashSet<String>>,
    /// Precomputed `canonical_content_id` for `.title` relic entries
    pub canonical_relics: AHashMap<String, String>,
    /// Precomputed exact displayed item titles: Vec<(kind, value)> -> Option<content_id>
    pub event_item_titles: HashMap<Vec<(u8, String)>, Option<String>>,
    /// Reviewed mechanisms
    pub mech_assemblies: AHashSet<String>,
    pub mech_models: AHashMap<String, Vec<String>>,
    pub mech_applications: AHashMap<String, ApplicationBinding>,
    /// Monster behaviors (v114 merged)
    pub monsters: HashMap<String, Value>,
    /// Turn effects catalog (v114)
    pub turn_effects: Value,
    pub turn_preview: crate::enc::turn_preview::TurnPreviewCatalog,
    pub vocab_digest: String,
    pub ref_fid_source: i16,
    pub ref_fid_target: i16,
    pub ref_fid_option: i16,
    pub ref_fid_owner: i16,
    pub ref_fid_route_summary: i16,
}

impl EncAssets {
    pub fn from_init(init: AssetsInit) -> Arc<Self> {
        let mut canonical_relics = AHashMap::new();
        if let Some(relics) = init.loc_tables.get("relics") {
            for key in relics.keys() {
                if let Some(entry) = key.strip_suffix(".title") {
                    let in_other = init
                        .loc_tables
                        .iter()
                        .any(|(name, tbl)| name != "relics" && tbl.contains_key(key));
                    if !in_other && relics.contains_key(&format!("{entry}.description")) {
                        canonical_relics.insert(key.clone(), format!("RELIC.{entry}"));
                    }
                }
            }
        }

        // Build event_item_titles matching rules._event_item_titles
        let mut event_item_titles: HashMap<Vec<(u8, String)>, Option<String>> = HashMap::new();
        for (cat, table_name) in [
            ("CARD", "cards"),
            ("POTION", "potions"),
            ("RELIC", "relics"),
            ("ENCHANTMENT", "enchantments"),
        ] {
            if let Some(tbl) = init.loc_tables.get(table_name) {
                for (key, title) in tbl {
                    if let Some(stem) = key.strip_suffix(".title") {
                        if !stem.contains('.') {
                            let toks = crate::enc::rules::tokenize_words_key(title);
                            let cid = format!("{cat}.{stem}");
                            event_item_titles
                                .entry(toks)
                                .and_modify(|v| *v = None)
                                .or_insert(Some(cid));
                        }
                    }
                }
            }
        }

        let mut mech_assemblies = AHashSet::new();
        if let Some(arr) = init.mechanisms["assemblies"].as_array() {
            for v in arr {
                if let Some(s) = v.as_str() {
                    mech_assemblies.insert(s.to_owned());
                }
            }
        }
        let mut mech_models = AHashMap::new();
        if let Some(obj) = init.mechanisms["models"].as_object() {
            for (k, v) in obj {
                if let Some(arr) = v.as_array() {
                    mech_models.insert(
                        k.clone(),
                        arr.iter()
                            .filter_map(|x| x.as_str().map(str::to_owned))
                            .collect(),
                    );
                }
            }
        }
        let mut mech_applications = AHashMap::new();
        if let Some(obj) = init.mechanisms["applications"].as_object() {
            for (k, v) in obj {
                let power = v["power"].as_str().unwrap_or("").to_owned();
                let variable = v.get("variable").and_then(|x| x.as_str()).map(str::to_owned);
                let integer = v.get("integer").and_then(|x| x.as_bool()).unwrap_or(false);
                let amount = v.get("amount").cloned();
                mech_applications.insert(
                    k.clone(),
                    ApplicationBinding {
                        power,
                        variable,
                        integer,
                        amount,
                    },
                );
            }
        }

        let turn_preview = crate::enc::turn_preview::TurnPreviewCatalog::from_json(&init.turn_effects);

        // Precompute template_map and template_vars for O(1) zero-alloc lookup
        let mut template_map: AHashMap<String, String> = AHashMap::with_capacity(4096);
        let cat_tables: &[(&str, &str, &[&str])] = &[
            ("CARD", "cards", &["description"]),
            ("RELIC", "relics", &["description"]),
            ("POTION", "potions", &["description"]),
            ("POWER", "powers", &["smartDescription", "description"]),
            ("ORB", "orbs", &["smartDescription", "description"]),
            ("ENCHANTMENT", "enchantments", &["extraCardText", "description"]),
            ("AFFLICTION", "afflictions", &["extraCardText", "description"]),
        ];
        for &(cat, tbl_name, suffixes) in cat_tables {
            if let Some(tbl) = init.loc_tables.get(tbl_name) {
                // Insert lower-priority suffixes first, higher-priority overwrites
                for &suf in suffixes.iter().rev() {
                    let dot_suf = format!(".{suf}");
                    for (k, v) in tbl {
                        if let Some(entry) = k.strip_suffix(&dot_suf) {
                            template_map.insert(format!("{cat}.{entry}"), v.clone());
                        }
                    }
                }
            }
        }
        // Fallback tables: events, ancients, rest_site_ui (lowest priority: rest_site_ui -> ancients -> events)
        if let Some(tbl) = init.loc_tables.get("rest_site_ui") {
            for (k, v) in tbl {
                if let Some(mid) = k.strip_prefix("OPTION_").and_then(|s| s.strip_suffix(".description")) {
                    template_map.entry(mid.to_owned()).or_insert_with(|| v.clone());
                }
            }
        }
        if let Some(tbl) = init.loc_tables.get("ancients") {
            for (k, v) in tbl {
                if let Some(mid) = k.strip_suffix(".description") {
                    template_map.insert(mid.to_owned(), v.clone());
                }
            }
        }
        if let Some(tbl) = init.loc_tables.get("events") {
            for (k, v) in tbl {
                if let Some(mid) = k.strip_suffix(".description") {
                    template_map.insert(mid.to_owned(), v.clone());
                }
            }
        }
        let mut template_vars: AHashMap<String, AHashSet<String>> = AHashMap::with_capacity(template_map.len());
        for (cid, text) in &template_map {
            let mut vars = AHashSet::new();
            let b = text.as_bytes();
            let mut i = 0;
            while i < b.len() {
                if b[i] == b'{' && i + 1 < b.len() && (b[i + 1].is_ascii_alphabetic() || b[i + 1] == b'_') {
                    let start = i + 1;
                    let mut end = start + 1;
                    while end < b.len() && (b[end].is_ascii_alphanumeric() || b[end] == b'_') {
                        end += 1;
                    }
                    vars.insert(text[start..end].to_owned());
                    i = end;
                } else {
                    i += 1;
                }
            }
            if !vars.is_empty() {
                template_vars.insert(cid.clone(), vars);
            }
        }

        let mut a = Self {
            symbols: init.symbols.into_iter().collect(),
            fields: init.fields.into_iter().collect(),
            field_count: init.field_count,
            field_spare: init.field_spare.max(1),
            relations: init.relations.into_iter().collect(),
            relation_count: init.relation_count,
            relation_spare: init.relation_spare.max(1),
            private_symbols: init.private_symbols.into_iter().collect(),
            single_stack: init.single_stack,
            merge_cards: init.merge_cards,
            monster_behavior: init.monster_behavior,
            combat_piles_only: init.combat_piles_only,
            shared_effects: init.shared_effects,
            complex_threshold: init.complex_threshold,
            complex_summaries: init.complex_summaries,
            loc_tables: init.loc_tables,
            template_map,
            template_vars,
            canonical_relics,
            event_item_titles,
            mech_assemblies,
            mech_models,
            mech_applications,
            monsters: init.monsters,
            turn_effects: init.turn_effects,
            turn_preview,
            vocab_digest: init.vocab_digest,
            ref_fid_source: 0,
            ref_fid_target: 0,
            ref_fid_option: 0,
            ref_fid_owner: 0,
            ref_fid_route_summary: 0,
        };
        a.ref_fid_source = a.encode_field("reference.source");
        a.ref_fid_target = a.encode_field("reference.target");
        a.ref_fid_option = a.encode_field("reference.option");
        a.ref_fid_owner = a.encode_field("reference.owner");
        a.ref_fid_route_summary = a.encode_field("reference.route_summary");
        Arc::new(a)
    }

    #[inline]
    pub fn ref_field_id(&self, role: &str) -> i32 {
        match role {
            "source" => self.ref_fid_source as i32,
            "target" => self.ref_fid_target as i32,
            "option" => self.ref_fid_option as i32,
            "owner" => self.ref_fid_owner as i32,
            "route_summary" if self.single_stack => self.ref_fid_route_summary as i32,
            _ => -1,
        }
    }

    #[inline]
    pub fn canonical_content_id<'a>(&'a self, cid: &'a str) -> &'a str {
        self.canonical_relics
            .get(cid)
            .map(|s| s.as_str())
            .unwrap_or(cid)
    }

    #[inline]
    pub fn encode_symbol(&self, sym: &str) -> i32 {
        self.symbols.get(sym).copied().unwrap_or(1)
    }

    #[inline]
    pub fn encode_field(&self, name: &str) -> i16 {
        if let Some(&idx) = self.fields.get(name) {
            return idx;
        }
        let h = crate::enc::blake2b::blake2s_4_be(name.as_bytes()) as usize;
        (1 + self.field_count + (h % self.field_spare)) as i16
    }

    #[inline]
    pub fn encode_relation(&self, role: &str) -> i32 {
        if let Some(&idx) = self.relations.get(role) {
            return idx;
        }
        let h = crate::enc::blake2b::blake2s_4_be(role.as_bytes()) as usize;
        (1 + self.relation_count + (h % self.relation_spare)) as i32
    }
}
