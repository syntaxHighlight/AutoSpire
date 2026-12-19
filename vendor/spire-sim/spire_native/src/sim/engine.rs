use crate::enc::frames::clean_entity;
use crate::enc::vocab::EncAssets;
use crate::sim::phase_entities::phase_entities;
use crate::sim::public_cards::{combat_piles, deck, DeckSnapshot};
use crate::sim::public_items::owned as owned_items;
use crate::sim::public_memory::memory_view;
use crate::sim::training_actions::{decision_sections, training_candidates, Candidate};
use crate::sim::{ADAPTER, GAME};
use ahash::AHashSet;
use serde_json::{json, Map, Value};
use spire_campaign::training::{CriticRow, StepProgress};
use spire_campaign::{handle, init_registries, Campaign};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

static STATIC_MAP_GEN: AtomicU64 = AtomicU64::new(1);

pub struct StaticDeck {
    pub entities_maps: Vec<Map<String, Value>>,
    pub pile_summary: Option<Map<String, Value>>,
    pub card_refs: AHashSet<String>,
    pub card_count: i64,
    pub entities_json: Vec<u8>,
}

pub struct StaticMap {
    pub unique_id: u64,
    pub entities_maps: Vec<Map<String, Value>>,
    pub relations: Vec<(String, String, String)>,
    pub node_refs: AHashSet<String>,
    pub entities_json: Vec<u8>,
    pub relations_json: Vec<u8>,
}

/// Training supervision only. Keep instance IDs outside the public observation.
#[derive(Default)]
pub struct EnemyEvidence {
    pub encounter: u64,
    pub active: Vec<u32>,
    pub removed: Vec<u32>,
}

pub struct SplitFrame {
    pub frame: Value,
    pub enemies: EnemyEvidence,
    pub deck: Option<Arc<StaticDeck>>,
    pub map: Option<Arc<StaticMap>>,
    pub deck_insert_pos: usize,
    pub map_insert_pos: usize,
    pub map_rel_insert_pos: usize,
}

impl SplitFrame {
    /// Materialize the full decision frame JSON (only used on rare boundaries like crystal/act-cut/fight-entry).
    pub fn to_full_frame(&self) -> Value {
        let mut full = self.frame.clone();
        if let Some(pub_obj) = full.get_mut("public").and_then(|v| v.as_object_mut()) {
            if let Some(ents) = pub_obj.get_mut("entities").and_then(|v| v.as_array_mut()) {
                let mut out = Vec::with_capacity(
                    ents.len()
                        + self.deck.as_ref().map_or(0, |d| d.entities_maps.len())
                        + self.map.as_ref().map_or(0, |m| m.entities_maps.len()),
                );
                let orig = std::mem::take(ents);
                let orig_len = orig.len();
                let d_pos = self.deck_insert_pos.min(orig_len);
                let m_pos = self.map_insert_pos.min(orig_len);
                for (i, item) in orig.into_iter().enumerate() {
                    if i == d_pos {
                        if let Some(ref d) = self.deck {
                            for m in &d.entities_maps {
                                out.push(Value::Object(m.clone()));
                            }
                        }
                    }
                    if i == m_pos {
                        if let Some(ref mp) = self.map {
                            for m in &mp.entities_maps {
                                out.push(Value::Object(m.clone()));
                            }
                        }
                    }
                    out.push(item);
                }
                if d_pos == orig_len {
                    if let Some(ref d) = self.deck {
                        for m in &d.entities_maps {
                            out.push(Value::Object(m.clone()));
                        }
                    }
                }
                if m_pos == orig_len {
                    if let Some(ref mp) = self.map {
                        for m in &mp.entities_maps {
                            out.push(Value::Object(m.clone()));
                        }
                    }
                }
                *ents = out;
            }
            if let (Some(rels), Some(ref mp)) = (
                pub_obj.get_mut("relations").and_then(|v| v.as_array_mut()),
                &self.map,
            ) {
                let orig = std::mem::take(rels);
                let rel_orig_len = orig.len();
                let mut out = Vec::with_capacity(rel_orig_len + mp.relations.len());
                let r_pos = self.map_rel_insert_pos.min(rel_orig_len);
                for (i, item) in orig.into_iter().enumerate() {
                    if i == r_pos {
                        for (s, t, r) in &mp.relations {
                            out.push(json!({"source": s, "target": t, "role": r}));
                        }
                    }
                    out.push(item);
                }
                if r_pos == rel_orig_len {
                    for (s, t, r) in &mp.relations {
                        out.push(json!({"source": s, "target": t, "role": r}));
                    }
                }
                *rels = out;
            }
        }
        full
    }
}

fn serialize_maps_comma_joined(maps: &[Map<String, Value>]) -> Vec<u8> {
    let mut buf = Vec::with_capacity(maps.len() * 256);
    for (i, m) in maps.iter().enumerate() {
        if i > 0 {
            buf.push(b',');
        }
        serde_json::to_writer(&mut buf, m).unwrap();
    }
    buf
}

fn build_static_deck(
    snap: &DeckSnapshot,
    clean_assets: Option<&EncAssets>,
    serialize: bool,
) -> Arc<StaticDeck> {
    let mut entities_maps = Vec::with_capacity(snap.entities.len());
    let mut pile_summary = None;
    let mut card_refs = AHashSet::new();
    let mut card_count = 0i64;
    for ent in &snap.entities {
        if let Some(m) = ent.as_object() {
            let cm = if let Some(assets) = clean_assets {
                clean_entity(assets, m, false, true)
            } else {
                m.clone()
            };
            let et = cm.get("entity_type").and_then(|v| v.as_str()).unwrap_or("");
            if et == "card" && cm.get("zone").and_then(|v| v.as_str()) == Some("deck") {
                card_count += 1;
                if let Some(rf) = cm
                    .get("ref")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                {
                    card_refs.insert(rf.to_owned());
                }
            } else if et == "pile_summary"
                && cm.get("zone").and_then(|v| v.as_str()) == Some("deck")
            {
                pile_summary = Some(cm.clone());
            }
            entities_maps.push(cm);
        }
    }
    let entities_json = if serialize {
        serialize_maps_comma_joined(&entities_maps)
    } else {
        Vec::new()
    };
    Arc::new(StaticDeck {
        entities_maps,
        pile_summary,
        card_refs,
        card_count,
        entities_json,
    })
}

fn build_static_map(
    map_val: &Value,
    clean_assets: Option<&EncAssets>,
    serialize: bool,
) -> Arc<StaticMap> {
    let mut entities_maps = Vec::new();
    let mut node_refs = AHashSet::new();
    if let Some(arr) = map_val.get("entities").and_then(|v| v.as_array()) {
        entities_maps.reserve(arr.len());
        for ent in arr {
            if let Some(m) = ent.as_object() {
                let cm = if let Some(assets) = clean_assets {
                    clean_entity(assets, m, false, true)
                } else {
                    m.clone()
                };
                if cm.get("entity_type").and_then(|v| v.as_str()) == Some("map_node") {
                    if let Some(rf) = cm
                        .get("ref")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.is_empty())
                    {
                        node_refs.insert(rf.to_owned());
                    }
                }
                entities_maps.push(cm);
            }
        }
    }
    let mut relations = Vec::new();
    let mut rel_maps = Vec::new();
    if let Some(arr) = map_val.get("relations").and_then(|v| v.as_array()) {
        relations.reserve(arr.len());
        if serialize {
            rel_maps.reserve(arr.len());
        }
        for rv in arr {
            if let (Some(s), Some(t), Some(r)) = (
                rv.get("source").and_then(|v| v.as_str()),
                rv.get("target").and_then(|v| v.as_str()),
                rv.get("role").and_then(|v| v.as_str()),
            ) {
                relations.push((s.to_owned(), t.to_owned(), r.to_owned()));
                if !serialize {
                    continue;
                }
                let mut m = Map::new();
                m.insert("role".into(), json!(r));
                m.insert("source".into(), json!(s));
                m.insert("target".into(), json!(t));
                rel_maps.push(m);
            }
        }
    }
    let entities_json = if serialize {
        serialize_maps_comma_joined(&entities_maps)
    } else {
        Vec::new()
    };
    let relations_json = if serialize {
        serialize_maps_comma_joined(&rel_maps)
    } else {
        Vec::new()
    };
    Arc::new(StaticMap {
        unique_id: STATIC_MAP_GEN.fetch_add(1, Ordering::Relaxed),
        entities_maps,
        relations,
        node_refs,
        entities_json,
        relations_json,
    })
}

pub static SIM_PROF_HANDLE_NS: AtomicU64 = AtomicU64::new(0);
pub static SIM_PROF_PILES_NS: AtomicU64 = AtomicU64::new(0);
pub static SIM_PROF_ACTIONS_NS: AtomicU64 = AtomicU64::new(0);
pub static SIM_PROF_PHASE_NS: AtomicU64 = AtomicU64::new(0);
pub static SIM_PROF_CLONE_NS: AtomicU64 = AtomicU64::new(0);

pub fn reset_sim_prof() {
    SIM_PROF_HANDLE_NS.store(0, Ordering::Relaxed);
    SIM_PROF_PILES_NS.store(0, Ordering::Relaxed);
    SIM_PROF_ACTIONS_NS.store(0, Ordering::Relaxed);
    SIM_PROF_PHASE_NS.store(0, Ordering::Relaxed);
    SIM_PROF_CLONE_NS.store(0, Ordering::Relaxed);
}

static EPISODE_COUNTER: AtomicU64 = AtomicU64::new(1);

pub fn contract(ascension: u8, initialization: Option<&str>) -> Value {
    json!({
        "adapter_version": "alpha-native-v1",
        "observation_schema": "public-state-v7",
        "initialization": initialization,
        "action_schema": "candidate-v0",
        "training_ready": true,
        "public_history_version": "public-history-v1",
        "fixed_ascension": ascension,
        "game_assembly_sha256": GAME,
        "adapter_assembly_sha256": ADAPTER,
        "debug_mutations_allowed": false,
        "selection_cancel": "combat-or-dead-end-v1"
    })
}

pub struct NativeTrainingEngine {
    pub current: Option<Campaign>,
    pub slots: HashMap<u64, Campaign>,
    pub privileged: bool,
    pub record_value_boundaries: bool,
    // DecisionGate fields
    pub version: u64,
    pub decisions: u64,
    pub encounters: u64,
    pub encounter_base: u64,
    pub initialization: Option<String>,
    pub ascension: u8,
    pub episode_id: String,
    pub last_decision_id: Option<String>,
    pub last_candidates: Option<Vec<Value>>,
    training_candidates: Option<Arc<Vec<Candidate>>>,
    training_future: Arc<Vec<CriticRow>>,
    // Section cache (avoids rebuilding deck/map/future on unchanged steps)
    deck_ver: Option<u64>,
    deck_cache: Option<DeckSnapshot>,
    deck_static: Option<Arc<StaticDeck>>,
    map_ver: Option<u64>,
    map_cache: Option<Value>,
    map_static: Option<Arc<StaticMap>>,
    future_ver: Option<u64>,
    future_cache: Option<Vec<Value>>,
    /// When set, `deck_cache.entities` and `map_cache["entities"]` are pre-cleaned once per version.
    pub clean_assets: Option<Arc<EncAssets>>,
}

impl NativeTrainingEngine {
    pub fn new(privileged: bool) -> Self {
        init_registries();
        let _ = crate::sim::catalogs();
        Self {
            current: None,
            slots: HashMap::new(),
            privileged,
            record_value_boundaries: false,
            version: 0,
            decisions: 0,
            encounters: 0,
            encounter_base: 0,
            initialization: None,
            ascension: 10,
            episode_id: String::new(),
            last_decision_id: None,
            last_candidates: None,
            training_candidates: None,
            training_future: Default::default(),
            deck_ver: None,
            deck_cache: None,
            deck_static: None,
            map_ver: None,
            map_cache: None,
            map_static: None,
            future_ver: None,
            future_cache: None,
            clean_assets: None,
        }
    }

    pub fn set_clean_assets(&mut self, assets: Arc<EncAssets>) {
        self.clean_assets = Some(assets);
        self.deck_ver = None;
        self.deck_static = None;
        self.map_ver = None;
        self.map_static = None;
    }

    pub fn activate(&self) {
        if let Some(c) = &self.current {
            c.cost_lists.activate();
        }
    }

    fn known_sections_json(&self) -> Value {
        let mut m = Map::new();
        if let Some(v) = self.deck_ver {
            m.insert("deck".into(), json!(v));
        }
        if let Some(v) = self.map_ver {
            m.insert("map".into(), json!(v));
        }
        if let Some(v) = self.future_ver {
            m.insert("future".into(), json!(v));
        }
        Value::Object(m)
    }

    fn request_packet(&mut self, mut req: Value) -> Result<Value, String> {
        self.activate();
        if let Some(obj) = req.as_object_mut() {
            obj.insert("observation".into(), json!("training"));
            obj.insert("privileged".into(), json!(self.privileged));
            obj.insert("known_sections".into(), self.known_sections_json());
        }
        let t_h = Instant::now();
        let mut packet = handle(&mut self.current, &mut self.slots, &req)?;
        SIM_PROF_HANDLE_NS.fetch_add(t_h.elapsed().as_nanos() as u64, Ordering::Relaxed);
        if let Some(versions) = packet.get("versions").and_then(|v| v.as_object()).cloned() {
            if let Some(dv) = versions.get("deck").and_then(|v| v.as_u64()) {
                if self.deck_ver != Some(dv) {
                    let raw_deck = packet["deck"].as_array().ok_or("Missing deck in packet")?;
                    let mut snap = deck(raw_deck)?;
                    self.deck_static =
                        Some(build_static_deck(&snap, self.clean_assets.as_deref(), true));
                    if let Some(ref assets) = self.clean_assets {
                        for ent in &mut snap.entities {
                            if let Some(m) = ent.as_object() {
                                *ent = Value::Object(clean_entity(assets, m, false, true));
                            }
                        }
                    }
                    self.deck_cache = Some(snap);
                    self.deck_ver = Some(dv);
                }
            }
            if let Some(mv) = versions.get("map").and_then(|v| v.as_u64()) {
                if self.map_ver != Some(mv) {
                    let mut mc = packet["map"].clone();
                    self.map_static =
                        Some(build_static_map(&mc, self.clean_assets.as_deref(), true));
                    if let Some(ref assets) = self.clean_assets {
                        if let Some(arr) = mc.get_mut("entities").and_then(|v| v.as_array_mut()) {
                            for ent in arr.iter_mut() {
                                if let Some(m) = ent.as_object() {
                                    *ent = Value::Object(clean_entity(assets, m, false, true));
                                }
                            }
                        }
                    }
                    self.map_cache = Some(mc);
                    self.map_ver = Some(mv);
                }
            }
            if let Some(fv) = versions.get("future").and_then(|v| v.as_u64()) {
                if self.future_ver != Some(fv) {
                    self.future_cache = packet["future"].as_array().cloned();
                    self.future_ver = Some(fv);
                }
                if let (Some(priv_arr), Some(fut)) = (
                    packet.get_mut("privileged").and_then(|v| v.as_array_mut()),
                    self.future_cache.as_ref(),
                ) {
                    priv_arr.extend(fut.iter().cloned());
                }
            }
        } else {
            self.deck_ver = None;
            self.map_ver = None;
            self.future_ver = None;
        }
        Ok(packet)
    }

    fn new_episode(&mut self, initialization: Option<String>, ascension: u8) {
        self.initialization = initialization;
        self.ascension = ascension;
        let n = EPISODE_COUNTER.fetch_add(1, Ordering::Relaxed);
        self.episode_id = format!("nativeep{n:024x}");
        self.encounter_base = self.encounters;
        self.version += 1;
        self.last_decision_id = None;
        self.last_candidates = None;
        self.training_candidates = None;
    }

    fn build_public_and_legal(
        &self,
        packet: &Value,
        completed_map: bool,
    ) -> Result<(Value, Value), String> {
        let deck_snap = if let Some(ds) = &self.deck_cache {
            ds
        } else {
            return Err("Missing deck snapshot".into());
        };
        let map_snap = self.map_cache.as_ref().ok_or("Missing map snapshot")?;
        Self::build_public_and_legal_with(packet, deck_snap, map_snap, completed_map)
    }

    fn build_public_and_legal_with(
        packet: &Value,
        deck_snap: &DeckSnapshot,
        map_snap: &Value,
        completed_map: bool,
    ) -> Result<(Value, Value), String> {
        let core = &packet["core"];
        let actors = packet["actors"].as_array().ok_or("Missing actors")?;
        let bindings = &packet["actions"];
        let hand_bindings = bindings
            .get("hand")
            .and_then(|v| v.as_array())
            .map(|a| a.as_slice())
            .unwrap_or(&[]);
        let t_p = Instant::now();
        let piles = combat_piles(&packet["piles"], deck_snap.deck_refs.len(), hand_bindings)?;
        SIM_PROF_PILES_NS.fetch_add(t_p.elapsed().as_nanos() as u64, Ordering::Relaxed);
        let t_a = Instant::now();
        let (choices, index) = if completed_map {
            (None, None)
        } else {
            let (sec, idx) = decision_sections(core, bindings, Some(deck_snap), Some(&piles))?;
            (Some(sec), Some(idx))
        };
        SIM_PROF_ACTIONS_NS.fetch_add(t_a.elapsed().as_nanos() as u64, Ordering::Relaxed);
        let t_ph = Instant::now();
        let phase_out = if let Some(idx) = &index {
            phase_entities(core, bindings, &piles, &packet["room"], idx)?
        } else {
            let dummy = crate::sim::training_actions::ActionIndex::default();
            phase_entities(core, bindings, &piles, &packet["room"], &dummy)?
        };
        let mem = memory_view(&packet["memory"], &piles.uid_refs);
        SIM_PROF_PHASE_NS.fetch_add(t_ph.elapsed().as_nanos() as u64, Ordering::Relaxed);

        let t_cl = Instant::now();
        let mut entities = Vec::with_capacity(
            1 + deck_snap.entities.len()
                + piles.entities.len()
                + actors.len()
                + 16
                + phase_out.entities.len(),
        );
        entities.push(actors[0].clone());
        entities.extend(deck_snap.entities.iter().cloned());
        entities.extend(piles.entities.iter().cloned());
        entities.extend(actors[1..].iter().cloned());
        entities.extend(owned_items(&packet["items"]));
        if let Some(me) = map_snap["entities"].as_array() {
            entities.extend(me.iter().cloned());
        }
        entities.extend(phase_out.entities);

        let mut relations = Vec::new();
        relations.extend(piles.relations);
        if let Some(mr) = map_snap["relations"].as_array() {
            relations.extend(mr.iter().cloned());
        }
        relations.extend(mem.relations);
        relations.extend(phase_out.relations);
        SIM_PROF_CLONE_NS.fetch_add(t_cl.elapsed().as_nanos() as u64, Ordering::Relaxed);

        let mut public = Map::new();
        public.insert("phase".into(), core["phase"].clone());
        public.insert("entities".into(), Value::Array(entities));
        public.insert("relations".into(), Value::Array(relations));
        public.insert("memory".into(), Value::Array(mem.memory));
        let legal = if let Some(sec) = choices {
            public.insert("decoder_bank".into(), sec.decoder_bank);
            public.insert("selection_context".into(), sec.selection_context);
            json!({"candidates": sec.candidates})
        } else {
            json!({"candidates": []})
        };
        Ok((Value::Object(public), legal))
    }

    fn assemble(&mut self, packet: &Value, executed: Option<Value>) -> Result<Value, String> {
        let core = &packet["core"];
        let terminal = core["phase"].as_str() == Some("terminal");
        let (public, legal) = if terminal {
            (
                json!({"phase": "terminal", "outcome": core["outcome"]}),
                json!({"candidates": []}),
            )
        } else {
            self.build_public_and_legal(packet, false)?
        };

        let mut route = Map::new();
        route.insert("episode_id".into(), json!(self.episode_id));
        route.insert("state_version".into(), json!(self.version));
        if !terminal {
            self.decisions += 1;
            let decision = format!("{}:{}", self.episode_id, self.decisions);
            route.insert("decision_id".into(), json!(decision));
            if let Some(sel) = public.get("selection_context").filter(|v| v.is_object()) {
                let rev = sel["selected_count"].as_u64().unwrap_or(0);
                let base = self.version.saturating_sub(rev);
                let sref = format!("{}:select:{base}", self.episode_id);
                route.insert("selection_id".into(), json!(sref));
                route.insert("selection_revision".into(), json!(rev));
                route.insert("base_public_version".into(), json!(base));
                route.insert("action_bank_version".into(), json!(sref));
            } else {
                route.insert("selection_id".into(), Value::Null);
                route.insert("selection_revision".into(), Value::Null);
                route.insert("base_public_version".into(), json!(self.version));
                route.insert("action_bank_version".into(), json!(decision));
            }
        }

        let mut events = Vec::new();
        if let Some(ex) = executed {
            events.push(ex);
        }
        if let Some(notices) = packet["events"].as_array() {
            for src in notices {
                let mut n = src.as_object().cloned().unwrap_or_default();
                if let Some(num) = n.remove("number").and_then(|v| v.as_u64()) {
                    let abs = self.encounter_base + num;
                    self.encounters = self.encounters.max(abs);
                    n.insert(
                        "encounter_id".into(),
                        json!(format!("{}:encounter:{abs}", self.episode_id)),
                    );
                }
                events.push(Value::Object(n));
            }
        }

        let mut frame = Map::new();
        frame.insert("type".into(), json!("decision_frame"));
        frame.insert(
            "contract".into(),
            contract(self.ascension, self.initialization.as_deref()),
        );
        frame.insert(
            "boundary".into(),
            json!(if terminal { "terminal" } else { "decision" }),
        );
        if terminal {
            self.last_decision_id = None;
            self.last_candidates = None;
        } else {
            self.last_decision_id = route
                .get("decision_id")
                .and_then(|v| v.as_str())
                .map(str::to_owned);
            self.last_candidates = legal.get("candidates").and_then(|v| v.as_array()).cloned();
        }
        frame.insert("routing".into(), Value::Object(route));
        frame.insert("public".into(), public);
        frame.insert("legal".into(), legal);
        if !terminal {
            if let Some(priv_v) = packet.get("privileged").filter(|v| !v.is_null()) {
                frame.insert("privileged".into(), priv_v.clone());
            }
        }
        frame.insert("events".into(), Value::Array(events));
        Ok(Value::Object(frame))
    }

    fn build_split_public_and_legal(
        &self,
        packet: &mut Value,
        completed_map: bool,
    ) -> Result<(Value, Value, usize, usize, usize), String> {
        let core = &packet["core"];
        let deck_snap = self.deck_cache.as_ref().ok_or("Missing deck snapshot")?;
        let bindings = &packet["actions"];
        let hand_bindings = bindings
            .get("hand")
            .and_then(|v| v.as_array())
            .map(|a| a.as_slice())
            .unwrap_or(&[]);
        let t_p = Instant::now();
        let piles = combat_piles(&packet["piles"], deck_snap.deck_refs.len(), hand_bindings)?;
        SIM_PROF_PILES_NS.fetch_add(t_p.elapsed().as_nanos() as u64, Ordering::Relaxed);
        let t_a = Instant::now();
        let (choices, index) = if completed_map {
            (None, None)
        } else {
            let (sec, idx) = decision_sections(core, bindings, Some(deck_snap), Some(&piles))?;
            (Some(sec), Some(idx))
        };
        SIM_PROF_ACTIONS_NS.fetch_add(t_a.elapsed().as_nanos() as u64, Ordering::Relaxed);
        let t_ph = Instant::now();
        let phase_out = if let Some(idx) = &index {
            phase_entities(core, bindings, &piles, &packet["room"], idx)?
        } else {
            let dummy = crate::sim::training_actions::ActionIndex::default();
            phase_entities(core, bindings, &piles, &packet["room"], &dummy)?
        };
        let mem = memory_view(&packet["memory"], &piles.uid_refs);
        SIM_PROF_PHASE_NS.fetch_add(t_ph.elapsed().as_nanos() as u64, Ordering::Relaxed);

        let t_cl = Instant::now();
        let owned = owned_items(&packet["items"]);
        let phase = core["phase"].clone();
        let actors = packet["actors"].as_array_mut().ok_or("Missing actors")?;
        let mut entities = Vec::with_capacity(
            actors.len() + piles.entities.len() + owned.len() + phase_out.entities.len(),
        );
        let mut actors = std::mem::take(actors).into_iter();
        entities.push(actors.next().ok_or("Missing player")?);
        let deck_insert_pos = entities.len(); // 1 (right after player)
        entities.extend(piles.entities);
        entities.extend(actors);
        entities.extend(owned);
        let map_insert_pos = entities.len(); // right before phase_out
        entities.extend(phase_out.entities);

        let map_rel_insert_pos = piles.relations.len();
        let mut relations = Vec::with_capacity(
            piles.relations.len() + mem.relations.len() + phase_out.relations.len(),
        );
        relations.extend(piles.relations);
        relations.extend(mem.relations);
        relations.extend(phase_out.relations);
        SIM_PROF_CLONE_NS.fetch_add(t_cl.elapsed().as_nanos() as u64, Ordering::Relaxed);

        let mut public = Map::new();
        public.insert("phase".into(), phase);
        public.insert("entities".into(), Value::Array(entities));
        public.insert("relations".into(), Value::Array(relations));
        public.insert("memory".into(), Value::Array(mem.memory));
        let legal = if let Some(sec) = choices {
            public.insert("decoder_bank".into(), sec.decoder_bank);
            public.insert("selection_context".into(), sec.selection_context);
            let mut legal = Map::new();
            legal.insert("candidates".into(), Value::Array(sec.candidates));
            Value::Object(legal)
        } else {
            json!({"candidates": []})
        };
        Ok((
            Value::Object(public),
            legal,
            deck_insert_pos,
            map_insert_pos,
            map_rel_insert_pos,
        ))
    }

    fn assemble_split(
        &mut self,
        mut packet: Value,
        executed: Option<Value>,
    ) -> Result<SplitFrame, String> {
        let core = &packet["core"];
        let terminal = core["phase"].as_str() == Some("terminal");
        let (public, legal, deck_pos, map_pos, map_rel_pos, deck_arc, map_arc) = if terminal {
            (
                json!({"phase": "terminal", "outcome": core["outcome"]}),
                json!({"candidates": []}),
                0,
                0,
                0,
                None,
                None,
            )
        } else {
            let (p, l, dp, mp, mrp) = self.build_split_public_and_legal(&mut packet, false)?;
            (
                p,
                l,
                dp,
                mp,
                mrp,
                self.deck_static.clone(),
                self.map_static.clone(),
            )
        };

        let mut route = Map::new();
        route.insert("episode_id".into(), json!(self.episode_id));
        route.insert("state_version".into(), json!(self.version));
        if !terminal {
            self.decisions += 1;
            let decision = format!("{}:{}", self.episode_id, self.decisions);
            route.insert("decision_id".into(), json!(decision));
            if let Some(sel) = public.get("selection_context").filter(|v| v.is_object()) {
                let rev = sel["selected_count"].as_u64().unwrap_or(0);
                let base = self.version.saturating_sub(rev);
                let sref = format!("{}:select:{base}", self.episode_id);
                route.insert("selection_id".into(), json!(sref));
                route.insert("selection_revision".into(), json!(rev));
                route.insert("base_public_version".into(), json!(base));
                route.insert("action_bank_version".into(), json!(sref));
            } else {
                route.insert("selection_id".into(), Value::Null);
                route.insert("selection_revision".into(), Value::Null);
                route.insert("base_public_version".into(), json!(self.version));
                route.insert("action_bank_version".into(), json!(decision));
            }
        }

        let mut events = Vec::new();
        if let Some(ex) = executed {
            events.push(ex);
        }
        if let Some(notices) = packet["events"].as_array() {
            for src in notices {
                let mut n = src.as_object().cloned().unwrap_or_default();
                if let Some(num) = n.remove("number").and_then(|v| v.as_u64()) {
                    let abs = self.encounter_base + num;
                    self.encounters = self.encounters.max(abs);
                    n.insert(
                        "encounter_id".into(),
                        json!(format!("{}:encounter:{abs}", self.episode_id)),
                    );
                }
                events.push(Value::Object(n));
            }
        }

        let mut frame = Map::new();
        frame.insert("type".into(), json!("decision_frame"));
        frame.insert(
            "contract".into(),
            contract(self.ascension, self.initialization.as_deref()),
        );
        frame.insert(
            "boundary".into(),
            json!(if terminal { "terminal" } else { "decision" }),
        );
        if terminal {
            self.last_decision_id = None;
            self.last_candidates = None;
        } else {
            self.last_decision_id = route
                .get("decision_id")
                .and_then(|v| v.as_str())
                .map(str::to_owned);
            self.last_candidates = legal.get("candidates").and_then(|v| v.as_array()).cloned();
        }
        frame.insert("routing".into(), Value::Object(route));
        frame.insert("public".into(), public);
        frame.insert("legal".into(), legal);
        if !terminal {
            if let Some(priv_v) = packet.get_mut("privileged").filter(|v| !v.is_null()) {
                frame.insert("privileged".into(), priv_v.take());
            }
        }
        frame.insert("events".into(), Value::Array(events));
        let enemies = self.enemy_evidence();
        Ok(SplitFrame {
            frame: Value::Object(frame),
            enemies,
            deck: deck_arc,
            map: map_arc,
            deck_insert_pos: deck_pos,
            map_insert_pos: map_pos,
            map_rel_insert_pos: map_rel_pos,
        })
    }

    fn enemy_evidence(&self) -> EnemyEvidence {
        // Exactly the projection used by actors_public::public_creatures.
        // A retained corpse (e.g. Illusion) still occupies a public position.
        let mut enemies = EnemyEvidence::default();
        if let Some(combat) = self
            .current
            .as_ref()
            .filter(|c| c.game.phase() == sts2_core::Phase::Combat)
            .and_then(|c| c.game.combat.as_ref())
        {
            enemies.encounter = self.encounters;
            for &uid in &combat.enemy_uids {
                if combat.is_removed_corpse(uid) {
                    enemies.removed.push(uid.0.get());
                } else {
                    enemies.active.push(uid.0.get());
                }
            }
        }
        enemies
    }

    pub fn reset_split(
        &mut self,
        character: &str,
        seed: &str,
        ascension: u8,
    ) -> Result<SplitFrame, String> {
        let ch = if character.starts_with("CHARACTER.") {
            character.to_owned()
        } else {
            format!("CHARACTER.{}", character.to_uppercase())
        };
        let req = json!({
            "cmd": "reset",
            "game": GAME,
            "character": ch,
            "seed": seed,
            "ascension": ascension,
            "value_boundaries": self.record_value_boundaries
        });
        let packet = self.request_packet(req)?;
        self.new_episode(None, ascension);
        self.assemble_split(packet, None)
    }

    pub fn step_index_split(&mut self, index: usize) -> Result<SplitFrame, String> {
        let executed = if let (Some(dec_id), Some(cands)) = (
            self.last_decision_id.as_deref(),
            self.last_candidates.as_deref(),
        ) {
            let cand = cands.get(index).ok_or("Candidate index out of range")?;
            let mut action = cand.as_object().cloned().unwrap_or_default();
            let cref = action.remove("candidate_ref").unwrap_or(Value::Null);
            Some(json!({
                "type": "candidate_executed",
                "decision_id": dec_id,
                "state_version": self.version,
                "candidate_ref": cref,
                "action": Value::Object(action)
            }))
        } else {
            return Err("No active decision frame".into());
        };
        let packet = self.request_packet(json!({"cmd": "step", "index": index}))?;
        self.version += 1;
        self.last_decision_id = None;
        self.last_candidates = None;
        self.assemble_split(packet, executed)
    }

    pub fn resume_packet_split(
        &mut self,
        mode: &str,
        save: Value,
        encounter: Option<&str>,
        fresh_seed: Option<u64>,
    ) -> Result<SplitFrame, String> {
        let asc = save["spire_standalone"]["ascension"].as_u64().unwrap_or(10) as u8;
        let mut req = json!({
            "cmd": mode,
            "save": save,
            "observation": "training",
            "privileged": self.privileged || mode == "value_map",
            "value_boundaries": self.record_value_boundaries
        });
        if let Some(enc) = encounter {
            req["encounter"] = json!(enc);
        }
        if let Some(fs) = fresh_seed {
            req["fresh_seed"] = json!(fs);
        }
        self.activate();
        self.deck_ver = None;
        self.deck_static = None;
        self.map_ver = None;
        self.map_static = None;
        self.future_ver = None;
        let packet = handle(&mut self.current, &mut self.slots, &req)?;
        if let Some(raw_deck) = packet.get("deck").and_then(|v| v.as_array()) {
            let mut snap = deck(raw_deck)?;
            self.deck_static = Some(build_static_deck(&snap, self.clean_assets.as_deref(), true));
            if let Some(ref assets) = self.clean_assets {
                for ent in &mut snap.entities {
                    if let Some(m) = ent.as_object() {
                        *ent = Value::Object(clean_entity(assets, m, false, true));
                    }
                }
            }
            self.deck_cache = Some(snap);
        }
        if let Some(m) = packet.get("map") {
            let mut mc = m.clone();
            self.map_static = Some(build_static_map(&mc, self.clean_assets.as_deref(), true));
            if let Some(ref assets) = self.clean_assets {
                if let Some(arr) = mc.get_mut("entities").and_then(|v| v.as_array_mut()) {
                    for ent in arr.iter_mut() {
                        if let Some(mp) = ent.as_object() {
                            *ent = Value::Object(clean_entity(assets, mp, false, true));
                        }
                    }
                }
            }
            self.map_cache = Some(mc);
        }
        let init = if mode == "resume_fight" {
            "fight-resume-v1"
        } else {
            "act-resume-v1"
        };
        self.new_episode(Some(init.into()), asc);
        self.assemble_split(packet, None)
    }

    pub fn reset(&mut self, character: &str, seed: &str, ascension: u8) -> Result<Value, String> {
        let ch = if character.starts_with("CHARACTER.") {
            character.to_owned()
        } else {
            format!("CHARACTER.{}", character.to_uppercase())
        };
        let req = json!({
            "cmd": "reset",
            "game": GAME,
            "character": ch,
            "seed": seed,
            "ascension": ascension,
            "value_boundaries": self.record_value_boundaries
        });
        let packet = self.request_packet(req)?;
        self.new_episode(None, ascension);
        self.assemble(&packet, None)
    }

    pub fn step_index(&mut self, index: usize) -> Result<Value, String> {
        let executed = if let (Some(dec_id), Some(cands)) = (
            self.last_decision_id.as_deref(),
            self.last_candidates.as_deref(),
        ) {
            let cand = cands.get(index).ok_or("Candidate index out of range")?;
            let mut action = cand.as_object().cloned().unwrap_or_default();
            let cref = action.remove("candidate_ref").unwrap_or(Value::Null);
            Some(json!({
                "type": "candidate_executed",
                "decision_id": dec_id,
                "state_version": self.version,
                "candidate_ref": cref,
                "action": Value::Object(action)
            }))
        } else {
            return Err("No active decision frame".into());
        };
        let packet = self.request_packet(json!({"cmd": "step", "index": index}))?;
        self.version += 1;
        self.last_decision_id = None;
        self.last_candidates = None;
        self.assemble(&packet, executed)
    }

    pub fn enable_value_boundaries(&mut self) -> Result<Value, String> {
        self.activate();
        self.record_value_boundaries = true;
        if self.current.is_some() {
            handle(
                &mut self.current,
                &mut self.slots,
                &json!({"cmd": "enable_value_boundaries"}),
            )
        } else {
            Ok(json!({"type": "ok"}))
        }
    }

    pub fn map_checkpoint(&mut self) -> Result<Value, String> {
        self.activate();
        handle(
            &mut self.current,
            &mut self.slots,
            &json!({"cmd": "map_checkpoint"}),
        )
    }

    pub fn fight_value_boundary(&mut self, died: bool) -> Result<Value, String> {
        self.activate();
        handle(
            &mut self.current,
            &mut self.slots,
            &json!({"cmd": "fight_value_boundary", "died": died}),
        )
    }

    pub fn fight_value_boundary_frames(
        &mut self,
        died: bool,
        need_context_save: bool,
    ) -> Result<Value, String> {
        self.activate();
        handle(
            &mut self.current,
            &mut self.slots,
            &json!({
                "cmd": "fight_value_boundary_frames",
                "died": died,
                "need_context_save": need_context_save,
            }),
        )
    }

    /// Assemble a `value_map` frame from an in-memory campaign packet without mutating engine caches.
    pub fn build_value_map_frame(&self, packet: &Value) -> Result<Value, String> {
        let raw_deck = packet
            .get("deck")
            .and_then(|v| v.as_array())
            .ok_or("Missing deck in value_map packet")?;
        let deck_snap = deck(raw_deck)?;
        let map_snap = packet.get("map").ok_or("Missing map in value_map packet")?;
        let completed_map = packet["core"]["legal"]
            .as_array()
            .is_none_or(|a| a.is_empty());
        let (public, legal) =
            Self::build_public_and_legal_with(packet, &deck_snap, map_snap, completed_map)?;
        if public.get("phase").and_then(|v| v.as_str()) != Some("map") {
            return Err("Invalid privileged map valuation frame: phase is not map".into());
        }
        let priv_v = packet
            .get("privileged")
            .filter(|v| !v.is_null())
            .ok_or("Invalid privileged map valuation frame: missing privileged")?;
        Ok(json!({
            "type": if completed_map { "value_map" } else { "decision_frame" },
            "contract": contract(self.ascension, Some("act-resume-v1")),
            "public": public,
            "legal": legal,
            "privileged": priv_v,
            "episode_mode": "run",
        }))
    }

    pub fn reseed(&mut self, seed: u64) -> Result<Value, String> {
        self.activate();
        handle(
            &mut self.current,
            &mut self.slots,
            &json!({"cmd": "reseed", "seed": seed}),
        )
    }

    pub fn resume_packet(
        &mut self,
        mode: &str,
        save: Value,
        encounter: Option<&str>,
        fresh_seed: Option<u64>,
    ) -> Result<Value, String> {
        let asc = save["spire_standalone"]["ascension"].as_u64().unwrap_or(10) as u8;
        let mut req = json!({
            "cmd": mode,
            "save": save,
            "observation": "training",
            "privileged": self.privileged || mode == "value_map",
            "value_boundaries": self.record_value_boundaries
        });
        if let Some(enc) = encounter {
            req["encounter"] = json!(enc);
        }
        if let Some(fs) = fresh_seed {
            req["fresh_seed"] = json!(fs);
        }
        // Full snapshot on resume (clear section caches)
        self.activate();
        self.deck_ver = None;
        self.map_ver = None;
        self.future_ver = None;
        let packet = handle(&mut self.current, &mut self.slots, &req)?;
        if let Some(raw_deck) = packet.get("deck").and_then(|v| v.as_array()) {
            self.deck_cache = Some(deck(raw_deck)?);
        }
        if let Some(m) = packet.get("map") {
            self.map_cache = Some(m.clone());
        }
        let init = if mode == "resume_fight" {
            "fight-resume-v1"
        } else {
            "act-resume-v1"
        };
        self.new_episode(Some(init.into()), asc);
        if mode == "value_map"
            && packet["core"]["legal"]
                .as_array()
                .is_none_or(|a| a.is_empty())
        {
            let (public, legal) = self.build_public_and_legal(&packet, true)?;
            return Ok(json!({
                "type": "value_map",
                "contract": contract(self.ascension, self.initialization.as_deref()),
                "public": public,
                "legal": legal,
                "privileged": packet["privileged"]
            }));
        }
        self.assemble(&packet, None)
    }
}

pub(crate) fn automatic(candidates: &[Candidate]) -> bool {
    candidates.len() == 1
}

pub(crate) enum TrainingStep {
    Forced(ForcedStep),
    Observed(TrainingObservation),
}

/// Only uninterrupted visibility, progress and execution evidence cross an
/// automatic boundary. A changed map has no rows in common with the root.
pub(crate) struct ForcedStep {
    pub progress: StepProgress,
    pub act: u32,
    pub floor: u32,
    pub in_combat: bool,
    pub map_version: Option<u64>,
    pub enemies: EnemyEvidence,
    pub candidates: Arc<Vec<Candidate>>,
    pub events: Vec<Value>,
}

/// A transient view for the numerical encoder. Published fields remain
/// heterogeneous, as required by the installed vocabulary. The command,
/// boundary, candidates, static versions and Critic never use a JSON packet.
#[derive(Default)]
pub(crate) struct TrainingObservation {
    pub progress: StepProgress,
    pub victory: Option<bool>,
    pub in_combat: bool,
    pub entities: Vec<Map<String, Value>>,
    pub relations: Vec<Value>,
    pub selection: Value,
    pub candidates: Arc<Vec<Candidate>>,
    pub events: Vec<Value>,
    pub enemies: EnemyEvidence,
    pub deck: Option<Arc<StaticDeck>>,
    pub map: Option<Arc<StaticMap>>,
    pub deck_insert_pos: usize,
    pub map_insert_pos: usize,
    pub map_rel_insert_pos: usize,
    pub critic: Vec<CriticRow>,
    pub future: Arc<Vec<CriticRow>>,
}

impl NativeTrainingEngine {
    pub(crate) fn reset_training(
        &mut self,
        character: &str,
        seed: &str,
        ascension: u8,
    ) -> Result<TrainingStep, String> {
        // Retire the previous decision even if campaign initialization fails.
        self.training_candidates = None;
        self.last_candidates = None;
        self.last_decision_id = None;
        let ch = if character.starts_with("CHARACTER.") {
            character.to_owned()
        } else {
            format!("CHARACTER.{}", character.to_uppercase())
        };
        self.current = Some(Campaign::reset_training(
            &ch,
            seed,
            ascension,
            self.record_value_boundaries,
        )?);
        self.new_episode(None, ascension);
        self.training_observation(StepProgress::default())
    }

    pub(crate) fn step_training(&mut self, index: usize) -> Result<TrainingStep, String> {
        // Taking the gate before advance also retires it on simulator failure.
        let previous = self
            .training_candidates
            .take()
            .ok_or("No active decision frame")?;
        let action = previous.get(index).ok_or("Candidate index out of range")?;
        let decision = self.decisions;
        let progress = self
            .current
            .as_mut()
            .ok_or("No active campaign")?
            .advance_training(index)?;
        self.version += 1;
        let mut observation = self.training_observation(progress)?;
        // Only a settlement involving a forced command retains events.
        if previous.len() == 1 || matches!(observation, TrainingStep::Forced(_)) {
            let mut event = json!({
                "type": "candidate_executed",
                "decision_id": format!("{}:{decision}", self.episode_id),
                "state_version": self.version - 1,
                "candidate_ref": format!("c{index}"),
            });
            event["action"] = action.diagnostic();
            let events = match &mut observation {
                TrainingStep::Forced(step) => &mut step.events,
                TrainingStep::Observed(step) => &mut step.events,
            };
            events.insert(0, event);
        }
        Ok(observation)
    }

    fn training_observation(&mut self, progress: StepProgress) -> Result<TrainingStep, String> {
        let campaign = self.current.as_ref().unwrap();
        let mut events = campaign.training_events()?;
        for event in &mut events {
            let notice = event.as_object_mut().unwrap();
            if let Some(number) = notice.remove("number").and_then(|v| v.as_u64()) {
                let abs = self.encounter_base + number;
                self.encounters = self.encounters.max(abs);
                notice.insert(
                    "encounter_id".into(),
                    format!("{}:encounter:{abs}", self.episode_id).into(),
                );
            }
        }
        if campaign.game.phase() == sts2_core::Phase::RunOver {
            return Ok(TrainingStep::Observed(TrainingObservation {
                progress,
                victory: Some(campaign.game.run_state.player_won),
                events,
                ..Default::default()
            }));
        }

        let versions = campaign.training_versions(self.privileged);
        if self.deck_ver != Some(versions.deck) {
            let snapshot = deck(&campaign.training_deck())?;
            self.deck_static = Some(build_static_deck(&snapshot, None, false));
            self.deck_cache = Some(snapshot);
            self.deck_ver = Some(versions.deck);
        }
        let deck = self.deck_cache.as_ref().unwrap();
        let offset = deck.deck_refs.len();
        let mut decision = campaign.training_decision(offset)?;
        // A singleton selection may refer to an instance in a sorted pile.
        // Keep those bindings for the event, even though no frame is published.
        let piles = if decision.legal.len() == 1
            && decision.bindings.hand.is_empty()
            && decision.bindings.selection.is_none()
        {
            Default::default()
        } else {
            crate::sim::public_cards::training_piles(
                spire_campaign::cards_public::training_piles(&campaign.game),
                offset,
                &mut decision.bindings.hand,
            )?
        };
        let (candidates, selection, index) = training_candidates(&decision, deck, &piles)?;
        let candidates = Arc::new(candidates);
        let in_combat = campaign.game.phase() == sts2_core::Phase::Combat;
        let mut enemies = self.enemy_evidence();
        if automatic(&candidates) {
            let (act, floor) = campaign.training_position()?;
            if let Some(combat) = &campaign.game.combat {
                // public_rows skips a dangling uid even if not marked removed.
                enemies
                    .active
                    .retain(|&uid| combat.creatures.iter().any(|e| e.id.get() == uid));
            }
            let map_version = self
                .map_static
                .as_ref()
                .filter(|_| self.map_ver == Some(versions.map))
                .map(|map| map.unique_id);
            self.decisions += 1;
            self.training_candidates = Some(candidates.clone());
            return Ok(TrainingStep::Forced(ForcedStep {
                progress,
                act,
                floor,
                in_combat,
                map_version,
                enemies,
                candidates,
                events,
            }));
        }
        if self.map_ver != Some(versions.map) {
            self.map_static = Some(build_static_map(&campaign.training_map(), None, false));
            self.map_ver = Some(versions.map);
        }
        let mut observation = TrainingObservation {
            progress,
            events,
            in_combat,
            enemies,
            deck: self.deck_static.clone(),
            map: self.map_static.clone(),
            deck_insert_pos: 1,
            selection,
            candidates: candidates.clone(),
            ..Default::default()
        };
        let mut actors = campaign.training_actors().into_iter();
        let player = actors.next().ok_or("Missing player")?;
        let fields = |entity| {
            let Value::Object(fields) = entity else {
                unreachable!()
            };
            fields
        };
        observation.entities.push(fields(player));
        let phase = crate::sim::phase_entities::project(
            decision.phase,
            offset,
            &decision.room_facts,
            decision.bindings.selection.as_ref(),
            &piles,
            &decision.room_inputs,
            &index,
        )?;
        let (memory, known) = campaign.training_memory();
        let mem = crate::sim::public_memory::project(memory, known, &piles.uid_refs);
        let owned = crate::sim::public_items::training_owned(&campaign.game);
        observation.entities.extend(
            piles
                .entities
                .into_iter()
                .chain(actors)
                .chain(owned)
                .map(fields),
        );
        observation.map_insert_pos = observation.entities.len();
        observation
            .entities
            .extend(phase.entities.into_iter().chain(mem.memory).map(fields));
        observation.map_rel_insert_pos = piles.relations.len();
        observation.relations = piles.relations;
        observation.relations.extend(mem.relations);
        observation.relations.extend(phase.relations);
        if let Some(version) = versions.future {
            if self.future_ver != Some(version) {
                self.training_future = Arc::new(
                    campaign
                        .training_future()
                        .into_iter()
                        .filter(crate::training::frame::critic_future)
                        .collect(),
                );
                self.future_ver = Some(version);
            }
            observation.critic = campaign.training_critic()?;
            observation.future = self.training_future.clone();
        }
        self.decisions += 1;
        self.training_candidates = Some(candidates);
        Ok(TrainingStep::Observed(observation))
    }
}

#[cfg(test)]
mod training_tests {
    use super::*;

    #[test]
    fn claws_binds_deck_instances_while_the_original_room_remains_active() {
        use sts2_content::cards::spec_index::card_pod_from_id;
        use sts2_core::{cards::CardId, runstate::PendingClawsSelection};
        let mut engine = NativeTrainingEngine::new(false);
        engine.reset_training("SILENT", "GRP-97730-3-2", 0).unwrap();
        let state = &mut engine.current.as_mut().unwrap().game.run_state;
        let maul = card_pod_from_id(CardId::Maul, false).unwrap();
        state.pending_claws_selection = Some(PendingClawsSelection {
            candidates: vec![(1, maul), (3, maul)],
            selected: vec![0],
            max_count: 2,
        });
        let TrainingStep::Observed(observed) = engine
            .training_observation(StepProgress::default())
            .unwrap()
        else {
            panic!("Claws should offer two candidates");
        };
        let source = &engine.deck_cache.as_ref().unwrap().deck_refs[3];
        assert_eq!(observed.candidates[0].verb, "SELECT_ONE");
        assert_eq!(observed.candidates[0].source.as_ref(), Some(source));
        assert_eq!(observed.candidates[1].verb, "FINISH_SELECTION");
    }

    #[test]
    fn native_decisions_match_diagnostic_projection_through_settlement() {
        let mut direct = NativeTrainingEngine::new(true);
        let mut diagnostic = NativeTrainingEngine::new(true);
        let mut boundary = direct.reset_training("SILENT", "GRP-97730-3-2", 0).unwrap();
        let mut reference = diagnostic
            .reset_split("SILENT", "GRP-97730-3-2", 0)
            .unwrap();
        let mut phases = AHashSet::new();
        let mut forced = false;
        let mut root_map = None;
        let mut forced_verbs = AHashSet::new();
        for step in 0..2048 {
            assert_eq!(direct.version, diagnostic.version);
            let frame = &reference.frame;
            let public = &frame["public"];
            phases.insert(public["phase"].as_str().unwrap().to_owned());
            let candidates = frame["legal"]["candidates"].as_array().unwrap();
            let (actions, enemies, events, victory) = match &boundary {
                TrainingStep::Forced(s) => (&s.candidates, &s.enemies, &s.events, None),
                TrainingStep::Observed(s) => (&s.candidates, &s.enemies, &s.events, s.victory),
            };
            assert_eq!(actions.len(), candidates.len(), "step {step}");
            assert_eq!(
                matches!(boundary, TrainingStep::Forced(_)),
                candidates.len() == 1
            );
            for (index, (row, expected)) in actions.iter().zip(candidates).enumerate() {
                let mut action = row.diagnostic();
                action["candidate_ref"] = json!(format!("c{index}"));
                assert_eq!(&action, expected, "step {step} action {index}");
            }
            assert_eq!(enemies.active, reference.enemies.active);
            assert_eq!(enemies.removed, reference.enemies.removed);
            assert_eq!(enemies.encounter, reference.enemies.encounter);
            assert_eq!(victory, public["outcome"]["victory"].as_bool());
            if forced || candidates.len() == 1 {
                let expected_events = frame["events"]
                    .to_string()
                    .replace(&diagnostic.episode_id, &direct.episode_id);
                assert_eq!(json!(events).to_string(), expected_events);
            }
            if victory.is_some() {
                break;
            }
            forced = candidates.len() == 1;
            let player = &public["entities"][0];
            match &boundary {
                TrainingStep::Forced(s) => {
                    forced_verbs.insert(s.candidates[0].verb.clone());
                    assert_eq!(s.act, player["act"]);
                    assert_eq!(s.floor, player["floor"]);
                    assert_eq!(
                        s.in_combat,
                        player["round"].is_number() || public["phase"] == "combat"
                    );
                    assert_eq!(
                        s.map_version.is_some(),
                        root_map == reference.map.as_ref().map(|m| m.unique_id)
                    );
                }
                TrainingStep::Observed(observed) => {
                    root_map = reference.map.as_ref().map(|m| m.unique_id);
                    assert_eq!(&observed.entities[0], player.as_object().unwrap());
                    assert_eq!(
                        observed.in_combat,
                        player["round"].is_number() || public["phase"] == "combat"
                    );
                    assert_eq!(observed.selection, public["selection_context"]);
                    let (deck, map) = (
                        observed.deck.as_ref().unwrap(),
                        observed.map.as_ref().unwrap(),
                    );
                    assert!(
                        deck.entities_json.is_empty()
                            && map.entities_json.is_empty()
                            && map.relations_json.is_empty()
                    );
                    assert_eq!(
                        deck.entities_maps,
                        reference.deck.as_ref().unwrap().entities_maps
                    );
                    assert_eq!(
                        map.entities_maps,
                        reference.map.as_ref().unwrap().entities_maps
                    );
                    assert_eq!(map.relations, reference.map.as_ref().unwrap().relations);
                    let expected: Vec<_> = public["entities"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .chain(public["memory"].as_array().unwrap())
                        .collect();
                    assert_eq!(observed.entities.len(), expected.len(), "step {step}");
                    for (row, entity) in observed.entities.iter().zip(expected) {
                        assert_eq!(row, entity.as_object().unwrap(), "step {step}");
                    }
                    assert_eq!(observed.relations, *public["relations"].as_array().unwrap());
                    assert_eq!(observed.map_insert_pos, reference.map_insert_pos);
                    assert_eq!(observed.map_rel_insert_pos, reference.map_rel_insert_pos);
                    let critic: Vec<_> = observed.critic.iter().chain(observed.future.iter()).map(|item|
                    json!({"kind":item.kind,"symbol":item.symbol,"act":item.act,"order":item.order})).collect();
                    let expected: Vec<_> = frame["privileged"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .filter(|row| match row["kind"].as_str().unwrap() {
                            "event" | "boss" | "ancient" => false,
                            "normal" | "elite" => row["order"].as_u64().unwrap() < 3,
                            _ => true,
                        })
                        .cloned()
                        .collect();
                    assert_eq!(critic, expected);
                }
            }
            boundary = direct.step_training(0).unwrap();
            reference = diagnostic.step_index_split(0).unwrap();
        }
        for verb in ["END_TURN", "FINISH_SELECTION", "MOVE_TO_NODE"] {
            assert!(
                forced_verbs.contains(verb),
                "missing {verb} in {forced_verbs:?}"
            );
        }
        for phase in [
            "event",
            "map",
            "card_select",
            "combat",
            "rewards",
            "shop",
            "rest_site",
            "treasure",
            "terminal",
        ] {
            assert!(phases.contains(phase), "missing {phase} in {phases:?}");
        }
    }
}
