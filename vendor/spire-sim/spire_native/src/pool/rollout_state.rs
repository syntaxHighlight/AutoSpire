//! Rollout state machine matching `main/play/rollout.py`, `rewards.py`, `saves.py`,
//! `fights.py`, `value_boundaries.py`, `digests.py`, `control.py`, and `treasure_rule.py`.

use crate::enc::entities::number;
use crate::enc::frames::clean_entity;
use crate::enc::representation::{observation, RustObservation};
use crate::enc::vocab::EncAssets;
use crate::enc::EncCache;
use crate::pool::obs_cache::{encode_run_cache_spoc1, CachedMacroInput, CachedStepInput};
use crate::pool::zlib_ffi::{gzip_compress, sha256_hex, sha256_hex_parts};
use crate::sim::engine::{NativeTrainingEngine, SplitFrame};
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet, HashMap};

pub const CONTROL_VERSION: &str = "public-control-v1";
pub const EVENT_RULE: &str = "single-event-without-usable-potion-v1";
pub const TREASURE_RULE: &str = "treasure-open-take-leave-v1";
pub const SCHEMA: &str = "spire-trajectory-v1";

pub const REWARD_VERSION: &str = "outcome-v1";
pub const GAE_REWARD_VERSION: &str = "a10-terminal-outcome-v3";
pub const DENSE_REWARD_VERSION: &str = "a10-dense-progress-v1";
pub const VALUE_TARGET_VERSION: &str = "signed-win-resource-difference-v5";
pub const DENSE_VALUE_TARGET_VERSION: &str = "dense-return-resource-difference-v3";

const PLAYER_RESOURCES: &[&str] = &[
    "current_hp",
    "max_hp",
    "gold",
    "max_energy",
    "max_potion_slot_count",
    "base_orb_slot_count",
    "potions",
    "deck",
    "relics",
];

fn default_true() -> bool {
    true
}

#[derive(Clone, Deserialize)]
pub struct RoundConfig {
    pub precision: String,
    pub version: i64,
    pub policy_digest: String,
    pub vocabulary_hash: String,
    pub numeric_backend: Value,
    pub max_steps: usize,
    pub max_fight_steps: usize,
    pub ascension: u8,
    pub temperatures: HashMap<String, f64>,
    pub greedy_fights: bool,
    pub record_outside_values: bool,
    pub two_chain: bool,
    pub value_boundaries: bool,
    pub reward_version: String,
    pub iteration: Option<i64>,
    pub sample: bool,
    /// Layout: `trajectory` ("none" | "summary" | "full"), `combat_frames`, `segment`, `fight_entries`, `entry_saves`
    pub trajectory_mode: String,
    pub combat_frames: bool,
    pub keep_obs_cache: bool,
    #[serde(default = "default_true")]
    pub keep_shard_frames: bool,
    #[serde(default)]
    pub inline_boundary_values: bool,
    pub fight_entries_default: bool,
    pub entry_saves_default: bool,
}

#[derive(Clone, Deserialize)]
pub struct JobSpec {
    pub job_index: usize,
    pub character: String,
    pub seed: String,
    pub run_id: Option<String>,
    pub group: Option<String>,
    pub ascension: Option<u8>,
    pub until_act: Option<i64>,
    pub until_fight_end: bool,
    pub fresh_seed: Option<u64>,
    pub resume: Option<Value>,
    pub fight_entries: Option<bool>,
    pub entry_saves: Option<bool>,
    pub combat_frames: Option<bool>,
}

pub fn clean_frame_in_place(assets: &EncAssets, frame: &mut Value) {
    clean_frame_in_place_opt(assets, frame, false);
}

/// Fast in-place cleaner matching `clean_public` + candidate cleaning.
/// When `skip_precleaned` is true, static `map_node`s and `zone == "deck"` cards
/// already cleaned by `NativeTrainingEngine` are kept as-is without re-cloning.
pub fn clean_frame_in_place_opt(assets: &EncAssets, frame: &mut Value, skip_precleaned: bool) {
    let alpha = true; // ALPHA_GAME
    if let Some(pub_obj) = frame.get_mut("public").and_then(|v| v.as_object_mut()) {
        if let Some(ents) = pub_obj.get_mut("entities").and_then(|v| v.as_array_mut()) {
            for ent in ents.iter_mut() {
                if let Some(m) = ent.as_object() {
                    if skip_precleaned {
                        let et = m.get("entity_type").and_then(|v| v.as_str()).unwrap_or("");
                        if et == "map_node"
                            || (et == "card"
                                && m.get("zone").and_then(|v| v.as_str()) == Some("deck"))
                        {
                            continue;
                        }
                    }
                    *ent = Value::Object(clean_entity(assets, m, false, alpha));
                }
            }
        }
        if let Some(mem) = pub_obj.get_mut("memory").and_then(|v| v.as_array_mut()) {
            for ent in mem.iter_mut() {
                if let Some(m) = ent.as_object() {
                    *ent = Value::Object(clean_entity(assets, m, false, alpha));
                }
            }
        }
        if let Some(db) = pub_obj.get_mut("decoder_bank").and_then(|v| v.as_array_mut()) {
            for ent in db.iter_mut() {
                if let Some(m) = ent.as_object() {
                    *ent = Value::Object(clean_entity(assets, m, true, alpha));
                }
            }
        }
        for ctx_key in ["selection_context", "event_context"] {
            let remove_it = match pub_obj.get(ctx_key) {
                Some(Value::Object(m)) if !m.is_empty() => false,
                Some(_) => true,
                None => false,
            };
            if remove_it {
                pub_obj.remove(ctx_key);
            } else if let Some(val) = pub_obj.get_mut(ctx_key) {
                if let Some(m) = val.as_object() {
                    *val = Value::Object(clean_entity(assets, m, false, alpha));
                }
            }
        }
    }
    if let Some(cands) = frame
        .get_mut("legal")
        .and_then(|v| v.get_mut("candidates"))
        .and_then(|v| v.as_array_mut())
    {
        for c in cands.iter_mut() {
            if let Some(m) = c.as_object() {
                *c = Value::Object(clean_entity(assets, m, true, alpha));
            }
        }
    }
}

pub fn stand_split(sf: &SplitFrame) -> (Option<i64>, Option<i64>, Option<i64>) {
    let Some(ents) = sf.frame["public"]["entities"].as_array() else {
        return (None, None, None);
    };
    let mut act = None;
    let mut floor = None;
    for e in ents {
        if e.get("entity_type").and_then(|v| v.as_str()) == Some("player") {
            act = e.get("act").and_then(|v| v.as_i64());
            floor = e.get("floor").and_then(|v| v.as_i64());
            break;
        }
    }
    let mut max_row: Option<i64> = None;
    if let Some(ref mp) = sf.map {
        for e in &mp.entities_maps {
            if e.get("entity_type").and_then(|v| v.as_str()) == Some("map_node") {
                if let Some(fl) = e.get("floor").and_then(|v| v.as_i64()) {
                    max_row = Some(max_row.map_or(fl, |m| m.max(fl)));
                }
            }
        }
    }
    match (act, floor) {
        (Some(a), Some(f)) => (Some(a), Some(f), max_row.map(|m| m + 1)),
        _ => (None, None, None),
    }
}

pub fn stand(frame: &Value) -> (Option<i64>, Option<i64>, Option<i64>) {
    let Some(ents) = frame["public"]["entities"].as_array() else {
        return (None, None, None);
    };
    let mut act = None;
    let mut floor = None;
    let mut max_row: Option<i64> = None;
    for e in ents {
        let et = e.get("entity_type").and_then(|v| v.as_str()).unwrap_or("");
        if et == "player" && act.is_none() {
            act = e.get("act").and_then(|v| v.as_i64());
            floor = e.get("floor").and_then(|v| v.as_i64());
        } else if et == "map_node" {
            if let Some(fl) = e.get("floor").and_then(|v| v.as_i64()) {
                max_row = Some(max_row.map_or(fl, |m| m.max(fl)));
            }
        }
    }
    match (act, floor) {
        (Some(a), Some(f)) => (Some(a), Some(f), max_row.map(|m| m + 1)),
        _ => (None, None, None),
    }
}

pub fn vitals(frame: &Value) -> (Option<i64>, Option<i64>) {
    if let Some(ents) = frame["public"]["entities"].as_array() {
        for e in ents {
            if e.get("entity_type").and_then(|v| v.as_str()) == Some("player") {
                return (
                    e.get("hp").and_then(|v| v.as_i64()),
                    e.get("max_hp").and_then(|v| v.as_i64()),
                );
            }
        }
    }
    if frame.get("boundary").and_then(|v| v.as_str()) == Some("terminal") {
        let out = &frame["public"]["outcome"];
        return (
            out.get("hp").and_then(|v| v.as_i64()),
            out.get("max_hp").and_then(|v| v.as_i64()),
        );
    }
    (None, None)
}

pub fn public_inventory_state(frame: &Value, resources: bool) -> Option<Value> {
    let ents = frame["public"]["entities"].as_array()?;
    let mut player: Option<&Map<String, Value>> = None;
    let mut potions: Vec<(i64, Value)> = Vec::new();
    let mut max_row: Option<i64> = None;
    let mut relics: i64 = 0;
    let mut cards: i64 = 0;
    let mut attacks: i64 = 0;
    let mut skills: i64 = 0;
    let mut powers: i64 = 0;
    let mut curses: i64 = 0;
    let mut statuses: i64 = 0;
    let mut upgraded: i64 = 0;
    let mut growth: BTreeMap<String, Vec<Value>> = BTreeMap::new();

    for e in ents {
        let Some(m) = e.as_object() else { continue };
        let kind = m.get("entity_type").and_then(|v| v.as_str()).unwrap_or("");
        match kind {
            "player" if player.is_none() => player = Some(m),
            "potion" if m.get("owner_ref").and_then(|v| v.as_str()) == Some("player") => {
                let slot = m.get("slot").and_then(|v| v.as_i64()).unwrap_or(0);
                potions.push((slot, m.get("content_id").cloned().unwrap_or(Value::Null)));
            }
            "card" if m.get("zone").and_then(|v| v.as_str()) == Some("deck") => {
                cards += 1;
                match m.get("card_type").and_then(|v| v.as_str()) {
                    Some("Attack") => attacks += 1,
                    Some("Skill") => skills += 1,
                    Some("Power") => powers += 1,
                    Some("Curse") => curses += 1,
                    Some("Status") => statuses += 1,
                    _ => {}
                }
                if m.get("upgraded").and_then(|v| v.as_bool()) == Some(true) {
                    upgraded += 1;
                }
                if resources {
                    if let Some(cid) = m.get("content_id").and_then(|v| v.as_str()) {
                        let stat_key = match cid {
                            "CARD.GENETIC_ALGORITHM" => Some("Block"),
                            "CARD.THE_SCYTHE" => Some("Damage"),
                            "CARD.SHOW_OFF" => Some("AimPower"),
                            _ => None,
                        };
                        if let Some(sk) = stat_key {
                            let val = m
                                .get("stats")
                                .and_then(|v| v.as_object())
                                .and_then(|st| number(st, sk))
                                .map(|f| {
                                    if f.fract() == 0.0 {
                                        json!(f as i64)
                                    } else {
                                        json!(f)
                                    }
                                })
                                .unwrap_or(Value::Null);
                            growth.entry(cid.to_owned()).or_default().push(val);
                        }
                    }
                }
            }
            "relic" => relics += 1,
            "map_node" => {
                if let Some(fl) = m.get("floor").and_then(|v| v.as_i64()) {
                    max_row = Some(max_row.map_or(fl, |mx| mx.max(fl)));
                }
            }
            _ => {}
        }
    }
    let p = player?;
    potions.sort_by_key(|(s, _)| *s);
    let pot_list: Vec<Value> = potions.into_iter().map(|(_, c)| c).collect();
    let mut snap = json!({
        "act": p.get("act").cloned().unwrap_or(Value::Null),
        "floor": p.get("floor").cloned().unwrap_or(Value::Null),
        "act_floors": max_row.map(|m| json!(m + 1)).unwrap_or(Value::Null),
        "hp": p.get("hp").cloned().unwrap_or(Value::Null),
        "max_hp": p.get("max_hp").cloned().unwrap_or(Value::Null),
        "potions": pot_list,
        "capacity": p.get("capacity").cloned().unwrap_or(Value::Null),
        "deck": {
            "cards": cards,
            "attacks": attacks,
            "skills": skills,
            "powers": powers,
            "curses": curses,
            "statuses": statuses,
            "upgraded": upgraded,
        },
        "relics": relics,
    });
    if resources {
        snap["gold"] = p.get("gold").cloned().unwrap_or(Value::Null);
        snap["permanent_card_stats"] = json!(growth);
    }
    Some(snap)
}

pub fn potion_of(frame: &Value, candidate: &Value) -> Value {
    let first_src = candidate
        .get("source_refs")
        .and_then(|v| v.as_array())
        .and_then(|a| a.first())
        .and_then(|v| v.as_str());
    let Some(src) = first_src else {
        return Value::Null;
    };
    if let Some(ents) = frame["public"]["entities"].as_array() {
        for e in ents {
            if e.get("ref").and_then(|v| v.as_str()) == Some(src) {
                return e.get("content_id").cloned().unwrap_or(Value::Null);
            }
        }
    }
    Value::Null
}

pub fn enemies_left(frame: &Value) -> (i64, i64) {
    let mut hp_sum = 0i64;
    let mut max_sum = 0i64;
    if let Some(ents) = frame["public"]["entities"].as_array() {
        for e in ents {
            if e.get("entity_type").and_then(|v| v.as_str()) == Some("enemy") {
                let hp = e.get("hp").and_then(|v| v.as_i64()).unwrap_or(0);
                if hp > 0 {
                    hp_sum += hp;
                    let mx = e.get("max_hp").and_then(|v| v.as_i64()).unwrap_or(hp);
                    max_sum += if mx > 0 { mx } else { hp };
                }
            }
        }
    }
    (hp_sum, max_sum)
}

pub fn controller_for(phase: &str, candidates: &[Value]) -> Option<&'static str> {
    if phase == "treasure" {
        if candidates
            .iter()
            .any(|c| c.get("verb").and_then(|v| v.as_str()) == Some("USE_POTION"))
        {
            return None;
        }
        let relic_choices = candidates
            .iter()
            .filter(|c| c.get("verb").and_then(|v| v.as_str()) == Some("TAKE_TREASURE_RELIC"))
            .count();
        if relic_choices > 1 {
            return None;
        }
        return Some("treasure_controller");
    }
    if phase == "crystal_sphere" {
        return Some("crystal_sphere_planner");
    }
    if phase == "event" {
        let mut non_discard = candidates
            .iter()
            .filter(|c| c.get("verb").and_then(|v| v.as_str()) != Some("DISCARD_POTION"));
        if let Some(first) = non_discard.next() {
            if non_discard.next().is_none()
                && first.get("verb").and_then(|v| v.as_str()) == Some("CHOOSE_EVENT_OPTION")
            {
                return Some("event_controller");
            }
        }
    }
    None
}

pub fn treasure_candidate(candidates: &[Value]) -> Result<(usize, String), String> {
    for verb in ["OPEN_CHEST", "TAKE_TREASURE_RELIC", "LEAVE_ROOM"] {
        let matches: Vec<(usize, &Value)> = candidates
            .iter()
            .enumerate()
            .filter(|(_, c)| c.get("verb").and_then(|v| v.as_str()) == Some(verb))
            .collect();
        if matches.len() > 1 {
            return Err(format!("Ordinary treasure requires one {verb} candidate"));
        }
        if let Some((idx, c)) = matches.first() {
            let cref = c["candidate_ref"]
                .as_str()
                .ok_or("Missing candidate_ref")?
                .to_owned();
            return Ok((*idx, cref));
        }
    }
    Err("Treasure has no open, relic or leave action".into())
}

pub fn segment_key(frame: &Value) -> (String, String) {
    let ep = frame["routing"]["episode_id"]
        .as_str()
        .unwrap_or("")
        .to_owned();
    let mode = frame["public"]
        .get("selection_context")
        .and_then(|v| v.get("mode"))
        .and_then(|v| v.as_str());
    let seg = if mode == Some("buffered") {
        frame["routing"]
            .get("selection_id")
            .and_then(|v| v.as_str())
    } else {
        None
    };
    let id = seg
        .or_else(|| frame["routing"]["decision_id"].as_str())
        .unwrap_or("")
        .to_owned();
    (ep, id)
}

pub struct MilestoneLedger {
    pub version: String,
    pub encounters: BTreeSet<String>,
    pub bosses: BTreeSet<i64>,
    pub victory_paid: bool,
    pub defeat_paid: bool,
    pub components: BTreeMap<String, f64>,
    pub last_position: Option<(i64, i64)>,
    pub third_act_first_boss_paid: bool,
}

impl MilestoneLedger {
    pub fn new(version: &str) -> Self {
        let mut components = BTreeMap::new();
        components.insert("victory".into(), 0.0);
        components.insert("defeat".into(), 0.0);
        Self {
            version: version.to_owned(),
            encounters: BTreeSet::new(),
            bosses: BTreeSet::new(),
            victory_paid: false,
            defeat_paid: false,
            components,
            last_position: None,
            third_act_first_boss_paid: false,
        }
    }

    pub fn outcome(&self) -> Option<bool> {
        if self.victory_paid {
            Some(true)
        } else if self.defeat_paid {
            Some(false)
        } else {
            None
        }
    }

    fn pay(&mut self, comp: &str, reward: f64) -> f64 {
        *self.components.entry(comp.to_owned()).or_insert(0.0) += reward;
        reward
    }

    fn victory(&mut self) -> Result<f64, String> {
        if self.defeat_paid {
            return Err("A lost run cannot be won".into());
        }
        if self.victory_paid {
            return Ok(0.0);
        }
        self.victory_paid = true;
        let v = if self.version == DENSE_REWARD_VERSION {
            3.0
        } else {
            1.0
        };
        Ok(self.pay("victory", v))
    }

    fn defeat(&mut self) -> Result<f64, String> {
        if self.victory_paid {
            return Err("A won run cannot be lost".into());
        }
        if self.defeat_paid {
            return Ok(0.0);
        }
        self.defeat_paid = true;
        let d = if self.version == DENSE_REWARD_VERSION {
            0.0
        } else {
            -1.0
        };
        Ok(self.pay("defeat", d))
    }

    fn floor_reward(&mut self, pos: Option<(i64, i64)>) -> f64 {
        let Some(p) = pos else { return 0.0 };
        if self.outcome().is_some() {
            return 0.0;
        }
        let prev = self.last_position;
        if let Some(pr) = prev {
            if p <= pr {
                return 0.0;
            }
        }
        self.last_position = Some(p);
        if prev.is_none() || p.1 < 1 {
            return 0.0;
        }
        self.pay("floor", 0.02)
    }

    pub fn finish(&mut self, won: bool) -> Result<f64, String> {
        if won {
            if !self.victory_paid {
                return Err("Terminal victory was not confirmed by the run's events".into());
            }
            Ok(0.0)
        } else {
            self.defeat()
        }
    }

    pub fn apply(&mut self, events: &[Value], pos: Option<(i64, i64)>) -> Result<f64, String> {
        let dense = self.version == DENSE_REWARD_VERSION;
        let mut total = if dense { self.floor_reward(pos) } else { 0.0 };
        for ev in events {
            let kind = ev.get("type").and_then(|v| v.as_str()).unwrap_or("");
            if kind == "run_completed" {
                match ev.get("victory").and_then(|v| v.as_bool()) {
                    Some(true) => {
                        if ev.get("act").and_then(|v| v.as_i64()) != Some(3)
                            || ev.get("final_boss_defeated").and_then(|v| v.as_bool()) != Some(true)
                        {
                            return Err("Victory requires confirmation of the third-act boss".into());
                        }
                        total += self.victory()?;
                    }
                    Some(false) => {
                        total += self.defeat()?;
                    }
                    None => return Err("Run completion does not say whether the run was won".into()),
                }
                continue;
            }
            if kind != "encounter_completed"
                || ev.get("result").and_then(|v| v.as_str()) != Some("victory")
            {
                continue;
            }
            let enc = ev
                .get("encounter_id")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
                .ok_or("Invalid encounter milestone")?;
            let act = ev
                .get("act")
                .and_then(|v| v.as_i64())
                .filter(|a| matches!(a, 1 | 2 | 3))
                .ok_or("Invalid encounter milestone")?;
            if !self.encounters.insert(enc.to_owned()) {
                continue;
            }
            let ekind = ev.get("kind").and_then(|v| v.as_str()).unwrap_or("");
            if ekind == "boss" {
                if ev.get("final_in_act").and_then(|v| v.as_bool()) != Some(true) {
                    if dense && act == 3 && !self.third_act_first_boss_paid && self.outcome().is_none() {
                        self.third_act_first_boss_paid = true;
                        total += self.pay("boss", 0.5);
                    }
                    continue;
                }
                if !self.bosses.insert(act) {
                    continue;
                }
                if act == 3 {
                    total += self.victory()?;
                } else if dense && self.outcome().is_none() {
                    total += self.pay("boss", 0.5);
                }
            } else if !matches!(ekind, "normal" | "event" | "elite") {
                return Err("Unknown encounter kind".into());
            }
        }
        Ok(total)
    }

    pub fn state_dict(&self) -> Value {
        let mut m = Map::new();
        m.insert("version".into(), json!(self.version));
        m.insert(
            "encounters".into(),
            json!(self.encounters.iter().collect::<Vec<_>>()),
        );
        m.insert(
            "bosses".into(),
            json!(self.bosses.iter().collect::<Vec<_>>()),
        );
        m.insert("victory_paid".into(), json!(self.victory_paid));
        m.insert("defeat_paid".into(), json!(self.defeat_paid));
        m.insert("components".into(), json!(self.components));
        if self.version == DENSE_REWARD_VERSION {
            m.insert(
                "last_position".into(),
                self.last_position
                    .map(|(a, f)| json!([a, f]))
                    .unwrap_or(Value::Null),
            );
            m.insert(
                "third_act_first_boss_paid".into(),
                json!(self.third_act_first_boss_paid),
            );
        }
        Value::Object(m)
    }
}

#[derive(Clone)]
pub struct FightEntryInfo {
    pub fight: i64,
    pub encounter_id: Option<String>,
    pub encounter: String,
    pub kind: String,
    pub act: Option<i64>,
    pub from_event: bool,
    pub map_point_type: String,
    pub second_boss: bool,
}

pub struct FightTracker {
    pub count: i64,
    pub current: Option<i64>,
    pub won: bool,
    pub bosses: HashMap<i64, i64>,
    pub third_act_bosses: Vec<i64>,
    pub kinds: HashMap<i64, String>,
    pub entry: Option<FightEntryInfo>,
    pub results: HashMap<i64, Option<String>>,
}

impl FightTracker {
    pub fn new() -> Self {
        Self {
            count: 0,
            current: None,
            won: false,
            bosses: HashMap::new(),
            third_act_bosses: Vec::new(),
            kinds: HashMap::new(),
            entry: None,
            results: HashMap::new(),
        }
    }

    pub fn events(&mut self, events: &[Value]) -> Result<(), String> {
        for ev in events {
            let ty = ev.get("type").and_then(|v| v.as_str()).unwrap_or("");
            if ty == "encounter_started" {
                let enc = ev
                    .get("encounter")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .ok_or("Encounter start without identity")?;
                let kind = ev.get("kind").and_then(|v| v.as_str()).unwrap_or("");
                let mpt = match kind {
                    "normal" => "monster",
                    "elite" => "elite",
                    "boss" => "boss",
                    _ => return Err("Encounter start without identity".into()),
                };
                self.count += 1;
                self.current = Some(self.count);
                self.won = false;
                self.results.insert(self.count, None);
                self.kinds.insert(self.count, kind.to_owned());
                let act = ev.get("act").and_then(|v| v.as_i64());
                let boss = kind == "boss";
                if act == Some(3) && boss {
                    self.third_act_bosses.push(self.count);
                }
                let prev_bosses = act.map(|a| *self.bosses.get(&a).unwrap_or(&0)).unwrap_or(0);
                let second_boss = boss && prev_bosses > 0;
                if let (Some(a), true) = (act, boss) {
                    *self.bosses.entry(a).or_insert(0) += 1;
                }
                self.entry = Some(FightEntryInfo {
                    fight: self.count,
                    encounter_id: ev
                        .get("encounter_id")
                        .and_then(|v| v.as_str())
                        .map(str::to_owned),
                    encounter: enc.to_owned(),
                    kind: kind.to_owned(),
                    act,
                    from_event: ev
                        .get("from_event")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false),
                    map_point_type: mpt.to_owned(),
                    second_boss,
                });
            } else if ty == "encounter_completed"
                && ev.get("result").and_then(|v| v.as_str()) == Some("victory")
            {
                self.won = true;
                if let Some(cur) = self.current {
                    self.results.insert(cur, Some("win".into()));
                }
            }
        }
        Ok(())
    }

    pub fn finish(&mut self, victory: bool) {
        if let Some(cur) = self.current {
            if !self.won && !victory {
                self.results.insert(cur, Some("loss".into()));
            }
        }
    }

    pub fn decision(&mut self) -> (Option<i64>, Option<FightEntryInfo>) {
        if self.current.is_some() && self.won {
            self.current = None;
        }
        let entry = self.entry.take();
        (self.current, entry)
    }

    pub fn kind(&self) -> Option<&str> {
        self.current
            .and_then(|c| self.kinds.get(&c).map(String::as_str))
    }

    pub fn tally(&self) -> Value {
        let mut wins = 0;
        let mut losses = 0;
        let mut unfinished = 0;
        for v in self.results.values() {
            match v.as_deref() {
                Some("win") => wins += 1,
                Some("loss") => losses += 1,
                _ => unfinished += 1,
            }
        }
        json!({"wins": wins, "losses": losses, "unfinished": unfinished})
    }
}

pub struct ValueBoundaries {
    pub open: Option<FightEntryInfo>,
    pub records: BTreeMap<String, Value>,
}

impl ValueBoundaries {
    pub fn new() -> Self {
        Self {
            open: None,
            records: BTreeMap::new(),
        }
    }

    pub fn arrive(&mut self, entry: FightEntryInfo) {
        self.open = Some(entry);
    }

    pub fn finish(
        &mut self,
        engine: &mut NativeTrainingEngine,
        died: bool,
        won_run: bool,
        final_hp: Option<i64>,
    ) -> Result<(), String> {
        let Some(entry) = self.open.take() else {
            return Ok(());
        };
        let final_fight = won_run && !died && entry.kind == "boss" && entry.act == Some(3);
        let native = engine.fight_value_boundary(died || final_fight)?;
        if native.get("type").and_then(|v| v.as_str()) != Some("fight_value_boundary") {
            return Err(format!("Missing map valuation boundary: {native}"));
        }
        let player = native["entry_player"]
            .as_object()
            .ok_or("Missing entry_player")?;
        let end_hp = if died {
            Some(0)
        } else if final_fight {
            final_hp
        } else {
            native["context"]["players"][0]["current_hp"].as_i64()
        }
        .ok_or("Missing confirmed exit HP at the final combat boundary")?;
        let mut entry_res = Map::new();
        for &k in PLAYER_RESOURCES {
            if let Some(v) = player.get(k) {
                entry_res.insert(k.to_owned(), v.clone());
            }
        }
        self.records.insert(
            entry.fight.to_string(),
            json!({
                "final": final_fight,
                "died": died,
                "exit_hp": end_hp,
                "context": native["context"],
                "entry": Value::Object(entry_res),
            }),
        );
        Ok(())
    }

    pub fn finish_inline(
        &mut self,
        engine: &mut NativeTrainingEngine,
        died: bool,
        won_run: bool,
        final_hp: Option<i64>,
        policy_digest: &str,
        need_context_save: bool,
    ) -> Result<Option<InlineBoundaryFrames>, String> {
        let Some(entry) = self.open.take() else {
            return Ok(None);
        };
        let final_fight = won_run && !died && entry.kind == "boss" && entry.act == Some(3);
        let native = engine.fight_value_boundary_frames(died || final_fight, need_context_save)?;
        if native.get("type").and_then(|v| v.as_str()) != Some("fight_value_boundary_frames") {
            return Err(format!("Missing map valuation boundary frames: {native}"));
        }
        let player = native["entry_player"]
            .as_object()
            .ok_or("Missing entry_player")?;
        let end_hp = if died {
            Some(0)
        } else if final_fight {
            final_hp
        } else {
            native["after_current_hp"].as_i64()
        }
        .ok_or("Missing confirmed exit HP at the final combat boundary")?;
        let mut entry_res = Map::new();
        for &k in PLAYER_RESOURCES {
            if let Some(v) = player.get(k) {
                entry_res.insert(k.to_owned(), v.clone());
            }
        }
        let same_resources = native["same_resources"].as_bool().unwrap_or(false);
        let before_frame = if let Some(bp) = native.get("before_packet").filter(|v| !v.is_null()) {
            Some(engine.build_value_map_frame(bp)?)
        } else {
            None
        };
        let after_frame = if let Some(ap) = native.get("after_packet").filter(|v| !v.is_null()) {
            Some(engine.build_value_map_frame(ap)?)
        } else {
            None
        };
        if let (Some(bf), Some(af)) = (&before_frame, &after_frame) {
            if bf.get("privileged") != af.get("privileged") {
                return Err("Combat boundary valuations have different privileged backgrounds".into());
            }
        }
        let fight_key = entry.fight.to_string();
        let mut rec = Map::new();
        rec.insert("final".into(), json!(final_fight));
        rec.insert("died".into(), json!(died));
        rec.insert("exit_hp".into(), json!(end_hp));
        rec.insert("entry".into(), Value::Object(entry_res));
        rec.insert("valued_policy_digest".into(), json!(policy_digest));
        rec.insert("same_resources".into(), json!(same_resources));
        if let Some(ctx) = native.get("context").filter(|v| !v.is_null()) {
            rec.insert("context".into(), ctx.clone());
        }
        self.records.insert(fight_key.clone(), Value::Object(rec));
        if before_frame.is_none() && after_frame.is_none() {
            return Ok(None);
        }
        Ok(Some(InlineBoundaryFrames {
            fight_key,
            before_frame,
            after_frame,
        }))
    }

    pub fn set_inline_values(
        &mut self,
        fight_key: &str,
        v_before: Option<f64>,
        v_after: Option<f64>,
    ) {
        if let Some(Value::Object(map)) = self.records.get_mut(fight_key) {
            if let Some(vb) = v_before {
                map.insert("v_before".into(), json!(vb));
            }
            if let Some(va) = v_after {
                map.insert("v_after".into(), json!(va));
            }
        }
    }
}

pub struct InlineBoundaryFrames {
    pub fight_key: String,
    pub before_frame: Option<Value>,
    pub after_frame: Option<Value>,
}

pub struct FightRecordItem {
    pub meta: Map<String, Value>,
    pub save_gz: Option<Vec<u8>>,
    pub public_entry_gz: Option<Vec<u8>>,
    pub entry_obs: Option<RustObservation>,
    pub played: bool,
}

pub struct FightLog {
    pub saves: bool,
    pub entry_frames: bool,
    pub resources: bool,
    pub fights: Vec<FightRecordItem>,
    pub open_idx: Option<usize>,
}

impl FightLog {
    pub fn new(saves: bool, entry_frames: bool, resources: bool) -> Self {
        Self {
            saves,
            entry_frames,
            resources,
            fights: Vec::new(),
            open_idx: None,
        }
    }

    pub fn passed_split(&mut self, sf: &SplitFrame, fight: Option<i64>) {
        if let Some(oi) = self.open_idx {
            let open_f = self.fights[oi].meta["fight"].as_i64();
            if fight != open_f {
                let (hp, mhp) = vitals(&sf.frame);
                self.fights[oi].meta.insert("exit_hp".into(), json!(hp));
                self.fights[oi]
                    .meta
                    .insert("exit_max_hp".into(), json!(mhp));
                if self.resources {
                    let full = sf.to_full_frame();
                    self.fights[oi].meta.insert(
                        "exit_state".into(),
                        public_inventory_state(&full, true).unwrap_or(Value::Null),
                    );
                }
                self.open_idx = None;
            }
        }
    }

    pub fn entered_split(
        &mut self,
        engine: &mut NativeTrainingEngine,
        sf: &SplitFrame,
        fight: Option<i64>,
        entry: Option<&FightEntryInfo>,
        floor: Option<i64>,
        assets: &EncAssets,
        cache: &mut EncCache,
        keep_public_entry_json: bool,
    ) -> Result<(), String> {
        if entry.is_some() {
            let full = sf.to_full_frame();
            return self.entered(
                engine,
                &full,
                fight,
                entry,
                floor,
                assets,
                cache,
                keep_public_entry_json,
            );
        }
        self.entered(
            engine,
            &sf.frame,
            fight,
            None,
            floor,
            assets,
            cache,
            keep_public_entry_json,
        )
    }

    pub fn passed(&mut self, frame: &Value, fight: Option<i64>) {
        if let Some(oi) = self.open_idx {
            let open_f = self.fights[oi].meta["fight"].as_i64();
            if fight != open_f {
                let (hp, mhp) = vitals(frame);
                self.fights[oi].meta.insert("exit_hp".into(), json!(hp));
                self.fights[oi]
                    .meta
                    .insert("exit_max_hp".into(), json!(mhp));
                if self.resources {
                    self.fights[oi].meta.insert(
                        "exit_state".into(),
                        public_inventory_state(frame, true).unwrap_or(Value::Null),
                    );
                }
                self.open_idx = None;
            }
        }
    }

    pub fn entered(
        &mut self,
        engine: &mut NativeTrainingEngine,
        frame: &Value,
        fight: Option<i64>,
        entry: Option<&FightEntryInfo>,
        floor: Option<i64>,
        assets: &EncAssets,
        cache: &mut EncCache,
        keep_public_entry_json: bool,
    ) -> Result<(), String> {
        if let Some(en) = entry {
            let save_gz = if self.saves && !en.from_event {
                let cp = engine.map_checkpoint()?;
                let payload = json!({
                    "at": "fight",
                    "save": cp,
                    "fight": {
                        "fight": en.fight,
                        "encounter_id": en.encounter_id,
                        "encounter": en.encounter,
                        "kind": en.kind,
                        "act": en.act,
                        "from_event": en.from_event,
                        "map_point_type": en.map_point_type,
                        "second_boss": en.second_boss,
                        "floor": floor,
                    }
                });
                let bytes = serde_json::to_vec(&payload).unwrap();
                Some(gzip_compress(&bytes, 1))
            } else {
                None
            };
            let (public_entry_gz, entry_obs) = if self.entry_frames && save_gz.is_some() {
                if let Some(obj) = frame.as_object() {
                    let mut pub_only: Map<String, Value> = obj
                        .iter()
                        .filter(|(k, _)| k.as_str() != "privileged")
                        .map(|(k, v)| (k.clone(), v.clone()))
                        .collect();
                    let gz = if keep_public_entry_json {
                        let bytes = serde_json::to_vec(&Value::Object(pub_only.clone())).unwrap();
                        Some(gzip_compress(&bytes, 1))
                    } else {
                        None
                    };
                    pub_only.insert("episode_mode".into(), json!("practice"));
                    let obs = observation(assets, &Value::Object(pub_only), cache, None)?;
                    (gz, Some(obs))
                } else {
                    (None, None)
                }
            } else {
                (None, None)
            };
            let (hp, mhp) = vitals(frame);
            let mut m = Map::new();
            m.insert("fight".into(), json!(en.fight));
            m.insert("kind".into(), json!(en.kind));
            m.insert("act".into(), json!(en.act));
            m.insert("floor".into(), json!(floor));
            m.insert("encounter".into(), json!(en.encounter));
            m.insert("second_boss".into(), json!(en.second_boss));
            m.insert("from_event".into(), json!(en.from_event));
            m.insert("entry_hp".into(), json!(hp));
            m.insert("entry_max_hp".into(), json!(mhp));
            m.insert("exit_hp".into(), Value::Null);
            m.insert("exit_max_hp".into(), Value::Null);
            m.insert("last_hp".into(), json!(hp));
            m.insert("last_max_hp".into(), json!(mhp));
            m.insert("potions_used".into(), json!([]));
            m.insert("opening_selection".into(), json!(false));
            m.insert("died".into(), json!(false));
            m.insert("decisions".into(), json!(0));
            m.insert(
                "entry_state".into(),
                public_inventory_state(frame, self.resources).unwrap_or(Value::Null),
            );
            m.insert("enemy_hp".into(), Value::Null);
            m.insert("enemy_peak".into(), Value::Null);
            self.fights.push(FightRecordItem {
                meta: m,
                save_gz,
                public_entry_gz,
                entry_obs,
                played: false,
            });
            self.open_idx = Some(self.fights.len() - 1);
        }
        if let Some(oi) = self.open_idx {
            if fight == self.fights[oi].meta["fight"].as_i64() {
                let d = self.fights[oi].meta["decisions"].as_i64().unwrap_or(0) + 1;
                self.fights[oi].meta.insert("decisions".into(), json!(d));
                let (hp, mhp) = vitals(frame);
                self.fights[oi].meta.insert("last_hp".into(), json!(hp));
                self.fights[oi]
                    .meta
                    .insert("last_max_hp".into(), json!(mhp));
                let (ehp, top) = enemies_left(frame);
                if top > 0 {
                    let prev_peak = self.fights[oi].meta["enemy_peak"].as_i64().unwrap_or(0);
                    self.fights[oi].meta.insert("enemy_hp".into(), json!(ehp));
                    self.fights[oi]
                        .meta
                        .insert("enemy_peak".into(), json!(prev_peak.max(top)));
                }
            }
        }
        Ok(())
    }

    pub fn chose(&mut self, frame: &Value, fight: Option<i64>, candidate_ref: &str) {
        let Some(oi) = self.open_idx else { return };
        if fight != self.fights[oi].meta["fight"].as_i64() {
            return;
        }
        let cands = frame["legal"]["candidates"]
            .as_array()
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let cand = cands
            .iter()
            .find(|c| c.get("candidate_ref").and_then(|v| v.as_str()) == Some(candidate_ref));
        let verb = cand
            .and_then(|c| c.get("verb"))
            .and_then(|v| v.as_str())
            .unwrap_or("");
        if !self.fights[oi].played {
            if matches!(verb, "PLAY_CARD" | "USE_POTION" | "END_TURN") {
                self.fights[oi].played = true;
            } else if cands.len() > 1 {
                self.fights[oi]
                    .meta
                    .insert("opening_selection".into(), json!(true));
            }
        }
        if verb == "USE_POTION" {
            if let Some(c) = cand {
                let pot = potion_of(frame, c);
                if let Some(arr) = self.fights[oi]
                    .meta
                    .get_mut("potions_used")
                    .and_then(|v| v.as_array_mut())
                {
                    arr.push(pot);
                }
            }
        }
    }

    pub fn ended(&mut self, frame: &Value, victory: bool) {
        let Some(oi) = self.open_idx.take() else {
            return;
        };
        let (hp, mhp) = vitals(frame);
        if victory {
            self.fights[oi].meta.insert("exit_hp".into(), json!(hp));
            self.fights[oi]
                .meta
                .insert("exit_max_hp".into(), json!(mhp));
        } else {
            let last_mhp = self.fights[oi].meta["last_max_hp"].clone();
            self.fights[oi].meta.insert("died".into(), json!(true));
            self.fights[oi].meta.insert("exit_hp".into(), json!(0));
            self.fights[oi].meta.insert(
                "exit_max_hp".into(),
                mhp.map(|v| json!(v)).unwrap_or(last_mhp),
            );
        }
    }
}

pub struct StepRec {
    pub frame_json: Option<Vec<u8>>, // compact JSON of cleaned frame (when kept for shard/full run)
    pub candidate_ref: String,
    pub forced: bool,
    pub log_probs: Option<Vec<f64>>,
    pub potion_used: Option<Value>,
}

pub struct MacroRec {
    pub phase: String,
    pub fight: Option<i64>,
    pub temperature: Option<f64>,
    pub old_log_prob: f64,
    pub base_log_prob: Option<f64>,
    pub reward: f64,
    pub act: Option<i64>,
    pub sampled_value: Option<f64>,
    pub steps: Vec<StepRec>,
    /// Digest row info from first policy frame of this macro
    pub first_digest_info: Option<DigestFrameInfo>,
    pub first_player_round: Option<i64>,
    /// Cached observations for SPOC1 obs_cache
    pub cached_steps: Vec<CachedStepInput>,
    pub first_priv_rows: Vec<[i32; 4]>,
    pub has_policy_step: bool,
}

pub struct DigestFrameInfo {
    pub frame_key: String,
    pub act: i64,
    pub floor: i64,
    pub hp: Value,
    pub max_hp: Value,
    pub gold: Value,
    pub deck: i64,
    pub relics: i64,
    pub potions: i64,
    pub phase: String,
}

pub fn extract_digest_frame_info_from_slices(
    frame: &Value,
    legal_bytes: &[u8],
    public_bytes: &[u8],
) -> Option<DigestFrameInfo> {
    let ents = frame["public"]["entities"].as_array()?;
    let mut player: Option<&Map<String, Value>> = None;
    let mut deck = 0i64;
    let mut relics = 0i64;
    let mut potions = 0i64;
    for e in ents {
        let Some(m) = e.as_object() else { continue };
        match m.get("entity_type").and_then(|v| v.as_str()).unwrap_or("") {
            "card" if m.get("zone").and_then(|v| v.as_str()) == Some("deck") => deck += 1,
            "relic" => relics += 1,
            "potion" => potions += 1,
            "player" if player.is_none() => player = Some(m),
            _ => {}
        }
    }
    let p = player?;
    let act = p.get("act")?.as_i64()?;
    let floor = p.get("floor")?.as_i64()?;
    let fk = sha256_hex_parts(&[b"{\"legal\":", legal_bytes, b",\"public\":", public_bytes, b"}"]);
    Some(DigestFrameInfo {
        frame_key: fk,
        act,
        floor,
        hp: p.get("hp").cloned().unwrap_or(Value::Null),
        max_hp: p.get("max_hp").cloned().unwrap_or(Value::Null),
        gold: p.get("gold").cloned().unwrap_or(Value::Null),
        deck,
        relics,
        potions,
        phase: frame["public"]["phase"]
            .as_str()
            .unwrap_or("")
            .to_owned(),
    })
}

/// Serialize `frame` into compact JSON ONCE and optionally extract `DigestFrameInfo`
/// by hashing the already-serialized `legal` and `public` byte slices (zero double serialization!).
fn write_split_array_with_splices(
    buf: &mut Vec<u8>,
    arr: &[Value],
    splice_a: Option<(usize, &[u8])>,
    splice_b: Option<(usize, &[u8])>,
) {
    buf.push(b'[');
    let mut need_comma = false;
    let push_raw = |b: &mut Vec<u8>, bytes: &[u8], nc: &mut bool| {
        if bytes.is_empty() {
            return;
        }
        if *nc {
            b.push(b',');
        }
        b.extend_from_slice(bytes);
        *nc = true;
    };
    let len = arr.len();
    for (i, item) in arr.iter().enumerate() {
        if let Some((pos, raw)) = splice_a {
            if pos == i {
                push_raw(buf, raw, &mut need_comma);
            }
        }
        if let Some((pos, raw)) = splice_b {
            if pos == i {
                push_raw(buf, raw, &mut need_comma);
            }
        }
        if need_comma {
            buf.push(b',');
        }
        serde_json::to_writer(&mut *buf, item).unwrap();
        need_comma = true;
    }
    if let Some((pos, raw)) = splice_a {
        if pos >= len {
            push_raw(buf, raw, &mut need_comma);
        }
    }
    if let Some((pos, raw)) = splice_b {
        if pos >= len {
            push_raw(buf, raw, &mut need_comma);
        }
    }
    buf.push(b']');
}

/// Serialize a `SplitFrame` into compact full JSON (splicing pre-serialized static deck/map bytes
/// via `memcpy`) AND optionally extract `DigestFrameInfo` in one single pass!
pub fn serialize_split_frame_and_digest(
    sf: &SplitFrame,
    need_digest: bool,
) -> (Vec<u8>, Option<DigestFrameInfo>) {
    let Some(obj) = sf.frame.as_object() else {
        return (serde_json::to_vec(&sf.frame).unwrap(), None);
    };
    let deck_bytes = sf.deck.as_deref().map(|d| d.entities_json.as_slice());
    let map_ent_bytes = sf.map.as_deref().map(|m| m.entities_json.as_slice());
    let map_rel_bytes = sf.map.as_deref().map(|m| m.relations_json.as_slice());
    let est = 16384
        + deck_bytes.map_or(0, |b| b.len())
        + map_ent_bytes.map_or(0, |b| b.len())
        + map_rel_bytes.map_or(0, |b| b.len());
    let mut buf = Vec::with_capacity(est);
    buf.push(b'{');
    let mut legal_span: Option<(usize, usize)> = None;
    let mut public_span: Option<(usize, usize)> = None;
    for (i, (k, v)) in obj.iter().enumerate() {
        if i > 0 {
            buf.push(b',');
        }
        serde_json::to_writer(&mut buf, k).unwrap();
        buf.push(b':');
        let start = buf.len();
        if k == "public" {
            if let Some(pobj) = v.as_object() {
                buf.push(b'{');
                for (pi, (pk, pv)) in pobj.iter().enumerate() {
                    if pi > 0 {
                        buf.push(b',');
                    }
                    serde_json::to_writer(&mut buf, pk).unwrap();
                    buf.push(b':');
                    if pk == "entities" {
                        if let Some(arr) = pv.as_array() {
                            write_split_array_with_splices(
                                &mut buf,
                                arr,
                                deck_bytes.map(|b| (sf.deck_insert_pos, b)),
                                map_ent_bytes.map(|b| (sf.map_insert_pos, b)),
                            );
                        } else {
                            serde_json::to_writer(&mut buf, pv).unwrap();
                        }
                    } else if pk == "relations" {
                        if let Some(arr) = pv.as_array() {
                            write_split_array_with_splices(
                                &mut buf,
                                arr,
                                map_rel_bytes.map(|b| (sf.map_rel_insert_pos, b)),
                                None,
                            );
                        } else {
                            serde_json::to_writer(&mut buf, pv).unwrap();
                        }
                    } else {
                        serde_json::to_writer(&mut buf, pv).unwrap();
                    }
                }
                buf.push(b'}');
            } else {
                serde_json::to_writer(&mut buf, v).unwrap();
            }
            public_span = Some((start, buf.len()));
        } else {
            serde_json::to_writer(&mut buf, v).unwrap();
            if k == "legal" {
                legal_span = Some((start, buf.len()));
            }
        }
    }
    buf.push(b'}');

    let digest = if need_digest {
        match (legal_span, public_span) {
            (Some((ls, le)), Some((ps, pe))) => {
                let ents = sf.frame["public"]["entities"].as_array();
                ents.and_then(|arr| {
                    let mut player: Option<&Map<String, Value>> = None;
                    let mut deck = sf.deck.as_deref().map_or(0, |d| d.card_count);
                    let mut relics = 0i64;
                    let mut potions = 0i64;
                    for e in arr {
                        let Some(m) = e.as_object() else { continue };
                        match m.get("entity_type").and_then(|v| v.as_str()).unwrap_or("") {
                            "card" if m.get("zone").and_then(|v| v.as_str()) == Some("deck") => deck += 1,
                            "relic" => relics += 1,
                            "potion" => potions += 1,
                            "player" if player.is_none() => player = Some(m),
                            _ => {}
                        }
                    }
                    let p = player?;
                    let act = p.get("act")?.as_i64()?;
                    let floor = p.get("floor")?.as_i64()?;
                    let fk = sha256_hex_parts(&[
                        b"{\"legal\":",
                        &buf[ls..le],
                        b",\"public\":",
                        &buf[ps..pe],
                        b"}",
                    ]);
                    Some(DigestFrameInfo {
                        frame_key: fk,
                        act,
                        floor,
                        hp: p.get("hp").cloned().unwrap_or(Value::Null),
                        max_hp: p.get("max_hp").cloned().unwrap_or(Value::Null),
                        gold: p.get("gold").cloned().unwrap_or(Value::Null),
                        deck,
                        relics,
                        potions,
                        phase: sf.frame["public"]["phase"]
                            .as_str()
                            .unwrap_or("")
                            .to_owned(),
                    })
                })
            }
            _ => None,
        }
    } else {
        None
    };
    (buf, digest)
}

pub fn serialize_frame_and_digest(
    frame: &Value,
    need_digest: bool,
) -> (Vec<u8>, Option<DigestFrameInfo>) {
    let Some(obj) = frame.as_object() else {
        return (serde_json::to_vec(frame).unwrap(), None);
    };
    let mut buf = Vec::with_capacity(32768);
    buf.push(b'{');
    let mut legal_span: Option<(usize, usize)> = None;
    let mut public_span: Option<(usize, usize)> = None;
    for (i, (k, v)) in obj.iter().enumerate() {
        if i > 0 {
            buf.push(b',');
        }
        serde_json::to_writer(&mut buf, k).unwrap();
        buf.push(b':');
        let start = buf.len();
        serde_json::to_writer(&mut buf, v).unwrap();
        let end = buf.len();
        if k == "legal" {
            legal_span = Some((start, end));
        } else if k == "public" {
            public_span = Some((start, end));
        }
    }
    buf.push(b'}');
    let digest = if need_digest {
        match (legal_span, public_span) {
            (Some((ls, le)), Some((ps, pe))) => {
                extract_digest_frame_info_from_slices(frame, &buf[ls..le], &buf[ps..pe])
            }
            _ => extract_digest_frame_info(frame),
        }
    } else {
        None
    };
    (buf, digest)
}

pub fn extract_digest_frame_info(frame: &Value) -> Option<DigestFrameInfo> {
    let ents = frame["public"]["entities"].as_array()?;
    let mut player: Option<&Map<String, Value>> = None;
    let mut deck = 0i64;
    let mut relics = 0i64;
    let mut potions = 0i64;
    for e in ents {
        let Some(m) = e.as_object() else { continue };
        match m.get("entity_type").and_then(|v| v.as_str()).unwrap_or("") {
            "card" if m.get("zone").and_then(|v| v.as_str()) == Some("deck") => deck += 1,
            "relic" => relics += 1,
            "potion" => potions += 1,
            "player" if player.is_none() => player = Some(m),
            _ => {}
        }
    }
    let p = player?;
    let act = p.get("act")?.as_i64()?;
    let floor = p.get("floor")?.as_i64()?;
    // Canonical SHA-256 of {"legal": frame["legal"], "public": frame["public"]} without deep-cloning!
    #[derive(serde::Serialize)]
    struct FrameKeyRef<'a> {
        legal: &'a Value,
        public: &'a Value,
    }
    let key_bytes = serde_json::to_vec(&FrameKeyRef {
        legal: &frame["legal"],
        public: &frame["public"],
    })
    .ok()?;
    let fk = sha256_hex(&key_bytes);
    Some(DigestFrameInfo {
        frame_key: fk,
        act,
        floor,
        hp: p.get("hp").cloned().unwrap_or(Value::Null),
        max_hp: p.get("max_hp").cloned().unwrap_or(Value::Null),
        gold: p.get("gold").cloned().unwrap_or(Value::Null),
        deck,
        relics,
        potions,
        phase: frame["public"]["phase"]
            .as_str()
            .unwrap_or("")
            .to_owned(),
    })
}

pub fn extract_player_round(frame: &Value) -> Option<i64> {
    let ents = frame["public"]["entities"].as_array()?;
    for e in ents {
        if e.get("entity_type").and_then(|v| v.as_str()) == Some("player") {
            return e.get("round").and_then(|v| v.as_i64());
        }
    }
    None
}

pub struct CompletedRunPayload {
    pub job_index: usize,
    pub summary_json: String,
    pub member_gz: Option<Vec<u8>>,
    pub digest_gz: Option<Vec<u8>>,
    pub gae_scalars_gz: Option<Vec<u8>>,
    pub obs_cache_spoc1: Option<Vec<u8>>,
    pub entry_cache_spoc1: Option<Vec<u8>>,
    pub fight_saves_gz: Vec<Option<Vec<u8>>>,
    pub fight_entry_frames_gz: Vec<Option<Vec<u8>>>,
    pub map_points_gz: Vec<Vec<u8>>,
}

/// Build all completed-run artifacts on the worker thread (off the GPU collector thread!).
pub fn finalize_run_payload(
    assets: &EncAssets,
    cfg: &RoundConfig,
    job: &JobSpec,
    run_id: &str,
    ascension: u8,
    contract: &Value,
    status: &str,
    victory: Option<bool>,
    outcome: Option<&str>,
    reached_act: Option<i64>,
    fight_cut: bool,
    error_msg: Option<&str>,
    cut_state: Option<&Value>,
    save: Option<&Value>,
    bootstrap_frame: Option<&Value>,
    ledger: &MilestoneLedger,
    fights: &FightTracker,
    boundaries: Option<&ValueBoundaries>,
    fight_log: Option<FightLog>,
    stands: &[(Option<i64>, Option<i64>, Option<i64>)],
    macros: Vec<MacroRec>,
    env_actions: Vec<Value>,
    automatic_steps: usize,
    initial_reward: f64,
    map_points_gz: Vec<Vec<u8>>,
    combat_frames: bool,
) -> CompletedRunPayload {
    let mut reached: BTreeMap<String, i64> = BTreeMap::new();
    let mut lengths: BTreeMap<String, i64> = BTreeMap::new();
    for &(act, floor, len) in stands {
        if let (Some(a), Some(f)) = (act, floor) {
            let k = a.to_string();
            let cur = reached.get(&k).copied().unwrap_or(0);
            reached.insert(k.clone(), cur.max(f));
            if let Some(l) = len {
                if l > 0 && !lengths.contains_key(&k) {
                    lengths.insert(k, l);
                }
            }
        }
    }

    let is_segment_layout = cfg.trajectory_mode == "none";
    let is_complete = status == "complete";
    let source_str = if cfg.sample { "rollout" } else { "evaluation" };

    // Build summary macros (without `steps`) and compute phases/stored_steps/distributions
    let mut summary_macros: Vec<Value> = Vec::with_capacity(macros.len());
    let mut phases_count: BTreeMap<String, usize> = BTreeMap::new();
    let mut stored_steps: usize = 0;
    let mut all_distributions = true;
    let mut frameless: usize = 0;

    // Also build digest rows & GAE macros & SPOC1 inputs
    let mut digest_decisions: Vec<Value> = Vec::new();
    let mut digest_steps: Vec<Value> = Vec::new();
    let mut digest_unreadable = false;
    let mut current_round: Option<i64> = None;
    let mut gae_macros: Vec<Value> = Vec::new();
    let mut gae_ok = boundaries.is_some();

    let mut spoc_macros: Vec<CachedMacroInput> = Vec::new();

    // Check fight_records outcome override for practice segments
    let mut final_outcome: Option<String> = outcome.map(str::to_owned);
    if cfg.two_chain && job.until_fight_end && is_complete && !macros.is_empty() {
        if let Some(ref fl) = fight_log {
            let any_died = fl
                .fights
                .iter()
                .any(|f| f.meta.get("died").and_then(|v| v.as_bool()) == Some(true));
            let won = !any_died && final_outcome.as_deref() != Some("loss");
            final_outcome = Some(if won {
                "practice_win".into()
            } else {
                "practice_loss".into()
            });
        }
    }

    let mut macro_idx_counter: usize = 0;
    for m in &macros {
        let keep_steps = m.fight.is_none() || combat_frames;
        let branches = m.steps.iter().filter(|s| !s.forced).count();
        let decs = m.steps.len();
        if keep_steps {
            stored_steps += decs;
            for s in &m.steps {
                if !s.forced && s.log_probs.is_none() {
                    all_distributions = false;
                }
            }
            if m.has_policy_step {
                *phases_count.entry(m.phase.clone()).or_insert(0) += 1;
                if let Some(ref di) = m.first_digest_info {
                    let actions: Vec<&str> =
                        m.steps.iter().map(|s| s.candidate_ref.as_str()).collect();
                    let mut row = vec![
                        json!(macro_idx_counter),
                        json!(di.frame_key),
                        json!(actions),
                        json!(di.act),
                        json!(di.floor),
                        di.hp.clone(),
                        di.max_hp.clone(),
                        di.gold.clone(),
                        json!(di.deck),
                        json!(di.relics),
                        json!(di.potions),
                        json!(m.fight.is_some()),
                        json!(di.phase),
                    ];
                    if let Some(sv) = m.sampled_value {
                        row.push(json!(sv));
                    }
                    digest_decisions.push(Value::Array(row));
                    if let Some(r) = m.first_player_round {
                        current_round = Some(r);
                    }
                    let drunk: Vec<Value> = m
                        .steps
                        .iter()
                        .filter_map(|s| s.potion_used.clone())
                        .collect();
                    digest_steps.push(json!([macro_idx_counter, current_round, drunk]));
                } else {
                    digest_unreadable = true;
                }
            }
        } else {
            frameless += 1;
        }

        let mut sm = Map::new();
        sm.insert("phase".into(), json!(m.phase));
        sm.insert("fight".into(), json!(m.fight));
        sm.insert("temperature".into(), json!(m.temperature));
        sm.insert("old_log_prob".into(), json!(m.old_log_prob));
        sm.insert("base_log_prob".into(), json!(m.base_log_prob));
        sm.insert("reward".into(), json!(m.reward));
        if cfg.two_chain {
            sm.insert("act".into(), json!(m.act));
        }
        if let Some(sv) = m.sampled_value {
            sm.insert("sampled_value".into(), json!(sv));
        }
        sm.insert("branches".into(), json!(branches));
        sm.insert("decisions".into(), json!(decs));
        summary_macros.push(Value::Object(sm));

        if gae_ok {
            if let (Some(a), Some(sv)) = (m.act, m.sampled_value) {
                gae_macros.push(json!({
                    "act": a,
                    "phase": m.phase,
                    "fight": m.fight,
                    "reward": m.reward,
                    "sampled_value": sv,
                }));
            } else {
                gae_ok = false;
            }
        }

        macro_idx_counter += 1;
    }

    // Build trace header shared between summary and shard member
    let mut base_trace = Map::new();
    base_trace.insert("schema".into(), json!(SCHEMA));
    base_trace.insert("character".into(), json!(job.character));
    base_trace.insert("seed".into(), json!(job.seed));
    base_trace.insert("ascension".into(), json!(ascension));
    base_trace.insert("policy_version".into(), json!(cfg.version));
    base_trace.insert("policy_digest".into(), json!(cfg.policy_digest));
    base_trace.insert("precision".into(), json!(cfg.precision));
    base_trace.insert("vocabulary_hash".into(), json!(cfg.vocabulary_hash));
    base_trace.insert("numeric_backend".into(), cfg.numeric_backend.clone());
    base_trace.insert("source".into(), json!(source_str));
    base_trace.insert(
        "sampling".into(),
        json!(if cfg.sample {
            "full_distribution"
        } else {
            "argmax"
        }),
    );
    base_trace.insert(
        "temperature".into(),
        if cfg.sample {
            json!(cfg.temperatures)
        } else {
            Value::Null
        },
    );
    base_trace.insert("iteration".into(), json!(cfg.iteration));
    base_trace.insert("status".into(), json!(status));
    base_trace.insert("victory".into(), json!(victory));
    base_trace.insert("automatic_steps".into(), json!(automatic_steps));
    base_trace.insert("initial_reward".into(), json!(initial_reward));
    base_trace.insert("reward_version".into(), json!(ledger.version));
    base_trace.insert("control_version".into(), json!(CONTROL_VERSION));
    base_trace.insert("reward_claim_rule".into(), Value::Null);
    base_trace.insert("run_id".into(), json!(run_id));
    if let Some(ref g) = job.group {
        base_trace.insert("group".into(), json!(g));
    }
    if cfg.sample && cfg.greedy_fights {
        base_trace.insert("greedy_fights".into(), json!(true));
    }
    if job.resume.is_some() || job.until_act.is_some() {
        let mut seg = json!({
            "resumed": job.resume.is_some(),
            "until_act": job.until_act,
        });
        if job.until_fight_end {
            seg["until_fight_end"] = json!(true);
        }
        base_trace.insert("segment".into(), seg);
        base_trace.insert("outcome".into(), json!(final_outcome));
    } else if final_outcome.is_some() {
        base_trace.insert("outcome".into(), json!(final_outcome));
    }
    if let Some(ra) = reached_act {
        base_trace.insert("reached_act".into(), json!(ra));
    }
    if let Some(cs) = cut_state {
        base_trace.insert("cut_state".into(), cs.clone());
    }
    if fight_cut {
        base_trace.insert("fight_cut".into(), json!(true));
    }
    if let Some(err) = error_msg {
        base_trace.insert("error".into(), json!(err));
    }
    if boundaries.is_some() {
        let vtv = if ledger.version == DENSE_REWARD_VERSION {
            DENSE_VALUE_TARGET_VERSION
        } else {
            VALUE_TARGET_VERSION
        };
        base_trace.insert("value_target_version".into(), json!(vtv));
    }
    base_trace.insert("contract".into(), contract.clone());
    base_trace.insert("ledger".into(), ledger.state_dict());
    base_trace.insert("climb".into(), json!({"reached": reached, "lengths": lengths}));
    base_trace.insert("fights".into(), fights.tally());
    base_trace.insert("policy_macros".into(), json!(macros.len()));
    if ascension == 10 {
        let tb: Vec<Value> = fights
            .third_act_bosses
            .iter()
            .map(|id| json!(fights.results.get(id).and_then(|x| x.as_deref())))
            .collect();
        base_trace.insert("third_act_boss_results".into(), Value::Array(tb));
    }

    // Build digest_gz & gae_scalars_gz (when segment layout)
    let want_digest = is_segment_layout && cfg.keep_shard_frames;
    let digest_gz = if want_digest && !digest_unreadable {
        let mut payload = json!({
            "run_id": run_id,
            "group": job.group,
            "character": job.character,
            "outcome": final_outcome,
            "ascension": ascension,
            "decisions": digest_decisions,
            "frameless": frameless,
        });
        let n_kept_nonempty = macros
            .iter()
            .filter(|m| (m.fight.is_none() || combat_frames) && !m.steps.is_empty())
            .count();
        if digest_steps.len() == n_kept_nonempty {
            payload["steps"] = Value::Array(digest_steps);
        }
        let mut bytes = serde_json::to_vec(&payload).unwrap();
        bytes.push(b'\n');
        Some(gzip_compress(&bytes, 1))
    } else {
        None
    };

    let gae_scalars_gz = if is_segment_layout && gae_ok {
        let bnd = boundaries.unwrap();
        let mut used_fights: BTreeSet<i64> = BTreeSet::new();
        for m in &macros {
            if let Some(f) = m.fight {
                used_fights.insert(f);
            }
        }
        let mut bmap = Map::new();
        for f in used_fights {
            let k = f.to_string();
            if let Some(v) = bnd.records.get(&k) {
                bmap.insert(k, v.clone());
            }
        }
        let vtv = if ledger.version == DENSE_REWARD_VERSION {
            DENSE_VALUE_TARGET_VERSION
        } else {
            VALUE_TARGET_VERSION
        };
        let payload = json!({
            "run_id": run_id,
            "character": job.character,
            "reward_version": ledger.version,
            "value_target_version": vtv,
            "outcome": final_outcome,
            "victory": victory,
            "bootstrap_frame": bootstrap_frame,
            "macros": gae_macros,
            "value_boundaries": Value::Object(bmap),
        });
        let mut bytes = serde_json::to_vec(&payload).unwrap();
        bytes.push(b'\n');
        Some(gzip_compress(&bytes, 1))
    } else {
        None
    };

    // Build shard `member_gz` if `is_segment_layout` (fast JSON assembly using pre-serialized step frames).
    // When `keep_shard_frames` is false (cache-only PPO waves), skip full JSON shards on complete runs
    // while still emitting quarantine traces for failed runs.
    let member_gz = if is_segment_layout && (cfg.keep_shard_frames || !is_complete) {
        let mut full = base_trace.clone();
        if let Some(bnd) = boundaries {
            full.insert("value_boundaries".into(), json!(bnd.records));
        }
        if let Some(bf) = bootstrap_frame {
            full.insert("bootstrap_frame".into(), bf.clone());
        }
        // Build compact JSON line splicing raw step frames directly (zero double-parsing!)
        let mut raw_buf: Vec<u8> = Vec::with_capacity(131072);
        // Serialize base fields minus closing `}`
        let mut prefix = serde_json::to_vec(&Value::Object(full)).unwrap();
        prefix.pop(); // remove trailing '}'
        raw_buf.extend_from_slice(&prefix);

        // Append `"environment_actions":[...]`
        raw_buf.extend_from_slice(b",\"environment_actions\":");
        let ea_bytes = serde_json::to_vec(&Value::Array(env_actions)).unwrap();
        raw_buf.extend_from_slice(&ea_bytes);

        // Append `"macros":[...]`
        raw_buf.extend_from_slice(b",\"macros\":[");
        for (mi, m) in macros.iter().enumerate() {
            if mi > 0 {
                raw_buf.push(b',');
            }
            let keep_steps = m.fight.is_none() || combat_frames;
            if !keep_steps {
                let bytes = serde_json::to_vec(&summary_macros[mi]).unwrap();
                raw_buf.extend_from_slice(&bytes);
                continue;
            }
            let mut mobj = Map::new();
            mobj.insert("phase".into(), json!(m.phase));
            mobj.insert("fight".into(), json!(m.fight));
            mobj.insert("temperature".into(), json!(m.temperature));
            mobj.insert("old_log_prob".into(), json!(m.old_log_prob));
            mobj.insert("base_log_prob".into(), json!(m.base_log_prob));
            mobj.insert("reward".into(), json!(m.reward));
            if cfg.two_chain {
                mobj.insert("act".into(), json!(m.act));
            }
            if let Some(sv) = m.sampled_value {
                mobj.insert("sampled_value".into(), json!(sv));
            }
            let mut mp = serde_json::to_vec(&Value::Object(mobj)).unwrap();
            mp.pop(); // remove '}'
            raw_buf.extend_from_slice(&mp);
            raw_buf.extend_from_slice(b",\"steps\":[");
            for (si, st) in m.steps.iter().enumerate() {
                if si > 0 {
                    raw_buf.push(b',');
                }
                raw_buf.extend_from_slice(b"{\"candidate_ref\":");
                raw_buf.extend_from_slice(&serde_json::to_vec(&st.candidate_ref).unwrap());
                raw_buf.extend_from_slice(b",\"forced\":");
                raw_buf.extend_from_slice(if st.forced { b"true" } else { b"false" });
                if let Some(ref lp) = st.log_probs {
                    raw_buf.extend_from_slice(b",\"log_probs\":");
                    raw_buf.extend_from_slice(&serde_json::to_vec(lp).unwrap());
                }
                raw_buf.extend_from_slice(b",\"frame\":");
                if let Some(ref fbytes) = st.frame_json {
                    raw_buf.extend_from_slice(fbytes);
                } else {
                    raw_buf.extend_from_slice(b"null");
                }
                raw_buf.push(b'}');
            }
            raw_buf.extend_from_slice(b"]}");
        }
        raw_buf.extend_from_slice(b"]}\n");
        Some(gzip_compress(&raw_buf, 1))
    } else {
        None
    };

    // Build SPOC1 obs_cache consuming `macros`
    let obs_cache_spoc1 = if is_segment_layout && cfg.keep_obs_cache && is_complete {
        for (mi, m) in macros.into_iter().enumerate() {
            let keep_steps = m.fight.is_none() || combat_frames;
            if !keep_steps || m.cached_steps.is_empty() {
                continue;
            }
            spoc_macros.push(CachedMacroInput {
                macro_idx: mi as i32,
                phase: m.phase,
                is_fight: m.fight.is_some(),
                old_log_prob: m.old_log_prob,
                temperature: m.temperature.unwrap_or(f64::NAN),
                priv_rows: m.first_priv_rows,
                steps: m.cached_steps,
            });
        }
        Some(encode_run_cache_spoc1(
            assets,
            run_id,
            &job.character,
            ascension,
            source_str,
            &spoc_macros,
        ))
    } else {
        None
    };

    // Build fight_records metadata + binary saves + compact SPOC1 entry-cache
    let mut fight_records_meta: Option<Vec<Value>> = None;
    let mut fight_saves_gz: Vec<Option<Vec<u8>>> = Vec::new();
    let mut fight_entry_frames_gz: Vec<Option<Vec<u8>>> = Vec::new();
    let mut entry_cache_spoc1: Option<Vec<u8>> = None;
    if let Some(fl) = fight_log {
        let mut recs = Vec::with_capacity(fl.fights.len());
        let mut entry_macros: Vec<CachedMacroInput> = Vec::new();
        for f in fl.fights {
            let mut m = f.meta;
            m.insert("run_id".into(), json!(run_id));
            m.insert("group".into(), json!(job.group));
            m.insert("character".into(), json!(job.character));
            m.insert("seed".into(), json!(job.seed));
            m.insert("ascension".into(), json!(ascension));
            if let Some(obs) = f.entry_obs {
                let step_idx = entry_macros.len() as i32;
                let n_act = obs.action_indices.len();
                m.insert("entry_cache_step".into(), json!(step_idx));
                entry_macros.push(CachedMacroInput {
                    macro_idx: step_idx,
                    phase: "combat".into(),
                    is_fight: true,
                    old_log_prob: 0.0,
                    temperature: f64::NAN,
                    priv_rows: Vec::new(),
                    steps: vec![CachedStepInput {
                        obs,
                        legal_mask: vec![true; n_act],
                        label: 0,
                        drawn: None,
                    }],
                });
            }
            recs.push(Value::Object(m));
            fight_saves_gz.push(f.save_gz);
            fight_entry_frames_gz.push(f.public_entry_gz);
        }
        if !entry_macros.is_empty() && is_complete {
            entry_cache_spoc1 = Some(encode_run_cache_spoc1(
                assets,
                run_id,
                &job.character,
                ascension,
                source_str,
                &entry_macros,
            ));
        }
        fight_records_meta = Some(recs);
    }

    // Build final summary JSON (handed to `on_run` + `summaries[job_index]`)
    let mut handed = base_trace;
    handed.insert("macros".into(), Value::Array(summary_macros));
    handed.insert("distributions".into(), json!(all_distributions));
    if let Some(sv) = save {
        handed.insert("save".into(), sv.clone());
    }
    if let Some(recs) = fight_records_meta {
        handed.insert("fight_records".into(), Value::Array(recs));
    }
    if is_segment_layout {
        handed.insert("phases".into(), json!(phases_count));
        handed.insert("stored_steps".into(), json!(stored_steps));
    }

    CompletedRunPayload {
        job_index: job.job_index,
        summary_json: serde_json::to_string(&Value::Object(handed)).unwrap(),
        member_gz,
        digest_gz,
        gae_scalars_gz,
        obs_cache_spoc1,
        entry_cache_spoc1,
        fight_saves_gz,
        fight_entry_frames_gz,
        map_points_gz,
    }
}
