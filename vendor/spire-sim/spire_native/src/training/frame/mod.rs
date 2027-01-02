//! One revision. Borrow both Arc-backed sections and dynamic records until the
//! local row numbers, edges and legal operands have all been resolved.
//!
//! Both `encode_after` (native simulator) and `encode_public_json` (`tools/sts2-bridge`)
//! share the same `SectionGroups`, `PinnedRefCollector`, count-folding emission kernel,
//! owner/bundle edge emitter, attachment emitter, and enum-bound candidate encoder.

mod cache;
mod public_json;
#[cfg(test)]
pub(in crate::training) mod tests;

pub(in crate::training) use cache::MapSpan;
#[cfg_attr(not(feature = "python"), allow(unused_imports))]
pub(crate) use public_json::encode_public_json;

use self::cache::{MapIndex, Record, Refs, StaticMapBase, StaticRows};
use super::pool::Charge;
use super::scene::ScenePolicy;
use super::schema::Role;
use super::{rows::Rows, SymbolHasher, Vocabulary};
use crate::sim::campaign::training::CriticRow;
use crate::sim::engine::{StaticDeck, TrainingObservation};
use crate::sim::training_actions::{Candidate, CandidateConsequence};
use crate::sim::typed::TypedEntity;
use serde_json::{Map, Value};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

type Entity = Map<String, Value>;

/// Public distinctions within Travel and BuyItem. Never use Critic room previews.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ActionSubtype {
    Other,
    Room(Option<u32>),
    Card,
    Relic,
    Potion,
    Removal,
}

#[derive(Default)]
pub struct Frame {
    deck: Option<Arc<StaticRows<StaticDeck>>>,
    map: Option<Arc<StaticMapBase>>,
    pub(crate) map_reachable: Option<Arc<Vec<bool>>>,
    pub rows: Rows,
    pub sections: Vec<[u32; 2]>,
    pub edges: Vec<[i32; 4]>,
    pub operations: Vec<u32>,
    pub(crate) action_subtypes: Vec<ActionSubtype>,
    pub operands: Vec<[i32; 4]>,
    pub(super) map_span: Option<MapSpan>,
    pub critic: Vec<[u32; 4]>,
    pub in_combat: bool,
    pub scene_kind: u8,
    pub cleared_act3_first_boss: bool,
    pub act: u32,
    pub ascension: u32,
    pub floor: u32,
    pub outcome: u32,
    pub player_hp_fraction: f32,
}

fn id<S: std::hash::BuildHasher>(
    ids: &HashMap<String, u32, S>,
    name: &str,
    what: &str,
) -> Result<u32, String> {
    ids.get(name)
        .copied()
        .ok_or_else(|| format!("Unknown training {what} {name}"))
}

fn number(e: &Entity, field: &str) -> Result<u32, String> {
    e.get(field)
        .and_then(Value::as_u64)
        .and_then(|n| n.try_into().ok())
        .ok_or_else(|| format!("Expected unsigned {field}"))
}

fn section(e: &Entity) -> Result<&'static str, String> {
    Ok(
        match e
            .get("entity_type")
            .and_then(Value::as_str)
            .ok_or("Missing entity_type")?
        {
            "player" => "player",
            "enemy" => "enemies",
            "map_node" => "map_nodes",
            "map_summary" => "map_summary",
            "card" => match e.get("zone").and_then(Value::as_str) {
                Some("deck") => "deck",
                Some("hand") => "hand",
                Some("play") => "play",
                Some("draw_pile") => "draw_pile",
                Some("discard_pile") => "discard_pile",
                Some("exhaust_pile") => "exhaust_pile",
                _ => "cards",
            },
            "pile_summary" => "piles",
            "orb" | "orb_slots" => "orbs",
            "power" => "powers",
            "intent" => "intents",
            "summon" => "pets",
            "potion" => "potions",
            "relic" => "relics",
            "event" | "event_state" => "event",
            "event_option" | "rest_option" | "bundle" => "choices",
            "reward" | "reward_alternative" => "rewards",
            "shop_item" => "shop",
            "displayed_variable" => "parameters",
            "history_probability" => "run_memory",
            "history_rule" => {
                if matches!(
                    e.get("content_id").and_then(Value::as_str),
                    Some("question_previous_shop" | "seen_elite_this_act")
                ) {
                    "run_memory"
                } else {
                    "memory"
                }
            }
            "previous_intent" | "known_draw_position" => "memory",
            _ => "other",
        },
    )
}

fn section_index(name: &str) -> usize {
    match name {
        "player" => 0,
        "enemies" => 1,
        "map_nodes" => 2,
        "map_summary" => 3,
        "deck" => 4,
        "hand" => 5,
        "play" => 6,
        "draw_pile" => 7,
        "discard_pile" => 8,
        "exhaust_pile" => 9,
        "cards" => 10,
        "piles" => 11,
        "orbs" => 12,
        "powers" => 13,
        "intents" => 14,
        "pets" => 15,
        "potions" => 16,
        "relics" => 17,
        "event" => 18,
        "choices" => 19,
        "rewards" => 20,
        "shop" => 21,
        "parameters" => 22,
        "run_memory" => 23,
        "memory" => 24,
        _ => 25,
    }
}

/// Preserves first-seen section order and native order within each section.
struct SectionGroups<'a> {
    groups: Vec<(&'static str, Vec<Record<'a>>)>,
    slot: [u8; 26],
}

impl<'a> SectionGroups<'a> {
    fn new() -> Self {
        Self {
            groups: Vec::with_capacity(16),
            slot: [u8::MAX; 26],
        }
    }

    fn push(&mut self, entry: Record<'a>) -> Result<(), String> {
        let name = entry.section_name()?;
        let idx = section_index(name);
        let pos = self.slot[idx];
        if pos != u8::MAX {
            self.groups[pos as usize].1.push(entry);
        } else {
            self.slot[idx] = self.groups.len() as u8;
            let mut items = Vec::with_capacity(8);
            items.push(entry);
            self.groups.push((name, items));
        }
        Ok(())
    }

    fn push_empty_section(&mut self, name: &'static str) {
        self.slot[section_index(name)] = self.groups.len() as u8;
        self.groups.push((name, Vec::new()));
    }

    fn into_vec(self) -> Vec<(&'static str, Vec<Record<'a>>)> {
        self.groups
    }
}

/// Collects entity references that must remain individually addressable (never merged by count-folding).
struct PinnedRefCollector<'a> {
    refs: HashSet<&'a str, SymbolHasher>,
}

impl<'a> PinnedRefCollector<'a> {
    fn new() -> Self {
        Self {
            refs: HashSet::default(),
        }
    }

    fn add_preview_targets(&mut self, previews: &'a [Value]) {
        for p in previews {
            if let Some(targets) = p.get("target_refs").and_then(Value::as_array) {
                for t in targets {
                    if let Some(s) = t.as_str() {
                        self.refs.insert(s);
                    }
                }
            }
        }
    }

    fn add_candidate(&mut self, c: &'a Candidate) {
        if let Some(s) = c.source.as_deref() {
            self.refs.insert(s);
        }
        if let Some(t) = c.target.as_deref() {
            self.refs.insert(t);
        }
        if let Some(previews) = &c.previews {
            self.add_preview_targets(previews);
        }
    }

    fn add_relation(&mut self, src: &'a str, dst: &'a str) {
        self.refs.insert(src);
        self.refs.insert(dst);
    }

    fn add_selection(&mut self, selection: Option<&'a Entity>) {
        if let Some(selected) = selection
            .and_then(|s| s.get("selected_refs"))
            .and_then(Value::as_array)
        {
            for s in selected {
                if let Some(name) = s.as_str() {
                    self.refs.insert(name);
                }
            }
        }
    }

    fn add_typed(&mut self, e: &'a TypedEntity) {
        if let Some(owner) = e.owner_ref() {
            self.refs.insert(owner);
        }
    }

    fn add_entity(&mut self, e: &'a Entity) {
        if let Some(owner) = e.get("owner_ref").and_then(Value::as_str) {
            self.refs.insert(owner);
        }
        if let Some(previews) = e.get("public_previews").and_then(Value::as_array) {
            self.add_preview_targets(previews);
        }
    }

    fn into_set(self) -> HashSet<&'a str, SymbolHasher> {
        self.refs
    }
}

fn rows_span_hash(rows: &Rows, start: usize, end: usize) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = ahash::AHasher::default();
    (end - start).hash(&mut h);
    let base = rows.offsets[start] as usize;
    for r in start..end {
        (rows.offsets[r + 1] - rows.offsets[r]).hash(&mut h);
    }
    let stop = rows.offsets[end] as usize;
    rows.indices[base..stop].hash(&mut h);
    for &w in &rows.weights[base..stop] {
        w.to_bits().hash(&mut h);
    }
    h.finish()
}

fn rows_span_eq(
    a: &Rows,
    a_start: usize,
    a_end: usize,
    b: &Rows,
    b_start: usize,
    b_end: usize,
) -> bool {
    if a_end - a_start != b_end - b_start {
        return false;
    }
    let a_base = a.offsets[a_start] as usize;
    let b_base = b.offsets[b_start] as usize;
    let a_stop = a.offsets[a_end] as usize;
    let b_stop = b.offsets[b_end] as usize;
    if a_stop - a_base != b_stop - b_base {
        return false;
    }
    for i in 0..(a_end - a_start) {
        let al = a.offsets[a_start + i + 1] - a.offsets[a_start + i];
        let bl = b.offsets[b_start + i + 1] - b.offsets[b_start + i];
        if al != bl {
            return false;
        }
    }
    if a.indices[a_base..a_stop] != b.indices[b_base..b_stop] {
        return false;
    }
    a.weights[a_base..a_stop]
        .iter()
        .zip(&b.weights[b_base..b_stop])
        .all(|(&x, &y)| x.to_bits() == y.to_bits())
}

impl Frame {
    pub(super) fn new_static_bytes(&self) -> usize {
        StaticRows::new_bytes(&self.deck) + StaticMapBase::new_bytes(&self.map)
    }

    pub(super) fn charge_static(&mut self, charge: &mut Charge) {
        StaticRows::assign(&mut self.deck, charge);
        StaticMapBase::assign(&mut self.map, charge);
    }

    fn emit_combat_marker(
        &mut self,
        v: &Vocabulary,
        records: &mut Vec<Record<'_>>,
        counters: Option<&crate::sim::typed::PlayerCombatCounters>,
    ) -> Result<(), String> {
        static COMBAT: TypedEntity = TypedEntity::Combat;
        let marker = self.count();
        self.rows.combat_counters(v, counters)?;
        records.push(Record::Typed(&COMBAT));
        self.section(v, "combat", marker)
    }

    fn run_memory<'a>(
        &mut self,
        v: &Vocabulary,
        items: impl IntoIterator<Item = Record<'a>>,
        records: &mut Vec<Record<'a>>,
    ) -> Result<(), String> {
        let start = self.count();
        let mut memory = super::rows::RunMemory::new(v);
        for item in items {
            match item {
                Record::Json(e, _) => memory.json(e)?,
                Record::Typed(e) => memory.typed(e)?,
                _ => return Err("Unexpected run memory record".into()),
            }
        }
        memory.emit(&mut self.rows)?;
        // Keep row addresses aligned for subsequent relations, previews and action operands.
        records.extend((start..self.count()).map(|_| Record::RunMemory));
        self.section(v, "run_memory", start)
    }

    fn count(&self) -> u32 {
        (self.rows.offsets.len() - 1) as u32
    }

    fn section(&mut self, v: &Vocabulary, name: &str, start: u32) -> Result<(), String> {
        if self.count() > start {
            self.sections
                .push([id(&v.sections, name, "section")?, self.count() - start]);
        }
        Ok(())
    }

    fn edge(
        &mut self,
        v: &Vocabulary,
        src: u32,
        dst: u32,
        kind: &str,
        pos: i32,
    ) -> Result<(), String> {
        self.edges.push([
            src as i32,
            dst as i32,
            id(&v.relations, kind, "relation")? as i32,
            pos,
        ]);
        Ok(())
    }

    fn relation(
        &mut self,
        v: &Vocabulary,
        refs: &Refs,
        src: &str,
        dst: &str,
        role: &str,
        pos: Option<i32>,
    ) -> Result<(), String> {
        let kind = match role {
            "map_edge" => "map_child",
            "offers" => "reward_card",
            other => other,
        };
        self.edge(
            v,
            refs.resolve(src)?,
            refs.resolve(dst)?,
            kind,
            pos.unwrap_or(-1),
        )
    }

    fn selection(
        &mut self,
        v: &Vocabulary,
        refs: &Refs,
        context: &Entity,
    ) -> Result<(), String> {
        let start = self.count();
        let mut record = context.clone();
        record.insert("entity_type".into(), Value::from("selection"));
        self.rows.entity(v, &record)?;
        self.section(v, "selection", start)?;
        let selected = context
            .get("selected_refs")
            .and_then(Value::as_array)
            .ok_or("Missing selected_refs")?;
        let count = number(context, "selected_count")?;
        if selected.len() != count as usize {
            return Err("Inconsistent selected_count".into());
        }
        for (pos, name) in selected.iter().enumerate() {
            let row = refs.resolve(name.as_str().ok_or("Invalid selected_ref")?)?;
            self.edge(v, start, row, "selected", pos as i32)?;
        }
        Ok(())
    }

    fn operand(&mut self, v: &Vocabulary, role: Role, scalar: bool, value: i32) -> Result<(), String> {
        self.operands.push([
            self.operations.len() as i32 - 1,
            v.role_id_required(role)?,
            scalar as i32,
            value,
        ]);
        Ok(())
    }

    #[inline]
    fn optional_scalar_operand(&mut self, v: &Vocabulary, role: Role, value: i32) {
        if let Some(role_id) = v.role_id(role) {
            self.operands.push([
                self.operations.len() as i32 - 1,
                role_id,
                1,
                value,
            ]);
        }
    }

    /// Unified section record emission kernel (both count-folded and direct) shared by
    /// `encode_after` and `encode_public_json`.
    #[allow(clippy::too_many_arguments)]
    fn emit_section_records<'a>(
        &mut self,
        v: &Vocabulary,
        policy: &ScenePolicy,
        name: &'static str,
        items: Vec<Record<'a>>,
        pinned_refs: &HashSet<&str, SymbolHasher>,
        refs: &mut Refs<'a>,
        records: &mut Vec<Record<'a>>,
        scratch: &mut Rows,
    ) -> Result<(), String> {
        let start = self.count();
        let fold_section = !policy.count_fold_sections.is_empty()
            && v.sections
                .get(name)
                .is_some_and(|sec_id| policy.count_fold_sections.contains(sec_id));
        if fold_section {
            enum CardSpan<'a> {
                Cached(&'a Rows, usize, usize),
                Scratch(usize, usize),
            }
            enum FoldedSlot<'a> {
                Pinned(Record<'a>),
                Group {
                    rec: Record<'a>,
                    span: CardSpan<'a>,
                    count: usize,
                    extra_refs: Vec<&'a str>,
                },
            }
            let mut slots: Vec<FoldedSlot<'a>> = Vec::with_capacity(items.len());
            let mut groups: Vec<(u64, usize)> = Vec::with_capacity(items.len());
            for rec in items {
                if rec.is_fold_pinned(pinned_refs) {
                    slots.push(FoldedSlot::Pinned(rec));
                    continue;
                }
                let (span, h, used_scratch) = match rec {
                    Record::Json(_, Some((rows, s, end))) => {
                        let h = rows_span_hash(rows, s, end);
                        (CardSpan::Cached(rows, s, end), h, false)
                    }
                    Record::Json(e, None) => {
                        let s = scratch.offsets.len() - 1;
                        scratch.entity(v, e)?;
                        scratch.effects(v, e)?;
                        let end = scratch.offsets.len() - 1;
                        let h = rows_span_hash(scratch, s, end);
                        (CardSpan::Scratch(s, end), h, true)
                    }
                    Record::CombatCard(c, _) => {
                        let s = scratch.offsets.len() - 1;
                        scratch.combat_card(v, c)?;
                        scratch.combat_card_effects(v, c)?;
                        let end = scratch.offsets.len() - 1;
                        let h = rows_span_hash(scratch, s, end);
                        (CardSpan::Scratch(s, end), h, true)
                    }
                    Record::Typed(e) => {
                        let s = scratch.offsets.len() - 1;
                        scratch.encode_typed_entity(v, e)?;
                        scratch.encode_typed_entity_effects(v, e)?;
                        let end = scratch.offsets.len() - 1;
                        let h = rows_span_hash(scratch, s, end);
                        (CardSpan::Scratch(s, end), h, true)
                    }
                    Record::PileSummary(..) | Record::RunMemory => unreachable!(),
                };
                let (cur_rows, cur_s, cur_end) = match span {
                    CardSpan::Cached(r, s, e) => (r, s, e),
                    CardSpan::Scratch(s, e) => (&*scratch, s, e),
                };
                let matched = groups.iter().find_map(|&(gh, slot_idx)| {
                    if gh != h {
                        return None;
                    }
                    let FoldedSlot::Group { span: gspan, .. } = &slots[slot_idx] else {
                        return None;
                    };
                    let (gr, gs, ge) = match *gspan {
                        CardSpan::Cached(r, s, e) => (r, s, e),
                        CardSpan::Scratch(s, e) => (&*scratch, s, e),
                    };
                    rows_span_eq(cur_rows, cur_s, cur_end, gr, gs, ge).then_some(slot_idx)
                });
                if let Some(slot_idx) = matched {
                    if used_scratch {
                        scratch.truncate_rows(cur_s);
                    }
                    if let FoldedSlot::Group {
                        count, extra_refs, ..
                    } = &mut slots[slot_idx]
                    {
                        *count += 1;
                        if let Some(key) = rec.reference() {
                            extra_refs.push(key);
                        }
                    }
                } else {
                    let slot_idx = slots.len();
                    groups.push((h, slot_idx));
                    slots.push(FoldedSlot::Group {
                        rec,
                        span,
                        count: 1,
                        extra_refs: Vec::new(),
                    });
                }
            }
            for slot in slots {
                let row = self.count();
                match slot {
                    FoldedSlot::Pinned(rec) => {
                        self.emit_single_record(v, rec, row, true, refs)?;
                        records.push(rec);
                    }
                    FoldedSlot::Group {
                        rec,
                        span,
                        count,
                        extra_refs,
                    } => {
                        if let Some(key) = rec.reference() {
                            refs.insert_dynamic(key, row)?;
                        }
                        for key in extra_refs {
                            refs.insert_dynamic(key, row)?;
                        }
                        let rec = match (rec, span) {
                            (Record::CombatCard(c, _), CardSpan::Scratch(s, end)) => {
                                self.rows.append(scratch, s, s + 1)?;
                                Record::CombatCard(c, Some((s + 1, end)))
                            }
                            (r, CardSpan::Cached(rows, s, _)) => {
                                self.rows.append(rows, s, s + 1)?;
                                r
                            }
                            (r, CardSpan::Scratch(s, _)) => {
                                self.rows.append(scratch, s, s + 1)?;
                                r
                            }
                        };
                        self.rows.append_count_to_last(v, count)?;
                        records.push(rec);
                    }
                }
            }
        } else {
            for rec in items {
                let row = self.count();
                self.emit_single_record(v, rec, row, false, refs)?;
                records.push(rec);
            }
        }
        self.section(v, name, start)
    }

    fn emit_single_record<'a>(
        &mut self,
        v: &Vocabulary,
        rec: Record<'a>,
        row: u32,
        append_unit_count: bool,
        refs: &mut Refs<'a>,
    ) -> Result<(), String> {
        match rec {
            Record::Json(e, cached) => {
                if let Some(key) = e.get("ref").and_then(Value::as_str) {
                    refs.insert_dynamic(key, row)?;
                }
                if let Some((rows, s, _)) = cached {
                    self.rows.append(rows, s, s + 1)?;
                } else {
                    self.rows.entity(v, e)?;
                }
                if append_unit_count {
                    self.rows.append_count_to_last(v, 1)?;
                }
            }
            Record::CombatCard(c, _) => {
                refs.insert_dynamic(c.reference.as_str(), row)?;
                self.rows.combat_card(v, c)?;
                if append_unit_count {
                    self.rows.append_count_to_last(v, 1)?;
                }
            }
            Record::Typed(e) => {
                if let Some(key) = e.reference() {
                    refs.insert_dynamic(key, row)?;
                }
                self.rows.encode_typed_entity(v, e)?;
                if append_unit_count {
                    self.rows.append_count_to_last(v, 1)?;
                }
            }
            Record::PileSummary(zone, count, ordered) => {
                self.rows.pile_summary(v, zone, count, ordered)?;
            }
            Record::RunMemory => unreachable!(),
        }
        Ok(())
    }

    /// Unified owner-binding, summon-pet, optional map-origin, and bundle-card emission kernel
    /// shared by `encode_after` and `encode_public_json`.
    fn emit_owner_and_bundle_edges<'a>(
        &mut self,
        v: &Vocabulary,
        refs: &Refs<'a>,
        records: &mut Vec<Record<'a>>,
        player_row: u32,
        map_origin_idx: Option<usize>,
        explicit_pet_rows: Option<&HashSet<u32>>,
    ) -> Result<(), String> {
        let start = self.count();
        let base = records.len();
        for i in 0..=base {
            if i == refs.first {
                if let Some(cur) = map_origin_idx {
                    self.edge(v, player_row, i as u32 + cur as u32, "map_origin", -1)?;
                }
            }
            if i == base {
                break;
            }
            let row = refs.row(i);
            if let Record::Typed(e) = records[i] {
                if let Some((owner, relation)) = e.owner_relation() {
                    let pos = match e {
                        TypedEntity::PreviousIntent(pi) => pi.position.map_or(-1, |p| p as i32),
                        _ => -1,
                    };
                    self.edge(v, refs.resolve(owner)?, row, relation, pos)?;
                }
                continue;
            }
            let Some(e) = records[i].as_entity() else {
                continue;
            };
            let kind = e["entity_type"].as_str().ok_or("Invalid entity_type")?;
            if let Some(owner) = e.get("owner_ref").and_then(Value::as_str) {
                if !(kind == "card" && owner == "player") {
                    let relation = match kind {
                        "displayed_variable" => "parameter",
                        "intent" | "orb" | "potion" | "power" | "previous_intent" | "relic" => kind,
                        "summon" => "pet",
                        _ => "owner",
                    };
                    let pos = if kind == "previous_intent" {
                        e.get("position")
                            .and_then(Value::as_i64)
                            .map_or(-1, |p| p as i32)
                    } else {
                        -1
                    };
                    self.edge(v, refs.resolve(owner)?, row, relation, pos)?;
                }
            } else if kind == "summon"
                && explicit_pet_rows.is_none_or(|pets| !pets.contains(&row))
            {
                self.edge(v, player_row, row, "pet", -1)?;
            }
            if kind == "bundle" {
                for (pos, card) in e["cards"]
                    .as_array()
                    .ok_or("Missing bundle cards")?
                    .iter()
                    .enumerate()
                {
                    let face = card.as_object().ok_or("Invalid bundle card")?;
                    self.edge(v, row, self.count(), "bundle_card", pos as i32)?;
                    self.rows.entity(v, face)?;
                    records.push(Record::Json(face, None));
                }
            }
        }
        self.section(v, "bundle_cards", start)
    }

    fn attachments(
        &mut self,
        v: &Vocabulary,
        refs: &Refs,
        records: &[Record],
        scratch: &Rows,
    ) -> Result<(), String> {
        let start = self.count();
        for (src, rec) in records.iter().enumerate() {
            let first = self.count();
            let n = match *rec {
                Record::Json(_, Some((rows, s, end))) => {
                    self.rows.append(rows, s + 1, end)?;
                    end - s - 1
                }
                Record::Json(e, None) => self.rows.effects(v, e)?,
                Record::CombatCard(_, Some((eff_s, eff_end))) => {
                    self.rows.append(scratch, eff_s, eff_end)?;
                    eff_end - eff_s
                }
                Record::CombatCard(c, None) => self.rows.combat_card_effects(v, c)?,
                Record::Typed(e) => self.rows.encode_typed_entity_effects(v, e)?,
                Record::PileSummary(..) | Record::RunMemory => 0,
            };
            for pos in 0..n {
                self.edge(v, refs.row(src), first + pos as u32, "effect", pos as i32)?;
            }
        }
        self.section(v, "effects", start)?;
        Ok(())
    }

    fn candidate(
        &mut self,
        v: &Vocabulary,
        refs: &Refs,
        entities: &[Record],
        c: &Candidate,
    ) -> Result<(), String> {
        let verb = c.verb.as_str();
        self.operations.push(id(&v.verbs, verb, "verb")?);
        let sources = c.source.as_slice();
        let targets = c.target.as_slice();
        let control = matches!(
            verb,
            "END_TURN"
                | "FINISH_SELECTION"
                | "CANCEL"
                | "OPEN_CHEST"
                | "LEAVE_REWARDS"
                | "LEAVE_ROOM"
        );
        if sources.len() != usize::from(!control) {
            return Err(format!("Invalid source count for {verb}"));
        }
        if let Some(s) = sources.first() {
            let row = refs.resolve(s)?;
            if verb == "PLAY_CARD"
                && refs.target_type(entities, row as usize) == Some("AnyEnemy")
                && targets.len() != 1
            {
                return Err("PLAY_CARD requires one enemy target".into());
            }
            if verb == "MOVE_TO_NODE" {
                let e = refs
                    .entity_ref(entities, row as usize)
                    .ok_or("Missing map node entity")?;
                let room = e
                    .get("content_id")
                    .and_then(Value::as_str)
                    .unwrap_or("Unknown");
                self.set_action_subtype(ActionSubtype::Room(
                    v.projection().category_id(v, "room_type", room),
                ));
                self.operand(v, Role::MapNode, false, row as i32)?;
                for (role, field) in [(Role::Row, "floor"), (Role::Col, "col")] {
                    let n = e
                        .get(field)
                        .and_then(Value::as_i64)
                        .and_then(|n| n.try_into().ok())
                        .ok_or_else(|| format!("Missing travel {field}"))?;
                    self.operand(v, role, true, n)?;
                }
            } else {
                if verb == "BUY_ITEM" {
                    let item = refs
                        .entity_ref(entities, row as usize)
                        .and_then(|e| e.get("content_id"))
                        .and_then(Value::as_str);
                    self.set_action_subtype(match item {
                        Some("MerchantCardRemovalEntry") => ActionSubtype::Removal,
                        Some(id) if id.starts_with("CARD.") => ActionSubtype::Card,
                        Some(id) if id.starts_with("RELIC.") => ActionSubtype::Relic,
                        Some(id) if id.starts_with("POTION.") => ActionSubtype::Potion,
                        _ => ActionSubtype::Other,
                    });
                }
                self.operand(v, Role::Source, false, row as i32)?;
            }
        }
        for t in targets {
            let target = refs.resolve(t)?;
            self.operand(v, Role::Target, false, target as i32)?;
        }
        match c.consequence {
            CandidateConsequence::None => {}
            CandidateConsequence::PlayCard(p) => {
                for (role, val) in [
                    (Role::ActualDamageToTarget, Some(p.actual_damage_to_target)),
                    (
                        Role::ActualHpLossToTarget,
                        Some(p.actual_hp_loss_to_target),
                    ),
                    (Role::KillsTarget, Some(p.kills_target)),
                    (Role::TotalAoeHpLoss, Some(p.total_aoe_hp_loss)),
                    (Role::KillsCount, Some(p.kills_count)),
                    (Role::GainedBlock, Some(p.gained_block)),
                    (Role::NetEnergyDelta, p.net_energy_delta),
                    (Role::CardsDrawn, p.cards_drawn),
                    (Role::PlayerHpDelta, Some(p.player_hp_delta)),
                ] {
                    if let Some(v_i32) = val {
                        if v_i32 != 0 {
                            self.optional_scalar_operand(v, role, v_i32);
                        }
                    }
                }
            }
            CandidateConsequence::EndTurn(e) => {
                for (role, val) in [
                    (Role::IncomingTotalDamage, Some(e.incoming_total_damage)),
                    (
                        Role::IncomingUnblockedHpLoss,
                        e.incoming_unblocked_hp_loss,
                    ),
                    (Role::HpAfterEndTurn, e.hp_after_end_turn),
                    (Role::LethalIfEndTurn, e.lethal_if_end_turn),
                ] {
                    if let Some(v_i32) = val {
                        self.optional_scalar_operand(v, role, v_i32);
                    }
                }
            }
        }
        Ok(())
    }

    fn set_action_subtype(&mut self, kind: ActionSubtype) {
        // Combat and other operation-only frames need no extra allocation.
        self.action_subtypes
            .resize(self.operations.len() - 1, ActionSubtype::Other);
        self.action_subtypes.push(kind);
    }
}

/// Column 7 is sorted by kind. A known empty draw pile has an explicit
/// marker after the data rows, so it needs no fake definition or upgrade.
fn critic_rows(
    v: &Vocabulary,
    split: &TrainingObservation,
    enemies: usize,
    map: Option<&MapIndex>,
) -> Result<Vec<[u32; 4]>, String> {
    use sts2_core::runstate::RoomType;
    let p = v.projection();
    let mut rows = Vec::with_capacity(split.critic.len() + split.future.len());
    let (draw, previews) = split.critic.split_at(
        split
            .critic
            .partition_point(|row| matches!(row, CriticRow::Draw { .. })),
    );
    for item in draw.iter().chain(split.future.iter()).chain(previews) {
        rows.push(match item {
            CriticRow::Draw {
                card,
                level,
                next_turn,
            } => [
                0,
                p.card_defs.get(*card).copied().unwrap_or(0),
                u32::from(*level),
                u32::from(*next_turn),
            ],
            CriticRow::Normal(id) => [1, p.encounter_defs.get(*id).copied().unwrap_or(0), 0, 0],
            CriticRow::Elite(id) => [2, p.encounter_defs.get(*id).copied().unwrap_or(0), 0, 0],
            CriticRow::Move {
                enemy,
                class,
                state,
            } => {
                if *enemy >= enemies {
                    return Err("Critic move has no public enemy row".into());
                }
                let Some(index) = p.lookup_move(*class, *state) else {
                    continue;
                };
                [3, *enemy as u32, index, 0]
            }
            CriticRow::Room {
                action,
                kind,
                event,
            } => {
                let node = split
                    .candidates
                    .get(*action)
                    .filter(|c| c.verb == "MOVE_TO_NODE")
                    .and_then(|c| c.source.as_deref())
                    .and_then(|source| map?.nodes.get(source))
                    .ok_or("Critic preview has no legal public map node")?;
                let room = match kind {
                    RoomType::Event => 1,
                    RoomType::Monster => 2,
                    RoomType::Treasure => 3,
                    RoomType::Shop => 4,
                    RoomType::Elite => 5,
                    _ => continue,
                };
                let event_def = event
                    .as_deref()
                    .and_then(|name| p.definitions.get(name))
                    .copied()
                    .unwrap_or(0);
                [4, *node, room, event_def]
            }
            CriticRow::EmptyDraw => [5, 0, 0, 0],
        });
    }
    Ok(rows)
}

fn collect_pinned_refs<'a>(split: &'a TrainingObservation) -> HashSet<&'a str, SymbolHasher> {
    let mut collector = PinnedRefCollector::new();
    for c in split.candidates.iter() {
        collector.add_candidate(c);
    }
    for r in &split.relations {
        collector.add_relation(r.source.as_str(), r.target.as_str());
    }
    collector.add_selection(split.selection.as_object());
    for e in &split.typed_entities {
        collector.add_typed(e);
    }
    for e in &split.entities {
        collector.add_entity(e);
    }
    collector.into_set()
}

fn grouped_records<'a>(
    split: &'a TrainingObservation,
    deck_rows: Option<&'a StaticRows<StaticDeck>>,
) -> Result<Vec<(&'static str, Vec<Record<'a>>)>, String> {
    let dynamic = &split.entities;
    let mut groups = SectionGroups::new();
    if !split.typed_entities.is_empty() {
        let typed = &split.typed_entities;
        for i in 0..=typed.len() {
            if i == split.deck_insert_pos {
                if let Some(deck) = &split.deck {
                    for (index, e) in deck.entities_maps.iter().enumerate() {
                        groups.push(Record::Json(e, deck_rows.map(|rows| rows.span(index))))?;
                    }
                }
            }
            if i == split.combat_insert_pos && !split.combat_piles.summaries.is_empty() {
                let mut card_cursor = 0usize;
                for &(zone, count, ordered) in &split.combat_piles.summaries {
                    for card in &split.combat_piles.cards[card_cursor..card_cursor + count] {
                        groups.push(Record::CombatCard(card, None))?;
                    }
                    card_cursor += count;
                    groups.push(Record::PileSummary(zone, count, ordered))?;
                }
            }
            if i == split.map_insert_pos {
                if split.map.as_ref().is_some_and(|m| !m.is_empty()) {
                    groups.push_empty_section("map_nodes");
                }
                for item in dynamic {
                    groups.push(Record::Json(item, None))?;
                }
            }
            if let Some(item) = typed.get(i) {
                groups.push(Record::Typed(item))?;
            }
        }
        return Ok(groups.into_vec());
    }
    for i in 0..=dynamic.len() {
        if i == split.deck_insert_pos {
            if let Some(deck) = &split.deck {
                for (index, e) in deck.entities_maps.iter().enumerate() {
                    groups.push(Record::Json(e, deck_rows.map(|rows| rows.span(index))))?;
                }
            }
        }
        if i == split.combat_insert_pos && !split.combat_piles.summaries.is_empty() {
            let mut card_cursor = 0usize;
            for &(zone, count, ordered) in &split.combat_piles.summaries {
                for card in &split.combat_piles.cards[card_cursor..card_cursor + count] {
                    groups.push(Record::CombatCard(card, None))?;
                }
                card_cursor += count;
                groups.push(Record::PileSummary(zone, count, ordered))?;
            }
        }
        if i == split.map_insert_pos && split.map.as_ref().is_some_and(|m| !m.is_empty()) {
            groups.push_empty_section("map_nodes");
        }
        if let Some(item) = dynamic.get(i) {
            groups.push(Record::Json(item, None))?;
        }
    }
    Ok(groups.into_vec())
}

#[cfg(test)]
pub fn encode(split: &TrainingObservation, v: &Vocabulary) -> Result<Frame, String> {
    encode_after(split, v, None)
}

pub(super) fn encode_after(
    split: &TrainingObservation,
    v: &Vocabulary,
    previous: Option<&Frame>,
) -> Result<Frame, String> {
    let mut out = Frame {
        player_hp_fraction: -1.0,
        ..Frame::default()
    };
    let candidates = &split.candidates;
    if let Some(victory) = split.victory {
        if !candidates.is_empty() {
            return Err("Terminal with legal candidates".into());
        }
        out.outcome = if victory { 1 } else { 2 };
        out.cleared_act3_first_boss = split.cleared_act3_first_boss;
        out.player_hp_fraction = split.terminal_hp_fraction.unwrap_or(-1.0);
        return Ok(out);
    }
    if candidates.is_empty() {
        return Err("Empty legal domain at a decision".into());
    }
    if let Some(prev) = previous {
        out.rows.offsets.reserve(prev.rows.offsets.len());
        out.rows.indices.reserve(prev.rows.indices.len());
        out.rows.weights.reserve(prev.rows.weights.len());
        out.edges.reserve(prev.edges.len());
        out.operations.reserve(candidates.len());
        out.operands.reserve(prev.operands.len());
    } else {
        out.rows.offsets.reserve(128);
        out.rows.indices.reserve(1024);
        out.rows.weights.reserve(1024);
        out.edges.reserve(128);
        out.operations.reserve(candidates.len());
        out.operands.reserve(candidates.len() * 2);
    }

    let deck = StaticRows::prepare(
        split.deck.as_ref(),
        previous.and_then(|f| f.deck.as_ref()),
        v,
        |d| &d.entities_maps,
    )?;
    let map = StaticMapBase::prepare(
        split.map.as_ref().map(|m| &m.topology),
        previous.and_then(|f| f.map.as_ref()),
        v,
    )?;
    let mut records = Vec::new();
    let mut refs = Refs {
        map: map.as_ref().map(|m| &m.map_index),
        nodes: split
            .map
            .as_deref()
            .map_or(&[], |m| m.base_entities()),
        ..Default::default()
    };
    out.map_span = split.map.as_ref().map(|m| MapSpan {
        version: m.unique_id,
        first: 0,
        count: m.len() as u32,
    });
    let mut enemies = 0;
    let policy = v.scene_policy();
    let pinned_refs = if policy.count_fold_sections.is_empty() {
        HashSet::default()
    } else {
        collect_pinned_refs(split)
    };
    let mut scratch = Rows::default();
    for (name, items) in grouped_records(split, deck.as_deref())? {
        if name == "run_memory" {
            out.run_memory(v, items, &mut records)?;
            continue;
        }
        if name == "map_nodes" {
            let start = out.count();
            let cache = map.as_ref().ok_or("Missing static map")?;
            let static_map = split.map.as_deref().ok_or("Missing static map")?;
            refs.first = start as usize;
            out.map_span.as_mut().unwrap().first = start;
            cache.emit_into(&mut out.rows, v, static_map)?;
            out.section(v, name, start)?;
            continue;
        }
        let first = items[0];
        if name == "enemies" {
            enemies = items.len();
        }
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
        if name == "player" {
            match first {
                Record::Typed(TypedEntity::Player(pl)) => {
                    out.act = u32::from(pl.act);
                    out.ascension = u32::from(pl.ascension);
                    out.floor = pl.floor as u32;
                    out.player_hp_fraction = if pl.max_hp > 0 {
                        (f64::from(pl.hp) / f64::from(pl.max_hp)).clamp(0.0, 1.0) as f32
                    } else {
                        -1.0
                    };
                }
                Record::Json(player, _) => {
                    out.act = number(player, "act")?;
                    out.ascension = number(player, "ascension").unwrap_or(0);
                    out.floor = number(player, "floor")?;
                    out.player_hp_fraction = match (
                        player.get("hp").and_then(Value::as_f64),
                        player.get("max_hp").and_then(Value::as_f64),
                    ) {
                        (Some(hp), Some(max_hp)) if max_hp > 0.0 => {
                            (hp / max_hp).clamp(0.0, 1.0) as f32
                        }
                        _ => -1.0,
                    };
                }
                _ => return Err("Missing player entity".into()),
            }
            out.in_combat = split.in_combat;
            if out.in_combat {
                let counters = match first {
                    Record::Typed(TypedEntity::Player(pl)) => pl.counters.as_ref(),
                    _ => None,
                };
                out.emit_combat_marker(v, &mut records, counters)?;
            }
        }
    }
    if let Some(summary) = split.map.as_ref().and_then(|m| m.summary.as_ref()) {
        let start = out.count();
        out.rows.entity(v, summary)?;
        records.push(Record::Json(summary, None));
        out.section(v, "map_summary", start)?;
    }
    let player = refs.resolve("player")?;
    let map_origin_idx = split.map.as_ref().and_then(|m| m.current_idx);
    out.emit_owner_and_bundle_edges(v, &refs, &mut records, player, map_origin_idx, None)?;

    let rels = &split.relations;
    for i in 0..=rels.len() {
        if i == split.map_rel_insert_pos {
            if let Some(index) = refs.map {
                let base = refs.first as i32;
                out.edges.extend(
                    index
                        .edges
                        .iter()
                        .map(|&[src, dst, kind, pos]| [base + src, base + dst, kind, pos]),
                );
            }
        }
        if let Some(r) = rels.get(i) {
            out.relation(v, &refs, &r.source, &r.target, r.role, r.position)?;
        }
    }
    if let Some(context) = split.selection.as_object() {
        out.selection(v, &refs, context)?;
    }
    out.attachments(v, &refs, &records, &scratch)?;
    for (i, c) in candidates.iter().enumerate() {
        out.candidate(v, &refs, &records, c)
            .map_err(|err| format!("Candidate {i}: {err}"))?;
    }
    out.scene_kind = split.scene_kind;
    out.cleared_act3_first_boss = split.cleared_act3_first_boss;
    out.map_reachable = split.map.as_ref().map(|m| Arc::clone(&m.reachable));
    out.critic = critic_rows(v, split, enemies, refs.map)?;
    out.deck = deck;
    out.map = map;
    Ok(out)
}
