//! One revision. Borrow both Arc-backed sections and dynamic records until the
//! local row numbers, edges and legal operands have all been resolved.
use super::pool::Charge;
use super::{rows::Rows, Vocabulary};
use crate::sim::engine::{
    classify_scene_kind, ActMapTopology, StaticDeck, StaticMap, TrainingObservation,
};
use crate::sim::public_cards::TypedCombatCard;
use crate::sim::training_actions::{Candidate, CandidateConsequence};
use crate::sim::typed::TypedEntity;
use serde_json::{Map, Value};
use crate::sim::campaign::training::CriticRow;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Weak};

type Entity = Map<String, Value>;
// The simulator emits a contiguous, Act-invariant section of map nodes. Node
// positions and topology are local to `ActMapTopology`, while `current`/`visited`
// state bits are patched differentially per room transition.
#[derive(Default)]
struct MapIndex {
    nodes: HashMap<String, u32, super::SymbolHasher>,
    edges: Vec<[i32; 4]>,
}

impl MapIndex {
    fn build(topo: &ActMapTopology, v: &Vocabulary) -> Result<Self, String> {
        let mut index = Self::default();
        index.nodes.reserve(topo.base_entities.len());
        for (i, node) in topo.base_entities.iter().enumerate() {
            let name = node
                .get("ref")
                .and_then(Value::as_str)
                .ok_or("Missing map reference")?;
            if index.nodes.insert(name.to_owned(), i as u32).is_some() {
                return Err(format!("Duplicate public reference {name}"));
            }
        }
        let local = |name: &str| {
            index
                .nodes
                .get(name)
                .copied()
                .ok_or_else(|| format!("Unresolved public reference {name}"))
        };
        index.edges.reserve(topo.relations.len());
        for (src, dst, role) in &topo.relations {
            let kind = if role == "map_edge" {
                "map_child"
            } else {
                role
            };
            index.edges.push([
                local(src)? as i32,
                local(dst)? as i32,
                id(&v.relations, kind, "relation")? as i32,
                -1,
            ]);
        }
        Ok(index)
    }

    fn heap_bytes(&self) -> usize {
        use std::mem::size_of;
        (self.nodes.capacity() * 8).div_ceil(7) * (size_of::<(String, u32)>() + 1)
            + self.nodes.keys().map(String::capacity).sum::<usize>()
            + self.edges.capacity() * size_of::<[i32; 4]>()
    }
}

/// Act-invariant encoded map node rows (`current: false, visited: false`) plus
/// exact per-node patch offsets for differential `current`/`visited` updates.
struct StaticMapBase {
    map_index: MapIndex,
    source: Weak<ActMapTopology>,
    vocabulary: Arc<()>,
    rows: Rows,
    current_patch: Option<(Vec<usize>, u32)>,
    visited_patch: Option<(Vec<usize>, u32)>,
    asymmetric_current: bool,
    asymmetric_visited: bool,
    charge: Option<Charge>,
}

impl StaticMapBase {
    fn prepare(
        source: Option<&Arc<ActMapTopology>>,
        previous: Option<&Arc<Self>>,
        vocabulary: &Vocabulary,
    ) -> Result<Option<Arc<Self>>, String> {
        let Some(source) = source else {
            return Ok(None);
        };
        let version = Arc::downgrade(source);
        if let Some(old) = previous.filter(|old| {
            old.source.ptr_eq(&version) && Arc::ptr_eq(&old.vocabulary, &vocabulary.identity)
        }) {
            return Ok(Some(old.clone()));
        }
        let map_index = MapIndex::build(source, vocabulary)?;
        let p = vocabulary.projection();
        let cur_false = p.category_id(vocabulary, "current", "false");
        let cur_true = p.category_id(vocabulary, "current", "true");
        let vis_false = p.category_id(vocabulary, "visited", "false");
        let vis_true = p.category_id(vocabulary, "visited", "true");
        let mut asymmetric_current = cur_false.is_some() != cur_true.is_some();
        let mut asymmetric_visited = vis_false.is_some() != vis_true.is_some();

        let n = source.base_entities.len();
        let mut rows = Rows::default();
        let mut cur_slots = if !asymmetric_current && cur_false.is_some() && cur_false != cur_true {
            Vec::with_capacity(n)
        } else {
            Vec::new()
        };
        let mut vis_slots = if !asymmetric_visited && vis_false.is_some() && vis_false != vis_true {
            Vec::with_capacity(n)
        } else {
            Vec::new()
        };

        for e in &source.base_entities {
            let idx_start = rows.indices.len();
            rows.entity(vocabulary, e)?;
            let idx_end = rows.indices.len();
            if !asymmetric_current {
                if let (Some(cf), Some(ct)) = (cur_false, cur_true) {
                    if cf != ct {
                        let slice = &rows.indices[idx_start..idx_end];
                        if let Some(pos) = slice.iter().position(|&sym| sym == cf) {
                            cur_slots.push(idx_start + pos);
                        } else {
                            asymmetric_current = true;
                            cur_slots.clear();
                        }
                    }
                }
            }
            if !asymmetric_visited {
                if let (Some(vf), Some(vt)) = (vis_false, vis_true) {
                    if vf != vt {
                        let slice = &rows.indices[idx_start..idx_end];
                        if let Some(pos) = slice.iter().position(|&sym| sym == vf) {
                            vis_slots.push(idx_start + pos);
                        } else {
                            asymmetric_visited = true;
                            vis_slots.clear();
                        }
                    }
                }
            }
        }

        let current_patch = if !asymmetric_current && !cur_slots.is_empty() {
            Some((cur_slots, cur_true.unwrap()))
        } else {
            None
        };
        let visited_patch = if !asymmetric_visited && !vis_slots.is_empty() {
            Some((vis_slots, vis_true.unwrap()))
        } else {
            None
        };

        Ok(Some(Arc::new(Self {
            map_index,
            source: version,
            vocabulary: vocabulary.identity.clone(),
            rows,
            current_patch,
            visited_patch,
            asymmetric_current,
            asymmetric_visited,
            charge: None,
        })))
    }

    fn emit_into(
        &self,
        out: &mut Rows,
        v: &Vocabulary,
        static_map: &StaticMap,
    ) -> Result<(), String> {
        let n = static_map.len();
        if n == 0 {
            return Ok(());
        }
        if !self.asymmetric_current && !self.asymmetric_visited {
            let idx_base = out.indices.len();
            out.append(&self.rows, 0, n)?;
            if let (Some((slots, true_id)), Some(cur)) = (&self.current_patch, static_map.current_idx)
            {
                if let Some(&slot) = slots.get(cur) {
                    out.indices[idx_base + slot] = *true_id;
                }
            }
            if let Some((slots, true_id)) = &self.visited_patch {
                for (u, &is_vis) in static_map.visited.iter().enumerate() {
                    if is_vis {
                        if let Some(&slot) = slots.get(u) {
                            out.indices[idx_base + slot] = *true_id;
                        }
                    }
                }
            }
            return Ok(());
        }
        // Fallback for asymmetric partial test vocabularies where `true`/`false`
        // emit different feature counts: only re-encode nodes whose bool is true.
        for u in 0..n {
            let is_cur = static_map.current_idx == Some(u);
            let is_vis = static_map.visited.get(u).copied().unwrap_or(false);
            if (is_cur && self.asymmetric_current) || (is_vis && self.asymmetric_visited) {
                let mut patched = static_map.topology.base_entities[u].clone();
                if is_cur {
                    patched.insert("current".into(), Value::from(true));
                }
                if is_vis {
                    patched.insert("visited".into(), Value::from(true));
                }
                out.entity(v, &patched)?;
            } else {
                let row_idx_base = out.indices.len();
                let base_start = self.rows.offsets[u] as usize;
                out.append(&self.rows, u, u + 1)?;
                if is_cur {
                    if let Some((slots, true_id)) = &self.current_patch {
                        out.indices[row_idx_base + (slots[u] - base_start)] = *true_id;
                    }
                }
                if is_vis {
                    if let Some((slots, true_id)) = &self.visited_patch {
                        out.indices[row_idx_base + (slots[u] - base_start)] = *true_id;
                    }
                }
            }
        }
        Ok(())
    }

    fn new_bytes(cache: &Option<Arc<Self>>) -> usize {
        use std::mem::size_of;
        let Some(new) = cache.as_ref().filter(|rows| rows.charge.is_none()) else {
            return 0;
        };
        size_of::<Self>()
            + new.map_index.heap_bytes()
            + 2 * size_of::<usize>()
            + new
                .current_patch
                .as_ref()
                .map_or(0, |(s, _)| s.capacity() * size_of::<usize>())
            + new
                .visited_patch
                .as_ref()
                .map_or(0, |(s, _)| s.capacity() * size_of::<usize>())
            + (new.rows.offsets.capacity()
                + new.rows.indices.capacity()
                + new.rows.weights.capacity())
                * 4
    }

    fn assign(cache: &mut Option<Arc<Self>>, charge: &mut Charge) {
        let bytes = Self::new_bytes(cache);
        if bytes != 0 {
            Arc::get_mut(cache.as_mut().unwrap()).unwrap().charge = Some(charge.split(bytes));
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct MapSpan {
    pub version: u64,
    pub first: u32,
    pub count: u32,
}

#[derive(Default)]
struct Refs<'a> {
    dynamic: HashMap<&'a str, u32, super::SymbolHasher>,
    map: Option<&'a MapIndex>,
    nodes: &'a [Entity],
    first: usize,
}

impl Refs<'_> {
    // Dynamic records omit the map section. Their positions on either side
    // of the gap must still match published rows, including appended bundles.
    fn row(&self, index: usize) -> u32 {
        (if index >= self.first {
            index + self.nodes.len()
        } else {
            index
        }) as u32
    }

    fn entity_ref<'a>(&'a self, records: &'a [Record<'a>], row: usize) -> Option<&'a Entity> {
        if row < self.first {
            records[row].as_entity()
        } else if let Some(node) = self.nodes.get(row - self.first) {
            Some(node)
        } else {
            records[row - self.nodes.len()].as_entity()
        }
    }

    fn target_type<'a>(&'a self, records: &'a [Record<'a>], row: usize) -> Option<&'a str> {
        if row < self.first {
            records[row].target_type()
        } else if let Some(node) = self.nodes.get(row - self.first) {
            node.get("target_type").and_then(Value::as_str)
        } else {
            records[row - self.nodes.len()].target_type()
        }
    }
}

// Keep transformed rows only, never the engine's snapshots or dynamic records.
// Weak identity survives address recycling and follows the engine version gate.
struct StaticRows<T> {
    source: Weak<T>,
    vocabulary: Arc<()>,
    rows: Rows,
    starts: Vec<usize>,
    charge: Option<Charge>,
}

impl<T> StaticRows<T> {
    fn prepare(
        source: Option<&Arc<T>>,
        previous: Option<&Arc<Self>>,
        vocabulary: &Vocabulary,
        entities: impl FnOnce(&T) -> &[Entity],
    ) -> Result<Option<Arc<Self>>, String> {
        let Some(source) = source else {
            return Ok(None);
        };
        let version = Arc::downgrade(source);
        if let Some(old) = previous.filter(|old| {
            old.source.ptr_eq(&version) && Arc::ptr_eq(&old.vocabulary, &vocabulary.identity)
        }) {
            return Ok(Some(old.clone()));
        }
        let mut rows = Rows::default();
        let mut starts = vec![0];
        for e in entities(source) {
            rows.entity(vocabulary, e)?;
            rows.effects(vocabulary, e)?;
            starts.push(rows.offsets.len() - 1);
        }
        Ok(Some(Arc::new(Self {
            source: version,
            vocabulary: vocabulary.identity.clone(),
            rows,
            starts,
            charge: None,
        })))
    }

    fn new_bytes(cache: &Option<Arc<Self>>) -> usize {
        use std::mem::size_of;
        let Some(new) = cache.as_ref().filter(|rows| rows.charge.is_none()) else {
            return 0;
        };
        size_of::<Self>()
            + (2 + new.starts.capacity()) * size_of::<usize>()
            + (new.rows.offsets.capacity()
                + new.rows.indices.capacity()
                + new.rows.weights.capacity())
                * 4
    }

    fn assign(cache: &mut Option<Arc<Self>>, charge: &mut Charge) {
        let bytes = Self::new_bytes(cache);
        if bytes != 0 {
            // Only an unpublished version can be uncharged.
            Arc::get_mut(cache.as_mut().unwrap()).unwrap().charge = Some(charge.split(bytes));
        }
    }

    fn span(&self, i: usize) -> (&Rows, usize, usize) {
        (&self.rows, self.starts[i], self.starts[i + 1])
    }
}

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

fn id<S: std::hash::BuildHasher>(ids: &HashMap<String, u32, S>, name: &str, what: &str) -> Result<u32, String> {
    ids.get(name)
        .copied()
        .ok_or_else(|| format!("Unknown training {what} {name}"))
}

fn resolve(refs: &Refs, name: &str) -> Result<u32, String> {
    refs.dynamic
        .get(name)
        .copied()
        .or_else(|| refs.map?.nodes.get(name).map(|&i| refs.first as u32 + i))
        .ok_or_else(|| format!("Unresolved public reference {name}"))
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
        self.edge(v, resolve(refs, src)?, resolve(refs, dst)?, kind, pos.unwrap_or(-1))
    }

    fn selection(&mut self, v: &Vocabulary, refs: &Refs, context: &Entity) -> Result<(), String> {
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
            let row = resolve(refs, name.as_str().ok_or("Invalid selected_ref")?)?;
            self.edge(v, start, row, "selected", pos as i32)?;
        }
        Ok(())
    }

    fn operand(
        &mut self,
        v: &Vocabulary,
        role: &str,
        scalar: bool,
        value: i32,
    ) -> Result<(), String> {
        self.operands.push([
            self.operations.len() as i32 - 1,
            id(&v.roles, role, "role")? as i32,
            scalar as i32,
            value,
        ]);
        Ok(())
    }

    fn optional_scalar_operand(&mut self, v: &Vocabulary, role: &str, value: i32) {
        if let Some(&role_id) = v.roles.get(role) {
            self.operands.push([
                self.operations.len() as i32 - 1,
                role_id as i32,
                1,
                value,
            ]);
        }
    }

    fn attachments(
        &mut self,
        v: &Vocabulary,
        refs: &Refs,
        records: &[Record],
        scratch: &Rows,
    ) -> Result<HashMap<(u32, u32), u32>, String> {
        let mut previews = HashMap::new();
        let start = self.count();
        for (src, rec) in records.iter().enumerate() {
            let Some(items) = rec.public_previews() else {
                continue;
            };
            for item in items {
                let row = self.count();
                let mut preview = item.as_object().ok_or("Invalid public preview")?.clone();
                preview.insert("entity_type".into(), Value::from("preview"));
                self.rows.entity(v, &preview)?;
                let src = refs.row(src);
                self.edge(v, src, row, "target_damage", -1)?;
                for name in item["target_refs"]
                    .as_array()
                    .ok_or("Missing preview targets")?
                {
                    let dst = resolve(&refs, name.as_str().ok_or("Invalid preview target")?)?;
                    if previews.insert((src, dst), row).is_some() {
                        return Err("Ambiguous source-target preview".into());
                    }
                    self.edge(v, row, dst, "preview_target", -1)?;
                }
            }
        }
        self.section(v, "previews", start)?;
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
        Ok(previews)
    }

    fn candidate(
        &mut self,
        v: &Vocabulary,
        refs: &Refs,
        entities: &[Record],
        previews: &HashMap<(u32, u32), u32>,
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
        let source = if let Some(s) = sources.first() {
            let row = resolve(refs, s)?;
            if verb == "PLAY_CARD"
                && refs.target_type(entities, row as usize) == Some("AnyEnemy")
                && targets.len() != 1
            {
                return Err("PLAY_CARD requires one enemy target".into());
            }
            if verb == "MOVE_TO_NODE" {
                let e = refs.entity_ref(entities, row as usize).ok_or("Missing map node entity")?;
                let room = e.get("content_id").and_then(Value::as_str).unwrap_or("Unknown");
                self.set_action_subtype(ActionSubtype::Room(
                    v.projection().category_id(v, "room_type", room),
                ));
                self.operand(v, "map_node", false, row as i32)?;
                for (role, field) in [("row", "floor"), ("col", "col")] {
                    let n = e
                        .get(field)
                        .and_then(Value::as_i64)
                        .and_then(|n| n.try_into().ok())
                        .ok_or_else(|| format!("Missing travel {field}"))?;
                    self.operand(v, role, true, n)?;
                }
            } else {
                if verb == "BUY_ITEM" {
                    let item = refs.entity_ref(entities, row as usize)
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
                self.operand(v, "source", false, row as i32)?;
            }
            Some(row)
        } else {
            None
        };
        for t in targets {
            let target = resolve(refs, t)?;
            self.operand(v, "target", false, target as i32)?;
        }
        // Candidate previews are a subset of the card's public previews.
        // RandomEnemy moves hits to the candidate; the original row retains it.
        if let Some(items) = &c.previews {
            let src = source.ok_or("Missing preview source")?;
            for p in items {
                for t in p["target_refs"]
                    .as_array()
                    .ok_or("Missing preview targets")?
                {
                    if c.target.as_ref().is_some_and(|target| t != target) {
                        return Err("Mismatched preview target".into());
                    }
                    let dst = resolve(refs, t.as_str().ok_or("Invalid preview target")?)?;
                    let row = previews
                        .get(&(src, dst))
                        .ok_or("Missing source-target preview")?;
                    self.operand(v, "target_preview", false, *row as i32)?;
                }
            }
        }
        match c.consequence {
            CandidateConsequence::None => {}
            CandidateConsequence::PlayCard(p) => {
                for (role, val) in [
                    ("actual_damage_to_target", Some(p.actual_damage_to_target)),
                    ("actual_hp_loss_to_target", Some(p.actual_hp_loss_to_target)),
                    ("kills_target", Some(p.kills_target)),
                    ("total_aoe_hp_loss", Some(p.total_aoe_hp_loss)),
                    ("kills_count", Some(p.kills_count)),
                    ("gained_block", Some(p.gained_block)),
                    ("net_energy_delta", p.net_energy_delta),
                    ("cards_drawn", p.cards_drawn),
                    ("player_hp_delta", Some(p.player_hp_delta)),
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
                    ("incoming_total_damage", Some(e.incoming_total_damage)),
                    ("incoming_unblocked_hp_loss", e.incoming_unblocked_hp_loss),
                    ("hp_after_end_turn", e.hp_after_end_turn),
                    ("lethal_if_end_turn", e.lethal_if_end_turn),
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
        self.action_subtypes.resize(self.operations.len() - 1, ActionSubtype::Other);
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
            CriticRow::Move { enemy, class, state } => {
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

#[derive(Clone, Copy)]
enum Record<'a> {
    Json(&'a Entity, Option<(&'a Rows, usize, usize)>),
    CombatCard(&'a TypedCombatCard, Option<(usize, usize)>),
    Typed(&'a TypedEntity),
    PileSummary(&'static str, usize, bool),
    RunMemory,
}

impl<'a> Record<'a> {
    fn as_entity(&self) -> Option<&'a Entity> {
        match *self {
            Record::Json(e, _) => Some(e),
            _ => None,
        }
    }

    fn target_type(&self) -> Option<&'a str> {
        match *self {
            Record::Json(e, _) => e.get("target_type").and_then(Value::as_str),
            Record::CombatCard(c, _) => Some(c.target_type),
            Record::Typed(_) | Record::PileSummary(..) | Record::RunMemory => None,
        }
    }

    fn public_previews(&self) -> Option<&'a [Value]> {
        match *self {
            Record::Json(e, _) => e.get("public_previews").and_then(Value::as_array).map(Vec::as_slice),
            Record::CombatCard(c, _) => c.previews.as_ref().and_then(Value::as_array).map(Vec::as_slice),
            Record::Typed(_) | Record::PileSummary(..) | Record::RunMemory => None,
        }
    }

    fn section_name(&self) -> Result<&'static str, String> {
        match *self {
            Record::Json(e, _) => section(e),
            Record::CombatCard(c, _) => Ok(c.zone),
            Record::Typed(e) => Ok(e.section_name()),
            Record::PileSummary(..) => Ok("piles"),
            Record::RunMemory => Ok("run_memory"),
        }
    }

    fn reference(&self) -> Option<&'a str> {
        match *self {
            Record::Json(e, _) => e.get("ref").and_then(Value::as_str),
            Record::CombatCard(c, _) => Some(c.reference.as_str()),
            Record::Typed(e) => e.reference(),
            Record::PileSummary(..) | Record::RunMemory => None,
        }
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

fn collect_pinned_refs<'a>(split: &'a TrainingObservation) -> HashSet<&'a str, super::SymbolHasher> {
    let mut pinned = HashSet::<&'a str, super::SymbolHasher>::default();
    for c in split.candidates.iter() {
        if let Some(s) = c.source.as_deref() {
            pinned.insert(s);
        }
        if let Some(t) = c.target.as_deref() {
            pinned.insert(t);
        }
        if let Some(previews) = &c.previews {
            for p in previews {
                if let Some(targets) = p.get("target_refs").and_then(Value::as_array) {
                    for t in targets {
                        if let Some(s) = t.as_str() {
                            pinned.insert(s);
                        }
                    }
                }
            }
        }
    }
    for r in &split.relations {
        pinned.insert(r.source.as_str());
        pinned.insert(r.target.as_str());
    }
    if let Some(selected) = split
        .selection
        .get("selected_refs")
        .and_then(Value::as_array)
    {
        for s in selected {
            if let Some(name) = s.as_str() {
                pinned.insert(name);
            }
        }
    }
    for e in &split.typed_entities {
        if let Some(owner) = e.owner_ref() {
            pinned.insert(owner);
        }
    }
    for e in &split.entities {
        if let Some(owner) = e.get("owner_ref").and_then(Value::as_str) {
            pinned.insert(owner);
        }
        if let Some(previews) = e.get("public_previews").and_then(Value::as_array) {
            for p in previews {
                if let Some(targets) = p.get("target_refs").and_then(Value::as_array) {
                    for t in targets {
                        if let Some(s) = t.as_str() {
                            pinned.insert(s);
                        }
                    }
                }
            }
        }
    }
    pinned
}

type RecordGroup<'a> = (&'static str, Vec<Record<'a>>);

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

// Keep first-seen section order and native order within each section.
fn grouped_records<'a>(
    split: &'a TrainingObservation,
    deck_rows: Option<&'a StaticRows<StaticDeck>>,
) -> Result<Vec<RecordGroup<'a>>, String> {
    let dynamic = &split.entities;
    let mut groups = Vec::<RecordGroup>::with_capacity(16);
    let mut slot = [u8::MAX; 26];
    fn push_rec<'a>(
        groups: &mut Vec<RecordGroup<'a>>,
        slot: &mut [u8; 26],
        entry: Record<'a>,
    ) -> Result<(), String> {
        let name = entry.section_name()?;
        let idx = section_index(name);
        let pos = slot[idx];
        if pos != u8::MAX {
            groups[pos as usize].1.push(entry);
        } else {
            slot[idx] = groups.len() as u8;
            let mut items = Vec::with_capacity(8);
            items.push(entry);
            groups.push((name, items));
        }
        Ok(())
    }
    if !split.typed_entities.is_empty() {
        let typed = &split.typed_entities;
        for i in 0..=typed.len() {
            if i == split.deck_insert_pos {
                if let Some(deck) = &split.deck {
                    for (index, e) in deck.entities_maps.iter().enumerate() {
                        push_rec(
                            &mut groups,
                            &mut slot,
                            Record::Json(e, deck_rows.map(|rows| rows.span(index))),
                        )?;
                    }
                }
            }
            if i == split.combat_insert_pos && !split.combat_piles.summaries.is_empty() {
                let mut card_cursor = 0usize;
                for &(zone, count, ordered) in &split.combat_piles.summaries {
                    for card in &split.combat_piles.cards[card_cursor..card_cursor + count] {
                        push_rec(&mut groups, &mut slot, Record::CombatCard(card, None))?;
                    }
                    card_cursor += count;
                    push_rec(&mut groups, &mut slot, Record::PileSummary(zone, count, ordered))?;
                }
            }
            if i == split.map_insert_pos {
                if split.map.as_ref().is_some_and(|m| !m.is_empty()) {
                    slot[section_index("map_nodes")] = groups.len() as u8;
                    groups.push(("map_nodes", Vec::new()));
                }
                for item in dynamic {
                    push_rec(&mut groups, &mut slot, Record::Json(item, None))?;
                }
            }
            if let Some(item) = typed.get(i) {
                push_rec(&mut groups, &mut slot, Record::Typed(item))?;
            }
        }
        return Ok(groups);
    }
    for i in 0..=dynamic.len() {
        if i == split.deck_insert_pos {
            if let Some(deck) = &split.deck {
                for (index, e) in deck.entities_maps.iter().enumerate() {
                    push_rec(&mut groups, &mut slot, Record::Json(e, deck_rows.map(|rows| rows.span(index))))?;
                }
            }
        }
        if i == split.combat_insert_pos && !split.combat_piles.summaries.is_empty() {
            let mut card_cursor = 0usize;
            for &(zone, count, ordered) in &split.combat_piles.summaries {
                for card in &split.combat_piles.cards[card_cursor..card_cursor + count] {
                    push_rec(&mut groups, &mut slot, Record::CombatCard(card, None))?;
                }
                card_cursor += count;
                push_rec(&mut groups, &mut slot, Record::PileSummary(zone, count, ordered))?;
            }
        }
        if i == split.map_insert_pos && split.map.as_ref().is_some_and(|m| !m.is_empty()) {
            slot[section_index("map_nodes")] = groups.len() as u8;
            groups.push(("map_nodes", Vec::new()));
        }
        if let Some(item) = dynamic.get(i) {
            push_rec(&mut groups, &mut slot, Record::Json(item, None))?;
        }
    }
    Ok(groups)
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
        let start = out.count();
        if name == "map_nodes" {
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
            let mut slots: Vec<FoldedSlot<'_>> = Vec::with_capacity(items.len());
            let mut groups: Vec<(u64, usize)> = Vec::with_capacity(items.len());
            for rec in items {
                let is_pinned = matches!(rec, Record::PileSummary(..))
                    || rec.reference().is_some_and(|r| pinned_refs.contains(r))
                    || rec.public_previews().is_some_and(|p| !p.is_empty())
                    || rec.as_entity().is_some_and(|e| {
                        e.get("owner_ref")
                            .and_then(Value::as_str)
                            .is_some_and(|o| o != "player")
                    })
                    || matches!(rec, Record::CombatCard(c, _) if c.position.is_some());
                if is_pinned {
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
                        let h = rows_span_hash(&scratch, s, end);
                        (CardSpan::Scratch(s, end), h, true)
                    }
                    Record::CombatCard(c, _) => {
                        let s = scratch.offsets.len() - 1;
                        scratch.combat_card(v, c)?;
                        scratch.combat_card_effects(v, c)?;
                        let end = scratch.offsets.len() - 1;
                        let h = rows_span_hash(&scratch, s, end);
                        (CardSpan::Scratch(s, end), h, true)
                    }
                    Record::Typed(e) => {
                        let s = scratch.offsets.len() - 1;
                        scratch.encode_typed_entity(v, e)?;
                        scratch.encode_typed_entity_effects(v, e)?;
                        let end = scratch.offsets.len() - 1;
                        let h = rows_span_hash(&scratch, s, end);
                        (CardSpan::Scratch(s, end), h, true)
                    }
                    Record::PileSummary(..) | Record::RunMemory => unreachable!(),
                };
                let (cur_rows, cur_s, cur_end) = match span {
                    CardSpan::Cached(r, s, e) => (r, s, e),
                    CardSpan::Scratch(s, e) => (&scratch, s, e),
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
                        CardSpan::Scratch(s, e) => (&scratch, s, e),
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
                let row = out.count();
                match slot {
                    FoldedSlot::Pinned(rec) => {
                        match rec {
                            Record::Json(e, cached) => {
                                if let Some(key) = e.get("ref").and_then(Value::as_str) {
                                    if refs.dynamic.insert(key, row).is_some()
                                        || refs.map.is_some_and(|m| m.nodes.contains_key(key))
                                    {
                                        return Err(format!("Duplicate public reference {key}"));
                                    }
                                }
                                if let Some((rows, s, _)) = cached {
                                    out.rows.append(rows, s, s + 1)?;
                                } else {
                                    out.rows.entity(v, e)?;
                                }
                                out.rows.append_count_to_last(v, 1)?;
                            }
                            Record::CombatCard(c, _) => {
                                let key = c.reference.as_str();
                                if refs.dynamic.insert(key, row).is_some()
                                    || refs.map.is_some_and(|m| m.nodes.contains_key(key))
                                {
                                    return Err(format!("Duplicate public reference {key}"));
                                }
                                out.rows.combat_card(v, c)?;
                                out.rows.append_count_to_last(v, 1)?;
                            }
                            Record::Typed(e) => {
                                if let Some(key) = e.reference() {
                                    if refs.dynamic.insert(key, row).is_some()
                                        || refs.map.is_some_and(|m| m.nodes.contains_key(key))
                                    {
                                        return Err(format!("Duplicate public reference {key}"));
                                    }
                                }
                                out.rows.encode_typed_entity(v, e)?;
                                out.rows.append_count_to_last(v, 1)?;
                            }
                            Record::RunMemory => unreachable!(),
                            Record::PileSummary(zone, count, ordered) => {
                                out.rows.pile_summary(v, zone, count, ordered)?;
                            }
                        }
                        records.push(rec);
                    }
                    FoldedSlot::Group {
                        rec,
                        span,
                        count,
                        extra_refs,
                    } => {
                        if let Some(key) = rec.reference() {
                            if refs.dynamic.insert(key, row).is_some()
                                || refs.map.is_some_and(|m| m.nodes.contains_key(key))
                            {
                                return Err(format!("Duplicate public reference {key}"));
                            }
                        }
                        for key in extra_refs {
                            if refs.dynamic.insert(key, row).is_some()
                                || refs.map.is_some_and(|m| m.nodes.contains_key(key))
                            {
                                return Err(format!("Duplicate public reference {key}"));
                            }
                        }
                        let rec = match (rec, span) {
                            (Record::CombatCard(c, _), CardSpan::Scratch(s, end)) => {
                                out.rows.append(&scratch, s, s + 1)?;
                                Record::CombatCard(c, Some((s + 1, end)))
                            }
                            (r, CardSpan::Cached(rows, s, _)) => {
                                out.rows.append(rows, s, s + 1)?;
                                r
                            }
                            (r, CardSpan::Scratch(s, _)) => {
                                out.rows.append(&scratch, s, s + 1)?;
                                r
                            }
                        };
                        out.rows.append_count_to_last(v, count)?;
                        records.push(rec);
                    }
                }
            }
        } else {
            for rec in items {
                let row = out.count();
                match rec {
                    Record::Json(e, cached) => {
                        if let Some(key) = e.get("ref").and_then(Value::as_str) {
                            if refs.dynamic.insert(key, row).is_some()
                                || refs.map.is_some_and(|m| m.nodes.contains_key(key))
                            {
                                return Err(format!("Duplicate public reference {key}"));
                            }
                        }
                        if let Some((rows, start, _)) = cached {
                            out.rows.append(rows, start, start + 1)?;
                        } else {
                            out.rows.entity(v, e)?;
                        }
                    }
                    Record::CombatCard(c, _) => {
                        let key = c.reference.as_str();
                        if refs.dynamic.insert(key, row).is_some()
                            || refs.map.is_some_and(|m| m.nodes.contains_key(key))
                        {
                            return Err(format!("Duplicate public reference {key}"));
                        }
                        out.rows.combat_card(v, c)?;
                    }
                    Record::Typed(e) => {
                        if let Some(key) = e.reference() {
                            if refs.dynamic.insert(key, row).is_some()
                                || refs.map.is_some_and(|m| m.nodes.contains_key(key))
                            {
                                return Err(format!("Duplicate public reference {key}"));
                            }
                        }
                        out.rows.encode_typed_entity(v, e)?;
                    }
                    Record::RunMemory => unreachable!(),
                    Record::PileSummary(zone, count, ordered) => {
                        out.rows.pile_summary(v, zone, count, ordered)?;
                    }
                }
                records.push(rec);
            }
        }
        out.section(v, name, start)?;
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
    let player = resolve(&refs, "player")?;
    let start = out.count();
    let base = records.len();
    for i in 0..=base {
        if i == refs.first {
            if let Some(cur) = split.map.as_ref().and_then(|m| m.current_idx) {
                out.edge(v, player, i as u32 + cur as u32, "map_origin", -1)?;
            }
        }
        if i == base {
            break;
        }
        let row = refs.row(i);
        if let Record::Typed(e) = records[i] {
            if let Some((owner, relation)) = e.owner_relation() {
                let pos = match e {
                    crate::sim::typed::TypedEntity::PreviousIntent(pi) => {
                        pi.position.map_or(-1, |p| p as i32)
                    }
                    _ => -1,
                };
                out.edge(v, resolve(&refs, owner)?, row as u32, relation, pos)?;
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
                    e.get("position").and_then(Value::as_i64).map_or(-1, |p| p as i32)
                } else {
                    -1
                };
                out.edge(v, resolve(&refs, owner)?, row as u32, relation, pos)?;
            }
        } else if kind == "summon" {
            out.edge(v, player, row as u32, "pet", -1)?;
        }
        if kind == "bundle" {
            for (pos, card) in e["cards"]
                .as_array()
                .ok_or("Missing bundle cards")?
                .iter()
                .enumerate()
            {
                let face = card.as_object().ok_or("Invalid bundle card")?;
                out.edge(v, row as u32, out.count(), "bundle_card", pos as i32)?;
                out.rows.entity(v, face)?;
                records.push(Record::Json(face, None));
            }
        }
    }
    out.section(v, "bundle_cards", start)?;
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
    let previews = out.attachments(v, &refs, &records, &scratch)?;
    for (i, c) in candidates.iter().enumerate() {
        out.candidate(v, &refs, &records, &previews, c)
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
    let src_row = resolve(refs, src_ref).map_err(|err| format!("Candidate {i}: {err}"))?;
    let src_entity = refs
        .entity_ref(records, src_row as usize)
        .ok_or_else(|| format!("Candidate {i}: Missing source entity for {src_ref}"))?;
    let src_type = src_entity
        .get("entity_type")
        .and_then(Value::as_str)
        .unwrap_or("");

    let tgt_info = match cand.target.as_deref() {
        Some(tgt_ref) => {
            let tgt_row =
                resolve(refs, tgt_ref).map_err(|err| format!("Candidate {i}: {err}"))?;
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
                return Err(format!("Candidate {i}: DISCARD_POTION does not accept a target"));
            }
        }
        "MOVE_TO_NODE" => {
            if src_type != "map_node" {
                return Err(format!(
                    "Candidate {i}: MOVE_TO_NODE source {src_ref} must have entity_type 'map_node', got '{src_type}'"
                ));
            }
            if tgt_info.is_some() {
                return Err(format!("Candidate {i}: MOVE_TO_NODE does not accept a target"));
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
                CandidateConsequence::PlayCard(
                    crate::sim::training_actions::PlayCardConsequence {
                        actual_damage_to_target: dmg,
                        actual_hp_loss_to_target: 0,
                        kills_target: 0,
                        total_aoe_hp_loss: 0,
                        kills_count: 0,
                        gained_block: 0,
                        net_energy_delta: None,
                        cards_drawn: None,
                        player_hp_delta: 0,
                    },
                )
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

    // Parse relations strictly into (src, dst, role, pos) tuples.
    let mut parsed_relations: Vec<(&str, &str, &str, Option<i32>)> = Vec::new();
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
    let mut groups: Vec<(&'static str, Vec<&Entity>)> = Vec::with_capacity(16);
    let mut slot = [u8::MAX; 26];
    let mut all_entities: Vec<&Entity> = Vec::new();

    fn add_entity_to_groups<'a>(
        groups: &mut Vec<(&'static str, Vec<&'a Entity>)>,
        slot: &mut [u8; 26],
        all: &mut Vec<&'a Entity>,
        e: &'a Entity,
        expected_section: Option<&str>,
    ) -> Result<(), String> {
        let name = section(e)?;
        if let Some(expected) = expected_section {
            if name != expected {
                return Err(format!(
                    "Entity in '{expected}' collection resolved to section '{name}'"
                ));
            }
        }
        let idx = section_index(name);
        let pos = slot[idx];
        if pos != u8::MAX {
            groups[pos as usize].1.push(e);
        } else {
            slot[idx] = groups.len() as u8;
            let mut items = Vec::with_capacity(8);
            items.push(e);
            groups.push((name, items));
        }
        all.push(e);
        Ok(())
    }

    if let Some(val) = obj.get("entities") {
        if !val.is_null() {
            let arr = val
                .as_array()
                .ok_or("Public state 'entities' must be a JSON array")?;
            for (idx, ent) in arr.iter().enumerate() {
                let map = ent
                    .as_object()
                    .ok_or_else(|| format!("entities[{idx}] must be a JSON object"))?;
                add_entity_to_groups(&mut groups, &mut slot, &mut all_entities, map, None)?;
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
                add_entity_to_groups(&mut groups, &mut slot, &mut all_entities, map, Some("deck"))?;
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
                    add_entity_to_groups(&mut groups, &mut slot, &mut all_entities, map, None)?;
                }
            }
        }
    }

    // Collect pinned refs for count folding (matching collect_pinned_refs).
    let policy = v.scene_policy();
    let mut pinned_refs = HashSet::<&str, super::SymbolHasher>::default();
    if !policy.count_fold_sections.is_empty() {
        for (c, _) in &candidates {
            if let Some(s) = c.source.as_deref() {
                pinned_refs.insert(s);
            }
            if let Some(t) = c.target.as_deref() {
                pinned_refs.insert(t);
            }
            if let Some(previews) = &c.previews {
                for p in previews {
                    if let Some(targets) = p.get("target_refs").and_then(Value::as_array) {
                        for t in targets {
                            if let Some(s) = t.as_str() {
                                pinned_refs.insert(s);
                            }
                        }
                    }
                }
            }
        }
        for &(src, dst, _, _) in &parsed_relations {
            pinned_refs.insert(src);
            pinned_refs.insert(dst);
        }
        if let Some(selected) = selection_obj
            .and_then(|s| s.get("selected_refs"))
            .and_then(Value::as_array)
        {
            for s in selected {
                if let Some(name) = s.as_str() {
                    pinned_refs.insert(name);
                }
            }
        }
        for e in &all_entities {
            if let Some(owner) = e.get("owner_ref").and_then(Value::as_str) {
                pinned_refs.insert(owner);
            }
            if let Some(previews) = e.get("public_previews").and_then(Value::as_array) {
                for p in previews {
                    if let Some(targets) = p.get("target_refs").and_then(Value::as_array) {
                        for t in targets {
                            if let Some(s) = t.as_str() {
                                pinned_refs.insert(s);
                            }
                        }
                    }
                }
            }
        }
    }

    let progress = obj.get("progress").and_then(Value::as_object);
    let in_combat = obj
        .get("in_combat")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let mut refs = Refs::default();
    let mut records: Vec<Record<'_>> = Vec::with_capacity(all_entities.len() + 1);
    let mut scratch = Rows::default();
    let mut saw_player = false;

    for (name, items) in groups {
        if name == "run_memory" {
            out.run_memory(v, items.into_iter().map(|e| Record::Json(e, None)), &mut records)?;
            continue;
        }
        let start = out.count();
        let fold_section = !policy.count_fold_sections.is_empty()
            && v.sections
                .get(name)
                .is_some_and(|sec_id| policy.count_fold_sections.contains(sec_id));
        if fold_section {
            enum FoldedJson<'a> {
                Pinned(&'a Entity),
                Group {
                    entity: &'a Entity,
                    start: usize,
                    end: usize,
                    count: usize,
                    extra_refs: Vec<&'a str>,
                },
            }
            let mut slots: Vec<FoldedJson<'_>> = Vec::with_capacity(items.len());
            let mut buckets: Vec<(u64, usize)> = Vec::with_capacity(items.len());
            for &e in &items {
                let is_pinned = e
                    .get("ref")
                    .and_then(Value::as_str)
                    .is_some_and(|r| pinned_refs.contains(r))
                    || e.get("public_previews")
                        .and_then(Value::as_array)
                        .is_some_and(|p| !p.is_empty())
                    || e.get("owner_ref")
                        .and_then(Value::as_str)
                        .is_some_and(|o| o != "player")
                    || e.get("position").is_some_and(|p| !p.is_null());
                if is_pinned {
                    slots.push(FoldedJson::Pinned(e));
                    continue;
                }
                let s = scratch.offsets.len() - 1;
                scratch.entity(v, e)?;
                scratch.effects(v, e)?;
                let end = scratch.offsets.len() - 1;
                let h = rows_span_hash(&scratch, s, end);
                let matched = buckets.iter().find_map(|&(gh, slot_idx)| {
                    if gh != h {
                        return None;
                    }
                    let FoldedJson::Group {
                        start: gs,
                        end: ge,
                        ..
                    } = slots[slot_idx]
                    else {
                        return None;
                    };
                    rows_span_eq(&scratch, s, end, &scratch, gs, ge).then_some(slot_idx)
                });
                if let Some(slot_idx) = matched {
                    scratch.truncate_rows(s);
                    if let FoldedJson::Group {
                        count, extra_refs, ..
                    } = &mut slots[slot_idx]
                    {
                        *count += 1;
                        if let Some(key) = e.get("ref").and_then(Value::as_str) {
                            extra_refs.push(key);
                        }
                    }
                } else {
                    let slot_idx = slots.len();
                    buckets.push((h, slot_idx));
                    slots.push(FoldedJson::Group {
                        entity: e,
                        start: s,
                        end,
                        count: 1,
                        extra_refs: Vec::new(),
                    });
                }
            }
            for item in slots {
                let row = out.count();
                match item {
                    FoldedJson::Pinned(e) => {
                        if let Some(key) = e.get("ref").and_then(Value::as_str) {
                            if refs.dynamic.insert(key, row).is_some() {
                                return Err(format!("Duplicate public reference {key}"));
                            }
                        }
                        out.rows.entity(v, e)?;
                        out.rows.append_count_to_last(v, 1)?;
                        records.push(Record::Json(e, None));
                    }
                    FoldedJson::Group {
                        entity: e,
                        start: s,
                        count,
                        extra_refs,
                        ..
                    } => {
                        if let Some(key) = e.get("ref").and_then(Value::as_str) {
                            if refs.dynamic.insert(key, row).is_some() {
                                return Err(format!("Duplicate public reference {key}"));
                            }
                        }
                        for key in extra_refs {
                            if refs.dynamic.insert(key, row).is_some() {
                                return Err(format!("Duplicate public reference {key}"));
                            }
                        }
                        out.rows.append(&scratch, s, s + 1)?;
                        out.rows.append_count_to_last(v, count)?;
                        records.push(Record::Json(e, None));
                    }
                }
            }
        } else {
            for e in &items {
                let row = out.count();
                if let Some(key) = e.get("ref").and_then(Value::as_str) {
                    if refs.dynamic.insert(key, row).is_some() {
                        return Err(format!("Duplicate public reference {key}"));
                    }
                }
                out.rows.entity(v, e)?;
                records.push(Record::Json(e, None));
            }
        }
        out.section(v, name, start)?;
        if name == "player" {
            saw_player = true;
            let player = items[0];
            out.ascension = number(player, "ascension").unwrap_or(0);
            out.act = number(player, "act")
                .or_else(|_| {
                    progress
                        .ok_or_else(|| "Expected unsigned act".to_string())
                        .and_then(|p| number(p, "act"))
                })?;
            out.floor = number(player, "floor")
                .or_else(|_| {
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

    let player_row = resolve(&refs, "player")?;
    let mut explicit_pet_rows = HashSet::new();
    for &(src, dst, role, _) in &parsed_relations {
        if role == "pet" && src == "player" {
            if let Ok(r) = resolve(&refs, dst) {
                explicit_pet_rows.insert(r);
            }
        }
    }

    let bundle_start = out.count();
    let base = records.len();
    for i in 0..base {
        let row = refs.row(i);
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
                    e.get("position").and_then(Value::as_i64).map_or(-1, |p| p as i32)
                } else {
                    -1
                };
                out.edge(v, resolve(&refs, owner)?, row, relation, pos)?;
            }
        } else if kind == "summon" && !explicit_pet_rows.contains(&row) {
            out.edge(v, player_row, row, "pet", -1)?;
        }
        if kind == "bundle" {
            for (pos, card) in e["cards"]
                .as_array()
                .ok_or("Missing bundle cards")?
                .iter()
                .enumerate()
            {
                let face = card.as_object().ok_or("Invalid bundle card")?;
                out.edge(v, row, out.count(), "bundle_card", pos as i32)?;
                out.rows.entity(v, face)?;
                records.push(Record::Json(face, None));
            }
        }
    }
    out.section(v, "bundle_cards", bundle_start)?;

    for (src, dst, role, pos) in parsed_relations {
        out.relation(v, &refs, src, dst, role, pos)?;
    }

    if let Some(context) = selection_obj {
        out.selection(v, &refs, context)?;
    }

    let previews = out.attachments(v, &refs, &records, &scratch)?;
    for (i, (cand, coord)) in candidates.iter().enumerate() {
        out.candidate(v, &refs, &records, &previews, cand)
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

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use serde_json::json;

    pub(in crate::training) fn vocab() -> Vocabulary {
        fn table(keys: &[&str]) -> HashMap<String, u32, crate::training::SymbolHasher> {
            keys.iter()
                .enumerate()
                .map(|(i, k)| (k.to_string(), i as u32 + 1))
                .collect()
        }
        Vocabulary {
            ids: table(&[
                "kind:player",
                "kind:enemy",
                "kind:card",
                "kind:preview",
                "kind:selection",
                "num:damage",
                "def:CARD.A",
                "kind:map_node",
            ])
            .into_iter()
            .collect(),
            transforms: [("damage".into(), "linear".into())].into_iter().collect(),
            verbs: table(&[
                "PLAY_CARD",
                "FINISH_SELECTION",
                "CANCEL",
                "SELECT_ONE",
                "MOVE_TO_NODE",
            ]),
            sections: table(&[
                "player",
                "enemies",
                "hand",
                "previews",
                "selection",
                "map_nodes",
            ]),
            relations: table(&[
                "target_damage",
                "preview_target",
                "selected",
                "map_origin",
                "map_child",
            ]),
            roles: table(&[
                "source",
                "target",
                "target_preview",
                "map_node",
                "row",
                "col",
            ]),
            moves: table(&["STUNNED"]),
            scene_policy: crate::training::scene::ScenePolicyJson {
                version: 1,
                ..Default::default()
            },
            ..Default::default()
        }
    }

    pub(in crate::training) fn test_candidate(c: &Value) -> Candidate {
        Candidate {
            verb: c["verb"].as_str().unwrap().into(),
            slot: String::new(),
            source: c["source_refs"][0].as_str().map(str::to_owned),
            target: c["target_refs"][0].as_str().map(str::to_owned),
            previews: c["public_previews"].as_array().cloned(),
            hits: c.get("hits").cloned(),
            consequence: CandidateConsequence::None,
        }
    }

    pub(in crate::training) fn split(entities: Value, candidates: Value) -> TrainingObservation {
        let mut records = vec![
            json!({"entity_type":"player","ref":"player","act":1,"floor":2})
                .as_object()
                .unwrap()
                .clone(),
        ];
        records.extend(
            entities
                .as_array()
                .unwrap()
                .iter()
                .map(|e| e.as_object().unwrap().clone()),
        );
        TrainingObservation {
            entities: records,
            candidates: Arc::new(
                candidates
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(test_candidate)
                    .collect(),
            ),
            deck_insert_pos: 1,
            map_insert_pos: 1,
            ..Default::default()
        }
    }

    #[test]
    fn target_preview_follows_operands_not_candidate_order() {
        let v = vocab();
        let a = json!({"target_refs":["a"],"damage":6});
        let b = json!({"target_refs":["b"],"damage":9});
        let mut s = split(
            json!([
                {"entity_type":"enemy","ref":"a"},{"entity_type":"enemy","ref":"b"},
                {"entity_type":"card","zone":"hand","ref":"card:0","target_type":"AnyEnemy","public_previews":[a,b]}
            ]),
            json!([
                {"verb":"PLAY_CARD","source_refs":["card:0"],"target_refs":["b"],"public_previews":[b]},
                {"verb":"PLAY_CARD","source_refs":["card:0"],"target_refs":["a"],"public_previews":[a]}
            ]),
        );
        let out = encode(&s, &v).unwrap();
        assert_eq!(
            out.operands,
            [
                [0, 1, 0, 3],
                [0, 2, 0, 2],
                [0, 3, 0, 5],
                [1, 1, 0, 3],
                [1, 2, 0, 1],
                [1, 3, 0, 4]
            ]
        );
        assert_eq!(out.rows.weights[out.rows.offsets[6] as usize - 1], 9.);
        assert_eq!(out.rows.weights[out.rows.offsets[5] as usize - 1], 6.);
        Arc::make_mut(&mut s.candidates)[0].target = None;
        assert!(encode(&s, &v).is_err());
        Arc::make_mut(&mut s.candidates)[0].verb = "UNKNOWN".into();
        assert!(encode(&s, &v).err().unwrap().contains("UNKNOWN"));
    }

    #[test]
    fn selection_entity_keeps_bounds_controls_and_ordered_edges() {
        let mut v = vocab();
        for field in ["min_total", "max_total", "selected_count"] {
            v.transforms.insert(field.into(), "linear".into());
        }
        v.categories
            .extend(["can_cancel".into(), "can_finish".into()]);
        for (i, name) in [
            "state:min_total:zero",
            "num:max_total",
            "num:selected_count",
            "cat:can_cancel:true",
            "cat:can_finish:true",
            "state:selected_count:zero",
        ]
        .iter()
        .enumerate()
        {
            v.ids.insert((*name).into(), i as u32 + 9);
        }
        let mut s = split(
            json!([
                {"entity_type":"card","zone":"hand","ref":"a"},{"entity_type":"card","zone":"hand","ref":"b"}
            ]),
            json!([
                {"verb":"FINISH_SELECTION","source_refs":[],"target_refs":[]},
                {"verb":"CANCEL","source_refs":[],"target_refs":[]}
            ]),
        );
        s.selection = json!({"min_total":0,"max_total":2,"can_cancel":true,"can_finish":true,"selected_refs":["b","a"],"selected_count":2});
        let out = encode(&s, &v).unwrap();
        assert_eq!(out.sections.last(), Some(&[5, 1]));
        let terms = out
            .rows
            .indices
            .iter()
            .copied()
            .zip(out.rows.weights.iter().copied())
            .skip(out.rows.offsets[3] as usize)
            .collect::<Vec<_>>();
        for term in [(5, 1.), (9, 1.), (10, 2.), (11, 2.), (12, 1.), (13, 1.)] {
            assert!(terms.contains(&term));
        }
        assert_eq!(out.edges, [[3, 2, 3, 0], [3, 1, 3, 1]]);
        assert_eq!(out.operations, [2, 3]);
        s.selection["selected_count"] = json!(0);
        assert!(encode(&s, &v).is_err());
        s.selection["selected_refs"] = json!([]);
        let empty = encode(&s, &v).unwrap();
        assert!(empty.rows.indices.contains(&14));
        assert!(empty.edges.is_empty());
    }

    #[test]
    fn critic_columns_keep_real_levels_sparse_enemy_rows_and_unknown_definitions() {
        let mut v = vocab();
        v.moves.insert("MOVE:TEST.NEXT".into(), 0);
        v.ids.insert("def:ENCOUNTER.FIGHT".into(), 9);
        let mut observed = split(
            json!([{"entity_type":"enemy","ref":"a"}, {"entity_type":"enemy","ref":"b"}]),
            json!([{"verb":"CANCEL","source_refs":[],"target_refs":[]}]),
        );
        observed.future = Arc::new(vec![
            CriticRow::Normal("FIGHT"),
            CriticRow::Elite("UNKNOWN"),
        ]);
        observed.critic = vec![
            CriticRow::Draw {
                card: "A",
                level: 0,
                next_turn: true,
            },
            CriticRow::Draw {
                card: "UNKNOWN",
                level: 2,
                next_turn: true,
            },
            CriticRow::Draw {
                card: "A",
                level: 1,
                next_turn: false,
            },
            CriticRow::Move {
                enemy: 0,
                class: "Test",
                state: "UNKNOWN",
            },
            CriticRow::Move {
                enemy: 1,
                class: "Test",
                state: "NEXT",
            },
        ];
        assert_eq!(
            encode(&observed, &v).unwrap().critic,
            [
                [0, 7, 0, 1],
                [0, 0, 2, 1],
                [0, 7, 1, 0],
                [1, 9, 0, 0],
                [2, 0, 0, 0],
                [3, 1, 0, 0]
            ]
        );
        observed.entities.pop();
        assert!(encode(&observed, &v).err().unwrap().contains("enemy row"));
        observed.critic = vec![CriticRow::EmptyDraw];
        assert_eq!(
            encode(&observed, &v).unwrap().critic,
            [[1, 9, 0, 0], [2, 0, 0, 0], [5, 0, 0, 0]]
        );
        observed.critic.clear();
        assert_eq!(
            encode(&observed, &v).unwrap().critic,
            [[1, 9, 0, 0], [2, 0, 0, 0]]
        );
    }

    #[test]
    fn map_origin_and_legal_coordinates_come_from_the_borrowed_snapshot() {
        use crate::sim::engine::StaticMap;
        use std::sync::Arc;
        use sts2_core::runstate::RoomType;
        let v = vocab();
        let mut s = split(
            json!([]),
            json!([{"verb":"MOVE_TO_NODE","source_refs":["b"],"target_refs":[]}]),
        );
        let map = |unique_id| {
            StaticMap::from_test_nodes(
                unique_id,
                1,
                vec![
                    json!({"entity_type":"map_node","ref":"a","current":true,"visited":true,"col":1,"floor":2}),
                    json!({"entity_type":"map_node","ref":"b","current":false,"visited":false,"col":4,"floor":3}),
                ]
                .into_iter()
                .map(|e| e.as_object().unwrap().clone())
                .collect(),
                vec![("a".into(), "b".into(), "map_edge".into())],
                None,
                Arc::new(vec![false, true]),
                (1, 0, 0, 0),
            )
        };
        s.map = Some(map(5));
        s.critic = vec![CriticRow::Room {
            action: 0,
            kind: RoomType::Shop,
            event: None,
        }];
        let old = encode(&s, &v).unwrap();
        assert_eq!(old.critic, [[4, 1, 4, 0]]);
        assert_eq!(old.edges, [[0, 1, 4, -1], [1, 2, 5, -1]]);
        assert_eq!(old.operands, [[0, 4, 0, 2], [0, 5, 1, 3], [0, 6, 1, 4]]);
        s.entities.push(
            json!({"entity_type":"enemy","ref":"e"})
                .as_object()
                .unwrap()
                .clone(),
        );
        s.map_insert_pos = 2;
        let moved = encode_after(&s, &v, Some(&old)).unwrap();
        assert!(Arc::ptr_eq(
            old.map.as_ref().unwrap(),
            moved.map.as_ref().unwrap()
        ));
        assert_eq!(moved.edges, [[0, 2, 4, -1], [2, 3, 5, -1]]);
        assert_eq!(moved.operands[0], [0, 4, 0, 3]);
        // The global action operand moved, but its local map row did not.
        assert_eq!(moved.critic, old.critic);
        // Moving to node "b" on the same ActMapTopology reuses StaticMapBase without rebuilding.
        let same_topo_next = Arc::new(StaticMap {
            unique_id: 6,
            topology: Arc::clone(&s.map.as_ref().unwrap().topology),
            current_idx: Some(1),
            visited: vec![true, true],
            summary: None,
            reachable: Arc::new(vec![false, false]),
            macro_summary: (0, 0, 0, 0),
        });
        s.map = Some(same_topo_next);
        let new = encode_after(&s, &v, Some(&moved)).unwrap();
        assert!(Arc::ptr_eq(
            new.map.as_ref().unwrap(),
            moved.map.as_ref().unwrap()
        ));
        assert_eq!(new.edges[0], [0, 3, 4, -1]);
        let span = old.map_span.unwrap();
        assert_eq!(span.version, 5);
        assert_eq!(
            span.first + old.map.as_ref().unwrap().map_index.nodes["b"],
            2
        );
        assert_ne!(new.map_span.unwrap().version, span.version);
        s.critic = vec![CriticRow::Room {
            action: 1,
            kind: RoomType::Event,
            event: None,
        }];
        assert!(encode(&s, &v)
            .err()
            .unwrap()
            .contains("legal public map node"));
    }

    #[test]
    fn deck_recipes_reuse_only_the_same_vocabulary_and_snapshot() {
        let vocabulary = |id| {
            let mut v = vocab();
            v.ids.insert("def:CARD.A".into(), id);
            v.ids.insert("effect:operation:damage".into(), 30);
            v.sections.insert("deck".into(), 20);
            v.sections.insert("effects".into(), 21);
            v.relations.insert("effect".into(), 22);
            v.effects.insert(
                "CARD.A".into(),
                vec![[("operation".into(), "damage".into())].into()],
            );
            v
        };
        let deck = |damage| {
            Arc::new(StaticDeck {
            entities_maps:vec![json!({"entity_type":"card","ref":"d","zone":"deck","content_id":"CARD.A","damage":damage}).as_object().unwrap().clone()],
        })
        };
        let v = vocabulary(40);
        let mut s = split(
            json!([{"entity_type":"card","ref":"h","zone":"hand","damage":9}]),
            json!([{"verb":"PLAY_CARD","source_refs":["h"],"target_refs":[]}]),
        );
        s.deck = Some(deck(7));
        let old = encode(&s, &v).unwrap();
        s.entities[1]["damage"] = json!(14);
        let next = encode_after(&s, &v, Some(&old)).unwrap();
        assert!(Arc::ptr_eq(
            next.deck.as_ref().unwrap(),
            old.deck.as_ref().unwrap()
        ));
        assert_eq!(next.rows.offsets, [0, 1, 4, 6, 7]);
        assert_eq!(next.rows.indices, [1, 3, 40, 6, 3, 6, 30]);
        assert_eq!(next.rows.weights, [1., 1., 1., 7., 1., 14., 1.]);
        assert_eq!(next.edges, [[1, 3, 22, 0]]);
        let changed = encode_after(&s, &vocabulary(45), Some(&next)).unwrap();
        assert_eq!(changed.rows.indices[2], 45);
        s.deck = Some(deck(11));
        let updated = encode_after(&s, &v, Some(&next)).unwrap();
        assert_eq!(updated.rows.weights[3], 11.);
        assert_eq!(old.rows.weights, [1., 1., 1., 7., 1., 9., 1.]);
        assert!(old.deck.as_ref().unwrap().source.upgrade().is_none());
    }

    #[test]
    fn no_candidates_is_not_a_loss() {
        let v = vocab();
        let mut s = split(json!([]), json!([]));
        assert!(encode(&s, &v).is_err());
        s.entities.clear();
        assert!(encode(&s, &v).is_err());
        s.victory = Some(false);
        let out = encode(&s, &v).unwrap();
        assert_eq!(out.outcome, 2);
        assert_eq!(out.count(), 0);
    }

    #[test]
    fn count_folding_merges_identical_unpinned_cards_and_keeps_pinned_cards_separate() {
        let mut v = vocab();
        v.ids.insert("num:count".into(), 30);
        v.ids.insert("effect:operation:damage".into(), 31);
        v.transforms.insert("count".into(), "linear".into());
        v.sections.insert("deck".into(), 20);
        v.sections.insert("effects".into(), 21);
        v.relations.insert("effect".into(), 22);
        v.effects.insert(
            "CARD.A".into(),
            vec![[("operation".into(), "damage".into())].into()],
        );
        v.scene_policy.version = 1;
        v.scene_policy.count_fold_sections = vec![20];

        let mut s = split(
            json!([]),
            json!([{"verb":"SELECT_ONE","source_refs":["d4"],"target_refs":[]}]),
        );
        s.deck = Some(Arc::new(StaticDeck {
            entities_maps: vec![
                json!({"entity_type":"card","ref":"d0","zone":"deck","content_id":"CARD.A","damage":6}).as_object().unwrap().clone(),
                json!({"entity_type":"card","ref":"d1","zone":"deck","content_id":"CARD.A","damage":6}).as_object().unwrap().clone(),
                json!({"entity_type":"card","ref":"d2","zone":"deck","content_id":"CARD.A","damage":9}).as_object().unwrap().clone(),
                json!({"entity_type":"card","ref":"d3","zone":"deck","content_id":"CARD.A","damage":6}).as_object().unwrap().clone(),
                json!({"entity_type":"card","ref":"d4","zone":"deck","content_id":"CARD.A","damage":6}).as_object().unwrap().clone(),
            ],
        }));

        let out = encode(&s, &v).unwrap();
        // Sections: player (1), deck (3: folded d0+d1+d3 count=3, d2 count=1, pinned d4 count=1), effects (3)
        assert_eq!(out.sections, [[1, 1], [20, 3], [21, 3]]);
        // Candidate SELECT_ONE resolves to pinned d4 at row 3
        assert_eq!(out.operands, [[0, 1, 0, 3]]);
        // Verify count feature (id=30) on each of the 3 deck rows: 3.0, 1.0, 1.0
        let count_on_row = |row: usize| -> f32 {
            let a = out.rows.offsets[row] as usize;
            let b = out.rows.offsets[row + 1] as usize;
            let pos = out.rows.indices[a..b].iter().position(|&id| id == 30).unwrap();
            out.rows.weights[a + pos]
        };
        assert_eq!(count_on_row(1), 3.0);
        assert_eq!(count_on_row(2), 1.0);
        assert_eq!(count_on_row(3), 1.0);
        // Verify 3 effect edges (one per emitted deck row, not 5)
        assert_eq!(out.edges, [[1, 4, 22, 0], [2, 5, 22, 0], [3, 6, 22, 0]]);

        // Duplicate ref inside a folded group must still error
        s.deck = Some(Arc::new(StaticDeck {
            entities_maps: vec![
                json!({"entity_type":"card","ref":"d0","zone":"deck","content_id":"CARD.A","damage":6}).as_object().unwrap().clone(),
                json!({"entity_type":"card","ref":"d0","zone":"deck","content_id":"CARD.A","damage":6}).as_object().unwrap().clone(),
                json!({"entity_type":"card","ref":"d4","zone":"deck","content_id":"CARD.A","damage":6}).as_object().unwrap().clone(),
            ],
        }));
        assert!(encode(&s, &v).err().unwrap().contains("Duplicate public reference d0"));
    }

    #[test]
    fn map_summary_keeps_records_aligned_with_row_indices() {
        let mut v = vocab();
        v.ids.insert("kind:map_node".into(), 90);
        v.ids.insert("kind:map_summary".into(), 91);
        v.sections.insert("map_summary".into(), 25);
        v.sections.insert("map_nodes".into(), 26);
        let mut s = split(
            json!([]),
            json!([{"verb":"SELECT_ONE","source_refs":["player"],"target_refs":[]}]),
        );
        s.map = Some(StaticMap::from_test_nodes(
            1,
            1,
            vec![
                json!({"entity_type":"map_node","ref":"m0","row":0,"col":0})
                    .as_object()
                    .unwrap()
                    .clone(),
            ],
            Vec::new(),
            Some(
                json!({"entity_type":"map_summary","ref":"map_summary"})
                    .as_object()
                    .unwrap()
                    .clone(),
            ),
            Arc::new(vec![true]),
            (0, 0, 0, 0),
        ));
        let out = encode(&s, &v).unwrap();
        // player (row 0), map_nodes (row 1), map_summary (row 2)
        assert_eq!(out.count(), 3);
        assert!(out.sections.iter().any(|&[sec, cnt]| sec == 25 && cnt == 1));
    }

    #[test]
    fn room_transition_reuses_act_map_topology_and_matches_fresh_encoding_byte_for_byte() {
        use crate::sim::engine::{NativeTrainingEngine, TrainingStep};

        let mut v = vocab();
        for (idx, key) in [
            (70, "cat:current:false"),
            (71, "cat:current:true"),
            (72, "cat:visited:false"),
            (73, "cat:visited:true"),
            (74, "cat:quest_marker:false"),
            (75, "cat:quest_marker:true"),
            (76, "cat:room_type:?"),
            (77, "kind:map_summary"),
            (78, "num:floor"),
            (79, "state:floor:zero"),
            (80, "num:col"),
            (81, "state:col:zero"),
            (82, "num:floors_to_boss"),
            (83, "state:floors_to_boss:zero"),
        ] {
            v.ids.insert(key.into(), idx);
        }
        for cat in ["current", "visited", "quest_marker", "room_type"] {
            v.categories.insert(cat.into());
        }
        for num in ["floor", "col", "floors_to_boss"] {
            v.transforms.insert(num.into(), "linear".into());
        }
        v.sections.insert("map_summary".into(), 25);

        let mut engine = NativeTrainingEngine::new(false);
        engine.reset_training("SILENT", "GRP-97730-3-2", 0).unwrap();

        // Capture a real Act 1 map topology and simulate moving across 3 consecutive rooms.
        let run_base = engine.current.as_ref().unwrap().game.run_state.clone();
        let boss_id = run_base.generated_rooms[0].boss_id;
        v.ids.insert(format!("def:ENCOUNTER.{boss_id}"), 84);
        if let Some(second) = run_base.generated_rooms[0].second_boss_id {
            v.ids.insert(format!("def:ENCOUNTER.{second}"), 85);
        }
        let act_map = run_base.current_act_map.as_ref().unwrap().clone();
        let start_id = act_map.start.unwrap();
        let first_hop_id = act_map.points[usize::from(start_id)].children[0];
        let second_hop_id = act_map.points[usize::from(first_hop_id)].children[0];
        let c0 = act_map.points[usize::from(start_id)].coord;
        let c1 = act_map.points[usize::from(first_hop_id)].coord;
        let c2 = act_map.points[usize::from(second_hop_id)].coord;

        let make_obs = |eng: &mut NativeTrainingEngine, coord, visited: Vec<sts2_core::map::MapCoord>| {
            let game = &mut eng.current.as_mut().unwrap().game;
            game.run_state.visited_map_coords = visited;
            game.run_state.current_room = Some(sts2_core::runstate::Room::at(
                coord,
                sts2_core::map::MapPointType::Monster,
                sts2_core::runstate::RoomType::Monster,
            ));
            let versions = eng.current.as_ref().unwrap().training_versions(false);
            let TrainingStep::Observed(obs) = eng
                .training_observation(crate::sim::campaign::training::StepProgress::default())
                .unwrap()
            else {
                // Force an Observed snapshot even if only 1 candidate exists.
                let topo = crate::sim::engine::ActMapTopology::build(
                    &eng.current.as_ref().unwrap().game.run_state,
                );
                let mut s = split(
                    json!([]),
                    json!([{"verb":"CANCEL","source_refs":[],"target_refs":[]}]),
                );
                s.map = Some(Arc::new(StaticMap {
                    unique_id: versions.map,
                    topology: topo,
                    current_idx: None,
                    visited: Vec::new(),
                    summary: None,
                    reachable: Arc::new(Vec::new()),
                    macro_summary: (0, 0, 0, 0),
                }));
                return (versions.map_topology, s);
            };
            (versions.map_topology, obs)
        };

        // Helper: materialize full node JSON with live current/visited and encode from scratch.
        let encode_materialized_fresh = |sm: &StaticMap| -> Rows {
            let mut rows = Rows::default();
            for (u, base_node) in sm.base_entities().iter().enumerate() {
                let mut node = base_node.clone();
                node.insert("current".into(), Value::from(sm.current_idx == Some(u)));
                node.insert("visited".into(), Value::from(sm.visited[u]));
                rows.entity(&v, &node).unwrap();
            }
            rows
        };

        // Step through rooms c0 -> c1 -> c2 using the engine's SectionCache + ActMapTopology cache.
        let (topo_v0, obs0) = make_obs(&mut engine, c0, vec![c0]);
        let sm0 = obs0.map.as_ref().unwrap().clone();
        let mut s0 = split(json!([]), json!([{"verb":"CANCEL","source_refs":[],"target_refs":[]}]));
        s0.map = Some(sm0.clone());
        let f0 = encode(&s0, &v).unwrap();

        let (topo_v1, obs1) = make_obs(&mut engine, c1, vec![c0, c1]);
        let sm1 = obs1.map.as_ref().unwrap().clone();
        assert_eq!(topo_v0, topo_v1, "same Act room transition must preserve map_topology version");
        assert!(
            Arc::ptr_eq(&sm0.topology, &sm1.topology),
            "same Act room transition must reuse cached ActMapTopology without rebuilding DP"
        );
        let mut s1 = split(json!([]), json!([{"verb":"CANCEL","source_refs":[],"target_refs":[]}]));
        s1.map = Some(sm1.clone());
        let f1 = encode_after(&s1, &v, Some(&f0)).unwrap();
        assert!(
            Arc::ptr_eq(f0.map.as_ref().unwrap(), f1.map.as_ref().unwrap()),
            "same Act room transition must reuse StaticMapBase"
        );

        let (topo_v2, obs2) = make_obs(&mut engine, c2, vec![c0, c1, c2]);
        let sm2 = obs2.map.as_ref().unwrap().clone();
        assert_eq!(topo_v0, topo_v2);
        assert!(Arc::ptr_eq(&sm0.topology, &sm2.topology));
        let mut s2 = split(json!([]), json!([{"verb":"CANCEL","source_refs":[],"target_refs":[]}]));
        s2.map = Some(sm2.clone());
        let f2 = encode_after(&s2, &v, Some(&f1)).unwrap();
        assert!(Arc::ptr_eq(f0.map.as_ref().unwrap(), f2.map.as_ref().unwrap()));

        // Verify byte-for-byte equivalence against fresh materialized encoding on every step.
        for (sm, frame) in [(&sm0, &f0), (&sm1, &f1), (&sm2, &f2)] {
            let expected_map_rows = encode_materialized_fresh(sm);
            let span = frame.map_span.unwrap();
            let first = span.first as usize;
            let count = span.count as usize;
            let idx_lo = frame.rows.offsets[first] as usize;
            let idx_hi = frame.rows.offsets[first + count] as usize;
            let actual_offsets: Vec<u32> = frame.rows.offsets[first..=first + count]
                .iter()
                .map(|&o| o - frame.rows.offsets[first])
                .collect();
            assert_eq!(actual_offsets, expected_map_rows.offsets);
            assert_eq!(&frame.rows.indices[idx_lo..idx_hi], expected_map_rows.indices.as_slice());
            assert_eq!(&frame.rows.weights[idx_lo..idx_hi], expected_map_rows.weights.as_slice());
        }
    }

    #[test]
    fn pile_folding_distinguishes_dynamic_generic_var_cards() {
        use crate::sim::campaign::cards_public::{CardInstance, LiveCard};
        use crate::sim::public_cards::TypedCombatCard;

        let mut v = vocab();
        for (idx, key) in [
            (30, "num:count"),
            (31, "def:CARD.SHOW_OFF"),
            (32, "def:CARD.DOWSING"),
            (33, "def:POWER.AIM_POWER"),
            (34, "def:CARD.ABUNDANCE"),
            (35, "num:stats.AimPower"),
            (36, "state:stats.AimPower:zero"),
            (37, "num:stats.Rooms"),
            (38, "state:stats.Rooms:zero"),
            (39, "num:effect.amount"),
            (40, "state:effect.amount:zero"),
            (41, "state:effect.amount:unknown"),
            (42, "effect:operation:apply_power"),
            (43, "effect:operation:transform_card"),
            (44, "num:cost"),
            (45, "state:cost:zero"),
            (46, "num:upgrade_level"),
            (47, "state:upgrade_level:zero"),
            (48, "cat:zone:draw_pile"),
            (49, "cat:retain:false"),
            (50, "cat:exhaust_on_next_play:false"),
            (51, "kind:pile_summary"),
            (52, "cat:complete:true"),
            (53, "cat:order_known:false"),
        ] {
            v.ids.insert(key.into(), idx);
        }
        for cat in [
            "zone",
            "retain",
            "exhaust_on_next_play",
            "complete",
            "order_known",
        ] {
            v.categories.insert(cat.into());
        }
        for field in [
            "count",
            "cost",
            "upgrade_level",
            "stats.AimPower",
            "stats.Rooms",
            "effect.amount",
        ] {
            v.transforms.insert(field.into(), "linear".into());
        }
        v.sections.insert("draw_pile".into(), 20);
        v.sections.insert("effects".into(), 21);
        v.sections.insert("piles".into(), 23);
        v.relations.insert("effect".into(), 22);
        v.effects.insert(
            "CARD.SHOW_OFF".into(),
            vec![[
                ("operation".into(), "apply_power".into()),
                ("object".into(), "POWER.AIM_POWER".into()),
                ("parameter".into(), "AimPower".into()),
            ]
            .into()],
        );
        v.effects.insert(
            "CARD.DOWSING".into(),
            vec![[
                ("operation".into(), "transform_card".into()),
                ("object".into(), "CARD.ABUNDANCE".into()),
                ("parameter".into(), "Rooms".into()),
            ]
            .into()],
        );
        v.scene_policy.version = 1;
        v.scene_policy.count_fold_sections = vec![20];

        let mk = |uid: u64, reference: &str, id: &str, generic: i32| TypedCombatCard {
            uid,
            reference: reference.into(),
            zone: "draw_pile",
            position: None,
            instance: CardInstance {
                id: id.into(),
                level: 0,
                generic_var: Some(generic),
                ..Default::default()
            },
            live: LiveCard {
                cost: 1,
                ..Default::default()
            },
            previews: None,
            target_type: "Self",
        };

        let mut s = split(
            json!([]),
            json!([{"verb":"SELECT_ONE","source_refs":["player"],"target_refs":[]}]),
        );
        s.combat_piles.cards = vec![
            mk(1, "card:0", "CARD.SHOW_OFF", 0),
            mk(2, "card:1", "CARD.SHOW_OFF", 0),
            mk(3, "card:2", "CARD.SHOW_OFF", 2),
            mk(4, "card:3", "CARD.DOWSING", 0),
            mk(5, "card:4", "CARD.DOWSING", 2),
        ];
        s.combat_piles.summaries = vec![("draw_pile", 5, false)];

        let out = encode(&s, &v).unwrap();
        // Two SHOW_OFF(0) merge to 1 group (count=2); SHOW_OFF(2), DOWSING(0), DOWSING(2) stay distinct -> 4 draw_pile rows
        assert_eq!(out.sections, [[20, 4], [23, 1], [1, 1], [21, 4]]);
        let count_on_row = |row: usize| -> f32 {
            let a = out.rows.offsets[row] as usize;
            let b = out.rows.offsets[row + 1] as usize;
            let pos = out.rows.indices[a..b].iter().position(|&id| id == 30).unwrap();
            out.rows.weights[a + pos]
        };
        assert_eq!(count_on_row(0), 2.0);
        assert_eq!(count_on_row(1), 1.0);
        assert_eq!(count_on_row(2), 1.0);
        assert_eq!(count_on_row(3), 1.0);
    }

    #[test]
    fn encode_public_json_emits_combat_section_effects_and_rejects_bad_refs() {
        let mut v = vocab();
        v.ids.insert("kind:combat".into(), 50);
        v.ids.insert("kind:effect".into(), 51);
        v.ids.insert("effect:kind:deal_damage".into(), 52);
        v.ids.insert("num:effect.amount".into(), 53);
        v.ids.insert("num:count".into(), 54);
        v.ids.insert("num:floor".into(), 55);
        v.ids.insert("num:col".into(), 56);
        v.ids.insert("num:stats.Damage".into(), 57);
        v.transforms.insert("effect.amount".into(), "linear".into());
        v.transforms.insert("count".into(), "linear".into());
        v.transforms.insert("floor".into(), "linear".into());
        v.transforms.insert("col".into(), "linear".into());
        v.transforms.insert("stats.Damage".into(), "linear".into());
        v.sections.insert("combat".into(), 20);
        v.sections.insert("draw_pile".into(), 21);
        v.sections.insert("deck".into(), 22);
        v.sections.insert("effects".into(), 23);
        v.relations.insert("effect".into(), 20);
        v.verbs.insert("END_TURN".into(), 20);
        v.effects.insert(
            "CARD.A".into(),
            vec![[
                ("kind".into(), "deal_damage".into()),
                ("parameter".into(), "Damage".into()),
            ]
            .into()],
        );
        v.scene_policy.combat_section = 20;
        v.scene_policy.map_nodes_section = *v.sections.get("map_nodes").unwrap();
        v.scene_policy.combat_hidden_sections = vec![*v.sections.get("map_nodes").unwrap(), 22];
        v.scene_policy.count_fold_sections = vec![21, 22];
        v.scene_policy.leaf_fold_kinds = vec![20];

        let payload = json!({
            "in_combat": true,
            "terminal": false,
            "victory": null,
            "entities": [
                {"ref": "player", "entity_type": "player", "act": 1, "floor": 2, "hp": 70, "max_hp": 80},
                {"ref": "enemy:0", "entity_type": "enemy"},
                {"ref": "hand:0", "entity_type": "card", "content_id": "CARD.A", "zone": "hand", "target_type": "AnyEnemy", "stats": {"Damage": 6}},
                {"ref": "draw:0", "entity_type": "card", "content_id": "CARD.A", "zone": "draw_pile", "stats": {"Damage": 6}},
                {"ref": "draw:1", "entity_type": "card", "content_id": "CARD.A", "zone": "draw_pile", "stats": {"Damage": 6}},
            ],
            "deck": [
                {"ref": "deck:0", "entity_type": "card", "content_id": "CARD.A", "zone": "deck", "stats": {"Damage": 6}},
            ],
            "map": {
                "entities": [
                    {"ref": "map:1:2", "entity_type": "map_node", "floor": 2, "col": 1},
                ],
                "relations": [["player", "map:1:2", "map_origin"]],
            },
            "relations": [],
            "candidates": [
                {"index": 0, "kind": "PLAY_CARD", "source_ref": "hand:0", "target_ref": "enemy:0"},
                {"index": 1, "kind": "END_TURN"},
            ],
        });
        let frame = encode_public_json(&payload.to_string(), &v).unwrap();
        assert!(frame.in_combat);
        assert!(frame.sections.iter().any(|&[sec, n]| sec == 20 && n == 1));
        assert!(frame.sections.iter().any(|&[sec, n]| sec == 23 && n > 0));
        // Two identical draw_pile cards folded into 1 row
        assert!(frame.sections.iter().any(|&[sec, n]| sec == 21 && n == 1));

        // The grouped draw pile has its own position, while deck and map are hidden.
        let layout = crate::training::scene::Layout::new(&frame, &v.scene_policy(), 0);
        let mut first = 0;
        for &[section, count] in &frame.sections {
            if section == 21 {
                assert!(layout.positions[first] >= 0);
            } else if section == 22 || section == v.sections["map_nodes"] {
                assert_eq!(layout.positions[first], -1);
            }
            first += count as usize;
        }

        // Missing target for AnyEnemy PLAY_CARD must error
        let mut missing_target = payload.clone();
        missing_target["candidates"][0] = json!({"index": 0, "kind": "PLAY_CARD", "source_ref": "hand:0"});
        assert!(encode_public_json(&missing_target.to_string(), &v).is_err());

        // Dangling target_ref must error
        let mut bad_target = payload.clone();
        bad_target["candidates"][0] = json!({"index": 0, "kind": "PLAY_CARD", "source_ref": "hand:0", "target_ref": "enemy:99"});
        assert!(encode_public_json(&bad_target.to_string(), &v).is_err());

        // Dangling source_ref must error
        let mut bad_source = payload.clone();
        bad_source["candidates"][0] = json!({"index": 0, "kind": "PLAY_CARD", "source_ref": "hand:99", "target_ref": "enemy:0"});
        assert!(encode_public_json(&bad_source.to_string(), &v).is_err());

        // Stale lowercase verb alias must error
        let mut stale_verb = payload.clone();
        stale_verb["candidates"][0] = json!({"index": 0, "kind": "play_card", "source_ref": "hand:0", "target_ref": "enemy:0"});
        assert!(encode_public_json(&stale_verb.to_string(), &v).is_err());

        // Stale card_ref alias without source_ref must error
        let mut stale_ref = payload.clone();
        stale_ref["candidates"][0] = json!({"index": 0, "kind": "PLAY_CARD", "card_ref": "hand:0", "target_ref": "enemy:0"});
        assert!(encode_public_json(&stale_ref.to_string(), &v).is_err());
    }
}
