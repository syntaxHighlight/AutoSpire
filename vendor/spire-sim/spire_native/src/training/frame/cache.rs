//! Immutable static section caches (`StaticMapBase`, `StaticRows`) and row-reference
//! resolution (`MapIndex`, `Refs`, `Record`) used during frame encoding.

use super::{id, section, Entity};
use crate::sim::engine::ActMapTopology;
use crate::sim::engine::StaticMap;
use crate::sim::public_cards::TypedCombatCard;
use crate::sim::typed::TypedEntity;
use crate::training::pool::Charge;
use crate::training::{rows::Rows, SymbolHasher, Vocabulary};
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Weak};

// The simulator emits a contiguous, Act-invariant section of map nodes. Node
// positions and topology are local to `ActMapTopology`, while `current`/`visited`
// state bits are patched differentially per room transition.
#[derive(Default)]
pub(super) struct MapIndex {
    pub(super) nodes: HashMap<String, u32, SymbolHasher>,
    pub(super) edges: Vec<[i32; 4]>,
}

impl MapIndex {
    pub(super) fn build(topo: &ActMapTopology, v: &Vocabulary) -> Result<Self, String> {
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

    pub(super) fn heap_bytes(&self) -> usize {
        use std::mem::size_of;
        (self.nodes.capacity() * 8).div_ceil(7) * (size_of::<(String, u32)>() + 1)
            + self.nodes.keys().map(String::capacity).sum::<usize>()
            + self.edges.capacity() * size_of::<[i32; 4]>()
    }
}

/// Act-invariant encoded map node rows (`current: false, visited: false`) plus
/// exact per-node patch offsets for differential `current`/`visited` updates.
pub(super) struct StaticMapBase {
    pub(super) map_index: MapIndex,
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
    pub(super) fn prepare(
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

    pub(super) fn emit_into(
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
            if let (Some((slots, true_id)), Some(cur)) =
                (&self.current_patch, static_map.current_idx)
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

    pub(super) fn new_bytes(cache: &Option<Arc<Self>>) -> usize {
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

    pub(super) fn assign(cache: &mut Option<Arc<Self>>, charge: &mut Charge) {
        let bytes = Self::new_bytes(cache);
        if bytes != 0 {
            Arc::get_mut(cache.as_mut().unwrap()).unwrap().charge = Some(charge.split(bytes));
        }
    }
}

#[derive(Clone, Copy)]
pub(in crate::training) struct MapSpan {
    pub version: u64,
    pub first: u32,
    pub count: u32,
}

#[derive(Default)]
pub(super) struct Refs<'a> {
    pub(super) dynamic: HashMap<&'a str, u32, SymbolHasher>,
    pub(super) map: Option<&'a MapIndex>,
    pub(super) nodes: &'a [Entity],
    pub(super) first: usize,
}

impl<'a> Refs<'a> {
    // Dynamic records omit the map section. Their positions on either side
    // of the gap must still match published rows, including appended bundles.
    pub(super) fn row(&self, index: usize) -> u32 {
        (if index >= self.first {
            index + self.nodes.len()
        } else {
            index
        }) as u32
    }

    pub(super) fn insert_dynamic(&mut self, key: &'a str, row: u32) -> Result<(), String> {
        if self.dynamic.insert(key, row).is_some()
            || self.map.is_some_and(|m| m.nodes.contains_key(key))
        {
            return Err(format!("Duplicate public reference {key}"));
        }
        Ok(())
    }

    pub(super) fn resolve(&self, name: &str) -> Result<u32, String> {
        self.dynamic
            .get(name)
            .copied()
            .or_else(|| self.map?.nodes.get(name).map(|&i| self.first as u32 + i))
            .ok_or_else(|| format!("Unresolved public reference {name}"))
    }

    pub(super) fn entity_ref<'b>(&'b self, records: &'b [Record<'b>], row: usize) -> Option<&'b Entity> {
        if row < self.first {
            records[row].as_entity()
        } else if let Some(node) = self.nodes.get(row - self.first) {
            Some(node)
        } else {
            records[row - self.nodes.len()].as_entity()
        }
    }

    pub(super) fn target_type<'b>(&'b self, records: &'b [Record<'b>], row: usize) -> Option<&'b str> {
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
pub(super) struct StaticRows<T> {
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) source: Weak<T>,
    vocabulary: Arc<()>,
    rows: Rows,
    starts: Vec<usize>,
    charge: Option<Charge>,
}

impl<T> StaticRows<T> {
    pub(super) fn prepare(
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

    pub(super) fn new_bytes(cache: &Option<Arc<Self>>) -> usize {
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

    pub(super) fn assign(cache: &mut Option<Arc<Self>>, charge: &mut Charge) {
        let bytes = Self::new_bytes(cache);
        if bytes != 0 {
            // Only an unpublished version can be uncharged.
            Arc::get_mut(cache.as_mut().unwrap()).unwrap().charge = Some(charge.split(bytes));
        }
    }

    pub(super) fn span(&self, i: usize) -> (&Rows, usize, usize) {
        (&self.rows, self.starts[i], self.starts[i + 1])
    }
}

#[derive(Clone, Copy)]
pub(super) enum Record<'a> {
    Json(&'a Entity, Option<(&'a Rows, usize, usize)>),
    CombatCard(&'a TypedCombatCard, Option<(usize, usize)>),
    Typed(&'a TypedEntity),
    PileSummary(&'static str, usize, bool),
    RunMemory,
}

impl<'a> Record<'a> {
    pub(super) fn as_entity(&self) -> Option<&'a Entity> {
        match *self {
            Record::Json(e, _) => Some(e),
            _ => None,
        }
    }

    pub(super) fn target_type(&self) -> Option<&'a str> {
        match *self {
            Record::Json(e, _) => e.get("target_type").and_then(Value::as_str),
            Record::CombatCard(c, _) => Some(c.target_type),
            Record::Typed(_) | Record::PileSummary(..) | Record::RunMemory => None,
        }
    }

    pub(super) fn section_name(&self) -> Result<&'static str, String> {
        match *self {
            Record::Json(e, _) => section(e),
            Record::CombatCard(c, _) => Ok(c.zone),
            Record::Typed(e) => Ok(e.section_name()),
            Record::PileSummary(..) => Ok("piles"),
            Record::RunMemory => Ok("run_memory"),
        }
    }

    pub(super) fn reference(&self) -> Option<&'a str> {
        match *self {
            Record::Json(e, _) => e.get("ref").and_then(Value::as_str),
            Record::CombatCard(c, _) => Some(c.reference.as_str()),
            Record::Typed(e) => e.reference(),
            Record::PileSummary(..) | Record::RunMemory => None,
        }
    }

    pub(super) fn is_fold_pinned(&self, pinned_refs: &HashSet<&str, SymbolHasher>) -> bool {
        match *self {
            Record::PileSummary(..) | Record::RunMemory => true,
            Record::Json(e, _) => {
                e.get("ref")
                    .and_then(Value::as_str)
                    .is_some_and(|r| pinned_refs.contains(r))
                    || e.get("public_previews")
                        .and_then(Value::as_array)
                        .is_some_and(|p| !p.is_empty())
                    || e.get("owner_ref")
                        .and_then(Value::as_str)
                        .is_some_and(|o| o != "player")
                    || e.get("position").is_some_and(|p| !p.is_null())
            }
            Record::CombatCard(c, _) => {
                pinned_refs.contains(c.reference.as_str())
                    || c.previews
                        .as_ref()
                        .and_then(Value::as_array)
                        .is_some_and(|p| !p.is_empty())
                    || c.position.is_some()
            }
            Record::Typed(e) => e.reference().is_some_and(|r| pinned_refs.contains(r)),
        }
    }
}
