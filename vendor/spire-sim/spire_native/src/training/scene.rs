//! Scene planning operates on immutable frame rows. All output addresses except
//! positions and action rows are local to the corresponding encoding.
use super::{
    frame::Frame,
    routes::{build_routes, select_indices, ActionRoutesData},
    session::Published,
};
use serde::Deserialize;
use std::{collections::VecDeque, ops::Range, sync::Arc};

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ScenePolicyJson {
    pub version: u32,
    pub combat_section: u32,
    pub map_nodes_section: u32,
    pub combat_hidden_sections: Vec<u32>,
    #[serde(default)]
    pub noncombat_hidden_sections: Vec<u32>,
    pub map_origin_relation: i32,
    pub map_child_relation: i32,
    pub target_preview_role: i32,
    pub leaf_fold_kinds: Vec<i32>,
    pub owner_bind_kinds: Vec<i32>,
    pub preview_source_edges: Vec<i32>,
    pub preview_target_edges: Vec<i32>,
    pub cold_pool_slots: usize,
    pub cold_pool_sections: Vec<u32>,
    pub combat_cold_sections: Vec<u32>,
    pub noncombat_cold_sections: Vec<u32>,
    pub count_fold_sections: Vec<u32>,
    pub travel_operation: u32,
    pub row_role: i32,
    pub col_role: i32,
}

pub(crate) struct ScenePolicy {
    pub(crate) combat_section: u32,
    pub(crate) map_nodes_section: u32,
    pub(crate) combat_hidden_sections: Vec<u32>,
    pub(crate) noncombat_hidden_sections: Vec<u32>,
    pub(crate) map_origin_relation: i32,
    pub(crate) map_child_relation: i32,
    pub(crate) target_preview_role: i32,
    pub(crate) leaf_fold_kinds: Vec<i32>,
    pub(crate) owner_bind_kinds: Vec<i32>,
    pub(crate) preview_source_edges: Vec<i32>,
    pub(crate) preview_target_edges: Vec<i32>,
    pub(crate) cold_pool_slots: usize,
    pub(crate) cold_pool_sections: Vec<u32>,
    pub(crate) combat_cold_sections: Vec<u32>,
    pub(crate) noncombat_cold_sections: Vec<u32>,
    pub(crate) count_fold_sections: Vec<u32>,
    pub(crate) routes: super::routes::Symbols,
}

impl Default for ScenePolicy {
    fn default() -> Self {
        Self {
            combat_section: 0,
            map_nodes_section: 0,
            combat_hidden_sections: Vec::new(),
            noncombat_hidden_sections: Vec::new(),
            map_origin_relation: -1,
            map_child_relation: -1,
            target_preview_role: -1,
            leaf_fold_kinds: Vec::new(),
            owner_bind_kinds: Vec::new(),
            preview_source_edges: Vec::new(),
            preview_target_edges: Vec::new(),
            cold_pool_slots: 1,
            cold_pool_sections: Vec::new(),
            combat_cold_sections: Vec::new(),
            noncombat_cold_sections: Vec::new(),
            count_fold_sections: Vec::new(),
            routes: super::routes::Symbols {
                travel: 0,
                row: 0,
                col: 0,
            },
        }
    }
}

impl ScenePolicy {
    pub(crate) fn try_from_json(raw: &ScenePolicyJson) -> Result<Self, String> {
        if raw.version < 1 {
            return Err("ScenePolicy.version must be >= 1".into());
        }
        if raw.cold_pool_slots == 0 || raw.cold_pool_slots > 8 {
            return Err("ScenePolicy.cold_pool_slots must be in 1..=8".into());
        }
        Ok(Self {
            combat_section: raw.combat_section,
            map_nodes_section: raw.map_nodes_section,
            combat_hidden_sections: raw.combat_hidden_sections.clone(),
            noncombat_hidden_sections: raw.noncombat_hidden_sections.clone(),
            map_origin_relation: raw.map_origin_relation,
            map_child_relation: raw.map_child_relation,
            target_preview_role: raw.target_preview_role,
            leaf_fold_kinds: raw.leaf_fold_kinds.clone(),
            owner_bind_kinds: raw.owner_bind_kinds.clone(),
            preview_source_edges: raw.preview_source_edges.clone(),
            preview_target_edges: raw.preview_target_edges.clone(),
            cold_pool_slots: raw.cold_pool_slots,
            cold_pool_sections: raw.cold_pool_sections.clone(),
            combat_cold_sections: raw.combat_cold_sections.clone(),
            noncombat_cold_sections: raw.noncombat_cold_sections.clone(),
            count_fold_sections: raw.count_fold_sections.clone(),
            routes: super::routes::Symbols {
                travel: raw.travel_operation,
                row: raw.row_role,
                col: raw.col_role,
            },
        })
    }
}

type Edge = [i32; 4];
type Pair = [i64; 2];
type Tag = [i64; 4];

#[derive(Default)]
pub(crate) struct Graph {
    pub(crate) folds: Vec<Edge>,
    pub(crate) tags: Vec<Tag>,
    pub(crate) cold_groups: Vec<(i32, Vec<i64>)>,
}

pub(crate) struct Layout {
    pub(crate) positions: Vec<i32>,
    pub(crate) actor_inputs: Option<Vec<i64>>,
    pub(crate) retained: Option<Vec<i32>>,
    pub(crate) actions: Vec<i32>,
    pub(crate) graph: Graph,
    pub(crate) fold_ids: Vec<i32>,
    pub(crate) cold_pool_slots: usize,
}

pub(crate) struct Encoding {
    pub(crate) inputs: Option<Vec<i64>>,
    pub(crate) outputs: Option<Vec<i64>>,
    pub(crate) graph: Graph,
}

fn selected(mask: &[bool]) -> Vec<i64> {
    mask.iter()
        .enumerate()
        .filter_map(|(i, &yes)| yes.then_some(i as i64))
        .collect()
}

fn selected_i32(mask: &[bool]) -> Vec<i32> {
    mask.iter()
        .enumerate()
        .filter_map(|(i, &yes)| yes.then_some(i as i32))
        .collect()
}

fn positions_i32(count: usize, rows: &[i32]) -> Vec<i32> {
    let mut result = vec![-1i32; count];
    for (i, &row) in rows.iter().enumerate() {
        result[row as usize] = i as i32;
    }
    result
}

fn positions(count: usize, rows: &[i64]) -> Vec<i64> {
    let mut result = vec![-1; count];
    for (i, &row) in rows.iter().enumerate() {
        result[row as usize] = i as i64;
    }
    result
}

fn visible_map(
    nodes: Range<usize>,
    origin: Option<usize>,
    operands: &[bool],
    edges: &[Pair],
    depth: usize,
    hidden: &mut [bool],
) {
    let travel = nodes.clone().any(|i| operands[i]);
    let mut children = vec![vec![]; nodes.end];
    let mut parent = vec![false; nodes.end];
    for &[a, b] in edges {
        if nodes.contains(&(a as usize)) && nodes.contains(&(b as usize)) {
            children[a as usize].push(b as usize);
            parent[b as usize] = true;
        }
    }
    hidden[nodes.clone()].fill(true);
    let mut queue = VecDeque::new();
    if let Some(row) = origin.filter(|r| nodes.contains(r)) {
        queue.push_back((row, 0));
    } else {
        queue.extend(nodes.clone().filter(|&r| !parent[r]).map(|r| (r, 1)));
        if queue.is_empty() {
            queue.extend(nodes.clone().map(|r| (r, 1)));
        }
    }
    while let Some((row, d)) = queue.pop_front() {
        if !hidden[row] || (!travel && (depth == 0 || d > depth)) {
            continue;
        }
        hidden[row] = false;
        queue.extend(children[row].iter().map(|&r| (r, d + 1)));
    }
    for i in nodes.clone() {
        if operands[i] {
            hidden[i] = false;
        }
    }
}

impl Layout {
    pub(super) fn new(frame: &Frame, policy: &ScenePolicy, depth: usize) -> Self {
        let n = frame.rows.offsets.len().saturating_sub(1);
        let mut combat = false;
        let mut nodes = 0..0;
        let mut combat_hidden_ranges: Vec<Range<usize>> = Vec::new();
        let mut noncombat_hidden_ranges: Vec<Range<usize>> = Vec::new();
        let mut section_ranges: Vec<(u32, Range<usize>)> = Vec::with_capacity(frame.sections.len());
        let mut start = 0;
        for &[kind, count] in &frame.sections {
            let end = start + count as usize;
            section_ranges.push((kind, start..end));
            if kind == policy.combat_section {
                combat = true;
            }
            if kind == policy.map_nodes_section {
                nodes = start..end;
            }
            if policy.combat_hidden_sections.contains(&kind) {
                combat_hidden_ranges.push(start..end);
            }
            if policy.noncombat_hidden_sections.contains(&kind) {
                noncombat_hidden_ranges.push(start..end);
            }
            start = end;
        }
        let mut operands = vec![false; n];
        let mut preview = vec![false; n];
        for &[_, role, scalar, row] in &frame.operands {
            if scalar == 0 && (row as usize) < n {
                if role == policy.target_preview_role {
                    preview[row as usize] = true;
                } else {
                    operands[row as usize] = true;
                }
            }
        }
        let mut hidden = vec![false; n];
        let mut combat_previews = vec![false; n];
        if combat {
            for range in combat_hidden_ranges {
                for i in range {
                    if i < n {
                        hidden[i] = !operands[i];
                    }
                }
            }
            for i in 0..n {
                combat_previews[i] |= preview[i];
            }
        } else {
            for range in noncombat_hidden_ranges {
                for i in range {
                    if i < n {
                        hidden[i] = !operands[i];
                    }
                }
            }
        }
        let mut origin = None;
        let mut map_edges = vec![];
        let mut relations = Vec::with_capacity(frame.edges.len());
        let mut incoming = vec![0usize; n];
        for &edge @ [a, b, k, _] in &frame.edges {
            if k == policy.map_origin_relation {
                origin = Some(b as usize);
            } else if k == policy.map_child_relation {
                // Combat uses the hidden section mask and never traverses the map.
                if !combat {
                    map_edges.push([a as i64, b as i64]);
                }
            } else if combat && policy.preview_source_edges.contains(&k) {
                combat_previews[a as usize] = true;
            } else if combat && policy.preview_target_edges.contains(&k) {
                combat_previews[b as usize] = true;
            } else {
                incoming[b as usize] += 1;
                relations.push(edge);
            }
        }
        if !combat && !nodes.is_empty() {
            visible_map(nodes, origin, &operands, &map_edges, depth, &mut hidden);
        }

        let active_cold_sections = if combat {
            &policy.combat_cold_sections
        } else {
            &policy.noncombat_cold_sections
        };
        let mut cold_groups: Vec<(i32, Vec<i64>)> = Vec::new();
        let mut cold_rows = vec![false; n];
        for &sec_kind in active_cold_sections {
            let Some(pile_id) = policy.cold_pool_sections.iter().position(|&id| id == sec_kind) else {
                continue;
            };
            let mut members = Vec::new();
            for (kind, range) in &section_ranges {
                if *kind == sec_kind {
                    for i in range.clone() {
                        if !operands[i] && !hidden[i] {
                            members.push(i as i64);
                            cold_rows[i] = true;
                        }
                    }
                }
            }
            if !members.is_empty() {
                cold_groups.push((pile_id as i32, members));
            }
        }

        // A row dies only when every incoming owner is dead. Preview operands
        // and cold_rows remain live inputs even though the scene never emits them as hot tokens.
        if hidden.contains(&true) {
            let mut live = vec![false; n];
            loop {
                live.fill(false);
                for &[a, b, _, _] in &relations {
                    live[b as usize] |= !hidden[a as usize] || preview[a as usize];
                }
                let mut changed = false;
                for i in 0..n {
                    if incoming[i] > 0 && !live[i] && !hidden[i] && !operands[i] {
                        hidden[i] = true;
                        changed = true;
                    }
                }
                if !changed {
                    break;
                }
            }
        }

        let folds: Vec<_> = relations
            .iter()
            .copied()
            .filter(|&[a, b, k, _]| {
                let (a, b) = (a as usize, b as usize);
                incoming[b] == 1
                    && !hidden[b]
                    && !operands[b]
                    && (!hidden[a] || preview[a])
                    && policy.leaf_fold_kinds.contains(&k)
            })
            .collect();
        for &[_, b, _, _] in &folds {
            hidden[b as usize] = true;
        }
        if combat {
            for i in 0..n {
                hidden[i] |= combat_previews[i];
            }
        }
        relations.retain(|e| !hidden[e[0] as usize] && !hidden[e[1] as usize]);
        relations.sort_by_key(|e| (e[0], e[1]));
        let mut tags = vec![];
        let mut last = None;
        let mut tag = -1;
        for &[a, b, k, pos] in &relations {
            if let Some(kind_idx) = policy.owner_bind_kinds.iter().position(|&id| id == k) {
                if last != Some(a) {
                    last = Some(a);
                    tag += 1;
                }
                let owner_slot = (2 * kind_idx) as i64;
                let child_slot = (2 * kind_idx + 1) as i64;
                tags.push([a as i64, tag, owner_slot, -1]);
                tags.push([b as i64, tag, child_slot, i64::from(pos)]);
            }
        }
        tags.sort_unstable();
        tags.dedup();
        let has_cold = !cold_groups.is_empty();
        let retained = (hidden.contains(&true) || has_cold).then(|| {
            (0..n)
                .filter(|&i| !hidden[i] && !cold_rows[i])
                .map(|i| i as i32)
                .collect::<Vec<_>>()
        });
        let positions = retained
            .as_ref()
            .map_or_else(|| (0..n as i32).collect(), |rows| positions_i32(n, rows));
        for i in 0..n {
            operands[i] |= preview[i];
        }
        let actions = selected_i32(&operands);
        let graph = Graph {
            folds,
            tags,
            cold_groups,
        };
        let mut layout = Self {
            retained,
            positions,
            actions,
            graph,
            actor_inputs: None,
            fold_ids: policy.leaf_fold_kinds.clone(),
            cold_pool_slots: policy.cold_pool_slots,
        };
        if let Some(rows) = &layout.retained {
            let inputs = layout.dependencies(
                rows.iter().map(|&r| r as usize),
                layout.actions.iter().map(|&r| r as usize),
                true,
            );
            layout.actor_inputs = inputs.contains(&false).then(|| selected(&inputs));
        }
        layout
    }

    fn dependencies(
        &self,
        rows: impl IntoIterator<Item = usize>,
        actions: impl IntoIterator<Item = usize>,
        include_cold: bool,
    ) -> Vec<bool> {
        let mut needed = vec![false; self.positions.len()];
        for r in rows.into_iter().chain(actions) {
            needed[r] = true;
        }
        if include_cold {
            for (_, members) in &self.graph.cold_groups {
                for &r in members {
                    needed[r as usize] = true;
                }
            }
        }
        // Include every 1-level fold feeding those rows.
        for &[a, b, _, _] in &self.graph.folds {
            if needed[a as usize] {
                needed[b as usize] = true;
            }
        }
        needed
    }

    pub(super) fn actor(&self) -> Encoding {
        let rows: Option<Vec<i64>> = self
            .retained
            .as_ref()
            .map(|r| r.iter().map(|&x| i64::from(x)).collect());
        self.encode(rows.as_deref(), self.actor_inputs.clone(), true)
    }

    pub(super) fn target(&self, rows: &[i64]) -> Encoding {
        let inputs = self.dependencies(rows.iter().map(|&r| r as usize), [], false);
        self.encode(
            Some(rows),
            inputs.contains(&false).then(|| selected(&inputs)),
            false,
        )
    }

    fn encode(&self, rows: Option<&[i64]>, inputs: Option<Vec<i64>>, include_cold: bool) -> Encoding {
        let n = self.positions.len();
        let positions = inputs.as_ref().map(|r| positions(n, r));
        let pos = |r: i64| positions.as_ref().map_or(r, |p| p[r as usize]);
        let remap = |[a, b, k, p]: Edge| [pos(a as i64) as i32, pos(b as i64) as i32, k, p];
        let folds = self
            .graph
            .folds
            .iter()
            .copied()
            .filter(|e| pos(e[0] as i64) >= 0)
            .map(remap)
            .collect();
        let tags = self
            .graph
            .tags
            .iter()
            .filter_map(|&[r, t, s, p]| (pos(r) >= 0).then_some([pos(r), t, s, p]))
            .collect();
        let cold_groups = if include_cold {
            self.graph
                .cold_groups
                .iter()
                .map(|(pile_id, members)| (*pile_id, members.iter().copied().map(pos).collect()))
                .collect()
        } else {
            Vec::new()
        };
        let outputs = rows.map(|r| r.iter().copied().map(pos).collect());
        Encoding {
            inputs,
            outputs,
            graph: Graph {
                folds,
                tags,
                cold_groups,
            },
        }
    }
}

fn vec_bytes<T>(v: &Vec<T>) -> usize {
    v.capacity() * std::mem::size_of::<T>()
}

#[derive(Default)]
pub(crate) struct CompiledGraph {
    pub(crate) fold_src: Vec<i32>,
    pub(crate) fold_dst: Vec<i32>,
    pub(crate) fold_kind: Vec<i32>,
    pub(crate) fold_pos: Vec<i32>,
    pub(crate) fold_type: Vec<i32>,
    pub(crate) fold_mod: Vec<f32>,
    pub(crate) max_tag: i32,
    pub(crate) tag_rows: Vec<i32>,
    pub(crate) tag_values: Vec<i32>,
    pub(crate) tag_slots: Vec<i32>,
    pub(crate) tag_pos: Vec<i32>,
    pub(crate) tag_mod: Vec<f32>,
    pub(crate) cold_piles: Vec<i32>,
    pub(crate) cold_lens: Vec<i32>,
    pub(crate) cold_members: Vec<i32>,
    pub(crate) hot_rows: Vec<i32>,
}

impl CompiledGraph {
    pub(crate) fn from_graph(
        graph: &Graph,
        fold_ids: Option<&[i32]>,
        hot_rows: Vec<i32>,
    ) -> Self {
        let f_len = graph.folds.len();
        let mut fold_src = Vec::with_capacity(f_len);
        let mut fold_dst = Vec::with_capacity(f_len);
        let mut fold_kind = Vec::with_capacity(f_len);
        let mut fold_pos = Vec::with_capacity(f_len);
        for &[s, d, k, p] in &graph.folds {
            fold_src.push(s);
            fold_dst.push(d);
            fold_kind.push(k);
            fold_pos.push(p);
        }
        let (fold_type, fold_mod, tag_mod) = if let Some(ids) = fold_ids {
            let fold_type = graph
                .folds
                .iter()
                .map(|e| ids.iter().position(|&id| id == e[2]).unwrap() as i32)
                .collect();
            let fold_mod = graph
                .folds
                .iter()
                .map(|e| {
                    let p = (i64::from(e[3]) + 1) as f32;
                    p / (1.0 + p)
                })
                .collect();
            let tag_mod = graph
                .tags
                .iter()
                .map(|t| {
                    let p = (t[3] + 1) as f32;
                    p / (1.0 + p)
                })
                .collect();
            (fold_type, fold_mod, tag_mod)
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };

        let t_len = graph.tags.len();
        let mut max_tag = -1i32;
        let mut tag_rows = Vec::with_capacity(t_len);
        let mut tag_values = Vec::with_capacity(t_len);
        let mut tag_slots = Vec::with_capacity(t_len);
        let mut tag_pos = Vec::with_capacity(t_len);
        for &[r, v, s, p] in &graph.tags {
            let vi = v as i32;
            if vi > max_tag {
                max_tag = vi;
            }
            tag_rows.push(r as i32);
            tag_values.push(vi);
            tag_slots.push(s as i32);
            tag_pos.push(p as i32);
        }

        let c_len = graph.cold_groups.len();
        let mut cold_piles = Vec::with_capacity(c_len);
        let mut cold_lens = Vec::with_capacity(c_len);
        let total_members: usize = graph.cold_groups.iter().map(|(_, m)| m.len()).sum();
        let mut cold_members = Vec::with_capacity(total_members);
        for (pile_id, members) in &graph.cold_groups {
            cold_piles.push(*pile_id);
            cold_lens.push(members.len() as i32);
            cold_members.extend(members.iter().map(|&r| r as i32));
        }

        Self {
            fold_src,
            fold_dst,
            fold_kind,
            fold_pos,
            fold_type,
            fold_mod,
            max_tag,
            tag_rows,
            tag_values,
            tag_slots,
            tag_pos,
            tag_mod,
            cold_piles,
            cold_lens,
            cold_members,
            hot_rows,
        }
    }

    pub(crate) fn heap_bytes(&self) -> usize {
        vec_bytes(&self.fold_src)
            + vec_bytes(&self.fold_dst)
            + vec_bytes(&self.fold_kind)
            + vec_bytes(&self.fold_pos)
            + vec_bytes(&self.fold_type)
            + vec_bytes(&self.fold_mod)
            + vec_bytes(&self.tag_rows)
            + vec_bytes(&self.tag_values)
            + vec_bytes(&self.tag_slots)
            + vec_bytes(&self.tag_pos)
            + vec_bytes(&self.tag_mod)
            + vec_bytes(&self.cold_piles)
            + vec_bytes(&self.cold_lens)
            + vec_bytes(&self.cold_members)
            + vec_bytes(&self.hot_rows)
    }
}

pub(crate) struct CompiledEncoding {
    pub(crate) row_count: usize,
    pub(crate) inputs: Option<Vec<i32>>,
    pub(crate) outputs: Option<Vec<i32>>,
    pub(crate) graph: CompiledGraph,
}

impl CompiledEncoding {
    pub(crate) fn from_encoding(
        encoding: &Encoding,
        fold_ids: &[i32],
        total_rows: usize,
    ) -> Self {
        let inputs = encoding
            .inputs
            .as_ref()
            .map(|r| r.iter().map(|&x| x as i32).collect::<Vec<_>>());
        let outputs = encoding
            .outputs
            .as_ref()
            .map(|r| r.iter().map(|&x| x as i32).collect::<Vec<_>>());
        let row_count = inputs.as_ref().map_or(total_rows, Vec::len);
        let hot_rows = if encoding.graph.cold_groups.is_empty() {
            Vec::new()
        } else {
            match &outputs {
                Some(rows) => rows.clone(),
                None => (0..row_count as i32).collect(),
            }
        };
        let graph = CompiledGraph::from_graph(&encoding.graph, Some(fold_ids), hot_rows);
        Self {
            row_count,
            inputs,
            outputs,
            graph,
        }
    }

    pub(crate) fn heap_bytes(&self) -> usize {
        self.inputs.as_ref().map_or(0, vec_bytes)
            + self.outputs.as_ref().map_or(0, vec_bytes)
            + self.graph.heap_bytes()
    }

    pub(crate) fn publish(self, frame: &Published) -> Option<Arc<Self>> {
        let size = std::mem::size_of::<Self>() + self.heap_bytes();
        let arc = Arc::new(self);
        frame.retain(Arc::clone(&arc), size)?;
        Some(arc)
    }
}

pub(crate) struct CompiledLayout {
    pub(crate) layout: Layout,
    pub(crate) layout_graph: CompiledGraph,
    pub(crate) actor: Arc<CompiledEncoding>,
    pub(crate) routes: Option<Arc<ActionRoutesData>>,
    pub(crate) csr: Option<Box<[u32]>>,
}

impl CompiledLayout {
    /// Opening and successor decisions publish one layout, compiled actor
    /// graph, legal routes and optional row selection under the same charge.
    pub(crate) fn root(frame: &Frame, policy: &ScenePolicy, depth: usize) -> Result<Self, String> {
        let layout = Layout::new(frame, policy, depth);
        let actor_enc = layout.actor();
        let layout_graph = CompiledGraph::from_graph(&layout.graph, None, Vec::new());
        let actor = Arc::new(CompiledEncoding::from_encoding(
            &actor_enc,
            &layout.fold_ids,
            layout.positions.len(),
        ));

        let mut routes = None;
        let mut csr = None;
        if !frame.operations.is_empty() {
            let route_data = build_routes(frame, Some(&layout), &policy.routes, None)
                .ok_or("Invalid native root action routes")?;
            let has_routes = !route_data.is_empty();
            if has_routes {
                routes = Some(Arc::new(route_data));
            }
            if let Some(inputs) = &actor_enc.inputs {
                let selected = select_indices(&frame.rows, inputs)
                    .ok_or("Invalid native root recipe rows")?;
                if has_routes {
                    csr = Some(selected);
                }
            }
        }
        Ok(Self {
            layout,
            layout_graph,
            actor,
            routes,
            csr,
        })
    }

    pub(crate) fn encode(&self, targets: Option<&[i64]>) -> Result<Arc<CompiledEncoding>, String> {
        match targets {
            None => Ok(Arc::clone(&self.actor)),
            Some(rows) => {
                if rows
                    .iter()
                    .any(|&r| !matches!(self.layout.positions.get(r as usize), Some(&p) if p >= 0))
                {
                    return Err("Scene target must be visible".into());
                }
                let encoding = self.layout.target(rows);
                Ok(Arc::new(CompiledEncoding::from_encoding(
                    &encoding,
                    &self.layout.fold_ids,
                    self.layout.positions.len(),
                )))
            }
        }
    }

    pub(crate) fn heap_bytes(&self) -> usize {
        let graph = &self.layout.graph;
        vec_bytes(&self.layout.positions)
            + vec_bytes(&self.layout.actions)
            + self.layout.actor_inputs.as_ref().map_or(0, vec_bytes)
            + self.layout.retained.as_ref().map_or(0, vec_bytes)
            + vec_bytes(&graph.folds)
            + vec_bytes(&graph.tags)
            + vec_bytes(&graph.cold_groups)
            + graph
                .cold_groups
                .iter()
                .map(|(_, m)| vec_bytes(m))
                .sum::<usize>()
            + self.layout_graph.heap_bytes()
            + std::mem::size_of::<CompiledEncoding>()
            + self.actor.heap_bytes()
            + self.routes.as_ref().map_or(0, |r| r.heap_bytes())
            + self
                .csr
                .as_ref()
                .map_or(0, |c| c.len() * std::mem::size_of::<u32>())
    }

    pub(crate) fn publish(self, frame: &Published) -> Option<Arc<Self>> {
        let size = std::mem::size_of::<Self>() + self.heap_bytes();
        let arc = Arc::new(self);
        frame.retain(Arc::clone(&arc), size)?;
        Some(arc)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_policy() -> ScenePolicy {
        ScenePolicy {
            combat_section: 1,
            map_nodes_section: 3,
            combat_hidden_sections: vec![2, 3, 9],
            noncombat_hidden_sections: Vec::new(),
            target_preview_role: 4,
            map_origin_relation: 5,
            map_child_relation: 6,
            preview_source_edges: vec![7],
            preview_target_edges: vec![8],
            owner_bind_kinds: vec![10, 11, 12, 13, 14, 19, 20, 21, 22, 23, 24],
            leaf_fold_kinds: vec![15, 16, 17, 18],
            cold_pool_slots: 2,
            cold_pool_sections: Vec::new(),
            combat_cold_sections: Vec::new(),
            noncombat_cold_sections: Vec::new(),
            count_fold_sections: Vec::new(),
            routes: crate::training::routes::Symbols {
                travel: 26,
                row: 27,
                col: 28,
            },
        }
    }

    #[test]
    fn combat_prunes_dead_details_and_run_memory_but_folds_hidden_preview() {
        let policy = test_policy();
        let mut frame = Frame::default();
        frame.rows.offsets.resize(11, 0);
        frame.sections = vec![[1, 1], [2, 1], [9, 1], [0, 7]];
        frame.edges = vec![
            [1, 3, 15, -1],
            [0, 4, 10, -1],
            [4, 5, 11, -1],
            [4, 6, 15, 0],
            [4, 7, 16, 1],
            [8, 4, 7, -1],
            [8, 9, 15, -1],
        ];
        frame.operands = vec![[0, 4, 0, 8]];
        let layout = Layout::new(&frame, &policy, 2);
        assert_eq!(layout.positions, [0, -1, -1, -1, 1, 2, -1, -1, -1, -1]);
        assert_eq!(
            layout.graph.tags,
            [
                [0, 0, 0, -1],
                [4, 0, 1, -1],
                [4, 1, 2, -1],
                [5, 1, 3, -1]
            ]
        );
        let actor = layout.actor();
        assert_eq!(actor.inputs.unwrap(), [0, 4, 5, 6, 7, 8, 9]);
        assert_eq!(
            actor.graph.folds,
            vec![[1, 3, 15, 0], [1, 4, 16, 1], [5, 6, 15, -1]]
        );
        let target = layout.target(&[4]);
        assert_eq!(target.inputs.unwrap(), [4, 6, 7]);
        assert_eq!(target.outputs.unwrap(), [0]);
        assert_eq!(target.graph.folds, vec![[0, 1, 15, 0], [0, 2, 16, 1]]);
        assert_eq!(target.graph.tags, [[0, 0, 1, -1], [0, 1, 2, -1]]);
    }

    #[test]
    fn map_depth_starts_before_floor_one_until_origin_is_known() {
        let policy = test_policy();
        let mut frame = Frame::default();
        frame.rows.offsets.resize(7, 0);
        frame.sections = vec![[0, 1], [3, 5]];
        frame.edges = vec![[1, 2, 6, -1], [2, 3, 6, -1], [3, 4, 6, -1], [4, 5, 6, -1]];
        assert_eq!(Layout::new(&frame, &policy, 0).retained.unwrap(), [0]);
        assert_eq!(
            Layout::new(&frame, &policy, 2).retained.unwrap(),
            [0, 1, 2]
        );
        frame.edges.push([0, 2, 5, -1]);
        let layout = Layout::new(&frame, &policy, 2);
        assert_eq!(layout.retained.unwrap(), [0, 2, 3, 4]);
        frame.operands.push([0, 0, 0, 3]);
        let travel = Layout::new(&frame, &policy, 0);
        let map = travel.target(&[5, 2, 5]);
        assert_eq!(map.inputs.unwrap(), [2, 5]);
        assert_eq!(map.outputs.unwrap(), [1, 0, 1]);
    }
}
