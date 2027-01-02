//! Act-invariant map topology, base node attributes (`current: false, visited: false`),
//! multi-layer WingedBoots reverse DP tables, and per-room `StaticMap` summaries.

use serde_json::{Map, Value};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

static STATIC_MAP_GEN: AtomicU64 = AtomicU64::new(1);

/// Act-invariant map topology, base node attributes (`current: false, visited: false`)
/// and reverse DP tables cached by `(map_identity, winged_boots_remaining)`.
pub struct ActMapTopology {
    pub boots_remaining: usize,
    pub base_entities: Vec<Map<String, Value>>,
    pub relations: Vec<(String, String, String)>,
    ordered: Vec<u16>,
    coords: Vec<sts2_core::map::MapCoord>,
    coord_to_u: HashMap<sts2_core::map::MapCoord, usize>,
    point_types: Vec<sts2_core::map::MapPointType>,
    children: Vec<Vec<usize>>,
    in_deg: Vec<usize>,
    self_flags: Vec<[u32; 5]>,
    is_grid_live: Vec<bool>,
    row_nodes: HashMap<i32, Vec<usize>>,
    start_id: Option<u16>,
    start_coord: Option<sts2_core::map::MapCoord>,
    dp_floors: Vec<Vec<u32>>,
    dp_min: Vec<Vec<[u32; 5]>>,
    dp_max: Vec<Vec<[u32; 5]>>,
    dp_boss: Vec<Vec<Option<String>>>,
}

impl ActMapTopology {
    fn empty(boots_remaining: usize) -> Arc<Self> {
        Arc::new(Self {
            boots_remaining,
            base_entities: Vec::new(),
            relations: Vec::new(),
            ordered: Vec::new(),
            coords: Vec::new(),
            coord_to_u: HashMap::new(),
            point_types: Vec::new(),
            children: Vec::new(),
            in_deg: Vec::new(),
            self_flags: Vec::new(),
            is_grid_live: Vec::new(),
            row_nodes: HashMap::new(),
            start_id: None,
            start_coord: None,
            dp_floors: Vec::new(),
            dp_min: Vec::new(),
            dp_max: Vec::new(),
            dp_boss: Vec::new(),
        })
    }

    #[cfg(test)]
    pub(crate) fn from_test_nodes(
        base_entities: Vec<Map<String, Value>>,
        relations: Vec<(String, String, String)>,
    ) -> Arc<Self> {
        Arc::new(Self {
            boots_remaining: 0,
            base_entities,
            relations,
            ordered: Vec::new(),
            coords: Vec::new(),
            coord_to_u: HashMap::new(),
            point_types: Vec::new(),
            children: Vec::new(),
            in_deg: Vec::new(),
            self_flags: Vec::new(),
            is_grid_live: Vec::new(),
            row_nodes: HashMap::new(),
            start_id: None,
            start_coord: None,
            dp_floors: Vec::new(),
            dp_min: Vec::new(),
            dp_max: Vec::new(),
            dp_boss: Vec::new(),
        })
    }

    #[inline]
    fn can_fly_from(&self, u: usize) -> bool {
        Some(self.ordered[u]) != self.start_id
            && self.is_grid_live[u]
            && self.row_nodes.contains_key(&(self.coords[u].row + 1))
    }

    pub(crate) fn build(run: &sts2_core::runstate::RunState) -> Arc<Self> {
        let boots_remaining: usize = if run.owns_active_relic(sts2_core::RelicId::WingedBoots) {
            sts2_core::runstate::RunState::WINGED_BOOTS_MAX_USES
                .saturating_sub(run.winged_boots_off_path_used) as usize
        } else {
            0
        };
        let Some(map) = run.current_act_map.as_ref() else {
            return Self::empty(boots_remaining);
        };
        let special = [map.start, map.boss, map.second_boss];
        let ordered: Vec<u16> = map
            .grid
            .values()
            .copied()
            .filter(|id| !special.contains(&Some(*id)))
            .chain(special.into_iter().flatten())
            .collect();
        let n = ordered.len();
        if n == 0 {
            return Self::empty(boots_remaining);
        }

        let mut id_to_idx: HashMap<u16, usize> = HashMap::with_capacity(n);
        for (i, &id) in ordered.iter().enumerate() {
            id_to_idx.insert(id, i);
        }

        let rooms = run.generated_rooms.get(usize::from(run.act_index) - 1);
        let fur_coat = map.marked_coords_for(sts2_core::RelicId::FurCoat);
        let has_spoils = run
            .master_deck
            .iter()
            .any(|c| c.card_id == sts2_core::cards::CardId::SpoilsMap);
        let start_id = map.start;
        let start_coord = map.start.map(|id| map.points[usize::from(id)].coord);

        let mut refs: Vec<String> = Vec::with_capacity(n);
        for &id in &ordered {
            let coord = map.points[usize::from(id)].coord;
            refs.push(format!("map:{}:{}", coord.col, coord.row));
        }

        let mut base_entities = Vec::with_capacity(n);
        let mut relations = Vec::new();
        let mut children = vec![Vec::<usize>::new(); n];
        let mut parents = vec![Vec::<usize>::new(); n];
        let mut in_deg = vec![0usize; n];
        let mut out_deg = vec![0usize; n];
        let mut self_flags = Vec::with_capacity(n);
        let mut point_types = Vec::with_capacity(n);
        let mut act_boss: Vec<Option<String>> = vec![None; n];

        for (u, &id) in ordered.iter().enumerate() {
            let point = &map.points[usize::from(id)];
            let coord = point.coord;
            let mut node = Map::with_capacity(16);
            node.insert("ref".into(), Value::from(refs[u].clone()));
            node.insert("entity_type".into(), Value::from("map_node"));
            node.insert(
                "content_id".into(),
                Value::from(format!("{:?}", point.point_type)),
            );
            node.insert("floor".into(), Value::from(coord.row));
            node.insert("col".into(), Value::from(coord.col));
            node.insert("current".into(), Value::from(false));
            node.insert("visited".into(), Value::from(false));
            node.insert(
                "quest_marker".into(),
                Value::from(
                    !map.restored
                        && (fur_coat.contains(&coord)
                            || has_spoils && run.spoils_quest_coord == Some(coord)),
                ),
            );
            let boss = if Some(id) == map.boss {
                rooms.map(|r| r.boss_id)
            } else if Some(id) == map.second_boss {
                rooms.and_then(|r| r.second_boss_id)
            } else {
                None
            };
            if let Some(encounter) = boss {
                let enc = format!("ENCOUNTER.{encounter}");
                if point.point_type == sts2_core::map::MapPointType::Boss {
                    act_boss[u] = Some(enc.clone());
                }
                node.insert("encounter".into(), Value::from(enc));
            }
            base_entities.push(node);
            point_types.push(point.point_type);
            self_flags.push(point_type_flags(point.point_type));

            for &child in &point.children {
                let dest = map.points[usize::from(child)].coord;
                if special.contains(&Some(child)) || map.grid.get(&dest) == Some(&child) {
                    if let Some(&v) = id_to_idx.get(&child) {
                        relations.push((refs[u].clone(), refs[v].clone(), "map_edge".to_owned()));
                        if u != v {
                            children[u].push(v);
                            parents[v].push(u);
                            out_deg[u] += 1;
                            in_deg[v] += 1;
                        }
                    }
                }
            }
        }

        let mut queue = std::collections::VecDeque::new();
        for u in 0..n {
            if out_deg[u] == 0 {
                queue.push_back(u);
            }
        }
        let mut order = Vec::with_capacity(n);
        while let Some(u) = queue.pop_front() {
            order.push(u);
            for &p in &parents[u] {
                out_deg[p] -= 1;
                if out_deg[p] == 0 {
                    queue.push_back(p);
                }
            }
        }
        if order.len() < n {
            let mut seen = vec![false; n];
            for &u in &order {
                seen[u] = true;
            }
            for u in 0..n {
                if !seen[u] {
                    order.push(u);
                }
            }
        }

        let mut floors_to_boss = vec![0u32; n];
        let mut min_counts = vec![[0u32; 5]; n];
        let mut max_counts = vec![[0u32; 5]; n];
        let mut floors_to_next_rest = vec![u32::MAX; n];
        let mut floors_to_next_elite = vec![u32::MAX; n];
        let mut next_has = vec![[false; 4]; n]; // [rest, elite, shop, event]

        for &u in &order {
            if children[u].is_empty() {
                continue;
            }
            let mut best_floors = 0u32;
            let mut lo = [u32::MAX; 5];
            let mut hi = [0u32; 5];
            let mut best_rest = u32::MAX;
            let mut best_elite = u32::MAX;
            let mut nh = [false; 4];
            for &v in &children[u] {
                best_floors = best_floors.max(1 + floors_to_boss[v]);
                for k in 0..5 {
                    lo[k] = lo[k].min(self_flags[v][k] + min_counts[v][k]);
                    hi[k] = hi[k].max(self_flags[v][k] + max_counts[v][k]);
                }
                match point_types[v] {
                    sts2_core::map::MapPointType::RestSite => {
                        nh[0] = true;
                        best_rest = 1;
                    }
                    sts2_core::map::MapPointType::Elite => {
                        nh[1] = true;
                        best_elite = 1;
                    }
                    sts2_core::map::MapPointType::Shop => nh[2] = true,
                    sts2_core::map::MapPointType::Unknown => nh[3] = true,
                    _ => {}
                }
                if floors_to_next_rest[v] < u32::MAX {
                    best_rest = best_rest.min(1 + floors_to_next_rest[v]);
                }
                if floors_to_next_elite[v] < u32::MAX {
                    best_elite = best_elite.min(1 + floors_to_next_elite[v]);
                }
                if act_boss[u].is_none() {
                    act_boss[u] = act_boss[v].clone();
                }
            }
            floors_to_boss[u] = best_floors;
            min_counts[u] = lo;
            max_counts[u] = hi;
            floors_to_next_rest[u] = best_rest;
            floors_to_next_elite[u] = best_elite;
            next_has[u] = nh;
        }

        for u in 0..n {
            insert_dp_fields(
                &mut base_entities[u],
                floors_to_boss[u],
                min_counts[u],
                max_counts[u],
            );
            base_entities[u].insert("next_has_rest".into(), Value::from(next_has[u][0]));
            base_entities[u].insert("next_has_elite".into(), Value::from(next_has[u][1]));
            base_entities[u].insert("next_has_shop".into(), Value::from(next_has[u][2]));
            base_entities[u].insert("next_has_event".into(), Value::from(next_has[u][3]));
            if floors_to_next_rest[u] < u32::MAX {
                base_entities[u].insert(
                    "floors_to_next_rest".into(),
                    Value::from(floors_to_next_rest[u]),
                );
            }
            if floors_to_next_elite[u] < u32::MAX {
                base_entities[u].insert(
                    "floors_to_next_elite".into(),
                    Value::from(floors_to_next_elite[u]),
                );
            }
        }

        let mut coord_to_u: HashMap<sts2_core::map::MapCoord, usize> = HashMap::with_capacity(n);
        let mut row_nodes: HashMap<i32, Vec<usize>> = HashMap::new();
        let mut is_grid_live = vec![false; n];
        let mut coords = Vec::with_capacity(n);
        for (u, &id) in ordered.iter().enumerate() {
            let coord = map.points[usize::from(id)].coord;
            coords.push(coord);
            coord_to_u.insert(coord, u);
            let live = map.grid.get(&coord) == Some(&id);
            is_grid_live[u] = live;
            if live {
                row_nodes.entry(coord.row).or_default().push(u);
            }
        }
        let can_fly_from = |u: usize| -> bool {
            Some(ordered[u]) != start_id
                && is_grid_live[u]
                && row_nodes.contains_key(&(coords[u].row + 1))
        };

        // Multi-layer reverse DP over remaining WingedBoots uses (layer 0 reuses the base DAG DP).
        let mut dp_floors: Vec<Vec<u32>> = Vec::with_capacity(boots_remaining + 1);
        let mut dp_min: Vec<Vec<[u32; 5]>> = Vec::with_capacity(boots_remaining + 1);
        let mut dp_max: Vec<Vec<[u32; 5]>> = Vec::with_capacity(boots_remaining + 1);
        let mut dp_boss: Vec<Vec<Option<String>>> = Vec::with_capacity(boots_remaining + 1);
        dp_floors.push(floors_to_boss);
        dp_min.push(min_counts);
        dp_max.push(max_counts);
        dp_boss.push(act_boss);

        if boots_remaining > 0 {
            let mut row_desc: Vec<usize> = (0..n).collect();
            row_desc.sort_by(|&a, &b| coords[b].row.cmp(&coords[a].row).then(a.cmp(&b)));
            for b in 1..=boots_remaining {
                let mut f_layer = dp_floors[b - 1].clone();
                let mut lo_layer = dp_min[b - 1].clone();
                let mut hi_layer = dp_max[b - 1].clone();
                let mut boss_layer = dp_boss[b - 1].clone();
                for &u in &row_desc {
                    let mut best_floors = 0u32;
                    let mut lo = [u32::MAX; 5];
                    let mut hi = [0u32; 5];
                    let mut boss = boss_layer[u].clone();
                    let mut has_edge = false;
                    for &v in &children[u] {
                        has_edge = true;
                        best_floors = best_floors.max(1 + f_layer[v]);
                        for k in 0..5 {
                            lo[k] = lo[k].min(self_flags[v][k] + lo_layer[v][k]);
                            hi[k] = hi[k].max(self_flags[v][k] + hi_layer[v][k]);
                        }
                        if boss.is_none() {
                            boss = boss_layer[v].clone();
                        }
                    }
                    if can_fly_from(u) {
                        if let Some(next_row) = row_nodes.get(&(coords[u].row + 1)) {
                            for &v in next_row {
                                if children[u].contains(&v) {
                                    continue;
                                }
                                has_edge = true;
                                best_floors = best_floors.max(1 + dp_floors[b - 1][v]);
                                for k in 0..5 {
                                    lo[k] = lo[k].min(self_flags[v][k] + dp_min[b - 1][v][k]);
                                    hi[k] = hi[k].max(self_flags[v][k] + dp_max[b - 1][v][k]);
                                }
                                if boss.is_none() {
                                    boss = dp_boss[b - 1][v].clone();
                                }
                            }
                        }
                    }
                    if has_edge {
                        f_layer[u] = best_floors;
                        lo_layer[u] = lo;
                        hi_layer[u] = hi;
                        boss_layer[u] = boss;
                    }
                }
                dp_floors.push(f_layer);
                dp_min.push(lo_layer);
                dp_max.push(hi_layer);
                dp_boss.push(boss_layer);
            }
        }

        Arc::new(Self {
            boots_remaining,
            base_entities,
            relations,
            ordered,
            coords,
            coord_to_u,
            point_types,
            children,
            in_deg,
            self_flags,
            is_grid_live,
            row_nodes,
            start_id,
            start_coord,
            dp_floors,
            dp_min,
            dp_max,
            dp_boss,
        })
    }
}

pub struct StaticMap {
    pub unique_id: u64,
    pub topology: Arc<ActMapTopology>,
    pub current_idx: Option<usize>,
    pub visited: Vec<bool>,
    pub summary: Option<Map<String, Value>>,
    pub reachable: Arc<Vec<bool>>,
    pub macro_summary: (u32, u32, u32, u32),
}

impl StaticMap {
    #[inline]
    pub fn len(&self) -> usize {
        self.topology.base_entities.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.topology.base_entities.is_empty()
    }

    #[inline]
    pub fn base_entities(&self) -> &[Map<String, Value>] {
        &self.topology.base_entities
    }

    #[cfg(test)]
    pub(crate) fn from_test_nodes(
        unique_id: u64,
        _identity_id: u64,
        mut entities_maps: Vec<Map<String, Value>>,
        relations: Vec<(String, String, String)>,
        summary: Option<Map<String, Value>>,
        reachable: Arc<Vec<bool>>,
        macro_summary: (u32, u32, u32, u32),
    ) -> Arc<Self> {
        let mut current_idx = None;
        let mut visited = Vec::with_capacity(entities_maps.len());
        for (i, node) in entities_maps.iter_mut().enumerate() {
            if node.get("current") == Some(&Value::Bool(true)) {
                if current_idx.is_none() {
                    current_idx = Some(i);
                }
                node.insert("current".into(), Value::from(false));
            }
            let is_vis = node.get("visited") == Some(&Value::Bool(true));
            visited.push(is_vis);
            if is_vis {
                node.insert("visited".into(), Value::from(false));
            }
        }
        let topology = ActMapTopology::from_test_nodes(entities_maps, relations);
        Arc::new(Self {
            unique_id,
            topology,
            current_idx,
            visited,
            summary,
            reachable,
            macro_summary,
        })
    }
}

pub(crate) fn point_type_flags(pt: sts2_core::map::MapPointType) -> [u32; 5] {
    use sts2_core::map::MapPointType;
    match pt {
        MapPointType::Elite => [1, 0, 0, 0, 0],
        MapPointType::RestSite => [0, 1, 0, 0, 0],
        MapPointType::Shop => [0, 0, 1, 0, 0],
        MapPointType::Unknown => [0, 0, 0, 1, 0],
        MapPointType::Treasure => [0, 0, 0, 0, 1],
        _ => [0, 0, 0, 0, 0],
    }
}

fn insert_dp_fields(
    target: &mut Map<String, Value>,
    floors_to_boss: u32,
    min_counts: [u32; 5],
    max_counts: [u32; 5],
) {
    const MIN_KEYS: [&str; 5] = [
        "min_elites",
        "min_rests",
        "min_shops",
        "min_events",
        "min_treasures",
    ];
    const MAX_KEYS: [&str; 5] = [
        "max_elites",
        "max_rests",
        "max_shops",
        "max_events",
        "max_treasures",
    ];
    target.insert("floors_to_boss".into(), Value::from(floors_to_boss));
    for k in 0..5 {
        target.insert(MIN_KEYS[k].into(), Value::from(min_counts[k]));
        target.insert(MAX_KEYS[k].into(), Value::from(max_counts[k]));
    }
}

#[cfg(test)]
pub(crate) fn build_static_map_from_run(
    run: &sts2_core::runstate::RunState,
    _identity_id: u64,
) -> Arc<StaticMap> {
    let topo = ActMapTopology::build(run);
    build_static_map_from_topology(&topo, run, None)
}

pub(crate) fn build_static_map_from_topology(
    topo: &Arc<ActMapTopology>,
    run: &sts2_core::runstate::RunState,
    legal_first_hop: Option<&[sts2_core::map::MapCoord]>,
) -> Arc<StaticMap> {
    let n = topo.base_entities.len();
    if n == 0 {
        let unique_id = STATIC_MAP_GEN.fetch_add(1, Ordering::Relaxed);
        return Arc::new(StaticMap {
            unique_id,
            topology: Arc::clone(topo),
            current_idx: None,
            visited: Vec::new(),
            summary: None,
            reachable: Arc::new(Vec::new()),
            macro_summary: (0, 0, 0, 0),
        });
    }

    let entered = run.act_index == 1 || run.act_floor > 0;
    let current = run
        .current_room
        .and_then(|r| r.map_coord)
        .or_else(|| run.visited_map_coords.last().copied())
        .or_else(|| entered.then_some(topo.start_coord).flatten());
    let origin_idx = current.and_then(|coord| topo.coord_to_u.get(&coord).copied());

    let mut visited = vec![false; n];
    if entered {
        if let Some(sc) = topo.start_coord {
            if let Some(&u) = topo.coord_to_u.get(&sc) {
                visited[u] = true;
            }
        }
    }
    for &coord in &run.visited_map_coords {
        if let Some(&u) = topo.coord_to_u.get(&coord) {
            visited[u] = true;
        }
    }

    let boots_remaining = topo.boots_remaining;
    let mut summary = Map::new();
    summary.insert("entity_type".into(), Value::from("map_summary"));
    summary.insert("ref".into(), Value::from("map_summary"));
    let summary_floors_to_boss: u32;
    let mut visited_state = vec![vec![false; boots_remaining + 1]; n];
    let mut bfs: std::collections::VecDeque<(usize, usize, u32)> =
        std::collections::VecDeque::new();
    let mut next_has_rest = false;
    let mut next_has_elite = false;
    let mut next_has_shop = false;
    let mut next_has_event = false;
    let summary_origin = origin_idx
        .or_else(|| topo.start_coord.and_then(|coord| topo.coord_to_u.get(&coord).copied()));
    if let Some(origin) = summary_origin {
        // Derive legal first-hop transitions (node, remaining_boots_after_hop).
        let mut first_hops: Vec<(usize, usize)> = Vec::new();
        if let Some(legal_coords) = legal_first_hop {
            for &coord in legal_coords {
                let Some(&v) = topo.coord_to_u.get(&coord) else {
                    continue;
                };
                let rem_after = if topo.children[origin].contains(&v) {
                    boots_remaining
                } else {
                    boots_remaining.saturating_sub(1)
                };
                if !first_hops.iter().any(|&(node, _)| node == v) {
                    first_hops.push((v, rem_after));
                }
            }
        } else {
            for &v in &topo.children[origin] {
                first_hops.push((v, boots_remaining));
            }
            if boots_remaining > 0 && topo.can_fly_from(origin) {
                if let Some(next_row) = topo.row_nodes.get(&(topo.coords[origin].row + 1)) {
                    for &v in next_row {
                        if !topo.children[origin].contains(&v) {
                            first_hops.push((v, boots_remaining - 1));
                        }
                    }
                }
            }
        }

        if first_hops.is_empty() {
            summary_floors_to_boss = topo.dp_floors[boots_remaining][origin];
            insert_dp_fields(
                &mut summary,
                topo.dp_floors[boots_remaining][origin],
                topo.dp_min[boots_remaining][origin],
                topo.dp_max[boots_remaining][origin],
            );
            if let Some(boss) = &topo.dp_boss[boots_remaining][origin] {
                summary.insert("encounter".into(), Value::from(boss.as_str()));
            }
        } else {
            let mut best_floors = 0u32;
            let mut lo = [u32::MAX; 5];
            let mut hi = [0u32; 5];
            let mut boss_id = topo.dp_boss[boots_remaining][origin].clone();
            for &(v, rem_after) in &first_hops {
                match topo.point_types[v] {
                    sts2_core::map::MapPointType::RestSite => next_has_rest = true,
                    sts2_core::map::MapPointType::Elite => next_has_elite = true,
                    sts2_core::map::MapPointType::Shop => next_has_shop = true,
                    sts2_core::map::MapPointType::Unknown => next_has_event = true,
                    _ => {}
                }
                best_floors = best_floors.max(1 + topo.dp_floors[rem_after][v]);
                for k in 0..5 {
                    lo[k] = lo[k].min(topo.self_flags[v][k] + topo.dp_min[rem_after][v][k]);
                    hi[k] = hi[k].max(topo.self_flags[v][k] + topo.dp_max[rem_after][v][k]);
                }
                if boss_id.is_none() {
                    boss_id = topo.dp_boss[rem_after][v].clone();
                }
                if !visited_state[v][rem_after] {
                    visited_state[v][rem_after] = true;
                    bfs.push_back((v, rem_after, 1));
                }
            }
            summary_floors_to_boss = best_floors;
            insert_dp_fields(&mut summary, best_floors, lo, hi);
            if let Some(boss) = boss_id {
                summary.insert("encounter".into(), Value::from(boss));
            }
        }
        if let Some(floor) = topo.base_entities[origin].get("floor") {
            summary.insert("floor".into(), floor.clone());
        }
    } else {
        let roots: Vec<usize> = (0..n).filter(|&u| topo.in_deg[u] == 0).collect();
        let candidates: Vec<usize> = if roots.is_empty() {
            (0..n).collect()
        } else {
            roots
        };
        let mut best_floors = 0u32;
        let mut lo = [u32::MAX; 5];
        let mut hi = [0u32; 5];
        let mut boss_id: Option<String> = None;
        for &r in &candidates {
            match topo.point_types[r] {
                sts2_core::map::MapPointType::RestSite => next_has_rest = true,
                sts2_core::map::MapPointType::Elite => next_has_elite = true,
                sts2_core::map::MapPointType::Shop => next_has_shop = true,
                sts2_core::map::MapPointType::Unknown => next_has_event = true,
                _ => {}
            }
            best_floors = best_floors.max(topo.dp_floors[boots_remaining][r]);
            for k in 0..5 {
                lo[k] = lo[k].min(topo.self_flags[r][k] + topo.dp_min[boots_remaining][r][k]);
                hi[k] = hi[k].max(topo.self_flags[r][k] + topo.dp_max[boots_remaining][r][k]);
            }
            if boss_id.is_none() {
                boss_id = topo.dp_boss[boots_remaining][r].clone();
            }
            if !visited_state[r][boots_remaining] {
                visited_state[r][boots_remaining] = true;
                bfs.push_back((r, boots_remaining, 1));
            }
        }
        summary_floors_to_boss = best_floors;
        insert_dp_fields(&mut summary, best_floors, lo, hi);
        if let Some(boss) = boss_id {
            summary.insert("encounter".into(), Value::from(boss));
        }
    }
    let mut floors_to_next_rest = u32::MAX;
    let mut floors_to_next_elite = u32::MAX;
    while let Some((u, rem, dist)) = bfs.pop_front() {
        if !run.visited_map_coords.contains(&topo.coords[u]) {
            match topo.point_types[u] {
                sts2_core::map::MapPointType::RestSite => {
                    floors_to_next_rest = floors_to_next_rest.min(dist);
                }
                sts2_core::map::MapPointType::Elite => {
                    floors_to_next_elite = floors_to_next_elite.min(dist);
                }
                _ => {}
            }
        }
        for &v in &topo.children[u] {
            if !visited_state[v][rem] {
                visited_state[v][rem] = true;
                bfs.push_back((v, rem, dist + 1));
            }
        }
        if rem > 0 && topo.can_fly_from(u) {
            if let Some(next_row) = topo.row_nodes.get(&(topo.coords[u].row + 1)) {
                for &v in next_row {
                    if !topo.children[u].contains(&v) && !visited_state[v][rem - 1] {
                        visited_state[v][rem - 1] = true;
                        bfs.push_back((v, rem - 1, dist + 1));
                    }
                }
            }
        }
    }
    summary.insert("next_has_rest".into(), Value::from(next_has_rest));
    summary.insert("next_has_elite".into(), Value::from(next_has_elite));
    summary.insert("next_has_shop".into(), Value::from(next_has_shop));
    summary.insert("next_has_event".into(), Value::from(next_has_event));
    if floors_to_next_rest < u32::MAX {
        summary.insert(
            "floors_to_next_rest".into(),
            Value::from(floors_to_next_rest),
        );
    }
    if floors_to_next_elite < u32::MAX {
        summary.insert(
            "floors_to_next_elite".into(),
            Value::from(floors_to_next_elite),
        );
    }
    let mut reachable: Vec<bool> = visited_state
        .iter()
        .map(|layers| layers.iter().any(|&seen| seen))
        .collect();
    let mut reachable_elites = 0u32;
    let mut reachable_rests = 0u32;
    let mut reachable_shops = 0u32;
    for u in 0..n {
        if !reachable[u] {
            continue;
        }
        if run.visited_map_coords.contains(&topo.coords[u]) {
            reachable[u] = false;
            continue;
        }
        match topo.point_types[u] {
            sts2_core::map::MapPointType::Elite => reachable_elites += 1,
            sts2_core::map::MapPointType::RestSite => reachable_rests += 1,
            sts2_core::map::MapPointType::Shop => reachable_shops += 1,
            _ => {}
        }
    }

    Arc::new(StaticMap {
        unique_id: STATIC_MAP_GEN.fetch_add(1, Ordering::Relaxed),
        topology: Arc::clone(topo),
        current_idx: origin_idx,
        visited,
        summary: Some(summary),
        reachable: Arc::new(reachable),
        macro_summary: (
            summary_floors_to_boss,
            reachable_elites,
            reachable_rests,
            reachable_shops,
        ),
    })
}
