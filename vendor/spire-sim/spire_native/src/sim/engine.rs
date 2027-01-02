use crate::sim::campaign::training::{CriticRow, StepProgress};
use crate::sim::campaign::{init_registries, Campaign};
use crate::sim::public_cards::{deck, DeckSnapshot, TypedCombatPiles};
use crate::sim::training_actions::{training_candidates, Candidate};
use crate::sim::typed::{TypedEntity, TypedRelation};
use serde_json::{Map, Value};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

static STATIC_MAP_GEN: AtomicU64 = AtomicU64::new(1);

pub struct StaticDeck {
    pub entities_maps: Vec<Map<String, Value>>,
}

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
            node.insert("content_id".into(), Value::from(format!("{:?}", point.point_type)));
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

fn static_entities(entities: &[Value]) -> Vec<Map<String, Value>> {
    entities
        .iter()
        .filter_map(Value::as_object)
        .cloned()
        .collect()
}

fn build_static_deck(snap: &DeckSnapshot) -> Arc<StaticDeck> {
    Arc::new(StaticDeck {
        entities_maps: static_entities(&snap.entities),
    })
}

fn point_type_flags(pt: sts2_core::map::MapPointType) -> [u32; 5] {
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
fn build_static_map_from_run(
    run: &sts2_core::runstate::RunState,
    _identity_id: u64,
) -> Arc<StaticMap> {
    let topo = ActMapTopology::build(run);
    build_static_map_from_topology(&topo, run, None)
}

fn build_static_map_from_topology(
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
    let mut bfs: std::collections::VecDeque<(usize, usize, u32)> = std::collections::VecDeque::new();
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
        summary.insert("floors_to_next_rest".into(), Value::from(floors_to_next_rest));
    }
    if floors_to_next_elite < u32::MAX {
        summary.insert("floors_to_next_elite".into(), Value::from(floors_to_next_elite));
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

static EPISODE_COUNTER: AtomicU64 = AtomicU64::new(1);

pub struct NativeTrainingEngine {
    pub current: Option<Campaign>,
    pub privileged: bool,
    // DecisionGate fields
    pub version: u64,
    pub decisions: u64,
    pub initialization: Option<String>,
    pub ascension: u8,
    pub episode_id: String,
    cleared_act3_first_boss: bool,
    training_candidates: Option<Arc<Vec<Candidate>>>,
    training_future: Arc<Vec<CriticRow>>,
    // Section cache (avoids rebuilding deck/map/future on unchanged steps)
    deck_ver: Option<u64>,
    deck_cache: Option<DeckSnapshot>,
    deck_static: Option<Arc<StaticDeck>>,
    map_topo_ver: Option<u64>,
    map_topo: Option<Arc<ActMapTopology>>,
    map_ver: Option<u64>,
    map_static: Option<Arc<StaticMap>>,
    future_ver: Option<u64>,
}

impl NativeTrainingEngine {
    pub fn new(privileged: bool) -> Self {
        init_registries();
        let _ = crate::sim::catalogs();
        Self {
            current: None,
            privileged,
            version: 0,
            decisions: 0,
            initialization: None,
            ascension: 10,
            episode_id: String::new(),
            cleared_act3_first_boss: false,
            training_candidates: None,
            training_future: Default::default(),
            deck_ver: None,
            deck_cache: None,
            deck_static: None,
            map_topo_ver: None,
            map_topo: None,
            map_ver: None,
            map_static: None,
            future_ver: None,
        }
    }

    fn new_episode(&mut self, initialization: Option<String>, ascension: u8) {
        self.initialization = initialization;
        self.ascension = ascension;
        let n = EPISODE_COUNTER.fetch_add(1, Ordering::Relaxed);
        self.episode_id = format!("nativeep{n:024x}");
        self.version += 1;
        self.cleared_act3_first_boss = false;
        self.training_candidates = None;
    }
}

pub(crate) fn automatic(candidates: &[Candidate]) -> bool {
    candidates.len() == 1
}

pub(crate) enum TrainingStep {
    Forced(ForcedStep),
    Observed(TrainingObservation),
}

/// Only progress and execution evidence cross an automatic boundary.
pub(crate) struct ForcedStep {
    pub progress: StepProgress,
    pub candidates: Arc<Vec<Candidate>>,
}

pub(crate) fn classify_scene_kind(in_combat: bool, phase: &str, candidates: &[Candidate]) -> u8 {
    if in_combat {
        return 0;
    }
    if phase == "map" {
        return 2;
    }
    if matches!(phase, "card_select" | "card_reward" | "bundle_select")
        || candidates.iter().any(|c| {
            matches!(
                c.verb.as_str(),
                "SELECT_ONE" | "TAKE_CARD_REWARD" | "SELECT_BUNDLE"
            )
        })
    {
        return 1;
    }
    3
}

/// A transient view for the numerical encoder. Published fields remain
/// heterogeneous, as required by the installed vocabulary. The command,
/// boundary, candidates, static versions and Critic never use a JSON packet.
#[derive(Default)]
pub(crate) struct TrainingObservation {
    pub progress: StepProgress,
    pub victory: Option<bool>,
    pub terminal_hp_fraction: Option<f32>,
    pub cleared_act3_first_boss: bool,
    pub in_combat: bool,
    pub scene_kind: u8,
    pub typed_entities: Vec<TypedEntity>,
    pub entities: Vec<Map<String, Value>>,
    pub combat_piles: TypedCombatPiles,
    pub combat_insert_pos: usize,
    pub relations: Vec<TypedRelation>,
    pub selection: Value,
    pub candidates: Arc<Vec<Candidate>>,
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
        let ch = if character.starts_with("CHARACTER.") {
            character.to_owned()
        } else {
            format!("CHARACTER.{}", character.to_uppercase())
        };
        self.current = Some(Campaign::reset_training(
            &ch,
            seed,
            ascension,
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
        previous.get(index).ok_or("Candidate index out of range")?;
        let progress = self
            .current
            .as_mut()
            .ok_or("No active campaign")?
            .advance_training(index)?;
        self.version += 1;
        self.training_observation(progress)
    }

    fn check_replay_control(
        cancel: Option<&std::sync::atomic::AtomicBool>,
        deadline: Option<std::time::Instant>,
    ) -> Result<(), String> {
        if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
            return Err("fork prefix replay cancelled".into());
        }
        if deadline.is_some_and(|d| std::time::Instant::now() >= d) {
            return Err("fork prefix replay timed out".into());
        }
        Ok(())
    }

    fn prepare_step_candidates(
        &mut self,
        build_deck_static: bool,
    ) -> Result<
        (
            crate::sim::campaign::training::Decision,
            TypedCombatPiles,
            usize,
            bool,
            Arc<Vec<Candidate>>,
            Value,
            crate::sim::training_actions::ActionIndex,
            crate::sim::campaign::training::Versions,
        ),
        String,
    > {
        let campaign = self.current.as_ref().ok_or("No active campaign")?;
        let versions = campaign.training_versions(build_deck_static && self.privileged);
        if self.deck_ver != Some(versions.deck) || (build_deck_static && self.deck_static.is_none()) {
            let snapshot = deck(&campaign.training_deck())?;
            self.deck_static = build_deck_static.then(|| build_static_deck(&snapshot));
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
            TypedCombatPiles::default()
        } else {
            crate::sim::public_cards::training_piles_typed(
                crate::sim::campaign::cards_public::training_piles(&campaign.game),
                offset,
                &mut decision.bindings.hand,
            )?
        };
        let in_combat = campaign.game.phase() == sts2_core::Phase::Combat;
        let active_combat = in_combat
            .then_some(campaign.game.combat.as_ref())
            .flatten();
        let (candidates, selection, index) =
            training_candidates(&decision, deck, &piles, active_combat)?;
        Ok((
            decision,
            piles,
            offset,
            in_combat,
            Arc::new(candidates),
            selection,
            index,
            versions,
        ))
    }

    fn advance_forced_silent(
        &mut self,
        cancel: Option<&std::sync::atomic::AtomicBool>,
        deadline: Option<std::time::Instant>,
    ) -> Result<Arc<Vec<Candidate>>, String> {
        loop {
            Self::check_replay_control(cancel, deadline)?;
            let campaign = self.current.as_ref().ok_or("No active campaign")?;
            if campaign.game.run_state.at_second_boss_point() {
                self.cleared_act3_first_boss = true;
            }
            if campaign.game.phase() == sts2_core::Phase::RunOver {
                return Err("Fork prefix terminated before fork step".into());
            }
            let (_, _, _, _, candidates, _, _, _) = self.prepare_step_candidates(false)?;
            if automatic(&candidates) {
                self.decisions += 1;
                let progress = self
                    .current
                    .as_mut()
                    .ok_or("No active campaign")?
                    .advance_training(0)?;
                if progress.boss_act == Some(3) {
                    self.cleared_act3_first_boss = true;
                }
                self.version += 1;
                continue;
            }
            self.training_candidates = Some(Arc::clone(&candidates));
            return Ok(candidates);
        }
    }

    pub(crate) fn reset_training_with_prefix(
        &mut self,
        character: &str,
        seed: &str,
        ascension: u8,
        prefix: &[usize],
        cancel: Option<&std::sync::atomic::AtomicBool>,
        deadline: Option<std::time::Instant>,
    ) -> Result<TrainingStep, String> {
        if prefix.is_empty() {
            return self.reset_training(character, seed, ascension);
        }
        self.training_candidates = None;
        self.deck_ver = None;
        self.deck_cache = None;
        self.deck_static = None;
        self.map_topo_ver = None;
        self.map_topo = None;
        self.map_ver = None;
        self.map_static = None;
        self.future_ver = None;
        let ch = if character.starts_with("CHARACTER.") {
            character.to_owned()
        } else {
            format!("CHARACTER.{}", character.to_uppercase())
        };
        self.current = Some(Campaign::reset_training(&ch, seed, ascension)?);
        self.new_episode(None, ascension);
        for &ord in prefix {
            Self::check_replay_control(cancel, deadline)?;
            let candidates = self.advance_forced_silent(cancel, deadline)?;
            if ord >= candidates.len() {
                return Err(format!(
                    "Restart prefix action {ord} out of range (len={})",
                    candidates.len()
                ));
            }
            self.training_candidates = None;
            let progress = self
                .current
                .as_mut()
                .ok_or("No active campaign")?
                .advance_training(ord)?;
            if progress.boss_act == Some(3) {
                self.cleared_act3_first_boss = true;
            }
            self.version += 1;
        }
        self.advance_forced_silent(cancel, deadline)?;
        Self::check_replay_control(cancel, deadline)?;
        self.deck_ver = None;
        self.training_observation(StepProgress::default())
    }

    pub(crate) fn replay_prefix_and_step(
        &mut self,
        character: &str,
        seed: &str,
        ascension: u8,
        prefix: &[usize],
        route: usize,
        expected_actions: usize,
        cancel: Option<&std::sync::atomic::AtomicBool>,
        deadline: Option<std::time::Instant>,
    ) -> Result<TrainingStep, String> {
        self.training_candidates = None;
        self.deck_ver = None;
        self.deck_cache = None;
        self.deck_static = None;
        self.map_topo_ver = None;
        self.map_topo = None;
        self.map_ver = None;
        self.map_static = None;
        self.future_ver = None;
        let ch = if character.starts_with("CHARACTER.") {
            character.to_owned()
        } else {
            format!("CHARACTER.{}", character.to_uppercase())
        };
        self.current = Some(Campaign::reset_training(&ch, seed, ascension)?);
        self.new_episode(None, ascension);
        for &ord in prefix {
            Self::check_replay_control(cancel, deadline)?;
            let candidates = self.advance_forced_silent(cancel, deadline)?;
            if ord >= candidates.len() {
                return Err(format!(
                    "Fork prefix action {ord} out of range (len={})",
                    candidates.len()
                ));
            }
            self.training_candidates = None;
            let progress = self
                .current
                .as_mut()
                .ok_or("No active campaign")?
                .advance_training(ord)?;
            if progress.boss_act == Some(3) {
                self.cleared_act3_first_boss = true;
            }
            self.version += 1;
        }
        let candidates = self.advance_forced_silent(cancel, deadline)?;
        if candidates.len() != expected_actions || route >= candidates.len() {
            return Err(format!(
                "Fork state candidate mismatch (got {}, expected {}, route {})",
                candidates.len(),
                expected_actions,
                route
            ));
        }
        Self::check_replay_control(cancel, deadline)?;
        // Force training_observation() to materialize deck_static on the first post-fork frame.
        self.deck_ver = None;
        self.step_training(route)
    }

    pub(crate) fn training_observation(&mut self, progress: StepProgress) -> Result<TrainingStep, String> {
        let campaign = self.current.as_ref().unwrap();
        if progress.boss_act == Some(3) || campaign.game.run_state.at_second_boss_point() {
            self.cleared_act3_first_boss = true;
        }
        if campaign.game.phase() == sts2_core::Phase::RunOver {
            let victory = campaign.game.run_state.player_won;
            let cleared_act3_first_boss = if campaign.game.run_state.ascension_level >= 10 {
                self.cleared_act3_first_boss || victory
            } else {
                victory
            };
            let terminal_hp_fraction = if victory {
                let (hp, max_hp) = campaign.game.combat.as_ref().map_or(
                    (
                        campaign.game.run_state.current_hp,
                        campaign.game.run_state.max_hp,
                    ),
                    |c| (c.player.current_hp, c.player.max_hp),
                );
                (max_hp > 0).then(|| (f64::from(hp) / f64::from(max_hp)).clamp(0.0, 1.0) as f32)
            } else {
                Some(0.0)
            };
            return Ok(TrainingStep::Observed(TrainingObservation {
                progress,
                victory: Some(victory),
                terminal_hp_fraction,
                cleared_act3_first_boss,
                ..Default::default()
            }));
        }

        let (decision, piles, offset, in_combat, candidates, selection, index, versions) =
            self.prepare_step_candidates(true)?;
        if automatic(&candidates) {
            self.decisions += 1;
            self.training_candidates = Some(candidates.clone());
            return Ok(TrainingStep::Forced(ForcedStep {
                progress,
                candidates,
            }));
        }
        let campaign = self.current.as_ref().unwrap();
        if self.map_topo_ver != Some(versions.map_topology) {
            self.map_topo = Some(ActMapTopology::build(&campaign.game.run_state));
            self.map_topo_ver = Some(versions.map_topology);
            self.map_ver = None;
        }
        if self.map_ver != Some(versions.map) {
            let legal_hops: Vec<sts2_core::map::MapCoord> = if decision.phase == "map" {
                decision
                    .legal
                    .iter()
                    .filter_map(|legal| match *legal {
                        crate::sim::campaign::training::Legal::Travel(col, row) => {
                            Some(sts2_core::map::MapCoord::new(col, row))
                        }
                        _ => None,
                    })
                    .collect()
            } else {
                Vec::new()
            };
            self.map_static = Some(build_static_map_from_topology(
                self.map_topo.as_ref().unwrap(),
                &campaign.game.run_state,
                (!legal_hops.is_empty()).then_some(legal_hops.as_slice()),
            ));
            self.map_ver = Some(versions.map);
        }
        let scene_kind = classify_scene_kind(in_combat, decision.phase, &candidates);
        let cleared_act3_first_boss =
            campaign.game.run_state.ascension_level >= 10 && self.cleared_act3_first_boss;
        let mut observation = TrainingObservation {
            progress,
            cleared_act3_first_boss,
            in_combat,
            scene_kind,
            deck: self.deck_static.clone(),
            map: self.map_static.clone(),
            deck_insert_pos: 1,
            selection,
            candidates: candidates.clone(),
            ..Default::default()
        };
        let mut actors = campaign.training_actors_typed().into_iter();
        let mut player = actors.next().ok_or("Missing player")?;
        if let TypedEntity::Player(ref mut pl) = player {
            if let (Some(ref mut summary), Some(ref static_map)) =
                (&mut pl.noncombat_summary, &self.map_static)
            {
                let (ftb, elites, rests, shops) = static_map.macro_summary;
                summary.floors_to_boss = ftb;
                summary.reachable_elites = elites;
                summary.reachable_rests = rests;
                summary.reachable_shops = shops;
            }
        }
        let fields = |entity| {
            let Value::Object(fields) = entity else {
                unreachable!()
            };
            fields
        };
        observation.typed_entities.push(player);
        let phase = crate::sim::phase_entities::project(
            decision.phase,
            offset,
            &decision.room_facts,
            decision.bindings.selection.as_ref(),
            &piles.uid_refs,
            &decision.room_inputs,
            &index,
        )?;
        let (memory, known) = campaign.training_memory_typed();
        let mem = crate::sim::public_memory::project_typed(memory, known, &piles.uid_refs);
        let owned = crate::sim::public_items::training_owned_typed(&campaign.game);
        observation.combat_insert_pos = observation.typed_entities.len();
        observation.typed_entities.extend(actors.chain(owned));
        observation.map_insert_pos = observation.typed_entities.len();
        observation.entities.extend(phase.entities.into_iter().map(fields));
        observation.typed_entities.extend(mem.memory);
        observation.map_rel_insert_pos = piles.relations.len();
        observation.relations = piles.relations;
        observation.combat_piles = TypedCombatPiles {
            cards: piles.cards,
            summaries: piles.summaries,
            uid_refs: piles.uid_refs,
            relations: Vec::new(),
        };
        observation.relations.extend(mem.relations);
        observation.relations.extend(phase.relations);
        if let Some(version) = versions.future {
            if self.future_ver != Some(version) {
                self.training_future = Arc::new(campaign.training_future());
                self.future_ver = Some(version);
            }
            observation.critic = campaign.training_critic(&decision);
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
    fn returned_card_reward_keeps_instance_upgrades_and_enchantments() {
        use sts2_content::cards::v0111::card_pod_for;
        use sts2_core::{
            cards::{CardId, EnchantmentId},
            runstate::ScreenReward::SpecialCard,
        };

        let mut engine = NativeTrainingEngine::new(false);
        engine.reset_training("SILENT", "GRP-97730-3-2", 0).unwrap();
        let game = &mut engine.current.as_mut().unwrap().game;
        let mut card = card_pod_for(CardId::DingyDagger, false, game.game_version).unwrap();
        for _ in 0..3 {
            assert!(card.upgrade_for(game.game_version));
        }
        card.enchantments.push((EnchantmentId::Sharp, 2));
        game.debug_open_reward_screen(vec![SpecialCard(card)]);
        let TrainingStep::Observed(step) = engine
            .training_observation(StepProgress::default())
            .unwrap()
        else {
            panic!("A returned card can be taken or left");
        };
        let returned = step
            .entities
            .iter()
            .find(|row| row.get("zone").and_then(Value::as_str) == Some("reward"))
            .unwrap();
        assert_eq!(returned["upgrade_level"], 3);
        assert_eq!(returned["enchantment"], "ENCHANTMENT.SHARP");
        assert_eq!(returned["enchantment_amount"], 2);
    }

    #[test]
    fn treasure_keeps_relic_leave_and_potion_choices_in_the_policy() {
        use sts2_core::{runstate::ScreenReward::ChestRelic, PotionKind, RelicId};

        let mut engine = NativeTrainingEngine::new(false);
        engine.reset_training("SILENT", "GRP-97730-3-2", 0).unwrap();
        let game = &mut engine.current.as_mut().unwrap().game;
        game.debug_open_reward_screen(vec![ChestRelic(RelicId::Anchor)]);
        assert!(game.run_state.add_potion_to_belt(PotionKind::FirePotion));

        let check = |engine: &mut NativeTrainingEngine, expected: &[(&str, Option<&str>)]| {
            let TrainingStep::Observed(step) = engine
                .training_observation(StepProgress::default())
                .unwrap()
            else {
                panic!("A chest with alternatives must wait for a player choice");
            };
            let choices: Vec<_> = step
                .candidates
                .iter()
                .map(|c| (c.verb.as_str(), c.source.as_deref()))
                .collect();
            assert_eq!(choices, expected);
        };
        let take = ("TAKE_TREASURE_RELIC", Some("treasure:0"));
        let leave = ("LEAVE_ROOM", None);
        let discard = ("DISCARD_POTION", Some("potion:0"));
        check(&mut engine, &[take, leave, discard]);

        let game = &mut engine.current.as_mut().unwrap().game;
        game.run_state.potions[0] = PotionKind::FruitJuice;
        let drink = ("USE_POTION", Some("potion:0"));
        check(&mut engine, &[take, leave, drink, discard]);

        let game = &mut engine.current.as_mut().unwrap().game;
        game.run_state.remove_potion_from_belt(0);
        game.debug_open_reward_screen(vec![
            ChestRelic(RelicId::Anchor),
            ChestRelic(RelicId::Vajra),
        ]);
        let other = ("TAKE_TREASURE_RELIC", Some("treasure:1"));
        check(&mut engine, &[take, other, leave]);
    }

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

    /// Independent mathematical reference: compute (floors_to_boss, min_counts, max_counts)
    /// directly over all paths in the production `ActMap` graph via recursive memoization.
    fn reference_map_counts(
        map: &sts2_core::map::ActMap,
        node: sts2_core::map::MapPointIdx,
        memo: &mut HashMap<sts2_core::map::MapPointIdx, (u32, [u32; 5], [u32; 5])>,
    ) -> (u32, [u32; 5], [u32; 5]) {
        if let Some(&cached) = memo.get(&node) {
            return cached;
        }
        let special = [map.start, map.boss, map.second_boss];
        let mut live_children = Vec::new();
        for &child in &map.points[usize::from(node)].children {
            let dest = map.points[usize::from(child)].coord;
            if child != node && (special.contains(&Some(child)) || map.grid.get(&dest) == Some(&child)) {
                live_children.push(child);
            }
        }
        let result = if live_children.is_empty() {
            (0, [0; 5], [0; 5])
        } else {
            let mut best_floors = 0u32;
            let mut lo = [u32::MAX; 5];
            let mut hi = [0u32; 5];
            for child in live_children {
                let (c_floors, c_lo, c_hi) = reference_map_counts(map, child, memo);
                let c_flags = point_type_flags(map.points[usize::from(child)].point_type);
                best_floors = best_floors.max(1 + c_floors);
                for k in 0..5 {
                    lo[k] = lo[k].min(c_flags[k] + c_lo[k]);
                    hi[k] = hi[k].max(c_flags[k] + c_hi[k]);
                }
            }
            (best_floors, lo, hi)
        };
        memo.insert(node, result);
        result
    }

    fn assert_dp_matches_reference(map: &sts2_core::map::ActMap, sm: &StaticMap) {
        const MIN_KEYS: [&str; 5] = ["min_elites", "min_rests", "min_shops", "min_events", "min_treasures"];
        const MAX_KEYS: [&str; 5] = ["max_elites", "max_rests", "max_shops", "max_events", "max_treasures"];
        let mut coord_to_idx: HashMap<(i32, i32), sts2_core::map::MapPointIdx> = HashMap::new();
        let special = [map.start, map.boss, map.second_boss];
        for (&coord, &idx) in &map.grid {
            coord_to_idx.insert((coord.col, coord.row), idx);
        }
        for idx in special.into_iter().flatten() {
            let coord = map.points[usize::from(idx)].coord;
            coord_to_idx.insert((coord.col, coord.row), idx);
        }
        let mut memo = HashMap::new();
        for node in sm.base_entities() {
            let col = node["col"].as_i64().unwrap() as i32;
            let floor = node["floor"].as_i64().unwrap() as i32;
            let idx = coord_to_idx[&(col, floor)];
            let (exp_floors, exp_lo, exp_hi) = reference_map_counts(map, idx, &mut memo);
            assert_eq!(node["floors_to_boss"], exp_floors, "node={node:?}");
            for k in 0..5 {
                assert_eq!(node[MIN_KEYS[k]], exp_lo[k], "key={} node={node:?}", MIN_KEYS[k]);
                assert_eq!(node[MAX_KEYS[k]], exp_hi[k], "key={} node={node:?}", MAX_KEYS[k]);
            }
        }
    }

    #[test]
    fn static_map_reverse_dp_computes_exact_counts_on_branching_dag() {
        use sts2_core::map::{ActMap, MapCoord, MapPointType};

        let mut engine = NativeTrainingEngine::new(false);
        engine.reset_training("SILENT", "GRP-97730-3-2", 0).unwrap();
        let run = &mut engine.current.as_mut().unwrap().game.run_state;

        let mut map = ActMap::new(4);
        let root = map.get_or_create(0, 1);
        map.point_mut(root).point_type = MapPointType::Monster;
        let elite_a = map.get_or_create(0, 2);
        map.point_mut(elite_a).point_type = MapPointType::Elite;
        let rest_a = map.get_or_create(0, 3);
        map.point_mut(rest_a).point_type = MapPointType::RestSite;
        let shop_b = map.get_or_create(1, 2);
        map.point_mut(shop_b).point_type = MapPointType::Shop;
        let event_b = map.get_or_create(1, 3);
        map.point_mut(event_b).point_type = MapPointType::Unknown;
        let treasure_b = map.get_or_create(1, 4);
        map.point_mut(treasure_b).point_type = MapPointType::Treasure;
        let boss = map.get_or_create(0, 5);
        map.point_mut(boss).point_type = MapPointType::Boss;

        map.add_child(root, elite_a);
        map.add_child(elite_a, rest_a);
        map.add_child(rest_a, boss);
        map.add_child(root, shop_b);
        map.add_child(shop_b, event_b);
        map.add_child(event_b, treasure_b);
        map.add_child(treasure_b, boss);
        map.start = Some(root);
        map.boss = Some(boss);

        run.act_index = 1;
        run.visited_map_coords = vec![MapCoord::new(0, 1)];
        run.generated_rooms[0].boss_id = "TEST_BOSS";
        run.current_act_map = Some(map);

        let sm = build_static_map_from_run(run, 1);
        let by_ref = |r: &str| {
            sm.base_entities()
                .iter()
                .enumerate()
                .find(|(_, e)| e.get("ref").and_then(Value::as_str) == Some(r))
                .unwrap_or_else(|| panic!("missing map node {r}"))
        };

        let (root_idx, root_node) = by_ref("map:0:1");
        assert_eq!(sm.current_idx, Some(root_idx));
        assert!(sm.visited[root_idx]);
        assert_eq!(root_node["floors_to_boss"], 4);
        assert_eq!(root_node["min_elites"], 0);
        assert_eq!(root_node["max_elites"], 1);
        assert_eq!(root_node["min_rests"], 0);
        assert_eq!(root_node["max_rests"], 1);
        assert_eq!(root_node["min_shops"], 0);
        assert_eq!(root_node["max_shops"], 1);
        assert_eq!(root_node["min_events"], 0);
        assert_eq!(root_node["max_events"], 1);
        assert_eq!(root_node["min_treasures"], 0);
        assert_eq!(root_node["max_treasures"], 1);

        let (_, elite_node) = by_ref("map:0:2");
        assert_eq!(elite_node["floors_to_boss"], 2);
        assert_eq!(elite_node["min_rests"], 1);
        assert_eq!(elite_node["max_rests"], 1);
        assert_eq!(elite_node["max_shops"], 0);

        let summary = sm.summary.as_ref().expect("map_summary must be present");
        assert_eq!(summary["entity_type"], "map_summary");
        assert_eq!(summary["floors_to_boss"], 4);
        assert_eq!(summary["max_elites"], 1);
        assert_eq!(summary["max_treasures"], 1);
        assert_eq!(summary["encounter"], "ENCOUNTER.TEST_BOSS");

        assert_dp_matches_reference(run.current_act_map.as_ref().unwrap(), &sm);
    }

    #[test]
    fn static_map_reverse_dp_works_on_real_campaign_map_snapshot() {
        let mut engine = NativeTrainingEngine::new(false);
        engine.reset_training("SILENT", "GRP-97730-3-2", 0).unwrap();
        let campaign = engine.current.as_ref().unwrap();
        let run = &campaign.game.run_state;
        let sm = build_static_map_from_run(run, 1);
        let summary = sm.summary.as_ref().expect("map_summary must be present");
        let total_max = summary["max_elites"].as_u64().unwrap_or(0)
            + summary["max_rests"].as_u64().unwrap_or(0)
            + summary["max_shops"].as_u64().unwrap_or(0)
            + summary["max_events"].as_u64().unwrap_or(0)
            + summary["max_treasures"].as_u64().unwrap_or(0);
        assert!(total_max > 0, "expected positive route counts, got {summary:?}");
        assert!(
            summary["floors_to_boss"].as_u64().unwrap_or(0) > 0,
            "expected positive floors_to_boss, got {summary:?}"
        );
        assert!(
            summary.get("encounter").and_then(Value::as_str).is_some(),
            "expected boss encounter in map_summary, got {summary:?}"
        );
        assert_dp_matches_reference(run.current_act_map.as_ref().unwrap(), &sm);
    }

    #[test]
    fn play_card_and_end_turn_consequences_are_exact_and_preserve_rng() {
        use crate::sim::training_actions::{CandidateConsequence, EndTurnConsequence};
        use sts2_content::cards::v0111::card_pod_for;
        use sts2_core::{
            cards::CardId, runstate::RoomType, CombatPhase, CombatState, Intent, MonsterKind,
            Power, PowerKind, PowerUid,
        };

        let mut engine = NativeTrainingEngine::new(false);
        engine.reset_training("IRONCLAD", "CONSEQ-TEST", 0).unwrap();
        let game = &mut engine.current.as_mut().unwrap().game;

        let mut combat = CombatState::default();
        combat.game_version = game.game_version;
        combat.phase = CombatPhase::PlayerPlayPhase;
        combat.player.current_hp = 15;
        combat.player.max_hp = 80;
        combat.player.block = 4;
        combat.player.energy = 3;

        // Player has Strength +2, Dexterity +3
        let str_id = std::num::NonZeroU32::new(100).unwrap();
        combat.powers.push(Power::new(str_id, PowerKind::Strength, 2));
        combat.player.powers.push(PowerUid(str_id));
        let dex_id = std::num::NonZeroU32::new(101).unwrap();
        combat.powers.push(Power::new(dex_id, PowerKind::Dexterity, 3));
        combat.player.powers.push(PowerUid(dex_id));

        // Enemy 0: HP 5, Block 3, Vulnerable 1, intending Attack 12
        let e0 = combat.spawn_enemy(MonsterKind::Nibbit);
        {
            let c0 = combat.creatures.iter_mut().find(|c| c.id == e0.0).unwrap();
            c0.current_hp = 5;
            c0.max_hp = 20;
            c0.block = 3;
            c0.intent = Some(Intent::Attack { damage: 12 });
        }
        sts2_core::card_effects::apply_power_to_enemy(&mut combat, e0, PowerKind::Vulnerable, 1);
        // Enemy 1: HP 20, Block 2, intending Attack 8
        let e1 = combat.spawn_enemy(MonsterKind::Nibbit);
        {
            let c1 = combat.creatures.iter_mut().find(|c| c.id == e1.0).unwrap();
            c1.current_hp = 20;
            c1.max_hp = 20;
            c1.block = 2;
            c1.intent = Some(Intent::Attack { damage: 8 });
        }

        // Put 4 filler cards in the draw pile so SweepingBeam (draw 1) and Offering (draw 3)
        // can actually draw their full printed counts in this baseline fixture.
        for _ in 0..4 {
            let filler = card_pod_for(CardId::StrikeIronclad, false, combat.game_version).unwrap();
            let _ = combat.add_card_to_draw_pile(filler);
        }

        // Hand: Strike (6+2=8, *1.5=12 on e0 -> 9 unblocked, kills e0 [5 HP]; 8 on e1 -> 6 unblocked, no kill)
        //       SweepingBeam (AoE 6+2=8, *1.5=12 on e0 -> 9 unblocked, kills e0 [5 HP]; 8 on e1 -> 6 unblocked; draws 1)
        //       Defend (5+3=8 block, cost 1)
        //       Offering (cost 0, +2 energy, +3 draw, -6 HP)
        //       Sword Boomerang (RandomEnemy with 2 living enemies -> 0 damage/kills predicted!)
        for card_id in [
            CardId::StrikeIronclad,
            CardId::SweepingBeam,
            CardId::DefendIronclad,
            CardId::Offering,
            CardId::SwordBoomerang,
        ] {
            let card = card_pod_for(card_id, false, combat.game_version).unwrap();
            let uid = combat.add_card_to_draw_pile(card);
            combat.player.draw.retain(|u| *u != uid);
            combat.player.hand.push(uid);
        }

        let rng_before = combat.run_rng.clone();
        game.debug_enter_combat(combat, RoomType::Monster);

        let TrainingStep::Observed(obs) = engine
            .training_observation(StepProgress::default())
            .unwrap()
        else {
            panic!("Expected observed combat step");
        };
        assert_eq!(obs.scene_kind, 0);
        // Live RNG must be completely untouched.
        assert_eq!(
            engine.current.as_ref().unwrap().game.combat.as_ref().unwrap().run_rng,
            rng_before
        );

        let find_play = |hand_idx: usize, target: Option<&str>| {
            let src = format!("card:{}", engine.deck_cache.as_ref().unwrap().deck_refs.len() + hand_idx);
            obs.candidates
                .iter()
                .find(|c| c.verb == "PLAY_CARD" && c.source.as_deref() == Some(src.as_str()) && c.target.as_deref() == target)
                .unwrap_or_else(|| panic!("Missing PLAY_CARD for {src} target={target:?}"))
        };

        // Strike -> e0 (first enemy ref): dmg=12, block=3 -> unblocked=9 >= 5 HP -> hp_loss=5, kills=1
        let e0_ref = obs
            .candidates
            .iter()
            .find_map(|c| (c.verb == "PLAY_CARD").then_some(c.target.as_deref()).flatten())
            .unwrap()
            .to_owned();
        let e1_ref = obs
            .candidates
            .iter()
            .filter(|c| c.verb == "PLAY_CARD")
            .filter_map(|c| c.target.as_deref())
            .find(|&t| t != e0_ref)
            .unwrap()
            .to_owned();
        let CandidateConsequence::PlayCard(strike_e0) = find_play(0, Some(e0_ref.as_str())).consequence else {
            panic!("Expected PlayCard consequence");
        };
        assert_eq!(strike_e0.actual_damage_to_target, 12);
        assert_eq!(strike_e0.actual_hp_loss_to_target, 5);
        assert_eq!(strike_e0.kills_target, 1);
        assert_eq!(strike_e0.total_aoe_hp_loss, 5);
        assert_eq!(strike_e0.kills_count, 1);
        assert_eq!(strike_e0.gained_block, 0);
        assert_eq!(strike_e0.net_energy_delta, Some(-1));

        // Strike -> e1 (second enemy ref): dmg=8, block=2 -> hp_loss=6, kills=0
        let CandidateConsequence::PlayCard(strike_e1) = find_play(0, Some(e1_ref.as_str())).consequence else {
            panic!("Expected PlayCard consequence");
        };
        assert_eq!(strike_e1.actual_damage_to_target, 8);
        assert_eq!(strike_e1.actual_hp_loss_to_target, 6);
        assert_eq!(strike_e1.kills_target, 0);
        assert_eq!(strike_e1.kills_count, 0);

        // SweepingBeam (AoE + draw 1): kills e0 (5 HP loss), deals 8-2=6 HP loss to e1 -> total_aoe=11, kills=1, draw=1
        let CandidateConsequence::PlayCard(beam) = find_play(1, None).consequence else {
            panic!("Expected PlayCard consequence");
        };
        assert_eq!(beam.actual_damage_to_target, 0);
        assert_eq!(beam.total_aoe_hp_loss, 11);
        assert_eq!(beam.kills_count, 1);
        assert_eq!(beam.cards_drawn, Some(1));
        assert_eq!(beam.net_energy_delta, Some(-1));

        // Defend: gained_block = 5 + 3 = 8, net_energy_delta = -1
        let CandidateConsequence::PlayCard(defend) = find_play(2, None).consequence else {
            panic!("Expected PlayCard consequence");
        };
        assert_eq!(defend.gained_block, 8);
        assert_eq!(defend.net_energy_delta, Some(-1));
        assert_eq!(defend.actual_damage_to_target, 0);

        // Offering: cost=0, +2 energy, +3 draw, -6 hp
        let CandidateConsequence::PlayCard(offering) = find_play(3, None).consequence else {
            panic!("Expected PlayCard consequence");
        };
        assert_eq!(offering.net_energy_delta, Some(2));
        assert_eq!(offering.cards_drawn, Some(3));
        assert_eq!(offering.player_hp_delta, -6);

        // SwordBoomerang (RandomEnemy with 2 living enemies): zero damage/kills leakage!
        let CandidateConsequence::PlayCard(boomerang) = find_play(4, None).consequence else {
            panic!("Expected PlayCard consequence");
        };
        assert_eq!(boomerang.actual_damage_to_target, 0);
        assert_eq!(boomerang.actual_hp_loss_to_target, 0);
        assert_eq!(boomerang.total_aoe_hp_loss, 0);
        assert_eq!(boomerang.kills_count, 0);
        assert_eq!(boomerang.net_energy_delta, Some(-1));

        // END_TURN: incoming = 12 + 8 = 20, block = 4 -> unblocked = 16 >= 15 HP -> lethal!
        let end_turn = obs.candidates.iter().find(|c| c.verb == "END_TURN").unwrap();
        assert_eq!(
            end_turn.consequence,
            CandidateConsequence::EndTurn(EndTurnConsequence {
                incoming_total_damage: 20,
                incoming_unblocked_hp_loss: Some(16),
                hp_after_end_turn: Some(0),
                lethal_if_end_turn: Some(1),
            })
        );
    }

    #[test]
    fn play_card_and_end_turn_consequences_respect_empty_piles_full_hand_blocks_and_osty() {
        use crate::sim::training_actions::{CandidateConsequence, EndTurnConsequence};
        use std::num::NonZeroU32;
        use sts2_content::cards::v0111::card_pod_for;
        use sts2_core::{
            cards::CardId, runstate::RoomType, CombatPhase, CombatState, Intent, MonsterKind,
            Power, PowerKind, PowerUid, Relic, RelicKind,
        };

        let observe_combat = |combat: CombatState| {
            let mut engine = NativeTrainingEngine::new(false);
            engine.reset_training("IRONCLAD", "CONSEQ-EDGE", 0).unwrap();
            let deck_len = engine.current.as_ref().unwrap().game.run_state.master_deck.len();
            engine
                .current
                .as_mut()
                .unwrap()
                .game
                .debug_enter_combat(combat, RoomType::Monster);
            let TrainingStep::Observed(obs) = engine
                .training_observation(StepProgress::default())
                .unwrap()
            else {
                panic!("Expected observed combat step");
            };
            (obs, deck_len)
        };

        let make_base = || {
            let mut combat = CombatState::default();
            combat.game_version = sts2_core::GameVersion::V0_115_0;
            combat.phase = CombatPhase::PlayerPlayPhase;
            combat.player.current_hp = 66;
            combat.player.max_hp = 66;
            combat.player.energy = 3;
            let e0 = combat.spawn_enemy(MonsterKind::Nibbit);
            {
                let c0 = combat.creatures.iter_mut().find(|c| c.id == e0.0).unwrap();
                c0.current_hp = 40;
                c0.max_hp = 40;
                c0.intent = Some(Intent::Attack { damage: 7 });
            }
            combat
        };

        // 1. Empty draw + empty discard -> Offering draws 0, SweepingBeam draws 0.
        //    BurningPact with another card in hand suspends for exhaust selection -> cards_drawn is None.
        {
            let mut combat = make_base();
            for cid in [CardId::Offering, CardId::SweepingBeam, CardId::BurningPact] {
                let uid = combat.add_card_to_draw_pile(
                    card_pod_for(cid, false, combat.game_version).unwrap(),
                );
                combat.player.draw.retain(|u| *u != uid);
                combat.player.hand.push(uid);
            }
            let (obs, deck_len) = observe_combat(combat);
            let offering_ref = format!("card:{}", deck_len);
            let beam_ref = format!("card:{}", deck_len + 1);
            let pact_ref = format!("card:{}", deck_len + 2);
            let CandidateConsequence::PlayCard(off) = obs
                .candidates
                .iter()
                .find(|c| c.source.as_deref() == Some(offering_ref.as_str()))
                .unwrap()
                .consequence
            else {
                panic!("Expected PlayCard");
            };
            assert_eq!(off.cards_drawn, Some(0));
            assert_eq!(off.net_energy_delta, Some(2));
            let CandidateConsequence::PlayCard(beam) = obs
                .candidates
                .iter()
                .find(|c| c.source.as_deref() == Some(beam_ref.as_str()))
                .unwrap()
                .consequence
            else {
                panic!("Expected PlayCard");
            };
            assert_eq!(beam.cards_drawn, Some(0));
            let CandidateConsequence::PlayCard(pact) = obs
                .candidates
                .iter()
                .find(|c| c.source.as_deref() == Some(pact_ref.as_str()))
                .unwrap()
                .consequence
            else {
                panic!("Expected PlayCard");
            };
            assert_eq!(pact.cards_drawn, None);
        }

        // 2. Empty draw + 2 cards in discard -> Offering draws min(3, 2) = 2.
        {
            let mut combat = make_base();
            let off_uid = combat.add_card_to_draw_pile(
                card_pod_for(CardId::Offering, false, combat.game_version).unwrap(),
            );
            combat.player.draw.retain(|u| *u != off_uid);
            combat.player.hand.push(off_uid);
            for _ in 0..2 {
                let uid = combat.add_card_to_draw_pile(
                    card_pod_for(CardId::DefendIronclad, false, combat.game_version).unwrap(),
                );
                combat.player.draw.retain(|u| *u != uid);
                combat.player.discard.push(uid);
            }
            let (obs, deck_len) = observe_combat(combat);
            let offering_ref = format!("card:{deck_len}");
            let CandidateConsequence::PlayCard(off) = obs
                .candidates
                .iter()
                .find(|c| c.source.as_deref() == Some(offering_ref.as_str()))
                .unwrap()
                .consequence
            else {
                panic!("Expected PlayCard");
            };
            assert_eq!(off.cards_drawn, Some(2));
        }

        // 3. Full hand (10 cards in hand, 5 in draw) -> playing Offering leaves 9 in hand, room = 1.
        {
            let mut combat = make_base();
            for _ in 0..5 {
                let _ = combat.add_card_to_draw_pile(
                    card_pod_for(CardId::StrikeIronclad, false, combat.game_version).unwrap(),
                );
            }
            let off_uid = combat.add_card_to_draw_pile(
                card_pod_for(CardId::Offering, false, combat.game_version).unwrap(),
            );
            combat.player.draw.retain(|u| *u != off_uid);
            combat.player.hand.push(off_uid);
            for _ in 0..9 {
                let uid = combat.add_card_to_draw_pile(
                    card_pod_for(CardId::DefendIronclad, false, combat.game_version).unwrap(),
                );
                combat.player.draw.retain(|u| *u != uid);
                combat.player.hand.push(uid);
            }
            let (obs, deck_len) = observe_combat(combat);
            let offering_ref = format!("card:{deck_len}");
            let CandidateConsequence::PlayCard(off) = obs
                .candidates
                .iter()
                .find(|c| c.source.as_deref() == Some(offering_ref.as_str()))
                .unwrap()
                .consequence
            else {
                panic!("Expected PlayCard");
            };
            assert_eq!(off.cards_drawn, Some(1));
        }

        // 4. NoEnergyGain + Fiddle block both energy gain and draw on Offering.
        {
            let mut combat = make_base();
            for _ in 0..5 {
                let _ = combat.add_card_to_draw_pile(
                    card_pod_for(CardId::StrikeIronclad, false, combat.game_version).unwrap(),
                );
            }
            let off_uid = combat.add_card_to_draw_pile(
                card_pod_for(CardId::Offering, false, combat.game_version).unwrap(),
            );
            combat.player.draw.retain(|u| *u != off_uid);
            combat.player.hand.push(off_uid);
            let pid = NonZeroU32::new(200).unwrap();
            combat.powers.push(Power::new(pid, PowerKind::NoEnergyGain, 1));
            combat.player.powers.push(PowerUid(pid));
            combat.relics.push(Relic {
                id: NonZeroU32::new(1).unwrap(),
                kind: RelicKind::Fiddle,
                counter: 0,
                is_wax: false,
                is_melted: false,
            });
            let (obs, deck_len) = observe_combat(combat);
            let offering_ref = format!("card:{deck_len}");
            let CandidateConsequence::PlayCard(off) = obs
                .candidates
                .iter()
                .find(|c| c.source.as_deref() == Some(offering_ref.as_str()))
                .unwrap()
                .consequence
            else {
                panic!("Expected PlayCard");
            };
            assert_eq!(off.cards_drawn, Some(0));
            assert_eq!(off.net_energy_delta, Some(0));
        }

        // 5. Necrobinder Osty DieForYou absorption matches actual END_TURN HP settlement!
        {
            let mut engine = NativeTrainingEngine::new(false);
            engine.reset_training("NECROBINDER", "OSTY-END-TURN", 0).unwrap();
            let mut combat = make_base();
            // Include a playable card in hand so END_TURN is observed rather than forced.
            let card_uid = combat.add_card_to_draw_pile(
                card_pod_for(CardId::StrikeIronclad, false, combat.game_version).unwrap(),
            );
            combat.player.draw.retain(|u| *u != card_uid);
            combat.player.hand.push(card_uid);
            let _ = combat.summon_osty(1);
            engine
                .current
                .as_mut()
                .unwrap()
                .game
                .debug_enter_combat(combat, RoomType::Monster);
            let TrainingStep::Observed(obs) = engine
                .training_observation(StepProgress::default())
                .unwrap()
            else {
                panic!("Expected observed combat step");
            };
            let (end_idx, end_turn) = obs
                .candidates
                .iter()
                .enumerate()
                .find(|(_, c)| c.verb == "END_TURN")
                .unwrap();
            assert_eq!(
                end_turn.consequence,
                CandidateConsequence::EndTurn(EndTurnConsequence {
                    incoming_total_damage: 7,
                    incoming_unblocked_hp_loss: Some(6),
                    hp_after_end_turn: Some(60),
                    lethal_if_end_turn: Some(0),
                })
            );
            // Cross-check against actual engine END_TURN advancement.
            let _ = engine.step_training(end_idx).unwrap();
            let actual_hp = engine
                .current
                .as_ref()
                .unwrap()
                .game
                .combat
                .as_ref()
                .unwrap()
                .player
                .current_hp;
            assert_eq!(actual_hp, 60);
        }

        // 6. Uncertain end-of-turn Thorns leaves HP-after-end-turn omitted (None) rather than guessing.
        {
            let mut combat = make_base();
            let card_uid = combat.add_card_to_draw_pile(
                card_pod_for(CardId::StrikeIronclad, false, combat.game_version).unwrap(),
            );
            combat.player.draw.retain(|u| *u != card_uid);
            combat.player.hand.push(card_uid);
            let pid = NonZeroU32::new(201).unwrap();
            combat.powers.push(Power::new(pid, PowerKind::Thorns, 5));
            combat.player.powers.push(PowerUid(pid));
            let (obs, _) = observe_combat(combat);
            let end_turn = obs.candidates.iter().find(|c| c.verb == "END_TURN").unwrap();
            assert_eq!(
                end_turn.consequence,
                CandidateConsequence::EndTurn(EndTurnConsequence {
                    incoming_total_damage: 7,
                    incoming_unblocked_hp_loss: None,
                    hp_after_end_turn: None,
                    lethal_if_end_turn: None,
                })
            );
        }
    }

    #[test]
    fn winged_boots_expands_reachable_summary_cache_and_hidden_critic_rows() {
        use crate::training::critic_pack::{
            compute_hidden_map_locals, critic_hidden_map_count, pack_critic_batch_rust,
            CriticBatchEntry,
        };
        use crate::training::frame::Frame;
        use crate::training::scene::Layout;
        use sts2_core::{
            map::{ActMap, MapCoord, MapPointType},
            runstate::{Room, RoomType},
            RelicId,
        };

        let mut engine = NativeTrainingEngine::new(false);
        engine.reset_training("SILENT", "WINGED-BOOTS-TEST", 0).unwrap();

        // Build branching map:
        // Current node at (3, 1) -> connected children (3, 2) Monster & (4, 2) Monster -> (3, 3) Monster -> Boss (3, 4)
        // Disconnected side lane: (1, 2) Shop -> (1, 3) Elite -> Boss (3, 4)
        let mut map = ActMap::new(4);
        let start = map.get_or_create(3, 0);
        map.point_mut(start).point_type = MapPointType::Ancient;
        let cur = map.get_or_create(3, 1);
        map.point_mut(cur).point_type = MapPointType::Monster;
        let main_2 = map.get_or_create(3, 2);
        map.point_mut(main_2).point_type = MapPointType::Monster;
        let main_2b = map.get_or_create(4, 2);
        map.point_mut(main_2b).point_type = MapPointType::Monster;
        let main_3 = map.get_or_create(3, 3);
        map.point_mut(main_3).point_type = MapPointType::Monster;
        let side_shop = map.get_or_create(1, 2);
        map.point_mut(side_shop).point_type = MapPointType::Shop;
        let side_elite = map.get_or_create(1, 3);
        map.point_mut(side_elite).point_type = MapPointType::Elite;
        let boss = map.get_or_create(3, 4);
        map.point_mut(boss).point_type = MapPointType::Boss;

        map.add_child(start, cur);
        map.add_child(cur, main_2);
        map.add_child(cur, main_2b);
        map.add_child(main_2, main_3);
        map.add_child(main_2b, main_3);
        map.add_child(main_3, boss);
        map.add_child(side_shop, side_elite);
        map.add_child(side_elite, boss);
        map.start = Some(start);
        map.boss = Some(boss);

        // Advance past opening Neow event so the run enters the Map phase naturally.
        for _ in 0..8 {
            let phase = engine
                .current
                .as_ref()
                .unwrap()
                .training_decision(engine.current.as_ref().unwrap().game.run_state.master_deck.len())
                .unwrap()
                .phase;
            if phase == "map" {
                break;
            }
            engine.current.as_mut().unwrap().advance_training(0).unwrap();
        }
        {
            let game = &mut engine.current.as_mut().unwrap().game;
            game.run_state.act_index = 1;
            game.run_state.act_floor = 2;
            game.run_state.total_floor = 1;
            game.run_state.visited_map_coords = vec![MapCoord::new(3, 0), MapCoord::new(3, 1)];
            game.run_state.current_room = Some(Room::at(
                MapCoord::new(3, 1),
                MapPointType::Monster,
                RoomType::Monster,
            ));
            game.run_state.generated_rooms[0].boss_id = "TEST_BOSS";
            game.run_state.current_act_map = Some(map);
        }

        let inspect = |eng: &mut NativeTrainingEngine| {
            let TrainingStep::Observed(obs) = eng
                .training_observation(StepProgress::default())
                .unwrap()
            else {
                panic!("Expected map observation");
            };
            let travel_sources: Vec<String> = obs
                .candidates
                .iter()
                .filter(|c| c.verb == "MOVE_TO_NODE")
                .filter_map(|c| c.source.clone())
                .collect();
            let sm = obs.map.as_ref().expect("map must be present").clone();
            let summary = sm.summary.as_ref().unwrap();
            let max_shops = summary["max_shops"].as_u64().unwrap();
            let max_elites = summary["max_elites"].as_u64().unwrap();
            let (_, reach_elites, _, reach_shops) = sm.macro_summary;

            // Check Critic hidden map pruning when all map nodes are hidden (combat scene simulation).
            let n = sm.len();
            let mut frame = Frame::default();
            frame.rows.offsets = vec![0; n + 2];
            frame.sections = vec![[0, 1], [3, n as u32]];
            frame.map_reachable = Some(Arc::clone(&sm.reachable));
            let mut pos = vec![0i32];
            pos.extend(vec![-1i32; n]);
            let layout = Layout {
                positions: pos,
                actor_inputs: None,
                retained: Some(vec![0]),
                actions: Vec::new(),
                graph: Default::default(),
                fold_ids: Vec::new(),
            };
            let hidden_locals = compute_hidden_map_locals(&frame, &layout, 3);
            let hidden_count = critic_hidden_map_count(&frame, &layout, 3);
            let packed = pack_critic_batch_rust(
                &[(0, 1)],
                1,
                &[Some(CriticBatchEntry {
                    frame: &frame,
                    layout: &layout,
                    hidden_map_locals: &hidden_locals,
                    is_numeric: &[],
                })],
                2,
                3,
            )
            .unwrap();
            let hidden_refs: Vec<String> = packed
                .hidden_map_local_rows
                .iter()
                .map(|&local| {
                    sm.base_entities()[local as usize]["ref"]
                        .as_str()
                        .unwrap()
                        .to_owned()
                })
                .collect();
            assert_eq!(hidden_count, hidden_refs.len());
            assert_eq!(packed.hidden_map_counts, vec![hidden_count as i32]);
            (
                sm.unique_id,
                travel_sources,
                max_shops,
                max_elites,
                reach_shops,
                reach_elites,
                hidden_refs,
            )
        };

        // 1. Without WingedBoots: only connected lane (3,2)/(4,2) is legal; side shop/elite unreachable & pruned.
        let (uid_none, cands_none, ms_none, me_none, rs_none, re_none, hidden_none) =
            inspect(&mut engine);
        assert_eq!(cands_none, vec!["map:3:2", "map:4:2"]);
        assert_eq!((ms_none, me_none, rs_none, re_none), (0, 0, 0, 0));
        assert!(!hidden_none.contains(&"map:1:2".to_owned()));
        assert!(!hidden_none.contains(&"map:1:3".to_owned()));

        // 2. Equip WingedBoots (3 uses left): cache key refreshes, side shop (1,2) & elite (1,3) become reachable!
        engine
            .current
            .as_mut()
            .unwrap()
            .game
            .run_state
            .relics
            .push(RelicId::WingedBoots);
        let (uid_boots, cands_boots, ms_boots, me_boots, rs_boots, re_boots, hidden_boots) =
            inspect(&mut engine);
        assert_ne!(uid_boots, uid_none, "cache version must refresh when WingedBoots is acquired");
        assert!(cands_boots.contains(&"map:1:2".to_owned()));
        assert!(cands_boots.contains(&"map:3:2".to_owned()));
        assert!(cands_boots.contains(&"map:4:2".to_owned()));
        assert_eq!((ms_boots, me_boots, rs_boots, re_boots), (1, 1, 1, 1));
        // Lean V8 Critic omits unpreviewed hidden map nodes even when WingedBoots expands reachability.
        assert!(hidden_boots.is_empty());

        // 3. Exhaust WingedBoots uses (3/3 spent): cache refreshes again, side lane disappears everywhere.
        engine
            .current
            .as_mut()
            .unwrap()
            .game
            .run_state
            .winged_boots_off_path_used = sts2_core::runstate::RunState::WINGED_BOOTS_MAX_USES;
        let (uid_spent, cands_spent, ms_spent, me_spent, rs_spent, re_spent, hidden_spent) =
            inspect(&mut engine);
        assert_ne!(uid_spent, uid_boots, "cache version must refresh when WingedBoots uses are exhausted");
        assert_eq!(cands_spent, vec!["map:3:2", "map:4:2"]);
        assert_eq!((ms_spent, me_spent, rs_spent, re_spent), (0, 0, 0, 0));
        assert!(!hidden_spent.contains(&"map:1:2".to_owned()));
        assert!(!hidden_spent.contains(&"map:1:3".to_owned()));
    }

    #[test]
    fn noncombat_macro_summary_and_scene_kind_classification() {
        let mut engine = NativeTrainingEngine::new(false);
        let TrainingStep::Observed(opening) = engine
            .reset_training("IRONCLAD", "MACRO-TEST", 0)
            .unwrap()
        else {
            panic!("Opening Neow event should be observed");
        };
        // Opening is Neow event -> scene_kind = 3 (meta), noncombat_summary present.
        assert_eq!(opening.scene_kind, 3);
        let TypedEntity::Player(ref pl) = opening.typed_entities[0] else {
            panic!("First entity must be player");
        };
        let summary = pl
            .noncombat_summary
            .as_ref()
            .expect("noncombat_summary must be present outside combat");
        // Ironclad starting deck: 5 Strikes (Attack), 4 Defends (Skill), 1 Bash (Attack, cost 2) = 10 cards, mean cost 1.1
        assert_eq!(summary.deck_size, 10);
        assert_eq!(summary.deck_attack_count, 6);
        assert_eq!(summary.deck_skill_count, 4);
        assert_eq!(summary.deck_power_count, 0);
        assert_eq!(summary.deck_curse_status_count, 0);
        assert!((summary.deck_mean_cost - 1.1).abs() < 1e-6);
        assert!(summary.floors_to_boss > 0);
        assert!(summary.reachable_elites + summary.reachable_rests + summary.reachable_shops > 0);

        // Check classify_scene_kind for all 4 categories:
        let dummy = |verb: &str| Candidate {
            verb: verb.into(),
            slot: String::new(),
            source: None,
            target: None,
            previews: None,
            hits: None,
            consequence: crate::sim::training_actions::CandidateConsequence::None,
        };
        assert_eq!(classify_scene_kind(true, "combat", &[dummy("END_TURN")]), 0);
        assert_eq!(classify_scene_kind(true, "card_select", &[dummy("SELECT_ONE")]), 0);
        assert_eq!(classify_scene_kind(false, "card_select", &[dummy("SELECT_ONE")]), 1);
        assert_eq!(classify_scene_kind(false, "card_reward", &[dummy("TAKE_CARD_REWARD")]), 1);
        assert_eq!(classify_scene_kind(false, "rewards", &[dummy("TAKE_CARD_REWARD"), dummy("LEAVE_REWARDS")]), 1);
        assert_eq!(classify_scene_kind(false, "map", &[dummy("MOVE_TO_NODE")]), 2);
        assert_eq!(classify_scene_kind(false, "rewards", &[dummy("TAKE_REWARD"), dummy("LEAVE_REWARDS")]), 3);
        assert_eq!(classify_scene_kind(false, "shop", &[dummy("BUY_ITEM")]), 3);
        assert_eq!(classify_scene_kind(false, "rest_site", &[dummy("CHOOSE_REST_OPTION")]), 3);
        assert_eq!(classify_scene_kind(false, "event", &[dummy("CHOOSE_EVENT_OPTION")]), 3);
    }

    #[test]
    fn a10_cleared_act3_first_boss_distinguishes_first_vs_second_boss_loss() {
        let mut engine = NativeTrainingEngine::new(false);
        engine.current = Some(Campaign::reset_training("CHARACTER.IRONCLAD", "A10-BOSSES", 10).unwrap());
        engine.new_episode(None, 10);
        let campaign = engine.current.as_mut().unwrap();
        campaign.game.debug_park_at_act_entrance(3, 0).unwrap();
        let map = campaign.game.run_state.current_act_map.as_ref().unwrap();
        let row = map.point(map.boss.unwrap()).coord.row - 1;
        let before = map.points_in_row(row)[0].coord;
        campaign
            .game
            .debug_place_on_map(3, before, vec![], row + 1, row)
            .unwrap();
        // Enter first Act 3 boss
        campaign.advance_training(0).unwrap();
        // Kill first boss
        {
            let combat = campaign.game.combat.as_mut().unwrap();
            for creature in &mut combat.creatures {
                if combat.enemy_uids.iter().any(|e| e.0 == creature.id) {
                    creature.current_hp = 0;
                }
            }
        }
        let end_idx = campaign
            .training_decision(campaign.game.run_state.master_deck.len())
            .unwrap()
            .legal
            .iter()
            .position(|a| matches!(a, crate::sim::campaign::training::Legal::EndTurn))
            .unwrap();
        let win_first = campaign.advance_training(end_idx).unwrap();
        assert_eq!(win_first.boss_act, Some(3));
        // Feed progress into engine observation
        let _ = engine.training_observation(win_first).unwrap();
        assert!(engine.cleared_act3_first_boss);
        // Leave boss rewards and enter second boss, then die to second boss
        let leave_idx = engine
            .training_candidates
            .as_ref()
            .unwrap()
            .iter()
            .position(|c| c.verb == "LEAVE_REWARDS")
            .unwrap();
        let _ = engine.step_training(leave_idx).unwrap();
        let _ = engine.step_training(0).unwrap();
        let camp = engine.current.as_mut().unwrap();
        assert!(camp.game.run_state.at_second_boss_point());
        camp.game.combat.as_mut().unwrap().player.current_hp = 0;
        let end_idx = camp
            .training_decision(camp.game.run_state.master_deck.len())
            .unwrap()
            .legal
            .iter()
            .position(|a| matches!(a, crate::sim::campaign::training::Legal::EndTurn))
            .unwrap();
        let loss_second = camp.advance_training(end_idx).unwrap();
        let TrainingStep::Observed(terminal) = engine.training_observation(loss_second).unwrap() else {
            panic!("Expected terminal observation");
        };
        assert_eq!(terminal.victory, Some(false));
        assert!(terminal.cleared_act3_first_boss);
    }

    #[test]
    fn trick_shot_draw_preview_requires_available_arrow() {
        use crate::sim::training_actions::CandidateConsequence;
        use sts2_content::cards::v0111::card_pod_for;
        use sts2_core::{
            cards::CardId, runstate::RoomType, CombatPhase, CombatState, Intent, MonsterKind,
        };

        let make_obs = |with_arrow: bool| {
            let mut engine = NativeTrainingEngine::new(false);
            engine.reset_training("FOOL", "TRICKSHOT-ARROW", 0).unwrap();
            let mut combat = CombatState::default();
            combat.game_version = sts2_core::GameVersion::V0_115_0;
            combat.phase = CombatPhase::PlayerPlayPhase;
            combat.player.current_hp = 77;
            combat.player.max_hp = 77;
            combat.player.energy = 3;
            let e0 = combat.spawn_enemy(MonsterKind::Nibbit);
            {
                let c0 = combat.creatures.iter_mut().find(|c| c.id == e0.0).unwrap();
                c0.current_hp = 40;
                c0.max_hp = 40;
                c0.intent = Some(Intent::Attack { damage: 7 });
            }
            let ts = combat.add_card_to_draw_pile(
                card_pod_for(CardId::TrickShot, false, combat.game_version).unwrap(),
            );
            combat.player.draw.retain(|u| *u != ts);
            combat.player.hand.push(ts);
            for _ in 0..3 {
                combat.add_card_to_draw_pile(
                    card_pod_for(CardId::StrikeFool, false, combat.game_version).unwrap(),
                );
            }
            sts2_core::fool::gain_arrow_slot(&mut combat);
            if !with_arrow {
                let f = sts2_core::fool::fool_mut(&mut combat);
                for a in &mut f.arrows {
                    a.status = sts2_core::fool::ArrowStatus::Away;
                }
            }
            engine
                .current
                .as_mut()
                .unwrap()
                .game
                .debug_enter_combat(combat, RoomType::Monster);
            let TrainingStep::Observed(obs) = engine
                .training_observation(StepProgress::default())
                .unwrap()
            else {
                panic!("Expected observed combat");
            };
            obs
        };

        let obs_with = make_obs(true);
        let play_with = obs_with.candidates.iter().find(|c| c.verb == "PLAY_CARD").unwrap();
        let CandidateConsequence::PlayCard(c_with) = play_with.consequence else {
            panic!("Expected PlayCard consequence");
        };
        assert_eq!(c_with.cards_drawn, Some(2));

        let obs_without = make_obs(false);
        let play_without = obs_without.candidates.iter().find(|c| c.verb == "PLAY_CARD").unwrap();
        let CandidateConsequence::PlayCard(c_without) = play_without.consequence else {
            panic!("Expected PlayCard consequence");
        };
        assert_eq!(c_without.cards_drawn, Some(0));
    }

    #[test]
    fn map_summary_emits_next_hop_flags_and_nearest_room_distances() {
        use sts2_core::{
            map::{ActMap, MapCoord, MapPoint, MapPointIdx, MapPointType},
            RelicId,
        };

        let mut engine = NativeTrainingEngine::new(false);
        engine.reset_training("IRONCLAD", "MAP-LOOKAHEAD", 0).unwrap();
        let rs = &mut engine.current.as_mut().unwrap().game.run_state;

        // Build a tiny deterministic ActMap:
        // start(0,0) -> m1(0,1 Monster) -> r2(0,2 RestSite) -> boss(0,3 Boss)
        //            -> s1(1,1 Shop)    -> e2(1,2 Elite)    -> boss(0,3 Boss)
        let mut map = ActMap::default();
        let mut push_pt = |col: i32, row: i32, pt_type: MapPointType| -> MapPointIdx {
            let idx = map.points.len() as MapPointIdx;
            let mut p = MapPoint::new(MapCoord::new(col, row));
            p.point_type = pt_type;
            map.points.push(p);
            idx
        };
        let start = push_pt(0, 0, MapPointType::Ancient);
        let m1 = push_pt(0, 1, MapPointType::Monster);
        let s1 = push_pt(1, 1, MapPointType::Shop);
        let r2 = push_pt(0, 2, MapPointType::RestSite);
        let e2 = push_pt(1, 2, MapPointType::Elite);
        let boss = push_pt(0, 3, MapPointType::Boss);
        map.points[usize::from(start)].children.push(m1);
        map.points[usize::from(start)].children.push(s1);
        map.points[usize::from(m1)].children.push(r2);
        map.points[usize::from(s1)].children.push(e2);
        map.points[usize::from(r2)].children.push(boss);
        map.points[usize::from(e2)].children.push(boss);
        map.start = Some(start);
        map.boss = Some(boss);
        map.grid.insert(MapCoord::new(0, 1), m1);
        map.grid.insert(MapCoord::new(1, 1), s1);
        map.grid.insert(MapCoord::new(0, 2), r2);
        map.grid.insert(MapCoord::new(1, 2), e2);
        rs.current_act_map = Some(map);
        rs.current_room = None;
        rs.visited_map_coords = vec![MapCoord::new(0, 1)];

        // Without WingedBoots at m1(0,1): only child is r2(0,2 RestSite); no elite reachable.
        let sm = build_static_map_from_run(rs, 1);
        let summary = sm.summary.as_ref().expect("map_summary");
        assert_eq!(summary.get("next_has_rest").and_then(Value::as_bool), Some(true));
        assert_eq!(summary.get("next_has_elite").and_then(Value::as_bool), Some(false));
        assert_eq!(summary.get("next_has_shop").and_then(Value::as_bool), Some(false));
        assert_eq!(summary.get("next_has_event").and_then(Value::as_bool), Some(false));
        assert_eq!(summary.get("floors_to_next_rest").and_then(Value::as_u64), Some(1));
        assert!(summary.get("floors_to_next_elite").is_none());

        // With WingedBoots at m1(0,1): can fly off-path to e2(1,2 Elite) in 1 hop!
        rs.relics.push(RelicId::WingedBoots);
        rs.winged_boots_off_path_used = 0;
        let sm_boots = build_static_map_from_run(rs, 2);
        let summary_boots = sm_boots.summary.as_ref().expect("map_summary with boots");
        assert_eq!(summary_boots.get("next_has_rest").and_then(Value::as_bool), Some(true));
        assert_eq!(summary_boots.get("next_has_elite").and_then(Value::as_bool), Some(true));
        assert_eq!(summary_boots.get("floors_to_next_rest").and_then(Value::as_u64), Some(1));
        assert_eq!(summary_boots.get("floors_to_next_elite").and_then(Value::as_u64), Some(1));

        // Act 2 opening (act_floor=0, visited_map_coords=[], origin_idx=None):
        // summary still uses start(0,0) as origin -> row-1 shop at next_has_shop=true, rest/elite at dist=2!
        rs.relics.retain(|r| *r != RelicId::WingedBoots);
        rs.act_index = 2;
        rs.act_floor = 0;
        rs.visited_map_coords.clear();
        let sm_act2 = build_static_map_from_run(rs, 3);
        assert!(sm_act2.current_idx.is_none());
        let summary_act2 = sm_act2.summary.as_ref().expect("act2 start map_summary");
        assert_eq!(summary_act2.get("next_has_shop").and_then(Value::as_bool), Some(true));
        assert_eq!(summary_act2.get("next_has_rest").and_then(Value::as_bool), Some(false));
        assert_eq!(summary_act2.get("floors_to_next_rest").and_then(Value::as_u64), Some(2));
        assert_eq!(summary_act2.get("floors_to_next_elite").and_then(Value::as_u64), Some(2));
    }

    #[test]
    fn run_memory_encodes_seen_elites_in_place_without_extra_rows_or_future_leak() {
        use crate::training::{frame::encode, schema::build_default_vocabulary};
        let fork_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .ancestors()
            .find(|p| p.join("campaign").is_dir() && p.join("versions").is_dir())
            .expect("spire-sim root");
        let (vocab, _) = build_default_vocabulary(fork_dir, None, None).unwrap();
        let mut engine = NativeTrainingEngine::new(false);
        engine.reset_training("IRONCLAD", "SEEN-ELITE", 0).unwrap();

        let (e0, e1) = {
            let rs = &mut engine.current.as_mut().unwrap().game.run_state;
            let elites = &rs.generated_rooms[0].elite_encounters;
            assert!(elites.len() >= 2);
            (elites[0], elites[1])
        };

        // 0 elites fought: single run_memory row, no seen elite tokens.
        let TrainingStep::Observed(obs0) = engine
            .training_observation(StepProgress::default())
            .unwrap()
        else {
            panic!("Expected map observation");
        };
        let frame0 = encode(&obs0, &vocab).unwrap();
        let rm_sec = vocab.sections["run_memory"];
        let rm_count_0 = frame0
            .sections
            .iter()
            .find(|&&[s, _]| s == rm_sec)
            .map(|&[_, n]| n)
            .expect("run_memory section present");
        assert!(rm_count_0 >= 1);

        // Mark 1 elite fought: e0 is seen & last_elite; e1 (future) must NOT appear!
        engine.current.as_mut().unwrap().game.run_state.elite_combats_this_act = 1;
        let TrainingStep::Observed(obs1) = engine
            .training_observation(StepProgress::default())
            .unwrap()
        else {
            panic!("Expected map observation");
        };
        let frame1 = encode(&obs1, &vocab).unwrap();
        assert_eq!(
            frame1.sections.iter().find(|&&[s, _]| s == rm_sec).map(|&[_, n]| n),
            Some(rm_count_0),
            "seen elites must fold into existing run_memory row (0 extra rows)"
        );
        let e0_def = vocab.ids[&format!("def:ENCOUNTER.{e0}")];
        let e0_last = vocab.ids[&format!("cat:last_elite:ENCOUNTER.{e0}")];
        let e1_def = vocab.ids[&format!("def:ENCOUNTER.{e1}")];
        assert!(frame1.rows.indices.contains(&e0_def));
        assert!(frame1.rows.indices.contains(&e0_last));
        assert!(!frame0.rows.indices.contains(&e0_def));
        assert!(!frame1.rows.indices.contains(&e1_def), "future unvisited elite must never leak");
    }

    #[test]
    fn enemy_previous_intent_keeps_three_turns_and_folds_with_zero_extra_backbone_rows() {
        use crate::training::{frame::encode, scene::Layout, schema::build_default_vocabulary};
        use sts2_core::{
            monster_ai::{observe_enemy_acting, promote_enemy_memory},
            Intent,
        };

        let fork_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .ancestors()
            .find(|p| p.join("campaign").is_dir() && p.join("versions").is_dir())
            .expect("spire-sim root");
        let (vocab, _) = build_default_vocabulary(fork_dir, None, None).unwrap();
        let mut engine = NativeTrainingEngine::new(false);
        engine.reset_training("IRONCLAD", "PREV-INTENT-3", 0).unwrap();
        // Step through Neow blessing + map travel into floor-1 Monster combat
        let mut obs0 = None;
        for _ in 0..8 {
            if let TrainingStep::Observed(obs) = engine.step_training(0).unwrap() {
                if obs.in_combat {
                    obs0 = Some(obs);
                    break;
                }
            }
        }
        let obs0 = obs0.expect("Expected floor-1 combat observation");
        assert!(obs0.in_combat);
        let e0 = engine
            .current
            .as_ref()
            .unwrap()
            .game
            .combat
            .as_ref()
            .unwrap()
            .enemy_uids[0];

        let frame0 = encode(&obs0, &vocab).unwrap();
        let layout0 = Layout::new(&frame0, &vocab.scene_policy(), 0);
        let base_backbone = layout0
            .retained
            .as_ref()
            .map_or(layout0.actor_inputs.as_ref().map_or(frame0.rows.offsets.len() - 1, Vec::len), Vec::len);

        // Simulate 4 enemy turns acting -> recent_turns retains latest 3 turns (pos 0, 1, 2)
        for dmg in [5, 8, 11, 14] {
            let c = engine.current.as_mut().unwrap().game.combat.as_mut().unwrap();
            c.creatures.iter_mut().find(|cr| cr.id == e0.0).unwrap().intent =
                Some(Intent::Attack { damage: dmg });
            observe_enemy_acting(c, e0);
            promote_enemy_memory(c);
        }

        let TrainingStep::Observed(obs3) = engine
            .training_observation(StepProgress::default())
            .unwrap()
        else {
            panic!("Expected combat observation");
        };
        let prev_positions: Vec<Option<usize>> = obs3
            .typed_entities
            .iter()
            .filter_map(|e| match e {
                crate::sim::typed::TypedEntity::PreviousIntent(pi) if pi.applicable => Some(pi.position),
                _ => None,
            })
            .collect();
        assert_eq!(prev_positions, vec![Some(0), Some(1), Some(2)]);

        let frame3 = encode(&obs3, &vocab).unwrap();
        let layout3 = Layout::new(&frame3, &vocab.scene_policy(), 0);
        let backbone3 = layout3
            .retained
            .as_ref()
            .map_or(layout3.actor_inputs.as_ref().map_or(frame3.rows.offsets.len() - 1, Vec::len), Vec::len);
        assert_eq!(
            backbone3,
            base_backbone + 2,
            "V8 binds 3-turn PreviousIntent via owner_tags (+2 tokens over 1-turn placeholder) so turn 0/1/2 never collide without SceneEncoder GNN"
        );
        assert!(
            layout3.graph.tags.len() >= layout0.graph.tags.len() + 2,
            "3-turn PreviousIntent must emit owner-binding tags to its enemy"
        );
    }
}
