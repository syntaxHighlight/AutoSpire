use crate::enc::fields::fields_of;
use crate::enc::programs::Effect;
use crate::enc::vocab::EncAssets;
use crate::sim::engine::StaticMap;
use ahash::{AHashMap, AHashSet, AHasher};
use serde_json::{json, Map, Value};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::sync::Arc;

pub struct CachedMapCompress {
    pub keep: AHashSet<String>,
    pub node_programs: AHashMap<String, Arc<Effect>>,
    pub markers: BTreeSet<String>,
    pub n_nodes: usize,
    pub n_edges: usize,
}

pub struct CachedStaticMap {
    pub kept_entities: Vec<Map<String, Value>>,
    pub node_programs: AHashMap<String, Arc<Effect>>,
    pub kept_relations: Vec<(String, String, String)>,
}

fn marker_source(cid: &str) -> Option<&'static str> {
    match cid {
        "Treasure" => Some("CARD.SPOILS_MAP"),
        "Elite" | "Monster" => Some("RELIC.FUR_COAT"),
        _ => None,
    }
}

fn is_marker_content(cid: &str) -> bool {
    matches!(cid, "CARD.SPOILS_MAP" | "RELIC.FUR_COAT")
}

fn marked_node(node: &Map<String, Value>, markers: &BTreeSet<String>) -> Map<String, Value> {
    let mut out = node.clone();
    let cid = node.get("content_id").and_then(|v| v.as_str()).unwrap_or("");
    let src = marker_source(cid).filter(|&s| markers.contains(s));
    out.insert(
        "marker_source".into(),
        match src {
            Some(s) => json!(s),
            None => json!({"known": false}),
        },
    );
    out
}

fn route_program(
    assets: &EncAssets,
    rooms: &[Map<String, Value>],
    links: &[(usize, usize)],
    free: &[(usize, usize)],
    budget: Option<i64>,
) -> Arc<Effect> {
    let root_floor = rooms[0].get("floor").and_then(|v| v.as_i64()).unwrap_or(0);
    let mut groups: HashMap<String, usize> = HashMap::new();
    let mut totals: Vec<(Map<String, Value>, i64)> = Vec::new();
    let mut index: Vec<usize> = Vec::with_capacity(rooms.len());

    for room in rooms {
        let mut data = Map::new();
        for (k, v) in room {
            if !matches!(k.as_str(), "floor" | "row" | "col" | "x" | "y") {
                data.insert(k.clone(), v.clone());
            }
        }
        let fl = room.get("floor").and_then(|v| v.as_i64()).unwrap_or(root_floor);
        data.insert("depth".into(), json!(fl - root_floor));
        let key = serde_json::to_string(&Value::Object(data.clone())).unwrap();
        let g = *groups.entry(key).or_insert_with(|| {
            let id = totals.len();
            totals.push((data, 0));
            id
        });
        totals[g].1 += 1;
        index.push(g);
    }

    let n = rooms.len();
    let mut direct: Vec<HashSet<usize>> = vec![HashSet::new(); n];
    let mut flight: Vec<HashSet<usize>> = vec![HashSet::new(); n];
    for &(s, t) in links {
        direct[s].insert(t);
    }
    for &(s, t) in free {
        flight[s].insert(t);
    }

    let distances = |source: usize, allowance: Option<i64>| -> HashMap<usize, i64> {
        let mut costs = HashMap::new();
        costs.insert(source, 0i64);
        let mut stack = vec![source];
        while let Some(node) = stack.pop() {
            let c = costs[&node];
            for &t in direct[node].iter().chain(flight[node].iter()) {
                let spent = c + i64::from(flight[node].contains(&t));
                let ok_budget = allowance.map_or(true, |a| spent <= a);
                if ok_budget && costs.get(&t).map_or(true, |&prev| spent < prev) {
                    costs.insert(t, spent);
                    stack.push(t);
                }
            }
        }
        costs
    };

    let first = distances(0, budget);
    let mut edges: BTreeSet<(usize, usize, String)> = BTreeSet::new();
    for &g in &index {
        edges.insert((g, g, "map_self".into()));
    }
    for (&i, &cost) in &first {
        let rem = budget.map(|b| b - cost);
        for (&j, _) in &distances(i, rem) {
            if i == j {
                continue;
            }
            let (r0, r1) = if direct[i].contains(&j) {
                ("map_forward_direct", "map_reverse_direct")
            } else if flight[i].contains(&j) && budget.map_or(true, |b| cost < b) {
                ("map_free_direct", "map_free_reverse")
            } else {
                ("map_forward_indirect", "map_reverse_indirect")
            };
            edges.insert((index[i], index[j], r0.into()));
            edges.insert((index[j], index[i], r1.into()));
        }
    }
    let nodes = totals
        .into_iter()
        .map(|(mut data, count)| {
            data.insert("count".into(), json!(count));
            fields_of(assets, &Value::Object(data))
        })
        .collect();
    Arc::new(Effect::new(
        nodes,
        edges.into_iter().collect(),
        Vec::new(),
    ))
}

pub fn compress_map(
    assets: &EncAssets,
    entities: Vec<Map<String, Value>>,
    effects: Vec<Arc<Effect>>,
    relations: Vec<(String, String, String)>,
    selected: &[String],
    summary: bool,
    route_cache: &mut AHashMap<String, Arc<Effect>>,
    map_cache: &mut AHashMap<u64, CachedMapCompress>,
) -> (Vec<Map<String, Value>>, Vec<Arc<Effect>>, Vec<(String, String, String)>) {
    // Pass 1: collect references to map_nodes without cloning their Maps!
    let mut node_indices: AHashMap<&str, usize> = AHashMap::new();
    for (i, e) in entities.iter().enumerate() {
        if e.get("entity_type").and_then(|v| v.as_str()) == Some("map_node") {
            if let Some(rf) = e.get("ref").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
                node_indices.insert(rf, i);
            }
        }
    }
    if node_indices.is_empty() {
        return (entities, effects, relations);
    }

    let mut links: Vec<(&str, &str)> = Vec::new();
    let mut referenced_nodes: Vec<&str> = Vec::new();
    for s in selected {
        if node_indices.contains_key(s.as_str()) {
            referenced_nodes.push(s.as_str());
        }
    }
    for (s, t, r) in &relations {
        if r == "map_edge" && node_indices.contains_key(s.as_str()) && node_indices.contains_key(t.as_str()) {
            links.push((s.as_str(), t.as_str()));
        } else {
            if node_indices.contains_key(s.as_str()) {
                referenced_nodes.push(s.as_str());
            }
            if node_indices.contains_key(t.as_str()) {
                referenced_nodes.push(t.as_str());
            }
        }
    }
    for (item, eff) in entities.iter().zip(effects.iter()) {
        if item.get("entity_type").and_then(|v| v.as_str()) == Some("map_node") {
            continue;
        }
        for &(_, many, one) in crate::enc::programs::REFERENCE_KEYS {
            if let Some(arr) = item.get(many).and_then(|v| v.as_array()) {
                for r in arr {
                    if let Some(s) = r.as_str() {
                        if node_indices.contains_key(s) {
                            referenced_nodes.push(s);
                        }
                    }
                }
            }
            if let Some(s) = item.get(one).and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
                if node_indices.contains_key(s) {
                    referenced_nodes.push(s);
                }
            }
        }
        for (_, r, _) in &eff.bindings {
            if node_indices.contains_key(r.as_str()) {
                referenced_nodes.push(r.as_str());
            }
        }
    }
    referenced_nodes.sort_unstable();
    referenced_nodes.dedup();

    let free_travel = entities
        .iter()
        .any(|x| x.get("free_travel").and_then(|v| v.as_bool()) == Some(true));
    let unlimited = entities
        .iter()
        .any(|x| x.get("unlimited_travel").and_then(|v| v.as_bool()) == Some(true));
    let boots = entities.iter().find(|e| {
        e.get("content_id").and_then(|v| v.as_str()) == Some("RELIC.WINGED_BOOTS")
            && e.get("owner_ref").and_then(|v| v.as_str()) == Some("player")
    });
    let budget: Option<i64> = if summary && free_travel && boots.is_some() && !unlimited {
        Some(
            boots
                .unwrap()
                .get("counter")
                .and_then(|v| v.as_i64())
                .unwrap_or(1),
        )
    } else {
        None
    };
    let mut markers: BTreeSet<String> = BTreeSet::new();
    if summary {
        for e in &entities {
            if e.get("owner_ref").and_then(|v| v.as_str()) == Some("player")
                && (e.get("entity_type").and_then(|v| v.as_str()) == Some("relic")
                    || e.get("zone").and_then(|v| v.as_str()) == Some("deck"))
            {
                if let Some(cid) = e.get("content_id").and_then(|v| v.as_str()) {
                    if is_marker_content(cid) {
                        markers.insert(cid.to_owned());
                    }
                }
            }
        }
    }

    // Fast exact fingerprint for the entire map compression input
    let mut hasher = AHasher::default();
    summary.hash(&mut hasher);
    free_travel.hash(&mut hasher);
    budget.hash(&mut hasher);
    for m in &markers {
        m.hash(&mut hasher);
    }
    referenced_nodes.len().hash(&mut hasher);
    for &r in &referenced_nodes {
        r.hash(&mut hasher);
    }
    node_indices.len().hash(&mut hasher);
    for e in &entities {
        if e.get("entity_type").and_then(|v| v.as_str()) == Some("map_node") {
            e.get("ref").and_then(|v| v.as_str()).unwrap_or("").hash(&mut hasher);
            e.get("content_id").and_then(|v| v.as_str()).unwrap_or("").hash(&mut hasher);
            e.get("floor").and_then(|v| v.as_i64()).unwrap_or(-1).hash(&mut hasher);
            e.get("current").and_then(|v| v.as_bool()).unwrap_or(false).hash(&mut hasher);
            e.get("visited").and_then(|v| v.as_bool()).unwrap_or(false).hash(&mut hasher);
            e.get("selectable").and_then(|v| v.as_bool()).unwrap_or(false).hash(&mut hasher);
            e.get("quest_marker").and_then(|v| v.as_bool()).unwrap_or(false).hash(&mut hasher);
            e.get("x").and_then(|v| v.as_i64()).unwrap_or(-1).hash(&mut hasher);
            e.get("y").and_then(|v| v.as_i64()).unwrap_or(-1).hash(&mut hasher);
            e.len().hash(&mut hasher);
        }
    }
    links.len().hash(&mut hasher);
    for &(s, t) in &links {
        s.hash(&mut hasher);
        t.hash(&mut hasher);
    }
    let fp = hasher.finish();
    let n_nodes_cur = node_indices.len();
    let n_edges_cur = links.len();

    if let Some(hit) = map_cache.get(&fp) {
        if hit.n_nodes == n_nodes_cur && hit.n_edges == n_edges_cur && hit.markers == markers {
            let keep_set = &hit.keep;
            let node_progs = &hit.node_programs;
            let mut all_node_refs: AHashSet<String> = AHashSet::with_capacity(n_nodes_cur);
            for &rf in node_indices.keys() {
                all_node_refs.insert(rf.to_owned());
            }
            let mut kept_entities = Vec::with_capacity(entities.len().saturating_sub(n_nodes_cur) + keep_set.len());
            let mut kept_effects = Vec::with_capacity(effects.len().saturating_sub(n_nodes_cur) + keep_set.len());
            for (mut item, mut eff) in entities.into_iter().zip(effects.into_iter()) {
                if item.get("entity_type").and_then(|v| v.as_str()) == Some("map_node") {
                    let rf = item.get("ref").and_then(|v| v.as_str()).unwrap_or("");
                    if !keep_set.contains(rf) {
                        continue;
                    }
                    if let Some(p) = node_progs.get(rf) {
                        eff = Arc::clone(p);
                    }
                    if summary && item.get("quest_marker").and_then(|v| v.as_bool()) == Some(true) {
                        item = marked_node(&item, &markers);
                    }
                }
                kept_entities.push(item);
                kept_effects.push(eff);
            }
            let kept_relations = relations
                .into_iter()
                .filter(|(s, t, r)| {
                    !(r == "map_edge"
                        && all_node_refs.contains(s)
                        && all_node_refs.contains(t)
                        && !(keep_set.contains(s) && keep_set.contains(t)))
                })
                .collect();
            return (kept_entities, kept_effects, kept_relations);
        }
    }

    // Cache miss: compute full route programs
    let mut nodes: HashMap<String, Map<String, Value>> = HashMap::with_capacity(n_nodes_cur);
    for (&rf, &idx) in &node_indices {
        nodes.insert(rf.to_owned(), entities[idx].clone());
    }
    let mut referenced: HashSet<String> = referenced_nodes.iter().map(|s| (*s).to_owned()).collect();
    let _ = &mut referenced;
    let links_owned: Vec<(String, String)> = links.iter().map(|&(s, t)| (s.to_owned(), t.to_owned())).collect();
    let links = links_owned;

    // Build forward & steps
    let mut forward: HashMap<&str, Vec<&str>> = HashMap::new();
    for k in nodes.keys() {
        forward.insert(k.as_str(), Vec::new());
    }
    let mut entered: HashSet<&str> = HashSet::new();
    for (s, t) in &links {
        forward.get_mut(s.as_str()).unwrap().push(t.as_str());
        entered.insert(t.as_str());
    }

    let mut plan_nodes: HashMap<String, Map<String, Value>> = HashMap::new();
    for (rf, node) in &nodes {
        let v = if summary && node.get("quest_marker").and_then(|v| v.as_bool()) == Some(true) {
            marked_node(node, &markers)
        } else {
            node.clone()
        };
        plan_nodes.insert(rf.clone(), v);
    }

    let steps: HashMap<&str, Vec<&str>> = if free_travel {
        let mut floors: HashMap<i64, Vec<&str>> = HashMap::new();
        for (rf, x) in &plan_nodes {
            if let Some(fl) = x.get("floor").and_then(|v| v.as_i64()) {
                floors.entry(fl).or_default().push(rf.as_str());
            }
        }
        plan_nodes
            .iter()
            .map(|(rf, x)| {
                let mut set: BTreeSet<&str> = forward[rf.as_str()].iter().copied().collect();
                if let Some(fl) = x.get("floor").and_then(|v| v.as_i64()) {
                    if let Some(next_f) = floors.get(&(fl + 1)) {
                        set.extend(next_f.iter().copied());
                    }
                }
                (rf.as_str(), set.into_iter().collect())
            })
            .collect()
    } else {
        forward.clone()
    };

    let current: Vec<&str> = plan_nodes
        .iter()
        .filter(|(_, x)| x.get("current").and_then(|v| v.as_bool()) == Some(true))
        .map(|(rf, _)| rf.as_str())
        .collect();
    let frontier: HashSet<&str> = if !current.is_empty() {
        current
            .iter()
            .flat_map(|&c| steps[c].iter().copied())
            .collect()
    } else {
        plan_nodes
            .keys()
            .map(String::as_str)
            .filter(|r| !entered.contains(r))
            .collect()
    };
    let mut keep: HashSet<String> = HashSet::new();
    for &c in &current {
        keep.insert(c.to_owned());
    }
    for &f in &frontier {
        keep.insert(f.to_owned());
    }
    for r in &referenced {
        if nodes.contains_key(r) {
            keep.insert(r.clone());
        }
    }

    let current_set: HashSet<&str> = current.iter().copied().collect();
    let mut node_programs: HashMap<String, Arc<Effect>> = HashMap::new();
    let mut to_prog: Vec<String> = keep
        .iter()
        .filter(|r| !current_set.contains(r.as_str()))
        .cloned()
        .collect();
    to_prog.sort();

    for root in to_prog {
        let rem_budget = budget.map(|b| {
            let used = !current.is_empty()
                && current
                    .iter()
                    .all(|&c| !forward[c].contains(&root.as_str()));
            (b - i64::from(used)).max(0)
        });
        // Shortest off-path cost from root
        let mut cost: HashMap<&str, i64> = HashMap::new();
        cost.insert(root.as_str(), 0);
        let mut stack = vec![root.as_str()];
        while let Some(src) = stack.pop() {
            let c = cost[src];
            for &tgt in &steps[src] {
                let is_free = !forward[src].contains(&tgt);
                let spent = c + i64::from(is_free);
                if rem_budget.map_or(true, |b| spent <= b)
                    && cost.get(tgt).map_or(true, |&prev| spent < prev)
                {
                    cost.insert(tgt, spent);
                    stack.push(tgt);
                }
            }
        }
        let mut rest: Vec<&str> = cost
            .keys()
            .copied()
            .filter(|&r| r != root.as_str())
            .collect();
        rest.sort_unstable();
        let mut order: Vec<&str> = Vec::with_capacity(1 + rest.len());
        order.push(root.as_str());
        order.extend(rest);
        let idx_map: HashMap<&str, usize> = order
            .iter()
            .enumerate()
            .map(|(i, &r)| (r, i))
            .collect();
        let static_rooms: Vec<Map<String, Value>> = order
            .iter()
            .map(|&r| {
                plan_nodes[r]
                    .iter()
                    .filter(|(k, _)| !matches!(k.as_str(), "ref" | "current" | "visited" | "selectable"))
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect()
            })
            .collect();
        let mut dir_links: Vec<(usize, usize)> = Vec::new();
        let mut free_links: Vec<(usize, usize)> = Vec::new();
        for (i, &r) in order.iter().enumerate() {
            for &t in &forward[r] {
                if let Some(&j) = idx_map.get(t) {
                    dir_links.push((i, j));
                }
            }
            for &t in &steps[r] {
                if !forward[r].contains(&t) {
                    if let Some(&j) = idx_map.get(t) {
                        if rem_budget.map_or(true, |b| cost[r] < b) {
                            free_links.push((i, j));
                        }
                    }
                }
            }
        }
        dir_links.sort_unstable();
        dir_links.dedup();
        free_links.sort_unstable();
        free_links.dedup();

        let key = serde_json::to_string(&json!([
            static_rooms
                .iter()
                .map(|m| Value::Object(m.clone()))
                .collect::<Vec<_>>(),
            dir_links,
            free_links,
            rem_budget
        ]))
        .unwrap();
        let prog = if let Some(cached) = route_cache.get(&key) {
            Arc::clone(cached)
        } else {
            let p = route_program(assets, &static_rooms, &dir_links, &free_links, rem_budget);
            if route_cache.len() >= 4096 {
                route_cache.clear();
            }
            route_cache.insert(key, Arc::clone(&p));
            p
        };
        node_programs.insert(root, prog);
    }

    if map_cache.len() >= 128 {
        map_cache.clear();
    }
    map_cache.insert(
        fp,
        CachedMapCompress {
            keep: keep.iter().cloned().collect(),
            node_programs: node_programs.iter().map(|(k, v)| (k.clone(), Arc::clone(v))).collect(),
            markers: markers.clone(),
            n_nodes: n_nodes_cur,
            n_edges: n_edges_cur,
        },
    );

    let mut kept_entities = Vec::with_capacity(entities.len());
    let mut kept_effects = Vec::with_capacity(effects.len());
    for (mut item, mut eff) in entities.into_iter().zip(effects.into_iter()) {
        if item.get("entity_type").and_then(|v| v.as_str()) == Some("map_node") {
            let rf = item
                .get("ref")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_owned();
            if !keep.contains(rf.as_str()) {
                continue;
            }
            if summary && item.get("quest_marker").and_then(|v| v.as_bool()) == Some(true) {
                item = marked_node(&item, &markers);
            }
            if let Some(p) = node_programs.get(rf.as_str()) {
                eff = Arc::clone(p);
            }
        }
        kept_entities.push(item);
        kept_effects.push(eff);
    }
    let kept_relations = relations
        .into_iter()
        .filter(|(s, t, r)| {
            !(r == "map_edge"
                && nodes.contains_key(s)
                && nodes.contains_key(t)
                && !(keep.contains(s) && keep.contains(t)))
        })
        .collect();
    (kept_entities, kept_effects, kept_relations)
}

/// Fast path for `SplitFrame`: compress a `StaticMap` ONCE per `(unique_id, free_travel, budget, markers, referenced_nodes)`
/// and cache the exact 1..4 kept `map_node`s, their `Arc<Effect>` programs, and kept `map_edge` relations!
pub fn compress_static_map<'a>(
    assets: &EncAssets,
    smap: &StaticMap,
    free_travel: bool,
    budget: Option<i64>,
    markers: &BTreeSet<String>,
    referenced_nodes: &[&str],
    summary: bool,
    route_cache: &mut AHashMap<String, Arc<Effect>>,
    static_cache: &'a mut AHashMap<u64, CachedStaticMap>,
) -> &'a CachedStaticMap {
    let mut hasher = AHasher::default();
    smap.unique_id.hash(&mut hasher);
    summary.hash(&mut hasher);
    free_travel.hash(&mut hasher);
    budget.hash(&mut hasher);
    for m in markers {
        m.hash(&mut hasher);
    }
    referenced_nodes.len().hash(&mut hasher);
    for &r in referenced_nodes {
        r.hash(&mut hasher);
    }
    let key = hasher.finish();
    if !static_cache.contains_key(&key) {
        let mut nodes: AHashMap<&str, &Map<String, Value>> = AHashMap::with_capacity(smap.entities_maps.len());
        for e in &smap.entities_maps {
            if e.get("entity_type").and_then(|v| v.as_str()) == Some("map_node") {
                if let Some(rf) = e.get("ref").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
                    nodes.insert(rf, e);
                }
            }
        }
        let mut forward: AHashMap<&str, Vec<&str>> = AHashMap::with_capacity(nodes.len());
        for &k in nodes.keys() {
            forward.insert(k, Vec::new());
        }
        let mut entered: AHashSet<&str> = AHashSet::new();
        for (s, t, r) in &smap.relations {
            if r == "map_edge" && nodes.contains_key(s.as_str()) && nodes.contains_key(t.as_str()) {
                forward.get_mut(s.as_str()).unwrap().push(t.as_str());
                entered.insert(t.as_str());
            }
        }
        let mut plan_nodes: AHashMap<&str, Map<String, Value>> = AHashMap::with_capacity(nodes.len());
        for (&rf, &node) in &nodes {
            let v = if summary && node.get("quest_marker").and_then(|v| v.as_bool()) == Some(true) {
                marked_node(node, markers)
            } else {
                node.clone()
            };
            plan_nodes.insert(rf, v);
        }
        let steps: AHashMap<&str, Vec<&str>> = if free_travel {
            let mut floors: AHashMap<i64, Vec<&str>> = AHashMap::new();
            for (&rf, x) in &plan_nodes {
                if let Some(fl) = x.get("floor").and_then(|v| v.as_i64()) {
                    floors.entry(fl).or_default().push(rf);
                }
            }
            plan_nodes
                .iter()
                .map(|(&rf, x)| {
                    let mut set: BTreeSet<&str> = forward[rf].iter().copied().collect();
                    if let Some(fl) = x.get("floor").and_then(|v| v.as_i64()) {
                        if let Some(next_f) = floors.get(&(fl + 1)) {
                            set.extend(next_f.iter().copied());
                        }
                    }
                    (rf, set.into_iter().collect())
                })
                .collect()
        } else {
            forward.clone()
        };
        let current: Vec<&str> = plan_nodes
            .iter()
            .filter(|(_, x)| x.get("current").and_then(|v| v.as_bool()) == Some(true))
            .map(|(&rf, _)| rf)
            .collect();
        let frontier: AHashSet<&str> = if !current.is_empty() {
            current.iter().flat_map(|&c| steps[c].iter().copied()).collect()
        } else {
            plan_nodes
                .keys()
                .copied()
                .filter(|r| !entered.contains(r))
                .collect()
        };
        let mut keep: AHashSet<&str> = AHashSet::new();
        for &c in &current {
            keep.insert(c);
        }
        for &f in &frontier {
            keep.insert(f);
        }
        for &r in referenced_nodes {
            if nodes.contains_key(r) {
                keep.insert(r);
            }
        }
        let current_set: AHashSet<&str> = current.iter().copied().collect();
        let mut node_programs: AHashMap<String, Arc<Effect>> = AHashMap::new();
        let mut to_prog: Vec<&str> = keep
            .iter()
            .copied()
            .filter(|r| !current_set.contains(r))
            .collect();
        to_prog.sort_unstable();

        for root in to_prog {
            let rem_budget = budget.map(|b| {
                let used = !current.is_empty() && current.iter().all(|&c| !forward[c].contains(&root));
                (b - i64::from(used)).max(0)
            });
            let mut cost: AHashMap<&str, i64> = AHashMap::new();
            cost.insert(root, 0);
            let mut stack = vec![root];
            while let Some(src) = stack.pop() {
                let c = cost[src];
                for &tgt in &steps[src] {
                    let is_free = !forward[src].contains(&tgt);
                    let spent = c + i64::from(is_free);
                    if rem_budget.map_or(true, |b| spent <= b)
                        && cost.get(tgt).map_or(true, |&prev| spent < prev)
                    {
                        cost.insert(tgt, spent);
                        stack.push(tgt);
                    }
                }
            }
            let mut rest: Vec<&str> = cost.keys().copied().filter(|&r| r != root).collect();
            rest.sort_unstable();
            let mut order: Vec<&str> = Vec::with_capacity(1 + rest.len());
            order.push(root);
            order.extend(rest);
            let idx_map: AHashMap<&str, usize> = order.iter().enumerate().map(|(i, &r)| (r, i)).collect();
            let static_rooms: Vec<Map<String, Value>> = order
                .iter()
                .map(|&r| {
                    plan_nodes[r]
                        .iter()
                        .filter(|(k, _)| !matches!(k.as_str(), "ref" | "current" | "visited" | "selectable"))
                        .map(|(k, v)| (k.clone(), v.clone()))
                        .collect()
                })
                .collect();
            let mut dir_links: Vec<(usize, usize)> = Vec::new();
            let mut free_links: Vec<(usize, usize)> = Vec::new();
            for (i, &r) in order.iter().enumerate() {
                for &t in &forward[r] {
                    if let Some(&j) = idx_map.get(t) {
                        dir_links.push((i, j));
                    }
                }
                for &t in &steps[r] {
                    if !forward[r].contains(&t) {
                        if let Some(&j) = idx_map.get(t) {
                            if rem_budget.map_or(true, |b| cost[r] < b) {
                                free_links.push((i, j));
                            }
                        }
                    }
                }
            }
            dir_links.sort_unstable();
            dir_links.dedup();
            free_links.sort_unstable();
            free_links.dedup();

            let rkey = serde_json::to_string(&json!([
                static_rooms.iter().map(|m| Value::Object(m.clone())).collect::<Vec<_>>(),
                dir_links,
                free_links,
                rem_budget
            ]))
            .unwrap();
            let prog = if let Some(cached) = route_cache.get(&rkey) {
                Arc::clone(cached)
            } else {
                let p = route_program(assets, &static_rooms, &dir_links, &free_links, rem_budget);
                if route_cache.len() >= 4096 {
                    route_cache.clear();
                }
                route_cache.insert(rkey, Arc::clone(&p));
                p
            };
            node_programs.insert(root.to_owned(), prog);
        }

        let mut kept_entities = Vec::with_capacity(keep.len());
        for item in &smap.entities_maps {
            if item.get("entity_type").and_then(|v| v.as_str()) == Some("map_node") {
                let rf = item.get("ref").and_then(|v| v.as_str()).unwrap_or("");
                if !keep.contains(rf) {
                    continue;
                }
                if summary && item.get("quest_marker").and_then(|v| v.as_bool()) == Some(true) {
                    kept_entities.push(marked_node(item, markers));
                } else {
                    kept_entities.push(item.clone());
                }
            } else {
                kept_entities.push(item.clone());
            }
        }
        let kept_relations = smap
            .relations
            .iter()
            .filter(|(s, t, r)| {
                !(r == "map_edge"
                    && nodes.contains_key(s.as_str())
                    && nodes.contains_key(t.as_str())
                    && !(keep.contains(s.as_str()) && keep.contains(t.as_str())))
            })
            .cloned()
            .collect();
        if static_cache.len() >= 128 {
            static_cache.clear();
        }
        static_cache.insert(
            key,
            CachedStaticMap {
                kept_entities,
                node_programs,
                kept_relations,
            },
        );
    }
    static_cache.get(&key).unwrap()
}
