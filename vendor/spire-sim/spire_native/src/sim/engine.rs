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

pub struct StaticMap {
    pub unique_id: u64,
    pub identity_id: u64,
    pub entities_maps: Vec<Map<String, Value>>,
    pub relations: Vec<(String, String, String)>,
    pub summary: Option<Map<String, Value>>,
}

/// Training supervision only. Keep instance IDs outside the public observation.
#[derive(Default)]
pub struct EnemyEvidence {
    pub encounter: u64,
    pub active: Vec<u32>,
    pub removed: Vec<u32>,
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

#[cfg(test)]
fn room_category_flags(entity: &Map<String, Value>) -> [u32; 5] {
    match entity.get("content_id").and_then(Value::as_str) {
        Some("Elite") => [1, 0, 0, 0, 0],
        Some("RestSite") => [0, 1, 0, 0, 0],
        Some("Shop") => [0, 0, 1, 0, 0],
        Some("Event") | Some("Unknown") => [0, 0, 0, 1, 0],
        Some("Treasure") => [0, 0, 0, 0, 1],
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
fn compute_static_map_dp(
    entities_maps: &mut [Map<String, Value>],
    relations: &[(String, String, String)],
) -> Option<Map<String, Value>> {
    let n = entities_maps.len();
    if n == 0 {
        return None;
    }
    let mut ref_to_idx: HashMap<&str, usize> = HashMap::with_capacity(n);
    for (i, entity) in entities_maps.iter().enumerate() {
        if let Some(r) = entity.get("ref").and_then(Value::as_str) {
            ref_to_idx.insert(r, i);
        }
    }
    let mut children = vec![Vec::<usize>::new(); n];
    let mut parents = vec![Vec::<usize>::new(); n];
    let mut in_deg = vec![0usize; n];
    let mut out_deg = vec![0usize; n];
    for (src, dst, role) in relations {
        if role != "map_edge" && role != "map_child" {
            continue;
        }
        if let (Some(&u), Some(&v)) = (ref_to_idx.get(src.as_str()), ref_to_idx.get(dst.as_str())) {
            if u != v {
                children[u].push(v);
                parents[v].push(u);
                out_deg[u] += 1;
                in_deg[v] += 1;
            }
        }
    }

    // Reverse topological order (Kahn's algorithm from sinks upward).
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
    // Fallback for any nodes in cycles (should not occur in STS2 Act DAGs).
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

    let self_flags: Vec<[u32; 5]> = entities_maps.iter().map(room_category_flags).collect();
    let mut floors_to_boss = vec![0u32; n];
    let mut min_counts = vec![[0u32; 5]; n];
    let mut max_counts = vec![[0u32; 5]; n];
    let mut act_boss: Vec<Option<String>> = vec![None; n];

    for &u in &order {
        if entities_maps[u].get("content_id").and_then(Value::as_str) == Some("Boss") {
            act_boss[u] = entities_maps[u]
                .get("encounter")
                .and_then(Value::as_str)
                .map(str::to_owned);
        }
        if children[u].is_empty() {
            continue;
        }
        let mut best_floors = 0u32;
        let mut lo = [u32::MAX; 5];
        let mut hi = [0u32; 5];
        for &v in &children[u] {
            best_floors = best_floors.max(1 + floors_to_boss[v]);
            for k in 0..5 {
                lo[k] = lo[k].min(self_flags[v][k] + min_counts[v][k]);
                hi[k] = hi[k].max(self_flags[v][k] + max_counts[v][k]);
            }
            if act_boss[u].is_none() {
                act_boss[u] = act_boss[v].clone();
            }
        }
        floors_to_boss[u] = best_floors;
        min_counts[u] = lo;
        max_counts[u] = hi;
    }

    for u in 0..n {
        insert_dp_fields(
            &mut entities_maps[u],
            floors_to_boss[u],
            min_counts[u],
            max_counts[u],
        );
    }

    let mut summary = Map::new();
    summary.insert("entity_type".into(), Value::from("map_summary"));
    summary.insert("ref".into(), Value::from("map_summary"));
    if let Some(origin) = entities_maps
        .iter()
        .position(|e| e.get("current") == Some(&Value::Bool(true)))
    {
        insert_dp_fields(
            &mut summary,
            floors_to_boss[origin],
            min_counts[origin],
            max_counts[origin],
        );
        if let Some(boss) = &act_boss[origin] {
            summary.insert("encounter".into(), Value::from(boss.as_str()));
        }
        if let Some(floor) = entities_maps[origin].get("floor") {
            summary.insert("floor".into(), floor.clone());
        }
    } else {
        let roots: Vec<usize> = (0..n).filter(|&u| in_deg[u] == 0).collect();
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
            best_floors = best_floors.max(floors_to_boss[r]);
            for k in 0..5 {
                lo[k] = lo[k].min(self_flags[r][k] + min_counts[r][k]);
                hi[k] = hi[k].max(self_flags[r][k] + max_counts[r][k]);
            }
            if boss_id.is_none() {
                boss_id = act_boss[r].clone();
            }
        }
        insert_dp_fields(&mut summary, best_floors, lo, hi);
        if let Some(boss) = boss_id {
            summary.insert("encounter".into(), Value::from(boss));
        }
    }
    Some(summary)
}

#[cfg(test)]
fn build_static_map(map_val: &Value) -> Arc<StaticMap> {
    let mut entities_maps = map_val
        .get("entities")
        .and_then(Value::as_array)
        .map(|entities| static_entities(entities))
        .unwrap_or_default();
    let mut relations = Vec::new();
    if let Some(arr) = map_val.get("relations").and_then(Value::as_array) {
        relations.reserve(arr.len());
        for rv in arr {
            if let (Some(s), Some(t), Some(r)) = (
                rv.get("source").and_then(Value::as_str),
                rv.get("target").and_then(Value::as_str),
                rv.get("role").and_then(Value::as_str),
            ) {
                relations.push((s.to_owned(), t.to_owned(), r.to_owned()));
            }
        }
    }
    let summary = compute_static_map_dp(&mut entities_maps, &relations);
    let unique_id = STATIC_MAP_GEN.fetch_add(1, Ordering::Relaxed);
    Arc::new(StaticMap {
        unique_id,
        identity_id: unique_id,
        entities_maps,
        relations,
        summary,
    })
}

fn build_static_map_from_run(
    run: &sts2_core::runstate::RunState,
    identity_id: u64,
) -> Arc<StaticMap> {
    let Some(map) = run.current_act_map.as_ref() else {
        let unique_id = STATIC_MAP_GEN.fetch_add(1, Ordering::Relaxed);
        return Arc::new(StaticMap {
            unique_id,
            identity_id,
            entities_maps: Vec::new(),
            relations: Vec::new(),
            summary: None,
        });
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
        let unique_id = STATIC_MAP_GEN.fetch_add(1, Ordering::Relaxed);
        return Arc::new(StaticMap {
            unique_id,
            identity_id,
            entities_maps: Vec::new(),
            relations: Vec::new(),
            summary: None,
        });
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
    let start = map.start.map(|id| map.points[usize::from(id)].coord);
    let entered = run.act_index == 1 || run.act_floor > 0;
    let current = run
        .visited_map_coords
        .last()
        .copied()
        .or_else(|| entered.then_some(start).flatten());

    let mut refs: Vec<String> = Vec::with_capacity(n);
    for &id in &ordered {
        let coord = map.points[usize::from(id)].coord;
        refs.push(format!("map:{}:{}", coord.col, coord.row));
    }

    let mut entities_maps = Vec::with_capacity(n);
    let mut relations = Vec::new();
    let mut children = vec![Vec::<usize>::new(); n];
    let mut parents = vec![Vec::<usize>::new(); n];
    let mut in_deg = vec![0usize; n];
    let mut out_deg = vec![0usize; n];
    let mut self_flags = Vec::with_capacity(n);
    let mut act_boss: Vec<Option<String>> = vec![None; n];
    let mut origin_idx: Option<usize> = None;

    for (u, &id) in ordered.iter().enumerate() {
        let point = &map.points[usize::from(id)];
        let coord = point.coord;
        let is_current = current == Some(coord);
        if is_current && origin_idx.is_none() {
            origin_idx = Some(u);
        }
        let mut node = Map::with_capacity(16);
        node.insert("ref".into(), Value::from(refs[u].clone()));
        node.insert("entity_type".into(), Value::from("map_node"));
        node.insert("content_id".into(), Value::from(format!("{:?}", point.point_type)));
        node.insert("floor".into(), Value::from(coord.row));
        node.insert("col".into(), Value::from(coord.col));
        node.insert("current".into(), Value::from(is_current));
        node.insert(
            "visited".into(),
            Value::from((entered && start == Some(coord)) || run.visited_map_coords.contains(&coord)),
        );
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
        entities_maps.push(node);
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

    for &u in &order {
        if children[u].is_empty() {
            continue;
        }
        let mut best_floors = 0u32;
        let mut lo = [u32::MAX; 5];
        let mut hi = [0u32; 5];
        for &v in &children[u] {
            best_floors = best_floors.max(1 + floors_to_boss[v]);
            for k in 0..5 {
                lo[k] = lo[k].min(self_flags[v][k] + min_counts[v][k]);
                hi[k] = hi[k].max(self_flags[v][k] + max_counts[v][k]);
            }
            if act_boss[u].is_none() {
                act_boss[u] = act_boss[v].clone();
            }
        }
        floors_to_boss[u] = best_floors;
        min_counts[u] = lo;
        max_counts[u] = hi;
    }

    for u in 0..n {
        insert_dp_fields(
            &mut entities_maps[u],
            floors_to_boss[u],
            min_counts[u],
            max_counts[u],
        );
    }

    let mut summary = Map::new();
    summary.insert("entity_type".into(), Value::from("map_summary"));
    summary.insert("ref".into(), Value::from("map_summary"));
    if let Some(origin) = origin_idx {
        insert_dp_fields(
            &mut summary,
            floors_to_boss[origin],
            min_counts[origin],
            max_counts[origin],
        );
        if let Some(boss) = &act_boss[origin] {
            summary.insert("encounter".into(), Value::from(boss.as_str()));
        }
        if let Some(floor) = entities_maps[origin].get("floor") {
            summary.insert("floor".into(), floor.clone());
        }
    } else {
        let roots: Vec<usize> = (0..n).filter(|&u| in_deg[u] == 0).collect();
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
            best_floors = best_floors.max(floors_to_boss[r]);
            for k in 0..5 {
                lo[k] = lo[k].min(self_flags[r][k] + min_counts[r][k]);
                hi[k] = hi[k].max(self_flags[r][k] + max_counts[r][k]);
            }
            if boss_id.is_none() {
                boss_id = act_boss[r].clone();
            }
        }
        insert_dp_fields(&mut summary, best_floors, lo, hi);
        if let Some(boss) = boss_id {
            summary.insert("encounter".into(), Value::from(boss));
        }
    }

    Arc::new(StaticMap {
        unique_id: STATIC_MAP_GEN.fetch_add(1, Ordering::Relaxed),
        identity_id,
        entities_maps,
        relations,
        summary: Some(summary),
    })
}

static EPISODE_COUNTER: AtomicU64 = AtomicU64::new(1);

pub struct NativeTrainingEngine {
    pub current: Option<Campaign>,
    pub privileged: bool,
    // DecisionGate fields
    pub version: u64,
    pub decisions: u64,
    pub encounters: u64,
    pub encounter_base: u64,
    pub initialization: Option<String>,
    pub ascension: u8,
    pub episode_id: String,
    training_candidates: Option<Arc<Vec<Candidate>>>,
    training_future: Arc<Vec<CriticRow>>,
    // Section cache (avoids rebuilding deck/map/future on unchanged steps)
    deck_ver: Option<u64>,
    deck_cache: Option<DeckSnapshot>,
    deck_static: Option<Arc<StaticDeck>>,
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
            encounters: 0,
            encounter_base: 0,
            initialization: None,
            ascension: 10,
            episode_id: String::new(),
            training_candidates: None,
            training_future: Default::default(),
            deck_ver: None,
            deck_cache: None,
            deck_static: None,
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
        self.encounter_base = self.encounters;
        self.version += 1;
        self.training_candidates = None;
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

}

pub(crate) fn automatic(candidates: &[Candidate]) -> bool {
    candidates.len() == 1
}

pub(crate) enum TrainingStep {
    Forced(ForcedStep),
    Observed(TrainingObservation),
}

/// Only uninterrupted visibility, progress and execution evidence cross an
/// automatic boundary. Moving on the same Act map preserves `map_identity`.
pub(crate) struct ForcedStep {
    pub progress: StepProgress,
    pub map_identity: Option<u64>,
    pub enemies: EnemyEvidence,
    pub candidates: Arc<Vec<Candidate>>,
}

/// A transient view for the numerical encoder. Published fields remain
/// heterogeneous, as required by the installed vocabulary. The command,
/// boundary, candidates, static versions and Critic never use a JSON packet.
#[derive(Default)]
pub(crate) struct TrainingObservation {
    pub progress: StepProgress,
    pub victory: Option<bool>,
    pub in_combat: bool,
    pub typed_entities: Vec<TypedEntity>,
    pub entities: Vec<Map<String, Value>>,
    pub combat_piles: TypedCombatPiles,
    pub combat_insert_pos: usize,
    pub relations: Vec<TypedRelation>,
    pub selection: Value,
    pub candidates: Arc<Vec<Candidate>>,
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

    fn training_observation(&mut self, progress: StepProgress) -> Result<TrainingStep, String> {
        let campaign = self.current.as_ref().unwrap();
        for m in &campaign.game.emitted_milestones {
            match *m {
                sts2_core::run_manager::RunMilestone::Begin { number, .. }
                | sts2_core::run_manager::RunMilestone::Win { number, .. } => {
                    self.encounters = self.encounters.max(self.encounter_base + u64::from(number));
                }
                sts2_core::run_manager::RunMilestone::Terminal { .. } => {}
            }
        }
        if campaign.game.phase() == sts2_core::Phase::RunOver {
            return Ok(TrainingStep::Observed(TrainingObservation {
                progress,
                victory: Some(campaign.game.run_state.player_won),
                ..Default::default()
            }));
        }

        let versions = campaign.training_versions(self.privileged);
        if self.deck_ver != Some(versions.deck) {
            let snapshot = deck(&campaign.training_deck())?;
            self.deck_static = Some(build_static_deck(&snapshot));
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
        let (candidates, selection, index) = training_candidates(&decision, deck, &piles)?;
        let candidates = Arc::new(candidates);
        let in_combat = campaign.game.phase() == sts2_core::Phase::Combat;
        let mut enemies = self.enemy_evidence();
        if automatic(&candidates) {
            if let Some(combat) = &campaign.game.combat {
                // public_rows skips a dangling uid even if not marked removed.
                enemies
                    .active
                    .retain(|&uid| combat.creatures.iter().any(|e| e.id.get() == uid));
            }
            let map_identity = (!in_combat
                && campaign
                    .game
                    .run_state
                    .current_act_map
                    .as_ref()
                    .is_some_and(|m| !m.points.is_empty()))
            .then_some(versions.map_identity);
            self.decisions += 1;
            self.training_candidates = Some(candidates.clone());
            return Ok(TrainingStep::Forced(ForcedStep {
                progress,
                map_identity,
                enemies,
                candidates,
            }));
        }
        if self.map_ver != Some(versions.map) {
            self.map_static = Some(build_static_map_from_run(
                &campaign.game.run_state,
                versions.map_identity,
            ));
            self.map_ver = Some(versions.map);
        }
        let mut observation = TrainingObservation {
            progress,
            in_combat,
            enemies,
            deck: self.deck_static.clone(),
            map: self.map_static.clone(),
            deck_insert_pos: 1,
            selection,
            candidates: candidates.clone(),
            ..Default::default()
        };
        let mut actors = campaign.training_actors_typed().into_iter();
        let player = actors.next().ok_or("Missing player")?;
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

    #[test]
    fn static_map_reverse_dp_computes_exact_counts_on_branching_dag() {
        let map_val = serde_json::json!({
            "entities": [
                {"entity_type": "map_node", "ref": "root", "content_id": "Monster", "floor": 1, "current": true},
                {"entity_type": "map_node", "ref": "elite_a", "content_id": "Elite", "floor": 2},
                {"entity_type": "map_node", "ref": "rest_a", "content_id": "RestSite", "floor": 3},
                {"entity_type": "map_node", "ref": "shop_b", "content_id": "Shop", "floor": 2},
                {"entity_type": "map_node", "ref": "event_b", "content_id": "Unknown", "floor": 3},
                {"entity_type": "map_node", "ref": "treasure_b", "content_id": "Treasure", "floor": 4},
                {"entity_type": "map_node", "ref": "boss", "content_id": "Boss", "floor": 5, "encounter": "ENCOUNTER.TEST_BOSS"}
            ],
            "relations": [
                {"source": "root", "target": "elite_a", "role": "map_edge"},
                {"source": "elite_a", "target": "rest_a", "role": "map_edge"},
                {"source": "rest_a", "target": "boss", "role": "map_edge"},
                {"source": "root", "target": "shop_b", "role": "map_edge"},
                {"source": "shop_b", "target": "event_b", "role": "map_edge"},
                {"source": "event_b", "target": "treasure_b", "role": "map_edge"},
                {"source": "treasure_b", "target": "boss", "role": "map_edge"}
            ]
        });
        let sm = build_static_map(&map_val);
        let root = &sm.entities_maps[0];
        assert_eq!(root["floors_to_boss"], 4);
        assert_eq!(root["min_elites"], 0);
        assert_eq!(root["max_elites"], 1);
        assert_eq!(root["min_rests"], 0);
        assert_eq!(root["max_rests"], 1);
        assert_eq!(root["min_shops"], 0);
        assert_eq!(root["max_shops"], 1);
        assert_eq!(root["min_events"], 0);
        assert_eq!(root["max_events"], 1);
        assert_eq!(root["min_treasures"], 0);
        assert_eq!(root["max_treasures"], 1);

        let elite_a = &sm.entities_maps[1];
        assert_eq!(elite_a["floors_to_boss"], 2);
        assert_eq!(elite_a["min_rests"], 1);
        assert_eq!(elite_a["max_rests"], 1);
        assert_eq!(elite_a["max_shops"], 0);

        let summary = sm.summary.as_ref().expect("map_summary must be present");
        assert_eq!(summary["entity_type"], "map_summary");
        assert_eq!(summary["floors_to_boss"], 4);
        assert_eq!(summary["max_elites"], 1);
        assert_eq!(summary["max_treasures"], 1);
        assert_eq!(summary["encounter"], "ENCOUNTER.TEST_BOSS");
    }

    #[test]
    fn static_map_reverse_dp_works_on_real_campaign_map_snapshot() {
        let mut engine = NativeTrainingEngine::new(false);
        engine.reset_training("SILENT", "GRP-97730-3-2", 0).unwrap();
        let campaign = engine.current.as_ref().unwrap();
        let sm = build_static_map_from_run(&campaign.game.run_state, 1);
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
    }
}
