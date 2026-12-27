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
    pub reachable: Arc<Vec<bool>>,
    pub macro_summary: (u32, u32, u32, u32),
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
            reachable: Arc::new(Vec::new()),
            macro_summary: (0, 0, 0, 0),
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
            reachable: Arc::new(Vec::new()),
            macro_summary: (0, 0, 0, 0),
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
    let summary_floors_to_boss: u32;
    let mut reachable = vec![false; n];
    let mut bfs = std::collections::VecDeque::new();
    if let Some(origin) = origin_idx {
        summary_floors_to_boss = floors_to_boss[origin];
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
        for &v in &children[origin] {
            if !reachable[v] {
                reachable[v] = true;
                bfs.push_back(v);
            }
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
            if !reachable[r] {
                reachable[r] = true;
                bfs.push_back(r);
            }
        }
        summary_floors_to_boss = best_floors;
        insert_dp_fields(&mut summary, best_floors, lo, hi);
        if let Some(boss) = boss_id {
            summary.insert("encounter".into(), Value::from(boss));
        }
    }
    while let Some(u) = bfs.pop_front() {
        for &v in &children[u] {
            if !reachable[v] {
                reachable[v] = true;
                bfs.push_back(v);
            }
        }
    }
    let mut reachable_elites = 0u32;
    let mut reachable_rests = 0u32;
    let mut reachable_shops = 0u32;
    for (u, &id) in ordered.iter().enumerate() {
        if !reachable[u] {
            continue;
        }
        let coord = map.points[usize::from(id)].coord;
        if run.visited_map_coords.contains(&coord) {
            reachable[u] = false;
            continue;
        }
        match map.points[usize::from(id)].point_type {
            sts2_core::map::MapPointType::Elite => reachable_elites += 1,
            sts2_core::map::MapPointType::RestSite => reachable_rests += 1,
            sts2_core::map::MapPointType::Shop => reachable_shops += 1,
            _ => {}
        }
    }

    Arc::new(StaticMap {
        unique_id: STATIC_MAP_GEN.fetch_add(1, Ordering::Relaxed),
        identity_id,
        entities_maps,
        relations,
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
    pub encounters: u64,
    pub encounter_base: u64,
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
            cleared_act3_first_boss: false,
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
        self.cleared_act3_first_boss = false;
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
        if progress.boss_act == Some(3) || campaign.game.run_state.at_second_boss_point() {
            self.cleared_act3_first_boss = true;
        }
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
            let victory = campaign.game.run_state.player_won;
            let cleared_act3_first_boss = if campaign.game.run_state.ascension_level >= 10 {
                self.cleared_act3_first_boss || victory
            } else {
                victory
            };
            return Ok(TrainingStep::Observed(TrainingObservation {
                progress,
                victory: Some(victory),
                cleared_act3_first_boss,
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
        let in_combat = campaign.game.phase() == sts2_core::Phase::Combat;
        let active_combat = in_combat
            .then_some(campaign.game.combat.as_ref())
            .flatten();
        let (candidates, selection, index) =
            training_candidates(&decision, deck, &piles, active_combat)?;
        let candidates = Arc::new(candidates);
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
        let scene_kind = classify_scene_kind(in_combat, decision.phase, &candidates);
        let cleared_act3_first_boss =
            campaign.game.run_state.ascension_level >= 10 && self.cleared_act3_first_boss;
        let mut observation = TrainingObservation {
            progress,
            cleared_act3_first_boss,
            in_combat,
            scene_kind,
            enemies,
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
        for node in &sm.entities_maps {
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
            sm.entities_maps
                .iter()
                .find(|e| e.get("ref").and_then(Value::as_str) == Some(r))
                .unwrap_or_else(|| panic!("missing map node {r}"))
        };

        let root_node = by_ref("map:0:1");
        assert_eq!(root_node["current"], true);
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

        let elite_node = by_ref("map:0:2");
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
        assert_eq!(strike_e0.net_energy_delta, -1);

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
        assert_eq!(beam.cards_drawn, 1);
        assert_eq!(beam.net_energy_delta, -1);

        // Defend: gained_block = 5 + 3 = 8, net_energy_delta = -1
        let CandidateConsequence::PlayCard(defend) = find_play(2, None).consequence else {
            panic!("Expected PlayCard consequence");
        };
        assert_eq!(defend.gained_block, 8);
        assert_eq!(defend.net_energy_delta, -1);
        assert_eq!(defend.actual_damage_to_target, 0);

        // Offering: cost=0, +2 energy, +3 draw, -6 hp
        let CandidateConsequence::PlayCard(offering) = find_play(3, None).consequence else {
            panic!("Expected PlayCard consequence");
        };
        assert_eq!(offering.net_energy_delta, 2);
        assert_eq!(offering.cards_drawn, 3);
        assert_eq!(offering.player_hp_delta, -6);

        // SwordBoomerang (RandomEnemy with 2 living enemies): zero damage/kills leakage!
        let CandidateConsequence::PlayCard(boomerang) = find_play(4, None).consequence else {
            panic!("Expected PlayCard consequence");
        };
        assert_eq!(boomerang.actual_damage_to_target, 0);
        assert_eq!(boomerang.actual_hp_loss_to_target, 0);
        assert_eq!(boomerang.total_aoe_hp_loss, 0);
        assert_eq!(boomerang.kills_count, 0);
        assert_eq!(boomerang.net_energy_delta, -1);

        // END_TURN: incoming = 12 + 8 = 20, block = 4 -> unblocked = 16 >= 15 HP -> lethal!
        let end_turn = obs.candidates.iter().find(|c| c.verb == "END_TURN").unwrap();
        assert_eq!(
            end_turn.consequence,
            CandidateConsequence::EndTurn(EndTurnConsequence {
                incoming_total_damage: 20,
                incoming_unblocked_hp_loss: 16,
                hp_after_end_turn: 0,
                lethal_if_end_turn: 1,
            })
        );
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
}
