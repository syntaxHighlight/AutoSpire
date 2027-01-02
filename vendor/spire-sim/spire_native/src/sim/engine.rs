pub use crate::sim::map_dp::{ActMapTopology, StaticMap};

use crate::sim::campaign::training::{CriticRow, StepProgress};
use crate::sim::campaign::{init_registries, Campaign};
use crate::sim::map_dp::build_static_map_from_topology;
use crate::sim::public_cards::{deck, DeckSnapshot, TypedCombatPiles};
use crate::sim::training_actions::{training_candidates, Candidate};
use crate::sim::typed::{TypedEntity, TypedRelation};
use serde_json::{Map, Value};
#[cfg(test)]
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

pub struct StaticDeck {
    pub entities_maps: Vec<Map<String, Value>>,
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
        self.current = Some(Campaign::reset_training(&ch, seed, ascension)?);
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

    #[allow(clippy::type_complexity)]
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
        if self.deck_ver != Some(versions.deck) || (build_deck_static && self.deck_static.is_none())
        {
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

    #[allow(clippy::too_many_arguments)]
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

    pub(crate) fn training_observation(
        &mut self,
        progress: StepProgress,
    ) -> Result<TrainingStep, String> {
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
        observation
            .entities
            .extend(phase.entities.into_iter().map(fields));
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
mod tests;
