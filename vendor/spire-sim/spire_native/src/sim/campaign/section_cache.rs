//! Avoid serializing unchanged deck, map and encounter queues to one rollout worker.
use std::sync::atomic::{AtomicU64, Ordering};
use sts2_core::{
    cards::{Card, CardId},
    map::{ActMap, MapCoord},
    run_room_gen::GeneratedActRooms,
    runstate::RunState,
    Phase, RunManager, SwipeStolen,
};

static SEQUENCE: AtomicU64 = AtomicU64::new(1);

struct Entry<T> {
    version: u64,
    inputs: T,
}

fn version<T>(
    entry: &mut Option<Entry<T>>,
    equal: impl FnOnce(&T) -> bool,
    current: impl FnOnce() -> T,
) -> u64 {
    if let Some(found) = entry {
        if equal(&found.inputs) {
            return found.version;
        }
    }
    let id = SEQUENCE.fetch_add(1, Ordering::Relaxed);
    *entry = Some(Entry {
        version: id,
        inputs: current(),
    });
    id
}

#[derive(Default)]
pub(super) struct SectionCache {
    deck: Option<Entry<(Vec<Card>, Vec<SwipeStolen>)>>,
    map: Option<Entry<MapInputs>>,
    future: Option<Entry<FutureInputs>>,
}

// A restored checkpoint can republish all sections under fresh handles.
impl Clone for SectionCache {
    fn clone(&self) -> Self {
        Self::default()
    }
}

struct MapInputs {
    graph: Option<ActMap>,
    visited: Vec<MapCoord>,
    bosses: Option<(&'static str, Option<&'static str>)>,
    entered: bool,
    spoils: Option<MapCoord>,
}

struct FutureInputs {
    rooms: Vec<GeneratedActRooms>,
    act: u8,
    normal: u32,
    elite: u32,
    events: Vec<u32>,
}

impl SectionCache {
    pub(super) fn deck(&mut self, game: &RunManager) -> u64 {
        let deck = &game.run_state.master_deck;
        let stolen = game
            .combat
            .as_ref()
            .filter(|_| game.phase() == Phase::Combat)
            .map_or(&[][..], |c| c.swipe_stolen.as_slice());
        version(
            &mut self.deck,
            |(d, s)| d == deck && s == stolen,
            || (deck.clone(), stolen.to_vec()),
        )
    }

    pub(super) fn map(&mut self, run: &RunState) -> u64 {
        let bosses = run
            .generated_rooms
            .get(usize::from(run.act_index) - 1)
            .map(|r| (r.boss_id, r.second_boss_id));
        let entered = run.act_index == 1 || run.act_floor > 0;
        let spoils = run.spoils_quest_coord.filter(|_| {
            run.master_deck
                .iter()
                .any(|c| c.card_id == CardId::SpoilsMap)
        });
        version(
            &mut self.map,
            |s| {
                s.bosses == bosses
                    && s.entered == entered
                    && s.spoils == spoils
                    && s.visited == run.visited_map_coords
                    && s.graph == run.current_act_map
            },
            || MapInputs {
                graph: run.current_act_map.clone(),
                visited: run.visited_map_coords.clone(),
                bosses,
                entered,
                spoils,
            },
        )
    }

    pub(super) fn future(&mut self, run: &RunState) -> u64 {
        let events = || run.acts.iter().map(|a| a.events_visited);
        version(
            &mut self.future,
            |s| {
                s.act == run.act_index
                    && s.normal == run.monster_combats_this_act
                    && s.elite == run.elite_combats_this_act
                    && s.events.iter().copied().eq(events())
                    && s.rooms == run.generated_rooms
            },
            || FutureInputs {
                rooms: run.generated_rooms.clone(),
                act: run.act_index,
                normal: run.monster_combats_this_act,
                elite: run.elite_combats_this_act,
                events: events().collect(),
            },
        )
    }
}
