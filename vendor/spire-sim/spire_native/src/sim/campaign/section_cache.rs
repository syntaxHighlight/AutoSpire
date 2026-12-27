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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct MapVersions {
    pub(super) content: u64,
    pub(super) topology: u64,
}

#[derive(Default)]
pub(super) struct SectionCache {
    deck: Option<Entry<(Vec<Card>, Vec<SwipeStolen>)>>,
    map_identity: Option<Entry<MapIdentityInputs>>,
    map_topology: Option<Entry<(u64, u32)>>,
    map: Option<Entry<MapInputs>>,
    future: Option<Entry<FutureInputs>>,
}

// A restored checkpoint can republish all sections under fresh handles.
impl Clone for SectionCache {
    fn clone(&self) -> Self {
        Self::default()
    }
}

struct MapIdentityInputs {
    act: u8,
    graph: Option<ActMap>,
    bosses: Option<(&'static str, Option<&'static str>)>,
    spoils: Option<MapCoord>,
}

struct MapInputs {
    topology: u64,
    visited: Vec<MapCoord>,
    entered: bool,
    current_coord: Option<MapCoord>,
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

    pub(super) fn map(&mut self, run: &RunState) -> MapVersions {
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
        let identity = version(
            &mut self.map_identity,
            |s| {
                s.act == run.act_index
                    && s.bosses == bosses
                    && s.spoils == spoils
                    && s.graph == run.current_act_map
            },
            || MapIdentityInputs {
                act: run.act_index,
                graph: run.current_act_map.clone(),
                bosses,
                spoils,
            },
        );
        let current_coord = run.current_room.and_then(|r| r.map_coord);
        let winged_boots_remaining = if run.owns_active_relic(sts2_core::RelicId::WingedBoots) {
            RunState::WINGED_BOOTS_MAX_USES.saturating_sub(run.winged_boots_off_path_used)
        } else {
            0
        };
        let topology = version(
            &mut self.map_topology,
            |&(id, boots)| id == identity && boots == winged_boots_remaining,
            || (identity, winged_boots_remaining),
        );
        let content = version(
            &mut self.map,
            |s| {
                s.topology == topology
                    && s.entered == entered
                    && s.visited == run.visited_map_coords
                    && s.current_coord == current_coord
            },
            || MapInputs {
                topology,
                visited: run.visited_map_coords.clone(),
                entered,
                current_coord,
            },
        );
        MapVersions { content, topology }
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
