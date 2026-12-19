use serde_json::{json, Value};
use sts2_core::runstate::{RoomType, RunState};
use sts2_core::{CombatState, Phase, PotionKind, RelicId, RunManager};

pub struct RelicFacts {
    pub id: RelicId,
    pub run_counter: i32,
    pub counter: i32,
    pub flashes: Option<(u32, u32)>,
    pub melted: bool,
}

impl RelicFacts {
    pub fn content_id(&self) -> String {
        ["RELIC.", self.id.to_python_name()].concat()
    }
}

pub fn potion_id(potion: PotionKind) -> String {
    ["POTION.", potion.python_name()].concat()
}

/// Borrow the current decision's inventory. Only an active combat overrides run facts.
pub struct Inventory<'a> {
    run: &'a RunState,
    combat: Option<&'a CombatState>,
    pub potions: Vec<(u8, PotionKind)>,
    pub round: Option<u16>,
    pub turn: Option<u16>,
    pub rested: bool,
    pub reloaded_lava_rock: bool,
    pub reloaded_pollinous: bool,
    pub ripple_basin_active: bool,
    pub side_started: bool,
    pub next_is_first_boss: bool,
    pub room: Option<RoomType>,
    pub hp_lost_this_turn: Option<u32>,
}

impl<'a> Inventory<'a> {
    pub fn relics(&self) -> impl ExactSizeIterator<Item = RelicFacts> + 'a {
        let rs = self.run;
        let combat = self.combat;
        rs.relics.iter().map(move |&id| {
            let combat_relic = combat.and_then(|c| id.to_relic_kind().map(|kind| (c, kind)));
            let inner = combat_relic.and_then(|(c, kind)| c.relics.iter().find(|r| r.kind == kind));
            let run_counter = match id {
                RelicId::WingedBoots => rs.winged_boots_off_path_used as i32,
                RelicId::PaelsWing => rs.pael_sacrificed_count() as i32,
                _ => rs.relic_counters.get(&id).copied().unwrap_or(0),
            };
            RelicFacts {
                id,
                run_counter,
                counter: inner.map_or(run_counter, |r| r.counter),
                flashes: combat_relic.map(|(c, kind)| c.relics.public_flash_counts(kind, c.round)),
                melted: rs.melted_relics.contains(&id) || inner.is_some_and(|r| r.is_melted),
            }
        })
    }
}

pub fn facts(game: &RunManager) -> Inventory<'_> {
    let rs = &game.run_state;
    let combat = game
        .combat
        .as_ref()
        .filter(|_| game.phase() == Phase::Combat);
    let (potions, slots) = combat.map_or(
        (rs.potions.as_slice(), rs.potion_slot_indices.as_slice()),
        |c| {
            (
                c.player.potions.as_slice(),
                c.player.potion_slot_indices.as_slice(),
            )
        },
    );
    let mut potions: Vec<_> = slots.iter().copied().zip(potions.iter().copied()).collect();
    potions.sort_by_key(|&(slot, _)| slot);
    Inventory {
        run: rs,
        combat,
        potions,
        round: combat.map(|c| c.round),
        turn: combat.map(|c| c.turn_number()),
        rested: rs.public_rested_here,
        reloaded_lava_rock: rs.reloaded_lava_rock,
        reloaded_pollinous: rs.reloaded_pollinous,
        ripple_basin_active: combat.is_some_and(|c| c.relics.ripple_basin_active),
        side_started: combat.is_some_and(|c| c.relics.public_side_start_round == Some(c.round)),
        next_is_first_boss: rs.current_act_map.as_ref().is_some_and(|map| {
            map.boss.is_some_and(|boss| {
                rs.visited_map_coords
                    .last()
                    .and_then(|&coord| map.get_point(coord))
                    .is_some_and(|p| p.children.contains(&boss))
            })
        }),
        room: rs.current_room.as_ref().map(|r| r.room_type),
        hp_lost_this_turn: combat.map(|c| c.combat_log.hp_lost_this_turn),
    }
}

/// JSON projection for campaign observations and inventory audits.
pub fn inventory(game: &RunManager) -> Value {
    let facts = facts(game);
    let relics = facts
        .relics()
        .map(|r| {
            json!({
                "id": r.content_id(),
                "run_counter": r.run_counter, "counter": r.counter,
                "flashes": r.flashes, "melted": r.melted,
            })
        })
        .collect::<Vec<_>>();
    let potions = facts
        .potions
        .iter()
        .map(|&(slot, p)| (slot, potion_id(p)))
        .collect::<Vec<_>>();
    json!({
        "relics": relics, "potions": potions, "round": facts.round, "turn": facts.turn,
        "rested": facts.rested, "reloaded_lava_rock": facts.reloaded_lava_rock,
        "reloaded_pollinous": facts.reloaded_pollinous, "ripple_basin_active": facts.ripple_basin_active,
        "side_started": facts.side_started, "next_is_first_boss": facts.next_is_first_boss,
        "room": facts.room.map(|room| format!("{room:?}")), "hp_lost_this_turn": facts.hp_lost_this_turn,
    })
}
