use serde_json::{json, Value};
use sts2_core::{Phase, RunManager};

/// Mutable inventory facts. Faces and numeric constants are indexed by the
/// native game/adapter digests in the training interface.
pub fn inventory(game: &RunManager) -> Value {
    let rs = &game.run_state;
    let combat = game
        .combat
        .as_ref()
        .filter(|_| game.phase() == Phase::Combat);
    let relics=rs.relics.iter().map(|&id| {
        let inner = combat.and_then(|c| c.relics.iter().find(|r| Some(r.kind)==id.to_relic_kind()));
        let run_counter = if id == sts2_core::RelicId::WingedBoots { rs.winged_boots_off_path_used as i32 }
            else if id == sts2_core::RelicId::PaelsWing {rs.pael_sacrificed_count() as i32}
            else {rs.relic_counters.get(&id).copied().unwrap_or(0)};
        json!({"id":format!("RELIC.{}",id.to_python_name()), "run_counter":run_counter,
            "flashes":combat.and_then(|c|id.to_relic_kind().map(|kind|c.relics.public_flash_counts(kind,c.round))),
            "counter":inner.map_or(run_counter, |r|r.counter), "melted":rs.melted_relics.contains(&id) || inner.is_some_and(|r|r.is_melted)})
    }).collect::<Vec<_>>();
    let (potions, slots) = combat.map_or(
        (rs.potions.as_slice(), rs.potion_slot_indices.as_slice()),
        |c| {
            (
                c.player.potions.as_slice(),
                c.player.potion_slot_indices.as_slice(),
            )
        },
    );
    let mut slots = potions
        .iter()
        .zip(slots)
        .map(|(p, s)| (*s, format!("POTION.{}", p.python_name())))
        .collect::<Vec<_>>();
    slots.sort_by_key(|(s, _)| *s);
    json!({"relics":relics, "potions":slots, "round":combat.map(|c|c.round),
        "turn":combat.map(|c|c.turn_number()), "rested":rs.public_rested_here,"reloaded_lava_rock":rs.reloaded_lava_rock,"reloaded_pollinous":rs.reloaded_pollinous,
        "ripple_basin_active":combat.is_some_and(|c|c.relics.ripple_basin_active),
        "side_started":combat.is_some_and(|c|c.relics.public_side_start_round==Some(c.round)),
        "next_is_first_boss":rs.current_act_map.as_ref().is_some_and(|map| map.boss.is_some_and(|boss| rs.visited_map_coords.last().and_then(|&coord|map.get_point(coord)).is_some_and(|p|p.children.contains(&boss)))),
        "room":rs.current_room.as_ref().map(|r|format!("{:?}",r.room_type)),
        "hp_lost_this_turn":combat.map(|c|c.combat_log.hp_lost_this_turn)})
}
