use serde_json::{json, Value};
use sts2_core::{map::MapCoord, RunManager};

fn reference(coord: MapCoord) -> String {
    format!("map:{}:{}", coord.col, coord.row)
}

pub fn snapshot(game: &RunManager) -> Value {
    let run = &game.run_state;
    let Some(map) = run.current_act_map.as_ref() else { return json!({"entities":[], "relations":[]}); };
    let special = [map.start, map.boss, map.second_boss];
    let ordered = map.grid.values().copied().filter(|id| !special.contains(&Some(*id)))
        .chain(special.into_iter().flatten());
    let rooms = run.generated_rooms.get(usize::from(run.act_index) - 1);
    let fur_coat = map.marked_coords_for(sts2_core::RelicId::FurCoat);
    let has_spoils = run.master_deck.iter().any(|c| c.card_id == sts2_core::cards::CardId::SpoilsMap);
    let start = map.start.map(|id| map.points[usize::from(id)].coord);
    let entered = run.act_index == 1 || run.act_floor > 0;
    let current = run.visited_map_coords.last().copied().or_else(|| entered.then_some(start).flatten());
    let mut entities = Vec::new();
    let mut relations = Vec::new();
    for id in ordered {
        let point = &map.points[usize::from(id)];
        let coord = point.coord;
        let r = reference(coord);
        let mut node = json!({"ref":r,"entity_type":"map_node","content_id":format!("{:?}", point.point_type),
            "floor":coord.row,"col":coord.col,"current":current == Some(coord),
            "visited":(entered && start == Some(coord)) || run.visited_map_coords.contains(&coord),
            "quest_marker":!map.restored && (fur_coat.contains(&coord) || has_spoils && run.spoils_quest_coord == Some(coord))});
        let boss = if Some(id) == map.boss {
            rooms.map(|r| r.boss_id)
        } else if Some(id) == map.second_boss {
            rooms.and_then(|r| r.second_boss_id)
        } else { None };
        if let Some(encounter) = boss {
            node["encounter"] = json!(format!("ENCOUNTER.{encounter}"));
        }
        entities.push(node);
        for &child in &point.children {
            let dest = map.points[usize::from(child)].coord;
            if special.contains(&Some(child)) || map.grid.get(&dest) == Some(&child) {
                relations.push(json!({"source":r,"target":reference(dest),"role":"map_edge"}));
            }
        }
    }
    json!({"entities":entities, "relations":relations})
}
