use serde_json::{json, Value};
use sts2_core::{
    events::{BattlewornDummySetting, EventEncounter},
    run_manager::RunMilestone,
    runstate::RoomType,
    RunManager,
};

fn kind(room: RoomType) -> &'static str {
    match room {
        RoomType::Elite => "elite",
        RoomType::Boss => "boss",
        _ => "normal",
    }
}

pub(super) fn named_event(event: EventEncounter) -> &'static str {
    use EventEncounter::*;
    match event {
        BattlewornDummy(setting) => match setting {
            BattlewornDummySetting::Setting1 => "BATTLEWORN_DUMMY_EVENT_V1_ENCOUNTER",
            BattlewornDummySetting::Setting2 => "BATTLEWORN_DUMMY_EVENT_V2_ENCOUNTER",
            BattlewornDummySetting::Setting3 => "BATTLEWORN_DUMMY_EVENT_V3_ENCOUNTER",
        },
        MysteriousKnight => "MYSTERIOUS_KNIGHT_EVENT_ENCOUNTER",
        FakeMerchant => "FAKE_MERCHANT_EVENT_ENCOUNTER",
        DenseVegetation => "DENSE_VEGETATION_EVENT_ENCOUNTER",
        PunchOff => "PUNCH_OFF_EVENT_ENCOUNTER",
    }
}

pub fn events(game: &RunManager) -> Result<Vec<Value>, String> {
    game.emitted_milestones.iter().map(|m| match *m {
        RunMilestone::Begin { number,act,room,encounter,event } => {
            let name = match event {Some(e)=>named_event(e),None=>encounter.and_then(sts2_content::encounters::by_index)
                .ok_or("Combat began without a matching encounter definition")?.id};
            Ok(json!({"type":"encounter_started","number":number,"encounter":format!("ENCOUNTER.{name}"),
                      "act":act,"kind":kind(room),"from_event":event.is_some()}))
        }
        RunMilestone::Win {number,act,room,last} => Ok(json!({"type":"encounter_completed","number":number,
                 "act":act,"kind":kind(room),"result":"victory","final_in_act":last})),
        RunMilestone::Terminal {act,won} => Ok(json!({"type":"run_completed","act":act,"victory":won,"final_boss_defeated":won})),
    }).collect()
}
