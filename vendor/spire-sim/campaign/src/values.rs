use crate::{Campaign, GAME, RULES};
use serde_json::{json, Value};
use sts2_core::{
    cards::{card_model_entry, Card, CardId, VarKey},
    runstate::RunState,
    Phase, RelicId,
};
#[derive(Clone, Default)]
pub struct Boundary {
    pub enabled: bool,
    pub entry: Option<(usize, Box<RunState>)>,
    pub map_move: Option<Travel>,
    pub map_fight: bool,
    pub completed_map: bool,
    pub map_loads: Vec<usize>,
    pub room_seeds: Vec<(usize, u64)>,
}

#[derive(Clone)]
pub struct Travel {
    pub step: usize,
    pub col: i32,
    pub row: i32,
    pub floor: i32,
    pub owner: Value,
    pub observed: Value,
    pub reseeds: usize,
}

fn prop(kind: &str, name: &str, value: Value) -> Value {
    json!({kind:[{"name":name,"value":value}]})
}
fn card(c: &Card, add_floor: bool) -> Value {
    let mut row = json!({"id":format!("CARD.{}",card_model_entry(c.card_id))});
    if add_floor {
        row["floor_added_to_deck"] = json!(c.combat_var(VarKey::FloorAddedToDeck).max(1));
    }
    if c.upgrade_level() > 0 {
        row["current_upgrade_level"] = json!(c.upgrade_level());
    }
    if let Some((ench, amount)) = c.enchantments.iter().next() {
        row["enchantment"] =
            json!({"id":format!("ENCHANTMENT.{}",ench.python_name()),"amount":amount});
    }
    match c.card_id {
        CardId::MadScience => {
            let variant = c.combat_var(VarKey::Generic);
            let mut vars = vec![json!({"name":"TinkerTimeType","value":1+(variant>>4)})];
            if variant & 15 != 0 {
                vars.push(json!({"name":"TinkerTimeRider","value":variant&15}));
            }
            row["props"] = json!({"ints":vars});
        }
        CardId::Guilty => {
            row["props"] = prop("ints", "CombatsSeen", json!(c.combat_var(VarKey::Generic)))
        }
        CardId::SpoilsMap => row["props"] = prop("ints", "SpoilsActIndex", json!(1)),
        CardId::GeneticAlgorithm => {
            row["props"] = prop("ints", "CurrentBlock", json!(c.base_block))
        }
        CardId::TheScythe => {
            row["props"] = prop("ints", "IncreasedDamage", json!(c.base_damage))
        }
        CardId::ShowOffCard => {
            row["props"] = prop("ints", "IncreasedAim", json!(c.combat_var(VarKey::Generic)))
        }
        _ => {}
    }
    row
}

fn relic(rs: &RunState, id: RelicId) -> Value {
    let name = |id: RelicId| format!("RELIC.{}", id.to_python_name());
    let floor = rs.relic_floors.get(&id).copied().unwrap_or(1);
    let count = rs.relic_counters.get(&id).copied().unwrap_or(0);
    let mut row = json!({"id":name(id),"floor_added_to_deck":floor});
    let iv = |key: &str, v: i32| prop("ints", key, json!(v));
    let bv = |key: &str, v: bool| prop("bools", key, json!(v));
    use RelicId::*;
    let props=match id {
        LavaRock=>bv("HasTriggered",count!=0),
        BookOfFiveRings=>iv("CardsAdded",count),
        VenerableTeaSet|FakeVenerableTeaSet=>bv("GainEnergyInNextCombat",count!=0),
        HappyFlower=>iv("TurnsSeen",count%3),FakeHappyFlower=>iv("TurnsSeen",count%5),
        PollinousCore|Pendulum=>iv("TurnsSeen",count),
        TuningFork=>iv("SkillsPlayed",count%10),
        IronClub=>iv("CardsPlayed",count),
        LizardTail=>bv("WasUsed",count!=0),
        Girya=>iv("TimesLifted",count),
        SwordOfStone=>iv("ElitesDefeated",5-count),
        GoldenCompass=>iv("GoldenPathAct",count-1),
        SilkenTress=>bv("IsUsed",count!=0),
        LastingCandy=>iv("CombatRewardsSeen",count),
        Nunchaku|PenNib=>iv("AttacksPlayed",count),
        FishingRod=>iv("CombatsSeen",count),
        EmberTea|TeaOfDiscourtesy|BoneTea=>iv("Combats",count),
        JossPaper if count!=0=>iv("CardsExhausted",count),
        ArchaicTooth=>rs.archaic_cards.as_ref().map_or(Value::Null,|(original,replacement)|json!({"cards":[
            {"name":"AncientCard","value":card(replacement,false)},{"name":"StarterCard","value":card(original,true)}]})),
        TouchOfOrobas=>rs.orobas_relics.map_or(Value::Null,|(old,new)|json!({"model_ids":[
            {"name":"StarterRelic","value":name(old)},{"name":"UpgradedRelic","value":name(new)}]})),
        _=>Value::Null,
    };
    if !props.is_null() {
        row["props"] = props;
    }
    if rs.melted_relics.contains(&id) {
        row["melted"] = json!(true);
    }
    row
}
pub fn player(rs: &RunState) -> Value {
    let mut row = json!({"current_hp":rs.current_hp,"max_hp":rs.max_hp,"gold":rs.gold,"max_energy":3,
        "max_potion_slot_count":rs.max_potion_slots,"base_orb_slot_count":if rs.character_id==sts2_core::potions::CharacterId::Defect {3} else {0},
        "deck":rs.master_deck.iter().map(|c|card(c,true)).collect::<Vec<_>>(),
        "relics":rs.relics.iter().map(|&id|relic(rs,id)).collect::<Vec<_>>()});
    if !rs.potions.is_empty() {
        let mut potions = rs
            .potions
            .iter()
            .zip(&rs.potion_slot_indices)
            .map(|(p, &slot)| {
                (
                    slot,
                    json!({"id":format!("POTION.{}",p.python_name()),"slot_index":slot}),
                )
            })
            .collect::<Vec<_>>();
        potions.sort_by_key(|(slot, _)| *slot);
        row["potions"] = json!(potions.into_iter().map(|(_, p)| p).collect::<Vec<_>>());
    }
    row
}

pub fn floor(rs: &RunState) -> i32 {
    if rs.act_index == 1 {
        rs.game_floor()
    } else {
        rs.act_floor
    }
}

pub fn action_save(game: &Campaign, step: usize, reseeds: usize) -> Value {
    let practice: Vec<_> = game
        .value
        .room_seeds
        .iter()
        .filter(|(index, _)| *index < step)
        .collect();
    let mut raw = json!({"game":GAME,"rules":RULES,"ruleset":env!("SPIRE_RULESET_SHA256"),"format":2,
        "seed":game.seed,"character":game.character,"ascension":game.ascension,"actions":&game.history[..step],"reseeds":&game.reseeds[..reseeds]});
    if !practice.is_empty() {
        raw["format"] = json!(3);
        raw["room_reseeds"] = json!(practice);
    }
    let loads: Vec<_> = game
        .value
        .map_loads
        .iter()
        .copied()
        .take_while(|&s| s <= step)
        .collect();
    if !loads.is_empty() {
        raw["format"] = json!(4);
        raw["map_loads"] = json!(loads);
    }
    raw
}

pub fn public_history(rs: &RunState) -> Value {
    let chances = if rs.observed_question_act == rs.act_index {
        rs.observed_question_chances
    } else {
        [0.1, -1.0, 0.02, 0.03]
    };
    // System.Text.Json uses Single's shortest round-trippable decimal representation.
    let number = |v: f32| v.to_string().parse::<f64>().expect("finite observed odds");
    let rooms = serde_json::Map::from_iter(
        ["Monster", "Elite", "Treasure", "Shop"]
            .into_iter()
            .zip(chances)
            .map(|(key, value)| (key.to_string(), json!(number(value)))),
    );
    json!({"version":"public-history-v1","act":rs.act_index-1,"potion":number(rs.observed_potion_chance),
        "rooms":rooms,"tutorial_rolls":0,"observed_tutorial_rolls":0,"previous_point_had_shop":rs.previous_point_had_shop})
}

fn save(
    raw: Value,
    player: Value,
    observed: Value,
    floor: i32,
    travel: Option<(i32, i32)>,
) -> Value {
    json!({"spire_standalone":raw,"spire_public_history":observed,"spire_alpha":{"version":1,"game":GAME,"col":travel.map(|t|t.0),
        "row":travel.map(|t|t.1),"floor":floor},"players":[player]})
}

pub fn checkpoint(game: &Campaign) -> Result<Value, String> {
    let rs = &game.game.run_state;
    if game.game.phase() == Phase::MapChoice && !game.empty_rewards {
        return Ok(save(
            action_save(game, game.history.len(), game.reseeds.len()),
            player(rs),
            public_history(rs),
            floor(rs),
            None,
        ));
    }
    if game.value.map_fight && matches!(game.game.phase(), Phase::Combat | Phase::Rewards) {
        let m = game
            .value
            .map_move
            .as_ref()
            .ok_or("No map fight to checkpoint")?;
        return Ok(save(
            action_save(game, m.step, m.reseeds),
            m.owner.clone(),
            m.observed.clone(),
            m.floor,
            Some((m.col, m.row)),
        ));
    }
    Err("A map or native map fight is required for a checkpoint".into())
}
pub fn finish(game: &mut Campaign, died: bool) -> Result<Value, String> {
    let (entry_step, entry) = game
        .value
        .entry
        .take()
        .ok_or("Missing fight entry resources")?;
    let (step, state) = if died {
        (entry_step, entry.as_ref())
    } else {
        (game.history.len(), &game.game.run_state)
    };
    let reseeds = game.reseeds.partition_point(|(idx, _)| *idx <= step);
    Ok(
        json!({"type":"fight_value_boundary","context":save(action_save(game,step,reseeds),player(state),public_history(state),floor(state),None),"entry_player":player(&entry)}),
    )
}

fn apply_entry_resources(state: &mut RunState, old: &RunState) {
    state.current_hp = old.current_hp;
    state.max_hp = old.max_hp;
    state.gold = old.gold;
    state.max_potion_slots = old.max_potion_slots;
    state.potions.clone_from(&old.potions);
    state
        .potion_slot_indices
        .clone_from(&old.potion_slot_indices);
    state.master_deck.clone_from(&old.master_deck);
    state.relics.clone_from(&old.relics);
    state.relic_counters.clone_from(&old.relic_counters);
    state.relic_floors.clone_from(&old.relic_floors);
    state.archaic_cards = old.archaic_cards;
    state.orobas_relics = old.orobas_relics;
}

fn prepare_value_map_clone(clone: &mut Campaign) {
    clone.game.emitted_milestones.clear();
    clone.game.milestone_sequence = 0;
    clone.empty_rewards = false;
    clone.combat_rewards = false;
    clone.selected = None;
    clone.grant_selected.clear();
    clone.deck_selected.clear();
    clone.combat_selected.clear();
    clone.shop_removal = false;
    clone.sphere = None;
    clone.game.load_value_map();
    install_map(clone);
    let rs = &clone.game.run_state;
    clone.value.completed_map = rs
        .current_act_map
        .as_ref()
        .and_then(|m| {
            m.get_point(*rs.visited_map_coords.last()?).map(|node| {
                node.point_type == sts2_core::map::MapPointType::Boss
                    && node.children.is_empty()
            })
        })
        .unwrap_or(false);
}

/// Build in-memory `value_map` observation packets directly from the live `Campaign`
/// without replaying `game.history` from step 0.
pub fn finish_frames(
    game: &mut Campaign,
    died: bool,
    need_context_save: bool,
) -> Result<Value, String> {
    let (entry_step, entry) = game
        .value
        .entry
        .take()
        .ok_or("Missing fight entry resources")?;
    let entry_player = player(&entry);
    let after_current_hp = if died {
        entry.current_hp
    } else {
        game.game.run_state.current_hp
    };
    let context = if need_context_save {
        let (step, state) = if died {
            (entry_step, entry.as_ref())
        } else {
            (game.history.len(), &game.game.run_state)
        };
        let reseeds = game.reseeds.partition_point(|(idx, _)| *idx <= step);
        Some(save(
            action_save(game, step, reseeds),
            player(state),
            public_history(state),
            floor(state),
            None,
        ))
    } else {
        None
    };

    let obs_req = json!({"observation": "training", "privileged": true});
    let (same_resources, before_packet, after_packet) = if died {
        let mut before_clone = game.clone();
        before_clone.game.run_state = (*entry).clone();
        prepare_value_map_clone(&mut before_clone);
        let bp = before_clone.observation(&obs_req)?;
        (false, Some(bp), None)
    } else {
        let after_player = player(&game.game.run_state);
        if entry_player == after_player {
            (true, None, None)
        } else {
            let mut after_clone = game.clone();
            prepare_value_map_clone(&mut after_clone);
            let ap = after_clone.observation(&obs_req)?;

            let mut before_clone = game.clone();
            apply_entry_resources(&mut before_clone.game.run_state, &entry);
            prepare_value_map_clone(&mut before_clone);
            let bp = before_clone.observation(&obs_req)?;
            (false, Some(bp), Some(ap))
        }
    };

    let mut out = json!({
        "type": "fight_value_boundary_frames",
        "entry_player": entry_player,
        "after_current_hp": after_current_hp,
        "same_resources": same_resources,
        "before_packet": before_packet,
        "after_packet": after_packet,
    });
    if let Some(ctx) = context {
        out["context"] = ctx;
    }
    Ok(out)
}

pub fn standalone(save: &Value) -> Result<&Value, String> {
    if save["spire_alpha"]["version"] != 1 || save["spire_alpha"]["game"] != GAME {
        return Err("Incompatible map checkpoint".into());
    }
    save.get("spire_standalone")
        .ok_or_else(|| "Native SerializableRun requires independent import".into())
}

/// Restore the map and transient relic display exactly as native SavedActMap/FromSerializable do.
pub fn install_map(game: &mut Campaign) {
    let rs = &mut game.game.run_state;
    if let Some(map) = rs.current_act_map.as_mut() {
        map.restored = true;
    }
    rs.spoils_quest_coord = None;
    // RelicModel.Status is transient and omitted from a native continue save.
    rs.relic_counters.remove(&RelicId::MeatOnTheBone);
    rs.reloaded_lava_rock = rs
        .relic_counters
        .get(&RelicId::LavaRock)
        .copied()
        .unwrap_or(0)
        != 0;
    rs.reloaded_pollinous = rs.relics.contains(&RelicId::PollinousCore);
    let step = game.history.len();
    if game.value.map_loads.last() != Some(&step) {
        game.value.map_loads.push(step);
    }
}

pub fn resume(game: &mut Campaign, mode: &str, req: &Value) -> Result<(), String> {
    let saved = &req["save"];
    let meta = &saved["spire_alpha"];
    game.game.emitted_milestones.clear();
    game.game.milestone_sequence = 0;
    if mode == "value_map" {
        let owner = &saved["players"][0];
        let state = &mut game.game.run_state;
        if *owner != player(state) {
            let entry = game
                .value
                .entry
                .as_ref()
                .ok_or("Missing fight entry to restore the player's resources")?;
            let old = &entry.1;
            if *owner != player(old) {
                return Err("Unrecognized valuation resource set".into());
            }
            apply_entry_resources(state, old);
        }
        prepare_value_map_clone(game);
        return Ok(());
    }
    if game.game.phase() != Phase::MapChoice || meta["floor"] != floor(&game.game.run_state) {
        return Err("Restored checkpoint is not the requested map".into());
    }
    install_map(game);
    if mode == "resume_fight" {
        let col = meta["col"].as_i64().ok_or("Missing travel column")?;
        let index=game.candidates().iter().position(|c|matches!(c,crate::Candidate::Raw(sts2_core::RunAction::Move{col:target}) if i64::from(*target)==col)).ok_or("Checkpoint target is not reachable")?;
        if let Some(v) = req.get("fresh_seed") {
            let seed = v.as_u64().ok_or("Invalid practice seed")?;
            game.game.practice_reseed = Some((seed, crate::streams::refill));
            game.value.room_seeds.push((game.history.len(), seed));
        }
        game.advance(index)?;
        let events = crate::milestones::events(&game.game)?;
        let m = game
            .value
            .map_move
            .as_ref()
            .ok_or("Missing checkpoint target")?;
        if meta["row"] != m.row
            || !events
                .iter()
                .any(|e| e["type"] == "encounter_started" && e["encounter"] == req["encounter"])
        {
            return Err("Checkpoint entered a different encounter".into());
        }
    }
    Ok(())
}
