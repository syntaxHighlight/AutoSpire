use super::*;
use crate::sim::map_dp::{build_static_map_from_run, point_type_flags};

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
        if child != node && (special.contains(&Some(child)) || map.grid.get(&dest) == Some(&child))
        {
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
    for node in sm.base_entities() {
        let col = node["col"].as_i64().unwrap() as i32;
        let floor = node["floor"].as_i64().unwrap() as i32;
        let idx = coord_to_idx[&(col, floor)];
        let (exp_floors, exp_lo, exp_hi) = reference_map_counts(map, idx, &mut memo);
        assert_eq!(node["floors_to_boss"], exp_floors, "node={node:?}");
        for k in 0..5 {
            assert_eq!(
                node[MIN_KEYS[k]], exp_lo[k],
                "key={} node={node:?}",
                MIN_KEYS[k]
            );
            assert_eq!(
                node[MAX_KEYS[k]], exp_hi[k],
                "key={} node={node:?}",
                MAX_KEYS[k]
            );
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
        sm.base_entities()
            .iter()
            .enumerate()
            .find(|(_, e)| e.get("ref").and_then(Value::as_str) == Some(r))
            .unwrap_or_else(|| panic!("missing map node {r}"))
    };

    let (root_idx, root_node) = by_ref("map:0:1");
    assert_eq!(sm.current_idx, Some(root_idx));
    assert!(sm.visited[root_idx]);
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

    let (_, elite_node) = by_ref("map:0:2");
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
    assert!(
        total_max > 0,
        "expected positive route counts, got {summary:?}"
    );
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
    use crate::sim::consequence::{CandidateConsequence, EndTurnConsequence};
    use sts2_content::cards::v0111::card_pod_for;
    use sts2_core::{
        cards::CardId, runstate::RoomType, CombatPhase, CombatState, Intent, MonsterKind, Power,
        PowerKind, PowerUid,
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
    combat
        .powers
        .push(Power::new(dex_id, PowerKind::Dexterity, 3));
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

    // Put 4 filler cards in the draw pile so SweepingBeam (draw 1) and Offering (draw 3)
    // can actually draw their full printed counts in this baseline fixture.
    for _ in 0..4 {
        let filler = card_pod_for(CardId::StrikeIronclad, false, combat.game_version).unwrap();
        let _ = combat.add_card_to_draw_pile(filler);
    }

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
        engine
            .current
            .as_ref()
            .unwrap()
            .game
            .combat
            .as_ref()
            .unwrap()
            .run_rng,
        rng_before
    );

    let find_play = |hand_idx: usize, target: Option<&str>| {
        let src = format!(
            "card:{}",
            engine.deck_cache.as_ref().unwrap().deck_refs.len() + hand_idx
        );
        obs.candidates
            .iter()
            .find(|c| {
                c.verb == "PLAY_CARD"
                    && c.source.as_deref() == Some(src.as_str())
                    && c.target.as_deref() == target
            })
            .unwrap_or_else(|| panic!("Missing PLAY_CARD for {src} target={target:?}"))
    };

    let e0_ref = obs
        .candidates
        .iter()
        .find_map(|c| {
            (c.verb == "PLAY_CARD")
                .then_some(c.target.as_deref())
                .flatten()
        })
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
    let CandidateConsequence::PlayCard(strike_e0) =
        find_play(0, Some(e0_ref.as_str())).consequence
    else {
        panic!("Expected PlayCard consequence");
    };
    assert_eq!(strike_e0.actual_damage_to_target, 12);
    assert_eq!(strike_e0.actual_hp_loss_to_target, 5);
    assert_eq!(strike_e0.kills_target, 1);
    assert_eq!(strike_e0.total_aoe_hp_loss, 5);
    assert_eq!(strike_e0.kills_count, 1);
    assert_eq!(strike_e0.gained_block, 0);
    assert_eq!(strike_e0.net_energy_delta, Some(-1));

    let CandidateConsequence::PlayCard(strike_e1) =
        find_play(0, Some(e1_ref.as_str())).consequence
    else {
        panic!("Expected PlayCard consequence");
    };
    assert_eq!(strike_e1.actual_damage_to_target, 8);
    assert_eq!(strike_e1.actual_hp_loss_to_target, 6);
    assert_eq!(strike_e1.kills_target, 0);
    assert_eq!(strike_e1.kills_count, 0);

    let CandidateConsequence::PlayCard(beam) = find_play(1, None).consequence else {
        panic!("Expected PlayCard consequence");
    };
    assert_eq!(beam.actual_damage_to_target, 0);
    assert_eq!(beam.total_aoe_hp_loss, 11);
    assert_eq!(beam.kills_count, 1);
    assert_eq!(beam.cards_drawn, Some(1));
    assert_eq!(beam.net_energy_delta, Some(-1));

    let CandidateConsequence::PlayCard(defend) = find_play(2, None).consequence else {
        panic!("Expected PlayCard consequence");
    };
    assert_eq!(defend.gained_block, 8);
    assert_eq!(defend.net_energy_delta, Some(-1));
    assert_eq!(defend.actual_damage_to_target, 0);

    let CandidateConsequence::PlayCard(offering) = find_play(3, None).consequence else {
        panic!("Expected PlayCard consequence");
    };
    assert_eq!(offering.net_energy_delta, Some(2));
    assert_eq!(offering.cards_drawn, Some(3));
    assert_eq!(offering.player_hp_delta, -6);

    let CandidateConsequence::PlayCard(boomerang) = find_play(4, None).consequence else {
        panic!("Expected PlayCard consequence");
    };
    assert_eq!(boomerang.actual_damage_to_target, 0);
    assert_eq!(boomerang.actual_hp_loss_to_target, 0);
    assert_eq!(boomerang.total_aoe_hp_loss, 0);
    assert_eq!(boomerang.kills_count, 0);
    assert_eq!(boomerang.net_energy_delta, Some(-1));

    let end_turn = obs.candidates.iter().find(|c| c.verb == "END_TURN").unwrap();
    assert_eq!(
        end_turn.consequence,
        CandidateConsequence::EndTurn(EndTurnConsequence {
            incoming_total_damage: 20,
            incoming_unblocked_hp_loss: Some(16),
            hp_after_end_turn: Some(0),
            lethal_if_end_turn: Some(1),
        })
    );
}

#[test]
fn play_card_and_end_turn_consequences_respect_empty_piles_full_hand_blocks_and_osty() {
    use crate::sim::consequence::{CandidateConsequence, EndTurnConsequence};
    use std::num::NonZeroU32;
    use sts2_content::cards::v0111::card_pod_for;
    use sts2_core::{
        cards::CardId, runstate::RoomType, CombatPhase, CombatState, Intent, MonsterKind, Power,
        PowerKind, PowerUid, Relic, RelicKind,
    };

    let observe_combat = |combat: CombatState| {
        let mut engine = NativeTrainingEngine::new(false);
        engine.reset_training("IRONCLAD", "CONSEQ-EDGE", 0).unwrap();
        let deck_len = engine
            .current
            .as_ref()
            .unwrap()
            .game
            .run_state
            .master_deck
            .len();
        engine
            .current
            .as_mut()
            .unwrap()
            .game
            .debug_enter_combat(combat, RoomType::Monster);
        let TrainingStep::Observed(obs) = engine
            .training_observation(StepProgress::default())
            .unwrap()
        else {
            panic!("Expected observed combat step");
        };
        (obs, deck_len)
    };

    let make_base = || {
        let mut combat = CombatState::default();
        combat.game_version = sts2_core::GameVersion::V0_115_0;
        combat.phase = CombatPhase::PlayerPlayPhase;
        combat.player.current_hp = 66;
        combat.player.max_hp = 66;
        combat.player.energy = 3;
        let e0 = combat.spawn_enemy(MonsterKind::Nibbit);
        {
            let c0 = combat.creatures.iter_mut().find(|c| c.id == e0.0).unwrap();
            c0.current_hp = 40;
            c0.max_hp = 40;
            c0.intent = Some(Intent::Attack { damage: 7 });
        }
        combat
    };

    // 1. Empty draw + empty discard -> Offering draws 0, SweepingBeam draws 0.
    //    BurningPact with another card in hand suspends for exhaust selection -> cards_drawn is None.
    {
        let mut combat = make_base();
        for cid in [CardId::Offering, CardId::SweepingBeam, CardId::BurningPact] {
            let uid = combat
                .add_card_to_draw_pile(card_pod_for(cid, false, combat.game_version).unwrap());
            combat.player.draw.retain(|u| *u != uid);
            combat.player.hand.push(uid);
        }
        let (obs, deck_len) = observe_combat(combat);
        let offering_ref = format!("card:{}", deck_len);
        let beam_ref = format!("card:{}", deck_len + 1);
        let pact_ref = format!("card:{}", deck_len + 2);
        let CandidateConsequence::PlayCard(off) = obs
            .candidates
            .iter()
            .find(|c| c.source.as_deref() == Some(offering_ref.as_str()))
            .unwrap()
            .consequence
        else {
            panic!("Expected PlayCard");
        };
        assert_eq!(off.cards_drawn, Some(0));
        assert_eq!(off.net_energy_delta, Some(2));
        let CandidateConsequence::PlayCard(beam) = obs
            .candidates
            .iter()
            .find(|c| c.source.as_deref() == Some(beam_ref.as_str()))
            .unwrap()
            .consequence
        else {
            panic!("Expected PlayCard");
        };
        assert_eq!(beam.cards_drawn, Some(0));
        let CandidateConsequence::PlayCard(pact) = obs
            .candidates
            .iter()
            .find(|c| c.source.as_deref() == Some(pact_ref.as_str()))
            .unwrap()
            .consequence
        else {
            panic!("Expected PlayCard");
        };
        assert_eq!(pact.cards_drawn, None);
    }

    // 2. Empty draw + 2 cards in discard -> Offering draws min(3, 2) = 2.
    {
        let mut combat = make_base();
        let off_uid = combat.add_card_to_draw_pile(
            card_pod_for(CardId::Offering, false, combat.game_version).unwrap(),
        );
        combat.player.draw.retain(|u| *u != off_uid);
        combat.player.hand.push(off_uid);
        for _ in 0..2 {
            let uid = combat.add_card_to_draw_pile(
                card_pod_for(CardId::DefendIronclad, false, combat.game_version).unwrap(),
            );
            combat.player.draw.retain(|u| *u != uid);
            combat.player.discard.push(uid);
        }
        let (obs, deck_len) = observe_combat(combat);
        let offering_ref = format!("card:{deck_len}");
        let CandidateConsequence::PlayCard(off) = obs
            .candidates
            .iter()
            .find(|c| c.source.as_deref() == Some(offering_ref.as_str()))
            .unwrap()
            .consequence
        else {
            panic!("Expected PlayCard");
        };
        assert_eq!(off.cards_drawn, Some(2));
    }

    // 3. Full hand (10 cards in hand, 5 in draw) -> playing Offering leaves 9 in hand, room = 1.
    {
        let mut combat = make_base();
        for _ in 0..5 {
            let _ = combat.add_card_to_draw_pile(
                card_pod_for(CardId::StrikeIronclad, false, combat.game_version).unwrap(),
            );
        }
        let off_uid = combat.add_card_to_draw_pile(
            card_pod_for(CardId::Offering, false, combat.game_version).unwrap(),
        );
        combat.player.draw.retain(|u| *u != off_uid);
        combat.player.hand.push(off_uid);
        for _ in 0..9 {
            let uid = combat.add_card_to_draw_pile(
                card_pod_for(CardId::DefendIronclad, false, combat.game_version).unwrap(),
            );
            combat.player.draw.retain(|u| *u != uid);
            combat.player.hand.push(uid);
        }
        let (obs, deck_len) = observe_combat(combat);
        let offering_ref = format!("card:{deck_len}");
        let CandidateConsequence::PlayCard(off) = obs
            .candidates
            .iter()
            .find(|c| c.source.as_deref() == Some(offering_ref.as_str()))
            .unwrap()
            .consequence
        else {
            panic!("Expected PlayCard");
        };
        assert_eq!(off.cards_drawn, Some(1));
    }

    // 4. NoEnergyGain + Fiddle block both energy gain and draw on Offering.
    {
        let mut combat = make_base();
        for _ in 0..5 {
            let _ = combat.add_card_to_draw_pile(
                card_pod_for(CardId::StrikeIronclad, false, combat.game_version).unwrap(),
            );
        }
        let off_uid = combat.add_card_to_draw_pile(
            card_pod_for(CardId::Offering, false, combat.game_version).unwrap(),
        );
        combat.player.draw.retain(|u| *u != off_uid);
        combat.player.hand.push(off_uid);
        let pid = NonZeroU32::new(200).unwrap();
        combat
            .powers
            .push(Power::new(pid, PowerKind::NoEnergyGain, 1));
        combat.player.powers.push(PowerUid(pid));
        combat.relics.push(Relic {
            id: NonZeroU32::new(1).unwrap(),
            kind: RelicKind::Fiddle,
            counter: 0,
            is_wax: false,
            is_melted: false,
        });
        let (obs, deck_len) = observe_combat(combat);
        let offering_ref = format!("card:{deck_len}");
        let CandidateConsequence::PlayCard(off) = obs
            .candidates
            .iter()
            .find(|c| c.source.as_deref() == Some(offering_ref.as_str()))
            .unwrap()
            .consequence
        else {
            panic!("Expected PlayCard");
        };
        assert_eq!(off.cards_drawn, Some(0));
        assert_eq!(off.net_energy_delta, Some(0));
    }

    // 5. Necrobinder Osty DieForYou absorption matches actual END_TURN HP settlement!
    {
        let mut engine = NativeTrainingEngine::new(false);
        engine
            .reset_training("NECROBINDER", "OSTY-END-TURN", 0)
            .unwrap();
        let mut combat = make_base();
        let card_uid = combat.add_card_to_draw_pile(
            card_pod_for(CardId::StrikeIronclad, false, combat.game_version).unwrap(),
        );
        combat.player.draw.retain(|u| *u != card_uid);
        combat.player.hand.push(card_uid);
        let _ = combat.summon_osty(1);
        engine
            .current
            .as_mut()
            .unwrap()
            .game
            .debug_enter_combat(combat, RoomType::Monster);
        let TrainingStep::Observed(obs) = engine
            .training_observation(StepProgress::default())
            .unwrap()
        else {
            panic!("Expected observed combat step");
        };
        let (end_idx, end_turn) = obs
            .candidates
            .iter()
            .enumerate()
            .find(|(_, c)| c.verb == "END_TURN")
            .unwrap();
        assert_eq!(
            end_turn.consequence,
            CandidateConsequence::EndTurn(EndTurnConsequence {
                incoming_total_damage: 7,
                incoming_unblocked_hp_loss: Some(6),
                hp_after_end_turn: Some(60),
                lethal_if_end_turn: Some(0),
            })
        );
        let _ = engine.step_training(end_idx).unwrap();
        let actual_hp = engine
            .current
            .as_ref()
            .unwrap()
            .game
            .combat
            .as_ref()
            .unwrap()
            .player
            .current_hp;
        assert_eq!(actual_hp, 60);
    }

    // 6. Uncertain end-of-turn Thorns leaves HP-after-end-turn omitted (None) rather than guessing.
    {
        let mut combat = make_base();
        let card_uid = combat.add_card_to_draw_pile(
            card_pod_for(CardId::StrikeIronclad, false, combat.game_version).unwrap(),
        );
        combat.player.draw.retain(|u| *u != card_uid);
        combat.player.hand.push(card_uid);
        let pid = NonZeroU32::new(201).unwrap();
        combat.powers.push(Power::new(pid, PowerKind::Thorns, 5));
        combat.player.powers.push(PowerUid(pid));
        let (obs, _) = observe_combat(combat);
        let end_turn = obs.candidates.iter().find(|c| c.verb == "END_TURN").unwrap();
        assert_eq!(
            end_turn.consequence,
            CandidateConsequence::EndTurn(EndTurnConsequence {
                incoming_total_damage: 7,
                incoming_unblocked_hp_loss: None,
                hp_after_end_turn: None,
                lethal_if_end_turn: None,
            })
        );
    }
}

#[test]
fn winged_boots_expands_reachable_summary_cache_and_hidden_critic_rows() {
    use crate::training::critic_pack::{pack_critic_batch_rust, CriticBatchEntry};
    use crate::training::frame::Frame;
    use crate::training::scene::Layout;
    use sts2_core::{
        map::{ActMap, MapCoord, MapPointType},
        runstate::{Room, RoomType},
        RelicId,
    };

    let mut engine = NativeTrainingEngine::new(false);
    engine
        .reset_training("SILENT", "WINGED-BOOTS-TEST", 0)
        .unwrap();

    let mut map = ActMap::new(4);
    let start = map.get_or_create(3, 0);
    map.point_mut(start).point_type = MapPointType::Ancient;
    let cur = map.get_or_create(3, 1);
    map.point_mut(cur).point_type = MapPointType::Monster;
    let main_2 = map.get_or_create(3, 2);
    map.point_mut(main_2).point_type = MapPointType::Monster;
    let main_2b = map.get_or_create(4, 2);
    map.point_mut(main_2b).point_type = MapPointType::Monster;
    let main_3 = map.get_or_create(3, 3);
    map.point_mut(main_3).point_type = MapPointType::Monster;
    let side_shop = map.get_or_create(1, 2);
    map.point_mut(side_shop).point_type = MapPointType::Shop;
    let side_elite = map.get_or_create(1, 3);
    map.point_mut(side_elite).point_type = MapPointType::Elite;
    let boss = map.get_or_create(3, 4);
    map.point_mut(boss).point_type = MapPointType::Boss;

    map.add_child(start, cur);
    map.add_child(cur, main_2);
    map.add_child(cur, main_2b);
    map.add_child(main_2, main_3);
    map.add_child(main_2b, main_3);
    map.add_child(main_3, boss);
    map.add_child(side_shop, side_elite);
    map.add_child(side_elite, boss);
    map.start = Some(start);
    map.boss = Some(boss);

    for _ in 0..8 {
        let phase = engine
            .current
            .as_ref()
            .unwrap()
            .training_decision(
                engine
                    .current
                    .as_ref()
                    .unwrap()
                    .game
                    .run_state
                    .master_deck
                    .len(),
            )
            .unwrap()
            .phase;
        if phase == "map" {
            break;
        }
        engine.current.as_mut().unwrap().advance_training(0).unwrap();
    }
    {
        let game = &mut engine.current.as_mut().unwrap().game;
        game.run_state.act_index = 1;
        game.run_state.act_floor = 2;
        game.run_state.total_floor = 1;
        game.run_state.visited_map_coords = vec![MapCoord::new(3, 0), MapCoord::new(3, 1)];
        game.run_state.current_room = Some(Room::at(
            MapCoord::new(3, 1),
            MapPointType::Monster,
            RoomType::Monster,
        ));
        game.run_state.generated_rooms[0].boss_id = "TEST_BOSS";
        game.run_state.current_act_map = Some(map);
    }

    let inspect = |eng: &mut NativeTrainingEngine| {
        let TrainingStep::Observed(obs) = eng
            .training_observation(StepProgress::default())
            .unwrap()
        else {
            panic!("Expected map observation");
        };
        let travel_sources: Vec<String> = obs
            .candidates
            .iter()
            .filter(|c| c.verb == "MOVE_TO_NODE")
            .filter_map(|c| c.source.clone())
            .collect();
        let sm = obs.map.as_ref().expect("map must be present").clone();
        let summary = sm.summary.as_ref().unwrap();
        let max_shops = summary["max_shops"].as_u64().unwrap();
        let max_elites = summary["max_elites"].as_u64().unwrap();
        let (_, reach_elites, _, reach_shops) = sm.macro_summary;

        let n = sm.len();
        let mut frame = Frame::default();
        frame.rows.offsets = vec![0; n + 2];
        frame.sections = vec![[0, 1], [3, n as u32]];
        frame.map_reachable = Some(Arc::clone(&sm.reachable));
        let mut pos = vec![0i32];
        pos.extend(vec![-1i32; n]);
        let layout = Layout {
            positions: pos,
            actor_inputs: None,
            retained: Some(vec![0]),
            actions: Vec::new(),
            graph: Default::default(),
            fold_ids: Vec::new(),
        };
        let packed = pack_critic_batch_rust(
            &[(0, 1)],
            1,
            &[Some(CriticBatchEntry {
                frame: &frame,
                layout: &layout,
                is_numeric: &[],
            })],
            2,
            3,
        )
        .unwrap();
        let hidden_refs: Vec<String> = packed
            .hidden_map_local_rows
            .iter()
            .map(|&local| {
                sm.base_entities()[local as usize]["ref"]
                    .as_str()
                    .unwrap()
                    .to_owned()
            })
            .collect();
        assert!(hidden_refs.is_empty());
        assert_eq!(packed.hidden_map_counts, vec![0]);
        (
            sm.unique_id,
            travel_sources,
            max_shops,
            max_elites,
            reach_shops,
            reach_elites,
            hidden_refs,
        )
    };

    let (uid_none, cands_none, ms_none, me_none, rs_none, re_none, hidden_none) =
        inspect(&mut engine);
    assert_eq!(cands_none, vec!["map:3:2", "map:4:2"]);
    assert_eq!((ms_none, me_none, rs_none, re_none), (0, 0, 0, 0));
    assert!(!hidden_none.contains(&"map:1:2".to_owned()));
    assert!(!hidden_none.contains(&"map:1:3".to_owned()));

    engine
        .current
        .as_mut()
        .unwrap()
        .game
        .run_state
        .relics
        .push(RelicId::WingedBoots);
    let (uid_boots, cands_boots, ms_boots, me_boots, rs_boots, re_boots, hidden_boots) =
        inspect(&mut engine);
    assert_ne!(
        uid_boots, uid_none,
        "cache version must refresh when WingedBoots is acquired"
    );
    assert!(cands_boots.contains(&"map:1:2".to_owned()));
    assert!(cands_boots.contains(&"map:3:2".to_owned()));
    assert!(cands_boots.contains(&"map:4:2".to_owned()));
    assert_eq!((ms_boots, me_boots, rs_boots, re_boots), (1, 1, 1, 1));
    assert!(hidden_boots.is_empty());

    engine
        .current
        .as_mut()
        .unwrap()
        .game
        .run_state
        .winged_boots_off_path_used = sts2_core::runstate::RunState::WINGED_BOOTS_MAX_USES;
    let (uid_spent, cands_spent, ms_spent, me_spent, rs_spent, re_spent, hidden_spent) =
        inspect(&mut engine);
    assert_ne!(
        uid_spent, uid_boots,
        "cache version must refresh when WingedBoots uses are exhausted"
    );
    assert_eq!(cands_spent, vec!["map:3:2", "map:4:2"]);
    assert_eq!((ms_spent, me_spent, rs_spent, re_spent), (0, 0, 0, 0));
    assert!(!hidden_spent.contains(&"map:1:2".to_owned()));
    assert!(!hidden_spent.contains(&"map:1:3".to_owned()));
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
    assert_eq!(opening.scene_kind, 3);
    let TypedEntity::Player(ref pl) = opening.typed_entities[0] else {
        panic!("First entity must be player");
    };
    let summary = pl
        .noncombat_summary
        .as_ref()
        .expect("noncombat_summary must be present outside combat");
    assert_eq!(summary.deck_size, 10);
    assert_eq!(summary.deck_attack_count, 6);
    assert_eq!(summary.deck_skill_count, 4);
    assert_eq!(summary.deck_power_count, 0);
    assert_eq!(summary.deck_curse_status_count, 0);
    assert!((summary.deck_mean_cost - 1.1).abs() < 1e-6);
    assert!(summary.floors_to_boss > 0);
    assert!(summary.reachable_elites + summary.reachable_rests + summary.reachable_shops > 0);

    let dummy = |verb: &str| Candidate {
        verb: verb.into(),
        slot: String::new(),
        source: None,
        target: None,
        previews: None,
        hits: None,
        consequence: crate::sim::consequence::CandidateConsequence::None,
    };
    assert_eq!(classify_scene_kind(true, "combat", &[dummy("END_TURN")]), 0);
    assert_eq!(
        classify_scene_kind(true, "card_select", &[dummy("SELECT_ONE")]),
        0
    );
    assert_eq!(
        classify_scene_kind(false, "card_select", &[dummy("SELECT_ONE")]),
        1
    );
    assert_eq!(
        classify_scene_kind(false, "card_reward", &[dummy("TAKE_CARD_REWARD")]),
        1
    );
    assert_eq!(
        classify_scene_kind(
            false,
            "rewards",
            &[dummy("TAKE_CARD_REWARD"), dummy("LEAVE_REWARDS")]
        ),
        1
    );
    assert_eq!(
        classify_scene_kind(false, "map", &[dummy("MOVE_TO_NODE")]),
        2
    );
    assert_eq!(
        classify_scene_kind(
            false,
            "rewards",
            &[dummy("TAKE_REWARD"), dummy("LEAVE_REWARDS")]
        ),
        3
    );
    assert_eq!(
        classify_scene_kind(false, "shop", &[dummy("BUY_ITEM")]),
        3
    );
    assert_eq!(
        classify_scene_kind(false, "rest_site", &[dummy("CHOOSE_REST_OPTION")]),
        3
    );
    assert_eq!(
        classify_scene_kind(false, "event", &[dummy("CHOOSE_EVENT_OPTION")]),
        3
    );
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
    campaign.advance_training(0).unwrap();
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
    let _ = engine.training_observation(win_first).unwrap();
    assert!(engine.cleared_act3_first_boss);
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
    let TrainingStep::Observed(terminal) = engine.training_observation(loss_second).unwrap()
    else {
        panic!("Expected terminal observation");
    };
    assert_eq!(terminal.victory, Some(false));
    assert!(terminal.cleared_act3_first_boss);
}

#[test]
fn trick_shot_draw_preview_requires_available_arrow() {
    use crate::sim::consequence::CandidateConsequence;
    use sts2_content::cards::v0111::card_pod_for;
    use sts2_core::{
        cards::CardId, runstate::RoomType, CombatPhase, CombatState, Intent, MonsterKind,
    };

    let make_obs = |with_arrow: bool| {
        let mut engine = NativeTrainingEngine::new(false);
        engine
            .reset_training("FOOL", "TRICKSHOT-ARROW", 0)
            .unwrap();
        let mut combat = CombatState::default();
        combat.game_version = sts2_core::GameVersion::V0_115_0;
        combat.phase = CombatPhase::PlayerPlayPhase;
        combat.player.current_hp = 77;
        combat.player.max_hp = 77;
        combat.player.energy = 3;
        let e0 = combat.spawn_enemy(MonsterKind::Nibbit);
        {
            let c0 = combat.creatures.iter_mut().find(|c| c.id == e0.0).unwrap();
            c0.current_hp = 40;
            c0.max_hp = 40;
            c0.intent = Some(Intent::Attack { damage: 7 });
        }
        let ts = combat.add_card_to_draw_pile(
            card_pod_for(CardId::TrickShot, false, combat.game_version).unwrap(),
        );
        combat.player.draw.retain(|u| *u != ts);
        combat.player.hand.push(ts);
        for _ in 0..3 {
            combat.add_card_to_draw_pile(
                card_pod_for(CardId::StrikeFool, false, combat.game_version).unwrap(),
            );
        }
        sts2_core::fool::gain_arrow_slot(&mut combat);
        if !with_arrow {
            let f = sts2_core::fool::fool_mut(&mut combat);
            for a in &mut f.arrows {
                a.status = sts2_core::fool::ArrowStatus::Away;
            }
        }
        engine
            .current
            .as_mut()
            .unwrap()
            .game
            .debug_enter_combat(combat, RoomType::Monster);
        let TrainingStep::Observed(obs) = engine
            .training_observation(StepProgress::default())
            .unwrap()
        else {
            panic!("Expected observed combat");
        };
        obs
    };

    let obs_with = make_obs(true);
    let play_with = obs_with
        .candidates
        .iter()
        .find(|c| c.verb == "PLAY_CARD")
        .unwrap();
    let CandidateConsequence::PlayCard(c_with) = play_with.consequence else {
        panic!("Expected PlayCard consequence");
    };
    assert_eq!(c_with.cards_drawn, Some(2));

    let obs_without = make_obs(false);
    let play_without = obs_without
        .candidates
        .iter()
        .find(|c| c.verb == "PLAY_CARD")
        .unwrap();
    let CandidateConsequence::PlayCard(c_without) = play_without.consequence else {
        panic!("Expected PlayCard consequence");
    };
    assert_eq!(c_without.cards_drawn, Some(0));
}

#[test]
fn map_summary_emits_next_hop_flags_and_nearest_room_distances() {
    use sts2_core::{
        map::{ActMap, MapCoord, MapPoint, MapPointIdx, MapPointType},
        RelicId,
    };

    let mut engine = NativeTrainingEngine::new(false);
    engine
        .reset_training("IRONCLAD", "MAP-LOOKAHEAD", 0)
        .unwrap();
    let rs = &mut engine.current.as_mut().unwrap().game.run_state;

    let mut map = ActMap::default();
    let mut push_pt = |col: i32, row: i32, pt_type: MapPointType| -> MapPointIdx {
        let idx = map.points.len() as MapPointIdx;
        let mut p = MapPoint::new(MapCoord::new(col, row));
        p.point_type = pt_type;
        map.points.push(p);
        idx
    };
    let start = push_pt(0, 0, MapPointType::Ancient);
    let m1 = push_pt(0, 1, MapPointType::Monster);
    let s1 = push_pt(1, 1, MapPointType::Shop);
    let r2 = push_pt(0, 2, MapPointType::RestSite);
    let e2 = push_pt(1, 2, MapPointType::Elite);
    let boss = push_pt(0, 3, MapPointType::Boss);
    map.points[usize::from(start)].children.push(m1);
    map.points[usize::from(start)].children.push(s1);
    map.points[usize::from(m1)].children.push(r2);
    map.points[usize::from(s1)].children.push(e2);
    map.points[usize::from(r2)].children.push(boss);
    map.points[usize::from(e2)].children.push(boss);
    map.start = Some(start);
    map.boss = Some(boss);
    map.grid.insert(MapCoord::new(0, 1), m1);
    map.grid.insert(MapCoord::new(1, 1), s1);
    map.grid.insert(MapCoord::new(0, 2), r2);
    map.grid.insert(MapCoord::new(1, 2), e2);
    rs.current_act_map = Some(map);
    rs.current_room = None;
    rs.visited_map_coords = vec![MapCoord::new(0, 1)];

    let sm = build_static_map_from_run(rs, 1);
    let summary = sm.summary.as_ref().expect("map_summary");
    assert_eq!(
        summary.get("next_has_rest").and_then(Value::as_bool),
        Some(true)
    );
    assert_eq!(
        summary.get("next_has_elite").and_then(Value::as_bool),
        Some(false)
    );
    assert_eq!(
        summary.get("next_has_shop").and_then(Value::as_bool),
        Some(false)
    );
    assert_eq!(
        summary.get("next_has_event").and_then(Value::as_bool),
        Some(false)
    );
    assert_eq!(
        summary.get("floors_to_next_rest").and_then(Value::as_u64),
        Some(1)
    );
    assert!(summary.get("floors_to_next_elite").is_none());

    rs.relics.push(RelicId::WingedBoots);
    rs.winged_boots_off_path_used = 0;
    let sm_boots = build_static_map_from_run(rs, 2);
    let summary_boots = sm_boots.summary.as_ref().expect("map_summary with boots");
    assert_eq!(
        summary_boots.get("next_has_rest").and_then(Value::as_bool),
        Some(true)
    );
    assert_eq!(
        summary_boots.get("next_has_elite").and_then(Value::as_bool),
        Some(true)
    );
    assert_eq!(
        summary_boots
            .get("floors_to_next_rest")
            .and_then(Value::as_u64),
        Some(1)
    );
    assert_eq!(
        summary_boots
            .get("floors_to_next_elite")
            .and_then(Value::as_u64),
        Some(1)
    );

    rs.relics.retain(|r| *r != RelicId::WingedBoots);
    rs.act_index = 2;
    rs.act_floor = 0;
    rs.visited_map_coords.clear();
    let sm_act2 = build_static_map_from_run(rs, 3);
    assert!(sm_act2.current_idx.is_none());
    let summary_act2 = sm_act2.summary.as_ref().expect("act2 start map_summary");
    assert_eq!(
        summary_act2.get("next_has_shop").and_then(Value::as_bool),
        Some(true)
    );
    assert_eq!(
        summary_act2.get("next_has_rest").and_then(Value::as_bool),
        Some(false)
    );
    assert_eq!(
        summary_act2
            .get("floors_to_next_rest")
            .and_then(Value::as_u64),
        Some(2)
    );
    assert_eq!(
        summary_act2
            .get("floors_to_next_elite")
            .and_then(Value::as_u64),
        Some(2)
    );
}

#[test]
fn run_memory_encodes_seen_elites_in_place_without_extra_rows_or_future_leak() {
    use crate::training::{frame::encode, schema::build_default_vocabulary};
    let fork_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .find(|p| p.join("campaign").is_dir() && p.join("versions").is_dir())
        .expect("spire-sim root");
    let (vocab, _) = build_default_vocabulary(fork_dir, None, None).unwrap();
    let mut engine = NativeTrainingEngine::new(false);
    engine.reset_training("IRONCLAD", "SEEN-ELITE", 0).unwrap();

    let (e0, e1) = {
        let rs = &mut engine.current.as_mut().unwrap().game.run_state;
        let elites = &rs.generated_rooms[0].elite_encounters;
        assert!(elites.len() >= 2);
        (elites[0], elites[1])
    };

    let TrainingStep::Observed(obs0) = engine
        .training_observation(StepProgress::default())
        .unwrap()
    else {
        panic!("Expected map observation");
    };
    let frame0 = encode(&obs0, &vocab).unwrap();
    let rm_sec = vocab.sections["run_memory"];
    let rm_count_0 = frame0
        .sections
        .iter()
        .find(|&&[s, _]| s == rm_sec)
        .map(|&[_, n]| n)
        .expect("run_memory section present");
    assert!(rm_count_0 >= 1);

    engine
        .current
        .as_mut()
        .unwrap()
        .game
        .run_state
        .elite_combats_this_act = 1;
    let TrainingStep::Observed(obs1) = engine
        .training_observation(StepProgress::default())
        .unwrap()
    else {
        panic!("Expected map observation");
    };
    let frame1 = encode(&obs1, &vocab).unwrap();
    assert_eq!(
        frame1
            .sections
            .iter()
            .find(|&&[s, _]| s == rm_sec)
            .map(|&[_, n]| n),
        Some(rm_count_0),
        "seen elites must fold into existing run_memory row (0 extra rows)"
    );
    let e0_def = vocab.ids[&format!("def:ENCOUNTER.{e0}")];
    let e0_last = vocab.ids[&format!("cat:last_elite:ENCOUNTER.{e0}")];
    let e1_def = vocab.ids[&format!("def:ENCOUNTER.{e1}")];
    assert!(frame1.rows.indices.contains(&e0_def));
    assert!(frame1.rows.indices.contains(&e0_last));
    assert!(!frame0.rows.indices.contains(&e0_def));
    assert!(
        !frame1.rows.indices.contains(&e1_def),
        "future unvisited elite must never leak"
    );
}

#[test]
fn enemy_previous_intent_keeps_three_turns_and_folds_with_zero_extra_backbone_rows() {
    use crate::training::{frame::encode, scene::Layout, schema::build_default_vocabulary};
    use sts2_core::{
        monster_ai::{observe_enemy_acting, promote_enemy_memory},
        Intent,
    };

    let fork_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .find(|p| p.join("campaign").is_dir() && p.join("versions").is_dir())
        .expect("spire-sim root");
    let (vocab, _) = build_default_vocabulary(fork_dir, None, None).unwrap();
    let mut engine = NativeTrainingEngine::new(false);
    engine
        .reset_training("IRONCLAD", "PREV-INTENT-3", 0)
        .unwrap();
    let mut obs0 = None;
    for _ in 0..8 {
        if let TrainingStep::Observed(obs) = engine.step_training(0).unwrap() {
            if obs.in_combat {
                obs0 = Some(obs);
                break;
            }
        }
    }
    let obs0 = obs0.expect("Expected floor-1 combat observation");
    assert!(obs0.in_combat);
    let e0 = engine
        .current
        .as_ref()
        .unwrap()
        .game
        .combat
        .as_ref()
        .unwrap()
        .enemy_uids[0];

    let frame0 = encode(&obs0, &vocab).unwrap();
    let layout0 = Layout::new(&frame0, &vocab.scene_policy(), 0);
    let base_backbone = layout0.retained.as_ref().map_or(
        layout0
            .actor_inputs
            .as_ref()
            .map_or(frame0.rows.offsets.len() - 1, Vec::len),
        Vec::len,
    );

    for dmg in [5, 8, 11, 14] {
        let c = engine
            .current
            .as_mut()
            .unwrap()
            .game
            .combat
            .as_mut()
            .unwrap();
        c.creatures
            .iter_mut()
            .find(|cr| cr.id == e0.0)
            .unwrap()
            .intent = Some(Intent::Attack { damage: dmg });
        observe_enemy_acting(c, e0);
        promote_enemy_memory(c);
    }

    let TrainingStep::Observed(obs3) = engine
        .training_observation(StepProgress::default())
        .unwrap()
    else {
        panic!("Expected combat observation");
    };
    let prev_positions: Vec<Option<usize>> = obs3
        .typed_entities
        .iter()
        .filter_map(|e| match e {
            crate::sim::typed::TypedEntity::PreviousIntent(pi) if pi.applicable => {
                Some(pi.position)
            }
            _ => None,
        })
        .collect();
    assert_eq!(prev_positions, vec![Some(0), Some(1), Some(2)]);

    let frame3 = encode(&obs3, &vocab).unwrap();
    let layout3 = Layout::new(&frame3, &vocab.scene_policy(), 0);
    let backbone3 = layout3.retained.as_ref().map_or(
        layout3
            .actor_inputs
            .as_ref()
            .map_or(frame3.rows.offsets.len() - 1, Vec::len),
        Vec::len,
    );
    assert_eq!(
        backbone3,
        base_backbone + 2,
        "V8 binds 3-turn PreviousIntent via owner_tags (+2 tokens over 1-turn placeholder) so turn 0/1/2 never collide without SceneEncoder GNN"
    );
    assert!(
        layout3.graph.tags.len() >= layout0.graph.tags.len() + 2,
        "3-turn PreviousIntent must emit owner-binding tags to its enemy"
    );
}
