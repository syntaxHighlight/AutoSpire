//! Private training rows from the same stable decision as the public records.
use super::{
    privileged::{canonical_monster_class, model_entry, state_symbol},
    training::{Decision, Legal},
    Campaign,
};
use sts2_core::{
    cards::card_model_entry,
    map::{MapCoord, MapPointType},
    runstate::RoomType,
    CombatPhase, CombatState, GameMode, Side,
};

#[derive(Debug, PartialEq, Eq)]
pub enum CriticRow {
    Draw {
        card: &'static str,
        level: u8,
        next_turn: bool,
    },
    EmptyDraw,
    Normal(&'static str),
    Elite(&'static str),
    Move {
        enemy: usize,
        class: &'static str,
        state: &'static str,
    },
    Room {
        action: usize,
        kind: RoomType,
        event: Option<String>,
    },
}

impl Campaign {
    pub fn training_future(&self) -> Vec<CriticRow> {
        let run = &self.game.run_state;
        let Some(rooms) = run.generated_rooms.get(usize::from(run.act_index) - 1) else {
            return Vec::new();
        };
        // The combat callback indexes each queue modulo its own length.
        let mut rows = Vec::with_capacity(6);
        for (queue, visited, row) in [
            (
                &rooms.normal_encounters,
                run.monster_combats_this_act,
                CriticRow::Normal as fn(_) -> _,
            ),
            (
                &rooms.elite_encounters,
                run.elite_combats_this_act,
                CriticRow::Elite,
            ),
        ] {
            for offset in 0..queue.len().min(3) {
                rows.push(row(queue[(visited as usize + offset) % queue.len()]));
            }
        }
        rows
    }

    pub fn training_critic(&self, decision: &Decision) -> Vec<CriticRow> {
        let mut rows = Vec::new();
        match decision.phase {
            "combat" => {
                if let Some(combat) = &self.game.combat {
                    if combat.phase == CombatPhase::PlayerPlayPhase
                        && combat.side == Side::Player
                        && combat.pending_choice.is_none()
                    {
                        combat_rows(combat, &mut rows);
                    }
                }
            }
            "map" if !self.has_pending_interrupt() => {
                let run = &self.game.run_state;
                let Some(map) = &run.current_act_map else {
                    return rows;
                };
                if run.game_mode != GameMode::Standard {
                    return rows;
                }
                for (action, legal) in decision.legal.iter().enumerate() {
                    let Legal::Travel(col, floor) = *legal else {
                        continue;
                    };
                    let coord = MapCoord::new(col, floor);
                    if map
                        .get_point(coord)
                        .is_some_and(|p| p.point_type == MapPointType::Unknown)
                        && !run.visited_map_coords.contains(&coord)
                    {
                        // The resolver runs mutable relic/card hooks and updates both odds and RNG.
                        // Every alternative starts from the same pre-travel snapshot.
                        let blacklist = self.game.build_unknown_room_blacklist(coord);
                        let mut preview_run = run.clone();
                        let kind = preview_run.resolve_unknown_room(blacklist);
                        let event = if kind == RoomType::Event {
                            preview_run.enter_room_then_hook(
                                sts2_core::runstate::Room::at(coord, MapPointType::Unknown, kind),
                                Some(sts2_content::events::dispatch::bind_pending_event_callback),
                            );
                            preview_run
                                .current_event
                                .map(|id| format!("EVENT.{}", model_entry(id.python_name())))
                        } else {
                            None
                        };
                        rows.push(CriticRow::Room {
                            action,
                            kind,
                            event,
                        });
                    }
                }
            }
            _ => {}
        }
        rows
    }
}

fn retained_hand_count(combat: &CombatState) -> usize {
    let mut flush_hand = sts2_core::hooks::dispatch_should_flush(
        combat,
        &sts2_core::hooks::CombatLifecycleCtx::default(),
    );
    if combat.player_power_amount(sts2_core::PowerKind::RetainHand) > 0 {
        flush_hand = false;
    }
    if combat.game_version >= sts2_core::GameVersion::V0_111_0
        && combat.player_power_amount(sts2_core::PowerKind::WellLaidPlans) > 0
    {
        flush_hand = false;
    }
    let mut kept = 0usize;
    for &uid in &combat.player.hand {
        let card = sts2_core::card_by_uid(&combat.cards, uid);
        if card.is_some_and(sts2_core::card_effects::card_ethereal_inst) {
            continue;
        }
        if !flush_hand
            || combat.player.retain_this_turn.contains(&uid)
            || card.is_some_and(sts2_core::card_effects::card_retain_inst)
        {
            kept += 1;
        }
    }
    kept
}

const MAX_HAND_SIZE: usize = 10;

/// Returns true iff any unmelted relic's `ModifyHandDraw` handler can produce a
/// different result on next turn (`round + 1`, shifted Pocketwatch counter) than
/// on the current `combat` snapshot.
fn needs_relic_next_turn_projection(combat: &CombatState) -> bool {
    let turn = combat.turn_number();
    combat.relics.iter().any(|r| {
        if r.is_melted {
            return false;
        }
        match r.kind {
            sts2_core::RelicKind::RingOfTheSnake
            | sts2_core::RelicKind::BagOfPreparation
            | sts2_core::RelicKind::BigMushroom => turn <= 1,
            sts2_core::RelicKind::BoomingConch => turn <= 1 && combat.is_elite,
            sts2_core::RelicKind::RingOfTheDrake => turn == 3,
            sts2_core::RelicKind::Pocketwatch => true,
            _ => false,
        }
    })
}

/// Zero-clone equip-order fold matching `sts2_core::relic_effects::dispatch_modify_hand_draw`
/// evaluated on the next-turn state (`round + 1`, shifted Pocketwatch counter).
fn project_relic_hand_draw_next_turn(combat: &CombatState, base: i32) -> i32 {
    use sts2_core::{GameVersion, RelicId, RelicKind};
    // Respect uninitialized registries in isolated unit tests without `init_registries()`.
    if sts2_core::relic_effects::lookup_modify_hand_draw(RelicId::RingOfTheSnake).is_none() {
        return base;
    }
    let next_turn = combat
        .round
        .saturating_add(1)
        .saturating_add(combat.combat_log.extra_turns_taken_this_combat);
    let mut current = base;
    let mut seen: u16 = 0;
    for r in combat.relics.iter() {
        if r.is_melted {
            continue;
        }
        let bit: u16 = match r.kind {
            RelicKind::RingOfTheSnake => 1 << 0,
            RelicKind::BagOfPreparation => 1 << 1,
            RelicKind::BoomingConch => 1 << 2,
            RelicKind::BigMushroom => 1 << 3,
            RelicKind::RingOfTheDrake => 1 << 4,
            RelicKind::Pocketwatch => 1 << 5,
            RelicKind::Fiddle => 1 << 6,
            RelicKind::PaelsBlood => 1 << 7,
            RelicKind::SneckoEye => 1 << 8,
            RelicKind::Pendulum => 1 << 9,
            RelicKind::PollinousCore => 1 << 10,
            _ => continue,
        };
        if seen & bit != 0 {
            continue;
        }
        seen |= bit;
        match r.kind {
            RelicKind::RingOfTheSnake | RelicKind::BagOfPreparation => {
                if next_turn == 1 {
                    current += 2;
                }
            }
            RelicKind::BoomingConch => {
                if next_turn == 1 && combat.is_elite {
                    current += 2;
                }
            }
            RelicKind::BigMushroom => {
                if next_turn == 1 {
                    current = (current - 2).max(0);
                }
            }
            RelicKind::RingOfTheDrake => {
                if next_turn <= 3 {
                    current += 2;
                }
            }
            RelicKind::Pocketwatch => {
                if next_turn > 1 && (r.counter & 0xff) <= 3 {
                    current += 3;
                }
            }
            RelicKind::Fiddle => {
                current += 2;
            }
            RelicKind::PaelsBlood => {
                current += 1;
            }
            RelicKind::SneckoEye => {
                current += 2;
            }
            RelicKind::Pendulum => {
                if combat.game_version >= GameVersion::V0_111_0
                    && r.counter.saturating_add(1) % 3 == 0
                {
                    current += 1;
                }
            }
            RelicKind::PollinousCore => {
                if combat.game_version >= GameVersion::V0_111_0 {
                    if r.counter.saturating_add(1) >= 4 {
                        current += 2;
                    }
                } else if r.counter == 4 {
                    current += 2;
                }
            }
            _ => {}
        }
    }
    current
}

fn next_turn_draw_count(combat: &CombatState) -> usize {
    let hand_capacity = MAX_HAND_SIZE.saturating_sub(retained_hand_count(combat));
    if hand_capacity == 0 {
        return 0;
    }
    let mut delta = sts2_core::hooks::dispatch_modify_hand_draw(
        combat,
        &sts2_core::hooks::HandDrawCtx::default(),
    );
    if combat.game_version < sts2_core::GameVersion::V0_111_0 {
        let pbd = combat.player_power_amount(sts2_core::PowerKind::PaleBlueDot);
        if pbd > 0 {
            let old_triggered = combat.combat_log.card_plays_finished_last_player_turn >= 5;
            let next_last = combat
                .combat_log
                .card_plays_finished_player_side
                .saturating_add(combat.combat_log.card_plays_finished_this_turn);
            let new_triggered = next_last >= 5;
            if new_triggered && !old_triggered {
                delta = delta.saturating_add(pbd);
            } else if old_triggered && !new_triggered {
                delta = delta.saturating_sub(pbd);
            }
        }
    }
    let base = sts2_core::combat_loop::BASE_DRAW.saturating_add(delta);
    let total = if combat.relics.is_empty() {
        base
    } else if needs_relic_next_turn_projection(combat) {
        project_relic_hand_draw_next_turn(combat, base)
    } else {
        sts2_core::relic_effects::dispatch_modify_hand_draw(combat, base)
    };
    (total.max(0) as usize).min(hand_capacity)
}

fn combat_rows(combat: &CombatState, rows: &mut Vec<CriticRow>) {
    if !combat.player.draw.is_empty() {
        let cards_per_turn = next_turn_draw_count(combat);
        for (pos, &uid) in combat.player.draw.iter().take(8).enumerate() {
            let card =
                sts2_core::card_by_uid(&combat.cards, uid).expect("draw pile contains live card");
            rows.push(CriticRow::Draw {
                card: card_model_entry(card.card_id),
                level: card.upgrade_level(),
                next_turn: pos < cards_per_turn,
            });
        }
    }
    // A later roll depends on the number of ticks spent on earlier enemies.
    // An unsupported transition cuts this prefix. A missing vocabulary entry
    // after a successful roll only removes that enemy's own row.
    let mut rng = combat.run_rng.monster_ai.clone();
    for (enemy, uid) in combat.active_enemy_uids().iter().enumerate() {
        let Some(actor) = combat.creatures.iter().find(|e| e.id == uid.0) else {
            break;
        };
        if actor.current_hp <= 0 {
            break;
        }
        let Some(state) = actor
            .ai
            .as_ref()
            .and_then(|ai| ai.project_critic_move(&mut rng, None))
        else {
            break;
        };
        let class = canonical_monster_class(actor.monster_id.0);
        if let Some(id) = state_symbol(class, state) {
            rows.push(CriticRow::Move {
                enemy,
                class,
                state: id,
            });
        }
    }
    if combat.player.draw.is_empty() {
        rows.push(CriticRow::EmptyDraw);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sts2_content::{
        cards::v0111::card_pod_for,
        monsters::{
            act1_overgrowth::create_flyconid_ai, act1_weak::create_nibbit_ai,
            act2_hive::create_bowlbug_rock_ai,
        },
    };
    use sts2_core::{cards::CardId, map::ActMap, MonsterKind, RelicId};

    fn campaign() -> Campaign {
        crate::sim::campaign::init_registries();
        Campaign::reset("CHARACTER.SILENT", "GRP-97730-3-2", 0).unwrap()
    }

    #[test]
    fn current_act_queues_start_at_the_next_native_pull_and_wrap_independently() {
        let mut game = campaign();
        let run = &mut game.game.run_state;
        run.act_index = 2;
        run.generated_rooms[1].normal_encounters = vec!["A", "B", "C", "D"];
        run.generated_rooms[1].elite_encounters = vec!["X", "Y"];
        run.generated_rooms[2].elite_encounters = vec!["FUTURE"];
        run.monster_combats_this_act = 3;
        run.elite_combats_this_act = 5;
        assert_eq!(
            game.training_future(),
            [
                CriticRow::Normal("D"),
                CriticRow::Normal("A"),
                CriticRow::Normal("B"),
                CriticRow::Elite("Y"),
                CriticRow::Elite("X"),
            ]
        );
        game.game.run_state.generated_rooms[1]
            .elite_encounters
            .clear();
        assert_eq!(game.training_future().len(), 3);
    }

    #[test]
    fn draw_order_distinguishes_repeat_upgrades_known_empty_and_unavailable() {
        let mut game = campaign();
        let mut combat = CombatState::default();
        combat.game_version = game.game.game_version;
        combat.phase = CombatPhase::PlayerPlayPhase;
        for _ in 0..8 {
            combat.add_card_to_draw_pile(
                card_pod_for(CardId::StrikeSilent, false, combat.game_version).unwrap(),
            );
        }
        for level in [0, 1, 3] {
            let mut card = card_pod_for(CardId::DingyDagger, false, combat.game_version).unwrap();
            for _ in 0..level {
                assert!(card.upgrade_for(combat.game_version));
            }
            combat.add_card_to_draw_pile(card);
        }
        game.game.debug_enter_combat(combat, RoomType::Monster);
        let mut decision = game.training_decision(0).unwrap();
        let rows = game.training_critic(&decision);
        assert_eq!(rows.len(), 8);
        assert_eq!(
            &rows[..3],
            &[3, 1, 0].map(|level| CriticRow::Draw {
                card: "DINGY_DAGGER",
                level,
                next_turn: true,
            })
        );
        assert_eq!(
            rows[3],
            CriticRow::Draw {
                card: "STRIKE_SILENT",
                level: 0,
                next_turn: true,
            }
        );
        // Base turn draw is 5: indices 0..5 are drawn next turn, 5..8 are not.
        for (idx, row) in rows.iter().enumerate() {
            let CriticRow::Draw { next_turn, .. } = row else {
                panic!("Expected draw row at {idx}");
            };
            assert_eq!(*next_turn, idx < 5, "idx={idx}");
        }
        game.game.combat.as_mut().unwrap().player.draw.clear();
        assert_eq!(game.training_critic(&decision), [CriticRow::EmptyDraw]);
        decision.phase = "card_select";
        assert!(game.training_critic(&decision).is_empty());
        decision.phase = "combat";
        game.game.combat.as_mut().unwrap().phase = CombatPhase::EnemyTurnExec;
        assert!(game.training_critic(&decision).is_empty());
    }

    #[test]
    fn moves_use_the_follow_up_and_queued_stun_resume_then_stop_at_unsafe_conditions() {
        let mut combat = CombatState::default();
        let first = combat.spawn_enemy(MonsterKind::Nibbit);
        combat.set_creature_ai(first, create_nibbit_ai(true, false)); // BUTT -> SLICE
        let second = combat.spawn_enemy(MonsterKind::Nibbit);
        let mut stunned = create_nibbit_ai(true, false);
        let stun = stunned.ensure_generic_stun_state();
        assert!(stunned.stun_immediate(stun, Some("HISS")));
        combat.set_creature_ai(second, stunned);
        let third = combat.spawn_enemy(MonsterKind::BowlbugRock);
        combat.set_creature_ai(third, create_bowlbug_rock_ai()); // depends on the result of its attack
        let fourth = combat.spawn_enemy(MonsterKind::Flyconid);
        combat.set_creature_ai(fourth, create_flyconid_ai());
        let mut rows = Vec::new();
        combat_rows(&combat, &mut rows);
        assert_eq!(
            rows,
            [
                CriticRow::Move {
                    enemy: 0,
                    class: "Nibbit",
                    state: "SLICE_MOVE",
                },
                CriticRow::Move {
                    enemy: 1,
                    class: "Nibbit",
                    state: "HISS_MOVE",
                },
                CriticRow::EmptyDraw,
            ]
        );
    }

    #[test]
    fn random_moves_match_successive_native_rolls_without_advancing_live_rng() {
        let mut combat = CombatState::default();
        let mut rng = combat.run_rng.monster_ai.clone();
        let before = rng.clone();
        let mut expected = Vec::new();
        for enemy in 0..3 {
            let uid = combat.spawn_enemy(MonsterKind::Flyconid);
            let mut ai = create_flyconid_ai();
            combat.set_creature_ai(uid, ai.clone());
            ai.on_move_performed();
            let next = ai.roll_move_with_combat(&mut rng, &combat);
            let state = state_symbol("Flyconid", next.id).unwrap();
            expected.push(CriticRow::Move {
                enemy,
                class: "Flyconid",
                state,
            });
        }
        assert_eq!(rng.counter(), before.counter() + 3);
        expected.push(CriticRow::EmptyDraw);
        for _ in 0..2 {
            let mut actual = Vec::new();
            combat_rows(&combat, &mut actual);
            assert_eq!(actual, expected);
            assert_eq!(combat.run_rng.monster_ai, before);
        }
    }

    #[test]
    fn question_previews_follow_legal_moves_filters_and_hooks_without_changing_run() {
        let mut game = campaign();
        for _ in 0..8 {
            if game
                .training_decision(game.game.run_state.master_deck.len())
                .unwrap()
                .phase
                == "map"
            {
                break;
            }
            game.advance_training(0).unwrap();
        }
        let mut map = ActMap::new(3);
        let start = map.get_or_create(3, 0);
        map.point_mut(start).point_type = MapPointType::Ancient;
        map.start = Some(start);
        for col in 0..5 {
            let node = map.get_or_create(col, 1);
            map.point_mut(node).point_type = if col == 1 {
                MapPointType::Monster
            } else {
                MapPointType::Unknown
            };
            if col < 4 {
                map.add_child(start, node);
            }
            let child = map.get_or_create(col, 2);
            map.point_mut(child).point_type = if col == 0 {
                MapPointType::Shop
            } else {
                MapPointType::Monster
            };
            map.add_child(node, child);
        }
        let run = &mut game.game.run_state;
        run.current_act_map = Some(map);
        run.current_room = None;
        run.relics.push(RelicId::JuzuBracelet);
        run.unknown_map_point_odds.current.extend([
            (RoomType::Monster, 1.0), // removed by Juzu Bracelet
            (RoomType::Treasure, 0.0),
            (RoomType::Shop, 1.0), // excluded when all children are shops
        ]);
        let before = run.clone();
        let decision = game.training_decision(before.master_deck.len()).unwrap();
        assert_eq!(decision.phase, "map");
        let previews = game.training_critic(&decision);
        assert_eq!(previews.len(), 3);
        let CriticRow::Room {
            action: 0,
            kind: RoomType::Event,
            event: Some(ref predicted_event),
        } = previews[0]
        else {
            panic!("Expected Event room with predicted event def, got {:?}", previews[0]);
        };
        assert!(predicted_event.starts_with("EVENT."));
        assert_eq!(
            previews[1],
            CriticRow::Room {
                action: 2,
                kind: RoomType::Shop,
                event: None,
            }
        );
        assert_eq!(
            previews[2],
            CriticRow::Room {
                action: 3,
                kind: RoomType::Shop,
                event: None,
            }
        );
        assert_eq!(game.training_critic(&decision), previews);
        assert_eq!(game.game.run_state, before);
        for row in previews {
            let CriticRow::Room {
                action,
                kind,
                event,
            } = row
            else {
                unreachable!()
            };
            let mut chosen = game.clone();
            chosen.advance_training(action).unwrap();
            assert_eq!(chosen.game.run_state.current_room.unwrap().room_type, kind);
            if let Some(expected_ev) = event {
                let actual_ev = chosen
                    .game
                    .run_state
                    .current_event
                    .map(|id| format!("EVENT.{}", model_entry(id.python_name())));
                assert_eq!(actual_ev.as_deref(), Some(expected_ev.as_str()));
            }
        }
        game.game.run_state.pending_deck_upgrades = 1;
        assert!(game.training_critic(&decision).is_empty());
    }

    #[test]
    fn next_turn_draw_flag_excludes_turn_one_relic_bonus_and_respects_hand_capacity() {
        use std::num::NonZeroU32;
        use sts2_core::{Relic, RelicKind};

        crate::sim::campaign::init_registries();
        let game = campaign();

        // 1. Turn 1 with Ring of the Snake (turn-1 only +2 draw), empty hand, 7 cards in draw pile.
        // Next turn (turn 2) draws only BASE_DRAW = 5 cards, leaving indices 5..7 in draw pile.
        let mut combat = CombatState::default();
        combat.game_version = game.game.game_version;
        combat.phase = CombatPhase::PlayerPlayPhase;
        combat.round = 1;
        combat.player.current_hp = 60;
        combat.player.max_hp = 60;
        let enemy_uid = combat.spawn_enemy(MonsterKind::Nibbit);
        if let Some(e) = combat.creatures.iter_mut().find(|c| c.id == enemy_uid.0) {
            e.current_hp = 30;
            e.max_hp = 30;
        }
        combat.relics.push(Relic {
            id: NonZeroU32::new(1).unwrap(),
            kind: RelicKind::RingOfTheSnake,
            counter: 0,
            is_wax: false,
            is_melted: false,
        });
        for _ in 0..7 {
            combat.add_card_to_draw_pile(
                card_pod_for(CardId::StrikeSilent, false, combat.game_version).unwrap(),
            );
        }

        let mut rows = Vec::new();
        combat_rows(&combat, &mut rows);
        let draw_flags: Vec<bool> = rows
            .iter()
            .filter_map(|r| match r {
                CriticRow::Draw { next_turn, .. } => Some(*next_turn),
                _ => None,
            })
            .collect();
        assert_eq!(draw_flags, vec![true, true, true, true, true, false, false]);

        // Cross-check against actual turn-2 start_player_turn draw count.
        let mut sim = combat.clone();
        sim.round = 2;
        let _ = sts2_core::combat_loop::start_player_turn(&mut sim);
        assert_eq!(sim.player.hand.len(), 5);
        assert_eq!(sim.player.draw.len(), 2);

        // 2. Retained hand cards reduce next-turn hand capacity (MAX_HAND_SIZE = 10).
        // With Runic Pyramid + 7 non-Ethereal cards in hand (+ 1 Ethereal card that exhausts),
        // only 7 cards remain at turn start -> capacity is 10 - 7 = 3, so only 3 cards are drawn.
        let mut retained_combat = combat.clone();
        retained_combat.relics.push(Relic {
            id: NonZeroU32::new(2).unwrap(),
            kind: RelicKind::RunicPyramid,
            counter: 0,
            is_wax: false,
            is_melted: false,
        });
        for _ in 0..7 {
            let uid = retained_combat.add_card_to_draw_pile(
                card_pod_for(CardId::DefendSilent, false, retained_combat.game_version).unwrap(),
            );
            retained_combat.player.draw.retain(|u| *u != uid);
            retained_combat.player.hand.push(uid);
        }
        // Add an Ethereal card (Apparition / Dazed) that exhausts before next turn draw.
        let eth_uid = retained_combat.add_card_to_draw_pile(
            card_pod_for(CardId::Dazed, false, retained_combat.game_version).unwrap(),
        );
        retained_combat.player.draw.retain(|u| *u != eth_uid);
        retained_combat.player.hand.push(eth_uid);

        let mut retained_rows = Vec::new();
        combat_rows(&retained_combat, &mut retained_rows);
        let retained_flags: Vec<bool> = retained_rows
            .iter()
            .filter_map(|r| match r {
                CriticRow::Draw { next_turn, .. } => Some(*next_turn),
                _ => None,
            })
            .collect();
        assert_eq!(
            retained_flags,
            vec![true, true, true, false, false, false, false]
        );

        // Cross-check: flush/exhaust step leaves 7 non-Ethereal cards in hand, then turn-2 draws 3.
        let mut sim_retained = retained_combat.clone();
        sim_retained.player.hand.retain(|u| *u != eth_uid);
        sim_retained.round = 2;
        let _ = sts2_core::combat_loop::start_player_turn(&mut sim_retained);
        assert_eq!(sim_retained.player.hand.len(), 10);
        assert_eq!(sim_retained.player.draw.len(), 4);
    }

    /// Reference implementation using full `CombatState::clone()` + core dispatch.
    fn next_turn_draw_count_reference(combat: &CombatState) -> usize {
        let hand_capacity = MAX_HAND_SIZE.saturating_sub(retained_hand_count(combat));
        if hand_capacity == 0 {
            return 0;
        }
        let mut next = combat.clone();
        next.round = combat.round.saturating_add(1);
        next.combat_log.card_plays_finished_last_player_turn = combat
            .combat_log
            .card_plays_finished_player_side
            .saturating_add(combat.combat_log.card_plays_finished_this_turn);
        for relic in next.relics.iter_mut() {
            if !relic.is_melted && relic.kind == sts2_core::RelicKind::Pocketwatch {
                let this_turn = relic.counter & 0xff;
                relic.counter = (this_turn & 0xff) << 8;
            }
        }
        let delta = sts2_core::hooks::dispatch_modify_hand_draw(
            &next,
            &sts2_core::hooks::HandDrawCtx::default(),
        );
        let base = sts2_core::combat_loop::BASE_DRAW.saturating_add(delta);
        let total = sts2_core::relic_effects::dispatch_modify_hand_draw(&next, base);
        (total.max(0) as usize).min(hand_capacity)
    }

    #[test]
    fn registered_modify_hand_draw_relics_match_handled_set() {
        crate::sim::campaign::init_registries();
        let handled = [
            RelicId::RingOfTheSnake,
            RelicId::BagOfPreparation,
            RelicId::BoomingConch,
            RelicId::BigMushroom,
            RelicId::RingOfTheDrake,
            RelicId::Pocketwatch,
            RelicId::Fiddle,
            RelicId::PaelsBlood,
            RelicId::SneckoEye,
            RelicId::Pendulum,
            RelicId::PollinousCore,
        ];
        let mut actual: Vec<RelicId> = RelicId::all()
            .iter()
            .copied()
            .filter(|&id| sts2_core::relic_effects::lookup_modify_hand_draw(id).is_some())
            .collect();
        let mut expected = handled.to_vec();
        actual.sort_by_key(|r| *r as u32);
        expected.sort_by_key(|r| *r as u32);
        assert_eq!(
            actual, expected,
            "sts2_core ModifyHandDraw listeners changed; update project_relic_hand_draw_next_turn"
        );
    }

    #[test]
    fn next_turn_draw_count_matches_full_clone_reference_across_all_relics_and_powers() {
        use std::num::NonZeroU32;
        use sts2_core::{GameVersion, PowerKind, Relic, RelicKind};

        crate::sim::campaign::init_registries();
        let all_draw_relics = [
            RelicKind::RingOfTheSnake,
            RelicKind::BagOfPreparation,
            RelicKind::BoomingConch,
            RelicKind::BigMushroom,
            RelicKind::RingOfTheDrake,
            RelicKind::Pocketwatch,
            RelicKind::Fiddle,
            RelicKind::PaelsBlood,
            RelicKind::SneckoEye,
            RelicKind::Pendulum,
            RelicKind::PollinousCore,
        ];

        // 1. Every single ModifyHandDraw relic across versions, rounds, counters, elite/melted flags.
        for &version in &[GameVersion::V0_107_1, GameVersion::V0_115_0] {
            for &kind in &all_draw_relics {
                for round in 0u16..=4 {
                    for &is_elite in &[false, true] {
                        for &is_melted in &[false, true] {
                            let counters: &[i32] = match kind {
                                RelicKind::Pocketwatch => {
                                    &[0, 2, 3, 4, (2 << 8) | 4, (5 << 8) | 2, (5 << 8) | 3]
                                }
                                RelicKind::Pendulum | RelicKind::PollinousCore => &[0, 1, 2, 3, 4],
                                _ => &[0],
                            };
                            for &counter in counters {
                                let mut combat = CombatState::default();
                                combat.game_version = version;
                                combat.round = round;
                                combat.is_elite = is_elite;
                                combat.relics.push(Relic {
                                    id: NonZeroU32::new(1).unwrap(),
                                    kind,
                                    counter,
                                    is_wax: false,
                                    is_melted,
                                });
                                assert_eq!(
                                    next_turn_draw_count(&combat),
                                    next_turn_draw_count_reference(&combat),
                                    "mismatch for kind={kind:?} version={version:?} round={round} elite={is_elite} melted={is_melted} counter={counter}"
                                );
                            }
                        }
                    }
                }
            }
        }

        // 2. Combinations including BigMushroom clamp order, MindRot, Amnesia, PaleBlueDot, and Pocketwatch.
        for &version in &[GameVersion::V0_107_1, GameVersion::V0_115_0] {
            for last_plays in [0u32, 4, 5, 6] {
                for cur_plays in [0u32, 2, 4, 5, 6] {
                    let mut combat = CombatState::default();
                    combat.game_version = version;
                    combat.round = 1;
                    combat.is_elite = true;
                    combat.combat_log.card_plays_finished_last_player_turn = last_plays;
                    combat.combat_log.card_plays_finished_this_turn = cur_plays;
                    let player_uid = combat.init_player_creature();
                    sts2_core::card_effects::apply_power_to_creature(
                        &mut combat,
                        player_uid,
                        PowerKind::PaleBlueDot,
                        2,
                    );
                    sts2_core::card_effects::apply_power_to_creature(
                        &mut combat,
                        player_uid,
                        PowerKind::MindRot,
                        3,
                    );
                    sts2_core::card_effects::apply_power_to_creature(
                        &mut combat,
                        player_uid,
                        PowerKind::DrawCardsNextTurn,
                        1,
                    );
                    combat.relics.push(Relic {
                        id: NonZeroU32::new(1).unwrap(),
                        kind: RelicKind::BigMushroom,
                        counter: 0,
                        is_wax: false,
                        is_melted: false,
                    });
                    combat.relics.push(Relic {
                        id: NonZeroU32::new(2).unwrap(),
                        kind: RelicKind::Pocketwatch,
                        counter: (cur_plays as i32) & 0xff,
                        is_wax: false,
                        is_melted: false,
                    });
                    combat.relics.push(Relic {
                        id: NonZeroU32::new(3).unwrap(),
                        kind: RelicKind::SneckoEye,
                        counter: 0,
                        is_wax: false,
                        is_melted: false,
                    });
                    assert_eq!(
                        next_turn_draw_count(&combat),
                        next_turn_draw_count_reference(&combat),
                        "combo mismatch version={version:?} last={last_plays} cur={cur_plays}"
                    );
                }
            }
        }

        // 3. Verify regular non-turn-1 combat with non-draw relics skips projection completely.
        let mut regular = CombatState::default();
        regular.game_version = GameVersion::V0_115_0;
        regular.round = 2;
        regular.relics.push(Relic {
            id: NonZeroU32::new(1).unwrap(),
            kind: RelicKind::RingOfTheSnake,
            counter: 0,
            is_wax: false,
            is_melted: false,
        });
        regular.relics.push(Relic {
            id: NonZeroU32::new(2).unwrap(),
            kind: RelicKind::Vajra,
            counter: 0,
            is_wax: false,
            is_melted: false,
        });
        assert!(!needs_relic_next_turn_projection(&regular));
        assert_eq!(
            next_turn_draw_count(&regular),
            next_turn_draw_count_reference(&regular)
        );
    }
}
