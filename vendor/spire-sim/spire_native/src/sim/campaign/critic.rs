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
    Move { enemy: usize, symbol: String },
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

fn next_turn_draw_count(combat: &CombatState) -> usize {
    let delta = sts2_core::hooks::dispatch_modify_hand_draw(
        combat,
        &sts2_core::hooks::HandDrawCtx::default(),
    );
    let base = sts2_core::combat_loop::BASE_DRAW.saturating_add(delta);
    let total = sts2_core::relic_effects::dispatch_modify_hand_draw(combat, base);
    total.max(0) as usize
}

fn combat_rows(combat: &CombatState, rows: &mut Vec<CriticRow>) {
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
                symbol: format!("MOVE:{}.{id}", model_entry(class)),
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
                    symbol: "MOVE:NIBBIT.SLICE_MOVE".into()
                },
                CriticRow::Move {
                    enemy: 1,
                    symbol: "MOVE:NIBBIT.HISS_MOVE".into()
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
            expected.push(CriticRow::Move {
                enemy,
                symbol: format!("MOVE:FLYCONID.{}_MOVE", next.id),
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
}
