use crate::sim::typed::{TypedEntity, TypedKnownDrawPosition, TypedRelation};
use std::collections::HashMap;

pub struct TypedMemoryView {
    pub memory: Vec<TypedEntity>,
    pub relations: Vec<TypedRelation>,
}

pub(super) fn project_typed(
    mut memory: Vec<TypedEntity>,
    known: Vec<(u64, usize, usize)>,
    uid_refs: &HashMap<u64, String>,
) -> TypedMemoryView {
    let mut relations = Vec::new();
    let mut previous: Option<String> = None;
    let mut order = 0usize;
    for (uid, lo, hi) in known {
        let Some(reference) = uid_refs.get(&uid) else {
            continue;
        };
        memory.push(TypedEntity::KnownDrawPosition(TypedKnownDrawPosition {
            owner_ref: reference.clone(),
            min_position: lo,
            max_position: hi,
            draw_order: order,
            known: true,
            position: (lo == hi).then_some(lo),
        }));
        if let Some(prev) = &previous {
            relations.push(TypedRelation::new(
                prev.clone(),
                reference.clone(),
                "known_draw_before",
            ));
        }
        previous = Some(reference.clone());
        order += 1;
    }
    TypedMemoryView { memory, relations }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::num::NonZeroU32;
    use sts2_core::{
        cards::{
            draw_costed, draw_signaling_costed, draw_via_state, move_card, shuffle, Card, CardId,
            CardStore, PileKind, PublicDrawKnowledge,
        },
        dotnet_rng::Rng as CombatRng,
        CardUid, CombatState, GameVersion, PlayerCombatState, Relic, RelicKind,
    };

    fn uid(n: u32) -> CardUid {
        CardUid(NonZeroU32::new(n).unwrap())
    }

    fn mk_card(id_num: u32, card_id: CardId) -> Card {
        let mut c = Card::pod_defaults();
        c.uid = uid(id_num);
        c.card_id = card_id;
        c
    }

    #[test]
    fn public_draw_top_tightens_distinguishable_card_and_projects_exact_position() {
        let mut k = PublicDrawKnowledge::default();
        let a = uid(10);
        let b = uid(20);
        k.placed(a, true, 3);
        assert_eq!(k.ranges(4), &[(a, 0, 0)]);
        k.unknown_added(4);
        assert_eq!(k.ranges(5), &[(a, 0, 1)]);

        // Public top draw of distinguishable B tightens A from [0, 1] to [0, 0].
        k.draw_top(b, 5);
        assert_eq!(k.ranges(4), &[(a, 0, 0)]);

        let known: Vec<(u64, usize, usize)> = k
            .ranges(4)
            .iter()
            .map(|&(u, lo, hi)| (u64::from(u.0.get()), lo, hi))
            .collect();
        let mut uid_refs = HashMap::new();
        uid_refs.insert(10u64, "card:3".to_owned());
        let view = project_typed(Vec::new(), known, &uid_refs);
        assert_eq!(view.memory.len(), 1);
        match &view.memory[0] {
            TypedEntity::KnownDrawPosition(pos) => {
                assert_eq!(pos.owner_ref, "card:3");
                assert_eq!(pos.min_position, 0);
                assert_eq!(pos.max_position, 0);
                assert_eq!(pos.position, Some(0));
                assert!(pos.known);
            }
            _ => panic!("expected KnownDrawPosition"),
        }
    }

    #[test]
    fn indistinguishable_top_draw_does_not_leak_internal_card_uid() {
        // Two identical Strikes (A1=10, A2=20) plus Bash (B=30) and two filler Defends.
        // World 1: A1 sits at top (index 0), B at 1, A2 at 2 -> drawing top draws A1.
        // World 2: A2 sits at top (index 0), A1 at 1, B at 2 -> drawing top draws A2.
        // Because A1 and A2 are publicly indistinguishable, BOTH worlds must yield identical
        // public_draw ranges and identical projected TypedMemoryView!
        let run_world = |draw_order: [u32; 5], use_signaling: bool| {
            let mut store = CardStore::new();
            store.push(mk_card(10, CardId::StrikeIronclad));
            store.push(mk_card(20, CardId::StrikeIronclad));
            store.push(mk_card(30, CardId::Bash));
            store.push(mk_card(40, CardId::DefendIronclad));
            store.push(mk_card(50, CardId::DefendIronclad));

            let mut player = PlayerCombatState::default();
            for id in draw_order {
                player.draw.push(uid(id));
            }
            // Start with 2 unknown Defends, place B on top, place A1 on top, then unknown_added A2.
            player.public_draw.placed(uid(30), true, 2);
            player.public_draw.placed(uid(10), true, 3);
            player.public_draw.unknown_added(4);
            assert_eq!(
                player.public_draw.ranges(5),
                &[(uid(10), 0, 1), (uid(30), 1, 2)]
            );

            let mut rng = CombatRng::new(7);
            if use_signaling {
                let (drawn, _) = draw_signaling_costed(
                    &mut player,
                    1,
                    &store,
                    &mut rng,
                    GameVersion::V0_113_0,
                    &[],
                );
                assert_eq!(drawn, 1);
            } else {
                let drawn = draw_costed(
                    &mut player,
                    1,
                    &store,
                    &mut rng,
                    GameVersion::V0_113_0,
                    &[],
                );
                assert_eq!(drawn, 1);
            }

            let ranges = player.public_draw.ranges(4).to_vec();
            let known: Vec<(u64, usize, usize)> = ranges
                .iter()
                .map(|&(u, lo, hi)| (u64::from(u.0.get()), lo, hi))
                .collect();
            let mut uid_refs = HashMap::new();
            uid_refs.insert(30u64, "card:bash".to_owned());
            uid_refs.insert(10u64, "card:strike_a".to_owned());
            uid_refs.insert(20u64, "card:strike_b".to_owned());
            let view = project_typed(Vec::new(), known, &uid_refs);
            (ranges, view)
        };

        for use_signaling in [false, true] {
            let (r1, v1) = run_world([10, 30, 20, 40, 50], use_signaling);
            let (r2, v2) = run_world([20, 10, 30, 40, 50], use_signaling);
            // A1 is dropped in BOTH worlds; B shifts to [0, 1] in BOTH worlds!
            assert_eq!(r1, vec![(uid(30), 0, 1)]);
            assert_eq!(r2, vec![(uid(30), 0, 1)]);
            assert_eq!(v1.memory.len(), 1);
            assert_eq!(v2.memory.len(), 1);
            assert!(v1.relations.is_empty());
            assert!(v2.relations.is_empty());
            match (&v1.memory[0], &v2.memory[0]) {
                (
                    TypedEntity::KnownDrawPosition(p1),
                    TypedEntity::KnownDrawPosition(p2),
                ) => {
                    assert_eq!(p1.owner_ref, p2.owner_ref);
                    assert_eq!(p1.min_position, p2.min_position);
                    assert_eq!(p1.max_position, p2.max_position);
                    assert_eq!(p1.position, None);
                    assert_eq!(p2.position, None);
                }
                _ => panic!("expected KnownDrawPosition"),
            }
        }
    }

    #[test]
    fn indistinguishable_per_card_draw_with_the_abacus_matches_across_worlds() {
        // Same two-world fixture driven through `draw_via_state` with and without The Abacus.
        // With The Abacus equipped, `draw_via_state` takes the per-card `draw_suspending_collecting`
        // loop (`pop_next_card_with_cards`) rather than the batch draw path.
        let run_world = |draw_order: [u32; 5], equip_abacus: bool| {
            let mut state = CombatState::default();
            state.game_version = GameVersion::V0_113_0;
            state.player.current_hp = 50;
            state.player.max_hp = 50;
            let enemy_uid = state.spawn_enemy(sts2_core::MonsterKind::Nibbit);
            if let Some(e) = state.creatures.iter_mut().find(|c| c.id == enemy_uid.0) {
                e.current_hp = 30;
                e.max_hp = 30;
            }
            // CombatState cards arena is 1-indexed by CardUid::get(), so allocate sequential uids.
            // 1 = Strike A1, 2 = Strike A2, 3 = Bash B, 4..5 = Defend fillers.
            let card_specs = [
                (1u32, CardId::StrikeIronclad),
                (2u32, CardId::StrikeIronclad),
                (3u32, CardId::Bash),
                (4u32, CardId::DefendIronclad),
                (5u32, CardId::DefendIronclad),
            ];
            for (id_num, cid) in card_specs {
                state.cards.push(mk_card(id_num, cid));
            }
            for id_num in draw_order {
                state.player.draw.push(uid(id_num));
            }
            if equip_abacus {
                state.relics.push(Relic {
                    id: NonZeroU32::new(1).unwrap(),
                    kind: RelicKind::TheAbacus,
                    counter: 0,
                    is_wax: false,
                    is_melted: false,
                });
            }
            state.player.public_draw.placed(uid(3), true, 2);
            state.player.public_draw.placed(uid(1), true, 3);
            state.player.public_draw.unknown_added(4);
            assert_eq!(
                state.player.public_draw.ranges(5),
                &[(uid(1), 0, 1), (uid(3), 1, 2)]
            );

            let drawn = draw_via_state(&mut state, 1);
            assert_eq!(drawn, 1);

            let ranges = state.player.public_draw.ranges(4).to_vec();
            let known: Vec<(u64, usize, usize)> = ranges
                .iter()
                .map(|&(u, lo, hi)| (u64::from(u.0.get()), lo, hi))
                .collect();
            let mut uid_refs = HashMap::new();
            uid_refs.insert(1u64, "card:strike_a".to_owned());
            uid_refs.insert(2u64, "card:strike_b".to_owned());
            uid_refs.insert(3u64, "card:bash".to_owned());
            let view = project_typed(Vec::new(), known, &uid_refs);
            (ranges, view)
        };

        for equip_abacus in [false, true] {
            let (r1, v1) = run_world([1, 3, 2, 4, 5], equip_abacus);
            let (r2, v2) = run_world([2, 1, 3, 4, 5], equip_abacus);
            assert_eq!(r1, vec![(uid(3), 0, 1)], "abacus={equip_abacus}");
            assert_eq!(r2, vec![(uid(3), 0, 1)], "abacus={equip_abacus}");
            assert_eq!(v1.memory.len(), 1, "abacus={equip_abacus}");
            assert_eq!(v2.memory.len(), 1, "abacus={equip_abacus}");
            assert!(v1.relations.is_empty(), "abacus={equip_abacus}");
            assert!(v2.relations.is_empty(), "abacus={equip_abacus}");
            match (&v1.memory[0], &v2.memory[0]) {
                (
                    TypedEntity::KnownDrawPosition(p1),
                    TypedEntity::KnownDrawPosition(p2),
                ) => {
                    assert_eq!(p1.owner_ref, "card:bash");
                    assert_eq!(p2.owner_ref, "card:bash");
                    assert_eq!(p1.min_position, 0);
                    assert_eq!(p2.min_position, 0);
                    assert_eq!(p1.max_position, 1);
                    assert_eq!(p2.max_position, 1);
                    assert_eq!(p1.position, None);
                    assert_eq!(p2.position, None);
                }
                _ => panic!("expected KnownDrawPosition"),
            }
        }
    }

    #[test]
    fn shuffle_clears_public_draw_and_arbitrary_index_removal_keeps_interval_open() {
        let mut store = CardStore::new();
        store.push(mk_card(10, CardId::StrikeIronclad));
        store.push(mk_card(20, CardId::DefendIronclad));
        store.push(mk_card(30, CardId::Bash));
        store.push(mk_card(40, CardId::Anger));
        store.push(mk_card(50, CardId::ShrugItOff));

        // 1. Positional / arbitrary removal via move_card(Draw -> Discard) calls pop_index -> removed().
        // Whether the removed card B happened to sit at internal index 0 or index 2, A stays [0, 1].
        for draw_order in [[20u32, 10, 30, 40, 50], [30, 10, 20, 40, 50]] {
            let mut player = PlayerCombatState::default();
            for id in draw_order {
                player.draw.push(uid(id));
            }
            player.public_draw.placed(uid(10), true, 3);
            player.public_draw.unknown_added(4);
            assert_eq!(player.public_draw.ranges(5), &[(uid(10), 0, 1)]);

            move_card(&mut player, uid(20), PileKind::Draw, PileKind::Discard).unwrap();
            assert_eq!(player.public_draw.ranges(4), &[(uid(10), 0, 1)]);
            let known = vec![(10u64, 0usize, 1usize)];
            let mut uid_refs = HashMap::new();
            uid_refs.insert(10u64, "card:0".to_owned());
            let view = project_typed(Vec::new(), known, &uid_refs);
            match &view.memory[0] {
                TypedEntity::KnownDrawPosition(pos) => assert_eq!(pos.position, None),
                _ => panic!("expected KnownDrawPosition"),
            }
        }

        // 2. Shuffle clears all draw-pile position knowledge.
        let mut player = PlayerCombatState::default();
        for id in [10u32, 20, 30, 40] {
            player.draw.push(uid(id));
        }
        player.public_draw.placed(uid(10), true, 3);
        assert_eq!(player.public_draw.ranges(4), &[(uid(10), 0, 0)]);
        let mut rng = CombatRng::new(99);
        shuffle(&mut player, &store, &mut rng);
        assert!(player.public_draw.ranges(4).is_empty());
    }
}
