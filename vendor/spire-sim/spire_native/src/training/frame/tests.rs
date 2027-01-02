//! Frame encoding, caching, count-folding, and public JSON bridge unit tests.

use super::*;
use crate::sim::engine::StaticMap;
use serde_json::json;

pub(in crate::training) fn vocab() -> Vocabulary {
    fn table(keys: &[&str]) -> HashMap<String, u32, crate::training::SymbolHasher> {
        keys.iter()
            .enumerate()
            .map(|(i, k)| (k.to_string(), i as u32 + 1))
            .collect()
    }
    Vocabulary {
        ids: table(&[
            "kind:player",
            "kind:enemy",
            "kind:card",
            "kind:preview",
            "kind:selection",
            "num:damage",
            "def:CARD.A",
            "kind:map_node",
        ])
        .into_iter()
        .collect(),
        transforms: [("damage".into(), "linear".into())].into_iter().collect(),
        verbs: table(&[
            "PLAY_CARD",
            "FINISH_SELECTION",
            "CANCEL",
            "SELECT_ONE",
            "MOVE_TO_NODE",
        ]),
        sections: table(&[
            "player",
            "enemies",
            "hand",
            "previews",
            "selection",
            "map_nodes",
        ]),
        relations: table(&[
            "target_damage",
            "preview_target",
            "selected",
            "map_origin",
            "map_child",
        ]),
        roles: table(&[
            "source",
            "target",
            "target_preview",
            "map_node",
            "row",
            "col",
        ]),
        moves: table(&["STUNNED"]),
        scene_policy: crate::training::scene::ScenePolicyJson {
            version: 1,
            ..Default::default()
        },
        ..Default::default()
    }
}

pub(in crate::training) fn test_candidate(c: &Value) -> Candidate {
    Candidate {
        verb: c["verb"].as_str().unwrap().into(),
        slot: String::new(),
        source: c["source_refs"][0].as_str().map(str::to_owned),
        target: c["target_refs"][0].as_str().map(str::to_owned),
        previews: c["public_previews"].as_array().cloned(),
        hits: c.get("hits").cloned(),
        consequence: CandidateConsequence::None,
    }
}

pub(in crate::training) fn split(entities: Value, candidates: Value) -> TrainingObservation {
    let mut records = vec![
        json!({"entity_type":"player","ref":"player","act":1,"floor":2})
            .as_object()
            .unwrap()
            .clone(),
    ];
    records.extend(
        entities
            .as_array()
            .unwrap()
            .iter()
            .map(|e| e.as_object().unwrap().clone()),
    );
    TrainingObservation {
        entities: records,
        candidates: Arc::new(
            candidates
                .as_array()
                .unwrap()
                .iter()
                .map(test_candidate)
                .collect(),
        ),
        deck_insert_pos: 1,
        map_insert_pos: 1,
        ..Default::default()
    }
}

#[test]
fn combat_card_skips_legacy_target_preview_entities_and_operands() {
    let v = vocab();
    let a = json!({"target_refs":["a"],"damage":6});
    let b = json!({"target_refs":["b"],"damage":9});
    let mut s = split(
        json!([
            {"entity_type":"enemy","ref":"a"},{"entity_type":"enemy","ref":"b"},
            {"entity_type":"card","zone":"hand","ref":"card:0","target_type":"AnyEnemy","public_previews":[a,b]}
        ]),
        json!([
            {"verb":"PLAY_CARD","source_refs":["card:0"],"target_refs":["b"],"public_previews":[b]},
            {"verb":"PLAY_CARD","source_refs":["card:0"],"target_refs":["a"],"public_previews":[a]}
        ]),
    );
    let out = encode(&s, &v).unwrap();
    assert_eq!(out.rows.offsets.len() - 1, 4);
    assert!(out.edges.is_empty());
    assert_eq!(
        out.operands,
        [
            [0, 1, 0, 3],
            [0, 2, 0, 2],
            [1, 1, 0, 3],
            [1, 2, 0, 1],
        ]
    );
    Arc::make_mut(&mut s.candidates)[0].target = None;
    assert!(encode(&s, &v).is_err());
    Arc::make_mut(&mut s.candidates)[0].verb = "UNKNOWN".into();
    assert!(encode(&s, &v).err().unwrap().contains("UNKNOWN"));
}

#[test]
fn selection_entity_keeps_bounds_controls_and_ordered_edges() {
    let mut v = vocab();
    for field in ["min_total", "max_total", "selected_count"] {
        v.transforms.insert(field.into(), "linear".into());
    }
    v.categories
        .extend(["can_cancel".into(), "can_finish".into()]);
    for (i, name) in [
        "state:min_total:zero",
        "num:max_total",
        "num:selected_count",
        "cat:can_cancel:true",
        "cat:can_finish:true",
        "state:selected_count:zero",
    ]
    .iter()
    .enumerate()
    {
        v.ids.insert((*name).into(), i as u32 + 9);
    }
    let mut s = split(
        json!([
            {"entity_type":"card","zone":"hand","ref":"a"},{"entity_type":"card","zone":"hand","ref":"b"}
        ]),
        json!([
            {"verb":"FINISH_SELECTION","source_refs":[],"target_refs":[]},
            {"verb":"CANCEL","source_refs":[],"target_refs":[]}
        ]),
    );
    s.selection = json!({"min_total":0,"max_total":2,"can_cancel":true,"can_finish":true,"selected_refs":["b","a"],"selected_count":2});
    let out = encode(&s, &v).unwrap();
    assert_eq!(out.sections.last(), Some(&[5, 1]));
    let terms = out
        .rows
        .indices
        .iter()
        .copied()
        .zip(out.rows.weights.iter().copied())
        .skip(out.rows.offsets[3] as usize)
        .collect::<Vec<_>>();
    for term in [(5, 1.), (9, 1.), (10, 2.), (11, 2.), (12, 1.), (13, 1.)] {
        assert!(terms.contains(&term));
    }
    assert_eq!(out.edges, [[3, 2, 3, 0], [3, 1, 3, 1]]);
    assert_eq!(out.operations, [2, 3]);
    s.selection["selected_count"] = json!(0);
    assert!(encode(&s, &v).is_err());
    s.selection["selected_refs"] = json!([]);
    let empty = encode(&s, &v).unwrap();
    assert!(empty.rows.indices.contains(&14));
    assert!(empty.edges.is_empty());
}

#[test]
fn critic_columns_keep_real_levels_sparse_enemy_rows_and_unknown_definitions() {
    let mut v = vocab();
    v.moves.insert("MOVE:TEST.NEXT".into(), 0);
    v.ids.insert("def:ENCOUNTER.FIGHT".into(), 9);
    let mut observed = split(
        json!([{"entity_type":"enemy","ref":"a"}, {"entity_type":"enemy","ref":"b"}]),
        json!([{"verb":"CANCEL","source_refs":[],"target_refs":[]}]),
    );
    observed.future = Arc::new(vec![
        CriticRow::Normal("FIGHT"),
        CriticRow::Elite("UNKNOWN"),
    ]);
    observed.critic = vec![
        CriticRow::Draw {
            card: "A",
            level: 0,
            next_turn: true,
        },
        CriticRow::Draw {
            card: "UNKNOWN",
            level: 2,
            next_turn: true,
        },
        CriticRow::Draw {
            card: "A",
            level: 1,
            next_turn: false,
        },
        CriticRow::Move {
            enemy: 0,
            class: "Test",
            state: "UNKNOWN",
        },
        CriticRow::Move {
            enemy: 1,
            class: "Test",
            state: "NEXT",
        },
    ];
    assert_eq!(
        encode(&observed, &v).unwrap().critic,
        [
            [0, 7, 0, 1],
            [0, 0, 2, 1],
            [0, 7, 1, 0],
            [1, 9, 0, 0],
            [2, 0, 0, 0],
            [3, 1, 0, 0]
        ]
    );
    observed.entities.pop();
    assert!(encode(&observed, &v).err().unwrap().contains("enemy row"));
    observed.critic = vec![CriticRow::EmptyDraw];
    assert_eq!(
        encode(&observed, &v).unwrap().critic,
        [[1, 9, 0, 0], [2, 0, 0, 0], [5, 0, 0, 0]]
    );
    observed.critic.clear();
    assert_eq!(
        encode(&observed, &v).unwrap().critic,
        [[1, 9, 0, 0], [2, 0, 0, 0]]
    );
}

#[test]
fn map_origin_and_legal_coordinates_come_from_the_borrowed_snapshot() {
    use crate::sim::engine::StaticMap;
    use std::sync::Arc;
    use sts2_core::runstate::RoomType;
    let v = vocab();
    let mut s = split(
        json!([]),
        json!([{"verb":"MOVE_TO_NODE","source_refs":["b"],"target_refs":[]}]),
    );
    let map = |unique_id| {
        StaticMap::from_test_nodes(
            unique_id,
            1,
            vec![
                json!({"entity_type":"map_node","ref":"a","current":true,"visited":true,"col":1,"floor":2}),
                json!({"entity_type":"map_node","ref":"b","current":false,"visited":false,"col":4,"floor":3}),
            ]
            .into_iter()
            .map(|e| e.as_object().unwrap().clone())
            .collect(),
            vec![("a".into(), "b".into(), "map_edge".into())],
            None,
            Arc::new(vec![false, true]),
            (1, 0, 0, 0),
        )
    };
    s.map = Some(map(5));
    s.critic = vec![CriticRow::Room {
        action: 0,
        kind: RoomType::Shop,
        event: None,
    }];
    let old = encode(&s, &v).unwrap();
    assert_eq!(old.critic, [[4, 1, 4, 0]]);
    assert_eq!(old.edges, [[0, 1, 4, -1], [1, 2, 5, -1]]);
    assert_eq!(old.operands, [[0, 4, 0, 2], [0, 5, 1, 3], [0, 6, 1, 4]]);
    s.entities.push(
        json!({"entity_type":"enemy","ref":"e"})
            .as_object()
            .unwrap()
            .clone(),
    );
    s.map_insert_pos = 2;
    let moved = encode_after(&s, &v, Some(&old)).unwrap();
    assert!(Arc::ptr_eq(
        old.map.as_ref().unwrap(),
        moved.map.as_ref().unwrap()
    ));
    assert_eq!(moved.edges, [[0, 2, 4, -1], [2, 3, 5, -1]]);
    assert_eq!(moved.operands[0], [0, 4, 0, 3]);
    // The global action operand moved, but its local map row did not.
    assert_eq!(moved.critic, old.critic);
    // Moving to node "b" on the same ActMapTopology reuses StaticMapBase without rebuilding.
    let same_topo_next = Arc::new(StaticMap {
        unique_id: 6,
        topology: Arc::clone(&s.map.as_ref().unwrap().topology),
        current_idx: Some(1),
        visited: vec![true, true],
        summary: None,
        reachable: Arc::new(vec![false, false]),
        macro_summary: (0, 0, 0, 0),
    });
    s.map = Some(same_topo_next);
    let new = encode_after(&s, &v, Some(&moved)).unwrap();
    assert!(Arc::ptr_eq(
        new.map.as_ref().unwrap(),
        moved.map.as_ref().unwrap()
    ));
    assert_eq!(new.edges[0], [0, 3, 4, -1]);
    let span = old.map_span.unwrap();
    assert_eq!(span.version, 5);
    assert_eq!(
        span.first + old.map.as_ref().unwrap().map_index.nodes["b"],
        2
    );
    assert_ne!(new.map_span.unwrap().version, span.version);
    s.critic = vec![CriticRow::Room {
        action: 1,
        kind: RoomType::Event,
        event: None,
    }];
    assert!(encode(&s, &v)
        .err()
        .unwrap()
        .contains("legal public map node"));
}

#[test]
fn deck_recipes_reuse_only_the_same_vocabulary_and_snapshot() {
    let vocabulary = |id| {
        let mut v = vocab();
        v.ids.insert("def:CARD.A".into(), id);
        v.ids.insert("effect:operation:damage".into(), 30);
        v.sections.insert("deck".into(), 20);
        v.sections.insert("effects".into(), 21);
        v.relations.insert("effect".into(), 22);
        v.effects.insert(
            "CARD.A".into(),
            vec![[("operation".into(), "damage".into())].into()],
        );
        v
    };
    let deck = |damage| {
        Arc::new(StaticDeck {
            entities_maps: vec![json!({"entity_type":"card","ref":"d","zone":"deck","content_id":"CARD.A","damage":damage}).as_object().unwrap().clone()],
        })
    };
    let v = vocabulary(40);
    let mut s = split(
        json!([{"entity_type":"card","ref":"h","zone":"hand","damage":9}]),
        json!([{"verb":"PLAY_CARD","source_refs":["h"],"target_refs":[]}]),
    );
    s.deck = Some(deck(7));
    let old = encode(&s, &v).unwrap();
    s.entities[1]["damage"] = json!(14);
    let next = encode_after(&s, &v, Some(&old)).unwrap();
    assert!(Arc::ptr_eq(
        next.deck.as_ref().unwrap(),
        old.deck.as_ref().unwrap()
    ));
    assert_eq!(next.rows.offsets, [0, 1, 4, 6, 7]);
    assert_eq!(next.rows.indices, [1, 3, 40, 6, 3, 6, 30]);
    assert_eq!(next.rows.weights, [1., 1., 1., 7., 1., 14., 1.]);
    assert_eq!(next.edges, [[1, 3, 22, 0]]);
    let changed = encode_after(&s, &vocabulary(45), Some(&next)).unwrap();
    assert_eq!(changed.rows.indices[2], 45);
    s.deck = Some(deck(11));
    let updated = encode_after(&s, &v, Some(&next)).unwrap();
    assert_eq!(updated.rows.weights[3], 11.);
    assert_eq!(old.rows.weights, [1., 1., 1., 7., 1., 9., 1.]);
    assert!(old.deck.as_ref().unwrap().source.upgrade().is_none());
}

#[test]
fn no_candidates_is_not_a_loss() {
    let v = vocab();
    let mut s = split(json!([]), json!([]));
    assert!(encode(&s, &v).is_err());
    s.entities.clear();
    assert!(encode(&s, &v).is_err());
    s.victory = Some(false);
    let out = encode(&s, &v).unwrap();
    assert_eq!(out.outcome, 2);
    assert_eq!(out.count(), 0);
}

#[test]
fn count_folding_merges_identical_unpinned_cards_and_keeps_pinned_cards_separate() {
    let mut v = vocab();
    v.ids.insert("num:count".into(), 30);
    v.ids.insert("effect:operation:damage".into(), 31);
    v.transforms.insert("count".into(), "linear".into());
    v.sections.insert("deck".into(), 20);
    v.sections.insert("effects".into(), 21);
    v.relations.insert("effect".into(), 22);
    v.effects.insert(
        "CARD.A".into(),
        vec![[("operation".into(), "damage".into())].into()],
    );
    v.scene_policy.version = 1;
    v.scene_policy.count_fold_sections = vec![20];

    let mut s = split(
        json!([]),
        json!([{"verb":"SELECT_ONE","source_refs":["d4"],"target_refs":[]}]),
    );
    s.deck = Some(Arc::new(StaticDeck {
        entities_maps: vec![
            json!({"entity_type":"card","ref":"d0","zone":"deck","content_id":"CARD.A","damage":6}).as_object().unwrap().clone(),
            json!({"entity_type":"card","ref":"d1","zone":"deck","content_id":"CARD.A","damage":6}).as_object().unwrap().clone(),
            json!({"entity_type":"card","ref":"d2","zone":"deck","content_id":"CARD.A","damage":9}).as_object().unwrap().clone(),
            json!({"entity_type":"card","ref":"d3","zone":"deck","content_id":"CARD.A","damage":6}).as_object().unwrap().clone(),
            json!({"entity_type":"card","ref":"d4","zone":"deck","content_id":"CARD.A","damage":6}).as_object().unwrap().clone(),
        ],
    }));

    let out = encode(&s, &v).unwrap();
    // Sections: player (1), deck (3: folded d0+d1+d3 count=3, d2 count=1, pinned d4 count=1), effects (3)
    assert_eq!(out.sections, [[1, 1], [20, 3], [21, 3]]);
    // Candidate SELECT_ONE resolves to pinned d4 at row 3
    assert_eq!(out.operands, [[0, 1, 0, 3]]);
    // Verify count feature (id=30) on each of the 3 deck rows: 3.0, 1.0, 1.0
    let count_on_row = |row: usize| -> f32 {
        let a = out.rows.offsets[row] as usize;
        let b = out.rows.offsets[row + 1] as usize;
        let pos = out.rows.indices[a..b].iter().position(|&id| id == 30).unwrap();
        out.rows.weights[a + pos]
    };
    assert_eq!(count_on_row(1), 3.0);
    assert_eq!(count_on_row(2), 1.0);
    assert_eq!(count_on_row(3), 1.0);
    // Verify 3 effect edges (one per emitted deck row, not 5)
    assert_eq!(out.edges, [[1, 4, 22, 0], [2, 5, 22, 0], [3, 6, 22, 0]]);

    // Duplicate ref inside a folded group must still error
    s.deck = Some(Arc::new(StaticDeck {
        entities_maps: vec![
            json!({"entity_type":"card","ref":"d0","zone":"deck","content_id":"CARD.A","damage":6}).as_object().unwrap().clone(),
            json!({"entity_type":"card","ref":"d0","zone":"deck","content_id":"CARD.A","damage":6}).as_object().unwrap().clone(),
            json!({"entity_type":"card","ref":"d4","zone":"deck","content_id":"CARD.A","damage":6}).as_object().unwrap().clone(),
        ],
    }));
    assert!(encode(&s, &v)
        .err()
        .unwrap()
        .contains("Duplicate public reference d0"));
}

#[test]
fn map_summary_keeps_records_aligned_with_row_indices() {
    let mut v = vocab();
    v.ids.insert("kind:map_node".into(), 90);
    v.ids.insert("kind:map_summary".into(), 91);
    v.sections.insert("map_summary".into(), 25);
    v.sections.insert("map_nodes".into(), 26);
    let mut s = split(
        json!([]),
        json!([{"verb":"SELECT_ONE","source_refs":["player"],"target_refs":[]}]),
    );
    s.map = Some(StaticMap::from_test_nodes(
        1,
        1,
        vec![
            json!({"entity_type":"map_node","ref":"m0","row":0,"col":0})
                .as_object()
                .unwrap()
                .clone(),
        ],
        Vec::new(),
        Some(
            json!({"entity_type":"map_summary","ref":"map_summary"})
                .as_object()
                .unwrap()
                .clone(),
        ),
        Arc::new(vec![true]),
        (0, 0, 0, 0),
    ));
    let out = encode(&s, &v).unwrap();
    // player (row 0), map_nodes (row 1), map_summary (row 2)
    assert_eq!(out.count(), 3);
    assert!(out.sections.iter().any(|&[sec, cnt]| sec == 25 && cnt == 1));
}

#[test]
fn room_transition_reuses_act_map_topology_and_matches_fresh_encoding_byte_for_byte() {
    use crate::sim::engine::{NativeTrainingEngine, TrainingStep};

    let mut v = vocab();
    for (idx, key) in [
        (70, "cat:current:false"),
        (71, "cat:current:true"),
        (72, "cat:visited:false"),
        (73, "cat:visited:true"),
        (74, "cat:quest_marker:false"),
        (75, "cat:quest_marker:true"),
        (76, "cat:room_type:?"),
        (77, "kind:map_summary"),
        (78, "num:floor"),
        (79, "state:floor:zero"),
        (80, "num:col"),
        (81, "state:col:zero"),
        (82, "num:floors_to_boss"),
        (83, "state:floors_to_boss:zero"),
    ] {
        v.ids.insert(key.into(), idx);
    }
    for cat in ["current", "visited", "quest_marker", "room_type"] {
        v.categories.insert(cat.into());
    }
    for num in ["floor", "col", "floors_to_boss"] {
        v.transforms.insert(num.into(), "linear".into());
    }
    v.sections.insert("map_summary".into(), 25);

    let mut engine = NativeTrainingEngine::new(false);
    engine.reset_training("SILENT", "GRP-97730-3-2", 0).unwrap();

    // Capture a real Act 1 map topology and simulate moving across 3 consecutive rooms.
    let run_base = engine.current.as_ref().unwrap().game.run_state.clone();
    let boss_id = run_base.generated_rooms[0].boss_id;
    v.ids.insert(format!("def:ENCOUNTER.{boss_id}"), 84);
    if let Some(second) = run_base.generated_rooms[0].second_boss_id {
        v.ids.insert(format!("def:ENCOUNTER.{second}"), 85);
    }
    let act_map = run_base.current_act_map.as_ref().unwrap().clone();
    let start_id = act_map.start.unwrap();
    let first_hop_id = act_map.points[usize::from(start_id)].children[0];
    let second_hop_id = act_map.points[usize::from(first_hop_id)].children[0];
    let c0 = act_map.points[usize::from(start_id)].coord;
    let c1 = act_map.points[usize::from(first_hop_id)].coord;
    let c2 = act_map.points[usize::from(second_hop_id)].coord;

    let make_obs =
        |eng: &mut NativeTrainingEngine, coord, visited: Vec<sts2_core::map::MapCoord>| {
            let game = &mut eng.current.as_mut().unwrap().game;
            game.run_state.visited_map_coords = visited;
            game.run_state.current_room = Some(sts2_core::runstate::Room::at(
                coord,
                sts2_core::map::MapPointType::Monster,
                sts2_core::runstate::RoomType::Monster,
            ));
            let versions = eng.current.as_ref().unwrap().training_versions(false);
            let TrainingStep::Observed(obs) = eng
                .training_observation(crate::sim::campaign::training::StepProgress::default())
                .unwrap()
            else {
                let topo = crate::sim::engine::ActMapTopology::build(
                    &eng.current.as_ref().unwrap().game.run_state,
                );
                let mut s = split(
                    json!([]),
                    json!([{"verb":"CANCEL","source_refs":[],"target_refs":[]}]),
                );
                s.map = Some(Arc::new(StaticMap {
                    unique_id: versions.map,
                    topology: topo,
                    current_idx: None,
                    visited: Vec::new(),
                    summary: None,
                    reachable: Arc::new(Vec::new()),
                    macro_summary: (0, 0, 0, 0),
                }));
                return (versions.map_topology, s);
            };
            (versions.map_topology, obs)
        };

    // Helper: materialize full node JSON with live current/visited and encode from scratch.
    let encode_materialized_fresh = |sm: &StaticMap| -> Rows {
        let mut rows = Rows::default();
        for (u, base_node) in sm.base_entities().iter().enumerate() {
            let mut node = base_node.clone();
            node.insert("current".into(), Value::from(sm.current_idx == Some(u)));
            node.insert("visited".into(), Value::from(sm.visited[u]));
            rows.entity(&v, &node).unwrap();
        }
        rows
    };

    // Step through rooms c0 -> c1 -> c2 using the engine's SectionCache + ActMapTopology cache.
    let (topo_v0, obs0) = make_obs(&mut engine, c0, vec![c0]);
    let sm0 = obs0.map.as_ref().unwrap().clone();
    let mut s0 = split(
        json!([]),
        json!([{"verb":"CANCEL","source_refs":[],"target_refs":[]}]),
    );
    s0.map = Some(sm0.clone());
    let f0 = encode(&s0, &v).unwrap();

    let (topo_v1, obs1) = make_obs(&mut engine, c1, vec![c0, c1]);
    let sm1 = obs1.map.as_ref().unwrap().clone();
    assert_eq!(
        topo_v0, topo_v1,
        "same Act room transition must preserve map_topology version"
    );
    assert!(
        Arc::ptr_eq(&sm0.topology, &sm1.topology),
        "same Act room transition must reuse cached ActMapTopology without rebuilding DP"
    );
    let mut s1 = split(
        json!([]),
        json!([{"verb":"CANCEL","source_refs":[],"target_refs":[]}]),
    );
    s1.map = Some(sm1.clone());
    let f1 = encode_after(&s1, &v, Some(&f0)).unwrap();
    assert!(
        Arc::ptr_eq(f0.map.as_ref().unwrap(), f1.map.as_ref().unwrap()),
        "same Act room transition must reuse StaticMapBase"
    );

    let (topo_v2, obs2) = make_obs(&mut engine, c2, vec![c0, c1, c2]);
    let sm2 = obs2.map.as_ref().unwrap().clone();
    assert_eq!(topo_v0, topo_v2);
    assert!(Arc::ptr_eq(&sm0.topology, &sm2.topology));
    let mut s2 = split(
        json!([]),
        json!([{"verb":"CANCEL","source_refs":[],"target_refs":[]}]),
    );
    s2.map = Some(sm2.clone());
    let f2 = encode_after(&s2, &v, Some(&f1)).unwrap();
    assert!(Arc::ptr_eq(
        f0.map.as_ref().unwrap(),
        f2.map.as_ref().unwrap()
    ));

    // Verify byte-for-byte equivalence against fresh materialized encoding on every step.
    for (sm, frame) in [(&sm0, &f0), (&sm1, &f1), (&sm2, &f2)] {
        let expected_map_rows = encode_materialized_fresh(sm);
        let span = frame.map_span.unwrap();
        let first = span.first as usize;
        let count = span.count as usize;
        let idx_lo = frame.rows.offsets[first] as usize;
        let idx_hi = frame.rows.offsets[first + count] as usize;
        let actual_offsets: Vec<u32> = frame.rows.offsets[first..=first + count]
            .iter()
            .map(|&o| o - frame.rows.offsets[first])
            .collect();
        assert_eq!(actual_offsets, expected_map_rows.offsets);
        assert_eq!(
            &frame.rows.indices[idx_lo..idx_hi],
            expected_map_rows.indices.as_slice()
        );
        assert_eq!(
            &frame.rows.weights[idx_lo..idx_hi],
            expected_map_rows.weights.as_slice()
        );
    }
}

#[test]
fn pile_folding_distinguishes_dynamic_generic_var_cards() {
    use crate::sim::campaign::cards_public::{CardInstance, LiveCard};
    use crate::sim::public_cards::TypedCombatCard;

    let mut v = vocab();
    for (idx, key) in [
        (30, "num:count"),
        (31, "def:CARD.SHOW_OFF"),
        (32, "def:CARD.DOWSING"),
        (33, "def:POWER.AIM_POWER"),
        (34, "def:CARD.ABUNDANCE"),
        (35, "num:stats.AimPower"),
        (36, "state:stats.AimPower:zero"),
        (37, "num:stats.Rooms"),
        (38, "state:stats.Rooms:zero"),
        (39, "num:effect.amount"),
        (40, "state:effect.amount:zero"),
        (41, "state:effect.amount:unknown"),
        (42, "effect:operation:apply_power"),
        (43, "effect:operation:transform_card"),
        (44, "num:cost"),
        (45, "state:cost:zero"),
        (46, "num:upgrade_level"),
        (47, "state:upgrade_level:zero"),
        (48, "cat:zone:draw_pile"),
        (49, "cat:retain:false"),
        (50, "cat:exhaust_on_next_play:false"),
        (51, "kind:pile_summary"),
        (52, "cat:complete:true"),
        (53, "cat:order_known:false"),
    ] {
        v.ids.insert(key.into(), idx);
    }
    for cat in [
        "zone",
        "retain",
        "exhaust_on_next_play",
        "complete",
        "order_known",
    ] {
        v.categories.insert(cat.into());
    }
    for field in [
        "count",
        "cost",
        "upgrade_level",
        "stats.AimPower",
        "stats.Rooms",
        "effect.amount",
    ] {
        v.transforms.insert(field.into(), "linear".into());
    }
    v.sections.insert("draw_pile".into(), 20);
    v.sections.insert("effects".into(), 21);
    v.sections.insert("piles".into(), 23);
    v.relations.insert("effect".into(), 22);
    v.effects.insert(
        "CARD.SHOW_OFF".into(),
        vec![[
            ("operation".into(), "apply_power".into()),
            ("object".into(), "POWER.AIM_POWER".into()),
            ("parameter".into(), "AimPower".into()),
        ]
        .into()],
    );
    v.effects.insert(
        "CARD.DOWSING".into(),
        vec![[
            ("operation".into(), "transform_card".into()),
            ("object".into(), "CARD.ABUNDANCE".into()),
            ("parameter".into(), "Rooms".into()),
        ]
        .into()],
    );
    v.scene_policy.version = 1;
    v.scene_policy.count_fold_sections = vec![20];

    let mk = |uid: u64, reference: &str, id: &str, generic: i32| TypedCombatCard {
        uid,
        reference: reference.into(),
        zone: "draw_pile",
        position: None,
        instance: CardInstance {
            id: id.into(),
            level: 0,
            generic_var: Some(generic),
            ..Default::default()
        },
        live: LiveCard {
            cost: 1,
            ..Default::default()
        },
        previews: None,
        target_type: "Self",
    };

    let mut s = split(
        json!([]),
        json!([{"verb":"SELECT_ONE","source_refs":["player"],"target_refs":[]}]),
    );
    s.combat_piles.cards = vec![
        mk(1, "card:0", "CARD.SHOW_OFF", 0),
        mk(2, "card:1", "CARD.SHOW_OFF", 0),
        mk(3, "card:2", "CARD.SHOW_OFF", 2),
        mk(4, "card:3", "CARD.DOWSING", 0),
        mk(5, "card:4", "CARD.DOWSING", 2),
    ];
    s.combat_piles.summaries = vec![("draw_pile", 5, false)];

    let out = encode(&s, &v).unwrap();
    // Two SHOW_OFF(0) merge to 1 group (count=2); SHOW_OFF(2), DOWSING(0), DOWSING(2) stay distinct -> 4 draw_pile rows
    assert_eq!(out.sections, [[20, 4], [23, 1], [1, 1], [21, 4]]);
    let count_on_row = |row: usize| -> f32 {
        let a = out.rows.offsets[row] as usize;
        let b = out.rows.offsets[row + 1] as usize;
        let pos = out.rows.indices[a..b].iter().position(|&id| id == 30).unwrap();
        out.rows.weights[a + pos]
    };
    assert_eq!(count_on_row(0), 2.0);
    assert_eq!(count_on_row(1), 1.0);
    assert_eq!(count_on_row(2), 1.0);
    assert_eq!(count_on_row(3), 1.0);
}

#[test]
fn encode_public_json_emits_combat_section_effects_and_rejects_bad_refs() {
    let mut v = vocab();
    v.ids.insert("kind:combat".into(), 50);
    v.ids.insert("kind:effect".into(), 51);
    v.ids.insert("effect:kind:deal_damage".into(), 52);
    v.ids.insert("num:effect.amount".into(), 53);
    v.ids.insert("num:count".into(), 54);
    v.ids.insert("num:floor".into(), 55);
    v.ids.insert("num:col".into(), 56);
    v.ids.insert("num:stats.Damage".into(), 57);
    v.transforms.insert("effect.amount".into(), "linear".into());
    v.transforms.insert("count".into(), "linear".into());
    v.transforms.insert("floor".into(), "linear".into());
    v.transforms.insert("col".into(), "linear".into());
    v.transforms.insert("stats.Damage".into(), "linear".into());
    v.sections.insert("combat".into(), 20);
    v.sections.insert("draw_pile".into(), 21);
    v.sections.insert("deck".into(), 22);
    v.sections.insert("effects".into(), 23);
    v.relations.insert("effect".into(), 20);
    v.verbs.insert("END_TURN".into(), 20);
    v.effects.insert(
        "CARD.A".into(),
        vec![[
            ("kind".into(), "deal_damage".into()),
            ("parameter".into(), "Damage".into()),
        ]
        .into()],
    );
    v.scene_policy.combat_section = 20;
    v.scene_policy.map_nodes_section = *v.sections.get("map_nodes").unwrap();
    v.scene_policy.combat_hidden_sections = vec![*v.sections.get("map_nodes").unwrap(), 22];
    v.scene_policy.count_fold_sections = vec![21, 22];
    v.scene_policy.leaf_fold_kinds = vec![20];

    let payload = json!({
        "in_combat": true,
        "terminal": false,
        "victory": null,
        "entities": [
            {"ref": "player", "entity_type": "player", "act": 1, "floor": 2, "hp": 70, "max_hp": 80},
            {"ref": "enemy:0", "entity_type": "enemy"},
            {"ref": "hand:0", "entity_type": "card", "content_id": "CARD.A", "zone": "hand", "target_type": "AnyEnemy", "stats": {"Damage": 6}},
            {"ref": "draw:0", "entity_type": "card", "content_id": "CARD.A", "zone": "draw_pile", "stats": {"Damage": 6}},
            {"ref": "draw:1", "entity_type": "card", "content_id": "CARD.A", "zone": "draw_pile", "stats": {"Damage": 6}},
        ],
        "deck": [
            {"ref": "deck:0", "entity_type": "card", "content_id": "CARD.A", "zone": "deck", "stats": {"Damage": 6}},
        ],
        "map": {
            "entities": [
                {"ref": "map:1:2", "entity_type": "map_node", "floor": 2, "col": 1},
            ],
            "relations": [["player", "map:1:2", "map_origin"]],
        },
        "relations": [],
        "candidates": [
            {"index": 0, "kind": "PLAY_CARD", "source_ref": "hand:0", "target_ref": "enemy:0"},
            {"index": 1, "kind": "END_TURN"},
        ],
    });
    let frame = encode_public_json(&payload.to_string(), &v).unwrap();
    assert!(frame.in_combat);
    assert!(frame.sections.iter().any(|&[sec, n]| sec == 20 && n == 1));
    assert!(frame.sections.iter().any(|&[sec, n]| sec == 23 && n > 0));
    // Two identical draw_pile cards folded into 1 row
    assert!(frame.sections.iter().any(|&[sec, n]| sec == 21 && n == 1));

    // The grouped draw pile has its own position, while deck and map are hidden.
    let layout = crate::training::scene::Layout::new(&frame, &v.scene_policy(), 0);
    let mut first = 0;
    for &[section, count] in &frame.sections {
        if section == 21 {
            assert!(layout.positions[first] >= 0);
        } else if section == 22 || section == v.sections["map_nodes"] {
            assert_eq!(layout.positions[first], -1);
        }
        first += count as usize;
    }

    // Missing target for AnyEnemy PLAY_CARD must error
    let mut missing_target = payload.clone();
    missing_target["candidates"][0] =
        json!({"index": 0, "kind": "PLAY_CARD", "source_ref": "hand:0"});
    assert!(encode_public_json(&missing_target.to_string(), &v).is_err());

    // Dangling target_ref must error
    let mut bad_target = payload.clone();
    bad_target["candidates"][0] = json!({"index": 0, "kind": "PLAY_CARD", "source_ref": "hand:0", "target_ref": "enemy:99"});
    assert!(encode_public_json(&bad_target.to_string(), &v).is_err());

    // Dangling source_ref must error
    let mut bad_source = payload.clone();
    bad_source["candidates"][0] = json!({"index": 0, "kind": "PLAY_CARD", "source_ref": "hand:99", "target_ref": "enemy:0"});
    assert!(encode_public_json(&bad_source.to_string(), &v).is_err());

    // Stale lowercase verb alias must error
    let mut stale_verb = payload.clone();
    stale_verb["candidates"][0] = json!({"index": 0, "kind": "play_card", "source_ref": "hand:0", "target_ref": "enemy:0"});
    assert!(encode_public_json(&stale_verb.to_string(), &v).is_err());

    // Stale card_ref alias without source_ref must error
    let mut stale_ref = payload.clone();
    stale_ref["candidates"][0] =
        json!({"index": 0, "kind": "PLAY_CARD", "card_ref": "hand:0", "target_ref": "enemy:0"});
    assert!(encode_public_json(&stale_ref.to_string(), &v).is_err());
}
