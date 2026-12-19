use super::*;
use crate::sim::engine::{automatic, TrainingObservation};
use crate::training::frame::tests::{split, test_candidate, vocab};
use serde_json::json;

fn decision(branch: bool) -> TrainingObservation {
    let mut candidates = vec![json!({"verb":"FINISH_SELECTION","source_refs":[],"target_refs":[]})];
    if branch {
        candidates.push(json!({"verb":"CANCEL","source_refs":[],"target_refs":[]}));
    }
    split(json!([]), json!(candidates))
}

fn terminal(victory: bool) -> TrainingObservation {
    let mut s = split(json!([]), json!([]));
    s.victory = Some(victory);
    s
}

fn boundary(s: TrainingObservation) -> TrainingStep {
    if s.victory.is_none() && automatic(&s.candidates) {
        TrainingStep::Forced(ForcedStep {
            progress: s.progress,
            act: s.entities[0]["act"].as_u64().unwrap() as u32,
            floor: s.entities[0]["floor"].as_u64().unwrap() as u32,
            in_combat: s.in_combat,
            map_version: s.map.as_ref().map(|map| map.unique_id),
            candidates: s.candidates,
            enemies: s.enemies,
            events: s.events,
        })
    } else {
        TrainingStep::Observed(s)
    }
}

#[test]
fn forced_opening_has_no_predecessor_or_chunk_boundary() {
    let mut chain = Settlement::new(None, None, 0);
    let mut calls = 0;
    let f = chain
        .run(&vocab(), None, |route| {
            assert_eq!(route, (calls > 0).then_some(0));
            calls += 1;
            let mut s = decision(calls == 100);
            if calls == 36 {
                s.progress.travel_act = Some(1);
                s.progress.battles = 1;
            }
            if calls == 36 || calls == 100 {
                s.events = vec![json!({"type":"candidate_executed", "number":calls})];
            }
            if calls < 100 {
                // No training vocabulary entry for this intermediate entity.
                s.entities.push(
                    json!({"entity_type":"tool","ref":"t"})
                        .as_object()
                        .unwrap()
                        .clone(),
                );
            }
            Ok(boundary(s))
        })
        .unwrap();
    let mut view = chain.publish(f, &NativeTrainingEngine::new(false));
    assert_eq!((view.native_steps, view.forced_steps), (99, 99));
    assert_eq!(
        (view.floors, view.bosses, view.battles),
        ([1, 0, 0], [0; 3], 1)
    );
    assert_eq!(view.columns[5].bytes, 8);
    let commands = unsafe { &(*view.owner).commands };
    assert!(
        unsafe { training_evidence_bytes(&view) }
            >= commands.len() * std::mem::size_of::<ForcedCommand>()
    );
    let events = unsafe { &(*view.owner).events };
    assert_eq!(events.len(), 2);
    assert_eq!((events[0].0, events[1].0), (35, 99));
    assert_eq!(events[1].1["number"], 100);
    assert_eq!(commands.as_slice(), &[[0, 2, 1, 2, 0]; 99]);
    assert_eq!((view.columns[8].bytes, view.columns[9].bytes), (0, 0));
    unsafe { training_drop_frame(&mut view) }
}

#[test]
fn sampled_last_action_keeps_cross_act_progress_and_terminal() {
    let mut chain = Settlement::new(None, None, 0);
    let mut issued = Vec::new();
    let frame = chain
        .run(&vocab(), Some(1), |route| {
            issued.push(route.unwrap());
            if issued.len() == 5 {
                let mut s = terminal(true);
                s.progress.boss_act = Some(2);
                return Ok(boundary(s));
            }
            let mut s = decision(false);
            let act = if issued.len() < 3 { 1 } else { 2 };
            s.entities[0]["act"] = json!(act);
            s.entities[0]["floor"] = json!(issued.len());
            s.progress.travel_act = Some(act);
            s.progress.battles = u32::from(issued.len() % 2 == 0);
            s.progress.boss_act = (issued.len() == 2).then_some(1);
            Ok(boundary(s))
        })
        .unwrap();
    assert_eq!(issued, [1, 0, 0, 0, 0]);
    assert_eq!(frame.outcome, 1);
    assert_eq!(chain.progress.floors, [2, 2, 0]);
    assert_eq!(chain.progress.bosses, [1, 1, 0]);
    assert_eq!(chain.progress.battles, 2);
    assert_eq!((chain.native_steps, chain.commands.len()), (5, 4));
}

#[test]
fn both_a10_bosses_count_only_on_their_own_wins() {
    for victory in [false, true] {
        let mut chain = Settlement::new(None, None, 0);
        let mut commands = 0;
        let frame = chain
            .run(&vocab(), Some(1), |_| {
                commands += 1;
                let mut s = if commands == 4 {
                    terminal(victory)
                } else {
                    decision(false)
                };
                s.entities[0]["act"] = json!(3);
                s.entities[0]["floor"] = json!(if commands < 3 { 15 } else { 16 });
                match commands {
                    1 => s.progress.boss_act = Some(3),
                    2 => {} // Leaving the rewards screen.
                    3 => {
                        s.progress.travel_act = Some(3);
                        s.progress.battles = 1;
                        s.in_combat = true;
                    }
                    4 if victory => s.progress.boss_act = Some(3),
                    _ => {}
                }
                Ok(boundary(s))
            })
            .unwrap();
        let mut view = chain.publish(frame, &NativeTrainingEngine::new(false));
        assert_eq!(view.outcome, if victory { 1 } else { 2 });
        assert_eq!(view.floors, [0, 0, 1]);
        assert_eq!(view.bosses, [0, 0, if victory { 2 } else { 1 }]);
        assert_eq!(
            (view.battles, view.native_steps, view.forced_steps),
            (1, 4, 3)
        );
        unsafe { training_drop_frame(&mut view) }
    }
}

fn selection(picked: bool) -> TrainingObservation {
    let mut s = decision(false);
    s.selection = json!({
        "min_total":1, "max_total":1, "can_cancel":false, "can_finish":true,
        "selected_count":u32::from(picked), "selected_refs":if picked {vec!["a"]} else {vec![]}
    });
    s.entities.push(
        json!({"entity_type":"card","zone":"hand","ref":"a"})
            .as_object()
            .unwrap()
            .clone(),
    );
    if !picked {
        Arc::make_mut(&mut s.candidates).push(test_candidate(
            &json!({"verb":"SELECT_ONE","source_refs":["a"],"target_refs":[]}),
        ));
    }
    s
}

#[test]
fn multiple_candidates_are_always_policy_steps() {
    let mut chain = Settlement::new(None, None, 0);
    let frame = chain
        .run(&vocab(), None, |route| {
            assert_eq!(route, None);
            Ok(boundary(selection(false)))
        })
        .unwrap();
    assert_eq!(frame.operations, [2, 4]);
    assert_eq!((chain.native_steps, chain.commands.len()), (0, 0));
}

#[test]
fn mandatory_singleton_and_finish_are_two_forced_commands() {
    let mut chain = Settlement::new(None, None, 0);
    let mut issued = Vec::new();
    let frame = chain
        .run(&vocab(), None, |route| {
            issued.push(route);
            Ok(boundary(match issued.len() {
                1 => {
                    let mut s = selection(false);
                    s.selection["can_finish"] = json!(false);
                    Arc::make_mut(&mut s.candidates).remove(0);
                    s
                }
                2 => selection(true),
                _ => terminal(false),
            }))
        })
        .unwrap();
    assert_eq!(issued, [None, Some(0), Some(0)]);
    assert_eq!(
        (chain.native_steps, chain.commands.len(), frame.outcome),
        (2, 2, 2)
    );
    assert_eq!(chain.commands, [[0, 4, 1, 2, 0], [0, 2, 1, 2, 0]]);
}

#[test]
fn optional_cancelable_and_ordered_choices_stop_but_forced_empty_finishes() {
    let mut s = selection(false);
    s.selection["can_cancel"] = json!(true);
    assert!(!automatic(&s.candidates));
    s.selection["can_cancel"] = json!(false);
    s.selection["min_total"] = json!(0);
    assert!(!automatic(&s.candidates));
    s.selection["min_total"] = json!(2);
    s.selection["max_total"] = json!(2);
    Arc::make_mut(&mut s.candidates).push(test_candidate(
        &json!({"verb":"SELECT_ONE","source_refs":["b"]}),
    ));
    assert!(!automatic(&s.candidates));
    Arc::make_mut(&mut s.candidates).truncate(1);
    s.selection["min_total"] = json!(0);
    assert!(automatic(&s.candidates));
    assert!(!automatic(&decision(true).candidates));
}

#[test]
fn consecutive_selections_publish_their_own_observation_and_probability() {
    use crate::training::trajectory::{training_trajectory_logps, Trajectory};

    let mut v = vocab();
    v.transforms
        .insert("selected_count".into(), "linear".into());
    v.ids.insert("state:selected_count:zero".into(), 9);
    v.ids.insert("num:selected_count".into(), 10);
    let engine = NativeTrainingEngine::new(false);
    let mut initial = selection(false);
    initial.selection["max_total"] = json!(2);
    initial.entities.push(
        json!({"entity_type":"card","zone":"hand","ref":"b"})
            .as_object()
            .unwrap()
            .clone(),
    );
    Arc::make_mut(&mut initial.candidates).push(test_candidate(
        &json!({"verb":"SELECT_ONE","source_refs":["b"],"target_refs":[]}),
    ));
    let before = crate::training::frame::encode(&initial, &v).unwrap();
    let mut start = Settlement::new(None, None, 0).publish(before, &engine);
    initial.selection["selected_count"] = json!(1);
    initial.selection["selected_refs"] = json!(["b"]);
    Arc::make_mut(&mut initial.candidates).pop();
    let mut next = Settlement::new(Some(unsafe { &*start.owner }), None, 0);
    let mut once = Some(initial);
    let frame = next
        .run(&v, Some(2), |_| Ok(boundary(once.take().unwrap())))
        .unwrap();
    assert_eq!(frame.operations, [2, 4]);
    assert_eq!(frame.operands, [[1, 1, 0, 1]]);
    assert_eq!(frame.edges, [[3, 2, 3, 0]]);
    let middle = next.publish(frame, &engine);
    let after = unsafe { &*middle.owner };
    assert_eq!(after.pairs, [[0, 0]]);
    assert_eq!(after.observed.before, [[3, 2, 0]]);
    assert_eq!(after.observed.after, [[3, 2, 0]]);
    assert_eq!((middle.native_steps, middle.forced_steps), (1, 0));
    let mut end = Settlement::new(Some(after), None, 0);
    let frame = end
        .run(&v, Some(0), |_| Ok(boundary(terminal(false))))
        .unwrap();
    let last = end.publish(frame, &engine);

    let mut path = Trajectory::default();
    unsafe {
        path.push(&start, 2, Arc::from_raw(middle.owner), -0.25);
        assert!(!path.accepts(&start, 0.));
        assert!(!path.accepts(&middle, f64::NAN));
        assert!(path.accepts(&middle, -0.5));
        path.push(&middle, 0, Arc::from_raw(last.owner), -0.5);
        training_drop_frame(&mut start);
        let mut out = [0.; 2];
        assert!(training_trajectory_logps(
            &path,
            out.as_mut_ptr(),
            2,
            [2, 0].as_ptr()
        ));
        assert_eq!(out, [-0.25, -0.5]);
        assert!(!training_trajectory_logps(
            &path,
            out.as_mut_ptr(),
            2,
            [2, 1].as_ptr()
        ));
        assert!(!training_trajectory_logps(
            &path,
            out.as_mut_ptr(),
            1,
            [2].as_ptr()
        ));
    }
}

#[test]
fn continuity_starts_at_latest_decision_and_respects_visibility_gaps() {
    let mut latest = Published {
        observed: Observed::default(),
        retained: Default::default(),
        _charge: None,
        frame: Frame::default(),
        commands: Vec::new(),
        events: Vec::new(),
        episode: "test".into(),
        version: 1,
        pairs: vec![[7, 1], [1, 3], [5, 9]],
        removed: vec![4],
    };
    latest.frame.stable = [
        (StableKey::Player, 1),
        (
            StableKey::Enemy {
                encounter: 1,
                uid: 6,
            },
            3,
        ),
        (
            StableKey::Enemy {
                encounter: 1,
                uid: 8,
            },
            9,
        ),
    ]
    .into();
    let mut chain = Settlement::new(Some(&latest), None, 0);
    let mut first = true;
    let f = chain
        .run(&vocab(), Some(0), |_| {
            let mut s = decision(!first);
            s.enemies.encounter = 1;
            if first {
                s.enemies.removed = vec![6];
                first = false;
            } else {
                s.enemies.active = vec![8];
                s.entities.push(
                    json!({"entity_type":"enemy","known":true,"position":0,"ref":"enemy"})
                        .as_object()
                        .unwrap()
                        .clone(),
                );
            }
            Ok(boundary(s))
        })
        .unwrap();
    assert!(f.stable.contains_key(&StableKey::Enemy {
        encounter: 1,
        uid: 8
    }));
    let mut view = chain.publish(f, &NativeTrainingEngine::new(false));
    let publication = unsafe { &*view.owner };
    assert_eq!(publication.pairs, [[1, 0]]);
    assert_eq!(publication.removed, [3]);
    unsafe { training_drop_frame(&mut view) }
}

#[test]
fn forced_evidence_matches_full_frames_through_reordering_gaps_and_uid_reuse() {
    use crate::training::frame::encode;

    let v = vocab();
    let enemies = |encounter, active: &[u32], removed: &[u32], branch| {
        let mut s = decision(branch);
        s.enemies.encounter = encounter;
        s.enemies.active = active.to_vec();
        s.enemies.removed = removed.to_vec();
        for position in 0..active.len() {
            s.entities.push(
                json!({"entity_type":"enemy","known":true,"position":position,
                    "ref":format!("creature:{position}")})
                .as_object()
                .unwrap()
                .clone(),
            );
        }
        s
    };
    let root = encode(&enemies(1, &[5, 6, 7, 8], &[], true), &v).unwrap();
    let mut view = Settlement::new(None, None, 0).publish(root, &NativeTrainingEngine::new(false));
    let before = unsafe { &*view.owner };
    let mut compact = Proof::from_before(before);
    let mut complete = Proof::from_before(before);
    for s in [
        enemies(1, &[8, 5], &[6], false),
        // 7 went out of view before its removal. 6 cannot reappear.
        enemies(1, &[5, 6, 8], &[7], false),
        // Neither the new 5 nor the removal of the new 8 concerns the root.
        enemies(2, &[5], &[8], false),
    ] {
        complete.observe(&encode(&s, &v).unwrap());
        let TrainingStep::Forced(step) = boundary(s) else {
            unreachable!()
        };
        compact.observe_forced(&step);
        assert_eq!(compact.visible, complete.visible);
        assert_eq!(compact.removed, complete.removed);
    }
    assert_eq!(compact.visible, [(StableKey::Player, 0)]);
    assert_eq!(compact.removed, [2]);
    unsafe { training_drop_frame(&mut view) }
}

#[test]
fn cancellation_timeout_and_untrusted_boundaries_do_not_publish() {
    let cancel = AtomicBool::new(false);
    let mut chain = Settlement::new(None, Some(&cancel), 0);
    let mut calls = 0;
    let result = chain.run(&vocab(), Some(1), |_| {
        calls += 1;
        if calls == 68 {
            std::thread::scope(|scope| {
                scope.spawn(|| cancel.store(true, Ordering::Release));
            });
        }
        Ok(boundary(decision(false)))
    });
    assert!(result.err().unwrap().contains("cancelled"));
    assert_eq!(chain.native_steps, 68);
    let mut chain = Settlement::new(None, None, 1);
    chain.started -= Duration::from_secs(1);
    assert!(chain
        .run(&vocab(), None, |_| unreachable!())
        .err()
        .unwrap()
        .contains("timed out"));
    let mut invalid = terminal(true);
    invalid.victory = None;
    for s in [invalid, split(json!([]), json!([]))] {
        let mut once = Some(s);
        assert!(Settlement::new(None, None, 0)
            .run(&vocab(), None, |_| Ok(boundary(once.take().unwrap())))
            .is_err());
    }
}

#[test]
fn foreign_stale_out_of_range_and_cancelled_commands_leave_gate_intact() {
    let v = vocab();
    let mut handle = SimHandle {
        engine: NativeTrainingEngine::new(false),
        last_json: Default::default(),
    };
    handle
        .engine
        .reset_training("SILENT", "GRP-97730-3-2", 0)
        .unwrap();
    let active = handle.engine.episode_id.clone();
    let revision = handle.engine.version;
    let frame = crate::training::frame::encode(&decision(true), &v).unwrap();
    let mut before = Settlement::new(None, None, 0).publish(frame, &handle.engine);
    for (episode, version, route, cancelled) in [
        ("other", revision, 0, false),
        (active.as_str(), revision + 1, 0, false),
        (active.as_str(), revision, 2, false),
        (active.as_str(), revision, 0, true),
    ] {
        handle.engine.episode_id = episode.into();
        handle.engine.version = version;
        let mut out = std::mem::MaybeUninit::uninit();
        assert!(!unsafe {
            training_advance(
                &mut handle,
                &v,
                &before,
                route,
                &AtomicBool::new(cancelled),
                0,
                out.as_mut_ptr(),
            )
        });
        assert_eq!(handle.engine.episode_id, episode);
        assert_eq!(handle.engine.version, version);
    }
    // The original action is still executable after all four rejections.
    let next = handle.engine.step_training(0).unwrap();
    assert_eq!(handle.engine.version, revision + 1);
    match next {
        TrainingStep::Observed(next) => {
            assert!(!next.candidates.is_empty());
            assert!(next.critic.is_empty() && next.future.is_empty());
        }
        TrainingStep::Forced(next) => assert_eq!(next.candidates.len(), 1),
    }
    // An unsuccessful reset must retire the gate even before a new revision.
    assert!(handle
        .engine
        .reset_training("SILENT", "invalid", 11)
        .is_err());
    assert!(handle.engine.step_training(0).is_err());
    unsafe { training_drop_frame(&mut before) }
}

#[test]
fn frame_budget_follows_last_published_owner() {
    use crate::training::pool::{
        training_pool_close, training_pool_live_bytes, training_pool_new, training_pool_peak_bytes,
    };
    let engine = NativeTrainingEngine::new(false);
    let publish = || {
        let mut frame = Frame::default();
        frame.rows.indices.reserve(2048);
        frame.stable.reserve(256);
        let mut chain = Settlement::new(None, None, 0);
        chain.commands = vec![[0; 5]; 128];
        chain.publish(frame, &engine)
    };
    let mut view = publish();
    unsafe {
        let bytes = (*view.owner).retained_bytes();
        assert!(bytes >= 2048 * 4 + 3000 + 128 * 20);
        let pool = training_pool_new(1, 1, bytes);
        assert!(!pool.is_null());
        assert!(view.charge((*pool).budget(), &AtomicBool::new(false), Duration::ZERO));
        // A trajectory still holds an Arc after the ABI view is dropped.
        Arc::increment_strong_count(view.owner);
        let retained = Arc::from_raw(view.owner);
        training_drop_frame(&mut view);
        assert_eq!(training_pool_live_bytes(pool), bytes);
        let mut rejected = publish();
        assert!(!rejected.charge((*pool).budget(), &AtomicBool::new(false), Duration::ZERO));
        assert!(rejected.owner.is_null());
        assert_eq!(training_pool_peak_bytes(pool), bytes);
        drop(retained);
        assert_eq!(training_pool_live_bytes(pool), 0);
        assert_eq!(training_pool_peak_bytes(pool), bytes);
        let mut recovered = publish();
        assert!(recovered.charge((*pool).budget(), &AtomicBool::new(false), Duration::ZERO));
        training_pool_close(pool);
        assert_eq!((*recovered.owner).commands.len(), 128);
        training_drop_frame(&mut recovered);
    }
}

#[test]
fn cached_map_relocates_rows_and_requires_uninterrupted_visibility() {
    use crate::sim::engine::StaticMap;
    use crate::training::frame::{encode, encode_after};
    use crate::training::pool::{training_pool_close, training_pool_live_bytes, training_pool_new};

    let map = |version| {
        let nodes = ["a", "b"].map(|key| {
            let row = json!({
                "entity_type": "map_node", "ref": key, "current": key == "a",
                "floor": 1, "col": 2,
            });
            row.as_object().unwrap().clone()
        });
        Arc::new(StaticMap {
            unique_id: version,
            entities_maps: nodes.into(),
            relations: vec![("a".into(), "b".into(), "map_edge".into())],
            node_refs: ahash::AHashSet::new(),
            entities_json: Vec::new(),
            relations_json: Vec::new(),
        })
    };
    let mut v = vocab();
    v.relations.insert("owner".into(), 6);
    let engine = NativeTrainingEngine::new(false);
    let mut root = decision(true);
    root.map = Some(map(19));
    let start = encode(&root, &v).unwrap();
    let shared_bytes = start.new_static_bytes();
    assert!(shared_bytes > 0);
    let mut before = Settlement::new(None, None, 0).publish(start, &engine);
    let pool = training_pool_new(1, 1, 1 << 20);
    assert!(!pool.is_null());
    let cancel = AtomicBool::new(false);
    unsafe {
        assert!(before.charge((*pool).budget(), &cancel, Duration::ZERO));
    }
    let old = unsafe { &*before.owner };
    let mut endpoint = split(
        json!([
            {"entity_type":"enemy","ref":"e"},
            {"entity_type":"card","ref":"c","owner_ref":"player","zone":"hand","target_type":"AnyEnemy",
             "public_previews":[{"damage":6,"target_refs":["e"]}]}
        ]),
        json!([
            {"verb":"PLAY_CARD","source_refs":["c"],"target_refs":["e"],"public_previews":[{"target_refs":["e"]}]},
            {"verb":"MOVE_TO_NODE","source_refs":["b"],"target_refs":[]}
        ]),
    );
    endpoint.map = root.map.clone();
    endpoint.map_insert_pos = 2;
    let fresh = encode(&endpoint, &v).unwrap();
    let cached = encode_after(&endpoint, &v, Some(&old.frame)).unwrap();
    assert_eq!(cached.new_static_bytes(), 0);
    assert_eq!(cached.rows.indices, fresh.rows.indices);
    assert_eq!(cached.rows.offsets, fresh.rows.offsets);
    assert_eq!(cached.rows.weights, fresh.rows.weights);
    assert_eq!(cached.sections, fresh.sections);
    assert_eq!(
        cached.edges,
        [
            [0, 2, 4, -1],
            [0, 4, 6, -1],
            [2, 3, 5, -1],
            [4, 5, 1, -1],
            [5, 1, 2, -1]
        ]
    );
    assert_eq!(
        cached.operands,
        [
            [0, 1, 0, 4],
            [0, 2, 0, 1],
            [0, 3, 0, 5],
            [1, 4, 0, 3],
            [1, 5, 1, 1],
            [1, 6, 1, 2]
        ]
    );

    drop(cached);
    for (during, expected) in [
        (None, vec![[0, 0]]),
        (Some(map(20)), vec![[0, 0]]),
        (root.map.clone(), vec![[0, 0], [1, 2], [2, 3]]),
    ] {
        let mut chain = Settlement::new(Some(old), None, 0);
        let mut forced = decision(false);
        forced.map = during;
        let TrainingStep::Forced(forced) = boundary(forced) else {
            unreachable!()
        };
        chain.proof.observe_forced(&forced);
        let next = encode_after(&endpoint, &v, Some(&old.frame)).unwrap();
        chain.proof.observe(&next);
        let mut published = chain.publish(next, &engine);
        unsafe {
            assert!(published.charge((*pool).budget(), &cancel, Duration::ZERO));
            let owner = &*published.owner;
            assert_eq!(owner.pairs, expected);
            assert_eq!(
                training_pool_live_bytes(pool),
                old.retained_bytes() + owner.retained_bytes() + shared_bytes
            );
            training_drop_frame(&mut published);
        }
    }
    unsafe {
        training_drop_frame(&mut before);
        assert_eq!(training_pool_live_bytes(pool), 0);
        training_pool_close(pool);
    }
}
