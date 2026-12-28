use super::*;
use crate::sim::engine::{automatic, ForcedStep, TrainingObservation};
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
            candidates: s.candidates,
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
            if calls < 100 {
                // No training vocabulary entry for this intermediate entity.
                s.entities.push(
                    json!({"entity_type":"event_option","ref":"t"})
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
    unsafe {
        let frame = &(*view.owner).frame;
        assert_eq!(frame.operations.len(), 2);
        assert_eq!(std::mem::size_of_val(frame.operations.as_slice()), 8);
        training_drop_frame(&mut view);
    }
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
    assert_eq!((chain.native_steps, chain.forced_steps), (5, 4));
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
    assert_eq!((chain.native_steps, chain.forced_steps), (0, 0));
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
        (chain.native_steps, chain.forced_steps, frame.outcome),
        (2, 2, 2)
    );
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
    use crate::training::trajectory::Trajectory;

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
        assert_eq!(path.logps(&[2, 0]), Some(vec![-0.25, -0.5]));
        assert_eq!(path.logps(&[2, 1]), None);
        assert_eq!(path.logps(&[2]), None);
    }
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
        let chain = Settlement::new(None, None, 0);
        chain.publish(frame, &engine)
    };
    let mut view = publish();
    unsafe {
        let bytes = (*view.owner).retained_bytes();
        assert!(bytes >= 2048 * 4);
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
        StaticMap::from_test_nodes(
            version,
            version,
            nodes.into(),
            vec![("a".into(), "b".into(), "map_edge".into())],
            None,
            Arc::new(vec![false, true]),
            (1, 0, 0, 0),
        )
    };
    let mut v = vocab();
    v.ids.insert("kind:combat".into(), 40);
    v.sections.insert("combat".into(), 41);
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
    let chain = Settlement::new(Some(old), None, 0);
    let next = encode_after(&endpoint, &v, Some(&old.frame)).unwrap();
    let mut published = chain.publish(next, &engine);
    unsafe {
        assert!(published.charge((*pool).budget(), &cancel, Duration::ZERO));
        let owner = &*published.owner;
        assert_eq!(
            training_pool_live_bytes(pool),
            old.retained_bytes() + owner.retained_bytes() + shared_bytes
        );
        training_drop_frame(&mut published);
        training_drop_frame(&mut before);
        assert_eq!(training_pool_live_bytes(pool), 0);
        training_pool_close(pool);
    }
}
