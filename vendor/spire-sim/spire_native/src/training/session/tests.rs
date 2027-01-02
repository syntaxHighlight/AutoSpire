use super::*;
use crate::sim::engine::{automatic, ForcedStep, TrainingObservation};
use crate::training::frame::tests::{split, test_candidate, vocab};
use crate::training::pool::Pool;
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
    let pub_out = chain.publish(f, &NativeTrainingEngine::new(false));
    assert_eq!((pub_out.view.native_steps, pub_out.view.forced_steps), (99, 99));
    assert_eq!(
        (pub_out.view.floors, pub_out.view.bosses, pub_out.view.battles),
        ([1, 0, 0], [0; 3], 1)
    );
    let frame = &pub_out.published.frame;
    assert_eq!(frame.operations.len(), 2);
    assert_eq!(std::mem::size_of_val(frame.operations.as_slice()), 8);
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
        let pub_out = chain.publish(frame, &NativeTrainingEngine::new(false));
        assert_eq!(pub_out.view.outcome, if victory { 1 } else { 2 });
        assert_eq!(pub_out.view.floors, [0, 0, 1]);
        assert_eq!(pub_out.view.bosses, [0, 0, if victory { 2 } else { 1 }]);
        assert_eq!(
            (
                pub_out.view.battles,
                pub_out.view.native_steps,
                pub_out.view.forced_steps
            ),
            (1, 4, 3)
        );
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
    let start = Settlement::new(None, None, 0).publish(before, &engine);
    initial.selection["selected_count"] = json!(1);
    initial.selection["selected_refs"] = json!(["b"]);
    Arc::make_mut(&mut initial.candidates).pop();
    let mut next = Settlement::new(Some(&start.published), None, 0);
    let mut once = Some(initial);
    let frame = next
        .run(&v, Some(2), |_| Ok(boundary(once.take().unwrap())))
        .unwrap();
    assert_eq!(frame.operations, [2, 4]);
    assert_eq!(frame.operands, [[1, 1, 0, 1]]);
    assert_eq!(frame.edges, [[3, 2, 3, 0]]);
    let middle = next.publish(frame, &engine);
    assert_eq!((middle.view.native_steps, middle.view.forced_steps), (1, 0));
    let mut end = Settlement::new(Some(&middle.published), None, 0);
    let frame = end
        .run(&v, Some(0), |_| Ok(boundary(terminal(false))))
        .unwrap();
    let last = end.publish(frame, &engine);

    let mut path = Trajectory::default();
    path.push(&start.published, 2, Arc::clone(&middle.published), -0.25);
    assert!(!path.accepts(&start.published, 0.));
    assert!(!path.accepts(&middle.published, f64::NAN));
    assert!(path.accepts(&middle.published, -0.5));
    path.push(&middle.published, 0, last.published, -0.5);
    drop(start);
    assert_eq!(path.logps(&[2, 0]), Some(vec![-0.25, -0.5]));
    assert_eq!(path.logps(&[2, 1]), None);
    assert_eq!(path.logps(&[2]), None);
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
    let mut handle = OwnedSimHandle::new(false);
    handle
        .engine_mut()
        .reset_training("SILENT", "GRP-97730-3-2", 0)
        .unwrap();
    let active = handle.engine_mut().episode_id.clone();
    let revision = handle.engine_mut().version;
    let frame = crate::training::frame::encode(&decision(true), &v).unwrap();
    let before = Settlement::new(None, None, 0).publish(frame, handle.engine_mut());
    for (episode, version, route, cancelled) in [
        ("other", revision, 0, false),
        (active.as_str(), revision + 1, 0, false),
        (active.as_str(), revision, 2, false),
        (active.as_str(), revision, 0, true),
    ] {
        handle.engine_mut().episode_id = episode.into();
        handle.engine_mut().version = version;
        assert!(training_advance(
            &mut handle,
            &v,
            &before.published,
            route,
            &AtomicBool::new(cancelled),
            0,
        )
        .is_err());
        assert_eq!(handle.engine_mut().episode_id, episode);
        assert_eq!(handle.engine_mut().version, version);
    }
    // The original action is still executable after all four rejections.
    let next = handle.engine_mut().step_training(0).unwrap();
    assert_eq!(handle.engine_mut().version, revision + 1);
    match next {
        TrainingStep::Observed(next) => {
            assert!(!next.candidates.is_empty());
            assert!(next.critic.is_empty() && next.future.is_empty());
        }
        TrainingStep::Forced(next) => assert_eq!(next.candidates.len(), 1),
    }
    // An unsuccessful reset must retire the gate even before a new revision.
    assert!(handle
        .engine_mut()
        .reset_training("SILENT", "invalid", 11)
        .is_err());
    assert!(handle.engine_mut().step_training(0).is_err());
}

#[test]
fn frame_budget_follows_last_published_owner() {
    let engine = NativeTrainingEngine::new(false);
    let publish = || {
        let mut frame = Frame::default();
        frame.rows.indices.reserve(2048);
        let chain = Settlement::new(None, None, 0);
        chain.publish(frame, &engine)
    };
    let mut pub_out = publish();
    let bytes = pub_out.published.retained_bytes();
    assert!(bytes >= 2048 * 4);
    let pool = Pool::create_arc(1, 1, bytes).unwrap();
    assert!(pub_out
        .charge(pool.budget(), &AtomicBool::new(false), Duration::ZERO)
        .is_ok());
    // A trajectory still holds an Arc after the initial Publication is dropped.
    let retained = Arc::clone(&pub_out.published);
    drop(pub_out);
    assert_eq!(pool.live_bytes(), bytes);
    let mut rejected = publish();
    assert!(rejected
        .charge(pool.budget(), &AtomicBool::new(false), Duration::ZERO)
        .is_err());
    drop(rejected);
    assert_eq!(pool.peak_bytes(), bytes);
    drop(retained);
    assert_eq!(pool.live_bytes(), 0);
    assert_eq!(pool.peak_bytes(), bytes);
    let mut recovered = publish();
    assert!(recovered
        .charge(pool.budget(), &AtomicBool::new(false), Duration::ZERO)
        .is_ok());
    drop(recovered);
    drop(pool);
}

#[test]
fn cached_map_relocates_rows_and_requires_uninterrupted_visibility() {
    use crate::sim::engine::StaticMap;
    use crate::training::frame::{encode, encode_after};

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
    let pool = Pool::create_arc(1, 1, 1 << 20).unwrap();
    let cancel = AtomicBool::new(false);
    assert!(before.charge(pool.budget(), &cancel, Duration::ZERO).is_ok());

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
    let cached = encode_after(&endpoint, &v, Some(&before.published.frame)).unwrap();
    assert_eq!(cached.new_static_bytes(), 0);
    assert_eq!(cached.rows.indices, fresh.rows.indices);
    assert_eq!(cached.rows.offsets, fresh.rows.offsets);
    assert_eq!(cached.rows.weights, fresh.rows.weights);
    assert_eq!(cached.sections, fresh.sections);
    assert_eq!(cached.edges, [[0, 2, 4, -1], [2, 3, 5, -1]]);
    assert_eq!(
        cached.operands,
        [
            [0, 1, 0, 4],
            [0, 2, 0, 1],
            [1, 4, 0, 3],
            [1, 5, 1, 1],
            [1, 6, 1, 2]
        ]
    );

    drop(cached);
    let chain = Settlement::new(Some(&before.published), None, 0);
    let next = encode_after(&endpoint, &v, Some(&before.published.frame)).unwrap();
    let mut published = chain.publish(next, &engine);
    assert!(published
        .charge(pool.budget(), &cancel, Duration::ZERO)
        .is_ok());
    assert_eq!(
        pool.live_bytes(),
        before.published.retained_bytes() + published.published.retained_bytes() + shared_bytes
    );
    drop(published);
    drop(before);
    assert_eq!(pool.live_bytes(), 0);
    drop(pool);
}
