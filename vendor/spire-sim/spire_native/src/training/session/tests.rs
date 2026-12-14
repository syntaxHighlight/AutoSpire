use super::*;
use crate::training::frame::tests::{split, vocab};
use serde_json::json;

fn decision(branch: bool) -> SplitFrame {
    let mut candidates = vec![json!({"verb":"FINISH_SELECTION","source_refs":[],"target_refs":[]})];
    if branch {
        candidates.push(json!({"verb":"CANCEL","source_refs":[],"target_refs":[]}));
    }
    split(json!([]), json!(candidates))
}

fn terminal(victory: bool) -> SplitFrame {
    let mut s = split(json!([]), json!([]));
    s.frame["boundary"] = json!("terminal");
    s.frame["public"]["outcome"] = json!({"victory":victory});
    s
}

#[test]
fn forced_opening_has_no_predecessor_or_chunk_boundary() {
    let mut chain = Settlement::new(None, None, 0);
    let mut calls = 0;
    let f = chain
        .run(&vocab(), None, true, |route| {
            assert_eq!(route, (calls > 0).then_some(0));
            calls += 1;
            let mut s = decision(calls == 100);
            if calls == 36 || calls == 100 {
                s.frame["events"] = json!([{"type":"candidate_executed", "number":calls}]);
            }
            if calls < 100 {
                // No training vocabulary entry for this intermediate entity.
                s.frame["public"]["entities"]
                    .as_array_mut()
                    .unwrap()
                    .push(json!({"entity_type":"tool","ref":"t"}));
            }
            Ok(s)
        })
        .unwrap();
    let mut view = chain.publish(f, &NativeTrainingEngine::new(false));
    assert_eq!((view.native_steps, view.forced_steps), (99, 99));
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
    assert_eq!((view.columns[9].bytes, view.columns[10].bytes), (0, 0));
    unsafe { training_drop_frame(&mut view) }
}

#[test]
fn sampled_last_action_keeps_cross_act_progress_and_terminal() {
    let mut chain = Settlement::new(None, None, 0);
    let mut issued = Vec::new();
    let frame = chain
        .run(&vocab(), Some(1), true, |route| {
            issued.push(route.unwrap());
            if issued.len() == 5 {
                return Ok(terminal(true));
            }
            let mut s = decision(false);
            let player = &mut s.frame["public"]["entities"][0];
            player["act"] = json!(if issued.len() < 3 { 1 } else { 2 });
            player["floor"] = json!(issued.len());
            if issued.len() % 2 == 1 {
                s.frame["public"]["phase"] = json!("combat");
            }
            Ok(s)
        })
        .unwrap();
    assert_eq!(issued, [1, 0, 0, 0, 0]);
    assert_eq!(frame.outcome, 1);
    assert_eq!(chain.progress.floors, [2, 2, 0]);
    assert_eq!(chain.progress.bosses, [1, 1, 0]);
    assert_eq!(chain.progress.battles, 2);
    assert_eq!((chain.native_steps, chain.forced_steps), (5, 4));
}

fn selection(picked: bool) -> SplitFrame {
    let mut s = decision(false);
    s.frame["public"]["selection_context"] = json!({
        "min_total":1, "max_total":1, "can_cancel":false, "can_finish":true,
        "selected_count":u32::from(picked), "selected_refs":if picked {vec!["a"]} else {vec![]}
    });
    s.frame["public"]["entities"]
        .as_array_mut()
        .unwrap()
        .push(json!({"entity_type":"card","zone":"hand","ref":"a"}));
    if !picked {
        s.frame["legal"]["candidates"]
            .as_array_mut()
            .unwrap()
            .push(json!({"verb":"SELECT_ONE","source_refs":["a"],"target_refs":[]}));
    }
    s
}

#[test]
fn mandatory_pick_is_one_complete_action_and_requires_acknowledgement() {
    let mut chain = Settlement::new(None, None, 0);
    let mut issued = Vec::new();
    let f = chain
        .run(&vocab(), None, true, |route| {
            issued.push(route);
            Ok(match issued.len() {
                1 => selection(false),
                2 => selection(true),
                _ => terminal(false),
            })
        })
        .unwrap();
    assert_eq!(issued, [None, Some(1), Some(0)]);
    assert_eq!(
        (chain.native_steps, chain.forced_steps, f.outcome),
        (2, 1, 2)
    );
    assert!(automatic(&selection(true), Some("other".into())).is_err());
    assert!(automatic(&selection(true), None).unwrap().is_none());
}

#[test]
fn optional_cancelable_and_ordered_choices_stop_but_forced_empty_finishes() {
    let mut s = selection(false);
    s.frame["public"]["selection_context"]["can_cancel"] = json!(true);
    assert!(automatic(&s, None).unwrap().is_none());
    s.frame["public"]["selection_context"]["can_cancel"] = json!(false);
    s.frame["public"]["selection_context"]["min_total"] = json!(0);
    assert!(automatic(&s, None).unwrap().is_none());
    s.frame["public"]["selection_context"]["min_total"] = json!(2);
    s.frame["public"]["selection_context"]["max_total"] = json!(2);
    s.frame["legal"]["candidates"]
        .as_array_mut()
        .unwrap()
        .push(json!({"verb":"SELECT_ONE","source_refs":["b"]}));
    assert!(automatic(&s, None).unwrap().is_none());
    s.frame["legal"]["candidates"]
        .as_array_mut()
        .unwrap()
        .truncate(1);
    s.frame["public"]["selection_context"]["min_total"] = json!(0);
    assert!(matches!(automatic(&s, None), Ok(Some(Forced::Complete(0)))));
    assert!(automatic(&decision(true), None).unwrap().is_none());
}

#[test]
fn root_evidence_survives_prefix_and_respects_visibility_gaps() {
    let mut prefix = Published {
        selection_root: None,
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
    prefix.frame.selection = vec![1, 2, 0, 1, 1, 3];
    prefix.frame.stable = [
        ("player".into(), 1),
        ("enemy:1:6".into(), 3),
        ("enemy:1:8".into(), 9),
    ]
    .into();
    let mut chain = Settlement::new(Some(&prefix), None, 0);
    let mut first = true;
    let f = chain
        .run(&vocab(), Some(0), true, |_| {
            let mut s = decision(!first);
            s.enemies.encounter = 1;
            if first {
                s.enemies.removed = vec![6];
                first = false;
            } else {
                s.enemies.active = vec![8];
                s.frame["public"]["entities"]
                    .as_array_mut()
                    .unwrap()
                    .push(json!({"entity_type":"enemy","known":true,"position":0,"ref":"enemy"}));
            }
            Ok(s)
        })
        .unwrap();
    assert!(f.stable.contains_key("enemy:1:8"));
    let mut view = chain.publish(f, &NativeTrainingEngine::new(false));
    let publication = unsafe { &*view.owner };
    assert_eq!(publication.pairs, [[7, 0]]);
    assert_eq!(publication.removed, [1, 4]);
    unsafe { training_drop_frame(&mut view) }
}

#[test]
fn cancellation_timeout_and_untrusted_boundaries_do_not_publish() {
    let cancel = AtomicBool::new(false);
    let mut chain = Settlement::new(None, Some(&cancel), 0);
    let mut calls = 0;
    let result = chain.run(&vocab(), Some(1), true, |_| {
        calls += 1;
        if calls == 68 {
            std::thread::scope(|scope| {
                scope.spawn(|| cancel.store(true, Ordering::Release));
            });
        }
        Ok(decision(false))
    });
    assert!(result.err().unwrap().contains("cancelled"));
    assert_eq!(chain.native_steps, 68);
    let mut chain = Settlement::new(None, None, 1);
    chain.started -= Duration::from_secs(1);
    assert!(chain
        .run(&vocab(), None, true, |_| unreachable!())
        .err()
        .unwrap()
        .contains("timed out"));
    let mut invalid = terminal(true);
    invalid.frame["public"]["outcome"] = json!(null);
    for s in [invalid, split(json!([]), json!([]))] {
        let mut once = Some(s);
        assert!(Settlement::new(None, None, 0)
            .run(&vocab(), None, true, |_| Ok(once.take().unwrap()))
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
    handle.engine.episode_id = "old".into();
    handle.engine.version = 3;
    let frame = crate::training::frame::encode(&decision(true), &v).unwrap();
    let mut before = Settlement::new(None, None, 0).publish(frame, &handle.engine);
    handle.engine.last_decision_id = Some("current".into());
    handle.engine.last_candidates = Some(vec![json!({}), json!({})]);
    for (episode, version, route, cancelled) in [
        ("other", 3, 0, false),
        ("old", 4, 0, false),
        ("old", 3, 2, false),
        ("old", 3, 0, true),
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
                true,
                &AtomicBool::new(cancelled),
                0,
                out.as_mut_ptr(),
            )
        });
        assert_eq!(handle.engine.last_decision_id.as_deref(), Some("current"));
        assert_eq!(handle.engine.last_candidates.as_ref().unwrap().len(), 2);
        assert_eq!(handle.engine.version, version);
    }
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
        frame.stable.insert("key".repeat(1000), 1);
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
