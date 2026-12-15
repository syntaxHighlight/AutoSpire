//! Buffers are immutable after publication. Their lifetime is independent of the simulator.
use super::{
    fail,
    frame::Frame,
    observed::Observed,
    pool::{Budget, Charge},
    Vocabulary,
};
use crate::sim::engine::{NativeTrainingEngine, SplitFrame};
use crate::{ClearActiveGuard, SimHandle};
use serde_json::Value;
use std::ffi::{c_char, CStr};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

// Each automatically submitted native command (including buffered picks):
// local ordinal, installed verb, act, floor, in-combat flag at execution.
type ForcedCommand = [u32; 5];

// Native execution evidence is kept out of all model columns. Move the
// engine's existing event objects without serializing or replaying them.
fn event_heap(value: &Value) -> usize {
    use std::mem::size_of;
    match value {
        Value::String(s) => s.capacity(),
        Value::Array(a) => {
            a.capacity() * size_of::<Value>() + a.iter().map(event_heap).sum::<usize>()
        }
        Value::Object(o) => o
            .iter()
            .map(|(k, v)| size_of::<(String, Value)>() + k.capacity() + event_heap(v))
            .sum(),
        _ => 0,
    }
}

pub(crate) struct Published {
    pub(crate) frame: Frame,
    selection_root: Option<Arc<Published>>,
    pub(crate) observed: Observed,
    episode: String,
    version: u64,
    pub(crate) pairs: Vec<[u32; 2]>,
    commands: Vec<ForcedCommand>,
    events: Vec<(u64, Value)>,
    pub(crate) removed: Vec<u32>,
    retained: parking_lot::Mutex<Vec<Box<dyn std::any::Any + Send>>>,
    _charge: Option<Charge>,
}

impl Published {
    // Derived immutable layouts share their publication's lifetime. Moving
    // the Box when the collection grows never invalidates a borrowed layout.
    pub(crate) fn retain<T: Send + Sync + 'static>(
        &self,
        value: T,
        heap_bytes: usize,
    ) -> Option<*const T> {
        let charge = match &self._charge {
            Some(base) => Some(base.additional(
                heap_bytes + std::mem::size_of::<T>() + std::mem::size_of::<Charge>(),
            )?),
            None => None,
        };
        let value = Box::new((value, charge));
        let ptr = std::ptr::from_ref(&value.0);
        self.retained.lock().push(value);
        Some(ptr)
    }

    // Estimated retained allocation, including spare vector capacity and
    // both Arc counters. HashMap exposes usable capacity only, so estimate
    // bucket slack at a 7/8 load factor with one control byte per bucket.
    // Excludes allocator overhead, temporary encoding and caller-owned View.
    fn retained_bytes(&self) -> usize {
        use std::mem::size_of;
        fn bytes<T>(values: &Vec<T>) -> usize {
            values.capacity() * size_of::<T>()
        }
        let f = &self.frame;
        let buckets = (f.stable.capacity() * 8).div_ceil(7);
        size_of::<Self>()
            + 2 * size_of::<usize>()
            + self.episode.capacity()
            + bytes(&self.pairs)
            + bytes(&self.observed.before)
            + bytes(&self.observed.after)
            + bytes(&self.commands)
            + bytes(&self.events)
            + self
                .events
                .iter()
                .map(|(_, event)| event_heap(event))
                .sum::<usize>()
            + bytes(&self.removed)
            + bytes(&f.rows.offsets)
            + bytes(&f.rows.indices)
            + bytes(&f.rows.weights)
            + bytes(&f.sections)
            + bytes(&f.edges)
            + bytes(&f.operations)
            + bytes(&f.operands)
            + bytes(&f.critic)
            + bytes(&f.selection)
            + buckets * (size_of::<(String, u32)>() + 1)
            + bytes(&f.removed)
            + f.stable
                .keys()
                .chain(&f.removed)
                .map(String::capacity)
                .sum::<usize>()
    }
}

impl View {
    // Only the producing worker can access this freshly returned Arc. Charge
    // before publishing to the ready queue. A rejected result owns no frame.
    pub(super) unsafe fn charge(
        &mut self,
        budget: &Arc<Budget>,
        cancel: &AtomicBool,
        wait: Duration,
    ) -> bool {
        let mut owner = Arc::from_raw(self.owner);
        let bytes = owner.retained_bytes() + owner.frame.new_static_bytes();
        let Some(mut charge) = budget.reserve(bytes, cancel, wait) else {
            self.owner = std::ptr::null();
            fail(format!(
                "Native frame budget exhausted by retained trajectories (requested {bytes} bytes)"
            ));
            return false;
        };
        let published = Arc::get_mut(&mut owner).unwrap();
        published.frame.charge_static(&mut charge);
        published._charge = Some(charge);
        self.owner = Arc::into_raw(owner);
        true
    }
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct Column {
    data: *const u8,
    bytes: usize,
}

impl Column {
    fn from<T>(values: &[T]) -> Self {
        Self {
            data: values.as_ptr().cast(),
            bytes: std::mem::size_of_val(values),
        }
    }
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct View {
    pub(super) owner: *const Published,
    act: u32,
    floor: u32,
    pub(super) outcome: u32,
    advance_ns: u64,
    encode_ns: u64,
    columns: [Column; 13],
    pub(super) native_steps: u64,
    pub(super) forced_steps: u64,
    floors: [u32; 3],
    bosses: [u32; 3],
    battles: u32,
}

#[derive(Default)]
struct Progress {
    floors: [u32; 3],
    bosses: [u32; 3],
    battles: u32,
    previous: Option<(u32, u32, bool)>,
}

fn position(f: &Frame) -> (u32, u32, bool) {
    (f.act, f.floor, f.in_combat)
}

impl Progress {
    fn observe(&mut self, f: &Frame) {
        let next = position(f);
        if let Some((act, floor, combat)) = self.previous {
            let index = act.clamp(1, 3) as usize - 1;
            let boss = f.act > act || (f.floor <= floor && f.outcome == 1);
            self.bosses[index] += u32::from(boss);
            self.floors[index] += u32::from(boss || f.floor > floor);
            self.battles += u32::from(next.2 && !combat);
        } else {
            self.battles += u32::from(next.2);
        }
        self.previous = Some(next);
    }
}

// Track only keys visible without interruption since the sampled root. A key
// that disappears without removal evidence cannot later be resurrected.
#[derive(Default)]
struct Proof<'a> {
    visible: Vec<(&'a str, u32)>,
    removed: Vec<u32>,
}

impl<'a> Proof<'a> {
    fn from_before(old: &'a Published) -> Self {
        let prefix = old.frame.selection.len() > 5;
        let mut proof = Proof::default();
        if prefix {
            proof.removed.clone_from(&old.removed);
        }
        for (key, &row) in &old.frame.stable {
            if !prefix {
                proof.visible.push((key, row));
            } else if let Some(&[source, _]) = old.pairs.iter().find(|p| p[1] == row) {
                proof.visible.push((key, source));
            }
        }
        proof
    }

    fn observe(&mut self, frame: &Frame) {
        self.visible.retain(|&(key, row)| {
            if frame.stable.contains_key(key) {
                return true;
            }
            if frame.removed.iter().any(|removed| removed == key) {
                self.removed.push(row);
            }
            false
        });
    }
}

enum Forced {
    Complete(usize),
    Pick(usize, String),
}

// Buffered choices are ordered and repetition-free. A mandatory singleton
// requires two native submissions even though it has one complete result.
fn automatic(split: &SplitFrame, picked: Option<String>) -> Result<Option<Forced>, String> {
    let candidates = split.frame["legal"]["candidates"]
        .as_array()
        .ok_or("Missing legal candidates")?;
    let selection = &split.frame["public"]["selection_context"];
    if let Some(target) = picked {
        if candidates.len() != 1
            || candidates[0]["verb"] != "FINISH_SELECTION"
            || selection["can_finish"] != true
            || selection["can_cancel"] != false
            || selection["selected_count"] != 1
            || selection["selected_refs"][0] != target
            || selection["selected_refs"].as_array().map(Vec::len) != Some(1)
        {
            return Err("Native selection did not acknowledge mandatory pick".into());
        }
        return Ok(Some(Forced::Complete(0)));
    }
    if split.frame["boundary"] == "terminal" {
        return Ok(None);
    }
    if selection.is_null() {
        return Ok((candidates.len() == 1).then_some(Forced::Complete(0)));
    }
    if selection["can_cancel"] != false || selection["selected_count"] != 0 {
        return Ok(None);
    }
    let finish = candidates
        .iter()
        .position(|op| op["verb"] == "FINISH_SELECTION");
    if candidates.len() == 1 && finish.is_some() {
        return Ok(Some(Forced::Complete(0)));
    }
    if selection["min_total"] == 1
        && selection["max_total"] == 1
        && candidates.len() == 1 + usize::from(finish.is_some())
    {
        if let Some(index) = candidates.iter().position(|op| op["verb"] == "SELECT_ONE") {
            let target = candidates[index]["source_refs"][0]
                .as_str()
                .ok_or("Missing mandatory selection operand")?;
            return Ok(Some(Forced::Pick(index, target.to_owned())));
        }
    }
    Ok(None)
}

struct Settlement<'a> {
    started: Instant,
    advance: Duration,
    timeout: Duration,
    cancel: Option<&'a AtomicBool>,
    native_steps: u64,
    forced_steps: u64,
    previous: Option<&'a Published>,
    selection_root: Option<Arc<Published>>,
    proof: Proof<'a>,
    progress: Progress,
    commands: Vec<ForcedCommand>,
    events: Vec<(u64, Value)>,
}

impl<'a> Settlement<'a> {
    fn new(before: Option<&'a Published>, cancel: Option<&'a AtomicBool>, timeout_ms: u64) -> Self {
        Self {
            started: Instant::now(),
            advance: Duration::ZERO,
            timeout: Duration::from_millis(timeout_ms),
            cancel,
            native_steps: 0,
            commands: Vec::new(),
            events: Vec::new(),
            forced_steps: 0,
            previous: before,
            selection_root: None,
            proof: before.map(Proof::from_before).unwrap_or_default(),
            progress: Progress {
                previous: before.map(|old| position(&old.frame)),
                ..Progress::default()
            },
        }
    }

    fn check(&self) -> Result<(), String> {
        if self.cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
            return Err("settlement cancelled".into());
        }
        if !self.timeout.is_zero() && self.started.elapsed() >= self.timeout {
            return Err("settlement timed out".into());
        }
        Ok(())
    }

    fn run(
        &mut self,
        v: &Vocabulary,
        mut route: Option<usize>,
        settle: bool,
        mut execute: impl FnMut(Option<usize>) -> Result<SplitFrame, String>,
    ) -> Result<Frame, String> {
        let mut picked = None;
        let mut forced = false;
        loop {
            self.check()?;
            let start = Instant::now();
            let mut split = execute(route)?;
            self.advance += start.elapsed();
            self.native_steps += u64::from(route.is_some());
            self.forced_steps += u64::from(forced);
            self.check()?;
            let next = if settle {
                automatic(&split, picked.take())?
            } else {
                None
            };
            if next.is_some() || !self.commands.is_empty() {
                if let Some(events) = split.frame.get_mut("events").and_then(Value::as_array_mut) {
                    self.events
                        .extend(events.drain(..).map(|event| (self.native_steps, event)));
                }
            }
            let f = if next.is_some() {
                super::frame::evidence(&split, v)?
            } else {
                super::frame::encode_after(&split, v, self.previous.map(|old| &old.frame))?
            };
            self.proof.observe(&f);
            self.progress.observe(&f);
            self.check()?;
            let index = match next {
                Some(Forced::Pick(index, target)) => {
                    picked = Some(target);
                    forced = false;
                    index
                }
                Some(Forced::Complete(index)) => {
                    forced = true;
                    index
                }
                None => return Ok(f),
            };
            let verb = split.frame["legal"]["candidates"][index]["verb"]
                .as_str()
                .ok_or("Missing forced verb")?;
            let code = v
                .verbs
                .get(verb)
                .ok_or_else(|| format!("Unknown forced verb {verb}"))?;
            self.commands
                .push([index as u32, *code, f.act, f.floor, u32::from(f.in_combat)]);
            route = Some(index);
        }
    }

    fn publish(mut self, frame: Frame, engine: &NativeTrainingEngine) -> View {
        let mut pairs: Vec<_> = self
            .proof
            .visible
            .iter()
            .map(|&(k, row)| [row, frame.stable[k]])
            .collect();
        pairs.sort_unstable();
        self.proof.removed.sort_unstable();
        let observed = match self.previous {
            Some(old) if self.selection_root.is_none() => {
                let root = old.selection_root.as_deref().unwrap_or(old);
                Observed::between(&root.frame, &frame)
            }
            _ => Observed::default(),
        };
        let columns = [
            Column::from(&frame.rows.offsets),
            Column::from(&frame.rows.indices),
            Column::from(&frame.rows.weights),
            Column::from(&frame.sections),
            Column::from(&frame.edges),
            Column::from(&frame.operations),
            Column::from(&frame.operands),
            Column::from(&frame.critic),
            Column::from(&frame.selection),
            Column::from(&pairs),
            Column::from(&self.proof.removed),
            Column::from(&observed.before),
            Column::from(&observed.after),
        ];
        let (act, floor, outcome) = (frame.act, frame.floor, frame.outcome);
        let owner = Arc::into_raw(Arc::new(Published {
            retained: Default::default(),
            _charge: None,
            frame,
            selection_root: self.selection_root,
            observed,
            episode: engine.episode_id.clone(),
            version: engine.version,
            pairs,
            commands: self.commands,
            events: self.events,
            removed: self.proof.removed,
        }));
        View {
            owner,
            act,
            floor,
            outcome,
            columns,
            advance_ns: self.advance.as_nanos() as u64,
            encode_ns: (self.started.elapsed() - self.advance).as_nanos() as u64,
            native_steps: self.native_steps,
            forced_steps: self.forced_steps,
            floors: self.progress.floors,
            bosses: self.progress.bosses,
            battles: self.progress.battles,
        }
    }
}

fn deliver(result: Result<View, String>, out: *mut View) -> bool {
    match result {
        Ok(view) => {
            unsafe { out.write(view) };
            true
        }
        Err(e) => {
            fail(e);
            false
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn training_reset(
    handle: *mut SimHandle,
    v: *const Vocabulary,
    character: *const c_char,
    seed: *const c_char,
    ascension: u8,
    privileged: bool,
    settle: bool,
    cancel: *const AtomicBool,
    timeout_ms: u64,
    out: *mut View,
) -> bool {
    let _guard = ClearActiveGuard;
    let reset = || -> Result<View, String> {
        let character = CStr::from_ptr(character)
            .to_str()
            .map_err(|e| e.to_string())?;
        let seed = CStr::from_ptr(seed).to_str().map_err(|e| e.to_string())?;
        let engine = &mut (*handle).engine;
        let mut chain = Settlement::new(None, cancel.as_ref(), timeout_ms);
        let frame = chain
            .run(&*v, None, settle, |index| match index {
                None => {
                    // Retire the prior attempt even if reset itself fails.
                    engine.last_candidates = None;
                    engine.last_decision_id = None;
                    engine.privileged = privileged;
                    engine.reset_split(character, seed, ascension)
                }
                Some(i) => engine.step_index_split(i),
            })
            .map_err(|e| format!("Reset after {} native steps: {e}", chain.native_steps))?;
        Ok(chain.publish(frame, engine))
    };
    deliver(reset(), out)
}

#[no_mangle]
pub unsafe extern "C" fn training_advance(
    handle: *mut SimHandle,
    v: *const Vocabulary,
    before: *const View,
    route: usize,
    settle: bool,
    cancel: *const AtomicBool,
    timeout_ms: u64,
    out: *mut View,
) -> bool {
    let _guard = ClearActiveGuard;
    let engine = &mut (*handle).engine;
    let old = &*(*before).owner;
    if old.episode != engine.episode_id
        || old.version != engine.version
        || route >= old.frame.operations.len()
    {
        fail("Stale or foreign revision or illegal native route".into());
        return false;
    }
    let mut chain = Settlement::new(Some(old), cancel.as_ref(), timeout_ms);
    if !settle {
        // A buffered pick is not a training boundary. Retain just the original
        // publication (and its budget charge), never a chain of prefix frames.
        chain.selection_root = Some(
            old.selection_root
                .clone()
                .unwrap_or_else(|| super::trajectory::retain(&*before)),
        );
    }
    let result = chain
        .run(&*v, Some(route), settle, |index| {
            engine.step_index_split(index.unwrap()).inspect_err(|_| {
                // A failed simulator request may have mutated the campaign
                // without incrementing its revision. Never retry that command.
                engine.last_candidates = None;
                engine.last_decision_id = None;
            })
        })
        .map_err(|e| {
            format!(
                "Advance from revision {} after {} native steps: {e}",
                old.version, chain.native_steps
            )
        })
        .map(|frame| chain.publish(frame, engine));
    deliver(result, out)
}

#[no_mangle]
pub unsafe extern "C" fn training_evidence_bytes(view: *const View) -> usize {
    let published = &*(*view).owner;
    published.commands.capacity() * std::mem::size_of::<ForcedCommand>()
}

#[no_mangle]
pub unsafe extern "C" fn training_drop_frame(view: *mut View) {
    drop(Arc::from_raw((*view).owner));
}

#[cfg(test)]
mod tests;
