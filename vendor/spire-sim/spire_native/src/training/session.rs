//! Buffers are immutable after publication. Their lifetime is independent of the simulator.
use super::{
    fail,
    frame::{Frame, MapSpan, StableKey},
    observed::Observed,
    pool::{Budget, Charge},
    Vocabulary,
};
use crate::sim::engine::{ForcedStep, NativeTrainingEngine, TrainingStep};
use crate::{ClearActiveGuard, SimHandle};
use serde_json::Value;
use std::ffi::{c_char, CStr};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

// Each automatically submitted native command:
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
            + buckets * (size_of::<(StableKey, u32)>() + 1)
            + bytes(&f.removed)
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
    columns: [Column; 12],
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
    fn observe(&mut self, next: (u32, u32, bool), outcome: u32) {
        if let Some((act, floor, combat)) = self.previous {
            let index = act.clamp(1, 3) as usize - 1;
            let boss = next.0 > act || (next.1 <= floor && outcome == 1);
            self.bosses[index] += u32::from(boss);
            self.floors[index] += u32::from(boss || next.1 > floor);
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
struct Proof {
    visible: Vec<(StableKey, u32)>,
    map: Option<MapSpan>,
    removed: Vec<u32>,
}

impl Proof {
    fn from_before(old: &Published) -> Self {
        Self {
            map: old.frame.map_span,
            visible: old
                .frame
                .stable
                .iter()
                .map(|(&key, &row)| (key, row))
                .collect(),
            removed: Vec::new(),
        }
    }

    fn observe_map(&mut self, version: Option<u64>) {
        if self.map.is_some_and(|m| Some(m.version) != version) {
            self.map = None;
        }
    }

    fn observe_forced(&mut self, step: &ForcedStep) {
        self.observe_map(step.map_version);
        let enemies = &step.enemies;
        self.visible.retain(|&(key, row)| match key {
            StableKey::Player => true,
            StableKey::Enemy { encounter, uid } => {
                if encounter != enemies.encounter {
                    return false;
                }
                if enemies.removed.contains(&uid) {
                    self.removed.push(row);
                }
                enemies.active.contains(&uid)
            }
        });
    }

    fn observe(&mut self, frame: &Frame) {
        self.observe_map(frame.map_span.map(|m| m.version));
        self.visible.retain(|&(key, row)| {
            if frame.stable.contains_key(&key) {
                return true;
            }
            if frame.removed.contains(&key) {
                self.removed.push(row);
            }
            false
        });
    }
}

struct Settlement<'a> {
    started: Instant,
    advance: Duration,
    timeout: Duration,
    cancel: Option<&'a AtomicBool>,
    native_steps: u64,
    previous: Option<&'a Published>,
    proof: Proof,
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
            previous: before,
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
        mut execute: impl FnMut(Option<usize>) -> Result<TrainingStep, String>,
    ) -> Result<Frame, String> {
        loop {
            self.check()?;
            let start = Instant::now();
            let step = execute(route)?;
            self.advance += start.elapsed();
            self.native_steps += u64::from(route.is_some());
            self.check()?;
            let forced = match step {
                TrainingStep::Observed(mut observation) => {
                    if !self.commands.is_empty() {
                        self.events.extend(
                            observation
                                .events
                                .drain(..)
                                .map(|event| (self.native_steps, event)),
                        );
                    }
                    let frame = super::frame::encode_after(
                        &observation,
                        v,
                        self.previous.map(|old| &old.frame),
                    )?;
                    self.proof.observe(&frame);
                    self.progress.observe(position(&frame), frame.outcome);
                    self.check()?;
                    return Ok(frame);
                }
                TrainingStep::Forced(forced) => forced,
            };
            self.proof.observe_forced(&forced);
            self.progress
                .observe((forced.act, forced.floor, forced.in_combat), 0);
            self.events.extend(
                forced
                    .events
                    .into_iter()
                    .map(|event| (self.native_steps, event)),
            );
            self.check()?;
            let verb = forced.candidates[0].verb.as_str();
            let code = v
                .verbs
                .get(verb)
                .ok_or_else(|| format!("Unknown forced verb {verb}"))?;
            self.commands.push([
                0,
                *code,
                forced.act,
                forced.floor,
                u32::from(forced.in_combat),
            ]);
            route = Some(0);
        }
    }

    fn publish(mut self, frame: Frame, engine: &NativeTrainingEngine) -> View {
        let mut pairs: Vec<_> = self
            .proof
            .visible
            .iter()
            .map(|&(k, row)| [row, frame.stable[&k]])
            .collect();
        if let (Some(old), Some(new)) = (self.proof.map, frame.map_span) {
            debug_assert_eq!(old.count, new.count);
            pairs.extend((0..old.count).map(|i| [old.first + i, new.first + i]));
        }
        pairs.sort_unstable();
        self.proof.removed.sort_unstable();
        let observed = match self.previous {
            Some(old) => Observed::between(&old.frame, &frame),
            None => Observed::default(),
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
            Column::from(&pairs),
            Column::from(&self.proof.removed),
            Column::from(&observed.before),
            Column::from(&observed.after),
        ];
        let (act, floor, outcome) = (frame.act, frame.floor, frame.outcome);
        let forced_steps = self.commands.len() as u64;
        let owner = Arc::into_raw(Arc::new(Published {
            retained: Default::default(),
            _charge: None,
            frame,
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
            forced_steps,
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
            .run(&*v, None, |index| match index {
                None => {
                    engine.privileged = privileged;
                    engine.reset_training(character, seed, ascension)
                }
                Some(i) => engine.step_training(i),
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
    let result = chain
        .run(&*v, Some(route), |index| {
            engine.step_training(index.unwrap())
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
