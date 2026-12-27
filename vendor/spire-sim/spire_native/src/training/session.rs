//! Buffers are immutable after publication. Their lifetime is independent of the simulator.
use super::{
    fail,
    frame::{Frame, MapSpan, StableKey},
    pool::{Budget, Charge},
    Vocabulary,
};
use crate::sim::engine::{ForcedStep, NativeTrainingEngine, TrainingStep};
use crate::{ClearActiveGuard, SimHandle};
use crate::sim::campaign::training::StepProgress;
use std::ffi::{c_char, CStr};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

pub(crate) struct Published {
    pub(crate) frame: Frame,
    episode: String,
    version: u64,
    pub(crate) pairs: Vec<[u32; 2]>,
    pub(crate) removed: Vec<u32>,
    pub(crate) scene_policy: Arc<super::scene::ScenePolicy>,
    retained: parking_lot::Mutex<Vec<Box<dyn std::any::Any + Send>>>,
    _charge: Option<Charge>,
}

impl Published {
    pub(crate) fn from_test_frame(
        frame: Frame,
        scene_policy: Arc<super::scene::ScenePolicy>,
        _previous: Option<&Frame>,
        pairs: Vec<[u32; 2]>,
        removed: Vec<u32>,
    ) -> Arc<Self> {
        Arc::new(Self {
            frame,
            episode: String::new(),
            version: 0,
            pairs,
            removed,
            scene_policy,
            retained: parking_lot::Mutex::new(Vec::new()),
            _charge: None,
        })
    }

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
    #[cfg(test)]
    pub(super) fn empty_for_test() -> Self {
        Settlement::new(None, None, 0).publish(Frame::default(), &NativeTrainingEngine::new(false))
    }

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
    pub(crate) owner: *const Published,
    pub(crate) act: u32,
    pub(crate) floor: u32,
    pub(crate) outcome: u32,
    pub(crate) in_combat: u32,
    pub(crate) scene_kind: u8,
    pub(crate) cleared_act3_first_boss: bool,
    pub(crate) advance_ns: u64,
    pub(crate) encode_ns: u64,
    pub(crate) columns: [Column; 10],
    pub(crate) native_steps: u64,
    pub(crate) forced_steps: u64,
    pub(crate) floors: [u32; 3],
    pub(crate) bosses: [u32; 3],
    pub(crate) battles: u32,
    pub(crate) player_hp_fraction: f32,
}

#[derive(Default)]
struct Progress {
    floors: [u32; 3],
    bosses: [u32; 3],
    battles: u32,
}

impl Progress {
    fn add(&mut self, step: &StepProgress) {
        if let Some(act) = step.travel_act {
            self.floors[usize::from(act) - 1] += 1;
        }
        if let Some(act) = step.boss_act {
            self.bosses[usize::from(act) - 1] += 1;
        }
        self.battles += step.battles;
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
            map: old
                .frame
                .map_span
                .filter(|m| !old.frame.in_combat && m.count > 0),
            visible: old
                .frame
                .stable
                .iter()
                .map(|(&key, &row)| (key, row))
                .collect(),
            removed: Vec::new(),
        }
    }

    fn observe_map(&mut self, identity: Option<u64>, count: Option<u32>) {
        if self.map.is_some_and(|m| {
            Some(m.identity) != identity || count.is_some_and(|c| c != m.count)
        }) {
            self.map = None;
        }
    }

    fn observe_forced(&mut self, step: &ForcedStep) {
        self.observe_map(step.map_identity, None);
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
        let visible_map = frame.map_span.filter(|m| !frame.in_combat && m.count > 0);
        self.observe_map(
            visible_map.map(|m| m.identity),
            visible_map.map(|m| m.count),
        );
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
    forced_steps: u64,
    previous: Option<&'a Published>,
    proof: Proof,
    progress: Progress,
}

impl<'a> Settlement<'a> {
    fn new(before: Option<&'a Published>, cancel: Option<&'a AtomicBool>, timeout_ms: u64) -> Self {
        Self {
            started: Instant::now(),
            advance: Duration::ZERO,
            timeout: Duration::from_millis(timeout_ms),
            cancel,
            native_steps: 0,
            forced_steps: 0,
            previous: before,
            proof: before.map(Proof::from_before).unwrap_or_default(),
            progress: Progress::default(),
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
                TrainingStep::Observed(observation) => {
                    let frame = super::frame::encode_after(
                        &observation,
                        v,
                        self.previous.map(|old| &old.frame),
                    )?;
                    self.proof.observe(&frame);
                    self.progress.add(&observation.progress);
                    self.check()?;
                    return Ok(frame);
                }
                TrainingStep::Forced(forced) => forced,
            };
            self.proof.observe_forced(&forced);
            self.progress.add(&forced.progress);
            self.check()?;
            let verb = forced.candidates[0].verb.as_str();
            if !v.verbs.contains_key(verb) {
                return Err(format!("Unknown forced verb {verb}"));
            }
            self.forced_steps += 1;
            route = Some(0);
        }
    }

    #[cfg(test)]
    fn publish(self, frame: Frame, engine: &NativeTrainingEngine) -> View {
        self.publish_with_policy(frame, engine, Arc::new(super::scene::ScenePolicy::default()))
    }

    fn publish_with_policy(
        mut self,
        frame: Frame,
        engine: &NativeTrainingEngine,
        scene_policy: Arc<super::scene::ScenePolicy>,
    ) -> View {
        let mut pairs: Vec<_> = self
            .proof
            .visible
            .iter()
            .map(|&(k, row)| [row, frame.stable[&k]])
            .collect();
        if let (Some(old), Some(new)) = (
            self.proof.map,
            frame.map_span.filter(|m| !frame.in_combat && m.count > 0),
        ) {
            debug_assert_eq!(old.identity, new.identity);
            debug_assert_eq!(old.count, new.count);
            pairs.extend((0..old.count).map(|i| [old.first + i, new.first + i]));
        }
        pairs.sort_unstable();
        self.proof.removed.sort_unstable();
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
        ];
        let (act, floor, outcome, in_combat, scene_kind, cleared_act3_first_boss, player_hp_fraction) = (
            frame.act,
            frame.floor,
            frame.outcome,
            u32::from(frame.in_combat),
            frame.scene_kind,
            frame.cleared_act3_first_boss,
            frame.player_hp_fraction,
        );
        let forced_steps = self.forced_steps;
        let owner = Arc::into_raw(Arc::new(Published {
            retained: Default::default(),
            _charge: None,
            frame,
            episode: engine.episode_id.clone(),
            version: engine.version,
            pairs,
            removed: self.proof.removed,
            scene_policy,
        }));
        View {
            owner,
            act,
            floor,
            outcome,
            in_combat,
            scene_kind,
            cleared_act3_first_boss,
            columns,
            advance_ns: self.advance.as_nanos() as u64,
            encode_ns: (self.started.elapsed() - self.advance).as_nanos() as u64,
            native_steps: self.native_steps,
            forced_steps,
            floors: self.progress.floors,
            bosses: self.progress.bosses,
            battles: self.progress.battles,
            player_hp_fraction,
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

pub(super) unsafe fn training_reset(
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
        Ok(chain.publish_with_policy(frame, engine, (*v).scene_policy()))
    };
    deliver(reset(), out)
}

pub(super) unsafe fn training_advance(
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
        .map(|frame| chain.publish_with_policy(frame, engine, (*v).scene_policy()));
    deliver(result, out)
}

pub(super) unsafe fn training_drop_frame(view: *mut View) {
    drop(Arc::from_raw((*view).owner));
}

#[cfg(test)]
mod tests;
