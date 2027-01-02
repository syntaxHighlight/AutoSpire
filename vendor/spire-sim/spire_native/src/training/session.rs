//! Buffers are immutable after publication. Their lifetime is independent of the simulator.
use super::{
    frame::Frame,
    pool::{Budget, Charge},
    Vocabulary,
};
use crate::sim::campaign::training::StepProgress;
use crate::sim::engine::{NativeTrainingEngine, TrainingStep};
use crate::{ClearActiveGuard, OwnedSimHandle};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

pub(crate) struct Published {
    pub(crate) frame: Frame,
    episode: String,
    version: u64,
    pub(crate) scene_policy: Arc<super::scene::ScenePolicy>,
    retained: parking_lot::Mutex<Vec<Box<dyn std::any::Any + Send>>>,
    _charge: Option<Charge>,
}

impl Published {
    pub(crate) fn from_test_frame(
        frame: Frame,
        scene_policy: Arc<super::scene::ScenePolicy>,
    ) -> Arc<Self> {
        Arc::new(Self {
            frame,
            episode: String::new(),
            version: 0,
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
    ) -> Option<()> {
        let charge = match &self._charge {
            Some(base) => Some(base.additional(
                heap_bytes + std::mem::size_of::<T>() + std::mem::size_of::<Charge>(),
            )?),
            None => None,
        };
        let value = Box::new((value, charge));
        self.retained.lock().push(value);
        Some(())
    }

    // Estimated retained allocation, including spare vector capacity and
    // both Arc counters. Excludes allocator overhead, temporary encoding and
    // caller-owned FrameView.
    pub(super) fn retained_bytes(&self) -> usize {
        use std::mem::size_of;
        fn bytes<T>(values: &Vec<T>) -> usize {
            values.capacity() * size_of::<T>()
        }
        let f = &self.frame;
        size_of::<Self>()
            + 2 * size_of::<usize>()
            + self.episode.capacity()
            + bytes(&f.rows.offsets)
            + bytes(&f.rows.indices)
            + bytes(&f.rows.weights)
            + bytes(&f.sections)
            + bytes(&f.edges)
            + bytes(&f.operations)
            + bytes(&f.action_subtypes)
            + bytes(&f.operands)
            + bytes(&f.critic)
    }
}

/// Scalar metrics & progress summary paired with a published immutable frame.
#[derive(Clone, Copy, Default)]
pub(crate) struct FrameView {
    pub(crate) act: u32,
    pub(crate) floor: u32,
    pub(crate) outcome: u32,
    pub(crate) in_combat: u32,
    pub(crate) scene_kind: u8,
    pub(crate) cleared_act3_first_boss: bool,
    pub(crate) advance_ns: u64,
    pub(crate) encode_ns: u64,
    pub(crate) native_steps: u64,
    pub(crate) forced_steps: u64,
    pub(crate) floors: [u32; 3],
    pub(crate) bosses: [u32; 3],
    pub(crate) battles: u32,
    pub(crate) player_hp_fraction: f32,
}

/// Owned immutable publication returned by a worker step before entering the ready queue.
pub(crate) struct Publication {
    pub(crate) published: Arc<Published>,
    pub(crate) view: FrameView,
}

impl Publication {
    #[cfg(test)]
    pub(super) fn empty_for_test() -> Self {
        Settlement::new(None, None, 0).publish(Frame::default(), &NativeTrainingEngine::new(false))
    }

    /// Charge retained bytes against `budget` before exposing this freshly-created `Arc`.
    /// On budget rejection the caller drops `Publication` immediately, releasing the frame.
    pub(super) fn charge(
        &mut self,
        budget: &Arc<Budget>,
        cancel: &AtomicBool,
        wait: Duration,
    ) -> Result<(), String> {
        let bytes = self.published.retained_bytes() + self.published.frame.new_static_bytes();
        let Some(mut charge) = budget.reserve(bytes, cancel, wait) else {
            return Err(format!(
                "Native frame budget exhausted by retained trajectories (requested {bytes} bytes)"
            ));
        };
        let published = Arc::get_mut(&mut self.published)
            .expect("freshly published Arc must have unique ownership before charge");
        published.frame.charge_static(&mut charge);
        published._charge = Some(charge);
        Ok(())
    }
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

struct Settlement<'a> {
    started: Instant,
    advance: Duration,
    timeout: Duration,
    cancel: Option<&'a AtomicBool>,
    native_steps: u64,
    forced_steps: u64,
    previous: Option<&'a Published>,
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
                    self.progress.add(&observation.progress);
                    self.check()?;
                    return Ok(frame);
                }
                TrainingStep::Forced(forced) => forced,
            };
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
    fn publish(self, frame: Frame, engine: &NativeTrainingEngine) -> Publication {
        self.publish_with_policy(frame, engine, Arc::new(super::scene::ScenePolicy::default()))
    }

    fn publish_with_policy(
        self,
        frame: Frame,
        engine: &NativeTrainingEngine,
        scene_policy: Arc<super::scene::ScenePolicy>,
    ) -> Publication {
        let view = FrameView {
            act: frame.act,
            floor: frame.floor,
            outcome: frame.outcome,
            in_combat: u32::from(frame.in_combat),
            scene_kind: frame.scene_kind,
            cleared_act3_first_boss: frame.cleared_act3_first_boss,
            advance_ns: self.advance.as_nanos() as u64,
            encode_ns: (self.started.elapsed() - self.advance).as_nanos() as u64,
            native_steps: self.native_steps,
            forced_steps: self.forced_steps,
            floors: self.progress.floors,
            bosses: self.progress.bosses,
            battles: self.progress.battles,
            player_hp_fraction: frame.player_hp_fraction,
        };
        let published = Arc::new(Published {
            retained: Default::default(),
            _charge: None,
            frame,
            episode: engine.episode_id.clone(),
            version: engine.version,
            scene_policy,
        });
        Publication { published, view }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn training_reset(
    handle: &mut OwnedSimHandle,
    v: &Vocabulary,
    character: &str,
    seed: &str,
    ascension: u8,
    privileged: bool,
    prefix: &[usize],
    cancel: &AtomicBool,
    timeout_ms: u64,
) -> Result<Publication, String> {
    let _guard = ClearActiveGuard;
    let engine = handle.engine_mut();
    let mut chain = Settlement::new(None, Some(cancel), timeout_ms);
    let deadline = (timeout_ms > 0).then(|| Instant::now() + Duration::from_millis(timeout_ms));
    let frame = chain
        .run(v, None, |index| match index {
            None => {
                engine.privileged = privileged;
                engine.reset_training_with_prefix(
                    character,
                    seed,
                    ascension,
                    prefix,
                    Some(cancel),
                    deadline,
                )
            }
            Some(i) => engine.step_training(i),
        })
        .map_err(|e| format!("Reset after {} native steps: {e}", chain.native_steps))?;
    Ok(chain.publish_with_policy(frame, engine, v.scene_policy()))
}

pub(super) fn training_advance(
    handle: &mut OwnedSimHandle,
    v: &Vocabulary,
    before: &Published,
    route: usize,
    cancel: &AtomicBool,
    timeout_ms: u64,
) -> Result<Publication, String> {
    let _guard = ClearActiveGuard;
    let engine = handle.engine_mut();
    if before.episode != engine.episode_id
        || before.version != engine.version
        || route >= before.frame.operations.len()
    {
        return Err("Stale or foreign revision or illegal native route".into());
    }
    let mut chain = Settlement::new(Some(before), Some(cancel), timeout_ms);
    let frame = chain
        .run(v, Some(route), |index| engine.step_training(index.unwrap()))
        .map_err(|e| {
            format!(
                "Advance from revision {} after {} native steps: {e}",
                before.version, chain.native_steps
            )
        })?;
    Ok(chain.publish_with_policy(frame, engine, v.scene_policy()))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn training_fork_advance(
    handle: &mut OwnedSimHandle,
    v: &Vocabulary,
    character: &str,
    seed: &str,
    ascension: u8,
    privileged: bool,
    before: &Published,
    prefix: &[usize],
    route: usize,
    cancel: &AtomicBool,
    timeout_ms: u64,
) -> Result<Publication, String> {
    let _guard = ClearActiveGuard;
    if route >= before.frame.operations.len() {
        return Err("Illegal native fork route".into());
    }
    let engine = handle.engine_mut();
    let mut chain = Settlement::new(Some(before), Some(cancel), timeout_ms);
    let deadline = (timeout_ms > 0).then(|| Instant::now() + Duration::from_millis(timeout_ms));
    let mut first = true;
    let frame = chain
        .run(v, Some(route), |index| {
            if first {
                first = false;
                engine.privileged = privileged;
                engine.replay_prefix_and_step(
                    character,
                    seed,
                    ascension,
                    prefix,
                    index.unwrap(),
                    before.frame.operations.len(),
                    Some(cancel),
                    deadline,
                )
            } else {
                engine.step_training(index.unwrap())
            }
        })
        .map_err(|e| format!("Fork advance after {} native steps: {e}", chain.native_steps))?;
    Ok(chain.publish_with_policy(frame, engine, v.scene_policy()))
}

#[cfg(test)]
mod tests;
