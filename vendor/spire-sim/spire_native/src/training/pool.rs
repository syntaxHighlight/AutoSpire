//! Fixed workers, one credit per submitted slot until its result is taken.
//! Workers exclusively own each `OwnedSimHandle` while a job is in flight and
//! return it inside `Done` upon completion. Cancellation is coordinated via
//! shared `Arc<AtomicBool>`.
use super::{
    scene::CompiledLayout,
    session::{self, Publication, Published},
    settle::SettledNative,
    Vocabulary,
};
use crate::OwnedSimHandle;
use parking_lot::{Condvar, Mutex, MutexGuard};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

pub(super) enum JobKind {
    Reset {
        character: String,
        seed: String,
        ascension: u8,
        privileged: bool,
        prefix: Vec<usize>,
    },
    Advance {
        before: Arc<Published>,
        route: usize,
    },
    ForkAdvance {
        character: String,
        seed: String,
        ascension: u8,
        privileged: bool,
        before: Arc<Published>,
        prefix: Vec<usize>,
        route: usize,
    },
}

pub(super) struct Job {
    pub(super) slot_id: usize,
    pub(super) handle: OwnedSimHandle,
    pub(super) vocab: Arc<Vocabulary>,
    pub(super) cancel: Arc<AtomicBool>,
    pub(super) kind: JobKind,
    pub(super) timeout_ms: u64,
    pub(super) inline_scene: bool,
    pub(super) record_steps: bool,
    pub(super) skip_nonterminal_settle: bool,
    pub(super) scene_depth: usize,
    pub(super) before_layout: Option<Arc<CompiledLayout>>,
}

pub(super) struct StepOutcome {
    pub(super) publication: Publication,
    pub(super) opening: Option<Arc<CompiledLayout>>,
    pub(super) settled: Option<Box<SettledNative>>,
}

pub(super) struct Done {
    pub(super) slot_id: usize,
    pub(super) handle: Option<OwnedSimHandle>,
    pub(super) result: Result<StepOutcome, String>,
    pub(super) panicked: bool,
}

#[derive(Default)]
pub(super) struct Budget {
    retired: AtomicBool,
    limit: usize,
    usage: Mutex<Usage>,
    released: Condvar,
}

#[derive(Default)]
struct Usage {
    live: usize,
    peak: usize,
}

pub(super) struct Charge {
    budget: Arc<Budget>,
    bytes: usize,
}

impl Charge {
    pub(super) fn additional(&self, bytes: usize) -> Option<Self> {
        // The requesting frame is already pinned until round completion.
        // Waiting here could block the consumer that must release the round.
        self.budget
            .reserve(bytes, &AtomicBool::new(false), Duration::ZERO)
    }

    pub(super) fn split(&mut self, bytes: usize) -> Self {
        self.bytes -= bytes;
        Self {
            budget: self.budget.clone(),
            bytes,
        }
    }
}

impl Budget {
    // Only the last round owner may retire a budget. All its workers are
    // joined and no future charges or statistics readers are possible.
    pub(super) fn retire(&self) {
        self.retired.store(true, Ordering::Relaxed);
    }

    pub(super) fn reserve(
        self: &Arc<Self>,
        bytes: usize,
        cancel: &AtomicBool,
        wait: Duration,
    ) -> Option<Charge> {
        if bytes > self.limit {
            return None;
        }
        let mut usage = self.usage.lock();
        if bytes > self.limit - usage.live {
            let started = Instant::now();
            while bytes > self.limit - usage.live {
                let remaining = wait.checked_sub(started.elapsed())?;
                if remaining.is_zero() || cancel.load(Ordering::Acquire) {
                    return None;
                }
                // A single request can be cancelled without stopping the pool.
                let poll = remaining.min(Duration::from_millis(10));
                self.released.wait_for(&mut usage, poll);
            }
        }
        usage.live += bytes;
        usage.peak = usage.peak.max(usage.live);
        Some(Charge {
            budget: self.clone(),
            bytes,
        })
    }
}

impl Drop for Charge {
    fn drop(&mut self) {
        if self.budget.retired.load(Ordering::Relaxed) {
            return;
        }
        let mut usage = self.budget.usage.lock();
        usage.live -= self.bytes;
        self.budget.released.notify_all();
    }
}

impl Job {
    fn run(mut self, budget: &Arc<Budget>) -> (OwnedSimHandle, Result<StepOutcome, String>) {
        let res = self.execute(budget);
        (self.handle, res)
    }

    fn execute(&mut self, budget: &Arc<Budget>) -> Result<StepOutcome, String> {
        if self.cancel.load(Ordering::Acquire) {
            return Err("Training job cancelled before execution".into());
        }
        let mut publication = match &self.kind {
            JobKind::Reset {
                character,
                seed,
                ascension,
                privileged,
                prefix,
            } => session::training_reset(
                &mut self.handle,
                &self.vocab,
                character,
                seed,
                *ascension,
                *privileged,
                prefix,
                &self.cancel,
                self.timeout_ms,
            )?,
            JobKind::Advance { before, route } => session::training_advance(
                &mut self.handle,
                &self.vocab,
                before,
                *route,
                &self.cancel,
                self.timeout_ms,
            )?,
            JobKind::ForkAdvance {
                character,
                seed,
                ascension,
                privileged,
                before,
                prefix,
                route,
            } => session::training_fork_advance(
                &mut self.handle,
                &self.vocab,
                character,
                seed,
                *ascension,
                *privileged,
                before,
                prefix,
                *route,
                &self.cancel,
                self.timeout_ms,
            )?,
        };

        // The entire round may be pinned until the learner runs. Bound a
        // temporary wait so permanent overcommit cannot deadlock the round.
        let wait = Duration::from_millis(self.timeout_ms.min(1000));
        publication.charge(budget, &self.cancel, wait)?;

        let mut opening = None;
        let mut settled = None;
        if self.inline_scene {
            let before_and_route = match &self.kind {
                JobKind::Reset { .. } => None,
                JobKind::Advance { before, route } => Some((before, *route)),
                JobKind::ForkAdvance { before, route, .. } => Some((before, *route)),
            };
            // Without a trajectory only a live actor decision needs a layout.
            if !self.record_steps
                && (self.skip_nonterminal_settle || publication.view.outcome != 0)
            {
                // No layout needed.
            } else if before_and_route.is_none() || !self.record_steps {
                let after = &publication.published;
                let layout =
                    CompiledLayout::root(&after.frame, &after.scene_policy, self.scene_depth)?
                        .publish(after)
                        .ok_or_else(|| {
                            "Native frame budget exceeded by opening scene allocation".to_string()
                        })?;
                opening = Some(layout);
            } else if let (Some((before, route)), Some(before_layout)) =
                (before_and_route, self.before_layout.as_ref())
            {
                if !self.skip_nonterminal_settle || publication.view.outcome != 0 {
                    let s = super::settle::settle_native_step(
                        before,
                        &publication.published,
                        &before_layout.layout,
                        self.scene_depth,
                        route,
                    )?;
                    settled = Some(Box::new(s));
                }
            }
        }

        Ok(StepOutcome {
            publication,
            opening,
            settled,
        })
    }
}

#[derive(Default)]
struct State {
    stopped: bool,
    rollout_failure: bool,
    /// Tracks every in-flight slot (pending, executing, or ready-untaken) with its cancel flag.
    in_flight: HashMap<usize, Arc<AtomicBool>>,
    pending: VecDeque<Job>,
    ready: VecDeque<Done>,
}

#[derive(Default)]
struct Queue {
    budget: Arc<Budget>,
    state: Mutex<State>,
    work: Condvar,
    results: Condvar,
}

pub(super) enum Wait {
    // Session requests must each return their completion, even after cancellation.
    #[cfg(test)]
    Drain,
    // A rollout can leave unfinished jobs with the pool for exclusive close.
    First,
    Timed(Duration),
}

impl Queue {
    fn work(&self) {
        loop {
            let mut state = self.state.lock();
            while !state.stopped && state.pending.is_empty() {
                self.work.wait(&mut state);
            }
            if state.stopped && state.pending.is_empty() {
                return;
            }
            let Some(job) = state.pending.pop_front() else {
                return;
            };
            drop(state);

            let slot_id = job.slot_id;
            let done = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                job.run(&self.budget)
            })) {
                Ok((handle, result)) => Done {
                    slot_id,
                    handle: Some(handle),
                    result,
                    panicked: false,
                },
                Err(payload) => {
                    let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                        (*s).to_string()
                    } else if let Some(s) = payload.downcast_ref::<String>() {
                        s.clone()
                    } else {
                        "native pool worker panicked".to_string()
                    };
                    Done {
                        slot_id,
                        handle: None,
                        result: Err(msg),
                        panicked: true,
                    }
                }
            };
            {
                let mut state = self.state.lock();
                state.ready.push_back(done);
            }
            self.results.notify_one();
        }
    }

    fn stop(&self) {
        let mut state = self.state.lock();
        state.stopped = true;
        for cancel in state.in_flight.values() {
            cancel.store(true, Ordering::Release);
        }
        // Workers still publish a completion for every cancelled job.
        self.work.notify_all();
        self.results.notify_all();
        self.budget.released.notify_all();
    }

    fn wait_for_results(&self, state: &mut MutexGuard<'_, State>, wait: Wait) {
        let start = Instant::now();
        while state.ready.is_empty() && !state.in_flight.is_empty() && !state.rollout_failure {
            #[cfg(test)]
            let drain = matches!(wait, Wait::Drain);
            #[cfg(not(test))]
            let drain = false;
            if state.stopped && !drain {
                break;
            }
            if let Wait::Timed(timeout) = wait {
                let remaining = timeout.saturating_sub(start.elapsed());
                if remaining.is_zero() {
                    break;
                }
                self.results.wait_for(state, remaining);
            } else {
                self.results.wait(state);
            }
        }
    }
}

pub struct Pool {
    queue: Arc<Queue>,
    capacity: usize,
    threads: Mutex<Vec<JoinHandle<()>>>,
}

impl Pool {
    pub(super) fn create_arc(
        workers: usize,
        capacity: usize,
        budget: usize,
    ) -> Result<Arc<Self>, String> {
        if workers == 0 || capacity == 0 || budget == 0 {
            return Err("Pool workers, capacity and frame budget must be positive".into());
        }
        let queue = Arc::new(Queue {
            budget: Arc::new(Budget {
                limit: budget,
                ..Budget::default()
            }),
            ..Queue::default()
        });
        let mut threads = Vec::with_capacity(workers);
        for _ in 0..workers {
            let q = queue.clone();
            match thread::Builder::new().spawn(move || q.work()) {
                Ok(worker) => threads.push(worker),
                Err(err) => {
                    queue.stop();
                    for w in threads.drain(..) {
                        let _ = w.join();
                    }
                    return Err(err.to_string());
                }
            }
        }
        Ok(Arc::new(Self {
            queue,
            capacity,
            threads: Mutex::new(threads),
        }))
    }

    pub(super) fn live_bytes(&self) -> usize {
        self.queue.budget.usage.lock().live
    }

    pub(super) fn peak_bytes(&self) -> usize {
        self.queue.budget.usage.lock().peak
    }

    pub(super) fn stop(&self) {
        self.queue.stop();
    }

    pub(super) fn shutdown(&self) {
        self.queue.stop();
        let workers: Vec<_> = self.threads.lock().drain(..).collect();
        for worker in workers {
            let _ = worker.join();
        }
        let mut state = self.queue.state.lock();
        state.pending.clear();
        state.ready.clear();
        state.in_flight.clear();
    }

    // Some failures finish synchronously in the scheduler. Check this flag
    // under the results mutex so a notification before take cannot be lost.
    pub(super) fn set_rollout_failure(&self, pending: bool) {
        self.queue.state.lock().rollout_failure = pending;
        if pending {
            self.queue.results.notify_all();
        }
    }

    pub(super) fn budget(&self) -> &Arc<Budget> {
        &self.queue.budget
    }

    pub(super) fn submit(&self, jobs: Vec<Job>) -> Result<(), (String, Vec<Job>)> {
        if jobs.is_empty() {
            return Ok(());
        }
        let mut state = self.queue.state.lock();
        if state.stopped {
            return Err(("Training pool stopped".into(), jobs));
        }
        if jobs.len() > self.capacity - state.in_flight.len() {
            return Err(("Training pool capacity exhausted".into(), jobs));
        }
        for (i, job) in jobs.iter().enumerate() {
            if state.in_flight.contains_key(&job.slot_id)
                || jobs[..i].iter().any(|prev| prev.slot_id == job.slot_id)
            {
                return Err(("Invalid or duplicate training job".into(), jobs));
            }
        }
        let count = jobs.len();
        for job in jobs {
            state.in_flight.insert(job.slot_id, Arc::clone(&job.cancel));
            state.pending.push_back(job);
        }
        drop(state);
        if count == 1 {
            self.queue.work.notify_one();
        } else {
            self.queue.work.notify_all();
        }
        Ok(())
    }

    pub(super) fn take(&self, out: &mut Vec<Done>, capacity: usize, wait: Wait) -> usize {
        let queue = &self.queue;
        let mut state = queue.state.lock();
        if capacity != 0 {
            queue.wait_for_results(&mut state, wait);
        }
        let n = capacity.min(state.ready.len());
        for _ in 0..n {
            let done = state.ready.pop_front().unwrap();
            state.in_flight.remove(&done.slot_id);
            out.push(done);
        }
        if state.in_flight.is_empty() {
            queue.results.notify_all();
        }
        n
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn failing_job(slot_id: usize, vocab: &Arc<Vocabulary>, cancel: &Arc<AtomicBool>) -> Job {
        Job {
            slot_id,
            handle: OwnedSimHandle::new(false),
            vocab: Arc::clone(vocab),
            cancel: Arc::clone(cancel),
            kind: JobKind::Reset {
                character: "Ironclad".into(),
                seed: "seed".into(),
                // Invalid ascension fails in reset before running a game.
                ascension: 99,
                privileged: false,
                prefix: Vec::new(),
            },
            timeout_ms: 0,
            inline_scene: false,
            record_steps: true,
            skip_nonterminal_settle: false,
            scene_depth: 0,
            before_layout: None,
        }
    }

    #[test]
    fn stop_wakes_a_rollout_before_any_worker_returns() {
        let v = Arc::new(Vocabulary::default());
        let cancel = Arc::new(AtomicBool::new(false));
        let pool = Pool {
            queue: Arc::default(),
            capacity: 1,
            threads: Mutex::new(Vec::new()),
        };
        assert!(pool.submit(vec![failing_job(0, &v, &cancel)]).is_ok());
        let (entered, waiting) = std::sync::mpsc::sync_channel(0);
        let (returned, result) = std::sync::mpsc::channel();
        thread::scope(|scope| {
            scope.spawn(|| {
                let mut state = pool.queue.state.lock();
                // Stop cannot acquire the mutex until wait releases it.
                entered.send(()).unwrap();
                pool.queue.wait_for_results(&mut state, Wait::First);
                returned.send(()).unwrap();
            });
            waiting.recv().unwrap();
            pool.stop();
            let wake = result.recv_timeout(Duration::from_secs(2));
            if wake.is_err() {
                // Unblock the scoped thread even if the stop predicate regresses.
                pool.set_rollout_failure(true);
            }
            wake.expect("blocked waiting for a completion after stop");
        });
        assert!(cancel.load(Ordering::Acquire));
        assert_eq!(pool.queue.state.lock().in_flight.len(), 1);
    }

    #[test]
    fn scheduler_failure_interrupts_a_wait_with_unfinished_jobs() {
        let v = Arc::new(Vocabulary::default());
        let cancel = Arc::new(AtomicBool::new(false));
        // No workers: only the scheduler can unblock this take.
        let pool = Pool {
            queue: Arc::default(),
            capacity: 1,
            threads: Mutex::new(Vec::new()),
        };
        assert!(pool.submit(vec![failing_job(0, &v, &cancel)]).is_ok());
        let wait = || {
            let mut done = Vec::new();
            let start = Instant::now();
            let timeout = Wait::Timed(Duration::from_secs(2));
            assert_eq!(pool.take(&mut done, 1, timeout), 0);
            assert!(start.elapsed() < Duration::from_secs(1));
        };
        thread::scope(|scope| {
            let waiter = scope.spawn(wait);
            thread::sleep(Duration::from_millis(10));
            assert!(!waiter.is_finished());
            pool.set_rollout_failure(true);
        });
        // Also cover notification just before entering the wait.
        wait();
        pool.set_rollout_failure(false);
        assert_eq!(pool.queue.state.lock().in_flight.len(), 1);
    }

    #[test]
    fn submission_is_atomic_and_take_releases_capacity() {
        let v = Arc::new(Vocabulary::default());
        let cancel_a = Arc::new(AtomicBool::new(true));
        let cancel_b = Arc::new(AtomicBool::new(false));
        let cancel_c = Arc::new(AtomicBool::new(false));

        let pool = Pool::create_arc(1, 2, 1024).unwrap();
        // Duplicate slot_id in one batch is rejected atomically.
        assert!(pool
            .submit(vec![
                failing_job(0, &v, &cancel_a),
                failing_job(0, &v, &cancel_b),
            ])
            .is_err());
        assert!(pool
            .submit(vec![
                failing_job(0, &v, &cancel_a),
                failing_job(1, &v, &cancel_b),
            ])
            .is_ok());
        // Capacity exhausted.
        assert!(pool.submit(vec![failing_job(2, &v, &cancel_c)]).is_err());

        let mut done = Vec::new();
        assert_eq!(pool.take(&mut done, 1, Wait::Drain), 1);
        let first = done.pop().unwrap();
        assert_eq!(first.slot_id, 0);
        let err_a = first.result.err().unwrap();
        assert!(err_a.contains("cancelled"));

        // Duplicate in-flight slot 1 rejected, new slot 2 accepted.
        assert!(pool.submit(vec![failing_job(1, &v, &cancel_b)]).is_err());
        assert!(pool.submit(vec![failing_job(2, &v, &cancel_c)]).is_ok());

        for expected_id in [1, 2] {
            assert_eq!(pool.take(&mut done, 1, Wait::Drain), 1);
            let item = done.pop().unwrap();
            assert_eq!(item.slot_id, expected_id);
            assert!(item.result.is_err());
        }
        assert_eq!(pool.take(&mut done, 1, Wait::Drain), 0);
        drop(pool);
    }

    #[test]
    fn stop_rejects_refills_and_close_drains_untaken_jobs() {
        let v = Arc::new(Vocabulary::default());
        let cancels: Vec<_> = (0..16)
            .map(|_| Arc::new(AtomicBool::new(false)))
            .collect();
        let jobs: Vec<_> = cancels
            .iter()
            .enumerate()
            .map(|(i, c)| failing_job(i, &v, c))
            .collect();
        let pool = Pool::create_arc(2, jobs.len() + 1, 1024).unwrap();
        assert!(pool.submit(jobs).is_ok());
        pool.stop();
        assert!(pool.submit(vec![failing_job(99, &v, &Arc::new(AtomicBool::new(false)))]).is_err());
        drop(pool);
        for c in cancels {
            assert!(c.load(Ordering::Acquire));
        }
    }
}

#[cfg(test)]
mod pressure_tests {
    use super::*;

    #[test]
    fn one_release_resumes_a_blocked_publication() {
        let pool = Arc::new(Budget {
            limit: 100,
            ..Budget::default()
        });
        let cancel = AtomicBool::new(false);
        let held = pool.reserve(99, &cancel, Duration::ZERO).unwrap();
        assert!(pool.reserve(2, &cancel, Duration::ZERO).is_none());
        assert!(pool
            .reserve(2, &AtomicBool::new(true), Duration::from_secs(10))
            .is_none());
        thread::scope(|scope| {
            let waiter = scope.spawn(|| pool.reserve(50, &cancel, Duration::from_secs(1)));
            thread::sleep(Duration::from_millis(10));
            assert!(!waiter.is_finished());
            drop(held);
            let mut next = waiter.join().unwrap().unwrap();
            let shared = next.split(20);
            drop(next);
            assert_eq!(pool.usage.lock().live, 20);
            drop(shared);
            assert_eq!(pool.usage.lock().live, 0);
        });
    }

    #[test]
    fn worker_panic_is_contained_and_drop_does_not_panic() {
        let pool = Pool::create_arc(1, 2, 1024).unwrap();
        // Spawn a panicking worker thread in the pool's thread list to verify Drop
        // does not panic on join().
        pool.threads
            .lock()
            .push(thread::spawn(|| panic!("simulated worker panic")));
        drop(pool);
    }
}
