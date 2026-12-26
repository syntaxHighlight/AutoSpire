//! Fixed workers, one credit per submitted handle until its result is taken.
//! The caller retains all pointees until take or exclusive close. Only the
//! cancellation flag can be touched concurrently, via training_cancel.
use super::{fail, last_error, session, Vocabulary};
use crate::SimHandle;
use parking_lot::{Condvar, Mutex, MutexGuard};
use session::View;
use std::collections::{HashMap, VecDeque};
use std::ffi::c_char;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Job {
    pub(super) handle: *mut SimHandle,
    pub(super) v: *const Vocabulary,
    pub(super) before: *const View, // null for reset
    pub(super) route: usize,
    pub(super) character: *const c_char,
    pub(super) seed: *const c_char,
    pub(super) ascension: u8,
    pub(super) privileged: bool,
    pub(super) cancel: *const AtomicBool,
    pub(super) timeout_ms: u64,
    pub(super) out: *mut View,
    pub(super) error: *mut c_char,
    pub(super) error_capacity: usize,
    pub(super) trajectory: *mut super::trajectory::Trajectory,
    pub(super) logp: f64,
    pub(super) inline_scene: bool,
    pub(super) record_steps: bool,
    pub(super) need_successor: bool,
    pub(super) skip_nonterminal_settle: bool,
    pub(super) scene_depth: usize,
    pub(super) before_layout: *const super::scene::Layout,
    pub(super) out_opening: *mut Option<Arc<super::scene::CompiledLayout>>,
    pub(super) out_settled: *mut Option<Box<super::settle::SettledNative>>,
}

// SAFETY: The caller lends one training-only handle and unique output/error
// buffers to this pool. The mutex serializes handoff and only one worker gets
// the handle. All Rc owners of the campaign's ModifierArena move together:
// session's ClearActiveGuard releases the thread-local ACTIVE clone before
// completion. Inputs (including the published View) are immutable. No Send
// implementation for SimHandle itself is implied.
unsafe impl Send for Job {}

#[repr(C)]
pub struct Done {
    pub(super) handle: *mut SimHandle,
    pub(super) ok: bool,
    pub(super) panicked: bool,
}

pub(crate) unsafe fn training_cancel(cancel: *const AtomicBool) {
    (*cancel).store(true, Ordering::Release);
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

#[cfg(test)]
pub(crate) unsafe fn training_pool_peak_bytes(pool: *const Pool) -> usize {
    (&*pool).queue.budget.usage.lock().peak
}

#[cfg(test)]
pub(crate) unsafe fn training_pool_live_bytes(pool: *const Pool) -> usize {
    (&*pool).queue.budget.usage.lock().live
}

impl Job {
    fn invalid(&self) -> bool {
        self.handle.is_null()
            || self.v.is_null()
            || self.cancel.is_null()
            || self.out.is_null()
            || self.error.is_null()
            || self.error_capacity == 0
            || (self.before.is_null() && (self.character.is_null() || self.seed.is_null()))
    }

    unsafe fn run(self, budget: &Arc<Budget>) -> bool {
        struct FrameDropGuard(*mut View, bool);
        impl Drop for FrameDropGuard {
            fn drop(&mut self) {
                if self.1 {
                    unsafe { session::training_drop_frame(self.0) };
                }
            }
        }
        let mut frame_guard = FrameDropGuard(self.out, false);
        let ok = if !self.trajectory.is_null()
            && (self.before.is_null() || !(*self.trajectory).accepts(&*self.before, self.logp))
        {
            fail("Non-contiguous native trajectory or invalid probability".into());
            false
        } else if (*self.cancel).load(Ordering::Acquire) {
            fail("Training job cancelled before execution".into());
            false
        } else if self.before.is_null() {
            session::training_reset(
                self.handle,
                self.v,
                self.character,
                self.seed,
                self.ascension,
                self.privileged,
                self.cancel,
                self.timeout_ms,
                self.out,
            )
        } else {
            session::training_advance(
                self.handle,
                self.v,
                self.before,
                self.route,
                self.cancel,
                self.timeout_ms,
                self.out,
            )
        };
        // The entire round may be pinned until the learner runs. Bound a
        // temporary wait so permanent overcommit cannot deadlock the round.
        let wait = Duration::from_millis(self.timeout_ms.min(1000));
        let mut ok = ok && (*self.out).charge(budget, &*self.cancel, wait);
        // A rejected charge has already released the raw Arc.
        frame_guard.1 = ok;
        if ok && self.inline_scene {
            // Without a trajectory only a live actor decision needs a layout.
            let scene_res: Result<(), String> = if !self.record_steps
                && (self.skip_nonterminal_settle || (*self.out).outcome != 0)
            {
                Ok(())
            } else if self.before.is_null() || !self.record_steps {
                if !self.out_opening.is_null() {
                    let after = &*(*self.out).owner;
                    super::scene::CompiledLayout::root(&after.frame, &after.scene_policy, self.scene_depth)
                        .and_then(|s| {
                            s.publish(after)
                                .ok_or_else(|| "Native frame budget exceeded by opening scene allocation".into())
                        })
                        .map(|layout| {
                            *self.out_opening = Some(layout);
                        })
                } else {
                    Ok(())
                }
            } else if !self.before_layout.is_null()
                && !self.out_settled.is_null()
                && (!self.skip_nonterminal_settle || (*self.out).outcome != 0)
            {
                super::settle::settle_native_step(
                    &*(*self.before).owner,
                    &*(*self.out).owner,
                    &*self.before_layout,
                    self.scene_depth,
                    self.route,
                    self.need_successor,
                )
                .map(|settled| {
                    *self.out_settled = Some(Box::new(settled));
                })
            } else {
                Ok(())
            };
            if let Err(err) = scene_res {
                fail(err);
                ok = false;
            }
        }
        if ok && !self.trajectory.is_null() {
            (*self.trajectory).push(
                &*self.before,
                self.route,
                super::trajectory::retain(&*self.out),
                self.logp,
            );
        }
        if ok {
            frame_guard.1 = false;
        } else {
            // Drop any produced frame before reporting failure.
            drop(frame_guard);
            // Copy thread-local diagnostics before this worker starts its next job.
            let message = last_error();
            let mut n = message.len().min(self.error_capacity - 1);
            while !message.is_char_boundary(n) {
                n -= 1;
            }
            std::ptr::copy_nonoverlapping(message.as_ptr(), self.error.cast(), n);
            self.error.add(n).write(0);
        }
        ok
    }
}

#[derive(Default)]
struct State {
    stopped: bool,
    rollout_failure: bool,
    active_limit: usize,
    running: usize,
    jobs: HashMap<usize, Job>,
    pending: VecDeque<usize>,
    ready: VecDeque<(usize, bool, bool)>,
}

#[derive(Default)]
struct Queue {
    budget: Arc<Budget>,
    state: Mutex<State>,
    work: Condvar,
    results: Condvar,
}

pub(super) enum Wait {
    // Session requests must each return their borrow, even after cancellation.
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
            while !state.stopped
                && (state.pending.is_empty() || state.running >= state.active_limit)
            {
                self.work.wait(&mut state);
            }
            if state.stopped && state.pending.is_empty() {
                return;
            }
            let Some(id) = state.pending.pop_front() else {
                return;
            };
            state.running += 1;
            let job = state.jobs[&id];
            drop(state);
            let (ok, panicked) = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(
                || unsafe { job.run(&self.budget) },
            )) {
                Ok(ok) => (ok, false),
                Err(payload) => {
                    if !job.error.is_null() && job.error_capacity > 0 {
                        let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                            *s
                        } else if let Some(s) = payload.downcast_ref::<String>() {
                            s.as_str()
                        } else {
                            "native pool worker panicked"
                        };
                        unsafe {
                            let mut n = msg.len().min(job.error_capacity - 1);
                            while !msg.is_char_boundary(n) {
                                n -= 1;
                            }
                            std::ptr::copy_nonoverlapping(
                                msg.as_ptr(),
                                job.error.cast::<u8>(),
                                n,
                            );
                            *job.error.add(n) = 0;
                        }
                    }
                    (false, true)
                }
            };
            {
                let mut state = self.state.lock();
                state.running -= 1;
                state.ready.push_back((id, ok, panicked));
                if !state.pending.is_empty() && state.running < state.active_limit {
                    self.work.notify_one();
                }
            }
            self.results.notify_one();
        }
    }

    fn stop(&self) {
        let mut state = self.state.lock();
        state.stopped = true;
        for job in state.jobs.values() {
            unsafe { training_cancel(job.cancel) };
        }
        // Workers still publish a completion for every cancelled job.
        self.work.notify_all();
        self.results.notify_all();
        self.budget.released.notify_all();
    }

    fn wait_for_results(&self, state: &mut MutexGuard<'_, State>, wait: Wait) {
        let start = Instant::now();
        while state.ready.is_empty() && !state.jobs.is_empty() && !state.rollout_failure {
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
    pub(super) fn create_arc(workers: usize, capacity: usize, budget: usize) -> Result<Arc<Self>, String> {
        if workers == 0 || capacity == 0 || budget == 0 {
            let msg = "Pool workers, capacity and frame budget must be positive".to_string();
            fail(msg.clone());
            return Err(msg);
        }
        let queue = Arc::new(Queue {
            budget: Arc::new(Budget {
                limit: budget,
                ..Budget::default()
            }),
            state: Mutex::new(State {
                active_limit: workers,
                ..State::default()
            }),
            ..Queue::default()
        });
        let mut threads = Vec::with_capacity(workers);
        for _ in 0..workers {
            let q = queue.clone();
            match thread::Builder::new().spawn(move || q.work()) {
                Ok(worker) => threads.push(worker),
                Err(err) => {
                    let msg = err.to_string();
                    fail(msg.clone());
                    queue.stop();
                    for w in threads.drain(..) {
                        let _ = w.join();
                    }
                    return Err(msg);
                }
            }
        }
        Ok(Arc::new(Self {
            queue,
            capacity,
            threads: Mutex::new(threads),
        }))
    }

    pub(super) fn set_active_limit(&self, limit: usize) {
        let num_threads = self.threads.lock().len().max(1);
        let clamped = limit.clamp(1, num_threads);
        let mut state = self.queue.state.lock();
        if state.active_limit != clamped {
            state.active_limit = clamped;
            self.queue.work.notify_all();
        }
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
        let ready: Vec<_> = state.ready.drain(..).collect();
        for (id, ok, _panicked) in ready {
            if ok {
                if let Some(job) = state.jobs.remove(&id) {
                    unsafe {
                        if !job.out_settled.is_null() {
                            (*job.out_settled).take();
                        }
                        session::training_drop_frame(job.out);
                    }
                }
            }
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(test)]
pub(crate) fn training_pool_new(workers: usize, capacity: usize, budget: usize) -> *mut Pool {
    match Pool::create_arc(workers, capacity, budget) {
        Ok(arc) => Arc::into_raw(arc) as *mut Pool,
        Err(_) => std::ptr::null_mut(),
    }
}

pub(crate) unsafe fn training_pool_submit(
    pool: *const Pool,
    jobs: *const Job,
    count: usize,
) -> bool {
    let pool = &*pool;
    let mut state = pool.queue.state.lock();
    if state.stopped {
        fail("Training pool stopped".into());
        return false;
    }
    if count > pool.capacity - state.jobs.len() {
        fail("Training pool capacity exhausted".into());
        return false;
    }
    if count == 0 {
        return true;
    }
    let batch = std::slice::from_raw_parts(jobs, count);
    for (i, job) in batch.iter().enumerate() {
        let id = job.handle as usize;
        if job.invalid()
            || state.jobs.contains_key(&id)
        {
            for prior in &batch[..i] {
                state.jobs.remove(&(prior.handle as usize));
            }
            fail("Invalid or duplicate training job".into());
            return false;
        }
        state.jobs.insert(id, *job);
    }
    state
        .pending
        .extend(batch.iter().map(|j| j.handle as usize));
    drop(state);
    if count == 1 {
        pool.queue.work.notify_one();
    } else {
        pool.queue.work.notify_all();
    }
    true
}

#[cfg(test)]
pub(crate) unsafe fn training_pool_take(
    pool: *const Pool,
    out: *mut Done,
    capacity: usize,
) -> usize {
    take(&*pool, out, capacity, Wait::Drain)
}

pub(super) unsafe fn take(pool: &Pool, out: *mut Done, capacity: usize, wait: Wait) -> usize {
    let queue = &pool.queue;
    let mut state = queue.state.lock();
    if capacity != 0 {
        queue.wait_for_results(&mut state, wait);
    }
    let n = capacity.min(state.ready.len());
    for i in 0..n {
        let (id, ok, panicked) = state.ready.pop_front().unwrap();
        let job = state.jobs.remove(&id).unwrap();
        out.add(i).write(Done {
            handle: job.handle,
            ok,
            panicked,
        });
    }
    if state.jobs.is_empty() {
        queue.results.notify_all();
    }
    n
}

#[cfg(test)]
pub(crate) unsafe fn training_pool_stop(pool: *const Pool) {
    (*pool).queue.stop();
}

// Exclusive destruction: concurrent clients call stop first, then join takers.
#[cfg(test)]
pub(crate) unsafe fn training_pool_close(pool: *mut Pool) {
    drop(Arc::from_raw(pool));
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CStr;
    use std::mem::MaybeUninit;
    use std::ptr::null;

    struct Request {
        handle: *mut SimHandle,
        cancel: AtomicBool,
        view: MaybeUninit<View>,
        error: [c_char; 128],
    }

    impl Request {
        fn new() -> Self {
            Self {
                handle: crate::sim_create(0),
                cancel: AtomicBool::new(false),
                view: MaybeUninit::uninit(),
                error: [0; 128],
            }
        }

        fn job(&mut self, v: &Vocabulary) -> Job {
            Job {
                handle: self.handle,
                v,
                before: null(),
                route: 0,
                // Invalid UTF-8 fails in reset before running a game.
                character: c"\xff".as_ptr(),
                seed: c"seed".as_ptr(),
                ascension: 0,
                privileged: false,
                cancel: &self.cancel,
                timeout_ms: 0,
                out: self.view.as_mut_ptr(),
                error: self.error.as_mut_ptr(),
                error_capacity: self.error.len(),
                trajectory: std::ptr::null_mut(),
                logp: 0.0,
                inline_scene: false,
                record_steps: true,
                need_successor: true,
                skip_nonterminal_settle: false,
                scene_depth: 0,
                before_layout: std::ptr::null(),
                out_opening: std::ptr::null_mut(),
                out_settled: std::ptr::null_mut(),
            }
        }
    }

    impl Drop for Request {
        fn drop(&mut self) {
            crate::sim_destroy(self.handle);
        }
    }

    #[test]
    fn stop_wakes_a_rollout_before_any_worker_returns() {
        let v = Vocabulary::default();
        let mut request = Request::new();
        let pool = Pool {
            queue: Arc::default(),
            capacity: 1,
            threads: Mutex::new(Vec::new()),
        };
        assert!(unsafe { training_pool_submit(&pool, &request.job(&v), 1) });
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
            unsafe { training_pool_stop(&pool) };
            let wake = result.recv_timeout(Duration::from_secs(2));
            if wake.is_err() {
                // Unblock the scoped thread even if the stop predicate regresses.
                pool.set_rollout_failure(true);
            }
            wake.expect("blocked waiting for a completion after stop");
        });
        assert!(request.cancel.load(Ordering::Acquire));
        assert_eq!(pool.queue.state.lock().jobs.len(), 1);
    }

    #[test]
    fn scheduler_failure_interrupts_a_wait_with_unfinished_jobs() {
        let v = Vocabulary::default();
        let mut request = Request::new();
        // No workers: only the scheduler can unblock this take.
        let pool = Pool {
            queue: Arc::default(),
            capacity: 1,
            threads: Mutex::new(Vec::new()),
        };
        assert!(unsafe { training_pool_submit(&pool, &request.job(&v), 1) });
        let wait = || {
            let mut done = MaybeUninit::uninit();
            let start = Instant::now();
            let timeout = Wait::Timed(Duration::from_secs(2));
            assert_eq!(unsafe { take(&pool, done.as_mut_ptr(), 1, timeout) }, 0);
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
        assert_eq!(pool.queue.state.lock().jobs.len(), 1);
        pool.set_active_limit(1);
        assert_eq!(pool.queue.state.lock().active_limit, 1);
        pool.set_active_limit(8);
        assert_eq!(pool.queue.state.lock().active_limit, pool.threads.lock().len().max(1));
    }

    #[test]
    fn submission_is_atomic_and_take_releases_capacity() {
        let v = Vocabulary::default();
        let mut a = Request::new();
        let mut b = Request::new();
        let mut c = Request::new();
        let jobs = [a.job(&v), b.job(&v)];
        let next = c.job(&v);
        let mut done = MaybeUninit::uninit();
        unsafe {
            let pool = training_pool_new(1, 2, 1024);
            assert!(!pool.is_null());
            training_cancel(jobs[0].cancel);
            assert!(!training_pool_submit(pool, [jobs[0]; 2].as_ptr(), 2));
            assert!(training_pool_submit(pool, jobs.as_ptr(), 2));
            assert!(!training_pool_submit(pool, &next, 1));
            assert_eq!(training_pool_take(pool, done.as_mut_ptr(), 1), 1);
            assert_eq!(done.assume_init_ref().handle, a.handle);
            assert!(!done.assume_init_ref().ok);
            assert!(!training_pool_submit(pool, &jobs[1], 1));
            assert!(training_pool_submit(pool, &next, 1));
            for handle in [b.handle, c.handle] {
                assert_eq!(training_pool_take(pool, done.as_mut_ptr(), 1), 1);
                assert_eq!(done.assume_init_ref().handle, handle);
                assert!(!done.assume_init_ref().ok);
            }
            assert_eq!(training_pool_take(pool, done.as_mut_ptr(), 1), 0);
            training_pool_close(pool);
            assert!(CStr::from_ptr(a.error.as_ptr())
                .to_str()
                .unwrap()
                .contains("cancelled"));
            assert!(CStr::from_ptr(b.error.as_ptr())
                .to_str()
                .unwrap()
                .contains("utf-8"));
        }
    }

    #[test]
    fn stop_rejects_refills_and_close_drains_untaken_jobs() {
        let v = Vocabulary::default();
        let mut requests: Vec<_> = (0..16).map(|_| Request::new()).collect();
        let jobs: Vec<_> = requests.iter_mut().map(|request| request.job(&v)).collect();
        unsafe {
            let pool = training_pool_new(2, jobs.len() + 1, 1024);
            assert!(!pool.is_null());
            assert!(training_pool_submit(pool, jobs.as_ptr(), jobs.len()));
            training_pool_stop(pool);
            assert!(!training_pool_submit(pool, null(), 0));
            training_pool_close(pool);
        }
        for request in requests {
            assert!(request.cancel.load(Ordering::Acquire));
            assert_ne!(request.error[0], 0);
        }
    }
}

impl Pool {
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
        let pool = training_pool_new(1, 2, 1024);
        assert!(!pool.is_null());
        unsafe {
            let p = &mut *pool;
            // Spawn a panicking worker thread in the pool's thread list to verify Drop
            // does not panic on join().
            p.threads.lock().push(thread::spawn(|| panic!("simulated worker panic")));
            training_pool_close(pool);
        }
    }
}
