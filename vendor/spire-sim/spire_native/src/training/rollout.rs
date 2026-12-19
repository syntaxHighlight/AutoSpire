//! One scheduler per frozen behavior policy. Only slot transitions take the state lock. Workers borrow only the slot's Flight,
//! handle and immutable vocabulary. A take transfers exclusive access back.
use super::{
    fail,
    pool::{self, Job, Pool, Wait},
    session::View,
    training_error,
    trajectory::Trajectory,
    Vocabulary,
};
use crate::{sim_create, sim_destroy, SimHandle};
use crossbeam_channel::{bounded, Sender};
use parking_lot::Mutex;
use std::{
    collections::{HashMap, VecDeque},
    ffi::{c_char, CStr, CString},
    mem::MaybeUninit,
    ptr,
    sync::{atomic::AtomicBool, Arc, OnceLock},
    time::{Duration, Instant},
};

#[repr(C)]
pub struct Start {
    character: *const c_char,
    seed: *const c_char,
    ascension: u8,
}

#[repr(C)]
pub struct Config {
    workers: usize,
    capacity: usize,
    budget: usize,
    timeout_ms: u64,
    max_steps: usize,
    retries: usize,
    privileged: bool,
}

#[repr(C)]
pub struct Output {
    slot: usize,
    attempt: usize,
    position: usize,
    view: *const View,
    trajectory: *const Trajectory,
    failure: *const c_char,
    retry_reason: *const c_char,
}

#[repr(C)]
pub struct Sample {
    slot: usize,
    owner: *const super::session::Published,
    route: usize,
    logp: f64,
    failure: *const c_char,
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct Stats {
    boundaries: usize,
    forced: u64,
    steps: u64,
    submissions: usize,
    peak_jobs: usize,
    live_frame_bytes: usize,
    peak_frame_bytes: usize,
}

// All views, including stale roots held by async consumers after a retry,
// borrow from this one owner. A retired round can't hold simulator handles.
#[derive(Default)]
struct RoundArena {
    // Give each path a stable allocation: the learner may read a terminal
    // trajectory while the scheduler mutates another slot in this vector.
    paths: Vec<Option<Arc<Trajectory>>>,
    retired: Vec<Arc<Trajectory>>,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct ReclaimStats {
    rounds: u64,
    last_ns: u64,
    peak_ns: u64,
}

static RECLAIM_STATS: Mutex<ReclaimStats> = Mutex::new(ReclaimStats {
    rounds: 0,
    last_ns: 0,
    peak_ns: 0,
});

#[no_mangle]
pub extern "C" fn training_rollout_reclaim_stats() -> ReclaimStats {
    *RECLAIM_STATS.lock()
}

impl RoundArena {
    fn active(&mut self, id: usize) -> &mut Trajectory {
        // Only an active slot is writable. Terminal slots never re-enter the pool.
        Arc::get_mut(self.paths[id].as_mut().expect("active trajectory slot")).unwrap()
    }

    fn reclaim(self) {
        let start = Instant::now();
        drop(self);
        let ns = start.elapsed().as_nanos() as u64;
        let mut stats = RECLAIM_STATS.lock();
        stats.rounds += 1;
        stats.last_ns = ns;
        stats.peak_ns = ns.max(stats.peak_ns);
    }

    fn release(self) {
        // Keep deallocation off the last array's finalizer. Bounded backlog:
        // only one round may wait behind the one currently being freed.
        static RECLAIM: OnceLock<Option<Sender<RoundArena>>> = OnceLock::new();
        let sender = RECLAIM.get_or_init(|| {
            let (tx, rx) = bounded::<RoundArena>(1);
            std::thread::Builder::new()
                .name("rollout-reclaim".into())
                .spawn(move || {
                    for arena in rx {
                        arena.reclaim();
                    }
                })
                .ok()
                .map(|_| tx)
        });
        if let Some(sender) = sender {
            if let Err(err) = sender.send(self) {
                err.0.reclaim();
            }
        } else {
            self.reclaim();
        }
    }
}

impl Drop for RoundArena {
    fn drop(&mut self) {
        // Independent trajectories can be freed in parallel. Include worker
        // startup, all destructors and joins in the physical drop timer.
        if self.paths.len() < 32 {
            return;
        }
        let workers = std::thread::available_parallelism().map_or(1, |n| n.get().min(4));
        let chunk = self.paths.len() / workers;
        std::thread::scope(|scope| {
            for i in (1..workers).rev() {
                let paths = self.paths.split_off(i * chunk);
                // On spawn failure the closure (and its paths) drops here.
                let _ = std::thread::Builder::new().spawn_scoped(scope, move || drop(paths));
            }
            self.paths.clear();
        });
    }
}

struct Flight {
    cancel: AtomicBool,
    before: Option<View>,
    out: MaybeUninit<View>,
    error: [c_char; 1024],
    route: usize,
    logp: f64,
}

struct Slot {
    handle: *mut SimHandle,
    character: CString,
    seed: CString,
    ascension: u8,
    flight: Flight,
    attempt: usize,
    position: usize,
    leased: bool,
    failure: Option<CString>,
    retry_reason: Option<CString>,
}

impl Drop for Slot {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            sim_destroy(self.handle);
        }
    }
}

impl Slot {
    fn job(&mut self, vocab: *const Vocabulary, cfg: &Config) -> Job {
        let f = &mut self.flight;
        Job {
            handle: self.handle,
            v: vocab,
            before: f.before.as_ref().map_or(ptr::null(), ptr::from_ref),
            route: f.route,
            character: self.character.as_ptr(),
            seed: self.seed.as_ptr(),
            ascension: self.ascension,
            privileged: cfg.privileged,
            cancel: &f.cancel,
            timeout_ms: cfg.timeout_ms,
            out: f.out.as_mut_ptr(),
            error: f.error.as_mut_ptr(),
            error_capacity: f.error.len(),
            trajectory: ptr::null_mut(),
            logp: f.logp,
        }
    }

    fn accept(&mut self, path: &mut Trajectory, stats: &mut Stats) -> Result<(), String> {
        let f = &mut self.flight;
        // The successful pool completion owns one raw Arc. Transfer ownership
        // to the trajectory before lending out any copy of the View.
        let next = unsafe { f.out.assume_init_read() };
        stats.steps += next.native_steps;
        stats.forced += next.forced_steps;
        let publication = unsafe { Arc::from_raw(next.owner) };
        let confirmed =
            (next.outcome != 0) == publication.frame.operations.is_empty() && next.outcome <= 2;
        if let Some(before) = f.before {
            unsafe { path.push(&before, f.route, publication, f.logp) };
            self.position += 1;
        } else {
            path.boundary = Some(publication);
        }
        f.before = Some(next);
        stats.boundaries += 1;
        if !confirmed {
            return Err("Unconfirmed native boundary".into());
        }
        Ok(())
    }

    fn error(&self) -> String {
        unsafe { CStr::from_ptr(self.flight.error.as_ptr()) }
            .to_string_lossy()
            .into_owned()
    }
}

pub struct Rollout {
    state: Mutex<RolloutState>,
}

struct RolloutState {
    pool: *mut Pool,
    stopped: bool,
    vocab: *const Vocabulary,
    config: Config,
    // Jobs and leased FFI views must remain stable across streaming refills.
    #[allow(clippy::vec_box)]
    slots: Vec<Box<Slot>>,
    ids: HashMap<usize, usize>,
    arena: RoundArena,
    budget: Arc<pool::Budget>,
    ready: VecDeque<usize>,
    next: usize,
    running: usize,
    leased: usize,
    finished: usize,
    stats: Stats,
}

impl RolloutState {
    fn ensure_running(&self) -> Result<(), String> {
        if self.stopped {
            return Err("Native rollout stopped".into());
        }
        Ok(())
    }

    unsafe fn extend(&mut self, starts: &[Start]) -> Result<(), String> {
        self.ensure_running()?;
        for start in starts {
            let id = self.slots.len();
            let handle = sim_create(1);
            self.ids.insert(handle as usize, id);
            self.arena.paths.push(Some(Arc::default()));
            self.slots.push(Box::new(Slot {
                handle,
                character: CStr::from_ptr(start.character).to_owned(),
                seed: CStr::from_ptr(start.seed).to_owned(),
                ascension: start.ascension,
                flight: Flight {
                    cancel: AtomicBool::new(false),
                    before: None,
                    out: MaybeUninit::uninit(),
                    error: [0; 1024],
                    route: 0,
                    logp: 0.,
                },
                attempt: 0,
                position: 0,
                leased: false,
                failure: None,
                retry_reason: None,
            }));
        }
        let mut jobs = Vec::new();
        self.refill(&mut jobs);
        self.dispatch(&jobs)
    }

    fn dispatch(&mut self, jobs: &[Job]) -> Result<(), String> {
        if jobs.is_empty() {
            return Ok(());
        }
        if !unsafe { pool::training_pool_submit(self.pool, jobs.as_ptr(), jobs.len()) } {
            return Err(unsafe { CStr::from_ptr(training_error()) }
                .to_string_lossy()
                .into_owned());
        }
        self.running += jobs.len();
        self.stats.peak_jobs = self.stats.peak_jobs.max(self.running);
        self.stats.submissions += 1;
        Ok(())
    }

    fn refill(&mut self, jobs: &mut Vec<Job>) {
        while self.next < self.slots.len() && self.next - self.finished < self.config.capacity {
            jobs.push(self.slots[self.next].job(self.vocab, &self.config));
            self.next += 1;
        }
    }

    fn failed(&mut self, id: usize, message: String, jobs: &mut Vec<Job>) {
        let slot = &mut self.slots[id];
        let reason = CString::new(message.replace('\0', "?")).unwrap();
        if slot.attempt >= self.config.retries {
            slot.failure = Some(reason);
            self.ready.push_back(id);
            return;
        }
        slot.retry_reason = Some(reason);
        slot.attempt += 1;
        slot.position = 0;
        slot.flight.before = None;
        if let Some(old) = self.arena.paths[id].replace(Arc::default()) {
            self.arena.retired.push(old);
        }
        jobs.push(slot.job(self.vocab, &self.config));
    }

    fn accept(&mut self, done: &mut Vec<pool::Done>) -> Result<(), String> {
        let count = done.len();
        self.running -= count;
        let mut jobs = Vec::new();
        for result in done.drain(..) {
            let id = self.ids[&(result.handle as usize)];
            let slot = &mut self.slots[id];
            if self.stopped {
                // Stop raced the handoff between pool.take and this lock.
                // These completions no longer belong to the pool at close.
                if result.ok {
                    unsafe { super::session::training_drop_frame(slot.flight.out.as_mut_ptr()) };
                }
                continue;
            }
            let status = if result.ok {
                slot.accept(self.arena.active(id), &mut self.stats)
            } else {
                Err(slot.error())
            };
            if let Err(message) = status {
                self.failed(id, message, &mut jobs);
            } else if slot.position >= self.config.max_steps
                && slot.flight.before.unwrap().outcome == 0
            {
                self.failed(id, "budget".into(), &mut jobs);
            } else {
                self.ready.push_back(id);
            }
        }
        self.dispatch(&jobs)
    }

    fn drain(&mut self, out: *mut Output, width: usize) -> Result<usize, String> {
        let count = width.min(self.ready.len());
        let mut drained_failure = false;
        for (i, id) in self.ready.drain(..count).enumerate() {
            let slot = &mut self.slots[id];
            drained_failure |= slot.failure.is_some();
            let view = slot.flight.before.as_ref();
            slot.leased = slot.failure.is_none() && view.is_some_and(|v| v.outcome == 0);
            if slot.leased {
                self.leased += 1;
            } else {
                self.finished += 1;
                sim_destroy(std::mem::replace(&mut slot.handle, ptr::null_mut()));
            }
            let item = Output {
                slot: id,
                attempt: slot.attempt,
                position: slot.position,
                view: view.map_or(ptr::null(), ptr::from_ref),
                trajectory: if slot.leased || slot.failure.is_some() {
                    ptr::null()
                } else {
                    self.arena.paths[id].as_ref().map_or(ptr::null(), Arc::as_ptr)
                },
                failure: slot.failure.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
                retry_reason: slot
                    .retry_reason
                    .as_ref()
                    .map_or(ptr::null(), |s| s.as_ptr()),
            };
            unsafe {
                out.add(i).write(item);
            }
        }
        if drained_failure
            && !self
                .ready
                .iter()
                .any(|&id| self.slots[id].failure.is_some())
        {
            unsafe { (*self.pool).set_rollout_failure(false) };
        }
        let mut jobs = Vec::new();
        self.refill(&mut jobs);
        self.dispatch(&jobs)?;
        Ok(count)
    }

    fn validate(&self, sample: &Sample) -> Result<(), String> {
        let live = self.slots.get(sample.slot).is_some_and(|slot| {
            slot.leased && slot.flight.before.is_some_and(|v| v.owner == sample.owner)
        });
        if !live {
            return Err("Stale or foreign rollout root".into());
        }
        if !sample.failure.is_null() {
            return Ok(());
        }
        if !sample.logp.is_finite() || sample.logp > 0. {
            return Err("Invalid behavior probability".into());
        }
        let frame = unsafe { &(*sample.owner).frame };
        if sample.route >= frame.operations.len() {
            return Err("Invalid native action".into());
        }
        Ok(())
    }

    fn submit(&mut self, samples: &[Sample]) -> Result<(), String> {
        self.ensure_running()?;
        // Validate the whole batch before relinquishing any root.
        for (i, s) in samples.iter().enumerate() {
            if samples[..i].iter().any(|old| old.slot == s.slot) {
                return Err("Duplicate rollout slot".into());
            }
            self.validate(s)?;
        }
        let mut jobs = Vec::with_capacity(samples.len());
        for s in samples {
            let slot = &mut self.slots[s.slot];
            self.leased -= 1;
            slot.leased = false;
            if !s.failure.is_null() {
                self.failed(
                    s.slot,
                    unsafe { CStr::from_ptr(s.failure) }
                        .to_string_lossy()
                        .into_owned(),
                    &mut jobs,
                );
                // Only feedback arrives outside take. Internal failures are
                // already visible to the collector and retain its batch wait.
                if self.slots[s.slot].failure.is_some() {
                    unsafe { (*self.pool).set_rollout_failure(true) };
                }
            } else {
                slot.flight.route = s.route;
                slot.flight.logp = s.logp;
                jobs.push(slot.job(self.vocab, &self.config));
            }
        }
        self.dispatch(&jobs)
    }

    fn snapshot(&mut self) -> Stats {
        if !self.pool.is_null() {
            self.stats.live_frame_bytes = unsafe { pool::training_pool_live_bytes(self.pool) };
            self.stats.peak_frame_bytes = unsafe { pool::training_pool_peak_bytes(self.pool) };
        }
        self.stats
    }

    fn close(&mut self) {
        if !self.pool.is_null() {
            self.stopped = true;
            self.snapshot();
            unsafe {
                pool::training_pool_close(self.pool);
            }
            self.pool = ptr::null_mut();
            self.slots.clear();
        }
    }
}
// FFI clients keep the pool and all slot buffers alive through the call.
// close and destruction are exclusive, including copying the output views.
impl Rollout {
    fn take(
        &self,
        out: *mut Output,
        width: usize,
        wait: Duration,
        wait_for_first: bool,
    ) -> Result<usize, String> {
        let mut done = Vec::<pool::Done>::with_capacity(width);
        let mut deadline = None;
        let mut state = self.state.lock();
        while !state.stopped && state.ready.len() < width && state.running > 0 {
            let limit = if (state.leased == 0 || wait_for_first) && state.ready.is_empty() {
                Wait::First
            } else {
                let start = deadline.get_or_insert_with(Instant::now);
                Wait::Timed(wait.saturating_sub(start.elapsed()))
            };
            let pool = state.pool;
            let capacity = width - state.ready.len();
            drop(state);
            let count = unsafe { pool::take(&*pool, done.as_mut_ptr(), capacity, limit) };
            state = self.state.lock();
            if count == 0 {
                break;
            }
            unsafe {
                done.set_len(count);
            }
            state.accept(&mut done)?;
        }
        if state.stopped {
            return Ok(0);
        }
        state.drain(out, width)
    }
}

impl Drop for RolloutState {
    fn drop(&mut self) {
        self.close();
        self.budget.retire();
        std::mem::take(&mut self.arena).release();
    }
}

#[no_mangle]
pub unsafe extern "C" fn training_rollout_new(
    vocab: *const Vocabulary,
    starts: *const Start,
    count: usize,
    cfg: Config,
) -> *mut Rollout {
    if vocab.is_null() || count == 0 || starts.is_null() || cfg.max_steps == 0 || cfg.capacity == 0
    {
        fail("Invalid native rollout configuration".into());
        return ptr::null_mut();
    }
    let pool = pool::training_pool_new(cfg.workers, cfg.capacity, cfg.budget);
    if pool.is_null() {
        return ptr::null_mut();
    }
    let mut run = RolloutState {
        pool,
        stopped: false,
        vocab,
        config: cfg,
        slots: Vec::with_capacity(count),
        ids: HashMap::new(),
        arena: RoundArena::default(),
        budget: (*pool).budget().clone(),
        ready: VecDeque::new(),
        next: 0,
        running: 0,
        leased: 0,
        finished: 0,
        stats: Stats::default(),
    };
    match run.extend(std::slice::from_raw_parts(starts, count)) {
        Ok(()) => Box::into_raw(Box::new(Rollout {
            state: Mutex::new(run),
        })),
        Err(e) => {
            fail(e);
            ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn training_rollout_extend(
    run: &Rollout,
    starts: *const Start,
    count: usize,
) -> bool {
    match run
        .state
        .lock()
        .extend(std::slice::from_raw_parts(starts, count))
    {
        Ok(()) => true,
        Err(e) => {
            fail(e);
            false
        }
    }
}

/// Release committed terminal trajectories so a long-lived streaming pool keeps
/// its Rust frame budget bounded across arbitrarily many rounds.
#[no_mangle]
pub unsafe extern "C" fn training_rollout_release_slots(
    run: &Rollout,
    slots: *const usize,
    count: usize,
) {
    if count == 0 || slots.is_null() {
        return;
    }
    let reclaimed = {
        let mut state = run.state.lock();
        let ids = std::slice::from_raw_parts(slots, count);
        let mut drop_list = Vec::with_capacity(ids.len() + state.arena.retired.len());
        for &id in ids {
            if id < state.arena.paths.len() {
                if let Some(path) = state.arena.paths[id].take() {
                    drop_list.push(path);
                }
                if id < state.slots.len() {
                    state.slots[id].flight.before = None;
                }
            }
        }
        drop_list.extend(state.arena.retired.drain(..));
        drop_list
    };
    if !reclaimed.is_empty() {
        RoundArena {
            paths: Vec::new(),
            retired: reclaimed,
        }
        .release();
    }
}

#[no_mangle]
pub unsafe extern "C" fn training_rollout_take(
    run: &Rollout,
    out: *mut Output,
    width: usize,
    wait_us: u64,
    wait_for_first: bool,
) -> isize {
    match run.take(out, width, Duration::from_micros(wait_us), wait_for_first) {
        Ok(n) => n as isize,
        Err(e) => {
            fail(e);
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn training_rollout_submit(
    run: &Rollout,
    samples: *const Sample,
    n: usize,
) -> bool {
    match run
        .state
        .lock()
        .submit(std::slice::from_raw_parts(samples, n))
    {
        Ok(()) => true,
        Err(e) => {
            fail(e);
            false
        }
    }
}

#[no_mangle]
pub extern "C" fn training_rollout_stats(run: &Rollout) -> Stats {
    run.state.lock().snapshot()
}

#[no_mangle]
pub unsafe extern "C" fn training_rollout_set_active_workers(run: &Rollout, limit: usize) {
    let state = run.state.lock();
    if !state.pool.is_null() {
        (*state.pool).set_active_limit(limit);
    }
}

#[no_mangle]
pub extern "C" fn training_rollout_stop(run: &Rollout) {
    let mut state = run.state.lock();
    if !state.stopped {
        state.stopped = true;
        // Cancel and wake takers without freeing their pool or slot buffers.
        unsafe { pool::training_pool_stop(state.pool) };
    }
}

#[no_mangle]
pub extern "C" fn training_rollout_close(run: &Rollout) {
    run.state.lock().close();
}

#[no_mangle]
pub unsafe extern "C" fn training_rollout_drop(run: *mut Rollout) {
    drop(Box::from_raw(run));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn failed_opening(vocab: &Vocabulary, retries: usize) -> (Box<Rollout>, Vec<pool::Done>) {
        let starts = [0, 1].map(|ascension| Start {
            character: c"\xff".as_ptr(), // Fail before running a game.
            seed: c"seed".as_ptr(),
            ascension,
        });
        let cfg = Config {
            workers: 1,
            capacity: 1,
            budget: 16 * 1024,
            timeout_ms: 1000,
            max_steps: 1,
            retries,
            privileged: false,
        };
        unsafe {
            let run = training_rollout_new(vocab, starts.as_ptr(), starts.len(), cfg);
            assert!(!run.is_null());
            let run = Box::from_raw(run);
            let pool = run.state.lock().pool;
            let mut result = MaybeUninit::uninit();
            assert_eq!(pool::training_pool_take(pool, result.as_mut_ptr(), 1), 1);
            let result = result.assume_init();
            assert!(!result.ok);
            (run, vec![result])
        }
    }

    #[test]
    fn stop_releases_a_successful_frame_in_transit() {
        let vocab = Vocabulary::default();
        let (run, mut done) = failed_opening(&vocab, 1);
        // The pool returned the job to us. Substitute a successful charged
        // publication before stop races the handoff back to the rollout.
        let mut view = View::empty_for_test();
        let cancel = AtomicBool::new(false);
        let budget = run.state.lock().budget.clone();
        let limit = run.state.lock().config.budget;
        assert!(unsafe { view.charge(&budget, &cancel, Duration::ZERO) });
        assert!(budget.reserve(limit, &cancel, Duration::ZERO).is_none());
        run.state.lock().slots[0].flight.out.write(view);
        done[0].ok = true;
        training_rollout_stop(&run);
        let mut state = run.state.lock();
        state.accept(&mut done).unwrap();
        assert_eq!(state.running, 0);
        assert!(state.ready.is_empty());
        assert!(budget.reserve(limit, &cancel, Duration::ZERO).is_some());
    }

    #[test]
    fn stop_during_handoff_does_not_retry_or_accept_feedback() {
        let vocab = Vocabulary::default();
        let (run, mut done) = failed_opening(&vocab, 1);
        training_rollout_stop(&run);
        let mut state = run.state.lock();
        state.accept(&mut done).unwrap();
        assert_eq!(state.running, 0);
        assert_eq!(state.slots[0].attempt, 0);
        assert_eq!(state.stats.submissions, 1);
        assert!(state.submit(&[]).is_err());
        assert!(unsafe { state.extend(&[]) }.is_err());
    }

    #[test]
    fn stop_before_draining_a_failure_does_not_refill() {
        let vocab = Vocabulary::default();
        let (run, mut done) = failed_opening(&vocab, 0);
        run.state.lock().accept(&mut done).unwrap();
        assert_eq!(run.state.lock().ready.len(), 1);
        training_rollout_stop(&run);
        let mut out = MaybeUninit::uninit();
        assert_eq!(
            run.take(out.as_mut_ptr(), 1, Duration::ZERO, true).unwrap(),
            0
        );
        let state = run.state.lock();
        assert_eq!(state.next, 1);
        assert_eq!(state.stats.submissions, 1);
    }
}
