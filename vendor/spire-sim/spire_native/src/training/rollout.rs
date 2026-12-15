//! One scheduler per frozen behavior policy. Only slot transitions take the state lock. Workers borrow only the slot's Flight,
//! handle and immutable vocabulary. A take transfers exclusive access back.
use super::{
    fail,
    frame::Frame,
    pool::{self, Job, Pool},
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
    override_count: usize,
}

#[repr(C)]
pub struct Sample {
    slot: usize,
    owner: *const super::session::Published,
    route: usize,
    picks: *const usize, // null for cancel or an ordinary action
    count: usize,
    logp: f64,
    failure: *const c_char,
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct Stats {
    boundaries: usize,
    prefixes: usize,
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
    root: Option<View>,
    picks: Vec<usize>,
    override_count: usize,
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
    fn job(&mut self, vocab: *const Vocabulary, cfg: &Config, settle: bool) -> Job {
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
            settle,
            cancel: &f.cancel,
            timeout_ms: cfg.timeout_ms,
            out: f.out.as_mut_ptr(),
            error: f.error.as_mut_ptr(),
            error_capacity: f.error.len(),
            trajectory: ptr::null_mut(),
            logp: f.logp,
        }
    }

    fn accept(
        &mut self,
        path: &mut Trajectory,
        stats: &mut Stats,
        complete: bool,
    ) -> Result<(), String> {
        let f = &mut self.flight;
        // The successful pool completion owns one raw Arc. Transfer ownership
        // to the trajectory before lending out any copy of the View.
        let mut next = unsafe { f.out.assume_init_read() };
        stats.steps += next.native_steps;
        stats.forced += next.forced_steps;
        let publication = unsafe { Arc::from_raw(next.owner) };
        if let Some(before) = f.before {
            unsafe {
                path.push(&before, f.route, &next, complete, f.logp);
            }
            if complete {
                self.position += 1;
                next.native_steps += self.picks.len() as u64;
                self.picks.clear();
            }
        } else {
            path.boundary = Some(publication.clone());
        }
        f.before = Some(next);
        if complete {
            self.root = Some(next);
            stats.boundaries += 1;
            if (next.outcome != 0) != publication.frame.operations.is_empty() || next.outcome > 2 {
                return Err("Unconfirmed native boundary".into());
            }
        } else {
            stats.prefixes += 1;
        }
        Ok(())
    }

    fn error(&self) -> String {
        unsafe { CStr::from_ptr(self.flight.error.as_ptr()) }
            .to_string_lossy()
            .into_owned()
    }
}

// A legal pick is identified by its root option ordinal. Prefix publications
// can change native ordinals so always resolve operands in the live frame.
struct Choice {
    rows: Vec<i32>,
    select: u32,
    submit: u32,
    cancel: u32,
}
impl Choice {
    fn source(f: &Frame, k: usize) -> Result<i32, String> {
        f.operands
            .iter()
            .find(|row| row[0] == k as i32)
            .map(|row| row[3])
            .ok_or_else(|| "Missing selection operand".into())
    }

    fn root(v: &Vocabulary, f: &Frame) -> Result<Option<Self>, String> {
        if f.selection.is_empty() {
            return Ok(None);
        }
        let [Some(&select), Some(&submit), Some(&cancel)] =
            ["SELECT_ONE", "FINISH_SELECTION", "CANCEL"].map(|k| v.verbs.get(k))
        else {
            return Err("Missing selection verbs".into());
        };
        let mut rows = Vec::new();
        for (k, &op) in f.operations.iter().enumerate() {
            if op == select {
                let row = Self::source(f, k)?;
                if rows.contains(&row) {
                    return Err("Ambiguous selection root".into());
                }
                rows.push(row);
            } else if op != submit && op != cancel {
                return Ok(None);
            }
        }
        Ok(Some(Self {
            rows,
            select,
            submit,
            cancel,
        }))
    }

    fn domain(&self, f: &Frame, picks: &[usize]) -> Result<Vec<isize>, String> {
        if f.selection.len() != 5 + picks.len()
            || f.selection[4] as usize != picks.len()
            || picks
                .iter()
                .enumerate()
                .any(|(i, &p)| self.rows.get(p).copied() != Some(f.selection[i + 5] as i32))
        {
            return Err("Native selection did not acknowledge prefix".into());
        }
        f.operations
            .iter()
            .enumerate()
            .map(|(k, &op)| {
                if op == self.submit {
                    return Ok(-1);
                }
                if op == self.cancel && picks.is_empty() {
                    return Ok(-2);
                }
                if op == self.select {
                    let row = Self::source(f, k)?;
                    if let Some(i) = self.rows.iter().position(|&r| r == row) {
                        return Ok(i as isize);
                    }
                }
                Err("Unexpected native selection action".into())
            })
            .collect()
    }
}

pub struct Rollout {
    state: Mutex<RolloutState>,
}

struct RolloutState {
    pool: *mut Pool,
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
    unsafe fn extend(&mut self, starts: &[Start]) -> Result<(), String> {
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
                root: None,
                picks: Vec::new(),
                override_count: 0,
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
            jobs.push(self.slots[self.next].job(self.vocab, &self.config, true));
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
        slot.override_count = 0;
        slot.picks.clear();
        slot.flight.before = None;
        slot.root = None;
        if let Some(old) = self.arena.paths[id].replace(Arc::default()) {
            self.arena.retired.push(old);
        }
        jobs.push(slot.job(self.vocab, &self.config, true));
    }

    fn accept(&mut self, done: &mut Vec<pool::Done>) -> Result<(), String> {
        let count = done.len();
        self.running -= count;
        let mut jobs = Vec::new();
        for result in done.drain(..) {
            let id = self.ids[&(result.handle as usize)];
            let slot = &mut self.slots[id];
            let status = if result.ok {
                slot.accept(self.arena.active(id), &mut self.stats, true)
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
            let view = slot.root.as_ref();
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
                override_count: slot.override_count,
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

    fn validate(
        &self,
        id: usize,
        owner: *const super::session::Published,
    ) -> Result<&Slot, String> {
        self.slots
            .get(id)
            .map(Box::as_ref)
            .filter(|s| s.leased && s.root.is_some_and(|v| v.owner == owner))
            .ok_or_else(|| "Stale or foreign rollout root".into())
    }

    fn action(&self, sample: &Sample) -> Result<(usize, usize), String> {
        let slot = self.validate(sample.slot, sample.owner)?;
        if !sample.failure.is_null() {
            return Ok((0, 0));
        }
        if !sample.logp.is_finite() || sample.logp > 0. {
            return Err("Invalid behavior probability".into());
        }
        let frame = unsafe { &(*sample.owner).frame };
        if let Some(choice) = Choice::root(unsafe { &*self.vocab }, frame)? {
            if sample.route != 0
                || sample.count != slot.picks.len()
                || sample.count > 0
                    && (sample.picks.is_null()
                        || unsafe { std::slice::from_raw_parts(sample.picks, sample.count) }
                            != slot.picks)
            {
                return Err("Mismatched selection path".into());
            }
            let control = if sample.picks.is_null() { -2 } else { -1 };
            let domain = choice.domain(
                unsafe { &(*slot.flight.before.unwrap().owner).frame },
                &slot.picks,
            )?;
            let route = domain
                .iter()
                .position(|&t| t == control)
                .ok_or("Illegal selection completion")?;
            let n = choice.rows.len();
            let expand = control == -1
                && sample.count < n
                && frame.selection[0] as usize == n
                && frame.selection[3] != 0;
            Ok((route, if expand { n } else { 0 }))
        } else if sample.route >= frame.operations.len()
            || !sample.picks.is_null()
            || sample.count != 0
        {
            Err("Invalid native action".into())
        } else {
            Ok((sample.route, 0))
        }
    }

    fn submit(&mut self, samples: &[Sample]) -> Result<(), String> {
        // Validate the whole batch before relinquishing any root.
        let mut routes = Vec::with_capacity(samples.len());
        for (i, s) in samples.iter().enumerate() {
            if samples[..i].iter().any(|old| old.slot == s.slot) {
                return Err("Duplicate rollout slot".into());
            }
            routes.push(self.action(s)?);
        }
        let mut jobs = Vec::with_capacity(samples.len());
        for (s, (route, expanded)) in samples.iter().zip(routes) {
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
                slot.flight.route = route;
                slot.flight.logp = s.logp;
                slot.override_count = expanded;
                jobs.push(slot.job(self.vocab, &self.config, true));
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
        while state.ready.len() < width && state.running > 0 {
            let limit = if (state.leased == 0 || wait_for_first) && state.ready.is_empty() {
                None
            } else {
                let start = deadline.get_or_insert_with(Instant::now);
                Some(wait.saturating_sub(start.elapsed()))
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
        state.drain(out, width)
    }

    fn prefix(&self, sample: &Sample, target: isize) -> Result<Vec<isize>, String> {
        let id = sample.slot;
        let mut state = self.state.lock();
        let slot = state.validate(id, sample.owner)?;
        if sample.count != slot.picks.len()
            || sample.count > 0
                && (sample.picks.is_null()
                    || unsafe { std::slice::from_raw_parts(sample.picks, sample.count) }
                        != slot.picks)
        {
            return Err("Stale selection prefix".into());
        }
        let choice = Choice::root(unsafe { &*state.vocab }, unsafe { &(*sample.owner).frame })?
            .ok_or("Missing selection")?;
        let slot = &state.slots[id];
        let domain = choice.domain(
            unsafe { &(*slot.flight.before.unwrap().owner).frame },
            &slot.picks,
        )?;
        if target == -1 {
            return Ok(domain);
        }
        if target < 0 {
            return Err("Invalid selection target".into());
        }
        let route = domain
            .iter()
            .position(|&t| t == target)
            .ok_or("Illegal selection target")?;
        // Keep the credit, but disallow a second prefix or submit on this
        // slot until the job returns. The boxed slot stays in place across appends.
        let RolloutState {
            pool,
            slots,
            vocab,
            config,
            ..
        } = &mut *state;
        let slot = &mut slots[id];
        slot.leased = false;
        slot.flight.route = route;
        let job = slot.job(*vocab, config, false);
        let pool = *pool;
        drop(state);
        let ok = unsafe { job.run((*pool).budget()) };
        let mut state = self.state.lock();
        let RolloutState {
            slots,
            arena,
            stats,
            ..
        } = &mut *state;
        let slot = &mut slots[id];
        slot.leased = true;
        if !ok {
            return Err(slot.error());
        }
        slot.picks.push(target as usize);
        slot.accept(arena.active(id), stats, false)?;
        choice.domain(
            unsafe { &(*slot.flight.before.unwrap().owner).frame },
            &slot.picks,
        )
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
                    state.slots[id].root = None;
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

// Inspect all uncommitted groups, including completed groups still waiting
// for a learner slot. A complete batch cannot overtake a group's deadline.
fn stream_ready(
    current: usize,
    max_lag: usize,
    size: usize,
    starts: &[usize],
    complete: &[bool],
) -> Result<bool, String> {
    let mut due = 0;
    let mut waiting = false;
    let mut ready = 0;
    for (&start, &done) in starts.iter().zip(complete) {
        let lag = current
            .checked_sub(start)
            .ok_or("Future streaming policy version")?;
        if lag > max_lag {
            return Err("Streaming policy lag exceeded".into());
        }
        if lag == max_lag {
            due += 1;
            waiting |= !done;
        }
        ready += usize::from(done);
    }
    if due > size {
        return Err("Too many streaming groups at the lag limit".into());
    }
    Ok(!waiting && ready >= size)
}

#[no_mangle]
pub unsafe extern "C" fn training_rollout_stream_ready(
    current: usize,
    max_lag: usize,
    size: usize,
    starts: *const usize,
    complete: *const bool,
    count: usize,
) -> i32 {
    match stream_ready(
        current,
        max_lag,
        size,
        std::slice::from_raw_parts(starts, count),
        std::slice::from_raw_parts(complete, count),
    ) {
        Ok(ready) => i32::from(ready),
        Err(e) => {
            fail(e);
            -1
        }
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
pub unsafe extern "C" fn training_rollout_prefix(
    run: &Rollout,
    sample: &Sample,
    target: isize,
    out: *mut isize,
    capacity: usize,
) -> isize {
    match run.prefix(sample, target) {
        Ok(domain) if domain.len() <= capacity => {
            ptr::copy_nonoverlapping(domain.as_ptr(), out, domain.len());
            domain.len() as isize
        }
        Ok(_) => {
            fail("Selection domain exceeded root capacity".into());
            -1
        }
        Err(e) => {
            fail(e);
            -1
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

    #[test]
    fn streaming_fence_preserves_long_groups_without_overflow() {
        for lag in [1, 2] {
            let starts = [1, 2, 2];
            let finished = [false, true, true];
            assert!(stream_ready(lag, lag, 2, &[1; 3], &finished).unwrap());
            assert!(!stream_ready(lag + 1, lag, 2, &starts, &finished).unwrap());
            assert!(stream_ready(lag + 1, lag, 2, &starts, &[true; 3]).unwrap());
            assert!(stream_ready(lag + 2, lag, 2, &starts, &[true; 3]).is_err());
            assert!(stream_ready(lag + 1, lag, 2, &[1; 3], &[true; 3]).is_err());
        }
    }

    #[test]
    fn prefix_uses_root_ordinals_and_requires_acknowledgement() {
        let choice = Choice {
            rows: vec![5, 8, 13],
            select: 1,
            submit: 2,
            cancel: 3,
        };
        let mut frame = Frame::default();
        frame.selection = vec![0, 3, 0, 1, 1, 8];
        frame.operations = vec![1, 2, 1];
        frame.operands = vec![[0, 0, 0, 13], [2, 0, 0, 5]];
        assert_eq!(choice.domain(&frame, &[1]).unwrap(), [2, -1, 0]);
        assert!(choice.domain(&frame, &[0]).is_err());
        frame.operations.push(3);
        assert!(choice.domain(&frame, &[1]).is_err());
    }
}
