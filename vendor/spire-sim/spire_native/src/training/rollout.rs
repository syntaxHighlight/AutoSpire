//! One scheduler per frozen behavior policy. Only slot transitions take the state lock. Workers borrow only the slot's Flight,
//! handle and immutable vocabulary. A take transfers exclusive access back.
use super::{
    last_error,
    pool::{self, Job, Pool, Wait},
    scene::CompiledLayout,
    session::{Published, View},
    settle::SettledNative,
    trajectory::Trajectory,
    Vocabulary,
};
use crate::{sim_create, sim_destroy, SimHandle};
use parking_lot::Mutex;
use std::{
    collections::{HashMap, VecDeque},
    ffi::{c_char, CStr, CString},
    mem::MaybeUninit,
    ptr,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc::{sync_channel, SyncSender},
        Arc, OnceLock,
    },
    time::{Duration, Instant},
};

/// Deterministic policy RNG seed matching Python's `GroupSlot.seed(revision)` bit-for-bit.
pub(crate) fn online_policy_seed(policy_seed: u64, group_slot: usize, revision: usize) -> u64 {
    let payload = format!("{policy_seed}:{group_slot}:0:{revision}:");
    let digest = super::schema::sha256(payload.as_bytes());
    u64::from_be_bytes([
        digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7],
    ])
}

#[inline]
fn mix64(value: u64) -> u64 {
    let mut z = value.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// SplitMix64 action draw key matching `action_head.py:draw_key` bit-for-bit.
pub(crate) fn draw_key(seed: u64) -> u64 {
    mix64(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
}

#[inline]
#[cfg_attr(not(feature = "python"), allow(dead_code))]
pub(crate) fn uniform_from_key(key: u64) -> f64 {
    ((mix64(key) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

#[inline]
#[cfg_attr(not(feature = "python"), allow(dead_code))]
pub(crate) fn root_uniform_f32(key: u64) -> f32 {
    let u = uniform_from_key(key);
    if 0.5 < u && u < 1.0 {
        (u - 1.0) as f32
    } else {
        u as f32
    }
}

#[inline]
pub(crate) fn canonical_character_index(raw: &str) -> Option<u8> {
    let trimmed = raw.trim();
    let body = if trimmed.len() >= 10 && trimmed[..10].eq_ignore_ascii_case("CHARACTER.") {
        &trimmed[10..]
    } else {
        trimmed
    };
    if body.eq_ignore_ascii_case("IRONCLAD") {
        Some(0)
    } else if body.eq_ignore_ascii_case("SILENT") {
        Some(1)
    } else if body.eq_ignore_ascii_case("DEFECT") {
        Some(2)
    } else if body.eq_ignore_ascii_case("REGENT") {
        Some(3)
    } else if body.eq_ignore_ascii_case("NECROBINDER") {
        Some(4)
    } else if body.eq_ignore_ascii_case("FOOL") {
        Some(5)
    } else {
        None
    }
}

#[cfg_attr(not(feature = "python"), allow(dead_code))]
pub struct BatchedStart {
    pub character: String,
    pub seed: String,
    pub ascension: u8,
    pub run_id: String,
    pub group_slot: usize,
    pub policy_seed: u64,
    pub record_steps: bool,
    pub prefix: Vec<usize>,
}

#[cfg_attr(not(feature = "python"), allow(dead_code))]
pub struct RustStepRecord {
    /// Populated only for step index 0 (`None` for `idx > 0`, where step `idx`
    /// reuses step `idx - 1`'s `after_frame`).
    pub before_frame: Option<(Arc<Published>, View)>,
    pub after_frame: Arc<Published>,
    pub after_view: View,
    /// Populated only for step index 0 (`None` for `idx > 0`, where step `idx`
    /// reuses step `idx - 1`'s `settled.after_layout`).
    pub before_layout: Option<Arc<CompiledLayout>>,
    pub settled: Option<Arc<SettledNative>>,
    pub action_ordinal: usize,
    pub logp: f64,
    pub visible_key: u64,
    pub in_combat: bool,
    pub battle_before: u32,
}

#[cfg_attr(not(feature = "python"), allow(dead_code))]
pub struct ForkSpec {
    pub parent_slot: usize,
    pub parent_visible_key: u64,
    pub child_run_id: String,
    pub child_group_slot: usize,
    pub child_policy_seed: u64,
    pub alt_ordinal: i32,
    pub alt_logp: f64,
    pub fork_p0: f64,
}

#[cfg_attr(not(feature = "python"), allow(dead_code))]
pub struct CompletedSlot {
    pub slot: usize,
    pub run_id: String,
    pub character: String,
    pub seed: String,
    pub ascension: u8,
    pub attempt: usize,
    pub failure: Option<String>,
    pub retry_reason: Option<String>,
    pub victory: Option<bool>,
    pub cleared_act3_first_boss: bool,
    pub outcome_source: Option<&'static str>,
    pub floors: [u32; 3],
    pub bosses: [u32; 3],
    pub substantive: usize,
    pub native_steps: u64,
    pub native_forced_steps: u64,
    pub wall_ms: f64,
    pub terminal_hp_fraction: Option<f32>,
    pub trajectory: Option<Arc<Trajectory>>,
    pub steps: Vec<RustStepRecord>,
    pub fork_metadata: Option<(String, usize, f64)>,
}

#[cfg_attr(not(feature = "python"), allow(dead_code))]
pub struct NativeActorBatchItem {
    pub slot: usize,
    pub run_id: String,
    pub character: String,
    pub character_slot: Option<u8>,
    pub policy_seed: u64,
    pub draw_key: u64,
    pub visible_key: u64,
    pub action_count: usize,
    pub token_count: usize,
    pub reset_flag: bool,
    pub row_count: usize,
    pub term_count: usize,
    pub frame: Arc<Published>,
    pub view: View,
    pub layout: Arc<CompiledLayout>,
    pub settled: Option<Arc<SettledNative>>,
    pub prev_action_ordinal: usize,
    pub position: usize,
    pub is_combat_entry: bool,
}

#[cfg_attr(not(feature = "python"), allow(dead_code))]
pub struct NativeActorBatch {
    pub rollout_id: u64,
    pub items: Vec<NativeActorBatchItem>,
    pub work: usize,
    pub total_rows: usize,
    pub total_terms: usize,
    pub scene_span: usize,
}

#[cfg_attr(not(feature = "python"), allow(dead_code))]
pub struct TakeBatchOutput {
    pub batch: Option<NativeActorBatch>,
    pub ended: Vec<CompletedSlot>,
    pub done: bool,
}

#[repr(C)]
pub struct Config {
    pub(crate) workers: usize,
    pub(crate) capacity: usize,
    pub(crate) budget: usize,
    pub(crate) timeout_ms: u64,
    pub(crate) max_steps: usize,
    pub(crate) retries: usize,
    pub(crate) privileged: bool,
    pub(crate) scene_depth: usize,
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct Stats {
    pub(crate) boundaries: usize,
    pub(crate) forced: u64,
    pub(crate) steps: u64,
    pub(crate) submissions: usize,
    pub(crate) peak_jobs: usize,
    pub(crate) live_frame_bytes: usize,
    pub(crate) peak_frame_bytes: usize,
}

// Recorded paths keep borrowed frames alive, including stale roots after a retry.
// Summary-only slots instead lend the current publication directly to each batch.
#[derive(Default)]
struct RoundArena {
    // Give each path a stable allocation: the learner may read a terminal
    // trajectory while the scheduler mutates another slot in this vector.
    paths: Vec<Arc<Trajectory>>,
    retired: Vec<Arc<Trajectory>>,
}

struct OwnedSimHandle(*mut SimHandle);

// SAFETY: A retired SimHandle has no in-flight worker job and is never touched
// again after being swapped out of its Slot.
unsafe impl Send for OwnedSimHandle {}

impl Drop for OwnedSimHandle {
    fn drop(&mut self) {
        if !self.0.is_null() {
            sim_destroy(self.0);
        }
    }
}

enum ReclaimItem {
    Arena(RoundArena),
    Handles(Vec<OwnedSimHandle>),
}

fn reclaim_sender() -> Option<&'static SyncSender<ReclaimItem>> {
    static RECLAIM: OnceLock<Option<SyncSender<ReclaimItem>>> = OnceLock::new();
    RECLAIM
        .get_or_init(|| {
            let (tx, rx) = sync_channel::<ReclaimItem>(64);
            std::thread::Builder::new()
                .name("rollout-reclaim".into())
                .spawn(move || {
                    for item in rx {
                        match item {
                            ReclaimItem::Arena(arena) => arena.reclaim(),
                            ReclaimItem::Handles(handles) => drop(handles),
                        }
                    }
                })
                .ok()
                .map(|_| tx)
        })
        .as_ref()
}

fn reclaim_handles(handles: Vec<OwnedSimHandle>) {
    if handles.is_empty() {
        return;
    }
    if let Some(sender) = reclaim_sender() {
        // Never block the scheduler if the background reclaim channel is full;
        // falling back to dropping here still happens strictly outside Mutex<RolloutState>.
        if let Err(err) = sender.try_send(ReclaimItem::Handles(handles)) {
            drop(err);
        }
    } else {
        drop(handles);
    }
}

struct DeferReclaim(Vec<OwnedSimHandle>);

impl Drop for DeferReclaim {
    fn drop(&mut self) {
        if !self.0.is_empty() {
            reclaim_handles(std::mem::take(&mut self.0));
        }
    }
}

impl RoundArena {
    fn active(&mut self, id: usize) -> &mut Trajectory {
        // Only an active slot is writable. Terminal slots never re-enter the pool.
        Arc::get_mut(&mut self.paths[id]).unwrap()
    }

    fn reclaim(self) {
        drop(self);
    }

    fn release(self) {
        // Keep deallocation off the last array's finalizer.
        if let Some(sender) = reclaim_sender() {
            if let Err(err) = sender.send(ReclaimItem::Arena(self)) {
                if let ReclaimItem::Arena(arena) = err.0 {
                    arena.reclaim();
                }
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
    before_layout: *const super::scene::Layout,
    opening: Option<Arc<super::scene::CompiledLayout>>,
    settled: Option<Box<super::settle::SettledNative>>,
}

struct Slot {
    handle: *mut SimHandle,
    character: CString,
    character_slot: Option<u8>,
    seed: CString,
    ascension: u8,
    flight: Flight,
    attempt: usize,
    position: usize,
    leased: bool,
    failure: Option<CString>,
    retry_reason: Option<CString>,
    // Batched episode metadata & accumulators
    run_id: String,
    group_slot: usize,
    policy_seed: u64,
    record_steps: bool,
    floors: [u32; 3],
    bosses: [u32; 3],
    battles: u32,
    substantive: usize,
    native_steps: u64,
    native_forced_steps: u64,
    started: Option<Instant>,
    terminal_hp_fraction: Option<f32>,
    victory: Option<bool>,
    outcome_source: Option<&'static str>,
    reset_history: bool,
    last_visible_key: u64,
    steps: Vec<RustStepRecord>,
    current_layout: Option<Arc<CompiledLayout>>,
    last_settled: Option<Arc<SettledNative>>,
    current_frame: Option<(Arc<Published>, View)>,
    cached_work: (usize, usize, usize, usize, usize),
    ready_at: Option<Instant>,
    was_in_combat_before_current: bool,
    start_prefix: Vec<usize>,
    is_fork_start: bool,
    fork_prefix_actions: Vec<usize>,
    fork_parent_slot: Option<usize>,
    fork_parent_attempt: usize,
    stale_fork: bool,
    fork_parent_run_id: Option<String>,
    fork_step: Option<usize>,
    fork_p0: Option<f64>,
}

impl Drop for Slot {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            sim_destroy(self.handle);
        }
    }
}

impl Slot {
    fn reset_episode(&mut self) {
        self.floors = [0; 3];
        self.bosses = [0; 3];
        self.battles = 0;
        self.substantive = 0;
        self.native_steps = 0;
        self.native_forced_steps = 0;
        self.started = None;
        self.terminal_hp_fraction = None;
        self.victory = None;
        self.outcome_source = None;
        self.reset_history = true;
        self.last_visible_key = 0;
        self.steps.clear();
        self.current_layout = None;
        self.last_settled = None;
        self.current_frame = None;
        self.cached_work = (0, 0, 0, 0, 0);
        self.ready_at = None;
        self.was_in_combat_before_current = false;
        self.is_fork_start = false;
        self.fork_prefix_actions.clear();
    }

    #[cfg_attr(not(feature = "python"), allow(dead_code))]
    fn clear_for_reuse(&mut self) {
        self.reset_episode();
        self.flight.cancel.store(false, Ordering::Release);
        self.flight.before = None;
        self.flight.route = 0;
        self.flight.logp = 0.0;
        self.flight.before_layout = ptr::null();
        self.flight.opening = None;
        self.flight.settled = None;
        self.attempt = 0;
        self.position = 0;
        self.leased = false;
        self.failure = None;
        self.retry_reason = None;
        self.run_id.clear();
        self.group_slot = 0;
        self.policy_seed = 0;
        self.record_steps = false;
        self.start_prefix.clear();
        self.fork_parent_slot = None;
        self.fork_parent_attempt = 0;
        self.stale_fork = false;
        self.fork_parent_run_id = None;
        self.fork_step = None;
        self.fork_p0 = None;
    }

    fn job(&mut self, vocab: *const Vocabulary, cfg: &Config) -> Job {
        let f = &mut self.flight;
        if f.before.is_none() || self.is_fork_start {
            self.started = Some(Instant::now());
        }
        f.opening = None;
        f.settled = None;
        let inline_scene = cfg.scene_depth != usize::MAX;
        let skip_nonterminal_settle = f.before.is_some() && self.position + 1 >= cfg.max_steps;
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
            inline_scene,
            record_steps: self.record_steps,
            skip_nonterminal_settle,
            scene_depth: cfg.scene_depth,
            before_layout: f.before_layout,
            out_opening: &mut f.opening,
            out_settled: &mut f.settled,
            is_fork_start: self.is_fork_start,
            fork_prefix: if self.is_fork_start && !self.fork_prefix_actions.is_empty() {
                self.fork_prefix_actions.as_ptr()
            } else if f.before.is_none() && !self.start_prefix.is_empty() {
                self.start_prefix.as_ptr()
            } else {
                ptr::null()
            },
            fork_prefix_len: if self.is_fork_start {
                self.fork_prefix_actions.len()
            } else if f.before.is_none() {
                self.start_prefix.len()
            } else {
                0
            },
        }
    }

    fn update_episode_accumulators(&mut self, next: &View) {
        for i in 0..3 {
            self.floors[i] += next.floors[i];
            self.bosses[i] += next.bosses[i];
        }
        self.battles += next.battles;
        self.native_steps += next.native_steps;
        self.native_forced_steps += next.forced_steps;
        match next.outcome {
            1 => {
                self.victory = Some(true);
                self.outcome_source = Some("native");
            }
            2 => {
                self.victory = Some(false);
                self.outcome_source = Some("native");
            }
            _ => {
                self.victory = None;
                self.outcome_source = None;
            }
        }
        self.terminal_hp_fraction = match self.victory {
            Some(false) => Some(0.0),
            Some(true) if next.player_hp_fraction >= 0.0 => Some(next.player_hp_fraction),
            _ => None,
        };
    }

    fn accept(&mut self, path: &mut Trajectory, stats: &mut Stats) -> Result<(), String> {
        let f = &mut self.flight;
        // The successful pool completion transfers one raw Arc to the slot.
        let next = unsafe { f.out.assume_init_read() };
        stats.steps += next.native_steps;
        stats.forced += next.forced_steps;
        let publication = unsafe { Arc::from_raw(next.owner) };
        let confirmed =
            (next.outcome != 0) == publication.frame.operations.is_empty() && next.outcome <= 2;
        if !self.record_steps {
            // The worker is done with the previous publication. Any outstanding
            // batch or PyFrame has its own Arc, so this slot needs no history.
            let prev_in_combat = self
                .current_frame
                .as_ref()
                .is_some_and(|(_, v)| v.in_combat != 0);
            self.was_in_combat_before_current = f.before.is_some() && prev_in_combat;
            self.position += usize::from(f.before.is_some());
            self.substantive = self.position;
            self.current_layout = f.opening.take();
            self.current_frame = Some((publication, next));
            self.update_episode_accumulators(&next);
        } else if let Some(before) = f.before {
            let after_frame = Arc::clone(&publication);
            unsafe { path.push(&before, f.route, publication, f.logp) };
            self.position += 1;
            f.before_layout = f
                .settled
                .as_ref()
                .and_then(|s| s.after_layout.as_ref())
                .map_or(ptr::null(), |l| ptr::from_ref(&l.layout));
            let battle_before = self.battles;
            let prev_frame_view = self.current_frame.take();
            let prev_layout = self.current_layout.take();
            let in_combat = prev_frame_view
                .as_ref()
                .is_some_and(|(_, v)| v.in_combat != 0);
            self.was_in_combat_before_current = in_combat;
            if self.is_fork_start {
                self.is_fork_start = false;
                self.fork_prefix_actions.clear();
            }
            let route = self.flight.route;
            let logp = self.flight.logp;
            let settled_arc: Option<Arc<SettledNative>> =
                self.flight.settled.take().map(Arc::from);
            let after_layout = settled_arc
                .as_ref()
                .and_then(|s| s.after_layout.as_ref().map(Arc::clone));

            self.update_episode_accumulators(&next);
            self.substantive += 1;

            if let (Some(bf_bv), Some(bl)) = (prev_frame_view, prev_layout) {
                let is_first = self.steps.is_empty();
                self.steps.push(RustStepRecord {
                    before_frame: is_first.then_some(bf_bv),
                    after_frame: Arc::clone(&after_frame),
                    after_view: next,
                    before_layout: is_first.then_some(bl),
                    settled: settled_arc.clone(),
                    action_ordinal: route,
                    logp,
                    visible_key: self.last_visible_key,
                    in_combat,
                    battle_before,
                });
            }
            self.current_layout = after_layout;
            self.last_settled = settled_arc;
            self.current_frame = Some((after_frame, next));
        } else {
            let after_frame = Arc::clone(&publication);
            path.boundary = Some(publication);
            f.before_layout = f
                .opening
                .as_ref()
                .map_or(ptr::null(), |v| ptr::from_ref(&v.layout));
            let opening_layout = self.flight.opening.take();
            self.update_episode_accumulators(&next);
            self.was_in_combat_before_current = false;
            self.current_layout = opening_layout;
            self.last_settled = None;
            self.current_frame = Some((after_frame, next));
        }
        self.flight.before = Some(next);
        self.cached_work = if next.outcome == 0 {
            self.compute_work_estimate()
        } else {
            (0, 0, 0, 0, 0)
        };
        self.ready_at = Some(Instant::now());
        stats.boundaries += 1;
        if !confirmed {
            return Err("Unconfirmed native boundary".into());
        }
        Ok(())
    }

    fn work_estimate(&self) -> (usize, usize, usize, usize, usize) {
        self.cached_work
    }

    fn compute_work_estimate(&self) -> (usize, usize, usize, usize, usize) {
        let Some((frame, _)) = &self.current_frame else {
            return (0, 0, 0, 0, 0);
        };
        let action_count = frame.frame.operations.len();
        let Some(layout) = &self.current_layout else {
            let rows = frame.frame.rows.offsets.len().saturating_sub(1);
            let terms = frame.frame.rows.indices.len();
            return (rows + terms, rows, terms, action_count, rows + 1);
        };
        let l = &layout.layout;
        let rows = l.actor_inputs.as_ref().map_or(l.positions.len(), Vec::len);
        let terms = match (&layout.routes, &l.actor_inputs) {
            (Some(_), Some(inputs)) => {
                let offsets = &frame.frame.rows.offsets;
                inputs
                    .iter()
                    .map(|&idx| {
                        let i = idx as usize;
                        (offsets[i + 1] - offsets[i]) as usize
                    })
                    .sum()
            }
            _ => frame.frame.rows.indices.len(),
        };
        let work = rows + terms + l.graph.folds.len() + l.graph.tags.len();
        let token_count = l.retained.as_ref().map_or(l.positions.len(), Vec::len);
        (work, rows, terms, action_count, token_count)
    }

    fn error(&self) -> String {
        unsafe { CStr::from_ptr(self.flight.error.as_ptr()) }
            .to_string_lossy()
            .into_owned()
    }
}

static ROLLOUT_ID: AtomicU64 = AtomicU64::new(1);

fn is_retryable_native_error(message: &str) -> bool {
    let lower = message.to_ascii_lowercase();
    lower.contains("timed out")
        || lower.contains("timeout")
        || lower.contains("frame budget")
}

pub struct Rollout {
    rollout_id: u64,
    state: Mutex<RolloutState>,
}

struct RolloutState {
    pool: Option<Arc<Pool>>,
    stopped: bool,
    streaming: bool,
    next_visible_key: u64,
    vocab: Arc<Vocabulary>,
    config: Config,
    // Workers and leased FFI views borrow slot buffers while other slots change.
    #[allow(clippy::vec_box)]
    slots: Vec<Box<Slot>>,
    ids: HashMap<usize, usize>,
    arena: RoundArena,
    budget: Arc<pool::Budget>,
    ready: VecDeque<usize>,
    pending_forks: VecDeque<usize>,
    pending_starts: VecDeque<usize>,
    free_slots: Vec<usize>,
    running: usize,
    leased: usize,
    finished: usize,
    stats: Stats,
}

impl RolloutState {
    fn live_slots(&self) -> usize {
        self.running + self.leased + self.ready.len()
    }

    #[cfg_attr(not(feature = "python"), allow(dead_code))]
    fn alloc_slot(&mut self, slot: Box<Slot>, path: Arc<Trajectory>) -> usize {
        let handle_key = slot.handle as usize;
        let id = if let Some(id) = self.free_slots.pop() {
            self.slots[id] = slot;
            self.arena.paths[id] = path;
            id
        } else {
            let id = self.slots.len();
            self.slots.push(slot);
            self.arena.paths.push(path);
            id
        };
        self.ids.insert(handle_key, id);
        id
    }

    fn ensure_running(&self) -> Result<(), String> {
        if self.stopped {
            return Err("Native rollout stopped".into());
        }
        Ok(())
    }

    fn dispatch(&mut self, jobs: &[Job]) -> Result<(), String> {
        if jobs.is_empty() {
            return Ok(());
        }
        let Some(pool) = self.pool.as_ref() else {
            return Err("Native rollout closed".into());
        };
        if !unsafe { pool::training_pool_submit(Arc::as_ptr(pool), jobs.as_ptr(), jobs.len()) } {
            return Err(last_error());
        }
        self.running += jobs.len();
        self.stats.peak_jobs = self.stats.peak_jobs.max(self.running);
        self.stats.submissions += 1;
        Ok(())
    }

    fn refill(&mut self, jobs: &mut Vec<Job>) {
        let vocab = Arc::as_ptr(&self.vocab);
        let mut live = self.live_slots() + jobs.len();
        while live < self.config.capacity {
            if let Some(child_id) = self.pending_forks.pop_front() {
                jobs.push(self.slots[child_id].job(vocab, &self.config));
                live += 1;
            } else if let Some(slot_id) = self.pending_starts.pop_front() {
                jobs.push(self.slots[slot_id].job(vocab, &self.config));
                live += 1;
            } else {
                break;
            }
        }
    }

    fn failed(&mut self, id: usize, message: String, retryable: bool, jobs: &mut Vec<Job>) {
        let slot = &mut self.slots[id];
        slot.flight.before_layout = ptr::null();
        slot.flight.opening = None;
        slot.flight.settled = None;
        let reason = CString::new(message.replace('\0', "?")).unwrap();
        if !retryable || slot.attempt >= self.config.retries || slot.fork_parent_run_id.is_some() {
            slot.failure = Some(reason);
            self.ready.push_back(id);
            return;
        }
        slot.retry_reason = Some(reason);
        slot.attempt += 1;
        let new_attempt = slot.attempt;
        let parent_run_id = slot.run_id.clone();
        slot.position = 0;
        slot.flight.before = None;
        slot.reset_episode();
        if slot.record_steps {
            let old = std::mem::take(&mut self.arena.paths[id]);
            if !self.streaming {
                self.arena.retired.push(old);
            }
        }
        jobs.push(slot.job(Arc::as_ptr(&self.vocab), &self.config));

        // Invalidate any forks spawned from an earlier attempt of this parent slot so a
        // retried parent can never be paired with a stale suffix from attempt N-1.
        let mut kept_pending = VecDeque::with_capacity(self.pending_forks.len());
        while let Some(cid) = self.pending_forks.pop_front() {
            let child = &mut self.slots[cid];
            if child.fork_parent_slot == Some(id)
                && child.fork_parent_attempt < new_attempt
                && child.fork_parent_run_id.as_deref() == Some(parent_run_id.as_str())
            {
                child.stale_fork = true;
                child.failure = Some(CString::new("stale_parent_retry").unwrap());
                self.ready.push_back(cid);
            } else {
                kept_pending.push_back(cid);
            }
        }
        self.pending_forks = kept_pending;
        for (cid, child) in self.slots.iter_mut().enumerate() {
            if cid != id
                && child.fork_parent_slot == Some(id)
                && child.fork_parent_attempt < new_attempt
                && child.fork_parent_run_id.as_deref() == Some(parent_run_id.as_str())
                && !child.stale_fork
            {
                child.stale_fork = true;
                child.flight.cancel.store(true, Ordering::Release);
            }
        }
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
                slot.flight.opening = None;
                slot.flight.settled = None;
                if result.ok {
                    unsafe { super::session::training_drop_frame(slot.flight.out.as_mut_ptr()) };
                }
                continue;
            }
            let status = if slot.stale_fork {
                if result.ok {
                    unsafe { super::session::training_drop_frame(slot.flight.out.as_mut_ptr()) };
                }
                Err("stale_parent_retry".into())
            } else if result.ok {
                slot.accept(self.arena.active(id), &mut self.stats)
            } else {
                if result.panicked {
                    slot.attempt = self.config.retries;
                }
                Err(slot.error())
            };
            if let Err(message) = status {
                let retryable = !result.panicked && is_retryable_native_error(&message);
                self.failed(id, message, retryable, &mut jobs);
            } else if slot.position >= self.config.max_steps
                && slot.flight.before.unwrap().outcome == 0
            {
                self.failed(id, "budget".into(), false, &mut jobs);
            } else {
                self.ready.push_back(id);
            }
        }
        self.dispatch(&jobs)
    }

    fn snapshot(&mut self) -> Stats {
        if let Some(pool) = self.pool.as_ref() {
            self.stats.live_frame_bytes = pool.live_bytes();
            self.stats.peak_frame_bytes = pool.peak_bytes();
        }
        self.stats
    }

    fn close(&mut self) {
        if let Some(pool) = self.pool.take() {
            self.stopped = true;
            self.stats.live_frame_bytes = pool.live_bytes();
            self.stats.peak_frame_bytes = pool.peak_bytes();
            pool.shutdown();
            drop(pool);
            // Keep `self.slots` intact until `RolloutState` drops so any
            // in-flight `take_batch()` returning from `pool::take()`
            // can safely drop its completed `flight.out` frame under `stopped`.
        }
    }
}
// FFI clients keep the pool and all slot buffers alive through the call.
// close and destruction are exclusive, including copying the output views.
// SAFETY: Rollout serializes all mutable state behind `Mutex<RolloutState>`, and
// batch outputs only reference immutable publications.
unsafe impl Send for Rollout {}
unsafe impl Sync for Rollout {}
unsafe impl Send for NativeActorBatch {}
unsafe impl Sync for NativeActorBatch {}
unsafe impl Send for CompletedSlot {}
unsafe impl Sync for CompletedSlot {}

impl Drop for RolloutState {
    fn drop(&mut self) {
        self.close();
        self.budget.retire();
        std::mem::take(&mut self.arena).release();
    }
}

/// Select ready-queue positions for the next Actor batch, grouping slots by
/// `character_slot` so each GPU forward touches as few character MoE experts
/// as possible without starving old slots.
///
/// `ready` remains in FIFO arrival order; callers pop only the returned indices.
/// When `prioritize_oldest` is true (oldest ready slot reached `wait`), the
/// oldest slot's character cohort is emitted first (with `ready[0]` at index 0),
/// guaranteeing bounded wait. Otherwise cohorts are ordered by descending ready
/// count, tie-broken by earliest FIFO arrival.
fn select_character_grouped_batch(
    ready: &VecDeque<usize>,
    slots: &[Box<Slot>],
    max_width: usize,
    work_limit: usize,
    prioritize_oldest: bool,
) -> (Vec<usize>, usize, bool) {
    let n = ready.len();
    if n == 0 || max_width == 0 {
        return (Vec::new(), 0, false);
    }

    // Collect distinct character buckets: (character_slot, count, first_ready_pos).
    // Typically <= 6 characters, so a linear scan avoids hashing overhead.
    let mut groups: Vec<(Option<u8>, usize, usize)> = Vec::with_capacity(8);
    for (pos, &slot_id) in ready.iter().enumerate() {
        let ch = slots[slot_id].character_slot;
        if let Some(entry) = groups.iter_mut().find(|(c, _, _)| *c == ch) {
            entry.1 += 1;
        } else {
            groups.push((ch, 1, pos));
        }
    }

    if groups.len() > 1 {
        let oldest_char = slots[ready[0]].character_slot;
        groups.sort_by(|a, b| {
            if prioritize_oldest {
                let a_oldest = a.0 == oldest_char;
                let b_oldest = b.0 == oldest_char;
                if a_oldest != b_oldest {
                    return b_oldest.cmp(&a_oldest);
                }
            }
            b.1.cmp(&a.1).then_with(|| a.2.cmp(&b.2))
        });
    }

    let mut selected = Vec::with_capacity(n.min(max_width));
    let mut total_work = 0usize;
    let mut hit_work_limit = false;

    'outer: for &(target_char, _, _) in &groups {
        for (pos, &slot_id) in ready.iter().enumerate() {
            if slots[slot_id].character_slot != target_char {
                continue;
            }
            let (w, _, _, _, _) = slots[slot_id].work_estimate();
            if !selected.is_empty() && work_limit > 0 && total_work + w > work_limit {
                hit_work_limit = true;
                break 'outer;
            }
            total_work += w;
            selected.push(pos);
            if selected.len() >= max_width || (work_limit > 0 && total_work >= work_limit) {
                break 'outer;
            }
        }
    }

    (selected, total_work, hit_work_limit)
}

impl Rollout {
    #[cfg_attr(not(feature = "python"), allow(dead_code))]
    pub(crate) fn rollout_id(&self) -> u64 {
        self.rollout_id
    }

    fn make_slot(start: &BatchedStart, handle: *mut SimHandle) -> Result<Box<Slot>, String> {
        let c_ch = CString::new(start.character.as_str())
            .map_err(|_| "Invalid native start parameters".to_string())?;
        let character_slot = canonical_character_index(&start.character);
        let c_seed = CString::new(start.seed.as_str())
            .map_err(|_| "Invalid native start parameters".to_string())?;
        Ok(Box::new(Slot {
            handle,
            character: c_ch,
            character_slot,
            seed: c_seed,
            ascension: start.ascension,
            flight: Flight {
                cancel: AtomicBool::new(false),
                before: None,
                out: MaybeUninit::uninit(),
                error: [0; 1024],
                route: 0,
                logp: 0.,
                before_layout: ptr::null(),
                opening: None,
                settled: None,
            },
            attempt: 0,
            position: 0,
            leased: false,
            failure: None,
            retry_reason: None,
            run_id: start.run_id.clone(),
            group_slot: start.group_slot,
            policy_seed: start.policy_seed,
            record_steps: start.record_steps,
            floors: [0; 3],
            bosses: [0; 3],
            battles: 0,
            substantive: 0,
            native_steps: 0,
            native_forced_steps: 0,
            started: None,
            terminal_hp_fraction: None,
            victory: None,
            outcome_source: None,
            reset_history: true,
            last_visible_key: 0,
            steps: Vec::new(),
            current_layout: None,
            last_settled: None,
            current_frame: None,
            cached_work: (0, 0, 0, 0, 0),
            ready_at: None,
            was_in_combat_before_current: false,
            start_prefix: start.prefix.clone(),
            is_fork_start: false,
            fork_prefix_actions: Vec::new(),
            fork_parent_slot: None,
            fork_parent_attempt: 0,
            stale_fork: false,
            fork_parent_run_id: None,
            fork_step: None,
            fork_p0: None,
        }))
    }

    #[allow(dead_code)]
    pub(crate) fn new_batched(
        vocab: Arc<Vocabulary>,
        starts: &[BatchedStart],
        cfg: Config,
    ) -> Result<Self, String> {
        Self::new_batched_with_mode(vocab, starts, cfg, false)
    }

    #[cfg_attr(not(feature = "python"), allow(dead_code))]
    pub(crate) fn new_batched_with_mode(
        vocab: Arc<Vocabulary>,
        starts: &[BatchedStart],
        cfg: Config,
        streaming: bool,
    ) -> Result<Self, String> {
        if (!streaming && starts.is_empty()) || cfg.max_steps == 0 || cfg.capacity == 0 {
            return Err("Invalid native rollout configuration".into());
        }
        let pool = Pool::create_arc(cfg.workers, cfg.capacity, cfg.budget)?;
        let budget = pool.budget().clone();
        let initial_cap = starts.len().max(cfg.capacity);
        let mut run = RolloutState {
            pool: Some(pool),
            stopped: false,
            streaming,
            next_visible_key: 1,
            vocab,
            config: cfg,
            slots: Vec::with_capacity(initial_cap),
            ids: HashMap::with_capacity(initial_cap),
            arena: RoundArena {
                paths: Vec::with_capacity(initial_cap),
                retired: Vec::new(),
            },
            budget,
            ready: VecDeque::new(),
            pending_forks: VecDeque::new(),
            pending_starts: VecDeque::with_capacity(starts.len()),
            free_slots: Vec::new(),
            running: 0,
            leased: 0,
            finished: 0,
            stats: Stats::default(),
        };
        for start in starts {
            let handle = sim_create(1);
            let slot = match Self::make_slot(start, handle) {
                Ok(slot) => slot,
                Err(err) => {
                    sim_destroy(handle);
                    return Err(err);
                }
            };
            let id = run.alloc_slot(slot, Arc::default());
            run.pending_starts.push_back(id);
        }
        let mut jobs = Vec::new();
        run.refill(&mut jobs);
        run.dispatch(&jobs)?;
        Ok(Rollout {
            rollout_id: ROLLOUT_ID.fetch_add(1, Ordering::Relaxed),
            state: Mutex::new(run),
        })
    }

    #[cfg_attr(not(feature = "python"), allow(dead_code))]
    pub(crate) fn enqueue_starts(&self, starts: &[BatchedStart]) -> Result<Vec<usize>, String> {
        if starts.is_empty() {
            return Ok(Vec::new());
        }
        let mut state = self.state.lock();
        state.ensure_running()?;
        if !state.streaming {
            return Err("enqueue_starts requires a streaming native rollout".into());
        }
        // Validate CStrings before mutating any state.
        for start in starts {
            CString::new(start.character.as_str())
                .map_err(|_| "Invalid native start parameters".to_string())?;
            CString::new(start.seed.as_str())
                .map_err(|_| "Invalid native start parameters".to_string())?;
        }
        let mut assigned = Vec::with_capacity(starts.len());
        for start in starts {
            let handle = sim_create(1);
            let new_slot = match Self::make_slot(start, handle) {
                Ok(slot) => slot,
                Err(err) => {
                    sim_destroy(handle);
                    return Err(err);
                }
            };
            let id = state.alloc_slot(new_slot, Arc::default());
            state.pending_starts.push_back(id);
            assigned.push(id);
        }
        let mut jobs = Vec::new();
        state.refill(&mut jobs);
        state.dispatch(&jobs)?;
        Ok(assigned)
    }

    #[cfg_attr(not(feature = "python"), allow(dead_code))]
    pub(crate) fn take_batch(
        &self,
        max_width: usize,
        min_batch: usize,
        work_limit: usize,
        wait_ms: u64,
    ) -> Result<TakeBatchOutput, String> {
        let max_width = max_width.max(1);
        let wait = Duration::from_millis(wait_ms);
        let mut ended = Vec::<CompletedSlot>::new();
        // Declared BEFORE `state` so Rust's reverse drop order always releases
        // `MutexGuard<RolloutState>` before handing retired handles to `"rollout-reclaim"`.
        let mut retired = DeferReclaim(Vec::new());
        let mut state = self.state.lock();
        let drain_cap = state.config.capacity.max(max_width).max(64);
        let mut done_buf = Vec::<pool::Done>::with_capacity(drain_cap);

        loop {
            if state.stopped {
                return Ok(TakeBatchOutput {
                    batch: None,
                    ended,
                    done: true,
                });
            }

            // 0. Non-blockingly drain all already-completed worker jobs into `state.ready`
            //    so character-grouped batching sees the full ready cohort (not just a
            //    `max_width` prefix) and terminal slots retire/refill promptly.
            if state.running > 0 {
                if let Some(pool) = state.pool.clone() {
                    let cap = done_buf.capacity();
                    drop(state);
                    let count = unsafe {
                        pool::take(&pool, done_buf.as_mut_ptr(), cap, Wait::Timed(Duration::ZERO))
                    };
                    state = self.state.lock();
                    if count > 0 {
                        unsafe { done_buf.set_len(count) };
                        state.accept(&mut done_buf)?;
                    }
                    if state.stopped {
                        return Ok(TakeBatchOutput {
                            batch: None,
                            ended,
                            done: true,
                        });
                    }
                }
            }

            // 1. Drain all terminal / failed ready slots into `ended` and refill.
            let mut active_ready = VecDeque::with_capacity(state.ready.len());
            let mut drained_failure = false;
            let mut refilled = false;
            while let Some(id) = state.ready.pop_front() {
                let s = &mut *state;
                let slot = &mut s.slots[id];
                if slot.stale_fork && slot.failure.is_none() {
                    slot.failure = Some(CString::new("stale_parent_retry").unwrap());
                }
                let is_active = slot.failure.is_none()
                    && slot.flight.before.is_some_and(|v| v.outcome == 0);
                if is_active {
                    active_ready.push_back(id);
                } else {
                    drained_failure |= slot.failure.is_some();
                    s.finished += 1;
                    refilled = true;
                    let handle = std::mem::replace(&mut slot.handle, ptr::null_mut());
                    if !handle.is_null() {
                        s.ids.remove(&(handle as usize));
                        retired.0.push(OwnedSimHandle(handle));
                    }
                    let wall_ms = slot
                        .started
                        .map_or(0.0, |t| t.elapsed().as_secs_f64() * 1000.0);
                    let cleared_act3_first_boss = if slot.ascension >= 10 {
                        slot.bosses[2] > 0
                            || slot.victory == Some(true)
                            || slot
                                .flight
                                .before
                                .is_some_and(|v| v.cleared_act3_first_boss)
                    } else {
                        slot.victory == Some(true)
                    };
                    let fork_metadata = match (&slot.fork_parent_run_id, slot.fork_step, slot.fork_p0) {
                        (Some(parent), Some(step), Some(p0)) => Some((parent.clone(), step, p0)),
                        _ => None,
                    };
                    let failure_str = slot
                        .failure
                        .as_ref()
                        .map(|msg| msg.to_string_lossy().into_owned());
                    let retry_reason_str = slot
                        .retry_reason
                        .as_ref()
                        .map(|msg| msg.to_string_lossy().into_owned());
                    let trajectory = if !slot.record_steps {
                        slot.flight.before = None;
                        slot.current_layout = None;
                        slot.current_frame = None;
                        slot.last_settled = None;
                        slot.steps.clear();
                        None
                    } else if slot.failure.is_some() {
                        slot.flight.before = None;
                        slot.current_layout = None;
                        slot.current_frame = None;
                        slot.last_settled = None;
                        slot.steps.clear();
                        s.arena.paths[id] = Arc::default();
                        None
                    } else if s.streaming {
                        Some(std::mem::take(&mut s.arena.paths[id]))
                    } else {
                        Some(Arc::clone(&s.arena.paths[id]))
                    };
                    ended.push(CompletedSlot {
                        slot: id,
                        run_id: slot.run_id.clone(),
                        character: slot.character.to_string_lossy().into_owned(),
                        seed: slot.seed.to_string_lossy().into_owned(),
                        ascension: slot.ascension,
                        attempt: slot.attempt,
                        failure: failure_str,
                        retry_reason: retry_reason_str,
                        victory: slot.victory,
                        cleared_act3_first_boss,
                        outcome_source: slot.outcome_source,
                        floors: slot.floors,
                        bosses: slot.bosses,
                        substantive: slot.substantive,
                        native_steps: slot.native_steps,
                        native_forced_steps: slot.native_forced_steps,
                        wall_ms,
                        terminal_hp_fraction: slot.terminal_hp_fraction,
                        trajectory,
                        steps: std::mem::take(&mut slot.steps),
                        fork_metadata,
                    });
                    if s.streaming {
                        slot.clear_for_reuse();
                        s.free_slots.push(id);
                    }
                }
            }
            state.ready = active_ready;
            if drained_failure {
                if let Some(pool) = state.pool.as_ref() {
                    pool.set_rollout_failure(false);
                }
            }
            if refilled {
                let mut jobs = Vec::new();
                state.refill(&mut jobs);
                state.dispatch(&jobs)?;
            }

            // 2. Check if we can emit a batch now.
            let active_len = state.ready.len();
            let all_done = if state.streaming {
                state.stopped
            } else {
                active_len == 0
                    && state.running == 0
                    && state.leased == 0
                    && state.pending_starts.is_empty()
                    && state.pending_forks.is_empty()
            };
            if all_done {
                return Ok(TakeBatchOutput {
                    batch: None,
                    ended,
                    done: true,
                });
            }

            if active_len > 0 {
                let oldest_elapsed = state.slots[state.ready[0]]
                    .ready_at
                    .map_or(Duration::ZERO, |t| t.elapsed());
                let prioritize_oldest = oldest_elapsed >= wait;
                let (selected_positions, total_work, hit_work_limit) =
                    select_character_grouped_batch(
                        &state.ready,
                        &state.slots,
                        max_width,
                        work_limit,
                        prioritize_oldest,
                    );
                let emit_count = selected_positions.len();
                let should_emit = emit_count >= max_width
                    || emit_count >= min_batch
                    || hit_work_limit
                    || (work_limit > 0 && total_work >= work_limit)
                    || state.running == 0
                    || prioritize_oldest;

                if should_emit {
                    // Extract selected slots in character-grouped order while keeping
                    // unselected slots in `state.ready` in their original FIFO order.
                    let mut taken = vec![false; active_len];
                    let mut batch_slot_ids = Vec::with_capacity(emit_count);
                    for &pos in &selected_positions {
                        taken[pos] = true;
                        batch_slot_ids.push(state.ready[pos]);
                    }
                    let mut remaining = VecDeque::with_capacity(active_len.saturating_sub(emit_count));
                    for (pos, id) in state.ready.drain(..).enumerate() {
                        if !taken[pos] {
                            remaining.push_back(id);
                        }
                    }
                    state.ready = remaining;

                    let mut items = Vec::with_capacity(emit_count);
                    let mut batch_work = 0usize;
                    let mut total_rows = 0usize;
                    let mut total_terms = 0usize;
                    let mut scene_span = 0usize;

                    for id in batch_slot_ids {
                        let s = &mut *state;
                        let visible_key = s.next_visible_key;
                        s.next_visible_key += 1;
                        let slot = &mut s.slots[id];
                        slot.leased = true;
                        s.leased += 1;
                        slot.last_visible_key = visible_key;
                        let reset_flag = std::mem::take(&mut slot.reset_history);
                        let pseed = online_policy_seed(slot.policy_seed, slot.group_slot, slot.position);
                        let dkey = draw_key(pseed);
                        let (work, row_count, term_count, action_count, token_count) =
                            slot.work_estimate();
                        batch_work += work;
                        total_rows += row_count;
                        total_terms += term_count;
                        scene_span += token_count;

                        let (frame, view) = slot
                            .current_frame
                            .as_ref()
                            .expect("Active batched slot missing current_frame");
                        let layout = slot
                            .current_layout
                            .as_ref()
                            .expect("Active batched slot missing current_layout");

                        items.push(NativeActorBatchItem {
                            slot: id,
                            run_id: slot.run_id.clone(),
                            character: slot.character.to_string_lossy().into_owned(),
                            character_slot: slot.character_slot,
                            policy_seed: pseed,
                            draw_key: dkey,
                            visible_key,
                            action_count,
                            token_count,
                            reset_flag,
                            row_count,
                            term_count,
                            frame: Arc::clone(frame),
                            view: *view,
                            layout: Arc::clone(layout),
                            settled: slot.last_settled.clone(),
                            prev_action_ordinal: slot.flight.route,
                            position: slot.position,
                            is_combat_entry: view.in_combat != 0 && !slot.was_in_combat_before_current,
                        });
                    }
                    return Ok(TakeBatchOutput {
                        batch: Some(NativeActorBatch {
                            rollout_id: self.rollout_id,
                            items,
                            work: batch_work,
                            total_rows,
                            total_terms,
                            scene_span,
                        }),
                        ended,
                        done: false,
                    });
                }
            }

            // 3. If nothing is running (only leased slots remain), return any ended slots or stop waiting.
            if state.running == 0 {
                return Ok(TakeBatchOutput {
                    batch: None,
                    ended,
                    done: false,
                });
            }

            // 4. Wait on pool without busy-spinning.
            let limit = if active_len == 0 {
                if state.leased > 0 {
                    Wait::Timed(wait.min(Duration::from_micros(500)))
                } else {
                    Wait::First
                }
            } else {
                let oldest_elapsed = state.slots[state.ready[0]]
                    .ready_at
                    .map_or(Duration::ZERO, |t| t.elapsed());
                Wait::Timed(wait.saturating_sub(oldest_elapsed))
            };
            let Some(pool) = state.pool.clone() else {
                return Ok(TakeBatchOutput {
                    batch: None,
                    ended,
                    done: true,
                });
            };
            let capacity = done_buf.capacity();
            drop(state);
            if !retired.0.is_empty() {
                reclaim_handles(std::mem::take(&mut retired.0));
            }
            let count = unsafe { pool::take(&pool, done_buf.as_mut_ptr(), capacity, limit) };
            state = self.state.lock();
            if count > 0 {
                unsafe { done_buf.set_len(count) };
                state.accept(&mut done_buf)?;
            } else if active_len == 0 && state.leased > 0 {
                return Ok(TakeBatchOutput {
                    batch: None,
                    ended,
                    done: state.stopped,
                });
            } else if active_len > 0 {
                // Timed out while waiting for more active items; next loop iteration will emit.
                continue;
            }
        }
    }

    #[cfg_attr(not(feature = "python"), allow(dead_code))]
    pub(crate) fn fork_batch(
        &self,
        rollout_id: u64,
        specs: &[ForkSpec],
    ) -> Result<Vec<usize>, String> {
        if rollout_id != self.rollout_id {
            return Err("Foreign rollout batch".into());
        }
        if specs.is_empty() {
            return Ok(Vec::new());
        }
        let mut state = self.state.lock();
        state.ensure_running()?;
        // Validate every fork request atomically before creating any child slot.
        for (idx, spec) in specs.iter().enumerate() {
            if specs[..idx].iter().any(|prev| prev.parent_slot == spec.parent_slot) {
                return Err("Duplicate fork parent slot".into());
            }
            let parent = state
                .slots
                .get(spec.parent_slot)
                .filter(|s| {
                    s.leased
                        && s.record_steps
                        && s.fork_parent_run_id.is_none()
                        && s.flight.before.is_some()
                        && s.current_frame.is_some()
                        && s.current_layout.is_some()
                        && s.last_visible_key == spec.parent_visible_key
                })
                .ok_or_else(|| "Stale, ineligible, or foreign fork parent slot".to_string())?;
            let ord = usize::try_from(spec.alt_ordinal)
                .map_err(|_| "Invalid native fork action".to_string())?;
            let view = parent.flight.before.unwrap();
            let frame = unsafe { &(*view.owner).frame };
            if ord >= frame.operations.len() {
                return Err("Invalid native fork action".into());
            }
            if !spec.alt_logp.is_finite() || spec.alt_logp > 0.0 {
                return Err("Invalid fork behavior probability".into());
            }
            if !spec.fork_p0.is_finite() || spec.fork_p0 <= 0.0 || spec.fork_p0 >= 1.0 {
                return Err("Invalid fork trunk probability p0".into());
            }
        }
        let mut child_ids = Vec::with_capacity(specs.len());
        for spec in specs {
            let (
                character,
                character_slot,
                seed,
                ascension,
                position,
                substantive,
                floors,
                bosses,
                battles,
                was_in_combat_before_current,
                parent_run_id,
                parent_attempt,
                prefix_actions,
                current_frame,
                current_layout,
                last_settled,
                before_view,
                before_layout,
                last_visible_key,
            ) = {
                let p = &state.slots[spec.parent_slot];
                (
                    p.character.clone(),
                    p.character_slot,
                    p.seed.clone(),
                    p.ascension,
                    p.position,
                    p.substantive,
                    p.floors,
                    p.bosses,
                    p.battles,
                    p.was_in_combat_before_current,
                    p.run_id.clone(),
                    p.attempt,
                    p.steps.iter().map(|s| s.action_ordinal).collect::<Vec<_>>(),
                    p.current_frame.clone(),
                    p.current_layout.clone(),
                    p.last_settled.clone(),
                    p.flight.before,
                    p.flight.before_layout,
                    p.last_visible_key,
                )
            };
            let handle = sim_create(1);
            let mut traj = Trajectory::default();
            if let Some((frame_arc, _)) = current_frame.as_ref() {
                traj.boundary = Some(Arc::clone(frame_arc));
            }
            let child_slot = Box::new(Slot {
                handle,
                character,
                character_slot,
                seed,
                ascension,
                flight: Flight {
                    cancel: AtomicBool::new(false),
                    before: before_view,
                    out: MaybeUninit::uninit(),
                    error: [0; 1024],
                    route: spec.alt_ordinal as usize,
                    logp: spec.alt_logp,
                    before_layout,
                    opening: None,
                    settled: None,
                },
                attempt: 0,
                position,
                leased: false,
                failure: None,
                retry_reason: None,
                run_id: spec.child_run_id.clone(),
                group_slot: spec.child_group_slot,
                policy_seed: spec.child_policy_seed,
                record_steps: true,
                floors,
                bosses,
                battles,
                substantive,
                native_steps: 0,
                native_forced_steps: 0,
                started: None,
                terminal_hp_fraction: None,
                victory: None,
                outcome_source: None,
                reset_history: true,
                last_visible_key,
                steps: Vec::new(),
                current_layout,
                last_settled,
                current_frame,
                cached_work: (0, 0, 0, 0, 0),
                ready_at: None,
                was_in_combat_before_current,
                start_prefix: Vec::new(),
                is_fork_start: true,
                fork_prefix_actions: prefix_actions,
                fork_parent_slot: Some(spec.parent_slot),
                fork_parent_attempt: parent_attempt,
                stale_fork: false,
                fork_parent_run_id: Some(parent_run_id),
                fork_step: Some(position),
                fork_p0: Some(spec.fork_p0),
            });
            let child_id = state.alloc_slot(child_slot, Arc::new(traj));
            state.pending_forks.push_back(child_id);
            child_ids.push(child_id);
        }
        let mut jobs = Vec::new();
        state.refill(&mut jobs);
        state.dispatch(&jobs)?;
        Ok(child_ids)
    }

    #[cfg_attr(not(feature = "python"), allow(dead_code))]
    pub(crate) fn submit_batch(
        &self,
        rollout_id: u64,
        slots: &[usize],
        visible_keys: &[u64],
        ordinals: &[i32],
        logps: Option<&[f64]>,
        errors: &[Option<&str>],
    ) -> Result<(), String> {
        if rollout_id != self.rollout_id {
            return Err("Foreign rollout batch".into());
        }
        let n = slots.len();
        if visible_keys.len() != n
            || ordinals.len() != n
            || logps.is_some_and(|values| values.len() != n)
            || errors.len() != n
        {
            return Err("Mismatched submit_batch argument lengths".into());
        }
        let mut state = self.state.lock();
        state.ensure_running()?;
        // Validate whole batch before mutating any slot.
        for i in 0..n {
            let id = slots[i];
            if slots[..i].contains(&id) {
                return Err("Duplicate rollout slot".into());
            }
            let slot = state
                .slots
                .get(id)
                .filter(|s| {
                    s.leased
                        && s.flight.before.is_some()
                        && s.last_visible_key == visible_keys[i]
                })
                .ok_or_else(|| "Stale or foreign rollout batch".to_string())?;
            if errors[i].is_none() {
                if logps.map_or(slot.record_steps, |values| !values[i].is_finite() || values[i] > 0.0) {
                    return Err("Invalid behavior probability".into());
                }
                let ord = usize::try_from(ordinals[i])
                    .map_err(|_| "Invalid native action".to_string())?;
                let view = slot.flight.before.unwrap();
                let frame = unsafe { &(*view.owner).frame };
                if ord >= frame.operations.len() {
                    return Err("Invalid native action".into());
                }
            }
        }
        let mut jobs = Vec::with_capacity(n);
        let mut dispatched_slots = Vec::with_capacity(n);
        for i in 0..n {
            let id = slots[i];
            let s = &mut *state;
            s.leased -= 1;
            s.slots[id].leased = false;
            if let Some(err_msg) = errors[i] {
                s.failed(id, err_msg.to_string(), true, &mut jobs);
                if s.slots[id].failure.is_some() {
                    if let Some(pool) = s.pool.as_ref() {
                        pool.set_rollout_failure(true);
                    }
                }
            } else {
                let vocab = Arc::as_ptr(&s.vocab);
                let cfg = &s.config;
                let slot = &mut s.slots[id];
                slot.flight.route = ordinals[i] as usize;
                // Summary slots have no trajectory or downstream logp consumer.
                slot.flight.logp = logps.map_or(0., |values| values[i]);
                jobs.push(slot.job(vocab, cfg));
                dispatched_slots.push(id);
            }
        }
        state.refill(&mut jobs);
        if let Err(err) = state.dispatch(&jobs) {
            for id in dispatched_slots {
                let slot = &mut state.slots[id];
                if !slot.leased {
                    slot.leased = true;
                    state.leased += 1;
                }
            }
            return Err(err);
        }
        Ok(())
    }

    #[cfg_attr(not(feature = "python"), allow(dead_code))]
    pub(crate) fn stats(&self) -> Stats {
        self.state.lock().snapshot()
    }

    pub(crate) fn stop(&self) {
        let mut state = self.state.lock();
        if !state.stopped {
            state.stopped = true;
            // Cancel and wake takers without freeing their pool or slot buffers.
            if let Some(pool) = state.pool.as_ref() {
                pool.stop();
            }
        }
    }

    pub(crate) fn close(&self) {
        self.state.lock().close();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn failed_opening(vocab: Arc<Vocabulary>, retries: usize) -> (Box<Rollout>, Vec<pool::Done>) {
        let starts: Vec<BatchedStart> = [0, 1]
            .into_iter()
            .map(|i| BatchedStart {
                character: "Ironclad".to_string(),
                seed: "seed".to_string(),
                ascension: 99, // Fail in reset_training before running a game.
                run_id: format!("r{i}"),
                group_slot: i,
                policy_seed: 100 + i as u64,
                record_steps: true,
                prefix: Vec::new(),
            })
            .collect();
        let cfg = Config {
            workers: 1,
            capacity: 1,
            budget: 16 * 1024,
            timeout_ms: 1000,
            max_steps: 1,
            retries,
            privileged: false,
            scene_depth: usize::MAX,
        };
        unsafe {
            let run = Box::new(Rollout::new_batched(vocab, &starts, cfg).unwrap());
            let pool = run.state.lock().pool.clone().unwrap();
            let mut result = MaybeUninit::uninit();
            assert_eq!(pool::training_pool_take(Arc::as_ptr(&pool), result.as_mut_ptr(), 1), 1);
            let result = result.assume_init();
            assert!(!result.ok);
            (run, vec![result])
        }
    }

    #[test]
    fn stop_releases_a_successful_frame_in_transit() {
        let vocab = Arc::new(Vocabulary::default());
        let (run, mut done) = failed_opening(vocab, 1);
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
        run.stop();
        let mut state = run.state.lock();
        state.accept(&mut done).unwrap();
        assert_eq!(state.running, 0);
        assert!(state.ready.is_empty());
        assert!(budget.reserve(limit, &cancel, Duration::ZERO).is_some());
    }

    #[test]
    fn stop_during_handoff_does_not_retry_or_accept_feedback() {
        let vocab = Arc::new(Vocabulary::default());
        let (run, mut done) = failed_opening(vocab, 1);
        run.stop();
        {
            let mut state = run.state.lock();
            state.accept(&mut done).unwrap();
            assert_eq!(state.running, 0);
            assert_eq!(state.slots[0].attempt, 0);
            assert_eq!(state.stats.submissions, 1);
        }
        assert!(run
            .submit_batch(run.rollout_id(), &[], &[], &[], None, &[])
            .is_err());
    }

    #[test]
    fn deterministic_rng_matches_python() {
        // Reference values from Python:
        // GroupSlot(0, "r", 12345).seed(0) == 0x97c68ec0655d4a98
        // GroupSlot(0, "r", 12345).seed(7) == 0x8f5418b048558995
        // draw_key(s0) == 0x9d68f918961bddce
        // draw_key(s7) == 0x181e98ccdd8e86f4
        let s0 = online_policy_seed(12345, 0, 0);
        let s7 = online_policy_seed(12345, 0, 7);
        assert_eq!(s0, 0x97c6_8ec0_655d_4a98);
        assert_eq!(s7, 0x8f54_18b0_4855_8995);
        assert_eq!(draw_key(s0), 0x9d68_f918_961b_ddce);
        assert_eq!(draw_key(s7), 0x181e_98cc_dd8e_86f4);
    }

    #[test]
    fn stop_before_draining_a_failure_does_not_refill() {
        let vocab = Arc::new(Vocabulary::default());
        let (run, mut done) = failed_opening(vocab, 0);
        run.state.lock().accept(&mut done).unwrap();
        assert_eq!(run.state.lock().ready.len(), 1);
        run.stop();
        let out = run.take_batch(1, 1, 1 << 20, 0).unwrap();
        assert!(out.batch.is_none());
        assert!(out.ended.is_empty());
        assert!(out.done);
        let state = run.state.lock();
        assert_eq!(state.pending_starts.len(), 1);
        assert_eq!(state.stats.submissions, 1);
    }

    fn default_test_vocab() -> Arc<Vocabulary> {
        let fork_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .ancestors()
            .find(|p| p.join("campaign").is_dir() && p.join("versions").is_dir())
            .expect("spire-sim root containing campaign/ and versions/");
        let (vocab, _summary) =
            crate::training::schema::build_default_vocabulary(fork_dir, None, None)
                .expect("default vocab");
        Arc::new(vocab)
    }

    fn batched_start(character: &str, seed: &str, run_id: &str, group_slot: usize) -> BatchedStart {
        BatchedStart {
            character: character.to_string(),
            seed: seed.to_string(),
            ascension: 0,
            run_id: run_id.to_string(),
            group_slot,
            policy_seed: 101 + group_slot as u64,
            record_steps: false,
            prefix: Vec::new(),
        }
    }

    #[test]
    fn take_batch_emits_prefix_immediately_when_next_ready_hits_work_limit() {
        let vocab = default_test_vocab();
        let starts = vec![
            batched_start("Ironclad", "work-limit-0", "r0", 0),
            batched_start("Silent", "work-limit-1", "r1", 1),
        ];
        let cfg = Config {
            workers: 2,
            capacity: 2,
            budget: 64 * 1024 * 1024,
            timeout_ms: 5000,
            max_steps: 10,
            retries: 0,
            privileged: false,
            scene_depth: 5,
        };
        let run = Rollout::new_batched(vocab, &starts, cfg).unwrap();

        // Drain both initial worker completions into `state.ready`.
        let mut done_buf = Vec::<pool::Done>::with_capacity(2);
        let pool = run.state.lock().pool.clone().unwrap();
        while run.state.lock().ready.len() < 2 {
            let count = unsafe { pool::take(&pool, done_buf.as_mut_ptr(), 2, Wait::First) };
            assert!(count > 0);
            unsafe { done_buf.set_len(count) };
            run.state.lock().accept(&mut done_buf).unwrap();
        }

        let work_limit = {
            let mut state = run.state.lock();
            assert_eq!(state.ready.len(), 2);
            let id0 = state.ready[0];
            let id1 = state.ready[1];
            let (w0, _, _, _, _) = state.slots[id0].work_estimate();
            let (w1, _, _, _, _) = state.slots[id1].work_estimate();
            assert!(w0 > 0 && w1 > 1, "expected positive work estimates: {w0}, {w1}");
            // Keep oldest_elapsed fresh and simulate an in-flight worker so ONLY hit_work_limit triggers emission.
            state.slots[id0].ready_at = Some(Instant::now());
            state.running = 1;
            w0 + w1 - 1
        };

        let started = Instant::now();
        let out = run.take_batch(2, 2, work_limit, 5000).unwrap();
        let elapsed = started.elapsed();

        assert!(!out.done);
        let batch = out.batch.expect("expected immediate 1-item prefix emission");
        assert_eq!(batch.items.len(), 1);
        assert!(
            elapsed < Duration::from_millis(500),
            "hit_work_limit should emit immediately instead of waiting 5000ms (took {elapsed:?})"
        );

        run.state.lock().running = 0;
        run.close();
    }

    #[test]
    fn take_batch_returns_none_promptly_when_leased_and_worker_is_busy() {
        let vocab = default_test_vocab();
        let starts = vec![
            batched_start("Ironclad", "leased-stall-0", "r0", 0),
            batched_start("Silent", "leased-stall-1", "r1", 1),
        ];
        let cfg = Config {
            workers: 1,
            capacity: 2,
            budget: 64 * 1024 * 1024,
            timeout_ms: 5000,
            max_steps: 10,
            retries: 0,
            privileged: false,
            scene_depth: 5,
        };
        let run = Rollout::new_batched(vocab, &starts, cfg).unwrap();

        // Take both initial slots so both are leased.
        let initial = run.take_batch(2, 2, 1 << 20, 5000).unwrap();
        let batch = initial.batch.expect("expected initial 2-item batch");
        assert_eq!(batch.items.len(), 2);

        // Hold almost all frame budget so the submitted worker blocks inside Budget::reserve
        // while slot 0 remains leased (`state.leased == 1`, `state.running == 1`, `active_len == 0`).
        let cancel = AtomicBool::new(false);
        let budget = run.state.lock().budget.clone();
        let limit = run.state.lock().config.budget;
        let held_charge = {
            let live = run.state.lock().pool.as_ref().unwrap().live_bytes();
            let remaining = limit.saturating_sub(live);
            budget
                .reserve(remaining, &cancel, Duration::ZERO)
                .expect("should reserve remaining frame budget")
        };

        let slot1 = batch.items[1].slot;
        let vkey1 = batch.items[1].visible_key;
        run.submit_batch(
            batch.rollout_id,
            &[slot1],
            &[vkey1],
            &[0],
            None,
            &[None],
        )
        .unwrap();

        assert_eq!(run.state.lock().leased, 1);
        assert_eq!(run.state.lock().running, 1);

        let started = Instant::now();
        let out = run.take_batch(2, 1, 1 << 20, 5000).unwrap();
        let elapsed = started.elapsed();

        assert!(out.batch.is_none());
        assert!(!out.done);
        assert!(
            elapsed < Duration::from_millis(200),
            "leased take_batch should return promptly via bounded 500us wait (took {elapsed:?})"
        );

        drop(held_charge);
        run.close();
    }

    #[test]
    fn recorded_steps_keep_before_only_on_first_step_and_skip_terminal_after_layout() {
        let vocab = default_test_vocab();
        let starts = vec![BatchedStart {
            character: "Ironclad".to_string(),
            seed: "step-dedup-0".to_string(),
            ascension: 0,
            run_id: "r-dedup".to_string(),
            group_slot: 0,
            policy_seed: 7,
            record_steps: true,
            prefix: Vec::new(),
        }];
        let cfg = Config {
            workers: 1,
            capacity: 1,
            budget: 64 * 1024 * 1024,
            timeout_ms: 5000,
            max_steps: 1500,
            retries: 0,
            privileged: false,
            scene_depth: 5,
        };
        let run = Rollout::new_batched(vocab, &starts, cfg).unwrap();

        let mut completed = Vec::new();
        loop {
            let out = run.take_batch(1, 1, 1 << 20, 5000).unwrap();
            completed.extend(out.ended);
            if out.done {
                break;
            }
            if let Some(batch) = out.batch {
                let it = &batch.items[0];
                run.submit_batch(
                    batch.rollout_id,
                    &[it.slot],
                    &[it.visible_key],
                    &[0],
                    Some(&[-0.5]),
                    &[None],
                )
                .unwrap();
            }
        }
        assert_eq!(completed.len(), 1);
        let slot = &completed[0];
        assert!(slot.steps.len() >= 2, "expected multiple recorded steps, got {}", slot.steps.len());
        assert!(slot.steps[0].before_frame.is_some());
        assert!(slot.steps[0].before_layout.is_some());
        for rec in &slot.steps[1..] {
            assert!(rec.before_frame.is_none());
            assert!(rec.before_layout.is_none());
        }
        // Verify terminal settle skips building `after_layout`.
        let last = slot.steps.last().unwrap();
        let mut terminal_frame = crate::training::frame::Frame::default();
        terminal_frame.outcome = 2;
        let term_pub = Published::from_test_frame(
            terminal_frame,
            Arc::clone(&last.after_frame.scene_policy),
        );
        let first_before = slot.steps[0].before_frame.as_ref().unwrap();
        let first_layout = slot.steps[0].before_layout.as_ref().unwrap();
        let term_settled = unsafe {
            super::super::settle::settle_native_step(
                &first_before.0,
                &term_pub,
                &first_layout.layout,
                5,
                0,
            )
            .unwrap()
        };
        assert!(
            term_settled.after_layout.is_none(),
            "terminal step must not build after_layout"
        );
        run.close();
    }

    #[test]
    fn fork_batch_diverges_cleanly_from_parent_and_records_suffix_only() {
        let vocab = default_test_vocab();
        let starts = vec![BatchedStart {
            character: "CHARACTER.IRONCLAD".into(),
            seed: "FORK-UNIT-01".into(),
            ascension: 0,
            run_id: "parent-0".into(),
            group_slot: 0,
            policy_seed: 123,
            record_steps: true,
            prefix: Vec::new(),
        }];
        let cfg = Config {
            workers: 2,
            capacity: 2,
            budget: 256 << 20,
            timeout_ms: 15_000,
            max_steps: 1500,
            retries: 0,
            privileged: true,
            scene_depth: 5,
        };
        let run = Rollout::new_batched(vocab.clone(), &starts, cfg).unwrap();
        let mut completed = Vec::new();
        let mut forked_at: Option<usize> = None;
        let mut fork_vkey: Option<u64> = None;
        loop {
            let out = run.take_batch(2, 1, 1 << 20, 5000).unwrap();
            completed.extend(out.ended);
            if out.done {
                break;
            }
            if let Some(batch) = out.batch {
                let mut slots = Vec::new();
                let mut vkeys = Vec::new();
                let mut ords = Vec::new();
                let mut logps = Vec::new();
                let mut errs = Vec::new();
                let mut forks = Vec::new();
                for it in &batch.items {
                    if forked_at.is_none() && it.run_id == "parent-0" && it.position >= 1 && it.action_count >= 2 {
                        forked_at = Some(it.position);
                        fork_vkey = Some(it.visible_key);
                        forks.push(ForkSpec {
                            parent_slot: it.slot,
                            parent_visible_key: it.visible_key,
                            child_run_id: "child-0".into(),
                            child_group_slot: 2,
                            child_policy_seed: 999,
                            alt_ordinal: 1,
                            alt_logp: -0.7,
                            fork_p0: 0.6,
                        });
                    }
                    slots.push(it.slot);
                    vkeys.push(it.visible_key);
                    ords.push(0);
                    logps.push(-0.5);
                    errs.push(None);
                }
                if !forks.is_empty() {
                    let ids = run.fork_batch(batch.rollout_id, &forks).unwrap();
                    assert_eq!(ids.len(), 1);
                }
                run.submit_batch(batch.rollout_id, &slots, &vkeys, &ords, Some(&logps), &errs)
                    .unwrap();
            }
        }
        run.close();
        let fork_step = forked_at.expect("parent should reach a multi-action step to fork");
        assert_eq!(completed.len(), 2);
        let parent = completed.iter().find(|c| c.run_id == "parent-0").unwrap();
        let child = completed.iter().find(|c| c.run_id == "child-0").unwrap();
        assert!(parent.failure.is_none() && child.failure.is_none());
        assert_eq!(child.fork_metadata, Some(("parent-0".into(), fork_step, 0.6)));
        assert_eq!(parent.steps[fork_step].action_ordinal, 0);
        assert_eq!(child.steps[0].action_ordinal, 1);
        assert_eq!(child.steps[0].visible_key, fork_vkey.unwrap());
        assert_eq!(parent.steps[fork_step].visible_key, child.steps[0].visible_key);
        assert!((child.steps[0].logp - (-0.7)).abs() < 1e-9);
        assert_eq!(child.steps.len() + fork_step, child.substantive);
        assert!(child.steps[0].before_frame.is_some());
        assert!(child.steps[0].before_layout.is_some());

        // Regression test: child's post-fork frames must match a fresh non-forked rollout
        // executing the exact same action sequence field-for-field (rows, actions, sections, hidden).
        let ref_starts = vec![BatchedStart {
            character: "CHARACTER.IRONCLAD".into(),
            seed: "FORK-UNIT-01".into(),
            ascension: 0,
            run_id: "ref-0".into(),
            group_slot: 0,
            policy_seed: 123,
            record_steps: true,
            prefix: Vec::new(),
        }];
        let ref_cfg = Config {
            workers: 1,
            capacity: 1,
            budget: 256 << 20,
            timeout_ms: 15_000,
            max_steps: 1500,
            retries: 0,
            privileged: true,
            scene_depth: 5,
        };
        let ref_run = Rollout::new_batched(vocab.clone(), &ref_starts, ref_cfg).unwrap();
        let mut ref_completed = Vec::new();
        loop {
            let out = ref_run.take_batch(1, 1, 1 << 20, 5000).unwrap();
            ref_completed.extend(out.ended);
            if out.done {
                break;
            }
            if let Some(batch) = out.batch {
                let it = &batch.items[0];
                let ord = if it.position == fork_step { 1 } else { 0 };
                ref_run
                    .submit_batch(
                        batch.rollout_id,
                        &[it.slot],
                        &[it.visible_key],
                        &[ord],
                        Some(&[-0.5]),
                        &[None],
                    )
                    .unwrap();
            }
        }
        ref_run.close();
        let ref_slot = &ref_completed[0];
        assert_eq!(child.steps.len() + fork_step, ref_slot.steps.len());
        for (idx, child_step) in child.steps.iter().enumerate() {
            let ref_step = &ref_slot.steps[fork_step + idx];
            let cf = &child_step.after_frame.frame;
            let rf = &ref_step.after_frame.frame;
            assert_eq!(cf.rows.offsets, rf.rows.offsets, "step {idx} row offsets mismatch");
            assert_eq!(cf.rows.indices, rf.rows.indices, "step {idx} row indices mismatch");
            assert_eq!(cf.rows.weights, rf.rows.weights, "step {idx} row weights mismatch");
            assert_eq!(cf.operations, rf.operations, "step {idx} operations mismatch");
            assert_eq!(cf.edges, rf.edges, "step {idx} edges mismatch");
            assert_eq!(cf.sections, rf.sections, "step {idx} sections mismatch");
            assert_eq!(cf.act, rf.act, "step {idx} act mismatch");
            assert_eq!(cf.in_combat, rf.in_combat, "step {idx} in_combat mismatch");
            assert_eq!(cf.outcome, rf.outcome, "step {idx} outcome mismatch");
        }

        // Regression test (P1-04): budget-exhausted slot must immediately clear steps & release frames.
        let bud_cfg = Config {
            workers: 1,
            capacity: 1,
            budget: 64 << 20,
            timeout_ms: 10_000,
            max_steps: 3,
            retries: 0,
            privileged: true,
            scene_depth: 5,
        };
        let bud_run = Rollout::new_batched(vocab, &ref_starts, bud_cfg).unwrap();
        let mut bud_completed = Vec::new();
        loop {
            let out = bud_run.take_batch(1, 1, 1 << 20, 5000).unwrap();
            bud_completed.extend(out.ended);
            if out.done {
                break;
            }
            if let Some(batch) = out.batch {
                let it = &batch.items[0];
                bud_run
                    .submit_batch(
                        batch.rollout_id,
                        &[it.slot],
                        &[it.visible_key],
                        &[0],
                        Some(&[-0.5]),
                        &[None],
                    )
                    .unwrap();
            }
        }
        assert_eq!(bud_completed.len(), 1);
        assert_eq!(bud_completed[0].failure.as_deref(), Some("budget"));
        assert!(bud_completed[0].steps.is_empty(), "budget failure must clear steps immediately");
        bud_run.close();
    }

    #[test]
    fn take_batch_groups_by_character_and_avoids_starving_oldest() {
        let vocab = default_test_vocab();
        let starts = vec![
            batched_start("Ironclad", "cg-0", "r0", 0),
            batched_start("Silent", "cg-1", "r1", 1),
            batched_start("Silent", "cg-2", "r2", 2),
            batched_start("Defect", "cg-3", "r3", 3),
            batched_start("Silent", "cg-4", "r4", 4),
            batched_start("Ironclad", "cg-5", "r5", 5),
        ];
        let cfg = Config {
            workers: 2,
            capacity: 6,
            budget: 64 * 1024 * 1024,
            timeout_ms: 5000,
            max_steps: 10,
            retries: 0,
            privileged: false,
            scene_depth: 5,
        };
        let run = Rollout::new_batched(vocab, &starts, cfg).unwrap();

        // Drain all 6 initial completions into `state.ready`.
        let mut done_buf = Vec::<pool::Done>::with_capacity(6);
        let pool = run.state.lock().pool.clone().unwrap();
        while run.state.lock().ready.len() < 6 {
            let count = unsafe { pool::take(&pool, done_buf.as_mut_ptr(), 6, Wait::First) };
            assert!(count > 0);
            unsafe { done_buf.set_len(count) };
            run.state.lock().accept(&mut done_buf).unwrap();
        }

        // Case 1: Fresh queue (`oldest_elapsed < wait`) in deterministic interleaved order
        // [r0(I), r1(S), r2(S), r3(D), r4(S), r5(I)]. Largest cohort is Silent (3),
        // followed by Ironclad (2), then Defect (1). Requesting max_width=4 should emit
        // all 3 Silent slots contiguously (in FIFO order r1, r2, r4) + r0(I), leaving
        // [r3(D), r5(I)] in original FIFO order.
        {
            let mut state = run.state.lock();
            state.ready = (0..6).collect();
            let now = Instant::now();
            for s in &mut state.slots {
                s.ready_at = Some(now);
            }
        }
        let out = run.take_batch(4, 4, 1 << 20, 5000).unwrap();
        let batch = out.batch.expect("expected character-grouped batch");
        let run_ids: Vec<&str> = batch.items.iter().map(|it| it.run_id.as_str()).collect();
        assert_eq!(run_ids, vec!["r1", "r2", "r4", "r0"]);
        {
            let state = run.state.lock();
            let rem_ids: Vec<&str> = state
                .ready
                .iter()
                .map(|&id| state.slots[id].run_id.as_str())
                .collect();
            assert_eq!(rem_ids, vec!["r3", "r5"]);
        }

        // Case 2: Oldest slot exceeded `wait` (`prioritize_oldest = true`).
        // Re-populate ready queue [r3(D), r0(I), r1(S), r2(S), r4(S), r5(I)] where r3(D)
        // is stale. Requesting max_width=3 must emit r3(D) first so it cannot starve,
        // then fill with the largest remaining cohort Silent (r1, r2).
        {
            let mut state = run.state.lock();
            for s in &mut state.slots {
                s.leased = false;
                s.ready_at = Some(Instant::now());
            }
            state.leased = 0;
            state.slots[3].ready_at = Some(Instant::now() - Duration::from_secs(10));
            state.ready = VecDeque::from(vec![3, 0, 1, 2, 4, 5]);
        }
        let out2 = run.take_batch(3, 3, 1 << 20, 10).unwrap();
        let batch2 = out2.batch.expect("expected starvation-free batch");
        let run_ids2: Vec<&str> = batch2.items.iter().map(|it| it.run_id.as_str()).collect();
        assert_eq!(run_ids2, vec!["r3", "r1", "r2"]);

        run.close();
    }

    #[test]
    fn take_batch_drains_full_pool_so_character_grouping_sees_all_ready_slots() {
        let vocab = default_test_vocab();
        let chars = ["Ironclad", "Silent", "Defect", "Regent", "Necrobinder", "Fool"];
        let starts: Vec<BatchedStart> = (0..36)
            .map(|i| batched_start(chars[i % chars.len()], &format!("drain-cg-{i}"), &format!("r{i}"), i))
            .collect();
        let cfg = Config {
            workers: 4,
            capacity: 36,
            budget: 128 * 1024 * 1024,
            timeout_ms: 5000,
            max_steps: 10,
            retries: 0,
            privileged: false,
            scene_depth: 5,
        };
        let run = Rollout::new_batched(vocab, &starts, cfg).unwrap();
        // Wait until all 36 initial resets have completed inside `pool` (still untouched in `state.ready`).
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            if run.state.lock().ready.is_empty() {
                std::thread::sleep(Duration::from_millis(20));
            }
            // Give workers ample time to finish all 36 lightweight initial resets.
            break;
        }
        std::thread::sleep(Duration::from_millis(250));

        // Request max_width=6: with full pool draining (36 ready = 6 per character),
        // take_batch must emit all 6 slots of a single character rather than 6 mixed characters.
        let out = run.take_batch(6, 6, 1 << 20, 5000).unwrap();
        let batch = out.batch.expect("expected single-character batch");
        assert_eq!(batch.items.len(), 6);
        let distinct: std::collections::HashSet<_> =
            batch.items.iter().map(|it| it.character_slot).collect();
        assert_eq!(
            distinct.len(),
            1,
            "expected full pool drain to yield 1 character for width=6, got {} distinct",
            distinct.len()
        );
        run.close();
    }

    #[test]
    fn restart_with_prefix_matches_full_run_suffix_exactly() {
        let vocab = default_test_vocab();
        let make_cfg = || Config {
            workers: 1,
            capacity: 1,
            budget: 128 << 20,
            timeout_ms: 15_000,
            max_steps: 1500,
            retries: 0,
            privileged: true,
            scene_depth: 5,
        };
        let full_run = Rollout::new_batched(
            vocab.clone(),
            &[BatchedStart {
                character: "CHARACTER.IRONCLAD".into(),
                seed: "FDR-PREFIX-01".into(),
                ascension: 0,
                run_id: "full-0".into(),
                group_slot: 0,
                policy_seed: 77,
                record_steps: true,
                prefix: Vec::new(),
            }],
            make_cfg(),
        )
        .unwrap();
        let mut full_done = Vec::new();
        loop {
            let out = full_run.take_batch(1, 1, 1 << 20, 5000).unwrap();
            full_done.extend(out.ended);
            if out.done {
                break;
            }
            if let Some(batch) = out.batch {
                let it = &batch.items[0];
                full_run
                    .submit_batch(
                        batch.rollout_id,
                        &[it.slot],
                        &[it.visible_key],
                        &[0],
                        Some(&[-0.5]),
                        &[None],
                    )
                    .unwrap();
            }
        }
        full_run.close();
        assert_eq!(full_done.len(), 1);
        let full = &full_done[0];
        assert!(full.failure.is_none());
        assert!(full.steps.len() >= 6, "expected >= 6 steps, got {}", full.steps.len());

        let k = 3;
        let prefix: Vec<usize> = full.steps[..k].iter().map(|s| s.action_ordinal).collect();
        let restart_run = Rollout::new_batched(
            vocab,
            &[BatchedStart {
                character: "CHARACTER.IRONCLAD".into(),
                seed: "FDR-PREFIX-01".into(),
                ascension: 0,
                run_id: "restart-0".into(),
                group_slot: 0,
                policy_seed: 77,
                record_steps: true,
                prefix,
            }],
            make_cfg(),
        )
        .unwrap();
        let mut restart_done = Vec::new();
        loop {
            let out = restart_run.take_batch(1, 1, 1 << 20, 5000).unwrap();
            restart_done.extend(out.ended);
            if out.done {
                break;
            }
            if let Some(batch) = out.batch {
                let it = &batch.items[0];
                restart_run
                    .submit_batch(
                        batch.rollout_id,
                        &[it.slot],
                        &[it.visible_key],
                        &[0],
                        Some(&[-0.5]),
                        &[None],
                    )
                    .unwrap();
            }
        }
        restart_run.close();
        assert_eq!(restart_done.len(), 1);
        let restarted = &restart_done[0];
        assert!(restarted.failure.is_none(), "restart failed: {:?}", restarted.failure);
        assert_eq!(restarted.victory, full.victory);
        assert_eq!(restarted.steps.len(), full.steps.len() - k);
        assert_eq!(
            restarted.steps[0].after_view.floor,
            full.steps[k].after_view.floor
        );
        assert_eq!(
            restarted.steps[0].after_view.act,
            full.steps[k].after_view.act
        );
    }

    #[test]
    fn streaming_pool_recycles_slots_and_releases_arena_paths() {
        let vocab = Arc::new(Vocabulary::default());
        let cfg = Config {
            workers: 2,
            capacity: 2,
            budget: 64 * 1024 * 1024,
            timeout_ms: 15_000,
            max_steps: 20,
            retries: 0,
            privileged: false,
            scene_depth: 5,
        };
        let make_start = |i: usize| BatchedStart {
            character: "Ironclad".to_string(),
            seed: format!("STREAM-SEED-{i}"),
            ascension: 0,
            run_id: format!("stream-{i}"),
            group_slot: 0,
            policy_seed: 1000 + i as u64,
            record_steps: true,
            prefix: Vec::new(),
        };
        let initial = vec![make_start(0), make_start(1)];
        let run = Rollout::new_batched_with_mode(vocab, &initial, cfg, true).unwrap();
        let mut next_idx = 2usize;
        let target_completed = 6usize;
        let mut completed_ids = Vec::new();

        while completed_ids.len() < target_completed {
            let out = run.take_batch(2, 1, 1 << 20, 50).unwrap();
            assert!(!out.done, "streaming pool must not auto-complete before stop()");
            if !out.ended.is_empty() {
                let mut refills = Vec::new();
                for item in out.ended {
                    completed_ids.push(item.run_id.clone());
                    if let Some(traj) = item.trajectory {
                        // Streaming mode moves the Arc out of RoundArena so strong_count == 1.
                        assert_eq!(Arc::strong_count(&traj), 1);
                    }
                    if next_idx < target_completed {
                        refills.push(make_start(next_idx));
                        next_idx += 1;
                    }
                }
                if !refills.is_empty() {
                    let reused = run.enqueue_starts(&refills).unwrap();
                    assert!(reused.iter().all(|&id| id < 2), "expected recycled slot IDs < 2, got {reused:?}");
                }
            }
            if let Some(batch) = out.batch {
                let slots: Vec<usize> = batch.items.iter().map(|it| it.slot).collect();
                let keys: Vec<u64> = batch.items.iter().map(|it| it.visible_key).collect();
                let ords = vec![0i32; slots.len()];
                let logps = vec![-0.5f64; slots.len()];
                let errs = vec![None; slots.len()];
                run.submit_batch(batch.rollout_id, &slots, &keys, &ords, Some(&logps), &errs)
                    .unwrap();
            }
        }

        {
            let st = run.state.lock();
            assert_eq!(st.slots.len(), 2, "streaming pool must bound slot vector size to capacity");
            assert!(st.ids.len() <= 2, "streaming pool must prune retired handles from ids map");
            assert!(st.arena.retired.is_empty());
        }
        run.stop();
        let after_stop = run.take_batch(2, 1, 1 << 20, 10).unwrap();
        assert!(after_stop.done);
        run.close();
        assert_eq!(completed_ids.len(), target_completed);
    }

    #[test]
    fn streaming_fork_batch_recycles_slots_and_clears_fork_metadata() {
        let vocab = default_test_vocab();
        let cfg = Config {
            workers: 2,
            capacity: 2,
            budget: 64 * 1024 * 1024,
            timeout_ms: 15_000,
            max_steps: 20,
            retries: 0,
            privileged: true,
            scene_depth: 5,
        };
        let make_parent = |wave: usize| BatchedStart {
            character: "CHARACTER.IRONCLAD".to_string(),
            seed: "FORK-UNIT-01".to_string(),
            ascension: 0,
            run_id: format!("parent-{wave}"),
            group_slot: 0,
            policy_seed: 2000 + wave as u64,
            record_steps: true,
            prefix: Vec::new(),
        };
        let run = Rollout::new_batched_with_mode(vocab, &[make_parent(0)], cfg, true).unwrap();

        let total_waves = 6usize;
        let mut wave = 0usize;
        let mut wave_forked = false;
        let mut wave_parent_done = false;
        let mut wave_child_done = false;
        let mut parent_completions = 0usize;
        let mut child_completions = 0usize;
        let mut fork_child_slots = Vec::new();

        while wave < total_waves {
            let out = run.take_batch(2, 1, 1 << 20, 50).unwrap();
            assert!(!out.done, "streaming pool must not auto-complete before stop()");
            for item in out.ended {
                let expected_parent = format!("parent-{wave}");
                let expected_child = format!("child-{wave}");
                if item.run_id == expected_parent {
                    assert!(
                        item.fork_metadata.is_none(),
                        "reused parent slot must not inherit stale fork metadata: {:?}",
                        item.fork_metadata
                    );
                    wave_parent_done = true;
                    parent_completions += 1;
                } else if item.run_id == expected_child {
                    let (parent_id, _step, p0) = item
                        .fork_metadata
                        .as_ref()
                        .expect("fork child must preserve fork metadata");
                    assert_eq!(parent_id, &expected_parent);
                    assert!((*p0 - 0.6).abs() < 1e-9);
                    wave_child_done = true;
                    child_completions += 1;
                } else {
                    panic!("unexpected completed run_id: {}", item.run_id);
                }
            }

            if wave_parent_done && wave_child_done {
                {
                    let st = run.state.lock();
                    assert_eq!(
                        st.slots.len(),
                        2,
                        "repeated streaming forks must reuse slots instead of growing slots vec"
                    );
                    assert_eq!(
                        st.arena.paths.len(),
                        2,
                        "repeated streaming forks must bound arena.paths to slot capacity"
                    );
                    assert_eq!(st.free_slots.len(), 2);
                    assert!(st.ids.is_empty());
                    for &free_id in &st.free_slots {
                        let slot = &st.slots[free_id];
                        assert!(slot.fork_parent_slot.is_none());
                        assert_eq!(slot.fork_parent_attempt, 0);
                        assert!(!slot.stale_fork);
                        assert!(slot.fork_parent_run_id.is_none());
                        assert!(slot.fork_step.is_none());
                        assert!(slot.fork_p0.is_none());
                        assert!(!slot.is_fork_start);
                        assert!(slot.fork_prefix_actions.is_empty());
                    }
                }
                wave += 1;
                if wave < total_waves {
                    wave_forked = false;
                    wave_parent_done = false;
                    wave_child_done = false;
                    let assigned = run.enqueue_starts(&[make_parent(wave)]).unwrap();
                    assert_eq!(assigned.len(), 1);
                    assert!(
                        assigned[0] < 2,
                        "expected recycled slot ID < 2 for parent-{wave}, got {}",
                        assigned[0]
                    );
                }
                continue;
            }

            if let Some(batch) = out.batch {
                let mut slots = Vec::with_capacity(batch.items.len());
                let mut keys = Vec::with_capacity(batch.items.len());
                let mut ords = Vec::with_capacity(batch.items.len());
                let mut logps = Vec::with_capacity(batch.items.len());
                let mut errs = Vec::with_capacity(batch.items.len());
                let mut forks = Vec::new();
                let expected_parent = format!("parent-{wave}");
                for it in &batch.items {
                    if !wave_forked
                        && it.run_id == expected_parent
                        && it.position >= 1
                        && it.action_count >= 2
                    {
                        wave_forked = true;
                        forks.push(ForkSpec {
                            parent_slot: it.slot,
                            parent_visible_key: it.visible_key,
                            child_run_id: format!("child-{wave}"),
                            child_group_slot: 1,
                            child_policy_seed: 3000 + wave as u64,
                            alt_ordinal: 1,
                            alt_logp: -0.7,
                            fork_p0: 0.6,
                        });
                    }
                    slots.push(it.slot);
                    keys.push(it.visible_key);
                    ords.push(0);
                    logps.push(-0.5);
                    errs.push(None);
                }
                if !forks.is_empty() {
                    let child_ids = run.fork_batch(batch.rollout_id, &forks).unwrap();
                    assert_eq!(child_ids.len(), 1);
                    assert!(
                        child_ids[0] < 2,
                        "expected fork_batch to reuse slot ID < 2 on wave {wave}, got {}",
                        child_ids[0]
                    );
                    fork_child_slots.push(child_ids[0]);
                }
                run.submit_batch(batch.rollout_id, &slots, &keys, &ords, Some(&logps), &errs)
                    .unwrap();
            }
        }

        assert_eq!(parent_completions, total_waves);
        assert_eq!(child_completions, total_waves);
        assert_eq!(fork_child_slots.len(), total_waves);
        run.stop();
        let after_stop = run.take_batch(2, 1, 1 << 20, 10).unwrap();
        assert!(after_stop.done);
        run.close();
    }
}
