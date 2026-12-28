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
    pub act_before: u32,
    pub floors_before: [u32; 3],
    pub bosses_before: [u32; 3],
    pub hp_fraction_before: Option<f32>,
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
pub struct Start {
    pub(crate) character: *const c_char,
    pub(crate) seed: *const c_char,
    pub(crate) ascension: u8,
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

pub struct Output {
    pub(crate) slot: usize,
    pub(crate) attempt: usize,
    pub(crate) position: usize,
    pub(crate) frame: Option<(Arc<Published>, View)>,
    pub(crate) trajectory: Option<Arc<Trajectory>>,
    pub(crate) failure: Option<String>,
    pub(crate) retry_reason: Option<String>,
    pub(crate) opening: Option<Arc<super::scene::CompiledLayout>>,
    pub(crate) settled: Option<Box<super::settle::SettledNative>>,
}

#[repr(C)]
pub struct Sample {
    pub(crate) slot: usize,
    pub(crate) owner: *const super::session::Published,
    pub(crate) route: usize,
    pub(crate) logp: f64,
    pub(crate) failure: *const c_char,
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
    act: u32,
    substantive: usize,
    native_steps: u64,
    native_forced_steps: u64,
    started: Option<Instant>,
    terminal_hp_fraction: Option<f32>,
    current_hp_fraction: Option<f32>,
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
        self.act = 0;
        self.substantive = 0;
        self.native_steps = 0;
        self.native_forced_steps = 0;
        self.started = None;
        self.terminal_hp_fraction = None;
        self.current_hp_fraction = None;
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
    }

    fn job(&mut self, vocab: *const Vocabulary, cfg: &Config) -> Job {
        let f = &mut self.flight;
        if f.before.is_none() {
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
        }
    }

    fn update_episode_accumulators(&mut self, next: &View) {
        for i in 0..3 {
            self.floors[i] += next.floors[i];
            self.bosses[i] += next.bosses[i];
        }
        self.battles += next.battles;
        self.act = if next.act > 0 {
            (next.act - 1).min(2)
        } else if self.bosses[1] > 0 {
            2
        } else if self.bosses[0] > 0 {
            1
        } else {
            0
        };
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
        if self.victory == Some(false) {
            self.current_hp_fraction = Some(0.0);
            self.terminal_hp_fraction = Some(0.0);
        } else if next.in_combat == 0 || self.victory == Some(true) {
            let hp = if next.player_hp_fraction >= 0.0 {
                Some(next.player_hp_fraction)
            } else {
                None
            };
            self.current_hp_fraction = hp;
            if self.victory == Some(true) {
                self.terminal_hp_fraction = hp;
            }
        } else {
            self.current_hp_fraction = None;
        }
    }

    fn accept(
        &mut self,
        path: &mut Trajectory,
        stats: &mut Stats,
        batched: bool,
    ) -> Result<(), String> {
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
            self.position += usize::from(f.before.is_some());
            self.substantive = self.position;
            self.current_layout = f.opening.take();
            self.current_frame = Some((publication, next));
            self.update_episode_accumulators(&next);
        } else if let Some(before) = f.before {
            let pub_clone = if batched {
                Some(Arc::clone(&publication))
            } else {
                None
            };
            unsafe { path.push(&before, f.route, publication, f.logp) };
            self.position += 1;
            f.before_layout = f
                .settled
                .as_ref()
                .and_then(|s| s.after_layout.as_ref())
                .map_or(ptr::null(), |l| ptr::from_ref(&l.layout));
            if batched {
                let battle_before = self.battles;
                let act_before = self.act;
                let floors_before = self.floors;
                let bosses_before = self.bosses;
                let hp_fraction_before = self.current_hp_fraction;
                let prev_frame_view = self.current_frame.take();
                let prev_layout = self.current_layout.take();
                let in_combat = prev_frame_view
                    .as_ref()
                    .is_some_and(|(_, v)| v.in_combat != 0);
                let route = self.flight.route;
                let logp = self.flight.logp;
                let settled_arc: Option<Arc<SettledNative>> =
                    self.flight.settled.take().map(Arc::from);
                let after_layout = settled_arc
                    .as_ref()
                    .and_then(|s| s.after_layout.as_ref().map(Arc::clone));
                let after_frame = pub_clone.unwrap();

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
                        act_before,
                        floors_before,
                        bosses_before,
                        hp_fraction_before,
                    });
                }
                self.current_layout = after_layout;
                self.last_settled = settled_arc;
                self.current_frame = Some((after_frame, next));
            }
        } else {
            let pub_clone = if batched {
                Some(Arc::clone(&publication))
            } else {
                None
            };
            path.boundary = Some(publication);
            f.before_layout = f
                .opening
                .as_ref()
                .map_or(ptr::null(), |v| ptr::from_ref(&v.layout));
            if batched {
                let opening_layout = self.flight.opening.take();
                self.update_episode_accumulators(&next);
                self.current_layout = opening_layout;
                self.last_settled = None;
                self.current_frame = pub_clone.map(|p| (p, next));
            }
        }
        self.flight.before = Some(next);
        self.cached_work = if batched && next.outcome == 0 {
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
        let rows = layout.actor.row_count;
        let terms = if let Some(csr) = &layout.csr {
            csr.get(rows).copied().unwrap_or(0) as usize
        } else {
            frame.frame.rows.indices.len()
        };
        let g = &layout.actor.graph;
        let messages = g.fold_src.len() + g.cold_members.len();
        let tags = g.tag_rows.len();
        let work = rows + terms + messages + tags;
        let output_rows = layout.actor.outputs.as_ref().map_or(rows, Vec::len);
        let cold_slots = g.cold_piles.len() * layout.layout.cold_pool_slots;
        let token_count = output_rows + cold_slots;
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
    batched: bool,
    next_visible_key: u64,
    vocab: *const Vocabulary,
    vocab_keepalive: Option<Arc<Vocabulary>>,
    config: Config,
    // Workers and leased FFI views borrow slot buffers while other slots change.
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
        while self.next < self.slots.len() && self.next - self.finished < self.config.capacity {
            jobs.push(self.slots[self.next].job(self.vocab, &self.config));
            self.next += 1;
        }
    }

    fn failed(&mut self, id: usize, message: String, retryable: bool, jobs: &mut Vec<Job>) {
        let slot = &mut self.slots[id];
        slot.flight.before_layout = ptr::null();
        slot.flight.opening = None;
        slot.flight.settled = None;
        let reason = CString::new(message.replace('\0', "?")).unwrap();
        if !retryable || slot.attempt >= self.config.retries {
            slot.failure = Some(reason);
            self.ready.push_back(id);
            return;
        }
        slot.retry_reason = Some(reason);
        slot.attempt += 1;
        slot.position = 0;
        slot.flight.before = None;
        slot.reset_episode();
        if slot.record_steps {
            self.arena
                .retired
                .push(std::mem::take(&mut self.arena.paths[id]));
        }
        jobs.push(slot.job(self.vocab, &self.config));
    }

    fn accept(&mut self, done: &mut Vec<pool::Done>) -> Result<(), String> {
        let count = done.len();
        self.running -= count;
        let mut jobs = Vec::new();
        let batched = self.batched;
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
            let status = if result.ok {
                slot.accept(self.arena.active(id), &mut self.stats, batched)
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

    fn drain(&mut self, width: usize, retired_handles: &mut Vec<OwnedSimHandle>) -> Result<Vec<Output>, String> {
        let count = width.min(self.ready.len());
        let mut drained_failure = false;
        let mut items = Vec::with_capacity(count);
        for id in self.ready.drain(..count) {
            let slot = &mut self.slots[id];
            drained_failure |= slot.failure.is_some();
            let view = slot.flight.before;
            slot.leased = slot.failure.is_none() && view.is_some_and(|v| v.outcome == 0);
            if slot.leased {
                self.leased += 1;
            } else {
                self.finished += 1;
                let handle = std::mem::replace(&mut slot.handle, ptr::null_mut());
                if !handle.is_null() {
                    retired_handles.push(OwnedSimHandle(handle));
                }
            }
            let frame = view.and_then(|v| {
                if v.owner.is_null() {
                    None
                } else {
                    unsafe {
                        Arc::increment_strong_count(v.owner);
                        Some((Arc::from_raw(v.owner), v))
                    }
                }
            });
            let trajectory = if slot.leased {
                None
            } else if slot.failure.is_some() {
                slot.flight.before = None;
                slot.current_layout = None;
                slot.current_frame = None;
                slot.last_settled = None;
                self.arena.paths[id] = Arc::default();
                None
            } else {
                Some(Arc::clone(&self.arena.paths[id]))
            };
            let failure = slot
                .failure
                .as_ref()
                .map(|s| s.to_string_lossy().into_owned());
            let retry_reason = slot
                .retry_reason
                .as_ref()
                .map(|s| s.to_string_lossy().into_owned());
            items.push(Output {
                slot: id,
                attempt: slot.attempt,
                position: slot.position,
                frame,
                trajectory,
                failure,
                retry_reason,
                opening: slot.flight.opening.take(),
                settled: slot.flight.settled.take(),
            });
        }
        if drained_failure
            && !self
                .ready
                .iter()
                .any(|&id| self.slots[id].failure.is_some())
        {
            if let Some(pool) = self.pool.as_ref() {
                pool.set_rollout_failure(false);
            }
        }
        let mut jobs = Vec::new();
        self.refill(&mut jobs);
        self.dispatch(&jobs)?;
        Ok(items)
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
        let mut dispatched_slots = Vec::with_capacity(samples.len());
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
                    true,
                    &mut jobs,
                );
                // Only feedback arrives outside take. Internal failures are
                // already visible to the collector and retain its batch wait.
                if self.slots[s.slot].failure.is_some() {
                    if let Some(pool) = self.pool.as_ref() {
                        pool.set_rollout_failure(true);
                    }
                }
            } else {
                slot.flight.route = s.route;
                slot.flight.logp = s.logp;
                jobs.push(slot.job(self.vocab, &self.config));
                dispatched_slots.push(s.slot);
            }
        }
        if let Err(err) = self.dispatch(&jobs) {
            for id in dispatched_slots {
                let slot = &mut self.slots[id];
                if !slot.leased {
                    slot.leased = true;
                    self.leased += 1;
                }
            }
            return Err(err);
        }
        Ok(())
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
            // in-flight `take()` / `take_batch()` returning from `pool::take()`
            // can safely drop its completed `flight.out` frame under `stopped`.
        }
    }
}
// FFI clients keep the pool and all slot buffers alive through the call.
// close and destruction are exclusive, including copying the output views.
// SAFETY: Rollout serializes all mutable state behind `Mutex<RolloutState>`, and
// Output is an owned handoff value whose pointers reference immutable publications.
unsafe impl Send for Rollout {}
unsafe impl Sync for Rollout {}
unsafe impl Send for Output {}
unsafe impl Send for NativeActorBatch {}
unsafe impl Sync for NativeActorBatch {}
unsafe impl Send for CompletedSlot {}
unsafe impl Sync for CompletedSlot {}

impl Rollout {
    fn take(
        &self,
        width: usize,
        wait: Duration,
        wait_for_first: bool,
    ) -> Result<Vec<Output>, String> {
        let mut done = Vec::<pool::Done>::with_capacity(width);
        let mut deadline = None;
        let mut retired = DeferReclaim(Vec::new());
        let mut state = self.state.lock();
        while !state.stopped && state.ready.len() < width && state.running > 0 {
            let limit = if (state.leased == 0 || wait_for_first) && state.ready.is_empty() {
                Wait::First
            } else {
                let start = deadline.get_or_insert_with(Instant::now);
                Wait::Timed(wait.saturating_sub(start.elapsed()))
            };
            let Some(pool) = state.pool.clone() else {
                break;
            };
            let capacity = width - state.ready.len();
            drop(state);
            let count = unsafe { pool::take(&pool, done.as_mut_ptr(), capacity, limit) };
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
            return Ok(Vec::new());
        }
        state.drain(width, &mut retired.0)
    }
}

impl Drop for RolloutState {
    fn drop(&mut self) {
        self.close();
        self.budget.retire();
        std::mem::take(&mut self.arena).release();
    }
}

impl Rollout {
    pub(crate) fn new(
        vocab: Arc<Vocabulary>,
        starts: &[(String, String, u8)],
        cfg: Config,
    ) -> Result<Self, String> {
        let c_starts: Vec<(CString, CString, u8)> = starts
            .iter()
            .map(|(ch, seed, asc)| {
                let c_ch = CString::new(ch.as_str())
                    .map_err(|_| "Invalid native start parameters".to_string())?;
                let c_seed = CString::new(seed.as_str())
                    .map_err(|_| "Invalid native start parameters".to_string())?;
                Ok((c_ch, c_seed, *asc))
            })
            .collect::<Result<Vec<_>, String>>()?;
        let raw_starts: Vec<Start> = c_starts
            .iter()
            .map(|(ch, seed, asc)| Start {
                character: ch.as_ptr(),
                seed: seed.as_ptr(),
                ascension: *asc,
            })
            .collect();
        let vocab_ptr = Arc::as_ptr(&vocab);
        let run = unsafe { Self::new_raw(vocab_ptr, &raw_starts, cfg)? };
        run.state.lock().vocab_keepalive = Some(vocab);
        Ok(run)
    }

    pub(crate) unsafe fn new_raw(
        vocab: *const Vocabulary,
        starts: &[Start],
        cfg: Config,
    ) -> Result<Self, String> {
        if vocab.is_null() || starts.is_empty() || cfg.max_steps == 0 || cfg.capacity == 0 {
            return Err("Invalid native rollout configuration".into());
        }
        let pool = Pool::create_arc(cfg.workers, cfg.capacity, cfg.budget)?;
        let budget = pool.budget().clone();
        let mut run = RolloutState {
            pool: Some(pool),
            stopped: false,
            batched: false,
            next_visible_key: 1,
            vocab,
            vocab_keepalive: None,
            config: cfg,
            slots: Vec::with_capacity(starts.len()),
            ids: HashMap::with_capacity(starts.len()),
            arena: RoundArena {
                paths: Vec::with_capacity(starts.len()),
                retired: Vec::new(),
            },
            budget,
            ready: VecDeque::new(),
            next: 0,
            running: 0,
            leased: 0,
            finished: 0,
            stats: Stats::default(),
        };
        for start in starts {
            let id = run.slots.len();
            let handle = sim_create(1);
            run.ids.insert(handle as usize, id);
            run.arena.paths.push(Arc::default());
            let character = CStr::from_ptr(start.character).to_owned();
            let character_slot = character.to_str().ok().and_then(canonical_character_index);
            run.slots.push(Box::new(Slot {
                handle,
                character,
                character_slot,
                seed: CStr::from_ptr(start.seed).to_owned(),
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
                run_id: String::new(),
                group_slot: 0,
                policy_seed: 0,
                record_steps: true,
                floors: [0; 3],
                bosses: [0; 3],
                battles: 0,
                act: 0,
                substantive: 0,
                native_steps: 0,
                native_forced_steps: 0,
                started: None,
                terminal_hp_fraction: None,
                current_hp_fraction: None,
                victory: None,
                outcome_source: None,
                reset_history: false,
                last_visible_key: 0,
                steps: Vec::new(),
                current_layout: None,
                last_settled: None,
                current_frame: None,
                cached_work: (0, 0, 0, 0, 0),
                ready_at: None,
            }));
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
    pub(crate) fn rollout_id(&self) -> u64 {
        self.rollout_id
    }

    #[cfg_attr(not(feature = "python"), allow(dead_code))]
    pub(crate) fn new_batched(
        vocab: Arc<Vocabulary>,
        starts: &[BatchedStart],
        cfg: Config,
    ) -> Result<Self, String> {
        if starts.is_empty() || cfg.max_steps == 0 || cfg.capacity == 0 {
            return Err("Invalid native rollout configuration".into());
        }
        let pool = Pool::create_arc(cfg.workers, cfg.capacity, cfg.budget)?;
        let budget = pool.budget().clone();
        let vocab_ptr = Arc::as_ptr(&vocab);
        let mut run = RolloutState {
            pool: Some(pool),
            stopped: false,
            batched: true,
            next_visible_key: 1,
            vocab: vocab_ptr,
            vocab_keepalive: Some(vocab),
            config: cfg,
            slots: Vec::with_capacity(starts.len()),
            ids: HashMap::with_capacity(starts.len()),
            arena: RoundArena {
                paths: Vec::with_capacity(starts.len()),
                retired: Vec::new(),
            },
            budget,
            ready: VecDeque::new(),
            next: 0,
            running: 0,
            leased: 0,
            finished: 0,
            stats: Stats::default(),
        };
        for start in starts {
            let c_ch = CString::new(start.character.as_str())
                .map_err(|_| "Invalid native start parameters".to_string())?;
            let character_slot = canonical_character_index(&start.character);
            let c_seed = CString::new(start.seed.as_str())
                .map_err(|_| "Invalid native start parameters".to_string())?;
            let id = run.slots.len();
            let handle = sim_create(1);
            run.ids.insert(handle as usize, id);
            run.arena.paths.push(Arc::default());
            run.slots.push(Box::new(Slot {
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
                act: 0,
                substantive: 0,
                native_steps: 0,
                native_forced_steps: 0,
                started: None,
                terminal_hp_fraction: None,
                current_hp_fraction: None,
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
            }));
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
    pub(crate) fn take_batch(
        &self,
        max_width: usize,
        min_batch: usize,
        work_limit: usize,
        wait_ms: u64,
    ) -> Result<TakeBatchOutput, String> {
        let max_width = max_width.max(1);
        let wait = Duration::from_millis(wait_ms);
        let mut done_buf = Vec::<pool::Done>::with_capacity(max_width.max(64));
        let mut ended = Vec::<CompletedSlot>::new();
        // Declared BEFORE `state` so Rust's reverse drop order always releases
        // `MutexGuard<RolloutState>` before handing retired handles to `"rollout-reclaim"`.
        let mut retired = DeferReclaim(Vec::new());
        let mut state = self.state.lock();

        loop {
            if state.stopped {
                return Ok(TakeBatchOutput {
                    batch: None,
                    ended,
                    done: true,
                });
            }

            // 1. Drain all terminal / failed ready slots into `ended` and refill.
            let mut active_ready = VecDeque::with_capacity(state.ready.len());
            let mut drained_failure = false;
            let mut refilled = false;
            while let Some(id) = state.ready.pop_front() {
                let s = &mut *state;
                let slot = &mut s.slots[id];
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
                        retired.0.push(OwnedSimHandle(handle));
                    }
                    let wall_ms = slot
                        .started
                        .map_or(0.0, |t| t.elapsed().as_secs_f64() * 1000.0);
                    let trajectory = if !slot.record_steps {
                        slot.flight.before = None;
                        slot.current_layout = None;
                        slot.current_frame = None;
                        slot.last_settled = None;
                        None
                    } else if slot.failure.is_some() {
                        slot.flight.before = None;
                        slot.current_layout = None;
                        slot.current_frame = None;
                        slot.last_settled = None;
                        s.arena.paths[id] = Arc::default();
                        None
                    } else {
                        Some(Arc::clone(&s.arena.paths[id]))
                    };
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
                    ended.push(CompletedSlot {
                        slot: id,
                        run_id: slot.run_id.clone(),
                        character: slot.character.to_string_lossy().into_owned(),
                        seed: slot.seed.to_string_lossy().into_owned(),
                        ascension: slot.ascension,
                        attempt: slot.attempt,
                        failure: slot
                            .failure
                            .as_ref()
                            .map(|s| s.to_string_lossy().into_owned()),
                        retry_reason: slot
                            .retry_reason
                            .as_ref()
                            .map(|s| s.to_string_lossy().into_owned()),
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
                    });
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
            let all_done = active_len == 0 && state.running == 0 && state.leased == 0;
            if all_done {
                return Ok(TakeBatchOutput {
                    batch: None,
                    ended,
                    done: true,
                });
            }

            if active_len > 0 {
                let mut total_work = 0usize;
                let mut emit_count = 0usize;
                let mut hit_work_limit = false;
                for &id in &state.ready {
                    let (w, _, _, _, _) = state.slots[id].work_estimate();
                    if emit_count > 0 && work_limit > 0 && total_work + w > work_limit {
                        hit_work_limit = true;
                        break;
                    }
                    total_work += w;
                    emit_count += 1;
                    if emit_count >= max_width || (work_limit > 0 && total_work >= work_limit) {
                        break;
                    }
                }
                let oldest_elapsed = state.slots[state.ready[0]]
                    .ready_at
                    .map_or(Duration::ZERO, |t| t.elapsed());
                let should_emit = emit_count >= max_width
                    || emit_count >= min_batch
                    || hit_work_limit
                    || (work_limit > 0 && total_work >= work_limit)
                    || state.running == 0
                    || oldest_elapsed >= wait;

                if should_emit {
                    let mut items = Vec::with_capacity(emit_count);
                    let mut batch_work = 0usize;
                    let mut total_rows = 0usize;
                    let mut total_terms = 0usize;
                    let mut scene_span = 0usize;

                    for _ in 0..emit_count {
                        let s = &mut *state;
                        let id = s.ready.pop_front().unwrap();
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
            let capacity = (max_width.saturating_sub(active_len)).max(1).min(done_buf.capacity());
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
                let vocab = s.vocab;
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

    pub(crate) fn take_outputs(
        &self,
        width: usize,
        wait: Duration,
        wait_for_first: bool,
    ) -> Result<Vec<Output>, String> {
        self.take(width, wait, wait_for_first)
    }

    pub(crate) fn submit_samples(&self, samples: &[Sample]) -> Result<(), String> {
        self.state.lock().submit(samples)
    }

    pub(crate) fn stats(&self) -> Stats {
        self.state.lock().snapshot()
    }

    pub(crate) fn set_active_workers(&self, limit: usize) {
        let state = self.state.lock();
        if let Some(pool) = state.pool.as_ref() {
            pool.set_active_limit(limit);
        }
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
            scene_depth: usize::MAX,
        };
        unsafe {
            let run = Box::new(Rollout::new_raw(vocab, &starts, cfg).unwrap());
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
        run.stop();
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
        run.stop();
        let mut state = run.state.lock();
        state.accept(&mut done).unwrap();
        assert_eq!(state.running, 0);
        assert_eq!(state.slots[0].attempt, 0);
        assert_eq!(state.stats.submissions, 1);
        assert!(state.submit(&[]).is_err());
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
        let vocab = Vocabulary::default();
        let (run, mut done) = failed_opening(&vocab, 0);
        run.state.lock().accept(&mut done).unwrap();
        assert_eq!(run.state.lock().ready.len(), 1);
        run.stop();
        assert!(run.take(1, Duration::ZERO, true).unwrap().is_empty());
        let state = run.state.lock();
        assert_eq!(state.next, 1);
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
        }];
        let cfg = Config {
            workers: 1,
            capacity: 1,
            budget: 64 * 1024 * 1024,
            timeout_ms: 5000,
            max_steps: 4,
            retries: 0,
            privileged: false,
            scene_depth: 5,
        };
        let run = Rollout::new_batched(vocab, &starts, cfg).unwrap();

        let mut completed = Vec::new();
        for _ in 0..8 {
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
}
