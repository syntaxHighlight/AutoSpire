//! Multi-threaded OS-thread-pinned Rust sampling pool + zero-copy GPU batcher.
//!
//! Each OS thread owns `K` pinned `NativeTrainingEngine` instances (`sts2-core`'s
//! `thread_local! ACTIVE` arena is activated before every sim step) plus a thread-local
//! `EncCache`. Workers advance non-GPU steps (controllers, forced actions, terminal/save
//! finalization, SPOC1 obs-cache, digests, gae-scalars, shard member) in parallel and
//! feed encoded decisions directly into the shared GPU batcher's pinned host slabs.

pub mod batcher;
pub mod obs_cache;
pub mod rollout_state;
pub mod table_alloc;
pub mod zlib_ffi;

use crate::enc::critic::encode_private;
use crate::enc::representation::{observation, observation_split, RustObservation};
use crate::enc::vocab::EncAssets;
use crate::enc::EncCache;
use crate::pool::batcher::{assemble_batch_into_slabs, DecisionInput, PackOutcome, SlabWriters};
use crate::pool::obs_cache::CachedStepInput;
use crate::pool::rollout_state::{
    clean_frame_in_place_opt, controller_for, extract_player_round, finalize_run_payload,
    potion_of, public_inventory_state, segment_key, serialize_split_frame_and_digest, stand_split,
    treasure_candidate, vitals, CompletedRunPayload, FightLog, FightTracker, InlineBoundaryFrames,
    JobSpec, MacroRec, MilestoneLedger, RoundConfig, StepRec, ValueBoundaries,
    DENSE_REWARD_VERSION, EVENT_RULE, TREASURE_RULE,
};
use crate::pool::table_alloc::GlobalTables;
use crate::pool::zlib_ffi::{gzip_compress, sha256_hex};
use crate::sim::engine::{NativeTrainingEngine, SplitFrame};
use serde_json::{json, Value};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// Fast per-thread SplitMix64 PRNG for uniform tie-breaking among merged SELECT_ONE copies.
struct FastRng(u64);
impl FastRng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9e3779b97f4a7c15))
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    fn gen_range(&mut self, n: usize) -> usize {
        if n <= 1 {
            0
        } else {
            (self.next_u64() as usize) % n
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PendingKind {
    Policy,
    BoundaryBefore,
    BoundaryAfter,
}

pub struct PendingDecision {
    pub kind: PendingKind,
    pub worker_id: usize,
    pub slot_id: usize,
    pub obs: RustObservation,
    pub legal_mask: Vec<bool>,
    pub cand_indices: Vec<usize>,
    pub cand_members: Vec<Vec<usize>>,
    pub cand_refs: Vec<String>,
    pub priv_rows: Vec<[i32; 4]>,
    pub temperature: f32,
    pub greedy: bool,
    pub with_value: bool,
    pub capacity_tokens: usize,
}

pub struct CrystalRequest {
    pub ticket: u64,
    pub worker_id: usize,
    pub slot_id: usize,
    pub frame_json: String,
}

enum WorkerReply {
    GpuChoice {
        slot_id: usize,
        chosen_cand_idx: usize,
        chosen_cand_ref: String,
        chosen_slot: i16,
        log_prob: f64,
        base_log_prob: f64,
        sampled_value: Option<f64>,
        native_log_probs: Option<Vec<f64>>,
        grouped_drawn: Option<Vec<f32>>,
        obs: RustObservation,
        legal_mask: Vec<bool>,
        priv_rows: Vec<[i32; 4]>,
    },
    BoundaryValue {
        slot_id: usize,
        is_after: bool,
        value: f64,
    },
    CrystalChoice {
        slot_id: usize,
        candidate_ref: String,
        rule: String,
        planner_json: Value,
    },
    NewRound,
    Shutdown,
}

struct WorkerInbox {
    queue: Mutex<VecDeque<WorkerReply>>,
    cv: Condvar,
}

impl WorkerInbox {
    fn new() -> Self {
        Self {
            queue: Mutex::new(VecDeque::new()),
            cv: Condvar::new(),
        }
    }
    fn push(&self, msg: WorkerReply) {
        let mut q = self.queue.lock().unwrap();
        q.push_back(msg);
        self.cv.notify_one();
    }
}

pub struct PoolProf {
    pub sim_ns: AtomicU64,
    pub clean_ns: AtomicU64,
    pub obs_ns: AtomicU64,
    pub priv_ns: AtomicU64,
    pub json_ns: AtomicU64,
    pub digest_ns: AtomicU64,
    pub map_cp_ns: AtomicU64,
    pub finalize_ns: AtomicU64,
    pub pack_ns: AtomicU64,
    pub submit_ns: AtomicU64,
    pub n_sim_steps: AtomicU64,
    pub n_obs: AtomicU64,
    pub n_runs: AtomicU64,
}

impl PoolProf {
    fn new() -> Self {
        Self {
            sim_ns: AtomicU64::new(0),
            clean_ns: AtomicU64::new(0),
            obs_ns: AtomicU64::new(0),
            priv_ns: AtomicU64::new(0),
            json_ns: AtomicU64::new(0),
            digest_ns: AtomicU64::new(0),
            map_cp_ns: AtomicU64::new(0),
            finalize_ns: AtomicU64::new(0),
            pack_ns: AtomicU64::new(0),
            submit_ns: AtomicU64::new(0),
            n_sim_steps: AtomicU64::new(0),
            n_obs: AtomicU64::new(0),
            n_runs: AtomicU64::new(0),
        }
    }
    fn reset(&self) {
        self.sim_ns.store(0, Ordering::Relaxed);
        self.clean_ns.store(0, Ordering::Relaxed);
        self.obs_ns.store(0, Ordering::Relaxed);
        self.priv_ns.store(0, Ordering::Relaxed);
        self.json_ns.store(0, Ordering::Relaxed);
        self.digest_ns.store(0, Ordering::Relaxed);
        self.map_cp_ns.store(0, Ordering::Relaxed);
        self.finalize_ns.store(0, Ordering::Relaxed);
        self.pack_ns.store(0, Ordering::Relaxed);
        self.submit_ns.store(0, Ordering::Relaxed);
        self.n_sim_steps.store(0, Ordering::Relaxed);
        self.n_obs.store(0, Ordering::Relaxed);
        self.n_runs.store(0, Ordering::Relaxed);
    }
}

struct SharedState {
    assets: Arc<EncAssets>,
    prof: PoolProf,
    round_cfg: Mutex<Option<Arc<RoundConfig>>>,
    jobs: Mutex<VecDeque<JobSpec>>,
    active_jobs: AtomicUsize,
    waiting_gpu_slots: AtomicUsize,
    shutdown: AtomicBool,
    next_crystal_ticket: AtomicU64,
    /// Shared queue of decisions ready for GPU + crystal requests + errors, guarded by one Mutex + Condvar
    gpu_q: Mutex<GpuQueues>,
    gpu_cv: Condvar,
    /// Completed run payloads ready for Python `on_run`
    completed: Mutex<VecDeque<CompletedRunPayload>>,
    /// Per-worker inboxes
    inboxes: Vec<Arc<WorkerInbox>>,
}

struct GpuQueues {
    decisions: VecDeque<PendingDecision>,
    crystals: VecDeque<CrystalRequest>,
    error: Option<String>,
}

struct ActiveRun {
    job: JobSpec,
    cfg: Arc<RoundConfig>,
    ascension: u8,
    run_id: String,
    contract: Value,
    ledger: MilestoneLedger,
    fights: FightTracker,
    boundaries: Option<ValueBoundaries>,
    fight_log: Option<FightLog>,
    stands: Vec<(Option<i64>, Option<i64>, Option<i64>)>,
    macros: Vec<MacroRec>,
    env_actions: Vec<Value>,
    map_points_gz: Vec<Vec<u8>>,
    automatic_steps: usize,
    initial_reward: f64,
    steps: usize,
    fight_number: i64,
    fight_began: usize,
    started_fight: Option<i64>,
    current_segment: Option<(String, String)>,
    pending_steps: Vec<StepRec>,
    active_macro_idx: Option<usize>,
    combat_frames: bool,
    keep_frame_json: bool,
    // Current frame & decision context when paused waiting for GPU or Crystal
    current_frame: Option<SplitFrame>,
    cur_fight: Option<i64>,
    cur_act: Option<i64>,
    cur_temp: Option<f64>,
    cur_with_value: bool,
    resumed_after_boundary: bool,
}

enum BoundaryContinuation {
    ContinueMidRun,
    FinishTerminal {
        victory: bool,
        outcome: Option<&'static str>,
        timed_out: bool,
    },
}

struct PendingBoundaryWait {
    fight_key: String,
    need_before: bool,
    need_after: bool,
    v_before: Option<f64>,
    v_after: Option<f64>,
    continuation: BoundaryContinuation,
}

enum SlotState {
    Idle,
    Ready(Box<ActiveRun>),
    WaitingGpu(Box<ActiveRun>),
    WaitingBoundary(Box<ActiveRun>, PendingBoundaryWait),
    WaitingCrystal(Box<ActiveRun>),
}

struct WorkerSlot {
    engine: Option<NativeTrainingEngine>,
    state: SlotState,
}

fn temperature_for(
    cfg: &RoundConfig,
    frame: &Value,
    fight: Option<i64>,
    fight_kind: Option<&str>,
) -> Option<f64> {
    if !cfg.sample {
        return Some(1.0);
    }
    if cfg.greedy_fights && fight.is_some() {
        return None;
    }
    let inside =
        fight.is_some() || frame["public"]["phase"].as_str() == Some("combat");
    if inside {
        if let Some(fk) = fight_kind {
            let key = format!("combat_{fk}");
            if let Some(&t) = cfg.temperatures.get(&key) {
                return Some(t);
            }
        }
        return Some(*cfg.temperatures.get("combat").unwrap_or(&1.0));
    }
    Some(*cfg.temperatures.get("other").unwrap_or(&1.0))
}

fn start_job_on_slot(
    slot: &mut WorkerSlot,
    assets: &Arc<EncAssets>,
    cfg: Arc<RoundConfig>,
    job: JobSpec,
) -> Result<ActiveRun, String> {
    if slot.engine.is_none() {
        let mut eng = NativeTrainingEngine::new(true);
        eng.set_clean_assets(Arc::clone(assets));
        slot.engine = Some(eng);
    }
    let engine = slot.engine.as_mut().unwrap();
    let ascension = job.ascension.unwrap_or(cfg.ascension);
    let use_boundaries = cfg.two_chain || cfg.value_boundaries;
    if use_boundaries {
        engine.enable_value_boundaries()?;
    } else {
        engine.record_value_boundaries = false;
    }
    let sf = if let Some(ref res) = job.resume {
        let at = res.get("at").and_then(|v| v.as_str()).unwrap_or("");
        if at == "fight" {
            let save = res["save"].clone();
            let enc = res["fight"]["encounter"].as_str();
            engine.resume_packet_split("resume_fight", save, enc, job.fresh_seed)?
        } else if at == "act" {
            let save = res["save"].clone();
            engine.resume_packet_split("resume_map", save, None, None)?
        } else {
            return Err("A segment resumes from a save written at an act or at a fight".into());
        }
    } else {
        engine.reset_split(&job.character, &job.seed, ascension)?
    };
    let fixed_asc = sf.frame["contract"]["fixed_ascension"].as_u64().unwrap_or(99) as u8;
    if fixed_asc != ascension {
        return Err(format!(
            "Engine started ascension {fixed_asc} != requested {ascension}"
        ));
    }
    let run_id = job.run_id.clone().unwrap_or_else(|| {
        sf.frame["routing"]["episode_id"]
            .as_str()
            .map(str::to_owned)
            .unwrap_or_else(|| {
                let s = serde_json::to_vec(&json!([&job.character, &job.seed])).unwrap();
                sha256_hex(&s)
            })
    });
    let contract = sf.frame["contract"].clone();
    let combat_frames = job.combat_frames.unwrap_or(cfg.combat_frames);
    let fight_entries = job.fight_entries.unwrap_or(cfg.fight_entries_default);
    let entry_saves = job.entry_saves.unwrap_or(cfg.entry_saves_default);
    let fight_log = if fight_entries || job.until_fight_end {
        Some(FightLog::new(
            entry_saves && !job.until_fight_end,
            cfg.two_chain && !job.until_fight_end,
            cfg.two_chain,
        ))
    } else {
        None
    };
    let keep_frame_json =
        (cfg.trajectory_mode == "none" && cfg.keep_shard_frames) || cfg.trajectory_mode == "full";

    Ok(ActiveRun {
        job,
        cfg: Arc::clone(&cfg),
        ascension,
        run_id,
        contract,
        ledger: MilestoneLedger::new(&cfg.reward_version),
        fights: FightTracker::new(),
        boundaries: if use_boundaries {
            Some(ValueBoundaries::new())
        } else {
            None
        },
        fight_log,
        stands: Vec::with_capacity(64),
        macros: Vec::with_capacity(64),
        env_actions: Vec::new(),
        map_points_gz: Vec::new(),
        automatic_steps: 0,
        initial_reward: 0.0,
        steps: 0,
        fight_number: 0,
        fight_began: 0,
        started_fight: None,
        current_segment: None,
        pending_steps: Vec::new(),
        active_macro_idx: None,
        combat_frames,
        keep_frame_json,
        current_frame: Some(sf),
        cur_fight: None,
        cur_act: None,
        cur_temp: None,
        cur_with_value: false,
        resumed_after_boundary: false,
    })
}

enum AdvanceResult {
    Finished(CompletedRunPayload),
    NeedGpu(Box<ActiveRun>, PendingDecision),
    NeedBoundary(Box<ActiveRun>, PendingBoundaryWait, Vec<PendingDecision>),
    NeedCrystal(Box<ActiveRun>, CrystalRequest),
}

fn build_boundary_pendings(
    worker_id: usize,
    slot_id: usize,
    assets: &EncAssets,
    cache: &mut EncCache,
    shared: &SharedState,
    frames: InlineBoundaryFrames,
    continuation: BoundaryContinuation,
) -> Result<(PendingBoundaryWait, Vec<PendingDecision>), String> {
    let mut pendings = Vec::with_capacity(2);
    let need_before = frames.before_frame.is_some();
    let need_after = frames.after_frame.is_some();
    for (kind, frame_opt) in [
        (PendingKind::BoundaryBefore, frames.before_frame),
        (PendingKind::BoundaryAfter, frames.after_frame),
    ] {
        if let Some(frame) = frame_opt {
            let t_ob = Instant::now();
            let obs = observation(assets, &frame, cache, None)?;
            shared
                .prof
                .obs_ns
                .fetch_add(t_ob.elapsed().as_nanos() as u64, Ordering::Relaxed);
            let cap_tokens = obs.capacity_tokens();
            pendings.push(PendingDecision {
                kind,
                worker_id,
                slot_id,
                obs,
                legal_mask: vec![true],
                cand_indices: Vec::new(),
                cand_members: Vec::new(),
                cand_refs: Vec::new(),
                priv_rows: Vec::new(),
                temperature: 1.0,
                greedy: false,
                with_value: true,
                capacity_tokens: cap_tokens,
            });
        }
    }
    let wait = PendingBoundaryWait {
        fight_key: frames.fight_key,
        need_before,
        need_after,
        v_before: None,
        v_after: None,
        continuation,
    };
    Ok((wait, pendings))
}

fn finish_active_run(
    shared: &SharedState,
    assets: &EncAssets,
    run: ActiveRun,
    status: &str,
    victory: Option<bool>,
    outcome: Option<&str>,
    reached_act: Option<i64>,
    fight_cut: bool,
    error_msg: Option<&str>,
    cut_state: Option<&Value>,
    save: Option<&Value>,
    bootstrap_frame: Option<&Value>,
) -> CompletedRunPayload {
    let t_fin = Instant::now();
    let out = finalize_run_payload(
        assets,
        &run.cfg,
        &run.job,
        &run.run_id,
        run.ascension,
        &run.contract,
        status,
        victory,
        outcome,
        reached_act,
        fight_cut,
        error_msg,
        cut_state,
        save,
        bootstrap_frame,
        &run.ledger,
        &run.fights,
        run.boundaries.as_ref(),
        run.fight_log,
        &run.stands,
        run.macros,
        run.env_actions,
        run.automatic_steps,
        run.initial_reward,
        run.map_points_gz,
        run.combat_frames,
    );
    shared.prof.finalize_ns.fetch_add(t_fin.elapsed().as_nanos() as u64, Ordering::Relaxed);
    out
}

fn advance_run(
    worker_id: usize,
    slot_id: usize,
    engine: &mut NativeTrainingEngine,
    assets: &EncAssets,
    cache: &mut EncCache,
    shared: &SharedState,
    mut run: Box<ActiveRun>,
) -> AdvanceResult {
    let dense = run.ledger.version == DENSE_REWARD_VERSION;
    let fight_entries = run
        .job
        .fight_entries
        .unwrap_or(run.cfg.fight_entries_default);

    loop {
        let mut sf = match run.current_frame.take() {
            Some(f) => f,
            None => {
                return AdvanceResult::Finished(finish_active_run(
                    shared,
                    assets,
                    *run,
                    "error",
                    None,
                    None,
                    None,
                    false,
                    Some("Missing frame in ActiveRun"),
                    None,
                    None,
                    None,
                ));
            }
        };

        let resumed_mid = run.resumed_after_boundary;
        run.resumed_after_boundary = false;

        if !resumed_mid {
        let boundary = sf
            .frame
            .get("boundary")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_owned();
        let position = if dense && boundary == "decision" {
            let (a, f, _) = stand_split(&sf);
            match (a, f) {
                (Some(act), Some(fl)) => Some((act, fl)),
                _ => None,
            }
        } else {
            None
        };
        let events_slice = sf
            .frame
            .get("events")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();

        let mut reward = match run.ledger.apply(&events_slice, position) {
            Ok(r) => r,
            Err(e) => {
                return AdvanceResult::Finished(finish_active_run(
                    shared,
                    assets,
                    *run,
                    "error",
                    None,
                    None,
                    None,
                    false,
                    Some(&e),
                    None,
                    None,
                    None,
                ));
            }
        };
        let mut victory_val = false;
        if boundary == "terminal" {
            victory_val = sf.frame["public"]["outcome"]["victory"]
                .as_bool()
                .unwrap_or(false);
            match run.ledger.finish(victory_val) {
                Ok(r) => reward += r,
                Err(e) => {
                    return AdvanceResult::Finished(finish_active_run(
                        shared,
                        assets,
                        *run,
                        "error",
                        None,
                        None,
                        None,
                        false,
                        Some(&e),
                        None,
                        None,
                        None,
                    ));
                }
            }
        }
        if let Some(last_m) = run.macros.last_mut() {
            last_m.reward += reward;
        } else {
            run.initial_reward += reward;
        }

        if let Err(e) = run.fights.events(&events_slice) {
            return AdvanceResult::Finished(finish_active_run(
                shared,
                assets,
                *run,
                "error",
                None,
                None,
                None,
                false,
                Some(&e),
                None,
                None,
                None,
            ));
        }

        if boundary == "terminal" {
            run.fights.finish(victory_val);
            if let Some(ref mut fl) = run.fight_log {
                fl.ended(&sf.frame, victory_val);
            }
            let out_str = if run.job.resume.is_some() || run.job.until_act.is_some() {
                Some(if victory_val { "win" } else { "loss" })
            } else {
                None
            };
            let inline_bnd = run.cfg.inline_boundary_values;
            let pd = run.cfg.policy_digest.clone();
            let keep_ctx = run.cfg.keep_shard_frames;
            if let Some(ref mut bnd) = run.boundaries {
                if inline_bnd {
                    match bnd.finish_inline(
                        engine,
                        !victory_val,
                        victory_val,
                        vitals(&sf.frame).0,
                        &pd,
                        keep_ctx,
                    ) {
                        Ok(Some(frames)) => {
                            match build_boundary_pendings(
                                worker_id,
                                slot_id,
                                assets,
                                cache,
                                shared,
                                frames,
                                BoundaryContinuation::FinishTerminal {
                                    victory: victory_val,
                                    outcome: out_str,
                                    timed_out: false,
                                },
                            ) {
                                Ok((wait, pendings)) => {
                                    return AdvanceResult::NeedBoundary(run, wait, pendings);
                                }
                                Err(e) => {
                                    return AdvanceResult::Finished(finish_active_run(
                                        shared, assets, *run, "error", None, None, None, false,
                                        Some(&e), None, None, None,
                                    ));
                                }
                            }
                        }
                        Ok(None) => {}
                        Err(e) => {
                            return AdvanceResult::Finished(finish_active_run(
                                shared, assets, *run, "error", None, None, None, false,
                                Some(&e), None, None, None,
                            ));
                        }
                    }
                } else if let Err(e) =
                    bnd.finish(engine, !victory_val, victory_val, vitals(&sf.frame).0)
                {
                    return AdvanceResult::Finished(finish_active_run(
                        shared,
                        assets,
                        *run,
                        "error",
                        None,
                        None,
                        None,
                        false,
                        Some(&e),
                        None,
                        None,
                        None,
                    ));
                }
            }
            return AdvanceResult::Finished(finish_active_run(
                shared,
                assets,
                *run,
                "complete",
                Some(victory_val),
                out_str,
                None,
                false,
                None,
                None,
                None,
                None,
            ));
        }

        if run.fights.count != run.fight_number {
            run.fight_number = run.fights.count;
            run.fight_began = run.steps;
        }
        let in_fight = run.fights.current.is_some() && !run.fights.won;
        if run.steps >= run.cfg.max_steps
            || (in_fight && run.steps - run.fight_began >= run.cfg.max_fight_steps)
        {
            if run.fights.current.is_none() || run.fights.won {
                return AdvanceResult::Finished(finish_active_run(
                    shared,
                    assets,
                    *run,
                    "unresolved",
                    None,
                    None,
                    None,
                    false,
                    Some("unresolved_step_limit"),
                    None,
                    None,
                    None,
                ));
            }
            let defeat = run.ledger.finish(false).unwrap_or(0.0);
            if let Some(last_m) = run.macros.last_mut() {
                last_m.reward += defeat;
            } else {
                run.initial_reward += defeat;
            }
            run.fights.finish(false);
            if let Some(ref mut fl) = run.fight_log {
                fl.ended(&sf.frame, false);
            }
            let out_str = if run.job.resume.is_some() || run.job.until_act.is_some() {
                Some("loss")
            } else {
                None
            };
            let inline_bnd = run.cfg.inline_boundary_values;
            let pd = run.cfg.policy_digest.clone();
            let keep_ctx = run.cfg.keep_shard_frames;
            if let Some(ref mut bnd) = run.boundaries {
                if inline_bnd {
                    match bnd.finish_inline(engine, true, false, None, &pd, keep_ctx) {
                        Ok(Some(frames)) => match build_boundary_pendings(
                            worker_id,
                            slot_id,
                            assets,
                            cache,
                            shared,
                            frames,
                            BoundaryContinuation::FinishTerminal {
                                victory: false,
                                outcome: out_str,
                                timed_out: true,
                            },
                        ) {
                            Ok((wait, pendings)) => {
                                return AdvanceResult::NeedBoundary(run, wait, pendings);
                            }
                            Err(e) => {
                                return AdvanceResult::Finished(finish_active_run(
                                    shared, assets, *run, "error", None, None, None, false,
                                    Some(&e), None, None, None,
                                ));
                            }
                        },
                        Ok(None) => {}
                        Err(e) => {
                            return AdvanceResult::Finished(finish_active_run(
                                shared, assets, *run, "error", None, None, None, false,
                                Some(&e), None, None, None,
                            ));
                        }
                    }
                } else if let Err(e) = bnd.finish(engine, true, false, None) {
                    return AdvanceResult::Finished(finish_active_run(
                        shared, assets, *run, "error", None, None, None, false,
                        Some(&e), None, None, None,
                    ));
                }
            }
            return AdvanceResult::Finished(finish_active_run(
                shared,
                assets,
                *run,
                "complete",
                Some(false),
                out_str,
                None,
                true,
                None,
                None,
                None,
                None,
            ));
        }

        // Clean dynamic frame in place (static deck & map are already pre-cleaned in StaticDeck/StaticMap!)
        let t_cl = Instant::now();
        clean_frame_in_place_opt(assets, &mut sf.frame, false);
        shared.prof.clean_ns.fetch_add(t_cl.elapsed().as_nanos() as u64, Ordering::Relaxed);
        if run.cfg.two_chain {
            sf.frame["episode_mode"] = json!(if run.job.until_fight_end {
                "practice"
            } else {
                "run"
            });
        }
        if run.fights.won {
            let inline_bnd = run.cfg.inline_boundary_values;
            let pd = run.cfg.policy_digest.clone();
            let keep_ctx = run.cfg.keep_shard_frames;
            let won_run = run.ledger.outcome() == Some(true);
            if let Some(ref mut bnd) = run.boundaries {
                if inline_bnd {
                    match bnd.finish_inline(
                        engine,
                        false,
                        won_run,
                        vitals(&sf.frame).0,
                        &pd,
                        keep_ctx,
                    ) {
                        Ok(Some(frames)) => {
                            match build_boundary_pendings(
                                worker_id,
                                slot_id,
                                assets,
                                cache,
                                shared,
                                frames,
                                BoundaryContinuation::ContinueMidRun,
                            ) {
                                Ok((wait, pendings)) => {
                                    run.current_frame = Some(sf);
                                    return AdvanceResult::NeedBoundary(run, wait, pendings);
                                }
                                Err(e) => {
                                    return AdvanceResult::Finished(finish_active_run(
                                        shared, assets, *run, "error", None, None, None, false,
                                        Some(&e), None, None, None,
                                    ));
                                }
                            }
                        }
                        Ok(None) => {}
                        Err(e) => {
                            return AdvanceResult::Finished(finish_active_run(
                                shared, assets, *run, "error", None, None, None, false,
                                Some(&e), None, None, None,
                            ));
                        }
                    }
                } else if let Err(e) = bnd.finish(engine, false, won_run, vitals(&sf.frame).0) {
                    return AdvanceResult::Finished(finish_active_run(
                        shared,
                        assets,
                        *run,
                        "error",
                        None,
                        None,
                        None,
                        false,
                        Some(&e),
                        None,
                        None,
                        None,
                    ));
                }
            }
        }
        } // end if !resumed_mid

        let (act, floor, length) = stand_split(&sf);
        let phase = sf.frame["public"]["phase"]
            .as_str()
            .unwrap_or("")
            .to_owned();

        if let Some(ua) = run.job.until_act {
            if act.is_some_and(|a| a >= ua) && (!run.cfg.two_chain || phase == "map") {
                let full_frame = sf.to_full_frame();
                let cut_state = public_inventory_state(&full_frame, false);
                let save = match engine.map_checkpoint() {
                    Ok(cp) => json!({"at": "act", "save": cp}),
                    Err(e) => {
                        return AdvanceResult::Finished(finish_active_run(
                            shared,
                            assets,
                            *run,
                            "error",
                            None,
                            None,
                            None,
                            false,
                            Some(&e),
                            None,
                            None,
                            None,
                        ));
                    }
                };
                let bootstrap = if run.cfg.two_chain {
                    Some(full_frame.clone())
                } else {
                    None
                };
                if let Some(ref mut fl) = run.fight_log {
                    fl.passed(&full_frame, None);
                }
                return AdvanceResult::Finished(finish_active_run(
                    shared,
                    assets,
                    *run,
                    "complete",
                    None,
                    Some("reached"),
                    act,
                    false,
                    None,
                    cut_state.as_ref(),
                    Some(&save),
                    bootstrap.as_ref(),
                ));
            }
        }

        let (fight, mut entry) = run.fights.decision();
        if let Some(ref mut en) = entry {
            if fight == Some(1) {
                if let Some(ref res) = run.job.resume {
                    if res.get("at").and_then(|v| v.as_str()) == Some("fight") {
                        en.second_boss = res["fight"]
                            .get("second_boss")
                            .and_then(|v| v.as_bool())
                            .unwrap_or(en.second_boss);
                    }
                }
            }
        }
        if let Some(ref mut fl) = run.fight_log {
            fl.passed_split(&sf, fight);
        }
        if let (Some(ref mut bnd), Some(en)) = (run.boundaries.as_mut(), entry.as_ref()) {
            bnd.arrive(en.clone());
        }

        if run.job.until_fight_end {
            if run.started_fight.is_none() {
                if entry.is_none() {
                    return AdvanceResult::Finished(finish_active_run(
                        shared,
                        assets,
                        *run,
                        "error",
                        None,
                        None,
                        None,
                        false,
                        Some("A segment resumed at a fight began off its first decision"),
                        None,
                        None,
                        None,
                    ));
                }
                run.started_fight = fight;
            } else if fight != run.started_fight {
                let keep_double_boss = run.cfg.two_chain
                    && run.ascension == 10
                    && run.job.resume.as_ref().is_some_and(|r| {
                        r["fight"]["kind"].as_str() == Some("boss")
                            && r["fight"]["act"].as_i64() == Some(3)
                            && !r["fight"]
                                .get("second_boss")
                                .and_then(|v| v.as_bool())
                                .unwrap_or(false)
                    });
                if !keep_double_boss {
                    return AdvanceResult::Finished(finish_active_run(
                        shared,
                        assets,
                        *run,
                        "complete",
                        None,
                        Some("reached"),
                        None,
                        false,
                        None,
                        None,
                        None,
                        None,
                    ));
                }
            }
        }

        if let Some(ref mut fl) = run.fight_log {
            let t_mc = Instant::now();
            let res = fl.entered_split(
                engine,
                &sf,
                fight,
                entry.as_ref(),
                floor,
                assets,
                cache,
                run.cfg.keep_shard_frames,
            );
            shared.prof.map_cp_ns.fetch_add(t_mc.elapsed().as_nanos() as u64, Ordering::Relaxed);
            if let Err(e) = res {
                return AdvanceResult::Finished(finish_active_run(
                    shared,
                    assets,
                    *run,
                    "error",
                    None,
                    None,
                    None,
                    false,
                    Some(&e),
                    None,
                    None,
                    None,
                ));
            }
        }

        run.stands.push((act, floor, length));
        if run.cfg.two_chain && !run.job.until_fight_end && fight_entries && phase == "map" {
            let t_mc = Instant::now();
            if let Ok(cp) = engine.map_checkpoint() {
                let payload = json!({"at": "act", "save": cp});
                run.map_points_gz
                    .push(gzip_compress(&serde_json::to_vec(&payload).unwrap(), 1));
            }
            shared.prof.map_cp_ns.fetch_add(t_mc.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }

        let cands = sf.frame["legal"]["candidates"]
            .as_array()
            .cloned()
            .unwrap_or_default();

        // Check controllers (treasure / event / crystal_sphere)
        if let Some(actor) = controller_for(&phase, &cands) {
            if actor == "crystal_sphere_planner" {
                let ticket = shared.next_crystal_ticket.fetch_add(1, Ordering::Relaxed) + 1;
                let frame_json = serde_json::to_string(&sf.to_full_frame()).unwrap();
                run.current_frame = Some(sf);
                return AdvanceResult::NeedCrystal(
                    run,
                    CrystalRequest {
                        ticket,
                        worker_id,
                        slot_id,
                        frame_json,
                    },
                );
            }
            let (cand_idx, cand_ref, rule_name) = if actor == "treasure_controller" {
                match treasure_candidate(&cands) {
                    Ok((i, r)) => (i, r, TREASURE_RULE),
                    Err(e) => {
                        return AdvanceResult::Finished(finish_active_run(
                            shared,
                            assets,
                            *run,
                            "error",
                            None,
                            None,
                            None,
                            false,
                            Some(&e),
                            None,
                            None,
                            None,
                        ));
                    }
                }
            } else {
                // event_controller
                let (i, c) = cands
                    .iter()
                    .enumerate()
                    .find(|(_, c)| c.get("verb").and_then(|v| v.as_str()) == Some("CHOOSE_EVENT_OPTION"))
                    .unwrap();
                (i, c["candidate_ref"].as_str().unwrap_or("").to_owned(), EVENT_RULE)
            };
            run.current_segment = None;
            run.pending_steps.clear();
            run.active_macro_idx = None;
            if run.keep_frame_json {
                run.env_actions.push(json!({
                    "actor": actor,
                    "candidate_ref": cand_ref,
                    "rule": rule_name,
                    "frame": sf.to_full_frame(),
                }));
            }
            run.automatic_steps += 1;
            run.steps += 1;
            let t_st = Instant::now();
            let step_res = engine.step_index_split(cand_idx);
            shared.prof.sim_ns.fetch_add(t_st.elapsed().as_nanos() as u64, Ordering::Relaxed);
            shared.prof.n_sim_steps.fetch_add(1, Ordering::Relaxed);
            match step_res {
                Ok(nf) => {
                    run.current_frame = Some(nf);
                    continue;
                }
                Err(e) => {
                    return AdvanceResult::Finished(finish_active_run(
                        shared,
                        assets,
                        *run,
                        "error",
                        None,
                        None,
                        None,
                        false,
                        Some(&e),
                        None,
                        None,
                        None,
                    ));
                }
            }
        }

        let branching = cands.len() > 1;
        let skey = segment_key(&sf.frame);
        if run.current_segment.as_ref() != Some(&skey) {
            run.current_segment = Some(skey);
            run.pending_steps.clear();
            run.active_macro_idx = None;
        }

        if !branching {
            // Forced single candidate: step immediately without GPU!
            let cand_ref = cands[0]["candidate_ref"]
                .as_str()
                .unwrap_or("")
                .to_owned();
            if let Some(ref mut fl) = run.fight_log {
                fl.chose(&sf.frame, fight, &cand_ref);
            }
            let pot_used = if cands[0].get("verb").and_then(|v| v.as_str()) == Some("USE_POTION") {
                Some(potion_of(&sf.frame, &cands[0]))
            } else {
                None
            };
            let keep_step_frame = run.keep_frame_json && (run.combat_frames || fight.is_none());
            let t_js = Instant::now();
            let step = StepRec {
                frame_json: if keep_step_frame {
                    Some(serialize_split_frame_and_digest(&sf, false).0)
                } else {
                    None
                },
                candidate_ref: cand_ref,
                forced: true,
                log_probs: None,
                potion_used: pot_used,
            };
            shared.prof.json_ns.fetch_add(t_js.elapsed().as_nanos() as u64, Ordering::Relaxed);
            run.automatic_steps += 1;
            if let Some(mi) = run.active_macro_idx {
                run.macros[mi].steps.push(step);
            } else {
                run.pending_steps.push(step);
            }
            run.steps += 1;
            let t_st = Instant::now();
            let step_res = engine.step_index_split(0);
            shared.prof.sim_ns.fetch_add(t_st.elapsed().as_nanos() as u64, Ordering::Relaxed);
            shared.prof.n_sim_steps.fetch_add(1, Ordering::Relaxed);
            match step_res {
                Ok(nf) => {
                    run.current_frame = Some(nf);
                    continue;
                }
                Err(e) => {
                    return AdvanceResult::Finished(finish_active_run(
                        shared,
                        assets,
                        *run,
                        "error",
                        None,
                        None,
                        None,
                        false,
                        Some(&e),
                        None,
                        None,
                        None,
                    ));
                }
            }
        }

        // Branching policy decision -> encode in Rust and submit to GPU batcher!
        let with_value = run.active_macro_idx.is_none()
            && (run.cfg.two_chain
                || (run.cfg.record_outside_values && run.cfg.sample && fight.is_none()));
        let temp_opt = temperature_for(&run.cfg, &sf.frame, fight, run.fights.kind());
        let greedy = !run.cfg.sample || temp_opt.is_none();
        let gpu_temp = temp_opt.unwrap_or(1.0) as f32;

        let t_ob = Instant::now();
        let obs = match observation_split(assets, &sf, cache) {
            Ok(o) => o,
            Err(e) => {
                return AdvanceResult::Finished(finish_active_run(
                    shared,
                    assets,
                    *run,
                    "error",
                    None,
                    None,
                    None,
                    false,
                    Some(&e),
                    None,
                    None,
                    None,
                ));
            }
        };
        shared.prof.obs_ns.fetch_add(t_ob.elapsed().as_nanos() as u64, Ordering::Relaxed);
        shared.prof.n_obs.fetch_add(1, Ordering::Relaxed);
        let (cand_indices, cand_members) = match obs.candidate_layout_grouped(&cands) {
            Ok(x) => x,
            Err(e) => {
                return AdvanceResult::Finished(finish_active_run(
                    shared,
                    assets,
                    *run,
                    "error",
                    None,
                    None,
                    None,
                    false,
                    Some(&e),
                    None,
                    None,
                    None,
                ));
            }
        };
        let legal_mask: Vec<bool> = cand_members.iter().map(|g| !g.is_empty()).collect();
        let cand_refs: Vec<String> = cands
            .iter()
            .map(|c| c["candidate_ref"].as_str().unwrap_or("").to_owned())
            .collect();
        let t_pr = Instant::now();
        let priv_rows: Vec<[i32; 4]> = if with_value || (run.active_macro_idx.is_none() && run.cfg.keep_obs_cache) {
            sf.frame
                .get("privileged")
                .and_then(|v| v.as_array())
                .map(|a| encode_private(assets, a))
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        shared.prof.priv_ns.fetch_add(t_pr.elapsed().as_nanos() as u64, Ordering::Relaxed);
        let cap_tokens = obs.capacity_tokens();

        run.current_frame = Some(sf);
        run.cur_fight = fight;
        run.cur_act = act;
        run.cur_temp = temp_opt;
        run.cur_with_value = with_value;

        let pending = PendingDecision {
            kind: PendingKind::Policy,
            worker_id,
            slot_id,
            obs,
            legal_mask,
            cand_indices,
            cand_members,
            cand_refs,
            priv_rows,
            temperature: gpu_temp,
            greedy,
            with_value,
            capacity_tokens: cap_tokens,
        };
        return AdvanceResult::NeedGpu(run, pending);
    }
}

fn complete_active_job(shared: &SharedState) {
    let _gq = shared.gpu_q.lock().unwrap();
    let rem = shared.active_jobs.fetch_sub(1, Ordering::AcqRel) - 1;
    if rem == 0 {
        shared.gpu_cv.notify_one();
    }
}

fn worker_thread_main(
    worker_id: usize,
    slots_per_thread: usize,
    shared: Arc<SharedState>,
    inbox: Arc<WorkerInbox>,
) {
    let mut slots: Vec<WorkerSlot> = (0..slots_per_thread)
        .map(|_| WorkerSlot {
            engine: None,
            state: SlotState::Idle,
        })
        .collect();
    let mut cache = EncCache::new(&shared.assets);
    let mut rng = FastRng::new((worker_id as u64 + 1).wrapping_mul(0x517cc1b727220a95));

    loop {
        // 1. Drain inbox replies
        let replies: Vec<WorkerReply> = {
            let mut q = inbox.queue.lock().unwrap();
            q.drain(..).collect()
        };
        for reply in replies {
            match reply {
                WorkerReply::Shutdown => return,
                WorkerReply::NewRound => {
                    // Nothing special needed; loop will grab jobs below
                }
                WorkerReply::BoundaryValue {
                    slot_id,
                    is_after,
                    value,
                } => {
                    let prev = std::mem::replace(&mut slots[slot_id].state, SlotState::Idle);
                    if let SlotState::WaitingBoundary(mut run, mut wait) = prev {
                        if is_after {
                            wait.v_after = Some(value);
                        } else {
                            wait.v_before = Some(value);
                        }
                        let ready = (!wait.need_before || wait.v_before.is_some())
                            && (!wait.need_after || wait.v_after.is_some());
                        if !ready {
                            slots[slot_id].state = SlotState::WaitingBoundary(run, wait);
                        } else {
                            if let Some(ref mut bnd) = run.boundaries {
                                bnd.set_inline_values(
                                    &wait.fight_key,
                                    wait.v_before,
                                    wait.v_after,
                                );
                            }
                            match wait.continuation {
                                BoundaryContinuation::ContinueMidRun => {
                                    run.resumed_after_boundary = true;
                                    slots[slot_id].state = SlotState::Ready(run);
                                }
                                BoundaryContinuation::FinishTerminal {
                                    victory,
                                    outcome,
                                    timed_out,
                                } => {
                                    let payload = finish_active_run(
                                        &shared,
                                        &shared.assets,
                                        *run,
                                        "complete",
                                        Some(victory),
                                        outcome,
                                        None,
                                        timed_out,
                                        None,
                                        None,
                                        None,
                                        None,
                                    );
                                    shared.prof.n_runs.fetch_add(1, Ordering::Relaxed);
                                    shared.completed.lock().unwrap().push_back(payload);
                                    complete_active_job(&shared);
                                    if cache.rules.len() > 8192 {
                                        cache.clear();
                                    }
                                }
                            }
                        }
                    }
                }
                WorkerReply::CrystalChoice {
                    slot_id,
                    candidate_ref,
                    rule,
                    planner_json,
                } => {
                    let prev = std::mem::replace(&mut slots[slot_id].state, SlotState::Idle);
                    if let SlotState::WaitingCrystal(mut run) = prev {
                        let sf = run.current_frame.take().unwrap();
                        let cands = sf.frame["legal"]["candidates"]
                            .as_array()
                            .map(Vec::as_slice)
                            .unwrap_or(&[]);
                        let Some(cand_idx) = cands.iter().position(|c| {
                            c.get("candidate_ref").and_then(|v| v.as_str())
                                == Some(candidate_ref.as_str())
                        }) else {
                            let err = format!("Unmatched CrystalChoice candidate_ref {candidate_ref:?}");
                            let payload = finish_active_run(
                                &shared,
                                &shared.assets,
                                *run,
                                "error",
                                None,
                                None,
                                None,
                                false,
                                Some(&err),
                                None,
                                None,
                                None,
                            );
                            shared.completed.lock().unwrap().push_back(payload);
                            complete_active_job(&shared);
                            continue;
                        };
                        run.current_segment = None;
                        run.pending_steps.clear();
                        run.active_macro_idx = None;
                        if run.keep_frame_json {
                            run.env_actions.push(json!({
                                "actor": "crystal_sphere_planner",
                                "candidate_ref": candidate_ref,
                                "rule": rule,
                                "planner": planner_json,
                                "frame": sf.to_full_frame(),
                            }));
                        }
                        run.automatic_steps += 1;
                        run.steps += 1;
                        let eng = slots[slot_id].engine.as_mut().unwrap();
                        match eng.step_index_split(cand_idx) {
                            Ok(nf) => {
                                run.current_frame = Some(nf);
                                slots[slot_id].state = SlotState::Ready(run);
                            }
                            Err(e) => {
                                let payload = finish_active_run(
                                    &shared,
                                    &shared.assets,
                                    *run,
                                    "error",
                                    None,
                                    None,
                                    None,
                                    false,
                                    Some(&e),
                                    None,
                                    None,
                                    None,
                                );
                                shared.completed.lock().unwrap().push_back(payload);
                                complete_active_job(&shared);
                            }
                        }
                    }
                }
                WorkerReply::GpuChoice {
                    slot_id,
                    chosen_cand_idx,
                    chosen_cand_ref,
                    chosen_slot,
                    log_prob,
                    base_log_prob,
                    sampled_value,
                    native_log_probs,
                    grouped_drawn,
                    obs,
                    legal_mask,
                    priv_rows,
                } => {
                    let prev = std::mem::replace(&mut slots[slot_id].state, SlotState::Idle);
                    if let SlotState::WaitingGpu(mut run) = prev {
                        let sf = run.current_frame.take().unwrap();
                        let fight = run.cur_fight;
                        let act = run.cur_act;
                        let temp_opt = run.cur_temp;
                        let with_value = run.cur_with_value;
                        if let Some(ref mut fl) = run.fight_log {
                            fl.chose(&sf.frame, fight, &chosen_cand_ref);
                        }
                        let cands = sf.frame["legal"]["candidates"]
                            .as_array()
                            .map(Vec::as_slice)
                            .unwrap_or(&[]);
                        let pot_used = cands.get(chosen_cand_idx).and_then(|c| {
                            if c.get("verb").and_then(|v| v.as_str()) == Some("USE_POTION") {
                                Some(potion_of(&sf.frame, c))
                            } else {
                                None
                            }
                        });
                        let keep_step_frame =
                            run.keep_frame_json && (run.combat_frames || fight.is_none());
                        let need_new_macro = run.active_macro_idx.is_none();
                        let t_js = Instant::now();
                        let (frame_json_opt, first_digest_info) = if keep_step_frame {
                            let (fbytes, dinfo) = serialize_split_frame_and_digest(&sf, need_new_macro);
                            (Some(fbytes), dinfo)
                        } else {
                            (None, None)
                        };
                        let step = StepRec {
                            frame_json: frame_json_opt,
                            candidate_ref: chosen_cand_ref,
                            forced: false,
                            log_probs: native_log_probs,
                            potion_used: pot_used,
                        };
                        shared.prof.json_ns.fetch_add(t_js.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        if need_new_macro {
                            let phase_str = sf.frame["public"]["phase"]
                                .as_str()
                                .unwrap_or("")
                                .to_owned();
                            let pending_prev = std::mem::take(&mut run.pending_steps);
                            let mut m = MacroRec {
                                phase: phase_str,
                                fight,
                                temperature: temp_opt,
                                old_log_prob: 0.0,
                                base_log_prob: Some(0.0),
                                reward: 0.0,
                                act: if run.cfg.two_chain { act } else { None },
                                sampled_value: if with_value { sampled_value } else { None },
                                steps: pending_prev,
                                first_digest_info: None,
                                first_player_round: None,
                                cached_steps: Vec::new(),
                                first_priv_rows: Vec::new(),
                                has_policy_step: false,
                            };
                            if keep_step_frame || (run.cfg.keep_obs_cache && (run.combat_frames || fight.is_none())) {
                                m.first_priv_rows = priv_rows;
                            }
                            if keep_step_frame {
                                let t_dg = Instant::now();
                                m.first_digest_info = first_digest_info;
                                m.first_player_round = extract_player_round(&sf.frame);
                                shared.prof.digest_ns.fetch_add(t_dg.elapsed().as_nanos() as u64, Ordering::Relaxed);
                            }
                            run.macros.push(m);
                            run.active_macro_idx = Some(run.macros.len() - 1);
                        }
                        let mi = run.active_macro_idx.unwrap();
                        let m = &mut run.macros[mi];
                        m.old_log_prob += log_prob;
                        if let Some(ref mut b) = m.base_log_prob {
                            *b += base_log_prob;
                        }
                        m.has_policy_step = true;
                        m.steps.push(step);
                        if run.cfg.keep_obs_cache && (run.combat_frames || fight.is_none()) {
                            m.cached_steps.push(CachedStepInput {
                                obs,
                                legal_mask,
                                label: chosen_slot,
                                drawn: grouped_drawn,
                            });
                        }
                        run.steps += 1;
                        let eng = slots[slot_id].engine.as_mut().unwrap();
                        let t_st = Instant::now();
                        let step_res = eng.step_index_split(chosen_cand_idx);
                        shared.prof.sim_ns.fetch_add(t_st.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        shared.prof.n_sim_steps.fetch_add(1, Ordering::Relaxed);
                        match step_res {
                            Ok(nf) => {
                                run.current_frame = Some(nf);
                                slots[slot_id].state = SlotState::Ready(run);
                            }
                            Err(e) => {
                                let payload = finish_active_run(
                                    &shared,
                                    &shared.assets,
                                    *run,
                                    "error",
                                    None,
                                    None,
                                    None,
                                    false,
                                    Some(&e),
                                    None,
                                    None,
                                    None,
                                );
                                shared.completed.lock().unwrap().push_back(payload);
                                complete_active_job(&shared);
                            }
                        }
                    }
                }
            }
        }

        // 2. Scan all K slots: start jobs on Idle slots and advance Ready slots
        let mut made_progress = false;
        let round_cfg_opt = shared.round_cfg.lock().unwrap().clone();
        for s in 0..slots_per_thread {
            if matches!(slots[s].state, SlotState::Idle) {
                if let Some(ref cfg) = round_cfg_opt {
                    let next_job = shared.jobs.lock().unwrap().pop_front();
                    if let Some(job) = next_job {
                        made_progress = true;
                        match start_job_on_slot(&mut slots[s], &shared.assets, Arc::clone(cfg), job.clone()) {
                            Ok(run) => {
                                slots[s].state = SlotState::Ready(Box::new(run));
                            }
                            Err(e) => {
                                let mut gq = shared.gpu_q.lock().unwrap();
                                gq.error = Some(format!("Job {} start failed: {e}", job.job_index));
                                shared.gpu_cv.notify_one();
                                return;
                            }
                        }
                    }
                }
            }
            if matches!(slots[s].state, SlotState::Ready(_)) {
                made_progress = true;
                let prev = std::mem::replace(&mut slots[s].state, SlotState::Idle);
                let SlotState::Ready(run) = prev else {
                    unreachable!()
                };
                let eng = slots[s].engine.as_mut().unwrap();
                let t_fin_start = Instant::now();
                let res = advance_run(worker_id, s, eng, &shared.assets, &mut cache, &shared, run);
                match res {
                    AdvanceResult::Finished(payload) => {
                        let _ = t_fin_start;
                        shared.prof.n_runs.fetch_add(1, Ordering::Relaxed);
                        shared.completed.lock().unwrap().push_back(payload);
                        complete_active_job(&shared);
                        // Slot stays Idle; will immediately grab another job on next iteration!
                        // Keep cache bounded between runs
                        if cache.rules.len() > 8192 {
                            cache.clear();
                        }
                    }
                    AdvanceResult::NeedGpu(run, pending) => {
                        slots[s].state = SlotState::WaitingGpu(run);
                        let mut gq = shared.gpu_q.lock().unwrap();
                        gq.decisions.push_back(pending);
                        shared.waiting_gpu_slots.fetch_add(1, Ordering::Release);
                        shared.gpu_cv.notify_one();
                    }
                    AdvanceResult::NeedBoundary(run, wait, pendings) => {
                        let n_p = pendings.len();
                        slots[s].state = SlotState::WaitingBoundary(run, wait);
                        let mut gq = shared.gpu_q.lock().unwrap();
                        gq.decisions.extend(pendings);
                        shared.waiting_gpu_slots.fetch_add(n_p, Ordering::Release);
                        shared.gpu_cv.notify_one();
                    }
                    AdvanceResult::NeedCrystal(run, req) => {
                        slots[s].state = SlotState::WaitingCrystal(run);
                        let mut gq = shared.gpu_q.lock().unwrap();
                        gq.crystals.push_back(req);
                        shared.gpu_cv.notify_one();
                    }
                }
            }
        }
        let _ = &mut rng; // reserved for future per-worker use

        if made_progress {
            continue;
        }
        if shared.shutdown.load(Ordering::Acquire) {
            return;
        }
        // Sleep until a GPU/crystal reply, new round, or shutdown arrives
        let mut q = inbox.queue.lock().unwrap();
        while q.is_empty() && !shared.shutdown.load(Ordering::Acquire) {
            q = inbox.cv.wait(q).unwrap();
        }
    }
}

pub struct NativePool {
    shared: Arc<SharedState>,
    workers: Vec<JoinHandle<()>>,
    tables: GlobalTables,
    next_batch_id: u64,
    in_flight: HashMap<u64, Vec<PendingDecision>>,
    staged_batch: Option<Vec<PendingDecision>>,
    crystals_in_flight: HashMap<u64, (usize, usize)>, // ticket -> (worker_id, slot_id)
    rng: FastRng,
    pub total_slots: usize,
    pub last_json: String,
    pub last_completed: Option<CompletedRunPayload>,
}

impl NativePool {
    pub fn new(assets: Arc<EncAssets>, num_threads: usize, slots_per_thread: usize) -> Self {
        spire_campaign::init_registries();
        let _ = crate::sim::catalogs();
        let inboxes: Vec<Arc<WorkerInbox>> =
            (0..num_threads).map(|_| Arc::new(WorkerInbox::new())).collect();
        let shared = Arc::new(SharedState {
            assets,
            prof: PoolProf::new(),
            round_cfg: Mutex::new(None),
            jobs: Mutex::new(VecDeque::new()),
            active_jobs: AtomicUsize::new(0),
            waiting_gpu_slots: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            next_crystal_ticket: AtomicU64::new(0),
            gpu_q: Mutex::new(GpuQueues {
                decisions: VecDeque::new(),
                crystals: VecDeque::new(),
                error: None,
            }),
            gpu_cv: Condvar::new(),
            completed: Mutex::new(VecDeque::new()),
            inboxes: inboxes.clone(),
        });
        let mut workers = Vec::with_capacity(num_threads);
        for tid in 0..num_threads {
            let sh = Arc::clone(&shared);
            let ib = Arc::clone(&inboxes[tid]);
            workers.push(
                thread::Builder::new()
                    .name(format!("spire-rs-{tid}"))
                    .spawn(move || worker_thread_main(tid, slots_per_thread, sh, ib))
                    .expect("failed to spawn spire worker thread"),
            );
        }
        Self {
            shared,
            workers,
            tables: GlobalTables::new(),
            next_batch_id: 1,
            in_flight: HashMap::new(),
            staged_batch: None,
            crystals_in_flight: HashMap::new(),
            rng: FastRng::new(0x123456789abcdef0),
            total_slots: num_threads * slots_per_thread,
            last_json: String::new(),
            last_completed: None,
        }
    }

    pub fn table_capacities(&self) -> (usize, usize) {
        (
            self.tables.total_token_capacity(),
            self.tables.total_program_capacity(),
        )
    }

    pub fn set_shared_bank(
        &mut self,
        tok_digests: &[[u8; 16]],
        tok_route_slots: &[i64],
        prog_digests: &[[u8; 16]],
    ) {
        self.tables
            .set_shared_bank(tok_digests, tok_route_slots, prog_digests);
    }

    pub fn reset_tables(&mut self) {
        self.tables.reset_dynamic();
    }

    pub fn start_round(&mut self, cfg: RoundConfig, jobs: Vec<JobSpec>) {
        self.shared.prof.reset();
        self.tables.reset_stats();
        crate::sim::engine::reset_sim_prof();
        crate::enc::representation::reset_obs_prof();
        let n = jobs.len();
        {
            let mut gq = self.shared.gpu_q.lock().unwrap();
            gq.decisions.clear();
            gq.crystals.clear();
            gq.error = None;
        }
        self.shared.completed.lock().unwrap().clear();
        self.in_flight.clear();
        self.staged_batch = None;
        self.crystals_in_flight.clear();
        self.shared.waiting_gpu_slots.store(0, Ordering::Release);
        self.shared.active_jobs.store(n, Ordering::Release);
        *self.shared.round_cfg.lock().unwrap() = Some(Arc::new(cfg));
        {
            let mut jq = self.shared.jobs.lock().unwrap();
            jq.clear();
            jq.extend(jobs);
        }
        for ib in &self.shared.inboxes {
            ib.push(WorkerReply::NewRound);
        }
    }

    pub fn poll(
        &mut self,
        max_batch: usize,
        target_batch: usize,
        wait_us: u64,
        bias_budget: f64,
        has_in_flight_gpu: bool,
        slabs: &mut SlabWriters,
    ) -> String {
        // 1. If a previous poll returned NeedResize, retry that exact staged batch!
        if let Some(batch) = self.staged_batch.take() {
            return self.pack_staged_batch(batch, slabs);
        }

        // 2. Wait for work in gpu_q
        let mut gq = self.shared.gpu_q.lock().unwrap();
        loop {
            if let Some(ref err) = gq.error {
                return json!({"kind": "error", "message": err}).to_string();
            }
            if let Some(cryst) = gq.crystals.pop_front() {
                self.crystals_in_flight
                    .insert(cryst.ticket, (cryst.worker_id, cryst.slot_id));
                return json!({
                    "kind": "crystal",
                    "ticket": cryst.ticket,
                    "frame_json": cryst.frame_json,
                })
                .to_string();
            }
            let active = self.shared.active_jobs.load(Ordering::Acquire);
            if active == 0 && gq.decisions.is_empty() && self.in_flight.is_empty() {
                return json!({"kind": "done"}).to_string();
            }
            if !gq.decisions.is_empty() {
                break;
            }
            if has_in_flight_gpu {
                // Non-blocking / tiny 500us poll while GPU is busy so Python can settle CUDA event!
                let (ngq, res) = self
                    .shared
                    .gpu_cv
                    .wait_timeout(gq, Duration::from_micros(500))
                    .unwrap();
                gq = ngq;
                if res.timed_out()
                    && gq.decisions.is_empty()
                    && gq.crystals.is_empty()
                    && gq.error.is_none()
                {
                    return json!({"kind": "idle"}).to_string();
                }
            } else {
                gq = self.shared.gpu_cv.wait(gq).unwrap();
            }
        }

        // 3. Smart coalescing:
        //    - When a GPU pass is ALREADY in flight (`has_in_flight_gpu`), don't stall waking its
        //      workers! If we already have a strong batch (`>= half_target`), pack immediately;
        //      otherwise wait at most 350us and return `"idle"` so Python checks `pending[0].done()`
        //      and immediately wakes the finished pass's workers!
        //    - When GPU is idle, coalesce cleanly up to `eff_target` within `wait_us`.
        let eff_target = target_batch.min(max_batch).min(
            self.shared
                .active_jobs
                .load(Ordering::Acquire)
                .min(self.total_slots)
                .max(1),
        );
        if has_in_flight_gpu {
            let min_ready = (eff_target / 2).max(16).min(eff_target);
            if gq.decisions.len() < min_ready && gq.crystals.is_empty() && gq.error.is_none() {
                let in_flight_cnt: usize =
                    self.in_flight.values().map(Vec::len).sum::<usize>() + self.crystals_in_flight.len();
                let active = self.shared.active_jobs.load(Ordering::Acquire);
                let max_possible = active.min(self.total_slots).saturating_sub(in_flight_cnt);
                if gq.decisions.len() < max_possible {
                    let short_wait = Duration::from_micros(wait_us.min(350));
                    let (ngq, _) = self.shared.gpu_cv.wait_timeout(gq, short_wait).unwrap();
                    gq = ngq;
                    if gq.decisions.len() < min_ready
                        && gq.decisions.len() < max_possible
                        && gq.crystals.is_empty()
                        && gq.error.is_none()
                    {
                        return json!({"kind": "idle"}).to_string();
                    }
                }
            }
        } else if wait_us > 0 && gq.decisions.len() < eff_target && gq.crystals.is_empty() {
            let deadline = Instant::now() + Duration::from_micros(wait_us);
            while gq.decisions.len() < eff_target && gq.crystals.is_empty() && gq.error.is_none() {
                let in_flight_cnt: usize =
                    self.in_flight.values().map(Vec::len).sum::<usize>() + self.crystals_in_flight.len();
                let active = self.shared.active_jobs.load(Ordering::Acquire);
                let max_possible = active.min(self.total_slots).saturating_sub(in_flight_cnt);
                if gq.decisions.len() >= max_possible {
                    break;
                }
                let now = Instant::now();
                if now >= deadline {
                    break;
                }
                let (ngq, _) = self
                    .shared
                    .gpu_cv
                    .wait_timeout(gq, deadline - now)
                    .unwrap();
                gq = ngq;
            }
        }

        // 4. Drain all currently queued decisions, sort by capacity_tokens, apply max_batch + bias_budget
        let mut all: Vec<PendingDecision> = gq.decisions.drain(..).collect();
        if all.len() > 1 && bias_budget > 0.0 {
            all.sort_by_key(|d| d.capacity_tokens);
        }
        let mut take_n = 0usize;
        let mut widest = 0usize;
        for d in &all {
            let nw = widest.max(d.capacity_tokens);
            let nr = take_n + 1;
            if take_n > 0
                && (nr > max_batch
                    || (bias_budget > 0.0 && (nr as f64) * (nw as f64) * (nw as f64) > bias_budget))
            {
                break;
            }
            widest = nw;
            take_n = nr;
        }
        let overflow = all.split_off(take_n);
        // Push overflow back to front of queue for the immediate next pass
        for item in overflow.into_iter().rev() {
            gq.decisions.push_front(item);
        }
        drop(gq);

        self.pack_staged_batch(all, slabs)
    }

    fn pack_staged_batch(&mut self, batch: Vec<PendingDecision>, slabs: &mut SlabWriters) -> String {
        let batch_id = self.next_batch_id;
        let inputs: Vec<DecisionInput<'_>> = batch
            .iter()
            .map(|d| DecisionInput {
                obs: &d.obs,
                legal_mask: &d.legal_mask,
                temperature: d.temperature,
                with_value: d.with_value,
                is_boundary: d.kind != PendingKind::Policy,
                priv_rows: &d.priv_rows,
            })
            .collect();
        let t_pk = Instant::now();
        let out = match assemble_batch_into_slabs(
            &self.shared.assets,
            &mut self.tables,
            &inputs,
            slabs,
            batch_id,
        ) {
            PackOutcome::Ready(meta) => {
                self.next_batch_id += 1;
                self.in_flight.insert(batch_id, batch);
                meta.to_string()
            }
            PackOutcome::NeedResize {
                need_i64,
                need_i32,
                need_f32,
                need_u8,
            } => {
                self.staged_batch = Some(batch);
                json!({
                    "kind": "resize",
                    "need_i64": need_i64,
                    "need_i32": need_i32,
                    "need_f32": need_f32,
                    "need_u8": need_u8,
                })
                .to_string()
            }
        };
        self.shared.prof.pack_ns.fetch_add(t_pk.elapsed().as_nanos() as u64, Ordering::Relaxed);
        out
    }

    pub fn prof_json(&self) -> String {
        let p = &self.shared.prof;
        let to_s = |a: &AtomicU64| (a.load(Ordering::Relaxed) as f64) / 1e9;
        json!({
            "sim_s": to_s(&p.sim_ns),
            "clean_s": to_s(&p.clean_ns),
            "obs_s": to_s(&p.obs_ns),
            "priv_s": to_s(&p.priv_ns),
            "json_s": to_s(&p.json_ns),
            "digest_s": to_s(&p.digest_ns),
            "map_cp_s": to_s(&p.map_cp_ns),
            "finalize_s": to_s(&p.finalize_ns),
            "pack_s": to_s(&p.pack_ns),
            "submit_s": to_s(&p.submit_ns),
            "n_sim_steps": p.n_sim_steps.load(Ordering::Relaxed),
            "n_obs": p.n_obs.load(Ordering::Relaxed),
            "n_runs": p.n_runs.load(Ordering::Relaxed),
            "tok_total": self.tables.stats_tok_total,
            "tok_new": self.tables.stats_tok_new,
            "tok_flips": self.tables.stats_tok_flips,
            "prog_total": self.tables.stats_prog_total,
            "prog_new": self.tables.stats_prog_new,
            "prog_flips": self.tables.stats_prog_flips,
            "sim_handle_s": to_s(&crate::sim::engine::SIM_PROF_HANDLE_NS),
            "sim_piles_s": to_s(&crate::sim::engine::SIM_PROF_PILES_NS),
            "sim_actions_s": to_s(&crate::sim::engine::SIM_PROF_ACTIONS_NS),
            "sim_phase_s": to_s(&crate::sim::engine::SIM_PROF_PHASE_NS),
            "sim_clone_s": to_s(&crate::sim::engine::SIM_PROF_CLONE_NS),
            "obs_clone_s": to_s(&crate::enc::representation::OBS_PROF_CLONE_NS),
            "obs_horizon_s": to_s(&crate::enc::representation::OBS_PROF_HORIZON_NS),
            "obs_tp_s": to_s(&crate::enc::representation::OBS_PROF_TP_NS),
            "obs_prog_s": to_s(&crate::enc::representation::OBS_PROF_PROG_NS),
            "obs_map_s": to_s(&crate::enc::representation::OBS_PROF_MAP_NS),
            "obs_edges_s": to_s(&crate::enc::representation::OBS_PROF_EDGES_NS),
            "obs_encode_s": to_s(&crate::enc::representation::OBS_PROF_ENCODE_NS),
        })
        .to_string()
    }

    pub fn submit_choices(
        &mut self,
        batch_id: u64,
        table_f32: &[f32],
        rows: usize,
        scalar_cols: usize,
        total_cols: usize,
        has_drawn: bool,
        combat_frames: bool,
    ) {
        let t_sub = Instant::now();
        let Some(batch) = self.in_flight.remove(&batch_id) else {
            return;
        };
        assert_eq!(batch.len(), rows);
        self.shared
            .waiting_gpu_slots
            .fetch_sub(rows, Ordering::AcqRel);

        for (r, d) in batch.into_iter().enumerate() {
            let row_slice = &table_f32[r * total_cols..(r + 1) * total_cols];
            if d.kind != PendingKind::Policy {
                let val = if scalar_cols >= 4 {
                    row_slice[3] as f64
                } else {
                    f64::NAN
                };
                self.shared.inboxes[d.worker_id].push(WorkerReply::BoundaryValue {
                    slot_id: d.slot_id,
                    is_after: d.kind == PendingKind::BoundaryAfter,
                    value: val,
                });
                continue;
            }
            let mut slot_idx = row_slice[0] as usize;
            let mut log_prob = row_slice[1] as f64;
            let mut base_log_prob = row_slice[2] as f64;
            let sampled_value = if d.with_value && scalar_cols >= 4 {
                Some(row_slice[3] as f64)
            } else {
                None
            };
            let drawn_slice = if has_drawn && total_cols > scalar_cols {
                Some(&row_slice[scalar_cols..total_cols])
            } else {
                None
            };
            if d.greedy {
                if let Some(ds) = drawn_slice {
                    // argmax over valid slots
                    let mut best_i = 0usize;
                    let mut best_v = f32::NEG_INFINITY;
                    let n_slots = d.legal_mask.len().min(ds.len());
                    for i in 0..n_slots {
                        if d.legal_mask[i] && ds[i] > best_v {
                            best_v = ds[i];
                            best_i = i;
                        }
                    }
                    slot_idx = best_i;
                    log_prob = best_v as f64;
                    base_log_prob = best_v as f64;
                }
            }

            let members = &d.cand_members[slot_idx];
            let sampled_copy = drawn_slice.is_some() && !d.greedy;
            let member_pos = if sampled_copy && members.len() > 1 {
                self.rng.gen_range(members.len())
            } else {
                0
            };
            let chosen_cand_idx = members[member_pos];
            let chosen_cand_ref = d.cand_refs[chosen_cand_idx].clone();

            // Compute native_log_probs (rounded to 6 decimals, matching sampling.py:151)
            // and grouped_drawn (for SPOC1 obs_cache, matching obs_cache.py:291)
            let (native_log_probs, grouped_drawn) =
                if let Some(ds) = drawn_slice.filter(|_| !(d.greedy && !combat_frames)) {
                    let all_single = d
                        .cand_indices
                        .iter()
                        .all(|&si| d.cand_members[si].len() == 1);
                    let mut nlp = Vec::with_capacity(d.cand_indices.len());
                    for &si in &d.cand_indices {
                        let raw = ds[si] as f64;
                        let val = if all_single {
                            raw
                        } else {
                            raw - (d.cand_members[si].len() as f64).ln()
                        };
                        nlp.push((val * 1_000_000.0).round() / 1_000_000.0);
                    }
                    // group_logs(indices, nlp, len(members))
                    let width = d.cand_members.len();
                    let mut grp = vec![f64::NEG_INFINITY; width];
                    for (&si, &v) in d.cand_indices.iter().zip(nlp.iter()) {
                        if grp[si] == f64::NEG_INFINITY {
                            grp[si] = v;
                        } else {
                            let a = grp[si];
                            let mx = a.max(v);
                            grp[si] = mx + ((a - mx).exp() + (v - mx).exp()).ln();
                        }
                    }
                    let grp_f32: Vec<f32> = grp.into_iter().map(|x| x as f32).collect();
                    (Some(nlp), Some(grp_f32))
                } else {
                    (None, None)
                };

            let wid = d.worker_id;
            self.shared.inboxes[wid].push(WorkerReply::GpuChoice {
                slot_id: d.slot_id,
                chosen_cand_idx,
                chosen_cand_ref,
                chosen_slot: slot_idx as i16,
                log_prob,
                base_log_prob,
                sampled_value,
                native_log_probs,
                grouped_drawn,
                obs: d.obs,
                legal_mask: d.legal_mask,
                priv_rows: d.priv_rows,
            });
        }
        self.shared.prof.submit_ns.fetch_add(t_sub.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }

    pub fn submit_crystal(
        &mut self,
        ticket: u64,
        candidate_ref: String,
        rule: String,
        planner_json: Value,
    ) {
        if let Some((wid, sid)) = self.crystals_in_flight.remove(&ticket) {
            self.shared.inboxes[wid].push(WorkerReply::CrystalChoice {
                slot_id: sid,
                candidate_ref,
                rule,
                planner_json,
            });
        }
    }

    pub fn pop_completed(&mut self) -> Option<&CompletedRunPayload> {
        self.last_completed = self.shared.completed.lock().unwrap().pop_front();
        self.last_completed.as_ref()
    }
}

impl Drop for NativePool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::Release);
        for ib in &self.shared.inboxes {
            ib.push(WorkerReply::Shutdown);
        }
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}
