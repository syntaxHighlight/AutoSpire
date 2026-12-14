//! Round-robin workers own their engines. No IPC or model in either path.
mod bench_native_encoded;
use bench_native_encoded::{Session, Vocabulary};
use serde_json::{json, Value};
use spire_native::sim::engine::{self, NativeTrainingEngine};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::OnceLock;
use std::time::Instant;

// POSIX clock() reports cumulative process CPU time in millionths of a second.
extern "C" {
    fn clock() -> std::ffi::c_long;
}

#[derive(Default)]
struct Counts {
    steps: usize,
    actions: usize,
    substantive: usize,
    encode_ns: u64,
    advance_ns: u64,
}

// NativeFrame.decision constructs ordered choices without repeats or rank groups.
// Match forced_recipe_action at the root, never on a buffered continuation.
fn branches(context: &Value, candidates: &[Value]) -> Result<bool, String> {
    if context.is_null() {
        return Ok(candidates.len() > 1);
    }
    let options = candidates
        .iter()
        .filter(|c| c["verb"] == "SELECT_ONE")
        .count();
    let min = context["min_total"].as_u64().ok_or("missing minimum")?;
    let max = context["max_total"].as_u64().ok_or("missing maximum")?;
    let cancel = context["can_cancel"]
        .as_bool()
        .ok_or("missing cancelability")?;
    Ok(cancel || (options > 0 && max > 0 && (max > min || options > 1)))
}

fn choose(rng: &mut u64, len: usize) -> Result<usize, String> {
    if len == 0 {
        return Err("no candidates".into());
    }
    *rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
    Ok(((*rng as u128 * len as u128) >> 64) as usize)
}

struct Raw {
    engine: NativeTrainingEngine,
    pending: Option<bool>,
    selection: bool,
}

impl Raw {
    fn advance(
        &mut self,
        seed: u64,
        rng: &mut u64,
        counts: &mut Counts,
    ) -> Result<Option<&'static str>, String> {
        let split = if let Some(substantive) = self.pending {
            let candidates = self
                .engine
                .last_candidates
                .as_deref()
                .ok_or("missing candidates")?;
            let index = choose(rng, candidates.len())?;
            let pick = self.selection && candidates[index]["verb"] == "SELECT_ONE";
            let next = self.engine.step_index_split(index)?;
            counts.steps += 1;
            if !pick {
                counts.actions += 1;
                counts.substantive += usize::from(substantive);
                self.pending = None;
            }
            next
        } else {
            self.engine
                .reset_split("IRONCLAD", &format!("P0-{seed}"), 0)?
        };
        let public = &split.frame["public"];
        if split.frame["boundary"] == "terminal" {
            return match public["outcome"]["victory"].as_bool() {
                Some(true) => Ok(Some("victory")),
                Some(false) => Ok(Some("death")),
                None => Err("unconfirmed terminal".into()),
            };
        }
        let context = &public["selection_context"];
        self.selection = !context.is_null();
        if self.pending.is_none() {
            self.pending = Some(branches(
                context,
                self.engine
                    .last_candidates
                    .as_deref()
                    .ok_or("missing candidates")?,
            )?);
        }
        Ok(None)
    }
}

enum Path<'a> {
    Raw(Box<Raw>),
    Encoded(Session<'a>),
}

struct Game<'a> {
    path: Path<'a>,
    seed: u64,
    rng: u64,
    counts: Counts,
}

impl<'a> Game<'a> {
    fn new(seed: u64, vocab: Option<&'a Vocabulary>) -> Self {
        let path = match vocab {
            None => Path::Raw(Box::new(Raw {
                engine: NativeTrainingEngine::new(true),
                pending: None,
                selection: false,
            })),
            Some(v) => Path::Encoded(Session::new(v)),
        };
        Self {
            path,
            seed,
            rng: seed ^ 0x9e3779b97f4a7c15,
            counts: Counts::default(),
        }
    }

    fn advance(&mut self, limit: usize) -> Result<Option<&'static str>, String> {
        let status = match &mut self.path {
            Path::Raw(raw) => raw.advance(self.seed, &mut self.rng, &mut self.counts),
            Path::Encoded(session) => session.advance(self.seed, &mut self.rng, &mut self.counts),
        }?;
        // A forced chain executes atomically. Reject overshoot even on a terminal.
        if self.counts.steps > limit || self.counts.steps == limit && status.is_none() {
            return Ok(Some("truncated"));
        }
        Ok(status)
    }
}

fn batch(
    start: u64,
    games: usize,
    threads: usize,
    instances: usize,
    limit: usize,
    vocab: Option<&Vocabulary>,
) -> Value {
    let instances = instances.min(games);
    let threads = threads.min(instances);
    let next = AtomicUsize::new(instances);
    let exhausted = OnceLock::new();
    if games == instances {
        exhausted.set(0.0).unwrap();
    }
    engine::reset_sim_prof();
    let cpu_start = unsafe { clock() };
    let started = Instant::now();
    let mut steady = 0;
    let mut rows = vec![];
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads)
            .map(|worker| {
                let ids = (worker..instances).step_by(threads);
                scope.spawn(|| {
                    let mut rows = vec![];
                    let mut steady = 0;
                    let mut slots: VecDeque<_> =
                        ids.map(|id| Game::new(start + id as u64, vocab)).collect();
                    while let Some(mut game) = slots.pop_front() {
                        let before = game.counts.substantive;
                        let result = game.advance(limit);
                        if exhausted.get().is_none() {
                            steady += game.counts.substantive - before;
                        }
                        let result = match result {
                            Ok(None) => {
                                slots.push_back(game);
                                continue;
                            }
                            Ok(Some(status)) => Ok(status),
                            Err(e) => Err(e),
                        };
                        rows.push((game.seed, game.counts, result));
                        let i = next.fetch_add(1, Relaxed);
                        if i < games {
                            if i + 1 == games {
                                exhausted.set(started.elapsed().as_secs_f64()).unwrap();
                            }
                            slots.push_back(Game::new(start + i as u64, vocab));
                        }
                    }
                    (steady, rows)
                })
            })
            .collect();
        for w in workers {
            let (count, runs) = w.join().unwrap();
            steady += count;
            rows.extend(runs);
        }
    });
    let wall = started.elapsed().as_secs_f64();
    let cpu_end = unsafe { clock() };
    let cpu_s =
        (cpu_start >= 0 && cpu_end >= cpu_start).then(|| (cpu_end - cpu_start) as f64 / 1e6);
    let mut encode_ns = 0;
    let mut advance_ns = 0;
    let runs: Vec<_> = rows
        .into_iter()
        .map(|(seed, c, result)| {
            encode_ns += c.encode_ns;
            advance_ns += c.advance_ns;
            json!({
                "seed": format!("P0-{seed}"), "native_steps": c.steps, "actions": c.actions,
                "substantive": c.substantive, "status": result.as_ref().unwrap_or(&"failed"),
                "error": result.err(),
            })
        })
        .collect();
    json!({
        "threads": threads,"instances":instances,"wall_s":wall,"runs":runs,
        "cpu_s":cpu_s, "mean_cores":cpu_s.map(|cpu|cpu/wall),
        "steady_wall_s":exhausted.get(),"steady_substantive":steady,
        "service_ns": {
            "encode":vocab.map(|_|encode_ns),"advance":vocab.map(|_|advance_ns),
            "handle_including_observation": engine::SIM_PROF_HANDLE_NS.load(Relaxed),
            "piles": engine::SIM_PROF_PILES_NS.load(Relaxed),
            "actions": engine::SIM_PROF_ACTIONS_NS.load(Relaxed),
            "phase_memory": engine::SIM_PROF_PHASE_NS.load(Relaxed),
            "entities_relations": engine::SIM_PROF_CLONE_NS.load(Relaxed),
        }
    })
}

fn main() {
    let mut args = std::env::args().skip(1);
    let seed: u64 = args.next().unwrap().parse().unwrap();
    let mut next = || args.next().unwrap().parse::<usize>().unwrap();
    let (games, threads, warmup, limit, instances) = (next(), next(), next(), next(), next());
    let vocab = args.next().map(Vocabulary::load);
    let cold = batch(seed, warmup, threads, instances, limit, vocab.as_ref());
    let measured = batch(
        seed + warmup as u64,
        games,
        threads,
        instances,
        limit,
        vocab.as_ref(),
    );
    println!("{}", json!({"warmup": cold, "measured": measured}));
}
