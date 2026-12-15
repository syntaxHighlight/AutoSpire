pub mod enc;
pub mod pool;
#[cfg(feature = "python")]
mod py_ext;
pub mod sim;
pub(crate) mod training;

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use crate::enc::critic::encode_private;
use crate::enc::representation::observation;
use crate::enc::vocab::{AssetsInit, EncAssets};
use crate::enc::EncCache;
use crate::pool::batcher::SlabWriters;
use crate::pool::rollout_state::{JobSpec, RoundConfig};
use crate::pool::NativePool;
use crate::sim::engine::NativeTrainingEngine;
use serde_json::{json, Map, Value};
use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use std::sync::Arc;

struct ClearActiveGuard;
impl Drop for ClearActiveGuard {
    fn drop(&mut self) {
        sts2_core::energy_cost::ModifierArena::default().activate();
    }
}

pub struct SimHandle {
    engine: NativeTrainingEngine,
    last_json: CString,
}

fn store_json(h: &mut SimHandle, val: Result<serde_json::Value, String>) -> *const c_char {
    let text = match val {
        Ok(v) => serde_json::to_string(&v)
            .unwrap_or_else(|e| json!({"error": e.to_string()}).to_string()),
        Err(e) => json!({"error": e}).to_string(),
    };
    h.last_json =
        CString::new(text).unwrap_or_else(|_| CString::new("{\"error\":\"nul\"}").unwrap());
    h.last_json.as_ptr()
}

#[no_mangle]
pub extern "C" fn sim_create(privileged: i32) -> *mut SimHandle {
    Box::into_raw(Box::new(SimHandle {
        engine: NativeTrainingEngine::new(privileged != 0),
        last_json: CString::new("").unwrap(),
    }))
}

#[no_mangle]
pub extern "C" fn sim_destroy(ptr: *mut SimHandle) {
    if !ptr.is_null() {
        unsafe {
            drop(Box::from_raw(ptr));
        }
    }
}

#[no_mangle]
pub extern "C" fn sim_enable_value_boundaries(ptr: *mut SimHandle) -> *const c_char {
    let h = unsafe { &mut *ptr };
    let res = h.engine.enable_value_boundaries();
    store_json(h, res)
}

#[no_mangle]
pub extern "C" fn sim_reset(
    ptr: *mut SimHandle,
    character: *const c_char,
    seed: *const c_char,
    ascension: i32,
) -> *const c_char {
    let _guard = ClearActiveGuard;
    let h = unsafe { &mut *ptr };
    let ch = unsafe { CStr::from_ptr(character) }.to_str().unwrap_or("");
    let sd = unsafe { CStr::from_ptr(seed) }.to_str().unwrap_or("");
    let res = h.engine.reset(ch, sd, ascension as u8);
    store_json(h, res)
}

#[no_mangle]
pub extern "C" fn sim_step_index(ptr: *mut SimHandle, index: usize) -> *const c_char {
    let _guard = ClearActiveGuard;
    let h = unsafe { &mut *ptr };
    let res = h.engine.step_index(index);
    store_json(h, res)
}

#[no_mangle]
pub extern "C" fn sim_map_checkpoint(ptr: *mut SimHandle) -> *const c_char {
    let _guard = ClearActiveGuard;
    let h = unsafe { &mut *ptr };
    let res = h.engine.map_checkpoint();
    store_json(h, res)
}

#[no_mangle]
pub extern "C" fn sim_fight_value_boundary(ptr: *mut SimHandle, died: i32) -> *const c_char {
    let _guard = ClearActiveGuard;
    let h = unsafe { &mut *ptr };
    let res = h.engine.fight_value_boundary(died != 0);
    store_json(h, res)
}

#[no_mangle]
pub extern "C" fn sim_reseed(ptr: *mut SimHandle, seed: u64) -> *const c_char {
    let _guard = ClearActiveGuard;
    let h = unsafe { &mut *ptr };
    let res = h.engine.reseed(seed);
    store_json(h, res)
}

#[no_mangle]
pub extern "C" fn sim_resume_packet(
    ptr: *mut SimHandle,
    mode: *const c_char,
    save_json: *const c_char,
    encounter: *const c_char,
    has_fresh_seed: i32,
    fresh_seed: u64,
) -> *const c_char {
    let _guard = ClearActiveGuard;
    let h = unsafe { &mut *ptr };
    let mode_s = unsafe { CStr::from_ptr(mode) }.to_str().unwrap_or("");
    let save_s = unsafe { CStr::from_ptr(save_json) }.to_str().unwrap_or("");
    let save: Value = match serde_json::from_str(save_s) {
        Ok(v) => v,
        Err(e) => return store_json(h, Err(e.to_string())),
    };
    let enc_opt = if encounter.is_null() {
        None
    } else {
        unsafe { CStr::from_ptr(encounter) }
            .to_str()
            .ok()
            .filter(|s| !s.is_empty())
    };
    let fs_opt = if has_fresh_seed != 0 {
        Some(fresh_seed)
    } else {
        None
    };
    let res = h.engine.resume_packet(mode_s, save, enc_opt, fs_opt);
    store_json(h, res)
}

pub struct EncHandle {
    pub assets: Arc<EncAssets>,
    pub cache: EncCache,
    last_json: CString,
}

#[no_mangle]
pub extern "C" fn enc_create(init_json: *const c_char) -> *mut EncHandle {
    let s = unsafe { CStr::from_ptr(init_json) }.to_str().unwrap_or("");
    let init: AssetsInit = match serde_json::from_str(s) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("enc_create parse error: {e}");
            return std::ptr::null_mut();
        }
    };
    let assets = EncAssets::from_init(init);
    let cache = EncCache::new(&assets);
    Box::into_raw(Box::new(EncHandle {
        assets,
        cache,
        last_json: CString::new("").unwrap(),
    }))
}

#[no_mangle]
pub extern "C" fn enc_destroy(ptr: *mut EncHandle) {
    if !ptr.is_null() {
        unsafe {
            drop(Box::from_raw(ptr));
        }
    }
}

/// Parity-audit FFI: encode one decision frame (with optional turn_preview override) and return
/// exact token digests, effect digests, edges, actions, slot_refs, and private rows.
#[no_mangle]
pub extern "C" fn enc_audit_frame(
    ptr: *mut EncHandle,
    frame_json: *const c_char,
    tp_json: *const c_char,
) -> *const c_char {
    let h = unsafe { &mut *ptr };
    let fs = unsafe { CStr::from_ptr(frame_json) }.to_str().unwrap_or("");
    let frame: Value = match serde_json::from_str(fs) {
        Ok(v) => v,
        Err(e) => {
            h.last_json = CString::new(json!({"error": e.to_string()}).to_string()).unwrap();
            return h.last_json.as_ptr();
        }
    };
    let tp_parsed: Option<(Map<String, Value>, Vec<Map<String, Value>>)> = if tp_json.is_null() {
        None
    } else {
        let ts = unsafe { CStr::from_ptr(tp_json) }.to_str().unwrap_or("");
        if ts.is_empty() {
            None
        } else if let Ok(v) = serde_json::from_str::<Value>(ts) {
            let et = v["end_turn"].as_object().cloned().unwrap_or_default();
            let bk = v["bank"]
                .as_array()
                .map(|a| a.iter().filter_map(|x| x.as_object().cloned()).collect())
                .unwrap_or_default();
            Some((et, bk))
        } else {
            None
        }
    };
    let tp_ref = tp_parsed.as_ref().map(|(et, bk)| (et, bk.as_slice()));
    let out = match observation(&h.assets, &frame, &mut h.cache, tp_ref) {
        Ok(obs) => {
            let hex = |b: &[u8; 16]| -> String {
                let mut s = String::with_capacity(32);
                for byte in b {
                    use std::fmt::Write;
                    let _ = write!(&mut s, "{byte:02x}");
                }
                s
            };
            let tok_digests: Vec<String> =
                obs.encoded_tokens.iter().map(|t| hex(&t.digest)).collect();
            let eff_digests: Vec<String> =
                obs.encoded_effects.iter().map(|e| hex(&e.digest)).collect();
            let edges_enc: Vec<[i32; 3]> = obs
                .edges
                .iter()
                .map(|(q, k, r)| [*q as i32, *k as i32, h.assets.encode_relation(r)])
                .collect();
            let priv_rows = frame
                .get("privileged")
                .and_then(|v| v.as_array())
                .map(|a| encode_private(&h.assets, a))
                .unwrap_or_default();
            let cand_layout = frame["legal"]["candidates"]
                .as_array()
                .map(|c| obs.candidate_layout(c).unwrap_or_default())
                .unwrap_or_default();
            json!({
                "n_tokens": obs.encoded_tokens.len(),
                "token_digests": tok_digests,
                "effect_digests": eff_digests,
                "edges": edges_enc,
                "action_indices": obs.action_indices,
                "slot_refs": obs.slot_refs,
                "candidate_layout": cand_layout,
                "in_combat": obs.in_combat,
                "private": priv_rows,
                "tokens_debug": obs.tokens.iter().map(|row| row.iter().map(|f| json!([f.name, f.symbol, f.number])).collect::<Vec<_>>()).collect::<Vec<_>>(),
                "effects_debug": obs.effects.iter().map(|eff| json!({
                    "nodes": eff.nodes.iter().map(|row| row.iter().map(|f| json!([f.name, f.symbol, f.number])).collect::<Vec<_>>()).collect::<Vec<_>>(),
                    "edges": eff.edges,
                })).collect::<Vec<_>>(),
            })
        }
        Err(e) => json!({"error": e}),
    };
    h.last_json = CString::new(out.to_string()).unwrap();
    h.last_json.as_ptr()
}

// =========================================================================
// Stage 4: Multi-threaded OS-pinned Rust sampling pool + Zero-Copy GPU Batcher
// =========================================================================

pub struct PoolHandle {
    pool: NativePool,
    last_cstr: CString,
}

#[no_mangle]
pub extern "C" fn pool_create(
    assets_json: *const c_char,
    num_threads: usize,
    slots_per_thread: usize,
) -> *mut PoolHandle {
    let s = unsafe { CStr::from_ptr(assets_json) }
        .to_str()
        .unwrap_or("");
    let init: AssetsInit = match serde_json::from_str(s) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("pool_create parse error: {e}");
            return std::ptr::null_mut();
        }
    };
    let assets = EncAssets::from_init(init);
    let pool = NativePool::new(assets, num_threads.max(1), slots_per_thread.max(1));
    Box::into_raw(Box::new(PoolHandle {
        pool,
        last_cstr: CString::new("").unwrap(),
    }))
}

#[no_mangle]
pub extern "C" fn pool_destroy(ptr: *mut PoolHandle) {
    if !ptr.is_null() {
        unsafe {
            drop(Box::from_raw(ptr));
        }
    }
}

#[no_mangle]
pub extern "C" fn pool_table_capacities(
    ptr: *mut PoolHandle,
    out_tok_cap: *mut usize,
    out_prog_cap: *mut usize,
) {
    let h = unsafe { &*ptr };
    let (tc, pc) = h.pool.table_capacities();
    unsafe {
        if !out_tok_cap.is_null() {
            *out_tok_cap = tc;
        }
        if !out_prog_cap.is_null() {
            *out_prog_cap = pc;
        }
    }
}

#[no_mangle]
pub extern "C" fn pool_set_shared_bank(
    ptr: *mut PoolHandle,
    tok_digests_ptr: *const u8,
    tok_route_slots_ptr: *const i64,
    n_tok: usize,
    prog_digests_ptr: *const u8,
    n_prog: usize,
) {
    let h = unsafe { &mut *ptr };
    let tok_digs: Vec<[u8; 16]> = if n_tok > 0 && !tok_digests_ptr.is_null() {
        let raw = unsafe { std::slice::from_raw_parts(tok_digests_ptr, n_tok * 16) };
        raw.chunks_exact(16)
            .map(|c| c.try_into().unwrap())
            .collect()
    } else {
        Vec::new()
    };
    let tok_rslots: &[i64] = if n_tok > 0 && !tok_route_slots_ptr.is_null() {
        unsafe { std::slice::from_raw_parts(tok_route_slots_ptr, n_tok) }
    } else {
        &[]
    };
    let prog_digs: Vec<[u8; 16]> = if n_prog > 0 && !prog_digests_ptr.is_null() {
        let raw = unsafe { std::slice::from_raw_parts(prog_digests_ptr, n_prog * 16) };
        raw.chunks_exact(16)
            .map(|c| c.try_into().unwrap())
            .collect()
    } else {
        Vec::new()
    };
    h.pool.set_shared_bank(&tok_digs, tok_rslots, &prog_digs);
}

#[no_mangle]
pub extern "C" fn pool_reset_tables(ptr: *mut PoolHandle) {
    let h = unsafe { &mut *ptr };
    h.pool.reset_tables();
}

#[no_mangle]
pub extern "C" fn pool_start_round(
    ptr: *mut PoolHandle,
    cfg_json: *const c_char,
    jobs_json: *const c_char,
) -> i32 {
    let h = unsafe { &mut *ptr };
    let cs = unsafe { CStr::from_ptr(cfg_json) }.to_str().unwrap_or("");
    let js = unsafe { CStr::from_ptr(jobs_json) }.to_str().unwrap_or("");
    let cfg: RoundConfig = match serde_json::from_str(cs) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("pool_start_round cfg parse error: {e}");
            return -1;
        }
    };
    let jobs: Vec<JobSpec> = match serde_json::from_str(js) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("pool_start_round jobs parse error: {e}");
            return -2;
        }
    };
    h.pool.start_round(cfg, jobs);
    0
}

#[no_mangle]
pub extern "C" fn pool_poll(
    ptr: *mut PoolHandle,
    max_batch: usize,
    target_batch: usize,
    wait_us: u64,
    bias_budget: f64,
    has_in_flight_gpu: i32,
    i64_ptr: *mut i64,
    i64_cap: usize,
    i32_ptr: *mut i32,
    i32_cap: usize,
    f32_ptr: *mut f32,
    f32_cap: usize,
    u8_ptr: *mut u8,
    u8_cap: usize,
) -> *const c_char {
    let h = unsafe { &mut *ptr };
    let mut slabs = SlabWriters {
        i64_ptr,
        i64_cap,
        i64_pos: 0,
        i32_ptr,
        i32_cap,
        i32_pos: 0,
        f32_ptr,
        f32_cap,
        f32_pos: 0,
        u8_ptr,
        u8_cap,
        u8_pos: 0,
    };
    let s = h.pool.poll(
        max_batch,
        target_batch,
        wait_us,
        bias_budget,
        has_in_flight_gpu != 0,
        &mut slabs,
    );
    h.last_cstr = CString::new(s).unwrap_or_else(|_| CString::new("{\"kind\":\"error\",\"message\":\"nul\"}").unwrap());
    h.last_cstr.as_ptr()
}

#[no_mangle]
pub extern "C" fn pool_submit_choices(
    ptr: *mut PoolHandle,
    batch_id: u64,
    table_f32_ptr: *const f32,
    rows: usize,
    scalar_cols: usize,
    total_cols: usize,
    has_drawn: i32,
    combat_frames: i32,
) {
    let h = unsafe { &mut *ptr };
    let slice = unsafe { std::slice::from_raw_parts(table_f32_ptr, rows * total_cols) };
    h.pool.submit_choices(
        batch_id,
        slice,
        rows,
        scalar_cols,
        total_cols,
        has_drawn != 0,
        combat_frames != 0,
    );
}

#[no_mangle]
pub extern "C" fn pool_submit_crystal(
    ptr: *mut PoolHandle,
    ticket: u64,
    candidate_ref: *const c_char,
    rule: *const c_char,
    planner_json: *const c_char,
) {
    let h = unsafe { &mut *ptr };
    let cref = unsafe { CStr::from_ptr(candidate_ref) }
        .to_str()
        .unwrap_or("")
        .to_owned();
    let r = unsafe { CStr::from_ptr(rule) }
        .to_str()
        .unwrap_or("")
        .to_owned();
    let p_str = unsafe { CStr::from_ptr(planner_json) }
        .to_str()
        .unwrap_or("null");
    let p_val: Value = serde_json::from_str(p_str).unwrap_or(Value::Null);
    h.pool.submit_crystal(ticket, cref, r, p_val);
}

/// Pops one completed run (if any). Returns 1 if popped, 0 if none ready.
#[no_mangle]
pub extern "C" fn pool_pop_completed(ptr: *mut PoolHandle) -> i32 {
    let h = unsafe { &mut *ptr };
    if h.pool.pop_completed().is_some() {
        1
    } else {
        0
    }
}

/// Accessors for the currently popped completed run (`pool.last_completed`).
/// `kind`: 0=summary_json, 1=member_gz, 2=digest_gz, 3=gae_scalars_gz, 4=obs_cache_spoc1, 5=entry_cache_spoc1
#[no_mangle]
pub extern "C" fn pool_completed_blob(
    ptr: *mut PoolHandle,
    kind: i32,
    out_ptr: *mut *const u8,
    out_len: *mut usize,
) -> usize {
    let h = unsafe { &*ptr };
    let Some(ref c) = h.pool.last_completed else {
        unsafe {
            *out_ptr = std::ptr::null();
            *out_len = 0;
        }
        return 0;
    };
    let slice: Option<&[u8]> = match kind {
        0 => Some(c.summary_json.as_bytes()),
        1 => c.member_gz.as_deref(),
        2 => c.digest_gz.as_deref(),
        3 => c.gae_scalars_gz.as_deref(),
        4 => c.obs_cache_spoc1.as_deref(),
        5 => c.entry_cache_spoc1.as_deref(),
        _ => None,
    };
    unsafe {
        if let Some(b) = slice {
            *out_ptr = b.as_ptr();
            *out_len = b.len();
        } else {
            *out_ptr = std::ptr::null();
            *out_len = 0;
        }
    }
    c.job_index
}

/// Accessors for variable-length blob vectors on `last_completed`:
/// `vec_kind`: 0=fight_saves_gz, 1=fight_entry_frames_gz, 2=map_points_gz
#[no_mangle]
pub extern "C" fn pool_completed_vec_len(ptr: *mut PoolHandle, vec_kind: i32) -> usize {
    let h = unsafe { &*ptr };
    let Some(ref c) = h.pool.last_completed else {
        return 0;
    };
    match vec_kind {
        0 => c.fight_saves_gz.len(),
        1 => c.fight_entry_frames_gz.len(),
        2 => c.map_points_gz.len(),
        _ => 0,
    }
}

#[no_mangle]
pub extern "C" fn pool_prof_json(ptr: *mut PoolHandle) -> *const c_char {
    let h = unsafe { &mut *ptr };
    h.last_cstr = CString::new(h.pool.prof_json()).unwrap();
    h.last_cstr.as_ptr()
}

#[no_mangle]
pub extern "C" fn pool_completed_vec_item(
    ptr: *mut PoolHandle,
    vec_kind: i32,
    idx: usize,
    out_ptr: *mut *const u8,
    out_len: *mut usize,
) -> i32 {
    let h = unsafe { &*ptr };
    let Some(ref c) = h.pool.last_completed else {
        return 0;
    };
    let slice: Option<&[u8]> = match vec_kind {
        0 => c.fight_saves_gz.get(idx).and_then(|o| o.as_deref()),
        1 => c.fight_entry_frames_gz.get(idx).and_then(|o| o.as_deref()),
        2 => c.map_points_gz.get(idx).map(Vec::as_slice),
        _ => None,
    };
    unsafe {
        if let Some(b) = slice {
            *out_ptr = b.as_ptr();
            *out_len = b.len();
            1
        } else {
            *out_ptr = std::ptr::null();
            *out_len = 0;
            0
        }
    }
}
