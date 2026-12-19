#[cfg(feature = "python")]
mod py_ext;
pub mod sim;
pub(crate) mod training;

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use crate::sim::engine::NativeTrainingEngine;
use serde_json::{json, Value};
use std::ffi::{CStr, CString};
use std::os::raw::c_char;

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
