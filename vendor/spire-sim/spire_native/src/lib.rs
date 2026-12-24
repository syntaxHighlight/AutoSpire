#![cfg_attr(not(feature = "python"), allow(dead_code))]

#[cfg(feature = "python")]
mod py_ext;
pub(crate) mod sim;
pub(crate) mod training;

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use crate::sim::engine::NativeTrainingEngine;

struct ClearActiveGuard;
impl Drop for ClearActiveGuard {
    fn drop(&mut self) {
        sts2_core::energy_cost::ModifierArena::default().activate();
    }
}

pub(crate) struct SimHandle {
    engine: NativeTrainingEngine,
}

pub(crate) fn sim_create(privileged: i32) -> *mut SimHandle {
    Box::into_raw(Box::new(SimHandle {
        engine: NativeTrainingEngine::new(privileged != 0),
    }))
}

pub(crate) fn sim_destroy(ptr: *mut SimHandle) {
    if !ptr.is_null() {
        unsafe {
            drop(Box::from_raw(ptr));
        }
    }
}
