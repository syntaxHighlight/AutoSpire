#![cfg_attr(not(feature = "python"), allow(dead_code))]

#[cfg(feature = "python")]
mod py_ext;
pub(crate) mod sim;
pub(crate) mod training;

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use crate::sim::engine::NativeTrainingEngine;

pub(crate) struct ClearActiveGuard;
impl Drop for ClearActiveGuard {
    fn drop(&mut self) {
        sts2_core::energy_cost::ModifierArena::default().activate();
    }
}

pub(crate) struct SimHandle {
    pub(crate) engine: NativeTrainingEngine,
}

/// Exclusive owning wrapper around a `SimHandle`.
///
/// # Safety invariant
/// All `Rc` clones of `sts2_core`'s `ModifierArena` stay within this single
/// engine instance, and every worker execution restores a fresh thread-local
/// `ModifierArena` via `ClearActiveGuard` before returning the handle.
pub(crate) struct OwnedSimHandle(Box<SimHandle>);

// SAFETY: Exclusive ownership ensures only one thread touches the wrapped
// `SimHandle` at a time, and `ClearActiveGuard` releases thread-local arena
// references before cross-thread handoff.
unsafe impl Send for OwnedSimHandle {}

impl OwnedSimHandle {
    pub(crate) fn new(privileged: bool) -> Self {
        Self(Box::new(SimHandle {
            engine: NativeTrainingEngine::new(privileged),
        }))
    }

    pub(crate) fn engine_mut(&mut self) -> &mut NativeTrainingEngine {
        &mut self.0.engine
    }
}
