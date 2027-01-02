//! Free-threaded Python 3.14t extension module backed by PyO3 0.30 + rust-numpy 0.30.
//!
//! All PyO3 bindings are isolated behind `#[cfg(feature = "python")]` so pure Rust
//! `cargo test` has zero `libpython` dependency, while `_spire_native.so` declares
//! `gil_used = false` for free-threaded CPython 3.14t.

mod critic;
mod frame;
mod numpy_borrow;
mod rollout;
mod v8;
mod vocab;

use critic::{pack_actor_critic_batches_native, pack_critic_batch_native, PyPackedCriticBatch};
use frame::{
    encode_public_frame, make_test_frame, PyActionRoutes, PyFrame, PySceneEncoding, PySceneLayout,
    PySettled, PyTrajectory,
};
use numpy_borrow::spire_pack_slab;
use pyo3::prelude::*;
use rollout::{PyActorBatch, PyCompletedSlot, PyRollout};
use v8::{pack_v8_batch, PyDynamicV8Batch};
use vocab::{abi_info, crystal_sphere_pick, schema_metadata, training_catalog, PyVocabulary};

#[pymodule(gil_used = false)]
fn _spire_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyVocabulary>()?;
    m.add_class::<PyFrame>()?;
    m.add_class::<PySceneEncoding>()?;
    m.add_class::<PySceneLayout>()?;
    m.add_class::<PySettled>()?;
    m.add_class::<PyActionRoutes>()?;
    m.add_class::<PyTrajectory>()?;
    m.add_class::<PyRollout>()?;
    m.add_class::<PyActorBatch>()?;
    m.add_class::<PyCompletedSlot>()?;
    m.add_class::<PyPackedCriticBatch>()?;
    m.add_class::<PyDynamicV8Batch>()?;

    m.add_function(wrap_pyfunction!(abi_info, m)?)?;
    m.add_function(wrap_pyfunction!(schema_metadata, m)?)?;
    m.add_function(wrap_pyfunction!(pack_v8_batch, m)?)?;
    m.add_function(wrap_pyfunction!(crystal_sphere_pick, m)?)?;
    m.add_function(wrap_pyfunction!(training_catalog, m)?)?;
    m.add_function(wrap_pyfunction!(make_test_frame, m)?)?;
    m.add_function(wrap_pyfunction!(encode_public_frame, m)?)?;
    m.add_function(wrap_pyfunction!(spire_pack_slab, m)?)?;
    m.add_function(wrap_pyfunction!(pack_critic_batch_native, m)?)?;
    m.add_function(wrap_pyfunction!(pack_actor_critic_batches_native, m)?)?;
    Ok(())
}
