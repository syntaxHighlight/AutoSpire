//! Free-threaded Python 3.14t extension module backed by PyO3 0.30 + rust-numpy 0.30.
//!
//! Coexists with the legacy C-ABI symbols during incremental migration so
//! `cargo test` stays decoupled from `libpython` while Python 3.14t loads
//! `_spire_native.so` with `gil_used = false`.

use crate::training::{
    scene::{Layout, Symbols},
    session::Published,
    settle::{settle_native_step, SettledNative},
    static_pack::{
        pack_static_actions_into as rust_pack_static_actions_into,
        pack_static_history_into as rust_pack_static_history_into,
        pack_static_scene_into as rust_pack_static_scene_into,
        pack_static_scene_tiles_into as rust_pack_static_scene_tiles_into,
    },
};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadwriteArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

#[pyfunction]
fn abi_info() -> (&'static str, bool) {
    ("spire-native-pyo3-0.30", cfg!(Py_GIL_DISABLED))
}

/// In-place zero-copy write probe: writes `value + index` into a caller-owned
/// contiguous `int32` NumPy array without intermediate allocations.
#[pyfunction]
fn fill_i32_into(mut out: PyReadwriteArray1<'_, i32>, base: i32) -> PyResult<usize> {
    let slice = out.as_slice_mut()?;
    for (idx, slot) in slice.iter_mut().enumerate() {
        *slot = base.wrapping_add(idx as i32);
    }
    Ok(slice.len())
}

/// Read-only zero-copy input probe returning a new `int32` NumPy array with
/// cumulative prefix sums (offset 0 prepended), matching CSR offset packing.
#[pyfunction]
fn prefix_sum_i32<'py>(
    py: Python<'py>,
    counts: PyReadonlyArray1<'py, i32>,
) -> PyResult<Bound<'py, PyArray1<i32>>> {
    let slice = counts.as_slice()?;
    let mut out = Vec::with_capacity(slice.len() + 1);
    let mut acc: i32 = 0;
    out.push(0);
    for &c in slice {
        acc = acc.wrapping_add(c);
        out.push(acc);
    }
    Ok(out.into_pyarray(py))
}

#[pyclass(frozen)]
struct PySettledStep {
    inner: SettledNative,
}

#[pymethods]
impl PySettledStep {
    #[getter]
    fn after_view(&self) -> (usize, usize, usize, usize, usize, usize, usize) {
        let v = &self.inner.after_view;
        (v.layout, v.data, v.len, v.modulation, v.count, v.arena, v.storage)
    }

    #[getter]
    fn after_row_count(&self) -> usize {
        self.inner.after_row_count
    }

    #[getter]
    fn visible_before_rows<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        PyArray1::from_slice(py, &self.inner.visible_before_rows)
    }

    #[getter]
    fn visible_target_rows<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        PyArray1::from_slice(py, &self.inner.visible_target_rows)
    }

    #[getter]
    fn visible_removed_rows<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        PyArray1::from_slice(py, &self.inner.visible_removed_rows)
    }

    #[getter]
    fn has_target(&self) -> bool {
        self.inner.has_target
    }

    #[getter]
    fn target_view(&self) -> (usize, usize, usize, usize, usize, usize, usize) {
        let v = &self.inner.target_view;
        (v.layout, v.data, v.len, v.modulation, v.count, v.arena, v.storage)
    }

    #[getter]
    fn target_csr(&self) -> (usize, usize, usize, bool) {
        (
            self.inner.target_csr_ptr,
            self.inner.target_csr_len,
            self.inner.target_csr_count,
            self.inner.target_csr_full,
        )
    }

    #[getter]
    fn history_csr(&self) -> (usize, usize, usize, usize) {
        (
            self.inner.history_csr_ptr,
            self.inner.history_csr_len,
            self.inner.history_before_count,
            self.inner.history_after_count,
        )
    }

    #[getter]
    fn history_record<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.history_record)
    }

    #[getter]
    fn planning_record<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.planning_record)
    }
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn settle_step<'py>(
    py: Python<'py>,
    before_frame_ptr: usize,
    after_frame_ptr: usize,
    before_layout_ptr: usize,
    symbols: PyReadonlyArray1<'py, i32>,
    depth: usize,
    command_ordinal: usize,
    has_root_choice: bool,
    has_action_choice: bool,
    picks: PyReadonlyArray1<'py, i64>,
    ordered_multi: bool,
    control: i64,
    prefix_rows: u32,
    before_encoding_stats: [u32; 5],
    retain_before: bool,
    retain_after: bool,
) -> PyResult<PySettledStep> {
    if before_frame_ptr == 0 || after_frame_ptr == 0 || before_layout_ptr == 0 {
        return Err(PyValueError::new_err("Null native frame or layout pointer"));
    }
    let sym_slice = symbols.as_slice()?;
    if sym_slice.len() != 25 {
        return Err(PyValueError::new_err("Expected 25 scene symbol IDs"));
    }
    let picks_slice = picks.as_slice()?;
    let mut sym_copy = [0i32; 25];
    sym_copy.copy_from_slice(sym_slice);
    let picks_copy = picks_slice.to_vec();

    let settled = py.detach(|| unsafe {
        let before = &*(before_frame_ptr as *const Published);
        let after = &*(after_frame_ptr as *const Published);
        let before_layout = &*(before_layout_ptr as *const Layout);
        let sym_ref = &*(sym_copy.as_ptr().cast::<Symbols>());
        settle_native_step(
            before,
            after,
            before_layout,
            sym_ref,
            depth,
            command_ordinal,
            has_root_choice,
            has_action_choice,
            &picks_copy,
            ordered_multi,
            control,
            prefix_rows,
            before_encoding_stats,
            retain_before,
            retain_after,
        )
    });
    settled
        .map(|inner| PySettledStep { inner })
        .map_err(PyValueError::new_err)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn pack_static_actions_into<'py>(
    packed: PyReadonlyArray1<'py, i64>,
    root_starts: PyReadonlyArray1<'py, i64>,
    root_owners: PyReadonlyArray1<'py, i64>,
    output_starts: PyReadonlyArray1<'py, i64>,
    uniforms: PyReadonlyArray1<'py, f32>,
    kind_sizes: [usize; 5],
    batch: usize,
    sampling_width: usize,
    max_choices: usize,
    mut out_pairs: PyReadwriteArray1<'py, i32>,
    mut out_arguments: PyReadwriteArray1<'py, i32>,
    mut out_starts: PyReadwriteArray1<'py, i32>,
    mut out_draws: PyReadwriteArray1<'py, f32>,
) -> PyResult<bool> {
    Ok(rust_pack_static_actions_into(
        packed.as_slice()?,
        root_starts.as_slice()?,
        root_owners.as_slice()?,
        output_starts.as_slice()?,
        uniforms.as_slice()?,
        kind_sizes,
        batch,
        sampling_width,
        max_choices,
        out_pairs.as_slice_mut()?,
        out_arguments.as_slice_mut()?,
        out_starts.as_slice_mut()?,
        out_draws.as_slice_mut()?,
    ))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn pack_static_scene_tiles_into<'py>(
    starts: PyReadonlyArray1<'py, i32>,
    bucket_len: usize,
    block: usize,
    max_scenes: usize,
    mut out_offsets: PyReadwriteArray1<'py, i32>,
    mut out_tile_scene: PyReadwriteArray1<'py, i32>,
    mut out_tile_start: PyReadwriteArray1<'py, i32>,
) -> PyResult<()> {
    rust_pack_static_scene_tiles_into(
        starts.as_slice()?,
        bucket_len,
        block,
        max_scenes,
        out_offsets.as_slice_mut()?,
        out_tile_scene.as_slice_mut()?,
        out_tile_start.as_slice_mut()?,
    );
    Ok(())
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn pack_static_history_into<'py>(
    rec_indices: PyReadonlyArray1<'py, i64>,
    sizes: [usize; 5],
    active: PyReadonlyArray1<'py, i64>,
    boundaries: PyReadonlyArray1<'py, i64>,
    csr_indices: PyReadonlyArray1<'py, u32>,
    csr_offsets: PyReadonlyArray1<'py, u32>,
    csr_coeffs: Option<PyReadonlyArray1<'py, f32>>,
    pos_vals: Option<PyReadonlyArray1<'py, f32>>,
    batch: usize,
    mut out_indices: PyReadwriteArray1<'py, i32>,
    mut out_offsets: PyReadwriteArray1<'py, i32>,
    mut out_coeffs: PyReadwriteArray1<'py, f32>,
    mut out_source: PyReadwriteArray1<'py, i32>,
    mut out_target: PyReadwriteArray1<'py, i32>,
    mut out_actions: PyReadwriteArray1<'py, i32>,
    mut out_operands: PyReadwriteArray1<'py, i32>,
    mut out_changes: PyReadwriteArray1<'py, i32>,
    mut out_positions: PyReadwriteArray1<'py, f32>,
    mut out_starts: PyReadwriteArray1<'py, i32>,
    mut out_advance: PyReadwriteArray1<'py, i32>,
) -> PyResult<bool> {
    let coeffs_slice = match &csr_coeffs {
        Some(arr) => Some(arr.as_slice()?),
        None => None,
    };
    let pos_slice = match &pos_vals {
        Some(arr) => Some(arr.as_slice()?),
        None => None,
    };
    Ok(rust_pack_static_history_into(
        rec_indices.as_slice()?,
        sizes,
        active.as_slice()?,
        boundaries.as_slice()?,
        csr_indices.as_slice()?,
        csr_offsets.as_slice()?,
        coeffs_slice,
        pos_slice,
        batch,
        out_indices.as_slice_mut()?,
        out_offsets.as_slice_mut()?,
        out_coeffs.as_slice_mut()?,
        out_source.as_slice_mut()?,
        out_target.as_slice_mut()?,
        out_actions.as_slice_mut()?,
        out_operands.as_slice_mut()?,
        out_changes.as_slice_mut()?,
        out_positions.as_slice_mut()?,
        out_starts.as_slice_mut()?,
        out_advance.as_slice_mut()?,
    ))
}

#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn pack_static_scene_into<'py>(
    rows: usize,
    total_rows: usize,
    max_tag: i64,
    fold_levels: Vec<
        Vec<(
            PyReadonlyArray1<'py, i64>,
            PyReadonlyArray1<'py, i64>,
            PyReadonlyArray1<'py, i64>,
            PyReadonlyArray1<'py, f32>,
            i64,
        )>,
    >,
    owners: Vec<(PyReadonlyArray1<'py, i64>, PyReadonlyArray1<'py, i64>, i64)>,
    maps: Vec<Vec<(PyReadonlyArray1<'py, i64>, PyReadonlyArray1<'py, i64>, i64)>>,
    relations: Vec<(
        PyReadonlyArray1<'py, i64>,
        PyReadonlyArray1<'py, i64>,
        PyReadonlyArray1<'py, i64>,
        PyReadonlyArray1<'py, f32>,
        i64,
    )>,
    mut out_edges: PyReadwriteArray1<'py, i32>,
    mut out_weights: PyReadwriteArray1<'py, f32>,
) -> PyResult<bool> {
    let mut folds_ref = Vec::with_capacity(fold_levels.len());
    for lvl in &fold_levels {
        let mut parts = Vec::with_capacity(lvl.len());
        for (s, t, k, p, b) in lvl {
            parts.push((s.as_slice()?, t.as_slice()?, k.as_slice()?, p.as_slice()?, *b));
        }
        folds_ref.push(parts);
    }
    let mut owners_ref = Vec::with_capacity(owners.len());
    for (r, v, b) in &owners {
        owners_ref.push((r.as_slice()?, v.as_slice()?, *b));
    }
    let mut maps_ref = Vec::with_capacity(maps.len());
    for hop in &maps {
        let mut parts = Vec::with_capacity(hop.len());
        for (p, c, b) in hop {
            parts.push((p.as_slice()?, c.as_slice()?, *b));
        }
        maps_ref.push(parts);
    }
    let mut rels_ref = Vec::with_capacity(relations.len());
    for (s, t, k, p, b) in &relations {
        rels_ref.push((s.as_slice()?, t.as_slice()?, k.as_slice()?, p.as_slice()?, *b));
    }
    Ok(rust_pack_static_scene_into(
        rows,
        total_rows,
        max_tag,
        &folds_ref,
        &owners_ref,
        &maps_ref,
        &rels_ref,
        out_edges.as_slice_mut()?,
        out_weights.as_slice_mut()?,
    ))
}

#[pymodule(gil_used = false)]
fn _spire_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySettledStep>()?;
    m.add_function(wrap_pyfunction!(abi_info, m)?)?;
    m.add_function(wrap_pyfunction!(fill_i32_into, m)?)?;
    m.add_function(wrap_pyfunction!(prefix_sum_i32, m)?)?;
    m.add_function(wrap_pyfunction!(settle_step, m)?)?;
    m.add_function(wrap_pyfunction!(pack_static_actions_into, m)?)?;
    m.add_function(wrap_pyfunction!(pack_static_scene_tiles_into, m)?)?;
    m.add_function(wrap_pyfunction!(pack_static_history_into, m)?)?;
    m.add_function(wrap_pyfunction!(pack_static_scene_into, m)?)?;
    Ok(())
}
