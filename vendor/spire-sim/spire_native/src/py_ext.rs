//! Free-threaded Python 3.14t extension module backed by PyO3 0.30 + rust-numpy 0.30.
//!
//! Coexists with the legacy C-ABI symbols during incremental migration so
//! `cargo test` stays decoupled from `libpython` while Python 3.14t loads
//! `_spire_native.so` with `gil_used = false`.

use crate::training::{
    routes::{routes_vec, select_rows_raw, Symbols as RouteSymbols},
    scene::{Layout, Symbols},
    session::Published,
    settle::{settle_native_step, SettledNative},
    static_pack::{
        pack_settled_steps_direct_into as rust_pack_settled_steps_direct_into,
        pack_static_actions_direct_into as rust_pack_static_actions_direct_into,
        pack_static_actions_into as rust_pack_static_actions_into,
        pack_static_entities_and_gathers_into as rust_pack_static_entities_and_gathers_into,
        pack_static_history_into as rust_pack_static_history_into,
        pack_static_scene_into as rust_pack_static_scene_into,
        pack_static_scene_tiles_into as rust_pack_static_scene_tiles_into,
        scene_gather_vec as rust_scene_gather_vec, DirectActionItem, DirectSettledStep, PosPairs,
    },
    trajectory::Trajectory,
};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyReadwriteArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyCapsule, PyCapsuleMethods};
use std::sync::Arc;

#[pyfunction]
fn abi_info() -> (&'static str, bool) {
    ("spire-native-pyo3-0.30", cfg!(Py_GIL_DISABLED))
}

/// Take the pool's one Arc::into_raw reference. All derived columns borrow
/// this publication, so their final release must not call back into Python.
#[pyfunction]
fn take_frame(py: Python<'_>, owner: usize) -> PyResult<Bound<'_, PyCapsule>> {
    if owner == 0 {
        return Err(PyValueError::new_err("Null native frame pointer"));
    }
    // SAFETY: only a successful pool completion hands off its owner, once.
    // Rollout frames are borrowed from a round and never enter this path.
    let frame = unsafe { Arc::from_raw(owner as *const Published) };
    PyCapsule::new_with_value(py, frame, c"spire.frame")
}

#[pyfunction]
fn new_trajectory(py: Python<'_>) -> PyResult<(usize, Bound<'_, PyCapsule>)> {
    let owner = PyCapsule::new_with_value(py, Trajectory::default(), c"spire.trajectory")?;
    let ptr = owner.pointer_checked(Some(c"spire.trajectory"))?;
    Ok((ptr.as_ptr() as usize, owner))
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
    fn after_view(&self) -> (usize, usize, usize, usize, usize) {
        let v = &self.inner.after_view;
        (v.layout, v.data, v.len, v.modulation, v.count)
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
    fn target_view(&self) -> (usize, usize, usize, usize, usize) {
        let v = &self.inner.target_view;
        (v.layout, v.data, v.len, v.modulation, v.count)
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

enum OwnedOrBorrowedPos<'a> {
    Borrowed(PosPairs<'a>),
    Owned(Vec<u32>),
}

impl<'a> OwnedOrBorrowedPos<'a> {
    fn as_pos_pairs(&'a self) -> PosPairs<'a> {
        match self {
            OwnedOrBorrowedPos::Borrowed(p) => *p,
            OwnedOrBorrowedPos::Owned(v) => PosPairs::Contiguous(v),
        }
    }
}

fn extract_pos_pairs<'a>(arr: &'a PyReadonlyArray2<'_, u32>) -> PyResult<OwnedOrBorrowedPos<'a>> {
    let view = arr.as_array();
    let shape = view.shape();
    if shape[1] != 2 {
        return Err(PyValueError::new_err("Expected position array with shape (N, 2)"));
    }
    let rows = shape[0];
    if rows == 0 {
        return Ok(OwnedOrBorrowedPos::Borrowed(PosPairs::Contiguous(&[])));
    }
    if let Ok(s) = arr.as_slice() {
        return Ok(OwnedOrBorrowedPos::Borrowed(PosPairs::Contiguous(s)));
    }
    let strides = view.strides();
    if strides[1] == 1 && strides[0] >= 2 {
        let row_stride = strides[0] as usize;
        let len = (rows - 1) * row_stride + 2;
        let slice = unsafe { std::slice::from_raw_parts(view.as_ptr(), len) };
        return Ok(OwnedOrBorrowedPos::Borrowed(PosPairs::Strided {
            data: slice,
            rows,
            row_stride,
        }));
    }
    let mut flat = Vec::with_capacity(rows * 2);
    for row in view.rows() {
        flat.push(row[0]);
        flat.push(row[1]);
    }
    Ok(OwnedOrBorrowedPos::Owned(flat))
}

#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn pack_settled_steps_direct_into<'py>(
    active: PyReadonlyArray1<'py, i64>,
    steps: Vec<(
        Bound<'py, PyBytes>,
        i64,
        PyReadonlyArray1<'py, i64>,
        PyReadonlyArray1<'py, i64>,
        PyReadonlyArray1<'py, i64>,
        PyReadonlyArray1<'py, i64>,
        PyReadonlyArray1<'py, i64>,
        PyReadonlyArray1<'py, u32>,
        PyReadonlyArray1<'py, u32>,
        Option<PyReadonlyArray1<'py, f32>>,
        PyReadonlyArray2<'py, u32>,
        PyReadonlyArray2<'py, u32>,
    )>,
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
    let mut before_holders = Vec::with_capacity(steps.len());
    let mut after_holders = Vec::with_capacity(steps.len());
    for step in &steps {
        before_holders.push(extract_pos_pairs(&step.10)?);
        after_holders.push(extract_pos_pairs(&step.11)?);
    }
    let mut direct_steps = Vec::with_capacity(steps.len());
    for ((step, bp), ap) in steps.iter().zip(&before_holders).zip(&after_holders) {
        let coeffs = match &step.9 {
            Some(arr) => Some(arr.as_slice()?),
            None => None,
        };
        direct_steps.push(DirectSettledStep {
            record: step.0.as_bytes(),
            operation: step.1,
            row_roles: step.2.as_slice()?,
            scalar_roles: step.3.as_slice()?,
            scalar_values: step.4.as_slice()?,
            cat_roles: step.5.as_slice()?,
            cat_values: step.6.as_slice()?,
            csr_offsets: step.7.as_slice()?,
            csr_indices: step.8.as_slice()?,
            csr_coeffs: coeffs,
            before_pos: bp.as_pos_pairs(),
            after_pos: ap.as_pos_pairs(),
        });
    }
    Ok(rust_pack_settled_steps_direct_into(
        active.as_slice()?,
        &direct_steps,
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

type ActionKindTriples<'py> = (
    PyReadonlyArray1<'py, i64>,
    PyReadonlyArray1<'py, i64>,
    PyReadonlyArray1<'py, i64>,
);

#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn pack_static_actions_direct_into<'py>(
    items: Vec<(
        PyReadonlyArray1<'py, i64>,
        [ActionKindTriples<'py>; 5],
        i64,
        i64,
        i64,
        i64,
    )>,
    entity_offset: i64,
    uniforms: PyReadonlyArray1<'py, f32>,
    batch: usize,
    sampling_width: usize,
    max_choices: usize,
    mut out_pairs: PyReadwriteArray1<'py, i32>,
    mut out_arguments: PyReadwriteArray1<'py, i32>,
    mut out_starts: PyReadwriteArray1<'py, i32>,
    mut out_draws: PyReadwriteArray1<'py, f32>,
) -> PyResult<bool> {
    let mut direct_items = Vec::with_capacity(items.len());
    for item in &items {
        let k = &item.1;
        direct_items.push(DirectActionItem {
            operations: item.0.as_slice()?,
            kinds: [
                (k[0].0.as_slice()?, k[0].1.as_slice()?, k[0].2.as_slice()?),
                (k[1].0.as_slice()?, k[1].1.as_slice()?, k[1].2.as_slice()?),
                (k[2].0.as_slice()?, k[2].1.as_slice()?, k[2].2.as_slice()?),
                (k[3].0.as_slice()?, k[3].1.as_slice()?, k[3].2.as_slice()?),
                (k[4].0.as_slice()?, k[4].1.as_slice()?, k[4].2.as_slice()?),
            ],
            key_start: item.2,
            key_stop: item.3,
            out_start: item.4,
            out_stop: item.5,
        });
    }
    rust_pack_static_actions_direct_into(
        &direct_items,
        entity_offset,
        uniforms.as_slice()?,
        batch,
        sampling_width,
        max_choices,
        out_pairs.as_slice_mut()?,
        out_arguments.as_slice_mut()?,
        out_starts.as_slice_mut()?,
        out_draws.as_slice_mut()?,
    )
    .map_err(PyValueError::new_err)
}

#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn pack_static_entities_and_gathers_into<'py>(
    slots: PyReadonlyArray1<'py, i32>,
    parts: Vec<(
        PyReadonlyArray1<'py, u32>,
        PyReadonlyArray1<'py, u32>,
        Option<PyReadonlyArray1<'py, f32>>,
    )>,
    plan_gather: PyReadonlyArray1<'py, i32>,
    output_spans: Vec<(i32, i32)>,
    history_slots: i32,
    batch: usize,
    mut out_slots: PyReadwriteArray1<'py, i32>,
    mut out_indices: PyReadwriteArray1<'py, i32>,
    mut out_offsets: PyReadwriteArray1<'py, i32>,
    mut out_weights: PyReadwriteArray1<'py, f32>,
    mut out_gather: PyReadwriteArray1<'py, i32>,
    mut out_visible: PyReadwriteArray1<'py, i32>,
) -> PyResult<bool> {
    let mut parts_ref = Vec::with_capacity(parts.len());
    for (o, i, c) in &parts {
        let coeffs = match c {
            Some(arr) => Some(arr.as_slice()?),
            None => None,
        };
        parts_ref.push((o.as_slice()?, i.as_slice()?, coeffs));
    }
    Ok(rust_pack_static_entities_and_gathers_into(
        slots.as_slice()?,
        &parts_ref,
        plan_gather.as_slice()?,
        &output_spans,
        history_slots,
        batch,
        out_slots.as_slice_mut()?,
        out_indices.as_slice_mut()?,
        out_offsets.as_slice_mut()?,
        out_weights.as_slice_mut()?,
        out_gather.as_slice_mut()?,
        out_visible.as_slice_mut()?,
    ))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn action_routes<'py>(
    py: Python<'py>,
    frame_ptr: usize,
    layout_ptr: usize,
    travel: u32,
    row_role: i32,
    col_role: i32,
    choice_op: u32,
    ordinal: i64,
    choice: bool,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    if frame_ptr == 0 {
        return Err(PyValueError::new_err("Null native frame pointer"));
    }
    let symbols = RouteSymbols {
        travel,
        row: row_role,
        col: col_role,
        choice: choice_op,
    };
    let result = unsafe {
        let frame = &*(frame_ptr as *const Published);
        let layout = if layout_ptr == 0 {
            None
        } else {
            Some(&*(layout_ptr as *const Layout))
        };
        routes_vec(
            &frame.frame,
            layout,
            &symbols,
            usize::try_from(ordinal).ok(),
            choice,
        )
    };
    match result {
        Some(vec) => Ok(vec.into_pyarray(py)),
        None => Err(PyValueError::new_err("Invalid native action routes")),
    }
}

#[pyfunction]
fn select_rows<'py>(
    frame_ptr: usize,
    rows: PyReadonlyArray1<'py, i64>,
) -> PyResult<(usize, usize)> {
    if frame_ptr == 0 {
        return Err(PyValueError::new_err("Null native frame pointer"));
    }
    let selected = rows.as_slice()?;
    let result = unsafe {
        let frame = &*(frame_ptr as *const Published);
        select_rows_raw(frame, selected)
    };
    result.ok_or_else(|| PyValueError::new_err("Invalid native selected rows"))
}

#[pyfunction]
#[allow(clippy::type_complexity)]
fn scene_gather<'py>(
    py: Python<'py>,
    spans: Vec<(usize, usize, usize, Option<PyReadonlyArray1<'py, i32>>)>,
    slots: usize,
    length: usize,
) -> PyResult<Bound<'py, PyArray1<i32>>> {
    let mut spans_ref = Vec::with_capacity(spans.len());
    for (readout, start, stop, rows) in &spans {
        let r = match rows {
            Some(arr) => Some(arr.as_slice()?),
            None => None,
        };
        spans_ref.push((*readout, *start, *stop, r));
    }
    match rust_scene_gather_vec(&spans_ref, slots, length) {
        Ok(vec) => Ok(vec.into_pyarray(py)),
        Err(failed) => Err(PyValueError::new_err(format!(
            "Scene row outside local span {}",
            failed - 1
        ))),
    }
}

#[pymodule(gil_used = false)]
fn _spire_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySettledStep>()?;
    m.add_function(wrap_pyfunction!(abi_info, m)?)?;
    m.add_function(wrap_pyfunction!(take_frame, m)?)?;
    m.add_function(wrap_pyfunction!(new_trajectory, m)?)?;
    m.add_function(wrap_pyfunction!(fill_i32_into, m)?)?;
    m.add_function(wrap_pyfunction!(prefix_sum_i32, m)?)?;
    m.add_function(wrap_pyfunction!(settle_step, m)?)?;
    m.add_function(wrap_pyfunction!(pack_static_actions_into, m)?)?;
    m.add_function(wrap_pyfunction!(pack_static_scene_tiles_into, m)?)?;
    m.add_function(wrap_pyfunction!(pack_static_history_into, m)?)?;
    m.add_function(wrap_pyfunction!(pack_static_scene_into, m)?)?;
    m.add_function(wrap_pyfunction!(pack_settled_steps_direct_into, m)?)?;
    m.add_function(wrap_pyfunction!(pack_static_actions_direct_into, m)?)?;
    m.add_function(wrap_pyfunction!(pack_static_entities_and_gathers_into, m)?)?;
    m.add_function(wrap_pyfunction!(action_routes, m)?)?;
    m.add_function(wrap_pyfunction!(select_rows, m)?)?;
    m.add_function(wrap_pyfunction!(scene_gather, m)?)?;
    Ok(())
}
