//! PyO3 bindings for `PyDynamicV8Batch` and `pack_v8_batch`.

use super::frame::{PyFrame, PySceneLayout};
use super::numpy_borrow::{borrow_1d_typed, borrow_2d_typed};
use crate::training::v8_pack::{
    pack_dynamic_v8_batch, DynamicV8Batch, V8Item, V8_ACTION_REF_SLOTS, V8_ACTION_SCALAR_DIM,
    V8_CAT_SLOTS, V8_NUM_SLOTS, V8_TAG_SLOTS,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

#[pyclass(frozen)]
pub(super) struct PyDynamicV8Batch {
    inner: DynamicV8Batch,
}

#[pymethods]
impl PyDynamicV8Batch {
    #[getter]
    fn total_tokens(&self) -> usize {
        self.inner.total_tokens
    }

    #[getter]
    fn policy_count(&self) -> usize {
        self.inner.policy_count
    }

    #[getter]
    fn k_max(&self) -> usize {
        self.inner.k_max
    }

    #[getter]
    fn output_spans(&self) -> Vec<(i32, i32)> {
        self.inner.output_spans.clone()
    }

    #[getter]
    fn cat_ids<'py>(slf: &Bound<'py, Self>, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let this = slf.borrow();
        borrow_2d_typed::<i32>(
            py,
            slf.as_any(),
            this.inner.cat_ids.as_ptr() as usize,
            this.inner.total_tokens,
            V8_CAT_SLOTS,
        )
    }

    #[getter]
    fn num_ids<'py>(slf: &Bound<'py, Self>, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let this = slf.borrow();
        borrow_2d_typed::<i32>(
            py,
            slf.as_any(),
            this.inner.num_ids.as_ptr() as usize,
            this.inner.total_tokens,
            V8_NUM_SLOTS,
        )
    }

    #[getter]
    fn num_vals<'py>(slf: &Bound<'py, Self>, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let this = slf.borrow();
        borrow_2d_typed::<f32>(
            py,
            slf.as_any(),
            this.inner.num_vals.as_ptr() as usize,
            this.inner.total_tokens,
            V8_NUM_SLOTS,
        )
    }

    #[getter]
    fn owner_tags<'py>(slf: &Bound<'py, Self>, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let this = slf.borrow();
        borrow_2d_typed::<i32>(
            py,
            slf.as_any(),
            this.inner.owner_tags.as_ptr() as usize,
            this.inner.total_tokens,
            V8_TAG_SLOTS,
        )
    }

    #[getter]
    fn owner_slots<'py>(slf: &Bound<'py, Self>, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let this = slf.borrow();
        borrow_2d_typed::<i32>(
            py,
            slf.as_any(),
            this.inner.owner_slots.as_ptr() as usize,
            this.inner.total_tokens,
            V8_TAG_SLOTS,
        )
    }

    #[getter]
    fn owner_pos<'py>(slf: &Bound<'py, Self>, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let this = slf.borrow();
        borrow_2d_typed::<f32>(
            py,
            slf.as_any(),
            this.inner.owner_pos.as_ptr() as usize,
            this.inner.total_tokens,
            V8_TAG_SLOTS,
        )
    }

    #[getter]
    fn summary_scene_kinds<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let v = &slf.borrow().inner.summary_scene_kinds;
        borrow_1d_typed::<i32>(py, slf.as_any(), v.as_ptr() as usize, v.len())
    }

    #[getter]
    fn token_starts<'py>(slf: &Bound<'py, Self>, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let v = &slf.borrow().inner.token_starts;
        borrow_1d_typed::<i32>(py, slf.as_any(), v.as_ptr() as usize, v.len())
    }

    #[getter]
    fn action_ops<'py>(slf: &Bound<'py, Self>, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let this = slf.borrow();
        borrow_2d_typed::<i32>(
            py,
            slf.as_any(),
            this.inner.action_ops.as_ptr() as usize,
            this.inner.policy_count,
            this.inner.k_max,
        )
    }

    #[getter]
    fn action_groups<'py>(slf: &Bound<'py, Self>, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let this = slf.borrow();
        borrow_2d_typed::<i32>(
            py,
            slf.as_any(),
            this.inner.action_groups.as_ptr() as usize,
            this.inner.policy_count,
            this.inner.k_max,
        )
    }

    #[getter]
    fn action_refs<'py>(slf: &Bound<'py, Self>, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let this = slf.borrow();
        borrow_2d_typed::<i32>(
            py,
            slf.as_any(),
            this.inner.action_refs.as_ptr() as usize,
            this.inner.policy_count * this.inner.k_max,
            V8_ACTION_REF_SLOTS,
        )
    }

    #[getter]
    fn action_scalars<'py>(slf: &Bound<'py, Self>, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let this = slf.borrow();
        borrow_2d_typed::<f32>(
            py,
            slf.as_any(),
            this.inner.action_scalars.as_ptr() as usize,
            this.inner.policy_count * this.inner.k_max,
            V8_ACTION_SCALAR_DIM,
        )
    }

    #[getter]
    fn decision_scene_kinds<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let v = &slf.borrow().inner.decision_scene_kinds;
        borrow_1d_typed::<i32>(py, slf.as_any(), v.as_ptr() as usize, v.len())
    }

    #[getter]
    fn summary_indices<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let v = &slf.borrow().inner.summary_indices;
        borrow_1d_typed::<i32>(py, slf.as_any(), v.as_ptr() as usize, v.len())
    }
}

/// Compile a dynamic sequence of `(PyFrame, PySceneLayout, is_policy)` entries into V8 rectangular tensors.
#[pyfunction]
pub(super) fn pack_v8_batch<'py>(
    entries: Vec<(PyRef<'py, PyFrame>, PyRef<'py, PySceneLayout>, bool)>,
) -> PyResult<PyDynamicV8Batch> {
    let mut items = Vec::with_capacity(entries.len());
    let mut flags = Vec::with_capacity(entries.len());
    for (frame, scene, is_policy) in &entries {
        items.push(V8Item {
            frame: &frame.inner.frame,
            layout: scene.layout_ref(),
            policy: &frame.inner.scene_policy,
            routes: scene.inner.routes.as_deref(),
            scene_kind: i32::from(frame.inner.frame.scene_kind),
            draw_uniform: -1.0f32,
        });
        flags.push(*is_policy);
    }
    let inner = pack_dynamic_v8_batch(&items, &flags).map_err(PyValueError::new_err)?;
    Ok(PyDynamicV8Batch { inner })
}
