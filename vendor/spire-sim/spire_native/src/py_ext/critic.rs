//! PyO3 bindings for `PyPackedCriticBatch`, `pack_critic_batch_native`,
//! and `pack_actor_critic_batches_native`.

use super::frame::{PyFrame, PySceneLayout};
use super::numpy_borrow::{borrow_1d_typed, borrow_2d_typed, opt_vec_getter};
use super::rollout::PyActorBatch;
use crate::training::critic_pack::{
    pack_critic_batch_rust, CriticBatchEntry, PackedCriticBatchData,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

#[pyclass(frozen, name = "PyPackedCriticBatch")]
pub struct PyPackedCriticBatch {
    inner: PackedCriticBatchData,
}

opt_vec_getter! {
    impl PyPackedCriticBatch {
        vec_getters: [
            visible_gather: i32,
            enemy_indices: i32,
            room_visible_src: i32,
            room_order: i32,
            hidden_gather: i32,
            hidden_map_counts: i32,
            lengths: i32,
            starts: i32,
            private_slots: i32,
            private_kinds: i32,
        ],
        opt_getters: [
            public_slots: i32,
            draw_cards: u32,
            draw_levels: u32,
            draw_positions: i32,
            draw_next_turn: u8,
            encounter_ids: u32,
            encounter_positions: i32,
            enemy_local_rows: u32,
            enemy_moves: u32,
            room_local_rows: u32,
            room_kinds: u8,
            room_event_ids: u32,
        ],

        #[getter]
        fn visible_starts(&self) -> Vec<i32> {
            self.inner.visible_starts.clone()
        }

        #[getter]
        fn hidden_room_count(&self) -> usize {
            self.inner.hidden_room_count
        }

        #[getter]
        fn hidden_map_local_rows<'py>(
            slf: &Bound<'py, Self>,
            py: Python<'py>,
        ) -> PyResult<Option<Bound<'py, PyAny>>> {
            let this = slf.borrow();
            let v = &this.inner.hidden_map_local_rows;
            if v.is_empty() {
                Ok(None)
            } else {
                Ok(Some(borrow_1d_typed::<u32>(
                    py,
                    slf.as_any(),
                    v.as_ptr() as usize,
                    v.len(),
                )?))
            }
        }

        /// Directly assembled V8 fixed-width hidden map tensors `(cat_ids[R,32], num_ids[R,32], num_vals[R,32], R)`,
        /// or `None` when there are no hidden map nodes/rooms in this batch.
        #[getter]
        #[allow(clippy::type_complexity)]
        fn hidden_map_v8<'py>(
            slf: &Bound<'py, Self>,
            py: Python<'py>,
        ) -> PyResult<Option<(Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>, usize)>> {
            let this = slf.borrow();
            let rc = this.inner.hidden_map_row_count;
            if rc == 0 {
                return Ok(None);
            }
            let owner = slf.as_any();
            let cat_ids = borrow_2d_typed::<i32>(
                py,
                owner,
                this.inner.hidden_map_cat_ids.as_ptr() as usize,
                rc,
                crate::training::v8_pack::V8_CAT_SLOTS,
            )?;
            let num_ids = borrow_2d_typed::<i32>(
                py,
                owner,
                this.inner.hidden_map_num_ids.as_ptr() as usize,
                rc,
                crate::training::v8_pack::V8_NUM_SLOTS,
            )?;
            let num_vals = borrow_2d_typed::<f32>(
                py,
                owner,
                this.inner.hidden_map_num_vals.as_ptr() as usize,
                rc,
                crate::training::v8_pack::V8_NUM_SLOTS,
            )?;
            Ok(Some((cat_ids, num_ids, num_vals, rc)))
        }

        #[getter]
        fn availability<'py>(slf: &Bound<'py, Self>, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
            let this = slf.borrow();
            let n = this.inner.lengths.len();
            borrow_2d_typed::<f32>(
                py,
                slf.as_any(),
                this.inner.availability.as_ptr() as usize,
                n,
                12,
            )
        }
    }
}

/// Single-pass Rust Critic anchors + private batch + direct hidden-map V8 packer.
#[pyfunction]
pub(super) fn pack_critic_batch_native<'py>(
    output_spans: Vec<(i32, i32)>,
    entity_offset: i32,
    entries: Vec<Option<(PyRef<'py, PyFrame>, PyRef<'py, PySceneLayout>)>>,
    enemies_section_id: u32,
    map_nodes_section_id: u32,
) -> PyResult<PyPackedCriticBatch> {
    let entry_refs: Vec<Option<CriticBatchEntry<'_>>> = entries
        .iter()
        .map(|entry| {
            entry.as_ref().map(|(frame, scene)| {
                let f = &frame.inner.frame;
                CriticBatchEntry {
                    frame: f,
                    layout: scene.layout_ref(),
                    is_numeric: &frame.inner.scene_policy.is_numeric,
                }
            })
        })
        .collect();
    let inner = pack_critic_batch_rust(
        &output_spans,
        entity_offset,
        &entry_refs,
        enemies_section_id,
        map_nodes_section_id,
    )
    .map_err(PyValueError::new_err)?;
    Ok(PyPackedCriticBatch { inner })
}

/// Single-pass Rust Critic packer directly over one or more `PyActorBatch`es
/// (zero `PyFrame`/`PySceneLayout` wrapper allocation for sampling-time batched Critic).
/// When `keep_mask` is provided, only items with `keep_mask[i] == true` are packed.
#[pyfunction]
#[pyo3(signature = (batches, output_spans, entity_offset, enemies_section_id, map_nodes_section_id, keep_mask=None))]
pub(super) fn pack_actor_critic_batches_native<'py>(
    batches: Vec<PyRef<'py, PyActorBatch>>,
    output_spans: Vec<(i32, i32)>,
    entity_offset: i32,
    enemies_section_id: u32,
    map_nodes_section_id: u32,
    keep_mask: Option<Vec<bool>>,
) -> PyResult<PyPackedCriticBatch> {
    let total: usize = batches.iter().map(|b| b.inner.items.len()).sum();
    if let Some(ref mask) = keep_mask {
        if mask.len() != total {
            return Err(PyValueError::new_err(format!(
                "keep_mask length ({}) must match total actor batch items ({total})",
                mask.len(),
            )));
        }
    }
    let cap = keep_mask
        .as_ref()
        .map_or(total, |m| m.iter().filter(|&&k| k).count());
    let mut entry_refs: Vec<Option<CriticBatchEntry<'_>>> = Vec::with_capacity(cap);
    let mut global_idx = 0usize;
    for batch in &batches {
        for it in &batch.inner.items {
            let keep = keep_mask.as_deref().is_none_or(|m| m[global_idx]);
            global_idx += 1;
            if keep {
                let f = &it.frame.frame;
                entry_refs.push(Some(CriticBatchEntry {
                    frame: f,
                    layout: &it.layout.layout,
                    is_numeric: &it.frame.scene_policy.is_numeric,
                }));
            }
        }
    }
    let inner = pack_critic_batch_rust(
        &output_spans,
        entity_offset,
        &entry_refs,
        enemies_section_id,
        map_nodes_section_id,
    )
    .map_err(PyValueError::new_err)?;
    Ok(PyPackedCriticBatch { inner })
}
