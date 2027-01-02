//! PyO3 bindings for `PyRollout`, `PyActorBatch`, and `PyCompletedSlot`.

use super::frame::{PyFrame, PySceneLayout, PySettled, PyTrajectory};
use super::vocab::PyVocabulary;
use crate::training::rollout::{
    canonical_character_index, root_uniform_f32, BatchedStart, CompletedSlot,
    Config as RolloutConfig, ForkSpec, NativeActorBatch, NativeActorBatchItem, Rollout,
};
use numpy::{IntoPyArray, PyReadwriteArray1, PyReadwriteArrayDyn, PyUntypedArrayMethods};
use parking_lot::Mutex;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use std::sync::Arc;

#[pyclass(frozen, name = "PyRollout")]
pub struct PyRollout {
    inner: Rollout,
}

#[pymethods]
impl PyRollout {
    fn stats(&self) -> (usize, u64, u64, usize, usize, usize, usize) {
        let s = self.inner.stats();
        (
            s.boundaries,
            s.forced,
            s.steps,
            s.submissions,
            s.peak_jobs,
            s.live_frame_bytes,
            s.peak_frame_bytes,
        )
    }

    fn stop(&self) {
        self.inner.stop();
    }

    fn close(&self) {
        self.inner.close();
    }

    #[staticmethod]
    #[pyo3(signature = (vocab, starts, workers, capacity, budget, timeout_ms, max_steps, retries, privileged, scene_depth, prefixes = None, streaming = false))]
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn new_batched(
        vocab: &PyVocabulary,
        starts: Vec<(String, String, u8, String, usize, u64, bool, bool)>,
        workers: usize,
        capacity: usize,
        budget: usize,
        timeout_ms: u64,
        max_steps: usize,
        retries: usize,
        privileged: bool,
        scene_depth: usize,
        prefixes: Option<Vec<Vec<usize>>>,
        streaming: bool,
    ) -> PyResult<Self> {
        let cfg = RolloutConfig {
            workers,
            capacity,
            budget,
            timeout_ms,
            max_steps,
            retries,
            privileged,
            scene_depth,
        };
        if let Some(ref ps) = prefixes {
            if ps.len() != starts.len() {
                return Err(PyValueError::new_err(
                    "prefixes length must match starts length",
                ));
            }
        }
        let mut prefix_iter = prefixes.into_iter().flatten();
        let batched_starts: Vec<BatchedStart> = starts
            .into_iter()
            .map(
                |(character, seed, ascension, run_id, group_slot, policy_seed, record_steps, audit)| {
                    BatchedStart {
                        character,
                        seed,
                        ascension,
                        run_id,
                        group_slot,
                        policy_seed,
                        record_steps: audit || record_steps,
                        prefix: prefix_iter.next().unwrap_or_default(),
                    }
                },
            )
            .collect();
        let inner = Rollout::new_batched_with_mode(
            Arc::clone(&vocab.inner),
            &batched_starts,
            cfg,
            streaming,
        )
        .map_err(PyRuntimeError::new_err)?;
        Ok(Self { inner })
    }

    #[pyo3(signature = (starts, prefixes = None))]
    #[allow(clippy::type_complexity)]
    fn enqueue_starts(
        &self,
        starts: Vec<(String, String, u8, String, usize, u64, bool, bool)>,
        prefixes: Option<Vec<Vec<usize>>>,
    ) -> PyResult<Vec<usize>> {
        if let Some(ref ps) = prefixes {
            if ps.len() != starts.len() {
                return Err(PyValueError::new_err(
                    "prefixes length must match starts length",
                ));
            }
        }
        let mut prefix_iter = prefixes.into_iter().flatten();
        let batched_starts: Vec<BatchedStart> = starts
            .into_iter()
            .map(
                |(character, seed, ascension, run_id, group_slot, policy_seed, record_steps, audit)| {
                    BatchedStart {
                        character,
                        seed,
                        ascension,
                        run_id,
                        group_slot,
                        policy_seed,
                        record_steps: audit || record_steps,
                        prefix: prefix_iter.next().unwrap_or_default(),
                    }
                },
            )
            .collect();
        self.inner
            .enqueue_starts(&batched_starts)
            .map_err(PyRuntimeError::new_err)
    }

    #[allow(clippy::type_complexity)]
    fn take_batch(
        &self,
        py: Python<'_>,
        max_width: usize,
        min_batch: usize,
        work_limit: usize,
        wait_ms: u64,
    ) -> PyResult<(Option<PyActorBatch>, Vec<PyCompletedSlot>, bool)> {
        let out = py
            .detach(|| {
                self.inner
                    .take_batch(max_width, min_batch, work_limit, wait_ms)
            })
            .map_err(PyRuntimeError::new_err)?;
        let batch = out.batch.map(|inner| PyActorBatch { inner });
        let ended = out
            .ended
            .into_iter()
            .map(|inner| PyCompletedSlot {
                inner: Mutex::new(Some(inner)),
            })
            .collect();
        Ok((batch, ended, out.done))
    }

    #[getter]
    fn rollout_id(&self) -> u64 {
        self.inner.rollout_id()
    }

    #[pyo3(signature = (rollout_id, forks, immediate_only = false))]
    fn fork_batch(
        &self,
        rollout_id: u64,
        forks: Vec<ForkTupleArg>,
        immediate_only: bool,
    ) -> PyResult<Vec<usize>> {
        let specs: Vec<ForkSpec> = forks.into_iter().map(ForkTupleArg::into_spec).collect();
        self.inner
            .fork_batch(rollout_id, &specs, immediate_only)
            .map_err(PyRuntimeError::new_err)
    }

    #[pyo3(signature = (rollout_id, slots, visible_keys, ordinals, logps, errors = None))]
    fn submit_batch(
        &self,
        rollout_id: u64,
        slots: Vec<usize>,
        visible_keys: Vec<u64>,
        ordinals: Vec<i32>,
        logps: Option<Vec<f64>>,
        errors: Option<Vec<Option<String>>>,
    ) -> PyResult<()> {
        let err_refs: Vec<Option<&str>> = match errors.as_ref() {
            Some(errs) => errs.iter().map(|e| e.as_deref()).collect(),
            None => vec![None; slots.len()],
        };
        self.inner
            .submit_batch(
                rollout_id,
                &slots,
                &visible_keys,
                &ordinals,
                logps.as_deref(),
                &err_refs,
            )
            .map_err(PyRuntimeError::new_err)
    }
}

#[derive(FromPyObject)]
#[allow(clippy::type_complexity)]
enum ForkTupleArg {
    Full((usize, u64, String, usize, u64, i32, f64, f64, bool, Option<i32>)),
    WithRecord((usize, u64, String, usize, u64, i32, f64, f64, bool)),
    Legacy((usize, u64, String, usize, u64, i32, f64, f64)),
}

impl ForkTupleArg {
    fn into_spec(self) -> ForkSpec {
        match self {
            Self::Full((
                parent_slot,
                parent_visible_key,
                child_run_id,
                child_group_slot,
                child_policy_seed,
                alt_ordinal,
                alt_logp,
                fork_p0,
                record_steps,
                main_ordinal,
            )) => ForkSpec {
                parent_slot,
                parent_visible_key,
                child_run_id,
                child_group_slot,
                child_policy_seed,
                alt_ordinal,
                alt_logp,
                fork_p0,
                record_steps,
                main_ordinal,
            },
            Self::WithRecord((
                parent_slot,
                parent_visible_key,
                child_run_id,
                child_group_slot,
                child_policy_seed,
                alt_ordinal,
                alt_logp,
                fork_p0,
                record_steps,
            )) => ForkSpec {
                parent_slot,
                parent_visible_key,
                child_run_id,
                child_group_slot,
                child_policy_seed,
                alt_ordinal,
                alt_logp,
                fork_p0,
                record_steps,
                main_ordinal: None,
            },
            Self::Legacy((
                parent_slot,
                parent_visible_key,
                child_run_id,
                child_group_slot,
                child_policy_seed,
                alt_ordinal,
                alt_logp,
                fork_p0,
            )) => ForkSpec {
                parent_slot,
                parent_visible_key,
                child_run_id,
                child_group_slot,
                child_policy_seed,
                alt_ordinal,
                alt_logp,
                fork_p0,
                record_steps: true,
                main_ordinal: None,
            },
        }
    }
}

#[derive(FromPyObject)]
enum CharIndexArg {
    /// Fixed 6-element expert table ordered by canonical character slot:
    /// `[Ironclad, Silent, Defect, Regent, Necrobinder, Fool]`.
    Table([i32; 6]),
    /// Name-keyed mapping (converted once per call into a fixed 6-slot table).
    Map(std::collections::HashMap<String, i32>),
}

fn resolve_char_ids(arg: &CharIndexArg, items: &[NativeActorBatchItem]) -> PyResult<Vec<i32>> {
    match arg {
        CharIndexArg::Table(table) => {
            let mut ids = Vec::with_capacity(items.len());
            for it in items {
                let slot = it.character_slot.ok_or_else(|| {
                    PyValueError::new_err(format!(
                        "Unknown character expert for rollout character {:?}",
                        it.character
                    ))
                })?;
                ids.push(table[slot as usize]);
            }
            Ok(ids)
        }
        CharIndexArg::Map(cmap) => {
            let mut table = [None::<i32>; 6];
            let mut extra: Option<std::collections::HashMap<String, i32>> = None;
            for (k, &v) in cmap {
                if let Some(slot) = canonical_character_index(k) {
                    table[slot as usize] = Some(v);
                } else {
                    let up = k.trim().to_ascii_uppercase();
                    let norm = up.strip_prefix("CHARACTER.").unwrap_or(&up).to_string();
                    extra.get_or_insert_with(Default::default).insert(norm, v);
                }
            }
            let mut ids = Vec::with_capacity(items.len());
            for it in items {
                let cid = it
                    .character_slot
                    .and_then(|s| table[s as usize])
                    .or_else(|| {
                        let up = it.character.trim().to_ascii_uppercase();
                        let norm = up.strip_prefix("CHARACTER.").unwrap_or(&up);
                        extra.as_ref()?.get(norm).copied()
                    })
                    .ok_or_else(|| {
                        PyValueError::new_err(format!(
                            "Unknown character expert for rollout character {:?}",
                            it.character
                        ))
                    })?;
                ids.push(cid);
            }
            Ok(ids)
        }
    }
}

#[pyclass(frozen, name = "PyActorBatch")]
pub struct PyActorBatch {
    pub(super) inner: NativeActorBatch,
}

#[pymethods]
impl PyActorBatch {
    fn __len__(&self) -> usize {
        self.inner.items.len()
    }

    #[getter]
    fn rollout_id(&self) -> u64 {
        self.inner.rollout_id
    }

    #[getter]
    fn slots(&self) -> Vec<usize> {
        self.inner.items.iter().map(|it| it.slot).collect()
    }

    #[getter]
    fn run_ids(&self) -> Vec<String> {
        self.inner.items.iter().map(|it| it.run_id.clone()).collect()
    }

    #[getter]
    fn characters(&self) -> Vec<String> {
        self.inner
            .items
            .iter()
            .map(|it| it.character.clone())
            .collect()
    }

    #[getter]
    fn scene_kinds(&self) -> Vec<u8> {
        self.inner
            .items
            .iter()
            .map(|it| it.view.scene_kind)
            .collect()
    }

    #[getter]
    fn acts(&self) -> Vec<u32> {
        self.inner.items.iter().map(|it| it.view.act).collect()
    }

    #[getter]
    fn floors(&self) -> Vec<u32> {
        self.inner.items.iter().map(|it| it.view.floor).collect()
    }

    #[getter]
    fn positions(&self) -> Vec<usize> {
        self.inner.items.iter().map(|it| it.position).collect()
    }

    #[getter]
    fn is_combat_entries(&self) -> Vec<bool> {
        self.inner.items.iter().map(|it| it.is_combat_entry).collect()
    }

    #[getter]
    fn ascensions(&self) -> Vec<u32> {
        self.inner
            .items
            .iter()
            .map(|it| it.frame.frame.ascension)
            .collect()
    }

    #[getter]
    fn policy_seeds(&self) -> Vec<u64> {
        self.inner.items.iter().map(|it| it.policy_seed).collect()
    }

    #[getter]
    fn draw_keys(&self) -> Vec<u64> {
        self.inner.items.iter().map(|it| it.draw_key).collect()
    }

    #[getter]
    fn visible_keys(&self) -> Vec<u64> {
        self.inner.items.iter().map(|it| it.visible_key).collect()
    }

    #[getter]
    fn action_counts(&self) -> Vec<usize> {
        self.inner.items.iter().map(|it| it.action_count).collect()
    }

    #[getter]
    fn max_action_count(&self) -> usize {
        self.inner
            .items
            .iter()
            .map(|it| it.action_count)
            .max()
            .unwrap_or(0)
    }

    /// Extract Y-Tree fork candidate metadata only for the requested batch indices in one PyO3 call.
    #[allow(clippy::type_complexity)]
    fn fork_candidates(
        &self,
        indices: Vec<usize>,
    ) -> PyResult<(
        Vec<String>,
        Vec<String>,
        Vec<u32>,
        Vec<u32>,
        Vec<usize>,
        Vec<u64>,
        Vec<u64>,
        Vec<usize>,
    )> {
        let n = indices.len();
        let items = &self.inner.items;
        let mut run_ids = Vec::with_capacity(n);
        let mut characters = Vec::with_capacity(n);
        let mut acts = Vec::with_capacity(n);
        let mut floors = Vec::with_capacity(n);
        let mut positions = Vec::with_capacity(n);
        let mut policy_seeds = Vec::with_capacity(n);
        let mut visible_keys = Vec::with_capacity(n);
        let mut action_counts = Vec::with_capacity(n);
        for idx in indices {
            let it = items.get(idx).ok_or_else(|| {
                PyValueError::new_err(format!(
                    "fork_candidates index {idx} out of bounds ({})",
                    items.len(),
                ))
            })?;
            run_ids.push(it.run_id.clone());
            characters.push(it.character.clone());
            acts.push(it.view.act);
            floors.push(it.view.floor);
            positions.push(it.position);
            policy_seeds.push(it.policy_seed);
            visible_keys.push(it.visible_key);
            action_counts.push(it.action_count);
        }
        Ok((
            run_ids,
            characters,
            acts,
            floors,
            positions,
            policy_seeds,
            visible_keys,
            action_counts,
        ))
    }

    #[getter]
    fn token_counts(&self) -> Vec<usize> {
        self.inner.items.iter().map(|it| it.token_count).collect()
    }

    #[getter]
    fn reset_flags(&self) -> Vec<bool> {
        self.inner.items.iter().map(|it| it.reset_flag).collect()
    }

    #[getter]
    fn work(&self) -> usize {
        self.inner.work
    }

    #[getter]
    fn total_rows(&self) -> usize {
        self.inner.total_rows
    }

    #[getter]
    fn total_terms(&self) -> usize {
        self.inner.total_terms
    }

    /// Read dimensions already computed by the scheduler, without decoding a trajectory.
    #[getter]
    fn workload_shapes(&self) -> Vec<(usize, usize, usize)> {
        self.inner
            .items
            .iter()
            .map(|it| (it.row_count, it.action_count, it.term_count))
            .collect()
    }

    #[getter]
    fn scene_span(&self) -> usize {
        self.inner.scene_span
    }

    #[getter]
    fn max_scene_len(&self) -> usize {
        self.inner
            .items
            .iter()
            .map(|it| {
                let l = &it.layout.layout;
                1 + l.retained.as_ref().map_or(l.positions.len(), Vec::len)
            })
            .max()
            .unwrap_or(0)
    }

    #[allow(clippy::too_many_arguments)]
    fn pack_static_v8_into<'py>(
        &self,
        batch: usize,
        backbone_cap: usize,
        k_max: usize,
        char_index: Option<CharIndexArg>,
        greedy: bool,
        views: Vec<Bound<'py, PyAny>>,
    ) -> PyResult<bool> {
        let items = &self.inner.items;
        let n = items.len();
        if n > batch || n == 0 {
            return Ok(false);
        }
        let resolved_char_ids = match &char_index {
            Some(arg) => Some(resolve_char_ids(arg, items)?),
            None => None,
        };
        let action_off = if resolved_char_ids.is_some() { 11 } else { 9 };
        if views.len() < action_off + 7 {
            return Err(PyValueError::new_err("Invalid V8 host slab views layout"));
        }

        let mut out_cat_ids = views[0].extract::<PyReadwriteArray1<'py, i32>>()?;
        let mut out_num_ids = views[1].extract::<PyReadwriteArray1<'py, i32>>()?;
        let mut out_num_vals = views[2].extract::<PyReadwriteArray1<'py, f32>>()?;
        let mut out_owner_tags = views[3].extract::<PyReadwriteArray1<'py, i32>>()?;
        let mut out_owner_slots = views[4].extract::<PyReadwriteArray1<'py, i32>>()?;
        let mut out_owner_pos = views[5].extract::<PyReadwriteArray1<'py, f32>>()?;
        let mut out_summary_scene_kinds = views[6].extract::<PyReadwriteArray1<'py, i32>>()?;
        let mut out_visible = views[7].extract::<PyReadwriteArray1<'py, i32>>()?;
        let mut out_cu_seq = views[8].extract::<PyReadwriteArray1<'py, i32>>()?;

        let mut char_views = if resolved_char_ids.is_some() {
            Some((
                views[9].extract::<PyReadwriteArray1<'py, i32>>()?,
                views[10].extract::<PyReadwriteArray1<'py, i32>>()?,
            ))
        } else {
            None
        };

        let mut out_action_ops = views[action_off].extract::<PyReadwriteArray1<'py, i32>>()?;
        let mut out_action_groups =
            views[action_off + 1].extract::<PyReadwriteArray1<'py, i32>>()?;
        let mut out_action_refs = views[action_off + 2].extract::<PyReadwriteArray1<'py, i32>>()?;
        let mut out_action_scalars =
            views[action_off + 3].extract::<PyReadwriteArray1<'py, f32>>()?;
        let mut out_decision_scene_kinds =
            views[action_off + 4].extract::<PyReadwriteArray1<'py, i32>>()?;
        let mut out_summary_indices =
            views[action_off + 5].extract::<PyReadwriteArray1<'py, i32>>()?;
        let mut out_draws = views[action_off + 6].extract::<PyReadwriteArrayDyn<'py, f32>>()?;
        let draws_ndim = out_draws.ndim();
        if draws_ndim == 0 || draws_ndim > 2 {
            return Err(PyValueError::new_err(
                "V8 draws_u view must be 1D or 2D",
            ));
        }
        if draws_ndim == 2 && out_draws.shape()[0] != batch {
            return Err(PyValueError::new_err(
                "2D V8 draws_u view first dimension must equal batch",
            ));
        }

        let v8_items: Vec<crate::training::v8_pack::V8Item<'_>> = items
            .iter()
            .map(|it| crate::training::v8_pack::V8Item {
                frame: &it.frame.frame,
                layout: &it.layout.layout,
                policy: &it.frame.scene_policy,
                routes: it.layout.routes.as_deref(),
                scene_kind: i32::from(it.view.scene_kind),
                draw_uniform: if greedy {
                    -1.0f32
                } else {
                    root_uniform_f32(it.draw_key)
                },
            })
            .collect();
        let draw_keys: Vec<u64> = items.iter().map(|it| it.draw_key).collect();

        let (cg_slice, ce_slice) = match char_views.as_mut() {
            Some((cg, ce)) => (Some(cg.as_slice_mut()?), Some(ce.as_slice_mut()?)),
            None => (None, None),
        };

        crate::training::v8_pack::pack_static_v8_into(
            &v8_items,
            batch,
            backbone_cap,
            k_max,
            resolved_char_ids.as_deref(),
            Some(&draw_keys),
            out_cat_ids.as_slice_mut()?,
            out_num_ids.as_slice_mut()?,
            out_num_vals.as_slice_mut()?,
            out_owner_tags.as_slice_mut()?,
            out_owner_slots.as_slice_mut()?,
            out_owner_pos.as_slice_mut()?,
            out_summary_scene_kinds.as_slice_mut()?,
            out_visible.as_slice_mut()?,
            out_cu_seq.as_slice_mut()?,
            cg_slice,
            ce_slice,
            out_action_ops.as_slice_mut()?,
            out_action_groups.as_slice_mut()?,
            out_action_refs.as_slice_mut()?,
            out_action_scalars.as_slice_mut()?,
            out_decision_scene_kinds.as_slice_mut()?,
            out_summary_indices.as_slice_mut()?,
            out_draws.as_slice_mut()?,
        )
        .map_err(PyValueError::new_err)
    }

    /// Materialize per-item views for CPU / eager fallback.
    #[allow(clippy::type_complexity)]
    fn to_eager_inputs(
        &self,
    ) -> Vec<(
        usize,
        String,
        String,
        u64,
        u64,
        u64,
        bool,
        PyFrame,
        PySceneLayout,
        Option<PySettled>,
        usize,
    )> {
        self.inner
            .items
            .iter()
            .map(|it| {
                let py_frame = PyFrame::from_view(Arc::clone(&it.frame), &it.view);
                let py_layout = PySceneLayout {
                    inner: Arc::clone(&it.layout),
                    frame: Arc::clone(&it.frame),
                };
                let py_settled = it.settled.as_ref().map(|s| PySettled {
                    inner: Arc::clone(s),
                });
                (
                    it.slot,
                    it.run_id.clone(),
                    it.character.clone(),
                    it.policy_seed,
                    it.draw_key,
                    it.visible_key,
                    it.reset_flag,
                    py_frame,
                    py_layout,
                    py_settled,
                    it.prev_action_ordinal,
                )
            })
            .collect()
    }
}

#[pyclass(frozen, name = "PyCompletedSlot")]
pub struct PyCompletedSlot {
    inner: Mutex<Option<CompletedSlot>>,
}

#[pymethods]
impl PyCompletedSlot {
    #[getter]
    fn slot(&self) -> PyResult<usize> {
        Ok(self
            .inner
            .lock()
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("CompletedSlot already consumed"))?
            .slot)
    }

    #[getter]
    fn run_id(&self) -> PyResult<String> {
        Ok(self
            .inner
            .lock()
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("CompletedSlot already consumed"))?
            .run_id
            .clone())
    }

    #[getter]
    fn character(&self) -> PyResult<String> {
        Ok(self
            .inner
            .lock()
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("CompletedSlot already consumed"))?
            .character
            .clone())
    }

    #[getter]
    fn seed(&self) -> PyResult<String> {
        Ok(self
            .inner
            .lock()
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("CompletedSlot already consumed"))?
            .seed
            .clone())
    }

    #[getter]
    fn ascension(&self) -> PyResult<u8> {
        Ok(self
            .inner
            .lock()
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("CompletedSlot already consumed"))?
            .ascension)
    }

    #[getter]
    fn attempt(&self) -> PyResult<usize> {
        Ok(self
            .inner
            .lock()
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("CompletedSlot already consumed"))?
            .attempt)
    }

    #[getter]
    fn failure(&self) -> PyResult<Option<String>> {
        Ok(self
            .inner
            .lock()
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("CompletedSlot already consumed"))?
            .failure
            .clone())
    }

    #[getter]
    fn retry_reason(&self) -> PyResult<Option<String>> {
        Ok(self
            .inner
            .lock()
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("CompletedSlot already consumed"))?
            .retry_reason
            .clone())
    }

    #[getter]
    fn victory(&self) -> PyResult<Option<bool>> {
        Ok(self
            .inner
            .lock()
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("CompletedSlot already consumed"))?
            .victory)
    }

    #[getter]
    fn cleared_act3_first_boss(&self) -> PyResult<bool> {
        Ok(self
            .inner
            .lock()
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("CompletedSlot already consumed"))?
            .cleared_act3_first_boss)
    }

    #[getter]
    fn outcome_source(&self) -> PyResult<Option<String>> {
        Ok(self
            .inner
            .lock()
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("CompletedSlot already consumed"))?
            .outcome_source
            .map(str::to_string))
    }

    #[getter]
    fn floors(&self) -> PyResult<[u32; 3]> {
        Ok(self
            .inner
            .lock()
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("CompletedSlot already consumed"))?
            .floors)
    }

    #[getter]
    fn bosses(&self) -> PyResult<[u32; 3]> {
        Ok(self
            .inner
            .lock()
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("CompletedSlot already consumed"))?
            .bosses)
    }

    #[getter]
    fn substantive(&self) -> PyResult<usize> {
        Ok(self
            .inner
            .lock()
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("CompletedSlot already consumed"))?
            .substantive)
    }

    #[getter]
    fn native_steps(&self) -> PyResult<u64> {
        Ok(self
            .inner
            .lock()
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("CompletedSlot already consumed"))?
            .native_steps)
    }

    #[getter]
    fn native_forced_steps(&self) -> PyResult<u64> {
        Ok(self
            .inner
            .lock()
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("CompletedSlot already consumed"))?
            .native_forced_steps)
    }

    #[getter]
    fn wall_ms(&self) -> PyResult<f64> {
        Ok(self
            .inner
            .lock()
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("CompletedSlot already consumed"))?
            .wall_ms)
    }

    #[getter]
    fn fork_metadata(&self) -> PyResult<Option<(String, usize, f64)>> {
        Ok(self
            .inner
            .lock()
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("CompletedSlot already consumed"))?
            .fork_metadata
            .clone())
    }

    #[getter]
    fn terminal_hp_fraction(&self) -> PyResult<Option<f32>> {
        Ok(self
            .inner
            .lock()
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("CompletedSlot already consumed"))?
            .terminal_hp_fraction)
    }

    #[getter]
    fn trajectory(&self) -> PyResult<Option<PyTrajectory>> {
        Ok(self
            .inner
            .lock()
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("CompletedSlot already consumed"))?
            .trajectory
            .as_ref()
            .map(|t| PyTrajectory {
                inner: Arc::clone(t),
            }))
    }

    #[getter]
    fn step_count(&self) -> PyResult<usize> {
        Ok(self
            .inner
            .lock()
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("CompletedSlot already consumed"))?
            .steps
            .len())
    }

    #[getter]
    #[allow(clippy::type_complexity)]
    fn suffix_credit_deltas<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Option<(Py<PyAny>, Py<PyAny>, Py<PyAny>, Py<PyAny>)>> {
        let guard = self.inner.lock();
        let slot = guard
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("CompletedSlot already consumed"))?;
        let Some(rows) = slot.suffix_credit_deltas.as_ref() else {
            return Ok(None);
        };
        let n = rows.len();
        let mut floor_delta = Vec::with_capacity(n);
        let mut act1_boss_delta = Vec::with_capacity(n);
        let mut act2_boss_delta = Vec::with_capacity(n);
        let mut act3_first_boss_delta = Vec::with_capacity(n);
        for &[f, b1, b2, b3] in rows {
            floor_delta.push(f);
            act1_boss_delta.push(b1);
            act2_boss_delta.push(b2);
            act3_first_boss_delta.push(b3);
        }
        Ok(Some((
            floor_delta.into_pyarray(py).into_any().unbind(),
            act1_boss_delta.into_pyarray(py).into_any().unbind(),
            act2_boss_delta.into_pyarray(py).into_any().unbind(),
            act3_first_boss_delta.into_pyarray(py).into_any().unbind(),
        )))
    }

    /// Materialize the episode's settled steps ONCE at episode end.
    /// `before_frame` and `before_layout` are `Some(...)` ONLY for `idx == 0` (`None` for `idx > 0`);
    /// redundant `after_layout` is omitted (non-terminal `after_layout` lives on `settled`).
    #[allow(clippy::type_complexity)]
    fn materialize_steps(
        &self,
    ) -> PyResult<
        Vec<(
            Option<PyFrame>,
            PyFrame,
            Option<PySceneLayout>,
            Option<PySettled>,
            usize,
            f64,
            u64,
            (bool, u32),
        )>,
    > {
        let mut guard = self.inner.lock();
        let slot = guard
            .as_mut()
            .ok_or_else(|| PyRuntimeError::new_err("CompletedSlot already consumed"))?;
        let steps = std::mem::take(&mut slot.steps);
        Ok(steps
            .into_iter()
            .enumerate()
            .map(|(idx, rec)| {
                let (before_frame, before_layout) = if idx == 0 {
                    let bf = rec
                        .before_frame
                        .as_ref()
                        .map(|(f, v)| PyFrame::from_view(Arc::clone(f), v));
                    let bl = match (rec.before_frame, rec.before_layout) {
                        (Some((f, _)), Some(layout)) => Some(PySceneLayout {
                            inner: layout,
                            frame: f,
                        }),
                        _ => None,
                    };
                    (bf, bl)
                } else {
                    (None, None)
                };
                let after_frame = PyFrame::from_view(rec.after_frame, &rec.after_view);
                let settled = rec.settled.map(|s| PySettled { inner: s });
                (
                    before_frame,
                    after_frame,
                    before_layout,
                    settled,
                    rec.action_ordinal,
                    rec.logp,
                    rec.visible_key,
                    (rec.in_combat, rec.battle_before),
                )
            })
            .collect())
    }
}
