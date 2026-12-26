//! Free-threaded Python 3.14t extension module backed by PyO3 0.30 + rust-numpy 0.30.
//!
//! All PyO3 bindings are isolated behind `#[cfg(feature = "python")]` so pure Rust
//! `cargo test` has zero `libpython` dependency, while `_spire_native.so` declares
//! `gil_used = false` for free-threaded CPython 3.14t.

use crate::training::{
    batch::{pack_csr_u32, relocate_spans, Part, Span},
    catalog_json,
    frame::Frame,
    inspect_entity, install,
    ready::Ready,
    rollout::{
        root_uniform_f32, BatchedStart, CompletedSlot, Config as RolloutConfig, NativeActorBatch,
        Rollout, Sample as RolloutSample,
    },
    routes::{
        build_routes, select_rows_raw, ActionRoutesData, OperandColumns, Symbols as RouteSymbols,
    },
    rows::Rows,
    scene::{CompiledEncoding, CompiledLayout, Layout},
    schema::{build_default_vocabulary, schema_metadata_json, sha256_hex},
    session::{Published, View as FrameView},
    settle::{settle_native_step, SettledNative},
    slab::{pack_slab, pack_slab_csr, Column as SlabColumn},
    static_pack::{
        pack_dynamic_scene as rust_pack_dynamic_scene,
        pack_static_actions_direct_into as rust_pack_static_actions_direct_into,
        pack_static_entities_and_gathers_into as rust_pack_static_entities_and_gathers_into,
        pack_static_scene_into as rust_pack_static_scene_into,
        plan_critic_anchors_indices as rust_plan_critic_anchors_indices,
        plan_successor_gather_vec as rust_plan_successor_gather_vec,
        scene_capacity as rust_scene_capacity, scene_gather_vec as rust_scene_gather_vec,
        critic_hidden_map_count, CriticAnchorEntry, DirectActionItem, CRITIC_KIND_MOVES,
        CRITIC_KIND_ROOMS, STATIC_SCENE_BUCKETS,
    },
    trajectory::Trajectory,
    Vocabulary,
};
use numpy::npyffi::{get_type_object, npy_intp, NpyTypes, PyArrayObject, PyArray_Descr, PY_ARRAY_API};
use numpy::{Element, IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadwriteArray1};
use parking_lot::Mutex;
use pyo3::exceptions::{PyIndexError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use std::ffi::CString;
use std::sync::Arc;
use std::time::Duration;

const CRITIC_KIND_NORMAL: u32 = 1;
const CRITIC_KIND_ELITE: u32 = 2;
const CRITIC_KIND_EMPTY_DRAW: u32 = 5;

/// Construct a zero-copy read-only 1D NumPy view over `count` elements of type `T`
/// starting at `address`, anchored to `owner` via `PyArray_SetBaseObject`.
fn borrow_1d_typed<'py, T: Element>(
    py: Python<'py>,
    owner: &Bound<'py, PyAny>,
    address: usize,
    count: usize,
) -> PyResult<Bound<'py, PyAny>> {
    if count > 0 && address == 0 {
        return Err(PyValueError::new_err("Null native column pointer"));
    }
    let dim = npy_intp::try_from(count)
        .map_err(|_| PyValueError::new_err("Native column length exceeds npy_intp"))?;
    let mut dims: [npy_intp; 1] = [dim];
    let data_ptr = if count == 0 {
        std::ptr::NonNull::<T>::dangling().as_ptr() as *mut std::ffi::c_void
    } else {
        address as *mut std::ffi::c_void
    };
    let descr = T::get_dtype(py).into_ptr() as *mut PyArray_Descr;
    unsafe {
        let subtype = get_type_object(py, NpyTypes::PyArray_Type);
        let raw = PY_ARRAY_API.PyArray_NewFromDescr(
            py,
            subtype,
            descr,
            1,
            dims.as_mut_ptr(),
            std::ptr::null_mut(),
            data_ptr,
            0,
            std::ptr::null_mut(),
        );
        if raw.is_null() {
            return Err(PyErr::fetch(py));
        }
        let arr_obj = raw as *mut PyArrayObject;
        if PY_ARRAY_API.PyArray_SetBaseObject(py, arr_obj, owner.clone().into_ptr()) != 0 {
            pyo3::ffi::Py_DECREF(raw);
            return Err(PyErr::fetch(py));
        }
        Ok(Bound::from_owned_ptr(py, raw))
    }
}

#[allow(clippy::type_complexity)]
type DecodedSettled<'py> = (
    PySceneLayout,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Option<(PySceneEncoding, Option<(Bound<'py, PyAny>, usize)>)>,
    (u32, u32, u32, u32),
);

#[pyclass(frozen, name = "PyActionRoutes")]
pub struct PyActionRoutes {
    pub(crate) inner: Arc<ActionRoutesData>,
}

#[pymethods]
impl PyActionRoutes {
    #[new]
    #[allow(clippy::type_complexity)]
    fn new(
        operations: Vec<i32>,
        row: (Vec<i32>, Vec<i32>, Vec<i32>),
        preview: (Vec<i32>, Vec<i32>, Vec<i32>),
        scalar: (Vec<i32>, Vec<i32>, Vec<i32>),
        position: (Vec<i32>, Vec<i32>, Vec<i32>),
    ) -> PyResult<Self> {
        let make_group = |(owners, roles, values): (Vec<i32>, Vec<i32>, Vec<i32>)| {
            if owners.len() != roles.len() || owners.len() != values.len() {
                return Err(PyValueError::new_err(
                    "Mismatched action operand column lengths",
                ));
            }
            Ok(OperandColumns {
                owners,
                roles,
                values,
            })
        };
        let groups = [
            make_group(row)?,
            make_group(preview)?,
            make_group(scalar)?,
            make_group(position)?,
        ];
        Ok(Self {
            inner: Arc::new(ActionRoutesData { operations, groups }),
        })
    }

    #[getter]
    fn operations<'py>(slf: &Bound<'py, Self>, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let s = &slf.borrow().inner.operations;
        borrow_1d_typed::<i32>(py, slf.as_any(), s.as_ptr() as usize, s.len())
    }

    #[allow(clippy::type_complexity)]
    fn group<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
        kind: usize,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>)> {
        let this = slf.borrow();
        let g = this
            .inner
            .groups
            .get(kind)
            .ok_or_else(|| PyValueError::new_err("Invalid action kind"))?;
        let owner = slf.as_any();
        Ok((
            borrow_1d_typed::<i32>(py, owner, g.owners.as_ptr() as usize, g.owners.len())?,
            borrow_1d_typed::<i32>(py, owner, g.roles.as_ptr() as usize, g.roles.len())?,
            borrow_1d_typed::<i32>(py, owner, g.values.as_ptr() as usize, g.values.len())?,
        ))
    }
}

// ============================================================================
// Core #[pyclass(frozen)] objects
// ============================================================================

#[pyclass(frozen, name = "PyVocabulary")]
pub struct PyVocabulary {
    inner: Arc<Vocabulary>,
    #[pyo3(get)]
    vocabulary_id: String,
    #[pyo3(get)]
    table_size: usize,
    #[pyo3(get)]
    definitions: Vec<String>,
    #[pyo3(get)]
    moves: Vec<String>,
    #[pyo3(get)]
    metadata_json: String,
}

#[pymethods]
impl PyVocabulary {
    #[staticmethod]
    fn install(payload: &str) -> PyResult<Self> {
        let vocab = install(payload.as_bytes()).map_err(PyValueError::new_err)?;
        let table_size = vocab.ids.len() + 1;
        let mut definitions: Vec<String> = vocab
            .ids
            .keys()
            .filter_map(|k| k.strip_prefix("def:").map(String::from))
            .collect();
        definitions.sort();
        let mut moves: Vec<(u32, String)> = vocab
            .moves
            .iter()
            .map(|(k, &v)| (v, k.clone()))
            .collect();
        moves.sort_by_key(|(idx, _)| *idx);
        let moves = moves.into_iter().map(|(_, k)| k).collect();
        Ok(Self {
            inner: Arc::new(vocab),
            vocabulary_id: sha256_hex(payload.as_bytes()),
            table_size,
            definitions,
            moves,
            metadata_json: payload.to_string(),
        })
    }

    #[staticmethod]
    #[pyo3(signature = (fork_dir, mechanisms_path=None, overrides_json=None))]
    fn install_default(
        fork_dir: &str,
        mechanisms_path: Option<&str>,
        overrides_json: Option<&str>,
    ) -> PyResult<Self> {
        let mech_bytes = match mechanisms_path {
            Some(path) => Some(
                std::fs::read(path)
                    .map_err(|e| PyValueError::new_err(format!("Failed to read {path}: {e}")))?,
            ),
            None => None,
        };
        let (vocab, summary) = build_default_vocabulary(
            std::path::Path::new(fork_dir),
            mech_bytes.as_deref(),
            overrides_json.map(str::as_bytes),
        )
        .map_err(PyValueError::new_err)?;
        Ok(Self {
            inner: Arc::new(vocab),
            vocabulary_id: summary.vocabulary_id,
            table_size: summary.table_size,
            definitions: summary.definitions,
            moves: summary.moves,
            metadata_json: summary.metadata_json,
        })
    }

    fn inspect(&self, entity_json: &str) -> PyResult<String> {
        inspect_entity(&self.inner, entity_json.as_bytes()).map_err(PyValueError::new_err)
    }
}

#[pyfunction]
fn schema_metadata() -> &'static str {
    schema_metadata_json()
}

#[pyfunction]
fn crystal_sphere_pick(
    hidden_cells: Vec<(i32, i32)>,
    shown_cells: Vec<(i32, i32, String)>,
    remaining: u32,
    total: u32,
) -> PyResult<Option<(i32, i32)>> {
    use sts2_content::events::crystal_sphere_digger::{pick, ItemClass, SphereView};

    if remaining > total {
        return Err(PyValueError::new_err(format!(
            "remaining ({remaining}) exceeds total ({total})"
        )));
    }
    let mut hidden: u128 = 0;
    for (x, y) in hidden_cells {
        if !(0..11).contains(&x) || !(0..11).contains(&y) {
            return Err(PyValueError::new_err(format!(
                "hidden cell ({x}, {y}) out of 0..11 range"
            )));
        }
        hidden |= 1u128 << (x * 11 + y);
    }
    let mut shown = Vec::with_capacity(shown_cells.len());
    for (x, y, class) in shown_cells {
        if !(0..11).contains(&x) || !(0..11).contains(&y) {
            return Err(PyValueError::new_err(format!(
                "shown cell ({x}, {y}) out of 0..11 range"
            )));
        }
        let item = match class.as_str() {
            "Relic" | "CrystalSphereRelic" => ItemClass::Relic,
            "Potion" | "CrystalSpherePotion" => ItemClass::Potion,
            "Card" | "CrystalSphereCardReward" => ItemClass::Card,
            "Curse" | "CrystalSphereCurse" => ItemClass::Curse,
            "Gold" | "CrystalSphereGold" => ItemClass::Gold,
            other => {
                return Err(PyValueError::new_err(format!(
                    "Unknown crystal sphere item class: {other:?}"
                )));
            }
        };
        shown.push(((x, y), item));
    }
    let view = SphereView {
        hidden,
        shown,
        remaining,
        total,
    };
    Ok(pick(&view))
}

#[pyclass(frozen, name = "PyFrame")]
pub struct PyFrame {
    pub(crate) inner: Arc<Published>,
    #[pyo3(get)]
    pub(crate) act: u32,
    #[pyo3(get)]
    pub(crate) floor: u32,
    #[pyo3(get)]
    pub(crate) outcome: u32,
    #[pyo3(get)]
    pub(crate) in_combat: u32,
    #[pyo3(get)]
    pub(crate) advance_ns: u64,
    #[pyo3(get)]
    pub(crate) encode_ns: u64,
    #[pyo3(get)]
    pub(crate) native_steps: u64,
    #[pyo3(get)]
    pub(crate) forced_steps: u64,
    #[pyo3(get)]
    pub(crate) floors: [u32; 3],
    #[pyo3(get)]
    pub(crate) bosses: [u32; 3],
    #[pyo3(get)]
    pub(crate) battles: u32,
    #[pyo3(get)]
    pub(crate) player_hp_fraction: f32,
}

impl PyFrame {
    fn from_view(inner: Arc<Published>, view: &FrameView) -> Self {
        Self {
            inner,
            act: view.act,
            floor: view.floor,
            outcome: view.outcome,
            in_combat: view.in_combat,
            advance_ns: view.advance_ns,
            encode_ns: view.encode_ns,
            native_steps: view.native_steps,
            forced_steps: view.forced_steps,
            floors: view.floors,
            bosses: view.bosses,
            battles: view.battles,
            player_hp_fraction: view.player_hp_fraction,
        }
    }
}

#[pymethods]
impl PyFrame {
    #[getter]
    fn nbytes(&self) -> usize {
        use std::mem::size_of_val;
        let f = &self.inner.frame;
        size_of_val(f.rows.offsets.as_slice())
            + size_of_val(f.rows.indices.as_slice())
            + size_of_val(f.rows.weights.as_slice())
            + size_of_val(f.sections.as_slice())
            + size_of_val(f.edges.as_slice())
            + size_of_val(f.operations.as_slice())
            + size_of_val(f.operands.as_slice())
            + size_of_val(f.critic.as_slice())
            + size_of_val(self.inner.pairs.as_slice())
            + size_of_val(self.inner.removed.as_slice())
    }

    #[getter]
    fn row_count(&self) -> usize {
        self.inner.frame.rows.offsets.len().saturating_sub(1)
    }

    #[getter]
    fn edge_count(&self) -> usize {
        self.inner.frame.edges.len()
    }

    #[getter]
    fn operation_count(&self) -> usize {
        self.inner.frame.operations.len()
    }

    #[getter]
    fn has_critic(&self) -> bool {
        !self.inner.frame.critic.is_empty()
    }

    fn column<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
        index: usize,
    ) -> PyResult<Bound<'py, PyAny>> {
        let this = slf.borrow();
        let owner = slf.as_any();
        let f = &this.inner.frame;
        match index {
            0 => borrow_1d_typed::<u32>(
                py,
                owner,
                f.rows.offsets.as_ptr() as usize,
                f.rows.offsets.len(),
            ),
            1 => borrow_1d_typed::<u32>(
                py,
                owner,
                f.rows.indices.as_ptr() as usize,
                f.rows.indices.len(),
            ),
            2 => borrow_1d_typed::<f32>(
                py,
                owner,
                f.rows.weights.as_ptr() as usize,
                f.rows.weights.len(),
            ),
            3 => borrow_1d_typed::<u32>(
                py,
                owner,
                f.sections.as_ptr() as usize,
                f.sections.len() * 2,
            ),
            4 => borrow_1d_typed::<i32>(
                py,
                owner,
                f.edges.as_ptr() as usize,
                f.edges.len() * 4,
            ),
            5 => borrow_1d_typed::<u32>(
                py,
                owner,
                f.operations.as_ptr() as usize,
                f.operations.len(),
            ),
            6 => borrow_1d_typed::<i32>(
                py,
                owner,
                f.operands.as_ptr() as usize,
                f.operands.len() * 4,
            ),
            7 => borrow_1d_typed::<u32>(
                py,
                owner,
                f.critic.as_ptr() as usize,
                f.critic.len() * 3,
            ),
            8 => borrow_1d_typed::<u32>(
                py,
                owner,
                this.inner.pairs.as_ptr() as usize,
                this.inner.pairs.len() * 2,
            ),
            9 => borrow_1d_typed::<u32>(
                py,
                owner,
                this.inner.removed.as_ptr() as usize,
                this.inner.removed.len(),
            ),
            _ => Err(PyValueError::new_err("Column index out of range")),
        }
    }

    fn sections_raw(&self) -> Vec<(u32, u32)> {
        self.inner
            .frame
            .sections
            .iter()
            .map(|&[k, n]| (k, n))
            .collect()
    }

    fn action_record(&self, index: usize) -> PyResult<(u32, Vec<(i32, i32, i32)>)> {
        let op = *self
            .inner
            .frame
            .operations
            .get(index)
            .ok_or_else(|| PyValueError::new_err("Action index out of range"))?;
        let target = index as i32;
        let ops = &self.inner.frame.operands;
        let lo = ops.partition_point(|row| row[0] < target);
        let operands = ops[lo..]
            .iter()
            .take_while(|row| row[0] == target)
            .map(|row| (row[1], row[2], row[3]))
            .collect();
        Ok((op, operands))
    }

    fn decode_critic(&self) -> (usize, usize, usize, usize, usize, bool) {
        let critic = &self.inner.frame.critic;
        if critic.is_empty() {
            return (0, 0, 0, 0, 0, false);
        }
        let b1 = critic.partition_point(|r| r[0] < CRITIC_KIND_NORMAL);
        let b2 = b1 + critic[b1..].partition_point(|r| r[0] < CRITIC_KIND_ELITE);
        let b3 = b2 + critic[b2..].partition_point(|r| r[0] < CRITIC_KIND_MOVES);
        let b4 = b3 + critic[b3..].partition_point(|r| r[0] < CRITIC_KIND_ROOMS);
        let b5 = b4 + critic[b4..].partition_point(|r| r[0] < CRITIC_KIND_EMPTY_DRAW);
        let known_draw = b1 > 0 || (b5 < critic.len() && critic[b5][0] == CRITIC_KIND_EMPTY_DRAW);
        (b1, b2, b3, b4, b5, known_draw)
    }

    fn scene(&self, depth: usize) -> PyResult<PySceneLayout> {
        let compiled = CompiledLayout::root(&self.inner.frame, &self.inner.scene_policy, depth)
            .map_err(PyValueError::new_err)?
            .publish(&self.inner)
            .ok_or_else(|| PyValueError::new_err("Native frame budget exceeded by scene allocation"))?;
        Ok(PySceneLayout {
            inner: compiled,
            frame: Arc::clone(&self.inner),
        })
    }

    fn action_routes(
        &self,
        travel: u32,
        row_role: i32,
        col_role: i32,
        ordinal: i64,
    ) -> PyResult<PyActionRoutes> {
        let symbols = RouteSymbols {
            travel,
            row: row_role,
            col: col_role,
        };
        match build_routes(
            &self.inner.frame,
            None,
            &symbols,
            usize::try_from(ordinal).ok(),
        ) {
            Some(data) => Ok(PyActionRoutes {
                inner: Arc::new(data),
            }),
            None => Err(PyValueError::new_err("Invalid native action routes")),
        }
    }

    fn select_rows<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
        rows: PyReadonlyArray1<'py, i32>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let selected = rows.as_slice()?;
        let (ptr, len) = select_rows_raw(&slf.borrow().inner, selected)
            .ok_or_else(|| PyValueError::new_err("Invalid native selected rows"))?;
        borrow_1d_typed::<u32>(py, slf.as_any(), ptr, len)
    }

    fn settle_step<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
        after: &Bound<'py, PyFrame>,
        scene: &PySceneLayout,
        depth: usize,
        command_ordinal: usize,
    ) -> PyResult<DecodedSettled<'py>> {
        let before_arc = Arc::clone(&slf.borrow().inner);
        let after_arc = Arc::clone(&after.borrow().inner);
        let layout_arc = Arc::clone(&scene.inner);
        let settled = py.detach(move || unsafe {
            settle_native_step(
                &before_arc,
                &after_arc,
                &layout_arc.layout,
                depth,
                command_ordinal,
                true,
            )
        });
        let s = settled.map_err(PyValueError::new_err)?;
        decode_settled_native(py, slf, after, &s)
    }
}

#[pyclass(frozen, name = "PySceneEncoding")]
pub struct PySceneEncoding {
    pub(crate) inner: Arc<CompiledEncoding>,
    _frame: Arc<Published>,
}

#[pymethods]
impl PySceneEncoding {
    #[getter]
    fn row_count(&self) -> usize {
        self.inner.row_count
    }

    #[getter]
    fn fold_count(&self) -> usize {
        self.inner.graph.fold_src.len()
    }

    #[getter]
    fn tag_count(&self) -> usize {
        self.inner.graph.tag_rows.len()
    }

    #[getter]
    fn cold_count(&self) -> usize {
        self.inner.graph.cold_piles.len()
    }

    #[getter]
    fn max_tag(&self) -> i32 {
        self.inner.graph.max_tag
    }

    #[getter]
    fn inputs<'py>(slf: &Bound<'py, Self>, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        let this = slf.borrow();
        match &this.inner.inputs {
            Some(v) => Ok(Some(borrow_1d_typed::<i32>(
                py,
                slf.as_any(),
                v.as_ptr() as usize,
                v.len(),
            )?)),
            None => Ok(None),
        }
    }

    #[getter]
    fn outputs<'py>(slf: &Bound<'py, Self>, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        let this = slf.borrow();
        match &this.inner.outputs {
            Some(v) => Ok(Some(borrow_1d_typed::<i32>(
                py,
                slf.as_any(),
                v.as_ptr() as usize,
                v.len(),
            )?)),
            None => Ok(None),
        }
    }

    #[allow(clippy::type_complexity)]
    fn fold_columns<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
    ) -> PyResult<
        Option<(
            Bound<'py, PyAny>,
            Bound<'py, PyAny>,
            Bound<'py, PyAny>,
            Bound<'py, PyAny>,
            Bound<'py, PyAny>,
            Bound<'py, PyAny>,
        )>,
    > {
        let this = slf.borrow();
        let g = &this.inner.graph;
        if g.fold_src.is_empty() {
            return Ok(None);
        }
        let owner = slf.as_any();
        Ok(Some((
            borrow_1d_typed::<i32>(py, owner, g.fold_src.as_ptr() as usize, g.fold_src.len())?,
            borrow_1d_typed::<i32>(py, owner, g.fold_dst.as_ptr() as usize, g.fold_dst.len())?,
            borrow_1d_typed::<i32>(py, owner, g.fold_kind.as_ptr() as usize, g.fold_kind.len())?,
            borrow_1d_typed::<i32>(py, owner, g.fold_pos.as_ptr() as usize, g.fold_pos.len())?,
            borrow_1d_typed::<i32>(py, owner, g.fold_type.as_ptr() as usize, g.fold_type.len())?,
            borrow_1d_typed::<f32>(py, owner, g.fold_mod.as_ptr() as usize, g.fold_mod.len())?,
        )))
    }

    #[allow(clippy::type_complexity)]
    fn tag_columns<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
    ) -> PyResult<
        Option<(
            Bound<'py, PyAny>,
            Bound<'py, PyAny>,
            Bound<'py, PyAny>,
            Bound<'py, PyAny>,
            Bound<'py, PyAny>,
        )>,
    > {
        let this = slf.borrow();
        let g = &this.inner.graph;
        if g.tag_rows.is_empty() {
            return Ok(None);
        }
        let owner = slf.as_any();
        Ok(Some((
            borrow_1d_typed::<i32>(py, owner, g.tag_rows.as_ptr() as usize, g.tag_rows.len())?,
            borrow_1d_typed::<i32>(py, owner, g.tag_values.as_ptr() as usize, g.tag_values.len())?,
            borrow_1d_typed::<i32>(py, owner, g.tag_slots.as_ptr() as usize, g.tag_slots.len())?,
            borrow_1d_typed::<i32>(py, owner, g.tag_pos.as_ptr() as usize, g.tag_pos.len())?,
            borrow_1d_typed::<f32>(py, owner, g.tag_mod.as_ptr() as usize, g.tag_mod.len())?,
        )))
    }

    #[allow(clippy::type_complexity)]
    fn cold_columns<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
    ) -> PyResult<Option<(Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>)>> {
        let this = slf.borrow();
        let g = &this.inner.graph;
        if g.cold_piles.is_empty() {
            return Ok(None);
        }
        let owner = slf.as_any();
        Ok(Some((
            borrow_1d_typed::<i32>(py, owner, g.cold_piles.as_ptr() as usize, g.cold_piles.len())?,
            borrow_1d_typed::<i32>(py, owner, g.cold_lens.as_ptr() as usize, g.cold_lens.len())?,
            borrow_1d_typed::<i32>(
                py,
                owner,
                g.cold_members.as_ptr() as usize,
                g.cold_members.len(),
            )?,
        )))
    }
}

#[pyclass(frozen, name = "PySceneLayout")]
pub struct PySceneLayout {
    pub(crate) inner: Arc<CompiledLayout>,
    frame: Arc<Published>,
}

impl PySceneLayout {
    pub(crate) fn layout_ref(&self) -> &Layout {
        &self.inner.layout
    }
}

#[pymethods]
impl PySceneLayout {
    #[getter]
    fn row_count(&self) -> usize {
        self.inner.layout.positions.len()
    }

    #[getter]
    fn critic_hidden_map_count(&self) -> usize {
        critic_hidden_map_count(
            &self.frame.frame,
            self.layout_ref(),
            self.frame.scene_policy.map_nodes_section,
        )
    }

    #[getter]
    fn cold_count(&self) -> usize {
        self.inner.layout_graph.cold_piles.len()
    }

    #[getter]
    fn retained<'py>(slf: &Bound<'py, Self>, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        let this = slf.borrow();
        match &this.inner.layout.retained {
            Some(v) => Ok(Some(borrow_1d_typed::<i32>(
                py,
                slf.as_any(),
                v.as_ptr() as usize,
                v.len(),
            )?)),
            None => Ok(None),
        }
    }

    #[getter]
    fn positions<'py>(slf: &Bound<'py, Self>, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let this = slf.borrow();
        let v = &this.inner.layout.positions;
        borrow_1d_typed::<i32>(py, slf.as_any(), v.as_ptr() as usize, v.len())
    }

    #[getter]
    fn actions<'py>(slf: &Bound<'py, Self>, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let this = slf.borrow();
        let v = &this.inner.layout.actions;
        borrow_1d_typed::<i32>(py, slf.as_any(), v.as_ptr() as usize, v.len())
    }

    #[getter]
    fn actor(&self) -> PySceneEncoding {
        PySceneEncoding {
            inner: Arc::clone(&self.inner.actor),
            _frame: Arc::clone(&self.frame),
        }
    }

    #[getter]
    fn routes(&self) -> Option<PyActionRoutes> {
        self.inner.routes.as_ref().map(|r| PyActionRoutes {
            inner: Arc::clone(r),
        })
    }

    #[getter]
    fn csr<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
    ) -> PyResult<Option<(Bound<'py, PyAny>, usize)>> {
        let this = slf.borrow();
        match &this.inner.csr {
            Some(v) => Ok(Some((
                borrow_1d_typed::<u32>(py, slf.as_any(), v.as_ptr() as usize, v.len())?,
                this.inner.actor.row_count,
            ))),
            None => Ok(None),
        }
    }

    fn encode(&self, rows: Option<Vec<i64>>) -> PyResult<PySceneEncoding> {
        let encoded = self
            .inner
            .encode(rows.as_deref())
            .map_err(PyValueError::new_err)?;
        Ok(PySceneEncoding {
            inner: encoded,
            _frame: Arc::clone(&self.frame),
        })
    }

    #[allow(clippy::type_complexity)]
    fn fold_columns<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
    ) -> PyResult<
        Option<(
            Bound<'py, PyAny>,
            Bound<'py, PyAny>,
            Bound<'py, PyAny>,
            Bound<'py, PyAny>,
        )>,
    > {
        let this = slf.borrow();
        let g = &this.inner.layout_graph;
        if g.fold_src.is_empty() {
            return Ok(None);
        }
        let owner = slf.as_any();
        Ok(Some((
            borrow_1d_typed::<i32>(py, owner, g.fold_src.as_ptr() as usize, g.fold_src.len())?,
            borrow_1d_typed::<i32>(py, owner, g.fold_dst.as_ptr() as usize, g.fold_dst.len())?,
            borrow_1d_typed::<i32>(py, owner, g.fold_kind.as_ptr() as usize, g.fold_kind.len())?,
            borrow_1d_typed::<i32>(py, owner, g.fold_pos.as_ptr() as usize, g.fold_pos.len())?,
        )))
    }

    #[allow(clippy::type_complexity)]
    fn tag_columns<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
    ) -> PyResult<
        Option<(
            Bound<'py, PyAny>,
            Bound<'py, PyAny>,
            Bound<'py, PyAny>,
            Bound<'py, PyAny>,
        )>,
    > {
        let this = slf.borrow();
        let g = &this.inner.layout_graph;
        if g.tag_rows.is_empty() {
            return Ok(None);
        }
        let owner = slf.as_any();
        Ok(Some((
            borrow_1d_typed::<i32>(py, owner, g.tag_rows.as_ptr() as usize, g.tag_rows.len())?,
            borrow_1d_typed::<i32>(py, owner, g.tag_values.as_ptr() as usize, g.tag_values.len())?,
            borrow_1d_typed::<i32>(py, owner, g.tag_slots.as_ptr() as usize, g.tag_slots.len())?,
            borrow_1d_typed::<i32>(py, owner, g.tag_pos.as_ptr() as usize, g.tag_pos.len())?,
        )))
    }

    #[allow(clippy::type_complexity)]
    fn cold_columns<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
    ) -> PyResult<Option<(Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>)>> {
        let this = slf.borrow();
        let g = &this.inner.layout_graph;
        if g.cold_piles.is_empty() {
            return Ok(None);
        }
        let owner = slf.as_any();
        Ok(Some((
            borrow_1d_typed::<i32>(py, owner, g.cold_piles.as_ptr() as usize, g.cold_piles.len())?,
            borrow_1d_typed::<i32>(py, owner, g.cold_lens.as_ptr() as usize, g.cold_lens.len())?,
            borrow_1d_typed::<i32>(
                py,
                owner,
                g.cold_members.as_ptr() as usize,
                g.cold_members.len(),
            )?,
        )))
    }
}

#[pyclass(frozen, name = "PySettled")]
pub struct PySettled {
    inner: Arc<SettledNative>,
}

#[pymethods]
impl PySettled {
    fn decode<'py>(
        &self,
        py: Python<'py>,
        before: &Bound<'py, PyFrame>,
        after: &Bound<'py, PyFrame>,
    ) -> PyResult<DecodedSettled<'py>> {
        decode_settled_native(py, before, after, &self.inner)
    }
}

fn decode_settled_native<'py>(
    py: Python<'py>,
    _before: &Bound<'py, PyFrame>,
    after: &Bound<'py, PyFrame>,
    s: &SettledNative,
) -> PyResult<DecodedSettled<'py>> {
    let after_owner = after.as_any();
    let after_frame = Arc::clone(&after.borrow().inner);
    let after_scene = PySceneLayout {
        inner: Arc::clone(&s.after_layout),
        frame: Arc::clone(&after_frame),
    };

    let target_out = if let Some(target_enc) = &s.target_encoding {
        let py_enc = PySceneEncoding {
            inner: Arc::clone(target_enc),
            _frame: after_frame,
        };
        let target_csr = if s.target_csr_full {
            None
        } else {
            Some((
                borrow_1d_typed::<u32>(py, after_owner, s.target_csr_ptr, s.target_csr_len)?,
                s.target_csr_count,
            ))
        };
        Some((py_enc, target_csr))
    } else {
        None
    };

    let p = s.planning;
    Ok((
        after_scene,
        s.visible_before_rows.clone().into_pyarray(py),
        s.visible_target_rows.clone().into_pyarray(py),
        s.visible_removed_rows.clone().into_pyarray(py),
        target_out,
        (
            p.public_rows,
            p.roots,
            p.successor_suffix_rows,
            p.successor_readout_rows,
        ),
    ))
}

#[pyclass(frozen, name = "PyTrajectory")]
pub struct PyTrajectory {
    inner: Arc<Trajectory>,
}

#[pymethods]
impl PyTrajectory {
    fn logps(&self, ordinals: Vec<i32>) -> PyResult<Vec<f64>> {
        self.inner
            .logps(&ordinals)
            .ok_or_else(|| PyValueError::new_err("Training positions disagree with executed native path"))
    }
}

#[allow(clippy::type_complexity)]
type TakeItem = (
    usize,
    usize,
    usize,
    Option<PyFrame>,
    Option<PyTrajectory>,
    Option<String>,
    Option<String>,
    Option<PySceneLayout>,
    Option<PySettled>,
);

#[pyclass(frozen, name = "PyRollout")]
pub struct PyRollout {
    inner: Rollout,
}

#[pymethods]
impl PyRollout {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        vocab: &PyVocabulary,
        starts: Vec<(String, String, u8)>,
        workers: usize,
        capacity: usize,
        budget: usize,
        timeout_ms: u64,
        max_steps: usize,
        retries: usize,
        privileged: bool,
        scene_depth: usize,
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
        let inner = Rollout::new(Arc::clone(&vocab.inner), &starts, cfg)
            .map_err(PyRuntimeError::new_err)?;
        Ok(Self { inner })
    }

    fn take(
        &self,
        py: Python<'_>,
        width: usize,
        wait_us: u64,
        wait_for_first: bool,
    ) -> PyResult<Vec<TakeItem>> {
        let outputs = py
            .detach(|| {
                self.inner
                    .take_outputs(width, Duration::from_micros(wait_us), wait_for_first)
            })
            .map_err(PyRuntimeError::new_err)?;
        let mut items = Vec::with_capacity(outputs.len());
        for out in outputs {
            let opening = out.opening.and_then(|compiled| {
                out.frame.as_ref().map(|(arc, _)| PySceneLayout {
                    inner: compiled,
                    frame: Arc::clone(arc),
                })
            });
            let py_frame = out.frame.map(|(arc, view)| PyFrame::from_view(arc, &view));
            let trajectory = out.trajectory.map(|inner| PyTrajectory { inner });
            let settled = out.settled.map(|boxed| PySettled {
                inner: Arc::new(*boxed),
            });
            items.push((
                out.slot,
                out.attempt,
                out.position,
                py_frame,
                trajectory,
                out.failure,
                out.retry_reason,
                opening,
                settled,
            ));
        }
        Ok(items)
    }

    #[allow(clippy::type_complexity)]
    fn submit(
        &self,
        samples: Vec<(usize, Option<PyRef<'_, PyFrame>>, usize, f64, Option<String>)>,
    ) -> PyResult<()> {
        let mut c_failures: Vec<Option<CString>> = Vec::with_capacity(samples.len());
        for (_, _, _, _, failure) in &samples {
            if let Some(msg) = failure {
                let clean = msg.replace('\0', "?");
                c_failures.push(Some(
                    CString::new(clean).map_err(|_| PyValueError::new_err("Invalid failure string"))?,
                ));
            } else {
                c_failures.push(None);
            }
        }
        let mut raw_samples = Vec::with_capacity(samples.len());
        for ((slot, frame, route, logp, _), c_fail) in samples.iter().zip(&c_failures) {
            let owner = frame
                .as_ref()
                .map_or(std::ptr::null(), |f| Arc::as_ptr(&f.inner));
            raw_samples.push(RolloutSample {
                slot: *slot,
                owner,
                route: *route,
                logp: *logp,
                failure: c_fail
                    .as_ref()
                    .map_or(std::ptr::null(), |c| c.as_ptr()),
            });
        }
        self.inner
            .submit_samples(&raw_samples)
            .map_err(PyRuntimeError::new_err)
    }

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

    fn set_active_workers(&self, limit: usize) {
        self.inner.set_active_workers(limit);
    }

    fn stop(&self) {
        self.inner.stop();
    }

    fn close(&self) {
        self.inner.close();
    }

    #[staticmethod]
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
        need_successor: bool,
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
                        need_successor: audit || (record_steps && need_successor),
                    }
                },
            )
            .collect();
        let inner = Rollout::new_batched(Arc::clone(&vocab.inner), &batched_starts, cfg)
            .map_err(PyRuntimeError::new_err)?;
        Ok(Self { inner })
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

    #[pyo3(signature = (rollout_id, slots, visible_keys, ordinals, logps, errors))]
    fn submit_batch(
        &self,
        rollout_id: u64,
        slots: Vec<usize>,
        visible_keys: Vec<u64>,
        ordinals: Vec<i32>,
        logps: Option<Vec<f64>>,
        errors: Vec<Option<String>>,
    ) -> PyResult<()> {
        let err_refs: Vec<Option<&str>> = errors.iter().map(|e| e.as_deref()).collect();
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

#[pyclass(frozen, name = "PyActorBatch")]
pub struct PyActorBatch {
    inner: NativeActorBatch,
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

    /// Pack this entire batch directly into `ActorGraphs` pinned `_Host` slab views
    /// in ONE Rust call, matching `actor_graph.py:_prepare_bucket` exact column layout.
    /// `views` layout:
    /// `[entity_indices, entity_offsets, entity_weights, scene_edges, scene_weights, gather, visible, backbone..., actions...]`
    /// Returns `True` on success, `False` on bucket overflow.
    #[allow(clippy::too_many_arguments)]
    fn pack_static_into<'py>(
        &self,
        batch: usize,
        entity_offset: i64,
        scene_shape: (usize, usize, usize, i32, usize, usize),
        action_caps: (usize, usize),
        char_index: Option<std::collections::HashMap<String, i32>>,
        greedy: bool,
        views: Vec<Bound<'py, PyAny>>,
        backbone_end: usize,
    ) -> PyResult<bool> {
        let items = &self.inner.items;
        let n = items.len();
        if n > batch {
            return Ok(false);
        }
        if views.len() < backbone_end + 4 || backbone_end <= 7 {
            return Err(PyValueError::new_err("Invalid host slab views layout"));
        }
        let (rows, f_cap, o_cap, owner_tags, cold_group_cap, cold_member_cap) = scene_shape;
        let (action_cap, operand_cap) = action_caps;
        let capacity = batch * 64;

        let normalize_char = |s: &str| -> String {
            let up = s.trim().to_ascii_uppercase();
            up.strip_prefix("CHARACTER.").unwrap_or(&up).to_string()
        };

        let resolved_char_ids: Option<Vec<i32>> = match &char_index {
            Some(cmap) => {
                let normalized: std::collections::HashMap<String, i32> = cmap
                    .iter()
                    .map(|(k, &v)| (normalize_char(k), v))
                    .collect();
                let mut ids = Vec::with_capacity(n);
                for it in items {
                    let norm = normalize_char(&it.character);
                    let cid = normalized.get(&norm).copied().ok_or_else(|| {
                        PyValueError::new_err(format!(
                            "Unknown character expert for rollout character {:?}",
                            it.character
                        ))
                    })?;
                    ids.push(cid);
                }
                Some(ids)
            }
            None => None,
        };

        // 1. Compute entity starts, cold starts, and scene ordering (optionally grouped by character).
        let mut scene_starts = Vec::with_capacity(n + 1);
        scene_starts.push(0usize);
        let mut cold_starts = Vec::with_capacity(n + 1);
        cold_starts.push(0usize);
        for it in items {
            let rc = it.layout.actor.row_count;
            let cc = it.layout.actor.graph.cold_piles.len() * it.layout.layout.cold_pool_slots;
            scene_starts.push(scene_starts.last().unwrap() + rc);
            cold_starts.push(cold_starts.last().unwrap() + cc);
        }
        let total_entity_rows = *scene_starts.last().unwrap();
        if total_entity_rows >= rows {
            return Ok(false);
        }
        let entity_offset_base = 1usize;
        let cold_offset_base = entity_offset_base + total_entity_rows;

        let mut order: Vec<usize> = (0..n).collect();
        if let Some(ref cids) = resolved_char_ids {
            order.sort_by_key(|&i| cids[i]);
        }

        let mut plan_starts = Vec::with_capacity(n + 1);
        plan_starts.push(0i32);
        let mut output_spans = vec![(0i32, 0i32); n];
        let mut gather_spans = Vec::with_capacity(n);
        let mut max_scene_len = 0usize;
        let mut cursor = 0usize;
        for &orig_idx in &order {
            let it = &items[orig_idx];
            let actor = &it.layout.actor;
            let output_rows = actor.outputs.as_ref().map_or(actor.row_count, Vec::len);
            let cold_count = actor.graph.cold_piles.len() * it.layout.layout.cold_pool_slots;
            let seg_len = 1 + output_rows + cold_count;
            if seg_len > max_scene_len {
                max_scene_len = seg_len;
            }
            let start = cursor;
            let stop = cursor + seg_len;
            output_spans[orig_idx] = (start as i32, stop as i32);
            plan_starts.push(stop as i32);
            gather_spans.push((
                1usize,
                entity_offset_base + scene_starts[orig_idx],
                entity_offset_base + scene_starts[orig_idx + 1],
                actor.outputs.as_deref(),
                cold_offset_base + cold_starts[orig_idx],
                cold_count,
            ));
            cursor = stop;
        }
        if cursor > capacity || max_scene_len > capacity.min(256) {
            return Ok(false);
        }
        let plan_gather = rust_scene_gather_vec(&gather_spans, 0, cursor).map_err(|failed| {
            PyValueError::new_err(format!("Scene row outside local span {}", failed - 1))
        })?;

        // 2. Pack static scene graph into views[3], views[4].
        let graphs: Vec<(usize, _)> = items
            .iter()
            .map(|it| (it.layout.actor.row_count, &it.layout.actor.graph))
            .collect();
        {
            let mut out_edges = views[3].extract::<PyReadwriteArray1<'py, i32>>()?;
            let mut out_weights = views[4].extract::<PyReadwriteArray1<'py, f32>>()?;
            match rust_pack_static_scene_into(
                rows,
                f_cap,
                o_cap,
                owner_tags,
                cold_group_cap,
                cold_member_cap,
                &graphs,
                out_edges.as_slice_mut()?,
                out_weights.as_slice_mut()?,
            ) {
                Some(true) => {}
                _ => return Ok(false),
            }
        }

        // 3. Pack static actions into views[backbone_end..backbone_end+4].
        let uniforms: Vec<f32> = items
            .iter()
            .map(|it| {
                if greedy {
                    -1.0f32
                } else {
                    root_uniform_f32(it.draw_key)
                }
            })
            .collect();
        let mut action_items = Vec::with_capacity(n);
        for (i, it) in items.iter().enumerate() {
            let routes = it
                .layout
                .routes
                .as_ref()
                .ok_or_else(|| PyValueError::new_err("Missing compiled routes in actor batch"))?;
            let (out_start, out_stop) = output_spans[i];
            action_items.push(DirectActionItem {
                operations: &routes.operations,
                kinds: routes.as_kinds(),
                key_start: scene_starts[i] as i64,
                key_stop: scene_starts[i + 1] as i64,
                out_start: i64::from(out_start),
                out_stop: i64::from(out_stop),
            });
        }
        {
            let mut out_pairs = views[backbone_end].extract::<PyReadwriteArray1<'py, i32>>()?;
            let mut out_args = views[backbone_end + 1].extract::<PyReadwriteArray1<'py, i32>>()?;
            let mut out_starts =
                views[backbone_end + 2].extract::<PyReadwriteArray1<'py, i32>>()?;
            let mut out_draws = views[backbone_end + 3].extract::<PyReadwriteArray1<'py, f32>>()?;
            match rust_pack_static_actions_direct_into(
                &action_items,
                entity_offset,
                &uniforms,
                batch,
                action_cap,
                operand_cap,
                out_pairs.as_slice_mut()?,
                out_args.as_slice_mut()?,
                out_starts.as_slice_mut()?,
                out_draws.as_slice_mut()?,
            ) {
                Ok(true) => {}
                Ok(false) => return Ok(false),
                Err(msg) => return Err(PyValueError::new_err(msg)),
            }
        }

        // 4. Pack backbone cu_seq (and optional character expert routing) into views[7..backbone_end].
        {
            let mut cu_seq = views[7].extract::<PyReadwriteArray1<'py, i32>>()?;
            let cu_slice = cu_seq.as_slice_mut()?;
            let n_starts = plan_starts.len();
            if cu_slice.len() < n_starts {
                return Ok(false);
            }
            let last_start = *plan_starts.last().unwrap();
            cu_slice[..n_starts].copy_from_slice(&plan_starts);
            cu_slice[n_starts..].fill(last_start);
            if let Some(ref cids) = resolved_char_ids {
                if backbone_end - 7 >= 3 {
                    let mut groups = views[8].extract::<PyReadwriteArray1<'py, i32>>()?;
                    let mut experts = views[9].extract::<PyReadwriteArray1<'py, i32>>()?;
                    let g_slice = groups.as_slice_mut()?;
                    let e_slice = experts.as_slice_mut()?;
                    e_slice.fill(0);
                    let mut tok_cursor = 0usize;
                    let mut group: i32 = -1;
                    let mut prev_cid: Option<i32> = None;
                    for &orig_idx in &order {
                        let (st, sp) = output_spans[orig_idx];
                        let len = (sp - st) as usize;
                        if tok_cursor + len > g_slice.len() {
                            return Ok(false);
                        }
                        let cid = cids[orig_idx];
                        if prev_cid != Some(cid) {
                            group += 1;
                            prev_cid = Some(cid);
                            if (group as usize) < e_slice.len() {
                                e_slice[group as usize] = cid;
                            }
                        }
                        g_slice[tok_cursor..tok_cursor + len].fill(group);
                        tok_cursor += len;
                    }
                    let last_group = group.max(0);
                    if tok_cursor < g_slice.len() {
                        g_slice[tok_cursor..].fill(last_group);
                    }
                }
            }
        }

        // 5. Pack entities & gathers into views[0], views[1], views[2], views[5], views[6].
        let mut parts_ref: Vec<(&[u32], &[u32], Option<&[f32]>)> = Vec::with_capacity(n);
        for it in items {
            if let Some(csr) = &it.layout.csr {
                let rc = it.layout.actor.row_count;
                let offsets = &csr[..rc + 1];
                let nnz = offsets[rc] as usize;
                let indices = &csr[rc + 1..rc + 1 + nnz];
                let weights_u32 = &csr[rc + 1 + nnz..rc + 1 + 2 * nnz];
                let weights = unsafe {
                    std::slice::from_raw_parts(
                        weights_u32.as_ptr() as *const f32,
                        weights_u32.len(),
                    )
                };
                parts_ref.push((offsets, indices, Some(weights)));
            } else {
                let r = &it.frame.frame.rows;
                parts_ref.push((
                    r.offsets.as_slice(),
                    r.indices.as_slice(),
                    Some(r.weights.as_slice()),
                ));
            }
        }
        {
            let mut out_indices = views[0].extract::<PyReadwriteArray1<'py, i32>>()?;
            let mut out_offsets = views[1].extract::<PyReadwriteArray1<'py, i32>>()?;
            let mut out_weights = views[2].extract::<PyReadwriteArray1<'py, f32>>()?;
            let mut out_gather = views[5].extract::<PyReadwriteArray1<'py, i32>>()?;
            let mut out_visible = views[6].extract::<PyReadwriteArray1<'py, i32>>()?;
            if !rust_pack_static_entities_and_gathers_into(
                &parts_ref,
                &plan_gather,
                &output_spans,
                total_entity_rows as i32,
                rows as i32,
                out_indices.as_slice_mut()?,
                out_offsets.as_slice_mut()?,
                out_weights.as_slice_mut()?,
                out_gather.as_slice_mut()?,
                out_visible.as_slice_mut()?,
            ) {
                return Ok(false);
            }
        }

        Ok(true)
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

    /// Return bulk planning metadata for all recorded steps without materializing PyFrame/PySceneLayout objects.
    /// Returns `(counts_i32_n4, has_choice_bool_n, has_visible_targets_bool_n, credit_meta, logps_f32_n)` where
    /// `counts` columns are `[public_rows, roots, successor_suffix_rows, successor_readout_rows]`.
    #[allow(clippy::type_complexity)]
    fn planning_summary<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(
        Bound<'py, PyArray2<i32>>,
        Bound<'py, PyArray1<bool>>,
        Bound<'py, PyArray1<bool>>,
        Vec<(bool, u32, u32, [u32; 3], [u32; 3], Option<f32>)>,
        Bound<'py, PyArray1<f32>>,
    )> {
        let guard = self.inner.lock();
        let slot = guard
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("CompletedSlot already consumed"))?;
        let n = slot.steps.len();
        let mut counts = Vec::with_capacity(n * 4);
        let mut has_choice = Vec::with_capacity(n);
        let mut has_visible_targets = Vec::with_capacity(n);
        let mut credit_meta = Vec::with_capacity(n);
        let mut logps = Vec::with_capacity(n);
        for rec in &slot.steps {
            if let Some(s) = &rec.settled {
                let p = s.planning;
                counts.push(p.public_rows as i32);
                counts.push(p.roots as i32);
                counts.push(p.successor_suffix_rows as i32);
                counts.push(p.successor_readout_rows as i32);
                has_visible_targets
                    .push(!s.visible_before_rows.is_empty() || !s.visible_removed_rows.is_empty());
            } else {
                let bl = &rec.before_layout.layout;
                let tokens = bl.retained.as_ref().map_or(bl.positions.len(), Vec::len)
                    + bl.graph.cold_groups.len() * bl.cold_pool_slots;
                counts.push((tokens + 1) as i32);
                counts.push(rec.before_frame.frame.operations.len() as i32);
                counts.push(0);
                counts.push(0);
                has_visible_targets.push(false);
            }
            has_choice.push(rec.before_frame.frame.operations.len() != 1);
            credit_meta.push((
                rec.in_combat,
                rec.battle_before,
                rec.act_before,
                rec.floors_before,
                rec.bosses_before,
                rec.hp_fraction_before,
            ));
            logps.push(rec.logp as f32);
        }
        let counts_arr = numpy::ndarray::Array2::from_shape_vec((n, 4), counts)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
            .into_pyarray(py);
        Ok((
            counts_arr,
            has_choice.into_pyarray(py),
            has_visible_targets.into_pyarray(py),
            credit_meta,
            logps.into_pyarray(py),
        ))
    }

    /// Lazily materialize a single recorded step by index without consuming `self.steps`.
    #[allow(clippy::type_complexity)]
    fn materialize_step(
        &self,
        index: usize,
    ) -> PyResult<(
        PyFrame,
        PyFrame,
        PySceneLayout,
        PySceneLayout,
        Option<PySettled>,
        usize,
        f64,
        u64,
        (bool, u32, u32, [u32; 3], [u32; 3], Option<f32>),
    )> {
        let guard = self.inner.lock();
        let slot = guard
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("CompletedSlot already consumed"))?;
        let rec = slot
            .steps
            .get(index)
            .ok_or_else(|| PyIndexError::new_err("Step index out of range"))?;
        let before_frame = PyFrame::from_view(Arc::clone(&rec.before_frame), &rec.before_view);
        let after_frame = PyFrame::from_view(Arc::clone(&rec.after_frame), &rec.after_view);
        let before_layout = PySceneLayout {
            inner: Arc::clone(&rec.before_layout),
            frame: Arc::clone(&rec.before_frame),
        };
        let after_layout = PySceneLayout {
            inner: Arc::clone(&rec.after_layout),
            frame: Arc::clone(&rec.after_frame),
        };
        let settled = rec.settled.as_ref().map(|s| PySettled {
            inner: Arc::clone(s),
        });
        Ok((
            before_frame,
            after_frame,
            before_layout,
            after_layout,
            settled,
            rec.action_ordinal,
            rec.logp,
            rec.visible_key,
            (
                rec.in_combat,
                rec.battle_before,
                rec.act_before,
                rec.floors_before,
                rec.bosses_before,
                rec.hp_fraction_before,
            ),
        ))
    }

    /// Materialize the episode's settled steps ONCE at episode end.
    #[allow(clippy::type_complexity)]
    fn materialize_steps(
        &self,
    ) -> PyResult<
        Vec<(
            PyFrame,
            PyFrame,
            PySceneLayout,
            PySceneLayout,
            Option<PySettled>,
            usize,
            f64,
            u64,
            (bool, u32, u32, [u32; 3], [u32; 3], Option<f32>),
        )>,
    > {
        let mut guard = self.inner.lock();
        let slot = guard
            .as_mut()
            .ok_or_else(|| PyRuntimeError::new_err("CompletedSlot already consumed"))?;
        let steps = std::mem::take(&mut slot.steps);
        Ok(steps
            .into_iter()
            .map(|rec| {
                let before_frame = PyFrame::from_view(Arc::clone(&rec.before_frame), &rec.before_view);
                let after_frame = PyFrame::from_view(Arc::clone(&rec.after_frame), &rec.after_view);
                let before_layout = PySceneLayout {
                    inner: rec.before_layout,
                    frame: rec.before_frame,
                };
                let after_layout = PySceneLayout {
                    inner: rec.after_layout,
                    frame: rec.after_frame,
                };
                let settled = rec.settled.map(|s| PySettled { inner: s });
                (
                    before_frame,
                    after_frame,
                    before_layout,
                    after_layout,
                    settled,
                    rec.action_ordinal,
                    rec.logp,
                    rec.visible_key,
                    (
                        rec.in_combat,
                        rec.battle_before,
                        rec.act_before,
                        rec.floors_before,
                        rec.bosses_before,
                        rec.hp_fraction_before,
                    ),
                )
            })
            .collect())
    }
}

#[pyclass(frozen, name = "PyReadyQueue")]
pub struct PyReadyQueue {
    inner: Mutex<Ready>,
}

#[pymethods]
impl PyReadyQueue {
    #[new]
    fn new() -> Self {
        Self {
            inner: Mutex::new(Ready::new()),
        }
    }

    fn push(&self, key: usize, work: usize, queued: f64) {
        self.inner.lock().push(key, work, queued);
    }

    fn take(&self, width: usize, budget: usize, cutoff: f64) -> Vec<usize> {
        self.inner.lock().take(width, budget, cutoff)
    }
}

// ============================================================================
// Pure #[pyfunction] APIs
// ============================================================================

#[pyfunction]
fn abi_info() -> (&'static str, bool) {
    ("spire-native-pyo3-0.30", cfg!(Py_GIL_DISABLED))
}

#[pyfunction]
fn training_catalog() -> &'static str {
    catalog_json()
}

/// Construct a real `Published(Frame)` for tests so test frames execute the exact
/// same `Layout::new` / `Storage::root` / `settle_step` / `plan_successor_pack_native`
/// / `plan_critic_anchors_native` code paths as production frames.
#[pyfunction]
#[pyo3(signature = (
    vocab,
    sections,
    offsets,
    indices,
    coefficients = None,
    edges = None,
    operations = None,
    operands = None,
    critic = None,
    act = 0,
    floor = 0,
    outcome = 0,
    in_combat = 0,
    player_hp_fraction = -1.0,
    previous = None,
    pairs = None,
    removed = None,
))]
#[allow(clippy::too_many_arguments)]
fn make_test_frame(
    vocab: &PyVocabulary,
    sections: Vec<(u32, u32)>,
    offsets: Vec<u32>,
    indices: Vec<u32>,
    coefficients: Option<Vec<f32>>,
    edges: Option<Vec<(i32, i32, i32, i32)>>,
    operations: Option<Vec<u32>>,
    operands: Option<Vec<(i32, i32, i32, i32)>>,
    critic: Option<Vec<(u32, u32, u32)>>,
    act: u32,
    floor: u32,
    outcome: u32,
    in_combat: u32,
    player_hp_fraction: f32,
    previous: Option<&PyFrame>,
    pairs: Option<Vec<(u32, u32)>>,
    removed: Option<Vec<u32>>,
) -> PyResult<PyFrame> {
    let weights = coefficients.unwrap_or_else(|| vec![1.0; indices.len()]);
    if weights.len() != indices.len() {
        return Err(PyValueError::new_err(
            "Test frame coefficients length must match indices length",
        ));
    }
    let mut frame = Frame::default();
    frame.rows = Rows {
        offsets,
        indices,
        weights,
    };
    frame.sections = sections.into_iter().map(|(k, n)| [k, n]).collect();
    if let Some(es) = edges {
        frame.edges = es.into_iter().map(|(a, b, k, p)| [a, b, k, p]).collect();
    }
    if let Some(ops) = operations {
        frame.operations = ops;
    }
    if let Some(opnds) = operands {
        frame.operands = opnds.into_iter().map(|(o, r, s, v)| [o, r, s, v]).collect();
    }
    if let Some(cr) = critic {
        frame.critic = cr.into_iter().map(|(k, a, b)| [k, a, b]).collect();
    }
    let policy = vocab.inner.scene_policy();
    let prev_frame = previous.map(|p| &p.inner.frame);
    let pair_rows = pairs
        .unwrap_or_default()
        .into_iter()
        .map(|(a, b)| [a, b])
        .collect();
    let removed_rows = removed.unwrap_or_default();
    let published = Published::from_test_frame(frame, policy, prev_frame, pair_rows, removed_rows);
    Ok(PyFrame {
        inner: published,
        act,
        floor,
        outcome,
        in_combat,
        advance_ns: 0,
        encode_ns: 0,
        native_steps: 0,
        forced_steps: 0,
        floors: [0, 0, 0],
        bosses: [0, 0, 0],
        battles: 0,
        player_hp_fraction,
    })
}

#[pyfunction]
#[pyo3(signature = (vocab, payload_json))]
fn encode_public_frame(vocab: &PyVocabulary, payload_json: &str) -> PyResult<PyFrame> {
    use serde_json::Value;
    use std::collections::HashMap;

    let root: Value = serde_json::from_str(payload_json)
        .map_err(|e| PyValueError::new_err(format!("Invalid public state JSON: {e}")))?;
    let obj = root
        .as_object()
        .ok_or_else(|| PyValueError::new_err("Public state payload must be a JSON object"))?;

    let v = &vocab.inner;
    let mut rows = Rows::default();
    let mut ref_to_row: HashMap<String, u32> = HashMap::new();
    let mut sections: Vec<[u32; 2]> = Vec::new();
    let other_sec = v.sections.get("other").copied().unwrap_or(0);

    let push_entity = |rows: &mut Rows,
                       ref_to_row: &mut HashMap<String, u32>,
                       sections: &mut Vec<[u32; 2]>,
                       map: &serde_json::Map<String, Value>,
                       default_sec: Option<&str>|
     -> PyResult<()> {
        let row_idx = rows.offsets.len().saturating_sub(1) as u32;
        rows.entity(v, map).map_err(PyValueError::new_err)?;
        if let Some(r) = map.get("ref").and_then(Value::as_str) {
            ref_to_row.insert(r.to_owned(), row_idx);
        }
        let sec_name = if let Some(sec) = default_sec {
            sec
        } else {
            match map.get("entity_type").and_then(Value::as_str).unwrap_or("other") {
                "player" => "player",
                "combat" => "combat",
                "enemy" => "enemies",
                "power" => "powers",
                "intent" | "previous_intent" => "intents",
                "orb" | "orb_slots" => "orbs",
                "summon" => "pets",
                "relic" => "relics",
                "potion" => "potions",
                "map_node" => "map_nodes",
                "map_summary" => "map_summary",
                "event" | "event_state" => "event",
                "event_option" | "rest_option" => "choices",
                "reward" | "reward_alternative" => "rewards",
                "shop_item" => "shop",
                "selection" => "selection",
                "preview" => "previews",
                "effect" => "effects",
                "card" => {
                    let zone = map
                        .get("zone")
                        .and_then(Value::as_str)
                        .or_else(|| map.get("pile").and_then(Value::as_str))
                        .unwrap_or("hand");
                    match zone {
                        "hand" => "hand",
                        "draw" | "draw_pile" => "draw_pile",
                        "discard" | "discard_pile" => "discard_pile",
                        "exhaust" | "exhaust_pile" => "exhaust_pile",
                        "deck" => "deck",
                        "play" => "play",
                        _ => "deck",
                    }
                }
                _ => "other",
            }
        };
        let sec_id = v.sections.get(sec_name).copied().unwrap_or(other_sec);
        if let Some(last) = sections.last_mut() {
            if last[0] == sec_id {
                last[1] += 1;
            } else {
                sections.push([sec_id, 1]);
            }
        } else {
            sections.push([sec_id, 1]);
        }
        Ok(())
    };

    if let Some(entities) = obj.get("entities").and_then(Value::as_array) {
        for ent in entities {
            if let Some(map) = ent.as_object() {
                push_entity(&mut rows, &mut ref_to_row, &mut sections, map, None)?;
            }
        }
    }
    if let Some(deck) = obj.get("deck").and_then(Value::as_array) {
        for card in deck {
            if let Some(map) = card.as_object() {
                push_entity(&mut rows, &mut ref_to_row, &mut sections, map, Some("deck"))?;
            }
        }
    }
    if let Some(map_obj) = obj.get("map").and_then(Value::as_object) {
        if let Some(map_entities) = map_obj.get("entities").and_then(Value::as_array) {
            for ent in map_entities {
                if let Some(map) = ent.as_object() {
                    push_entity(&mut rows, &mut ref_to_row, &mut sections, map, None)?;
                }
            }
        }
    }

    let mut edges: Vec<[i32; 4]> = Vec::new();
    let push_relations = |edges: &mut Vec<[i32; 4]>, rels: &[Value]| {
        for rel in rels {
            let Some(arr) = rel.as_array() else { continue };
            if arr.len() < 3 {
                continue;
            }
            let (Some(src), Some(dst), Some(kind)) =
                (arr[0].as_str(), arr[1].as_str(), arr[2].as_str())
            else {
                continue;
            };
            let Some(&rel_id) = v.relations.get(kind) else {
                continue;
            };
            if let (Some(&s_row), Some(&d_row)) = (ref_to_row.get(src), ref_to_row.get(dst)) {
                edges.push([s_row as i32, d_row as i32, rel_id as i32, -1]);
            }
        }
    };
    if let Some(rels) = obj.get("relations").and_then(Value::as_array) {
        push_relations(&mut edges, rels);
    }
    if let Some(map_rels) = obj
        .get("map")
        .and_then(Value::as_object)
        .and_then(|m| m.get("relations"))
        .and_then(Value::as_array)
    {
        push_relations(&mut edges, map_rels);
    }

    let mut operations: Vec<u32> = Vec::new();
    let mut operands: Vec<[i32; 4]> = Vec::new();
    if let Some(cands) = obj.get("candidates").and_then(Value::as_array) {
        let source_role = v.roles.get("source").copied().map(|r| r as i32);
        let target_role = v.roles.get("target").copied().map(|r| r as i32);
        let map_node_role = v.roles.get("map_node").copied().map(|r| r as i32);
        let col_role = v.roles.get("col").copied().map(|r| r as i32);
        let row_role = v.roles.get("row").copied().map(|r| r as i32);
        for (idx, cand) in cands.iter().enumerate() {
            let cm = cand.as_object().ok_or_else(|| {
                PyValueError::new_err(format!("candidate[{idx}] must be a JSON object"))
            })?;
            let kind = cm.get("kind").and_then(Value::as_str).ok_or_else(|| {
                PyValueError::new_err(format!("candidate[{idx}] missing string 'kind'"))
            })?;
            let op_id = v
                .verbs
                .get(kind)
                .copied()
                .or_else(|| {
                    crate::training::schema::Operation::NAMES
                        .iter()
                        .position(|&name| name == kind)
                        .map(|i| i as u32)
                })
                .ok_or_else(|| {
                    PyValueError::new_err(format!(
                        "candidate[{idx}] has unknown action kind {kind:?}"
                    ))
                })?;
            operations.push(op_id);
            if let Some(role) = source_role {
                let src = cm
                    .get("source_ref")
                    .and_then(Value::as_str)
                    .or_else(|| cm.get("card_ref").and_then(Value::as_str));
                if let Some(sr) = src {
                    if let Some(&r) = ref_to_row.get(sr) {
                        operands.push([idx as i32, role, 0, r as i32]);
                    }
                }
            }
            if let Some(role) = target_role {
                if let Some(tr) = cm.get("target_ref").and_then(Value::as_str) {
                    if let Some(&r) = ref_to_row.get(tr) {
                        operands.push([idx as i32, role, 0, r as i32]);
                    }
                }
            }
            if let Some(role) = map_node_role {
                if let Some(mr) = cm.get("map_node_ref").and_then(Value::as_str) {
                    if let Some(&r) = ref_to_row.get(mr) {
                        operands.push([idx as i32, role, 0, r as i32]);
                    }
                }
            }
            if let Some(coord) = cm.get("coord").and_then(Value::as_array) {
                if coord.len() >= 2 {
                    if let (Some(c), Some(r)) = (coord[0].as_i64(), coord[1].as_i64()) {
                        if let Some(role) = col_role {
                            operands.push([idx as i32, role, 1, c as i32]);
                        }
                        if let Some(role) = row_role {
                            operands.push([idx as i32, role, 1, r as i32]);
                        }
                    }
                }
            }
        }
    }

    let progress = obj.get("progress").and_then(Value::as_object);
    let act = progress.and_then(|p| p.get("act")).and_then(Value::as_u64).unwrap_or(1) as u32;
    let floor = progress.and_then(|p| p.get("floor")).and_then(Value::as_u64).unwrap_or(0) as u32;
    let hp = progress.and_then(|p| p.get("hp")).and_then(Value::as_f64).unwrap_or(1.0);
    let max_hp = progress.and_then(|p| p.get("max_hp")).and_then(Value::as_f64).unwrap_or(1.0).max(1.0);
    let in_combat = u32::from(obj.get("in_combat").and_then(Value::as_bool).unwrap_or(false));

    let mut frame = Frame::default();
    frame.rows = rows;
    frame.sections = sections;
    frame.edges = edges;
    frame.operations = operations;
    frame.operands = operands;

    let published = Published::from_test_frame(frame, v.scene_policy(), None, Vec::new(), Vec::new());
    Ok(PyFrame {
        inner: published,
        act,
        floor,
        outcome: 0,
        in_combat,
        advance_ns: 0,
        encode_ns: 0,
        native_steps: 0,
        forced_steps: 0,
        floors: [0, 0, 0],
        bosses: [0, 0, 0],
        battles: 0,
        player_hp_fraction: (hp / max_hp) as f32,
    })
}

#[pyfunction]
fn spire_pack_csr<'py>(
    parts: Vec<(usize, usize, usize, usize, usize, usize, usize, usize)>,
    mut out_offsets: PyReadwriteArray1<'py, u32>,
    mut out_indices: PyReadwriteArray1<'py, u32>,
    mut out_weights: Option<PyReadwriteArray1<'py, f32>>,
) -> PyResult<usize> {
    let raw_parts: Vec<Part> = parts
        .into_iter()
        .map(
            |(offsets, offset_width, rows, indices, index_width, terms, weights, weight_count)| {
                Part {
                    offsets: offsets as *const u8,
                    offset_width,
                    rows,
                    indices: indices as *const u8,
                    index_width,
                    terms,
                    weights: weights as *const f32,
                    weight_count,
                }
            },
        )
        .collect();
    let offsets_slice = out_offsets.as_slice_mut()?;
    let indices_slice = out_indices.as_slice_mut()?;
    let (weights_ptr, weights_len) = match &mut out_weights {
        Some(w) => {
            let s = w.as_slice_mut()?;
            (s.as_mut_ptr(), s.len())
        }
        None => (std::ptr::null_mut(), 0),
    };
    Ok(unsafe {
        pack_csr_u32(
            &raw_parts,
            offsets_slice.as_mut_ptr(),
            offsets_slice.len(),
            indices_slice.as_mut_ptr(),
            indices_slice.len(),
            weights_ptr,
            weights_len,
        )
    })
}

#[pyfunction]
fn spire_pack_slab_csr<'py>(
    parts: Vec<(usize, usize, usize, usize, usize, usize, usize, usize)>,
    mut out_offsets: PyReadwriteArray1<'py, i64>,
    mut out_indices: PyReadwriteArray1<'py, i64>,
    mut out_weights: Option<PyReadwriteArray1<'py, f32>>,
) -> PyResult<usize> {
    let raw_parts: Vec<Part> = parts
        .into_iter()
        .map(
            |(offsets, offset_width, rows, indices, index_width, terms, weights, weight_count)| {
                Part {
                    offsets: offsets as *const u8,
                    offset_width,
                    rows,
                    indices: indices as *const u8,
                    index_width,
                    terms,
                    weights: weights as *const f32,
                    weight_count,
                }
            },
        )
        .collect();
    let offsets_slice = out_offsets.as_slice_mut()?;
    let indices_slice = out_indices.as_slice_mut()?;
    let (weights_ptr, weights_len) = match &mut out_weights {
        Some(w) => {
            let s = w.as_slice_mut()?;
            (s.as_mut_ptr(), s.len())
        }
        None => (std::ptr::null_mut(), 0),
    };
    Ok(unsafe {
        pack_slab_csr(
            &raw_parts,
            offsets_slice.as_mut_ptr(),
            offsets_slice.len(),
            indices_slice.as_mut_ptr(),
            indices_slice.len(),
            weights_ptr,
            weights_len,
        )
    })
}

#[pyfunction]
fn spire_pack_slab<'py>(
    columns: Vec<(usize, usize, i64)>,
    mut out: PyReadwriteArray1<'py, u8>,
) -> PyResult<usize> {
    let cols: Vec<SlabColumn> = columns
        .into_iter()
        .map(|(data, len, kind)| SlabColumn {
            data: data as *const u8,
            len,
            kind,
        })
        .collect();
    let dst = out.as_slice_mut()?;
    Ok(unsafe { pack_slab(&cols, dst.as_mut_ptr(), dst.len()) })
}

#[pyfunction]
fn spire_relocate<'py>(
    spans: Vec<(PyReadonlyArray1<'py, i64>, i64, i64)>,
    mut output: PyReadwriteArray1<'py, i64>,
) -> PyResult<usize> {
    let mut raw_spans = Vec::with_capacity(spans.len());
    for (arr, start, stop) in &spans {
        let s = arr.as_slice()?;
        raw_spans.push(Span {
            source: s.as_ptr(),
            count: s.len(),
            start: *start,
            stop: *stop,
        });
    }
    let out = output.as_slice_mut()?;
    Ok(unsafe { relocate_spans(&raw_spans, out.as_mut_ptr(), out.len()) })
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn pack_static_scene_into<'py>(
    rows: usize,
    fold_cap: usize,
    owner_cap: usize,
    owner_tags: i32,
    cold_group_cap: usize,
    cold_member_cap: usize,
    encodings: Vec<PyRef<'py, PySceneEncoding>>,
    mut out_edges: PyReadwriteArray1<'py, i32>,
    mut out_weights: PyReadwriteArray1<'py, f32>,
) -> PyResult<bool> {
    let views: Vec<(usize, _)> = encodings
        .iter()
        .map(|enc| (enc.inner.row_count, &enc.inner.graph))
        .collect();
    rust_pack_static_scene_into(
        rows,
        fold_cap,
        owner_cap,
        owner_tags,
        cold_group_cap,
        cold_member_cap,
        &views,
        out_edges.as_slice_mut()?,
        out_weights.as_slice_mut()?,
    )
    .ok_or_else(|| PyValueError::new_err("Invalid native scene columns"))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn pack_static_actions_direct_into<'py>(
    items: Vec<PyRef<'py, PyActionRoutes>>,
    key_starts: Vec<i64>,
    output_spans: Vec<(i64, i64)>,
    entity_offset: i64,
    uniforms: PyReadonlyArray1<'py, f32>,
    batch: usize,
    action_cap: usize,
    operand_cap: usize,
    mut out_pairs: PyReadwriteArray1<'py, i32>,
    mut out_arguments: PyReadwriteArray1<'py, i32>,
    mut out_starts: PyReadwriteArray1<'py, i32>,
    mut out_draws: PyReadwriteArray1<'py, f32>,
) -> PyResult<bool> {
    if key_starts.len() != items.len() + 1 || output_spans.len() != items.len() {
        return Err(PyValueError::new_err("Mismatched action span counts"));
    }
    let mut direct_items = Vec::with_capacity(items.len());
    for (i, item) in items.iter().enumerate() {
        let routes = &item.inner;
        let (out_start, out_stop) = output_spans[i];
        direct_items.push(DirectActionItem {
            operations: routes.operations.as_slice(),
            kinds: routes.as_kinds(),
            key_start: key_starts[i],
            key_stop: key_starts[i + 1],
            out_start,
            out_stop,
        });
    }
    rust_pack_static_actions_direct_into(
        &direct_items,
        entity_offset,
        uniforms.as_slice()?,
        batch,
        action_cap,
        operand_cap,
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
    parts: Vec<(
        PyReadonlyArray1<'py, u32>,
        PyReadonlyArray1<'py, u32>,
        Option<PyReadonlyArray1<'py, f32>>,
    )>,
    plan_gather: PyReadonlyArray1<'py, i32>,
    output_spans: Vec<(i32, i32)>,
    total_entity_rows: i32,
    static_rows: i32,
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
        &parts_ref,
        plan_gather.as_slice()?,
        &output_spans,
        total_entity_rows,
        static_rows,
        out_indices.as_slice_mut()?,
        out_offsets.as_slice_mut()?,
        out_weights.as_slice_mut()?,
        out_gather.as_slice_mut()?,
        out_visible.as_slice_mut()?,
    ))
}

#[pyfunction]
#[allow(clippy::type_complexity)]
fn scene_gather<'py>(
    py: Python<'py>,
    spans: Vec<(usize, usize, usize, Option<PyReadonlyArray1<'py, i32>>, usize, usize)>,
    slots: usize,
    length: usize,
) -> PyResult<Bound<'py, PyArray1<i32>>> {
    let mut spans_ref = Vec::with_capacity(spans.len());
    for (readout, start, stop, rows, cold_start, cold_count) in &spans {
        let r = match rows {
            Some(arr) => Some(arr.as_slice()?),
            None => None,
        };
        spans_ref.push((*readout, *start, *stop, r, *cold_start, *cold_count));
    }
    match rust_scene_gather_vec(&spans_ref, slots, length) {
        Ok(vec) => Ok(vec.into_pyarray(py)),
        Err(failed) => Err(PyValueError::new_err(format!(
            "Scene row outside local span {}",
            failed - 1
        ))),
    }
}

#[pyfunction]
#[allow(clippy::type_complexity)]
fn pack_dynamic_scene<'py>(
    py: Python<'py>,
    encodings: Vec<PyRef<'py, PySceneEncoding>>,
) -> PyResult<
    Option<(
        Vec<usize>,
        Option<Bound<'py, PyArray1<i64>>>,
        Vec<usize>,
        Option<Bound<'py, PyArray1<f32>>>,
        Vec<usize>,
        Option<(usize, usize, usize, usize, usize)>,
        Option<(usize, usize, usize, usize, usize)>,
        Option<(usize, usize, usize, usize, usize, usize, usize)>,
        Vec<usize>,
    )>,
> {
    let refs: Vec<(usize, _)> = encodings
        .iter()
        .map(|enc| (enc.inner.row_count, &enc.inner.graph))
        .collect();
    let Some(packed) = rust_pack_dynamic_scene(&refs) else {
        return Ok(None);
    };
    let indices = if packed.indices.is_empty() {
        None
    } else {
        Some(packed.indices.into_pyarray(py))
    };
    let weights = if packed.weights.is_empty() {
        None
    } else {
        Some(packed.weights.into_pyarray(py))
    };
    Ok(Some((
        packed.starts,
        indices,
        packed.lengths,
        weights,
        packed.sizes,
        packed.fold_spec,
        packed.owner_spec,
        packed.cold_spec,
        packed.cold_kv_starts,
    )))
}

#[pyfunction]
#[allow(clippy::type_complexity)]
fn plan_successor_pack_native<'py>(
    py: Python<'py>,
    specs: Vec<(PyRef<'py, PyFrame>, PyRef<'py, PySceneLayout>, usize, i32, i32)>,
    op_id_map: Vec<i32>,
    role_id_map: Vec<i32>,
    entity_offset: i32,
    base_length: i32,
) -> PyResult<(
    Vec<i32>,
    Vec<i32>,
    Vec<i32>,
    Vec<i32>,
    Vec<i32>,
    Vec<i32>,
    Bound<'py, PyArray1<i32>>,
)> {
    let n = specs.len();
    let mut op_ids = Vec::with_capacity(n);
    let mut row_roles = Vec::with_capacity(n * 2);
    let mut row_base_idx = Vec::with_capacity(n * 2);
    let mut scalar_roles = Vec::with_capacity(n);
    let mut scalar_vals = Vec::with_capacity(n);
    let mut starts = Vec::with_capacity(n + 1);
    starts.push(0i32);
    let mut total_rows = 0usize;
    let mut per_dec: Vec<(i32, i32, Vec<i32>, Vec<i32>)> = Vec::with_capacity(n);

    for (py_frame, py_scene, ord, lo, hi) in &specs {
        let published = &py_frame.inner;
        let layout = py_scene.layout_ref();
        let frame = &published.frame;
        let raw_op = *frame
            .operations
            .get(*ord)
            .ok_or_else(|| PyValueError::new_err("Command ordinal out of range"))?
            as usize;
        let mapped_op = *op_id_map
            .get(raw_op)
            .ok_or_else(|| PyValueError::new_err("Operation ID out of range"))?;

        let mut kinds = Vec::with_capacity(4);
        let mut locals = Vec::with_capacity(4);
        kinds.push(1);
        locals.push(op_ids.len() as i32);
        op_ids.push(mapped_op);

        let preview_role = published.scene_policy.target_preview_role;
        let full = layout.retained.is_none();
        let positions = &layout.positions;

        let op_lo = frame.operands.partition_point(|r| (r[0] as usize) < *ord);
        for &[op_ord, role, is_scalar, value] in &frame.operands[op_lo..] {
            if op_ord as usize != *ord {
                break;
            }
            if role == preview_role {
                continue;
            }
            let mapped_role = *role_id_map
                .get(role as usize)
                .ok_or_else(|| PyValueError::new_err("Role ID out of range"))?;
            if is_scalar == 0 {
                let scene_pos = if full {
                    value
                } else {
                    *positions
                        .get(value as usize)
                        .ok_or_else(|| PyValueError::new_err("Operand row out of range"))?
                        as i32
                };
                if scene_pos < 0 {
                    return Err(PyValueError::new_err("Operand row is not retained in scene"));
                }
                kinds.push(2);
                locals.push(row_roles.len() as i32);
                row_roles.push(mapped_role);
                row_base_idx.push(*lo + entity_offset + scene_pos);
            } else {
                kinds.push(3);
                locals.push(scalar_roles.len() as i32);
                scalar_roles.push(mapped_role);
                scalar_vals.push(value);
            }
        }
        let n_extras = kinds.len();
        total_rows += (*hi - *lo) as usize + n_extras;
        starts.push(total_rows as i32);
        per_dec.push((*lo, *hi, kinds, locals));
    }

    let mut cursor = base_length;
    let mut pool_offsets = [0i32; 4];
    for (idx, len) in [(1usize, op_ids.len()), (2, row_roles.len()), (3, scalar_roles.len())] {
        if len > 0 {
            pool_offsets[idx] = cursor;
            cursor += len as i32;
        }
    }
    let zero_idx = cursor;
    let cap = rust_scene_capacity(total_rows);
    let refs: Vec<(i32, i32, &[i32], &[i32])> = per_dec
        .iter()
        .map(|(lo, hi, k, l)| (*lo, *hi, k.as_slice(), l.as_slice()))
        .collect();
    let gather = rust_plan_successor_gather_vec(&refs, pool_offsets, zero_idx, cap)
        .map_err(PyValueError::new_err)?;
    Ok((
        op_ids,
        row_roles,
        row_base_idx,
        scalar_roles,
        scalar_vals,
        starts,
        gather.into_pyarray(py),
    ))
}

#[pyfunction]
fn scene_capacity(rows: usize) -> usize {
    rust_scene_capacity(rows)
}

#[pyfunction]
#[allow(clippy::type_complexity)]
fn plan_critic_anchors_native<'py>(
    py: Python<'py>,
    output_spans: Vec<(i32, i32)>,
    entity_offset: i32,
    entries: Vec<Option<(PyRef<'py, PyFrame>, PyRef<'py, PySceneLayout>)>>,
    enemies_section_id: u32,
    map_nodes_section_id: u32,
) -> PyResult<(
    Bound<'py, PyArray1<i32>>,
    Vec<i32>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<i32>>,
    usize,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<u32>>,
    Vec<(usize, Vec<i32>)>,
)> {
    let entry_refs: Vec<_> = entries
        .iter()
        .map(|entry| match entry {
            Some((frame, scene)) => CriticAnchorEntry::new(
                &frame.inner.frame,
                scene.layout_ref(),
                enemies_section_id,
                map_nodes_section_id,
            ),
            None => CriticAnchorEntry::default(),
        })
        .collect();
    let out = rust_plan_critic_anchors_indices(&output_spans, entity_offset, &entry_refs)
        .map_err(PyValueError::new_err)?;
    Ok((
        out.visible_gather.into_pyarray(py),
        out.visible_starts,
        out.enemy_indices.into_pyarray(py),
        out.room_visible_src.into_pyarray(py),
        out.room_order.into_pyarray(py),
        out.hidden_room_count,
        out.hidden_gather.into_pyarray(py),
        out.hidden_map_counts.into_pyarray(py),
        out.hidden_map_local_rows.into_pyarray(py),
        out.hidden_map_nodes,
    ))
}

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
    m.add_class::<PyReadyQueue>()?;

    m.add_function(wrap_pyfunction!(abi_info, m)?)?;
    m.add_function(wrap_pyfunction!(schema_metadata, m)?)?;
    m.add_function(wrap_pyfunction!(crystal_sphere_pick, m)?)?;
    m.add_function(wrap_pyfunction!(training_catalog, m)?)?;
    m.add_function(wrap_pyfunction!(make_test_frame, m)?)?;
    m.add_function(wrap_pyfunction!(encode_public_frame, m)?)?;
    m.add_function(wrap_pyfunction!(spire_pack_csr, m)?)?;
    m.add_function(wrap_pyfunction!(spire_pack_slab_csr, m)?)?;
    m.add_function(wrap_pyfunction!(spire_pack_slab, m)?)?;
    m.add_function(wrap_pyfunction!(spire_relocate, m)?)?;
    m.add_function(wrap_pyfunction!(pack_dynamic_scene, m)?)?;
    m.add_function(wrap_pyfunction!(pack_static_scene_into, m)?)?;
    m.add_function(wrap_pyfunction!(pack_static_actions_direct_into, m)?)?;
    m.add_function(wrap_pyfunction!(pack_static_entities_and_gathers_into, m)?)?;
    m.add_function(wrap_pyfunction!(scene_gather, m)?)?;
    m.add_function(wrap_pyfunction!(plan_critic_anchors_native, m)?)?;
    m.add_function(wrap_pyfunction!(plan_successor_pack_native, m)?)?;
    m.add_function(wrap_pyfunction!(scene_capacity, m)?)?;
    m.add(
        "STATIC_SCENE_BUCKETS",
        PyTuple::new(m.py(), STATIC_SCENE_BUCKETS)?,
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::scene_capacity;

    #[test]
    fn scene_capacity_matches_python_buckets() {
        let cases = [
            (0, 0),
            (1, 32),
            (20, 32),
            (32, 32),
            (33, 64),
            (64, 64),
            (200, 256),
            (300, 384),
            (512, 512),
            (513, 576),
            (1025, 1152),
        ];
        for (rows, expected) in cases {
            assert_eq!(scene_capacity(rows), expected, "rows={rows}");
        }
    }
}
