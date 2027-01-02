//! Free-threaded Python 3.14t extension module backed by PyO3 0.30 + rust-numpy 0.30.
//!
//! All PyO3 bindings are isolated behind `#[cfg(feature = "python")]` so pure Rust
//! `cargo test` has zero `libpython` dependency, while `_spire_native.so` declares
//! `gil_used = false` for free-threaded CPython 3.14t.

use crate::training::{
    catalog_json,
    critic_pack::{
        pack_critic_batch_rust, CriticBatchEntry, PackedCriticBatchData, CRITIC_KIND_ELITE,
        CRITIC_KIND_EMPTY_DRAW, CRITIC_KIND_MOVES, CRITIC_KIND_NORMAL, CRITIC_KIND_ROOMS,
    },
    frame::Frame,
    inspect_entity, install,
    rollout::{
        root_uniform_f32, BatchedStart, CompletedSlot, Config as RolloutConfig, ForkSpec,
        NativeActorBatch, Rollout,
    },
    routes::{
        build_routes, select_rows_raw, ActionRoutesData, OperandColumns, Symbols as RouteSymbols,
    },
    rows::Rows,
    scene::{CompiledEncoding, CompiledLayout, Layout},
    schema::{build_default_vocabulary, schema_metadata_json, sha256_hex},
    session::{Published, View as FrameView},
    settle::{settle_native_step, SettledNative},
    slab::{pack_slab, Column as SlabColumn},
    trajectory::Trajectory,
    Vocabulary,
};
use numpy::npyffi::{get_type_object, npy_intp, NpyTypes, PyArrayObject, PyArray_Descr, PY_ARRAY_API};
use numpy::{Element, IntoPyArray, PyReadonlyArray1, PyReadwriteArray1};
use parking_lot::Mutex;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use std::sync::Arc;

/// Construct a zero-copy read-only 2D C-contiguous NumPy view over `rows * cols` elements of type `T`
/// starting at `address`, anchored to `owner` via `PyArray_SetBaseObject`.
fn borrow_2d_typed<'py, T: Element>(
    py: Python<'py>,
    owner: &Bound<'py, PyAny>,
    address: usize,
    rows: usize,
    cols: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let count = rows
        .checked_mul(cols)
        .ok_or_else(|| PyValueError::new_err("Native 2D column size overflow"))?;
    if count > 0 && address == 0 {
        return Err(PyValueError::new_err("Null native column pointer"));
    }
    let d0 = npy_intp::try_from(rows)
        .map_err(|_| PyValueError::new_err("Native column rows exceeds npy_intp"))?;
    let d1 = npy_intp::try_from(cols)
        .map_err(|_| PyValueError::new_err("Native column cols exceeds npy_intp"))?;
    let mut dims: [npy_intp; 2] = [d0, d1];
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
            2,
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

type DecodedSettled = (Option<PySceneLayout>, (u32, u32));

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
        group_ids: Vec<i32>,
        row: (Vec<i32>, Vec<i32>, Vec<i32>),
        preview: (Vec<i32>, Vec<i32>, Vec<i32>),
        scalar: (Vec<i32>, Vec<i32>, Vec<i32>),
        position: (Vec<i32>, Vec<i32>, Vec<i32>),
    ) -> PyResult<Self> {
        if group_ids.len() != operations.len() {
            return Err(PyValueError::new_err("Mismatched action and group counts"));
        }
        let mut count = 0;
        for &group in &group_ids {
            if group < 0 || group > count {
                return Err(PyValueError::new_err("Invalid local action group"));
            }
            count = count.max(group + 1);
        }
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
            inner: Arc::new(ActionRoutesData { operations, group_ids, groups }),
        })
    }

    #[getter]
    fn operations<'py>(slf: &Bound<'py, Self>, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let s = &slf.borrow().inner.operations;
        borrow_1d_typed::<i32>(py, slf.as_any(), s.as_ptr() as usize, s.len())
    }

    #[getter]
    fn group_ids<'py>(slf: &Bound<'py, Self>, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let s = &slf.borrow().inner.group_ids;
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
    pub(crate) scene_kind: u8,
    #[pyo3(get)]
    pub(crate) cleared_act3_first_boss: bool,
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
            scene_kind: view.scene_kind,
            cleared_act3_first_boss: view.cleared_act3_first_boss,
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
    fn ascension(&self) -> u32 {
        self.inner.frame.ascension
    }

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
            + size_of_val(f.action_subtypes.as_slice())
            + size_of_val(f.operands.as_slice())
            + size_of_val(f.critic.as_slice())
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
                f.critic.len() * 4,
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

    fn settle_step(
        slf: &Bound<'_, Self>,
        py: Python<'_>,
        after: &Bound<'_, PyFrame>,
        scene: &PySceneLayout,
        depth: usize,
        command_ordinal: usize,
    ) -> PyResult<DecodedSettled> {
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
            )
        });
        let s = settled.map_err(PyValueError::new_err)?;
        Ok(decode_settled_native(after, &s))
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
        self.inner
            .hidden_map_locals(&self.frame.frame, self.frame.scene_policy.map_nodes_section)
            .len()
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
        &self,
        py: Python<'py>,
    ) -> PyResult<
        Option<(
            Bound<'py, PyAny>,
            Bound<'py, PyAny>,
            Bound<'py, PyAny>,
            Bound<'py, PyAny>,
        )>,
    > {
        let folds = &self.inner.layout.graph.folds;
        if folds.is_empty() {
            return Ok(None);
        }
        let n = folds.len();
        let mut src = Vec::with_capacity(n);
        let mut dst = Vec::with_capacity(n);
        let mut kind = Vec::with_capacity(n);
        let mut pos = Vec::with_capacity(n);
        for &[s, d, k, p] in folds {
            src.push(s);
            dst.push(d);
            kind.push(k);
            pos.push(p);
        }
        Ok(Some((
            src.into_pyarray(py).into_any(),
            dst.into_pyarray(py).into_any(),
            kind.into_pyarray(py).into_any(),
            pos.into_pyarray(py).into_any(),
        )))
    }

    #[allow(clippy::type_complexity)]
    fn tag_columns<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<
        Option<(
            Bound<'py, PyAny>,
            Bound<'py, PyAny>,
            Bound<'py, PyAny>,
            Bound<'py, PyAny>,
        )>,
    > {
        let tags = &self.inner.layout.graph.tags;
        if tags.is_empty() {
            return Ok(None);
        }
        let n = tags.len();
        let mut rows = Vec::with_capacity(n);
        let mut values = Vec::with_capacity(n);
        let mut slots = Vec::with_capacity(n);
        let mut pos = Vec::with_capacity(n);
        for &[r, v, s, p] in tags {
            rows.push(r as i32);
            values.push(v as i32);
            slots.push(s as i32);
            pos.push(p as i32);
        }
        Ok(Some((
            rows.into_pyarray(py).into_any(),
            values.into_pyarray(py).into_any(),
            slots.into_pyarray(py).into_any(),
            pos.into_pyarray(py).into_any(),
        )))
    }
}

#[pyclass(frozen, name = "PySettled")]
pub struct PySettled {
    inner: Arc<SettledNative>,
}

#[pymethods]
impl PySettled {
    fn decode(&self, after: &Bound<'_, PyFrame>) -> DecodedSettled {
        decode_settled_native(after, &self.inner)
    }
}

fn decode_settled_native(after: &Bound<'_, PyFrame>, s: &SettledNative) -> DecodedSettled {
    let after_scene = s.after_layout.as_ref().map(|layout| PySceneLayout {
        inner: Arc::clone(layout),
        frame: Arc::clone(&after.borrow().inner),
    });
    let p = s.planning;
    (after_scene, (p.public_rows, p.roots))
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

    #[pyo3(signature = (rollout_id, forks))]
    #[allow(clippy::type_complexity)]
    fn fork_batch(
        &self,
        rollout_id: u64,
        forks: Vec<(usize, u64, String, usize, u64, i32, f64, f64)>,
    ) -> PyResult<Vec<usize>> {
        let specs: Vec<ForkSpec> = forks
            .into_iter()
            .map(
                |(
                    parent_slot,
                    parent_visible_key,
                    child_run_id,
                    child_group_slot,
                    child_policy_seed,
                    alt_ordinal,
                    alt_logp,
                    fork_p0,
                )| ForkSpec {
                    parent_slot,
                    parent_visible_key,
                    child_run_id,
                    child_group_slot,
                    child_policy_seed,
                    alt_ordinal,
                    alt_logp,
                    fork_p0,
                },
            )
            .collect();
        self.inner
            .fork_batch(rollout_id, &specs)
            .map_err(PyRuntimeError::new_err)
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

#[derive(FromPyObject)]
enum CharIndexArg {
    /// Fixed 6-element expert table ordered by canonical character slot:
    /// `[Ironclad, Silent, Defect, Regent, Necrobinder, Fool]`.
    Table([i32; 6]),
    /// Name-keyed mapping (converted once per call into a fixed 6-slot table).
    Map(std::collections::HashMap<String, i32>),
}

fn resolve_char_ids(
    arg: &CharIndexArg,
    items: &[crate::training::rollout::NativeActorBatchItem],
) -> PyResult<Vec<i32>> {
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
                if let Some(slot) = crate::training::rollout::canonical_character_index(k) {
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
        self.inner.items.iter().map(|it| it.frame.frame.ascension).collect()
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

    #[getter]
    fn max_scene_len(&self) -> usize {
        self.inner
            .items
            .iter()
            .map(|it| {
                let actor = &it.layout.actor;
                1 + actor.outputs.as_ref().map_or(actor.row_count, Vec::len)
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
        let mut out_action_groups = views[action_off + 1].extract::<PyReadwriteArray1<'py, i32>>()?;
        let mut out_action_refs = views[action_off + 2].extract::<PyReadwriteArray1<'py, i32>>()?;
        let mut out_action_scalars = views[action_off + 3].extract::<PyReadwriteArray1<'py, f32>>()?;
        let mut out_decision_scene_kinds =
            views[action_off + 4].extract::<PyReadwriteArray1<'py, i32>>()?;
        let mut out_summary_indices = views[action_off + 5].extract::<PyReadwriteArray1<'py, i32>>()?;
        let mut out_draws = views[action_off + 6].extract::<PyReadwriteArray1<'py, f32>>()?;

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
                    let bf = rec.before_frame.as_ref().map(|(f, v)| {
                        PyFrame::from_view(Arc::clone(f), v)
                    });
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
/// same `Layout::new` / `Storage::root` / `settle_step`
/// / `pack_critic_batch_native` code paths as production frames.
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
    scene_kind = None,
    cleared_act3_first_boss = None,
    map_reachable = None,
    ascension = 0,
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
    critic: Option<Vec<Vec<u32>>>,
    act: u32,
    floor: u32,
    outcome: u32,
    in_combat: u32,
    player_hp_fraction: f32,
    scene_kind: Option<u8>,
    cleared_act3_first_boss: Option<bool>,
    map_reachable: Option<Vec<bool>>,
    ascension: u32,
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
        let mut parsed = Vec::with_capacity(cr.len());
        for row in cr {
            match row.as_slice() {
                &[k, a, b] => parsed.push([k, a, b, 0]),
                &[k, a, b, c] => parsed.push([k, a, b, c]),
                _ => {
                    return Err(PyValueError::new_err(
                        "Each critic row must have 3 or 4 unsigned integers",
                    ));
                }
            }
        }
        frame.critic = parsed;
    }
    let policy = vocab.inner.scene_policy();
    let inferred_in_combat =
        in_combat != 0 || frame.sections.iter().any(|&[k, n]| k == policy.combat_section && n > 0);
    let resolved_scene_kind = match scene_kind {
        Some(k) if k <= 3 => k,
        Some(_) => return Err(PyValueError::new_err("scene_kind must be in 0..=3")),
        None => {
            if inferred_in_combat {
                0
            } else if frame
                .operations
                .contains(&crate::training::schema::Operation::Travel.as_u32())
            {
                2
            } else {
                let card_select_ops = [
                    crate::training::schema::Operation::SelectOne.as_u32(),
                    crate::training::schema::Operation::TakeCardReward.as_u32(),
                    crate::training::schema::Operation::SelectBundle.as_u32(),
                ];
                let sel_sec = crate::training::schema::Section::Selection.as_u32();
                if frame.operations.iter().any(|op| card_select_ops.contains(op))
                    || frame.sections.iter().any(|&[k, n]| k == sel_sec && n > 0)
                {
                    1
                } else {
                    3
                }
            }
        }
    };
    let resolved_cleared_act3 = cleared_act3_first_boss.unwrap_or(outcome == 1);
    frame.in_combat = inferred_in_combat;
    frame.ascension = ascension;
    frame.scene_kind = resolved_scene_kind;
    frame.cleared_act3_first_boss = resolved_cleared_act3;
    frame.map_reachable = map_reachable.map(Arc::new);
    let published = Published::from_test_frame(frame, policy);
    Ok(PyFrame {
        inner: published,
        act,
        floor,
        outcome,
        in_combat,
        scene_kind: resolved_scene_kind,
        cleared_act3_first_boss: resolved_cleared_act3,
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
    let v = &vocab.inner;
    let frame = crate::training::frame::encode_public_json(payload_json, v)
        .map_err(PyValueError::new_err)?;
    let act = frame.act;
    let floor = frame.floor;
    let outcome = frame.outcome;
    let in_combat = u32::from(frame.in_combat);
    let scene_kind = frame.scene_kind;
    let cleared_act3_first_boss = frame.cleared_act3_first_boss;
    let player_hp_fraction = frame.player_hp_fraction;
    let published = Published::from_test_frame(frame, v.scene_policy());
    Ok(PyFrame {
        inner: published,
        act,
        floor,
        outcome,
        in_combat,
        scene_kind,
        cleared_act3_first_boss,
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

#[pyclass(frozen, name = "PyPackedCriticBatch")]
pub struct PyPackedCriticBatch {
    inner: PackedCriticBatchData,
}

#[pymethods]
impl PyPackedCriticBatch {
    #[getter]
    fn visible_gather<'py>(slf: &Bound<'py, Self>, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let v = &slf.borrow().inner.visible_gather;
        borrow_1d_typed::<i32>(py, slf.as_any(), v.as_ptr() as usize, v.len())
    }

    #[getter]
    fn visible_starts(&self) -> Vec<i32> {
        self.inner.visible_starts.clone()
    }

    #[getter]
    fn enemy_indices<'py>(slf: &Bound<'py, Self>, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let v = &slf.borrow().inner.enemy_indices;
        borrow_1d_typed::<i32>(py, slf.as_any(), v.as_ptr() as usize, v.len())
    }

    #[getter]
    fn room_visible_src<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let v = &slf.borrow().inner.room_visible_src;
        borrow_1d_typed::<i32>(py, slf.as_any(), v.as_ptr() as usize, v.len())
    }

    #[getter]
    fn room_order<'py>(slf: &Bound<'py, Self>, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let v = &slf.borrow().inner.room_order;
        borrow_1d_typed::<i32>(py, slf.as_any(), v.as_ptr() as usize, v.len())
    }

    #[getter]
    fn hidden_room_count(&self) -> usize {
        self.inner.hidden_room_count
    }

    #[getter]
    fn hidden_gather<'py>(slf: &Bound<'py, Self>, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let v = &slf.borrow().inner.hidden_gather;
        borrow_1d_typed::<i32>(py, slf.as_any(), v.as_ptr() as usize, v.len())
    }

    #[getter]
    fn hidden_map_counts<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let v = &slf.borrow().inner.hidden_map_counts;
        borrow_1d_typed::<i32>(py, slf.as_any(), v.as_ptr() as usize, v.len())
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
    fn lengths<'py>(slf: &Bound<'py, Self>, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let v = &slf.borrow().inner.lengths;
        borrow_1d_typed::<i32>(py, slf.as_any(), v.as_ptr() as usize, v.len())
    }

    #[getter]
    fn starts<'py>(slf: &Bound<'py, Self>, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let v = &slf.borrow().inner.starts;
        borrow_1d_typed::<i32>(py, slf.as_any(), v.as_ptr() as usize, v.len())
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

    #[getter]
    fn public_slots<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        let this = slf.borrow();
        match &this.inner.public_slots {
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
    fn draw_cards<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        let this = slf.borrow();
        match &this.inner.draw_cards {
            Some(v) => Ok(Some(borrow_1d_typed::<u32>(
                py,
                slf.as_any(),
                v.as_ptr() as usize,
                v.len(),
            )?)),
            None => Ok(None),
        }
    }

    #[getter]
    fn draw_levels<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        let this = slf.borrow();
        match &this.inner.draw_levels {
            Some(v) => Ok(Some(borrow_1d_typed::<u32>(
                py,
                slf.as_any(),
                v.as_ptr() as usize,
                v.len(),
            )?)),
            None => Ok(None),
        }
    }

    #[getter]
    fn draw_positions<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        let this = slf.borrow();
        match &this.inner.draw_positions {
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
    fn draw_next_turn<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        let this = slf.borrow();
        match &this.inner.draw_next_turn {
            Some(v) => Ok(Some(borrow_1d_typed::<u8>(
                py,
                slf.as_any(),
                v.as_ptr() as usize,
                v.len(),
            )?)),
            None => Ok(None),
        }
    }

    #[getter]
    fn encounter_ids<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        let this = slf.borrow();
        match &this.inner.encounter_ids {
            Some(v) => Ok(Some(borrow_1d_typed::<u32>(
                py,
                slf.as_any(),
                v.as_ptr() as usize,
                v.len(),
            )?)),
            None => Ok(None),
        }
    }

    #[getter]
    fn encounter_positions<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        let this = slf.borrow();
        match &this.inner.encounter_positions {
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
    fn enemy_local_rows<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        let this = slf.borrow();
        match &this.inner.enemy_local_rows {
            Some(v) => Ok(Some(borrow_1d_typed::<u32>(
                py,
                slf.as_any(),
                v.as_ptr() as usize,
                v.len(),
            )?)),
            None => Ok(None),
        }
    }

    #[getter]
    fn enemy_moves<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        let this = slf.borrow();
        match &this.inner.enemy_moves {
            Some(v) => Ok(Some(borrow_1d_typed::<u32>(
                py,
                slf.as_any(),
                v.as_ptr() as usize,
                v.len(),
            )?)),
            None => Ok(None),
        }
    }

    #[getter]
    fn room_local_rows<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        let this = slf.borrow();
        match &this.inner.room_local_rows {
            Some(v) => Ok(Some(borrow_1d_typed::<u32>(
                py,
                slf.as_any(),
                v.as_ptr() as usize,
                v.len(),
            )?)),
            None => Ok(None),
        }
    }

    #[getter]
    fn room_kinds<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        let this = slf.borrow();
        match &this.inner.room_kinds {
            Some(v) => Ok(Some(borrow_1d_typed::<u8>(
                py,
                slf.as_any(),
                v.as_ptr() as usize,
                v.len(),
            )?)),
            None => Ok(None),
        }
    }

    #[getter]
    fn room_event_ids<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        let this = slf.borrow();
        match &this.inner.room_event_ids {
            Some(v) => Ok(Some(borrow_1d_typed::<u32>(
                py,
                slf.as_any(),
                v.as_ptr() as usize,
                v.len(),
            )?)),
            None => Ok(None),
        }
    }

    #[getter]
    fn private_slots<'py>(slf: &Bound<'py, Self>, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let v = &slf.borrow().inner.private_slots;
        borrow_1d_typed::<i32>(py, slf.as_any(), v.as_ptr() as usize, v.len())
    }

    #[getter]
    fn private_kinds<'py>(slf: &Bound<'py, Self>, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let v = &slf.borrow().inner.private_kinds;
        borrow_1d_typed::<i32>(py, slf.as_any(), v.as_ptr() as usize, v.len())
    }
}

/// Single-pass Rust Critic anchors + private batch + direct hidden-map CSR packer.
#[pyfunction]
fn pack_critic_batch_native<'py>(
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
                let hm_locals = scene.inner.hidden_map_locals(f, map_nodes_section_id);
                CriticBatchEntry {
                    frame: f,
                    layout: scene.layout_ref(),
                    hidden_map_locals: hm_locals,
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
#[pyfunction]
fn pack_actor_critic_batches_native<'py>(
    batches: Vec<PyRef<'py, PyActorBatch>>,
    output_spans: Vec<(i32, i32)>,
    entity_offset: i32,
    enemies_section_id: u32,
    map_nodes_section_id: u32,
) -> PyResult<PyPackedCriticBatch> {
    let total: usize = batches.iter().map(|b| b.inner.items.len()).sum();
    let mut entry_refs: Vec<Option<CriticBatchEntry<'_>>> = Vec::with_capacity(total);
    for batch in &batches {
        for it in &batch.inner.items {
            let f = &it.frame.frame;
            let hm_locals = it.layout.hidden_map_locals(f, map_nodes_section_id);
            entry_refs.push(Some(CriticBatchEntry {
                frame: f,
                layout: &it.layout.layout,
                hidden_map_locals: hm_locals,
                is_numeric: &it.frame.scene_policy.is_numeric,
            }));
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

#[pyclass(frozen)]
struct PyDynamicV8Batch {
    inner: crate::training::v8_pack::DynamicV8Batch,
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
            crate::training::v8_pack::V8_CAT_SLOTS,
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
            crate::training::v8_pack::V8_NUM_SLOTS,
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
            crate::training::v8_pack::V8_NUM_SLOTS,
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
            crate::training::v8_pack::V8_TAG_SLOTS,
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
            crate::training::v8_pack::V8_TAG_SLOTS,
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
            crate::training::v8_pack::V8_TAG_SLOTS,
        )
    }

    #[getter]
    fn summary_scene_kinds<'py>(slf: &Bound<'py, Self>, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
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
            crate::training::v8_pack::V8_ACTION_REF_SLOTS,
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
            crate::training::v8_pack::V8_ACTION_SCALAR_DIM,
        )
    }

    #[getter]
    fn decision_scene_kinds<'py>(slf: &Bound<'py, Self>, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let v = &slf.borrow().inner.decision_scene_kinds;
        borrow_1d_typed::<i32>(py, slf.as_any(), v.as_ptr() as usize, v.len())
    }

    #[getter]
    fn summary_indices<'py>(slf: &Bound<'py, Self>, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let v = &slf.borrow().inner.summary_indices;
        borrow_1d_typed::<i32>(py, slf.as_any(), v.as_ptr() as usize, v.len())
    }
}

/// Compile a dynamic sequence of `(PyFrame, PySceneLayout, is_policy)` entries into V8 rectangular tensors.
#[pyfunction]
fn pack_v8_batch<'py>(
    entries: Vec<(PyRef<'py, PyFrame>, PyRef<'py, PySceneLayout>, bool)>,
) -> PyResult<PyDynamicV8Batch> {
    let mut items = Vec::with_capacity(entries.len());
    let mut flags = Vec::with_capacity(entries.len());
    for (frame, scene, is_policy) in &entries {
        items.push(crate::training::v8_pack::V8Item {
            frame: &frame.inner.frame,
            layout: scene.layout_ref(),
            policy: &frame.inner.scene_policy,
            routes: scene.inner.routes.as_deref(),
            scene_kind: i32::from(frame.inner.frame.scene_kind),
            draw_uniform: -1.0f32,
        });
        flags.push(*is_policy);
    }
    let inner = crate::training::v8_pack::pack_dynamic_v8_batch(&items, &flags)
        .map_err(PyValueError::new_err)?;
    Ok(PyDynamicV8Batch { inner })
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
