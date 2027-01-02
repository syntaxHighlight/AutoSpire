//! PyO3 bindings for `PyFrame`, `PySceneLayout`, `PySceneEncoding`, `PyActionRoutes`,
//! `PySettled`, `PyTrajectory`, `make_test_frame`, and `encode_public_frame`.

use super::numpy_borrow::borrow_1d_typed;
use super::vocab::PyVocabulary;
use crate::training::{
    critic_pack::{
        CRITIC_KIND_ELITE, CRITIC_KIND_EMPTY_DRAW, CRITIC_KIND_MOVES, CRITIC_KIND_NORMAL,
        CRITIC_KIND_ROOMS,
    },
    frame::Frame,
    routes::{
        build_routes, select_rows_raw, ActionRoutesData, OperandColumns, Symbols as RouteSymbols,
    },
    rows::Rows,
    scene::{CompiledEncoding, CompiledLayout, Layout},
    session::{FrameView, Published},
    settle::{settle_native_step, SettledNative},
    trajectory::Trajectory,
};
use numpy::{IntoPyArray, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::sync::Arc;

pub(super) type DecodedSettled = (Option<PySceneLayout>, (u32, u32));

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
            inner: Arc::new(ActionRoutesData {
                operations,
                group_ids,
                groups,
            }),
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
    pub(super) fn from_view(inner: Arc<Published>, view: &FrameView) -> Self {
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
            .ok_or_else(|| {
                PyValueError::new_err("Native frame budget exceeded by scene allocation")
            })?;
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
        let settled = py.detach(move || {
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
            borrow_1d_typed::<i32>(
                py,
                owner,
                g.tag_values.as_ptr() as usize,
                g.tag_values.len(),
            )?,
            borrow_1d_typed::<i32>(py, owner, g.tag_slots.as_ptr() as usize, g.tag_slots.len())?,
            borrow_1d_typed::<i32>(py, owner, g.tag_pos.as_ptr() as usize, g.tag_pos.len())?,
            borrow_1d_typed::<f32>(py, owner, g.tag_mod.as_ptr() as usize, g.tag_mod.len())?,
        )))
    }
}

#[pyclass(frozen, name = "PySceneLayout")]
pub struct PySceneLayout {
    pub(crate) inner: Arc<CompiledLayout>,
    pub(super) frame: Arc<Published>,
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
        0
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
            inner: Arc::clone(self.inner.actor()),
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
        match this.inner.csr(&this.frame.frame) {
            Some(v) => {
                let l = &this.inner.layout;
                let row_count = l.actor_inputs.as_ref().map_or(l.positions.len(), Vec::len);
                Ok(Some((
                    borrow_1d_typed::<u32>(py, slf.as_any(), v.as_ptr() as usize, v.len())?,
                    row_count,
                )))
            }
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
    pub(super) inner: Arc<SettledNative>,
}

#[pymethods]
impl PySettled {
    fn decode(&self, after: &Bound<'_, PyFrame>) -> DecodedSettled {
        decode_settled_native(after, &self.inner)
    }
}

pub(super) fn decode_settled_native(after: &Bound<'_, PyFrame>, s: &SettledNative) -> DecodedSettled {
    let after_scene = s.after_layout.as_ref().map(|layout| PySceneLayout {
        inner: Arc::clone(layout),
        frame: Arc::clone(&after.borrow().inner),
    });
    let p = s.planning;
    (after_scene, (p.public_rows, p.roots))
}

#[pyclass(frozen, name = "PyTrajectory")]
pub struct PyTrajectory {
    pub(super) inner: Arc<Trajectory>,
}

#[pymethods]
impl PyTrajectory {
    fn logps(&self, ordinals: Vec<i32>) -> PyResult<Vec<f64>> {
        self.inner.logps(&ordinals).ok_or_else(|| {
            PyValueError::new_err("Training positions disagree with executed native path")
        })
    }
}

/// Construct a real `Published(Frame)` for tests so test frames execute the exact
/// same `Layout::new` / `CompiledLayout::root` / `settle_step`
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
pub(super) fn make_test_frame(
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
    let inferred_in_combat = in_combat != 0
        || frame
            .sections
            .iter()
            .any(|&[k, n]| k == policy.combat_section && n > 0);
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
pub(super) fn encode_public_frame(vocab: &PyVocabulary, payload_json: &str) -> PyResult<PyFrame> {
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
