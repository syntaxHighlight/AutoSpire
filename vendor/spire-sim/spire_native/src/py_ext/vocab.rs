//! PyO3 bindings for `PyVocabulary`, schema metadata, catalog inspection, ABI info,
//! and Crystal Sphere helper.

use crate::training::{
    catalog_json, inspect_entity, install,
    schema::{build_default_vocabulary, schema_metadata_json, sha256_hex},
    Vocabulary,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::sync::Arc;

#[pyclass(frozen, name = "PyVocabulary")]
pub struct PyVocabulary {
    pub(super) inner: Arc<Vocabulary>,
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
pub(super) fn abi_info() -> (&'static str, bool) {
    ("spire-native-pyo3-0.30", cfg!(Py_GIL_DISABLED))
}

#[pyfunction]
pub(super) fn schema_metadata() -> &'static str {
    schema_metadata_json()
}

#[pyfunction]
pub(super) fn training_catalog() -> &'static str {
    catalog_json()
}

#[pyfunction]
pub(super) fn crystal_sphere_pick(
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
