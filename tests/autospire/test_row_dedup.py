import subprocess
import sys
import sysconfig
from importlib.util import find_spec

import numpy as np
import pytest

from autospire.mlx_model.inputs import (
    EntityTokenPreparation,
    EntityVocabulary,
    ModelInputError,
    PreparedRecordColumns,
)
from autospire.mlx_model.row_dedup import numba_metrics


def _rows() -> PreparedRecordColumns:
    fields = np.array([9, 4, 9, 9, 9, 4, 9, 9], dtype=np.int32)
    categorical = np.zeros(8, dtype=np.int32)
    position = np.zeros(8, dtype=np.float32)
    value = np.array([0.0, 0.0, -0.0, 0.0, 0.0, 0.0, -0.0, 0.0], dtype=np.float32)
    presence = np.ones((8, 8), dtype=np.bool_)
    presence[[3, 7], 7] = False
    columns = (fields, categorical, categorical, position, categorical, categorical, categorical, value)
    for array in (*columns, presence):
        array.setflags(write=False)
    return PreparedRecordColumns(columns, presence)


def _vocabulary() -> EntityVocabulary:
    return EntityVocabulary.from_catalog({"definitions": [], "accepted_tag_vocabulary": []}, "a" * 64)


def test_unsupported_backend_is_rejected_without_changing_the_default() -> None:
    preparation = EntityTokenPreparation(_vocabulary())
    with pytest.raises(ModelInputError, match="Unsupported host preparation backend"):
        preparation.set_backend("unknown")
    assert preparation.backend == "numpy"
    distinct = _rows().distinct_rows(4)
    assert distinct is not None
    assert distinct[1].tolist() == [0, 1, 2, 3, 0, 1, 2, 3]


@pytest.mark.skipif(sysconfig.get_config_var("Py_GIL_DISABLED") != 1, reason="requires free-threaded CPython")
def test_numpy_import_is_lazy_and_requesting_missing_numba_fails() -> None:
    program = """
import sys
from autospire.mlx_model.inputs import EntityTokenPreparation, EntityVocabulary
from autospire.mlx_model.row_dedup import numba_metrics

vocabulary = EntityVocabulary.from_catalog({"definitions": [], "accepted_tag_vocabulary": []}, "a" * 64)
preparation = EntityTokenPreparation(vocabulary)
assert preparation.backend == "numpy"
assert "numba" not in sys.modules and "llvmlite" not in sys.modules
assert not numba_metrics()["loaded"]
sys.modules["numba"] = None
try:
    preparation.set_backend("numba")
except RuntimeError as error:
    assert "cpu-jit extra" in str(error), str(error)
else:
    raise AssertionError("Numba was selected without its optional dependency")
assert preparation.backend == "numpy"
assert not numba_metrics()["loaded"]
"""
    result = subprocess.run((sys.executable, "-c", program), capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


@pytest.mark.skipif(sysconfig.get_config_var("Py_GIL_DISABLED") != 1, reason="requires free-threaded CPython")
def test_numba_preserves_first_rows_bits_presence_and_admission() -> None:
    if find_spec("numba") is None:
        pytest.skip("the cpu-jit extra is not installed")
    assert not sys._is_gil_enabled()
    vocabulary = _vocabulary()
    default = EntityTokenPreparation(vocabulary)
    jit = EntityTokenPreparation(vocabulary, backend="numba")
    assert jit.backend == "numba" and jit.vocabulary_id == default.vocabulary_id
    assert numba_metrics()["loaded"] and not numba_metrics()["gil_enabled"]
    rows = _rows()
    for limit, eligible in ((0, False), (3, False), (4, True), (12, True)):
        baseline = rows.distinct_rows(limit, backend=default.backend)
        candidate = rows.distinct_rows(limit, backend=jit.backend)
        assert (baseline is not None) == eligible == (candidate is not None)
        if baseline is None or candidate is None:
            continue
        representatives, inverse = candidate
        assert representatives.columns[0].tolist() == [9, 4, 9, 9]
        assert representatives.columns[7].view(np.uint32).tolist() == [0, 0, 0x80000000, 0]
        assert representatives.present[:, 7].tolist() == [True, True, True, False]
        assert inverse.dtype == np.int32 and inverse.tolist() == [0, 1, 2, 3, 0, 1, 2, 3]
        for actual, expected in zip((*representatives.columns, representatives.present, inverse),
                                    (*baseline[0].columns, baseline[0].present, baseline[1]), strict=True):
            assert actual.dtype == expected.dtype and actual.tobytes() == expected.tobytes()
            assert not actual.flags.writeable
        np.testing.assert_array_equal(representatives.present[inverse], rows.present)
        for actual, original in zip(representatives.columns, rows.columns, strict=True):
            assert actual[inverse].tobytes() == original.tobytes()

    assert rows.select(slice(0, 0)).distinct_rows(0, backend=jit.backend) is not None
    metrics = numba_metrics()
    assert not metrics["gil_enabled"] and not sys._is_gil_enabled()
    load_seconds, first_call_seconds = metrics["load_seconds"], metrics["first_call_seconds"]
    assert isinstance(load_seconds, float) and load_seconds >= 0
    assert isinstance(first_call_seconds, float) and first_call_seconds >= 0
