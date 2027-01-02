//! Zero-copy NumPy view borrowing (`borrow_1d_typed`, `borrow_2d_typed`),
//! `opt_vec_getter!` macro, and `spire_pack_slab` host-slab packer.

use crate::training::slab::{pack_slab, Column as SlabColumn};
use numpy::npyffi::{get_type_object, npy_intp, NpyTypes, PyArrayObject, PyArray_Descr, PY_ARRAY_API};
use numpy::{Element, PyReadwriteArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Construct a zero-copy read-only 2D C-contiguous NumPy view over `rows * cols` elements of type `T`
/// starting at `address`, anchored to `owner` via `PyArray_SetBaseObject`.
pub(super) fn borrow_2d_typed<'py, T: Element>(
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
pub(super) fn borrow_1d_typed<'py, T: Element>(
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

/// Emit a single `#[pymethods]` impl block containing zero-copy `Vec<T>` and
/// `Option<Vec<T>> -> Option<PyArray1>` getters alongside custom methods.
macro_rules! opt_vec_getter {
    (
        impl $ty:ty {
            vec_getters: [ $( $vec_name:ident : $vec_ty:ty ),* $(,)? ],
            opt_getters: [ $( $opt_name:ident : $opt_ty:ty ),* $(,)? ],
            $( $extra:item )*
        }
    ) => {
        #[pymethods]
        impl $ty {
            $( $extra )*

            $(
                #[getter]
                fn $vec_name<'py>(
                    slf: &Bound<'py, Self>,
                    py: Python<'py>,
                ) -> PyResult<Bound<'py, PyAny>> {
                    let v = &slf.borrow().inner.$vec_name;
                    borrow_1d_typed::<$vec_ty>(py, slf.as_any(), v.as_ptr() as usize, v.len())
                }
            )*

            $(
                #[getter]
                fn $opt_name<'py>(
                    slf: &Bound<'py, Self>,
                    py: Python<'py>,
                ) -> PyResult<Option<Bound<'py, PyAny>>> {
                    let this = slf.borrow();
                    match &this.inner.$opt_name {
                        Some(v) => Ok(Some(borrow_1d_typed::<$opt_ty>(
                            py,
                            slf.as_any(),
                            v.as_ptr() as usize,
                            v.len(),
                        )?)),
                        None => Ok(None),
                    }
                }
            )*
        }
    };
}

pub(super) use opt_vec_getter;

#[pyfunction]
pub(super) fn spire_pack_slab<'py>(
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
