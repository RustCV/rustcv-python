//! Pure-Rust CPU **DLPack v1.0** Python capsule bridge (`__dlpack__`,
//! `__dlpack_device__`, and `from_dlpack`).
//!
//! Zero-copy export pins the owning `Py<PyMat>` and increments its active
//! export counter so the source `Mat` cannot be reallocated or freed while any
//! downstream consumer (PyTorch, NumPy, JAX, ONNX Runtime) holds the tensor.

use std::ffi::{c_char, c_void, CStr};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use pyo3::exceptions::{PyBufferError, PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use rustcv::core::dlpack::{
    mat_from_dl_tensor, DLDataType, DLDevice, DLDeviceType, DLManagedTensor,
    DLManagedTensorVersioned, DLPackVersion, DLTensor,
};
use rustcv::{Mat, TensorLayout};

use crate::error::to_py_err;
use crate::mat::PyMat;
use crate::types::PyTensorLayout;

const DLTENSOR_NAME: &CStr = c"dltensor";
const USED_DLTENSOR_NAME: &CStr = c"used_dltensor";
const DLTENSOR_VERSIONED_NAME: &CStr = c"dltensor_versioned";
const USED_DLTENSOR_VERSIONED_NAME: &CStr = c"used_dltensor_versioned";

/// Owner context stored in `DLManagedTensor(::Versioned)::manager_ctx`.
struct DlPackOwnerCtx {
    _owner: Py<PyMat>,
    export_count: Arc<AtomicUsize>,
    _shape: Box<[i64]>,
    _strides: Box<[i64]>,
}

impl Drop for DlPackOwnerCtx {
    fn drop(&mut self) {
        self.export_count.fetch_sub(1, Ordering::AcqRel);
    }
}

fn drop_owner_ctx_safely(ctx: Box<DlPackOwnerCtx>) {
    // Guard against capsules finalized during CPython shutdown (`Py_Finalize`),
    // where acquiring the GIL would panic.
    if unsafe { ffi::Py_IsInitialized() } != 0 {
        Python::with_gil(|_py| {
            drop(ctx);
        });
    } else {
        ctx.export_count.fetch_sub(1, Ordering::AcqRel);
        std::mem::forget(ctx);
    }
}

unsafe extern "C" fn dlpack_deleter_v0(managed: *mut DLManagedTensor) {
    if managed.is_null() {
        return;
    }
    let boxed = unsafe { Box::from_raw(managed) };
    if !boxed.manager_ctx.is_null() {
        let ctx = unsafe { Box::from_raw(boxed.manager_ctx as *mut DlPackOwnerCtx) };
        drop_owner_ctx_safely(ctx);
    }
}

unsafe extern "C" fn dlpack_deleter_v1(managed: *mut DLManagedTensorVersioned) {
    if managed.is_null() {
        return;
    }
    let boxed = unsafe { Box::from_raw(managed) };
    if !boxed.manager_ctx.is_null() {
        let ctx = unsafe { Box::from_raw(boxed.manager_ctx as *mut DlPackOwnerCtx) };
        drop_owner_ctx_safely(ctx);
    }
}

unsafe extern "C" fn capsule_destructor_v0(capsule: *mut ffi::PyObject) {
    if capsule.is_null() {
        return;
    }
    let name = unsafe { ffi::PyCapsule_GetName(capsule) };
    if !name.is_null() && unsafe { CStr::from_ptr(name) } == DLTENSOR_NAME {
        let ptr = unsafe { ffi::PyCapsule_GetPointer(capsule, DLTENSOR_NAME.as_ptr()) }
            as *mut DLManagedTensor;
        if !ptr.is_null() {
            if let Some(deleter) = unsafe { (*ptr).deleter } {
                unsafe { deleter(ptr) };
            }
        }
    }
}

unsafe extern "C" fn capsule_destructor_v1(capsule: *mut ffi::PyObject) {
    if capsule.is_null() {
        return;
    }
    let name = unsafe { ffi::PyCapsule_GetName(capsule) };
    if !name.is_null() && unsafe { CStr::from_ptr(name) } == DLTENSOR_VERSIONED_NAME {
        let ptr = unsafe { ffi::PyCapsule_GetPointer(capsule, DLTENSOR_VERSIONED_NAME.as_ptr()) }
            as *mut DLManagedTensorVersioned;
        if !ptr.is_null() {
            if let Some(deleter) = unsafe { (*ptr).deleter } {
                unsafe { deleter(ptr) };
            }
        }
    }
}

type DlTensorParts = (*mut c_void, DLDataType, Box<[i64]>, Box<[i64]>);

fn build_dl_tensor_parts(mat: &Mat) -> PyResult<DlTensorParts> {
    if mat.is_empty() {
        return Err(PyBufferError::new_err(
            "cannot export an empty Mat via DLPack",
        ));
    }
    let elem_bytes = mat.elem_type.byte_size();
    if !mat.step.is_multiple_of(elem_bytes) {
        return Err(PyBufferError::new_err(
            "Mat step is not a multiple of element byte size for DLPack export",
        ));
    }
    let row_stride_elems = (mat.step / elem_bytes) as i64;
    let rows = mat.rows as i64;
    let cols = mat.cols as i64;
    let ch = mat.channels as i64;

    let (shape, strides): (Box<[i64]>, Box<[i64]>) = match mat.layout {
        TensorLayout::Hwc => {
            if ch == 1 {
                (Box::new([rows, cols]), Box::new([row_stride_elems, 1]))
            } else {
                (
                    Box::new([rows, cols, ch]),
                    Box::new([row_stride_elems, ch, 1]),
                )
            }
        }
        TensorLayout::Chw => (
            Box::new([ch, rows, cols]),
            Box::new([rows * row_stride_elems, row_stride_elems, 1]),
        ),
        _ => {
            return Err(PyValueError::new_err(
                "unsupported TensorLayout for DLPack export",
            ));
        }
    };

    let dtype = DLDataType::from_element_type(mat.elem_type);
    let data_ptr = mat.data.as_ptr() as *mut c_void;
    Ok((data_ptr, dtype, shape, strides))
}

/// Export a [`PyMat`] as a zero-copy CPU DLPack PyCapsule (`"dltensor_versioned"`
/// for DLPack v1.0 or legacy `"dltensor"` when `max_version < (1, 0)`).
pub fn export_mat_dlpack<'py>(
    slf: &Bound<'py, PyMat>,
    max_version: Option<(u32, u32)>,
    dl_device: Option<(i32, i32)>,
    copy: Option<bool>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = slf.py();
    if let Some((dev_type, dev_id)) = dl_device {
        if dev_type != DLDeviceType::CPU.0 || dev_id != 0 {
            return Err(PyBufferError::new_err(format!(
                "rustcv only supports CPU DLPack device (1, 0), requested ({dev_type}, {dev_id})"
            )));
        }
    }

    let owner_bound: Bound<'py, PyMat> = if copy == Some(true) {
        let cloned = slf.borrow().inner.clone();
        Bound::new(py, PyMat::from_mat(cloned))?
    } else {
        slf.clone()
    };

    let (data_ptr, dtype, mut shape, mut strides, export_count) = {
        let borrowed = owner_bound.borrow();
        let (data_ptr, dtype, shape, strides) = build_dl_tensor_parts(&borrowed.inner)?;
        (
            data_ptr,
            dtype,
            shape,
            strides,
            Arc::clone(&borrowed.export_count),
        )
    };

    let ndim = shape.len() as i32;
    let shape_ptr = shape.as_mut_ptr();
    let strides_ptr = strides.as_mut_ptr();

    export_count.fetch_add(1, Ordering::AcqRel);
    let ctx = Box::new(DlPackOwnerCtx {
        _owner: owner_bound.unbind(),
        export_count,
        _shape: shape,
        _strides: strides,
    });
    let ctx_ptr = Box::into_raw(ctx) as *mut c_void;

    let dl_tensor = DLTensor {
        data: data_ptr,
        device: DLDevice::cpu(),
        ndim,
        dtype,
        shape: shape_ptr,
        strides: strides_ptr,
        byte_offset: 0,
    };

    let use_versioned = max_version.is_none_or(|(maj, _)| maj >= 1);

    if use_versioned {
        let managed = Box::new(DLManagedTensorVersioned {
            version: DLPackVersion::V1_0,
            manager_ctx: ctx_ptr,
            deleter: Some(dlpack_deleter_v1),
            flags: if copy == Some(true) {
                rustcv::core::dlpack::DLPACK_FLAG_BITMASK_IS_COPIED
            } else {
                0
            },
            dl_tensor,
        });
        let raw_managed = Box::into_raw(managed) as *mut c_void;
        // SAFETY: `raw_managed` is valid, name is NUL-terminated, destructor cleans up if unconsumed.
        let cap = unsafe {
            ffi::PyCapsule_New(
                raw_managed,
                DLTENSOR_VERSIONED_NAME.as_ptr(),
                Some(capsule_destructor_v1),
            )
        };
        if cap.is_null() {
            unsafe { dlpack_deleter_v1(raw_managed as *mut DLManagedTensorVersioned) };
            return Err(PyErr::fetch(py));
        }
        Ok(unsafe { Bound::from_owned_ptr(py, cap) })
    } else {
        let managed = Box::new(DLManagedTensor {
            dl_tensor,
            manager_ctx: ctx_ptr,
            deleter: Some(dlpack_deleter_v0),
        });
        let raw_managed = Box::into_raw(managed) as *mut c_void;
        // SAFETY: `raw_managed` is valid, name is NUL-terminated, destructor cleans up if unconsumed.
        let cap = unsafe {
            ffi::PyCapsule_New(
                raw_managed,
                DLTENSOR_NAME.as_ptr(),
                Some(capsule_destructor_v0),
            )
        };
        if cap.is_null() {
            unsafe { dlpack_deleter_v0(raw_managed as *mut DLManagedTensor) };
            return Err(PyErr::fetch(py));
        }
        Ok(unsafe { Bound::from_owned_ptr(py, cap) })
    }
}

/// Import any Python object supporting `__dlpack__` (PyTorch, NumPy, JAX,
/// ONNX Runtime, or `rustcv.Mat`) into an owned [`PyMat`].
#[pyfunction]
#[pyo3(signature = (ext_tensor, layout = PyTensorLayout::Hwc))]
pub fn from_dlpack(
    py: Python<'_>,
    ext_tensor: &Bound<'_, PyAny>,
    layout: PyTensorLayout,
) -> PyResult<PyMat> {
    let rust_layout: TensorLayout = layout.into();
    let dlpack_fn = ext_tensor.getattr("__dlpack__")?;
    let kwargs = pyo3::types::PyDict::new(py);
    kwargs.set_item("max_version", PyTuple::new(py, [1u32, 0u32])?)?;

    // Try DLPack v1.0 first; fall back to legacy __dlpack__() ONLY if producer rejects max_version with TypeError.
    let capsule = match dlpack_fn.call((), Some(&kwargs)) {
        Ok(cap) => cap,
        Err(err) if err.is_instance_of::<PyTypeError>(py) => dlpack_fn.call0()?,
        Err(err) => return Err(err),
    };

    let cap_ptr = capsule.as_ptr();
    if unsafe { ffi::PyCapsule_CheckExact(cap_ptr) } == 0 {
        return Err(PyTypeError::new_err(
            "DLPack producer __dlpack__() did not return a PyCapsule",
        ));
    }
    let name_ptr: *const c_char = unsafe { ffi::PyCapsule_GetName(cap_ptr) };
    if name_ptr.is_null() {
        return Err(PyValueError::new_err(
            "DLPack producer returned an unnamed PyCapsule",
        ));
    }
    let name = unsafe { CStr::from_ptr(name_ptr) };

    if name == DLTENSOR_VERSIONED_NAME {
        let raw = unsafe { ffi::PyCapsule_GetPointer(cap_ptr, DLTENSOR_VERSIONED_NAME.as_ptr()) }
            as *mut DLManagedTensorVersioned;
        if raw.is_null() {
            return Err(PyErr::fetch(py));
        }
        // Mark capsule as consumed BEFORE touching/deleting raw so destructor cannot double-free.
        if unsafe { ffi::PyCapsule_SetName(cap_ptr, USED_DLTENSOR_VERSIONED_NAME.as_ptr()) } != 0 {
            return Err(PyErr::fetch(py));
        }
        let version_major = unsafe { (*raw).version.major };
        if version_major != 1 {
            if let Some(deleter) = unsafe { (*raw).deleter } {
                unsafe { deleter(raw) };
            }
            return Err(PyValueError::new_err(format!(
                "unsupported DLPack major version {version_major}; expected major version 1"
            )));
        }

        let result = unsafe { mat_from_dl_tensor(&(*raw).dl_tensor, rust_layout) };
        if let Some(deleter) = unsafe { (*raw).deleter } {
            unsafe { deleter(raw) };
        }
        let mat = result.map_err(|e| to_py_err(py, e))?;
        Ok(PyMat::from_mat(mat))
    } else if name == DLTENSOR_NAME {
        let raw = unsafe { ffi::PyCapsule_GetPointer(cap_ptr, DLTENSOR_NAME.as_ptr()) }
            as *mut DLManagedTensor;
        if raw.is_null() {
            return Err(PyErr::fetch(py));
        }
        if unsafe { ffi::PyCapsule_SetName(cap_ptr, USED_DLTENSOR_NAME.as_ptr()) } != 0 {
            return Err(PyErr::fetch(py));
        }

        let result = unsafe { mat_from_dl_tensor(&(*raw).dl_tensor, rust_layout) };
        if let Some(deleter) = unsafe { (*raw).deleter } {
            unsafe { deleter(raw) };
        }
        let mat = result.map_err(|e| to_py_err(py, e))?;
        Ok(PyMat::from_mat(mat))
    } else {
        Err(PyValueError::new_err(format!(
            "unexpected DLPack PyCapsule name '{}'",
            name.to_string_lossy()
        )))
    }
}
