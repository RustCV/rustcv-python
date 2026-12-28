//! Structured Python exception hierarchy mapped from [`rustcv::RustCvError`]
//! and [`rustcv_camera::CameraError`].
//!
//! Multiple inheritance is used so callers can catch either RustCV-specific
//! error classes (e.g., `rustcv.InvalidDimensionsError`) or standard Python
//! built-in exceptions (`ValueError`, `MemoryError`, `OSError`,
//! `PermissionError`, `TimeoutError`).

use std::ffi::CStr;

use pyo3::create_exception;
use pyo3::exceptions::{
    PyMemoryError, PyOSError, PyPermissionError, PyRuntimeError, PyTimeoutError, PyValueError,
};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::sync::GILOnceCell;
use pyo3::types::{PyTuple, PyType};
use rustcv::RustCvError;

#[cfg(feature = "camera")]
use rustcv_camera::CameraError;

// Single-base exceptions via PyO3's create_exception! macro.
create_exception!(rustcv._core, PyRustCvError, PyRuntimeError);
create_exception!(rustcv._core, ImageCodecError, PyRustCvError);
create_exception!(rustcv._core, WindowError, PyRustCvError);

create_exception!(rustcv._core, PyCameraError, PyRustCvError);
create_exception!(rustcv._core, DeviceNotFoundError, PyCameraError);
create_exception!(rustcv._core, DeviceBusyError, PyCameraError);
create_exception!(rustcv._core, CameraCancelledError, PyCameraError);
create_exception!(rustcv._core, DeviceDisconnectedError, PyCameraError);
create_exception!(rustcv._core, ControlNotSupportedError, PyCameraError);
create_exception!(rustcv._core, DecodeError, PyCameraError);

// Multiple-inheritance exceptions created once via CPython's PyErr_NewException.
static INVALID_DIMENSIONS_ERR: GILOnceCell<Py<PyType>> = GILOnceCell::new();
static INVALID_ROI_ERR: GILOnceCell<Py<PyType>> = GILOnceCell::new();
static UNSUPPORTED_FORMAT_ERR: GILOnceCell<Py<PyType>> = GILOnceCell::new();
static UNSUPPORTED_CHANNELS_ERR: GILOnceCell<Py<PyType>> = GILOnceCell::new();
static MEMORY_LIMIT_EXCEEDED_ERR: GILOnceCell<Py<PyType>> = GILOnceCell::new();
static RUSTCV_IO_ERR: GILOnceCell<Py<PyType>> = GILOnceCell::new();
static CAMERA_PERMISSION_ERR: GILOnceCell<Py<PyType>> = GILOnceCell::new();
static CAMERA_TIMEOUT_ERR: GILOnceCell<Py<PyType>> = GILOnceCell::new();

fn init_multi_exception<'py>(
    py: Python<'py>,
    cell: &GILOnceCell<Py<PyType>>,
    qualname: &CStr,
    base1: Bound<'py, PyType>,
    base2: Bound<'py, PyType>,
) -> PyResult<Bound<'py, PyType>> {
    let ty = cell.get_or_try_init(py, || -> PyResult<Py<PyType>> {
        let bases = PyTuple::new(py, [base1.into_any(), base2.into_any()])?;
        // SAFETY: `qualname` is a valid NUL-terminated C string, `bases` is a valid
        // Python tuple of exception types, and the GIL is held via `py`.
        let raw = unsafe {
            ffi::PyErr_NewException(qualname.as_ptr(), bases.as_ptr(), std::ptr::null_mut())
        };
        if raw.is_null() {
            return Err(PyErr::fetch(py));
        }
        // SAFETY: `raw` is a newly created owned reference to a PyTypeObject.
        let bound = unsafe { Bound::from_owned_ptr(py, raw) };
        let py_type = bound.downcast_into::<PyType>()?;
        Ok(py_type.unbind())
    })?;
    Ok(ty.bind(py).clone())
}

fn multi_err(py: Python<'_>, cell: &GILOnceCell<Py<PyType>>, msg: String) -> PyErr {
    match cell.get(py) {
        Some(ty) => PyErr::from_type(ty.bind(py).clone(), (msg,)),
        None => PyRustCvError::new_err(msg),
    }
}

/// Register all structured exception classes on the `_core` Python module.
pub fn register_exceptions(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    let rustcv_base = py.get_type::<PyRustCvError>();
    let camera_base = py.get_type::<PyCameraError>();

    m.add("RustCvError", &rustcv_base)?;
    m.add(
        "InvalidDimensionsError",
        init_multi_exception(
            py,
            &INVALID_DIMENSIONS_ERR,
            c"rustcv._core.InvalidDimensionsError",
            rustcv_base.clone(),
            py.get_type::<PyValueError>(),
        )?,
    )?;
    m.add(
        "InvalidRoiError",
        init_multi_exception(
            py,
            &INVALID_ROI_ERR,
            c"rustcv._core.InvalidRoiError",
            rustcv_base.clone(),
            py.get_type::<PyValueError>(),
        )?,
    )?;
    m.add(
        "UnsupportedFormatError",
        init_multi_exception(
            py,
            &UNSUPPORTED_FORMAT_ERR,
            c"rustcv._core.UnsupportedFormatError",
            rustcv_base.clone(),
            py.get_type::<PyValueError>(),
        )?,
    )?;
    m.add(
        "UnsupportedChannelsError",
        init_multi_exception(
            py,
            &UNSUPPORTED_CHANNELS_ERR,
            c"rustcv._core.UnsupportedChannelsError",
            rustcv_base.clone(),
            py.get_type::<PyValueError>(),
        )?,
    )?;
    m.add(
        "MemoryLimitExceededError",
        init_multi_exception(
            py,
            &MEMORY_LIMIT_EXCEEDED_ERR,
            c"rustcv._core.MemoryLimitExceededError",
            rustcv_base.clone(),
            py.get_type::<PyMemoryError>(),
        )?,
    )?;
    m.add("ImageCodecError", py.get_type::<ImageCodecError>())?;
    m.add("WindowError", py.get_type::<WindowError>())?;
    m.add(
        "RustCvIoError",
        init_multi_exception(
            py,
            &RUSTCV_IO_ERR,
            c"rustcv._core.RustCvIoError",
            rustcv_base,
            py.get_type::<PyOSError>(),
        )?,
    )?;

    m.add("CameraError", &camera_base)?;
    m.add("DeviceNotFoundError", py.get_type::<DeviceNotFoundError>())?;
    m.add("DeviceBusyError", py.get_type::<DeviceBusyError>())?;
    m.add(
        "CameraPermissionError",
        init_multi_exception(
            py,
            &CAMERA_PERMISSION_ERR,
            c"rustcv._core.CameraPermissionError",
            camera_base.clone(),
            py.get_type::<PyPermissionError>(),
        )?,
    )?;
    m.add(
        "CameraTimeoutError",
        init_multi_exception(
            py,
            &CAMERA_TIMEOUT_ERR,
            c"rustcv._core.CameraTimeoutError",
            camera_base,
            py.get_type::<PyTimeoutError>(),
        )?,
    )?;
    m.add(
        "CameraCancelledError",
        py.get_type::<CameraCancelledError>(),
    )?;
    m.add(
        "DeviceDisconnectedError",
        py.get_type::<DeviceDisconnectedError>(),
    )?;
    m.add(
        "ControlNotSupportedError",
        py.get_type::<ControlNotSupportedError>(),
    )?;
    m.add("DecodeError", py.get_type::<DecodeError>())?;
    Ok(())
}

/// Convert a [`CameraError`] into its corresponding structured Python exception.
#[cfg(feature = "camera")]
#[allow(dead_code)]
pub fn camera_err_to_py(py: Python<'_>, err: CameraError) -> PyErr {
    let msg = err.to_string();
    match err {
        CameraError::DeviceNotFound(_) => DeviceNotFoundError::new_err(msg),
        CameraError::DeviceBusy => DeviceBusyError::new_err(msg),
        CameraError::PermissionDenied(_) => multi_err(py, &CAMERA_PERMISSION_ERR, msg),
        CameraError::FormatNotSupported | CameraError::ResolutionNotSupported(_, _) => {
            multi_err(py, &UNSUPPORTED_FORMAT_ERR, msg)
        }
        CameraError::BufferAllocationFailed => multi_err(py, &MEMORY_LIMIT_EXCEEDED_ERR, msg),
        CameraError::Timeout => multi_err(py, &CAMERA_TIMEOUT_ERR, msg),
        CameraError::Disconnected(_) => DeviceDisconnectedError::new_err(msg),
        CameraError::Cancelled => CameraCancelledError::new_err(msg),
        CameraError::ControlNotSupported(_) => ControlNotSupportedError::new_err(msg),
        CameraError::DecodeError(_) => DecodeError::new_err(msg),
        CameraError::Io(_) => multi_err(py, &RUSTCV_IO_ERR, msg),
        CameraError::StreamNotStarted | CameraError::EndOfStream => PyCameraError::new_err(msg),
    }
}

/// Convert a [`RustCvError`] into its corresponding structured Python exception.
#[allow(dead_code)]
pub fn to_py_err(py: Python<'_>, err: RustCvError) -> PyErr {
    let msg = err.to_string();
    match err {
        #[cfg(feature = "camera")]
        RustCvError::Camera(ce) => camera_err_to_py(py, ce),
        RustCvError::InvalidDimensions(_) => multi_err(py, &INVALID_DIMENSIONS_ERR, msg),
        RustCvError::InvalidRoi(_) => multi_err(py, &INVALID_ROI_ERR, msg),
        RustCvError::UnsupportedFormat(_) => multi_err(py, &UNSUPPORTED_FORMAT_ERR, msg),
        RustCvError::UnsupportedChannels { .. } => multi_err(py, &UNSUPPORTED_CHANNELS_ERR, msg),
        RustCvError::MemoryLimitExceeded(_) => multi_err(py, &MEMORY_LIMIT_EXCEEDED_ERR, msg),
        RustCvError::ImageCodec(_) => ImageCodecError::new_err(msg),
        RustCvError::Window(_) => WindowError::new_err(msg),
        RustCvError::Io(_) => multi_err(py, &RUSTCV_IO_ERR, msg),
        _ => PyRustCvError::new_err(msg),
    }
}
