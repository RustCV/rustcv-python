//! Structured Python exception hierarchy mapped from [`rustcv::RustCvError`]
//! and [`rustcv_camera::CameraError`].
//!
//! Multiple inheritance is used so callers can catch either RustCV-specific
//! error classes (e.g., `rustcv.InvalidDimensionsError`) or standard Python
//! built-in exceptions (`ValueError`, `MemoryError`, `OSError`,
//! `FileNotFoundError`, `PermissionError`, `TimeoutError`,
//! `NotImplementedError`).

use std::ffi::CStr;

use pyo3::create_exception;
use pyo3::exceptions::{
    PyFileNotFoundError, PyMemoryError, PyNotImplementedError, PyOSError, PyPermissionError,
    PyRuntimeError, PyTimeoutError, PyValueError,
};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::sync::GILOnceCell;
use pyo3::types::{PyTuple, PyType};
use rustcv::RustCvError as CoreRustCvError;

#[cfg(feature = "camera")]
use rustcv_camera::CameraError as CoreCameraError;

// Single-base exceptions with exact Python `__name__` matching exported names.
create_exception!(rustcv._core, RustCvError, PyRuntimeError);
create_exception!(rustcv._core, ImageCodecError, RustCvError);
create_exception!(rustcv._core, WindowError, RustCvError);

create_exception!(rustcv._core, CameraError, RustCvError);
create_exception!(rustcv._core, DeviceBusyError, CameraError);
create_exception!(rustcv._core, StreamNotStartedError, CameraError);
create_exception!(rustcv._core, EndOfStreamError, CameraError);
create_exception!(rustcv._core, CameraCancelledError, CameraError);
create_exception!(rustcv._core, DeviceDisconnectedError, CameraError);
create_exception!(rustcv._core, DecodeError, CameraError);

// Multiple-inheritance exceptions created once via CPython's PyErr_NewException.
static INVALID_DIMENSIONS_ERR: GILOnceCell<Py<PyType>> = GILOnceCell::new();
static INVALID_ROI_ERR: GILOnceCell<Py<PyType>> = GILOnceCell::new();
static UNSUPPORTED_FORMAT_ERR: GILOnceCell<Py<PyType>> = GILOnceCell::new();
static UNSUPPORTED_CHANNELS_ERR: GILOnceCell<Py<PyType>> = GILOnceCell::new();
static MEMORY_LIMIT_EXCEEDED_ERR: GILOnceCell<Py<PyType>> = GILOnceCell::new();
static RUSTCV_IO_ERR: GILOnceCell<Py<PyType>> = GILOnceCell::new();

static DEVICE_NOT_FOUND_ERR: GILOnceCell<Py<PyType>> = GILOnceCell::new();
static CAMERA_PERMISSION_ERR: GILOnceCell<Py<PyType>> = GILOnceCell::new();
static FORMAT_NOT_SUPPORTED_ERR: GILOnceCell<Py<PyType>> = GILOnceCell::new();
static RESOLUTION_NOT_SUPPORTED_ERR: GILOnceCell<Py<PyType>> = GILOnceCell::new();
static BUFFER_ALLOCATION_FAILED_ERR: GILOnceCell<Py<PyType>> = GILOnceCell::new();
static CAMERA_TIMEOUT_ERR: GILOnceCell<Py<PyType>> = GILOnceCell::new();
static CONTROL_NOT_SUPPORTED_ERR: GILOnceCell<Py<PyType>> = GILOnceCell::new();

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
        None => RustCvError::new_err(msg),
    }
}

fn io_err_to_py(py: Python<'_>, io_err: &std::io::Error, msg: String) -> PyErr {
    match RUSTCV_IO_ERR.get(py) {
        Some(ty) => {
            if let Some(errno) = io_err.raw_os_error() {
                PyErr::from_type(ty.bind(py).clone(), (errno, msg))
            } else {
                PyErr::from_type(ty.bind(py).clone(), (msg,))
            }
        }
        None => RustCvError::new_err(msg),
    }
}

/// Register all structured exception classes on the `_core` Python module.
pub fn register_exceptions(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    let rustcv_base = py.get_type::<RustCvError>();
    let camera_base = py.get_type::<CameraError>();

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
    m.add(
        "DeviceNotFoundError",
        init_multi_exception(
            py,
            &DEVICE_NOT_FOUND_ERR,
            c"rustcv._core.DeviceNotFoundError",
            camera_base.clone(),
            py.get_type::<PyFileNotFoundError>(),
        )?,
    )?;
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
        "FormatNotSupportedError",
        init_multi_exception(
            py,
            &FORMAT_NOT_SUPPORTED_ERR,
            c"rustcv._core.FormatNotSupportedError",
            camera_base.clone(),
            py.get_type::<PyValueError>(),
        )?,
    )?;
    m.add(
        "ResolutionNotSupportedError",
        init_multi_exception(
            py,
            &RESOLUTION_NOT_SUPPORTED_ERR,
            c"rustcv._core.ResolutionNotSupportedError",
            camera_base.clone(),
            py.get_type::<PyValueError>(),
        )?,
    )?;
    m.add(
        "StreamNotStartedError",
        py.get_type::<StreamNotStartedError>(),
    )?;
    m.add("EndOfStreamError", py.get_type::<EndOfStreamError>())?;
    m.add(
        "BufferAllocationFailedError",
        init_multi_exception(
            py,
            &BUFFER_ALLOCATION_FAILED_ERR,
            c"rustcv._core.BufferAllocationFailedError",
            camera_base.clone(),
            py.get_type::<PyMemoryError>(),
        )?,
    )?;
    m.add(
        "CameraTimeoutError",
        init_multi_exception(
            py,
            &CAMERA_TIMEOUT_ERR,
            c"rustcv._core.CameraTimeoutError",
            camera_base.clone(),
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
        init_multi_exception(
            py,
            &CONTROL_NOT_SUPPORTED_ERR,
            c"rustcv._core.ControlNotSupportedError",
            camera_base,
            py.get_type::<PyNotImplementedError>(),
        )?,
    )?;
    m.add("DecodeError", py.get_type::<DecodeError>())?;
    Ok(())
}

/// Convert a [`CoreCameraError`] into its corresponding structured Python exception.
#[cfg(feature = "camera")]
#[allow(dead_code)]
pub fn camera_err_to_py(py: Python<'_>, err: CoreCameraError) -> PyErr {
    let msg = err.to_string();
    match err {
        CoreCameraError::DeviceNotFound(_) => multi_err(py, &DEVICE_NOT_FOUND_ERR, msg),
        CoreCameraError::DeviceBusy => DeviceBusyError::new_err(msg),
        CoreCameraError::PermissionDenied(_) => multi_err(py, &CAMERA_PERMISSION_ERR, msg),
        CoreCameraError::FormatNotSupported => multi_err(py, &FORMAT_NOT_SUPPORTED_ERR, msg),
        CoreCameraError::ResolutionNotSupported(width, height) => {
            let py_err = multi_err(py, &RESOLUTION_NOT_SUPPORTED_ERR, msg);
            let exc = py_err.value(py);
            let _ = exc.setattr("width", width);
            let _ = exc.setattr("height", height);
            py_err
        }
        CoreCameraError::StreamNotStarted => StreamNotStartedError::new_err(msg),
        CoreCameraError::EndOfStream => EndOfStreamError::new_err(msg),
        CoreCameraError::BufferAllocationFailed => {
            multi_err(py, &BUFFER_ALLOCATION_FAILED_ERR, msg)
        }
        CoreCameraError::Timeout => multi_err(py, &CAMERA_TIMEOUT_ERR, msg),
        CoreCameraError::Disconnected(_) => DeviceDisconnectedError::new_err(msg),
        CoreCameraError::Cancelled => CameraCancelledError::new_err(msg),
        CoreCameraError::ControlNotSupported(_) => multi_err(py, &CONTROL_NOT_SUPPORTED_ERR, msg),
        CoreCameraError::DecodeError(_) => DecodeError::new_err(msg),
        CoreCameraError::Io(ref io_err) => io_err_to_py(py, io_err, msg),
    }
}

/// Convert a [`CoreRustCvError`] into its corresponding structured Python exception.
#[allow(dead_code)]
pub fn to_py_err(py: Python<'_>, err: CoreRustCvError) -> PyErr {
    let msg = err.to_string();
    match err {
        #[cfg(feature = "camera")]
        CoreRustCvError::Camera(ce) => camera_err_to_py(py, ce),
        CoreRustCvError::InvalidDimensions(_) => multi_err(py, &INVALID_DIMENSIONS_ERR, msg),
        CoreRustCvError::InvalidRoi(_) => multi_err(py, &INVALID_ROI_ERR, msg),
        CoreRustCvError::UnsupportedFormat(_) => multi_err(py, &UNSUPPORTED_FORMAT_ERR, msg),
        CoreRustCvError::UnsupportedChannels { expected, actual } => {
            let py_err = multi_err(py, &UNSUPPORTED_CHANNELS_ERR, msg);
            let exc = py_err.value(py);
            let _ = exc.setattr("expected", expected);
            let _ = exc.setattr("actual", actual);
            py_err
        }
        CoreRustCvError::MemoryLimitExceeded(_) => multi_err(py, &MEMORY_LIMIT_EXCEEDED_ERR, msg),
        CoreRustCvError::ImageCodec(_) => ImageCodecError::new_err(msg),
        CoreRustCvError::Window(_) => WindowError::new_err(msg),
        CoreRustCvError::Io(ref io_err) => io_err_to_py(py, io_err, msg),
        _ => RustCvError::new_err(msg),
    }
}
