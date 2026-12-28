//! Python bindings for [`rustcv::videoio`], [`rustcv_camera`], and
//! [`rustcv_simulation`] (`VideoCapture`, `CameraConfig`, `CancelHandle`,
//! `DeviceInfo`, `StreamStats`, `SimulatedCamera`).

use std::time::Duration;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rustcv::{Mat, VideoCapture};
use rustcv_camera::{
    CameraConfig, CameraMode, CancelHandle, ClockDomain, DeviceInfo, FrameDecodeLimits,
    PermissionStatus, PixelFormat, StreamStats,
};

#[cfg(feature = "simulation")]
use rustcv_simulation::{Pattern, SimulatedCamera};

use crate::buffer::SendMatMutPtr;
use crate::error::to_py_err;
use crate::mat::PyMat;

/// Raw pointer wrapper to execute synchronous `VideoCapture` methods on the
/// owning OS thread while releasing the Python GIL (`py.allow_threads`).
///
/// # Safety
/// `PyVideoCapture` is `#[pyclass(unsendable)]`, and `py.allow_threads` runs
/// synchronously on the exact same OS thread while the `PyRefMut` remains alive.
struct SendCapturePtr(*mut VideoCapture);
unsafe impl Send for SendCapturePtr {}
impl SendCapturePtr {
    unsafe fn as_mut(&mut self) -> &mut VideoCapture {
        unsafe { &mut *self.0 }
    }
}

#[pyclass(name = "PixelFormat", eq, eq_int, hash, frozen)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PyPixelFormat {
    Mjpeg = 0,
    Yuyv = 1,
    Nv12 = 2,
    Bgr24 = 3,
    Rgb24 = 4,
    Bgra32 = 5,
    Y16 = 6,
    P010 = 7,
}

impl From<PyPixelFormat> for PixelFormat {
    fn from(v: PyPixelFormat) -> Self {
        match v {
            PyPixelFormat::Mjpeg => PixelFormat::Mjpeg,
            PyPixelFormat::Yuyv => PixelFormat::Yuyv,
            PyPixelFormat::Nv12 => PixelFormat::Nv12,
            PyPixelFormat::Bgr24 => PixelFormat::Bgr24,
            PyPixelFormat::Rgb24 => PixelFormat::Rgb24,
            PyPixelFormat::Bgra32 => PixelFormat::Bgra32,
            PyPixelFormat::Y16 => PixelFormat::Y16,
            PyPixelFormat::P010 => PixelFormat::P010,
        }
    }
}

impl From<PixelFormat> for PyPixelFormat {
    fn from(v: PixelFormat) -> Self {
        match v {
            PixelFormat::Mjpeg => PyPixelFormat::Mjpeg,
            PixelFormat::Yuyv => PyPixelFormat::Yuyv,
            PixelFormat::Nv12 => PyPixelFormat::Nv12,
            PixelFormat::Bgr24 => PyPixelFormat::Bgr24,
            PixelFormat::Rgb24 => PyPixelFormat::Rgb24,
            PixelFormat::Bgra32 => PyPixelFormat::Bgra32,
            PixelFormat::Y16 => PyPixelFormat::Y16,
            PixelFormat::P010 => PyPixelFormat::P010,
            PixelFormat::Other(_) => PyPixelFormat::Mjpeg,
        }
    }
}

#[pymethods]
impl PyPixelFormat {
    #[allow(clippy::wrong_self_convention)]
    fn to_fourcc(&self) -> u32 {
        PixelFormat::from(*self).to_fourcc()
    }

    fn fourcc_str(&self) -> String {
        PixelFormat::from(*self).fourcc_str()
    }
}

#[pyclass(name = "PermissionStatus", eq, eq_int, hash, frozen)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PyPermissionStatus {
    Granted = 0,
    Denied = 1,
    NotDetermined = 2,
    Restricted = 3,
}

impl From<PermissionStatus> for PyPermissionStatus {
    fn from(v: PermissionStatus) -> Self {
        match v {
            PermissionStatus::Granted => PyPermissionStatus::Granted,
            PermissionStatus::Denied => PyPermissionStatus::Denied,
            PermissionStatus::NotDetermined => PyPermissionStatus::NotDetermined,
            PermissionStatus::Restricted => PyPermissionStatus::Restricted,
            _ => PyPermissionStatus::NotDetermined,
        }
    }
}

#[pyclass(name = "ClockDomain", eq, eq_int, hash, frozen)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PyClockDomain {
    Monotonic = 0,
    StreamRelative = 1,
    HardwareSync = 2,
    Unknown = 3,
}

impl From<ClockDomain> for PyClockDomain {
    fn from(v: ClockDomain) -> Self {
        match v {
            ClockDomain::Monotonic => PyClockDomain::Monotonic,
            ClockDomain::StreamRelative => PyClockDomain::StreamRelative,
            ClockDomain::HardwareSync => PyClockDomain::HardwareSync,
            _ => PyClockDomain::Unknown,
        }
    }
}

#[pyclass(name = "CameraMode")]
#[derive(Clone, Debug)]
pub struct PyCameraMode {
    inner: CameraMode,
}

#[pymethods]
impl PyCameraMode {
    #[getter]
    fn width(&self) -> u32 {
        self.inner.width
    }

    #[getter]
    fn height(&self) -> u32 {
        self.inner.height
    }

    #[getter]
    fn min_fps(&self) -> u32 {
        self.inner.min_fps
    }

    #[getter]
    fn max_fps(&self) -> u32 {
        self.inner.max_fps
    }

    #[getter]
    fn pixel_format(&self) -> String {
        self.inner.pixel_format.fourcc_str()
    }

    fn __repr__(&self) -> String {
        format!(
            "CameraMode({}x{} {} {}..={} fps)",
            self.inner.width,
            self.inner.height,
            self.inner.pixel_format.fourcc_str(),
            self.inner.min_fps,
            self.inner.max_fps
        )
    }
}

#[pyclass(name = "DeviceInfo")]
#[derive(Clone, Debug)]
pub struct PyDeviceInfo {
    inner: DeviceInfo,
}

#[pymethods]
impl PyDeviceInfo {
    #[getter]
    fn index(&self) -> u32 {
        self.inner.index
    }

    #[getter]
    fn name(&self) -> &str {
        &self.inner.name
    }

    #[getter]
    fn id(&self) -> &str {
        &self.inner.id
    }

    #[getter]
    fn bus_info(&self) -> Option<&str> {
        self.inner.bus_info.as_deref()
    }

    #[getter]
    fn supported_modes(&self) -> Vec<PyCameraMode> {
        self.inner
            .supported_modes
            .iter()
            .cloned()
            .map(|m| PyCameraMode { inner: m })
            .collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "DeviceInfo(index={}, name={:?}, id={:?})",
            self.inner.index, self.inner.name, self.inner.id
        )
    }
}

#[pyclass(name = "FrameDecodeLimits", eq)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PyFrameDecodeLimits {
    inner: FrameDecodeLimits,
}

#[pymethods]
impl PyFrameDecodeLimits {
    #[new]
    #[pyo3(signature = (max_width = 16_384, max_height = 16_384, max_output_bytes = 256 * 1024 * 1024))]
    fn new(max_width: u32, max_height: u32, max_output_bytes: usize) -> Self {
        Self {
            inner: FrameDecodeLimits {
                max_width,
                max_height,
                max_output_bytes,
            },
        }
    }

    #[getter]
    fn max_width(&self) -> u32 {
        self.inner.max_width
    }

    #[getter]
    fn max_height(&self) -> u32 {
        self.inner.max_height
    }

    #[getter]
    fn max_output_bytes(&self) -> usize {
        self.inner.max_output_bytes
    }
}

#[pyclass(name = "CameraConfig")]
#[derive(Clone, Debug)]
pub struct PyCameraConfig {
    inner: CameraConfig,
}

#[pymethods]
impl PyCameraConfig {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        width = None,
        height = None,
        fps = None,
        max_fps = false,
        pixel_format = None,
        buffer_count = 5,
        timeout_s = None,
        decode_limits = None
    ))]
    fn new(
        width: Option<u32>,
        height: Option<u32>,
        fps: Option<u32>,
        max_fps: bool,
        pixel_format: Option<PyPixelFormat>,
        buffer_count: u32,
        timeout_s: Option<f64>,
        decode_limits: Option<PyFrameDecodeLimits>,
    ) -> PyResult<Self> {
        let mut cfg = CameraConfig::new().buffer_count(buffer_count);
        match (width, height) {
            (Some(w), Some(h)) => cfg = cfg.resolution(w, h),
            (None, None) => {}
            _ => {
                return Err(PyValueError::new_err(
                    "width and height must both be specified or both omitted",
                ));
            }
        }
        if max_fps {
            cfg = cfg.max_fps();
        } else if let Some(f) = fps {
            cfg = cfg.fps(f);
        }
        if let Some(pf) = pixel_format {
            cfg = cfg.pixel_format(pf.into());
        }
        if let Some(secs) = timeout_s {
            if !secs.is_finite() || secs < 0.0 {
                return Err(PyValueError::new_err(
                    "timeout_s must be a finite non-negative float",
                ));
            }
            cfg = cfg.timeout(Duration::from_secs_f64(secs));
        }
        if let Some(lim) = decode_limits {
            cfg = cfg.decode_limits(lim.inner);
        }
        Ok(Self { inner: cfg })
    }

    fn resolution(&self, width: u32, height: u32) -> Self {
        Self {
            inner: self.inner.clone().resolution(width, height),
        }
    }

    fn fps(&self, fps: u32) -> Self {
        Self {
            inner: self.inner.clone().fps(fps),
        }
    }

    fn max_fps(&self) -> Self {
        Self {
            inner: self.inner.clone().max_fps(),
        }
    }

    fn pixel_format(&self, pf: PyPixelFormat) -> Self {
        Self {
            inner: self.inner.clone().pixel_format(pf.into()),
        }
    }

    fn buffer_count(&self, count: u32) -> Self {
        Self {
            inner: self.inner.clone().buffer_count(count),
        }
    }

    fn timeout(&self, seconds: f64) -> PyResult<Self> {
        if !seconds.is_finite() || seconds < 0.0 {
            return Err(PyValueError::new_err(
                "seconds must be a finite non-negative float",
            ));
        }
        Ok(Self {
            inner: self.inner.clone().timeout(Duration::from_secs_f64(seconds)),
        })
    }

    #[getter]
    fn requested_width(&self) -> Option<u32> {
        self.inner.requested_width()
    }

    #[getter]
    fn requested_height(&self) -> Option<u32> {
        self.inner.requested_height()
    }
}

#[pyclass(name = "StreamStats")]
#[derive(Clone, Copy, Debug)]
pub struct PyStreamStats {
    inner: StreamStats,
}

#[pymethods]
impl PyStreamStats {
    #[getter]
    fn frames_delivered(&self) -> u64 {
        self.inner.frames_delivered
    }

    #[getter]
    fn frames_dropped(&self) -> u64 {
        self.inner.frames_dropped
    }

    #[getter]
    fn decode_errors(&self) -> u64 {
        self.inner.decode_errors
    }

    #[getter]
    fn last_sequence(&self) -> Option<u64> {
        self.inner.last_sequence
    }

    #[getter]
    fn last_host_arrival_us(&self) -> u64 {
        self.inner.last_host_arrival_us
    }
}

/// Thread-safe cooperative cancellation handle for unblocking `VideoCapture.read()`.
#[pyclass(name = "CancelHandle")]
#[derive(Clone)]
pub struct PyCancelHandle {
    inner: CancelHandle,
}

#[pymethods]
impl PyCancelHandle {
    #[new]
    fn new() -> Self {
        Self {
            inner: CancelHandle::new(),
        }
    }

    fn cancel(&self) {
        self.inner.cancel();
    }

    fn is_cancelled(&self) -> bool {
        self.inner.is_cancelled()
    }

    fn reset(&self) {
        self.inner.reset();
    }
}

#[cfg(feature = "simulation")]
#[pyclass(name = "Pattern", eq)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PyPattern {
    inner: Pattern,
}

#[cfg(feature = "simulation")]
#[pymethods]
impl PyPattern {
    #[staticmethod]
    fn solid_bgr(b: u8, g: u8, r: u8) -> Self {
        Self {
            inner: Pattern::SolidBgr(b, g, r),
        }
    }

    #[staticmethod]
    fn color_bars() -> Self {
        Self {
            inner: Pattern::ColorBars,
        }
    }

    #[staticmethod]
    #[pyo3(signature = (tile_size = 16))]
    fn checkerboard(tile_size: u32) -> Self {
        Self {
            inner: Pattern::Checkerboard { tile_size },
        }
    }
}

#[cfg(feature = "simulation")]
#[pyclass(name = "SimulatedCamera")]
#[derive(Clone)]
pub struct PySimulatedCamera {
    inner: SimulatedCamera,
}

#[cfg(feature = "simulation")]
#[pymethods]
impl PySimulatedCamera {
    #[new]
    #[pyo3(signature = (
        width = 640,
        height = 480,
        pixel_format = PyPixelFormat::Bgr24,
        fps = 30,
        row_padding = 0,
        pattern = None,
        max_frames = None
    ))]
    fn new(
        width: u32,
        height: u32,
        pixel_format: PyPixelFormat,
        fps: u32,
        row_padding: usize,
        pattern: Option<PyPattern>,
        max_frames: Option<u64>,
    ) -> Self {
        let mut sim = SimulatedCamera::new(width, height)
            .with_pixel_format(pixel_format.into())
            .with_fps(fps)
            .with_row_padding(row_padding);
        if let Some(p) = pattern {
            sim = sim.with_pattern(p.inner);
        }
        if let Some(mf) = max_frames {
            sim = sim.with_max_frames(mf);
        }
        Self { inner: sim }
    }

    #[getter]
    fn width(&self) -> u32 {
        self.inner.width()
    }

    #[getter]
    fn height(&self) -> u32 {
        self.inner.height()
    }

    #[getter]
    fn pixel_format(&self) -> PyPixelFormat {
        self.inner.pixel_format().into()
    }
}

/// Enumerate all capture-capable cameras attached to the host system.
#[pyfunction]
fn list_devices(py: Python<'_>) -> PyResult<Vec<PyDeviceInfo>> {
    let devs = py
        .allow_threads(VideoCapture::list_devices)
        .map_err(|e| to_py_err(py, e))?;
    Ok(devs
        .into_iter()
        .map(|d| PyDeviceInfo { inner: d })
        .collect())
}

/// Query OS camera privacy permission status without prompting.
#[pyfunction]
fn permission_status() -> PyPermissionStatus {
    VideoCapture::permission_status().into()
}

/// Request OS camera privacy permission if currently undetermined.
#[pyfunction]
fn request_permission(py: Python<'_>) -> PyPermissionStatus {
    py.allow_threads(VideoCapture::request_permission).into()
}

/// Synchronous zero-copy hardware & simulated camera capture device.
#[pyclass(name = "VideoCapture", unsendable)]
pub struct PyVideoCapture {
    inner: VideoCapture,
}

#[pymethods]
impl PyVideoCapture {
    #[new]
    #[pyo3(signature = (index_or_id = None, config = None))]
    fn new(
        py: Python<'_>,
        index_or_id: Option<&Bound<'_, PyAny>>,
        config: Option<PyCameraConfig>,
    ) -> PyResult<Self> {
        let cfg = config.map(|c| c.inner).unwrap_or_default();
        let cap = match index_or_id {
            None => VideoCapture::with_config(0, cfg).map_err(|e| to_py_err(py, e))?,
            Some(arg) => {
                if let Ok(idx) = arg.extract::<u32>() {
                    VideoCapture::with_config(idx, cfg).map_err(|e| to_py_err(py, e))?
                } else if let Ok(id) = arg.extract::<String>() {
                    VideoCapture::open_by_id(&id, cfg).map_err(|e| to_py_err(py, e))?
                } else {
                    return Err(PyValueError::new_err(
                        "index_or_id must be a non-negative int device index or str device ID",
                    ));
                }
            }
        };
        Ok(Self { inner: cap })
    }

    #[staticmethod]
    fn list_devices(py: Python<'_>) -> PyResult<Vec<PyDeviceInfo>> {
        list_devices(py)
    }

    #[staticmethod]
    fn permission_status() -> PyPermissionStatus {
        permission_status()
    }

    #[staticmethod]
    fn request_permission(py: Python<'_>) -> PyPermissionStatus {
        request_permission(py)
    }

    #[staticmethod]
    #[pyo3(signature = (id, config = None))]
    fn open_by_id(py: Python<'_>, id: &str, config: Option<PyCameraConfig>) -> PyResult<Self> {
        let cfg = config.map(|c| c.inner).unwrap_or_default();
        let cap = VideoCapture::open_by_id(id, cfg).map_err(|e| to_py_err(py, e))?;
        Ok(Self { inner: cap })
    }

    #[cfg(feature = "simulation")]
    #[staticmethod]
    #[pyo3(signature = (sim, config = None))]
    fn from_simulated(
        py: Python<'_>,
        sim: &PySimulatedCamera,
        config: Option<PyCameraConfig>,
    ) -> PyResult<Self> {
        let cfg = config.map(|c| c.inner).unwrap_or_else(|| {
            CameraConfig::new()
                .resolution(sim.inner.width(), sim.inner.height())
                .pixel_format(sim.inner.pixel_format())
        });
        let cap = VideoCapture::from_backend(sim.inner.clone(), "simulated", cfg)
            .map_err(|e| to_py_err(py, e))?;
        Ok(Self { inner: cap })
    }

    /// Capture the next frame (releases the GIL).
    ///
    /// - If `dst` is `None`, allocates and returns `(ok: bool, frame: Mat)`.
    /// - If `dst` is provided, reuses `dst` in-place (0 steady-state allocs) and returns `ok: bool`.
    #[pyo3(signature = (dst = None))]
    fn read<'py>(
        &mut self,
        py: Python<'py>,
        dst: Option<&Bound<'py, PyMat>>,
    ) -> PyResult<PyObject> {
        let mut cap_ptr = SendCapturePtr(&mut self.inner as *mut VideoCapture);
        if let Some(dst_bound) = dst {
            let mut dst_ref = dst_bound.try_borrow_mut()?;
            dst_ref.ensure_no_active_exports()?;
            let mut dst_ptr = SendMatMutPtr(&mut dst_ref.inner as *mut Mat);
            let ok = py
                .allow_threads(|| unsafe { cap_ptr.as_mut().read(dst_ptr.as_mut()) })
                .map_err(|e| to_py_err(py, e))?;
            Ok(ok.into_pyobject(py)?.to_owned().into_any().unbind())
        } else {
            let mut mat = Mat::empty();
            let ok = py
                .allow_threads(|| unsafe { cap_ptr.as_mut().read(&mut mat) })
                .map_err(|e| to_py_err(py, e))?;
            let py_mat = Py::new(py, PyMat::from_mat(mat))?;
            Ok((ok, py_mat).into_pyobject(py)?.into_any().unbind())
        }
    }

    /// Hot-reload capture resolution with atomic rollback on failure (releases the GIL).
    fn set_resolution(&mut self, py: Python<'_>, width: u32, height: u32) -> PyResult<()> {
        let mut cap_ptr = SendCapturePtr(&mut self.inner as *mut VideoCapture);
        py.allow_threads(|| unsafe { cap_ptr.as_mut().set_resolution(width, height) })
            .map_err(|e| to_py_err(py, e))
    }

    fn release(&mut self) {
        self.inner.release();
    }

    fn is_opened(&self) -> bool {
        self.inner.is_opened()
    }

    #[getter]
    fn width(&self) -> i32 {
        self.inner.get_width()
    }

    #[getter]
    fn height(&self) -> i32 {
        self.inner.get_height()
    }

    fn cancel_handle(&self) -> Option<PyCancelHandle> {
        self.inner
            .cancel_handle()
            .map(|h| PyCancelHandle { inner: h })
    }

    fn stats(&self) -> Option<PyStreamStats> {
        self.inner.stats().map(|s| PyStreamStats { inner: s })
    }

    fn __enter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    #[pyo3(signature = (_exc_type = None, _exc_val = None, _exc_tb = None))]
    fn __exit__(
        &mut self,
        _exc_type: Option<&Bound<'_, PyAny>>,
        _exc_val: Option<&Bound<'_, PyAny>>,
        _exc_tb: Option<&Bound<'_, PyAny>>,
    ) -> bool {
        self.inner.release();
        false
    }
}

/// Register `videoio` / `camera` / `simulation` types and functions on `_core`.
pub fn register_videoio(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyPixelFormat>()?;
    m.add_class::<PyPermissionStatus>()?;
    m.add_class::<PyClockDomain>()?;
    m.add_class::<PyCameraMode>()?;
    m.add_class::<PyDeviceInfo>()?;
    m.add_class::<PyFrameDecodeLimits>()?;
    m.add_class::<PyCameraConfig>()?;
    m.add_class::<PyStreamStats>()?;
    m.add_class::<PyCancelHandle>()?;
    m.add_class::<PyVideoCapture>()?;

    #[cfg(feature = "simulation")]
    {
        m.add_class::<PyPattern>()?;
        m.add_class::<PySimulatedCamera>()?;
    }

    m.add_function(wrap_pyfunction!(list_devices, m)?)?;
    m.add_function(wrap_pyfunction!(permission_status, m)?)?;
    m.add_function(wrap_pyfunction!(request_permission, m)?)?;
    Ok(())
}
