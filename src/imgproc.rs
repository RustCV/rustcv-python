//! Python bindings for [`rustcv::imgproc`] with full GIL release
//! (`py.allow_threads`), zero-copy `Mat` borrowing, PEP 3118 buffer input, and
//! zero-allocation `*_into` destination reuse.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rustcv::imgproc::{
    self, BlobConfig, BlobResizeMode, BlurKernel, BorderMode, ColorConversionCode, ColorMap,
    FlipCode, Interpolation, LetterboxInfo, RotateCode, ThresholdType,
};
use rustcv::{Mat, Point, Rect, Scalar, ScratchBuf, TensorLayout};

use crate::buffer::{MatInput, SendMatMutPtr, SendMatPtr};
use crate::error::to_py_err;
use crate::mat::{PyMat, PyScratchBuf};
use crate::types::{PyElementType, PyPoint, PyRect, PyScalar, PyTensorLayout};

struct SendScratchPtr(*mut ScratchBuf);
unsafe impl Send for SendScratchPtr {}
impl SendScratchPtr {
    unsafe fn as_mut(&mut self) -> &mut ScratchBuf {
        unsafe { &mut *self.0 }
    }
}

// ---------------------------------------------------------------------------
// Enums & Value Structs
// ---------------------------------------------------------------------------

#[pyclass(name = "ColorConversionCode", eq, eq_int)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PyColorConversionCode {
    BgrToRgb = 0,
    RgbToBgr = 1,
    BgrToGray = 2,
    GrayToBgr = 3,
    BgrToHsv = 4,
    BgraToBgr = 5,
    BgrToBgra = 6,
}

impl From<PyColorConversionCode> for ColorConversionCode {
    fn from(v: PyColorConversionCode) -> Self {
        match v {
            PyColorConversionCode::BgrToRgb => ColorConversionCode::BgrToRgb,
            PyColorConversionCode::RgbToBgr => ColorConversionCode::RgbToBgr,
            PyColorConversionCode::BgrToGray => ColorConversionCode::BgrToGray,
            PyColorConversionCode::GrayToBgr => ColorConversionCode::GrayToBgr,
            PyColorConversionCode::BgrToHsv => ColorConversionCode::BgrToHsv,
            PyColorConversionCode::BgraToBgr => ColorConversionCode::BgraToBgr,
            PyColorConversionCode::BgrToBgra => ColorConversionCode::BgrToBgra,
        }
    }
}

#[pyclass(name = "FlipCode", eq, eq_int)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PyFlipCode {
    Vertical = 0,
    Horizontal = 1,
    Both = 2,
}

impl From<PyFlipCode> for FlipCode {
    fn from(v: PyFlipCode) -> Self {
        match v {
            PyFlipCode::Vertical => FlipCode::Vertical,
            PyFlipCode::Horizontal => FlipCode::Horizontal,
            PyFlipCode::Both => FlipCode::Both,
        }
    }
}

#[pyclass(name = "RotateCode", eq, eq_int)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PyRotateCode {
    Rotate90Clockwise = 0,
    Rotate180 = 1,
    Rotate90CounterClockwise = 2,
}

impl From<PyRotateCode> for RotateCode {
    fn from(v: PyRotateCode) -> Self {
        match v {
            PyRotateCode::Rotate90Clockwise => RotateCode::Rotate90Cw,
            PyRotateCode::Rotate180 => RotateCode::Rotate180,
            PyRotateCode::Rotate90CounterClockwise => RotateCode::Rotate90Ccw,
        }
    }
}

#[pyclass(name = "Interpolation", eq, eq_int)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PyInterpolation {
    Nearest = 0,
    Bilinear = 1,
}

impl From<PyInterpolation> for Interpolation {
    fn from(v: PyInterpolation) -> Self {
        match v {
            PyInterpolation::Nearest => Interpolation::Nearest,
            PyInterpolation::Bilinear => Interpolation::Bilinear,
        }
    }
}

#[pyclass(name = "BlurKernel", eq, eq_int)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PyBlurKernel {
    Size3 = 3,
    Size5 = 5,
}

impl From<PyBlurKernel> for BlurKernel {
    fn from(v: PyBlurKernel) -> Self {
        match v {
            PyBlurKernel::Size3 => BlurKernel::Size3,
            PyBlurKernel::Size5 => BlurKernel::Size5,
        }
    }
}

#[pyclass(name = "ColorMap", eq, eq_int)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PyColorMap {
    Jet = 0,
    Inferno = 1,
}

impl From<PyColorMap> for ColorMap {
    fn from(v: PyColorMap) -> Self {
        match v {
            PyColorMap::Jet => ColorMap::Jet,
            PyColorMap::Inferno => ColorMap::Inferno,
        }
    }
}

#[pyclass(name = "BorderMode", eq)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PyBorderMode {
    inner: BorderMode,
}

#[pymethods]
impl PyBorderMode {
    #[staticmethod]
    #[pyo3(signature = (color = None))]
    fn constant(color: Option<PyScalar>) -> Self {
        Self {
            inner: BorderMode::Constant(color.map(|s| s.inner).unwrap_or(Scalar::all(0))),
        }
    }

    #[staticmethod]
    fn replicate() -> Self {
        Self {
            inner: BorderMode::Replicate,
        }
    }
}

#[pyclass(name = "ThresholdType", eq)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PyThresholdType {
    inner: ThresholdType,
}

#[pymethods]
impl PyThresholdType {
    #[staticmethod]
    fn binary(thresh: u8) -> Self {
        Self {
            inner: ThresholdType::Binary(thresh),
        }
    }

    #[staticmethod]
    fn mean() -> Self {
        Self {
            inner: ThresholdType::Mean,
        }
    }

    #[staticmethod]
    fn otsu() -> Self {
        Self {
            inner: ThresholdType::Otsu,
        }
    }
}

#[pyclass(name = "LetterboxInfo", eq)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PyLetterboxInfo {
    inner: LetterboxInfo,
}

#[pymethods]
impl PyLetterboxInfo {
    #[getter]
    fn scale(&self) -> f64 {
        self.inner.scale
    }

    #[getter]
    fn pad_x(&self) -> i32 {
        self.inner.pad_x
    }

    #[getter]
    fn pad_y(&self) -> i32 {
        self.inner.pad_y
    }

    #[getter]
    fn pad_left(&self) -> i32 {
        self.inner.pad_x
    }

    #[getter]
    fn pad_top(&self) -> i32 {
        self.inner.pad_y
    }

    #[getter]
    fn resized_width(&self) -> i32 {
        self.inner.resized_width
    }

    #[getter]
    fn resized_height(&self) -> i32 {
        self.inner.resized_height
    }

    fn map_point_to_src(&self, x: f64, y: f64) -> (f64, f64) {
        self.inner.map_point_to_src(x, y)
    }

    fn map_rect_to_src(&self, rect: &PyRect) -> PyRect {
        let mapped = self.inner.map_rect_to_src((*rect).into());
        PyRect {
            x: mapped.x,
            y: mapped.y,
            width: mapped.width,
            height: mapped.height,
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "LetterboxInfo(scale={}, pad_x={}, pad_y={}, resized={}x{})",
            self.inner.scale,
            self.inner.pad_x,
            self.inner.pad_y,
            self.inner.resized_width,
            self.inner.resized_height
        )
    }
}

#[pyclass(name = "BlobResizeMode", eq)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PyBlobResizeMode {
    inner: BlobResizeMode,
}

#[pymethods]
impl PyBlobResizeMode {
    #[staticmethod]
    fn resize() -> Self {
        Self {
            inner: BlobResizeMode::Resize,
        }
    }

    #[staticmethod]
    #[pyo3(signature = (pad_color = None))]
    fn letterbox(pad_color: Option<PyScalar>) -> Self {
        Self {
            inner: BlobResizeMode::Letterbox {
                pad_color: pad_color.map(|s| s.inner).unwrap_or(Scalar::all(114)),
            },
        }
    }
}

#[pyclass(name = "BlobConfig", eq)]
#[derive(Clone, Debug, PartialEq)]
pub struct PyBlobConfig {
    inner: BlobConfig,
}

#[pymethods]
impl PyBlobConfig {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        width,
        height,
        resize_mode = None,
        interpolation = PyInterpolation::Bilinear,
        swap_rb = true,
        scale = 1.0 / 255.0,
        mean = [0.0, 0.0, 0.0],
        std = [1.0, 1.0, 1.0],
        layout = PyTensorLayout::Chw,
        elem_type = PyElementType::F32
    ))]
    fn new(
        width: i32,
        height: i32,
        resize_mode: Option<PyBlobResizeMode>,
        interpolation: PyInterpolation,
        swap_rb: bool,
        scale: f32,
        mean: [f32; 3],
        std: [f32; 3],
        layout: PyTensorLayout,
        elem_type: PyElementType,
    ) -> Self {
        Self {
            inner: BlobConfig {
                width,
                height,
                resize_mode: resize_mode.map(|m| m.inner).unwrap_or_default(),
                interpolation: interpolation.into(),
                swap_rb,
                scale,
                mean,
                std,
                layout: layout.into(),
                elem_type: elem_type.into(),
            },
        }
    }

    #[staticmethod]
    #[pyo3(signature = (width = 640, height = 640))]
    fn yolov8(width: i32, height: i32) -> Self {
        Self {
            inner: BlobConfig::yolov8(width, height),
        }
    }

    #[staticmethod]
    #[pyo3(signature = (width = 224, height = 224))]
    fn imagenet(width: i32, height: i32) -> Self {
        Self {
            inner: BlobConfig::imagenet(width, height),
        }
    }

    #[staticmethod]
    #[pyo3(signature = (width = 224, height = 224))]
    fn vla_clip(width: i32, height: i32) -> Self {
        Self {
            inner: BlobConfig::vla_clip(width, height),
        }
    }

    fn with_elem_type(&self, elem_type: PyElementType) -> Self {
        Self {
            inner: self.inner.with_elem_type(elem_type.into()),
        }
    }

    fn with_layout(&self, layout: PyTensorLayout) -> Self {
        Self {
            inner: self.inner.with_layout(layout.into()),
        }
    }

    fn with_resize_mode(&self, resize_mode: PyBlobResizeMode) -> Self {
        Self {
            inner: self.inner.with_resize_mode(resize_mode.inner),
        }
    }

    fn with_interpolation(&self, interpolation: PyInterpolation) -> Self {
        Self {
            inner: self.inner.with_interpolation(interpolation.into()),
        }
    }

    fn with_swap_rb(&self, swap_rb: bool) -> Self {
        Self {
            inner: self.inner.with_swap_rb(swap_rb),
        }
    }

    fn with_scale(&self, scale: f32) -> Self {
        Self {
            inner: self.inner.with_scale(scale),
        }
    }

    fn with_mean(&self, mean: [f32; 3]) -> Self {
        Self {
            inner: self.inner.with_mean(mean),
        }
    }

    fn with_std(&self, std: [f32; 3]) -> Self {
        Self {
            inner: self.inner.with_std(std),
        }
    }

    #[getter]
    fn width(&self) -> i32 {
        self.inner.width
    }

    #[getter]
    fn height(&self) -> i32 {
        self.inner.height
    }

    #[getter]
    fn elem_type(&self) -> PyElementType {
        self.inner.elem_type.into()
    }

    #[getter]
    fn layout(&self) -> PyTensorLayout {
        self.inner.layout.into()
    }
}

// ---------------------------------------------------------------------------
// Color & Transform
// ---------------------------------------------------------------------------

#[pyfunction]
fn cvt_color(
    py: Python<'_>,
    src: &Bound<'_, PyAny>,
    code: PyColorConversionCode,
) -> PyResult<PyMat> {
    let input = MatInput::from_any(py, src, TensorLayout::Hwc)?;
    let ptr = SendMatPtr(input.as_mat() as *const Mat);
    let c: ColorConversionCode = code.into();
    let out = py
        .allow_threads(|| imgproc::cvt_color(unsafe { ptr.as_ref() }, c))
        .map_err(|e| to_py_err(py, e))?;
    Ok(PyMat::from_mat(out))
}

#[pyfunction]
fn cvt_color_into(
    py: Python<'_>,
    src: &Bound<'_, PyAny>,
    dst: &Bound<'_, PyMat>,
    code: PyColorConversionCode,
) -> PyResult<()> {
    let input = MatInput::from_any(py, src, TensorLayout::Hwc)?;
    let mut dst_ref = dst.try_borrow_mut()?;
    dst_ref.ensure_no_active_exports()?;
    let src_ptr = SendMatPtr(input.as_mat() as *const Mat);
    let mut dst_ptr = SendMatMutPtr(&mut dst_ref.inner as *mut Mat);
    let c: ColorConversionCode = code.into();
    py.allow_threads(|| {
        imgproc::cvt_color_into(unsafe { src_ptr.as_ref() }, unsafe { dst_ptr.as_mut() }, c)
    })
    .map_err(|e| to_py_err(py, e))
}

#[pyfunction]
fn flip(py: Python<'_>, src: &Bound<'_, PyAny>, code: PyFlipCode) -> PyResult<PyMat> {
    let input = MatInput::from_any(py, src, TensorLayout::Hwc)?;
    let ptr = SendMatPtr(input.as_mat() as *const Mat);
    let c: FlipCode = code.into();
    let out = py
        .allow_threads(|| imgproc::flip(unsafe { ptr.as_ref() }, c))
        .map_err(|e| to_py_err(py, e))?;
    Ok(PyMat::from_mat(out))
}

#[pyfunction]
fn flip_into(
    py: Python<'_>,
    src: &Bound<'_, PyAny>,
    dst: &Bound<'_, PyMat>,
    code: PyFlipCode,
) -> PyResult<()> {
    let input = MatInput::from_any(py, src, TensorLayout::Hwc)?;
    let mut dst_ref = dst.try_borrow_mut()?;
    dst_ref.ensure_no_active_exports()?;
    let src_ptr = SendMatPtr(input.as_mat() as *const Mat);
    let mut dst_ptr = SendMatMutPtr(&mut dst_ref.inner as *mut Mat);
    let c: FlipCode = code.into();
    py.allow_threads(|| {
        imgproc::flip_into(unsafe { src_ptr.as_ref() }, unsafe { dst_ptr.as_mut() }, c)
    })
    .map_err(|e| to_py_err(py, e))
}

#[pyfunction]
fn rotate(py: Python<'_>, src: &Bound<'_, PyAny>, code: PyRotateCode) -> PyResult<PyMat> {
    let input = MatInput::from_any(py, src, TensorLayout::Hwc)?;
    let ptr = SendMatPtr(input.as_mat() as *const Mat);
    let c: RotateCode = code.into();
    let out = py
        .allow_threads(|| imgproc::rotate(unsafe { ptr.as_ref() }, c))
        .map_err(|e| to_py_err(py, e))?;
    Ok(PyMat::from_mat(out))
}

#[pyfunction]
fn rotate_into(
    py: Python<'_>,
    src: &Bound<'_, PyAny>,
    dst: &Bound<'_, PyMat>,
    code: PyRotateCode,
) -> PyResult<()> {
    let input = MatInput::from_any(py, src, TensorLayout::Hwc)?;
    let mut dst_ref = dst.try_borrow_mut()?;
    dst_ref.ensure_no_active_exports()?;
    let src_ptr = SendMatPtr(input.as_mat() as *const Mat);
    let mut dst_ptr = SendMatMutPtr(&mut dst_ref.inner as *mut Mat);
    let c: RotateCode = code.into();
    py.allow_threads(|| {
        imgproc::rotate_into(unsafe { src_ptr.as_ref() }, unsafe { dst_ptr.as_mut() }, c)
    })
    .map_err(|e| to_py_err(py, e))
}

// ---------------------------------------------------------------------------
// Resize & Letterbox
// ---------------------------------------------------------------------------

#[pyfunction]
#[pyo3(signature = (src, width, height, interpolation = PyInterpolation::Bilinear))]
fn resize(
    py: Python<'_>,
    src: &Bound<'_, PyAny>,
    width: i32,
    height: i32,
    interpolation: PyInterpolation,
) -> PyResult<PyMat> {
    let input = MatInput::from_any(py, src, TensorLayout::Hwc)?;
    let ptr = SendMatPtr(input.as_mat() as *const Mat);
    let interp: Interpolation = interpolation.into();
    let out = py
        .allow_threads(|| imgproc::resize(unsafe { ptr.as_ref() }, width, height, interp))
        .map_err(|e| to_py_err(py, e))?;
    Ok(PyMat::from_mat(out))
}

#[pyfunction]
#[pyo3(signature = (src, dst, width, height, interpolation = PyInterpolation::Bilinear))]
fn resize_into(
    py: Python<'_>,
    src: &Bound<'_, PyAny>,
    dst: &Bound<'_, PyMat>,
    width: i32,
    height: i32,
    interpolation: PyInterpolation,
) -> PyResult<()> {
    let input = MatInput::from_any(py, src, TensorLayout::Hwc)?;
    let mut dst_ref = dst.try_borrow_mut()?;
    dst_ref.ensure_no_active_exports()?;
    let src_ptr = SendMatPtr(input.as_mat() as *const Mat);
    let mut dst_ptr = SendMatMutPtr(&mut dst_ref.inner as *mut Mat);
    let interp: Interpolation = interpolation.into();
    py.allow_threads(|| {
        imgproc::resize_into(
            unsafe { src_ptr.as_ref() },
            unsafe { dst_ptr.as_mut() },
            width,
            height,
            interp,
        )
    })
    .map_err(|e| to_py_err(py, e))
}

#[pyfunction]
#[pyo3(signature = (src, width, height, pad_color = None, interpolation = PyInterpolation::Bilinear))]
fn letterbox(
    py: Python<'_>,
    src: &Bound<'_, PyAny>,
    width: i32,
    height: i32,
    pad_color: Option<PyScalar>,
    interpolation: PyInterpolation,
) -> PyResult<(PyMat, PyLetterboxInfo)> {
    let input = MatInput::from_any(py, src, TensorLayout::Hwc)?;
    let ptr = SendMatPtr(input.as_mat() as *const Mat);
    let color = pad_color.map(|s| s.inner).unwrap_or(Scalar::all(114));
    let interp: Interpolation = interpolation.into();
    let (out, info) = py
        .allow_threads(|| imgproc::letterbox(unsafe { ptr.as_ref() }, width, height, color, interp))
        .map_err(|e| to_py_err(py, e))?;
    Ok((PyMat::from_mat(out), PyLetterboxInfo { inner: info }))
}

#[pyfunction]
#[pyo3(signature = (src, dst, width, height, pad_color = None, interpolation = PyInterpolation::Bilinear))]
fn letterbox_into(
    py: Python<'_>,
    src: &Bound<'_, PyAny>,
    dst: &Bound<'_, PyMat>,
    width: i32,
    height: i32,
    pad_color: Option<PyScalar>,
    interpolation: PyInterpolation,
) -> PyResult<PyLetterboxInfo> {
    let input = MatInput::from_any(py, src, TensorLayout::Hwc)?;
    let mut dst_ref = dst.try_borrow_mut()?;
    dst_ref.ensure_no_active_exports()?;
    let src_ptr = SendMatPtr(input.as_mat() as *const Mat);
    let mut dst_ptr = SendMatMutPtr(&mut dst_ref.inner as *mut Mat);
    let color = pad_color.map(|s| s.inner).unwrap_or(Scalar::all(114));
    let interp: Interpolation = interpolation.into();
    let info = py
        .allow_threads(|| {
            imgproc::letterbox_into(
                unsafe { src_ptr.as_ref() },
                unsafe { dst_ptr.as_mut() },
                width,
                height,
                color,
                interp,
            )
        })
        .map_err(|e| to_py_err(py, e))?;
    Ok(PyLetterboxInfo { inner: info })
}

// ---------------------------------------------------------------------------
// Fused AI/VLA Blob Preprocessing
// ---------------------------------------------------------------------------

#[pyfunction]
fn blob_from_image(
    py: Python<'_>,
    src: &Bound<'_, PyAny>,
    config: &PyBlobConfig,
) -> PyResult<(PyMat, Option<PyLetterboxInfo>)> {
    let input = MatInput::from_any(py, src, TensorLayout::Hwc)?;
    let ptr = SendMatPtr(input.as_mat() as *const Mat);
    let cfg = config.inner;
    let (out, info) = py
        .allow_threads(|| imgproc::blob_from_image(unsafe { ptr.as_ref() }, &cfg))
        .map_err(|e| to_py_err(py, e))?;
    Ok((
        PyMat::from_mat(out),
        info.map(|i| PyLetterboxInfo { inner: i }),
    ))
}

#[pyfunction]
fn blob_from_image_into(
    py: Python<'_>,
    src: &Bound<'_, PyAny>,
    dst: &Bound<'_, PyMat>,
    config: &PyBlobConfig,
) -> PyResult<Option<PyLetterboxInfo>> {
    let input = MatInput::from_any(py, src, TensorLayout::Hwc)?;
    let mut dst_ref = dst.try_borrow_mut()?;
    dst_ref.ensure_no_active_exports()?;
    let src_ptr = SendMatPtr(input.as_mat() as *const Mat);
    let mut dst_ptr = SendMatMutPtr(&mut dst_ref.inner as *mut Mat);
    let cfg = config.inner;
    let info = py
        .allow_threads(|| {
            imgproc::blob_from_image_into(
                unsafe { src_ptr.as_ref() },
                unsafe { dst_ptr.as_mut() },
                &cfg,
            )
        })
        .map_err(|e| to_py_err(py, e))?;
    Ok(info.map(|i| PyLetterboxInfo { inner: i }))
}

// ---------------------------------------------------------------------------
// Filters, Edges, Threshold, CLAHE, ColorMap
// ---------------------------------------------------------------------------

#[pyfunction]
#[pyo3(signature = (src, kernel = PyBlurKernel::Size3))]
fn gaussian_blur(py: Python<'_>, src: &Bound<'_, PyAny>, kernel: PyBlurKernel) -> PyResult<PyMat> {
    let input = MatInput::from_any(py, src, TensorLayout::Hwc)?;
    let ptr = SendMatPtr(input.as_mat() as *const Mat);
    let k: BlurKernel = kernel.into();
    let out = py
        .allow_threads(|| imgproc::gaussian_blur(unsafe { ptr.as_ref() }, k))
        .map_err(|e| to_py_err(py, e))?;
    Ok(PyMat::from_mat(out))
}

#[pyfunction]
#[pyo3(signature = (src, dst, kernel = PyBlurKernel::Size3, scratch = None))]
fn gaussian_blur_into(
    py: Python<'_>,
    src: &Bound<'_, PyAny>,
    dst: &Bound<'_, PyMat>,
    kernel: PyBlurKernel,
    scratch: Option<&Bound<'_, PyScratchBuf>>,
) -> PyResult<()> {
    let input = MatInput::from_any(py, src, TensorLayout::Hwc)?;
    let mut dst_ref = dst.try_borrow_mut()?;
    dst_ref.ensure_no_active_exports()?;
    let src_ptr = SendMatPtr(input.as_mat() as *const Mat);
    let mut dst_ptr = SendMatMutPtr(&mut dst_ref.inner as *mut Mat);
    let k: BlurKernel = kernel.into();

    if let Some(sc_bound) = scratch {
        let mut sc_ref = sc_bound.try_borrow_mut()?;
        let mut sc_ptr = SendScratchPtr(&mut sc_ref.inner as *mut ScratchBuf);
        py.allow_threads(|| {
            imgproc::gaussian_blur_into(
                unsafe { src_ptr.as_ref() },
                unsafe { dst_ptr.as_mut() },
                k,
                unsafe { sc_ptr.as_mut() },
            )
        })
        .map_err(|e| to_py_err(py, e))
    } else {
        let mut local_scratch = ScratchBuf::new();
        py.allow_threads(|| {
            imgproc::gaussian_blur_into(
                unsafe { src_ptr.as_ref() },
                unsafe { dst_ptr.as_mut() },
                k,
                &mut local_scratch,
            )
        })
        .map_err(|e| to_py_err(py, e))
    }
}

#[pyfunction]
fn box_blur(py: Python<'_>, src: &Bound<'_, PyAny>, ksize: i32) -> PyResult<PyMat> {
    let input = MatInput::from_any(py, src, TensorLayout::Hwc)?;
    let ptr = SendMatPtr(input.as_mat() as *const Mat);
    let out = py
        .allow_threads(|| imgproc::box_blur(unsafe { ptr.as_ref() }, ksize))
        .map_err(|e| to_py_err(py, e))?;
    Ok(PyMat::from_mat(out))
}

#[pyfunction]
#[pyo3(signature = (src, dst, ksize, scratch = None))]
fn box_blur_into(
    py: Python<'_>,
    src: &Bound<'_, PyAny>,
    dst: &Bound<'_, PyMat>,
    ksize: i32,
    scratch: Option<&Bound<'_, PyScratchBuf>>,
) -> PyResult<()> {
    let input = MatInput::from_any(py, src, TensorLayout::Hwc)?;
    let mut dst_ref = dst.try_borrow_mut()?;
    dst_ref.ensure_no_active_exports()?;
    let src_ptr = SendMatPtr(input.as_mat() as *const Mat);
    let mut dst_ptr = SendMatMutPtr(&mut dst_ref.inner as *mut Mat);
    if let Some(sc_bound) = scratch {
        let mut sc_ref = sc_bound.try_borrow_mut()?;
        let mut sc_ptr = SendScratchPtr(&mut sc_ref.inner as *mut ScratchBuf);
        py.allow_threads(|| {
            imgproc::box_blur_into(
                unsafe { src_ptr.as_ref() },
                unsafe { dst_ptr.as_mut() },
                ksize,
                unsafe { sc_ptr.as_mut() },
            )
        })
        .map_err(|e| to_py_err(py, e))
    } else {
        let mut local_scratch = ScratchBuf::new();
        py.allow_threads(|| {
            imgproc::box_blur_into(
                unsafe { src_ptr.as_ref() },
                unsafe { dst_ptr.as_mut() },
                ksize,
                &mut local_scratch,
            )
        })
        .map_err(|e| to_py_err(py, e))
    }
}

#[pyfunction]
fn sharpen(py: Python<'_>, src: &Bound<'_, PyAny>) -> PyResult<PyMat> {
    let input = MatInput::from_any(py, src, TensorLayout::Hwc)?;
    let ptr = SendMatPtr(input.as_mat() as *const Mat);
    let out = py
        .allow_threads(|| imgproc::sharpen(unsafe { ptr.as_ref() }))
        .map_err(|e| to_py_err(py, e))?;
    Ok(PyMat::from_mat(out))
}

#[pyfunction]
fn sharpen_into(py: Python<'_>, src: &Bound<'_, PyAny>, dst: &Bound<'_, PyMat>) -> PyResult<()> {
    let input = MatInput::from_any(py, src, TensorLayout::Hwc)?;
    let mut dst_ref = dst.try_borrow_mut()?;
    dst_ref.ensure_no_active_exports()?;
    let src_ptr = SendMatPtr(input.as_mat() as *const Mat);
    let mut dst_ptr = SendMatMutPtr(&mut dst_ref.inner as *mut Mat);
    py.allow_threads(|| {
        imgproc::sharpen_into(unsafe { src_ptr.as_ref() }, unsafe { dst_ptr.as_mut() })
    })
    .map_err(|e| to_py_err(py, e))
}

#[pyfunction]
fn sobel(py: Python<'_>, src: &Bound<'_, PyAny>) -> PyResult<PyMat> {
    let input = MatInput::from_any(py, src, TensorLayout::Hwc)?;
    let ptr = SendMatPtr(input.as_mat() as *const Mat);
    let out = py
        .allow_threads(|| imgproc::sobel(unsafe { ptr.as_ref() }))
        .map_err(|e| to_py_err(py, e))?;
    Ok(PyMat::from_mat(out))
}

#[pyfunction]
fn sobel_into(py: Python<'_>, src: &Bound<'_, PyAny>, dst: &Bound<'_, PyMat>) -> PyResult<()> {
    let input = MatInput::from_any(py, src, TensorLayout::Hwc)?;
    let mut dst_ref = dst.try_borrow_mut()?;
    dst_ref.ensure_no_active_exports()?;
    let src_ptr = SendMatPtr(input.as_mat() as *const Mat);
    let mut dst_ptr = SendMatMutPtr(&mut dst_ref.inner as *mut Mat);
    py.allow_threads(|| {
        imgproc::sobel_into(unsafe { src_ptr.as_ref() }, unsafe { dst_ptr.as_mut() })
    })
    .map_err(|e| to_py_err(py, e))
}

#[pyfunction]
fn canny(
    py: Python<'_>,
    src: &Bound<'_, PyAny>,
    low_threshold: u8,
    high_threshold: u8,
) -> PyResult<PyMat> {
    let input = MatInput::from_any(py, src, TensorLayout::Hwc)?;
    let ptr = SendMatPtr(input.as_mat() as *const Mat);
    let out = py
        .allow_threads(|| imgproc::canny(unsafe { ptr.as_ref() }, low_threshold, high_threshold))
        .map_err(|e| to_py_err(py, e))?;
    Ok(PyMat::from_mat(out))
}

#[pyfunction]
#[pyo3(signature = (src, dst, low_threshold, high_threshold, scratch = None))]
fn canny_into(
    py: Python<'_>,
    src: &Bound<'_, PyAny>,
    dst: &Bound<'_, PyMat>,
    low_threshold: u8,
    high_threshold: u8,
    scratch: Option<&Bound<'_, PyScratchBuf>>,
) -> PyResult<()> {
    let input = MatInput::from_any(py, src, TensorLayout::Hwc)?;
    let mut dst_ref = dst.try_borrow_mut()?;
    dst_ref.ensure_no_active_exports()?;
    let src_ptr = SendMatPtr(input.as_mat() as *const Mat);
    let mut dst_ptr = SendMatMutPtr(&mut dst_ref.inner as *mut Mat);
    if let Some(sc_bound) = scratch {
        let mut sc_ref = sc_bound.try_borrow_mut()?;
        let mut sc_ptr = SendScratchPtr(&mut sc_ref.inner as *mut ScratchBuf);
        py.allow_threads(|| {
            imgproc::canny_into(
                unsafe { src_ptr.as_ref() },
                unsafe { dst_ptr.as_mut() },
                low_threshold,
                high_threshold,
                unsafe { sc_ptr.as_mut() },
            )
        })
        .map_err(|e| to_py_err(py, e))
    } else {
        let mut local_scratch = ScratchBuf::new();
        py.allow_threads(|| {
            imgproc::canny_into(
                unsafe { src_ptr.as_ref() },
                unsafe { dst_ptr.as_mut() },
                low_threshold,
                high_threshold,
                &mut local_scratch,
            )
        })
        .map_err(|e| to_py_err(py, e))
    }
}

#[pyfunction]
fn threshold(
    py: Python<'_>,
    src: &Bound<'_, PyAny>,
    kind: PyThresholdType,
) -> PyResult<(PyMat, u8)> {
    let input = MatInput::from_any(py, src, TensorLayout::Hwc)?;
    let ptr = SendMatPtr(input.as_mat() as *const Mat);
    let (out, t) = py
        .allow_threads(|| imgproc::threshold(unsafe { ptr.as_ref() }, kind.inner))
        .map_err(|e| to_py_err(py, e))?;
    Ok((PyMat::from_mat(out), t))
}

#[pyfunction]
fn threshold_into(
    py: Python<'_>,
    src: &Bound<'_, PyAny>,
    dst: &Bound<'_, PyMat>,
    kind: PyThresholdType,
) -> PyResult<u8> {
    let input = MatInput::from_any(py, src, TensorLayout::Hwc)?;
    let mut dst_ref = dst.try_borrow_mut()?;
    dst_ref.ensure_no_active_exports()?;
    let src_ptr = SendMatPtr(input.as_mat() as *const Mat);
    let mut dst_ptr = SendMatMutPtr(&mut dst_ref.inner as *mut Mat);
    py.allow_threads(|| {
        imgproc::threshold_into(
            unsafe { src_ptr.as_ref() },
            unsafe { dst_ptr.as_mut() },
            kind.inner,
        )
    })
    .map_err(|e| to_py_err(py, e))
}

#[pyfunction]
#[pyo3(signature = (src, clip_limit = 2.0, tile_grid_size = (8, 8)))]
fn clahe(
    py: Python<'_>,
    src: &Bound<'_, PyAny>,
    clip_limit: f32,
    tile_grid_size: (i32, i32),
) -> PyResult<PyMat> {
    let input = MatInput::from_any(py, src, TensorLayout::Hwc)?;
    let ptr = SendMatPtr(input.as_mat() as *const Mat);
    let out = py
        .allow_threads(|| imgproc::clahe(unsafe { ptr.as_ref() }, clip_limit, tile_grid_size))
        .map_err(|e| to_py_err(py, e))?;
    Ok(PyMat::from_mat(out))
}

#[pyfunction]
#[pyo3(signature = (src, dst, clip_limit = 2.0, tile_grid_size = (8, 8), scratch = None))]
fn clahe_into(
    py: Python<'_>,
    src: &Bound<'_, PyAny>,
    dst: &Bound<'_, PyMat>,
    clip_limit: f32,
    tile_grid_size: (i32, i32),
    scratch: Option<&Bound<'_, PyScratchBuf>>,
) -> PyResult<()> {
    let input = MatInput::from_any(py, src, TensorLayout::Hwc)?;
    let mut dst_ref = dst.try_borrow_mut()?;
    dst_ref.ensure_no_active_exports()?;
    let src_ptr = SendMatPtr(input.as_mat() as *const Mat);
    let mut dst_ptr = SendMatMutPtr(&mut dst_ref.inner as *mut Mat);
    if let Some(sc_bound) = scratch {
        let mut sc_ref = sc_bound.try_borrow_mut()?;
        let mut sc_ptr = SendScratchPtr(&mut sc_ref.inner as *mut ScratchBuf);
        py.allow_threads(|| {
            imgproc::clahe_into(
                unsafe { src_ptr.as_ref() },
                unsafe { dst_ptr.as_mut() },
                clip_limit,
                tile_grid_size,
                unsafe { sc_ptr.as_mut() },
            )
        })
        .map_err(|e| to_py_err(py, e))
    } else {
        let mut local_scratch = ScratchBuf::new();
        py.allow_threads(|| {
            imgproc::clahe_into(
                unsafe { src_ptr.as_ref() },
                unsafe { dst_ptr.as_mut() },
                clip_limit,
                tile_grid_size,
                &mut local_scratch,
            )
        })
        .map_err(|e| to_py_err(py, e))
    }
}

#[pyfunction]
fn apply_color_map(
    py: Python<'_>,
    src: &Bound<'_, PyAny>,
    colormap: PyColorMap,
) -> PyResult<PyMat> {
    let input = MatInput::from_any(py, src, TensorLayout::Hwc)?;
    let ptr = SendMatPtr(input.as_mat() as *const Mat);
    let cm: ColorMap = colormap.into();
    let out = py
        .allow_threads(|| imgproc::apply_color_map(unsafe { ptr.as_ref() }, cm))
        .map_err(|e| to_py_err(py, e))?;
    Ok(PyMat::from_mat(out))
}

#[pyfunction]
fn apply_color_map_into(
    py: Python<'_>,
    src: &Bound<'_, PyAny>,
    dst: &Bound<'_, PyMat>,
    colormap: PyColorMap,
) -> PyResult<()> {
    let input = MatInput::from_any(py, src, TensorLayout::Hwc)?;
    let mut dst_ref = dst.try_borrow_mut()?;
    dst_ref.ensure_no_active_exports()?;
    let src_ptr = SendMatPtr(input.as_mat() as *const Mat);
    let mut dst_ptr = SendMatMutPtr(&mut dst_ref.inner as *mut Mat);
    let cm: ColorMap = colormap.into();
    py.allow_threads(|| {
        imgproc::apply_color_map_into(unsafe { src_ptr.as_ref() }, unsafe { dst_ptr.as_mut() }, cm)
    })
    .map_err(|e| to_py_err(py, e))
}

// ---------------------------------------------------------------------------
// Warp & Remap
// ---------------------------------------------------------------------------

fn extract_affine_matrix(obj: &Bound<'_, PyAny>) -> PyResult<[f64; 6]> {
    if let Ok(flat) = obj.extract::<[f64; 6]>() {
        return Ok(flat);
    }
    if let Ok(rows) = obj.extract::<[[f64; 3]; 2]>() {
        return Ok([
            rows[0][0], rows[0][1], rows[0][2], rows[1][0], rows[1][1], rows[1][2],
        ]);
    }
    if let Ok(list_obj) = obj.call_method0("tolist") {
        if let Ok(rows) = list_obj.extract::<[[f64; 3]; 2]>() {
            return Ok([
                rows[0][0], rows[0][1], rows[0][2], rows[1][0], rows[1][1], rows[1][2],
            ]);
        }
        if let Ok(flat) = list_obj.extract::<[f64; 6]>() {
            return Ok(flat);
        }
    }
    Err(PyValueError::new_err(
        "expected a 2x3 affine matrix or flat 6-element sequence of floats",
    ))
}

fn extract_perspective_matrix(obj: &Bound<'_, PyAny>) -> PyResult<[f64; 9]> {
    if let Ok(flat) = obj.extract::<[f64; 9]>() {
        return Ok(flat);
    }
    if let Ok(rows) = obj.extract::<[[f64; 3]; 3]>() {
        return Ok([
            rows[0][0], rows[0][1], rows[0][2], rows[1][0], rows[1][1], rows[1][2], rows[2][0],
            rows[2][1], rows[2][2],
        ]);
    }
    if let Ok(list_obj) = obj.call_method0("tolist") {
        if let Ok(rows) = list_obj.extract::<[[f64; 3]; 3]>() {
            return Ok([
                rows[0][0], rows[0][1], rows[0][2], rows[1][0], rows[1][1], rows[1][2], rows[2][0],
                rows[2][1], rows[2][2],
            ]);
        }
        if let Ok(flat) = list_obj.extract::<[f64; 9]>() {
            return Ok(flat);
        }
    }
    Err(PyValueError::new_err(
        "expected a 3x3 perspective matrix or flat 9-element sequence of floats",
    ))
}

#[pyfunction]
fn get_rotation_matrix_2d(center: (f64, f64), angle_deg: f64, scale: f64) -> [[f64; 3]; 2] {
    let m = imgproc::get_rotation_matrix_2d(center.0, center.1, angle_deg, scale);
    [[m[0], m[1], m[2]], [m[3], m[4], m[5]]]
}

#[pyfunction]
#[pyo3(signature = (src, matrix, width, height, interpolation = PyInterpolation::Bilinear, border = None))]
fn warp_affine(
    py: Python<'_>,
    src: &Bound<'_, PyAny>,
    matrix: &Bound<'_, PyAny>,
    width: i32,
    height: i32,
    interpolation: PyInterpolation,
    border: Option<PyBorderMode>,
) -> PyResult<PyMat> {
    let m = extract_affine_matrix(matrix)?;
    let input = MatInput::from_any(py, src, TensorLayout::Hwc)?;
    let ptr = SendMatPtr(input.as_mat() as *const Mat);
    let interp: Interpolation = interpolation.into();
    let bmode = border
        .map(|b| b.inner)
        .unwrap_or(BorderMode::Constant(Scalar::all(0)));
    let out = py
        .allow_threads(|| {
            imgproc::warp_affine(unsafe { ptr.as_ref() }, &m, width, height, interp, bmode)
        })
        .map_err(|e| to_py_err(py, e))?;
    Ok(PyMat::from_mat(out))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (src, dst, matrix, width, height, interpolation = PyInterpolation::Bilinear, border = None))]
fn warp_affine_into(
    py: Python<'_>,
    src: &Bound<'_, PyAny>,
    dst: &Bound<'_, PyMat>,
    matrix: &Bound<'_, PyAny>,
    width: i32,
    height: i32,
    interpolation: PyInterpolation,
    border: Option<PyBorderMode>,
) -> PyResult<()> {
    let m = extract_affine_matrix(matrix)?;
    let input = MatInput::from_any(py, src, TensorLayout::Hwc)?;
    let mut dst_ref = dst.try_borrow_mut()?;
    dst_ref.ensure_no_active_exports()?;
    let src_ptr = SendMatPtr(input.as_mat() as *const Mat);
    let mut dst_ptr = SendMatMutPtr(&mut dst_ref.inner as *mut Mat);
    let interp: Interpolation = interpolation.into();
    let bmode = border
        .map(|b| b.inner)
        .unwrap_or(BorderMode::Constant(Scalar::all(0)));
    py.allow_threads(|| {
        imgproc::warp_affine_into(
            unsafe { src_ptr.as_ref() },
            unsafe { dst_ptr.as_mut() },
            &m,
            width,
            height,
            interp,
            bmode,
        )
    })
    .map_err(|e| to_py_err(py, e))
}

#[pyfunction]
#[pyo3(signature = (src, matrix, width, height, interpolation = PyInterpolation::Bilinear, border = None))]
fn warp_perspective(
    py: Python<'_>,
    src: &Bound<'_, PyAny>,
    matrix: &Bound<'_, PyAny>,
    width: i32,
    height: i32,
    interpolation: PyInterpolation,
    border: Option<PyBorderMode>,
) -> PyResult<PyMat> {
    let m = extract_perspective_matrix(matrix)?;
    let input = MatInput::from_any(py, src, TensorLayout::Hwc)?;
    let ptr = SendMatPtr(input.as_mat() as *const Mat);
    let interp: Interpolation = interpolation.into();
    let bmode = border
        .map(|b| b.inner)
        .unwrap_or(BorderMode::Constant(Scalar::all(0)));
    let out = py
        .allow_threads(|| {
            imgproc::warp_perspective(unsafe { ptr.as_ref() }, &m, width, height, interp, bmode)
        })
        .map_err(|e| to_py_err(py, e))?;
    Ok(PyMat::from_mat(out))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (src, dst, matrix, width, height, interpolation = PyInterpolation::Bilinear, border = None))]
fn warp_perspective_into(
    py: Python<'_>,
    src: &Bound<'_, PyAny>,
    dst: &Bound<'_, PyMat>,
    matrix: &Bound<'_, PyAny>,
    width: i32,
    height: i32,
    interpolation: PyInterpolation,
    border: Option<PyBorderMode>,
) -> PyResult<()> {
    let m = extract_perspective_matrix(matrix)?;
    let input = MatInput::from_any(py, src, TensorLayout::Hwc)?;
    let mut dst_ref = dst.try_borrow_mut()?;
    dst_ref.ensure_no_active_exports()?;
    let src_ptr = SendMatPtr(input.as_mat() as *const Mat);
    let mut dst_ptr = SendMatMutPtr(&mut dst_ref.inner as *mut Mat);
    let interp: Interpolation = interpolation.into();
    let bmode = border
        .map(|b| b.inner)
        .unwrap_or(BorderMode::Constant(Scalar::all(0)));
    py.allow_threads(|| {
        imgproc::warp_perspective_into(
            unsafe { src_ptr.as_ref() },
            unsafe { dst_ptr.as_mut() },
            &m,
            width,
            height,
            interp,
            bmode,
        )
    })
    .map_err(|e| to_py_err(py, e))
}

#[pyfunction]
#[pyo3(signature = (src, map_x, map_y, interpolation = PyInterpolation::Bilinear, border = None))]
fn remap(
    py: Python<'_>,
    src: &Bound<'_, PyAny>,
    map_x: &Bound<'_, PyAny>,
    map_y: &Bound<'_, PyAny>,
    interpolation: PyInterpolation,
    border: Option<PyBorderMode>,
) -> PyResult<PyMat> {
    let src_in = MatInput::from_any(py, src, TensorLayout::Hwc)?;
    let mx_in = MatInput::from_any(py, map_x, TensorLayout::Hwc)?;
    let my_in = MatInput::from_any(py, map_y, TensorLayout::Hwc)?;
    let sp = SendMatPtr(src_in.as_mat() as *const Mat);
    let mxp = SendMatPtr(mx_in.as_mat() as *const Mat);
    let myp = SendMatPtr(my_in.as_mat() as *const Mat);
    let interp: Interpolation = interpolation.into();
    let bmode = border
        .map(|b| b.inner)
        .unwrap_or(BorderMode::Constant(Scalar::all(0)));
    let out = py
        .allow_threads(|| {
            imgproc::remap(
                unsafe { sp.as_ref() },
                unsafe { mxp.as_ref() },
                unsafe { myp.as_ref() },
                interp,
                bmode,
            )
        })
        .map_err(|e| to_py_err(py, e))?;
    Ok(PyMat::from_mat(out))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (src, dst, map_x, map_y, interpolation = PyInterpolation::Bilinear, border = None))]
fn remap_into(
    py: Python<'_>,
    src: &Bound<'_, PyAny>,
    dst: &Bound<'_, PyMat>,
    map_x: &Bound<'_, PyAny>,
    map_y: &Bound<'_, PyAny>,
    interpolation: PyInterpolation,
    border: Option<PyBorderMode>,
) -> PyResult<()> {
    let src_in = MatInput::from_any(py, src, TensorLayout::Hwc)?;
    let mx_in = MatInput::from_any(py, map_x, TensorLayout::Hwc)?;
    let my_in = MatInput::from_any(py, map_y, TensorLayout::Hwc)?;
    let mut dst_ref = dst.try_borrow_mut()?;
    dst_ref.ensure_no_active_exports()?;
    let sp = SendMatPtr(src_in.as_mat() as *const Mat);
    let mxp = SendMatPtr(mx_in.as_mat() as *const Mat);
    let myp = SendMatPtr(my_in.as_mat() as *const Mat);
    let mut dp = SendMatMutPtr(&mut dst_ref.inner as *mut Mat);
    let interp: Interpolation = interpolation.into();
    let bmode = border
        .map(|b| b.inner)
        .unwrap_or(BorderMode::Constant(Scalar::all(0)));
    py.allow_threads(|| {
        imgproc::remap_into(
            unsafe { sp.as_ref() },
            unsafe { dp.as_mut() },
            unsafe { mxp.as_ref() },
            unsafe { myp.as_ref() },
            interp,
            bmode,
        )
    })
    .map_err(|e| to_py_err(py, e))
}

// ---------------------------------------------------------------------------
// Pyramids & Histograms
// ---------------------------------------------------------------------------

#[pyfunction]
fn pyr_down(py: Python<'_>, src: &Bound<'_, PyAny>) -> PyResult<PyMat> {
    let input = MatInput::from_any(py, src, TensorLayout::Hwc)?;
    let ptr = SendMatPtr(input.as_mat() as *const Mat);
    let out = py
        .allow_threads(|| imgproc::pyr_down(unsafe { ptr.as_ref() }))
        .map_err(|e| to_py_err(py, e))?;
    Ok(PyMat::from_mat(out))
}

#[pyfunction]
#[pyo3(signature = (src, dst, scratch = None))]
fn pyr_down_into(
    py: Python<'_>,
    src: &Bound<'_, PyAny>,
    dst: &Bound<'_, PyMat>,
    scratch: Option<&Bound<'_, PyScratchBuf>>,
) -> PyResult<()> {
    let input = MatInput::from_any(py, src, TensorLayout::Hwc)?;
    let mut dst_ref = dst.try_borrow_mut()?;
    dst_ref.ensure_no_active_exports()?;
    let src_ptr = SendMatPtr(input.as_mat() as *const Mat);
    let mut dst_ptr = SendMatMutPtr(&mut dst_ref.inner as *mut Mat);
    if let Some(sc_bound) = scratch {
        let mut sc_ref = sc_bound.try_borrow_mut()?;
        let mut sc_ptr = SendScratchPtr(&mut sc_ref.inner as *mut ScratchBuf);
        py.allow_threads(|| {
            imgproc::pyr_down_into(
                unsafe { src_ptr.as_ref() },
                unsafe { dst_ptr.as_mut() },
                unsafe { sc_ptr.as_mut() },
            )
        })
        .map_err(|e| to_py_err(py, e))
    } else {
        let mut local_scratch = ScratchBuf::new();
        py.allow_threads(|| {
            imgproc::pyr_down_into(
                unsafe { src_ptr.as_ref() },
                unsafe { dst_ptr.as_mut() },
                &mut local_scratch,
            )
        })
        .map_err(|e| to_py_err(py, e))
    }
}

#[pyfunction]
fn pyr_up(py: Python<'_>, src: &Bound<'_, PyAny>) -> PyResult<PyMat> {
    let input = MatInput::from_any(py, src, TensorLayout::Hwc)?;
    let ptr = SendMatPtr(input.as_mat() as *const Mat);
    let out = py
        .allow_threads(|| imgproc::pyr_up(unsafe { ptr.as_ref() }))
        .map_err(|e| to_py_err(py, e))?;
    Ok(PyMat::from_mat(out))
}

#[pyfunction]
#[pyo3(signature = (src, dst, scratch = None))]
fn pyr_up_into(
    py: Python<'_>,
    src: &Bound<'_, PyAny>,
    dst: &Bound<'_, PyMat>,
    scratch: Option<&Bound<'_, PyScratchBuf>>,
) -> PyResult<()> {
    let input = MatInput::from_any(py, src, TensorLayout::Hwc)?;
    let mut dst_ref = dst.try_borrow_mut()?;
    dst_ref.ensure_no_active_exports()?;
    let src_ptr = SendMatPtr(input.as_mat() as *const Mat);
    let mut dst_ptr = SendMatMutPtr(&mut dst_ref.inner as *mut Mat);
    if let Some(sc_bound) = scratch {
        let mut sc_ref = sc_bound.try_borrow_mut()?;
        let mut sc_ptr = SendScratchPtr(&mut sc_ref.inner as *mut ScratchBuf);
        py.allow_threads(|| {
            imgproc::pyr_up_into(
                unsafe { src_ptr.as_ref() },
                unsafe { dst_ptr.as_mut() },
                unsafe { sc_ptr.as_mut() },
            )
        })
        .map_err(|e| to_py_err(py, e))
    } else {
        let mut local_scratch = ScratchBuf::new();
        py.allow_threads(|| {
            imgproc::pyr_up_into(
                unsafe { src_ptr.as_ref() },
                unsafe { dst_ptr.as_mut() },
                &mut local_scratch,
            )
        })
        .map_err(|e| to_py_err(py, e))
    }
}

#[pyfunction]
#[pyo3(signature = (src, channel = None))]
fn calc_hist(py: Python<'_>, src: &Bound<'_, PyAny>, channel: Option<u8>) -> PyResult<Vec<u32>> {
    let input = MatInput::from_any(py, src, TensorLayout::Hwc)?;
    let ptr = SendMatPtr(input.as_mat() as *const Mat);
    let hist = py
        .allow_threads(|| {
            let mut bins = [0u32; 256];
            if let Some(ch) = channel {
                imgproc::calc_hist_channel_into(unsafe { ptr.as_ref() }, ch, &mut bins)?;
            } else {
                imgproc::calc_hist_into(unsafe { ptr.as_ref() }, &mut bins)?;
            }
            Ok(bins)
        })
        .map_err(|e| to_py_err(py, e))?;
    Ok(hist.to_vec())
}

#[pyfunction]
fn equalize_hist(py: Python<'_>, src: &Bound<'_, PyAny>) -> PyResult<PyMat> {
    let input = MatInput::from_any(py, src, TensorLayout::Hwc)?;
    let ptr = SendMatPtr(input.as_mat() as *const Mat);
    let out = py
        .allow_threads(|| imgproc::equalize_hist(unsafe { ptr.as_ref() }))
        .map_err(|e| to_py_err(py, e))?;
    Ok(PyMat::from_mat(out))
}

#[pyfunction]
fn equalize_hist_into(
    py: Python<'_>,
    src: &Bound<'_, PyAny>,
    dst: &Bound<'_, PyMat>,
) -> PyResult<()> {
    let input = MatInput::from_any(py, src, TensorLayout::Hwc)?;
    let mut dst_ref = dst.try_borrow_mut()?;
    dst_ref.ensure_no_active_exports()?;
    let src_ptr = SendMatPtr(input.as_mat() as *const Mat);
    let mut dst_ptr = SendMatMutPtr(&mut dst_ref.inner as *mut Mat);
    py.allow_threads(|| {
        imgproc::equalize_hist_into(unsafe { src_ptr.as_ref() }, unsafe { dst_ptr.as_mut() })
    })
    .map_err(|e| to_py_err(py, e))
}

// ---------------------------------------------------------------------------
// 2D Drawing (in-place on Mat)
// ---------------------------------------------------------------------------

fn extract_point(obj: &Bound<'_, PyAny>) -> PyResult<Point> {
    if let Ok(p) = obj.extract::<PyPoint>() {
        return Ok(p.into());
    }
    if let Ok((x, y)) = obj.extract::<(i32, i32)>() {
        return Ok(Point::new(x, y));
    }
    Err(PyValueError::new_err(
        "expected Point or (x, y) tuple of ints",
    ))
}

fn extract_rect(obj: &Bound<'_, PyAny>) -> PyResult<Rect> {
    if let Ok(r) = obj.extract::<PyRect>() {
        return Ok(r.into());
    }
    if let Ok((x, y, w, h)) = obj.extract::<(i32, i32, i32, i32)>() {
        return Ok(Rect::new(x, y, w, h));
    }
    Err(PyValueError::new_err(
        "expected Rect or (x, y, width, height) tuple of ints",
    ))
}

fn extract_scalar(obj: &Bound<'_, PyAny>) -> PyResult<Scalar> {
    if let Ok(s) = obj.extract::<PyScalar>() {
        return Ok(s.inner);
    }
    if let Ok((b, g, r)) = obj.extract::<(u8, u8, u8)>() {
        return Ok(Scalar::new(b, g, r));
    }
    if let Ok(v) = obj.extract::<u8>() {
        return Ok(Scalar::all(v));
    }
    Err(PyValueError::new_err(
        "expected Scalar, (b, g, r) tuple, or int u8",
    ))
}

#[pyfunction]
#[pyo3(signature = (mat, rect, color, thickness = 1))]
fn rectangle(
    mat: &Bound<'_, PyMat>,
    rect: &Bound<'_, PyAny>,
    color: &Bound<'_, PyAny>,
    thickness: i32,
) -> PyResult<()> {
    let r = extract_rect(rect)?;
    let c = extract_scalar(color)?;
    let mut m = mat.try_borrow_mut()?;
    imgproc::rectangle(&mut m.inner, r, c, thickness);
    Ok(())
}

#[pyfunction]
#[pyo3(signature = (mat, pt1, pt2, color, thickness = 1))]
fn line(
    mat: &Bound<'_, PyMat>,
    pt1: &Bound<'_, PyAny>,
    pt2: &Bound<'_, PyAny>,
    color: &Bound<'_, PyAny>,
    thickness: i32,
) -> PyResult<()> {
    let p1 = extract_point(pt1)?;
    let p2 = extract_point(pt2)?;
    let c = extract_scalar(color)?;
    let mut m = mat.try_borrow_mut()?;
    imgproc::line(&mut m.inner, p1, p2, c, thickness);
    Ok(())
}

#[pyfunction]
#[pyo3(signature = (mat, center, radius, color, thickness = 1))]
fn circle(
    mat: &Bound<'_, PyMat>,
    center: &Bound<'_, PyAny>,
    radius: i32,
    color: &Bound<'_, PyAny>,
    thickness: i32,
) -> PyResult<()> {
    let ctr = extract_point(center)?;
    let c = extract_scalar(color)?;
    let mut m = mat.try_borrow_mut()?;
    imgproc::circle(&mut m.inner, ctr, radius, c, thickness);
    Ok(())
}

#[pyfunction]
#[pyo3(signature = (mat, pts, is_closed, color, thickness = 1))]
fn polylines(
    mat: &Bound<'_, PyMat>,
    pts: Vec<Bound<'_, PyAny>>,
    is_closed: bool,
    color: &Bound<'_, PyAny>,
    thickness: i32,
) -> PyResult<()> {
    let rust_pts: Vec<Point> = pts
        .iter()
        .map(extract_point)
        .collect::<PyResult<Vec<_>>>()?;
    let c = extract_scalar(color)?;
    let mut m = mat.try_borrow_mut()?;
    imgproc::polylines(&mut m.inner, &rust_pts, is_closed, c, thickness);
    Ok(())
}

#[pyfunction]
fn put_text(
    mat: &Bound<'_, PyMat>,
    text: &str,
    org: &Bound<'_, PyAny>,
    font_scale: f32,
    color: &Bound<'_, PyAny>,
) -> PyResult<()> {
    let p = extract_point(org)?;
    let c = extract_scalar(color)?;
    let mut m = mat.try_borrow_mut()?;
    imgproc::put_text(&mut m.inner, text, p, font_scale, c);
    Ok(())
}

/// Register all `imgproc` enums, structs, and functions on `_core`.
pub fn register_imgproc(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyColorConversionCode>()?;
    m.add_class::<PyFlipCode>()?;
    m.add_class::<PyRotateCode>()?;
    m.add_class::<PyInterpolation>()?;
    m.add_class::<PyBlurKernel>()?;
    m.add_class::<PyColorMap>()?;
    m.add_class::<PyBorderMode>()?;
    m.add_class::<PyThresholdType>()?;
    m.add_class::<PyLetterboxInfo>()?;
    m.add_class::<PyBlobResizeMode>()?;
    m.add_class::<PyBlobConfig>()?;

    m.add_function(wrap_pyfunction!(cvt_color, m)?)?;
    m.add_function(wrap_pyfunction!(cvt_color_into, m)?)?;
    m.add_function(wrap_pyfunction!(flip, m)?)?;
    m.add_function(wrap_pyfunction!(flip_into, m)?)?;
    m.add_function(wrap_pyfunction!(rotate, m)?)?;
    m.add_function(wrap_pyfunction!(rotate_into, m)?)?;
    m.add_function(wrap_pyfunction!(resize, m)?)?;
    m.add_function(wrap_pyfunction!(resize_into, m)?)?;
    m.add_function(wrap_pyfunction!(letterbox, m)?)?;
    m.add_function(wrap_pyfunction!(letterbox_into, m)?)?;
    m.add_function(wrap_pyfunction!(blob_from_image, m)?)?;
    m.add_function(wrap_pyfunction!(blob_from_image_into, m)?)?;
    m.add_function(wrap_pyfunction!(gaussian_blur, m)?)?;
    m.add_function(wrap_pyfunction!(gaussian_blur_into, m)?)?;
    m.add_function(wrap_pyfunction!(box_blur, m)?)?;
    m.add_function(wrap_pyfunction!(box_blur_into, m)?)?;
    m.add_function(wrap_pyfunction!(sharpen, m)?)?;
    m.add_function(wrap_pyfunction!(sharpen_into, m)?)?;
    m.add_function(wrap_pyfunction!(sobel, m)?)?;
    m.add_function(wrap_pyfunction!(sobel_into, m)?)?;
    m.add_function(wrap_pyfunction!(canny, m)?)?;
    m.add_function(wrap_pyfunction!(canny_into, m)?)?;
    m.add_function(wrap_pyfunction!(threshold, m)?)?;
    m.add_function(wrap_pyfunction!(threshold_into, m)?)?;
    m.add_function(wrap_pyfunction!(clahe, m)?)?;
    m.add_function(wrap_pyfunction!(clahe_into, m)?)?;
    m.add_function(wrap_pyfunction!(apply_color_map, m)?)?;
    m.add_function(wrap_pyfunction!(apply_color_map_into, m)?)?;
    m.add_function(wrap_pyfunction!(get_rotation_matrix_2d, m)?)?;
    m.add_function(wrap_pyfunction!(warp_affine, m)?)?;
    m.add_function(wrap_pyfunction!(warp_affine_into, m)?)?;
    m.add_function(wrap_pyfunction!(warp_perspective, m)?)?;
    m.add_function(wrap_pyfunction!(warp_perspective_into, m)?)?;
    m.add_function(wrap_pyfunction!(remap, m)?)?;
    m.add_function(wrap_pyfunction!(remap_into, m)?)?;
    m.add_function(wrap_pyfunction!(pyr_down, m)?)?;
    m.add_function(wrap_pyfunction!(pyr_down_into, m)?)?;
    m.add_function(wrap_pyfunction!(pyr_up, m)?)?;
    m.add_function(wrap_pyfunction!(pyr_up_into, m)?)?;
    m.add_function(wrap_pyfunction!(calc_hist, m)?)?;
    m.add_function(wrap_pyfunction!(equalize_hist, m)?)?;
    m.add_function(wrap_pyfunction!(equalize_hist_into, m)?)?;
    m.add_function(wrap_pyfunction!(rectangle, m)?)?;
    m.add_function(wrap_pyfunction!(line, m)?)?;
    m.add_function(wrap_pyfunction!(circle, m)?)?;
    m.add_function(wrap_pyfunction!(polylines, m)?)?;
    m.add_function(wrap_pyfunction!(put_text, m)?)?;
    Ok(())
}
