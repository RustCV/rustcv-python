//! Python bindings for [`rustcv::imgcodecs`] (`imread`, `imdecode`, `imwrite`,
//! `imencode`) with full GIL release and decompression-bomb limits.

use std::path::PathBuf;

use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rustcv::imgcodecs::{
    imdecode_with_limits, imencode as core_imencode, imread_with_limits, imwrite as core_imwrite,
    ImageDecodeLimits, ImageFormat, ImreadMode,
};
use rustcv::TensorLayout;

use crate::buffer::{MatInput, SendMatPtr};
use crate::error::to_py_err;
use crate::mat::PyMat;

/// Supported image container formats (`Png`, `Jpeg`, `Bmp`).
#[pyclass(name = "ImageFormat", eq, eq_int)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PyImageFormat {
    Png = 0,
    Jpeg = 1,
    Bmp = 2,
}

impl From<PyImageFormat> for ImageFormat {
    fn from(v: PyImageFormat) -> Self {
        match v {
            PyImageFormat::Png => ImageFormat::Png,
            PyImageFormat::Jpeg => ImageFormat::Jpeg,
            PyImageFormat::Bmp => ImageFormat::Bmp,
        }
    }
}

/// Channel conversion mode for `imread` / `imdecode`.
#[pyclass(name = "ImreadMode", eq, eq_int)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PyImreadMode {
    Color = 0,
    Grayscale = 1,
    Unchanged = 2,
}

impl From<PyImreadMode> for ImreadMode {
    fn from(v: PyImreadMode) -> Self {
        match v {
            PyImreadMode::Color => ImreadMode::Color,
            PyImreadMode::Grayscale => ImreadMode::Grayscale,
            PyImreadMode::Unchanged => ImreadMode::Unchanged,
        }
    }
}

/// Resource limits enforced during image decoding to prevent decompression bombs.
#[pyclass(name = "ImageDecodeLimits", eq)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PyImageDecodeLimits {
    inner: ImageDecodeLimits,
}

#[pymethods]
impl PyImageDecodeLimits {
    #[new]
    #[pyo3(signature = (max_width = 16_384, max_height = 16_384, max_alloc_bytes = 512 * 1024 * 1024))]
    fn new(max_width: u32, max_height: u32, max_alloc_bytes: u64) -> Self {
        Self {
            inner: ImageDecodeLimits {
                max_width,
                max_height,
                max_alloc_bytes,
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
    fn max_alloc_bytes(&self) -> u64 {
        self.inner.max_alloc_bytes
    }

    fn __repr__(&self) -> String {
        format!(
            "ImageDecodeLimits(max_width={}, max_height={}, max_alloc_bytes={})",
            self.inner.max_width, self.inner.max_height, self.inner.max_alloc_bytes
        )
    }
}

fn parse_image_format(obj: &Bound<'_, PyAny>) -> PyResult<ImageFormat> {
    if let Ok(fmt) = obj.extract::<PyImageFormat>() {
        return Ok(fmt.into());
    }
    if let Ok(ext) = obj.extract::<String>() {
        let lower = ext.trim().trim_start_matches('.').to_ascii_lowercase();
        return match lower.as_str() {
            "png" => Ok(ImageFormat::Png),
            "jpg" | "jpeg" => Ok(ImageFormat::Jpeg),
            "bmp" => Ok(ImageFormat::Bmp),
            other => Err(PyValueError::new_err(format!(
                "unsupported image format '{other}'; expected 'png', 'jpg'/'jpeg', or 'bmp'"
            ))),
        };
    }
    Err(PyValueError::new_err(
        "format must be an ImageFormat enum or extension string ('.png', '.jpg', '.bmp')",
    ))
}

/// Read an image file (PNG/JPEG/BMP) from disk into a `Mat` (releases the GIL).
#[pyfunction]
#[pyo3(signature = (path, mode = PyImreadMode::Color, limits = None))]
fn imread(
    py: Python<'_>,
    path: PathBuf,
    mode: PyImreadMode,
    limits: Option<PyImageDecodeLimits>,
) -> PyResult<PyMat> {
    let rust_mode: ImreadMode = mode.into();
    let rust_limits = limits.map(|l| l.inner).unwrap_or_default();
    let mat = py
        .allow_threads(|| imread_with_limits(&path, rust_mode, &rust_limits))
        .map_err(|e| to_py_err(py, e))?;
    Ok(PyMat::from_mat(mat))
}

/// Decode an in-memory PNG/JPEG/BMP byte buffer (`bytes`, `bytearray`, `memoryview`, or `np.ndarray`)
/// into a `Mat` (releases the GIL).
#[pyfunction]
#[pyo3(signature = (buf, mode = PyImreadMode::Color, limits = None))]
fn imdecode(
    py: Python<'_>,
    buf: &Bound<'_, PyAny>,
    mode: PyImreadMode,
    limits: Option<PyImageDecodeLimits>,
) -> PyResult<PyMat> {
    let rust_mode: ImreadMode = mode.into();
    let rust_limits = limits.map(|l| l.inner).unwrap_or_default();
    let owned: Vec<u8> = if let Ok(slice) = buf.extract::<&[u8]>() {
        slice.to_vec()
    } else {
        let py_buf = PyBuffer::<u8>::get(buf)?;
        py_buf.to_vec(py)?
    };
    let mat = py
        .allow_threads(|| imdecode_with_limits(&owned, rust_mode, &rust_limits))
        .map_err(|e| to_py_err(py, e))?;
    Ok(PyMat::from_mat(mat))
}

/// Write a `Mat` or PEP 3118 buffer to disk (PNG/JPEG/BMP, releases the GIL).
#[pyfunction]
fn imwrite(py: Python<'_>, path: PathBuf, mat: &Bound<'_, PyAny>) -> PyResult<()> {
    let input = MatInput::from_any(py, mat, TensorLayout::Hwc)?;
    let ptr = SendMatPtr(input.as_mat() as *const rustcv::Mat);
    py.allow_threads(|| {
        // SAFETY: `input` remains pinned on this stack frame for the duration of the call.
        let m = unsafe { ptr.as_ref() };
        core_imwrite(&path, m)
    })
    .map_err(|e| to_py_err(py, e))
}

/// Encode a `Mat` or PEP 3118 buffer into in-memory PNG/JPEG/BMP bytes (releases the GIL).
#[pyfunction]
fn imencode<'py>(
    py: Python<'py>,
    format: &Bound<'py, PyAny>,
    mat: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyBytes>> {
    let fmt = parse_image_format(format)?;
    let input = MatInput::from_any(py, mat, TensorLayout::Hwc)?;
    let ptr = SendMatPtr(input.as_mat() as *const rustcv::Mat);
    let encoded = py
        .allow_threads(|| {
            // SAFETY: `input` remains pinned on this stack frame for the duration of the call.
            let m = unsafe { ptr.as_ref() };
            core_imencode(fmt, m)
        })
        .map_err(|e| to_py_err(py, e))?;
    Ok(PyBytes::new(py, &encoded))
}

/// Register `imgcodecs` types and functions on `_core`.
pub fn register_imgcodecs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyImageFormat>()?;
    m.add_class::<PyImreadMode>()?;
    m.add_class::<PyImageDecodeLimits>()?;
    m.add_function(wrap_pyfunction!(imread, m)?)?;
    m.add_function(wrap_pyfunction!(imdecode, m)?)?;
    m.add_function(wrap_pyfunction!(imwrite, m)?)?;
    m.add_function(wrap_pyfunction!(imencode, m)?)?;
    Ok(())
}
