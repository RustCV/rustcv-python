//! Core enums and geometry value types (`ElementType`, `TensorLayout`,
//! `ColorSpace`, `ColorRange`, `Point`, `Rect`, `Scalar`).

use pyo3::prelude::*;

/// Scalar pixel/tensor element type mirroring [`rustcv::ElementType`].
#[pyclass(name = "ElementType", eq, eq_int)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PyElementType {
    U8 = 0,
    U16 = 1,
    F32 = 2,
    I16 = 3,
    F16 = 4,
}

impl From<PyElementType> for rustcv::ElementType {
    fn from(v: PyElementType) -> Self {
        match v {
            PyElementType::U8 => rustcv::ElementType::U8,
            PyElementType::U16 => rustcv::ElementType::U16,
            PyElementType::F32 => rustcv::ElementType::F32,
            PyElementType::I16 => rustcv::ElementType::I16,
            PyElementType::F16 => rustcv::ElementType::F16,
        }
    }
}

impl From<rustcv::ElementType> for PyElementType {
    fn from(v: rustcv::ElementType) -> Self {
        match v {
            rustcv::ElementType::U8 => PyElementType::U8,
            rustcv::ElementType::U16 => PyElementType::U16,
            rustcv::ElementType::F32 => PyElementType::F32,
            rustcv::ElementType::I16 => PyElementType::I16,
            rustcv::ElementType::F16 => PyElementType::F16,
            _ => PyElementType::U8,
        }
    }
}

#[pymethods]
impl PyElementType {
    /// Size of one scalar element in bytes (`1`, `2`, or `4`).
    fn byte_size(&self) -> usize {
        rustcv::ElementType::from(*self).byte_size()
    }

    /// PEP 3118 struct format code (`"B"`, `"H"`, `"h"`, `"e"`, `"f"`).
    fn format_char(&self) -> &'static str {
        match self {
            PyElementType::U8 => "B",
            PyElementType::U16 => "H",
            PyElementType::I16 => "h",
            PyElementType::F16 => "e",
            PyElementType::F32 => "f",
        }
    }
}

/// Memory layout of multi-channel matrices (`Hwc` interleaved vs `Chw` planar).
#[pyclass(name = "TensorLayout", eq, eq_int)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PyTensorLayout {
    Hwc = 0,
    Chw = 1,
}

impl From<PyTensorLayout> for rustcv::TensorLayout {
    fn from(v: PyTensorLayout) -> Self {
        match v {
            PyTensorLayout::Hwc => rustcv::TensorLayout::Hwc,
            PyTensorLayout::Chw => rustcv::TensorLayout::Chw,
        }
    }
}

impl From<rustcv::TensorLayout> for PyTensorLayout {
    fn from(v: rustcv::TensorLayout) -> Self {
        match v {
            rustcv::TensorLayout::Hwc => PyTensorLayout::Hwc,
            rustcv::TensorLayout::Chw => PyTensorLayout::Chw,
            _ => PyTensorLayout::Hwc,
        }
    }
}

/// Color space metadata carried by [`rustcv::Mat`].
#[pyclass(name = "ColorSpace", eq, eq_int)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PyColorSpace {
    Srgb = 0,
    Bt601 = 1,
    Bt709 = 2,
    Bt2020 = 3,
}

impl From<PyColorSpace> for rustcv::ColorSpace {
    fn from(v: PyColorSpace) -> Self {
        match v {
            PyColorSpace::Srgb => rustcv::ColorSpace::Srgb,
            PyColorSpace::Bt601 => rustcv::ColorSpace::Bt601,
            PyColorSpace::Bt709 => rustcv::ColorSpace::Bt709,
            PyColorSpace::Bt2020 => rustcv::ColorSpace::Bt2020,
        }
    }
}

impl From<rustcv::ColorSpace> for PyColorSpace {
    fn from(v: rustcv::ColorSpace) -> Self {
        match v {
            rustcv::ColorSpace::Srgb => PyColorSpace::Srgb,
            rustcv::ColorSpace::Bt601 => PyColorSpace::Bt601,
            rustcv::ColorSpace::Bt709 => PyColorSpace::Bt709,
            rustcv::ColorSpace::Bt2020 => PyColorSpace::Bt2020,
            _ => PyColorSpace::Srgb,
        }
    }
}

/// Quantization range metadata carried by [`rustcv::Mat`].
#[pyclass(name = "ColorRange", eq, eq_int)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PyColorRange {
    Full = 0,
    Limited = 1,
}

impl From<PyColorRange> for rustcv::ColorRange {
    fn from(v: PyColorRange) -> Self {
        match v {
            PyColorRange::Full => rustcv::ColorRange::Full,
            PyColorRange::Limited => rustcv::ColorRange::Limited,
        }
    }
}

impl From<rustcv::ColorRange> for PyColorRange {
    fn from(v: rustcv::ColorRange) -> Self {
        match v {
            rustcv::ColorRange::Full => PyColorRange::Full,
            rustcv::ColorRange::Limited => PyColorRange::Limited,
        }
    }
}

/// 2D integer pixel coordinate `(x, y)`.
#[pyclass(name = "Point", eq)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PyPoint {
    #[pyo3(get, set)]
    pub x: i32,
    #[pyo3(get, set)]
    pub y: i32,
}

#[pymethods]
impl PyPoint {
    #[new]
    fn new(x: i32, y: i32) -> Self {
        Self { x, y }
    }

    fn __repr__(&self) -> String {
        format!("Point(x={}, y={})", self.x, self.y)
    }
}

impl From<PyPoint> for rustcv::Point {
    fn from(p: PyPoint) -> Self {
        rustcv::Point::new(p.x, p.y)
    }
}

/// Axis-aligned integer rectangle `(x, y, width, height)`.
#[pyclass(name = "Rect", eq)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PyRect {
    #[pyo3(get, set)]
    pub x: i32,
    #[pyo3(get, set)]
    pub y: i32,
    #[pyo3(get, set)]
    pub width: i32,
    #[pyo3(get, set)]
    pub height: i32,
}

#[pymethods]
impl PyRect {
    #[new]
    fn new(x: i32, y: i32, width: i32, height: i32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "Rect(x={}, y={}, width={}, height={})",
            self.x, self.y, self.width, self.height
        )
    }
}

impl From<PyRect> for rustcv::Rect {
    fn from(r: PyRect) -> Self {
        rustcv::Rect::new(r.x, r.y, r.width, r.height)
    }
}

/// 3-channel 8-bit BGR color/padding value `(v0, v1, v2)`.
#[pyclass(name = "Scalar", eq)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PyScalar {
    pub inner: rustcv::Scalar,
}

#[pymethods]
impl PyScalar {
    #[new]
    #[pyo3(signature = (v0, v1 = 0, v2 = 0))]
    fn new(v0: u8, v1: u8, v2: u8) -> Self {
        Self {
            inner: rustcv::Scalar::new(v0, v1, v2),
        }
    }

    #[staticmethod]
    fn all(v: u8) -> Self {
        Self {
            inner: rustcv::Scalar::all(v),
        }
    }

    #[staticmethod]
    fn bgr(b: u8, g: u8, r: u8) -> Self {
        Self {
            inner: rustcv::Scalar::new(b, g, r),
        }
    }

    #[getter]
    fn v0(&self) -> u8 {
        self.inner.v0
    }

    #[getter]
    fn v1(&self) -> u8 {
        self.inner.v1
    }

    #[getter]
    fn v2(&self) -> u8 {
        self.inner.v2
    }

    #[getter]
    fn val(&self) -> (u8, u8, u8) {
        (self.inner.v0, self.inner.v1, self.inner.v2)
    }

    fn __repr__(&self) -> String {
        format!(
            "Scalar({}, {}, {})",
            self.inner.v0, self.inner.v1, self.inner.v2
        )
    }
}

/// Register core enums, geometry types, and alignment constants on `_core`.
pub fn register_types(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("SIMD_ALIGN", rustcv::SIMD_ALIGN)?;
    m.add("PAGE_ALIGN", rustcv::PAGE_ALIGN)?;
    m.add_class::<PyElementType>()?;
    m.add_class::<PyTensorLayout>()?;
    m.add_class::<PyColorSpace>()?;
    m.add_class::<PyColorRange>()?;
    m.add_class::<PyPoint>()?;
    m.add_class::<PyRect>()?;
    m.add_class::<PyScalar>()?;
    Ok(())
}
