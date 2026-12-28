//! Core [`PyMat`], [`PyMatPool`], [`PyPooledMat`], and [`PyScratchBuf`] classes
//! with zero-copy PEP 3118 `Py_buffer` export and CPU DLPack v1.0 interop.

use std::ffi::c_void;
use std::os::raw::c_int;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use pyo3::exceptions::{PyBufferError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use rustcv::{ElementType, Mat, ScratchBuf, TensorLayout};

use crate::buffer::mat_from_py_buffer;
use crate::dlpack::export_mat_dlpack;
use crate::error::to_py_err;
use crate::types::{PyColorRange, PyColorSpace, PyElementType, PyRect, PyTensorLayout};

/// Heap-owned shape/strides metadata attached to each active PEP 3118 `Py_buffer`.
struct BufferExportMeta {
    shape: Box<[ffi::Py_ssize_t]>,
    strides: Box<[ffi::Py_ssize_t]>,
    export_count: Arc<AtomicUsize>,
}

/// Core 2D image / 3D tensor matrix mirroring [`rustcv::Mat`].
///
/// Supports zero-copy PEP 3118 export (`np.asarray(mat)`, `memoryview(mat)`)
/// and zero-copy CPU DLPack v1.0 export (`torch.from_dlpack(mat)`,
/// `np.from_dlpack(mat)`). While any external view is alive, reallocating
/// mutations fail safely with `BufferError`.
#[pyclass(name = "Mat")]
pub struct PyMat {
    pub(crate) inner: Mat,
    pub(crate) export_count: Arc<AtomicUsize>,
}

impl PyMat {
    pub fn from_mat(inner: Mat) -> Self {
        Self {
            inner,
            export_count: Arc::new(AtomicUsize::new(0)),
        }
    }

    pub fn ensure_no_active_exports(&self) -> PyResult<()> {
        if self.export_count.load(Ordering::Acquire) > 0 {
            return Err(PyBufferError::new_err(
                "cannot resize or reallocate Mat while zero-copy buffer or DLPack exports are active",
            ));
        }
        Ok(())
    }
}

#[pymethods]
impl PyMat {
    /// Allocate a zero-initialized `Mat`.
    #[new]
    #[pyo3(signature = (rows, cols, channels = 3, elem_type = PyElementType::U8, layout = PyTensorLayout::Hwc))]
    fn new(
        py: Python<'_>,
        rows: i32,
        cols: i32,
        channels: u8,
        elem_type: PyElementType,
        layout: PyTensorLayout,
    ) -> PyResult<Self> {
        let mat = Mat::try_new_with_layout(rows, cols, channels, elem_type.into(), layout.into())
            .map_err(|e| to_py_err(py, e))?;
        Ok(Self::from_mat(mat))
    }

    /// Allocate a row-aligned `Mat` (e.g., `alignment = SIMD_ALIGN` (64) or `PAGE_ALIGN` (4096)).
    #[staticmethod]
    #[pyo3(signature = (rows, cols, channels = 3, elem_type = PyElementType::U8, alignment = rustcv::SIMD_ALIGN, layout = PyTensorLayout::Hwc))]
    fn aligned(
        py: Python<'_>,
        rows: i32,
        cols: i32,
        channels: u8,
        elem_type: PyElementType,
        alignment: usize,
        layout: PyTensorLayout,
    ) -> PyResult<Self> {
        let mat = Mat::try_new_aligned(
            rows,
            cols,
            channels,
            elem_type.into(),
            layout.into(),
            alignment,
        )
        .map_err(|e| to_py_err(py, e))?;
        Ok(Self::from_mat(mat))
    }

    /// Create an empty `0x0` `Mat` placeholder suitable as a reusable `dst` target.
    #[staticmethod]
    fn empty() -> Self {
        Self::from_mat(Mat::empty())
    }

    /// Import a NumPy array or any PEP 3118 buffer into an owned `Mat`.
    #[staticmethod]
    #[pyo3(signature = (arr, layout = PyTensorLayout::Hwc))]
    fn from_numpy(
        py: Python<'_>,
        arr: &Bound<'_, PyAny>,
        layout: PyTensorLayout,
    ) -> PyResult<Self> {
        let mat = mat_from_py_buffer(py, arr, layout.into())?;
        Ok(Self::from_mat(mat))
    }

    /// Alias for `Mat.from_numpy` accepting any PEP 3118 buffer.
    #[staticmethod]
    #[pyo3(signature = (buf, layout = PyTensorLayout::Hwc))]
    fn from_buffer(
        py: Python<'_>,
        buf: &Bound<'_, PyAny>,
        layout: PyTensorLayout,
    ) -> PyResult<Self> {
        let mat = mat_from_py_buffer(py, buf, layout.into())?;
        Ok(Self::from_mat(mat))
    }

    #[getter]
    fn rows(&self) -> i32 {
        self.inner.rows
    }

    #[getter]
    fn cols(&self) -> i32 {
        self.inner.cols
    }

    #[getter]
    fn channels(&self) -> u8 {
        self.inner.channels
    }

    #[getter]
    fn step(&self) -> usize {
        self.inner.step
    }

    #[getter]
    fn elem_type(&self) -> PyElementType {
        self.inner.elem_type.into()
    }

    #[getter]
    fn layout(&self) -> PyTensorLayout {
        self.inner.layout.into()
    }

    #[getter]
    fn color_space(&self) -> PyColorSpace {
        self.inner.color_space.into()
    }

    #[setter]
    fn set_color_space(&mut self, cs: PyColorSpace) {
        self.inner.color_space = cs.into();
    }

    #[getter]
    fn color_range(&self) -> PyColorRange {
        self.inner.color_range.into()
    }

    #[setter]
    fn set_color_range(&mut self, cr: PyColorRange) {
        self.inner.color_range = cr.into();
    }

    #[getter]
    fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    #[getter]
    fn is_continuous(&self) -> bool {
        self.inner.is_continuous()
    }

    #[getter]
    fn pixel_bytes(&self) -> usize {
        self.inner.pixel_bytes()
    }

    #[getter]
    fn row_byte_width(&self) -> usize {
        self.inner.row_byte_width()
    }

    #[getter]
    fn nbytes(&self) -> usize {
        self.inner.data.len()
    }

    #[getter]
    fn shape(&self) -> Vec<usize> {
        let r = self.inner.rows.max(0) as usize;
        let c = self.inner.cols.max(0) as usize;
        let ch = self.inner.channels as usize;
        match self.inner.layout {
            TensorLayout::Hwc => {
                if ch == 1 {
                    vec![r, c]
                } else {
                    vec![r, c, ch]
                }
            }
            TensorLayout::Chw => vec![ch, r, c],
            _ => vec![r, c, ch],
        }
    }

    #[getter]
    fn data_ptr(&self) -> usize {
        self.inner.data.as_ptr() as usize
    }

    /// Return a deep copy of this `Mat`.
    fn clone(&self) -> Self {
        Self::from_mat(self.inner.clone())
    }

    /// Return a tightly packed (contiguous, zero row-padding) clone of this `Mat`.
    fn clone_packed(&self) -> Self {
        Self::from_mat(self.inner.clone_packed())
    }

    /// Crop an `Hwc` ROI into a newly owned tightly packed `Mat`.
    fn crop(&self, py: Python<'_>, rect: &PyRect) -> PyResult<Self> {
        let view = self
            .inner
            .roi((*rect).into())
            .map_err(|e| to_py_err(py, e))?;
        Ok(Self::from_mat(view.to_mat()))
    }

    /// Resize metadata and grow backing capacity in-place if needed (0 allocs when capacity suffices).
    #[pyo3(signature = (rows, cols, channels = 3, elem_type = PyElementType::U8))]
    fn ensure_size(
        &mut self,
        py: Python<'_>,
        rows: i32,
        cols: i32,
        channels: u8,
        elem_type: PyElementType,
    ) -> PyResult<()> {
        self.ensure_no_active_exports()?;
        self.inner
            .ensure_size(rows, cols, channels, elem_type.into())
            .map_err(|e| to_py_err(py, e))
    }

    /// Zero-copy PEP 3118 buffer export (`np.asarray(mat)`, `memoryview(mat)`).
    unsafe fn __getbuffer__(
        slf: Bound<'_, Self>,
        view: *mut ffi::Py_buffer,
        flags: c_int,
    ) -> PyResult<()> {
        if view.is_null() {
            return Err(PyBufferError::new_err("null Py_buffer view"));
        }
        let borrowed = slf.borrow();
        let mat = &borrowed.inner;
        if mat.is_empty() {
            return Err(PyBufferError::new_err(
                "cannot export an empty Mat via buffer protocol",
            ));
        }

        let elem_bytes = mat.elem_type.byte_size() as ffi::Py_ssize_t;
        let rows = mat.rows as ffi::Py_ssize_t;
        let cols = mat.cols as ffi::Py_ssize_t;
        let ch = mat.channels as ffi::Py_ssize_t;
        let step = mat.step as ffi::Py_ssize_t;

        let (shape, strides): (Box<[ffi::Py_ssize_t]>, Box<[ffi::Py_ssize_t]>) = match mat.layout {
            TensorLayout::Hwc => {
                if ch == 1 {
                    (Box::new([rows, cols]), Box::new([step, elem_bytes]))
                } else {
                    (
                        Box::new([rows, cols, ch]),
                        Box::new([step, ch * elem_bytes, elem_bytes]),
                    )
                }
            }
            TensorLayout::Chw => (
                Box::new([ch, rows, cols]),
                Box::new([rows * step, step, elem_bytes]),
            ),
            _ => {
                return Err(PyValueError::new_err(
                    "unsupported TensorLayout for buffer export",
                ));
            }
        };

        let is_c_contiguous = match mat.layout {
            TensorLayout::Hwc => step == cols * ch * elem_bytes,
            TensorLayout::Chw => step == cols * elem_bytes,
            _ => false,
        };
        let is_f_contiguous = is_c_contiguous && shape.iter().filter(|&&d| d > 1).count() <= 1;

        let wants_strides = (flags & ffi::PyBUF_STRIDES) == ffi::PyBUF_STRIDES;
        let wants_c = (flags & ffi::PyBUF_C_CONTIGUOUS) == ffi::PyBUF_C_CONTIGUOUS;
        let wants_f = (flags & ffi::PyBUF_F_CONTIGUOUS) == ffi::PyBUF_F_CONTIGUOUS;
        let wants_any = (flags & ffi::PyBUF_ANY_CONTIGUOUS) == ffi::PyBUF_ANY_CONTIGUOUS;

        if (!wants_strides && !is_c_contiguous)
            || (wants_c && !is_c_contiguous)
            || (wants_f && !is_f_contiguous)
            || (wants_any && !is_c_contiguous && !is_f_contiguous)
        {
            return Err(PyBufferError::new_err(
                "strided Mat does not satisfy requested contiguity flags; request a strided view or call clone_packed()",
            ));
        }

        let format_ptr = match mat.elem_type {
            ElementType::U8 => c"B".as_ptr(),
            ElementType::U16 => c"H".as_ptr(),
            ElementType::I16 => c"h".as_ptr(),
            ElementType::F16 => c"e".as_ptr(),
            ElementType::F32 => c"f".as_ptr(),
            _ => c"B".as_ptr(),
        };

        let export_count = Arc::clone(&borrowed.export_count);
        export_count.fetch_add(1, Ordering::AcqRel);

        let ndim = shape.len() as c_int;
        let mut meta = Box::new(BufferExportMeta {
            shape,
            strides,
            export_count,
        });
        let shape_ptr = meta.shape.as_mut_ptr();
        let strides_ptr = meta.strides.as_mut_ptr();

        let wants_nd = (flags & ffi::PyBUF_ND) == ffi::PyBUF_ND;
        let v = unsafe { &mut *view };
        v.buf = mat.data.as_ptr() as *mut c_void;
        v.obj = slf.into_ptr();
        v.len = rows * cols * ch * elem_bytes;
        v.readonly = 0;
        v.itemsize = elem_bytes;
        v.format = if (flags & ffi::PyBUF_FORMAT) != 0 {
            format_ptr as *mut std::ffi::c_char
        } else {
            std::ptr::null_mut()
        };
        v.ndim = if wants_nd { ndim } else { 0 };
        v.shape = if wants_nd {
            shape_ptr
        } else {
            std::ptr::null_mut()
        };
        v.strides = if wants_strides {
            strides_ptr
        } else {
            std::ptr::null_mut()
        };
        v.suboffsets = std::ptr::null_mut();
        v.internal = Box::into_raw(meta) as *mut c_void;
        Ok(())
    }

    unsafe fn __releasebuffer__(&self, view: *mut ffi::Py_buffer) {
        if view.is_null() {
            return;
        }
        let internal = unsafe { (*view).internal };
        if !internal.is_null() {
            let meta = unsafe { Box::from_raw(internal as *mut BufferExportMeta) };
            meta.export_count.fetch_sub(1, Ordering::AcqRel);
            unsafe { (*view).internal = std::ptr::null_mut() };
        }
    }

    /// Return the DLPack device tuple `(1, 0)` (`kDLCPU = 1`, `device_id = 0`).
    fn __dlpack_device__(&self) -> (i32, i32) {
        (1, 0)
    }

    /// Export this `Mat` as a zero-copy CPU DLPack v1.0 PyCapsule.
    #[pyo3(signature = (*, stream = None, max_version = None, dl_device = None, copy = None))]
    fn __dlpack__<'py>(
        slf: &Bound<'py, Self>,
        stream: Option<&Bound<'py, PyAny>>,
        max_version: Option<(u32, u32)>,
        dl_device: Option<(i32, i32)>,
        copy: Option<bool>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let _ = stream; // CPU host tensors require no device stream synchronization.
        export_mat_dlpack(slf, max_version, dl_device, copy)
    }

    fn __repr__(&self) -> String {
        format!(
            "Mat(rows={}, cols={}, channels={}, elem_type={:?}, layout={:?}, step={})",
            self.inner.rows,
            self.inner.cols,
            self.inner.channels,
            self.inner.elem_type,
            self.inner.layout,
            self.inner.step
        )
    }
}

/// Reusable scratch buffer for zero-allocation `imgproc` `*_into` calls.
#[pyclass(name = "ScratchBuf")]
pub struct PyScratchBuf {
    #[allow(dead_code)]
    pub(crate) inner: ScratchBuf,
}

#[pymethods]
impl PyScratchBuf {
    #[new]
    #[pyo3(signature = (capacity = 0))]
    fn new(capacity: usize) -> Self {
        Self {
            inner: if capacity > 0 {
                ScratchBuf::with_capacity(capacity)
            } else {
                ScratchBuf::new()
            },
        }
    }

    fn capacity(&self) -> usize {
        self.inner.capacity()
    }

    fn clear(&mut self) {
        self.inner.clear();
    }
}

struct PoolState {
    buffers: Mutex<Vec<Mat>>,
    max_pooled: usize,
}

impl PoolState {
    fn recycle(&self, mat: Mat) {
        if self.max_pooled == 0 || mat.data.capacity() == 0 {
            return;
        }
        let mut guard = self.buffers.lock().unwrap_or_else(|e| e.into_inner());
        if guard.len() < self.max_pooled {
            guard.push(mat);
        }
    }
}

/// Context-managed `Mat` checked out from a [`PyMatPool`].
#[pyclass(name = "PooledMat")]
pub struct PyPooledMat {
    pool: Arc<PoolState>,
    mat: Option<Py<PyMat>>,
}

#[pymethods]
impl PyPooledMat {
    /// Detach the checked-out `Mat` from the pool so it will not be recycled on `__exit__`.
    fn detach<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyMat>> {
        match self.mat.take() {
            Some(m) => Ok(m.bind(py).clone()),
            None => Err(PyValueError::new_err("PooledMat has already been released")),
        }
    }

    fn __enter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyMat>> {
        match &self.mat {
            Some(m) => Ok(m.bind(py).clone()),
            None => Err(PyValueError::new_err("PooledMat has already been released")),
        }
    }

    #[pyo3(signature = (_exc_type = None, _exc_val = None, _exc_tb = None))]
    fn __exit__(
        &mut self,
        py: Python<'_>,
        _exc_type: Option<&Bound<'_, PyAny>>,
        _exc_val: Option<&Bound<'_, PyAny>>,
        _exc_tb: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<bool> {
        if let Some(py_mat) = self.mat.take() {
            let mut borrowed = py_mat.bind(py).borrow_mut();
            // Only recycle back into the pool if no external zero-copy buffer/DLPack views remain alive.
            if borrowed.export_count.load(Ordering::Acquire) == 0 {
                let reclaimed = std::mem::replace(&mut borrowed.inner, Mat::empty());
                self.pool.recycle(reclaimed);
            }
        }
        Ok(false)
    }
}

/// Bounded, thread-safe recycling pool of [`PyMat`] buffers.
#[pyclass(name = "MatPool")]
pub struct PyMatPool {
    state: Arc<PoolState>,
}

#[pymethods]
impl PyMatPool {
    #[new]
    #[pyo3(signature = (max_pooled = 8))]
    fn new(max_pooled: usize) -> Self {
        Self {
            state: Arc::new(PoolState {
                buffers: Mutex::new(Vec::with_capacity(max_pooled.min(64))),
                max_pooled,
            }),
        }
    }

    #[getter]
    fn max_pooled(&self) -> usize {
        self.state.max_pooled
    }

    fn __len__(&self) -> usize {
        self.state
            .buffers
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .len()
    }

    fn is_empty(&self) -> bool {
        self.__len__() == 0
    }

    fn clear(&self) {
        let drained = {
            let mut guard = self.state.buffers.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *guard)
        };
        drop(drained);
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (count, rows, cols, channels = 3, elem_type = PyElementType::U8, layout = PyTensorLayout::Hwc))]
    fn prewarm(
        &self,
        py: Python<'_>,
        count: usize,
        rows: i32,
        cols: i32,
        channels: u8,
        elem_type: PyElementType,
        layout: PyTensorLayout,
    ) -> PyResult<()> {
        let elem: ElementType = elem_type.into();
        let lay: TensorLayout = layout.into();
        let current = self.__len__();
        let to_create = count.min(self.state.max_pooled.saturating_sub(current));
        let mut created = Vec::with_capacity(to_create);
        for _ in 0..to_create {
            created.push(
                Mat::try_new_with_layout(rows, cols, channels, elem, lay)
                    .map_err(|e| to_py_err(py, e))?,
            );
        }
        let mut guard = self.state.buffers.lock().unwrap_or_else(|e| e.into_inner());
        for m in created {
            if guard.len() < self.state.max_pooled {
                guard.push(m);
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (rows, cols, channels = 3, elem_type = PyElementType::U8, layout = PyTensorLayout::Hwc, alignment = 1))]
    fn acquire(
        &self,
        py: Python<'_>,
        rows: i32,
        cols: i32,
        channels: u8,
        elem_type: PyElementType,
        layout: PyTensorLayout,
        alignment: usize,
    ) -> PyResult<PyPooledMat> {
        let elem: ElementType = elem_type.into();
        let lay: TensorLayout = layout.into();
        let needed_bytes = (rows.max(0) as usize)
            .saturating_mul(cols.max(0) as usize)
            .saturating_mul(channels as usize)
            .saturating_mul(elem.byte_size());

        let (mut mat, from_pool) = if self.state.max_pooled == 0 {
            (Mat::empty(), false)
        } else {
            let mut guard = self.state.buffers.lock().unwrap_or_else(|e| e.into_inner());
            let pick_idx = guard
                .iter()
                .enumerate()
                .filter(|(_, m)| m.data.capacity() >= needed_bytes)
                .min_by_key(|(_, m)| m.data.capacity())
                .map(|(i, _)| i)
                .or_else(|| {
                    guard
                        .iter()
                        .enumerate()
                        .min_by_key(|(_, m)| m.data.capacity())
                        .map(|(i, _)| i)
                });
            match pick_idx {
                Some(idx) => (guard.swap_remove(idx), true),
                None => (Mat::empty(), false),
            }
        };

        if let Err(err) = mat.ensure_size_aligned(rows, cols, channels, elem, lay, alignment) {
            if from_pool {
                self.state.recycle(mat);
            }
            return Err(to_py_err(py, err));
        }

        let py_mat = Py::new(py, PyMat::from_mat(mat))?;
        Ok(PyPooledMat {
            pool: Arc::clone(&self.state),
            mat: Some(py_mat),
        })
    }
}

/// Register `Mat`, `MatPool`, `PooledMat`, `ScratchBuf`, and `from_dlpack` on `_core`.
pub fn register_mat(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyMat>()?;
    m.add_class::<PyScratchBuf>()?;
    m.add_class::<PyMatPool>()?;
    m.add_class::<PyPooledMat>()?;
    m.add_function(wrap_pyfunction!(crate::dlpack::from_dlpack, m)?)?;
    Ok(())
}
