//! Zero-copy PEP 3118 `Py_buffer` input borrowing and conversion helpers.
//!
//! Accepts either a [`PyMat`] or any Python object implementing PEP 3118
//! (`numpy.ndarray`, `memoryview`, `bytearray`, etc.)—including non-contiguous
//! row-strided slices—and constructs a borrowed [`rustcv::MatView`] or owned
//! [`rustcv::Mat`] without unnecessary copies.

use std::ffi::CStr;
use std::ptr;

use pyo3::exceptions::PyValueError;
use pyo3::ffi;
use pyo3::prelude::*;
use rustcv::{ElementType, Mat, TensorLayout};

use crate::error::to_py_err;
use crate::mat::PyMat;

/// Input image/tensor borrowed zero-copy from a [`PyMat`] or imported from a PEP 3118 buffer.
pub enum MatInput<'py> {
    Borrowed(PyRef<'py, PyMat>),
    Owned(Mat),
}

impl<'py> MatInput<'py> {
    /// Extract a `MatInput` from either a `rustcv.Mat` (zero-copy) or any PEP 3118 buffer.
    pub fn from_any(
        py: Python<'py>,
        obj: &Bound<'py, PyAny>,
        layout: TensorLayout,
    ) -> PyResult<Self> {
        if let Ok(mat_ref) = obj.downcast::<PyMat>() {
            Ok(Self::Borrowed(mat_ref.try_borrow()?))
        } else {
            Ok(Self::Owned(mat_from_py_buffer(py, obj, layout)?))
        }
    }

    pub fn as_mat(&self) -> &Mat {
        match self {
            Self::Borrowed(r) => &r.inner,
            Self::Owned(m) => m,
        }
    }
}

/// Raw immutable [`Mat`] pointer wrapper for zero-copy GIL-released execution.
///
/// # Safety
/// Must only be dereferenced while the owning [`MatInput`] (holding a `PyRef<PyMat>` or
/// owned `Mat`) remains pinned on the calling thread's stack.
#[derive(Clone, Copy)]
pub struct SendMatPtr(pub *const Mat);
unsafe impl Send for SendMatPtr {}
unsafe impl Sync for SendMatPtr {}

impl SendMatPtr {
    /// # Safety
    /// Caller guarantees the pointed-to [`Mat`] outlives the returned reference and is not mutated.
    pub unsafe fn as_ref(&self) -> &Mat {
        unsafe { &*self.0 }
    }
}

/// Raw mutable [`Mat`] pointer wrapper for zero-copy GIL-released `*_into` execution.
///
/// # Safety
/// Must only be dereferenced while the owning `PyRefMut<PyMat>` (with `export_count == 0`)
/// remains pinned on the calling thread's stack.
#[allow(dead_code)]
pub struct SendMatMutPtr(pub *mut Mat);
unsafe impl Send for SendMatMutPtr {}

#[allow(dead_code)]
impl SendMatMutPtr {
    /// # Safety
    /// Caller guarantees exclusive access for the duration of the returned mutable reference.
    pub unsafe fn as_mut(&mut self) -> &mut Mat {
        unsafe { &mut *self.0 }
    }
}

/// RAII guard for a CPython `Py_buffer` acquired via `PyObject_GetBuffer`.
pub struct PyBufferGuard {
    view: ffi::Py_buffer,
}

impl PyBufferGuard {
    /// Acquire a strided PEP 3118 buffer (read-only) from `obj`.
    pub fn acquire_ro(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        let mut view: ffi::Py_buffer = unsafe { std::mem::zeroed() };
        let flags = ffi::PyBUF_STRIDES | ffi::PyBUF_FORMAT;
        // SAFETY: `obj.as_ptr()` is a valid borrowed Python object pointer and the GIL is held.
        let rc = unsafe { ffi::PyObject_GetBuffer(obj.as_ptr(), &mut view, flags) };
        if rc != 0 {
            return Err(PyErr::fetch(obj.py()));
        }
        Ok(Self { view })
    }

    pub fn view(&self) -> &ffi::Py_buffer {
        &self.view
    }
}

impl Drop for PyBufferGuard {
    fn drop(&mut self) {
        // SAFETY: `self.view` was initialized by a successful `PyObject_GetBuffer`.
        unsafe {
            ffi::PyBuffer_Release(&mut self.view);
        }
    }
}

/// Map a PEP 3118 format string to a [`rustcv::ElementType`].
pub fn parse_format_to_elem_type(fmt: *const std::ffi::c_char) -> PyResult<ElementType> {
    if fmt.is_null() {
        return Ok(ElementType::U8);
    }
    // SAFETY: CPython guarantees `format` is a NUL-terminated C string when non-null.
    let s = unsafe { CStr::from_ptr(fmt) }
        .to_str()
        .map_err(|_| PyValueError::new_err("non-UTF-8 buffer format string"))?;
    let native_endian = if cfg!(target_endian = "little") {
        '<'
    } else {
        '>'
    };
    let trimmed = s
        .strip_prefix('@')
        .or_else(|| s.strip_prefix('='))
        .or_else(|| s.strip_prefix(native_endian))
        .unwrap_or(s);
    match trimmed {
        "B" => Ok(ElementType::U8),
        "H" => Ok(ElementType::U16),
        "h" => Ok(ElementType::I16),
        "e" => Ok(ElementType::F16),
        "f" => Ok(ElementType::F32),
        other => Err(PyValueError::new_err(format!(
            "unsupported buffer dtype format '{other}'; expected native-endian u8('B'), u16('H'), i16('h'), f16('e'), f32('f')"
        ))),
    }
}

fn validate_max_offset(dims: &[usize], strides: &[usize], elem_bytes: usize) -> PyResult<()> {
    let mut max_off = 0usize;
    for (&d, &s) in dims.iter().zip(strides.iter()) {
        let span = d
            .saturating_sub(1)
            .checked_mul(s)
            .ok_or_else(|| PyValueError::new_err("buffer stride arithmetic overflow"))?;
        max_off = max_off
            .checked_add(span)
            .ok_or_else(|| PyValueError::new_err("buffer stride arithmetic overflow"))?;
    }
    let end = max_off
        .checked_add(elem_bytes)
        .ok_or_else(|| PyValueError::new_err("buffer end offset overflow"))?;
    if end > isize::MAX as usize {
        return Err(PyValueError::new_err("buffer byte span exceeds isize::MAX"));
    }
    Ok(())
}

/// Copy any compatible PEP 3118 buffer (2D `[H, W]` or 3D `[H, W, C]` / `[C, H, W]`)
/// into an owned [`rustcv::Mat`], respecting arbitrary positive row strides.
pub fn mat_from_py_buffer(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    layout: TensorLayout,
) -> PyResult<Mat> {
    let guard = PyBufferGuard::acquire_ro(obj)?;
    let view = guard.view();
    let elem_type = parse_format_to_elem_type(view.format)?;
    let elem_bytes = elem_type.byte_size();
    if view.itemsize as usize != elem_bytes {
        return Err(PyValueError::new_err(format!(
            "buffer itemsize {} does not match element byte size {elem_bytes}",
            view.itemsize
        )));
    }
    if !view.suboffsets.is_null() {
        return Err(PyValueError::new_err(
            "indirect PEP 3118 buffers with suboffsets are not supported",
        ));
    }
    let ndim = view.ndim as usize;

    if ndim != 2 && ndim != 3 {
        return Err(PyValueError::new_err(format!(
            "expected a 2D or 3D buffer, got {ndim}D"
        )));
    }
    if view.shape.is_null() || view.strides.is_null() {
        return Err(PyValueError::new_err(
            "buffer did not provide shape and strides",
        ));
    }

    // SAFETY: `ndim` is 2 or 3 and CPython guarantees `shape` and `strides` have length `ndim`.
    let shape = unsafe { std::slice::from_raw_parts(view.shape, ndim) };
    let strides = unsafe { std::slice::from_raw_parts(view.strides, ndim) };

    if shape.iter().any(|&d| d < 0) || strides.iter().any(|&s| s < 0) {
        return Err(PyValueError::new_err(
            "negative dimensions or negative strides are not supported",
        ));
    }

    let dims_usize: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
    let strides_usize: Vec<usize> = strides.iter().map(|&s| s as usize).collect();
    validate_max_offset(&dims_usize, &strides_usize, elem_bytes)?;

    let (rows, cols, channels) = match (ndim, layout) {
        (2, _) => (shape[0] as usize, shape[1] as usize, 1usize),
        (3, TensorLayout::Hwc) => (shape[0] as usize, shape[1] as usize, shape[2] as usize),
        (3, TensorLayout::Chw) => (shape[1] as usize, shape[2] as usize, shape[0] as usize),
        _ => unreachable!(),
    };

    if rows == 0 || cols == 0 || channels == 0 || channels > u8::MAX as usize {
        return Err(PyValueError::new_err(format!(
            "invalid buffer shape ({rows}, {cols}, {channels})"
        )));
    }

    let rows_i32 =
        i32::try_from(rows).map_err(|_| PyValueError::new_err("buffer height exceeds i32::MAX"))?;
    let cols_i32 =
        i32::try_from(cols).map_err(|_| PyValueError::new_err("buffer width exceeds i32::MAX"))?;

    let mut mat = Mat::try_new_with_layout(rows_i32, cols_i32, channels as u8, elem_type, layout)
        .map_err(|e| to_py_err(py, e))?;

    let src_base = view.buf as *const u8;
    if src_base.is_null() {
        return Err(PyValueError::new_err("buffer data pointer is null"));
    }

    match (ndim, layout) {
        (2, _) => {
            let row_stride = strides[0] as usize;
            let col_stride = strides[1] as usize;
            let dst_step = mat.step;
            for r in 0..rows {
                let dst_row = &mut mat.data[r * dst_step..r * dst_step + cols * elem_bytes];
                if col_stride == elem_bytes {
                    // SAFETY: Source row is contiguous within the acquired PEP 3118 buffer.
                    unsafe {
                        ptr::copy_nonoverlapping(
                            src_base.add(r * row_stride),
                            dst_row.as_mut_ptr(),
                            cols * elem_bytes,
                        );
                    }
                } else {
                    for c in 0..cols {
                        unsafe {
                            ptr::copy_nonoverlapping(
                                src_base.add(r * row_stride + c * col_stride),
                                dst_row.as_mut_ptr().add(c * elem_bytes),
                                elem_bytes,
                            );
                        }
                    }
                }
            }
        }
        (3, TensorLayout::Hwc) => {
            let row_stride = strides[0] as usize;
            let col_stride = strides[1] as usize;
            let ch_stride = strides[2] as usize;
            let dst_step = mat.step;
            let row_bytes = cols * channels * elem_bytes;
            for r in 0..rows {
                let dst_row = &mut mat.data[r * dst_step..r * dst_step + row_bytes];
                if ch_stride == elem_bytes && col_stride == channels * elem_bytes {
                    unsafe {
                        ptr::copy_nonoverlapping(
                            src_base.add(r * row_stride),
                            dst_row.as_mut_ptr(),
                            row_bytes,
                        );
                    }
                } else {
                    for c in 0..cols {
                        for ch in 0..channels {
                            unsafe {
                                ptr::copy_nonoverlapping(
                                    src_base.add(r * row_stride + c * col_stride + ch * ch_stride),
                                    dst_row.as_mut_ptr().add((c * channels + ch) * elem_bytes),
                                    elem_bytes,
                                );
                            }
                        }
                    }
                }
            }
        }
        (3, TensorLayout::Chw) => {
            let ch_stride = strides[0] as usize;
            let row_stride = strides[1] as usize;
            let col_stride = strides[2] as usize;
            let dst_step = mat.step;
            let plane_bytes = rows * dst_step;
            let row_bytes = cols * elem_bytes;
            for ch in 0..channels {
                for r in 0..rows {
                    let dst_off = ch * plane_bytes + r * dst_step;
                    let dst_row = &mut mat.data[dst_off..dst_off + row_bytes];
                    if col_stride == elem_bytes {
                        unsafe {
                            ptr::copy_nonoverlapping(
                                src_base.add(ch * ch_stride + r * row_stride),
                                dst_row.as_mut_ptr(),
                                row_bytes,
                            );
                        }
                    } else {
                        for c in 0..cols {
                            unsafe {
                                ptr::copy_nonoverlapping(
                                    src_base.add(ch * ch_stride + r * row_stride + c * col_stride),
                                    dst_row.as_mut_ptr().add(c * elem_bytes),
                                    elem_bytes,
                                );
                            }
                        }
                    }
                }
            }
        }
        _ => unreachable!(),
    }

    Ok(mat)
}
