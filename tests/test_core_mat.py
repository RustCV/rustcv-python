"""Core Mat, geometry types, PEP 3118 zero-copy NumPy, DLPack v1.0, and MatPool tests."""

from __future__ import annotations

import gc

import numpy as np
import pytest

import rustcv


def test_core_enums_and_geometry_types() -> None:
    assert rustcv.SIMD_ALIGN == 64
    assert rustcv.PAGE_ALIGN == 4096

    assert rustcv.ElementType.U8.byte_size() == 1
    assert rustcv.ElementType.U16.byte_size() == 2
    assert rustcv.ElementType.I16.byte_size() == 2
    assert rustcv.ElementType.F16.byte_size() == 2
    assert rustcv.ElementType.F32.byte_size() == 4
    assert rustcv.ElementType.F16.format_char() == "e"

    p = rustcv.Point(10, 20)
    assert p == rustcv.Point(10, 20)
    p.x = 30
    assert p.x == 30 and p.y == 20

    r = rustcv.Rect(1, 2, 30, 40)
    assert r == rustcv.Rect(1, 2, 30, 40)

    s = rustcv.Scalar.bgr(10, 20, 30)
    assert s.val == (10, 20, 30)
    assert rustcv.Scalar.all(114).val == (114, 114, 114)


@pytest.mark.parametrize(
    ("elem_type", "np_dtype"),
    [
        (rustcv.ElementType.U8, np.uint8),
        (rustcv.ElementType.U16, np.uint16),
        (rustcv.ElementType.I16, np.int16),
        (rustcv.ElementType.F16, np.float16),
        (rustcv.ElementType.F32, np.float32),
    ],
)
@pytest.mark.parametrize("layout", [rustcv.TensorLayout.Hwc, rustcv.TensorLayout.Chw])
def test_mat_zero_copy_numpy_and_dlpack_roundtrip(
    elem_type: rustcv.ElementType,
    np_dtype: type[np.generic],
    layout: rustcv.TensorLayout,
) -> None:
    mat = rustcv.Mat(12, 17, 3, elem_type, layout)
    assert mat.rows == 12
    assert mat.cols == 17
    assert mat.channels == 3
    assert mat.elem_type == elem_type
    assert mat.layout == layout

    # Zero-copy PEP 3118 export via np.asarray
    arr = np.asarray(mat)
    assert arr.dtype == np_dtype
    expected_shape = (12, 17, 3) if layout == rustcv.TensorLayout.Hwc else (3, 12, 17)
    assert arr.shape == expected_shape
    assert arr.__array_interface__["data"][0] == mat.data_ptr

    # Mutating through zero-copy view updates underlying Mat memory directly
    arr[...] = 7
    assert np.all(np.asarray(mat) == 7)

    # Active buffer export prevents reallocating mutation (soundness guard)
    with pytest.raises(BufferError):
        mat.ensure_size(24, 24, 3, elem_type)

    # Zero-copy CPU DLPack v1.0 export -> NumPy
    assert mat.__dlpack_device__() == (1, 0)
    dl_arr = np.from_dlpack(mat)
    assert dl_arr.dtype == np_dtype
    assert dl_arr.shape == expected_shape
    assert dl_arr.__array_interface__["data"][0] == mat.data_ptr
    assert np.array_equal(dl_arr, arr)

    # Import back from NumPy via rustcv.from_dlpack
    reimported = rustcv.from_dlpack(dl_arr, layout)
    assert np.array_equal(np.asarray(reimported), arr)

    # Releasing all views unlocks ensure_size
    del arr
    del dl_arr
    gc.collect()
    mat.ensure_size(8, 8, 3, elem_type)
    assert mat.rows == 8 and mat.cols == 8


def test_mat_aligned_and_lifetime_survival_after_del() -> None:
    mat = rustcv.Mat.aligned(15, 19, 3, rustcv.ElementType.U8, rustcv.SIMD_ALIGN)
    assert mat.step % rustcv.SIMD_ALIGN == 0
    assert mat.step >= 19 * 3
    assert mat.is_continuous is False

    # Strided aligned Mat is exported as non-C-contiguous via memoryview; clone_packed() packs it
    mv = memoryview(mat)
    assert mv.c_contiguous is False
    with pytest.raises(TypeError):
        mv.cast("B")
    mv.release()

    packed = mat.clone_packed()
    assert packed.is_continuous is True
    assert memoryview(packed).c_contiguous is True
    assert len(bytearray(packed)) == 15 * 19 * 3

    arr = np.asarray(mat)
    arr[3, 4, 1] = 222
    ptr = mat.data_ptr

    # Delete Python reference to Mat; zero-copy NumPy view must stay alive & valid
    del mat
    gc.collect()
    assert arr.__array_interface__["data"][0] == ptr
    assert arr[3, 4, 1] == 222


def test_from_numpy_handles_non_contiguous_strided_slices() -> None:
    full = np.arange(20 * 30 * 3, dtype=np.uint8).reshape(20, 30, 3)
    roi_slice = full[4:14, 5:21, :]
    assert not roi_slice.flags["C_CONTIGUOUS"]

    mat = rustcv.Mat.from_numpy(roi_slice)
    assert mat.rows == 10 and mat.cols == 16 and mat.channels == 3
    assert np.array_equal(np.asarray(mat), roi_slice)

    cropped = mat.crop(rustcv.Rect(2, 3, 6, 5))
    assert cropped.rows == 5 and cropped.cols == 6
    assert np.array_equal(np.asarray(cropped), roi_slice[3:8, 2:8, :])


def test_dlpack_unconsumed_capsule_and_non_cpu_rejection() -> None:
    mat = rustcv.Mat(4, 4, 3, rustcv.ElementType.U8)

    # Reject non-CPU DLPack device requests cleanly
    with pytest.raises(BufferError):
        mat.__dlpack__(dl_device=(2, 0))

    # Unconsumed capsule must release export_count cleanly on GC (no leak / lockup)
    cap = mat.__dlpack__()
    del cap
    gc.collect()
    mat.ensure_size(6, 6, 3, rustcv.ElementType.U8)
    assert mat.rows == 6


def test_mat_pool_context_manager_recycles_buffers() -> None:
    pool = rustcv.MatPool(max_pooled=2)
    assert pool.max_pooled == 2
    assert len(pool) == 0

    pool.prewarm(1, 32, 32, 3, rustcv.ElementType.U8)
    assert len(pool) == 1

    with pool.acquire(32, 32, 3, rustcv.ElementType.U8) as m1:
        assert len(pool) == 0
        ptr1 = m1.data_ptr
        np.asarray(m1)[0, 0, 0] = 99
    assert len(pool) == 1

    # Next acquire reuses the exact same backing buffer pointer (0 heap allocs)
    with pool.acquire(32, 32, 3, rustcv.ElementType.U8) as m2:
        assert m2.data_ptr == ptr1
    assert len(pool) == 1

    pool.clear()
    assert len(pool) == 0
