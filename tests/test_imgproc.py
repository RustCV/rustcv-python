"""Tests for rustcv imgproc (color, resize, letterbox, blob, filters, warp, pyramid, hist, draw)."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

import rustcv


def _make_sample_bgr(h: int = 64, w: int = 80) -> np.ndarray:
    y, x = np.mgrid[0:h, 0:w]
    b = ((x * 3 + y * 2) % 256).astype(np.uint8)
    g = ((x * 5 + y) % 256).astype(np.uint8)
    r = ((x + y * 4) % 256).astype(np.uint8)
    return np.stack([b, g, r], axis=-1)


def test_cvt_color_golden_parity_with_cv2() -> None:
    bgr = _make_sample_bgr()
    rgb_rc = np.asarray(rustcv.cvt_color(bgr, rustcv.ColorConversionCode.BgrToRgb))
    rgb_cv = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    assert np.array_equal(rgb_rc, rgb_cv)

    gray_rc = np.asarray(rustcv.cvt_color(bgr, rustcv.ColorConversionCode.BgrToGray))
    gray_cv = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    assert np.max(np.abs(gray_rc.astype(np.int16) - gray_cv.astype(np.int16))) <= 1


def test_flip_rotate_and_resize_parity() -> None:
    bgr = _make_sample_bgr(32, 48)
    assert np.array_equal(
        np.asarray(rustcv.flip(bgr, rustcv.FlipCode.Horizontal)),
        cv2.flip(bgr, 1),
    )
    assert np.array_equal(
        np.asarray(rustcv.rotate(bgr, rustcv.RotateCode.Rotate90Clockwise)),
        cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE),
    )

    resized_rc = np.asarray(rustcv.resize(bgr, 64, 40, rustcv.Interpolation.Bilinear))
    resized_cv = cv2.resize(bgr, (64, 40), interpolation=cv2.INTER_LINEAR)
    assert resized_rc.shape == (40, 64, 3)
    assert np.max(np.abs(resized_rc.astype(np.int16) - resized_cv.astype(np.int16))) <= 1


def test_yolov8_blob_f32_and_f16_and_zero_alloc_into() -> None:
    bgr = _make_sample_bgr(120, 160)
    src = rustcv.Mat.from_numpy(bgr)

    cfg_f32 = rustcv.BlobConfig.yolov8(64, 64)
    blob, info = rustcv.blob_from_image(src, cfg_f32)
    assert info is not None
    assert blob.elem_type == rustcv.ElementType.F32
    assert blob.layout == rustcv.TensorLayout.Chw
    arr = np.asarray(blob)
    assert arr.shape == (3, 64, 64)
    assert arr.dtype == np.float32
    assert arr.min() >= 0.0 and arr.max() <= 1.0

    # Zero-allocation steady-state reuse via blob_from_image_into
    cfg_f16 = cfg_f32.with_elem_type(rustcv.ElementType.F16)
    dst = rustcv.Mat(64, 64, 3, rustcv.ElementType.F16, rustcv.TensorLayout.Chw)
    ptr_before = dst.data_ptr
    info2 = rustcv.blob_from_image_into(src, dst, cfg_f16)
    assert info2 is not None
    assert dst.data_ptr == ptr_before
    assert np.asarray(dst).dtype == np.float16


def test_filters_pyramids_hist_warp_and_drawing() -> None:
    bgr = _make_sample_bgr(64, 64)
    gray = rustcv.cvt_color(bgr, rustcv.ColorConversionCode.BgrToGray)

    blur5 = rustcv.gaussian_blur(bgr, rustcv.BlurKernel.Size5)
    assert blur5.rows == 64 and blur5.cols == 64

    box = rustcv.box_blur(bgr, 3)
    assert box.rows == 64 and box.cols == 64

    sharp = rustcv.sharpen(bgr)
    assert sharp.rows == 64 and sharp.cols == 64

    edges_sobel = rustcv.sobel(gray)
    edges_canny = rustcv.canny(gray, 50, 150)
    assert edges_sobel.channels == 1 and edges_canny.channels == 1

    thresh_mat, otsu_t = rustcv.threshold(gray, rustcv.ThresholdType.otsu())
    assert thresh_mat.channels == 1 and 0 <= otsu_t <= 255

    clahe_mat = rustcv.clahe(gray, 2.0, (4, 4))
    cmap = rustcv.apply_color_map(clahe_mat, rustcv.ColorMap.Jet)
    assert cmap.channels == 3

    down = rustcv.pyr_down(bgr)
    assert down.rows == 32 and down.cols == 32
    up = rustcv.pyr_up(down)
    assert up.rows == 64 and up.cols == 64

    hist = rustcv.calc_hist(gray)
    assert len(hist) == 256 and sum(hist) == 64 * 64
    eq = rustcv.equalize_hist(gray)
    assert eq.rows == 64 and eq.cols == 64

    rot_m = rustcv.get_rotation_matrix_2d((32.0, 32.0), 25.0, 1.0)
    warped = rustcv.warp_affine(bgr, rot_m, 64, 64)
    assert warped.rows == 64 and warped.cols == 64

    canvas = rustcv.Mat(64, 64, 3, rustcv.ElementType.U8)
    rustcv.rectangle(canvas, (4, 4, 20, 20), (0, 255, 0), -1)
    rustcv.line(canvas, (0, 0), (63, 63), (255, 0, 0), 2)
    rustcv.circle(canvas, (32, 32), 10, (0, 0, 255), 1)
    rustcv.polylines(canvas, [(10, 10), (50, 10), (30, 50)], True, (255, 255, 0), 1)
    rustcv.put_text(canvas, "RustCV", (4, 50), 1.0, (255, 255, 255))
    assert int(np.asarray(canvas).sum()) > 0


def test_into_aliasing_and_active_export_guards() -> None:
    mat = rustcv.Mat(16, 16, 3, rustcv.ElementType.U8)
    # src is dst must raise standard RuntimeError (PyBorrowMutError), never panic
    with pytest.raises(RuntimeError):
        rustcv.cvt_color_into(mat, mat, rustcv.ColorConversionCode.BgrToRgb)

    # dst with active zero-copy NumPy export must raise BufferError
    dst = rustcv.Mat(16, 16, 3, rustcv.ElementType.U8)
    view = np.asarray(dst)
    with pytest.raises(BufferError):
        rustcv.cvt_color_into(mat, dst, rustcv.ColorConversionCode.BgrToRgb)
    del view
