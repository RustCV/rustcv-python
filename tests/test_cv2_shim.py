"""Golden parity and guardrail tests for the `from rustcv import cv2` migration shim."""

from __future__ import annotations

from pathlib import Path

import cv2 as real_cv2
import numpy as np
import pytest

import rustcv
from rustcv import cv2 as rc_cv2


def _sample_bgr(h: int = 48, w: int = 64) -> np.ndarray:
    y, x = np.mgrid[0:h, 0:w]
    b = ((x * 4 + y) % 256).astype(np.uint8)
    g = ((x + y * 5) % 256).astype(np.uint8)
    r = ((x * 2 + y * 3) % 256).astype(np.uint8)
    return np.stack([b, g, r], axis=-1)


def test_cv2_shim_imgcodecs_and_core_ops_match_opencv(tmp_path: Path) -> None:
    bgr = _sample_bgr()
    path = tmp_path / "img.png"
    assert rc_cv2.imwrite(str(path), bgr) is True
    loaded = rc_cv2.imread(str(path), rc_cv2.IMREAD_COLOR)
    assert loaded is not None
    assert np.array_equal(loaded, bgr)
    assert rc_cv2.imread(str(tmp_path / "missing.png")) is None

    ok, encoded = rc_cv2.imencode(".png", bgr)
    assert ok is True
    decoded = rc_cv2.imdecode(encoded, rc_cv2.IMREAD_COLOR)
    assert decoded is not None and np.array_equal(decoded, bgr)

    assert np.array_equal(
        rc_cv2.cvtColor(bgr, rc_cv2.COLOR_BGR2RGB),
        real_cv2.cvtColor(bgr, real_cv2.COLOR_BGR2RGB),
    )
    assert np.array_equal(rc_cv2.flip(bgr, 1), real_cv2.flip(bgr, 1))
    assert np.array_equal(
        rc_cv2.rotate(bgr, rc_cv2.ROTATE_180),
        real_cv2.rotate(bgr, real_cv2.ROTATE_180),
    )

    res_rc = rc_cv2.resize(bgr, (32, 24), interpolation=rc_cv2.INTER_LINEAR)
    res_cv = real_cv2.resize(bgr, (32, 24), interpolation=real_cv2.INTER_LINEAR)
    assert np.max(np.abs(res_rc.astype(np.int16) - res_cv.astype(np.int16))) <= 1

    # dsize=None with fx/fy matches OpenCV; invalid fx/fy raises ValueError
    half_rc = rc_cv2.resize(bgr, None, fx=0.5, fy=0.5)
    assert half_rc.shape == (24, 32, 3)
    with pytest.raises(ValueError):
        rc_cv2.resize(bgr, (0, 0), fx=0.0, fy=0.0)


def test_cv2_dnn_blob_from_image_matches_opencv() -> None:
    bgr = _sample_bgr(64, 64)
    blob_rc = rc_cv2.dnn.blobFromImage(
        bgr, scalefactor=1.0 / 255.0, size=(32, 32), mean=(10.0, 20.0, 30.0), swapRB=True
    )
    blob_cv = real_cv2.dnn.blobFromImage(
        bgr, scalefactor=1.0 / 255.0, size=(32, 32), mean=(10.0, 20.0, 30.0), swapRB=True
    )
    assert blob_rc.shape == (1, 3, 32, 32)
    assert blob_rc.dtype == np.float32
    assert blob_rc.shape == blob_cv.shape
    # Bilinear subpixel rounding differs by at most ~1/255
    assert np.max(np.abs(blob_rc - blob_cv)) <= 0.02

    # Scalar mean matches OpenCV Scalar(m, 0, 0, 0) semantics (channel 0 only)
    blob_scalar_rc = rc_cv2.dnn.blobFromImage(
        bgr, scalefactor=1.0, size=(64, 64), mean=10.0, swapRB=False
    )
    blob_scalar_cv = real_cv2.dnn.blobFromImage(
        bgr, scalefactor=1.0, size=(64, 64), mean=10.0, swapRB=False
    )
    assert np.allclose(blob_scalar_rc, blob_scalar_cv, atol=1e-4)

    # Grayscale input produces (1, 1, H, W)
    gray = rc_cv2.cvtColor(bgr, rc_cv2.COLOR_BGR2GRAY)
    blob_gray = rc_cv2.dnn.blobFromImage(gray, scalefactor=1.0 / 255.0, size=(32, 32))
    assert blob_gray.shape == (1, 1, 32, 32)


def test_cv2_filters_hist_drawing_and_tickmeter() -> None:
    bgr = _sample_bgr(48, 48)
    gray = rc_cv2.cvtColor(bgr, rc_cv2.COLOR_BGR2GRAY)

    assert rc_cv2.GaussianBlur(bgr, (5, 5), 0).shape == bgr.shape
    assert rc_cv2.blur(bgr, (3, 3)).shape == bgr.shape
    assert rc_cv2.Sobel(gray, rc_cv2.CV_8U, 1, 1).shape == gray.shape
    assert rc_cv2.Canny(gray, 50, 150).shape == gray.shape
    t, th = rc_cv2.threshold(gray, 0, 255, rc_cv2.THRESH_BINARY | rc_cv2.THRESH_OTSU)
    assert 0.0 <= t <= 255.0 and th.shape == gray.shape
    assert rc_cv2.createCLAHE(2.0, (4, 4)).apply(gray).shape == gray.shape
    assert rc_cv2.applyColorMap(gray, rc_cv2.COLORMAP_JET).shape == bgr.shape
    assert rc_cv2.pyrDown(bgr).shape == (24, 24, 3)
    assert rc_cv2.pyrUp(rc_cv2.pyrDown(bgr)).shape == bgr.shape
    hist = rc_cv2.calcHist([gray], [0], None, [256], [0, 256])
    assert hist.shape == (256, 1) and hist.dtype == np.float32
    assert rc_cv2.equalizeHist(gray).shape == gray.shape

    canvas = np.zeros((32, 32, 3), dtype=np.uint8)
    rc_cv2.rectangle(canvas, (2, 2), (10, 10), (0, 255, 0), rc_cv2.FILLED)
    rc_cv2.line(canvas, (0, 0), (31, 31), (255, 0, 0), 1)
    rc_cv2.circle(canvas, (16, 16), 5, (0, 0, 255), 1)
    rc_cv2.putText(canvas, "HI", (2, 24), rc_cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255))
    assert int(canvas.sum()) > 0

    tm = rc_cv2.TickMeter()
    tm.start()
    tm.stop()
    assert tm.getCounter() == 1


def test_cv2_simulated_videocapture_and_not_implemented_guardrails() -> None:
    sim = rustcv.SimulatedCamera(32, 24, max_frames=3)
    cap = rc_cv2.VideoCapture._from_rustcv(rustcv.VideoCapture.from_simulated(sim))
    assert cap.isOpened() is True
    assert cap.get(rc_cv2.CAP_PROP_FRAME_WIDTH) == 32.0
    assert cap.get(rc_cv2.CAP_PROP_FRAME_HEIGHT) == 24.0
    ok, frame = cap.read()
    assert ok is True and frame is not None and frame.shape == (24, 32, 3)
    assert cap.set(rc_cv2.CAP_PROP_FRAME_WIDTH, -10) is False
    cap.release()

    # Fail-loud Sobel & threshold guardrails
    gray = rc_cv2.cvtColor(_sample_bgr(16, 16), rc_cv2.COLOR_BGR2GRAY)
    with pytest.raises(NotImplementedError):
        rc_cv2.Sobel(gray, rc_cv2.CV_32F, 1, 1)
    with pytest.raises(NotImplementedError):
        rc_cv2.Sobel(gray, rc_cv2.CV_8U, 1, 0)
    with pytest.raises(NotImplementedError):
        rc_cv2.threshold(gray, 0, 255, 1 | rc_cv2.THRESH_OTSU)
    with pytest.raises(NotImplementedError):
        rc_cv2.threshold(gray, 128, 100, rc_cv2.THRESH_BINARY)

    with pytest.raises(NotImplementedError):
        rc_cv2.VideoCapture("movie.mp4")
    with pytest.raises(NotImplementedError):
        rc_cv2.VideoWriter()
    with pytest.raises(NotImplementedError):
        rc_cv2.resize(_sample_bgr(), (16, 16), interpolation=rc_cv2.INTER_AREA)
    with pytest.raises(NotImplementedError):
        rc_cv2.erode(_sample_bgr(), np.ones((3, 3), np.uint8))
    with pytest.raises(NotImplementedError):
        rc_cv2.getWindowProperty("win", 0)
