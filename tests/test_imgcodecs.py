"""Tests for rustcv imgcodecs (imread, imwrite, imdecode, imencode, decode limits)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import rustcv


def test_png_bmp_jpeg_roundtrip_memory_and_disk(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    img = rng.integers(0, 256, size=(24, 32, 3), dtype=np.uint8)

    # Lossless PNG roundtrip via imencode / imdecode (bytes, bytearray, memoryview, np.ndarray)
    png_bytes = rustcv.imencode(rustcv.ImageFormat.Png, img)
    assert isinstance(png_bytes, bytes)
    assert len(png_bytes) > 0
    for payload in (
        png_bytes,
        bytearray(png_bytes),
        memoryview(png_bytes),
        np.frombuffer(png_bytes, dtype=np.uint8),
    ):
        decoded_png = rustcv.imdecode(payload, rustcv.ImreadMode.Color)
        assert np.array_equal(np.asarray(decoded_png), img)

    # Lossless BMP roundtrip via string extension & disk imwrite / imread
    bmp_path = tmp_path / "sample.bmp"
    rustcv.imwrite(str(bmp_path), decoded_png)
    from_disk = rustcv.imread(str(bmp_path), rustcv.ImreadMode.Color)
    assert np.array_equal(np.asarray(from_disk), img)

    # Grayscale decode mode
    gray = rustcv.imdecode(png_bytes, rustcv.ImreadMode.Grayscale)
    assert gray.channels == 1
    assert gray.rows == 24 and gray.cols == 32

    # JPEG encode/decode roundtrip (lossy)
    jpg_bytes = rustcv.imencode(".jpg", img)
    decoded_jpg = rustcv.imdecode(jpg_bytes)
    assert decoded_jpg.rows == 24 and decoded_jpg.cols == 32 and decoded_jpg.channels == 3


def test_decode_limits_reject_oversized_images() -> None:
    img = np.zeros((16, 16, 3), dtype=np.uint8)
    png_bytes = rustcv.imencode(".png", img)

    tiny_limits = rustcv.ImageDecodeLimits(max_width=8, max_height=8)
    with pytest.raises(rustcv.MemoryLimitExceededError):
        rustcv.imdecode(png_bytes, rustcv.ImreadMode.Color, tiny_limits)


def test_imread_missing_file_raises_rustcv_io_error(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.png"
    with pytest.raises(OSError):
        rustcv.imread(str(missing))
    with pytest.raises(rustcv.RustCvIoError):
        rustcv.imread(str(missing))
