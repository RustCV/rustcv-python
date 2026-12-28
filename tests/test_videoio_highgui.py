"""Hardware-free VideoCapture (SimulatedCamera), CancelHandle, and HighGUI main-thread tests."""

from __future__ import annotations

import threading

import numpy as np
import pytest

import rustcv


def test_simulated_video_capture_zero_alloc_hot_reload_and_cancel() -> None:
    sim = rustcv.SimulatedCamera(
        width=64,
        height=48,
        pixel_format=rustcv.PixelFormat.Bgr24,
        pattern=rustcv.Pattern.solid_bgr(10, 20, 30),
        max_frames=10,
    )
    with rustcv.VideoCapture.from_simulated(sim) as cap:
        assert cap.is_opened() is True
        assert cap.width == 64 and cap.height == 48

        # Allocating read() -> (bool, Mat)
        ok, frame = cap.read()
        assert ok is True
        arr = np.asarray(frame)
        assert arr.shape == (48, 64, 3)
        assert tuple(arr[0, 0]) == (10, 20, 30)

        # Zero-allocation in-place read(dst=...) -> bool
        dst = rustcv.Mat(48, 64, 3, rustcv.ElementType.U8)
        ptr = dst.data_ptr
        ok2 = cap.read(dst)
        assert ok2 is True
        assert dst.data_ptr == ptr
        assert tuple(np.asarray(dst)[0, 0]) == (10, 20, 30)

        # Hot-reload resolution
        cap.set_resolution(128, 96)
        assert cap.width == 128 and cap.height == 96
        ok3, frame3 = cap.read()
        assert ok3 is True
        assert frame3.rows == 96 and frame3.cols == 128

        # StreamStats telemetry
        stats = cap.stats()
        assert stats is not None
        assert stats.frames_delivered >= 3
        assert stats.decode_errors == 0

        # CancelHandle cleanly cancels capture
        cancel = cap.cancel_handle()
        assert cancel is not None
        assert cancel.is_cancelled() is False
        cancel.cancel()
        assert cancel.is_cancelled() is True
        with pytest.raises(rustcv.CameraCancelledError):
            cap.read()

    assert cap.is_opened() is False


def test_device_enumeration_and_permission_status() -> None:
    status = rustcv.permission_status()
    assert status in {
        rustcv.PermissionStatus.Granted,
        rustcv.PermissionStatus.Denied,
        rustcv.PermissionStatus.NotDetermined,
        rustcv.PermissionStatus.Restricted,
    }
    devices = rustcv.list_devices()
    assert isinstance(devices, list)


def test_highgui_rejects_non_main_thread_deterministically() -> None:
    assert rustcv.KEY_ESCAPE == 27
    assert rustcv.KEY_SPACE == 32
    assert rustcv.is_window_open("nonexistent_window") is False
    # wait_key(0) with no open windows returns -1 immediately without hanging
    assert rustcv.wait_key(0) == -1

    # Partial CameraConfig resolution raises ValueError
    with pytest.raises(ValueError):
        rustcv.CameraConfig(width=640)
    with pytest.raises(ValueError):
        rustcv.CameraConfig(height=480)

    caught: list[Exception] = []

    def worker() -> None:
        try:
            img = rustcv.Mat(16, 16, 3, rustcv.ElementType.U8)
            rustcv.imshow("bg", img)
        except Exception as exc:  # noqa: BLE001
            caught.append(exc)

    t = threading.Thread(target=worker)
    t.start()
    t.join()
    assert len(caught) == 1
    assert isinstance(caught[0], rustcv.WindowError)
