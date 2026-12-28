"""Bootstrap, runtime metadata, and structured exception hierarchy tests."""

from __future__ import annotations

import time

import rustcv


def test_version_and_simd_backend() -> None:
    assert rustcv.__version__ == "0.1.0"
    assert rustcv.simd_backend() in {"neon", "avx2", "wasm-simd128", "scalar"}
    assert isinstance(rustcv.parallel_enabled(), bool)
    assert rustcv.parallel_enabled() is True


def test_parallel_config_roundtrip() -> None:
    original = rustcv.parallel_config()
    try:
        seq = rustcv.ParallelConfig.sequential()
        assert seq.num_threads == 1
        rustcv.set_parallel_config(seq)
        assert rustcv.parallel_config().num_threads == 1

        custom = rustcv.ParallelConfig(num_threads=2, min_pixels=8192, min_rows_per_chunk=16)
        rustcv.set_parallel_config(custom)
        got = rustcv.parallel_config()
        assert got.num_threads == 2
        assert got.min_pixels == 8192
        assert got.min_rows_per_chunk == 16
        assert "ParallelConfig(" in repr(got)
    finally:
        rustcv.set_parallel_config(original)


def test_tick_meter_measures_elapsed_time() -> None:
    tm = rustcv.TickMeter()
    assert tm.counter == 0
    tm.start()
    time.sleep(0.002)
    tm.stop()
    assert tm.counter == 1
    assert tm.time_milli >= 1.0
    assert tm.time_micro >= 1000.0
    assert tm.time_sec > 0.0
    assert tm.avg_time_milli == tm.time_milli
    assert tm.fps > 0.0
    tm.reset()
    assert tm.counter == 0
    assert tm.time_milli == 0.0


def test_structured_exception_hierarchy() -> None:
    assert issubclass(rustcv.RustCvError, RuntimeError)
    assert issubclass(rustcv.InvalidDimensionsError, (rustcv.RustCvError, ValueError))
    assert issubclass(rustcv.InvalidRoiError, (rustcv.RustCvError, ValueError))
    assert issubclass(rustcv.UnsupportedFormatError, (rustcv.RustCvError, ValueError))
    assert issubclass(rustcv.UnsupportedChannelsError, (rustcv.RustCvError, ValueError))
    assert issubclass(rustcv.MemoryLimitExceededError, (rustcv.RustCvError, MemoryError))
    assert issubclass(rustcv.ImageCodecError, rustcv.RustCvError)
    assert issubclass(rustcv.WindowError, rustcv.RustCvError)
    assert issubclass(rustcv.RustCvIoError, (rustcv.RustCvError, OSError))

    assert issubclass(rustcv.CameraError, rustcv.RustCvError)
    assert issubclass(rustcv.DeviceNotFoundError, rustcv.CameraError)
    assert issubclass(rustcv.DeviceBusyError, rustcv.CameraError)
    assert issubclass(rustcv.CameraPermissionError, (rustcv.CameraError, PermissionError))
    assert issubclass(rustcv.CameraTimeoutError, (rustcv.CameraError, TimeoutError))
    assert issubclass(rustcv.CameraCancelledError, rustcv.CameraError)
    assert issubclass(rustcv.DeviceDisconnectedError, rustcv.CameraError)
    assert issubclass(rustcv.ControlNotSupportedError, rustcv.CameraError)
    assert issubclass(rustcv.DecodeError, rustcv.CameraError)
