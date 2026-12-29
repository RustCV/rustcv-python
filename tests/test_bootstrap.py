"""Bootstrap, runtime metadata, and structured exception hierarchy tests."""

from __future__ import annotations

import time

import pytest

import rustcv
import rustcv._core as _core


def test_version_constants_and_simd_backend() -> None:
    assert rustcv.__version__ == "0.1.1"
    assert rustcv.simd_backend() in {"neon", "avx2", "wasm-simd128", "scalar"}
    assert isinstance(rustcv.parallel_enabled(), bool)
    assert rustcv.parallel_enabled() is True
    assert rustcv.DEFAULT_MIN_PARALLEL_PIXELS == 640 * 480
    assert rustcv.DEFAULT_MIN_ROWS_PER_CHUNK == 16


def test_parallel_config_roundtrip_and_helpers() -> None:
    original = rustcv.parallel_config()
    try:
        seq = rustcv.ParallelConfig.sequential()
        assert seq.num_threads == 1
        assert seq.should_parallelize(1080, 1920) is False
        rustcv.set_parallel_config(seq)
        assert rustcv.parallel_config() == seq

        custom = rustcv.ParallelConfig(num_threads=2, min_pixels=8192, min_rows_per_chunk=16)
        assert custom.should_parallelize(128, 128) is True
        assert custom.should_parallelize(16, 16) is False
        assert custom.chunk_rows(128) >= 16
        assert custom.chunk_rows(0) == 1
        rustcv.set_parallel_config(custom)
        got = rustcv.parallel_config()
        assert got == custom
        assert got != seq
        assert "ParallelConfig(" in repr(got)

        with pytest.raises(OverflowError):
            rustcv.ParallelConfig(num_threads=-1)
    finally:
        rustcv.set_parallel_config(original)


def test_tick_meter_measures_intervals_and_edge_cases() -> None:
    tm = rustcv.TickMeter()
    assert tm.counter == 0
    assert tm.fps == 0.0
    assert tm.time_sec == 0.0
    assert tm.avg_time_milli == 0.0

    # stop() before start() is a safe no-op
    tm.stop()
    assert tm.counter == 0

    # double start() is idempotent
    tm.start()
    tm.start()
    time.sleep(0.002)
    tm.stop()
    assert tm.counter == 1
    assert tm.time_milli >= 1.0
    assert tm.time_micro >= 1000.0
    assert tm.avg_time_milli == pytest.approx(tm.time_milli)

    # second interval updates counter and avg_time_milli
    tm.start()
    time.sleep(0.002)
    tm.stop()
    assert tm.counter == 2
    assert tm.avg_time_milli == pytest.approx(tm.time_milli / 2.0)
    assert tm.fps > 0.0

    tm.reset()
    assert tm.counter == 0
    assert tm.time_milli == 0.0


def test_structured_exception_hierarchy_and_names() -> None:
    # Exact Python __name__ parity with exported module attribute names
    all_exceptions = [
        rustcv.RustCvError,
        rustcv.InvalidDimensionsError,
        rustcv.InvalidRoiError,
        rustcv.UnsupportedFormatError,
        rustcv.UnsupportedChannelsError,
        rustcv.MemoryLimitExceededError,
        rustcv.ImageCodecError,
        rustcv.WindowError,
        rustcv.RustCvIoError,
        rustcv.CameraError,
        rustcv.DeviceNotFoundError,
        rustcv.DeviceBusyError,
        rustcv.CameraPermissionError,
        rustcv.FormatNotSupportedError,
        rustcv.ResolutionNotSupportedError,
        rustcv.StreamNotStartedError,
        rustcv.EndOfStreamError,
        rustcv.BufferAllocationFailedError,
        rustcv.CameraTimeoutError,
        rustcv.CameraCancelledError,
        rustcv.DeviceDisconnectedError,
        rustcv.ControlNotSupportedError,
        rustcv.DecodeError,
    ]
    for cls in all_exceptions:
        assert getattr(_core, cls.__name__) is cls
        assert getattr(rustcv, cls.__name__) is cls

    # Verify BOTH bases explicitly for all multiple-inheritance exceptions
    assert issubclass(rustcv.RustCvError, RuntimeError)
    assert issubclass(rustcv.InvalidDimensionsError, rustcv.RustCvError)
    assert issubclass(rustcv.InvalidDimensionsError, ValueError)
    assert issubclass(rustcv.InvalidRoiError, rustcv.RustCvError)
    assert issubclass(rustcv.InvalidRoiError, ValueError)
    assert issubclass(rustcv.UnsupportedFormatError, rustcv.RustCvError)
    assert issubclass(rustcv.UnsupportedFormatError, ValueError)
    assert issubclass(rustcv.UnsupportedChannelsError, rustcv.RustCvError)
    assert issubclass(rustcv.UnsupportedChannelsError, ValueError)
    assert issubclass(rustcv.MemoryLimitExceededError, rustcv.RustCvError)
    assert issubclass(rustcv.MemoryLimitExceededError, MemoryError)
    assert issubclass(rustcv.ImageCodecError, rustcv.RustCvError)
    assert issubclass(rustcv.WindowError, rustcv.RustCvError)
    assert issubclass(rustcv.RustCvIoError, rustcv.RustCvError)
    assert issubclass(rustcv.RustCvIoError, OSError)

    assert issubclass(rustcv.CameraError, rustcv.RustCvError)
    assert issubclass(rustcv.DeviceNotFoundError, rustcv.CameraError)
    assert issubclass(rustcv.DeviceNotFoundError, FileNotFoundError)
    assert issubclass(rustcv.DeviceBusyError, rustcv.CameraError)
    assert issubclass(rustcv.CameraPermissionError, rustcv.CameraError)
    assert issubclass(rustcv.CameraPermissionError, PermissionError)
    assert issubclass(rustcv.FormatNotSupportedError, rustcv.CameraError)
    assert issubclass(rustcv.FormatNotSupportedError, ValueError)
    assert issubclass(rustcv.ResolutionNotSupportedError, rustcv.CameraError)
    assert issubclass(rustcv.ResolutionNotSupportedError, ValueError)
    assert issubclass(rustcv.StreamNotStartedError, rustcv.CameraError)
    assert issubclass(rustcv.EndOfStreamError, rustcv.CameraError)
    assert issubclass(rustcv.BufferAllocationFailedError, rustcv.CameraError)
    assert issubclass(rustcv.BufferAllocationFailedError, MemoryError)
    assert issubclass(rustcv.CameraTimeoutError, rustcv.CameraError)
    assert issubclass(rustcv.CameraTimeoutError, TimeoutError)
    assert issubclass(rustcv.CameraCancelledError, rustcv.CameraError)
    assert issubclass(rustcv.DeviceDisconnectedError, rustcv.CameraError)
    assert issubclass(rustcv.ControlNotSupportedError, rustcv.CameraError)
    assert issubclass(rustcv.ControlNotSupportedError, NotImplementedError)
    assert issubclass(rustcv.DecodeError, rustcv.CameraError)

    # Verify raise & dual-base catch behavior
    with pytest.raises(ValueError):
        raise rustcv.InvalidDimensionsError("bad size")
    with pytest.raises(rustcv.RustCvError):
        raise rustcv.InvalidDimensionsError("bad size")
    with pytest.raises(FileNotFoundError):
        raise rustcv.DeviceNotFoundError("no camera")
    with pytest.raises(rustcv.CameraError):
        raise rustcv.DeviceNotFoundError("no camera")
