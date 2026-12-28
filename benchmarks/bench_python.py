"""Reproducible Python-side benchmark: `import rustcv` vs `import cv2` (OpenCV + NumPy)."""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable

import cv2 as real_cv2
import numpy as np

import rustcv


def _bench(fn: Callable[[], object], warmup: int = 10, iters: int = 80) -> float:
    for _ in range(warmup):
        fn()
    times_us: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter_ns()
        fn()
        times_us.append((time.perf_counter_ns() - t0) / 1_000.0)
    return statistics.median(times_us)


def main() -> None:
    h, w = 720, 1280
    rng = np.random.default_rng(7)
    img_np = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
    img_mat = rustcv.Mat.from_numpy(img_np)

    gray_np = real_cv2.cvtColor(img_np, real_cv2.COLOR_BGR2GRAY)
    gray_mat = rustcv.Mat.from_numpy(gray_np)

    dst_gray = rustcv.Mat(h, w, 1, rustcv.ElementType.U8)
    dst_sobel = rustcv.Mat(h, w, 1, rustcv.ElementType.U8)
    dst_yolo_f16 = rustcv.Mat(640, 640, 3, rustcv.ElementType.F16, rustcv.TensorLayout.Chw)
    cfg_yolo_f16 = rustcv.BlobConfig.yolov8(640, 640).with_elem_type(rustcv.ElementType.F16)

    cv_gray = np.empty((h, w), dtype=np.uint8)
    cv_resized = np.empty((640, 640, 3), dtype=np.uint8)
    cv_rgb = np.empty((640, 640, 3), dtype=np.uint8)
    cv_f16 = np.empty((3, 640, 640), dtype=np.float16)

    def cv_yolo_f16() -> None:
        real_cv2.resize(img_np, (640, 640), dst=cv_resized, interpolation=real_cv2.INTER_LINEAR)
        real_cv2.cvtColor(cv_resized, real_cv2.COLOR_BGR2RGB, dst=cv_rgb)
        np.multiply(cv_rgb.transpose(2, 0, 1), np.float16(1.0 / 255.0), out=cv_f16)

    cases: list[tuple[str, Callable[[], object], Callable[[], object]]] = [
        (
            "BGR -> Gray (1280x720)",
            lambda: rustcv.cvt_color_into(img_mat, dst_gray, rustcv.ColorConversionCode.BgrToGray),
            lambda: real_cv2.cvtColor(img_np, real_cv2.COLOR_BGR2GRAY, dst=cv_gray),
        ),
        (
            "Sobel 3x3 (1280x720)",
            lambda: rustcv.sobel_into(gray_mat, dst_sobel),
            lambda: real_cv2.Sobel(gray_np, real_cv2.CV_8U, 1, 1, ksize=3),
        ),
        (
            "YOLOv8 F16 CHW (1280x720 -> 640x640)",
            lambda: rustcv.blob_from_image_into(img_mat, dst_yolo_f16, cfg_yolo_f16),
            cv_yolo_f16,
        ),
    ]

    print(
        f"RustCV Python ({rustcv.__version__}, SIMD={rustcv.simd_backend()}) "
        f"vs OpenCV ({real_cv2.__version__})"
    )
    print(f"{'Workload':<40} {'rustcv (us)':>12} {'cv2 (us)':>12} {'Speedup':>10}")
    print("-" * 78)
    for name, rc_fn, cv_fn in cases:
        rc_us = _bench(rc_fn)
        cv_us = _bench(cv_fn)
        print(f"{name:<40} {rc_us:>12.1f} {cv_us:>12.1f} {cv_us / rc_us:>9.2f}x")


if __name__ == "__main__":
    main()
