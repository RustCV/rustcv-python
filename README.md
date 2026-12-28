# RustCV for Python (`rustcv`)

High-performance, pure-Rust computer vision framework for Python with **zero-copy NumPy (PEP 3118) & CPU DLPack v1.0** interop, single-pass fused AI/VLA preprocessing, native cross-platform camera capture (`V4L2` / `AVFoundation` / `Media Foundation`), and a drop-in OpenCV migration shim (`from rustcv import cv2`).

## Highlights

- **Tiny, Zero-C++-Dependency Wheels**: Pure Rust (`rustcv._core` via PyO3 + maturin) with zero bundled FFmpeg/Qt/C++ OpenCV runtime libraries.
- **Zero-Copy Memory Interop**:
  - `np.asarray(mat)` exposes RustCV `Mat` buffers directly via PEP 3118 (respecting row strides and `Hwc`/`Chw` layouts).
  - `torch.from_dlpack(mat)` / `np.from_dlpack(mat)` exports CPU **DLPack v1.0** capsules with zero copies.
  - `*_into` operators and `MatPool` enable **steady-state 0-allocation** Python loops.
- **True Multi-Threading (GIL Released)**: Compute kernels (`imgproc`, `imgcodecs`, `blob_from_image`) and blocking camera `VideoCapture.read()` release the Python GIL (`py.allow_threads`) and leverage bounded Rayon parallelism + NEON/AVX2 SIMD.
- **Two Ergonomic APIs Over One Native Core**:
  - `import rustcv` — Idiomatic, zero-copy RustCV API (`Mat`, `BlobConfig.yolov8()`, `MatPool`, `VideoCapture`, `CancelHandle`).
  - `from rustcv import cv2` — Thin pure-Python OpenCV compatibility shim for one-line migration, with explicit `NotImplementedError` guardrails for unimplemented legacy APIs.

## Quickstart

### Idiomatic `rustcv` Native API (Zero-Copy YOLOv8 FP16 + DLPack)

```python
import numpy as np
import rustcv

frame = rustcv.imread("photo.jpg")
cfg = rustcv.BlobConfig.yolov8(640, 640).with_elem_type(rustcv.ElementType.F16)
blob, info = rustcv.blob_from_image(frame, cfg)

# Zero-copy handoff to NumPy or PyTorch
arr = np.from_dlpack(blob)  # shape=(3, 640, 640), dtype=float16
```

### Drop-in OpenCV Migration Shim

```python
from rustcv import cv2

img = cv2.imread("photo.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
edges = cv2.Canny(gray, 50, 150)
blob = cv2.dnn.blobFromImage(img, 1.0 / 255.0, (640, 640), swapRB=True)
```

## Documentation

Full architectural specifications, source-verified API inventory, OpenCV gap analysis, roadmap, and engineering standards live in [`docs/`](./docs/README.md).

## License

Dual-licensed under either of:

- Apache License, Version 2.0 ([`LICENSE-APACHE`](./LICENSE-APACHE))
- MIT license ([`LICENSE-MIT`](./LICENSE-MIT))

at your option. Copyright (c) 2026 Leon Li (<https://liyang.me>).
