<div align="center">
  <a href="https://rustcv.org">
    <img src="https://github.com/user-attachments/assets/0ed3f30a-0d0e-4f2d-92c9-3dc1eef30eee" alt="RustCV Logo" width="180" />
  </a>

  <h1>RustCV for Python (<code>rustcv</code>)</h1>

  <p>
    <strong>Pure-Rust, zero-copy computer vision &amp; AI preprocessing for Python.</strong><br />
    Zero C++ OpenCV runtime dependencies &bull; PEP 3118 &amp; CPU DLPack v1.0 &bull; GIL-free SIMD + Rayon &bull; Native V4L2/AVFoundation/MSMF capture &bull; Drop-in <code>cv2</code> shim.
  </p>

  <p>
    <a href="https://pypi.org/project/rustcv/"><img src="https://img.shields.io/pypi/v/rustcv.svg" alt="PyPI version" /></a>
    <a href="https://pypi.org/project/rustcv/"><img src="https://img.shields.io/pypi/pyversions/rustcv.svg" alt="Python versions" /></a>
    <a href="https://github.com/RustCV/rustcv-python/actions/workflows/ci.yml"><img src="https://github.com/RustCV/rustcv-python/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
    <a href="https://github.com/RustCV/rustcv-python/blob/main/LICENSE-MIT"><img src="https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg" alt="License" /></a>
    <a href="https://rustcv.org"><img src="https://img.shields.io/badge/website-rustcv.org-orange.svg" alt="Website" /></a>
  </p>
</div>

---

## Why `rustcv`?

Traditional Python vision stacks force an uncomfortable trade-off between heavyweight C++ OpenCV distributions (`60–100 MB` wheels, opaque global thread pools, multi-pass Python/NumPy copies) and training-centric deep-learning libraries that lack live hardware camera capture or lightweight CPU preprocessing.

**`rustcv`** brings the pure-Rust [**RustCV**](https://github.com/RustCV/RustCV) engine directly to Python via **PyO3 + maturin**:

- **Tiny, Zero-C++-Dependency Wheels**: Pure-Rust native extension (`rustcv._core`) with zero bundled C++ OpenCV, FFmpeg, or Qt/GTK shared libraries—works cleanly in minimal headless Linux Docker containers.
- **Single-Pass Fused AI/VLA Preprocessing**: `blob_from_image` fuses `Letterbox / Resize + BGR→RGB + Scale/Normalize + HWC→CHW + FP32/FP16` into a single SIMD + Rayon pass, eliminating intermediate frame allocations.
- **True Zero-Copy Interop (PEP 3118 & CPU DLPack v1.0)**:
  - `np.asarray(mat)` shares Rust memory directly (preserving row strides, `Hwc`/`Chw` layouts, and all 5 dtypes: `uint8`, `uint16`, `int16`, `float16`, `float32`).
  - `torch.from_dlpack(mat)` / `np.from_dlpack(mat)` exports CPU **DLPack v1.0** capsules with zero copies and reference-counted lifetime safety.
  - `*_into` operators, `MatPool`, and `ScratchBuf` achieve **steady-state zero-allocation** loops in Python.
- **GIL-Free Multi-Core Execution**: Every heavy compute kernel (`imgproc`, `imgcodecs`, `blob_from_image`) and blocking camera `VideoCapture.read()` releases the Python GIL (`py.allow_threads`), letting FastAPI/Gradio servers and background threads run without contention.
- **Two Ergonomic APIs Over One Native Core**:
  1. **`import rustcv`** — Modern, zero-copy, strongly typed (`PEP 561`) native API.
  2. **`from rustcv import cv2`** — Thin pure-Python OpenCV migration shim so existing scripts can migrate with a single import change, with explicit `NotImplementedError` guardrails for unimplemented legacy APIs.

---

## Benchmarks (Python `import rustcv` vs. `import cv2`)

Measured in Python on **Apple M4** (`darwin-arm64`, NEON + Rayon, `rustcv 0.1.0` `--release` vs. `opencv-python-headless 5.1.0` + `NumPy 2.5.5`, median over 80 iterations after 10 warmup passes, pre-allocated steady-state buffers):

| Workload (`1280×720` Input) | `rustcv` (Python) | OpenCV `cv2` 5.1.0 (Python) | Speedup |
| :--- | :---: | :---: | :---: |
| **YOLOv8 `F16` CHW** (`Letterbox + RGB + /255 + CHW → 640×640`) | **312.7 µs** | 2,492.2 µs | **7.97× faster** |
| **Sobel 3×3** (`L1 \|Gx\|+\|Gy\|`, Gray) | **62.7 µs** | 297.9 µs | **4.75× faster** |
| **Color Convert** (`BGR → Gray`) | **37.2 µs** | 52.3 µs | **1.40× faster** |

Reproduce on your own machine:

```bash
python benchmarks/bench_python.py
```

---

## Installation

### From PyPI (Prebuilt Wheels)

```bash
pip install rustcv
```

Or with [`uv`](https://docs.astral.sh/uv/):

```bash
uv add rustcv
```

### Supported Platforms

| OS | Architecture | Python Versions | Native Camera Backend | SIMD Backend |
| :--- | :--- | :---: | :--- | :--- |
| **Linux** (`manylinux`) | `x86_64`, `aarch64` | `3.10`, `3.11`, `3.12`, `3.13` | V4L2 (raw `ioctl` + `mmap`, zero `libv4l`) | AVX2 / NEON |
| **macOS** | `arm64` (Apple Silicon), `x86_64` | `3.10`, `3.11`, `3.12`, `3.13` | AVFoundation | NEON / AVX2 |
| **Windows** | `x86_64` (`amd64`) | `3.10`, `3.11`, `3.12`, `3.13` | Media Foundation (MSMF) | AVX2 |

> **Headless Linux Servers & Docker**: Standard Linux wheels safely run `import rustcv` in minimal headless containers (e.g., `python:3.12-slim`) with **no X11/Wayland packages installed**. Display libraries are loaded lazily only if `imshow()` is called.

### Building from Source (Development)

Requires Rust `>= 1.88` and `maturin >= 1.7`:

```bash
git clone https://github.com/RustCV/rustcv-python.git
cd rustcv-python
uv venv .venv && source .venv/bin/activate
uv pip install maturin pytest numpy
maturin develop --release
pytest
```

---

## Quickstart Recipes

### 1. YOLOv8 / VLA Preprocessing + Zero-Copy DLPack (`PyTorch` & `NumPy`)

```python
import numpy as np
import rustcv

# Decode image (PNG / JPEG / BMP, EXIF-aware, decompression-bomb protected)
frame = rustcv.imread("street.jpg")

# Single-pass fused Letterbox + BGR->RGB + 1/255 + HWC->CHW + FP16
cfg = rustcv.BlobConfig.yolov8(640, 640).with_elem_type(rustcv.ElementType.F16)
blob, info = rustcv.blob_from_image(frame, cfg)

# Zero-copy handoff via CPU DLPack v1.0 (0 bytes copied!)
np_tensor = np.from_dlpack(blob)  # shape=(3, 640, 640), dtype=float16
# torch_tensor = torch.from_dlpack(blob)

# Map a detection box from 640x640 letterbox coordinates back to original image pixels
if info is not None:
    orig_rect = info.map_rect_to_src(rustcv.Rect(100, 120, 200, 180))
    print("Original bbox:", orig_rect)
```

### 2. Zero-Allocation Steady-State Loop (`MatPool` + `*_into` + `ScratchBuf`)

```python
import rustcv

pool = rustcv.MatPool(max_pooled=4)
pool.prewarm(2, 720, 1280, 3, rustcv.ElementType.U8)
scratch = rustcv.ScratchBuf()
frame_blur = rustcv.Mat.empty()
dst_blob = rustcv.Mat(640, 640, 3, rustcv.ElementType.F16, rustcv.TensorLayout.Chw)
cfg = rustcv.BlobConfig.yolov8(640, 640).with_elem_type(rustcv.ElementType.F16)

for _ in range(100):
    with pool.acquire(720, 1280, 3, rustcv.ElementType.U8) as frame:
        rustcv.gaussian_blur_into(frame, frame_blur, rustcv.BlurKernel.Size5, scratch)
        rustcv.blob_from_image_into(frame_blur, dst_blob, cfg)
```

### 3. Drop-In OpenCV Migration (`from rustcv import cv2`)

Migrate existing OpenCV code with a single import change:

```python
from rustcv import cv2  # instead of `import cv2`

img = cv2.imread("photo.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
resized = cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_LINEAR)
edges = cv2.Canny(gray, 50, 150)

# Routed directly to RustCV's single-pass fused SIMD kernel
blob = cv2.dnn.blobFromImage(img, scalefactor=1.0 / 255.0, size=(640, 640), swapRB=True)
```

### 4. Live Camera Capture, Cancellation & Preview (`VideoCapture` + `highgui`)

```python
import rustcv

# Inspect permissions & enumerate cameras with bus topology and modes
print("Permission:", rustcv.permission_status())
for dev in rustcv.list_devices():
    print(f"[{dev.index}] {dev.name} (id={dev.id}, modes={len(dev.supported_modes)})")

# Synchronous, zero-copy capture with automatic resource cleanup
cfg = rustcv.CameraConfig(width=1280, height=720, max_fps=True, timeout_s=2.0)
with rustcv.VideoCapture(0, cfg) as cap:
    cancel = cap.cancel_handle()  # Thread-safe handle to unblock cap.read() cleanly
    frame = rustcv.Mat.empty()

    while cap.read(frame):
        rustcv.imshow("RustCV Live", frame)
        if rustcv.wait_key(1) in (rustcv.KEY_ESCAPE, ord("q")):
            break

    stats = cap.stats()
    if stats is not None:
        print(f"Delivered: {stats.frames_delivered}, Dropped: {stats.frames_dropped}")

rustcv.destroy_all_windows()
```

For hardware-free CI testing, swap `VideoCapture(0)` with `VideoCapture.from_simulated(rustcv.SimulatedCamera(640, 480))`.

---

## Feature & OpenCV Compatibility Summary (`v0.1.0`)

| Subsystem | `import rustcv` (Native API) | `from rustcv import cv2` (Shim) |
| :--- | :--- | :--- |
| **Core Tensors & Memory** | `Mat` (`U8/U16/I16/F16/F32`, `Hwc/Chw`), `Mat.aligned(SIMD_ALIGN)`, `MatPool`, `ScratchBuf`, PEP 3118 `np.asarray`, CPU DLPack v1.0 (`__dlpack__`, `from_dlpack`) | NumPy `ndarray` in/out, `cv2.error = rustcv.RustCvError` |
| **Image Codecs** | `imread`, `imwrite`, `imdecode`, `imencode` (PNG/JPEG/BMP, EXIF orientation, `ImageDecodeLimits`) | `imread`, `imwrite`, `imdecode`, `imencode` |
| **Color & Geometry** | `cvt_color`, `flip`, `rotate`, `resize`, `letterbox` (+ `LetterboxInfo`), `get_rotation_matrix_2d`, `warp_affine`, `warp_perspective`, `remap` | `cvtColor`, `flip`, `rotate`, `resize` (`INTER_NEAREST`/`INTER_LINEAR`), `getRotationMatrix2D`, `warpAffine`, `warpPerspective`, `remap` |
| **AI Preprocessing** | `BlobConfig` (`yolov8`, `imagenet`, `vla_clip`), `blob_from_image`, `blob_from_image_into` (`F32` / `F16`, `CHW` / `HWC`) | `cv2.dnn.blobFromImage` (`F32` `NCHW`) |
| **Filters, Pyramids & Hist** | `gaussian_blur` (3×3/5×5), `box_blur`, `sharpen`, `sobel`, `canny`, `threshold` (Binary/Mean/Otsu), `clahe`, `apply_color_map` (Jet/Inferno), `pyr_down`, `pyr_up`, `calc_hist`, `equalize_hist` | `GaussianBlur`, `blur`, `boxFilter`, `Sobel`, `Canny`, `threshold`, `createCLAHE`, `applyColorMap`, `pyrDown`, `pyrUp`, `calcHist`, `equalizeHist` |
| **2D Drawing** | `rectangle`, `line`, `circle`, `polylines`, `put_text` | `rectangle`, `line`, `circle`, `polylines`, `putText` |
| **Camera & Preview** | `VideoCapture`, `list_devices`, `permission_status`, `CameraConfig`, `CancelHandle`, `StreamStats`, `SimulatedCamera`, `imshow`, `wait_key`, `is_window_open`, `destroy_*` | `VideoCapture(index_or_id)`, `imshow`, `waitKey`, `destroyWindow`, `destroyAllWindows`, `TickMeter`, `setNumThreads` |
| **Scheduled Post-`v0.1.0`** | Zero-copy `MatView` ROI, `ttf-font` (`v0.2.0`), video container I/O (`v0.3.0`), GPU DLPack (`v0.4.0`) | `INTER_AREA`/`INTER_CUBIC`, morphology, contours (`v0.2.0`), `VideoCapture("file.mp4")`/`VideoWriter` (`v0.3.0`) — currently raise explicit `NotImplementedError` |

---

## Concurrency, Type Safety & Error Handling

- **Structured Exceptions**: Every Rust error maps to a typed Python exception inheriting both `rustcv.RustCvError` and the matching Python built-in (`InvalidDimensionsError(RustCvError, ValueError)`, `MemoryLimitExceededError(RustCvError, MemoryError)`, `RustCvIoError(RustCvError, OSError)`, `DeviceNotFoundError(CameraError, FileNotFoundError)`, `CameraPermissionError(CameraError, PermissionError)`, `CameraTimeoutError(CameraError, TimeoutError)`).
- **Zero-Copy Mutation Guard**: While a `np.asarray(mat)` or `np.from_dlpack(mat)` view is alive, reallocating `mat` (`ensure_size` or `*_into`) safely raises `BufferError` instead of dangling pointers.
- **Full PEP 561 Typing**: Ships `py.typed` and complete `.pyi` stubs verified under `mypy --strict`.
- **Main-Thread GUI Safety**: Calling `imshow()` / `wait_key()` from a background thread raises `rustcv.WindowError` deterministically rather than crashing macOS AppKit.

---

## Documentation & Ecosystem

- **[Documentation Hub](https://github.com/RustCV/rustcv-python/blob/main/docs/README.md)**
  - [Product Strategy & Positioning](https://github.com/RustCV/rustcv-python/blob/main/docs/01-product-strategy.md)
  - [Dual-Layer API & Zero-Copy Architecture](https://github.com/RustCV/rustcv-python/blob/main/docs/02-architecture.md)
  - [Source-Verified API Inventory & Parity](https://github.com/RustCV/rustcv-python/blob/main/docs/03-api-inventory-and-parity.md)
  - [OpenCV Compatibility Gaps & Platform Matrix](https://github.com/RustCV/rustcv-python/blob/main/docs/04-opencv-gaps-and-platform-matrix.md)
  - [Version Evolution Roadmap (`v0.1.0` – `v1.0.0`)](https://github.com/RustCV/rustcv-python/blob/main/docs/05-roadmap.md)
  - [Engineering & Release Governance](https://github.com/RustCV/rustcv-python/blob/main/docs/06-engineering-governance.md)
- **Core Rust Framework**: [RustCV/RustCV](https://github.com/RustCV/RustCV) &bull; **Examples**: [RustCV/rustcv-examples](https://github.com/RustCV/rustcv-examples) &bull; **Website**: [https://rustcv.org](https://rustcv.org)

---

## License

Dual-licensed under either of:

- Apache License, Version 2.0 ([LICENSE-APACHE](https://github.com/RustCV/rustcv-python/blob/main/LICENSE-APACHE))
- MIT License ([LICENSE-MIT](https://github.com/RustCV/rustcv-python/blob/main/LICENSE-MIT))

at your option.

Copyright (c) 2026 **Leon Li** (<https://liyang.me>).
