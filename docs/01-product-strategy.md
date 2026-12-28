# `01` — Product Strategy & Market Positioning

**Package:** `rustcv` (PyPI) · **Toolchain:** `PyO3` + `maturin` · **Python:** `3.10–3.13` · **License:** `MIT OR Apache-2.0`

**Author:** Leon Li ([`https://liyang.me`](https://liyang.me))

---

## 1. Product Vision & Market Problem

Python remains the universal control plane for machine learning, embodied AI, and rapid computer vision prototyping, yet its underlying vision stack suffers from severe operational fragmentation:

1. **Monolithic C++ Dependencies (`opencv-python`)**: Pulling OpenCV into production Python environments means bundling tens of megabytes of C++ shared libraries (`FFmpeg`, `Qt`/`GTK` or headless variants, custom allocators), dealing with opaque global thread settings (`cv2.setNumThreads`), enduring multi-pass Python-to-NumPy-to-`cv2` memory allocations (`cv2.cvtColor` + `cv2.resize` + NumPy transpose/normalize), and navigating brittle OS camera backends with limited hardware metadata or permission diagnostics.
2. **Codec-Only Image Libraries (`Pillow` / `imageio`)**: Great for general file decoding, but lacking hardware camera HALs, `F16` / `CHW` AI tensor preprocessing, zero-allocation steady-state loops, and SIMD vision operators.
3. **Training-Centric DL Vision Frameworks (`torchvision` / `kornia`)**: Optimized for batched GPU training graphs rather than synchronous, low-jitter CPU camera capture, V4L2/AVFoundation/MSMF hardware controls, or lightweight headless edge deployments.

**Vision for `rustcv-python`**: Deliver **RustCV's** pure-Rust memory safety, deterministic low-latency capture, zero-allocation `*_into` operators, and single-pass fused AI/VLA preprocessing to Python via a lean, strongly typed wheel (`rustcv` on PyPI)—while providing a thin, honest **`rustcv.cv2`** migration shim so existing Python codebases can adopt RustCV incrementally without an all-or-nothing rewrite.

---

## 2. Packaging & Distribution Identity

| Attribute | Product Specification |
| :--- | :--- |
| **PyPI Distribution Name** | `rustcv` (`pip install rustcv`) |
| **Supported Python Versions** | Python `3.10`, `3.11`, `3.12`, `3.13` (`requires-python = ">=3.10"`) |
| **Native Extension Module** | `rustcv._core` — single compiled `PyO3` module built via `maturin`, linked statically against pure-Rust `rustcv` and `rustcv-camera` (plus `rustcv-simulation` for hardware-free testing/CI) |
| **Primary Native Namespace** | `rustcv` (`core`, `imgproc`, `imgcodecs`, `videoio`, `camera`, `highgui`, `dlpack`) |
| **Migration Compatibility Layer** | `rustcv.cv2` — thin pure-Python shim translating `cv2` flags, tuples, and functions directly to `rustcv._core` (zero duplicate Rust FFI code) |
| **Type Safety Standard** | PEP 561 compliant (`py.typed` marker + handwritten, CI-checked `.pyi` stubs for `rustcv._core`, `rustcv`, and `rustcv.cv2`) |
| **Licensing & Attribution** | Dual-licensed `MIT OR Apache-2.0`; author **Leon Li** ([`https://liyang.me`](https://liyang.me)) |

### Upstream `RustCV` Foundation

`rustcv-python` builds directly on `/Volumes/EchoMacData/Dev/Projects/RustCV/RustCV`, whose workspace `Cargo.toml` declares `version = "0.5.0"` (`rust-version = "1.88"`, `edition = "2021"`) on `main`—carrying the full `v0.5.0` feature set (`F16`, `ElementType::{I16, F16}`, `TensorLayout::{Hwc, Chw}`, `AlignedBuf`, `MatPool`, `ParallelConfig`/`ParallelPool`, CPU **DLPack v1.0**, `ndarray` interop, `imgproc::{blob, pyramid, hist}`, and cross-architecture NEON/AVX2/WASM128/RISC-V kernels) in final cross-platform QA freeze prior to `v0.5.0` tagging and crates.io publication.

`rustcv-python` maintains an independent SemVer roadmap starting at **`v0.1.0`** (detailed in [`./05-roadmap.md`](./05-roadmap.md)) so Python packaging, PEP 3118 / DLPack semantics, and `rustcv.cv2` parity can mature without destabilizing upstream Rust crate releases.

---

## 3. Target User Personas & End-to-End Workflows

### Persona A — Embodied AI & VLA ML Engineers (PyTorch / ONNX Runtime / JAX)

- **Pain Point**: Vision-Language-Action (VLA) and real-time object detection pipelines spend surprising CPU budgets inside Python glue: `cv2.resize` -> `cv2.cvtColor` -> `np.astype(np.float32)` -> `(x * scale - mean) / std` -> `np.transpose(2, 0, 1)` -> `np.ascontiguousarray` -> `torch.from_numpy`, triggering multiple full-frame allocations and cache misses per camera frame.
- **End-to-End `rustcv` Workflow**:
  1. Acquire a `640×480` or `1280×720` BGR frame into a reusable `Mat` (via `MatPool.acquire(...)`, `imread`/`imdecode`, or live `VideoCapture`—all included in `v0.1.0`).
  2. With `config = BlobConfig.vla_clip(224, 224)` (or `BlobConfig.yolov8(640, 640)` / `BlobConfig.imagenet(224, 224)`), call `lb_info = rustcv.imgproc.blob_from_image_into(frame, tensor, config)` (or `lb_info = rustcv.imgproc.blob_from_image(frame, config, dst=tensor)`), fusing Letterbox/Resize, `BGR -> RGB`, per-channel `(px * scale - mean) / std`, and `HWC -> CHW` (`F32` or IEEE-754 `F16`) in one cache-resident Rust pass with GIL released.
  3. Hand `tensor` directly to PyTorch (`torch.from_dlpack(tensor)`), JAX (`jax.dlpack.from_dlpack(tensor)`), or ONNX Runtime / NumPy (`np.asarray(tensor)` via PEP 3118) with zero extra pixel copies via CPU **DLPack v1.0** (`__dlpack__` / `__dlpack_device__` returning `(1, 0)`).
  4. Map predicted bounding boxes back to sensor coordinates via `letterbox_info.map_rect_to_src(...)`.
- **Verified Advantage (Apple M4 NEON, 10T)**: In upstream `tools/bench-opencv` Track 2 measurements, RustCV's fused `blob_from_image_into` outperforms Python `cv2 5.1.0` + `NumPy 2.5.5` by **5.69×** on YOLOv8 `F16` (`82.9 µs` vs. `471.6 µs` at `640×480`) and **4.32×** on YOLOv8 `F32` (`95.0 µs` vs. `410.2 µs` at `640×480`), and by **2.04×** (`F16`) / **1.70×** (`F32`) at `1280×720`.

### Persona B — Real-Time Robotics & Multi-Camera Systems Developers *(Included in `v0.1.0`)*

- **Pain Point**: Python robotics nodes need predictable frame timing, stable device enumeration across USB reboots, hardware exposure/gain/focus control, clean cancellation on shutdown, and protection against thread-pool oversubscription starving control loops.
- **End-to-End `rustcv` Workflow** *(live `VideoCapture`/`Camera` capture, `SimulatedCamera`, and `highgui` preview ship directly in `v0.1.0` alongside core/imgproc/imgcodecs; see [`./05-roadmap.md`](./05-roadmap.md))*:
  1. Pre-flight check OS permissions (`VideoCapture.permission_status()` / `request_permission()`) and enumerate attached sensors with USB topology (`VideoCapture.list_devices()` returning `DeviceInfo` with `id`, `name`, `bus_info`, `supported_modes`).
  2. Open deterministic streams with `VideoCapture.open_by_id(dev.id, CameraConfig().resolution(1280, 720).max_fps().timeout(1.0))` or direct raw capture via `Camera`.
  3. Tune sensor exposure, gain, focus, and white balance synchronously through `cap.controls()` (`CameraControls`), monitor frame drops/decode errors via `cap.stats()` (`StreamStats`), hot-reload resolution safely with atomic rollback (`cap.set_resolution(w, h)`), and unblock blocked worker threads cleanly via `CancelHandle.cancel()`.
  4. Cap compute concurrency with `ParallelConfig(num_threads=2)` / `ParallelPool` so Rayon vision workers and camera decoders share one bounded thread pool without starving real-time control threads.
- **Verified Hardware Foundation**: Upstream `v0.4.0` hardware QA verified zero-drop `1280×720` `--max-fps` streaming across Linux V4L2 (`28.56 fps`, `12 ms` USB disconnect detection), macOS AVFoundation (`26.07 fps`, `0 drops`), and Windows MSMF (`28.73 fps`, `6 ms` disconnect detection), alongside hardware-free CI simulation (`rustcv-simulation`).

### Persona C — Lightweight Headless Edge & Inference Microservice Engineers

- **Pain Point**: Containerized vision APIs (FastAPI, gRPC, Ray Serve) often fail security audits or inflate container images due to OpenCV's heavy C++/GUI/multimedia transitive dependencies, lack built-in decompression-bomb defenses, and suffer Python GIL contention under concurrent requests.
- **End-to-End `rustcv` Workflow**:
  1. Decode untrusted client image bytes with `rustcv.imgcodecs.imdecode(payload, ImreadMode.Color, limits=ImageDecodeLimits(max_width=4096, max_height=4096, max_alloc_bytes=64 * 1024 * 1024))`—automatically applying EXIF orientation (`1`–`8`) and enforcing RustCV's four-stage decompression-bomb defense before pixel allocation.
  2. Execute `imgproc` pipelines (`resize_into`, `sobel_into`, `canny_into`, `clahe_into`, `threshold_into`, `blob_from_image_into`) inside `MatPool` + `dst=` reusable buffers while releasing the Python GIL (`py.allow_threads`), enabling true multi-thread Python request concurrency.
  3. Re-encode outputs with stride-aware `imencode(ImageFormat.Jpeg, mat)` without touching disk or requiring `X11`/`OpenGL`/`FFmpeg`.

### Persona D — Existing `cv2` Maintainers Seeking Incremental Migration

- **Pain Point**: Rewriting an entire legacy Python vision codebase before measuring impact is impractical.
- **End-to-End `rustcv` Workflow**:
  1. Replace `import cv2` with `import rustcv.cv2 as cv2` in target modules for supported codecs (`imread`, `imwrite`, `imdecode`, `imencode`), preprocessing (`cvtColor`, `resize`, `GaussianBlur`, `Canny`, `Sobel`, `threshold`, `CLAHE`, `warpAffine`, `warpPerspective`, `remap`, `pyrDown`, `pyrUp`, `equalizeHist`), drawing, live `VideoCapture(index)`, and `imshow`/`waitKey`—all available in `v0.1.0`.
  2. Rely on explicit `NotImplementedError` messages whenever an unsupported `cv2` API (e.g., `VideoWriter`, `findContours`, `createTrackbar`, `dnn.readNet`) is encountered—receiving clear diagnostic feedback rather than silent behavioral corruption.
  3. Incrementally migrate latency-critical paths to native `rustcv` APIs (`blob_from_image_into`, `MatPool`, `dst=` reuse, `__dlpack__`, `CancelHandle`, `CameraControls`).

---

## 4. Competitive Positioning Matrix

The matrix below compares `rustcv` (`rustcv-python`) candidly against the primary Python computer vision alternatives, highlighting both verified strengths and honest current limitations.

| Dimension | **`rustcv` (`rustcv-python`)** | **`opencv-python` / `opencv-python-headless`** | **`Pillow` / `imageio`** | **`torchvision` / `kornia`** |
| :--- | :--- | :--- | :--- | :--- |
| **Core Runtime & Binary Footprint** | Pure-Rust `rustcv._core` (`PyO3`); zero C++/CMake/FFmpeg system deps; upstream `rustcv` ships 0 binary assets | Large C++ shared libraries (`libopencv_*`, FFmpeg, Qt/GTK in non-headless); heavy wheel & container size | Lightweight C extensions (`libjpeg`, `zlib`, `libtiff`, `libwebp`); `imageio` wraps plugins/FFmpeg | Heavy PyTorch dependency (`torch` + CUDA/MPS runtime) |
| **Python Typing & Errors** | PEP 561 `.pyi` stubs + structured Python exceptions mapped from `RustCvError`/`CameraError` | Partial/generated stubs; many legacy `cv2.error` failures lack domain granularity | Partial typing (`types-Pillow` separate or basic annotations) | Strong PyTorch-style typing; runtime tensor shape errors |
| **Zero-Copy Tensor Interop** | Native PEP 3118 buffer export (`Mat` -> `np.asarray` / `memoryview`) + CPU **DLPack v1.0** (`__dlpack__` / `from_dlpack`) for `U8`, `U16`, `I16`, `F16`, `F32` | NumPy array native (`cv2` operates directly on `np.ndarray`), but no native `__dlpack__` / `F16` `blobFromImage` | NumPy conversion via `np.asarray(img)` (copies on layout/mode transforms); no DLPack | Native PyTorch tensors & DLPack, but assumes data is already loaded as tensors |
| **Steady-State Allocations** | `MatPool` + explicit `dst=` / `ScratchBuf` reuse (backed by RustCV CI `0`-alloc verified `*_into` kernels) | `dst=` supported on many functions, though Python/NumPy wrappers often allocate temporaries (`blobFromImage`, `cv2` tuple conversions) | Allocates new `Image` / NumPy objects on most transforms | Allocates new tensors per op unless custom out-buffers are managed |
| **Fused AI / VLA Preprocessing** | Single-pass `blob_from_image_into` (`Letterbox/Resize + BGR->RGB + normalize + HWC->CHW`, `F32` & `F16`) — **1.70×–5.69× faster** than `cv2 + NumPy` on Apple M4 | `cv2.dnn.blobFromImage` (`F32` only, no Letterbox fusion); Python+NumPy chains require multiple passes | No fused `CHW` / `F16` / letterbox tensor pipeline | `torchvision.transforms.v2` fuses on tensor inputs, often slower for single-frame CPU camera ingress |
| **Camera Capture & Controls** | Built-in synchronous V4L2/AVFoundation/MSMF HAL (`list_devices`, `open_by_id`, `permission_status`, `CameraControls`, `CancelHandle`, `StreamStats`, atomic `set_resolution` rollback, `SimulatedCamera`) *(included in `v0.1.0`)* | `VideoCapture` via V4L2/AVF/MSMF/FFmpeg; weak device-ID/topology/permission introspection and no cross-thread `CancelHandle` | Not a live camera capture library (`imageio` relies on external backends) | No native live camera HAL |
| **SIMD & Thread Control** | Native NEON/AVX2 (`simd_backend()`) + scoped `ParallelConfig`/`ParallelPool` with GIL released | Mature AVX2/NEON/KleidiCV SIMD (faster today on `resize`, `warp_affine`, `pyr_down`); global `cv2.setNumThreads` only | Limited SIMD (depends on `libjpeg-turbo`/Pillow-SIMD) | CPU vectorization + GPU CUDA/MPS kernels |
| **Image Codec Breadth** | **Honest Gap**: PNG, JPEG, BMP only (`image 0.25`), though with EXIF `1`–`8` & `ImageDecodeLimits` | Broad (PNG, JPEG, BMP, TIFF, WebP, EXR, HDR, JP2) | Very broad (PNG, JPEG, WebP, TIFF, GIF, ICO, AVIF plugins, etc.) | Relies on `torchvision.io` (JPEG/PNG/WebP) or PIL/FFmpeg |
| **Video File & Codec I/O** | **Honest Gap**: No offline video file `VideoCapture(path)` or `VideoWriter` in initial `v0.1.0–v0.2.0` milestones (scheduled in `v0.3.0`, awaiting upstream `v0.6.0` `video-io`) | Full FFmpeg/GStreamer file read/write and hardware codecs | Supported via `imageio-ffmpeg` / `PyAV` | `torchvision.io` / `torchcodec` for video decoding |
| **Classical CV / 3D / GPU Scope** | **Honest Gap**: 18+ core `imgproc` operators; no contours, morphology, calibration, SIFT/ORB, ArUco, `cv::dnn`, or GPU tensors in initial releases | Vast (2,500+ algorithms: contours, morphology, features2D, calib3d, stereo, optical flow, DNN, CUDA) | N/A (image manipulation only) | Differentiable GPU operators (`kornia`), geometric transforms on CUDA/MPS |

### Positioning Summary

- **Choose `rustcv`** when your workload centers on **low-latency camera capture**, **Embodied AI / VLA / YOLO CPU preprocessing**, **zero-copy PyTorch / ONNX Runtime / JAX handoff via DLPack or PEP 3118**, **headless edge containers**, or **deterministic multi-threaded Python services** that benefit from GIL release and bounded Rayon thread pools.
- **Keep `opencv-python` (or pair it selectively)** when you depend on legacy classical CV algorithms (`findContours`, `morphologyEx`, `calibrateCamera`, `SIFT`/`ORB`), FFmpeg video file transcoding, or OpenCV CUDA modules.

---

## 5. Dual-Layer Value Proposition (`rustcv` vs. `rustcv.cv2`)

Why ship both `rustcv` and `rustcv.cv2` in one wheel rather than only one of them?

1. **Both route to the same `rustcv._core` binary**: `rustcv.cv2` contains zero duplicated Rust FFI bindings. It is a thin pure-Python adapter layer that normalizes `cv2` conventions (integer enum flags like `cv2.COLOR_BGR2GRAY`, `(width, height)` tuples, BGR scalar tuples, NumPy array inputs/outputs) into `rustcv._core` calls.
2. **Lowers adoption barrier (`rustcv.cv2`)**: Engineers evaluating RustCV on an existing script can switch imports first, verify correctness and compatibility gaps immediately via explicit `NotImplementedError` feedback, and measure end-to-end throughput without upfront refactoring.
3. **Unlocks peak performance and safety (`rustcv`)**: Once validated, performance-critical loops move to the native `rustcv` API where callers control `MatPool` recycling, `dst=` pre-allocation, `BlobConfig` fused `F16`/`CHW` inference preparation, `TensorLayout` invariants, `CameraConfig.max_fps()`, `CancelHandle`, `StreamStats`, `CameraControls`, and fine-grained typed exceptions.

---

## 6. Explicit Product Non-Goals

Defining clear boundaries prevents `rustcv-python` from drifting into an unmaintainable monolith:

1. **Not a Complete 1:1 OpenCV Clone**: `rustcv-python` will not replicate OpenCV's entire 2,500+ symbol legacy surface (`cv::dnn` inference runtime, `ml`, `photo`, `stitching`, `superres`, `objdetect`, Qt/GTK UI widgets, mouse callbacks, or trackbars). Unsupported `cv2` entrypoints in `rustcv.cv2` MUST raise `NotImplementedError` with actionable guidance.
2. **Not a Deep-Learning Runtime or Autograd Engine**: `rustcv` does not execute ONNX/PyTorch neural networks or compute gradients. Its role ends at producing verified, zero-copy CPU tensors (`DLPack v1.0` and PEP 3118) for `torch`, `onnxruntime`, `jax`, and `numpy`.
3. **Not a GPU Tensor Library in Initial Releases (`v0.1.0–v0.3.0`)**: DLPack export/import in `rustcv` is strictly **CPU (`kDLCPU = 1`)** until upstream `RustCV` introduces `rustcv-gpu` (`AccelBackend` + `MemoryType` in its `v0.7.0` milestone, targeted for `rustcv-python v0.4.0`). Attempting to import CUDA/Metal/Vulkan DLPack capsules in early releases fails cleanly with an explicit error rather than silently copying across devices.
4. **Not a Multimedia Transcoding Suite**: Offline video file decoding/encoding (`MP4`/`MKV`/`RTSP` muxing) and FFmpeg wrapping are out of scope for `v0.1.0–v0.2.0`; video/dataset replay is scoped for `v0.3.0` after upstream `RustCV` `v0.6.0` `video-io` lands (see [`./05-roadmap.md`](./05-roadmap.md)).
5. **Not a WebAssembly / Pyodide Wheel Target**: PyPI wheels target native desktop and server platforms (`Linux`, `macOS`, `Windows` on `x86_64` and `aarch64` where supported). Browser WASM vision continues to be served natively by the pure-Rust `rustcv` crate (`~45.1 KiB` `+simd128` at [`rustcv.org`](https://rustcv.org)).

---

## 7. Strategic Success Criteria

The success of `rustcv-python` is measured against verifiable engineering and user-experience outcomes:

- **Zero-Copy & Zero-Alloc Fidelity**: `np.asarray(mat)` and `torch.from_dlpack(mat)` perform zero pixel copies; steady-state `dst=` and `MatPool` loops match RustCV's zero-heap-allocation guarantee on the Rust side.
- **True Python Concurrency**: Heavy `imgproc`, `imgcodecs`, and camera capture calls release the GIL (`py.allow_threads`), scaling across Python worker threads while respecting `ParallelConfig` / `ParallelPool` thread budgets.
- **Complete Honesty on Parity & Performance**: Every `rustcv.cv2` behavioral difference (e.g., `Canny` `u8` thresholds and L1 Sobel norm, `BoxBlur` odd `ksize`, `Threshold` inclusive `>=`, `HighGUI` main-thread constraint) is explicitly documented and tested, and platform benchmarks never extrapolate unmeasured architectures (such as Linux `x86_64` AVX2 24T, which remains **Pending Measurement** until recorded via reproducible harnesses).
- **Frictionless Static Typing**: `mypy --strict` and `pyright` pass cleanly against shipped PEP 561 `.pyi` stubs across Python `3.10–3.13`.
