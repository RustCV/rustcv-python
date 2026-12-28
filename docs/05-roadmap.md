# `rustcv-python` Staged Version Evolution Roadmap (`v0.1.0` – `v1.0.0`)

**Project**: `rustcv-python` (PyPI distribution: `rustcv`)  
**License**: `MIT OR Apache-2.0`  
**Author & Copyright**: Leon Li (`https://liyang.me`)  
**Upstream Reference**: `RustCV` (`/Volumes/EchoMacData/Dev/Projects/RustCV/RustCV`)  
**Related Documents**: [Documentation Index](./README.md) · [Product Strategy](./01-product-strategy.md) · [Architecture](./02-architecture.md) · [API Inventory & Parity](./03-api-inventory-and-parity.md) · [OpenCV Gaps & Platform Matrix](./04-opencv-gaps-and-platform-matrix.md) · [Engineering Governance](./06-engineering-governance.md)

---

## 1. Lifecycle Independence & Upstream `RustCV` Alignment Rules

### 1.1 Separate Package Lifecycles
`rustcv-python` (published on PyPI as `rustcv` for Python `3.10`–`3.13`) follows an **independent SemVer lifecycle starting at `v0.1.0`**, distinct from the upstream Rust workspace crates (`rustcv`, `rustcv-camera`, `rustcv-doctor`, and `rustcv-simulation`) on crates.io.

- **Why separate version numbers?** Python wheel cadence, PEP 3118 / DLPack v1.0 protocol milestones, `rustcv.cv2` compatibility expansions, and CPython ABI updates (`cp310`–`cp313` / `abi3`) evolve on a different schedule from the underlying Rust crate API. Coupling `rustcv-python` version numbers 1:1 to Rust crate numbers would force artificial major/minor bumps in Python whenever Rust internal traits or crates.io features shift, and vice versa.
- **Explicit Version Mapping**: Every `rustcv-python` release tag and changelog entry MUST state the exact upstream `RustCV` crate version (or pre-release Git commit) it compiles against.

### 1.2 Upstream `RustCV` Version State (`0.5.0` Pre-Publish QA Freeze on `main`)
Direct inspection of `/Volumes/EchoMacData/Dev/Projects/RustCV/RustCV` establishes the following baseline state:

1. **`Cargo.toml` Manifest State**: `RustCV/Cargo.toml` declares `version = "0.5.0"` (`edition = "2021"`, `rust-version = "1.88"`, `license = "MIT OR Apache-2.0"`) across `rustcv`, `rustcv-camera`, `rustcv-doctor`, and `rustcv-simulation` (`publish = false`), prepared on `main` for final cross-platform QA prior to `v0.5.0` tagging and crates.io publication (last published crates.io baseline: `0.4.0`).
2. **Implemented `v0.5.0` Feature Set on `main`**: `RustCV` `main` already contains the implemented `v0.5.0` engineering deliverables (documented in `RustCV/CHANGELOG.md` `[Unreleased]` and `RustCV/docs/BENCHMARKS.md`):
   - `ElementType::{I16, F16}` (zero-dependency IEEE-754 `F16`) and `TensorLayout::{Hwc, Chw}` on `Mat`.
   - `AlignedBuf` (`SIMD_ALIGN = 64`, `PAGE_ALIGN = 4096`) and bounded recycling `MatPool` / `PooledMat`.
   - Pure-Rust CPU DLPack v1.0 C ABI (`DLTensor`, `DLManagedTensor`, `DLManagedTensorVersioned`, `DlPackView`, `DlPackTensor`, `DlPackTensorVersioned`) and optional `ndarray` (`0.16`) interop.
   - `imgproc::{pyramid, hist, blob}` (`pyr_down`/`pyr_up`, `calc_hist*`/`equalize_hist*`, single-pass fused `blob_from_image` / `blob_from_image_into` with `BlobConfig::{yolov8, imagenet, vla_clip}`).
   - Cross-architecture SIMD (`simd_backend()` returning `"neon"`, `"avx2"`, `"wasm-simd128"`, or `"scalar"`) and controllable `parallel` (`rayon 1.10`) thread pooling (`ParallelConfig`, `ParallelPool`).
   - RISC-V 64 (`riscv64gc-unknown-linux-gnu`) QEMU CI verification.
3. **Release Gate**: The `v0.5.0` crates.io release of `RustCV` is awaiting explicit user approval and physical 3-platform hardware QA completion.

### 1.3 Upstream Dependency Pinning & Propagation Rules

| `rustcv-python` Phase | Upstream `RustCV` Source Policy | Binding Rules |
| :--- | :--- | :--- |
| **Pre-Release Development** (before upstream `0.5.0` publish) | Exact Git commit pin (`git = "https://github.com/RustCV/RustCV", rev = "<sha>"`) or local workspace path override during development | Permitted strictly for internal CI, wheel prototyping, and PR validation. **PyPI releases MUST NOT depend on unpinned or unpublished Git revisions.** |
| **`rustcv-python` `v0.1.0` PyPI Release Gate** | Released crates.io versions `rustcv = "0.5.0"` and `rustcv-camera = "0.5.0"` | `rustcv-python` `v0.1.0` **cannot** be published to PyPI until upstream `RustCV` `v0.5.0` is officially released with user approval and pinned cleanly via crates.io SemVer (`^0.5.0`) in `Cargo.toml` + committed `Cargo.lock`. |
| **Upstream `v0.6.x` Performance & Feature Propagation** | `RustCV` `v0.6.x` (SIMD kernel optimizations, `video-io`, non-V4L2 backends, morphology/contours) | Pure internal speedups (`resize` horizontal SIMD, `warp_affine` vectorized stepper, `pyr_down` parallelization) flow into `rustcv-python` via `Cargo.lock` updates and patch/minor releases without Python API breakage. New upstream operators and backends propagate to `rustcv-python` minor releases (`v0.2.0`, `v0.3.0`, `v0.4.0`) per the milestone table below. |
| **Upstream `v0.7.0`–`v1.0.0` Extensions** | `RustCV` `extensions/rustcv-gpu` (`AccelBackend`), `extensions/rustcv-robotics` | Enabled via optional Cargo features in `rustcv._core` so base headless CPU wheels remain lightweight and free of GPU SDK or robotics middleware dependencies by default. |

---

## 2. Release Progression Overview (`v0.1.0` → `v1.0.0`)

```mermaid
flowchart LR
    V01["v0.1.0\nFull RustCV v0.5.0 Parity\nMat, Imgproc, Imgcodecs, DLPack v1.0\nLive VideoCapture, Camera HAL, HighGUI\nrustcv.cv2 Phase 1"]
    V02["v0.2.0\ncv2 Parity Expansion\nUpstream v0.6 SIMD, MatView Slices\nttf-font & turbojpeg Matrix"]
    V03["v0.3.0\nBatch Pipelines & Video/Dataset I/O\nMulti-Cam Sync, Non-V4L2 Backends\nx86_64 AVX2 24T Bench Gate"]
    V04["v0.4.0\nHeterogeneous AccelBackend\nGPU DLPack (> kDLCPU)\n3D / Calibration / PnP"]
    V05["v0.5.0\nPre-1.0 API Freeze & Hardening\nEcosystem Certification\nDeprecation Cleanup RC"]
    V10["v1.0.0\nPublic API Freeze\nWheel & ABI Stability\nLTS Support Policy"]

    V01 --> V02 --> V03 --> V04 --> V05 --> V10
```

| `rustcv-python` Version | Primary Theme | Minimum Upstream `RustCV` Baseline | `rustcv.cv2` Parity Target |
| :--- | :--- | :--- | :--- |
| **`v0.1.0`** | Full `RustCV v0.5.0` Parity: Core, `imgproc`, `imgcodecs`, NumPy/DLPack v1.0, Live Capture & Preview | `RustCV` `v0.5.0` (`camera` + `highgui` + `imgcodecs` + `parallel` + `rustcv-simulation`) | **Phase 1**: Core `imgproc`, `imgcodecs`, `dnn.blobFromImage`, `VideoCapture(index)`, `CAP_PROP_*`, `imshow`, `waitKey`, `destroy*`, `TickMeter`, `setNumThreads` |
| **`v0.2.0`** | `rustcv.cv2` Parity Expansion, Extended Geometry & Zero-Copy Ergonomics | `RustCV` `v0.6.x` (SIMD `resize`/`warp_affine`/`pyr_down` + extended `imgproc`) | **Phase 2**: `INTER_AREA`, `INTER_CUBIC`, morphology, contours, adaptive threshold, extended colormaps/color spaces |
| **`v0.3.0`** | Batch Tensor Pipelines, Dataset/Video I/O & Multi-Stream Capture | `RustCV` `v0.6.x`–`v0.8.0` (`video-io`, dataset replay, `MultiCamSync`) | **Phase 3**: `VideoCapture(filename)`, `VideoWriter`, multi-stream capture helpers |
| **`v0.4.0`** | Heterogeneous `AccelBackend` & Embodied AI / 3D Extensions | `RustCV` `v0.7.0`–`v0.9.0` (`rustcv-gpu`, `rustcv-robotics`) | **Phase 4**: `undistort`, `findHomography`, `solvePnP`, `calibrateCamera` (fisheye/pinhole) |
| **`v0.5.0`** | Pre-1.0 API Freeze, Ecosystem Certification & Production Hardening (RC) | `RustCV` `v0.9.x`–`v1.0.0` | **Pre-1.0 Freeze**: Complete stub audit, zero-deprecation cleanup, end-to-end framework certification |
| **`v1.0.0`** | Public API Freeze, ABI Stability & LTS Policy | `RustCV` `v1.0.0` | **Frozen LTS Contract**: Stable `rustcv` & `rustcv.cv2` APIs with documented `NotImplementedError` boundaries |

---

## 3. Detailed Milestone Breakdown

### 3.1 `v0.1.0` — Full `RustCV v0.5.0` Parity: Core, `imgproc`, `imgcodecs`, DLPack v1.0, Live Capture & Preview

**Theme**: Ship a complete, zero-C++-dependency computer vision, AI preprocessing, and live camera capture package (`pip install rustcv`) delivering full parity with `RustCV v0.5.0` from day one—covering core tensors, zero-allocation `imgproc`, codecs, NumPy/CPU DLPack v1.0 interoperability, synchronous cross-platform `VideoCapture`/`Camera` HAL, `SimulatedCamera`, and main-thread `highgui` preview.

#### Entry Criteria
- Upstream `RustCV` `v0.5.0` is tagged and published on crates.io (`rustcv = "0.5.0"`, `rustcv-camera = "0.5.0"`), with 3-platform hardware QA (`V4L2`, `AVFoundation`, `MSMF`) verified.
- `rustcv-python` architecture contract ([`02-architecture.md`](./02-architecture.md)) locks CPython wheel ABI strategy (`cp310`–`cp313` per-version wheels for PEP 3118 `Py_buffer` slot availability), PyCapsule ownership semantics for DLPack v1.0, and Linux headless container safety for `highgui`.

#### Target Rust & Python Deliverables
1. **Native Extension (`rustcv._core` via `PyO3` + `maturin`)**:
   - Cargo feature wiring: `rustcv = { version = "0.5", features = ["camera", "highgui", "imgcodecs", "parallel"] }` + `rustcv-simulation` for hardware-free testing.
   - **Headless Linux Container Safeguard**: `rustcv-camera` uses pure V4L2 `ioctl` (zero `.so` deps), while `highgui` (`minifb`) MUST load Linux X11/Wayland display libraries lazily (`dlopen`) so `import rustcv` ALWAYS succeeds in minimal headless Docker containers (raising `WindowError` only if `imshow` is invoked without a display).
   - Complete structured Python exception hierarchy mapped from `RustCvError` and `CameraError`: `RustCvError(RuntimeError)`, `InvalidDimensionsError`, `InvalidRoiError`, `UnsupportedFormatError`, `UnsupportedChannelsError`, `MemoryLimitExceededError`, `ImageCodecError`, `RustCvIoError(RustCvError, OSError)`, `WindowError`, `CameraError` (and subtypes `DeviceNotFoundError`, `DeviceBusyError`, `CameraPermissionError`, `CameraTimeoutError`, `CameraCancelledError`, `DeviceDisconnectedError`, `ControlNotSupportedError`, `DecodeError`).
   - GIL release (`py.allow_threads`) across all non-trivial `imgproc`, `imgcodecs`, `blob_from_image`, and blocking `VideoCapture::read` / `Camera::next_frame` calls.
2. **Core Types (`rustcv.core`)**:
   - `Mat`, `ElementType` (`U8`, `U16`, `I16`, `F16`, `F32`), `TensorLayout` (`Hwc`, `Chw`), `ColorSpace` (`Srgb`, `Bt601`, `Bt709`, `Bt2020`), `ColorRange` (`Full`, `Limited`), `F16` helpers, `Point`, `Rect`, `Scalar`.
   - `AlignedBuf` alignment constants (`SIMD_ALIGN = 64`, `PAGE_ALIGN = 4096`) and `Mat.aligned(...)` factory.
   - `MatPool(max_pooled)` + `PooledMat` context manager (`with pool.acquire(...) as mat:`) and `prewarm` / `prewarm_with_layout` / `acquire_aligned`.
   - `ParallelConfig`, `ParallelPool`, `parallel_enabled()`, `parallel_config()`, `set_parallel_config(...)`, `TickMeter`, and `simd_backend()`.
3. **Zero-Copy Memory Interop (PEP 3118 & CPU DLPack v1.0)**:
   - PEP 3118 `Py_buffer` export on `Mat` (`np.asarray(mat)` / `memoryview(mat)`) respecting `rows`, `cols`, `channels`, `step`, `TensorLayout`, and dtype formats (`"B"`, `"H"`, `"h"`, `"e"`, `"f"`).
   - Safe import (`Mat.from_numpy(arr)` / `Mat.from_buffer(buf)`) and ephemeral zero-copy `MatView` borrow during single `_core` operator calls when contiguous/strided invariants hold.
   - CPU DLPack v1.0 (`__dlpack__`, `__dlpack_device__` returning `(1, 0)` for `kDLCPU = 1`, and `rustcv.from_dlpack`), supporting both `DLManagedTensorVersioned` (`"dltensor_versioned"`) and fallback `DLManagedTensor` (`"dltensor"`) capsules with `Py<Mat>` / shared reference-counted capsule deleters so exporting does not invalidate the source Python `Mat`.
4. **`imgproc` & `imgcodecs` Modules**:
   - All `v0.5.0` `imgproc` operators with both explicit `dst=` (and optional `scratch=`) overloads and explicit `*_into` aliases mirroring Rust `*_into`:
     - `color`: `cvt_color` / `cvt_color_into` (`ColorConversionCode`: `BgrToRgb`, `RgbToBgr`, `BgrToGray`, `GrayToBgr`, `BgrToHsv`, `BgraToBgr`, `BgrToBgra`).
     - `transform`: `flip` / `flip_into` (`FlipCode`), `rotate` / `rotate_into` (`RotateCode`).
     - `resize`: `resize` / `resize_into`, `letterbox` / `letterbox_into` (`Interpolation::{Nearest, Bilinear}`, `LetterboxInfo` with `map_point_to_src` and `map_rect_to_src`).
     - `warp`: `get_rotation_matrix_2d`, `warp_affine` / `warp_affine_into`, `warp_perspective` / `warp_perspective_into`, `remap` / `remap_into` (`BorderMode::{Constant, Replicate}`).
     - `filter`: `gaussian_blur` / `gaussian_blur_into` (`BlurKernel::{Size3, Size5}`), `box_blur` / `box_blur_into`, `sharpen` / `sharpen_into`, `sobel` / `sobel_into`, `canny` / `canny_into`, `threshold` / `threshold_into` (`ThresholdType::{Binary, Mean, Otsu}`), `clahe` / `clahe_into`, `apply_color_map` / `apply_color_map_into` (`ColorMap::{Jet, Inferno}`).
     - `pyramid`: `pyr_down` / `pyr_down_into`, `pyr_up` / `pyr_up_into`.
     - `hist`: `calc_hist` (supporting `channel=0`, `dst=`, `roi=`), `calc_hist_channel` / `calc_hist*_into` variants, and `equalize_hist` / `equalize_hist_into`.
     - `blob`: `BlobConfig` (`yolov8`, `imagenet`, `vla_clip` presets + `with_*` builders), `BlobResizeMode`, `blob_from_image` / `blob_from_image_into`.
     - `drawing`: `rectangle`, `line`, `circle`, `polylines`, `put_text` (built-in 5×7 ASCII bitmap).
   - `imgcodecs`: `ImageFormat` (`Png`, `Jpeg`, `Bmp`), `ImreadMode` (`Color`, `Grayscale`, `Unchanged`), `ImageDecodeLimits`, `imread`, `imdecode`, `imwrite`, `imencode`.
5. **Live Camera Capture, HAL & Simulation (`rustcv.videoio` / `rustcv.camera` / `rustcv.simulation`)**:
   - `VideoCapture` (`list_devices`, `permission_status`, `request_permission`, `open`, `with_config`, `open_by_id`, `read`, `release`, `set_resolution`, `cancel_handle`, `controls`, `stats`, `is_opened`, `width`, `height`) with context-manager (`with VideoCapture(0) as cap:`) support.
   - Low-level zero-copy `Camera`, `CameraConfig`, `ResolvedConfig`, `CameraControls`, `CancelHandle`, `StreamStats`, `DeviceInfo`, `CameraMode`, `PermissionStatus`, `PixelFormat`, `OwnedFrame`, `FrameMetadata`, `ClockDomain`, and `FrameDecodeLimits`.
   - `rustcv.simulation.SimulatedCamera` (`Pattern`) alongside `VideoCapture.from_simulated(...)` / `Camera.from_simulated(...)` for deterministic hardware-free Python CI.
6. **Desktop Preview (`rustcv.highgui`)**:
   - `imshow`, `wait_key`, `is_window_open`, `destroy_window`, `destroy_all_windows`, and key constants (`KEY_BACKSPACE`, `KEY_TAB`, `KEY_ENTER`, `KEY_ESCAPE`, `KEY_SPACE`, `KEY_LEFT`, `KEY_UP`, `KEY_RIGHT`, `KEY_DOWN`).
   - Enforce main-thread affinity check matching `rustcv/src/highgui/mod.rs` (`GUI_THREAD` / macOS AppKit rule): raise `WindowError` deterministically when called from non-main Python threads, and keep the GIL held across `minifb` event polling.
7. **Typing, Packaging & Distribution**:
   - Complete PEP 561 `py.typed` marker and handwritten/CI-verified `.pyi` stubs (`_core.pyi`, `__init__.pyi`, `cv2.pyi`).
   - Prebuilt wheels for Linux (`manylinux` `x86_64` and `aarch64`), macOS (`macosx_arm64` and `macosx_x86_64`), and Windows (`win_amd64`) across Python `3.10`–`3.13`.

#### `rustcv.cv2` Phase 1 Parity Targets
- **Image I/O**: `imread`, `imdecode`, `imwrite`, `imencode` + `IMREAD_COLOR`, `IMREAD_GRAYSCALE`, `IMREAD_UNCHANGED`.
- **Color & Geometry**: `cvtColor` (`COLOR_BGR2RGB`, `COLOR_RGB2BGR`, `COLOR_BGR2GRAY`, `COLOR_GRAY2BGR`, `COLOR_BGR2HSV`, `COLOR_BGRA2BGR`, `COLOR_BGR2BGRA`), `flip`, `rotate` (`ROTATE_90_CLOCKWISE`, `ROTATE_180`, `ROTATE_90_COUNTERCLOCKWISE`), `resize` (`INTER_NEAREST`, `INTER_LINEAR`), `getRotationMatrix2D`, `warpAffine`, `warpPerspective`, `remap` (`BORDER_CONSTANT`, `BORDER_REPLICATE`).
- **Filtering, Pyramids & Histograms**: `GaussianBlur`, `blur` / `boxFilter`, `Sobel` (documented L1 gradient semantics), `Canny`, `threshold` (`THRESH_BINARY`, `THRESH_OTSU`), `createCLAHE`, `applyColorMap` (`COLORMAP_JET`, `COLORMAP_INFERNO`), `pyrDown`, `pyrUp`, `calcHist`, `equalizeHist`.
- **Live Camera & Preview**: `cv2.VideoCapture(index_or_id)` (`isOpened`, `read`, `release`, `get`/`set` for `CAP_PROP_FRAME_WIDTH`, `CAP_PROP_FRAME_HEIGHT`, `CAP_PROP_FPS` read, and the 7 `CameraControls`-mapped props), plus `cv2.imshow`, `cv2.waitKey`, `cv2.destroyWindow`, `cv2.destroyAllWindows`.
- **Drawing & Utilities**: `rectangle`, `line`, `circle`, `polylines`, `putText`, `dnn.blobFromImage`, `TickMeter`, `setNumThreads`.
- **Explicit `NotImplementedError` Guardrails**: Unsupported flags (`INTER_AREA`, `INTER_CUBIC`, `THRESH_TRIANGLE`), offline video file/URL `cv2.VideoCapture("video.mp4")` / `cv2.VideoWriter`, `cv2.getWindowProperty`, and unimplemented modules (`erode`, `dilate`, `findContours`) raise `NotImplementedError` with actionable migration messages pointing to the target milestone or native alternative.

#### Exit Criteria
- `pytest` passes 100% across Linux (`x86_64`, `aarch64`), macOS (`arm64`, `x86_64`), and Windows (`x86_64`) on Python `3.10`–`3.13`.
- Headless Linux Docker container smoke test verifies `python -c "import rustcv"` succeeds with zero X11/Wayland packages installed.
- Linux CI passes real kernel driver capture tests using `vivid` (`v4l2`) via Python `pytest`, and cross-platform `SimulatedCamera` tests verify timeout, `CancelHandle`, atomic `set_resolution` rollback, and `DeviceDisconnectedError`.
- Multi-threaded Python test confirms background inference/UI threads do not deadlock against `VideoCapture.read()` (GIL released) and off-main-thread `highgui.imshow()` cleanly raises `WindowError`.
- Golden parity tests against `cv2` pass within verified tolerances (`max_abs_diff <= 1` for U8 pixel ops) and explicitly document known semantic differences.
- Steady-state zero-allocation test confirms 0 growth in Rust heap allocations / RSS over 10,000 loop iterations using `MatPool` + `dst=`.
- CPU DLPack v1.0 roundtrip tests pass against PyTorch (`torch.from_dlpack` / `rustcv.from_dlpack`), NumPy (`np.from_dlpack`), and ONNX Runtime without leaks or use-after-free.
- `mypy --strict` and `pyright` pass cleanly on all `.pyi` stubs and example scripts.

---

### 3.2 `v0.2.0` — `rustcv.cv2` Parity Expansion, Extended Geometry & Zero-Copy Ergonomics

**Theme**: Close high-priority OpenCV `cv2` migration gaps, propagate upstream `RustCV` `v0.6.x` SIMD speedups (`resize`, `warp_affine`, `pyr_down`), and add Python-ergonomic zero-copy ROI views and wheel feature variants.

#### Entry Criteria
- Upstream `RustCV` lands `v0.6.x` CPU SIMD expansions (horizontal bilinear SIMD for `resize`, vectorized affine row stepper for `warp_affine`, multi-threaded `pyr_down`) and extended `imgproc` operators (or agreed feature branches ahead of `v0.6` tag).

#### Target Rust & Python Deliverables
1. **Upstream `v0.6.x` SIMD Kernel Propagation**:
   - Upgrade `Cargo.lock` to absorb upstream horizontal SIMD `resize`, vectorized `warp_affine`, and parallel `pyr_down`, directly eliminating the Apple M4 `v0.5.0` performance gaps observed against OpenCV `5.1.0` (`RustCV/docs/BENCHMARKS.md` Section 3.1).
2. **Extended `imgproc` & `rustcv.cv2` Operators**:
   - **Interpolation modes**: `Interpolation.Area` (`INTER_AREA`) and `Interpolation.Cubic` (`INTER_CUBIC`) across `resize` and `blob_from_image`.
   - **Morphology & Region Analysis** (tracked with upstream `RustCV` landing): `erode`, `dilate`, `morphology_ex` (`MORPH_OPEN`, `MORPH_CLOSE`, `MORPH_GRADIENT`), `get_structuring_element`, `find_contours`, `connected_components_with_stats`, `distance_transform`.
   - **Thresholding, Colormaps & Color Spaces**: `adaptive_threshold` (`ADAPTIVE_THRESH_MEAN_C`, `ADAPTIVE_THRESH_GAUSSIAN_C`), extended `ColorMap` variants (`Viridis`, `Plasma`, `Turbo`, `Magma`), and extended `ColorConversionCode` (`BgrToYuv`, `YuvToBgr`, `BgrToLab`, `RgbToHsv`, `GrayToRgb`).
3. **Zero-Copy Python ROI Ergonomics (`MatView`)**:
   - Expose `MatView` in Python via `mat.roi(rect)` backed by internal `Py<Mat>` reference pinning so Python slices (`view = mat.roi(Rect(x, y, w, h))`) remain memory-safe, zero-copy, and exportable via PEP 3118 `np.asarray(view)` and `imgproc` operators (`calc_hist_view(view)`, `cvt_color(view, ...)`) without dangling lifetime issues.
4. **Optional Font & JPEG Acceleration Wheel Matrix**:
   - **`ttf-font` (`ab_glyph`)**: Enable `ttf-font` in standard wheels so `Font.from_file` / `Font.from_bytes` and `put_text_with_font` support Unicode/CJK rendering without bundling a default `.ttf` payload (preserving `RustCV`'s zero-bundled-binary-asset policy).
   - **`turbojpeg` Wheel Feature Matrix**: Evaluate and ship build matrix support for `turbojpeg` (`libjpeg-turbo`) via static-linked `turbojpeg` wheels (audit license compliance with `BSD-3-Clause` / `IJG` / `Zlib` vs `RustCV/deny.toml`) alongside pure-Rust `jpeg-decoder` fallback wheels (`musllinux`).

#### `rustcv.cv2` Phase 2 Parity Targets
- Promote `INTER_AREA`, `INTER_CUBIC`, `erode`, `dilate`, `morphologyEx`, `getStructuringElement`, `adaptiveThreshold`, `findContours`, `connectedComponentsWithStats`, and additional `COLOR_*` / `COLORMAP_*` constants from `NotImplementedError` to full implementation.
- Preserve 100% backward compatibility with Phase 1 `rustcv.cv2` signatures.

#### Exit Criteria
- Golden parity suite validates every promoted `v0.2.0` operator against `cv2 5.x` on edge dimensions, strided ROI views, and `0x0`/`1x1` boundaries.
- Refcount/GC stress tests confirm `MatView` pins its parent `Mat` buffer cleanly under PEP 3118 `memoryview` and NumPy slicing without leaks or mutability aliasing bugs.
- Updated Apple M4 NEON and Linux `x86_64` AVX2 benchmarks demonstrate measured `resize`, `warp_affine`, and `pyr_down` parity/speedup progression from `v0.1.0` to `v0.2.0`.

---

### 3.3 `v0.3.0` — Batch Tensor Pipelines, Dataset/Video I/O & Multi-Stream Capture

**Theme**: Scale from single-frame processing to batched VLA/YOLO inference (`[N, C, H, W]`), multi-camera robotics synchronization, video/dataset replay I/O, and complete cross-platform reproducible Python benchmark gates.

#### Entry Criteria
- Upstream `RustCV` `v0.6.0` (`video-io`, dataset replay, `uvc`/`nusb`, `libcamera`) and `v0.8.0` (`MultiCamSync`) contracts stabilize.

#### Target Rust & Python Deliverables
1. **Batched Tensor Pipelines (`[N, C, H, W]`)**:
   - `blob_from_images(frames, config, dst=None)` / `MatPool` batch allocation producing contiguous `[N, C, H, W]` (`F32`/`F16`) tensors in a single parallel Rayon pass.
   - Zero-copy DLPack v1.0 batch export (`[N, C, H, W]`) directly consumable by PyTorch, JAX, and ONNX Runtime batch inference loops.
2. **Video Container & Offline Dataset I/O Bridge**:
   - Expose upstream `RustCV` `video-io` (`VideoCapture.from_file(path)` / `VideoWriter(path, fourcc, fps, frame_size)`) for encoded video reading/writing and encoded bitstream passthrough.
   - Expose offline robotics dataset replay backends (MCAP / LeRobot dataset replay `CameraBackend`) for deterministic Python replay of recorded multi-camera episodes.
3. **Async / Multi-Stream Capture & Non-V4L2 Backends**:
   - `MultiCamSync` Python orchestrator for approximate-time monotonic frame alignment across multiple `Camera` instances (`sensor_timestamp_us` + `ClockDomain`), zero-copy fan-out, and device health state reporting (`Healthy`, `Degraded`, `Reconnecting`, `Faulted`).
   - Optional `asyncio`-compatible non-blocking stream wrapper (`async for frame in AsyncCameraStream(...)`) built cleanly over `rustcv._core` GIL-free capture workers without re-introducing Tokio inside core Rust crates.
   - Propagate upstream pure-Rust `uvc` (`nusb`) / `libcamera` HAL support into Linux/macOS/Windows wheels where platform-supported.
4. **Cross-Platform Python Benchmark Gate (Apple M4 NEON + Linux `x86_64` AVX2 24T + ARM64/Windows)**:
   - Automated Python FFI + end-to-end pipeline benchmark harnesses comparing `rustcv` (native + `rustcv.cv2`) vs. `opencv-python` `5.x` + `NumPy` across Apple M4 NEON, Linux `x86_64` AVX2 24T, ARM64 Linux, and Windows `x86_64`.

#### `rustcv.cv2` Phase 3 Parity Targets
- Promote `cv2.VideoCapture(filename)` (file playback + `CAP_PROP_POS_FRAMES` / `CAP_PROP_FRAME_COUNT` / `CAP_PROP_POS_MSEC`) and `cv2.VideoWriter` from `NotImplementedError` to supported video I/O.

#### Exit Criteria
- Multi-camera synchronization tests pass over `SimulatedCamera` and MCAP/dataset replay streams with monotonic clock skew within tolerance.
- Verified Linux `x86_64` AVX2 24T, Apple M4 NEON, ARM64 Linux, and Windows benchmark artifacts are committed to benchmark reports with zero fabricated or extrapolated estimates.

---

### 3.4 `v0.4.0` — Heterogeneous `AccelBackend` & Embodied AI / 3D Extensions

**Theme**: Extend zero-copy Python interop beyond CPU (`kDLCPU`) to GPU/NPU device memory via upstream `AccelBackend`, and add 3D geometry, calibration, and fiducial detection for Embodied AI and robotics.

#### Entry Criteria
- Upstream `RustCV` `extensions/rustcv-gpu` (`v0.7.0`) and `extensions/rustcv-robotics` (`v0.8.0`–`v0.9.0`) reach feature completeness.

#### Target Rust & Python Deliverables
1. **Heterogeneous `AccelBackend` & GPU DLPack Handoff (> `kDLCPU`)**:
   - Bind upstream `AccelBackend` HAL (`wgpu` Vulkan/Metal/DX12 compute backend) and `MemoryType` (`CpuHost`, `CpuPinned`, `DmaBuf`, `WgpuTexture`, `MetalTexture`, `CudaDevice`, etc.) behind optional feature flags/wheels.
   - Extend `__dlpack__` / `__dlpack_device__` / `from_dlpack` beyond `(1, 0)` (`kDLCPU`) to support device tensors (`kDLMetal`, `kDLVulkan`, `kDLCUDA`, `kDLROCM` as exposed by upstream `AccelBackend` / vendor plugins) with strict DLPack v1.0 `stream` synchronization parameter handling.
   - Enable zero-copy GPU preprocessing → `torch.from_dlpack(gpu_tensor)` on Apple Silicon (Metal/MPS), Linux Vulkan/DMA-BUF, and NVIDIA CUDA devices.
2. **Embodied AI & 3D Extensions**:
   - Bind upstream `Z16` depth decoding and RGB-D → 3D point cloud deprojection (`depth_to_point_cloud`) returning NumPy / DLPack `[N, 3]` / `[H, W, 3]` arrays.
   - Bind camera calibration (`calibrate_camera`, pinhole + Kannala-Brandt/Double-Sphere fisheye), `undistort`, `find_homography` (RANSAC), `solve_pnp` (6-DoF), and AprilTag/ArUco fiducial detection.

#### `rustcv.cv2` Phase 4 Parity Targets
- Promote `cv2.undistort`, `cv2.initUndistortRectifyMap`, `cv2.findHomography`, `cv2.solvePnP`, `cv2.calibrateCamera`, and `cv2.fisheye.*` from `NotImplementedError` to supported `rustcv.cv2` APIs.

#### Exit Criteria
- GPU DLPack v1.0 capsule handoff tests pass end-to-end against PyTorch MPS/CUDA (on supported hardware runners) with verified stream synchronization and zero device-memory leaks.
- Calibration, `undistort`, and `solve_pnp` reprojection error tests match OpenCV reference accuracy within `1e-4` pixel/pose bounds.

---

### 3.5 `v0.5.0` — Pre-1.0 API Freeze, Ecosystem Certification & Production Hardening (RC)

**Theme**: Stabilize every public symbol, remove all scheduled `0.x` deprecations, and pass full ecosystem integration certification ahead of the permanent `v1.0.0` LTS contract.

#### Entry Criteria
- `v0.4.0` GPU DLPack, 3D/calibration, video/dataset I/O, and live capture pipelines are complete and field-tested.

#### Target Deliverables
1. **API & Stub Freeze Candidate**: Complete `mypy --strict`, `pyright`, and `stubtest` audit across `rustcv` and `rustcv.cv2`; remove all previously deprecated `0.x` shims cleanly.
2. **Ecosystem Integration Matrix**: End-to-end automated integration tests covering PyTorch, ONNX Runtime, JAX, NumPy 2.x, FastAPI multi-threaded inference servers, and ROS 2 Python nodes.
3. **Production Soak & Security Hardening**: 72-hour continuous capture & zero-allocation inference soak, ASAN/refcount leak audit, and CycloneDX/SPDX SBOM + SLSA/Sigstore provenance validation.

#### Exit Criteria
- Zero unresolved P0/P1 defects or ABI regressions across all supported OS/arch/CPython wheels during the stabilization soak window.

---

### 3.6 `v1.0.0` — Public API Freeze, ABI Stability & LTS Policy

**Theme**: Lock the stable public Python API (`rustcv` and `rustcv.cv2`), wheel distribution matrix, and long-term support guarantees for production deployments.

#### Entry Criteria
- Upstream `RustCV` graduates to `v1.0.0` Production LTS (72h+ continuous capture soak, 10,000-cycle resolution hot-reload under ASAN/LSAN/TSAN, `cargo-fuzz` decoder audits, Miri audits on `Mat`/`MatView`, `cargo-semver-checks`, CycloneDX/SPDX SBOM + Sigstore signing).
- `rustcv-python` `v0.5.x` (and any `v0.6.x`–`v0.9.x` stabilization releases) completes a full stabilization soak period with zero unresolved critical/high defects and zero unapproved breaking API changes.

#### Target Deliverables & LTS Commitments
1. **Frozen Public API Surface**:
   - Complete API audit of `rustcv` (`core`, `imgproc`, `imgcodecs`, `videoio`, `camera`, `highgui`, `dlpack`) and `rustcv.cv2`, removing all scheduled deprecations cleanly prior to tagging `v1.0.0`.
   - Deterministic `NotImplementedError` boundaries documented permanently for out-of-scope legacy OpenCV modules (e.g., legacy `cv2.ml`, `cv2.gapi`, `cv2.highgui` trackbars/mouse callbacks if deferred post-1.0).
2. **ABI & Wheel Stability**:
   - Guaranteed CPython wheel support across active Python security-supported versions (`3.10`–`3.13+` at `v1.0.0` launch, tracking Python's official release lifecycle).
   - Automated `abi` / public-stub signature diffing in CI (`mypy` / `griffe` / `stubtest`) to prevent accidental breaking changes in `1.x` releases.
3. **LTS & Security Policy**:
   - **LTS Window**: `v1.0.x` receives security patches, critical bug fixes, and new CPython version wheel builds for a minimum of **18 months** or until `v2.0.0` + 6 months overlap.
   - Reproducible wheel provenance (PyPI Trusted Publishing OIDC, SLSA/Sigstore attestations, CycloneDX/SPDX SBOMs matching `RustCV/deny.toml` license policy).

---

## 4. API Stability, SemVer & Deprecation Policy

### 4.1 Semantic Versioning Rules (`0.x` vs. `1.0+`)

`rustcv-python` adheres strictly to Semantic Versioning 2.0.0 with explicit pre-1.0 discipline:

| Version Tier | Patch (`X.Y.Z+1`) | Minor (`X.Y+1.0`) | Major (`X+1.0.0`) |
| :--- | :--- | :--- | :--- |
| **Pre-1.0 (`0.1.0` – `0.9.x`)** | Bug fixes, upstream SIMD/perf improvements, security patches, new wheel Python versions. **Zero breaking API changes.** | New milestone features (`v0.2` capture, `v0.3` parity, etc.), `NotImplementedError` → implemented promotions, **controlled** breaking signature refinements only when strictly required and preceded by deprecation or documented migration notes. | Reserved for `1.0.0` stabilization & API freeze. |
| **Post-1.0 (`1.0.0+`)** | Bug fixes, perf improvements, security patches. **Zero breaking API changes.** | Purely additive features, new `rustcv.cv2` operator promotions, new keyword-only optional arguments with backward-compatible defaults, new exception subclasses inheriting existing bases. **Zero breaking API changes.** | Breaking removals of deprecated APIs or incompatible signature/behavior changes. |

#### Forward Compatibility for Upstream `#[non_exhaustive]` Enums
Upstream `RustCV` marks `RustCvError`, `ElementType`, `ColorSpace`, `TensorLayout`, `ImreadMode`, and `ImageFormat` as `#[non_exhaustive]`. In Python:
- Adding new enum members or `RustCvError` subclasses in minor releases is **non-breaking**.
- Downstream code MUST handle unknown future variants via fallback branches (`else:` / `case _:`) and catch base classes (`RustCvError`, `CameraError`) when broad error handling is desired.

### 4.2 Deprecation Lifecycle & Minimum Windows

No public symbol, parameter, enum variant, or module path in `rustcv` or `rustcv.cv2` may be removed silently. Every removal must follow a 3-stage deprecation lifecycle:

1. **Stage 1 — Announce & Warn**:
   - Emit Python's standard `DeprecationWarning` (`warnings.warn(..., DeprecationWarning, stacklevel=2)`) on every call to the deprecated API.
   - Annotate the symbol in `.pyi` stubs (`@typing_extensions.deprecated` / `warnings.deprecated` PEP 702) and docstrings with the exact replacement and planned removal version.
   - Record the deprecation in `CHANGELOG.md` under `### Deprecated`.
2. **Stage 2 — Minimum Deprecation Window**:
   - **During `0.x` (`v0.1.0` – `v0.9.x`)**: Minimum **1 full minor release cycle AND at least 90 calendar days** (whichever is longer) before removal.
   - **During `1.x` (`v1.0.0+`)**: Minimum **2 full minor release cycles AND at least 180 calendar days**, with actual removal permitted only in the next major release (`v2.0.0`).
3. **Stage 3 — Removal**:
   - Remove the symbol cleanly at the target milestone, accompanied by a `### Removed` entry and copy-paste migration snippet in `CHANGELOG.md`.

### 4.3 `rustcv.cv2` Promotion Rules (`NotImplementedError` → Implemented)

To ensure migrations from OpenCV (`import cv2` → `import rustcv.cv2 as cv2`) never break silently:
- **Unimplemented APIs**: Any legacy `cv2` function, class, or enum flag not yet backed by `rustcv._core` MUST exist or fail deterministically with `NotImplementedError` containing: (1) the unimplemented symbol/flag name, (2) the target `rustcv-python` milestone if scheduled, and (3) the idiomatic `rustcv` native alternative if applicable. It MUST NEVER silently no-op or silently return wrong channels/dtypes.
- **Promotion Classification**: Promoting an API from `NotImplementedError` to a working implementation is classified as a **non-breaking feature addition** (`feat(cv2): ...`) eligible for any minor release (`0.Y.0` or `1.Y.0`).
- **Promotion Gate**: Promotion requires (1) verified `RustCV` core implementation, (2) golden parity test suite against `cv2 5.x`, (3) explicit documentation of any remaining semantic differences in [`04-opencv-gaps-and-platform-matrix.md`](./04-opencv-gaps-and-platform-matrix.md), and (4) updated `cv2.pyi` typing annotations.

---

## 5. Release Governance & Git Discipline

1. **User-Only Release Authority**:
   - Only the repository owner (`Leon Li`) authorizes version releases, release commits (`release(vX.Y.Z)`), Git tags (`vX.Y.Z`), crates.io publishes (`RustCV`), or PyPI wheel publishes (`rustcv`).
   - Automated workflows and contributors MUST NEVER autonomously create `release(...)` commits, push release tags, or publish packages to PyPI without explicit approval.
   - Pre-release preparation uses non-release scopes (`chore(workspace)`, `docs(changelog)`, `build(wheels)`) until explicit release sign-off.
2. **Conventional Commits 1.0.0 & Atomic Commits**:
   - Every commit uses `<type>(<scope>): <concise imperative lowercase description>` with concrete module scopes (e.g., `feat(core/dlpack)`, `feat(imgproc)`, `feat(cv2)`, `fix(videoio)`, `perf(simd)`, `test(parity)`, `ci(wheels)`, `docs(roadmap)`).
   - Features (`feat(...)`), bug fixes (`fix(...)`), typing/tests (`test(...)`), and documentation (`docs(...)`) remain strictly separated in distinct atomic commits so automated changelogs accurately classify release notes across milestones.
