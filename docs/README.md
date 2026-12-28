# `rustcv-python` Documentation Suite

**PyPI Package:** `rustcv` · **Build Backend:** `PyO3` + `maturin` · **Python:** `3.10–3.13` · **Typing:** PEP 561 (`py.typed` + `.pyi`) · **License:** `MIT OR Apache-2.0`

**Author & Copyright:** Leon Li ([`https://liyang.me`](https://liyang.me)) · **Upstream Core:** [RustCV](https://github.com/RustCV/RustCV) ([`rustcv.org`](https://rustcv.org))

---

## Executive Overview

`rustcv-python` brings the **RustCV** pure-Rust computer vision and embodied AI engine to Python as the **`rustcv`** PyPI distribution. Built with **`PyO3`** and **`maturin`** for Python **3.10 through 3.13**, `rustcv` delivers memory-safe, zero-C++-dependency image processing, native cross-platform camera capture, and single-pass AI/VLA tensor preprocessing without hidden async runtimes or bundled binary bloat.

Rather than forcing developers to choose between legacy ergonomics and modern zero-copy performance, `rustcv-python` exposes a **dual-layer Python API** over a single compiled Rust extension module (**`rustcv._core`**):

1. **Idiomatic Native API (`rustcv`)**: Strongly typed Python bindings (`Mat`, `MatPool`, `AlignedBuf`, `ScratchBuf`, `imgproc`, `imgcodecs`, `videoio`, `camera`, `highgui`, `dlpack`) featuring PEP 3118 buffer export, native CPU **DLPack v1.0** (`__dlpack__` / `__dlpack_device__` / `from_dlpack`), `dst=` steady-state zero-allocation buffer reuse, single-pass fused `blob_from_image` (`F32` / IEEE-754 `F16`, `Hwc` / `Chw`), GIL release (`py.allow_threads`) backed by bounded Rayon parallelism (`ParallelConfig` / `ParallelPool`), synchronous `CameraControls`, and structured Python exceptions mapped from `RustCvError` and `CameraError`.
2. **OpenCV-Compatible Migration Shim (`rustcv.cv2`)**: A thin, pure-Python compatibility layer (`import rustcv.cv2 as cv2`) that translates classical `cv2` flags, tuples, and calling conventions directly onto `rustcv._core` with zero duplicated Rust bindings—while raising explicit, actionable `NotImplementedError` diagnostics for unsupported legacy OpenCV subsystems.

---

## Upstream `RustCV` Alignment (`Cargo.toml` `0.5.0` Pre-Publish QA Freeze)

This planning suite is strictly verified against the upstream Rust workspace at `RustCV/`:

- **Workspace Crate Manifest (`Cargo.toml`)**: The workspace `Cargo.toml` declares `version = "0.5.0"` (`edition = "2021"`, `rust-version = "1.88"`, `license = "MIT OR Apache-2.0"`) across four crates: `rustcv`, `rustcv-camera`, `rustcv-doctor`, and `rustcv-simulation` (`publish = false`), prepared on `main` for final cross-platform QA prior to explicit `v0.5.0` tagging and crates.io publication.
- **Implemented `v0.5.0` Feature Set on `main`**: The upstream `main` branch already contains the complete `v0.5.0` feature set documented in `RustCV/CHANGELOG.md` (`[Unreleased]`) and `RustCV/docs/BENCHMARKS.md`—awaiting explicit release tagging—including:
  - `F16` (pure-integer IEEE-754 binary16), `ElementType::{U8, U16, I16, F16, F32}`, `TensorLayout::{Hwc, Chw}`, `AlignedBuf` (`SIMD_ALIGN = 64`, `PAGE_ALIGN = 4096`), and `MatPool` / `PooledMat`.
  - CPU **DLPack v1.0** (`DLTensor`, `DLManagedTensor`, `DLManagedTensorVersioned`, `DlPackView`, `DlPackTensor`, `DlPackTensorVersioned`) and optional `ndarray` 3D/4D interop.
  - `imgproc::{blob, pyramid, hist}` (`blob_from_image_into`, `pyr_down_into`, `pyr_up_into`, `calc_hist*`, `equalize_hist*`).
  - Cross-architecture SIMD (`simd_backend()` returning `"neon"`, `"avx2"`, `"wasm-simd128"`, or `"scalar"`) with 0-LSB parity, RISC-V 64 (`riscv64gc-unknown-linux-gnu`) QEMU CI verification, and bounded Rayon parallelism (`ParallelConfig`, `ParallelPool`).
- **Independent Python Versioning**: `rustcv-python` tracks its own semantic versioning lifecycle starting at **`v0.1.0`** so Python API stabilization, wheel packaging, and `rustcv.cv2` parity can evolve cleanly alongside upstream `RustCV` releases. See [`./05-roadmap.md`](./05-roadmap.md) for the exact milestone and upstream alignment rules.

---

## Documentation Index

| Document | Title | Scope & Contents |
| :--- | :--- | :--- |
| **`01`** | **[Product Strategy & Market Positioning](./01-product-strategy.md)** | Product vision, PyPI & module identity (`rustcv`, `rustcv._core`, `rustcv.cv2`), target personas & end-to-end workflows (Embodied AI/VLA, PyTorch/ONNX/JAX zero-copy, real-time robotics capture, headless edge services, `cv2` migration), competitive matrix vs. `opencv-python`, `Pillow`/`imageio`, and `torchvision`/`kornia`, and explicit non-goals. |
| **`02`** | **[System & Runtime Architecture](./02-architecture.md)** | Dual-layer architecture over `rustcv._core` (`PyO3` + `maturin`), Rust crate wiring, `abi3-py311` vs. per-version `cp310–cp313` wheel tradeoffs, `Mat` ownership & PEP 3118 buffer export/import semantics, CPU DLPack v1.0 capsule lifecycle, `MatPool` & `dst=` zero-alloc reuse, GIL release + Rayon pooling, HighGUI main-thread affinity, and structured Python exception mapping. |
| **`03`** | **[Source-Verified API Inventory & Dual-API Parity](./03-api-inventory-and-parity.md)** | Exhaustive 3-column mapping (`RustCV` Rust symbol & verified signature -> `rustcv` native Python API -> `rustcv.cv2` compatibility shim) across Core (`Mat`, `MatPool`, `AlignedBuf`, `F16`, DLPack, `ParallelConfig`), all 9 `imgproc` submodules, `imgcodecs`, `videoio`/`rustcv-camera` HAL/controls/metadata, and `highgui`. |
| **`04`** | **[OpenCV Gaps, Platform Matrix & Verified Benchmarks](./04-opencv-gaps-and-platform-matrix.md)** | Explicit `rustcv.cv2` compatibility gaps (`NotImplementedError` catalog and migration guidance), exact semantic differences (`Canny`, `GaussianBlur`, `BoxBlur`, `Resize`, `Threshold`, `HighGUI`), Linux/macOS/Windows camera & SIMD platform matrix, verified Apple M4 NEON & `v0.4.0` 3-platform camera QA telemetry, and pending Linux `x86_64` AVX2 24T measurement plan. |
| **`05`** | **[Version Evolution Roadmap (`v0.1.0` – `v1.0.0`)](./05-roadmap.md)** | Concrete staged release plan from `v0.1.0` (full `RustCV v0.5.0` parity: core/imgproc/imgcodecs/NumPy/DLPack + live `VideoCapture`/Camera HAL/`highgui`) through `v0.2.0` (`rustcv.cv2` parity expansion & `v0.6` SIMD), `v0.3.0` (video/dataset replay & multi-stream capture), `v0.4.0` (GPU DLPack & 3D/robotics extensions), `v0.5.0` (pre-1.0 API freeze & hardening RC), and `v1.0.0` (LTS), including SemVer, deprecation, and upstream alignment policies. |
| **`06`** | **[Engineering, Typing, Packaging & Governance Standards](./06-engineering-governance.md)** | World-class engineering discipline: `pytest`/`hypothesis` + `rustcv-simulation` hardware-free CI, `cv2` golden parity, steady-state zero-alloc verification, PyTorch/ONNX/JAX DLPack roundtrips, PEP 561 `.pyi` strict typing (`mypy`/`pyright`), multi-platform `maturin` wheel CI & PyPI Trusted Publishing (OIDC), SBOM/`cargo-deny`, reproducible benchmarking, and Conventional Commits 1.0.0 governance. |

---

## Verified Performance & Hardware Baseline

Every performance figure and hardware telemetry metric cited in this suite is grounded directly in `RustCV/docs/BENCHMARKS.md`, `RustCV/tools/bench-opencv/results/darwin-arm64.md`, and `RustCV/docs/test-reports/v0.4.0/SUMMARY.md`:

- **Apple M4 NEON (`aarch64-apple-darwin`, 10 logical CPUs, `simd_backend() == "neon"`)**:
  - **Single-Pass Fused AI Preprocessing (`blob_from_image_into`)**: `640×480` YOLOv8 `F16` runs in **`82.9 µs`** (`10T`) vs. `401.4 µs` in native C++ OpenCV `5.1.0` (**4.84× faster**) and `471.6 µs` in Python `cv2 5.1.0` + `NumPy 2.5.5` (**5.69× faster**). `1280×720` YOLOv8 `F32` runs in **`262.3 µs`** (`10T`) vs. `347.3 µs` in C++ OpenCV (**1.32× faster**) and `445.6 µs` in Python `cv2` (**1.70× faster**).
  - **Zero-Alloc `imgproc` Kernels**: `sobel_into` (`3×3` L1 `Gx+Gy` Gray) achieves **`27.0 µs`** at `640×480` (**6.65× faster** than C++ OpenCV `5.1.0`) and **`55.6 µs`** at `1280×720` (**8.46× faster** than C++ OpenCV `5.1.0`, **8.25× faster** than Python `cv2 5.1.0`).
  - **Transparent Tradeoffs**: Native OpenCV `5.1.0` currently leads on `resize` (`59.2 µs` vs. `167.7 µs` at `640×480 -> 640×640`, 10T), `warp_affine` (`90.9 µs` vs. `437.0 µs` at `640×480`, 10T), and `pyr_down` (`28.9 µs` vs. `222.4 µs` at `640×480`, 10T), which are tracked as optimization targets.
- **Cross-Platform Hardware Camera QA (`v0.4.0` Real-Machine Soak)**:
  - **Linux (`x86_64`, V4L2 `ioctl` + `mmap`)**: `1280×720` MJPG at **28.56 fps**, **0 drops**, p99 interval `36.53 ms`, **12 ms** USB hot-unplug detection, plus `vivid` kernel driver CI coverage.
  - **macOS (`x86_64`, AVFoundation)**: `1280×720` BGRA32 at **26.07 fps**, **0 drops**, p99 interval `55.87 ms`, clean `3001 ms` unplug timeout and auto-recovery.
  - **Windows (`x86_64`, MediaFoundation)**: `1280×720` NV12 at **28.73 fps**, **0 drops**, p99 interval `48.56 ms`, **6 ms** disconnect detection and auto-recovery.
- **Linux `x86_64` AVX2 `imgproc` / OpenCV Comparison**: **Pending Measurement.** No `linux-x86_64` benchmark results currently exist in the upstream `RustCV` repository; reproduction protocols for measuring both native `RustCV` AVX2 and `rustcv-python` FFI overhead on Linux `x86_64` are specified in [`./04-opencv-gaps-and-platform-matrix.md`](./04-opencv-gaps-and-platform-matrix.md) and [`./06-engineering-governance.md`](./06-engineering-governance.md).

---

## Governance & Attribution

- **Dual License**: Licensed under either the MIT License (`MIT`) or Apache License, Version 2.0 (`Apache-2.0`), at your option, matching upstream `RustCV`.
- **Attribution**: Created and maintained by **Leon Li** ([`https://liyang.me`](https://liyang.me)) and contributors.
- **Engineering Discipline**: All documentation in `docs/` is maintained in pure English, verified strictly against actual RustCV source definitions, and governed by minimal, atomic Conventional Commits (`<type>(<scope>): <description>`) with user-only release authority.
