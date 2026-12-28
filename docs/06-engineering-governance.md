# `rustcv-python` Engineering, Testing, Typing, Packaging, Benchmarking & Release Governance

**License:** `MIT OR Apache-2.0` | **Author:** Leon Li (`https://liyang.me`)  
**Distribution:** `rustcv` (PyPI) | **Python Support:** `>=3.10` (`3.10`–`3.13`) | **Build Backend:** `PyO3` + `maturin`  
**Upstream Reference:** [`RustCV`](https://github.com/RustCV/RustCV) (`Cargo.toml` at `0.5.0` on `main`, in pre-publish cross-platform QA freeze awaiting explicit `v0.5.0` tag and crates.io publication)

---

## Navigation

- [Documentation Index](./README.md)
- [01 — Product Strategy & Positioning](./01-product-strategy.md)
- [02 — Dual-API & Native Memory Architecture](./02-architecture.md)
- [03 — Source-Verified API Inventory & Parity Matrix](./03-api-inventory-and-parity.md)
- [04 — OpenCV Compatibility Gaps & Platform Matrix](./04-opencv-gaps-and-platform-matrix.md)
- [05 — Staged Version Evolution Roadmap](./05-roadmap.md)
- **06 — Engineering, Testing, Typing, Packaging, Benchmarking & Release Governance** *(this document)*

---

## 1. Multi-Layer Testing & Verification Standards

`rustcv-python` enforces deterministic, zero-panic, and steady-state zero-allocation guarantees across the Rust/Python FFI boundary. Every pull request must pass a four-layer verification pyramid covering Rust core/FFI safety, Python property-based and parity tests, hardware-free camera simulation, and PEP 3118 / DLPack v1.0 interoperability.

### 1.1 Layer 1 — Rust Unit, FFI & Steady-State Zero-Allocation Gates

All native code in `rustcv._core` (wrapping `rustcv`, `rustcv-camera`, and dev-only `rustcv-simulation`) is subject to the same allocator and sanitizer standards enforced in upstream `RustCV`:

1. **Cargo Workspace & Feature-Gate Matrix (`cargo test`)**:
   - Run `cargo test` against the `rustcv._core` Rust crate and upstream crates (`rustcv`, `rustcv-camera`, `rustcv-simulation`) across feature combinations:
     - Default desktop profile (`camera`, `highgui`, `imgcodecs`, `parallel`).
     - Headless server/edge profile (`--no-default-features --features imgcodecs,parallel` and `--no-default-features --features camera,imgcodecs,parallel`).
     - Optional codec/font profile (`--features ttf-font,turbojpeg,tracing`).
   - Enforce `cargo fmt --all -- --check` and `cargo clippy --all-targets -- -D warnings` with zero warnings across all feature combinations.
   - Enforce `// SAFETY:` comments on every `unsafe` block (PEP 3118 `Py_buffer` slice construction, DLPack `DLManagedTensor` / `DLManagedTensorVersioned` `deleter` callbacks, `PyCapsule` pointer extraction, and borrowed `MatView` lifetime proofs).

2. **Rust Steady-State Zero-Allocation Gate (Mirroring `rustcv/tests/zero_alloc.rs`)**:
   - Upstream `RustCV/rustcv/tests/zero_alloc.rs` installs a `#[global_allocator]` (`CountingAllocator`) wrapping `std::alloc::System`, verifies via an explicit self-check probe (`Vec` + `AlignedBuf`) that allocations are genuinely intercepted, warms up destination `Mat` and `ScratchBuf` instances once, and asserts `allocs == 0` across all `*_into` operators, `Mat::ensure_size*`, `AlignedBuf::try_resize`, `MatPool::acquire*`, `DlPackView`, and bounded `ParallelPool::install` execution.
   - `rustcv-python` MUST maintain an analogous Rust-side integration test (`tests/zero_alloc_ffi.rs`) covering FFI entrypoints after Python wrapper warmup:
     - Repeated `*_into` (`dst=`) dispatch over borrowed `MatView` / `Mat` buffers.
     - `MatPool` checkout/return (`PooledMat`) and `AlignedBuf` (`SIMD_ALIGN = 64`) reuse.
     - `Mat::as_dlpack_view` / `DlPackTensorVersioned` capsule metadata setup without reallocating pixel storage.
     - Bounded `ParallelConfig` / `ParallelPool` dispatch inside `py.allow_threads(...)` after worker park warmup (accounting for first-park OS primitive initialization on macOS `pthread` as documented in `rustcv/tests/zero_alloc.rs`).

3. **Python-Level Steady-State Allocation & Leak Verification (`tracemalloc` + RSS + Refcounts)**:
   - Because `PyO3` object construction and Python wrapper calls also allocate on CPython's `pymalloc` heap, Python-side steady-state tests verify **both** CPython heap stability and process RSS stability:
     - **`tracemalloc` Steady-State Gate**: After warmup iterations to populate `dst=` `Mat` buffers, `MatPool`, and `cv2` destination arrays, execute `N = 1,000` steady-state calls inside `tracemalloc.start()` / `take_snapshot()` and assert `current_traced_bytes` delta is `0` bytes (or bounded below a strict constant `<= 256` bytes for loop frame objects, never scaling with `N` or frame resolution) across `cvt_color(..., dst=dst)`, `resize(..., dst=dst)`, `letterbox(..., dst=dst)`, `blob_from_image(..., dst=dst)`, `VideoCapture.read(dst)`, and `cv2.*(..., dst=dst)`.
     - **RSS & Descriptor Soak Gate**: Run a 10,000-iteration loop of capture + `blob_from_image` + `memoryview` + DLPack capsule export/consume in `pytest` (and extended soak in nightly CI) verifying that resident set size (`resource.getrusage(resource.RUSAGE_SELF).ru_maxrss` / `/proc/self/statm`) plateaus with zero monotonic growth and open file descriptors (`/proc/self/fd` on Linux, `lsof` count on macOS) return to baseline after `VideoCapture.release()`.
     - **Reference-Count & Capsule Ownership Gate**: Assert `sys.getrefcount(mat)` returns to baseline after `memoryview(mat)` release, `np.asarray(mat)` garbage collection, and DLPack capsule consumption (`torch.from_dlpack(mat)`, `np.from_dlpack(mat)`), and verify that an **unconsumed** `__dlpack__()` capsule invokes its C `deleter` cleanly when GC collects the capsule.

### 1.2 Layer 2 — Python Test Pyramid (`pytest` + `hypothesis`)

Python tests run via `pytest` with deterministic seeds and strict isolation.

| Test Suite | Tooling | Required Coverage |
| :--- | :--- | :--- |
| **Unit & Contract** | `pytest` | Constructor validation, `ElementType` (`U8`, `U16`, `I16`, `F16`, `F32`), `TensorLayout` (`Hwc`, `Chw`), `ColorSpace` / `ColorRange`, `BlobConfig` presets (`yolov8`, `imagenet`, `vla_clip`), `LetterboxInfo` coordinate roundtrips, `ImageDecodeLimits` / `FrameDecodeLimits` bomb rejection, exception hierarchy mapping. |
| **Property-Based** | `hypothesis` | Randomized widths/heights (`0..=512`, odd dimensions, prime sizes), channel counts (`1`, `3`, `4`), arbitrary positive row strides (`step = row_bytes + pad` with `0xA5` sentinel bytes), `Mat.roi(Rect)` sub-views, `ElementType` & `TensorLayout` combinations, verifying zero panics, sentinel byte preservation outside active ROI/row width, and `InvalidDimensions` / `InvalidRoi` errors on malformed inputs. |
| **Golden Parity** | `pytest` + `opencv-python-headless` (`cv2`) | Bit-exact or bounded-tolerance parity against OpenCV `cv2` (see Section 1.3). |
| **Hardware-Free Camera** | `pytest` + `rustcv-simulation` | `SimulatedCamera` tests across all synthetic patterns and pixel formats (see Section 1.4). |
| **Concurrency & Cancellation** | `pytest` + `threading` | `CancelHandle`, timeout expiration, atomic resolution rollback, and GIL-release multi-thread scaling (see Section 1.5). |
| **HighGUI Main-Thread** | `pytest` | Main-thread vs background-thread rejection for `imshow` / `wait_key` (see Section 1.6). |
| **Zero-Copy Interop** | `pytest` + `numpy` + `torch` + `onnxruntime` | PEP 3118 `memoryview` / NumPy roundtrips and CPU DLPack v1.0 interop (see Section 1.7). |

### 1.3 Golden Reference Parity Against OpenCV `cv2` (Documented Tolerances)

Golden Reference tests compare `rustcv` (both native `rustcv` and `rustcv.cv2`) against `opencv-python-headless` (`cv2`) on deterministic inputs (gradients, step edges, checkerboards, odd dimensions, padded-stride NumPy slices). Because `RustCV` uses fixed-point NEON/AVX2 arithmetic and intentionally avoids certain OpenCV legacy quirks, CI enforces explicit, documented tolerances rather than naive byte equality:

| Operator / Domain | Parity Metric | Documented Tolerance & Rationale |
| :--- | :--- | :--- |
| `cvt_color` (`BgrToRgb`, `RgbToBgr`, `BgraToBgr`, `BgrToBgra`), `flip`, `rotate`, `resize(Nearest)` | `max_abs_diff` | **`0` (bit-exact)** — pure channel permutation, indexing, or nearest-neighbor selection. |
| `cvt_color(BgrToGray)`, `resize(Bilinear)`, `letterbox`, `warp_affine`, `warp_perspective`, `remap`, `pyr_down`, `pyr_up`, `equalize_hist`, `box_blur` | `max_abs_diff` | **`<= 1` LSB (`uint8`)** — fixed-point NEON/AVX2 integer scaling and rounding differences vs OpenCV's internal `16s`/`32f` paths; `resize` follows pixel-center alignment `((d + 0.5) * src / dst - 0.5)`. |
| `cvt_color(BgrToHsv)` | `max_abs_diff` | **`<= 1` LSB** in `H` (`[0, 179]`), `S`, `V` away from zero-saturation hue singularities (`S == 0`). |
| `blob_from_image` (`F32`, `F16`) | `max_abs_diff` | `F32`: **`<= 1e-5`** (`<= 1 / 255` scale + `1e-6` float); `F16`: **`<= 2e-3`** (IEEE-754 half-precision ULP around `[0, 1]` / normalized ranges). |
| `gaussian_blur` (`Size3`, `Size5`) | Semantic Diff | RustCV uses fixed `3x3` (`[1, 2, 1] / 4`) and `5x5` (`[1, 4, 6, 4, 1] / 16`) binomial integer kernels; compare against explicit binomial reference `f64` kernel (`max_abs_diff <= 1`), not arbitrary floating-point `sigma` in `cv2.GaussianBlur`. |
| `sobel` | Semantic Diff | RustCV `sobel` computes L1 gradient magnitude `min(|Gx| + |Gy|, 255)` as `u8`; parity test compares against `cv2.add(cv2.convertScaleAbs(Sobel_x), cv2.convertScaleAbs(Sobel_y))` (`max_abs_diff <= 1`). |
| `canny` | Semantic Diff | RustCV `canny` uses fixed `5x5` binomial Gaussian, `3x3` L1 Sobel gradient, and `u8` thresholds (`0..=255`); parity test validates edge-localization F1/IoU against OpenCV `cv2.Canny(..., L2gradient=False)` on synthetic geometric shapes and tests exact `f64` reference behavior. |
| `threshold` | Semantic Diff | RustCV uses inclusive `pixel >= thresh` (`ThresholdType::{Binary(u8), Mean, Otsu}`), whereas `cv2.threshold(..., THRESH_BINARY)` uses strict `pixel > thresh`. Parity tests adjust expected boundary mask by `1` for `THRESH_BINARY` (`thresh - 1`) and verify identical Otsu threshold computation. |

### 1.4 Hardware-Free Camera CI (`rustcv-simulation` & Linux `vivid`)

Physical webcams are unavailable on standard CI runners. Camera bindings MUST be tested without physical hardware using two complementary mechanisms:

1. **Cross-Platform `SimulatedCamera` Suite (Linux, macOS, Windows)**:
   - Expose `rustcv.simulation.SimulatedCamera` (backed by `rustcv._core._testing`, compiled when the `simulation` feature is enabled in test/dev builds) wrapping `rustcv_simulation::SimulatedCamera`, alongside `VideoCapture.from_simulated(...)` / `Camera.from_backend(...)`.
   - Test matrix:
     - All `Pattern` variants: `SolidBgr(b, g, r)`, `ColorBars`, `Checkerboard { tile_size }`.
     - All supported synthetic `PixelFormat`s: `Bgr24`, `Rgb24`, `Bgra32`, `Yuyv`, `Nv12`.
     - Trailing row padding (`with_row_padding(8)` / `with_row_padding(64)`) to verify stride-aware decoding without reading padding bytes.
     - Colorimetry propagation (`Bt601/Limited` for `Yuyv`/`Nv12` -> `Srgb/Full` BGR24 output).
     - `with_max_frames(n)` verifying `VideoCapture.read()` returns `(True, mat)` for `n` frames and `(False, ...)` cleanly on `CameraError::EndOfStream`.
     - Validation errors: odd width rejection for `Yuyv`/`Nv12` (`ResolutionNotSupported`), unsupported format rejection (`FormatNotSupported`), and `FrameDecodeLimits` enforcement.
     - `StreamStats` accuracy (`frames_delivered`, `frames_dropped`, `decode_errors`, `last_sequence`, `last_host_arrival_us`) and dual timestamps (`sensor_timestamp_us`, `host_arrival_timestamp_us`, `clock_domain`).
2. **Linux V4L2 Real Kernel Driver CI (`vivid`)**:
   - Mirror `RustCV/.github/workflows/ci.yml`'s `linux-vivid-v4l2` job on Ubuntu runners: load `vivid` (`sudo modprobe vivid n_devs=1 node_types=0x1`), verify `VideoCapture.list_devices()` discovers `/dev/video*` with `bus_info`, open via `open_by_id`, stream real V4L2 `mmap` frames into Python `Mat` / NumPy arrays, exercise `CameraControls` (`auto_exposure`, `exposure_us`, `gain`), `CancelHandle`, and `set_resolution` rollback.

### 1.5 `CancelHandle`, Timeout & GIL-Release Concurrency Tests

1. **Cancellation & Timeout Determinism**:
   - Spawn a background Python thread blocked in `VideoCapture.read()` or `Camera.next_frame()` against a stalled/throttled simulated backend; invoke `cancel_handle.cancel()` from the coordinator thread and assert the reader unblocks within `< 50 ms` raising `CameraCancelledError` (`CameraError::Cancelled`).
   - Verify `CancelHandle.reset()` clears cancellation state before restarting a stream and that cloned simulated cameras maintain isolated cancellation tokens.
   - Verify configured capture `timeout` (`CameraConfig.timeout(...)`) expires cleanly with `TimeoutError` (`CameraError::Timeout`) without deadlocking or leaking frame slots.
   - Verify atomic `set_resolution(9999, 9999)` rollback leaves the active stream opened at its previous resolution and format.
2. **GIL-Release Concurrency Verification**:
   - Verify compute-bound operators (`resize`, `warp_affine`, `canny`, `blob_from_image`, `imencode`, `imdecode`) and blocking capture calls release the CPython GIL (`py.allow_threads`).
   - Test with a `ThreadPoolExecutor(max_workers=4)` running `rustcv` pipelines alongside a Python heartbeat counter thread; assert the heartbeat thread makes uninterrupted progress and multi-threaded throughput scales over single-threaded execution (respecting `ParallelConfig` bounds so Rayon + Python threads do not oversubscribe uncontrollably).

### 1.6 HighGUI Main-Thread Rejection Tests

- `rustcv/src/highgui/mod.rs` enforces single-thread GUI affinity via `GUI_THREAD: OnceLock<ThreadId>` and thread-local `WINDOWS` (`minifb` + macOS AppKit/Cocoa constraint).
- CI MUST test calling `rustcv.highgui.imshow(...)` and `rustcv.highgui.wait_key(...)` (and `rustcv.cv2.imshow` / `rustcv.cv2.waitKey`) from a non-main `threading.Thread` (on headless or mocked display contexts) and assert that it deterministically raises `WindowError` (`RustCvError::Window`) with an explicit main-thread diagnostic message rather than aborting the process or triggering an NSException.

### 1.7 PEP 3118 `memoryview` + NumPy & CPU DLPack v1.0 Interoperability Tests

1. **PEP 3118 `memoryview` & NumPy Roundtrip Suite**:
   - Export `Mat` via `memoryview(mat)` and `np.asarray(mat)` across all 5 `ElementType`s (`U8` -> format `"B"`, `U16` -> `"H"`, `I16` -> `"h"`, `F16` -> `"e"` / `np.float16`, `F32` -> `"f"`), both `Hwc` (`(H, W, C)` or `(H, W)` / `(H, W, 1)`) and `Chw` (`(C, H, W)`), and both packed and padded-stride (`step > row_byte_width`) buffers.
   - Verify `np.shares_memory(mat, arr)` is `True` (zero-copy export), mutating `arr` updates `mat` (when writable), and `mat` pixel storage remains valid if the Python variable referencing `mat` is deleted while a `memoryview` / NumPy view is still alive (refcounted buffer lock).
   - Verify `Mat.from_numpy(arr)` / `Mat.from_buffer(buf)` accepts C-contiguous, row-strided, and `F16` NumPy arrays, rejects unsupported dtypes (`float64`, `int64`, `bool`, `complex128`), unsupported channel counts (`2`, `5`), negative/overlapping strides, and non-2D/3D shapes with explicit `UnsupportedFormatError` / `UnsupportedChannelsError` / `InvalidDimensionsError`.

2. **CPU DLPack v1.0 Interoperability Suite**:
   - **`__dlpack_device__()`**: Assert `mat.__dlpack_device__() == (1, 0)` (`kDLCPU = 1`, `device_id = 0`).
   - **`__dlpack__` Capsule Versioning**:
     - When `max_version=(1, 0)` (or higher) is passed, assert `PyCapsule_GetName` is `"dltensor_versioned"` (`DLManagedTensorVersioned`, `version = {1, 0}`) and flags (`DLPACK_FLAG_BITMASK_READ_ONLY`, etc.) match mutability/copy requests.
     - When `max_version=None` or `< (1, 0)`, assert legacy `"dltensor"` (`DLManagedTensor`) capsule is emitted for older consumers.
     - Assert exporting `__dlpack__()` keeps the original Python `Mat` valid and usable (backed by shared `Arc` / `Py<Mat>` ownership in `manager_ctx`, never invalidating `self`).
     - Assert requesting an unsupported target `dl_device` in `Mat.__dlpack__(dl_device=(2, 0))` raises `BufferError` per the Python Array API / DLPack protocol.
   - **Ecosystem Consumer Roundtrips**:
     - **NumPy (`>= 2.0` / `np.from_dlpack`)**: Verify bit-identical zero-copy view (`np.shares_memory` / pointer equality via `__array_interface__['data'][0]`) across `U8`, `U16`, `I16`, `F16`, `F32` and `Hwc`/`Chw`.
     - **PyTorch (`torch.from_dlpack(mat)` on CPU)**: Verify shape, dtype (`torch.uint8`, `torch.int16`, `torch.float16`, `torch.float32`), strides, `data_ptr()` equality, and downstream `torch.to_dlpack` -> `rustcv.from_dlpack` roundtrip. (Note: PyTorch lacks native `uint16` support in older releases or maps differently; test suite explicitly documents and verifies `U8`, `I16`, `F16`, `F32` + `U16` behavior against the installed PyTorch version.)
     - **ONNX Runtime / JAX**: Verify zero-copy CPU tensor ingestion via `OrtValue.ortvalue_from_numpy` / DLPack or `jax.dlpack.from_dlpack` (CPU backend) produces identical tensor values to `Mat`.
   - **Non-CPU DLPack Rejection**:
     - Construct a synthetic non-CPU `DLManagedTensor` / `DLManagedTensorVersioned` capsule (e.g., `device_type = 2` `kDLCUDA` or `8` `kDLMetal`, or real GPU tensor when CUDA/MPS is present in optional test environments) and assert `rustcv.from_dlpack(ext)` rejects it cleanly with `UnsupportedFormatError` (subclass of `RustCvError` and `ValueError`) and still invokes the capsule deleter if unconsumed or honors DLPack ownership rules without leaking.

---

## 2. PEP 561 Typing & API Contract Quality

`rustcv` targets strict static-typing compliance so IDE autocomplete, `mypy --strict`, and `pyright` validate shapes, dtypes, `dst=` reuse, and `cv2` migration calls prior to runtime.

### 2.1 PEP 561 Stub Architecture

Because `rustcv._core` is a compiled Rust (`PyO3`) extension module, type checkers cannot infer its signatures from Python source alone. The package ships a PEP 561 `py.typed` marker alongside handwritten, CI-verified `.pyi` stubs:

```text
python/rustcv/
├── py.typed                 # Empty PEP 561 marker file packaged in every wheel & sdist
├── __init__.py              # Idiomatic Python facade re-exporting _core + high-level helpers
├── __init__.pyi             # Public native API type contract (Mat, MatPool, BlobConfig, etc.)
├── _core.pyi                # Exact stub contract for compiled PyO3 extension rustcv._core
├── core.py / core.pyi       # Core types, ElementType, TensorLayout, ColorSpace, ParallelConfig
├── imgproc.py / imgproc.pyi # All imgproc functions + dst= overloads + enums
├── imgcodecs.py / imgcodecs.pyi
├── videoio.py / videoio.pyi
├── camera.py / camera.pyi
├── highgui.py / highgui.pyi
├── simulation.py / simulation.pyi
├── dlpack.py / dlpack.pyi
└── cv2.py / cv2.pyi         # OpenCV-compatible shim + explicit stub annotations
```

Key typing design rules:
- **Explicit `dst=` Overloads**: Operators such as `resize`, `cvt_color`, `letterbox`, and `blob_from_image` define `@overload` signatures distinguishing allocating calls (`dst: None = None` returning `Mat` or `tuple[Mat, LetterboxInfo]`) from zero-alloc in-place calls (`dst: Mat` returning `None` or `LetterboxInfo`).
- **PEP 3118 & DLPack Protocol Methods**: `Mat.__buffer__(self, flags: int, /) -> memoryview` (Python `3.12+` `collections.abc.Buffer` compatibility), `Mat.__dlpack__(self, *, stream: int | None = None, max_version: tuple[int, int] | None = None, dl_device: tuple[int, int] | None = None, copy: bool | None = None) -> CapsuleType`, and `Mat.__dlpack_device__(self) -> tuple[int, int]`.
- **`rustcv.cv2` Typing**: `cv2.pyi` accurately types supported `cv2` integer constants (`COLOR_BGR2GRAY`, `INTER_LINEAR`, `IMREAD_COLOR`, `THRESH_OTSU`, etc.), `np.ndarray` / `MatLike` inputs (`NDArray[Any] | Mat`), and marks unsupported legacy APIs with `@deprecated` / clear docstrings noting `NotImplementedError` rather than falsely claiming runtime support.

### 2.2 Static Analysis & Stub-Parity CI Gates

Every PR touching `src/` or `python/` must pass all three typing gates in CI:

1. **`mypy --strict`**:
   - Run `mypy --strict python/rustcv tests/typing` with `warn_unused_ignores = true`, `disallow_any_explicit` on core API surfaces where concrete types exist, and `no_implicit_reexport = true`.
2. **`pyright` (Strict Mode)**:
   - Run `pyright` (`typeCheckingMode = "strict"`) across `python/rustcv` and `tests/typing` to catch Pylance/VS Code stub resolution discrepancies that differ from `mypy` (e.g., overload ordering, `Buffer` protocol inference, `TypeAlias` exports).
3. **Runtime Signature & Docstring Parity Gate**:
   - Run `mypy.stubtest rustcv` (with an explicit, reviewed allowlist only for C-API slot internals) AND a custom `pytest` parity check (`tests/test_stub_parity.py`) that:
     - Parses `.pyi` ASTs and compares every exported symbol name, parameter name, positional/keyword-only marker, and default value against `inspect.signature(...)` on the live compiled `rustcv._core`, `rustcv`, and `rustcv.cv2` modules.
     - Verifies non-empty pure-English docstrings (`__doc__`) exist on all public classes, methods, functions, and enum variants in `rustcv._core` (mirroring RustCV's `#![warn(missing_docs)]` + `RUSTDOCFLAGS="-D warnings"` discipline).
     - Verifies `py.typed` is present inside the built wheel archive (`zipfile` inspection in CI).

---

## 3. Cross-Platform Wheel Packaging & CI/CD

### 3.1 `PyO3` + `maturin` Build Configuration

- **Distribution Name**: `rustcv` (`pyproject.toml` `[project] name = "rustcv"`).
- **Python Support**: `requires-python = ">=3.10"`, targeting CPython `3.10`, `3.11`, `3.12`, and `3.13`.
- **Build Backend**: `maturin` (`[build-system] requires = ["maturin>=1.7,<2.0"]`, `build-backend = "maturin"`), configured with `bindings = "pyo3"`, `module-name = "rustcv._core"`, `python-source = "python"`, and `include = ["python/rustcv/py.typed", "python/rustcv/**/*.pyi", "LICENSE-MIT", "LICENSE-APACHE", "NOTICE"]`.
- **Upstream Rust Dependency Wiring**: Root `Cargo.toml` links `rustcv` (with `camera`, `highgui`, `imgcodecs`, `parallel` features according to the wheel flavor) and `rustcv-camera`, keeping `edition = "2021"` and `rust-version = "1.88"` (matching `RustCV/Cargo.toml`).

### 3.2 `abi3` vs. Per-CPython ABI Trade-Offs for PEP 3118 `Py_buffer`

A critical architectural decision for `rustcv` wheels is **`abi3` (Python Limited API)** versus **per-CPython (`cp310–cp313`) ABI wheels** because `Mat` exports zero-copy PEP 3118 buffers:

| Strategy | PEP 3118 `Py_buffer` / `__buffer__` Support | Wheel Count per Release | Engineering Trade-Off |
| :--- | :--- | :--- | :--- |
| **Per-CPython ABI (`cp310`, `cp311`, `cp312`, `cp313`)** | Full native `Py_buffer` slots (`bf_getbuffer` / `bf_releasebuffer`) on all 4 versions including Python `3.10` | 4× per OS/arch (e.g., 24 wheels across 6 targets) | **Recommended for `v0.1.0`–`v0.x` while Python `3.10` is supported.** Guarantees zero-copy `memoryview(mat)` and `np.asarray(mat)` on CPython `3.10` without unstable workarounds. |
| **`abi3-py311` (`Py_LIMITED_API >= 0x030B0000`)** | Native `Py_buffer` / buffer protocol was added to the Stable ABI only in **Python `3.11`** (`PEP 688` formalized `__buffer__` in Python `3.12`, and CPython `3.11` exposed `Py_buffer` structs in the limited API). | 1 wheel (`cp311-abi3`) per OS/arch + separate `cp310` wheel if 3.10 is kept | Cuts CI build matrix ~4× for `3.11+`, but **cannot** support PEP 3118 `Py_buffer` slots on Python `3.10` under `abi3-py310`. |
| **`abi3-py310` (`Py_LIMITED_API >= 0x030A0000`)** | **Incompatible with native `Py_buffer` slots** in PyO3 without disabling PEP 3118 buffer export or relying on non-standard `__array_interface__` copies/workarounds. | 1 wheel per OS/arch | **Rejected** — violates `rustcv`'s zero-copy PEP 3118 contract on Python `3.10`. |

**Governance Policy**:
- While `requires-python = ">=3.10"` is active, CI builds **per-CPython (`cp310`, `cp311`, `cp312`, `cp313`)** wheels (or `cp310` + `cp311-abi3` hybrid once validated against `PyO3` + `auditwheel`/`delocate`). When Python `3.10` reaches EOL (October 2026) and `requires-python` moves to `>=3.11`, `rustcv` may transition cleanly to `abi3-py311` after passing full `memoryview` + NumPy + DLPack tests across `3.11–3.13`.

### 3.3 Cross-Platform Wheel Matrix & Target Exclusions

| Platform / Wheel Tag | Rust Target Triple | Camera Backend | SIMD Backend | CI Runner / Strategy |
| :--- | :--- | :--- | :--- | :--- |
| **`manylinux_2_28_x86_64`** | `x86_64-unknown-linux-gnu` | `V4l2Backend` (`ioctl` + `mmap`) | `avx2` (runtime/target feature) / `scalar` | `ubuntu-latest` (`maturin-action` manylinux container) |
| **`manylinux_2_28_aarch64`** | `aarch64-unknown-linux-gnu` | `V4l2Backend` | `neon` | Native `ubuntu-24.04-arm` or `cross`/QEMU container |
| **`musllinux_1_2_x86_64`** | `x86_64-unknown-linux-musl` | `V4l2Backend` | `avx2` / `scalar` | `maturin-action` musllinux container |
| **`musllinux_1_2_aarch64`** | `aarch64-unknown-linux-musl` | `V4l2Backend` | `neon` | `maturin-action` musllinux aarch64 |
| **`macosx_11_0_arm64`** | `aarch64-apple-darwin` | `AvfBackend` (`bridge.m` + `vImage`) | `neon` | `macos-latest` (Apple Silicon) |
| **`macosx_10_15_x86_64`** | `x86_64-apple-darwin` | `AvfBackend` | `avx2` / `scalar` | `macos-13` / cross-compile on `macos-latest` |
| **`win_amd64`** | `x86_64-pc-windows-msvc` | `MsmfBackend` (COM MTA) | `avx2` / `scalar` | `windows-latest` |
| **Source Distribution (`sdist`)** | N/A | Platform-conditional | Platform-conditional | `maturin sdist` (verified buildable from `sdist` in clean venv) |

Explicit exclusions & architecture notes:
- **`wasm32-unknown-unknown` / Pyodide**: Excluded from standard PyPI native wheels; WebAssembly (`+simd128`) remains owned by upstream `RustCV` (`website/wasm`). Any future Pyodide wheel target must be an explicit post-`v0.1.0` opt-in artifact with `camera` and `highgui` disabled.
- **Headless Linux Container Import Gate (`v0.1.0+`)**: Because `v0.1.0` bundles both `camera` (pure V4L2 `ioctl`) and `highgui` (`minifb`), CI MUST verify that `python -c "import rustcv"` succeeds inside a minimal headless Linux container with zero X11/Wayland packages installed (`minifb` display libs loaded lazily via `dlopen`, raising `WindowError` only if `imshow` is invoked without a display).
- **`riscv64gc-unknown-linux-gnu`**: Verified in upstream `RustCV` CI (`qemu-riscv64`), not published to PyPI until PyPI/`manylinux` RISC-V wheel tags standardize.
- **Wheel Repair & Smoke Verification**: Every wheel MUST pass `auditwheel repair` (Linux), `delocate-wheel` (macOS), or `delvewheel` (Windows), followed by an isolated `uv run --no-project --with <wheel> python` smoke test importing `rustcv`, `rustcv.cv2`, running `simd_backend()`, `blob_from_image`, and `SimulatedCamera` / headless checks in a clean environment without Rust installed.

### 3.4 Optional Features (`turbojpeg`, `ttf-font`) & Bundled Asset Policy

1. **`turbojpeg` Packaging Consideration**:
   - Upstream `rustcv/Cargo.toml` defines `turbojpeg = ["camera", "rustcv-camera/turbojpeg"]` (`turbojpeg 1.4`), which requires `cmake` and `nasm` at build time to compile `libjpeg-turbo` statically (or links a system shared library).
   - **Default PyPI Wheel Policy**: Keep `turbojpeg` **disabled by default** in standard `sdist` builds (using pure-Rust `jpeg-decoder 0.3` with Annex K DHT repair, requiring zero `cmake`/`nasm` on user machines), and evaluate enabling static `turbojpeg` only in pre-built binary wheel pipelines where `nasm` + `cmake` are deterministic inside `manylinux`/`macos`/`windows` builders (with explicit `deny.toml` license clearance for `libjpeg-turbo`'s BSD/Zlib-compatible licenses).
2. **`ttf-font` & Zero Bundled Binary Assets Gate**:
   - Upstream `RustCV` explicitly deleted its 8.2 MB `font.ttf` asset in `v0.3.0` and enforces a CI check forbidding `.ttf`, `.otf`, `.png`, `.jpg`, `.onnx`, `.wasm`, `.so`, `.dll`, etc. inside the packaged source tarball.
   - `rustcv-python` adopts the identical gate: **zero bundled font or media binary assets** inside `sdist` or wheels (`put_text` uses the built-in 5×7 ASCII bitmap font by default; `ttf-font` (`ab_glyph 0.2`) exposes `Font.from_file` / `Font.from_bytes` without shipping any `.ttf` file).
3. **`highgui` / `minifb` Dependencies on Linux**:
   - `minifb 0.28` dynamically interacts with X11/Wayland (`libxkbcommon`, `libX11`) when windows are opened. Headless server users must not fail `import rustcv` due to missing display libraries; wheels and CI must test `import rustcv` and `blob_from_image` inside a minimal container lacking X11/Wayland (`DISPLAY` unset, no `libX11` runtime).

### 3.5 Supply-Chain Security, `cargo-deny`, SBOM & PyPI Trusted Publishing (OIDC)

1. **`cargo-deny` & `pip-audit` Gates**:
   - Maintain a repository `deny.toml` matching `RustCV/deny.toml`:
     - `[advisories]`: `yanked = "warn"`, `unmaintained = "workspace"`, RustSec DB audit.
     - `[licenses]`: `allow = ["MIT", "Apache-2.0", "Apache-2.0 WITH LLVM-exception", "BSD-2-Clause", "BSD-3-Clause", "ISC", "Zlib", "Unicode-3.0", "Unlicense", "0BSD"]`, `confidence-threshold = 0.8`.
     - `[bans]`: `wildcards = "deny"`, `multiple-versions = "warn"`.
     - `[sources]`: `unknown-registry = "deny"`, `unknown-git = "deny"`, `allow-registry = ["https://github.com/rust-lang/crates.io-index"]`.
   - Run `cargo deny check advisories licenses bans sources` and Python `pip-audit` on lockfiles/dev environments on every CI run.
2. **CycloneDX / SPDX SBOM & Provenance**:
   - Generate a **CycloneDX** (`cyclonedx-bom` / `cargo-cyclonedx` + Python `cyclonedx-py`) and/or **SPDX** Software Bill of Materials attached to every release artifact, alongside GitHub Artifact Attestations (`actions/attest-build-provenance`).
3. **PyPI Trusted Publishing (OIDC) — Zero Long-Lived Tokens**:
   - PyPI publishing MUST use **Trusted Publishing (OpenID Connect / OIDC)** via `pypa/gh-action-pypi-publish@release/v1` with `id-token: write` permission inside a protected GitHub Actions environment (`pypi` / `testpypi`) requiring manual maintainer approval.
   - **Never** store long-lived PyPI API tokens (`PYPI_API_TOKEN`) in repository secrets or local developer `.pypirc` files for automated releases.

---

## 4. Reproducible Python + Rust Benchmarking Protocol

`rustcv-python` benchmarks MUST separate native compute from Python FFI boundary overhead and measure end-to-end AI/CV workflows rather than isolated micro-benchmarks alone.

### 4.1 End-to-End Python Steady-State Harness

Extending `RustCV/tools/bench-opencv/run_compare.py`, the `rustcv-python` benchmark harness (`bench/run_python_compare.py`) evaluates **three tracks** on bit-identical deterministic BGR/Gray frames (`make_pattern_bgr`), reporting median, mean, min, p95, and FPS over `iters = 100` timed iterations after `warmup = 20` iterations:

1. **Track 1 — Native C++ OpenCV (`clang++ -O3`) vs. Native `rustcv` (Baseline Engine Ceiling)**:
   - Reuses `tools/bench-opencv/cpp/bench_opencv.cpp` and `tools/bench-opencv/rustcv-runner` verbatim to anchor pure-engine throughput.
2. **Track 2 — Python `cv2` + `NumPy` (Industry Baseline)**:
   - Reuses `tools/bench-opencv/python/bench_cv2.py` with pre-allocated `dst` NumPy arrays (except `cv2.dnn.blobFromImage`, whose Python binding allocates per call) and measures empty CPython->`cv2` call-boundary overhead (`1×1 BGR -> Gray`).
3. **Track 3 — `rustcv` Python (`rustcv._core` + `rustcv.cv2`)**:
   - **Steady-State `dst=` & `MatPool`**: Pre-allocated `Mat` / `PooledMat` (`0` allocations verified by `tracemalloc`).
   - **Allocating vs. `dst=` Overhead**: Measures allocating API (`rustcv.imgproc.resize(src, ...)`) vs `dst=` (`rustcv.imgproc.resize(src, ..., dst=dst)`) to quantify per-frame buffer allocation impact.
   - **FFI Call-Boundary Overhead**: Measures `1×1` `cvt_color` / `resize` median latency in `rustcv._core` vs `cv2` (`~0.333 µs/call` measured on Apple M4 for `cv2`), targeting `< 1.0 µs` PyO3 boundary overhead.
   - **GIL-Release Multi-Thread Scaling**: Benchmarks `N` Python worker threads (`1`, `2`, `4`, `8`) running concurrent pipelines with scoped `ParallelConfig` / `ParallelPool` to verify absence of GIL serialization and Rayon oversubscription.
   - **Zero-Copy Tensor Handoff**: Measures end-to-end `Camera/Simulated Frame -> blob_from_image_into -> __dlpack__() -> torch.from_dlpack` (and `memoryview` -> `np.asarray`) vs `cv2 + NumPy + torch.from_numpy`.

### 4.2 Verified Apple M4 NEON Baseline vs. Pending Linux `x86_64` AVX2 24T Workflow

All cited benchmark figures MUST strictly distinguish **verified on-disk measurements** from **pending measurements**:

#### Verified Baseline — Apple M4 NEON (`aarch64-apple-darwin`, macOS 26.5.2, 10 Logical CPUs)

Measured in `RustCV/docs/BENCHMARKS.md` and `RustCV/tools/bench-opencv/results/darwin-arm64.{md,json}` (`rustc 1.100.1`, `simd_backend() == "neon"`, OpenCV `5.1.0`, Python `cv2 5.1.0` + `NumPy 2.5.5`, `100` timed iterations after `20` warmups, `0` steady-state heap allocations):

- **Criterion `imgproc` (`v0.3.0` Scalar -> `v0.5.0` NEON 1T -> `v0.5.0` NEON + `parallel`)**:
  - `cvt_color_into(BgrToGray)`: `640×480` `14.3 µs` -> `13.7 µs` (1T); `1280×720` `41.1 µs` -> `34.4 µs` (MT, `1.19×`).
  - `cvt_color_into(BgrToHsv)`: `640×480` `305.4 µs` -> `179.2 µs` (MT, `1.70×`); `1280×720` `916.2 µs` -> `334.9 µs` (MT, `2.74×`).
  - `resize_into(Bilinear -> 640×640)`: `640×480` `870.1 µs` -> `410.3 µs` (1T) -> `192.1 µs` (MT, `4.53×`); `1280×720` `883.6 µs` -> `568.4 µs` (1T) -> `228.4 µs` (MT, `3.87×`).
  - `warp_affine_into(25° Bilinear)`: `640×480` `1.31 ms` -> `429.1 µs` (MT, `3.05×`); `1280×720` `3.88 ms` -> `1.07 ms` (MT, `3.61×`).
  - `sobel_into(3×3 Gray)`: `640×480` `88.1 µs` -> `44.6 µs` (1T) -> `33.7 µs` (MT, `2.61×`); `1280×720` `265.0 µs` -> `129.6 µs` (1T) -> `63.1 µs` (MT, `4.20×`).
  - `blob_from_image_into(YOLOv8 CHW)`: `640×480` F32 `128.9 µs` (MT) / F16 `125.5 µs` (MT); `1280×720` F32 `326.0 µs` (MT) / F16 `319.3 µs` (MT).
- **Head-to-Head vs. OpenCV `5.1.0` (`tools/bench-opencv`, 10T)**:
  - **Track 1 (C++ OpenCV `5.1.0` vs. RustCV)**: RustCV leads on `sobel` `640×480` (`27.0 µs` vs `179.8 µs`, **6.65× faster**) and `1280×720` (`55.6 µs` vs `470.4 µs`, **8.46× faster**), `YOLOv8 F16` `640×480` (`82.9 µs` vs `401.4 µs`, **4.84× faster**) and `1280×720` (`253.1 µs` vs `399.0 µs`, **1.58× faster**), `YOLOv8 F32` `640×480` (`95.0 µs` vs `296.5 µs`, **3.12× faster**) and `1280×720` (`262.3 µs` vs `347.3 µs`, **1.32× faster**), `dnn::blobFromImage` `640×480` (**2.23× faster**) and `1280×720` (**1.87× faster**), and `equalize_hist` `640×480` (**1.52× faster**). OpenCV C++ leads on `resize`, `warp_affine`, and `pyr_down`.
  - **Track 2 (Python `cv2 5.1.0` + `NumPy 2.5.5` vs. Native RustCV, CPython boundary `~0.333 µs/call`)**: RustCV `10T` outperforms Python `cv2 + NumPy` on `YOLOv8 F16` `640×480` (**5.69×**, `82.9 µs` vs `471.6 µs`) and `1280×720` (**2.04×**, `253.1 µs` vs `515.8 µs`), `YOLOv8 F32` `640×480` (**4.32×**, `95.0 µs` vs `410.2 µs`) and `1280×720` (**1.70×**, `262.3 µs` vs `445.6 µs`), `sobel` `1280×720` (**8.25×**, `55.6 µs` vs `458.3 µs`), and `cvt_color` BGR→Gray `1280×720` (**1.53×**, `38.4 µs` vs `58.8 µs`).

#### Linux `x86_64` AVX2 (24T) — **Pending Measurement**

- **Hardware QA Context (Verified in `RustCV/docs/test-reports/v0.4.0/linux-x86_64.md`)**: Ubuntu 22.04.5 LTS (Intel Core Ultra 9 275HX, 24 logical CPUs) passed all 20 V4L2/QA checks (`1280×720` MJPG `28.56 fps`, `0` frame drops, `p99 = 36.53 ms`, `12 ms` USB hot-unplug detection).
- **Compute Benchmark Status (`imgproc` AVX2 1T/24T & OpenCV Comparison)**: **Pending Measurement**. No `tools/bench-opencv/results/linux-x86_64.{md,json}` file exists yet in `RustCV`, and `rustcv-python` Track 3 benchmarks have not yet been executed on Linux `x86_64`. **Never fabricate, extrapolate, or back-fill Linux `x86_64` AVX2 numbers.** Once executed on the target Linux `x86_64` host, results must be recorded verbatim with full CPU/OS/compiler/OpenCV/Python fingerprints using:

```bash
# 1. Upstream native Criterion & dual-track OpenCV comparison on Linux x86_64 (AVX2, 1T & 24T)
cargo bench -p rustcv --features parallel --bench imgproc -- --warm-up-time 0.5 --measurement-time 1.0 --sample-size 20
python3 ../RustCV/tools/bench-opencv/run_compare.py --iters 100 --warmup 20

# 2. rustcv-python Track 3 (PyO3 + maturin release wheel) end-to-end Python comparison
maturin build --release
python3 bench/run_python_compare.py --iters 100 --warmup 20 --threads 1,auto
```

---

## 5. Documentation, Security, Git & Release Governance

### 5.1 Documentation & Attribution Standards

- **Pure English Prose**: Every file under `docs/`, `README.md`, `CHANGELOG.md`, `SECURITY.md`, Python docstrings, and `.pyi` stub comments MUST be authored strictly in pure English.
- **Dual-License & Copyright Attribution**: All repositories, crates, Python package metadata (`pyproject.toml`), `LICENSE-MIT`, `LICENSE-APACHE`, `NOTICE`, and documentation headers MUST reflect **`MIT OR Apache-2.0`** with author/copyright attribution **`Leon Li`** (`https://liyang.me`).
- **Source-Verified Documentation Rule**: Every cited Rust symbol, feature flag, error variant, and benchmark number in documentation must match the actual codebase on disk; unmeasured platforms or unimplemented OpenCV APIs must be labeled explicitly as pending or `NotImplementedError`.

### 5.2 Security & Vulnerability Disclosure Alignment (`SECURITY.md`)

`rustcv-python` mirrors [`RustCV/SECURITY.md`](https://github.com/RustCV/RustCV/blob/main/SECURITY.md) verbatim in policy and SLA:
- **Private Reporting Channels**: Never report security vulnerabilities via public GitHub issues, discussions, or PRs. Report privately via **GitHub Security Advisories** or email (`leon@leonrust.com`).
- **Response SLA**:
  - **72 hours**: Initial acknowledgement.
  - **7 days**: Triage, reproduction verification, and remediation plan.
  - **90 days**: Coordinated fix, patched PyPI/crate release, and public security advisory / CVE disclosure.
- **Python-Specific Scope**: In addition to `rustcv-camera` FFI, `Mat` bounds/overflow safety, and `ImageDecodeLimits` / `FrameDecodeLimits` decompression-bomb protections, security scope explicitly covers:
  - PEP 3118 `Py_buffer` lifetime, stride overflow, and mutable aliasing invariants.
  - DLPack `DLManagedTensor` / `DLManagedTensorVersioned` capsule name verification, deleter safety, and rejection of untrusted/non-CPU device pointers.
  - GIL release soundness (`py.allow_threads` ensuring no Python object mutation occurs without the GIL).

### 5.3 Git Commit Discipline (Conventional Commits 1.0.0 & `git-cliff`)

All commits in `rustcv-python` MUST follow strict **Conventional Commits 1.0.0** and atomic commit hygiene, compatible with `git-cliff` (`cliff.toml`):

1. **Minimal, Atomic, Fine-Grained Commits**:
   - Each commit represents the smallest cohesive functional unit: one module, one feature, one bug fix, one test suite, one CI workflow change, or one documentation update.
   - Never bundle unrelated modules, mixed `feat` + `fix` changes, or entire release milestones into a single large commit.
2. **Required Format**:
   - `<type>(<scope>): <concise imperative lowercase description>` (pure English).
   - **Allowed `<type>` values**: `feat`, `fix`, `perf`, `refactor`, `test`, `docs`, `style`, `ci`, `build`, `chore`, `release`.
   - **Required `<scope>` values**: MUST identify a concrete crate, module, or subsystem — e.g., `core`, `imgproc`, `imgcodecs`, `videoio`, `camera`, `highgui`, `dlpack`, `cv2`, `stubs`, `ci`, `packaging`, `bench`, `docs`, `security`.
   - **Forbidden Version Scopes on Non-Release Commits**: **NEVER** use a version number (e.g., `feat(v0.1.0): ...` or `chore(v0.2.0): ...`) as `<scope>`. Version scopes are strictly reserved for dedicated `release(vX.Y.Z)` commits.
3. **Strict Separation of Concerns & `git-cliff` Mapping**:
   - Keep `feat(...)`, `fix(...)`, `perf(...)`, `test(...)`, `docs(...)`, and `ci(...)` commits cleanly separated so `git-cliff` (`cliff.toml` parsers) classifies changelog sections accurately without manual cleanup.

### 5.4 User-Only Release Authority (Mandatory)

- **ONLY the repository owner / user decides when to cut a release.**
- Automated agents, bots, and contributors MUST **NEVER** autonomously:
  - Create a `release(vX.Y.Z)` commit;
  - Create or push a `vX.Y.Z` Git tag;
  - Run `maturin publish`, `twine upload`, or `cargo publish`;
  - Trigger a GitHub Release or PyPI Trusted Publishing deployment without explicit user authorization for that exact version.
- Pre-release preparation work (version bumps, `CHANGELOG.md` updates, CI verification, wheel dry-runs) must use non-release commit types such as `chore(packaging)` or `docs(changelog)` until explicit user release approval is given.
