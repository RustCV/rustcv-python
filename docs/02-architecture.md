# `rustcv-python` Dual-Layer Architecture Specification

**Project**: `rustcv-python` (PyPI distribution: `rustcv`)
**Upstream Core**: [`RustCV`](https://github.com/RustCV/RustCV) (`Cargo.toml` version `0.5.0` on `main`, prepared for final cross-platform QA prior to `v0.5.0` tag and crates.io publication)
**Author**: Leon Li ([https://liyang.me](https://liyang.me))
**License**: `MIT OR Apache-2.0`

**Suite Navigation**: [Suite Index](./README.md) · [Product Strategy](./01-product-strategy.md) · **Architecture** · [API Inventory & Parity](./03-api-inventory-and-parity.md) · [OpenCV Gaps & Platform Matrix](./04-opencv-gaps-and-platform-matrix.md) · [Roadmap](./05-roadmap.md) · [Engineering Governance](./06-engineering-governance.md)

---

## 1. System Topology & Zero-Duplication Design

`rustcv-python` exposes two distinct Python API surfaces—an idiomatic, strongly typed native **`rustcv`** API and a thin OpenCV-compatible **`rustcv.cv2`** migration shim—over a **single** compiled Rust extension module (`rustcv._core`) built with **PyO3** and **maturin**.

```mermaid
flowchart TB
    subgraph PyUser["Python Application Layer"]
        APP_NATIVE["Idiomatic Native Callers\n(import rustcv)"]
        APP_CV2["OpenCV Migration Callers\n(from rustcv import cv2)"]
    end

    subgraph PyLayer["Pure-Python & Typed Stub Layer (PEP 561)"]
        SHIM["rustcv.cv2 (cv2.py + cv2.pyi)\nFlag/tuple translation & NotImplementedError"]
        PY_API["rustcv (core, imgproc, imgcodecs, videoio, camera, highgui, dlpack)\nContext managers, Pythonic kwargs, buffer/DLPack helpers"]
    end

    subgraph NativeExt["Single Compiled cdylib: rustcv._core (PyO3 + maturin)"]
        PYO3_MAT["PyMat / PyMatPool / PyScratchBuf\nPEP 3118 Py_buffer + CPU DLPack v1.0"]
        PYO3_OPS["GIL-Released imgproc / imgcodecs / blob\n& CancelHandle-aware Capture Bridges"]
        PYO3_GUI["Main-Thread-Affined HighGUI Bridge"]
    end

    subgraph RustCore["Upstream Pure-Rust Workspace (RustCV)"]
        RUSTCV["rustcv (0.5.0 on main, pre-publish QA freeze)\nMat, AlignedBuf, MatPool, SIMD, ParallelPool, DLPack, imgproc, imgcodecs, highgui, videoio"]
        CAM["rustcv-camera\nCamera, CameraConfig, CameraControls, FrameSlot, CancelHandle, V4L2 / AVF / MSMF"]
        SIM["rustcv-simulation (optional 'simulation' feature / dev)\nSimulatedCamera (CameraBackend)"]
    end

    APP_CV2 --> SHIM
    APP_NATIVE --> PY_API
    SHIM -->|"routes 100% compute (zero duplicate Rust wrappers)"| PYO3_OPS
    SHIM --> PYO3_MAT
    SHIM --> PYO3_GUI
    PY_API --> NativeExt

    PYO3_MAT --> RUSTCV
    PYO3_OPS --> RUSTCV
    PYO3_OPS --> CAM
    PYO3_GUI --> RUSTCV
    RUSTCV -->|"feature: camera"| CAM
    CAM -.->|"test / simulation feature"| SIM
```

### 1.1 Architectural Invariants

1. **Single Native Binary (`rustcv._core`)**:
   All Rust-to-Python FFI bindings live inside one `cdylib` extension (`rustcv._core`). There is no second compiled extension for `cv2`; doing so would duplicate `Mat` wrappers, split `MatPool`/`ParallelPool` global state, double wheel binary size, and break object identity between `rustcv` and `rustcv.cv2`.
2. **Zero-Copy Compatibility Between Layers**:
   `rustcv.cv2` functions accept and return either `numpy.ndarray` (matching `cv2` conventions) or `rustcv.Mat` where interop applies, routing every compute kernel directly into `rustcv._core` with zero intermediate pure-Python pixel loops.
3. **Thin Pure-Python `rustcv.cv2` Shim**:
   `rustcv/cv2.py` performs only lightweight argument normalization:
   - Translating integer flags (`cv2.COLOR_BGR2GRAY`, `cv2.INTER_LINEAR`, `cv2.IMREAD_COLOR`, `cv2.THRESH_OTSU`) into `rustcv._core` enums (`ColorConversionCode`, `Interpolation`, `ImreadMode`, `ThresholdType`);
   - Unpacking OpenCV `(width, height)` size tuples and `(b, g, r)` color tuples into RustCV scalar/argument forms (`Point`, `Rect`, `Scalar`);
   - Wrapping `cv2.VideoCapture` conventions (`cap.read()` returning `(bool, numpy.ndarray)` rather than `(bool, Mat)` or `cap.read(dst)` returning `bool`);
   - Raising explicit `NotImplementedError` with structured migration guidance for unimplemented legacy OpenCV modules (`cv2.dnn`, `cv2.calib3d`, `cv2.VideoWriter`, `cv2.createTrackbar`, etc.; see [./04-opencv-gaps-and-platform-matrix.md](./04-opencv-gaps-and-platform-matrix.md)).

### 1.2 Repository & Distribution Layout

```text
rustcv-python/
├── Cargo.toml                  # Rust PyO3 cdylib crate (`rustcv-py` -> module `rustcv._core`)
├── pyproject.toml              # maturin build backend, requires-python = ">=3.10", MIT OR Apache-2.0
├── src/                        # Rust PyO3 binding implementation (`rustcv._core`)
│   ├── lib.rs                  # #[pymodule] _core registration & submodule hierarchy
│   ├── error.rs                # RustCvError / CameraError -> Python exception mapping
│   ├── mat.rs                  # PyMat, PEP 3118 Py_buffer, CPU DLPack v1.0 capsules
│   ├── pool.rs                 # PyMatPool, PyPooledMat, PyScratchBuf
│   ├── parallel.rs             # PyParallelConfig, PyParallelPool, global config accessors
│   ├── imgproc.rs              # GIL-released imgproc + fused blob_from_image* bindings
│   ├── imgcodecs.rs            # GIL-released imread/imwrite/imdecode/imencode + limits
│   ├── camera.rs               # VideoCapture, Camera, CameraConfig, CameraControls, CancelHandle
│   ├── highgui.rs              # Main-thread-affined imshow/wait_key/destroy_*
│   └── sim.rs                  # #[cfg(feature = "simulation")] SimulatedCamera exposure
└── python/
    └── rustcv/
        ├── py.typed            # PEP 561 typed package marker
        ├── __init__.py         # Idiomatic public exports + version metadata
        ├── __init__.pyi        # Top-level PEP 561 stubs
        ├── _core.pyi           # Handwritten, CI-checked stubs for native rustcv._core
        ├── core.py             # Mat, MatPool, Aligned/Layout/Color enums
        ├── core.pyi            # Stubs for rustcv.core
        ├── dlpack.py           # CPU DLPack v1.0 helpers (from_dlpack, capsule wrappers)
        ├── dlpack.pyi          # Stubs for rustcv.dlpack
        ├── imgproc.py          # Idiomatic wrappers & dst= / *_into helpers
        ├── imgproc.pyi         # Stubs for rustcv.imgproc
        ├── imgcodecs.py        # Typed image codec helpers & ImageDecodeLimits
        ├── imgcodecs.pyi       # Stubs for rustcv.imgcodecs
        ├── videoio.py          # VideoCapture + CameraConfig + CameraControls
        ├── videoio.pyi         # Stubs for rustcv.videoio
        ├── camera.py           # Camera, Frame, OwnedFrame, DeviceInfo, StreamStats
        ├── camera.pyi          # Stubs for rustcv.camera
        ├── highgui.py          # Main-thread GUI helpers & key constants
        ├── highgui.pyi         # Stubs for rustcv.highgui
        ├── simulation.py       # SimulatedCamera wrapper backed by rustcv._core._testing
        ├── simulation.pyi      # Stubs for rustcv.simulation
        ├── cv2.py              # Thin pure-Python OpenCV compatibility shim
        └── cv2.pyi             # Typed stubs for rustcv.cv2
```

---

## 2. Build, Cargo Dependency Wiring & CPython ABI Strategy

### 2.1 Upstream Cargo Dependency Wiring

`rustcv-python`'s root `Cargo.toml` wires directly into the upstream `RustCV` crates using path or pinned git/crates.io dependencies matching the upstream workspace (`edition = "2021"`, `rust-version = "1.88"`, `license = "MIT OR Apache-2.0"`):

```toml
[lib]
name = "_core"
crate-type = ["cdylib"]

[features]
default = ["camera", "highgui", "imgcodecs", "parallel"]
camera = ["rustcv/camera", "dep:rustcv-camera"]
highgui = ["rustcv/highgui"]
imgcodecs = ["rustcv/imgcodecs"]
parallel = ["rustcv/parallel"]
ttf-font = ["rustcv/ttf-font"]
turbojpeg = ["camera", "rustcv/turbojpeg"]
tracing = ["camera", "rustcv/tracing"]
simulation = ["camera", "dep:rustcv-simulation"]

[dependencies]
pyo3 = { version = "0.24", features = ["extension-module"] }
rustcv = { path = "../RustCV/rustcv", default-features = false }
rustcv-camera = { path = "../RustCV/rustcv-camera", optional = true }
rustcv-simulation = { path = "../RustCV/rustcv-simulation", optional = true }
```

**Wiring Design Choices**:
- **`default-features = false` on `rustcv` + Explicit Feature Forwarding**: Allows headless server wheels (or minimal edge builds) to toggle `highgui` or `camera` cleanly while enabling `parallel` (Rayon) by default in standard PyPI wheels.
- **Zero Duplicate `ndarray` Runtime Dependency in `_core`**: Python consumers already interoperate via PEP 3118 `Py_buffer` (NumPy) and DLPack v1.0 (PyTorch/ONNX Runtime/JAX) directly over `Mat::data`, `Mat::step`, `TensorLayout`, and `rustcv::core::dlpack`, avoiding unnecessary `ndarray` marshaling in the Python extension.
- **`rustcv-simulation` Isolation**: `rustcv-simulation` declares `publish = false` upstream in `RustCV/rustcv-simulation/Cargo.toml` and is intended for hardware-free testing and CI. In `rustcv-python`, `simulation` is an opt-in Cargo feature enabled in `pytest` CI builds (and excluded or cleanly separated from stripped release binaries if `crates.io` publication of Rust sources is ever desired, though PyPI binary wheels link it statically only when `simulation` is enabled).
- **WASM Exclusion**: PyPI wheels target native desktop/server Python platforms (`linux` x86_64/aarch64, `macos` arm64/x86_64, `windows` amd64). `wasm32-unknown-unknown` is **excluded** from `rustcv-python` wheel builds because `rustcv-camera`, `highgui` (`minifb`), and `parallel` (`rayon`) are gated on `#[cfg(not(target_arch = "wasm32"))]` upstream (browser WASM runs directly on `rustcv` in Rust/JS).

### 2.2 `abi3-py311` vs. Per-Version `cp310`–`cp313` Wheels Analysis

`rustcv-python` targets `requires-python = ">=3.10"` (CPython `3.10`, `3.11`, `3.12`, `3.13`). Choosing between CPython's Limited ABI (`abi3`) and per-CPython-version wheels hinges directly on **PEP 3118 Buffer Protocol (`Py_buffer` / `bf_getbuffer` / `bf_releasebuffer`)** support in the CPython C API:

| Strategy | Wheel Count per OS/Arch | PEP 3118 (`__buffer__` / `Py_buffer`) Support | Python `3.10` Support | Analysis & Trade-Off |
| :--- | :---: | :--- | :--- | :--- |
| **`abi3-py310`** (`pyo3/abi3-py310`) | 1 wheel | **Broken / Unavailable** | Yes | CPython did **not** expose `PyBufferProcs` (`Py_bf_getbuffer`, `Py_bf_releasebuffer`) or `PyBuffer_FillInfo` in the Stable ABI until Python 3.11 (`Py_LIMITED_API >= 0x030B0000`). PyO3 rejects `#[pymethods] fn __buffer__` under `abi3-py310`. Implementing `np.asarray(mat)` without PEP 3118 would force copying pixel buffers or relying on `__array_interface__` (which lacks deterministic release hooks for pinning `Mat`). |
| **`abi3-py311`** (`pyo3/abi3-py311`) | 1 wheel (`3.11–3.13+`) | Full native `Py_buffer` slots | **No** (drops 3.10) | Clean single-wheel distribution for Python `3.11+` (including `3.12`, `3.13`, and future `3.14` non-free-threaded builds), but violates the `Python 3.10–3.13` requirement unless `3.10` is built separately. |
| **Per-Version `cp310`–`cp313` Wheels** (Recommended for `v0.1.x`) | 4 wheels (`cp310`, `cp311`, `cp312`, `cp313`) | Full native `Py_buffer` slots on **all** versions | Yes (`3.10–3.13`) | Every supported Python version receives full zero-copy PEP 3118 `__buffer__` / `__releasebuffer__`, faster non-ABI3 inline CPython macros, and clean readiness for future CPython `3.13t` (free-threaded) builds—which are incompatible with `abi3` anyway. |
| **Hybrid (`cp310` + `abi3-py311`)** | 2 wheels (`cp310` + `cp311-abi3`) | Full native `Py_buffer` slots on all versions | Yes | Cuts matrix wheel count in half (`cp310` handles 3.10; `cp311-abi3` covers `3.11`–`3.13`), at the cost of dual Cargo feature configurations in `maturin` CI. |

**Architectural Decision**:
`rustcv-python` builds **per-version CPython wheels (`cp310`, `cp311`, `cp312`, `cp313`)** in CI via `maturin` (`abi3` disabled by default in `Cargo.toml`). This guarantees identical, full-speed PEP 3118 `Py_buffer` behavior across Python `3.10`–`3.13` with a single uniform `Cargo.toml` configuration and preserves forward compatibility with free-threaded CPython (`3.13t+`). Once Python 3.10 reaches end-of-life (October 2026), `abi3-py311` can be evaluated purely as a CI-artifact optimization if free-threaded builds remain separate.

---

## 3. `Mat` Memory Model, Alignment & Steady-State Zero-Allocation Reuse

### 3.1 Core `Mat` Representation & Metadata

Every Python `rustcv.Mat` wraps an owned `rustcv::Mat` whose verified Rust layout (`rustcv/src/core/mat.rs`) is:

- **`data: Vec<u8>`**: Contiguous backing storage owned in Rust.
- **`rows: i32`**, **`cols: i32`**: Raster dimensions (checked non-negative; overflow-guarded against `isize::MAX`).
- **`step: usize`**: Byte distance between consecutive rows (`step >= row_byte_width()`). Trailing padding bytes (`step - row_byte_width()`) may exist in hardware capture buffers or aligned matrices and must never be treated as pixel data.
- **`channels: u8`**: `1`, `3`, or `4` (`0` when empty).
- **`elem_type: ElementType`** (`#[non_exhaustive]`):
  - `ElementType::U8` (1 byte, default)
  - `ElementType::U16` (2 bytes)
  - `ElementType::I16` (2 bytes)
  - `ElementType::F16` (2 bytes — pure-Rust IEEE-754 binary16 `F16(u16)` with exact integer RNTE conversion in `rustcv/src/core/f16.rs`)
  - `ElementType::F32` (4 bytes)
- **`layout: TensorLayout`** (`#[non_exhaustive]`):
  - `TensorLayout::Hwc` (default): interleaved `[H, W, C]`, row `r` at `r * step`, `row_byte_width() == cols * channels * elem_type.byte_size()`.
  - `TensorLayout::Chw`: planar `[C, H, W]`, plane `c` at `c * rows * step`, row `r` at `c * rows * step + r * step`, `row_byte_width() == cols * elem_type.byte_size()`.
- **`color_space: ColorSpace`** (`#[non_exhaustive]`): `Srgb` (default), `Bt601`, `Bt709`, `Bt2020`.
- **`color_range: ColorRange`**: `Full` (default), `Limited`.

### 3.2 Alignment Contracts (`AlignedBuf`, `SIMD_ALIGN`, `PAGE_ALIGN`)

Upstream `rustcv` separates **row-stride alignment** from **base-pointer alignment**:
1. **`Mat::try_new_aligned` / `Mat::ensure_size_aligned`**: Rounds `step` up to a power-of-two `row_align` (e.g., `SIMD_ALIGN = 64`), ensuring scanlines align relative to row 0. Because `Mat.data` is a `Vec<u8>`, its base pointer is only guaranteed 1-byte aligned by Rust's allocator unless allocated with explicit padding/alignment; `DlPackView` and `ndarray_interop` explicitly check `(mat.data.as_ptr() as usize).is_multiple_of(elem_size)` and `mat.step.is_multiple_of(elem_size)`.
2. **`AlignedBuf`** (`rustcv/src/core/aligned.rs`): Provides strict power-of-two **base-pointer alignment** via `std::alloc::{alloc_zeroed, dealloc}` and strict-provenance zero-capacity pointers (`std::ptr::without_provenance_mut(align)`):
   - **`SIMD_ALIGN: usize = 64`**: Matches x86 AVX2/AVX-512, ARM64 NEON, and CPU cache lines.
   - **`PAGE_ALIGN: usize = 4096`**: Matches OS memory pages for hardware DMA and GPU staging.
   - `AlignedBuf::try_resize` reuses capacity without reallocation when `new_len <= capacity()` and deterministically zeroes newly exposed tail bytes (`[self.len..new_len]`).
   - Python exposes `AlignedBuf` (plus `SIMD_ALIGN` and `PAGE_ALIGN` constants) for low-level staging buffers, `aligned_zeroed(len, align)` / `simd_zeroed(len)`, and memoryview export.

### 3.3 `MatPool`, `PooledMat`, `ScratchBuf` & `dst=` Zero-Allocation Reuse

To eliminate GC pressure and allocator churn in steady-state Python frame loops (e.g., 60–120 FPS robotics or VLA pipelines), `rustcv-python` mirrors all three upstream reuse mechanisms:

1. **`MatPool` & `PooledMat`** (`rustcv/src/core/pool.rs`):
   - `MatPool(max_pooled)` maintains a bounded, thread-safe (`Mutex<Vec<Mat>>`) cache of reusable `Mat` instances.
   - `pool.prewarm(count, rows, cols, channels, elem_type=ElementType.U8, layout=TensorLayout.Hwc)` allocates upfront outside the mutex.
   - `pool.acquire(...)` / `pool.acquire_aligned(...)` executes a **best-fit scan** selecting the smallest cached buffer with `capacity >= needed_bytes` (preventing a 224×224 thumbnail from evicting or consuming a 1080p buffer unnecessarily), wrapping it in `PooledMat` before resizing so OOM failures never corrupt the pool.
   - In Python, `PooledMat` acts as a `Mat`-compatible handle implementing Python's context manager protocol (`__enter__` / `__exit__`):
     ```python
     pool = rustcv.MatPool(max_pooled=8)
     pool.prewarm(4, 640, 640, 3, rustcv.ElementType.F32, rustcv.TensorLayout.Chw)

     with pool.acquire(640, 640, 3, rustcv.ElementType.F32, rustcv.TensorLayout.Chw) as tensor_mat:
         info = rustcv.blob_from_image_into(frame_mat, tensor_mat, config)
         torch_tensor = torch.from_dlpack(tensor_mat)
         # ... run inference ...
     # __exit__ returns the inner Mat to `pool` unless `detach()` (`into_inner`) was called
     ```
   - Calling `pooled_mat.into_inner()` (or `detach()`) permanently detaches the owned `Mat` from the pool.
2. **`ScratchBuf`**:
   - Multi-pass operators (`gaussian_blur_into`, `box_blur_into`, `canny_into`, `clahe_into`, `pyr_down_into`, `pyr_up_into`) require temporary workspace `&mut ScratchBuf` upstream.
   - Python exposes `rustcv.ScratchBuf(capacity=0)` so hot loops pass `scratch=scratch` explicitly alongside `dst=dst` for guaranteed **0 heap allocations per frame**; when `scratch` is omitted on a `dst=` call, `rustcv._core` either uses a lightweight call-local `ScratchBuf` (for convenience) or an optional thread-local reusable scratch cache inside the Python wrapper.
3. **`dst=` / `*_into` `@overload` Contract & Strong Exception Safety**:
   - Every `rustcv` image-processing operator follows a strict `@overload` signature contract so static type checkers (`mypy --strict`, `pyright`) resolve return types deterministically:
     - When `dst=None` (default), the function allocates and returns a new `Mat` (or `(Mat, LetterboxInfo)` for `letterbox`, `(Mat, LetterboxInfo | None)` for `blob_from_image`, `(Mat, int)` for `threshold`).
     - When `dst: Mat` is passed, the function mutates `dst` in-place via `Mat::ensure_size*` and returns `None` (or `LetterboxInfo` for `letterbox`, `LetterboxInfo | None` for `blob_from_image`, `int` for `threshold`).
     - Explicit `*_into(src, dst, ...)` functions (e.g., `resize_into(src, dst, ...)`, `blob_from_image_into(src, dst, config) -> LetterboxInfo | None`) are positional aliases matching Rust `rustcv::imgproc::*_into` naming with `dst: Mat` required.
   - `Mat::ensure_size*` reuses `dst.data.capacity()` when sufficient, resets `color_space`, `color_range`, and `layout` to defaults before setting output metadata, and validates all input invariants **before** modifying `dst`.

### 3.4 Python `PyMat` Interior State & Pinning Guard

Because Python allows aliasing (`a = mat; b = mat`) and buffer exports (`view = memoryview(mat); arr = np.asarray(mat)`), `PyMat` cannot allow arbitrary `&mut Mat` calls (such as `ensure_size`, `resize_into`, or `VideoCapture.read(mat)`) to reallocate `Mat.data` while an external `Py_buffer` or active DLPack view points into `Mat.data.as_ptr()`.

`PyMat` enforces memory safety using an explicit borrow/pin state machine:

```rust
struct PyMatInner {
    mat: Option<Mat>,          // Some(Mat) when uniquely held; None only during temporary detach
    active_exports: usize,     // Incremented by PEP 3118 __buffer__ / DLPack shared view
    active_mut_borrow: bool,   // True while a GIL-released mutating Rust op holds &mut Mat
}
```

- **Read-Only Operations (`cvt_color`, `blob_from_image`, `imwrite`, `imshow`)**: Increment/verify `!active_mut_borrow`, extract an immutable borrow or snapshot guard, and release the GIL (`py.allow_threads`).
- **Mutating `dst=` / `*_into` / `VideoCapture.read(dst)` Operations**: Fail immediately with `BufferError` (matching CPython's `bytearray` resize rule) if `active_exports > 0` or `active_mut_borrow == true`. Because `mat.data` might reallocate during `ensure_size*`, rejecting mutation while `memoryview`/`np.asarray` views are alive prevents use-after-free and dangling pointers with zero runtime overhead.

---

## 4. Zero-Copy Interoperability

### 4.1 PEP 3118 Buffer Protocol (`Py_buffer` Export & Import Semantics)

#### Export (`Mat -> memoryview / numpy.ndarray`, Zero-Copy)

`PyMat` implements CPython's PEP 3118 `Py_buffer` protocol (`__buffer__` and `__releasebuffer__` in PyO3):

1. **Shape & Stride Mapping**:
   - **`TensorLayout::Hwc`**:
     - `ndim = 3` (or `2` when `channels == 1` if `ndim2` requested via `as_numpy(squeeze=True)`, though default PEP 3118 export preserves `(H, W, C)` matching `ndarray_interop` `ArrayView3` — note: verify `cv2` shim squeezes 1-channel `(H, W, 1)` to `(H, W)` cleanly via zero-copy `ndarray.squeeze(axis=2)` in Python so `cv2.cvtColor(..., cv2.COLOR_BGR2GRAY)` returns standard 2D `(H, W)` NumPy arrays!).
     - `shape = [rows, cols, channels]`
     - `strides = [step as isize, (channels as isize) * elem_size, elem_size]`
   - **`TensorLayout::Chw`**:
     - `ndim = 3`
     - `shape = [channels, rows, cols]`
     - `strides = [(rows as isize) * (step as isize), step as isize, elem_size]`
2. **PEP 3118 Format Codes**:
   - `ElementType::U8` -> `"B"` (`c_char` / `uint8`)
   - `ElementType::U16` -> `"H"` (`uint16`)
   - `ElementType::I16` -> `"h"` (`int16`)
   - `ElementType::F16` -> `"e"` (`numpy.float16`, IEEE-754 binary16 — exact bit-for-bit match with `rustcv::F16`)
   - `ElementType::F32` -> `"f"` (`float32`)
3. **Validation & Pinning**:
   - Export checks `!mat.is_empty()`, `mat.step >= mat.row_byte_width()`, `mat.step % elem_size == 0`, `(mat.data.as_ptr() as usize) % elem_size == 0`, and `strides <= isize::MAX`.
   - `PyBuffer` metadata (`shape: [isize; 3]`, `strides: [isize; 3]`, `format: CString`) is stored in a heap-allocated `Box<BufferMeta>` placed in `Py_buffer.internal`, incremented onto `PyMatInner::active_exports`, and freed deterministically inside `__releasebuffer__` (decrementing `active_exports`).
   - Result: `np.asarray(mat)` and `memoryview(mat)` execute in **O(1) with zero pixel copies**, respecting arbitrary padded `step` (e.g., 64-byte SIMD-aligned rows or V4L2/AVF/MSMF driver strides).

#### Import (`numpy.ndarray / Buffer -> RustCV`, Ownership vs. Ephemeral Borrow)

Because `rustcv::Mat` owns a Rust `Vec<u8>` (`rustcv/src/core/mat.rs`) rather than borrowing an external pointer, **importing** a Python buffer into RustCV has two distinct semantic paths that MUST NOT be conflated:

1. **Owned Construction (`Mat.from_numpy(arr)` / `Mat.from_buffer(buf, layout=...)`) — Single Validated Copy**:
   - Acquires a PEP 3118 `PyBuffer<u8>` (or typed `PyBuffer`), validates:
     - `ndim in {2, 3}` (2D `(H, W)` treated as `channels = 1`, `Hwc`; 3D `(H, W, C)` for `Hwc` or `(C, H, W)` for `Chw`);
     - `channels in {1, 3, 4}`;
     - Supported format code (`"B"`, `"H"`, `"h"`, `"e"`, `"f"`, plus native-endian equivalents);
     - Positive dimensions in `1..=i32::MAX` and positive, non-overlapping inner/row strides (`col_stride == channels * elem_size` or packed plane row, `row_stride >= packed_row_bytes`).
   - Copies the validated pixels once into a Rust-owned `Mat::try_new_with_layout(...)` (reusing row-by-row copy when `row_stride > packed_row_bytes` or transposed strides exist).
   - **Invariant**: `rustcv::Mat` never stores raw pointers to foreign Python memory (`Mat::from_raw_parts` takes an owned `Vec<u8>`, NOT a borrowed `*const u8`), preventing dangling pointers if the source NumPy array is garbage-collected or resized in Python.
2. **Ephemeral Zero-Copy Call Borrow (`MatView` Semantics for `rustcv._core` Functions)**:
   - When a user passes a NumPy array directly into `rustcv.cv2` or `rustcv.imgproc` functions (e.g., `cv2.resize(np_img, ...)` or `rustcv.blob_from_image_into(np_img, dst, cfg)`):
   - If the array is contiguous/row-strided HWC (`col_stride == channels * elem_size`, `ch_stride == elem_size`, `row_stride >= packed_row_bytes`, non-negative strides, valid base alignment), `rustcv._core` pins the `Py_buffer` across the call scope, constructs an ephemeral **`rustcv::MatView<'_>`** (or validated row-strided slice for read-only input) **with zero pixel copies**, runs the kernel under `py.allow_threads(...)`, and releases the `Py_buffer` before returning to Python!
   - If the NumPy array is non-contiguous (e.g., negative stride `img[::-1]` or Fortran-ordered / channel-strided view where `ch_stride != elem_size`), `rustcv._core` falls back cleanly to a single contiguous staging copy or raises `InvalidDimensionsError` / `UnsupportedFormatError` as documented per operator.
   - *(Note: For mutating `in-place` operations like `cv2.rectangle(np_img, ...)` on a NumPy array, `rustcv._core` writes directly into the pinned writable `Py_buffer` slice when row-strided HWC, preserving zero-copy OpenCV in-place semantics.)*

---

### 4.2 CPU DLPack v1.0 Bridge (`__dlpack__`, `__dlpack_device__`, `from_dlpack`)

`rustcv` implements the full C ABI for DLPack v1.0 (`DLManagedTensorVersioned`, `DLManagedTensor`, `DLTensor`, `DLDevice`, `DLDataType`, `DLPackVersion::V1_0`) in `rustcv/src/core/dlpack.rs` with zero external C/Rust dependencies.

#### Device & Capsule Protocol

- **`Mat.__dlpack_device__(self) -> tuple[int, int]`**:
  Always returns `(1, 0)` corresponding to `(DLDeviceType::CPU.0, 0)`.
- **`Mat.__dlpack__(self, *, stream=None, max_version=None, dl_device=None, copy=None) -> PyCapsule`**:
  - Validates `dl_device`: if provided and `dl_device != (1, 0)`, raises **`BufferError`** (per the Python Array API / DLPack protocol for unsupported target export devices).
  - Validates `stream`: CPU tensors accept `None` (rejecting non-`None` streams cleanly with `BufferError` / `ValueError`).
  - Selects capsule format from `max_version`:
    - If `max_version is not None and max_version >= (1, 0)`: exports a `PyCapsule` named **`"dltensor_versioned"`** wrapping `*mut DLManagedTensorVersioned` (`version = DLPackVersion::V1_0`), and renames to `"used_dltensor_versioned"` when consumed.
    - Otherwise (`max_version is None` or `max_version < (1, 0)`): exports a classic `PyCapsule` named **`"dltensor"`** wrapping `*mut DLManagedTensor`, and renames to `"used_dltensor"` when consumed.
  - Shape & stride layout respects `self.layout`:
    - `TensorLayout::Hwc`: `[H, W, C]` (or `[1, H, W, C]` via `mat.to_dlpack(batched=True)`), strides `[step / elem_size, C, 1]`.
    - `TensorLayout::Chw`: `[C, H, W]` (or `[1, C, H, W]`), strides `[H * (step / elem_size), step / elem_size, 1]`.

#### Capsule Ownership & Deleter Lifecycle (Solving By-Value Consumption)

In Rust (`rustcv/src/core/dlpack.rs`), `Mat::into_dlpack(self, batched)` and `Mat::into_dlpack_versioned(self, batched)` **consume `Mat` by value** and move `self.data: Vec<u8>` into `OwnedMatDlPackCtx` freed by `mat_dlpack_deleter` / `mat_dlpack_versioned_deleter`. However, in Python, calling `torch.from_dlpack(mat)` **must not destroy or empty the Python `Mat` object**.

`rustcv._core` reconciles this cleanly without breaking Rust's ownership contract:

```mermaid
sequenceDiagram
    participant Py as Python (PyMat + PyTorch)
    participant Core as rustcv._core Capsule Builder
    participant ArcBuf as Arc<SharedMatStorage> (Vec<u8> + shape/strides)
    participant Consumer as DLPack Consumer (torch / ort / jax)

    Py->>Core: mat.__dlpack__(max_version=(1, 0), copy=None)
    alt copy=True
        Core->>Core: Clone Mat -> Mat::into_dlpack_versioned(batched)
        Core-->>Py: PyCapsule("dltensor_versioned", flags=DLPACK_FLAG_BITMASK_IS_COPIED)
    else copy=None or copy=False (Zero-Copy Shared Ownership)
        Core->>ArcBuf: Increment Arc refcount & active_exports; pin Vec<u8> ptr
        Core-->>Py: PyCapsule("dltensor_versioned", manager_ctx=ArcCtx, deleter=py_arc_deleter)
    end
    Py->>Consumer: torch.from_dlpack(capsule)
    Consumer->>Consumer: Consumes capsule (renames to "used_dltensor_versioned")
    Note over Py,Consumer: Both PyMat and torch.Tensor share the same CPU memory with 0 copies
    Consumer->>ArcBuf: Consumer drops tensor -> invokes deleter(managed)
    ArcBuf->>ArcBuf: Decrement Arc refcount & active_exports (pure Rust, GIL-free!)
```

**Critical Safety Properties of this Design**:
1. **GIL-Free Rust `deleter`**: Because `SharedMatStorage` wraps an `Arc` in pure Rust (rather than storing a `Py<PyMat>` directly inside `manager_ctx`), `deleter` drops the `Arc` using atomic refcounting **without acquiring the Python GIL**. This prevents deadlocks if a C++/CUDA/ONNX Runtime thread drops a CPU DLPack tensor asynchronously while another thread holds the GIL.
2. **No Mutation While Exported**: While `active_exports > 0` (tracked via `Arc::strong_count` or an `AtomicUsize` alongside `PyMatInner`), any mutating RustCV call (`ensure_size*`, `*_into` onto `self`, `VideoCapture.read(self)`) either fails with `BufferError` (if capacity/shape would change) or copies-on-write if explicitly detached, ensuring the consumer's `DLTensor.data` pointer never becomes dangling.
3. **PyCapsule Destructor Leak Guard**: If the Python caller creates a capsule via `mat.__dlpack__()` and never passes it to a consumer, CPython invokes the `PyCapsule` destructor when the capsule is garbage-collected. The `PyCapsule` destructor checks the capsule's name: if it is still `"dltensor_versioned"` or `"dltensor"` (unconsumed), it calls `(*managed).deleter(managed)`; if it was already renamed to `"used_dltensor_versioned"` / `"used_dltensor"` by the consumer, the `PyCapsule` destructor is a no-op so double-free never occurs.

#### DLPack Import (`rustcv.from_dlpack(ext_tensor, layout=TensorLayout.Hwc)`)

1. Accepts either an object implementing `__dlpack__` (preferring `__dlpack__(max_version=(1, 0))` with fallback to `__dlpack__()`) or a raw `PyCapsule`.
2. Extracts `"dltensor_versioned"` into `DlPackTensorVersioned::from_raw(ptr)` or `"dltensor"` into `DlPackTensor::from_raw(ptr)`, immediately renaming the capsule to `"used_dltensor_versioned"` / `"used_dltensor"`.
3. `from_raw` delegates to `validate_cpu_dl_tensor`, which verifies:
   - **`device.device_type == DLDeviceType::CPU` (`kDLCPU = 1`)**: Any GPU or accelerator tensor (`kDLCUDA = 2`, `kDLMetal = 8`, `kDLVulkan = 7`, `kDLROCM = 10`, `kDLOneAPI = 14`, `kDLWebGPU = 15`, etc.) is rejected with `UnsupportedFormatError`, and `from_raw` invokes the foreign tensor's `deleter` automatically before returning `Err` so foreign memory is never leaked.
   - `ndim in 2..=4` (`batch == 1` for 4D), `dtype` in `{U8, U16, I16, F16, F32}` with `lanes == 1`, non-negative element strides, aligned `data + byte_offset`, and `isize::MAX` footprint bounds.
4. Calls `to_mat(layout)` to construct a tightly packed owned `Mat` (supporting arbitrary valid strides, `2D`/`3D`/`4D` shapes, and `Hwc`/`Chw` layouts), or `as_mat_view(layout)` internally for ephemeral single-call zero-copy consumption.

---

## 5. Single-Pass AI/VLA Preprocessing & Subsystem Integration

### 5.1 Fused Preprocessing (`BlobConfig`, `blob_from_image_into`, `LetterboxInfo`)

Instead of chaining four Python/NumPy/OpenCV calls (`letterbox` -> `cvtColor` -> `astype(float32)/255` -> `transpose(2,0,1)`), `rustcv._core` exposes `rustcv/src/imgproc/blob.rs` directly:

- **`BlobResizeMode`**: `BlobResizeMode.Resize` or `BlobResizeMode.letterbox(pad_color=Scalar.all(114))`.
- **`BlobConfig`**:
  - Presets: `BlobConfig.yolov8(width, height)`, `BlobConfig.imagenet(width, height)`, `BlobConfig.vla_clip(width, height)`.
  - Fields & fluent `with_*` builders: `width`, `height`, `resize_mode`, `interpolation`, `swap_rb`, `scale`, `mean`, `std`, `layout` (`TensorLayout.Chw` default), `elem_type` (`ElementType.F32` default or `ElementType.F16`).
- **Single-Pass Execution (`blob_from_image` / `blob_from_image_into`)**:
  - Precomputes stack-resident `NormLut` (`3 KiB` for `F32`, `1.5 KiB` for `F16`), running `F16::from_f32` at most `256 * channels` (768) times per frame and rejecting binary16 overflow (`!half.is_finite()`) **before** mutating `dst`.
  - Executes in L1-cache-resident horizontal tiles (`X_TILE = 128`) with SIMD Q24 vertical bilinear blending and safe `split_at_mut` 3-plane Rayon row striping (`for_each_planar3_row_chunk_mut`).
  - Returns `(dst, Optional[LetterboxInfo])` (or `Optional[LetterboxInfo]` for `blob_from_image_into`), where `LetterboxInfo` exposes `scale`, `pad_x`, `pad_y`, `resized_width`, `resized_height`, `src_width`, `src_height`, `map_point_to_src(x, y)`, and `map_rect_to_src(rect)` for inverse bounding-box projection.
  - Combines directly with `MatPool` + `torch.from_dlpack(dst)` / `ort.OrtValue` for zero-copy, zero-allocation end-to-end preprocessing.

### 5.2 `imgcodecs`, `VideoCapture`, `Camera`, `CameraControls` & `CancelHandle`

- **`imgcodecs` (`rustcv/src/imgcodecs/mod.rs`)**:
  - Exposes `ImageFormat` (`Png`, `Jpeg`, `Bmp`), `ImreadMode` (`Color`, `Grayscale`, `Unchanged`), `ImageDecodeLimits` (default `16_384 × 16_384`, `512 MiB`, chaining `.with_max_dimensions(...)` / `.with_max_alloc_bytes(...)`), `imread`, `imread_with_mode`, `imread_with_limits`, `imdecode`, `imdecode_with_limits`, `imwrite`, `imencode`.
  - Preserves upstream's 4-stage decompression-bomb defense, automatic EXIF orientation (`1`–`8`), in-place `RGB <-> BGR` swizzling, stride-aware row packing, and automatic alpha stripping when writing 4-channel `BGRA32` to JPEG.
- **`VideoCapture` (`rustcv/src/videoio/mod.rs`) & `Camera` (`rustcv-camera`)**:
  - **Discovery & Permissions**: `list_devices() -> list[DeviceInfo]`, `permission_status() -> PermissionStatus`, `request_permission() -> PermissionStatus` (`Granted`, `Denied`, `NotDetermined`, `Restricted`).
  - **Opening & Configuration**: `VideoCapture(index)` / `VideoCapture.with_config(index, config)` / `VideoCapture.open_by_id(id, config)` / `VideoCapture.from_simulated(sim, config)` / `VideoCapture.from_backend(sim, config)` (where `sim` is `rustcv.simulation.SimulatedCamera` backed by `rustcv._core._testing` when the `simulation` feature is enabled), plus `Camera.open`, `Camera.open_with`, `Camera.open_by_id`, `Camera.from_backend`.
  - **`CameraConfig` & `FrameDecodeLimits`**: Fluent Python builder supporting `resolution(w, h)`, `fps(fps)`, `max_fps()`, `pixel_format(PixelFormat)`, `buffer_count(n)` (default `5`), `timeout(seconds_or_timedelta)`, `decode_limits(FrameDecodeLimits)` (default `16_384 × 16_384`, `256 MiB`).
  - **Capture `@overload` Contract (`dst=None` vs. Zero-Allocation `dst: Mat`)**:
    - `cap.read()` / `cam.read_decoded()` (`dst=None` default): allocates (or returns empty `Mat` on `False`) and returns `tuple[bool, Mat]`.
    - `cap.read(dst: Mat)` / `cam.read_decoded(dst: Mat)`: reuses `dst`'s backing `Vec<u8>` allocation in-place with zero steady-state heap allocations and returns `bool`, propagating `ColorSpace` and `ColorRange` on `True` and resetting `dst` metadata cleanly while preserving backing capacity on error or `EndOfStream` (`False`).
  - **Raw Frame Lifetime Handling in Python**: In Rust, `Camera::next_frame(&mut self) -> Result<Frame<'_>>` borrows `&mut self` tied to the driver ring buffer (e.g., V4L2 `mmap`). Because Python objects do not have compile-time borrow-checker lifetimes, `PyCamera.next_frame()` either returns an `OwnedFrame` (safe decoupled copy with full `sensor_timestamp_us`, `host_arrival_timestamp_us`, `ClockDomain`, `ColorSpace`, `ColorRange`, `FrameMetadata`) OR exposes a context-managed `Frame` (`with cam.next_frame() as frame:`) that holds a lock on `PyCamera` and rejects subsequent `next_frame()` / `set_resolution()` / `close()` calls until `__exit__` releases the borrowed buffer!
  - **Controls, Hot-Reload & Stats**: `set_resolution(w, h)` (atomic rollback on failure), `controls() -> Optional[CameraControls]` (`set_auto_exposure`, `auto_exposure`, `set_exposure_us`, `exposure_us`, `set_gain`, `gain`, `set_auto_focus`, `set_focus`, `set_auto_white_balance`, `set_white_balance_kelvin`), `stats() -> StreamStats` (`frames_delivered`, `frames_dropped`, `decode_errors`, `last_sequence`, `last_host_arrival_us`), `cancel_handle() -> Optional[CancelHandle]`.

---

## 6. Concurrency, Threading, GIL Release & Main-Thread Affinity

### 6.1 GIL Release (`py.allow_threads`) Boundaries

CPU-intensive vision kernels and blocking OS camera dequeues MUST release the Python GIL so multi-threaded Python applications (e.g., concurrent camera ingest + inference + async telemetry) scale without GIL serialization:

| Subsystem / Operation | GIL Behavior | Safety Mechanism |
| :--- | :---: | :--- |
| **`imgproc` (`cvt_color*`, `resize*`, `letterbox*`, `warp_*`, `remap*`, `gaussian_blur*`, `box_blur*`, `sharpen*`, `sobel*`, `canny*`, `threshold*`, `clahe*`, `apply_color_map*`, `pyr_*`, `calc_hist*`, `equalize_hist*`, `blob_from_image*`, `drawing`)** | **Releases GIL** (`py.allow_threads`) | `PyMat` acquires immutable/exclusive Rust borrows (checked via `active_exports == 0` / `active_mut_borrow`) before dropping the GIL; ephemeral NumPy inputs pin `Py_buffer` while GIL-held, extract a read-only slice + geometry, run under `allow_threads`, and release `Py_buffer` after re-acquiring the GIL. |
| **`imgcodecs` (`imread*`, `imdecode*`, `imwrite`, `imencode`)** | **Releases GIL** | Paths/bytes are copied or borrowed as immutable `&[u8]` / `PathBuf` before entering `py.allow_threads`; disk I/O and PNG/JPEG/BMP compression run GIL-free. |
| **`VideoCapture.read` / `Camera.read_decoded` / `Camera.next_frame` / `set_resolution`** | **Releases GIL** | `PyCamera` / `PyVideoCapture` wraps the backend in a `Mutex` (checking `is_opened` and `dst` pinning before dropping the GIL), allowing blocking V4L2 `poll`, AVF `pthread_cond_timedwait`, and MSMF `FrameSlot::take_timeout` to execute concurrently with Python threads. |
| **`MatPool.prewarm` / `acquire` / `clear`** | **Releases GIL** (for `prewarm` / `clear` / large `acquire`) | Allocation and zero-initialization run GIL-free; `MatPool` uses its own internal `std::sync::Mutex`. |
| **`CancelHandle.cancel()` / `is_cancelled()` / `reset()`** | Lock-free / minimal; safe with or without GIL | `CancelHandle` is `Send + Sync` (`Arc<CancelInner>`) using `AtomicBool` and an internal `Mutex<Vec<WakerEntry>>` that invokes wakers **outside** the lock. |
| **`highgui` (`imshow`, `wait_key`, `is_window_open`, `destroy_window`, `destroy_all_windows`)** | **NEVER releases GIL onto worker threads; Main-Thread Only** | `rustcv::highgui` enforces `GUI_THREAD: OnceLock<ThreadId>` + thread-local `WINDOWS` (`!Send` `minifb::Window`, macOS AppKit/Cocoa main-thread requirement). See Section 6.3. |

### 6.2 Rayon `ParallelConfig` & `ParallelPool` Coordination

When built with `--features parallel` (enabled by default in `rustcv-python` native wheels), `rustcv` and `rustcv-camera` share **one** bounded `Arc<rayon::ThreadPool>` (`rustcv/src/core/parallel.rs`):

- **`ParallelConfig`**:
  - `num_threads: usize` (`0` = auto, `1` = strictly sequential, `N >= 2` = bounded `N`-thread pool)
  - `min_pixels: usize` (default `DEFAULT_MIN_PARALLEL_PIXELS = 640 * 480 = 307_200`)
  - `min_rows_per_chunk: usize` (default `DEFAULT_MIN_ROWS_PER_CHUNK = 16`)
- **Process-Wide & Scoped Isolation**:
  - `rustcv.set_parallel_config(cfg)` / `rustcv.parallel_config()` / `rustcv.parallel_enabled()` configure both `imgproc` and `rustcv-camera` YUV decoding atomically.
  - `ParallelPool(cfg)` wraps `rustcv::ParallelPool`, exposing `with pool:` (`__enter__`/`__exit__` or `pool.run(fn)`):
    - Calling `pool.run(fn)` when `fn` is a Rust/Python pipeline—or setting `pool` as the active thread-local context inside a `rustcv` operator—enters `ParallelPool::install` **after** releasing the GIL (`py.allow_threads`), so Rayon worker threads execute row-striped SIMD kernels without deadlocking on the GIL or triggering Python TLS callbacks from non-Python Rayon threads.
    - **Never Re-enter Python from Rayon Workers**: `rustcv-python` never exposes Python callbacks inside `ParallelPool::install`; `ParallelPool.install(callable)` in Python either scopes pure-Rust pipeline batches or releases the GIL around native batch helpers, guaranteeing Rayon workers never attempt `Python::with_gil` while the caller thread waits on the Rayon barrier.

### 6.3 Cross-Thread Cancellation (`CancelHandle`)

`CancelHandle` provides deterministic, zero-polling shutdown across Python threads:

```python
cancel = cap.cancel_handle()

# Thread A (ingest): blocks inside py.allow_threads(...)
# Thread B (signal handler / UI stop / asyncio shutdown):
if cancel is not None:
    cancel.cancel()
```

- Calling `cancel.cancel()` from Thread B sets `AtomicBool` (`Ordering::Release`) and fires registered backend wakers outside the internal mutex:
  - **Linux (`V4l2Backend`)**: writes to `eventfd`, waking `poll()` immediately.
  - **macOS (`AvfBackend`) / Windows (`MsmfBackend`) / `SimulatedCamera`**: wakes `FrameSlot`'s `Condvar` (`notify_all`), causing `take_timeout` to return `CameraError::Cancelled` -> Python `rustcv.CameraCancelledError`.
- Calling `cancel.cancel()` does **not** require acquiring the `VideoCapture`/`Camera` mutex, so Thread B never blocks behind Thread A's in-flight `read()`.

### 6.4 HighGUI Main-Thread Affinity Enforcement

`rustcv/src/highgui/mod.rs` stores `minifb::Window` instances (`!Send`) inside `thread_local! { static WINDOWS: RefCell<HashMap<String, ManagedWindow>> }` and pins access to `static GUI_THREAD: OnceLock<ThreadId>`. Additionally, macOS AppKit / Cocoa aborts or hangs if `NSWindow` / event pumping runs off OS thread 0 (the process main thread).

Therefore, `rustcv._core` enforces three rules on every `highgui` call (`imshow`, `wait_key`, `is_window_open`, `destroy_window`, `destroy_all_windows`) and Linux wheel build:
1. **No Background Thread Dispatch**: Calls execute synchronously on the calling Python thread with the GIL held (no `py.allow_threads` offloading to a worker thread).
2. **Proactive Python Main-Thread Check + Upstream `GUI_THREAD` Guard**: Before invoking `rustcv::highgui::*`, `rustcv._core` checks `threading.current_thread() is threading.main_thread()` (or `PyOS_InputHook` / main-thread check on macOS/all OSes) so calling `imshow` from a background `threading.Thread` fails deterministically with `rustcv.WindowError` instead of accidentally locking `GUI_THREAD` to a transient worker thread! For `wait_key(delay)` when `delay > 1` or `delay <= 0`, `rustcv::highgui::wait_key` already pumps OS events in `10 ms` slices (`POLL_SLICE`), and `rustcv._core` checks `PyErr_CheckSignals()` between slices (or wraps short polls cleanly) so `Ctrl-C` (`KeyboardInterrupt`) remains responsive on the main thread.
3. **Headless Linux Container Import Safety (`v0.1.0` Hard Constraint)**: Because standard `v0.1.0` wheels enable both `camera` (pure V4L2 `ioctl`, zero `.so` dependencies) and `highgui` (`minifb`), Linux wheels MUST NOT hard-link `libX11` / `libwayland-client` / `libxkbcommon` as load-time `DT_NEEDED` dependencies that break `import rustcv` in headless Docker containers. Display libraries MUST be loaded lazily at runtime via `dlopen` (verified by `auditwheel` + minimal headless container CI smoke test), raising `rustcv.WindowError` only when `imshow` is actually called without an available display server.

---

## 7. Deterministic Python Exception Hierarchy

Every fallible Rust operation returns `Result<T, RustCvError>` (`rustcv/src/error.rs`) or `Result<T, CameraError>` (`rustcv-camera/src/error.rs`). `rustcv._core` maps every variant deterministically—never stringifying errors into generic `Exception`—using multiple inheritance with Python's standard exceptions where idiomatic:

```text
Exception
└── RustCvError (RuntimeError)
    ├── InvalidDimensionsError (RustCvError, ValueError)
    ├── InvalidRoiError (RustCvError, ValueError)
    ├── UnsupportedFormatError (RustCvError, ValueError)
    ├── UnsupportedChannelsError (RustCvError, ValueError)
    ├── MemoryLimitExceededError (RustCvError, MemoryError)
    ├── ImageCodecError (RustCvError)
    ├── WindowError (RustCvError)
    ├── RustCvIoError (RustCvError, OSError)
    └── CameraError (RustCvError)
        ├── DeviceNotFoundError (CameraError, FileNotFoundError)
        ├── DeviceBusyError (CameraError)
        ├── CameraPermissionError (CameraError, PermissionError)
        ├── FormatNotSupportedError (CameraError, ValueError)
        ├── ResolutionNotSupportedError (CameraError, ValueError)
        ├── StreamNotStartedError (CameraError)
        ├── EndOfStreamError (CameraError)
        ├── BufferAllocationFailedError (CameraError, MemoryError)
        ├── CameraTimeoutError (CameraError, TimeoutError)
        ├── DeviceDisconnectedError (CameraError)
        ├── CameraCancelledError (CameraError)
        ├── ControlNotSupportedError (CameraError, NotImplementedError)
        └── DecodeError (CameraError)
```

### 7.1 Complete Variant Mapping Table

| Rust Error Variant | Python Exception Class | Standard Base(s) | Notes |
| :--- | :--- | :--- | :--- |
| `RustCvError::InvalidDimensions(msg)` | `InvalidDimensionsError` | `RustCvError`, `ValueError` | Negative dims, overflow, truncated `Mat`, invalid `BlobConfig`, bad `ksize` |
| `RustCvError::InvalidRoi(msg)` | `InvalidRoiError` | `RustCvError`, `ValueError` | Out-of-bounds `Rect` or `CHW` ROI attempt |
| `RustCvError::UnsupportedFormat(msg)` | `UnsupportedFormatError` | `RustCvError`, `ValueError` | Wrong `ElementType`, `CHW` on image-only op, non-CPU tensor passed to `rustcv.from_dlpack` (export `Mat.__dlpack__(dl_device=...)` to an unsupported device raises `BufferError`) |
| `RustCvError::UnsupportedChannels { expected, actual }` | `UnsupportedChannelsError` | `RustCvError`, `ValueError` | Carries `.expected` (`str`) and `.actual` (`int`) attributes |
| `RustCvError::MemoryLimitExceeded(msg)` | `MemoryLimitExceededError` | `RustCvError`, `MemoryError` | `ImageDecodeLimits`, `isize::MAX`, or `try_reserve_exact` OOM |
| `RustCvError::ImageCodec(msg)` | `ImageCodecError` | `RustCvError` | Corrupt PNG/JPEG/BMP, unsupported format, truncated stream |
| `RustCvError::Window(msg)` | `WindowError` | `RustCvError` | `minifb` creation/update failure or cross-thread HighGUI call |
| `RustCvError::Io(io_err)` | `RustCvIoError` / `OSError` | `RustCvError`, `OSError` | Mapped with `errno` preserved where available |
| `RustCvError::Camera(cam_err)` | Subclass of `CameraError` | `RustCvError` | Dispatches deterministically on `CameraError` variants below |
| `CameraError::DeviceNotFound(msg)` | `DeviceNotFoundError` | `CameraError`, `FileNotFoundError` | Missing device index, `/dev/videoN`, or stable ID |
| `CameraError::DeviceBusy` | `DeviceBusyError` | `CameraError` | Exclusive capture lock held by another process |
| `CameraError::PermissionDenied(msg)` | `CameraPermissionError` | `CameraError`, `PermissionError` | Linux `EACCES`, macOS `AVAuthorizationStatusDenied`, Windows `E_ACCESSDENIED` |
| `CameraError::FormatNotSupported` | `FormatNotSupportedError` | `CameraError`, `ValueError` | Driver/simulator rejected requested `PixelFormat` |
| `CameraError::ResolutionNotSupported(w, h)` | `ResolutionNotSupportedError` | `CameraError`, `ValueError` | Carries `.width` (`int`) and `.height` (`int`) attributes |
| `CameraError::StreamNotStarted` | `StreamNotStartedError` | `CameraError` | Operation on stopped/closed stream or closed `FrameSlot` |
| `CameraError::EndOfStream` | `EndOfStreamError` | `CameraError` | Note: `VideoCapture.read` / `Camera.read_decoded` map `EndOfStream` to `False` per Rust API |
| `CameraError::BufferAllocationFailed` | `BufferAllocationFailedError` | `CameraError`, `MemoryError` | Kernel `mmap` or staging allocation failure |
| `CameraError::Timeout` | `CameraTimeoutError` | `CameraError`, `TimeoutError` | `CameraConfig::timeout` elapsed |
| `CameraError::Disconnected(msg)` | `DeviceDisconnectedError` | `CameraError` | USB hot-unplug or failed `set_resolution` rollback |
| `CameraError::Cancelled` | `CameraCancelledError` | `CameraError` | Unblocked via `CancelHandle.cancel()` |
| `CameraError::ControlNotSupported(msg)` | `ControlNotSupportedError` | `CameraError`, `NotImplementedError` | Backend/camera lacks requested AE/gain/AF/AWB control |
| `CameraError::DecodeError(msg)` | `DecodeError` | `CameraError` | Corrupt MJPEG/YUV frame or `FrameDecodeLimits` exceeded |
| `CameraError::Io(io_err)` | `RustCvIoError` / `OSError` | `RustCvError`, `OSError` | Underlying OS capture I/O error |

### 7.2 `rustcv.cv2` Compatibility Exceptions (`NotImplementedError`)

- **Unsupported OpenCV APIs**: Any OpenCV function, class, or flag without an implementation in `rustcv._core` (e.g., `cv2.VideoWriter`, `cv2.dnn.readNet`, `cv2.SIFT_create`, `cv2.findContours`, `cv2.createTrackbar`, unsupported `ColorConversionCode` like `COLOR_BGR2LAB`) raises standard Python **`NotImplementedError`** (not `AttributeError` when accessed intentionally, or documented missing attributes where noted in [./04-opencv-gaps-and-platform-matrix.md](./04-opencv-gaps-and-platform-matrix.md)) with an explicit diagnostic explaining the gap and the recommended `rustcv` native or upstream alternative.
- **Runtime Errors on Supported `cv2` Calls**: Calls routed to `rustcv._core` naturally propagate the `RustCvError` / `CameraError` hierarchy above; because key variants inherit `ValueError`, `MemoryError`, `TimeoutError`, `PermissionError`, and `OSError`, existing Python `except ValueError:` or `except TimeoutError:` handlers work seamlessly alongside `except rustcv.RustCvError:`.
