# `rustcv-python` Source-Verified API Inventory and Parity Matrix

**Distribution**: `rustcv` (PyPI) | **Python**: `3.10–3.13` | **License**: `MIT OR Apache-2.0`
**Author**: Leon Li (<https://liyang.me>)
**Upstream Reference**: [`RustCV`](https://github.com/RustCV/RustCV) (`Cargo.toml` workspace version `0.5.0` on `main`, in pre-publish cross-platform QA freeze prior to `v0.5.0` tagging and crates.io publication)

**Related Documents**:
- [Documentation Index (`./README.md`)](./README.md)
- [Dual-Layer Architecture (`./02-architecture.md`)](./02-architecture.md)
- [OpenCV Compatibility Gaps, Semantics & Platform Matrix (`./04-opencv-gaps-and-platform-matrix.md`)](./04-opencv-gaps-and-platform-matrix.md)

---

## 1. Scope, Source Verification Policy, and Status Legend

Every Rust module path, trait, struct, enum, variant, constant, and function signature in this inventory was verified directly against the upstream Rust source tree under `/Volumes/EchoMacData/Dev/Projects/RustCV/RustCV` (`rustcv/src/` and `rustcv-camera/src/`, plus `rustcv-simulation/src/`), where `RustCV/Cargo.toml` declares `0.5.0` on `main` (in pre-publish QA freeze) with all `v0.5.0` capabilities (`ElementType::{F16, I16}`, `TensorLayout::{Hwc, Chw}`, `AlignedBuf`, `MatPool`, `dlpack`, `ndarray_interop`, `ParallelConfig`/`ParallelPool`, `imgproc::{blob, pyramid, hist}`, and cross-architecture SIMD kernels) implemented and verified.

### Parity Status Legend

| Status Tag | Meaning |
| :--- | :--- |
| **Full Parity** | Both `rustcv` native and `rustcv.cv2` expose the capability with matching OpenCV-compatible semantics for supported element types and channel counts. |
| **Partial / Constrained** | Supported through `rustcv._core` with narrower parameter/dtype bounds or deliberate semantic differences compared to upstream OpenCV (detailed in [`./04-opencv-gaps-and-platform-matrix.md`](./04-opencv-gaps-and-platform-matrix.md)). |
| **Native-Only Extension** | Exposed in the idiomatic `rustcv` Python API (for example, `MatPool`, `dst=` zero-alloc reuse, `BlobConfig`, DLPack v1.0, `CameraControls`, `CancelHandle`); has no equivalent in `cv2` (or surpasses `cv2`). |
| **Rust-Only / Internal** | Exists in Rust `rustcv` / `rustcv-camera` for FFI, `#[cfg(feature = "ndarray")]`, or trait-level HAL plumbing; wrapped internally by `rustcv._core` rather than exposed verbatim to Python. |
| **Not Implemented (`cv2`)** | Legacy or unimplemented `cv2` symbol whose shim stub raises `NotImplementedError` with migration guidance (cataloged in [`./04-opencv-gaps-and-platform-matrix.md`](./04-opencv-gaps-and-platform-matrix.md)). |

### Naming, Overload, and Milestone Availability Conventions

- **Dual `dst=` / `*_into` & Capture `read` Overloads (`rustcv` Native API)**:
  - **Image processing operators** expose both a Pythonic `@overload` keyword form (`dst: Mat | None = None`) and explicit positional `*_into(src, dst, ...)` aliases matching RustCV's `*_into` functions:
    - When `dst is None`: allocates and returns `Mat` (or `tuple[Mat, LetterboxInfo]`, `tuple[Mat, int]`, `tuple[Mat, LetterboxInfo | None]`).
    - When `dst: Mat` is passed (via `dst=mat` or `*_into(src, mat, ...)`): mutates `dst` in-place via `Mat::ensure_size*` with zero steady-state heap allocations and returns `None` (or metadata only: `LetterboxInfo`, `int`, or `LetterboxInfo | None`).
    - Operators requiring workspace (`gaussian_blur`, `box_blur`, `canny`, `clahe`, `pyr_down`, `pyr_up`) also accept `scratch: ScratchBuf | None = None`.
  - **Capture `read` methods** (`VideoCapture.read` and `Camera.read_decoded`) likewise follow `@overload`:
    - When `dst is None`: returns `tuple[bool, Mat]`.
    - When `dst: Mat` is passed: decodes into `dst` in-place and returns `bool`.
- **Milestone Availability Tags**:
  - **`[v0.1.0]`** — Core `Mat`, `MatPool`, `AlignedBuf`, `ScratchBuf`, `F16`, PEP 3118 / CPU DLPack v1.0, `ParallelConfig`/`ParallelPool`, `TickMeter`, `simd_backend`, `imgproc` (excluding `ttf-font` and `MatView` ROI views), `imgcodecs`, and `rustcv.cv2` Phase 1.
  - **`[v0.1.0]`** — Full `RustCV v0.5.0` parity foundation: core tensors (`Mat`, `AlignedBuf`, `MatPool`, PEP 3118 NumPy, CPU DLPack v1.0), all `v0.5.0` `imgproc` & `imgcodecs`, live capture & preview (`videoio`/`VideoCapture`, `camera`/`Camera`, `CameraConfig`, `CameraControls`, `CancelHandle`, `StreamStats`, `DeviceInfo`, `PermissionStatus`, `CameraError`, `rustcv.simulation.SimulatedCamera`, `highgui`), and `rustcv.cv2` Phase 1 (including `cv2.VideoCapture(index)` and `cv2.imshow`/`waitKey`).
  - **`[v0.2.0]`** — Zero-copy Python `MatView` ROI slicing (`mat.roi(rect)`, `calc_hist_view*`), `ttf-font` (`Font`, `put_text_with_font`), and `rustcv.cv2` Phase 2 parity expansions (morphology, contours, `INTER_AREA`/`INTER_CUBIC`, upstream `v0.6.x` SIMD).
- **`rustcv.cv2` (OpenCV-Compatible Migration Shim)**: Thin pure-Python layer routing compute to `rustcv._core`. Accepts `numpy.ndarray` (or `Mat`/buffer objects), OpenCV `(width, height)` size tuples, `(b, g, r)` color tuples, and `cv2.*` integer flag constants, returning `numpy.ndarray` (or `tuple` where OpenCV does, e.g., `cv2.threshold`).

---

## 2. Core Subsystem (`core`, `simd`, `error`) `[v0.1.0]` (except `MatView` `[v0.2.0]`)

Verified against `rustcv/src/lib.rs`, `rustcv/src/error.rs`, `rustcv/src/simd/mod.rs`, and `rustcv/src/core/{mod,types,mat,aligned,f16,pool,dlpack,ndarray_interop,parallel,tick_meter}.rs`.

### 2.1 Geometry & Color Primitives (`rustcv::core::types`)

| `RustCV` Rust Symbol & Signature | `rustcv` Native Python API | `rustcv.cv2` OpenCV Shim & Status |
| :--- | :--- | :--- |
| `Point { pub x: i32, pub y: i32 }`<br>`Point::new(x: i32, y: i32) -> Self` | `rustcv.Point(x: int, y: int)` (`.x`, `.y`; also accepts `(x, y)` 2-tuple) | Accepts `(x, y)` tuple (`Point` interconvertible) — **Full Parity** |
| `Rect { pub x: i32, pub y: i32, pub width: i32, pub height: i32 }`<br>`Rect::new(x: i32, y: i32, width: i32, height: i32) -> Self` | `rustcv.Rect(x: int, y: int, width: int, height: int)` (`.x`, `.y`, `.width`, `.height`; also accepts `(x, y, w, h)` 4-tuple) | Accepts `(x, y, w, h)` or `(pt1, pt2)` in `cv2.rectangle` — **Full Parity** |
| `Scalar { pub v0: u8, pub v1: u8, pub v2: u8 }`<br>`Scalar::new(b: u8, g: u8, r: u8) -> Self`<br>`Scalar::all(v: u8) -> Self` | `rustcv.Scalar(b: int, g: int, r: int)` / `Scalar.all(v: int)` (`.v0`, `.v1`, `.v2`; also accepts `(b, g, r)` or scalar `int`) | Accepts `(b, g, r)` / `(b, g, r, a)` tuple or scalar `int`/`float` — **Partial / Constrained** (clamped/cast to `u8`, 3 channels) |

### 2.2 Matrix, Views, Metadata, and PEP 3118 / NumPy Interop (`rustcv::core::mat`)

| `RustCV` Rust Symbol & Signature | `rustcv` Native Python API | `rustcv.cv2` OpenCV Shim & Status |
| :--- | :--- | :--- |
| `ElementType` (`#[non_exhaustive]`):<br>`U8` (default, 1B), `U16` (2B), `F32` (4B), `I16` (2B), `F16` (2B)<br>`ElementType::byte_size(self) -> usize` | `rustcv.ElementType.{U8, U16, I16, F16, F32}`<br>`elem_type.byte_size() -> int` | Maps to NumPy `dtype`: `np.uint8`, `np.uint16`, `np.int16`, `np.float16`, `np.float32` (`cv2.CV_8U`, `CV_16U`, `CV_16S`, `CV_16F`, `CV_32F`) — **Partial / Constrained** (`F64` / `I32` unsupported) |
| `ColorSpace` (`#[non_exhaustive]`):<br>`Srgb` (default), `Bt601`, `Bt709`, `Bt2020` | `rustcv.ColorSpace.{Srgb, Bt601, Bt709, Bt2020}` | No `cv2` NumPy metadata equivalent — **Native-Only Extension** |
| `ColorRange`:<br>`Full` (default), `Limited` | `rustcv.ColorRange.{Full, Limited}` | No `cv2` NumPy metadata equivalent — **Native-Only Extension** |
| `TensorLayout` (`#[non_exhaustive]`):<br>`Hwc` (default), `Chw` | `rustcv.TensorLayout.{Hwc, Chw}` | `cv2` operates on `HWC` `ndarray` (except `cv2.dnn.blobFromImage` returning `NCHW`) — **Native-Only Extension** |
| `ScratchBuf`:<br>`new()`, `with_capacity(bytes)`, `try_as_mut_slice(len)`, `try_as_zeroed_slice(len)`, `as_mut_slice(len)`, `as_zeroed_slice(len)`, `capacity()`, `clear()` | `rustcv.ScratchBuf(capacity: int = 0)` (`.capacity()`, `.clear()`; passed optionally as `scratch=` to `*_into`-style ops or managed internally) | Not exposed in `cv2` — **Native-Only Extension** |
| `Mat` fields:<br>`data: Vec<u8>`, `rows: i32`, `cols: i32`, `step: usize`, `channels: u8`, `elem_type: ElementType`, `color_space: ColorSpace`, `color_range: ColorRange`, `layout: TensorLayout` | `rustcv.Mat` properties:<br>`.rows`, `.cols`, `.step`, `.channels`, `.elem_type`, `.color_space`, `.color_range`, `.layout`, `.shape`, `.dtype` | `numpy.ndarray` (`.shape`, `.strides`, `.dtype`) — **Native-Only Extension** (with zero-copy PEP 3118 buffer export) |
| `Mat::try_new(rows, cols, channels) -> Result<Mat>`<br>`Mat::try_new_with_type(rows, cols, channels, elem_type)`<br>`Mat::try_new_chw(rows, cols, channels, elem_type)`<br>`Mat::try_new_with_layout(rows, cols, channels, elem_type, layout)`<br>`Mat::try_new_aligned(rows, cols, channels, elem_type, layout, row_align)`<br>`Mat::new(rows, cols, channels)` / `Mat::new_with_type(...)` / `Mat::empty()` | `Mat(rows=0, cols=0, channels=0, elem_type=ElementType.U8, layout=TensorLayout.Hwc, row_align=1)`<br>`Mat.zeros(rows, cols, channels, ...)`<br>`Mat.chw(rows, cols, channels, elem_type)`<br>`Mat.aligned(rows, cols, channels, elem_type, layout, row_align)`<br>`Mat.empty()` | `np.zeros(...)` / `np.empty(...)` — **Native-Only Extension** |
| `Mat::from_raw_parts(data, rows, cols, step, channels, elem_type)`<br>`Mat::from_raw_parts_with_layout(..., layout)` | `Mat.from_bytes(data, rows, cols, channels, elem_type=ElementType.U8, step=None, layout=TensorLayout.Hwc)`<br>`Mat.from_numpy(array, layout=TensorLayout.Hwc)` / `Mat.from_buffer(buf, layout=...)` | `cv2` accepts `numpy.ndarray` directly — **Native-Only Extension** (copies foreign NumPy/buffer into owned `Mat`, while `np.asarray(mat)` exports zero-copy via PEP 3118) |
| `Mat::ensure_size(&mut self, rows, cols, channels, elem_type)`<br>`Mat::ensure_size_with_layout(..., layout)`<br>`Mat::ensure_size_aligned(..., layout, row_align)` | `mat.ensure_size(rows, cols, channels, elem_type=ElementType.U8, layout=TensorLayout.Hwc, row_align=1)` | No `cv2` equivalent — **Native-Only Extension** |
| `Mat::is_empty()`, `Mat::pixel_bytes()`, `Mat::row_byte_width()`, `Mat::is_continuous()`, `Mat::plane_bytes()`, `Mat::validate_hwc(op)` | `mat.is_empty()`, `mat.pixel_bytes()`, `mat.row_byte_width()`, `mat.is_continuous()`, `mat.plane_bytes()` | `arr.size == 0`, `arr.flags["C_CONTIGUOUS"]` — **Native-Only Extension** |
| `Mat::try_row_bytes(row)`, `try_row_bytes_mut(row)`, `row_bytes(row)`, `row_bytes_mut(row)`, `try_plane_bytes(ch)`, `try_plane_bytes_mut(ch)`, `try_plane_row_bytes(ch, row)`, `try_plane_row_bytes_mut(ch, row)` | Exposed via PEP 3118 `memoryview(mat)` / `np.asarray(mat)` (strided view) and `mat.to_bytes()` / `mat.clone_packed()` | Direct NumPy array slicing — **Partial / Constrained** |
| `Mat::at_bgr(r, c)`, `at_bgr_mut(r, c)`, `at_u16(r, c)`, `at_i16(r, c)`, `set_i16(r, c, v)`, `at_f16(r, c)`, `set_f16(r, c, v)`, `at_f32(r, c)` | `mat.at(row, col)` / `mat.set(row, col, value)` and zero-copy `np.asarray(mat)[r, c]` indexing | NumPy indexing `img[r, c]` — **Partial / Constrained** |
| `Mat::clone_packed(&self) -> Mat` | `mat.clone_packed() -> Mat` (and `mat.copy()`) | `np.ascontiguousarray(img)` — **Native-Only Extension** |
| `Mat::roi(&self, rect: Rect) -> Result<MatView<'_>>`<br>`Mat::roi_mut(&mut self, rect: Rect) -> Result<MatViewMut<'_>>`<br>`MatView`: `rows`, `cols`, `step`, `channels`, `elem_type`, `color_space`, `color_range`, `is_empty`, `pixel_bytes`, `row_bytes`, `to_mat`<br>`MatViewMut`: `+ row_bytes_mut`, `as_view` | **`[v0.2.0]`** `mat.roi(rect: Rect) -> MatView` (strided zero-copy `MatView` pinning parent `Py<Mat>`, exportable via `np.asarray(view)` / `memoryview(view)`, plus `.to_mat() -> Mat`) and `mat.roi_mut(rect: Rect) -> MatViewMut` (`[v0.1.0]` offers `mat.crop(rect) -> Mat` and PEP 3118 `np.asarray(mat)[y:y+h, x:x+w]`) | NumPy slicing `img[y:y+h, x:x+w]` — **Partial / Constrained** (Rust `MatView` lifetime bridged via Python owner refcounting in `v0.2.0`) |

### 2.3 IEEE-754 Binary16 (`rustcv::core::f16`)

| `RustCV` Rust Symbol & Signature | `rustcv` Native Python API | `rustcv.cv2` OpenCV Shim & Status |
| :--- | :--- | :--- |
| `#[repr(transparent)] pub struct F16(u16)`<br>Constants: `ZERO`, `NEG_ZERO`, `ONE`, `NEG_ONE`, `INFINITY`, `NEG_INFINITY`, `NAN`, `MAX`, `MIN`, `MIN_POSITIVE`, `MIN_POSITIVE_SUBNORMAL`<br>Methods: `from_bits`, `to_bits`, `from_ne_bytes`, `to_ne_bytes`, `from_le_bytes`, `to_le_bytes`, `is_nan`, `is_infinite`, `is_finite`, `is_sign_negative`, `from_f32`, `to_f32` | Maps seamlessly to `ElementType.F16`, PEP 3118 format `"e"`, `numpy.float16`, and DLPack `DLDataType(FLOAT, 16, 1)` (`torch.float16` / `onnxruntime` FP16) | `np.float16` (`cv2.CV_16F`) — **Partial / Constrained** (supported in `Mat`, `blob_from_image`, `flip`/`rotate`, DLPack, and NumPy; most `imgproc` filters remain `U8`-only) |

### 2.4 Aligned Buffers & Memory Pool (`rustcv::core::aligned`, `rustcv::core::pool`)

| `RustCV` Rust Symbol & Signature | `rustcv` Native Python API | `rustcv.cv2` OpenCV Shim & Status |
| :--- | :--- | :--- |
| `pub const SIMD_ALIGN: usize = 64;`<br>`pub const PAGE_ALIGN: usize = 4096;` | `rustcv.SIMD_ALIGN` (`64`), `rustcv.PAGE_ALIGN` (`4096`) | Not in `cv2` — **Native-Only Extension** |
| `AlignedBuf`: `new(align)`, `with_capacity(cap, align)`, `zeroed(len, align)`, `simd_zeroed(len)`, `len()`, `is_empty()`, `capacity()`, `alignment()`, `as_ptr()`, `as_mut_ptr()`, `as_slice()`, `as_mut_slice()`, `try_resize(new_len)`, `clear()` | Wrapped internally via `Mat.aligned(..., row_align=64)` and `MatPool.acquire(..., row_align=...)`; optional low-level `rustcv.AlignedBuf` exposing buffer protocol | Not in `cv2` — **Native-Only Extension** |
| `MatPool`: `new(max_pooled)`, `max_pooled()`, `len()`, `is_empty()`, `clear()`, `prewarm(...)`, `prewarm_with_layout(...)`, `acquire(...)`, `acquire_with_layout(...)`, `acquire_aligned(...)`<br>`PooledMat<'a>`: RAII `Deref<Target=Mat>` + `into_inner()` | `rustcv.MatPool(max_pooled: int)`<br>`.max_pooled`, `.len()`, `.is_empty()`, `.clear()`<br>`.prewarm(count, rows, cols, channels, elem_type=U8, layout=Hwc)`<br>`.acquire(rows, cols, channels, elem_type=U8, layout=Hwc, row_align=1) -> PooledMat` (context manager `with pool.acquire(...) as mat:` + `.detach() -> Mat` mirroring `into_inner`) | Not in `cv2` — **Native-Only Extension** |

### 2.5 CPU DLPack v1.0 & `ndarray` Interop (`rustcv::core::dlpack`, `rustcv::core::ndarray_interop`)

| `RustCV` Rust Symbol & Signature | `rustcv` Native Python API | `rustcv.cv2` OpenCV Shim & Status |
| :--- | :--- | :--- |
| `DLPackVersion` (`V1_0 = { major: 1, minor: 0 }`)<br>`DLPACK_FLAG_BITMASK_READ_ONLY` (`1`), `DLPACK_FLAG_BITMASK_IS_COPIED` (`2`), `DLPACK_FLAG_BITMASK_IS_SUBBYTE_TYPE_PADDED` (`4`)<br>`DLDeviceType` (`CPU = 1`, `CUDA = 2`, `CUDA_HOST = 3`, `OPENCL = 4`, `VULKAN = 7`, `METAL = 8`, `VPI = 9`, `ROCM = 10`, `ROCM_HOST = 11`, `EXT_DEV = 12`, `CUDA_MANAGED = 13`, `ONEAPI = 14`, `WEBGPU = 15`, `HEXAGON = 16`, `MAIA = 17`)<br>`DLDevice::cpu()`, `DLDataTypeCode` (`INT=0`, `UINT=1`, `FLOAT=2`, `OPAQUE_HANDLE=3`, `BFLOAT=4`, `COMPLEX=5`, `BOOL=6`), `DLDataType`, `DLTensor`, `DLManagedTensor`, `DLManagedTensorVersioned` | Internal C ABI structs backing Python capsule exchange (`PyCapsule` `"dltensor_versioned"` / `"dltensor"`). `rustcv.DLPACK_VERSION = (1, 0)` | Standard Python Array API / DLPack protocol (`torch.from_dlpack(mat)`, `jax.dlpack.from_dlpack(mat)`, `np.from_dlpack(mat)`) — **Native-Only Extension** |
| `Mat::as_dlpack_view(&self, batched: bool) -> Result<DlPackView<'_>>`<br>`Mat::into_dlpack(self, batched: bool) -> Result<DlPackTensor>`<br>`Mat::into_dlpack_versioned(self, batched: bool) -> Result<DlPackTensorVersioned>` | `mat.__dlpack__(*, stream=None, max_version=None, dl_device=None, copy=None) -> PyCapsule`<br>`mat.__dlpack_device__() -> tuple[int, int]` (returns `(1, 0)` for `kDLCPU`)<br>`mat.to_dlpack(batched: bool = False) -> PyCapsule` | Compatible with any DLPack consumer expecting `__dlpack__` / `__dlpack_device__` — **Native-Only Extension** |
| `DlPackTensor` (`from_raw`, `into_raw`, `as_dl_tensor`, `shape`, `strides`, `elem_type`, `as_mat_view`, `to_mat`)<br>`DlPackTensorVersioned` (`from_raw`, `into_raw`, `version`, `flags`, `as_dl_tensor`, `shape`, `strides`, `elem_type`, `as_mat_view`, `to_mat`)<br>`validate_cpu_dl_tensor`, `mat_view_from_dl_tensor`, `mat_from_dl_tensor` | `rustcv.from_dlpack(tensor: Any, layout: TensorLayout = TensorLayout.Hwc) -> Mat` (consumes `"dltensor_versioned"` or `"dltensor"`, validates `kDLCPU`, supports 2D/3D/4D `batch=1`, invokes `deleter` on error) | No `cv2.from_dlpack` — **Native-Only Extension** |
| `#[cfg(feature = "ndarray")]`: `MatElement` (`u8`, `u16`, `i16`, `F16`, `f32`), `Mat::as_array_view3`, `as_array_view_mut3`, `as_array_view4`, `as_array_view_mut4`, `from_array_view3`, `MatView::as_array_view3`, `MatViewMut::as_array_view_mut3` | **Rust-Only / Internal** — In Python, `np.asarray(mat)` / `memoryview(mat)` (PEP 3118) fulfills the zero-copy array view role | NumPy `ndarray` directly — **Rust-Only / Internal** |

### 2.6 Parallelism, Timing, SIMD Introspection & Errors (`parallel`, `tick_meter`, `simd`, `error`)

| `RustCV` Rust Symbol & Signature | `rustcv` Native Python API | `rustcv.cv2` OpenCV Shim & Status |
| :--- | :--- | :--- |
| `DEFAULT_MIN_PARALLEL_PIXELS: usize = 640 * 480`<br>`DEFAULT_MIN_ROWS_PER_CHUNK: usize = 16`<br>`ParallelConfig { pub num_threads: usize, pub min_pixels: usize, pub min_rows_per_chunk: usize }` (`new`, `with_num_threads`, `with_min_pixels`, `with_min_rows_per_chunk`, `should_parallelize`, `chunk_rows`)<br>`parallel_enabled() -> bool`<br>`parallel_config() -> ParallelConfig`<br>`set_parallel_config(config: ParallelConfig) -> Result<()>`<br>`ParallelPool` (`new`, `config`, `install`) | `rustcv.ParallelConfig(num_threads=0, min_pixels=307200, min_rows_per_chunk=16)`<br>`rustcv.parallel_enabled() -> bool`<br>`rustcv.parallel_config() -> ParallelConfig`<br>`rustcv.set_parallel_config(config: ParallelConfig) -> None`<br>`rustcv.ParallelPool(config: ParallelConfig)` with `with pool:` / `pool.run(fn)` (releases GIL while executing Rayon stripes) | `cv2.setNumThreads(n)` / `cv2.getNumThreads()` — **Partial / Constrained** (`cv2.setNumThreads(n)` maps to `set_parallel_config(ParallelConfig(num_threads=max(n, 0)))`; note Rust `num_threads=0` means auto/Rayon default, whereas `1` is single-threaded) |
| `TickMeter` (`new`, `start`, `stop`, `reset`, `get_fps`, `get_counter`) | `rustcv.TickMeter()` (`.start()`, `.stop()`, `.reset()`, `.get_fps()`, `.get_counter()`) | `cv2.TickMeter()` (`getTimeSec`/`getFPS` subset; `getTimeSec` derived or added in Python wrapper) — **Partial / Constrained** |
| `simd_backend() -> &'static str` (`"avx2"`, `"neon"`, `"wasm-simd128"`, `"scalar"`; `"rvv"` reserved) | `rustcv.simd_backend() -> str` | `cv2.useOptimized()` / `cv2.getHardwareFeatureName(...)` — **Native-Only Extension** (`cv2.useOptimized()` returns `simd_backend() != "scalar"`) |
| `RustCvError` (`#[non_exhaustive]`): `Camera(CameraError)`, `InvalidDimensions(String)`, `InvalidRoi(String)`, `UnsupportedFormat(String)`, `UnsupportedChannels { expected, actual }`, `MemoryLimitExceeded(String)`, `ImageCodec(String)`, `Window(String)`, `Io(io::Error)`<br>`CameraError`: `DeviceNotFound`, `DeviceBusy`, `PermissionDenied`, `FormatNotSupported`, `ResolutionNotSupported(u32, u32)`, `StreamNotStarted`, `EndOfStream`, `BufferAllocationFailed`, `Timeout`, `Disconnected`, `Cancelled`, `ControlNotSupported`, `DecodeError`, `Io` | `rustcv.RustCvError(RuntimeError)` base + **`[v0.1.0]`** subclasses (`InvalidDimensionsError(ValueError)`, `InvalidRoiError(ValueError)`, `UnsupportedFormatError(ValueError)`, `UnsupportedChannelsError(ValueError)`, `MemoryLimitExceededError(MemoryError)`, `ImageCodecError(RuntimeError)`, `RustCvIoError(OSError)`, `WindowError(RuntimeError)`, `CameraError(RuntimeError)` and subtypes `DeviceNotFoundError`, `DeviceBusyError`, `CameraPermissionError(PermissionError)`, `CameraTimeoutError(TimeoutError)`, `CameraCancelledError`, `DeviceDisconnectedError`, `ControlNotSupportedError`, `DecodeError`) | Standard `cv2.error` alias (`cv2.error = rustcv.RustCvError`) — **Partial / Constrained** |

---

## 3. Image Processing Subsystem (`imgproc`) `[v0.1.0]` (except `MatView` / `ttf-font` `[v0.2.0]`)

Verified against `rustcv/src/imgproc/{mod,color,transform,resize,warp,filter,pyramid,hist,blob,drawing}.rs`. Every Rust `*_into` function is exposed in Python both as an `@overload` `dst: Mat | None = None` parameter (returning `None` or metadata when `dst` is provided) and as an explicit positional `*_into(src, dst, ...)` alias, releasing the GIL (`py.allow_threads`) across execution.

### 3.1 Color Space Conversions (`imgproc::color`)

| `RustCV` Rust Symbol & Signature | `rustcv` Native Python API | `rustcv.cv2` OpenCV Shim & Status |
| :--- | :--- | :--- |
| `ColorConversionCode`:<br>`BgrToRgb`, `RgbToBgr`, `BgrToGray`, `GrayToBgr`, `BgrToHsv`, `BgraToBgr`, `BgrToBgra` | `rustcv.ColorConversionCode.{BgrToRgb, RgbToBgr, BgrToGray, GrayToBgr, BgrToHsv, BgraToBgr, BgrToBgra}` | `cv2.COLOR_BGR2RGB`, `cv2.COLOR_RGB2BGR`, `cv2.COLOR_BGR2GRAY`, `cv2.COLOR_GRAY2BGR`, `cv2.COLOR_BGR2HSV`, `cv2.COLOR_BGRA2BGR`, `cv2.COLOR_BGR2BGRA` — **Partial / Constrained** (only these 7 codes; `U8` only; others raise `NotImplementedError`) |
| `cvt_color(src: &Mat, code: ColorConversionCode) -> Result<Mat>`<br>`cvt_color_into(src: &Mat, dst: &mut Mat, code: ColorConversionCode) -> Result<()>` | `rustcv.cvt_color(src: Mat \| Buffer, code: ColorConversionCode, *, dst: Mat \| None = None) -> Mat \| None`<br>`rustcv.cvt_color_into(src: Mat \| Buffer, dst: Mat, code: ColorConversionCode) -> None` | `cv2.cvtColor(src, code, dst=None) -> np.ndarray` — **Partial / Constrained** (`U8` only; `BgrToGray` uses fixed-point BT.601; `BgrToHsv` uses `H in [0, 179]`) |

### 3.2 Geometric Flips & Orthogonal Rotations (`imgproc::transform`)

| `RustCV` Rust Symbol & Signature | `rustcv` Native Python API | `rustcv.cv2` OpenCV Shim & Status |
| :--- | :--- | :--- |
| `FlipCode`: `Horizontal` (OpenCV `flipCode > 0`), `Vertical` (`== 0`), `Both` (`< 0`) | `rustcv.FlipCode.{Horizontal, Vertical, Both}` | Integer `flipCode` (`> 0` -> `Horizontal`, `== 0` -> `Vertical`, `< 0` -> `Both`) — **Full Parity** |
| `flip(src: &Mat, code: FlipCode) -> Result<Mat>`<br>`flip_into(src: &Mat, dst: &mut Mat, code: FlipCode) -> Result<()>` | `rustcv.flip(src: Mat \| Buffer, code: FlipCode, *, dst: Mat \| None = None) -> Mat \| None`<br>`rustcv.flip_into(src: Mat \| Buffer, dst: Mat, code: FlipCode) -> None` | `cv2.flip(src, flipCode, dst=None) -> np.ndarray` — **Full Parity** (supports `U8`, `U16`, `I16`, `F16`, `F32` across 1/3/4ch) |
| `RotateCode`: `Rotate90Cw`, `Rotate180`, `Rotate90Ccw` | `rustcv.RotateCode.{Rotate90Cw, Rotate180, Rotate90Ccw}` | `cv2.ROTATE_90_CLOCKWISE`, `cv2.ROTATE_180`, `cv2.ROTATE_90_COUNTERCLOCKWISE` — **Full Parity** |
| `rotate(src: &Mat, code: RotateCode) -> Result<Mat>`<br>`rotate_into(src: &Mat, dst: &mut Mat, code: RotateCode) -> Result<()>` | `rustcv.rotate(src: Mat \| Buffer, code: RotateCode, *, dst: Mat \| None = None) -> Mat \| None`<br>`rustcv.rotate_into(src: Mat \| Buffer, dst: Mat, code: RotateCode) -> None` | `cv2.rotate(src, rotateCode, dst=None) -> np.ndarray` — **Full Parity** (all 5 `ElementType`s, 1/3/4ch) |

### 3.3 Resizing & Letterboxing (`imgproc::resize`)

| `RustCV` Rust Symbol & Signature | `rustcv` Native Python API | `rustcv.cv2` OpenCV Shim & Status |
| :--- | :--- | :--- |
| `Interpolation`: `Nearest`, `Bilinear` (default) | `rustcv.Interpolation.{Nearest, Bilinear}` | `cv2.INTER_NEAREST`, `cv2.INTER_LINEAR` (`INTER_CUBIC`, `INTER_AREA`, `INTER_LANCZOS4` raise `NotImplementedError`) — **Partial / Constrained** |
| `LetterboxInfo { pub scale: f64, pub pad_x: i32, pub pad_y: i32, pub resized_width: i32, pub resized_height: i32, pub src_width: i32, pub src_height: i32 }`<br>`map_point_to_src(&self, x: f64, y: f64) -> (f64, f64)`<br>`map_rect_to_src(&self, rect: Rect) -> Rect` | `rustcv.LetterboxInfo` (all 7 read-only properties + `.map_point_to_src(x, y) -> tuple[float, float]` and `.map_rect_to_src(rect: Rect \| tuple) -> Rect`) | Not in `cv2` — **Native-Only Extension** |
| `resize(src: &Mat, dst_width: i32, dst_height: i32, interpolation: Interpolation) -> Result<Mat>`<br>`resize_into(src: &Mat, dst: &mut Mat, dst_width: i32, dst_height: i32, interpolation: Interpolation) -> Result<()>` | `rustcv.resize(src, size: tuple[int, int], interpolation=Interpolation.Bilinear, *, dst: Mat \| None = None) -> Mat \| None`<br>`rustcv.resize_into(src, dst: Mat, size: tuple[int, int], interpolation=Interpolation.Bilinear) -> None` | `cv2.resize(src, dsize, dst=None, fx=0, fy=0, interpolation=cv2.INTER_LINEAR) -> np.ndarray` — **Partial / Constrained** (`U8` 1/3/4ch; `dsize=(0,0)` computes from `fx, fy`; pixel-center alignment for `Nearest` & Q12 `Bilinear`) |
| `letterbox(src, dst_width, dst_height, pad_color: Scalar, interpolation) -> Result<(Mat, LetterboxInfo)>`<br>`letterbox_into(src, dst, dst_width, dst_height, pad_color, interpolation) -> Result<LetterboxInfo>` | `rustcv.letterbox(src, size: tuple[int, int], pad_color: Scalar \| tuple = (114, 114, 114), interpolation=Interpolation.Bilinear, *, dst: Mat \| None = None) -> tuple[Mat, LetterboxInfo] \| LetterboxInfo`<br>`rustcv.letterbox_into(src, dst: Mat, size: tuple[int, int], pad_color=(114, 114, 114), interpolation=Interpolation.Bilinear) -> LetterboxInfo` | Not in `cv2` — **Native-Only Extension** |

### 3.4 Geometric Warping & Remapping (`imgproc::warp`)

| `RustCV` Rust Symbol & Signature | `rustcv` Native Python API | `rustcv.cv2` OpenCV Shim & Status |
| :--- | :--- | :--- |
| `BorderMode`: `Constant(Scalar)` (default `Scalar::all(0)`), `Replicate` | `rustcv.BorderMode.constant(color=Scalar(0, 0, 0))` / `rustcv.BorderMode.replicate()` | `cv2.BORDER_CONSTANT`, `cv2.BORDER_REPLICATE` (+ `borderValue` in warp/remap calls; `BORDER_REFLECT`/`WRAP` raise `NotImplementedError`) — **Partial / Constrained** |
| `get_rotation_matrix_2d(center_x: f64, center_y: f64, angle_deg: f64, scale: f64) -> [f64; 6]` | `rustcv.get_rotation_matrix_2d(center: Point \| tuple[float, float], angle_deg: float, scale: float) -> list[float]` (or `(2, 3)` `np.ndarray`) | `cv2.getRotationMatrix2D(center, angle, scale) -> np.ndarray` (`(2, 3)` `float64`) — **Full Parity** |
| `warp_affine(src, matrix: &[f64; 6], dst_width, dst_height, interpolation, border) -> Result<Mat>`<br>`warp_affine_into(src, dst, matrix, dst_width, dst_height, interpolation, border) -> Result<()>` | `rustcv.warp_affine(src, matrix, size: tuple[int, int], interpolation=Interpolation.Bilinear, border=BorderMode.constant(), *, dst: Mat \| None = None) -> Mat \| None`<br>`rustcv.warp_affine_into(src, dst: Mat, matrix, size: tuple[int, int], interpolation=Interpolation.Bilinear, border=BorderMode.constant()) -> None` | `cv2.warpAffine(src, M, dsize, dst=None, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0) -> np.ndarray` — **Partial / Constrained** (`U8` 1/3/4ch; `WARP_INVERSE_MAP` unsupported unless inverted in Python shim) |
| `warp_perspective(src, matrix: &[f64; 9], dst_width, dst_height, interpolation, border) -> Result<Mat>`<br>`warp_perspective_into(...) -> Result<()>` | `rustcv.warp_perspective(src, matrix, size: tuple[int, int], interpolation=Interpolation.Bilinear, border=BorderMode.constant(), *, dst: Mat \| None = None) -> Mat \| None`<br>`rustcv.warp_perspective_into(src, dst: Mat, matrix, size: tuple[int, int], interpolation=Interpolation.Bilinear, border=BorderMode.constant()) -> None` | `cv2.warpPerspective(src, M, dsize, dst=None, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0) -> np.ndarray` — **Partial / Constrained** (`U8` 1/3/4ch) |
| `remap(src, map_x: &Mat, map_y: &Mat, interpolation, border) -> Result<Mat>`<br>`remap_into(src, dst, map_x, map_y, interpolation, border) -> Result<()>` | `rustcv.remap(src, map_x, map_y, interpolation=Interpolation.Bilinear, border=BorderMode.constant(), *, dst: Mat \| None = None) -> Mat \| None`<br>`rustcv.remap_into(src, dst: Mat, map_x, map_y, interpolation=Interpolation.Bilinear, border=BorderMode.constant()) -> None` | `cv2.remap(src, map1, map2, interpolation, dst=None, borderMode=cv2.BORDER_CONSTANT, borderValue=0) -> np.ndarray` — **Partial / Constrained** (`src` `U8` 1/3/4ch; `map_x`/`map_y` must be separate 1ch `F32` maps; fixed-point/interleaved `map1` unsupported) |

### 3.5 Spatial Filtering, Edge Detection, Thresholding, CLAHE, and Colormaps (`imgproc::filter`)

| `RustCV` Rust Symbol & Signature | `rustcv` Native Python API | `rustcv.cv2` OpenCV Shim & Status |
| :--- | :--- | :--- |
| `BlurKernel`: `Size3`, `Size5` (default) | `rustcv.BlurKernel.{Size3, Size5}` | Mapped from `(3, 3)` / `(5, 5)` `ksize` in `cv2.GaussianBlur` — **Partial / Constrained** |
| `gaussian_blur(src, kernel: BlurKernel) -> Result<Mat>`<br>`gaussian_blur_into(src, dst, kernel, scratch: &mut ScratchBuf) -> Result<()>` | `rustcv.gaussian_blur(src, kernel=BlurKernel.Size5, *, dst: Mat \| None = None, scratch: ScratchBuf \| None = None) -> Mat \| None`<br>`rustcv.gaussian_blur_into(src, dst: Mat, kernel=BlurKernel.Size5, *, scratch: ScratchBuf \| None = None) -> None` | `cv2.GaussianBlur(src, ksize, sigmaX, dst=None, sigmaY=0, borderType=cv2.BORDER_REPLICATE) -> np.ndarray` — **Partial / Constrained** (`U8` 1/3/4ch; discrete 3×3 or 5×5 binomial kernel only; arbitrary `ksize`/`sigmaX` rejected with `ValueError` / `NotImplementedError`) |
| `box_blur(src, ksize: i32) -> Result<Mat>`<br>`box_blur_into(src, dst, ksize: i32, scratch: &mut ScratchBuf) -> Result<()>` | `rustcv.box_blur(src, ksize: int, *, dst: Mat \| None = None, scratch: ScratchBuf \| None = None) -> Mat \| None`<br>`rustcv.box_blur_into(src, dst: Mat, ksize: int, *, scratch: ScratchBuf \| None = None) -> None` | `cv2.blur(src, ksize, dst=None) -> np.ndarray` / `cv2.boxFilter(...)` — **Partial / Constrained** (`U8` 1/3/4ch; square positive odd `ksize` only; `normalize=True` only) |
| `sharpen(src) -> Result<Mat>`<br>`sharpen_into(src, dst) -> Result<()>` | `rustcv.sharpen(src, *, dst: Mat \| None = None) -> Mat \| None`<br>`rustcv.sharpen_into(src, dst: Mat) -> None` | No direct single `cv2` function (equivalent to 3×3 `filter2D`) — **Native-Only Extension** |
| `sobel(src) -> Result<Mat>`<br>`sobel_into(src, dst) -> Result<()>` | `rustcv.sobel(src, *, dst: Mat \| None = None) -> Mat \| None`<br>`rustcv.sobel_into(src, dst: Mat) -> None` | `cv2.Sobel(src, ddepth, dx, dy, dst=None, ksize=3)` — **Partial / Constrained** (`U8` 1ch only; always computes 3×3 L1 magnitude `min(\|Gx\|+\|Gy\|, 255)` as `U8`, unlike `cv2.Sobel` directional `CV_16S`/`CV_32F` outputs) |
| `canny(src, low_threshold: u8, high_threshold: u8) -> Result<Mat>`<br>`canny_into(src, dst, low_threshold, high_threshold, scratch) -> Result<()>` | `rustcv.canny(src, low_threshold: int, high_threshold: int, *, dst: Mat \| None = None, scratch: ScratchBuf \| None = None) -> Mat \| None`<br>`rustcv.canny_into(src, dst: Mat, low_threshold: int, high_threshold: int, *, scratch: ScratchBuf \| None = None) -> None` | `cv2.Canny(image, threshold1, threshold2, edges=None, apertureSize=3, L2gradient=False) -> np.ndarray` — **Partial / Constrained** (`U8` 1ch only; thresholds clamped/validated `0..=255`; fixed 5×5 Gaussian + 3×3 Sobel + L1 norm) |
| `ThresholdType`: `Binary(u8)`, `Mean`, `Otsu` | `rustcv.ThresholdType.binary(thresh: int)`, `.mean()`, `.otsu()` | `cv2.THRESH_BINARY`, `cv2.THRESH_OTSU` (`THRESH_BINARY_INV`, `TRUNC`, `TOZERO` raise `NotImplementedError`) — **Partial / Constrained** |
| `threshold(src, kind: ThresholdType) -> Result<(Mat, u8)>`<br>`threshold_into(src, dst, kind: ThresholdType) -> Result<u8>` | `rustcv.threshold(src, kind: ThresholdType, *, dst: Mat \| None = None) -> tuple[Mat, int] \| int`<br>`rustcv.threshold_into(src, dst: Mat, kind: ThresholdType) -> int` | `cv2.threshold(src, thresh, maxval, type, dst=None) -> tuple[float, np.ndarray]` — **Partial / Constrained** (`U8` 1ch; `maxval` fixed at `255`; uses inclusive `px >= thresh`; return order swapped in `cv2` `(retval, dst)` vs native `(dst, thresh)`) |
| `clahe(src, clip_limit: f32, tile_grid_size: (i32, i32)) -> Result<Mat>`<br>`clahe_into(src, dst, clip_limit, tile_grid_size, scratch) -> Result<()>` | `rustcv.clahe(src, clip_limit: float = 2.0, tile_grid_size: tuple[int, int] = (8, 8), *, dst: Mat \| None = None, scratch: ScratchBuf \| None = None) -> Mat \| None`<br>`rustcv.clahe_into(src, dst: Mat, clip_limit: float = 2.0, tile_grid_size=(8, 8), *, scratch: ScratchBuf \| None = None) -> None` | `cv2.createCLAHE(clipLimit=40.0, tileGridSize=(8, 8))` -> `.apply(src, dst=None)` — **Partial / Constrained** (`U8` 1ch; `setClipLimit` / `setTilesGridSize` supported on `cv2.CLAHE` wrapper) |
| `ColorMap`: `Jet`, `Inferno`<br>`apply_color_map(src, colormap: ColorMap) -> Result<Mat>`<br>`apply_color_map_into(src, dst, colormap: ColorMap) -> Result<()>` | `rustcv.ColorMap.{Jet, Inferno}`<br>`rustcv.apply_color_map(src, colormap: ColorMap, *, dst: Mat \| None = None) -> Mat \| None`<br>`rustcv.apply_color_map_into(src, dst: Mat, colormap: ColorMap) -> None` | `cv2.COLORMAP_JET`, `cv2.COLORMAP_INFERNO` (others raise `NotImplementedError`)<br>`cv2.applyColorMap(src, colormap, dst=None) -> np.ndarray` — **Partial / Constrained** (`U8` 1ch -> BGR24) |

### 3.6 Image Pyramids (`imgproc::pyramid`)

| `RustCV` Rust Symbol & Signature | `rustcv` Native Python API | `rustcv.cv2` OpenCV Shim & Status |
| :--- | :--- | :--- |
| `pyr_down(src: &Mat) -> Result<Mat>`<br>`pyr_down_into(src, dst, scratch: &mut ScratchBuf) -> Result<()>` | `rustcv.pyr_down(src, *, dst: Mat \| None = None, scratch: ScratchBuf \| None = None) -> Mat \| None`<br>`rustcv.pyr_down_into(src, dst: Mat, *, scratch: ScratchBuf \| None = None) -> None` | `cv2.pyrDown(src, dst=None) -> np.ndarray` — **Partial / Constrained** (`U8` `HWC` 1/3/4ch; default 2× size `((rows+1)//2, (cols+1)//2)` only; custom `dstsize` rejected if non-matching) |
| `pyr_up(src: &Mat) -> Result<Mat>`<br>`pyr_up_into(src, dst, scratch: &mut ScratchBuf) -> Result<()>` | `rustcv.pyr_up(src, *, dst: Mat \| None = None, scratch: ScratchBuf \| None = None) -> Mat \| None`<br>`rustcv.pyr_up_into(src, dst: Mat, *, scratch: ScratchBuf \| None = None) -> None` | `cv2.pyrUp(src, dst=None) -> np.ndarray` — **Partial / Constrained** (`U8` `HWC` 1/3/4ch; `(rows*2, cols*2)` only) |

### 3.7 Histograms & Equalization (`imgproc::hist`)

| `RustCV` Rust Symbol & Signature | `rustcv` Native Python API | `rustcv.cv2` OpenCV Shim & Status |
| :--- | :--- | :--- |
| `calc_hist(src: &Mat) -> Result<[u32; 256]>`<br>`calc_hist_into(src, hist: &mut [u32; 256]) -> Result<()>`<br>`calc_hist_channel_into(src, channel: u8, hist: &mut [u32; 256]) -> Result<()>`<br>`calc_hist_view(view: &MatView<'_>) -> Result<[u32; 256]>`<br>`calc_hist_view_into(view, hist) -> Result<()>`<br>`calc_hist_view_channel_into(view, channel, hist) -> Result<()>` | **`[v0.1.0]`** `rustcv.calc_hist(src, *, dst: np.ndarray \| None = None) -> np.ndarray \| None` (`(256,)` `uint32`, 1ch `U8` `HWC`) + `rustcv.calc_hist_into(src, dst)`<br>**`[v0.1.0]`** `rustcv.calc_hist_channel(src, channel: int, *, dst: np.ndarray \| None = None) -> np.ndarray \| None` + `rustcv.calc_hist_channel_into(src, channel, dst)` (supports 1/3/4ch `U8` `HWC`)<br>**`[v0.2.0]`** `calc_hist_view` / `calc_hist_view_into` / `calc_hist_view_channel_into` (accepts `MatView` ROI directly) | `cv2.calcHist(images, channels, mask, histSize, ranges, hist=None) -> np.ndarray` (`(256, 1)` `float32`) — **Partial / Constrained** (single `U8` image, `mask=None`, single channel, `histSize=[256]`, `ranges=[0, 256]`; multi-D/masked histograms raise `NotImplementedError`) |
| `equalize_hist(src: &Mat) -> Result<Mat>`<br>`equalize_hist_into(src, dst) -> Result<()>` | `rustcv.equalize_hist(src, *, dst: Mat \| None = None) -> Mat \| None`<br>`rustcv.equalize_hist_into(src, dst: Mat) -> None` | `cv2.equalizeHist(src, dst=None) -> np.ndarray` — **Full Parity** (`U8` `HWC` 1ch; exact integer CDF rounding) |

### 3.8 Fused AI/VLA Preprocessing (`imgproc::blob`)

| `RustCV` Rust Symbol & Signature | `rustcv` Native Python API | `rustcv.cv2` OpenCV Shim & Status |
| :--- | :--- | :--- |
| `BlobResizeMode`:<br>`Resize` (default), `Letterbox { pad_color: Scalar }` | `rustcv.BlobResizeMode.resize()`<br>`rustcv.BlobResizeMode.letterbox(pad_color=Scalar.all(114))` | Not in `cv2` — **Native-Only Extension** |
| `BlobConfig { width: i32, height: i32, resize_mode: BlobResizeMode, interpolation: Interpolation, swap_rb: bool, scale: f32, mean: [f32; 3], std: [f32; 3], layout: TensorLayout, elem_type: ElementType }`<br>Presets: `BlobConfig::yolov8(w, h)`, `BlobConfig::imagenet(w, h)`, `BlobConfig::vla_clip(w, h)`<br>Builders: `with_resize_mode`, `with_interpolation`, `with_swap_rb`, `with_scale`, `with_mean`, `with_std`, `with_layout`, `with_elem_type` | `rustcv.BlobConfig(width, height, resize_mode=..., interpolation=..., swap_rb=..., scale=..., mean=..., std=..., layout=..., elem_type=...)`<br>`BlobConfig.yolov8(w=640, h=640)`<br>`BlobConfig.imagenet(w=224, h=224)`<br>`BlobConfig.vla_clip(w=224, h=224)`<br>(plus `.with_*()` builders) | Mapped partially via `cv2.dnn.blobFromImage(...)` — **Native-Only Extension** |
| `blob_from_image(src: &Mat, config: &BlobConfig) -> Result<(Mat, Option<LetterboxInfo>)>`<br>`blob_from_image_into(src, dst, config) -> Result<Option<LetterboxInfo>>` | `rustcv.blob_from_image(src, config: BlobConfig, *, dst: Mat \| None = None) -> tuple[Mat, LetterboxInfo \| None] \| LetterboxInfo \| None`<br>`rustcv.blob_from_image_into(src, dst: Mat, config: BlobConfig) -> LetterboxInfo \| None` (supports `F32`/`F16`, `CHW`/`HWC`, 1ch/3ch `U8` `HWC`) | `cv2.dnn.blobFromImage(image, scalefactor=1.0, size=..., mean=(0,0,0), swapRB=False, crop=False, ddepth=cv2.CV_32F)` -> returns `(1, C, H, W)` `np.ndarray` (`crop=True` or `ddepth != CV_32F` raises `NotImplementedError`) — **Partial / Constrained** |

### 3.9 2D Raster Drawing & Text (`imgproc::drawing`)

| `RustCV` Rust Symbol & Signature | `rustcv` Native Python API | `rustcv.cv2` OpenCV Shim & Status |
| :--- | :--- | :--- |
| `rectangle(mat: &mut Mat, rect: Rect, color: Scalar, thickness: i32)` | `rustcv.rectangle(mat, rect: Rect \| tuple, color: Scalar \| tuple, thickness: int = 1) -> None` | `cv2.rectangle(img, pt1, pt2, color, thickness=1)` (and `(img, rec, color, thickness=1)`) — **Partial / Constrained** (`U8` `HWC` 1/3ch; `lineType`/`shift` ignored or default) |
| `line(mat: &mut Mat, pt1: Point, pt2: Point, color: Scalar, thickness: i32)` | `rustcv.line(mat, pt1, pt2, color, thickness: int = 1) -> None` | `cv2.line(img, pt1, pt2, color, thickness=1)` — **Partial / Constrained** (`U8` `HWC` 1/3ch) |
| `circle(mat: &mut Mat, center: Point, radius: i32, color: Scalar, thickness: i32)` | `rustcv.circle(mat, center, radius: int, color, thickness: int = 1) -> None` | `cv2.circle(img, center, radius, color, thickness=1)` (`cv2.FILLED = -1`) — **Partial / Constrained** (`U8` `HWC` 1/3ch) |
| `polylines(mat: &mut Mat, pts: &[Point], is_closed: bool, color: Scalar, thickness: i32)` | `rustcv.polylines(mat, pts: Sequence[Point \| tuple], is_closed: bool, color, thickness: int = 1) -> None` | `cv2.polylines(img, pts, isClosed, color, thickness=1)` (`pts` list of `(N, 2)` or `(N, 1, 2)` arrays) — **Partial / Constrained** (`U8` `HWC` 1/3ch) |
| `put_text(mat: &mut Mat, text: &str, org: Point, font_scale: f32, color: Scalar)` | `rustcv.put_text(mat, text: str, org, font_scale: float, color) -> None` (built-in 5×7 printable ASCII `32..=126`) | `cv2.putText(img, text, org, fontFace, fontScale, color, thickness=1)` — **Partial / Constrained** (always uses built-in 5×7 ASCII bitmap font; `fontFace`/`thickness`/`bottomLeftOrigin` ignored) |
| `#[cfg(feature = "ttf-font")]`:<br>`Font::from_bytes(bytes: Vec<u8>) -> Result<Self>`<br>`Font::from_file(path: impl AsRef<Path>) -> Result<Self>`<br>`put_text_with_font(mat: &mut Mat, text: &str, org: Point, font_scale: f32, color: Scalar, font: &Font)` | **`[v0.2.0]`** `rustcv.Font.from_bytes(data: bytes) -> Font`<br>`rustcv.Font.from_file(path: str \| PathLike) -> Font`<br>`rustcv.put_text_with_font(mat, text: str, org, font_scale: float, color, font: Font) -> None` (enabled when wheel builds with `ttf-font` feature) | No `cv2.putText` TrueType equivalent (OpenCV requires `freetype` contrib module) — **Native-Only Extension** |

---

## 4. Image Codecs Subsystem (`imgcodecs`) `[v0.1.0]`

Verified against `rustcv/src/imgcodecs/mod.rs` (`feature = "imgcodecs"`). All codecs support PNG, JPEG, and BMP containers, automatically apply EXIF orientation (`1`–`8`), enforce 4-stage decompression-bomb defense, handle arbitrary padded `Mat.step` strides during encoding, and automatically strip the alpha channel when encoding 4-channel `BGRA32` to JPEG.

| `RustCV` Rust Symbol & Signature | `rustcv` Native Python API | `rustcv.cv2` OpenCV Shim & Status |
| :--- | :--- | :--- |
| `ImageFormat` (`#[non_exhaustive]`): `Png`, `Jpeg`, `Bmp` | `rustcv.ImageFormat.{Png, Jpeg, Bmp}` | Extension string `".png"`, `".jpg"`, `".jpeg"`, `".bmp"` in `cv2.imencode` — **Partial / Constrained** (WebP/TIFF/EXR/AVIF unsupported) |
| `ImageDecodeLimits { pub max_width: u32, pub max_height: u32, pub max_alloc_bytes: u64 }`<br>Defaults: `16_384 × 16_384`, `512 MiB`<br>`with_max_dimensions`, `with_max_alloc_bytes` | `rustcv.ImageDecodeLimits(max_width=16384, max_height=16384, max_alloc_bytes=512*1024*1024)` | Not exposed as an explicit `cv2` argument (defaults still protect `cv2.imread`/`imdecode` silently) — **Native-Only Extension** |
| `ImreadMode` (`#[non_exhaustive]`): `Color` (BGR24), `Grayscale` (1ch Rec. 709 luma), `Unchanged` (1/3/4ch U8; 16-bit down-converted to 8-bit) | `rustcv.ImreadMode.{Color, Grayscale, Unchanged}` | `cv2.IMREAD_COLOR`, `cv2.IMREAD_GRAYSCALE`, `cv2.IMREAD_UNCHANGED` (`IMREAD_ANYDEPTH`/`ANYCOLOR` raise `NotImplementedError` or down-convert to `U8`) — **Partial / Constrained** |
| `imread<P: AsRef<Path>>(path: P) -> Result<Mat>`<br>`imread_with_mode<P>(path, mode) -> Result<Mat>`<br>`imread_with_limits<P>(path, mode, limits) -> Result<Mat>` | `rustcv.imread(path: str \| PathLike, mode=ImreadMode.Color, limits: ImageDecodeLimits \| None = None) -> Mat` | `cv2.imread(filename, flags=cv2.IMREAD_COLOR) -> np.ndarray \| None` (Note: `rustcv.imread` raises on I/O/codec error whereas `cv2.imread` returns `None` on missing/corrupt file per OpenCV convention) — **Partial / Constrained** |
| `imdecode(buf: &[u8], mode: ImreadMode) -> Result<Mat>`<br>`imdecode_with_limits(buf: &[u8], mode, limits) -> Result<Mat>` | `rustcv.imdecode(buf: Buffer \| bytes, mode=ImreadMode.Color, limits: ImageDecodeLimits \| None = None) -> Mat` | `cv2.imdecode(buf, flags) -> np.ndarray \| None` — **Partial / Constrained** |
| `imwrite<P: AsRef<Path>>(path: P, mat: &Mat) -> Result<()>` | `rustcv.imwrite(path: str \| PathLike, mat: Mat \| Buffer) -> None` | `cv2.imwrite(filename, img, params=None) -> bool` (`params` encoder quality flags unsupported/ignored or raise `NotImplementedError` if non-empty) — **Partial / Constrained** |
| `imencode(format: ImageFormat, mat: &Mat) -> Result<Vec<u8>>` | `rustcv.imencode(format: ImageFormat \| str, mat: Mat \| Buffer) -> bytes` | `cv2.imencode(ext, img, params=None) -> tuple[bool, np.ndarray]` (`uint8` 1D buffer) — **Partial / Constrained** (`.png`, `.jpg`/`.jpeg`, `.bmp` only) |

---

## 5. Video Capture, Camera HAL, and Simulation Subsystem (`videoio`, `rustcv-camera`, `rustcv-simulation`) **`[v0.1.0]`**

> **Milestone Note**: All hardware capture types and methods in Section 5 (`VideoCapture`, `Camera`, `CameraConfig`, `CameraControls`, `CancelHandle`, `rustcv.simulation.SimulatedCamera`, and hardware `cv2.VideoCapture`) ship directly in **`v0.1.0`**. Offline video file/URL `cv2.VideoCapture(path)` and `cv2.VideoWriter` remain `NotImplementedError` until `v0.3.0`.

Verified against `rustcv/src/videoio/mod.rs`, `rustcv-camera/src/{lib,camera,config,error,frame,pixel_format}.rs`, `rustcv-camera/src/hal/{mod,controls,device,frame_slot}.rs`, and `rustcv-simulation/src/lib.rs`.

### 5.1 High-Level Capture (`VideoCapture` & `Camera`) **`[v0.1.0]`**

| `RustCV` Rust Symbol & Signature | `rustcv` Native Python API | `rustcv.cv2` OpenCV Shim & Status |
| :--- | :--- | :--- |
| `VideoCapture::list_devices() -> Result<Vec<DeviceInfo>>`<br>`VideoCapture::permission_status() -> PermissionStatus`<br>`VideoCapture::request_permission() -> PermissionStatus` | **`[v0.1.0]`** `rustcv.list_devices() -> list[DeviceInfo]`<br>`rustcv.permission_status() -> PermissionStatus`<br>`rustcv.request_permission() -> PermissionStatus` (also on `VideoCapture` / `Camera`) | Not in `cv2` — **Native-Only Extension** |
| `VideoCapture::new(index: u32) -> Result<Self>`<br>`VideoCapture::with_config(index: u32, config: CameraConfig) -> Result<Self>`<br>`VideoCapture::open_by_id(id: &str, config: CameraConfig) -> Result<Self>`<br>`VideoCapture::from_backend<B>(backend, device, config) -> Result<Self>`<br>`VideoCapture::from_source(...)` *(deprecated in `0.4.0`)* | **`[v0.1.0]`** `rustcv.VideoCapture(index_or_id: int \| str \| None = None, config: CameraConfig \| None = None)`<br>`VideoCapture.open_by_id(id: str, config: CameraConfig \| None = None)`<br>`VideoCapture.from_simulated(sim: rustcv.simulation.SimulatedCamera, config: CameraConfig \| None = None)`<br>(`from_source` / `FrameSource` NOT exposed) | **`[v0.1.0]`** `cv2.VideoCapture(index, apiPreference=cv2.CAP_ANY)` — **Partial / Constrained** (integer device index or hardware ID only; video file paths & RTSP/HTTP URLs raise `NotImplementedError` until `v0.3.0`) |
| `VideoCapture::release(&mut self)`<br>`VideoCapture::read(&mut self, mat: &mut Mat) -> Result<bool>`<br>`VideoCapture::set_resolution(&mut self, width, height) -> Result<()>`<br>`VideoCapture::cancel_handle(&self) -> Option<CancelHandle>`<br>`VideoCapture::controls(&mut self) -> Option<&mut dyn CameraControls>`<br>`VideoCapture::stats(&self) -> Option<StreamStats>`<br>`VideoCapture::is_opened(&self) -> bool`<br>`VideoCapture::get_width(&self) -> i32`, `get_height(&self) -> i32` | **`[v0.1.0]`** `.release()`, `.read(dst: Mat \| None = None) -> tuple[bool, Mat] \| bool` (`bool` when `dst` is passed; `(bool, Mat)` when `dst is None`), `.set_resolution(width, height)`, `.cancel_handle() -> CancelHandle \| None`, `.controls -> CameraControls \| None`, `.stats() -> StreamStats \| None`, `.is_opened() -> bool`, `.width -> int`, `.height -> int` (plus `with VideoCapture(...) as cap:` context manager) | **`[v0.1.0]`** `.release()`, `.read(image=None) -> tuple[bool, np.ndarray \| None]`, `.isOpened()`, `.get(propId)` / `.set(propId, value)` for `CAP_PROP_FRAME_WIDTH`, `CAP_PROP_FRAME_HEIGHT`, `CAP_PROP_FPS` (read), plus the 7 `CameraControls`-backed props (`CAP_PROP_EXPOSURE`, `CAP_PROP_GAIN`, `CAP_PROP_AUTO_EXPOSURE`, `CAP_PROP_AUTOFOCUS`, `CAP_PROP_FOCUS`, `CAP_PROP_AUTO_WB`, `CAP_PROP_WB_TEMPERATURE`) — **Partial / Constrained** (unsupported `CAP_PROP_*` IDs, `grab`/`retrieve`, and file seek props raise `NotImplementedError`) |
| `Camera<B = PlatformBackend>`:<br>`list_devices`, `permission_status`, `request_permission`, `open(index)`, `open_with(index, config)`, `open_by_id(id, config)`, `from_backend(backend, device, config)`, `is_streaming()`, `set_resolution(w, h)` *(with atomic rollback)*, `next_frame() -> Result<Frame<'_>>`, `read_decoded(&mut Mat) -> Result<bool>`, `cancel_handle()`, `controls()`, `stats()`, `config() -> &ResolvedConfig`, `width()`, `height()`, `pixel_format()`, `backend()`, `backend_mut()` | **`[v0.1.0]`** `rustcv.Camera(index_or_id=0, config=None)`<br>`.open(...)`, `.open_by_id(...)`, `.from_simulated(sim: rustcv.simulation.SimulatedCamera, config=None)`, `.is_streaming`, `.set_resolution(w, h)`, `.next_frame() -> OwnedFrame` *(or context-managed borrowed frame view)*, `.read_decoded(dst: Mat \| None = None) -> tuple[bool, Mat] \| bool` (`bool` when `dst` is passed; `(bool, Mat)` when `dst is None`), `.cancel_handle()`, `.controls`, `.stats()`, `.config -> ResolvedConfig`, `.width`, `.height`, `.pixel_format` | No `cv2.Camera` — **Native-Only Extension** (Python `next_frame()` returns `OwnedFrame` or scoped `Frame` because Python cannot hold Rust `&mut self` borrows across statements without runtime guards) |

### 5.2 Camera Configuration, HAL Types, Frames, Controls & Simulation **`[v0.1.0]`**

| `RustCV` Rust Symbol & Signature | `rustcv` Native Python API | `rustcv.cv2` OpenCV Shim & Status |
| :--- | :--- | :--- |
| `CameraConfig`: `new()`, `resolution(w, h)`, `fps(fps)`, `max_fps()`, `pixel_format(pf)`, `buffer_count(n)` *(default 5)*, `timeout(Duration)`, `decode_limits(FrameDecodeLimits)`, `requested_width()`, `requested_height()`, `is_max_fps()`, `target_fps()`, `requested_pixel_format()`, `requested_buffer_count()`, `timeout_duration()`, `decode_limits_config()` | `rustcv.CameraConfig(width=None, height=None, fps=None, max_fps=False, pixel_format=None, buffer_count=5, timeout_s=None, decode_limits=None)` + fluent `.resolution(w, h)`, `.fps(fps)`, `.max_fps()`, `.pixel_format(pf)`, `.buffer_count(n)`, `.timeout(seconds)`, `.decode_limits(limits)` + properties | Mapped from `cap.set(CAP_PROP_*)` where supported — **Native-Only Extension** |
| `ResolvedConfig { pub width: u32, pub height: u32, pub fps: u32, pub pixel_format: PixelFormat, pub buffer_count: u32 }` | `rustcv.ResolvedConfig` (`.width`, `.height`, `.fps`, `.pixel_format`, `.buffer_count`) | Queryable via `cap.get(...)` — **Native-Only Extension** |
| `FrameDecodeLimits { pub max_width: u32, pub max_height: u32, pub max_output_bytes: usize }` *(default `16_384 × 16_384`, `256 MiB`)* | `rustcv.FrameDecodeLimits(max_width=16384, max_height=16384, max_output_bytes=256*1024*1024)` | Not in `cv2` — **Native-Only Extension** |
| `PixelFormat`: `Mjpeg`, `Yuyv`, `Nv12`, `Bgr24`, `Rgb24`, `Bgra32`, `Y16` *(reserved)*, `P010` *(reserved)*, `Other(u32)`<br>`from_fourcc`, `to_fourcc`, `fourcc_str`<br>`fcc::{MJPEG, YUYV, NV12, BGR24, RGB24, BGRA32, Y16, P010}` | **`[v0.1.0]`** `rustcv.PixelFormat.{Mjpeg, Yuyv, Nv12, Bgr24, Rgb24, Bgra32, Y16, P010}`, `PixelFormat.from_fourcc(code)`, `.to_fourcc()`, `.fourcc_str()`, `rustcv.fcc` constants | `cv2.VideoWriter_fourcc(...)` & `cv2.VideoWriter`: **Not Implemented (`NotImplementedError`)** (see [`./04-opencv-gaps-and-platform-matrix.md`](./04-opencv-gaps-and-platform-matrix.md)) — **Not Implemented (`cv2`)** |
| `Frame<'a>` / `OwnedFrame`:<br>`data()`, `width()`, `height()`, `stride()`, `pixel_format()`, `sequence()`, `timestamp_us()`, `sensor_timestamp_us()`, `host_arrival_timestamp_us()`, `clock_domain()`, `color_space()`, `color_range()`, `metadata() -> Option<FrameMetadata>`, `to_owned()`, `decode_into(&mut Mat)`, `decode_into_with_limits(&mut Mat, limits)`, `decode_bgr() -> Result<Mat>` | `rustcv.OwnedFrame` (`.data -> memoryview/bytes`, `.width`, `.height`, `.stride`, `.pixel_format`, `.sequence`, `.timestamp_us`, `.sensor_timestamp_us`, `.host_arrival_timestamp_us`, `.clock_domain`, `.color_space`, `.color_range`, `.metadata -> FrameMetadata \| None`, `.decode(dst=None, limits=None) -> Mat`) | Not in `cv2` — **Native-Only Extension** |
| `ClockDomain` (`#[non_exhaustive]`): `Monotonic`, `StreamRelative`, `HardwareSync`, `Unknown`<br>`FrameMetadata { pub exposure_time_us: Option<u64>, pub gain: Option<f32>, pub rolling_shutter_readout_us: Option<u32> }`<br>`StreamStats { pub frames_delivered: u64, pub frames_dropped: u64, pub decode_errors: u64, pub last_sequence: Option<u64>, pub last_host_arrival_us: u64 }` | `rustcv.ClockDomain.{Monotonic, StreamRelative, HardwareSync, Unknown}`<br>`rustcv.FrameMetadata`<br>`rustcv.StreamStats` | Not in `cv2` — **Native-Only Extension** |
| `CancelHandle`: `new()`, `cancel()`, `is_cancelled()`, `reset()` *(plus internal `register_waker`)* | `rustcv.CancelHandle()` (`.cancel()`, `.is_cancelled()`, `.reset()`) — safe to share across Python threads to unblock `read()` / `next_frame()` | Not in `cv2` — **Native-Only Extension** |
| `CameraControls` trait:<br>`set_auto_exposure`, `auto_exposure`, `set_exposure_us`, `exposure_us`, `set_gain`, `gain`, `set_auto_focus`, `set_focus`, `set_auto_white_balance`, `set_white_balance_kelvin` | `rustcv.CameraControls` wrapper returned by `cap.controls` / `cam.controls` (matching method names; raises `ControlNotSupportedError` when unsupported by OS/device) | Bridged partially via `cv2.VideoCapture.get/set(CAP_PROP_*)` — **Native-Only Extension** |
| `DeviceInfo { index, name, id, bus_info, supported_modes }`<br>`CameraMode { width, height, min_fps, max_fps, pixel_format }`<br>`PermissionStatus` (`#[non_exhaustive]`): `Granted`, `Denied`, `NotDetermined`, `Restricted` | `rustcv.DeviceInfo`, `rustcv.CameraMode`, `rustcv.PermissionStatus.{Granted, Denied, NotDetermined, Restricted}` | Not in `cv2` — **Native-Only Extension** |
| `CameraBackend` trait, `RawFrame<'a>`, `FrameSlot<T>`, `PlatformBackend`, `monotonic_now_us()` | **Rust-Only / Internal** — Drives `PlatformBackend` (V4L2 / AVFoundation / MSMF) and `SimulatedCamera` inside `rustcv._core` | Not in `cv2` — **Rust-Only / Internal** |
| `rustcv_simulation`: `Pattern::{SolidBgr(u8, u8, u8), ColorBars, Checkerboard { tile_size }}`<br>`SimulatedCamera`: `new(w, h)`, `with_pixel_format`, `with_row_padding`, `with_pattern`, `with_fps`, `with_max_frames`, `set_resolution`, `width`, `height`, `pixel_format`, `sequence`, `next_frame` | **`[v0.1.0]`** `rustcv.simulation.Pattern` & `rustcv.simulation.SimulatedCamera` (exposed behind the `simulation` Cargo feature for hardware-free Python CI) | Can back `VideoCapture.from_simulated(...)` / `Camera.from_simulated(...)` in tests — **Native-Only Extension** |

---

## 6. HighGUI Windowing Subsystem (`highgui`) **`[v0.1.0]`**

> **Milestone Note**: All `highgui` symbols (`imshow`, `wait_key`, `is_window_open`, `destroy_window`, `destroy_all_windows`, `KEY_*`, and `cv2.imshow` / `cv2.waitKey` / `cv2.destroy*`) ship directly in **`v0.1.0`** (with lazy runtime display-library loading on Linux so headless Docker containers never fail on `import rustcv`).

Verified against `rustcv/src/highgui/mod.rs` (`feature = "highgui"` and non-`wasm32`). Backed by `minifb` (`0.28`). Requires main-thread execution on all platforms (`GUI_THREAD` affinity check returns `WindowError`).

| `RustCV` Rust Symbol & Signature | `rustcv` Native Python API | `rustcv.cv2` OpenCV Shim & Status |
| :--- | :--- | :--- |
| `KEY_BACKSPACE = 8`, `KEY_TAB = 9`, `KEY_ENTER = 13`, `KEY_ESCAPE = 27`, `KEY_SPACE = 32`, `KEY_LEFT = 81`, `KEY_UP = 82`, `KEY_RIGHT = 83`, `KEY_DOWN = 84` | **`[v0.1.0]`** `rustcv.KEY_BACKSPACE`, `KEY_TAB`, `KEY_ENTER`, `KEY_ESCAPE`, `KEY_SPACE`, `KEY_LEFT`, `KEY_UP`, `KEY_RIGHT`, `KEY_DOWN` | Standard ASCII / GTK-X11 codes returned by `cv2.waitKey` — **Full Parity** (note letters always return lowercase ASCII `97..=122`, edge-triggered `KeyRepeat::No`) |
| `imshow(winname: &str, mat: &Mat) -> Result<()>` | **`[v0.1.0]`** `rustcv.imshow(winname: str, mat: Mat \| Buffer) -> None` (`U8` `HWC` 1/3/4ch) | **`[v0.1.0]`** `cv2.imshow(winname, mat) -> None` — **Partial / Constrained** (`U8` only; main-thread required) |
| `wait_key(delay: i32) -> Result<i32>` | **`[v0.1.0]`** `rustcv.wait_key(delay: int = 0) -> int` (`delay == 1` non-blocking poll; closing last window returns `KEY_ESCAPE = 27`) | **`[v0.1.0]`** `cv2.waitKey(delay=0) -> int` — **Partial / Constrained** (edge-triggered keys; returns `27` when last window closes; returns `-1` immediately if no windows exist) |
| `is_window_open(winname: &str) -> Result<bool>` | **`[v0.1.0]`** `rustcv.highgui.is_window_open(winname: str) -> bool` (re-exported as `rustcv.is_window_open`) | `cv2.getWindowProperty`: **Not Implemented (`NotImplementedError`)** — migrate to `rustcv.highgui.is_window_open(winname)` (see [`./04-opencv-gaps-and-platform-matrix.md`](./04-opencv-gaps-and-platform-matrix.md)) — **Not Implemented (`cv2`)** |
| `destroy_window(winname: &str) -> Result<()>`<br>`destroy_all_windows() -> Result<()>` | **`[v0.1.0]`** `rustcv.destroy_window(winname: str) -> None`<br>`rustcv.destroy_all_windows() -> None` | **`[v0.1.0]`** `cv2.destroyWindow(winname) -> None`<br>`cv2.destroyAllWindows() -> None` — **Full Parity** (main-thread required) |

---

## 7. Concrete Usage Examples: Idiomatic `rustcv` vs. `rustcv.cv2` Migration

### 7.1 Zero-Allocation `MatPool`, `dst=` Reuse, Fused `BlobConfig.yolov8`, and CPU DLPack v1.0 (`rustcv` Native)

```python
import threading
import time
import torch
import rustcv as rcv

# Configure bounded multi-core Rayon execution (e.g., 4 workers, >= 640x480 frames).
rcv.set_parallel_config(rcv.ParallelConfig(num_threads=4))

# Open hardware camera 0 with explicit config and decode limits.
cfg = rcv.CameraConfig().resolution(1280, 720).fps(30).timeout(2.0)
cam = rcv.Camera(0, cfg)
cancel = cam.cancel_handle()

# Optional: configure manual exposure/gain if supported by hardware.
if cam.controls is not None:
    cam.controls.set_auto_exposure(False)
    cam.controls.set_exposure_us(8000)

# Pre-warm a bounded buffer pool and pre-allocate steady-state destination Mats.
pool = rcv.MatPool(max_pooled=4)
pool.prewarm(2, 720, 1280, 3, rcv.ElementType.U8)

blob_cfg = rcv.BlobConfig.yolov8(640, 640).with_elem_type(rcv.ElementType.F16)
blob_dst = rcv.Mat.chw(640, 640, 3, rcv.ElementType.F16)
meter = rcv.TickMeter()

# Stop capture cleanly from another thread after 5 seconds.
if cancel is not None:
    threading.Timer(5.0, cancel.cancel).start()

try:
    with pool.acquire(720, 1280, 3, rcv.ElementType.U8) as frame_mat:
        while True:
            meter.start()
            ok = cam.read_decoded(dst=frame_mat)  # returns bool when dst is provided
            if not ok:
                break

            # Single-pass letterbox + BGR->RGB + /255 + F16 + HWC->CHW into blob_dst (0 allocs).
            # Returns LetterboxInfo | None directly when `dst` is provided (or via `blob_from_image_into`).
            lb_info = rcv.blob_from_image(frame_mat, blob_cfg, dst=blob_dst)

            # Zero-copy CPU DLPack v1.0 handoff into PyTorch ([3, 640, 640] torch.float16).
            tensor = torch.from_dlpack(blob_dst).unsqueeze(0)
            # ... run model inference on `tensor` ...

            # Map a detected box from 640x640 blob coordinates back to 1280x720 source space.
            if lb_info is not None:
                src_box = lb_info.map_rect_to_src(rcv.Rect(100, 120, 80, 140))
                rcv.rectangle(frame_mat, src_box, rcv.Scalar(0, 255, 0), thickness=2)

            meter.stop()
except rcv.CameraCancelledError:
    print(f"Stopped cleanly at {meter.get_fps():.1f} FPS (SIMD={rcv.simd_backend()})")
```

### 7.2 Drop-In OpenCV Migration (`rustcv.cv2`)

```python
# Replace `import cv2` with `import rustcv.cv2 as cv2`
import rustcv.cv2 as cv2

img = cv2.imread("input.jpg", cv2.IMREAD_COLOR)
if img is None:
    raise FileNotFoundError("input.jpg")

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
resized = cv2.resize(gray, (640, 480), interpolation=cv2.INTER_LINEAR)
_, binary = cv2.threshold(resized, 0, 255, cv2.THRESH_OTSU)
edges = cv2.Canny(binary, 40, 120)

cv2.imshow("RustCV Edge Preview", edges)
key = cv2.waitKey(0)
if key == 27:
    cv2.destroyAllWindows()
```

### 7.3 Explicit `NotImplementedError` Boundary Example

Legacy or out-of-scope OpenCV calls fail loudly with actionable guidance instead of silently misbehaving:

```python
import rustcv.cv2 as cv2

try:
    cap = cv2.VideoCapture("video.mp4")
except NotImplementedError as exc:
    # Message directs users to image sequences (`cv2.imread`), live cameras (`VideoCapture(0)`),
    # or external demuxers (PyAV / decord) feeding `rustcv.Mat` / `rustcv.from_dlpack`.
    print(exc)
```

For the full catalog of unsupported `cv2` APIs, behavioral differences, OS camera backend constraints, and verified benchmark baselines, see [`./04-opencv-gaps-and-platform-matrix.md`](./04-opencv-gaps-and-platform-matrix.md).
