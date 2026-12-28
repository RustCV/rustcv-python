# OpenCV Compatibility Gaps, Platform/Hardware Matrix & Verified Benchmark Baselines

**Project**: `rustcv-python` (PyPI package: `rustcv`)
**Upstream Core**: [`RustCV`](https://github.com/RustCV/RustCV) (`Cargo.toml` declares `version = "0.5.0"`, `edition = "2021"`, `rust-version = "1.88"` on `main`, in pre-publish cross-platform QA freeze awaiting explicit `v0.5.0` tag and crates.io publication)
**License**: `MIT OR Apache-2.0` — Author: **Leon Li** (`https://liyang.me`)

> **Navigation**: [Documentation Index](./README.md) · [01 Product Strategy](./01-product-strategy.md) · [02 Architecture](./02-architecture.md) · [03 API Inventory & Parity](./03-api-inventory-and-parity.md) · **04 OpenCV Gaps & Platform Matrix** · [05 Roadmap](./05-roadmap.md) · [06 Engineering Governance](./06-engineering-governance.md)

---

## Executive Summary

`rustcv-python` provides a dual-layer Python API over a single compiled `PyO3` extension (`rustcv._core`): an idiomatic, strongly typed `rustcv` native API and a pure-Python OpenCV migration shim (`rustcv.cv2`). Because `RustCV` is a focused, pure-Rust vision and robotics engine rather than a monolithic port of OpenCV's 2,500+ C++ modules, adopting `rustcv.cv2` requires total transparency regarding:

1. **What is intentionally absent or unimplemented** (raising explicit, actionable `NotImplementedError` rather than silently degrading or stubbing fake behavior).
2. **Exact semantic and numerical differences** in supported operators (`U8`/`HWC` constraints, `Canny` L1 Sobel + `u8` thresholds, `BoxBlur` odd `ksize`, `GaussianBlur` fixed binomial kernels, `Resize` pixel-center mapping, `Threshold` inclusive `>=`, `HighGUI` `minifb` main-thread affinity, and `imgcodecs` EXIF/16-bit handling).
3. **Platform, OS camera backend, and SIMD hardware guarantees** across Linux (`V4L2`), macOS (`AVFoundation`), Windows (`MediaFoundation`), `x86_64` (`AVX2`), `aarch64` (`NEON`), `riscv64gc` (`scalar`), and `wasm32` (`+simd128`, excluded from PyPI Python wheels).
4. **Verified benchmark baselines** (Apple M4 `neon` Criterion + Dual-Track OpenCV `5.1.0` benchmarks and 3-platform camera QA telemetry) versus **explicitly pending measurements** (Linux `x86_64` `AVX2` 24T `imgproc` benchmarks and `rustcv._core` PyO3 FFI boundary overhead).

---

## 1. Explicit OpenCV (`cv2`) Compatibility Gaps & `NotImplementedError` Catalog

### 1.1 `NotImplementedError` Design Pattern in `rustcv.cv2`

Every unsupported function, class, or flag combination exposed through `rustcv.cv2` follows a strict **fail-loud migration contract**:

- **Never silently ignore unsupported flags or parameters**: For example, calling `rustcv.cv2.resize(..., interpolation=cv2.INTER_CUBIC)` or `rustcv.cv2.threshold(..., cv2.THRESH_TOZERO)` MUST raise `NotImplementedError` rather than silently falling back to `INTER_LINEAR` or `THRESH_BINARY`.
- **Never return dummy empty results**: Unimplemented features such as `cv2.VideoWriter` or `cv2.createTrackbar` MUST raise `NotImplementedError` immediately at call time.
- **Actionable diagnostic messages**: Every `NotImplementedError` message follows a uniform template naming:
  1. The exact `cv2` symbol, parameter, or flag requested;
  2. The `rustcv` architectural reason or scope boundary; and
  3. The concrete `rustcv` native alternative or recommended Python ecosystem companion (`av`, `decord`, `onnxruntime`, `torch`, `scipy`, `scikit-image`, `pupil-apriltags`).

```python
# Illustrative pattern inside rustcv/cv2.py
def VideoWriter(*args, **kwargs):
    raise NotImplementedError(
        "rustcv.cv2.VideoWriter is not implemented: RustCV targets live hardware "
        "camera capture (rustcv-camera) and image codecs (PNG/JPEG/BMP) without "
        "container video muxing/encoding. Use PyAV (`av.open(..., 'w')`) or "
        "`imageio[ffmpeg]` with zero-copy NumPy buffers (`np.asarray(mat)`)."
    )
```

### 1.2 Unimplemented OpenCV Subsystems

| OpenCV (`cv2`) Subsystem & Key APIs | Status in `RustCV` / `rustcv-python` | Explicit `NotImplementedError` Scope | Recommended Migration Path |
| :--- | :--- | :--- | :--- |
| **Video File & Network Stream I/O**: `VideoCapture(str)` (`.mp4`, `.mkv`, `.avi`, `rtsp://`), `VideoWriter`, `VideoWriter_fourcc` | Not implemented (`rustcv::videoio::VideoCapture`—included in **`v0.1.0`**—opens hardware cameras via `u32` index, `open_by_id(&str, cfg)`, or `from_backend`; `VideoWriter`, `VideoWriter_fourcc`, and file/URL `VideoCapture(str)` await `v0.3.0`) | Passing a non-integer file path/URL to `cv2.VideoCapture(...)` (unless mapped to a device path like `"/dev/video0"` on Linux), and all `cv2.VideoWriter` / `cv2.VideoWriter_fourcc` calls | Use **PyAV (`av`)**, **`decord`**, or **`imageio-ffmpeg`** for file/RTSP decoding/encoding, passing decoded frames via `rustcv.Mat.from_numpy(arr)` or exporting via `np.asarray(mat)`; for deterministic synthetic/replay streams, use `rustcv.simulation.SimulatedCamera` or implement `CameraBackend` |
| **HighGUI Interactive Widgets & Flags**: `namedWindow(flags)`, `resizeWindow`, `moveWindow`, `setWindowTitle`, `getWindowProperty`, `setWindowProperty`, `createTrackbar`, `getTrackbarPos`, `setTrackbarPos`, `setMouseCallback`, `selectROI` | Not implemented (`rustcv::highgui`—included in **`v0.1.0`**—wraps `minifb` for lightweight `imshow`/`waitKey`/`destroyWindow`/`destroyAllWindows` preview + keyboard polling only; `getWindowProperty` remains unimplemented) | Window-layout/property getters and setters (`getWindowProperty` / `setWindowProperty`), trackbars, mouse callbacks, and interactive ROI selectors | Use **PyQt6 / PySide6**, **DearPyGui**, or **tkinter** for interactive GUI tooling; use `rustcv.highgui.is_window_open(name)` instead of `getWindowProperty(..., WND_PROP_VISIBLE)` |
| **Morphology & Connected Components**: `erode`, `dilate`, `morphologyEx`, `getStructuringElement`, `connectedComponents`, `connectedComponentsWithStats`, `distanceTransform`, `watershed`, `grabCut` | Not implemented | All morphological kernel and region-segmentation functions | Use **`scipy.ndimage`** or **`scikit-image` (`skimage.morphology`, `skimage.measure`)** on zero-copy `np.asarray(mat)` views |
| **Contours & Shape Descriptors**: `findContours`, `drawContours`, `contourArea`, `arcLength`, `approxPolyDP`, `boundingRect`, `minAreaRect`, `minEnclosingCircle`, `convexHull`, `moments`, `HuMoments` | Not implemented | All topological contour extraction and geometry-fitting APIs | Use **`skimage.measure.find_contours` / `regionprops`** or **`shapely`** on zero-copy NumPy masks |
| **Classical Feature Detectors & Optical Flow**: `SIFT_create`, `ORB_create`, `AKAZE_create`, `BRISK_create`, `FastFeatureDetector`, `goodFeaturesToTrack`, `BFMatcher`, `FlannBasedMatcher`, `calcOpticalFlowPyrLK`, `calcOpticalFlowFarneback` | Not implemented | Keypoint extraction, binary/float descriptors, feature matchers, and dense/sparse optical flow | Use **`kornia.feature`**, **`skimage.feature`**, or learned ONNX/PyTorch extractors (e.g., SuperPoint + LightGlue) fed via `mat.__dlpack__()` |
| **Hough & Template Matching**: `HoughLines`, `HoughLinesP`, `HoughCircles`, `matchTemplate`, `floodFill`, `inpaint` | Not implemented | Hough parameter-space accumulators, template correlation, flood-fill, and inpainting | Use **`skimage.transform`** / **`skimage.feature.match_template`** or PyTorch correlation via DLPack |
| **Additional Spatial Filters & Adaptive Threshold**: `bilateralFilter`, `medianBlur`, `Laplacian`, `Scharr`, `filter2D`, `sepFilter2D`, `adaptiveThreshold` (`ADAPTIVE_THRESH_MEAN_C`, `ADAPTIVE_THRESH_GAUSSIAN_C`) | Not implemented (only `gaussian_blur`, `box_blur`, `sharpen`, `sobel`, `canny`, and global `threshold` exist) | Non-listed filter kernels and local-window `adaptiveThreshold` | Use **`scipy.ndimage`** / **`kornia.filters`**; note `rustcv.imgproc.sharpen` covers the fixed 3×3 4-neighbor Laplacian kernel `[0, -1, 0; -1, 5, -1; 0, -1, 0]` |
| **Camera Calibration, PnP & Stereo**: `calibrateCamera`, `findChessboardCorners`, `initUndistortRectifyMap`, `undistort`, `solvePnP`, `solvePnPRansac`, `Rodrigues`, `projectPoints`, `findHomography`, `findEssentialMat`, `findFundamentalMat`, `stereoCalibrate`, `stereoRectify`, `StereoBM`, `StereoSGBM` | Not implemented (`warp_perspective` and `remap` *execution* are implemented; calibration/solver estimation is not) | Calibration, PnP pose solvers, RANSAC geometry estimators, and stereo matchers | Compute calibration/homography offline or via **`scipy`** / **`kornia.geometry`**, then execute real-time per-frame undistortion or rectification natively using **`rustcv.imgproc.remap`** (`F32` `map_x`, `map_y`) and **`warp_perspective`** |
| **DNN Graph Execution (`cv2.dnn`)**: `dnn.readNet`, `readNetFromONNX`, `readNetFromTensorflow`, `Net.forward`, `dnn.NMSBoxes` | Out of scope (`dnn.blobFromImage` preprocessing *is* implemented via `blob_from_image`) | Model loading, graph execution, and `NMSBoxes` | Use **`onnxruntime`**, **`torch`**, **`tensorrt`**, or **`jax`**, consuming zero-copy CPU DLPack v1.0 tensors (`torch.from_dlpack(blob)`) produced by **`rustcv.imgproc.blob_from_image`** |
| **Fiducial Markers, Barcodes & Trackers**: `cv2.aruco`, `QRCodeDetector`, `TrackerCSRT`, `TrackerKCF`, `BackgroundSubtractorMOG2`, `CascadeClassifier`, `HOGDescriptor` | Not implemented | Marker detection, QR decoding, classical object trackers, background subtractors, and cascades | Use **`pupil-apriltags`**, **`zxing-cpp`** / **`pyzbar`**, or ONNX detection/tracking models |

### 1.3 Missing Flags & Variants in Partially Supported Subsystems

Even where a `cv2` function is present in `rustcv.cv2`, only a verified subset of OpenCV flags and modes maps onto `RustCV`:

| Subsystem / Function | Supported in `RustCV` | Unsupported OpenCV Flags / Parameters (Raise `NotImplementedError`) |
| :--- | :--- | :--- |
| **`imgcodecs`** (`imread`, `imdecode`, `imwrite`, `imencode`) | `PNG`, `JPEG`, `BMP` (`ImageFormat::{Png, Jpeg, Bmp}`); `ImreadMode::{Color, Grayscale, Unchanged}` | Formats: `TIFF`, `WebP`, `EXR`, `HDR`, `AVIF`, `PNM` (`PBM`/`PGM`/`PPM`). Flags: `IMREAD_ANYDEPTH` (16-bit lossless preservation), `IMREAD_ANYCOLOR`, `IMREAD_REDUCED_*`, `IMREAD_IGNORE_ORIENTATION`. Encoding `params` lists (e.g., `IMWRITE_JPEG_QUALITY`, `IMWRITE_PNG_COMPRESSION`) |
| **`cvtColor`** | `ColorConversionCode`: `BgrToRgb`, `RgbToBgr`, `BgrToGray`, `GrayToBgr`, `BgrToHsv`, `BgraToBgr`, `BgrToBgra` (`U8` only) | `COLOR_BGR2Lab`, `COLOR_BGR2Luv`, `COLOR_BGR2YCrCb`, `COLOR_BGR2YUV`, `COLOR_YUV2BGR_*` (public `cvt_color` level — note camera capture HAL decodes `YUYV`/`NV12` internally), `COLOR_BGR2HLS`, `COLOR_BGR2XYZ`, `COLOR_HSV2BGR`, `COLOR_RGB2GRAY`, `COLOR_RGBA2BGR`, `COLOR_GRAY2BGRA`, `COLOR_BGR5652BGR`, `COLOR_Bayer*` |
| **`resize`** | `Interpolation::{Nearest, Bilinear}` (`INTER_NEAREST`, `INTER_LINEAR`) on `U8` 1/3/4ch; `fx`/`fy` translated to integer target size | `INTER_CUBIC`, `INTER_AREA`, `INTER_LANCZOS4`, `INTER_MAX`; non-`U8` inputs (`U16`, `I16`, `F16`, `F32`) |
| **`warpAffine` / `warpPerspective` / `remap`** | `Interpolation::{Nearest, Bilinear}`; `BorderMode::{Constant(Scalar), Replicate}` (`BORDER_CONSTANT`, `BORDER_REPLICATE`) | `INTER_CUBIC`, `INTER_LANCZOS4`, `WARP_INVERSE_MAP`, `WARP_FILL_OUTLIERS`; `BORDER_REFLECT`, `BORDER_REFLECT_101` (`BORDER_DEFAULT`), `BORDER_WRAP`, `BORDER_TRANSPARENT`; `remap` with `CV_16SC2` fixed-point maps (`map_x`/`map_y` must be 1-channel `F32`) |
| **`GaussianBlur`** | `BlurKernel::Size3` (`[1,2,1]/4`) and `BlurKernel::Size5` (`[1,4,6,4,1]/16`) on `U8` 1/3/4ch | Arbitrary `ksize != (3, 3)` or `(5, 5)`, non-square kernels, custom non-zero `sigmaX`/`sigmaY`, `BORDER_REFLECT_101` |
| **`blur` / `boxFilter`** | `box_blur` with isotropic positive odd `ksize` (`1, 3, 5, ...`) and `normalize=True` | Non-square `(kx, ky)`, even `ksize`, `normalize=False` (unnormalized box sum), `ddepth != -1` |
| **`threshold`** | `ThresholdType::{Binary(u8), Mean, Otsu}` (`THRESH_BINARY`, `THRESH_OTSU` on 1ch `U8`) | `THRESH_BINARY_INV`, `THRESH_TRUNC`, `THRESH_TOZERO`, `THRESH_TOZERO_INV`, `THRESH_TRIANGLE`, `THRESH_MASK`, `maxval != 255` (unless post-scaled), multi-channel or float thresholding |
| **`applyColorMap`** | `ColorMap::{Jet, Inferno}` (`COLORMAP_JET`, `COLORMAP_INFERNO`) on 1ch `U8` | `COLORMAP_VIRIDIS`, `COLORMAP_PLASMA`, `COLORMAP_MAGMA`, `COLORMAP_TURBO`, `COLORMAP_HOT`, `COLORMAP_BONE`, custom 256-entry LUTs |
| **`drawing`** (`rectangle`, `line`, `circle`, `polylines`, `putText`) | `U8` `HWC` `1` or `3` channels; integer thickness (`< 0` filled, `> 0` stroked); built-in 5×7 ASCII `put_text` (+ optional `ttf-font`) | `ellipse`, `fillPoly`, `fillConvexPoly`, `arrowedLine`, `drawMarker`, `getTextSize`, `LINE_AA` anti-aliased rendering, Hershey font families (`FONT_HERSHEY_*`), `bottomLeftOrigin=True`, 4-channel `BGRA32` drawing |
| **`HighGUI`** (`imshow`, `waitKey`, `destroyWindow`, `destroyAllWindows`) *(included in **`v0.1.0`**)* | `imshow`, `waitKey`, `destroyWindow`, `destroyAllWindows` (main-thread `minifb` preview + `rustcv.highgui.is_window_open`; headless Linux containers must not fail on `import rustcv`) | `getWindowProperty`, `setWindowProperty`, `namedWindow` flags, `resizeWindow`, `moveWindow`, `setWindowTitle`, `createTrackbar`, `setMouseCallback`, `selectROI` |
| **`VideoCapture.get/set(propId)`** *(included in **`v0.1.0`**)* | `CAP_PROP_FRAME_WIDTH`, `CAP_PROP_FRAME_HEIGHT`, `CAP_PROP_FPS` (read), and `CameraControls`-mapped `CAP_PROP_*` (`CAP_PROP_EXPOSURE`, `CAP_PROP_GAIN`, `CAP_PROP_AUTO_EXPOSURE`, `CAP_PROP_AUTOFOCUS`, `CAP_PROP_FOCUS`, `CAP_PROP_AUTO_WB`, `CAP_PROP_WB_TEMPERATURE`, backend-dependent) | `CAP_PROP_POS_FRAMES`, `CAP_PROP_POS_MSEC`, `CAP_PROP_POS_AVI_RATIO`, `CAP_PROP_FRAME_COUNT`, `CAP_PROP_FOURCC` (write), `CAP_PROP_BUFFERSIZE` (post-open), `CAP_PROP_MODE`, `VideoWriter_fourcc`, file/URL `VideoCapture(str)` |

---

## 2. Verified Semantic & Behavioral Differences

Every difference below is verified directly against the Rust implementations in `/Volumes/EchoMacData/Dev/Projects/RustCV/RustCV`. Applications migrating from `cv2` MUST account for these exact semantics.

### 2.1 Element Types (`U8` Dominance), Channel Counts, and `TensorLayout`

1. **`U8` and `HWC` restrictions across `imgproc`**:
   - `cvt_color`, `resize`, `letterbox`, `warp_affine`, `warp_perspective`, `remap` (source image), `gaussian_blur`, `box_blur`, `sharpen`, `sobel`, `canny`, `threshold`, `clahe`, `apply_color_map`, `pyr_down`, `pyr_up`, `calc_hist*`, and `equalize_hist` all require **`ElementType::U8`**. Passing `U16`, `I16`, `F16`, or `F32` returns `RustCvError::UnsupportedFormat` (mapped to `UnsupportedFormatError(ValueError)` in Python).
   - **Exceptions that support wider types**:
     - `flip` and `rotate` (`rustcv/src/imgproc/transform.rs`) are **element-type agnostic**, copying raw pixel bytes (`1, 2, 3, 4, 6, 8, 12, 16` bytes) across `U8`, `U16`, `I16`, `F16`, and `F32` for 1, 3, and 4 channels.
     - `remap` (`rustcv/src/imgproc/warp.rs`) requires `src` to be `U8` (1/3/4ch) and both `map_x` and `map_y` to be 1-channel **`ElementType::F32`**.
     - `blob_from_image` (`rustcv/src/imgproc/blob.rs`) consumes `U8` `HWC` (1 or 3 channels; 4-channel `BGRA32` is **not** accepted directly) and outputs `ElementType::F32` or `ElementType::F16` in `TensorLayout::Chw` or `TensorLayout::Hwc`.
   - **`CHW` layout rejection**: Spatial `imgproc` operators (such as `pyr_down`, `pyr_up`, `calc_hist`, `equalize_hist`, `drawing`, `highgui::imshow`, `imgcodecs::imwrite`/`imencode`) check `validate_hwc()` and reject `TensorLayout::Chw` matrices with `UnsupportedFormatError`.
2. **Single-channel (`1ch U8`) enforcement**:
   - `sobel`, `canny`, `threshold`, `clahe`, `apply_color_map`, `equalize_hist`, and `calc_hist` require `channels == 1` (`UnsupportedChannelsError`). Note that OpenCV's `cv2.Sobel`, `cv2.Canny` (on color input in newer OpenCV), and `cv2.threshold` sometimes accept 3-channel inputs; in `rustcv`, convert to grayscale first (`cvt_color(..., ColorConversionCode.BgrToGray)`).
3. **4-channel `Scalar` alpha handling**:
   - `rustcv::Scalar` holds 3 components `{ v0, v1, v2 }` (`u8`). When `letterbox` or `BorderMode::Constant(Scalar)` fills 4-channel `BGRA32` pixels, channel 3 (alpha) is unconditionally set to **`255` (opaque)**.
4. **In-place drawing on unsupported matrices**:
   - In Rust `rustcv/src/imgproc/drawing.rs`, `is_drawable(mat)` requires `!mat.is_empty() && mat.layout == TensorLayout::Hwc && mat.elem_type == ElementType::U8 && matches!(mat.channels, 1 | 3)`. Note that 4-channel `BGRA32` is **not** drawable in `rustcv`, and Rust drawing functions silently no-op on non-drawable matrices (returning `()`). In Python, `rustcv.imgproc` / `rustcv.cv2` should explicitly validate drawability or clearly document this boundary so callers do not silently lose overlays on `BGRA32` or `F32` canvases.

### 2.2 Filtering, Edge Detection, Resizing & Thresholding Semantics

| Operator | OpenCV (`cv2`) Behavior | Verified `RustCV` Behavior | Practical Impact |
| :--- | :--- | :--- | :--- |
| **`Canny`** | Accepts `float64` thresholds, swaps if `t1 > t2`, supports `apertureSize` ∈ `{3, 5, 7}` and `L2gradient=True/False` | `u8` thresholds (`0..=255`), errors with `InvalidDimensions` if `low_threshold > high_threshold`, fixed 5×5 Gaussian → 3×3 Sobel **L1** `|Gx| + |Gy|` (`u16` up to `2040`), Q14 tangent sector quantization (`6786/16384`, `39554/16384`), border pixels zeroed | Thresholds > 255 cannot be passed; callers must pass `low <= high`; outputs closely match `L2gradient=False, apertureSize=3` |
| **`Sobel`** | Returns signed `CV_16S`/`CV_32F` directional derivatives `dx`/`dy` separately | `sobel` computes combined 3×3 L1 magnitude `min(\|Gx\| + \|Gy\|, 255)` as `U8` (`1ch` only) | Cannot extract signed `dx` or `dy` or `ksize != 3`; matches OpenCV `Sobel(dx) + convertScaleAbs + Sobel(dy) + add` in one pass (**6.65×–8.46× faster** on M4) |
| **`box_blur`** (`cv2.blur`) | Allows rectangular `(kx, ky)`, even sizes, default `BORDER_REFLECT_101` | Positive **odd** square `ksize` (`1, 3, 5, ...`) only; **edge-replicate** border clamping; exact half-up rounding `(sum + k/2) / k` via Q24 reciprocal (`3 <= k <= 255`) or `u64` (`k > 255`) | Slightly different border brightness near image edges vs `BORDER_REFLECT_101`; even or non-square kernels raise `InvalidDimensions` / `NotImplementedError` |
| **`gaussian_blur`** | Arbitrary odd `(kx, ky)` and `sigmaX`/`sigmaY`, default `BORDER_REFLECT_101` | Fixed separable binomial weights only: `Size3` (`[1, 2, 1]/4`, σ ≈ 0.85) or `Size5` (`[1, 4, 6, 4, 1]/16`, σ ≈ 1.1) with **edge-replicate** clamping | Exact integer rounding (`(sum + 2) >> 2` / `(sum + 8) >> 4`); other kernel sizes or custom `sigma` are rejected |
| **`resize`** | `INTER_NEAREST` uses top-left `floor(dx * src_w / dst_w)` (`INTER_NEAREST_EXACT` uses pixel-center); `INTER_LINEAR` uses pixel-center; supports `INTER_AREA`/`INTER_CUBIC` | Both `Nearest` (`floor((dx + 0.5) * src_w / dst_w)`) and `Bilinear` (`(dx + 0.5) * src_w / dst_w - 0.5`) use **symmetric pixel-center alignment** (`INTER_NEAREST_EXACT` / `INTER_LINEAR`); Q12/Q24 fixed-point (`<= 0.0623` LSB pre-rounding vs `f64`) | Repeated `resize` / `flip` cycles do not drift by 0.5 px; `Nearest` matches `cv2.INTER_NEAREST_EXACT` rather than legacy `cv2.INTER_NEAREST` |
| **`letterbox`** | Not a built-in `cv2` primitive (hand-rolled in user code) | `scale = min(dst_w/src_w, dst_h/src_h)`, `resized = round(src * scale).clamp(1, dst)`, `pad = (dst - resized) / 2`; `LetterboxInfo.map_point_to_src` uses per-axis `resized_w / src_w` and `resized_h / src_h` | Odd `(dst - resized)` margins place the extra pixel on the right/bottom; inverse box projection (`map_rect_to_src`) accounts for any 1 px rounding anisotropy |
| **`threshold`** | `THRESH_BINARY` uses strict **`px > thresh ? maxval : 0`**; `THRESH_OTSU` returns `(ret, dst)` | Unified inclusive **`px >= thresh ? 255 : 0`** across `Binary(u8)`, `Mean`, and `Otsu`; returns `(dst, thresh)`. Constant images (including all-black `0`) compute `thresh = const_val` (`0`) and map every pixel to **`255`** | `Binary(0)` maps `0 -> 255` (unlike `cv2.threshold(..., 0, 255, THRESH_BINARY)` which maps `0 -> 0`). For `Otsu`, RustCV adds `+1` to the valley midpoint `split_t` so `>= thresh` equals `> split_t` on bimodal images, differing only on exact `0`-constant frames |
| **`cvt_color` (`BgrToGray`)** | Fixed-point BT.601 (`0.299 R + 0.587 G + 0.114 B`) | Q8 fixed-point BT.601 `(77*R + 150*G + 29*B + 128) >> 8` (`<= 1` LSB vs `f64`); `BgrToHsv` matches OpenCV `H ∈ [0, 179]`, `S ∈ [0, 255]`, `V ∈ [0, 255]` | Note: `imgcodecs::imread(..., ImreadMode::Grayscale)` uses `image` crate's `into_luma8()` (**Rec. 709** `0.2126 R + 0.7152 G + 0.0722 B`), which differs slightly from `cvt_color(BgrToGray)` (BT.601) |
| **`clahe`** | `cv2.createCLAHE(clipLimit, tileGridSize)` (default `clipLimit=40.0`, `(8, 8)`) | Standard fixed-256-bin Zuiderveld CLAHE (`limit = max(round(clip_limit * tile_pixels / 256.0), ceil(tile_pixels / 256))`, `clip_limit == 0.0` disables clipping) | `clip_limit` is a relative multiplier (typical `2.0..4.0`), matching OpenCV's relative `clipLimit` definition |

### 2.3 `imgcodecs` Behavioral Differences (`rustcv/src/imgcodecs/mod.rs`)

- **Automatic EXIF orientation (`1`–`8`)**: `imread` and `imdecode` always query `ImageDecoder::orientation()` before decoding and transform the raster to upright display orientation (matching `cv2.IMREAD_COLOR` default, with no `IMREAD_IGNORE_ORIENTATION` opt-out).
- **4-stage decompression-bomb defense (`ImageDecodeLimits`)**: Default ceiling is `16_384 × 16_384` pixels and `512 MiB` buffer size, checked at decoder install, pre-decode header (`dimensions()` / `total_bytes()`), pre-decode EXIF-transposed dimensions (`orientations 5..=8`), and post-channel-expansion output size. Exceeding limits raises `MemoryLimitExceededError(MemoryError)` rather than attempting a multi-GB allocation.
- **`ImreadMode::Unchanged` 16-bit → 8-bit conversion**: `L16`, `La16`, and `Rgba16` images decoded with `ImreadMode::Unchanged` are down-converted to 8-bit (`U8`) (`ElementType::U8` 1ch/3ch/4ch), unlike `cv2.imread(..., cv2.IMREAD_UNCHANGED)` which returns `uint16` arrays.
- **JPEG alpha stripping**: Encoding a 4-channel `BGRA32` `Mat` to `.jpg`/`.jpeg` via `imwrite` or `ImageFormat::Jpeg` via `imencode` automatically drops the alpha channel (non-premultiplied) rather than erroring, matching `cv2.imwrite` behavior.

### 2.4 `HighGUI` (`minifb`) Main-Thread Affinity & Key Codes (`rustcv/src/highgui/mod.rs`)

> **Milestone Availability**: `rustcv.highgui` and `rustcv.cv2.{imshow, waitKey, destroyWindow, destroyAllWindows}` ship in **`v0.1.0`** (with runtime display-library loading on Linux so headless Docker containers never fail `import rustcv`). `cv2.getWindowProperty` remains unimplemented (`NotImplementedError`); use `rustcv.highgui.is_window_open(name)`.

- **Strict single GUI-thread / main-thread affinity**: `rustcv::highgui` stores window handles in thread-local storage (`WINDOWS`) guarded by a process-wide `OnceLock<ThreadId>` (`GUI_THREAD`). On macOS AppKit / Cocoa (and enforced uniformly on Linux and Windows), all HighGUI calls (`imshow`, `wait_key`, `is_window_open`, `destroy_window`, `destroy_all_windows`) MUST execute on the main Python thread. Calling any HighGUI function from a background thread returns `RustCvError::Window` (`WindowError`). Furthermore, `rustcv._core` MUST NOT release the GIL onto worker threads during `highgui` calls.
- **Window close behavior**: Closing a window via the OS close button (`!is_open()`) prunes it on the next `wait_key`; when the **last** open window closes, `wait_key` returns `KEY_ESCAPE` (`27`), enabling standard `while True: ... if cv2.waitKey(1) == 27: break` loops to exit cleanly without needing `getWindowProperty`.
- **Non-blocking `wait_key(1)` & edge-triggered keys**: `wait_key(1)` performs an immediate poll without sleeping (preventing 2–5 ms OS timer-coalescing frame drops on macOS/Windows), `wait_key(0)` (or `<= 0`) blocks in `10 ms` event-pump slices while windows are open (returning `-1` immediately if zero windows are open), and key polling uses `KeyRepeat::No` (no auto-repeat flood when holding keys).
- **Arrow key codes**: `KEY_LEFT = 81`, `KEY_UP = 82`, `KEY_RIGHT = 83`, `KEY_DOWN = 84` (matching OpenCV GTK/X11 `0x51..=0x54` across all OSes, whereas native OpenCV `waitKey` on macOS/Windows returns platform-specific extended codes such as `63232`–`63235` or `2424832`+); letters `A`–`Z` always return lowercase ASCII `97..=122`.

### 2.5 `VideoCapture` Lifecycle & Format Negotiation vs. `cv2`

> **Milestone Availability**: `VideoCapture`, `Camera`, `CameraControls`, `SimulatedCamera`, and `cv2.VideoCapture` (hardware index/device ID) ship in **`v0.1.0`**. Offline file/URL `cv2.VideoCapture(path)` and `cv2.VideoWriter` remain `NotImplementedError` until `v0.3.0`.

- **Coupled atomic negotiation vs. sequential `cap.set(...)`**: In `cv2`, users frequently write:
  ```python
  cap = cv2.VideoCapture(0)
  cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
  cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
  ```
  In `RustCV`, `VideoCapture::new(0)` immediately negotiates and opens the device at `640×480 @ 30 fps`, and `set_resolution(w, h)` tears down and atomically re-negotiates the hardware stream (with automatic rollback to the previous working mode on failure). Calling `set(CAP_PROP_FRAME_WIDTH)` followed by `set(CAP_PROP_FRAME_HEIGHT)` in `rustcv.cv2` therefore triggers either a two-step reconfiguration or requires caching pending `(width, height)` until `read()`/`set_resolution()`; native `rustcv.VideoCapture(0, CameraConfig(width=1280, height=720, fps=30))` avoids double negotiation entirely.
- **No silent software frame scaling on Linux/Windows**: On Linux (`V4L2`) and Windows (`MSMF`), requesting an unsupported resolution fails cleanly (`ResolutionNotSupported`) or rolls back atomically on `set_resolution`, rather than silently capturing at another resolution or software-rescaling. On macOS (`AVFoundation`), `bridge.m` configures `activeFormat` cleanly and applies Accelerate `vImageScale_ARGB8888` fallback when hardware discrete formats differ from the requested canvas dimensions.
- **Explicit OS permission & cancellation**: `VideoCapture.permission_status()`, `request_permission()`, `CancelHandle`, `StreamStats`, and `CameraControls` have no `cv2` equivalent and are exposed directly on the native `rustcv` API.

---

## 3. Platform, OS Camera Backend & SIMD Hardware Matrix

### 3.1 Cross-Platform Support Matrix

| Target / Platform | PyPI Wheel Distribution | OS Camera Backend (`rustcv-camera`) | SIMD Backend (`rustcv::simd_backend()`) | `highgui` (`minifb`) | `parallel` (`rayon`) | Verification Status in `RustCV` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Linux `x86_64`** (`gnu` / `musl`) | `manylinux` / `musllinux` | `V4l2Backend` (raw `ioctl` + `mmap`, `poll` + `eventfd`, **no `libv4l`**) | Runtime `"avx2"` (with `"scalar"` fallback) | Supported (X11 / Wayland) | Supported | Verified `v0.4.0` real hardware + `vivid` CI + `v0.5.0` SIMD/parallel unit parity |
| **Linux `aarch64`** (`gnu` / `musl`) | `manylinux_aarch64` / `musllinux_aarch64` | `V4l2Backend` (raw `ioctl` + `mmap`, `poll` + `eventfd`) | Compile-time `"neon"` | Supported (X11 / Wayland) | Supported | Supported via `deny.toml` & unified `V4l2Backend` + NEON kernels |
| **macOS `aarch64`** (Apple Silicon) | `macosx_arm64` | `AvfBackend` (ObjC `bridge.m` + `vImage`, `pthread_cond_timedwait`) | Compile-time `"neon"` | Supported (Cocoa / AppKit main thread) | Supported | Verified `v0.5.0` Apple M4 hardware QA (28 PASS) + Criterion + OpenCV `5.1.0` Dual-Track |
| **macOS `x86_64`** (Intel Mac) | `macosx_x86_64` | `AvfBackend` (ObjC `bridge.m` + `vImage`, `pthread_cond_timedwait`) | Runtime `"avx2"` (with `"scalar"` fallback) | Supported (Cocoa / AppKit main thread) | Supported | Verified `v0.4.0` real hardware QA (20 PASS) |
| **Windows `x86_64`** (`msvc`) | `win_amd64` | `MsmfBackend` (synchronous `IMFSourceReaderCallback` + `FrameSlot`, per-thread COM MTA) | Runtime `"avx2"` (with `"scalar"` fallback) | Supported (Win32 main thread) | Supported | Verified `v0.4.0` real hardware QA (20 PASS) |
| **Linux `riscv64gc`** | Source build only *(no standard PyPI `manylinux` wheel target)* | `V4l2Backend` | `"scalar"` (`slice::as_chunks` auto-vectorization; `"rvv"` reserved) | Optional (`minifb`) | Supported | Cross-compiled & QEMU-tested in `RustCV` (`deny.toml` target) |
| **WebAssembly `wasm32-unknown-unknown`** | **Excluded from PyPI Python wheels** | Disabled (`#[cfg(not(target_arch = "wasm32"))]`) | Compile-time `"wasm-simd128"` (`+simd128`) | Disabled (`#[cfg(not(target_arch = "wasm32"))]`) | Disabled (`rayon` native-only) | Verified `v0.5.0` website demo WASM bundle (`46,182 B` ≈ `45.1 KiB` `< 60 KiB` gate) |

### 3.2 Native OS Camera Backend Details (`rustcv-camera/src/backend/`)

1. **Linux — `V4l2Backend` (`linux/mod.rs`, `linux/sys.rs`)**:
   - **Zero C user-space camera libraries**: Communicates directly with `/dev/video*` kernel nodes via `libc::ioctl` (with `EINTR` retry) and `mmap()` kernel buffers using `v4l2-sys-mit` UAPI structs—no `libv4l` or GStreamer dependency.
   - **Hardened file descriptor & cancellation I/O**: Opens devices with `O_CLOEXEC`; waits for frames via `poll()` multiplexing the V4L2 device descriptor and a per-backend `eventfd` (`CancelHandle` signals `eventfd` to unblock `read()` immediately across threads); validates kernel-returned `v4l2_buffer.index` and `bytesused` bounds and checks `V4L2_BUF_FLAG_ERROR`.
   - **Permissions & errors**: Maps `EACCES` / `EPERM` to `CameraError::PermissionDenied` with actionable `video` group / `udev` rule guidance; maps `EBUSY` to `DeviceBusy`, `ENOENT`/`ENODEV` to `DeviceNotFound` or `Disconnected` (`POLLHUP` / `ENODEV` detected in ~12 ms on USB unplug).
   - **Colorimetry & controls**: Maps `V4L2_COLORSPACE_*` (`SMPTE170M`/`470`/`JPEG` → `Bt601`, `REC709` → `Bt709`, `SRGB` → `Srgb`, `BT2020` → `Bt2020`) and `V4L2_QUANTIZATION_*`; implements `CameraControls` via `VIDIOC_G_CTRL`/`S_CTRL`/`QUERYCTRL` (`V4L2_CID_EXPOSURE_AUTO`, `EXPOSURE_ABSOLUTE` in 100 µs units, `GAIN`, `FOCUS_AUTO`, `FOCUS_ABSOLUTE`, `AUTO_WHITE_BALANCE`, `WHITE_BALANCE_TEMPERATURE`) and disables `V4L2_CID_EXPOSURE_AUTO_PRIORITY` on open for deterministic low-light FPS.
   - **Virtual driver CI**: Tested directly against the Linux kernel `vivid` driver (`tests/vivid_v4l2.rs`) covering real `ioctl`, `mmap`, `poll`, `CancelHandle`, controls, and `set_resolution` rollback.

2. **macOS — `AvfBackend` (`macos/mod.rs`, `macos/bridge.m`)**:
   - **Objective-C bridge + Accelerate `vImage`**: Compiled at build time via `cc = "1"` (`bridge.m`), using `AVCaptureDeviceDiscoverySession` sorted deterministically by `uniqueID`.
   - **Pixel format contract**: CoreVideo delivers packed `kCVPixelFormatType_32BGRA` (`PixelFormat::Bgra32`, `Srgb`/`Full`); requesting an explicit non-`Bgra32` `PixelFormat` in `CameraConfig` returns `CameraError::FormatNotSupported`. When hardware native `activeFormat` dimensions differ from requested dimensions, `bridge.m` scales via `vImageScale_ARGB8888`.
   - **Synchronization & TCC permissions**: Uses ARC-managed `AvfCameraSync` (`pthread_mutex_t` + `pthread_cond_timedwait`) for timeout and `CancelHandle` wakeups. Applications require `NSCameraUsageDescription` in `Info.plist` (or terminal camera authorization in System Settings → Privacy & Security → Camera); exposes non-blocking `permission_status()` and `request_permission()`.
   - **Controls**: Supports `auto_exposure`, `exposure_us`, `auto_focus`, and `auto_white_balance` (`avf_set_*` / `avf_get_*`), returning `ControlNotSupported` when hardware lacks a control (e.g., UVC macOS devices without manual gain/focus exposure).

3. **Windows — `MsmfBackend` (`windows/mod.rs`)**:
   - **Push-to-pull `IMFSourceReaderCallback` + `FrameSlot`**: Uses asynchronous `IMFSourceReader` callbacks pushing the latest `IMFSample` into `FrameSlot<SampleEnvelope>` (avoiding async queue pile-up) with `hrstatus.is_err()` and `MF_SOURCE_READERF_ERROR`/`ENDOFSTREAM` disconnect wakeups (~6 ms on USB unplug).
   - **Process-safe MF & per-thread COM MTA**: Serializes `MFStartup`/`MFShutdown` under `MF_REFCOUNT` mutex and guards per-thread `CoInitializeEx(..., COINIT_MULTITHREADED)` via `THREAD_COM_INIT` TLS (tolerating `RPC_E_CHANGED_MODE` if a Python GUI thread already initialized COM as STA, and never calling `CoUninitialize` across threads).
   - **2D stride & negative-pitch fix**: `copy_from_2d_buffer` validates `IMF2DBuffer2::Lock2DSize` row bounds `[buf_start, buf_start + buf_len)` and handles both positive (top-down) and negative (`pitch < 0`, bottom-up) scanlines safely for packed and planar (`NV12`/`P010`) formats.
   - **Permissions & controls**: Maps `E_ACCESSDENIED` to `CameraError::PermissionDenied`; exposes UVC controls via `IAMCameraControl` (`Exposure` log2(s) mapping, `Focus`) and `IAMVideoProcAmp` (`Gain`, `WhiteBalance`).

### 3.3 Cross-Architecture SIMD & Rounding Guarantees (`rustcv/src/simd/mod.rs`)

- **Accelerated kernels**: `swap_rb_row` (`BGR ↔ RGB`), `bgr_to_gray_row`, `bgra_to_bgr_row`, `bgr_to_bgra_row`, `resize_bilinear_vert_row` (Q24 combine), `gaussian_3tap_row`, `gaussian_5tap_row`, `box_blur_div_u32_row` (Q24 reciprocal `ceil(2^24 / k)` for `3 <= k <= 255`), `box_blur_slide_u32_row`, and `sobel_3x3_interior_row` (plus `rustcv_camera::simd` YUYV/NV12 decode kernels).
- **Parity gate (`tests/simd_parity.rs`)**: Every SIMD backend (`"avx2"`, `"neon"`, `"wasm-simd128"`) is verified against the scalar reference across lane-boundary lengths (`0, 1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65, 129`) and padded strides: **bit-exact (`0 LSB`)** for all Q8/Q12/Q24 integer SIMD kernels and `<= 1 LSB` (`u8`) vs `f64` reference.
- **Note on PyPI wheels**: `x86_64` wheels do **not** require `-C target-feature=+avx2` at compile time because `rustcv::simd` uses safe runtime `std::arch::is_x86_feature_detected!("avx2")` dispatch, preserving baseline `x86_64` portability while accelerating AVX2 CPUs automatically.

---

## 4. Verified Benchmark Baselines & Pending Measurements

### 4.1 Verified Apple M4 NEON (`darwin-arm64`) Criterion `imgproc` Baselines

**Environment**: Apple M4 (`aarch64-apple-darwin`, `simd_backend() == "neon"`, 10 logical CPUs), macOS 26.5.2, `rustc 1.100.1 (20ddd0171 2026-11-25)`, `criterion 0.8.2` (`--warm-up-time 0.5 --measurement-time 1.0 --sample-size 20`). Source: `RustCV/docs/BENCHMARKS.md`. Every `*_into` operator is CI-verified to perform **0 steady-state heap allocations** (`tests/zero_alloc.rs`).

#### Steady-State `imgproc` Speedups (`v0.3.0` Scalar → `v0.5.0` NEON → `v0.5.0` NEON + `parallel`)

| Operator (`*_into`) | Resolution | `v0.3.0` Scalar (1T) | `v0.5.0` NEON (1T) | `v0.5.0` NEON + `parallel` | Peak Speedup vs. `v0.3.0` | Peak FPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `cvt_color_into` (`BgrToGray`) | `640×480` | 14.3 µs | **13.7 µs** | 24.3 µs* | 1.04× | ~73,070 FPS |
| `cvt_color_into` (`BgrToGray`) | `1280×720` | 41.1 µs | 41.9 µs | **34.4 µs** | 1.19× | ~29,035 FPS |
| `cvt_color_into` (`BgrToHsv`) | `640×480` | 305.4 µs | 311.7 µs | **179.2 µs** | **1.70×** | ~5,580 FPS |
| `cvt_color_into` (`BgrToHsv`) | `1280×720` | 916.2 µs | 923.2 µs | **334.9 µs** | **2.74×** | ~2,986 FPS |
| `resize_into` (`Bilinear → 640×640`) | `640×480` | 870.1 µs | **410.3 µs** (2.12×) | **192.1 µs** | **4.53×** | ~5,205 FPS |
| `resize_into` (`Bilinear → 640×640`) | `1280×720` | 883.6 µs | **568.4 µs** (1.55×) | **228.4 µs** | **3.87×** | ~4,378 FPS |
| `resize_into` (`Bilinear → half-res`) | `640×480` | 168.0 µs | 169.1 µs | 171.3 µs† | 0.99× | ~5,915 FPS |
| `resize_into` (`Bilinear → half-res`) | `1280×720` | 501.3 µs | 511.9 µs | 515.5 µs† | 0.98× | ~1,954 FPS |
| `letterbox_into` (YOLO `640×640`) | `640×480` | 45.1 µs‡ | **43.4 µs**‡ | 44.9 µs‡ | 1.04× | ~23,028 FPS |
| `letterbox_into` (YOLO `640×640`) | `1280×720` | 551.7 µs | 607.1 µs | 578.4 µs | 0.95× | ~1,729 FPS |
| `warp_affine_into` (25° `Bilinear`) | `640×480` | 1.31 ms | 1.30 ms | **429.1 µs** | **3.05×** | ~2,330 FPS |
| `warp_affine_into` (25° `Bilinear`) | `1280×720` | 3.88 ms | 3.73 ms | **1.07 ms** | **3.61×** | ~932 FPS |
| `gaussian_blur_into` (`Size5` BGR) | `640×480` | 105.5 µs | 110.2 µs | **71.2 µs** | **1.48×** | ~14,038 FPS |
| `gaussian_blur_into` (`Size5` BGR) | `1280×720` | 313.4 µs | 320.0 µs | **140.5 µs** | **2.23×** | ~7,115 FPS |
| `sobel_into` (`3×3` Gray) | `640×480` | 88.1 µs | **44.6 µs** (1.98×) | **33.7 µs** | **2.61×** | ~29,650 FPS |
| `sobel_into` (`3×3` Gray) | `1280×720` | 265.0 µs | **129.6 µs** (2.05×) | **63.1 µs** | **4.20×** | ~15,850 FPS |
| `canny_into` (`40 / 120` Gray) | `640×480` | 429.9 µs | **403.8 µs** | 464.0 µs* | 1.06× | ~2,476 FPS |
| `canny_into` (`40 / 120` Gray) | `1280×720` | 1.29 ms | **1.21 ms** | 1.25 ms | 1.06× | ~824 FPS |
| `clahe_into` (`8×8` tiles Gray) | `640×480` | 1.13 ms | **1.10 ms** | 1.11 ms | 1.03× | ~913 FPS |
| `clahe_into` (`8×8` tiles Gray) | `1280×720` | 3.15 ms | **3.05 ms** | 3.19 ms | 1.03× | ~328 FPS |

\* Thread wakeup overhead exceeds single-pass compute for `< 20 µs` 480p kernels; raise `ParallelConfig::with_min_pixels(...)` if desired.
† Half-resolution output (`320×240`, `640×360`) intentionally stays below `DEFAULT_MIN_PARALLEL_PIXELS` (`640×480` = 307,200 px).
‡ `640×480 → 640×640` activates `letterbox_into`'s `scale == 1.0` exact row-copy fast path.

#### New `v0.5.0` Operators (Pyramids, Histograms & Single-Pass Fused AI/VLA Blob)

| Operator (`*_into`) | Input → Output | `v0.5.0` NEON (1T) | `v0.5.0` NEON + `parallel` | Peak Throughput | Peak FPS |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `pyr_down_into` (BGR `5×5`) | `640×480 → 320×240` | **224.1 µs** | 228.7 µs | 1.37 Gelem/s | ~4,462 FPS |
| `pyr_down_into` (BGR `5×5`) | `1280×720 → 640×360` | **693.9 µs** | 702.9 µs | 1.33 Gelem/s | ~1,441 FPS |
| `pyr_up_into` (BGR `5×5`) | `320×240 → 640×480` | **102.5 µs** | 105.3 µs | 3.00 Gelem/s | ~9,755 FPS |
| `pyr_up_into` (BGR `5×5`) | `640×360 → 1280×720` | **306.3 µs** | **306.3 µs** | 3.01 Gelem/s | ~3,265 FPS |
| `equalize_hist_into` (Gray) | `640×480` | **252.4 µs** | 262.7 µs | 1.22 Gelem/s | ~3,962 FPS |
| `equalize_hist_into` (Gray) | `1280×720` | **748.9 µs** | 782.6 µs | 1.23 Gelem/s | ~1,335 FPS |
| `blob_from_image_into` (**YOLOv8 CHW F32**) | `640×480 → [1,3,640,640]` | 219.6 µs | **128.9 µs** (1.70×) | **3.18 Gelem/s** | **~7,755 FPS** |
| `blob_from_image_into` (**YOLOv8 CHW F16**) | `640×480 → [1,3,640,640]` | 212.1 µs | **125.5 µs** (1.69×) | **3.26 Gelem/s** | **~7,967 FPS** |
| `blob_from_image_into` (**YOLOv8 CHW F32**) | `1280×720 → [1,3,640,640]` | 802.2 µs | **326.0 µs** (2.46×) | **1.26 Gelem/s** | **~3,067 FPS** |
| `blob_from_image_into` (**YOLOv8 CHW F16**) | `1280×720 → [1,3,640,640]` | 776.9 µs | **319.3 µs** (2.43×) | **1.28 Gelem/s** | **~3,132 FPS** |

### 4.2 Verified Dual-Track Head-to-Head vs. OpenCV `5.1.0` (`darwin-arm64`)

Source: `RustCV/tools/bench-opencv/results/darwin-arm64.md` (Apple M4, 10 logical CPUs, `neon`, `--features parallel`, median over 100 timed iterations after 20 warmups on bit-identical synthetic BGR/Gray inputs with pre-allocated `dst` buffers). Ratio **`> 1.0×`** means RustCV is faster.

#### Track 1 — Native C++ OpenCV `5.1.0` (`clang++ -O3`) vs. Native RustCV

| Benchmark | Res | RustCV (1T) | OpenCV C++ (1T) | 1T Ratio | RustCV (10T) | OpenCV C++ (10T) | MT Ratio |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cvt_color` (`BGR → Gray`) | `640×480` | 44.6 µs | 42.3 µs | 0.95× | 26.7 µs | 20.9 µs | 0.78× |
| `cvt_color` (`BGR → HSV`) | `640×480` | 424.0 µs | 241.1 µs | 0.57× | 117.7 µs | 116.6 µs | 0.99× (parity) |
| `resize` (`Bilinear → 640×640`) | `640×480` | 420.9 µs | 107.8 µs | 0.26× | 167.7 µs | 59.2 µs | 0.35× |
| `warp_affine` (`25° Bilinear`) | `640×480` | 1.50 ms | 449.7 µs | 0.30× | 437.0 µs | 90.9 µs | 0.21× |
| `gaussian_blur` (`5×5 BGR`) | `640×480` | 107.3 µs | 98.2 µs | 0.91× | 66.2 µs | 34.6 µs | 0.52× |
| `sobel` (`3×3 L1 Gx+Gy Gray`) | `640×480` | **45.1 µs** | 173.5 µs | **3.85× faster** | **27.0 µs** | 179.8 µs | **6.65× faster** |
| `pyr_down` (`5×5 BGR`) | `640×480` | 223.3 µs | 65.2 µs | 0.29× | 222.4 µs | 28.9 µs | 0.13× |
| `equalize_hist` (`Gray`) | `640×480` | 253.2 µs | 163.0 µs | 0.64× | **254.1 µs** | 387.0 µs | **1.52× faster** |
| **AI YOLOv8 `F32`** (`Letterbox+RGB+/255+CHW`) | `640×480` | **218.9 µs** | 343.9 µs | **1.57× faster** | **95.0 µs** | 296.5 µs | **3.12× faster** |
| **AI YOLOv8 `F16`** (`Letterbox+RGB+/255+CHW`) | `640×480` | **202.4 µs** | 390.3 µs | **1.93× faster** | **82.9 µs** | 401.4 µs | **4.84× faster** |
| **`dnn::blobFromImage` `F32`** (`Resize 640×640+RGB+CHW`) | `640×480` | 777.4 µs | 596.4 µs | 0.77× | **257.5 µs** | 574.9 µs | **2.23× faster** |
| `cvt_color` (`BGR → Gray`) | `1280×720` | **40.4 µs** | 96.9 µs | **2.40× faster** | 38.4 µs | 26.4 µs | 0.69× |
| `cvt_color` (`BGR → HSV`) | `1280×720` | 952.3 µs | 638.9 µs | 0.67× | 311.5 µs | 126.2 µs | 0.41× |
| `resize` (`Bilinear → 640×640`) | `1280×720` | 565.3 µs | 131.8 µs | 0.23× | 213.4 µs | 59.6 µs | 0.28× |
| `warp_affine` (`25° Bilinear`) | `1280×720` | 4.37 ms | 1.29 ms | 0.29× | 988.9 µs | 231.5 µs | 0.23× |
| `gaussian_blur` (`5×5 BGR`) | `1280×720` | 320.6 µs | 280.9 µs | 0.88× | 131.2 µs | 80.7 µs | 0.62× |
| `sobel` (`3×3 L1 Gx+Gy Gray`) | `1280×720` | **132.5 µs** | 459.4 µs | **3.47× faster** | **55.6 µs** | 470.4 µs | **8.46× faster** |
| `pyr_down` (`5×5 BGR`) | `1280×720` | 680.6 µs | 188.0 µs | 0.28× | 683.8 µs | 54.3 µs | 0.08× |
| `equalize_hist` (`Gray`) | `1280×720` | 752.1 µs | 487.1 µs | 0.65× | 770.4 µs | 549.9 µs | 0.71× |
| **AI YOLOv8 `F32`** (`Letterbox+RGB+/255+CHW`) | `1280×720` | 802.2 µs | 342.5 µs | 0.43× | **262.3 µs** | 347.3 µs | **1.32× faster** |
| **AI YOLOv8 `F16`** (`Letterbox+RGB+/255+CHW`) | `1280×720` | 786.1 µs | 355.2 µs | 0.45× | **253.1 µs** | 399.0 µs | **1.58× faster** |
| **`dnn::blobFromImage` `F32`** (`Resize 640×640+RGB+CHW`) | `1280×720` | 953.8 µs | 624.1 µs | 0.65× | **305.8 µs** | 572.9 µs | **1.87× faster** |

#### Track 2 — Python `cv2` `5.1.0` + NumPy `2.5.5` vs. Native RustCV

Measured CPython→`cv2` C-API call-boundary overhead: **`~0.333 µs/call`**. All operators use pre-allocated NumPy `dst` buffers except `cv2.dnn.blobFromImage` (whose Python binding lacks a `dst` parameter).

| Benchmark | Res | RustCV (1T) | Python cv2 (1T) | 1T Ratio | RustCV (10T) | Python cv2 (10T) | MT Ratio |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cvt_color` (`BGR → Gray`) | `640×480` | 44.6 µs | 30.0 µs | 0.67× | **26.7 µs** | 27.3 µs | 1.02× (parity) |
| `cvt_color` (`BGR → HSV`) | `640×480` | 424.0 µs | 207.6 µs | 0.49× | 117.7 µs | 94.8 µs | 0.80× |
| `resize` (`Bilinear → 640×640`) | `640×480` | 420.9 µs | 111.3 µs | 0.26× | 167.7 µs | 79.6 µs | 0.47× |
| `warp_affine` (`25° Bilinear`) | `640×480` | 1.50 ms | 427.2 µs | 0.28× | 437.0 µs | 117.0 µs | 0.27× |
| `gaussian_blur` (`5×5 BGR`) | `640×480` | 107.3 µs | 95.5 µs | 0.89× | **66.2 µs** | 105.0 µs | **1.58× faster** |
| `sobel` (`3×3 L1 Gx+Gy Gray`) | `640×480` | **45.1 µs** | 170.1 µs | **3.77× faster** | **27.0 µs** | 176.6 µs | **6.53× faster** |
| `pyr_down` (`5×5 BGR`) | `640×480` | 223.3 µs | 63.9 µs | 0.29× | 222.4 µs | 74.5 µs | 0.34× |
| `equalize_hist` (`Gray`) | `640×480` | 253.2 µs | 156.1 µs | 0.62× | **254.1 µs** | 271.5 µs | **1.07× faster** |
| **AI YOLOv8 `F32`** (`Letterbox+RGB+/255+CHW`) | `640×480` | **218.9 µs** | 392.6 µs | **1.79× faster** | **95.0 µs** | 410.2 µs | **4.32× faster** |
| **AI YOLOv8 `F16`** (`Letterbox+RGB+/255+CHW`) | `640×480` | **202.4 µs** | 455.2 µs | **2.25× faster** | **82.9 µs** | 471.6 µs | **5.69× faster** |
| **`dnn::blobFromImage` `F32`** (`Resize 640×640+RGB+CHW`) | `640×480` | 777.4 µs | 310.6 µs | 0.40× | **257.5 µs** | 303.6 µs | **1.18× faster** |
| `cvt_color` (`BGR → Gray`) | `1280×720` | **40.4 µs** | 97.4 µs | **2.41× faster** | **38.4 µs** | 58.8 µs | **1.53× faster** |
| `cvt_color` (`BGR → HSV`) | `1280×720` | 952.3 µs | 619.7 µs | 0.65× | 311.5 µs | 180.6 µs | 0.58× |
| `resize` (`Bilinear → 640×640`) | `1280×720` | 565.3 µs | 132.1 µs | 0.23× | 213.4 µs | 95.4 µs | 0.45× |
| `warp_affine` (`25° Bilinear`) | `1280×720` | 4.37 ms | 1.26 ms | 0.29× | 988.9 µs | 259.9 µs | 0.26× |
| `gaussian_blur` (`5×5 BGR`) | `1280×720` | 320.6 µs | 281.7 µs | 0.88× | **131.2 µs** | 141.6 µs | **1.08× faster** |
| `sobel` (`3×3 L1 Gx+Gy Gray`) | `1280×720` | **132.5 µs** | 460.5 µs | **3.48× faster** | **55.6 µs** | 458.3 µs | **8.25× faster** |
| `pyr_down` (`5×5 BGR`) | `1280×720` | 680.6 µs | 189.4 µs | 0.28× | 683.8 µs | 94.6 µs | 0.14× |
| `equalize_hist` (`Gray`) | `1280×720` | 752.1 µs | 496.5 µs | 0.66× | 770.4 µs | 650.7 µs | 0.84× |
| **AI YOLOv8 `F32`** (`Letterbox+RGB+/255+CHW`) | `1280×720` | 802.2 µs | 424.8 µs | 0.53× | **262.3 µs** | 445.6 µs | **1.70× faster** |
| **AI YOLOv8 `F16`** (`Letterbox+RGB+/255+CHW`) | `1280×720` | 786.1 µs | 485.9 µs | 0.62× | **253.1 µs** | 515.8 µs | **2.04× faster** |
| **`dnn::blobFromImage` `F32`** (`Resize 640×640+RGB+CHW`) | `1280×720` | 953.8 µs | 341.1 µs | 0.36× | **305.8 µs** | 320.8 µs | 1.05× (parity) |

**Engineering Takeaway for `rustcv-python`**:
- **Primary strength**: Fused AI/VLA preprocessing (`YOLOv8 F16`/`F32` and `blob_from_image` at **1.32×–4.84× faster** than C++ OpenCV `5.1.0` and up to **5.69× faster** than Python `cv2 + NumPy`), single-pass `sobel` (**6.65×–8.46× faster** than C++), and `0` steady-state heap allocations.
- **Current OpenCV `5.1.0` leads**: Standalone `resize`, `warp_affine`, and single-threaded `pyr_down` (`v0.6` SIMD optimization targets in `RustCV`).

### 4.3 Verified Hardware Camera QA Telemetry (`v0.4.0` 3-Platform & `v0.5.0` Apple M4)

| Release / Platform | Host Hardware & OS | Automated & Hardware Checks | Primary 720p `--max-fps` 5s Soak | Hot-Reload (Primary / USB) | USB Hot-Unplug & Replug Recovery |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **`v0.4.0` `linux-x86_64`** | Ubuntu 22.04.5 LTS (`6.8.0-163-generic`), Intel Core Ultra 9 275HX, `rustc 1.99.0` | **20 PASS**, 0 FAIL, 1 SKIP (`turbojpeg`); `vivid` V4L2 PASS | `USB2.0 FHD UVC WebCam` `1280×720` MJPG: **28.56 fps**, **0 drops**, `p99 = 36.53 ms` | 5/5 OK (`480p↔720p`), 7/7 OK (`OsmoPocket4`) | **12 ms** disconnect (`V4L2 device hung up`), replug **29.9 fps** (110 frames) |
| **`v0.4.0` `macos-x86_64`** | macOS 13.7.8 (Darwin 22.6.0), AVFoundation | **20 PASS**, 0 FAIL, 0 SKIP | `1280×720` BGRA32: **26.07 fps**, **0 drops**, `p99 = 55.87 ms` | 20/20 OK, 23/23 OK | **3001 ms** clean timeout (no crash/deadlock), replug **22.9 fps** (154 frames) |
| **`v0.4.0` `windows-x86_64`** | Windows 11 (Build 26200.9457), MSMF | **20 PASS**, 0 FAIL, 0 SKIP | `1280×720` NV12: **28.73 fps**, **0 drops**, `p99 = 48.56 ms` | 20/20 OK, 19/19 OK | **6 ms** disconnect (`MSMF disconnect`), replug **29.9 fps** (553 frames) |
| **`v0.5.0` `macos-aarch64`** | macOS 26.5.2 (Darwin 25.5.0), Apple M4 (`neon`, 10 CPUs), `rustc 1.100.1` | **28 PASS**, 0 FAIL, 2 SKIP (`turbojpeg`, multi-cam `<2` devs); WASM `46,182 B` (`< 60 KiB`) | `Orbbec Gemini 335 RGB` `1280×720 @ 60 fps` (BGR4, `--max-fps parallel`): **54.95 fps**, 2 drops, `p99 = 39.32 ms` | 10/10 OK (`640×480↔1280×720`, 2462 frames, ~60.0 fps) | **3002 ms** disconnect timeout, replug **28.5 fps** (343 frames) |

### 4.4 Pending Measurements (Zero Fabricated Numbers)

The following two benchmark suites are **not yet recorded** in `/Volumes/EchoMacData/Dev/Projects/RustCV/RustCV` and MUST be measured empirically before publication rather than extrapolated:

1. **Linux `x86_64` AVX2 (24T) `imgproc` & OpenCV Comparison Baselines — Status: `Pending Measurement`**:
   - *Evidence gap*: `RustCV/tools/bench-opencv/results/linux-x86_64.{md,json}` does not exist on disk in the upstream `RustCV` repository. Only `v0.4.0` Linux `x86_64` V4L2 camera QA telemetry (`docs/test-reports/v0.4.0/linux-x86_64.md`) is verified on Intel Core Ultra 9 275HX.
   - *Planned reproduction commands* (on the target 24-thread `x86_64` AVX2 Linux host):
     ```bash
     cargo bench -p rustcv --bench imgproc -- --warm-up-time 0.5 --measurement-time 1.0 --sample-size 20
     cargo bench -p rustcv --features parallel --bench imgproc -- --warm-up-time 0.5 --measurement-time 1.0 --sample-size 20
     python3 tools/bench-opencv/run_compare.py --iters 100 --warmup 20
     ```

2. **PyO3 (`rustcv._core`) Python-FFI Boundary & Interop Overhead — Status: `Pending Measurement`**:
   - *Target metrics* (to be collected during `rustcv-python` `v0.1.0` bring-up using the methodology defined in [06 Engineering Governance](./06-engineering-governance.md)):
     - CPython → `rustcv._core` PyO3 call-boundary overhead vs. measured CPython → `cv2` C-API `~0.333 µs/call`.
     - GIL-released (`py.allow_threads`) throughput scaling across `N` Python worker threads vs. `cv2`.
     - Zero-copy PEP 3118 `np.asarray(mat)` export latency and CPU DLPack v1.0 (`torch.from_dlpack(blob)` / `ort`) capsule roundtrip latency.
