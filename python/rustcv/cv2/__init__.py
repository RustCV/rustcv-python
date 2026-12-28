"""Thin, pure-Python OpenCV (`cv2`) compatibility shim backed 100% by `rustcv._core`.

Migrate existing OpenCV code with a single import change::

    from rustcv import cv2

Unsupported legacy OpenCV APIs raise explicit `NotImplementedError` with
migration guidance rather than silently returning incorrect results.
"""

from __future__ import annotations

from typing import Any

import numpy as np

import rustcv
from rustcv.cv2 import dnn

# OpenCV exception alias
error = rustcv.RustCvError

# Depth constants
CV_8U = 0
CV_16U = 2
CV_16S = 3
CV_32F = 5

# Imread flags
IMREAD_UNCHANGED = -1
IMREAD_GRAYSCALE = 0
IMREAD_COLOR = 1

# Color conversion codes (OpenCV numeric values)
COLOR_BGR2BGRA = 0
COLOR_BGRA2BGR = 1
COLOR_BGR2RGB = 4
COLOR_RGB2BGR = 4
COLOR_BGR2GRAY = 6
COLOR_GRAY2BGR = 8
COLOR_BGR2HSV = 40

# Interpolation flags
INTER_NEAREST = 0
INTER_LINEAR = 1
INTER_CUBIC = 2
INTER_AREA = 3

# Rotate codes
ROTATE_90_CLOCKWISE = 0
ROTATE_180 = 1
ROTATE_90_COUNTERCLOCKWISE = 2

# Border modes
BORDER_CONSTANT = 0
BORDER_REPLICATE = 1

# Threshold types
THRESH_BINARY = 0
THRESH_OTSU = 8

# Colormaps
COLORMAP_JET = 2
COLORMAP_INFERNO = 14

# Drawing constants
FILLED = -1
FONT_HERSHEY_SIMPLEX = 0

# VideoCapture backend & property constants
CAP_ANY = 0
CAP_PROP_FRAME_WIDTH = 3
CAP_PROP_FRAME_HEIGHT = 4
CAP_PROP_FPS = 5

_COLOR_MAP: dict[int, rustcv.ColorConversionCode] = {
    COLOR_BGR2BGRA: rustcv.ColorConversionCode.BgrToBgra,
    COLOR_BGRA2BGR: rustcv.ColorConversionCode.BgraToBgr,
    COLOR_BGR2RGB: rustcv.ColorConversionCode.BgrToRgb,
    COLOR_BGR2GRAY: rustcv.ColorConversionCode.BgrToGray,
    COLOR_GRAY2BGR: rustcv.ColorConversionCode.GrayToBgr,
    COLOR_BGR2HSV: rustcv.ColorConversionCode.BgrToHsv,
}

_INTERP_MAP: dict[int, rustcv.Interpolation] = {
    INTER_NEAREST: rustcv.Interpolation.Nearest,
    INTER_LINEAR: rustcv.Interpolation.Bilinear,
}

_ROTATE_MAP: dict[int, rustcv.RotateCode] = {
    ROTATE_90_CLOCKWISE: rustcv.RotateCode.Rotate90Clockwise,
    ROTATE_180: rustcv.RotateCode.Rotate180,
    ROTATE_90_COUNTERCLOCKWISE: rustcv.RotateCode.Rotate90CounterClockwise,
}

_COLORMAP_MAP: dict[int, rustcv.ColorMap] = {
    COLORMAP_JET: rustcv.ColorMap.Jet,
    COLORMAP_INFERNO: rustcv.ColorMap.Inferno,
}


def _to_ndarray(mat: rustcv.Mat, dst: np.ndarray[Any, Any] | None = None) -> np.ndarray[Any, Any]:
    arr = np.asarray(mat)
    if dst is not None:
        np.copyto(dst, arr)
        return dst
    return arr


def _border_mode(
    borderMode: int,  # noqa: N803
    borderValue: tuple[int, ...] | int | float = 0,  # noqa: N803
) -> rustcv.BorderMode:
    if borderMode == BORDER_REPLICATE:
        return rustcv.BorderMode.replicate()
    if borderMode == BORDER_CONSTANT:
        if isinstance(borderValue, (int, float)):
            return rustcv.BorderMode.constant(rustcv.Scalar.all(int(borderValue)))
        vals = tuple(int(v) for v in borderValue)
        if len(vals) >= 3:
            return rustcv.BorderMode.constant(rustcv.Scalar(vals[0], vals[1], vals[2]))
        return rustcv.BorderMode.constant(rustcv.Scalar.all(vals[0] if vals else 0))
    raise NotImplementedError(
        f"borderMode={borderMode} is not supported in rustcv.cv2 v0.1.0; "
        "supported modes are BORDER_CONSTANT and BORDER_REPLICATE."
    )


def _scalar_from_color(color: tuple[int, ...] | list[int] | int | float) -> rustcv.Scalar:
    if isinstance(color, (int, float)):
        return rustcv.Scalar.all(int(color))
    vals = [int(v) for v in color]
    if len(vals) >= 3:
        return rustcv.Scalar(vals[0], vals[1], vals[2])
    return rustcv.Scalar.all(vals[0] if vals else 0)


# ---------------------------------------------------------------------------
# Image I/O
# ---------------------------------------------------------------------------


def imread(filename: str, flags: int = IMREAD_COLOR) -> np.ndarray[Any, Any] | None:
    mode_map = {
        IMREAD_COLOR: rustcv.ImreadMode.Color,
        IMREAD_GRAYSCALE: rustcv.ImreadMode.Grayscale,
        IMREAD_UNCHANGED: rustcv.ImreadMode.Unchanged,
    }
    mode = mode_map.get(flags)
    if mode is None:
        raise NotImplementedError(
            f"imread(flags={flags}) is not supported in rustcv.cv2; "
            "use IMREAD_COLOR, IMREAD_GRAYSCALE, or IMREAD_UNCHANGED."
        )
    try:
        return np.asarray(rustcv.imread(filename, mode))
    except (rustcv.RustCvIoError, rustcv.ImageCodecError):
        return None


def imdecode(buf: Any, flags: int = IMREAD_COLOR) -> np.ndarray[Any, Any] | None:
    mode_map = {
        IMREAD_COLOR: rustcv.ImreadMode.Color,
        IMREAD_GRAYSCALE: rustcv.ImreadMode.Grayscale,
        IMREAD_UNCHANGED: rustcv.ImreadMode.Unchanged,
    }
    mode = mode_map.get(flags)
    if mode is None:
        raise NotImplementedError(f"imdecode(flags={flags}) is not supported in rustcv.cv2.")
    try:
        return np.asarray(rustcv.imdecode(buf, mode))
    except (rustcv.RustCvIoError, rustcv.ImageCodecError):
        return None


def imwrite(filename: str, img: Any, params: list[int] | None = None) -> bool:
    if params:
        raise NotImplementedError(
            "imwrite(params=...) encoder quality flags are not supported in rustcv.cv2 v0.1.0."
        )
    try:
        rustcv.imwrite(filename, img)
        return True
    except (rustcv.RustCvIoError, rustcv.ImageCodecError):
        return False


def imencode(
    ext: str, img: Any, params: list[int] | None = None
) -> tuple[bool, np.ndarray[Any, Any]]:
    if params:
        raise NotImplementedError(
            "imencode(params=...) encoder quality flags are not supported in rustcv.cv2 v0.1.0."
        )
    raw = rustcv.imencode(ext, img)
    return True, np.frombuffer(raw, dtype=np.uint8).copy()


# ---------------------------------------------------------------------------
# Color, Transform & Geometry
# ---------------------------------------------------------------------------


def cvtColor(  # noqa: N802
    src: Any, code: int, dst: np.ndarray[Any, Any] | None = None
) -> np.ndarray[Any, Any]:
    rc_code = _COLOR_MAP.get(code)
    if rc_code is None:
        raise NotImplementedError(
            f"cvtColor(code={code}) is not supported in rustcv.cv2 v0.1.0; "
            "see docs/04-opencv-gaps-and-platform-matrix.md."
        )
    return _to_ndarray(rustcv.cvt_color(src, rc_code), dst)


def flip(
    src: Any,
    flipCode: int,
    dst: np.ndarray[Any, Any] | None = None,  # noqa: N803
) -> np.ndarray[Any, Any]:
    if flipCode == 0:
        rc = rustcv.FlipCode.Vertical
    elif flipCode > 0:
        rc = rustcv.FlipCode.Horizontal
    else:
        rc = rustcv.FlipCode.Both
    return _to_ndarray(rustcv.flip(src, rc), dst)


def rotate(
    src: Any,
    rotateCode: int,
    dst: np.ndarray[Any, Any] | None = None,  # noqa: N803
) -> np.ndarray[Any, Any]:
    rc = _ROTATE_MAP.get(rotateCode)
    if rc is None:
        raise ValueError(f"invalid rotateCode={rotateCode}")
    return _to_ndarray(rustcv.rotate(src, rc), dst)


def resize(
    src: Any,
    dsize: tuple[int, int] | None,
    dst: np.ndarray[Any, Any] | None = None,
    fx: float = 0.0,
    fy: float = 0.0,
    interpolation: int = INTER_LINEAR,
) -> np.ndarray[Any, Any]:
    interp = _INTERP_MAP.get(interpolation)
    if interp is None:
        raise NotImplementedError(
            f"resize(interpolation={interpolation}) is not supported in rustcv.cv2 v0.1.0 "
            "(INTER_AREA and INTER_CUBIC are scheduled for v0.2.0); "
            "use INTER_NEAREST or INTER_LINEAR."
        )
    w, h = (0, 0) if dsize is None else (int(dsize[0]), int(dsize[1]))
    if w == 0 and h == 0:
        if fx <= 0.0 or fy <= 0.0:
            raise ValueError("fx and fy must be > 0 when dsize is (0, 0) or None")
        arr = np.asarray(src)
        w = max(1, round(arr.shape[1] * fx))
        h = max(1, round(arr.shape[0] * fy))
    return _to_ndarray(rustcv.resize(src, w, h, interp), dst)


def getRotationMatrix2D(  # noqa: N802
    center: tuple[float, float], angle: float, scale: float
) -> np.ndarray[Any, Any]:
    return np.asarray(rustcv.get_rotation_matrix_2d(center, angle, scale), dtype=np.float64)


def warpAffine(  # noqa: N802
    src: Any,
    M: Any,  # noqa: N803
    dsize: tuple[int, int],
    dst: np.ndarray[Any, Any] | None = None,
    flags: int = INTER_LINEAR,
    borderMode: int = BORDER_CONSTANT,  # noqa: N803
    borderValue: tuple[int, ...] | int | float = 0,  # noqa: N803
) -> np.ndarray[Any, Any]:
    interp = _INTERP_MAP.get(flags)
    if interp is None:
        raise NotImplementedError(f"warpAffine(flags={flags}) only supports INTER_NEAREST/LINEAR.")
    bmode = _border_mode(borderMode, borderValue)
    return _to_ndarray(rustcv.warp_affine(src, M, int(dsize[0]), int(dsize[1]), interp, bmode), dst)


def warpPerspective(  # noqa: N802
    src: Any,
    M: Any,  # noqa: N803
    dsize: tuple[int, int],
    dst: np.ndarray[Any, Any] | None = None,
    flags: int = INTER_LINEAR,
    borderMode: int = BORDER_CONSTANT,  # noqa: N803
    borderValue: tuple[int, ...] | int | float = 0,  # noqa: N803
) -> np.ndarray[Any, Any]:
    interp = _INTERP_MAP.get(flags)
    if interp is None:
        raise NotImplementedError(
            f"warpPerspective(flags={flags}) only supports INTER_NEAREST/LINEAR."
        )
    bmode = _border_mode(borderMode, borderValue)
    return _to_ndarray(
        rustcv.warp_perspective(src, M, int(dsize[0]), int(dsize[1]), interp, bmode), dst
    )


def remap(
    src: Any,
    map1: Any,
    map2: Any,
    interpolation: int = INTER_LINEAR,
    dst: np.ndarray[Any, Any] | None = None,
    borderMode: int = BORDER_CONSTANT,  # noqa: N803
    borderValue: tuple[int, ...] | int | float = 0,  # noqa: N803
) -> np.ndarray[Any, Any]:
    interp = _INTERP_MAP.get(interpolation)
    if interp is None:
        raise NotImplementedError(
            f"remap(interpolation={interpolation}) only supports INTER_NEAREST/LINEAR."
        )
    bmode = _border_mode(borderMode, borderValue)
    return _to_ndarray(rustcv.remap(src, map1, map2, interp, bmode), dst)


# ---------------------------------------------------------------------------
# Filters, Edges, Pyramids & Histograms
# ---------------------------------------------------------------------------


def GaussianBlur(  # noqa: N802
    src: Any,
    ksize: tuple[int, int],
    sigmaX: float = 0.0,  # noqa: N803
    dst: np.ndarray[Any, Any] | None = None,
) -> np.ndarray[Any, Any]:
    _ = sigmaX
    if ksize == (3, 3):
        kernel = rustcv.BlurKernel.Size3
    elif ksize == (5, 5):
        kernel = rustcv.BlurKernel.Size5
    else:
        raise NotImplementedError(
            f"GaussianBlur(ksize={ksize}) only supports (3, 3) and (5, 5) "
            "binomial kernels in v0.1.0."
        )
    return _to_ndarray(rustcv.gaussian_blur(src, kernel), dst)


def blur(
    src: Any, ksize: tuple[int, int], dst: np.ndarray[Any, Any] | None = None
) -> np.ndarray[Any, Any]:
    if ksize[0] != ksize[1] or ksize[0] % 2 == 0 or ksize[0] < 1:
        raise NotImplementedError(
            f"blur(ksize={ksize}) requires square odd kernel size (k, k) in rustcv.cv2."
        )
    return _to_ndarray(rustcv.box_blur(src, int(ksize[0])), dst)


def boxFilter(  # noqa: N802
    src: Any,
    ddepth: int,
    ksize: tuple[int, int],
    dst: np.ndarray[Any, Any] | None = None,
) -> np.ndarray[Any, Any]:
    _ = ddepth
    return blur(src, ksize, dst)


def Sobel(  # noqa: N802
    src: Any,
    ddepth: int,
    dx: int,
    dy: int,
    dst: np.ndarray[Any, Any] | None = None,
    ksize: int = 3,
) -> np.ndarray[Any, Any]:
    if ddepth not in (-1, CV_8U):
        raise NotImplementedError(
            f"Sobel(ddepth={ddepth}) only supports ddepth=-1 or CV_8U in v0.1.0 "
            "(rustcv.sobel computes uint8 L1 |Gx|+|Gy| gradient magnitude)."
        )
    if (dx, dy) != (1, 1):
        raise NotImplementedError(
            f"Sobel(dx={dx}, dy={dy}) only supports (dx=1, dy=1) L1 magnitude in v0.1.0."
        )
    if ksize != 3:
        raise NotImplementedError("Sobel only supports ksize=3 L1 gradient magnitude in v0.1.0.")
    return _to_ndarray(rustcv.sobel(src), dst)


def Canny(  # noqa: N802
    image: Any,
    threshold1: float,
    threshold2: float,
    edges: np.ndarray[Any, Any] | None = None,
) -> np.ndarray[Any, Any]:
    low = max(0, min(255, int(round(threshold1))))
    high = max(0, min(255, int(round(threshold2))))
    return _to_ndarray(rustcv.canny(image, low, high), edges)


def threshold(
    src: Any,
    thresh: float,
    maxval: float,
    type: int,  # noqa: A002
    dst: np.ndarray[Any, Any] | None = None,
) -> tuple[float, np.ndarray[Any, Any]]:
    if int(round(maxval)) != 255:
        raise NotImplementedError(
            f"threshold(maxval={maxval}) only supports maxval=255 in rustcv.cv2 v0.1.0."
        )
    if type in (THRESH_OTSU, THRESH_BINARY | THRESH_OTSU):
        kind = rustcv.ThresholdType.otsu()
    elif type == THRESH_BINARY:
        kind = rustcv.ThresholdType.binary(max(0, min(255, int(round(thresh)))))
    else:
        raise NotImplementedError(
            f"threshold(type={type}) only supports THRESH_BINARY and "
            "THRESH_BINARY | THRESH_OTSU in v0.1.0."
        )
    mat, used_t = rustcv.threshold(src, kind)
    return float(used_t), _to_ndarray(mat, dst)


class _Clahe:
    def __init__(self, clip_limit: float = 2.0, tile_grid_size: tuple[int, int] = (8, 8)) -> None:
        self._clip_limit = float(clip_limit)
        self._tile_grid_size = (int(tile_grid_size[0]), int(tile_grid_size[1]))

    def apply(self, src: Any, dst: np.ndarray[Any, Any] | None = None) -> np.ndarray[Any, Any]:
        return _to_ndarray(rustcv.clahe(src, self._clip_limit, self._tile_grid_size), dst)


def createCLAHE(  # noqa: N802
    clipLimit: float = 2.0,
    tileGridSize: tuple[int, int] = (8, 8),  # noqa: N803
) -> _Clahe:
    return _Clahe(clipLimit, tileGridSize)


def applyColorMap(  # noqa: N802
    src: Any, colormap: int, dst: np.ndarray[Any, Any] | None = None
) -> np.ndarray[Any, Any]:
    cm = _COLORMAP_MAP.get(colormap)
    if cm is None:
        raise NotImplementedError(
            f"applyColorMap(colormap={colormap}) only supports COLORMAP_JET and "
            "COLORMAP_INFERNO in v0.1.0."
        )
    return _to_ndarray(rustcv.apply_color_map(src, cm), dst)


def pyrDown(  # noqa: N802
    src: Any, dst: np.ndarray[Any, Any] | None = None
) -> np.ndarray[Any, Any]:
    return _to_ndarray(rustcv.pyr_down(src), dst)


def pyrUp(  # noqa: N802
    src: Any, dst: np.ndarray[Any, Any] | None = None
) -> np.ndarray[Any, Any]:
    return _to_ndarray(rustcv.pyr_up(src), dst)


def calcHist(  # noqa: N802
    images: list[Any],
    channels: list[int],
    mask: Any,
    histSize: list[int],  # noqa: N803
    ranges: list[float],
    hist: np.ndarray[Any, Any] | None = None,
) -> np.ndarray[Any, Any]:
    if len(images) != 1 or len(channels) != 1 or mask is not None:
        raise NotImplementedError(
            "calcHist in rustcv.cv2 v0.1.0 supports a single image, single channel, and mask=None."
        )
    if list(histSize) != [256] or list(ranges) != [0, 256]:
        raise NotImplementedError(
            "calcHist in rustcv.cv2 v0.1.0 requires histSize=[256], ranges=[0, 256]."
        )
    bins = rustcv.calc_hist(images[0], int(channels[0]))
    arr = np.asarray(bins, dtype=np.float32).reshape(256, 1)
    if hist is not None:
        np.copyto(hist, arr)
        return hist
    return arr


def equalizeHist(  # noqa: N802
    src: Any, dst: np.ndarray[Any, Any] | None = None
) -> np.ndarray[Any, Any]:
    return _to_ndarray(rustcv.equalize_hist(src), dst)


# ---------------------------------------------------------------------------
# Drawing (mutates NumPy array or Mat in-place)
# ---------------------------------------------------------------------------


def _draw_in_place(img: Any, fn: Any) -> Any:
    if isinstance(img, rustcv.Mat):
        fn(img)
        return img
    arr = np.asarray(img)
    mat = rustcv.Mat.from_numpy(arr)
    fn(mat)
    np.copyto(arr, np.asarray(mat))
    return arr


def rectangle(
    img: Any,
    pt1: tuple[int, int],
    pt2: tuple[int, int],
    color: tuple[int, ...] | int,
    thickness: int = 1,
) -> Any:
    x0, y0 = min(int(pt1[0]), int(pt2[0])), min(int(pt1[1]), int(pt2[1]))
    w, h = abs(int(pt2[0]) - int(pt1[0])) + 1, abs(int(pt2[1]) - int(pt1[1])) + 1
    rect = rustcv.Rect(x0, y0, w, h)
    c = _scalar_from_color(color)
    return _draw_in_place(img, lambda m: rustcv.rectangle(m, rect, c, int(thickness)))


def line(
    img: Any,
    pt1: tuple[int, int],
    pt2: tuple[int, int],
    color: tuple[int, ...] | int,
    thickness: int = 1,
) -> Any:
    c = _scalar_from_color(color)
    return _draw_in_place(
        img,
        lambda m: rustcv.line(
            m, (int(pt1[0]), int(pt1[1])), (int(pt2[0]), int(pt2[1])), c, int(thickness)
        ),
    )


def circle(
    img: Any,
    center: tuple[int, int],
    radius: int,
    color: tuple[int, ...] | int,
    thickness: int = 1,
) -> Any:
    c = _scalar_from_color(color)
    return _draw_in_place(
        img,
        lambda m: rustcv.circle(
            m, (int(center[0]), int(center[1])), int(radius), c, int(thickness)
        ),
    )


def polylines(
    img: Any,
    pts: list[Any],
    isClosed: bool,  # noqa: N803
    color: tuple[int, ...] | int,
    thickness: int = 1,
) -> Any:
    c = _scalar_from_color(color)

    def _apply(m: rustcv.Mat) -> None:
        for poly in pts:
            arr = np.asarray(poly).reshape(-1, 2)
            points = [(int(p[0]), int(p[1])) for p in arr]
            rustcv.polylines(m, points, bool(isClosed), c, int(thickness))

    return _draw_in_place(img, _apply)


def putText(  # noqa: N802
    img: Any,
    text: str,
    org: tuple[int, int],
    fontFace: int,  # noqa: N803
    fontScale: float,  # noqa: N803
    color: tuple[int, ...] | int,
    thickness: int = 1,
) -> Any:
    _ = (fontFace, thickness)
    c = _scalar_from_color(color)
    return _draw_in_place(
        img,
        lambda m: rustcv.put_text(m, str(text), (int(org[0]), int(org[1])), float(fontScale), c),
    )


# ---------------------------------------------------------------------------
# Live Camera Capture, HighGUI & Runtime Utilities
# ---------------------------------------------------------------------------


class VideoCapture:
    """OpenCV-compatible `cv2.VideoCapture` backed by `rustcv.VideoCapture`."""

    def __init__(self, source: int | str = 0, apiPreference: int = CAP_ANY) -> None:  # noqa: N803
        _ = apiPreference
        if isinstance(source, str) and not source.startswith("/dev/video"):
            raise NotImplementedError(
                f"cv2.VideoCapture({source!r}) offline video/URL playback is not yet supported "
                "in rustcv.cv2 v0.1.0 (scheduled for v0.3.0); use PyAV/decord for files, or pass "
                "an integer device index / hardware ID for live cameras."
            )
        self._cap = rustcv.VideoCapture(source)

    @classmethod
    def _from_rustcv(cls, cap: rustcv.VideoCapture) -> VideoCapture:
        inst = cls.__new__(cls)
        inst._cap = cap
        return inst

    def isOpened(self) -> bool:  # noqa: N802
        return self._cap.is_opened()

    def read(
        self, image: np.ndarray[Any, Any] | None = None
    ) -> tuple[bool, np.ndarray[Any, Any] | None]:
        ok, mat = self._cap.read()
        if not ok:
            return False, None
        return True, _to_ndarray(mat, image)

    def release(self) -> None:
        self._cap.release()

    def get(self, propId: int) -> float:  # noqa: N803
        if propId == CAP_PROP_FRAME_WIDTH:
            return float(self._cap.width)
        if propId == CAP_PROP_FRAME_HEIGHT:
            return float(self._cap.height)
        raise NotImplementedError(f"VideoCapture.get(propId={propId}) is not supported in v0.1.0.")

    def set(self, propId: int, value: float) -> bool:  # noqa: N803
        if propId == CAP_PROP_FRAME_WIDTH:
            w = int(value)
            if w <= 0:
                return False
            try:
                self._cap.set_resolution(w, max(1, self._cap.height))
                return True
            except rustcv.CameraError:
                return False
        if propId == CAP_PROP_FRAME_HEIGHT:
            h = int(value)
            if h <= 0:
                return False
            try:
                self._cap.set_resolution(max(1, self._cap.width), h)
                return True
            except rustcv.CameraError:
                return False
        raise NotImplementedError(f"VideoCapture.set(propId={propId}) is not supported in v0.1.0.")


def imshow(winname: str, mat: Any) -> None:
    rustcv.imshow(winname, mat)


def waitKey(delay: int = 0) -> int:  # noqa: N802
    return rustcv.wait_key(int(delay))


def destroyWindow(winname: str) -> None:  # noqa: N802
    rustcv.destroy_window(winname)


def destroyAllWindows() -> None:  # noqa: N802
    rustcv.destroy_all_windows()


class TickMeter:
    """OpenCV-compatible `cv2.TickMeter` wrapper."""

    def __init__(self) -> None:
        self._tm = rustcv.TickMeter()

    def start(self) -> None:
        self._tm.start()

    def stop(self) -> None:
        self._tm.stop()

    def reset(self) -> None:
        self._tm.reset()

    def getTimeSec(self) -> float:  # noqa: N802
        return self._tm.time_sec

    def getTimeMilli(self) -> float:  # noqa: N802
        return self._tm.time_milli

    def getTimeMicro(self) -> float:  # noqa: N802
        return self._tm.time_micro

    def getFPS(self) -> float:  # noqa: N802
        return self._tm.fps

    def getCounter(self) -> int:  # noqa: N802
        return self._tm.counter


def setNumThreads(nthreads: int) -> None:  # noqa: N802
    cfg = rustcv.parallel_config()
    updated = rustcv.ParallelConfig(
        num_threads=max(0, int(nthreads)),
        min_pixels=cfg.min_pixels,
        min_rows_per_chunk=cfg.min_rows_per_chunk,
    )
    rustcv.set_parallel_config(updated)


def getNumThreads() -> int:  # noqa: N802
    return rustcv.parallel_config().num_threads


# ---------------------------------------------------------------------------
# Explicit Fail-Loud Guardrails for Scheduled / Out-of-Scope OpenCV APIs
# ---------------------------------------------------------------------------


def _not_implemented(name: str, hint: str) -> Any:
    raise NotImplementedError(f"cv2.{name} is not implemented in rustcv.cv2 v0.1.0. {hint}")


def VideoWriter(*args: Any, **kwargs: Any) -> Any:  # noqa: N802
    _ = (args, kwargs)
    return _not_implemented(
        "VideoWriter", "Offline video writing is scheduled for v0.3.0; use PyAV/imageio-ffmpeg."
    )


def VideoWriter_fourcc(*args: Any, **kwargs: Any) -> Any:  # noqa: N802
    _ = (args, kwargs)
    return _not_implemented("VideoWriter_fourcc", "Scheduled for v0.3.0 alongside VideoWriter.")


def getWindowProperty(*args: Any, **kwargs: Any) -> Any:  # noqa: N802
    _ = (args, kwargs)
    return _not_implemented("getWindowProperty", "Use rustcv.is_window_open(winname) instead.")


def erode(*args: Any, **kwargs: Any) -> Any:
    _ = (args, kwargs)
    return _not_implemented("erode", "Morphology operators are scheduled for v0.2.0.")


def dilate(*args: Any, **kwargs: Any) -> Any:
    _ = (args, kwargs)
    return _not_implemented("dilate", "Morphology operators are scheduled for v0.2.0.")


def morphologyEx(*args: Any, **kwargs: Any) -> Any:  # noqa: N802
    _ = (args, kwargs)
    return _not_implemented("morphologyEx", "Morphology operators are scheduled for v0.2.0.")


def findContours(*args: Any, **kwargs: Any) -> Any:  # noqa: N802
    _ = (args, kwargs)
    return _not_implemented("findContours", "Contour extraction is scheduled for v0.2.0.")


def adaptiveThreshold(*args: Any, **kwargs: Any) -> Any:  # noqa: N802
    _ = (args, kwargs)
    return _not_implemented("adaptiveThreshold", "Scheduled for v0.2.0.")


__all__ = [
    "dnn",
    "error",
    "CV_8U",
    "CV_16U",
    "CV_16S",
    "CV_32F",
    "IMREAD_UNCHANGED",
    "IMREAD_GRAYSCALE",
    "IMREAD_COLOR",
    "COLOR_BGR2BGRA",
    "COLOR_BGRA2BGR",
    "COLOR_BGR2RGB",
    "COLOR_RGB2BGR",
    "COLOR_BGR2GRAY",
    "COLOR_GRAY2BGR",
    "COLOR_BGR2HSV",
    "INTER_NEAREST",
    "INTER_LINEAR",
    "INTER_CUBIC",
    "INTER_AREA",
    "ROTATE_90_CLOCKWISE",
    "ROTATE_180",
    "ROTATE_90_COUNTERCLOCKWISE",
    "BORDER_CONSTANT",
    "BORDER_REPLICATE",
    "THRESH_BINARY",
    "THRESH_OTSU",
    "COLORMAP_JET",
    "COLORMAP_INFERNO",
    "FILLED",
    "FONT_HERSHEY_SIMPLEX",
    "CAP_ANY",
    "CAP_PROP_FRAME_WIDTH",
    "CAP_PROP_FRAME_HEIGHT",
    "CAP_PROP_FPS",
    "imread",
    "imdecode",
    "imwrite",
    "imencode",
    "cvtColor",
    "flip",
    "rotate",
    "resize",
    "getRotationMatrix2D",
    "warpAffine",
    "warpPerspective",
    "remap",
    "GaussianBlur",
    "blur",
    "boxFilter",
    "Sobel",
    "Canny",
    "threshold",
    "createCLAHE",
    "applyColorMap",
    "pyrDown",
    "pyrUp",
    "calcHist",
    "equalizeHist",
    "rectangle",
    "line",
    "circle",
    "polylines",
    "putText",
    "VideoCapture",
    "imshow",
    "waitKey",
    "destroyWindow",
    "destroyAllWindows",
    "TickMeter",
    "setNumThreads",
    "getNumThreads",
    "VideoWriter",
    "VideoWriter_fourcc",
    "getWindowProperty",
    "erode",
    "dilate",
    "morphologyEx",
    "findContours",
    "adaptiveThreshold",
]
