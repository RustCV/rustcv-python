"""OpenCV `cv2.dnn` compatibility shim backed by RustCV's fused `blob_from_image`."""

from __future__ import annotations

from typing import Any

import numpy as np

import rustcv

CV_32F = 5


def blobFromImage(  # noqa: N802
    image: Any,
    scalefactor: float = 1.0,
    size: tuple[int, int] = (0, 0),
    mean: tuple[float, float, float] | float = (0.0, 0.0, 0.0),
    swapRB: bool = False,  # noqa: N803
    crop: bool = False,
    ddepth: int = CV_32F,
) -> np.ndarray[Any, Any]:
    """Drop-in `cv2.dnn.blobFromImage` routed to RustCV's single-pass fused kernel.

    Returns a contiguous `(1, C, H, W)` `float32` NumPy array.
    """
    if crop:
        raise NotImplementedError(
            "cv2.dnn.blobFromImage(crop=True) is not yet supported in rustcv.cv2; "
            "use rustcv.Mat.crop(...) followed by rustcv.blob_from_image(...)."
        )
    if ddepth != CV_32F:
        raise NotImplementedError(
            f"cv2.dnn.blobFromImage(ddepth={ddepth}) only supports CV_32F ({CV_32F}); "
            "for FP16 tensors use rustcv.blob_from_image with ElementType.F16."
        )

    arr = np.asarray(image)
    h_in, w_in = int(arr.shape[0]), int(arr.shape[1])
    target_w = int(size[0]) if size[0] > 0 else w_in
    target_h = int(size[1]) if size[1] > 0 else h_in

    if isinstance(mean, (int, float)):
        mean_tuple = (float(mean), float(mean), float(mean))
    else:
        vals = tuple(float(v) for v in mean)
        if len(vals) == 1:
            mean_tuple = (vals[0], vals[0], vals[0])
        elif len(vals) >= 3:
            mean_tuple = (vals[0], vals[1], vals[2])
        else:
            raise ValueError("mean must be a scalar or 3-element tuple")

    # OpenCV computes (pixel - mean) * scalefactor; RustCV computes (pixel * scale - mean) / std.
    # Scaling mean by scalefactor makes both formulas mathematically identical.
    scaled_mean = (
        mean_tuple[0] * scalefactor,
        mean_tuple[1] * scalefactor,
        mean_tuple[2] * scalefactor,
    )

    cfg = rustcv.BlobConfig(
        width=target_w,
        height=target_h,
        resize_mode=rustcv.BlobResizeMode.resize(),
        interpolation=rustcv.Interpolation.Bilinear,
        swap_rb=bool(swapRB),
        scale=float(scalefactor),
        mean=scaled_mean,
        std=(1.0, 1.0, 1.0),
        layout=rustcv.TensorLayout.Chw,
        elem_type=rustcv.ElementType.F32,
    )
    mat, _ = rustcv.blob_from_image(arr, cfg)
    out = np.asarray(mat)
    # Add batch dimension N=1 -> (1, C, H, W) matching cv2.dnn.blobFromImage.
    return np.expand_dims(out, axis=0)


__all__ = ["blobFromImage"]
