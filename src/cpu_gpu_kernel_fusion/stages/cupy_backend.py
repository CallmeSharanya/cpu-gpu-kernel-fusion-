"""Optional CuPy implementations; importing this module requires CuPy."""

import cupy as cp
from cupyx.scipy import ndimage


def _validate_image(image: cp.ndarray) -> None:
    if not isinstance(image, cp.ndarray):
        raise TypeError("CuPy stage input must be a CuPy array")
    if image.ndim != 2:
        raise ValueError("Image must be a two-dimensional grayscale array")
    if image.dtype != cp.uint8:
        raise ValueError("Image dtype must be uint8")
    if image.size == 0:
        raise ValueError("Image must not be empty")


def resize(image: cp.ndarray, width: int, height: int) -> cp.ndarray:
    _validate_image(image)
    if width <= 0 or height <= 0:
        raise ValueError("Resize dimensions must be positive")
    zoom = (height / image.shape[0], width / image.shape[1])
    output = ndimage.zoom(image, zoom, order=1, mode="nearest", prefilter=False)
    return output[:height, :width].astype(cp.uint8, copy=False)


def denoise(image: cp.ndarray, kernel_size: int) -> cp.ndarray:
    _validate_image(image)
    if kernel_size <= 0 or kernel_size % 2 == 0:
        raise ValueError("Gaussian blur kernel size must be a positive odd integer")
    if kernel_size == 1:
        return image.copy()
    if kernel_size == 3:
        weights = cp.asarray([1, 2, 1], dtype=cp.int32)
        horizontal = ndimage.correlate1d(
            image.astype(cp.int32), weights, axis=1, mode="mirror"
        )
        total = ndimage.correlate1d(horizontal, weights, axis=0, mode="mirror")
        return ((total + 8) // 16).astype(cp.uint8)
    sigma = max((kernel_size - 1) / 6, 0.1)
    output = ndimage.gaussian_filter(image.astype(cp.float32), sigma=sigma, mode="nearest")
    return cp.clip(cp.rint(output), 0, 255).astype(cp.uint8)


def edge(image: cp.ndarray) -> cp.ndarray:
    _validate_image(image)
    floating = image.astype(cp.float32)
    horizontal = ndimage.sobel(floating, axis=1, mode="mirror")
    vertical = ndimage.sobel(floating, axis=0, mode="mirror")
    magnitude = cp.sqrt(horizontal * horizontal + vertical * vertical)
    return cp.clip(magnitude, 0, 255).astype(cp.uint8)


def threshold(image: cp.ndarray, threshold_value: int) -> cp.ndarray:
    _validate_image(image)
    if not 0 <= threshold_value <= 255:
        raise ValueError("Threshold value must be between 0 and 255")
    return cp.where(image > threshold_value, 255, 0).astype(cp.uint8)
