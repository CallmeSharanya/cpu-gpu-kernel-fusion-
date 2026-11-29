"""CPU reference implementations of the image-processing stages."""

import cv2
import numpy as np

from cpu_gpu_kernel_fusion.contracts import Image, validate_image


def resize(image: Image, width: int, height: int) -> Image:
    validate_image(image)
    if width <= 0 or height <= 0:
        raise ValueError("Resize dimensions must be positive")
    interpolation = (
        cv2.INTER_AREA
        if width < image.shape[1] or height < image.shape[0]
        else cv2.INTER_LINEAR
    )
    return cv2.resize(image, (width, height), interpolation=interpolation)


def denoise(image: Image, kernel_size: int) -> Image:
    validate_image(image)
    if kernel_size <= 0 or kernel_size % 2 == 0:
        raise ValueError("Gaussian blur kernel size must be a positive odd integer")
    return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)


def edge(image: Image) -> Image:
    validate_image(image)
    horizontal = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=3)
    vertical = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(horizontal, vertical)
    return np.clip(magnitude, 0, 255).astype(np.uint8)


def threshold(image: Image, threshold_value: int) -> Image:
    validate_image(image)
    if not 0 <= threshold_value <= 255:
        raise ValueError("Threshold value must be between 0 and 255")
    _, output = cv2.threshold(image, threshold_value, 255, cv2.THRESH_BINARY)
    return output
