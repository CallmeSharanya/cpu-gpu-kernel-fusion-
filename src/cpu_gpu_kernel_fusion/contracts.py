"""Shared image and measurement contracts."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Image = NDArray[np.uint8]


def validate_image(image: NDArray[np.generic]) -> None:
    if not isinstance(image, np.ndarray):
        raise TypeError("Image must be a NumPy array")
    if image.ndim != 2:
        raise ValueError("Image must be a two-dimensional grayscale array")
    if image.dtype != np.uint8:
        raise ValueError("Image dtype must be uint8")
    if image.size == 0:
        raise ValueError("Image must not be empty")


@dataclass(frozen=True)
class StageMeasurement:
    stage: str
    backend: str
    iteration: int
    input_shape: str
    output_shape: str
    dtype: str
    elapsed_ms: float


CSV_COLUMNS = (
    "run_id",
    "stage",
    "backend",
    "iteration",
    "input_shape",
    "output_shape",
    "dtype",
    "elapsed_ms",
)
