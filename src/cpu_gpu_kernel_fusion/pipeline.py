"""CPU pipeline execution and per-stage timing."""

from time import perf_counter

import numpy as np

from cpu_gpu_kernel_fusion.config import PipelineConfig
from cpu_gpu_kernel_fusion.contracts import Image, StageMeasurement, validate_image
from cpu_gpu_kernel_fusion.stages import cpu


def deterministic_image(width: int, height: int) -> Image:
    if width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be positive")
    y, x = np.indices((height, width), dtype=np.uint16)
    return ((x * 7 + y * 11 + ((x // 4 + y // 4) % 2) * 80) % 256).astype(
        np.uint8
    )


def run_cpu_pipeline(
    image: Image, config: PipelineConfig
) -> tuple[Image, list[StageMeasurement]]:
    config.validate()
    validate_image(image)
    measurements: list[StageMeasurement] = []

    operations = (
        ("resize", lambda frame: cpu.resize(frame, config.resize_width, config.resize_height)),
        ("denoise", lambda frame: cpu.denoise(frame, config.blur_kernel_size)),
        ("edge", cpu.edge),
        ("threshold", lambda frame: cpu.threshold(frame, config.threshold)),
    )
    current = image
    for name, operation in operations:
        input_shape = "x".join(str(dimension) for dimension in current.shape)
        started = perf_counter()
        output = operation(current)
        elapsed_ms = (perf_counter() - started) * 1000
        validate_image(output)
        measurements.append(
            StageMeasurement(
                stage=name,
                backend="cpu",
                iteration=0,
                input_shape=input_shape,
                output_shape="x".join(str(dimension) for dimension in output.shape),
                dtype=str(output.dtype),
                elapsed_ms=elapsed_ms,
            )
        )
        current = output
    return current, measurements
