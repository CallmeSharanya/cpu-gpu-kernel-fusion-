"""Repeated per-stage profiling with raw samples and robust summaries."""

from collections.abc import Callable
from time import perf_counter
from uuid import uuid4

import numpy as np

from cpu_gpu_kernel_fusion.config import PipelineConfig
from cpu_gpu_kernel_fusion.contracts import Image, StageMeasurement, validate_image
from cpu_gpu_kernel_fusion.stages import cpu


def profile_cpu_pipeline(
    image: Image, config: PipelineConfig, warmups: int = 3, repetitions: int = 30
) -> tuple[str, list[StageMeasurement], dict[str, dict[str, float]]]:
    config.validate()
    validate_image(image)
    if warmups < 0:
        raise ValueError("warmups must be non-negative")
    if repetitions < 1:
        raise ValueError("repetitions must be positive")

    stages: tuple[tuple[str, Callable[[Image], Image]], ...] = (
        ("resize", lambda frame: cpu.resize(frame, config.resize_width, config.resize_height)),
        ("denoise", lambda frame: cpu.denoise(frame, config.blur_kernel_size)),
        ("edge", cpu.edge),
        ("threshold", lambda frame: cpu.threshold(frame, config.threshold)),
    )
    run_id = str(uuid4())
    measurements: list[StageMeasurement] = []
    summary: dict[str, dict[str, float]] = {}
    current = image

    for name, operation in stages:
        for _ in range(warmups):
            operation(current)

        input_shape = "x".join(str(dimension) for dimension in current.shape)
        samples: list[float] = []
        output = current
        for iteration in range(repetitions):
            started = perf_counter()
            output = operation(current)
            elapsed_ms = (perf_counter() - started) * 1000
            validate_image(output)
            samples.append(elapsed_ms)
            measurements.append(
                StageMeasurement(
                    stage=name,
                    backend="cpu",
                    iteration=iteration,
                    input_shape=input_shape,
                    output_shape="x".join(str(dimension) for dimension in output.shape),
                    dtype=str(output.dtype),
                    elapsed_ms=elapsed_ms,
                )
            )

        quartiles = np.percentile(samples, [25, 50, 75, 95])
        summary[name] = {
            "median_ms": float(quartiles[1]),
            "iqr_ms": float(quartiles[2] - quartiles[0]),
            "p95_ms": float(quartiles[3]),
        }
        current = output

    return run_id, measurements, summary
