"""Configuration loading and validation for pipeline runs."""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from cpu_gpu_kernel_fusion.operations import Stage, parse_pipeline


@dataclass(frozen=True)
class PipelineConfig:
    input_width: int
    input_height: int
    resize_width: int
    resize_height: int
    blur_kernel_size: int
    threshold: int

    pipeline: tuple[Stage, ...] | None = None

    @property
    def stages(self) -> tuple[Stage, ...]:
        if self.pipeline is not None:
            return self.pipeline
        return parse_pipeline([
            {"op": "resize", "params": {"width": self.resize_width, "height": self.resize_height}},
            {"op": "denoise", "params": {"kernel_size": self.blur_kernel_size}},
            {"op": "edge"},
            {"op": "threshold", "params": {"threshold_value": self.threshold}},
        ])

    @classmethod
    def from_json(cls, path: Path) -> "PipelineConfig":
        with path.open(encoding="utf-8") as config_file:
            data: Any = json.load(config_file)
        if not isinstance(data, dict):
            raise ValueError("Configuration must be a JSON object")

        if "pipeline" in data:
            if set(data) != {"input_width", "input_height", "pipeline"}:
                raise ValueError("Expected input_width, input_height and pipeline")
            if any(type(data[key]) is not int for key in ("input_width", "input_height")):
                raise ValueError("Input dimensions must be integers")
            config = cls(data["input_width"], data["input_height"], 1, 1, 1, 0,
                         parse_pipeline(data["pipeline"]))
            config.validate()
            return config

        expected = {
            "input_width",
            "input_height",
            "resize_width",
            "resize_height",
            "blur_kernel_size",
            "threshold",
        }
        if set(data) != expected:
            missing = sorted(expected - set(data))
            extra = sorted(set(data) - expected)
            raise ValueError(f"Invalid config keys; missing={missing}, extra={extra}")
        if any(type(value) is not int for value in data.values()):
            raise ValueError("All configuration values must be integers")

        config = cls(**data)
        config.validate()
        return config

    def validate(self) -> None:
        dimensions = (
            self.input_width,
            self.input_height,
            self.resize_width,
            self.resize_height,
        )
        if any(dimension <= 0 for dimension in dimensions):
            raise ValueError("Image dimensions must be positive")
        if self.blur_kernel_size <= 0 or self.blur_kernel_size % 2 == 0:
            raise ValueError("blur_kernel_size must be a positive odd integer")
        if not 0 <= self.threshold <= 255:
            raise ValueError("threshold must be between 0 and 255")
