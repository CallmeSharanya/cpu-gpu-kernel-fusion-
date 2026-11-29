"""Reproducibility metadata for pipeline runs."""

from datetime import datetime, timezone
import os
import platform
import sys
from typing import Any
from uuid import uuid4

import cv2
import numpy as np

from cpu_gpu_kernel_fusion import __version__
from cpu_gpu_kernel_fusion.config import PipelineConfig


def build_run_metadata(config: PipelineConfig) -> dict[str, Any]:
    return {
        "run_id": str(uuid4()),
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "backend": "cpu",
        "hardware": {
            "platform": platform.platform(),
            "architecture": platform.machine(),
            "processor": platform.processor(),
            "logical_cpu_count": os.cpu_count(),
        },
        "software": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "opencv": cv2.__version__,
            "project": __version__,
        },
        "configuration": {
            "input_width": config.input_width,
            "input_height": config.input_height,
            **({
                "resize_width": config.resize_width,
                "resize_height": config.resize_height,
                "blur_kernel_size": config.blur_kernel_size,
                "threshold": config.threshold,
            } if config.pipeline is None else {
                "pipeline": [{"op": stage.op, "params": dict(stage.params)}
                             for stage in config.stages],
            }),
        },
    }
