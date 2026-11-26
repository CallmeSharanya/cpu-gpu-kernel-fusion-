"""Single-frame execution of a CPU/GPU placement plan."""

from dataclasses import dataclass
import importlib
import math
from time import perf_counter
from typing import Any

from cpu_gpu_kernel_fusion.config import PipelineConfig
from cpu_gpu_kernel_fusion.contracts import Image, validate_image
from cpu_gpu_kernel_fusion.planner.cost_model import Device
from cpu_gpu_kernel_fusion.planner.dp import PlacementPlan
from cpu_gpu_kernel_fusion.stages import cpu

PIPELINE_STAGES = ("resize", "denoise", "edge", "threshold")


@dataclass(frozen=True)
class RuntimeStageMeasurement:
    stage: str
    backend: str
    input_shape: str
    output_shape: str
    elapsed_ms: float


@dataclass(frozen=True)
class RuntimeTransferMeasurement:
    source: Device
    target: Device
    shape: str
    elapsed_ms: float


@dataclass(frozen=True)
class RuntimeResult:
    output: Image
    stages: tuple[RuntimeStageMeasurement, ...]
    transfers: tuple[RuntimeTransferMeasurement, ...]
    total_elapsed_ms: float


def _shape_string(image: Any) -> str:
    return "x".join(str(dimension) for dimension in image.shape)


def _validate_gpu_image(cupy: Any, image: Any) -> None:
    if not isinstance(image, cupy.ndarray):
        raise TypeError("GPU stage output must be a CuPy array")
    if image.ndim != 2 or image.dtype != cupy.uint8 or image.size == 0:
        raise ValueError("GPU stage output must be a non-empty 2-D uint8 image")


def _load_cupy_backend() -> tuple[Any, Any]:
    try:
        cupy = importlib.import_module("cupy")
    except ImportError as error:
        raise RuntimeError(
            "GPU placement requires the optional CuPy dependency and NVIDIA CUDA"
        ) from error
    if not cupy.cuda.is_available():
        raise RuntimeError("GPU placement requested, but no usable CUDA device is available")
    backend = importlib.import_module(
        "cpu_gpu_kernel_fusion.stages.cupy_backend"
    )
    return cupy, backend


def _cpu_operation(stage: str, config: PipelineConfig):
    operations = {
        "resize": lambda image: cpu.resize(
            image, config.resize_width, config.resize_height
        ),
        "denoise": lambda image: cpu.denoise(image, config.blur_kernel_size),
        "edge": cpu.edge,
        "threshold": lambda image: cpu.threshold(image, config.threshold),
    }
    return operations[stage]


def _validate_plan(plan: PlacementPlan) -> None:
    stage_names = tuple(placement.stage for placement in plan.placements)
    if stage_names != PIPELINE_STAGES:
        raise ValueError(
            f"Runtime plan must contain stages in order: {PIPELINE_STAGES}"
        )
    if plan.start_device != "cpu" or plan.end_device != "cpu":
        raise ValueError("Single-frame runtime currently requires CPU input and output")
    if (
        not math.isfinite(plan.total_ms)
        or plan.total_ms < 0
        or not math.isfinite(plan.final_transition_ms)
        or plan.final_transition_ms < 0
    ):
        raise ValueError("Runtime plan costs must be finite and non-negative")
    if any(placement.device not in ("cpu", "gpu") for placement in plan.placements):
        raise ValueError("Runtime plan contains an unsupported device")
    for measurement in plan.placements:
        if (
            not math.isfinite(measurement.compute_cost_ms)
            or measurement.compute_cost_ms < 0
            or not math.isfinite(measurement.transition_ms)
            or measurement.transition_ms < 0
        ):
            raise ValueError(f"Invalid planned cost for {measurement.stage!r}")


def execute_plan(
    image: Image, config: PipelineConfig, plan: PlacementPlan
) -> RuntimeResult:
    config.validate()
    validate_image(image)
    _validate_plan(plan)

    needs_gpu = any(placement.device == "gpu" for placement in plan.placements)
    cupy = None
    gpu_stages = None
    if needs_gpu:
        cupy, gpu_stages = _load_cupy_backend()

    stage_measurements: list[RuntimeStageMeasurement] = []
    transfer_measurements: list[RuntimeTransferMeasurement] = []
    current: Any = image
    current_device: Device = "cpu"
    total_started = perf_counter()

    for placement in plan.placements:
        if placement.device != current_device:
            transfer_started = perf_counter()
            if placement.device == "gpu":
                current = cupy.asarray(current)
                cupy.cuda.get_current_stream().synchronize()
            else:
                current = cupy.asnumpy(current)
            transfer_measurements.append(
                RuntimeTransferMeasurement(
                    source=current_device,
                    target=placement.device,
                    shape=_shape_string(current),
                    elapsed_ms=(perf_counter() - transfer_started) * 1000,
                )
            )
            current_device = placement.device

        input_shape = _shape_string(current)
        operation = (
            _cpu_operation(placement.stage, config)
            if current_device == "cpu"
            else getattr(gpu_stages, placement.stage)
        )
        stage_started = perf_counter()
        output = operation(current)
        if current_device == "cpu":
            validate_image(output)
        else:
            _validate_gpu_image(cupy, output)
            cupy.cuda.get_current_stream().synchronize()
        elapsed_ms = (perf_counter() - stage_started) * 1000
        stage_measurements.append(
            RuntimeStageMeasurement(
                stage=placement.stage,
                backend="cpu" if current_device == "cpu" else "cupy",
                input_shape=input_shape,
                output_shape=_shape_string(output),
                elapsed_ms=elapsed_ms,
            )
        )
        current = output

    if current_device != "cpu":
        transfer_started = perf_counter()
        current = cupy.asnumpy(current)
        transfer_measurements.append(
            RuntimeTransferMeasurement(
                source="gpu",
                target="cpu",
                shape=_shape_string(current),
                elapsed_ms=(perf_counter() - transfer_started) * 1000,
            )
        )

    validate_image(current)
    return RuntimeResult(
        output=current,
        stages=tuple(stage_measurements),
        transfers=tuple(transfer_measurements),
        total_elapsed_ms=(perf_counter() - total_started) * 1000,
    )
