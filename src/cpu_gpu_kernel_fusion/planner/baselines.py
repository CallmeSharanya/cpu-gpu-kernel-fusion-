"""Placement strategies used as scheduler baselines."""

from collections.abc import Sequence

from cpu_gpu_kernel_fusion.planner.cost_model import CostModel, Device
from cpu_gpu_kernel_fusion.planner.dp import (
    PlacementPlan,
    PlacementPlanner,
    StagePlacement,
)

_DEVICES: tuple[Device, ...] = ("cpu", "gpu")


def _fixed_device_plan(
    stages: Sequence[str],
    costs: CostModel,
    device: Device,
    start_device: Device,
    end_device: Device,
) -> PlacementPlan:
    if not stages:
        raise ValueError("At least one pipeline stage is required")
    current_device = start_device
    placements = []
    total_ms = 0.0
    for stage in stages:
        transition = costs.transition_cost(current_device, device)
        compute = costs.compute_cost(stage, device)
        placements.append(StagePlacement(stage, device, compute, transition))
        total_ms += transition + compute
        current_device = device
    final_transition = costs.transition_cost(current_device, end_device)
    return PlacementPlan(
        placements=tuple(placements),
        final_transition_ms=final_transition,
        total_ms=total_ms + final_transition,
        start_device=start_device,
        end_device=end_device,
        cost_statistic=costs.statistic,
    )


def all_cpu_plan(
    stages: Sequence[str],
    costs: CostModel,
    start_device: Device = "cpu",
    end_device: Device = "cpu",
) -> PlacementPlan:
    return _fixed_device_plan(stages, costs, "cpu", start_device, end_device)


def all_gpu_plan(
    stages: Sequence[str],
    costs: CostModel,
    start_device: Device = "cpu",
    end_device: Device = "cpu",
) -> PlacementPlan:
    return _fixed_device_plan(stages, costs, "gpu", start_device, end_device)


def fixed_threshold_plan(
    stages: Sequence[str],
    costs: CostModel,
    pixel_count: int,
    threshold_pixels: int,
    start_device: Device = "cpu",
    end_device: Device = "cpu",
) -> PlacementPlan:
    if pixel_count < 1 or threshold_pixels < 1:
        raise ValueError("Pixel count and threshold must be positive")
    device: Device = "cpu" if pixel_count <= threshold_pixels else "gpu"
    return _fixed_device_plan(stages, costs, device, start_device, end_device)


def heft_style_plan(
    stages: Sequence[str],
    costs: CostModel,
    start_device: Device = "cpu",
    end_device: Device = "cpu",
) -> PlacementPlan:
    if not stages:
        raise ValueError("At least one pipeline stage is required")
    current_device = start_device
    placements = []
    total_ms = 0.0
    for stage in stages:
        candidates = []
        for device in _DEVICES:
            try:
                transition = costs.transition_cost(current_device, device)
                compute = costs.compute_cost(stage, device)
            except ValueError:
                continue
            candidates.append((transition + compute, device, transition, compute))
        if not candidates:
            raise ValueError(f"No available placement for stage {stage!r}")
        incremental, device, transition, compute = min(
            candidates, key=lambda candidate: candidate[0]
        )
        placements.append(StagePlacement(stage, device, compute, transition))
        total_ms += incremental
        current_device = device
    final_transition = costs.transition_cost(current_device, end_device)
    return PlacementPlan(
        placements=tuple(placements),
        final_transition_ms=final_transition,
        total_ms=total_ms + final_transition,
        start_device=start_device,
        end_device=end_device,
        cost_statistic=costs.statistic,
    )


def mean_cost_plan(
    stages: Sequence[str],
    mean_costs: CostModel,
    start_device: Device = "cpu",
    end_device: Device = "cpu",
) -> PlacementPlan:
    return PlacementPlanner().plan(stages, mean_costs, start_device, end_device)
