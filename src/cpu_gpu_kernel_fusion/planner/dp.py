"""Dynamic-programming placement planner for linear image pipelines."""

from dataclasses import dataclass
from typing import Sequence

from cpu_gpu_kernel_fusion.planner.cost_model import (
    CostModel,
    CostStatistic,
    Device,
)

_DEVICES: tuple[Device, ...] = ("cpu", "gpu")


@dataclass(frozen=True)
class StagePlacement:
    stage: str
    device: Device
    compute_cost_ms: float
    transition_ms: float


@dataclass(frozen=True)
class PlacementPlan:
    placements: tuple[StagePlacement, ...]
    final_transition_ms: float
    total_ms: float
    start_device: Device
    end_device: Device
    cost_statistic: CostStatistic = "p95"


class PlacementPlanner:
    def plan(
        self,
        stages: Sequence[str],
        costs: CostModel,
        start_device: Device = "cpu",
        end_device: Device = "cpu",
    ) -> PlacementPlan:
        if not stages:
            raise ValueError("At least one pipeline stage is required")
        if start_device not in _DEVICES or end_device not in _DEVICES:
            raise ValueError("Start and end devices must be 'cpu' or 'gpu'")
        if any(not stage for stage in stages):
            raise ValueError("Stage names must not be empty")

        # Each entry stores total cost and its predecessor for backtracking.
        previous: dict[Device, tuple[float, Device | None, float]] = {}
        for device in _DEVICES:
            if device not in costs.stage_cost_ms.get(stages[0], {}):
                continue
            transition = costs.transition_cost(start_device, device)
            compute = costs.compute_cost(stages[0], device)
            previous[device] = (transition + compute, None, transition)
        if not previous:
            raise ValueError(f"No measured placement cost for stage {stages[0]!r}")

        history = [previous]
        for stage in stages[1:]:
            current: dict[Device, tuple[float, Device | None, float]] = {}
            for device in _DEVICES:
                if device not in costs.stage_cost_ms.get(stage, {}):
                    continue
                compute = costs.compute_cost(stage, device)
                candidates = []
                for prior_device in _DEVICES:
                    if prior_device not in previous:
                        continue
                    transition = costs.transition_cost(prior_device, device)
                    candidates.append(
                        (
                            previous[prior_device][0] + transition + compute,
                            prior_device,
                            transition,
                        )
                    )
                if candidates:
                    current[device] = min(candidates, key=lambda item: item[0])
            if not current:
                raise ValueError(f"No feasible placement for stage {stage!r}")
            history.append(current)
            previous = current

        final_candidates = []
        for device in _DEVICES:
            if device in previous:
                transition = costs.transition_cost(device, end_device)
                final_candidates.append(
                    (previous[device][0] + transition, device, transition)
                )
        total, last_device, final_transition = min(
            final_candidates, key=lambda item: item[0]
        )

        selected_devices: list[Device] = []
        device: Device | None = last_device
        for stage_costs in reversed(history):
            if device is None:
                raise RuntimeError("Planner backtracking encountered a missing device")
            selected_devices.append(device)
            device = stage_costs[device][1]
        selected_devices.reverse()

        placements: list[StagePlacement] = []
        prior_device = start_device
        for stage, device in zip(stages, selected_devices):
            placements.append(
                StagePlacement(
                    stage=stage,
                    device=device,
                    compute_cost_ms=costs.compute_cost(stage, device),
                    transition_ms=costs.transition_cost(prior_device, device),
                )
            )
            prior_device = device

        return PlacementPlan(
            placements=tuple(placements),
            final_transition_ms=final_transition,
            total_ms=total,
            start_device=start_device,
            end_device=end_device,
            cost_statistic=costs.statistic,
        )
