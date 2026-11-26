"""Online latency tracking and drift-triggered placement replanning."""

from collections import defaultdict, deque
from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

from cpu_gpu_kernel_fusion.planner.cost_model import CostModel, Device
from cpu_gpu_kernel_fusion.planner.dp import PlacementPlan, PlacementPlanner


@dataclass(frozen=True)
class CostObservation:
    stage: str
    device: Device
    sample_ms: float
    ewma_ms: float
    rolling_p95_ms: float
    relative_drift: float
    replan_required: bool


class AdaptiveCostTracker:
    def __init__(
        self,
        initial_costs: CostModel,
        window_size: int = 30,
        ewma_alpha: float = 0.2,
        drift_threshold: float = 0.2,
    ) -> None:
        if initial_costs.statistic != "p95":
            raise ValueError("Online adaptation requires an initial p95 cost model")
        if window_size < 1:
            raise ValueError("window_size must be positive")
        if not math.isfinite(ewma_alpha) or not 0 < ewma_alpha <= 1:
            raise ValueError("ewma_alpha must be in (0, 1]")
        if not math.isfinite(drift_threshold) or drift_threshold < 0:
            raise ValueError("drift_threshold must be finite and non-negative")
        self._initial_costs = initial_costs
        self._samples: dict[tuple[str, Device], deque[float]] = defaultdict(
            lambda: deque(maxlen=window_size)
        )
        self._ewma: dict[tuple[str, Device], float] = {
            (stage, device): cost
            for stage, device_costs in initial_costs.stage_cost_ms.items()
            for device, cost in device_costs.items()
        }
        self._alpha = ewma_alpha
        self._drift_threshold = drift_threshold

    def observe(self, stage: str, device: Device, elapsed_ms: float) -> CostObservation:
        if not math.isfinite(elapsed_ms) or elapsed_ms < 0:
            raise ValueError("Observed latency must be finite and non-negative")
        key = (stage, device)
        if key not in self._ewma:
            raise ValueError(f"No initial {device} cost for stage {stage!r}")

        previous = self._ewma[key]
        updated = self._alpha * elapsed_ms + (1 - self._alpha) * previous
        denominator = max(abs(previous), 1e-12)
        relative_drift = abs(updated - previous) / denominator
        self._ewma[key] = updated
        samples = self._samples[key]
        samples.append(elapsed_ms)
        rolling_p95 = float(np.percentile(tuple(samples), 95))
        return CostObservation(
            stage=stage,
            device=device,
            sample_ms=elapsed_ms,
            ewma_ms=updated,
            rolling_p95_ms=rolling_p95,
            relative_drift=relative_drift,
            replan_required=relative_drift > self._drift_threshold,
        )

    def cost_model(self) -> CostModel:
        updated_costs = {
            stage: dict(device_costs)
            for stage, device_costs in self._initial_costs.stage_cost_ms.items()
        }
        for (stage, device), samples in self._samples.items():
            if samples:
                updated_costs[stage][device] = float(np.percentile(tuple(samples), 95))
        return CostModel(
            updated_costs,
            dict(self._initial_costs.transition_ms),
            self._initial_costs.statistic,
        )


@dataclass(frozen=True)
class AdaptationResult:
    observation: CostObservation
    plan: PlacementPlan
    replanned: bool


class OnlineReplanner:
    def __init__(
        self,
        stages: Sequence[str],
        initial_costs: CostModel,
        start_device: Device = "cpu",
        end_device: Device = "cpu",
        window_size: int = 30,
        ewma_alpha: float = 0.2,
        drift_threshold: float = 0.2,
    ) -> None:
        if not stages:
            raise ValueError("At least one stage is required")
        self._stages = tuple(stages)
        self._costs = AdaptiveCostTracker(
            initial_costs, window_size, ewma_alpha, drift_threshold
        )
        self._planner = PlacementPlanner()
        self._start_device = start_device
        self._end_device = end_device
        self.current_plan = self._planner.plan(
            self._stages, initial_costs, start_device, end_device
        )

    def observe(
        self, stage: str, device: Device, elapsed_ms: float
    ) -> AdaptationResult:
        observation = self._costs.observe(stage, device, elapsed_ms)
        if observation.replan_required:
            self.current_plan = self._planner.plan(
                self._stages,
                self._costs.cost_model(),
                self._start_device,
                self._end_device,
            )
        return AdaptationResult(
            observation=observation,
            plan=self.current_plan,
            replanned=observation.replan_required,
        )
