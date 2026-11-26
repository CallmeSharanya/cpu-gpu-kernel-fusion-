"""Frame-boundary adaptive execution using observed runtime stage latencies."""

from dataclasses import dataclass

from cpu_gpu_kernel_fusion.config import PipelineConfig
from cpu_gpu_kernel_fusion.contracts import Image
from cpu_gpu_kernel_fusion.planner.adaptation import (
    AdaptationResult,
    OnlineReplanner,
)
from cpu_gpu_kernel_fusion.planner.cost_model import CostModel, Device
from cpu_gpu_kernel_fusion.planner.dp import PlacementPlan
from cpu_gpu_kernel_fusion.runtime.runner import RuntimeResult, execute_plan


@dataclass(frozen=True)
class AdaptiveFrameResult:
    execution: RuntimeResult
    plan_used: PlacementPlan
    next_plan: PlacementPlan
    adaptations: tuple[AdaptationResult, ...]


class AdaptivePipelineRunner:
    def __init__(
        self,
        config: PipelineConfig,
        costs: CostModel,
        window_size: int = 30,
        ewma_alpha: float = 0.2,
        drift_threshold: float = 0.2,
    ) -> None:
        self._config = config
        self._replanner = OnlineReplanner(
            ("resize", "denoise", "edge", "threshold"),
            costs,
            window_size=window_size,
            ewma_alpha=ewma_alpha,
            drift_threshold=drift_threshold,
        )

    @property
    def current_plan(self) -> PlacementPlan:
        return self._replanner.current_plan

    def process(self, image: Image) -> AdaptiveFrameResult:
        plan_used = self._replanner.current_plan
        execution = execute_plan(image, self._config, plan_used)
        observations: list[AdaptationResult] = []
        for measurement in execution.stages:
            if measurement.backend == "cpu":
                device: Device = "cpu"
            elif measurement.backend == "cupy":
                device = "gpu"
            else:
                raise ValueError(
                    f"Unsupported runtime backend {measurement.backend!r}"
                )
            observations.append(
                self._replanner.observe(
                    measurement.stage, device, measurement.elapsed_ms
                )
            )
        return AdaptiveFrameResult(
            execution=execution,
            plan_used=plan_used,
            next_plan=self._replanner.current_plan,
            adaptations=tuple(observations),
        )
