"""Profiler-backed per-stage p95 compute and device-transition costs."""

import csv
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Literal

import numpy as np

Device = Literal["cpu", "gpu"]
Transition = tuple[Device, Device]
CostStatistic = Literal["p95", "mean"]
_DEVICES: tuple[Device, ...] = ("cpu", "gpu")
_BACKEND_TO_DEVICE: dict[str, Device] = {
    "cpu": "cpu",
    "cupy": "gpu",
    "cuda": "gpu",
    "numba": "gpu",
}


@dataclass(frozen=True)
class CostModel:
    stage_cost_ms: dict[str, dict[Device, float]]
    transition_ms: dict[Transition, float]
    statistic: CostStatistic = "p95"

    def __post_init__(self) -> None:
        if self.statistic not in ("p95", "mean"):
            raise ValueError("statistic must be 'p95' or 'mean'")
        if not self.stage_cost_ms:
            raise ValueError("At least one stage cost is required")
        for stage, costs in self.stage_cost_ms.items():
            if not stage or not costs:
                raise ValueError("Stage names and stage cost maps must not be empty")
            for device, cost in costs.items():
                if device not in _DEVICES:
                    raise ValueError(f"Unsupported device {device!r} for stage {stage!r}")
                if not math.isfinite(cost) or cost < 0:
                    raise ValueError(f"Invalid compute cost for stage {stage!r}")
        for (source, target), cost in self.transition_ms.items():
            if source not in _DEVICES or target not in _DEVICES or source == target:
                raise ValueError(f"Invalid device transition {(source, target)!r}")
            if not math.isfinite(cost) or cost < 0:
                raise ValueError(f"Invalid transition cost for {(source, target)!r}")

        measured_devices = {
            device for costs in self.stage_cost_ms.values() for device in costs
        }
        if "cpu" in measured_devices and "gpu" in measured_devices:
            missing = {
                (source, target)
                for source in _DEVICES
                for target in _DEVICES
                if source != target and (source, target) not in self.transition_ms
            }
            if missing:
                raise ValueError(
                    f"Missing measured device-transition costs: {sorted(missing)}"
                )

    @classmethod
    def from_samples_csv(
        cls,
        samples_path: Path,
        transition_ms: dict[Transition, float] | None = None,
        statistic: Literal["p95", "mean"] = "p95",
    ) -> "CostModel":
        if statistic not in ("p95", "mean"):
            raise ValueError("statistic must be 'p95' or 'mean'")
        samples: dict[str, dict[Device, list[float]]] = {}
        with samples_path.open(newline="", encoding="utf-8") as samples_file:
            reader = csv.DictReader(samples_file)
            required_columns = {"stage", "backend", "elapsed_ms"}
            if reader.fieldnames is None or not required_columns.issubset(
                reader.fieldnames
            ):
                raise ValueError(
                    f"Profiler CSV must contain columns {sorted(required_columns)}"
                )
            for row_number, row in enumerate(reader, start=2):
                stage = row["stage"]
                backend = row["backend"]
                if not stage or backend not in _BACKEND_TO_DEVICE:
                    raise ValueError(
                        f"Invalid stage or unsupported backend on CSV row {row_number}"
                    )
                try:
                    elapsed_ms = float(row["elapsed_ms"])
                except (TypeError, ValueError) as error:
                    raise ValueError(
                        f"Invalid elapsed_ms on CSV row {row_number}"
                    ) from error
                if not math.isfinite(elapsed_ms) or elapsed_ms < 0:
                    raise ValueError(
                        f"Invalid elapsed_ms on CSV row {row_number}"
                    )
                device = _BACKEND_TO_DEVICE[backend]
                samples.setdefault(stage, {}).setdefault(device, []).append(elapsed_ms)

        stage_costs = {
            stage: {
                device: float(
                    np.percentile(values, 95)
                    if statistic == "p95"
                    else np.mean(values)
                )
                for device, values in devices.items()
            }
            for stage, devices in samples.items()
        }
        return cls(stage_costs, transition_ms or {}, statistic)

    def compute_cost(self, stage: str, device: Device) -> float:
        try:
            return self.stage_cost_ms[stage][device]
        except KeyError as error:
            raise ValueError(
                f"No measured {device} compute cost for stage {stage!r}"
            ) from error

    def transition_cost(self, source: Device, target: Device) -> float:
        if source == target:
            return 0.0
        try:
            return self.transition_ms[(source, target)]
        except KeyError as error:
            raise ValueError(
                f"No measured transfer cost for {source}-to-{target}"
            ) from error
