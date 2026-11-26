"""Tests for online adaptation and scheduler baseline strategies."""

import csv
from pathlib import Path
import tempfile
import unittest

from cpu_gpu_kernel_fusion.planner.adaptation import OnlineReplanner
from cpu_gpu_kernel_fusion.planner.baselines import (
    all_cpu_plan,
    all_gpu_plan,
    fixed_threshold_plan,
    heft_style_plan,
    mean_cost_plan,
)
from cpu_gpu_kernel_fusion.planner.cost_model import CostModel


class AdaptationAndBaselineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.stages = ("resize", "edge")
        self.costs = CostModel(
            stage_cost_ms={
                "resize": {"cpu": 10.0, "gpu": 2.0},
                "edge": {"cpu": 1.0, "gpu": 10.0},
            },
            transition_ms={("cpu", "gpu"): 1.0, ("gpu", "cpu"): 1.0},
        )

    def test_device_policies_and_threshold_use_same_cost_model(self) -> None:
        cpu_plan = all_cpu_plan(self.stages, self.costs)
        gpu_plan = all_gpu_plan(self.stages, self.costs)
        threshold_cpu = fixed_threshold_plan(self.stages, self.costs, 100, 100)
        threshold_gpu = fixed_threshold_plan(self.stages, self.costs, 101, 100)
        heft_plan = heft_style_plan(self.stages, self.costs)

        self.assertEqual(tuple(p.device for p in cpu_plan.placements), ("cpu", "cpu"))
        self.assertEqual(tuple(p.device for p in gpu_plan.placements), ("gpu", "gpu"))
        self.assertEqual(
            tuple(p.device for p in threshold_cpu.placements), ("cpu", "cpu")
        )
        self.assertEqual(
            tuple(p.device for p in threshold_gpu.placements), ("gpu", "gpu")
        )
        self.assertEqual(tuple(p.device for p in heft_plan.placements), ("gpu", "cpu"))
        self.assertEqual(gpu_plan.total_ms, 14.0)

    def test_mean_cost_baseline_uses_arithmetic_mean_from_samples(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            samples_path = Path(temporary_directory) / "samples.csv"
            with samples_path.open("w", newline="", encoding="utf-8") as samples_file:
                writer = csv.DictWriter(
                    samples_file,
                    fieldnames=("stage", "backend", "elapsed_ms"),
                )
                writer.writeheader()
                writer.writerows(
                    (
                        {"stage": "resize", "backend": "cpu", "elapsed_ms": "1"},
                        {"stage": "resize", "backend": "cpu", "elapsed_ms": "3"},
                        {"stage": "resize", "backend": "numba", "elapsed_ms": "2"},
                    )
                )
            mean_costs = CostModel.from_samples_csv(
                samples_path,
                {("cpu", "gpu"): 0.5, ("gpu", "cpu"): 0.5},
                statistic="mean",
            )

        self.assertEqual(mean_costs.compute_cost("resize", "cpu"), 2.0)
        self.assertEqual(mean_costs.compute_cost("resize", "gpu"), 2.0)
        plan = mean_cost_plan(("resize",), mean_costs)
        self.assertEqual(plan.total_ms, 2.0)
        self.assertEqual(plan.cost_statistic, "mean")

    def test_controlled_cost_drift_triggers_replanning(self) -> None:
        costs = CostModel(
            stage_cost_ms={"edge": {"cpu": 10.0, "gpu": 2.0}},
            transition_ms={("cpu", "gpu"): 1.0, ("gpu", "cpu"): 1.0},
        )
        replanner = OnlineReplanner(
            ("edge",), costs, ewma_alpha=0.5, drift_threshold=0.25
        )
        self.assertEqual(replanner.current_plan.placements[0].device, "gpu")

        stable = replanner.observe("edge", "gpu", 2.0)
        drift = replanner.observe("edge", "gpu", 20.0)

        self.assertFalse(stable.replanned)
        self.assertTrue(drift.observation.replan_required)
        self.assertTrue(drift.replanned)
        self.assertEqual(drift.plan.placements[0].device, "cpu")
        self.assertAlmostEqual(drift.observation.rolling_p95_ms, 19.1)

    def test_invalid_baseline_threshold_is_reported(self) -> None:
        with self.assertRaisesRegex(ValueError, "must be positive"):
            fixed_threshold_plan(self.stages, self.costs, 100, 0)

    def test_online_adaptation_requires_p95_starting_costs(self) -> None:
        mean_costs = CostModel(
            stage_cost_ms={"edge": {"cpu": 1.0}},
            transition_ms={},
            statistic="mean",
        )

        with self.assertRaisesRegex(ValueError, "requires an initial p95"):
            OnlineReplanner(("edge",), mean_costs)


if __name__ == "__main__":
    unittest.main()
