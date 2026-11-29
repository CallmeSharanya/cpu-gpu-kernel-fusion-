"""Cost-model and dynamic-programming planner tests."""

import csv
from itertools import product
from pathlib import Path
import tempfile
import unittest

from cpu_gpu_kernel_fusion.planner.cost_model import CostModel
from cpu_gpu_kernel_fusion.planner.dp import PlacementPlanner


class PlacementPlannerTests(unittest.TestCase):
    def test_dynamic_program_matches_exhaustive_search(self) -> None:
        stages = ("resize", "denoise", "edge", "threshold")
        costs = CostModel(
            stage_cost_ms={
                "resize": {"cpu": 5.0, "gpu": 2.0},
                "denoise": {"cpu": 4.0, "gpu": 1.0},
                "edge": {"cpu": 6.0, "gpu": 2.0},
                "threshold": {"cpu": 1.0, "gpu": 2.0},
            },
            transition_ms={("cpu", "gpu"): 2.0, ("gpu", "cpu"): 3.0},
        )

        plan = PlacementPlanner().plan(stages, costs)

        all_costs = []
        for choices in product(("cpu", "gpu"), repeat=len(stages)):
            previous = "cpu"
            total = 0.0
            for stage, device in zip(stages, choices):
                if device != previous:
                    total += costs.transition_cost(previous, device)
                total += costs.compute_cost(stage, device)
                previous = device
            if previous != "cpu":
                total += costs.transition_cost(previous, "cpu")
            all_costs.append(total)

        self.assertAlmostEqual(plan.total_ms, min(all_costs))
        self.assertEqual(tuple(item.stage for item in plan.placements), stages)
        explained_total = (
            sum(item.compute_cost_ms + item.transition_ms for item in plan.placements)
            + plan.final_transition_ms
        )
        self.assertAlmostEqual(plan.total_ms, explained_total)

    def test_cost_model_loads_p95_from_raw_profiler_csv(self) -> None:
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
                        {"stage": "resize", "backend": "cpu", "elapsed_ms": "2"},
                        {"stage": "resize", "backend": "cpu", "elapsed_ms": "3"},
                        {"stage": "resize", "backend": "numba", "elapsed_ms": "0.5"},
                    )
                )

            costs = CostModel.from_samples_csv(
                samples_path,
                {("cpu", "gpu"): 0.8, ("gpu", "cpu"): 1.1},
            )

        self.assertAlmostEqual(costs.compute_cost("resize", "cpu"), 2.9)
        self.assertEqual(costs.compute_cost("resize", "gpu"), 0.5)
        self.assertEqual(costs.transition_cost("cpu", "cpu"), 0.0)
        self.assertEqual(costs.transition_cost("cpu", "gpu"), 0.8)

    def test_mixed_device_costs_require_both_transfer_directions(self) -> None:
        with self.assertRaisesRegex(ValueError, "Missing measured device-transition"):
            CostModel(
                stage_cost_ms={"edge": {"cpu": 1.0, "gpu": 0.5}},
                transition_ms={("cpu", "gpu"): 0.3},
            )

    def test_cpu_only_costs_need_no_transfer_table(self) -> None:
        costs = CostModel(
            stage_cost_ms={"resize": {"cpu": 1.0}, "edge": {"cpu": 2.0}},
            transition_ms={},
        )

        plan = PlacementPlanner().plan(("resize", "edge"), costs)

        self.assertEqual(tuple(item.device for item in plan.placements), ("cpu", "cpu"))
        self.assertEqual(plan.total_ms, 3.0)


if __name__ == "__main__":
    unittest.main()
