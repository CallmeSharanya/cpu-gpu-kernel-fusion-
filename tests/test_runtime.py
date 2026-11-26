"""Tests for single-frame planned runtime execution."""

import unittest
from unittest import mock

import numpy as np

from cpu_gpu_kernel_fusion.config import PipelineConfig
from cpu_gpu_kernel_fusion.pipeline import deterministic_image, run_cpu_pipeline
from cpu_gpu_kernel_fusion.planner.cost_model import CostModel
from cpu_gpu_kernel_fusion.planner.dp import PlacementPlanner
from cpu_gpu_kernel_fusion.runtime.adaptive import AdaptivePipelineRunner
from cpu_gpu_kernel_fusion.runtime.runner import (
    RuntimeResult,
    RuntimeStageMeasurement,
    execute_plan,
)


class PlannedRuntimeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = PipelineConfig(
            input_width=32,
            input_height=24,
            resize_width=40,
            resize_height=30,
            blur_kernel_size=3,
            threshold=96,
        )
        self.image = deterministic_image(
            self.config.input_width, self.config.input_height
        )

    def test_cpu_plan_matches_reference_pipeline_and_records_stages(self) -> None:
        stages = ("resize", "denoise", "edge", "threshold")
        costs = CostModel(
            stage_cost_ms={stage: {"cpu": 1.0} for stage in stages},
            transition_ms={},
        )
        plan = PlacementPlanner().plan(stages, costs)
        expected, _ = run_cpu_pipeline(self.image, self.config)

        result = execute_plan(self.image, self.config, plan)

        np.testing.assert_array_equal(result.output, expected)
        self.assertEqual(tuple(item.stage for item in result.stages), stages)
        self.assertTrue(all(item.backend == "cpu" for item in result.stages))
        self.assertEqual(result.transfers, ())
        self.assertGreaterEqual(result.total_elapsed_ms, 0)

    def test_gpu_plan_reports_missing_optional_gpu_backend(self) -> None:
        stages = ("resize", "denoise", "edge", "threshold")
        costs = CostModel(
            stage_cost_ms={stage: {"cpu": 10.0, "gpu": 0.1} for stage in stages},
            transition_ms={("cpu", "gpu"): 1.0, ("gpu", "cpu"): 1.0},
        )
        plan = PlacementPlanner().plan(stages, costs)

        with mock.patch(
            "cpu_gpu_kernel_fusion.runtime.runner.importlib.import_module",
            side_effect=ModuleNotFoundError("cupy is not installed"),
        ):
            with self.assertRaisesRegex(RuntimeError, "optional CuPy dependency"):
                execute_plan(self.image, self.config, plan)

    def test_runtime_requires_cpu_start_and_end_for_host_images(self) -> None:
        stages = ("resize", "denoise", "edge", "threshold")
        costs = CostModel(
            stage_cost_ms={stage: {"cpu": 1.0, "gpu": 0.1} for stage in stages},
            transition_ms={("cpu", "gpu"): 1.0, ("gpu", "cpu"): 1.0},
        )
        plan = PlacementPlanner().plan(
            stages, costs, start_device="gpu", end_device="cpu"
        )

        with self.assertRaisesRegex(ValueError, "CPU input and output"):
            execute_plan(self.image, self.config, plan)

    def test_adaptive_runner_replans_after_measured_frame_drift(self) -> None:
        stages = ("resize", "denoise", "edge", "threshold")
        costs = CostModel(
            stage_cost_ms={stage: {"cpu": 10.0} for stage in stages},
            transition_ms={},
        )
        runner = AdaptivePipelineRunner(
            self.config, costs, ewma_alpha=1.0, drift_threshold=0.2
        )
        measured_stages = tuple(
            RuntimeStageMeasurement(
                stage=stage,
                backend="cpu",
                input_shape="32x24",
                output_shape="30x40",
                elapsed_ms=30.0 if stage == "denoise" else 10.0,
            )
            for stage in stages
        )
        fake_execution = RuntimeResult(
            output=self.image,
            stages=measured_stages,
            transfers=(),
            total_elapsed_ms=60.0,
        )

        with mock.patch(
            "cpu_gpu_kernel_fusion.runtime.adaptive.execute_plan",
            return_value=fake_execution,
        ):
            result = runner.process(self.image)

        self.assertEqual(result.plan_used.total_ms, 40.0)
        self.assertTrue(result.adaptations[1].replanned)
        self.assertEqual(result.next_plan.total_ms, 60.0)


if __name__ == "__main__":
    unittest.main()
