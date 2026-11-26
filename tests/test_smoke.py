"""Focused tests for the CPU pipeline contract."""

import unittest

import numpy as np

from cpu_gpu_kernel_fusion.config import PipelineConfig
from cpu_gpu_kernel_fusion.pipeline import deterministic_image, run_cpu_pipeline
from cpu_gpu_kernel_fusion.profiler.runner import profile_cpu_pipeline
from cpu_gpu_kernel_fusion.stages import cpu


class CpuPipelineSmokeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = PipelineConfig(
            input_width=32,
            input_height=32,
            resize_width=48,
            resize_height=48,
            blur_kernel_size=3,
            threshold=96,
        )

    def test_pipeline_runs_all_stages_with_grayscale_uint8_output(self) -> None:
        image = deterministic_image(self.config.input_width, self.config.input_height)

        output, measurements = run_cpu_pipeline(image, self.config)

        self.assertEqual([item.stage for item in measurements], [
            "resize",
            "denoise",
            "edge",
            "threshold",
        ])
        self.assertEqual(output.shape, (48, 48))
        self.assertEqual(output.dtype, np.uint8)
        self.assertTrue(set(np.unique(output)).issubset({0, 255}))

    def test_fixture_is_deterministic(self) -> None:
        first = deterministic_image(16, 12)
        second = deterministic_image(16, 12)

        np.testing.assert_array_equal(first, second)

    def test_reference_stages_preserve_contract_and_expected_values(self) -> None:
        image = np.full((8, 10), 80, dtype=np.uint8)

        resized = cpu.resize(image, 5, 4)
        denoised = cpu.denoise(image, 3)
        edges = cpu.edge(image)
        thresholded = cpu.threshold(image, 79)

        self.assertEqual((resized.shape, resized.dtype), ((4, 5), np.uint8))
        np.testing.assert_array_equal(denoised, image)
        self.assertFalse(np.any(edges))
        self.assertTrue(np.all(thresholded == 255))

    def test_reference_stages_reject_invalid_arguments(self) -> None:
        image = np.zeros((4, 4), dtype=np.uint8)

        with self.assertRaises(ValueError):
            cpu.resize(image, 0, 4)
        with self.assertRaises(ValueError):
            cpu.denoise(image, 2)
        with self.assertRaises(ValueError):
            cpu.threshold(image, 256)
        with self.assertRaises(ValueError):
            cpu.edge(np.zeros((4, 4), dtype=np.float32))

    def test_profiler_records_repeated_raw_samples_and_summaries(self) -> None:
        image = deterministic_image(self.config.input_width, self.config.input_height)

        run_id, measurements, summary = profile_cpu_pipeline(
            image, self.config, warmups=1, repetitions=3
        )

        self.assertTrue(run_id)
        self.assertEqual(len(measurements), 12)
        self.assertEqual({item.stage for item in measurements}, {
            "resize",
            "denoise",
            "edge",
            "threshold",
        })
        for stage, stats in summary.items():
            samples = [item for item in measurements if item.stage == stage]
            self.assertEqual([item.iteration for item in samples], [0, 1, 2])
            self.assertTrue(all(item.elapsed_ms >= 0 for item in samples))
            self.assertEqual(set(stats), {"median_ms", "iqr_ms", "p95_ms"})
