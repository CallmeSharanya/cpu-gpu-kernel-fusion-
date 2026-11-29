"""CUDA kernel correctness checks using Numba's device simulator."""

import os
os.environ["NUMBA_ENABLE_CUDASIM"] = "1"

import unittest

import numpy as np

from cpu_gpu_kernel_fusion.kernels import cuda_kernels
from cpu_gpu_kernel_fusion.pipeline import deterministic_image
from cpu_gpu_kernel_fusion.stages import cpu


class CudaKernelSimulatorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.image = np.ascontiguousarray(deterministic_image(29, 37))

    def test_blur_naive_and_tiled_match_cpu_reference(self) -> None:
        for image in (
            self.image,
            np.ascontiguousarray(deterministic_image(5, 7)),
            np.zeros((1, 1), dtype=np.uint8),
        ):
            expected = cpu.denoise(image, 3)
            naive = cuda_kernels.run_blur(image)
            tiled = cuda_kernels.run_blur(image, optimized=True)

            np.testing.assert_array_equal(naive, expected)
            np.testing.assert_array_equal(tiled, expected)

    def test_sobel_naive_and_tiled_match_cpu_reference(self) -> None:
        for image in (
            self.image,
            np.ascontiguousarray(deterministic_image(5, 7)),
            np.zeros((1, 1), dtype=np.uint8),
        ):
            expected = cpu.edge(image)
            naive = cuda_kernels.run_sobel(image)
            tiled = cuda_kernels.run_sobel(image, optimized=True)

            np.testing.assert_allclose(naive, expected, atol=1)
            np.testing.assert_allclose(tiled, expected, atol=1)

    def test_histograms_and_threshold_match_numpy_and_cpu(self) -> None:
        expected_histogram = np.bincount(self.image.ravel(), minlength=256)

        naive = cuda_kernels.run_histogram(self.image)
        optimized = cuda_kernels.run_histogram(self.image, optimized=True)
        threshold = cuda_kernels.run_threshold(self.image, 96)

        np.testing.assert_array_equal(naive, expected_histogram)
        np.testing.assert_array_equal(optimized, expected_histogram)
        np.testing.assert_array_equal(threshold, cpu.threshold(self.image, 96))

    def test_fused_blur_sobel_matches_sequential_cpu_stages(self) -> None:
        for image in (
            self.image,
            np.ascontiguousarray(deterministic_image(5, 7)),
            np.zeros((1, 1), dtype=np.uint8),
        ):
            expected = cpu.edge(cpu.denoise(image, 3))
            actual = cuda_kernels.run_fused_blur_sobel(image)

            np.testing.assert_allclose(actual, expected, atol=1)

    def test_kernel_wrappers_reject_invalid_images_and_thresholds(self) -> None:
        with self.assertRaises(ValueError):
            cuda_kernels.run_blur(np.zeros((4, 4), dtype=np.float32))
        with self.assertRaises(ValueError):
            cuda_kernels.run_threshold(self.image, 256)


if __name__ == "__main__":
    unittest.main()
