"""Regression coverage for frame-aware placement and asynchronous ingestion."""

import base64
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

from cpu_gpu_kernel_fusion.api import create_app
from cpu_gpu_kernel_fusion.operations import parse_pipeline
from cpu_gpu_kernel_fusion.runtime.benchmark import run_trial
from cpu_gpu_kernel_fusion.runtime.inputs import load_frames, uploaded_video_frames
from cpu_gpu_kernel_fusion.runtime.jobs import JobQueue
from cpu_gpu_kernel_fusion.runtime.scheduler import Scheduler


class SchedulerServiceTests(unittest.TestCase):
    def test_plans_by_shape_and_considers_fusion_and_transfers(self):
        scheduler = Scheduler(enable_gpu=False)
        scheduler.cupy = object()
        scheduler.fusion = True
        pipeline = parse_pipeline([
            {"op": "denoise", "params": {"kernel_size": 3}}, {"op": "edge"}
        ])
        small, _, _ = scheduler.plan(pipeline, (16, 16))
        large, _, _ = scheduler.plan(pipeline, (2000, 2000))
        self.assertEqual([step.backend for step in small], ["cpu", "cpu"])
        self.assertEqual([step.backend for step in large], ["fused"])
        key = scheduler._transfer_key("cpu", "gpu", (2000, 2000))
        scheduler._record(key, 100)
        updated, _, _ = scheduler.plan(pipeline, (2000, 2000))
        self.assertEqual([step.backend for step in updated], ["cpu", "cpu"])

    def test_deadline_changes_placement_and_gpu_busy_avoids_slot_wait(self):
        scheduler = Scheduler(enable_gpu=False)
        scheduler.cupy = object()
        stages = parse_pipeline([{"op": "edge"}])
        shape = (2000, 2000)
        fast, _ = scheduler._choose(stages, shape, 8, "adaptive", False)
        slack, _ = scheduler._choose(stages, shape, 100, "adaptive", False)
        self.assertEqual(fast[0][0].backend, "cupy")
        self.assertEqual(slack[0][0].backend, "cpu")
        with scheduler.gpu_slot:
            busy, _ = scheduler._choose(stages, shape, 8, "adaptive", False)
        self.assertEqual(busy[0][0].backend, "cpu")

    def test_recovery_probe_requires_slack_and_stale_gpu_cost_expires(self):
        scheduler = Scheduler(enable_gpu=False)
        scheduler.cupy = object()
        stages = parse_pipeline([{"op": "edge"}])
        shape = (2000, 2000)
        key, seed = scheduler._compute_keys(stages, [shape, shape], 0, 1, "cupy")
        scheduler._record(key, 30)
        scheduler.frames_since_probe = scheduler.probe_interval
        _, probe = scheduler._choose(stages, shape, 10, "adaptive", False)
        self.assertFalse(probe)
        plan, probe = scheduler._choose(stages, shape, 50, "adaptive", False)
        self.assertTrue(probe)
        self.assertEqual(plan[0][0].backend, "cupy")
        scheduler.gpu_sample_times[key] -= scheduler.gpu_sample_ttl_s
        self.assertEqual(scheduler._estimate(key, 1.0, seed), 1.0)
        scheduler._record(key, 0.8)
        self.assertEqual(scheduler._estimate(key, 1.0, seed), 0.8)

    def test_gpu_output_agrees_with_cpu_on_supported_stages(self):
        scheduler = Scheduler()
        if scheduler.cupy is None:
            self.skipTest("CUDA is unavailable")
        image = np.random.default_rng(21).integers(0, 256, (29, 31), dtype=np.uint8)
        stages = parse_pipeline([
            {"op": "denoise", "params": {"kernel_size": 3}}, {"op": "edge"},
        ])
        for pipeline in (stages[:1], stages[1:], stages):
            cpu_output, _ = scheduler.run(image, pipeline, placement="cpu")
            gpu_output, _ = scheduler.run(image, pipeline, placement="gpu")
            np.testing.assert_allclose(gpu_output, cpu_output, rtol=0, atol=1)

    def test_benchmark_reports_phase_deadlines_and_quality(self):
        image = np.full((8, 8), 150, dtype=np.uint8)
        stages = parse_pipeline([{"op": "threshold", "params": {"threshold_value": 100}}])
        args = SimpleNamespace(samples=None, cpu_only=True, workers=1, deadline_ms=100,
                               period_ms=5, frames_per_phase=2, max_pixel_error=0)
        trial = run_trial(image, stages, np.full_like(image, 255), args, "cpu")
        self.assertTrue(trial["quality_pass"])
        self.assertEqual(len(trial["frames"]), 6)
        self.assertEqual(set(trial["phases"]), {"idle", "busy", "recovery"})

    def test_folder_and_uploaded_video_decode_real_frames(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            image = np.full((16, 24), 100, dtype=np.uint8)
            self.assertTrue(cv2.imwrite(str(folder / "frame.png"), image))
            loaded, = load_frames(folder)
            np.testing.assert_array_equal(loaded, image)

            path = folder / "frames.avi"
            writer = cv2.VideoWriter(
                str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (24, 16)
            )
            try:
                if not writer.isOpened():
                    self.skipTest("OpenCV MJPEG encoder is unavailable")
                for level in (80, 120):
                    writer.write(np.full((16, 24, 3), level, dtype=np.uint8))
            finally:
                writer.release()
            frames = list(uploaded_video_frames(path.read_bytes()))
            self.assertEqual(len(frames), 2)
            self.assertTrue(all(frame.shape == image.shape for frame in frames))
            self.assertLess(frames[0].mean(), frames[1].mean())

    def test_batch_returns_outputs_and_metrics_for_custom_pipeline(self):
        jobs = JobQueue(Scheduler(enable_gpu=False), workers=1)
        self.addCleanup(jobs.close)
        app = create_app(jobs)

        def request(method, path, data=None):
            payload = json.dumps(data).encode() if data is not None else b""
            status = []
            output = app({"REQUEST_METHOD": method, "PATH_INFO": path,
                          "CONTENT_LENGTH": str(len(payload)), "wsgi.input": BytesIO(payload)},
                         lambda value, headers: status.append(value))
            return status[0], json.loads(b"".join(output))

        def encoded_frame(shape):
            ok, png = cv2.imencode(".png", np.full(shape, 150, dtype=np.uint8))
            self.assertTrue(ok)
            return base64.b64encode(png).decode()

        status, job = request("POST", "/process", {
            "batch": [encoded_frame((7, 10)), encoded_frame((5, 8))],
            "pipeline": [{"op": "threshold", "params": {"threshold_value": 100}}],
            "deadline_ms": 0.000001,
            "frame_deadline_ms": 0.000001,
        })
        self.assertEqual(status, "202 Accepted")
        until = monotonic() + 5
        while True:
            status, result = request("GET", job["url"])
            if result["status"] not in ("queued", "running") or monotonic() >= until:
                break
            sleep(0.01)
        self.assertEqual(result["status"], "completed", result)
        self.assertFalse(result["deadline_met"])
        self.assertEqual(len(result["frames"]), 2)
        for frame, shape in zip(result["frames"], [(7, 10), (5, 8)]):
            output = cv2.imdecode(np.frombuffer(base64.b64decode(frame["png"]), dtype=np.uint8),
                                  cv2.IMREAD_GRAYSCALE)
            np.testing.assert_array_equal(output, np.full(shape, 255, dtype=np.uint8))
            self.assertEqual(frame["metrics"]["stages"][0]["backend"], "cpu")
            metrics = frame["metrics"]
            self.assertFalse(metrics["frame_deadline_met"])
            self.assertAlmostEqual(
                metrics["elapsed_ms"],
                sum(metrics[key] for key in ("planning_ms", "gpu_wait_ms", "compute_ms",
                                             "transfer_ms", "runtime_overhead_ms")),
                places=5,
            )
