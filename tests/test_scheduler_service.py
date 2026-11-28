"""Regression coverage for frame-aware placement and asynchronous ingestion."""

import base64
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
import unittest

import cv2
import numpy as np

from cpu_gpu_kernel_fusion.api import create_app
from cpu_gpu_kernel_fusion.operations import parse_pipeline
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
