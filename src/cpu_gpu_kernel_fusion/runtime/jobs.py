"""A bounded background job queue shared by ingestion and result polling."""

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from time import perf_counter
from uuid import uuid4

import cv2


class QueueFull(RuntimeError):
    pass


class JobQueue:
    def __init__(self, scheduler, workers=2, capacity=16, retained=16):
        self.scheduler = scheduler
        self.capacity = capacity
        self.retained = retained
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.lock = Lock()
        self.active = {}
        self.completed = OrderedDict()

    def submit(self, frames, stages, deadline_ms):
        submitted = perf_counter()
        frames = iter(frames)
        with self.lock:
            if len(self.active) >= self.capacity:
                raise QueueFull("Job queue is full")
            job_id = uuid4().hex
            self.active[job_id] = {"status": "queued"}
            try:
                self.pool.submit(self._run, job_id, frames, stages, deadline_ms, submitted)
            except RuntimeError:
                del self.active[job_id]
                raise
        return job_id

    def get(self, job_id):
        with self.lock:
            return self.active.get(job_id, self.completed.get(job_id))

    def close(self):
        self.pool.shutdown()

    def _run(self, job_id, frames, stages, deadline_ms, submitted):
        with self.lock:
            self.active[job_id] = {"status": "running"}
        try:
            outputs = []
            output_bytes = 0
            for index, image in enumerate(frames):
                if index >= 300 or image.size > 16_000_000:
                    raise ValueError("Input exceeds the frame count or pixel limit")
                remaining_ms = deadline_ms - (perf_counter() - submitted) * 1000
                output, metrics = self.scheduler.run(image, stages, remaining_ms=remaining_ms)
                ok, encoded = cv2.imencode(".png", output)
                if not ok:
                    raise RuntimeError("Could not encode output")
                output_bytes += encoded.size
                if output_bytes > 16 * 1024 * 1024:
                    raise ValueError("Job output exceeds 16 MiB")
                elapsed = (perf_counter() - submitted) * 1000
                metrics.update(job_elapsed_ms=elapsed, deadline_met=elapsed <= deadline_ms)
                outputs.append({"metrics": metrics, "png": encoded.tobytes()})
            if not outputs:
                raise ValueError("Input contains no frames")
            result = {"status": "completed", "deadline_ms": deadline_ms, "frames": outputs,
                      "deadline_met": outputs[-1]["metrics"]["deadline_met"]}
        except Exception as error:
            result = {"status": "failed", "error": str(error)}
        finally:
            close = getattr(frames, "close", None)
            if close is not None:
                close()
        with self.lock:
            del self.active[job_id]
            self.completed[job_id] = result
            if len(self.completed) > self.retained:
                self.completed.popitem(last=False)
