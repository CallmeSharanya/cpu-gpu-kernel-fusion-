"""Shape-aware placement and measured execution for individual frames."""

from collections import defaultdict, deque
import csv
from dataclasses import dataclass
import importlib.util
from math import prod
from threading import Lock, Semaphore
from time import perf_counter

import numpy as np

from cpu_gpu_kernel_fusion.contracts import validate_image
from cpu_gpu_kernel_fusion.operations import REGISTRY
from cpu_gpu_kernel_fusion.runtime.runner import _load_cupy_backend


@dataclass(frozen=True)
class Step:
    start: int
    stop: int
    backend: str
    cost_ms: float


class Scheduler:
    def __init__(self, samples_path=None, enable_gpu=True):
        self.samples = defaultdict(lambda: deque(maxlen=64))
        self.ewma = {}
        self.lock = Lock()
        self.gpu_slot = Semaphore(1)
        self.cupy = self.gpu_backend = None
        if enable_gpu:
            try:
                self.cupy, self.gpu_backend = _load_cupy_backend()
            except (RuntimeError, ImportError, OSError):
                pass
        self.fusion = self.cupy is not None and importlib.util.find_spec("numba") is not None
        if samples_path is not None:
            with open(samples_path, newline="", encoding="utf-8") as source:
                for row in csv.DictReader(source):
                    backend = row["backend"]
                    if backend not in ("cpu", "cupy"):
                        continue
                    key = (row["stage"], row["input_shape"], row["output_shape"],
                           row["dtype"], backend)
                    elapsed = float(row["elapsed_ms"])
                    if not np.isfinite(elapsed) or elapsed < 0:
                        raise ValueError("Invalid profiler sample duration")
                    self._record(key, elapsed)

    def _record(self, key, elapsed):
        with self.lock:
            self.samples[key].append(elapsed)
            self.ewma[key] = 0.2 * elapsed + 0.8 * self.ewma.get(key, elapsed)

    def _estimate(self, key, fallback, seed=None):
        with self.lock:
            selected = key if key in self.samples else seed
            if selected not in self.samples:
                return fallback
            return max(self.ewma[selected], float(np.percentile(self.samples[selected], 95)))

    @staticmethod
    def _shape(shape):
        return "x".join(map(str, shape))

    def _compute_keys(self, stages, shapes, start, stop, backend):
        name = "+".join(stage.op for stage in stages[start:stop])
        seed = (name, self._shape(shapes[start]), self._shape(shapes[stop]), "uint8", backend)
        return (*seed, tuple(tuple(sorted(stage.params.items())) for stage in stages[start:stop])), seed

    def _transfer_key(self, source, target, shape):
        return ("transfer", source, target, self._shape(shape), "uint8")

    def _transfer_cost(self, source, target, shape):
        return self._estimate(self._transfer_key(source, target, shape),
                              0.08 + shape[0] * shape[1] / 8e6) if source != target else 0.0

    def plan(self, stages, shape):
        shapes = [shape]
        for stage in stages:
            shapes.append(stage.output_shape(shapes[-1]))
        # Each state retains the cheapest prefix ending at this stage and device.
        states = [dict() for _ in shapes]
        states[0]["cpu"] = (0.0, None, None)
        for index, stage in enumerate(stages):
            area = max(prod(shapes[index]), prod(shapes[index + 1]))
            choices = [(index + 1, "cpu", 0.02 + area / 8e5)]
            if self.cupy is not None and REGISTRY[stage.op].gpu_impl:
                choices.append((index + 1, "cupy", 0.12 + area / 5e6))
            if (self.fusion and index + 1 < len(stages)
                    and REGISTRY[stage.op].fused_with == stages[index + 1].op
                    and stage.params.get("kernel_size") == 3):
                choices.append((index + 2, "fused", 0.1 + area / 5e6))
            for stop, backend, fallback in choices:
                target = "cpu" if backend == "cpu" else "gpu"
                key, seed = self._compute_keys(stages, shapes, index, stop, backend)
                compute = self._estimate(key, fallback, seed)
                for source, (cost, _, _) in states[index].items():
                    step_cost = compute + self._transfer_cost(source, target, shapes[index])
                    total = cost + step_cost
                    if target not in states[stop] or total < states[stop][target][0]:
                        states[stop][target] = (total, source, Step(index, stop, backend, step_cost))
        predicted, device = min(
            (cost + self._transfer_cost(device, "cpu", shapes[-1]), device)
            for device, (cost, _, _) in states[-1].items()
        )
        steps = []
        index = len(stages)
        while index:
            _, device, step = states[index][device]
            steps.append(step)
            index = step.start
        return tuple(reversed(steps)), shapes, predicted

    def _transfer(self, image, source, target, metrics):
        started = perf_counter()
        if target == "gpu":
            pinned = self.cupy.cuda.alloc_pinned_memory(image.nbytes)
            host = np.frombuffer(pinned, dtype=image.dtype).reshape(image.shape)
            np.copyto(host, image)
            output = self.cupy.asarray(host)
            self.cupy.cuda.get_current_stream().synchronize()
        else:
            output = self.cupy.asnumpy(image)
        elapsed = (perf_counter() - started) * 1000
        self._record(self._transfer_key(source, target, image.shape), elapsed)
        metrics.append({"source": source, "target": target,
                        "shape": self._shape(image.shape), "elapsed_ms": elapsed})
        return output

    def _fused(self, image):
        from cpu_gpu_kernel_fusion.kernels import cuda_kernels as kernels

        output = self.cupy.empty_like(image)
        blocks, threads = kernels._launch_shape(image)
        stream = kernels.cuda.external_stream(self.cupy.cuda.get_current_stream().ptr)
        kernels.fused_blur_sobel[blocks, threads, stream](image, output)
        return output

    def _execute(self, image, stages, steps, shapes):
        current_device = "cpu"
        metrics = []
        transfers = []
        for step in steps:
            target = "cpu" if step.backend == "cpu" else "gpu"
            if target != current_device:
                image = self._transfer(image, current_device, target, transfers)
                current_device = target
            operation = self._fused if step.backend == "fused" else stages[step.start].bind(
                self.gpu_backend if target == "gpu" else None
            )
            started = perf_counter()
            image = operation(image)
            if target == "gpu":
                self.cupy.cuda.get_current_stream().synchronize()
            else:
                validate_image(image)
            if image.shape != shapes[step.stop] or image.dtype != np.uint8:
                raise ValueError("Operation violated its output contract")
            elapsed = (perf_counter() - started) * 1000
            key, _ = self._compute_keys(stages, shapes, step.start, step.stop, step.backend)
            self._record(key, elapsed)
            metrics.append({"operations": [stage.op for stage in stages[step.start:step.stop]],
                            "backend": step.backend, "input_shape": key[1],
                            "output_shape": key[2], "elapsed_ms": elapsed})
        if current_device == "gpu":
            image = self._transfer(image, "gpu", "cpu", transfers)
        return image, metrics, transfers

    def run(self, image, stages, *, remaining_ms=None):
        validate_image(image)
        started = perf_counter()
        steps, shapes, predicted = self.plan(stages, image.shape)
        if any(step.backend != "cpu" for step in steps):
            with self.gpu_slot, self.cupy.cuda.Stream(non_blocking=True):
                output, stages_metrics, transfers = self._execute(image, stages, steps, shapes)
        else:
            output, stages_metrics, transfers = self._execute(image, stages, steps, shapes)
        return output, {"predicted_ms": predicted,
                        "predicted_deadline_met": (
                            None if remaining_ms is None else predicted <= remaining_ms
                        ),
                        "elapsed_ms": (perf_counter() - started) * 1000,
                        "stages": stages_metrics, "transfers": transfers}
