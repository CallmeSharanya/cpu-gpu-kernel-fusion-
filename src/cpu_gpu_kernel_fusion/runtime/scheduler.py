"""Shape-aware placement and measured execution for individual frames."""

from collections import defaultdict, deque
import csv
from dataclasses import dataclass
import importlib.util
from math import ceil, floor, prod
from threading import Lock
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
        self.gpu_slot = Lock()
        self.probe_interval = 16
        self.frames_since_probe = 0
        self.costs = {}
        self.gpu_sample_times = {}
        self.gpu_sample_ttl_s = 2.0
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
            # Expire stale, parameter-specific GPU timings after a quiet period.
            if key[0] == "transfer" or (len(key) == 6 and key[4] in ("cupy", "fused")):
                now = perf_counter()
                if key in self.gpu_sample_times and self._stale_gpu_cost(key, now):
                    self.samples[key].clear()
                    self.ewma.pop(key, None)
                self.gpu_sample_times[key] = now
            self.samples[key].append(elapsed)
            prior = self.ewma.get(key, elapsed)
            self.ewma[key] = prior + 0.2 * (elapsed - prior)
            ordered = sorted(self.samples[key])
            rank = 0.95 * (len(ordered) - 1)
            p95 = ordered[floor(rank)] + (rank % 1) * (
                ordered[ceil(rank)] - ordered[floor(rank)]
            )
            self.costs[key] = max(self.ewma[key], p95)

    def _stale_gpu_cost(self, key, now):
        return now - self.gpu_sample_times[key] >= self.gpu_sample_ttl_s

    def _estimate(self, key, fallback, seed=None):
        with self.lock:
            if key in self.gpu_sample_times and self._stale_gpu_cost(key, perf_counter()):
                return self.costs.get(seed, fallback)
            return self.costs.get(key, self.costs.get(seed, fallback))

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

    def plan(self, stages, shape, *, placement="adaptive", fusion=True):
        if placement not in ("adaptive", "cpu", "gpu", "probe"):
            raise ValueError("Unknown placement policy")
        shapes = [shape]
        for stage in stages:
            shapes.append(stage.output_shape(shapes[-1]))
        # Each state retains the cheapest prefix ending at this stage and device.
        states = [dict() for _ in shapes]
        states[0][("cpu", False)] = (0.0, None, None)
        for index, stage in enumerate(stages):
            area = max(prod(shapes[index]), prod(shapes[index + 1]))
            choices = [(index + 1, "cpu", 0.02 + area / 8e5)]
            eligible = REGISTRY[stage.op].gpu_impl and stage.op != "resize" and (
                stage.op != "denoise" or stage.params["kernel_size"] in (1, 3)
            )
            if placement != "cpu" and self.cupy is not None and eligible:
                gpu_choice = (index + 1, "cupy", 0.12 + area / 5e6)
                choices = [gpu_choice] if placement == "gpu" else [*choices, gpu_choice]
            if (placement in ("adaptive", "probe") and fusion and self.fusion and index + 1 < len(stages)
                    and REGISTRY[stage.op].fused_with == stages[index + 1].op
                    and stage.params.get("kernel_size") == 3):
                choices.append((index + 2, "fused", 0.1 + area / 5e6))
            for stop, backend, fallback in choices:
                target = "cpu" if backend == "cpu" else "gpu"
                key, seed = self._compute_keys(stages, shapes, index, stop, backend)
                compute = self._estimate(key, fallback, seed)
                for prior, (cost, _, _) in states[index].items():
                    source, used_gpu = prior
                    step_cost = compute + self._transfer_cost(source, target, shapes[index])
                    total = cost + step_cost
                    state = (target, used_gpu or target == "gpu")
                    if state not in states[stop] or total < states[stop][state][0]:
                        states[stop][state] = (total, prior, Step(index, stop, backend, step_cost))
        candidates = [
            (cost + self._transfer_cost(state[0], "cpu", shapes[-1]), state)
            for state, (cost, _, _) in states[-1].items()
            if placement != "probe" or state[1]
        ]
        if not candidates:
            return None
        predicted, state = min(candidates)
        steps = []
        index = len(stages)
        while index:
            _, state, step = states[index][state]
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

    def _choose(self, stages, shape, remaining_ms, placement, fusion):
        if placement != "adaptive" or self.cupy is None:
            return self.plan(stages, shape, placement=placement, fusion=fusion), False
        if self.gpu_slot.locked():
            return self.plan(stages, shape, placement="cpu"), False
        selected = self.plan(stages, shape, fusion=fusion)
        if remaining_ms is not None and any(step.backend != "cpu" for step in selected[0]):
            cpu = self.plan(stages, shape, placement="cpu")
            # Preserve GPU capacity when the CPU has a twofold latency margin.
            if 2 * cpu[2] <= remaining_ms:
                selected = cpu
        with self.lock:
            due = self.frames_since_probe >= self.probe_interval
        if due and all(step.backend == "cpu" for step in selected[0]):
            probe = self.plan(stages, shape, placement="probe", fusion=fusion)
            if probe and (remaining_ms is None or probe[2] <= remaining_ms):
                return probe, True
        return selected, False

    def run(self, image, stages, *, remaining_ms=None, placement="adaptive",
            fusion=True, fixed_plan=None):
        started = perf_counter()
        validate_image(image)
        gpu_busy_at_plan = self.gpu_slot.locked()
        if placement == "gpu" and self.cupy is None:
            raise RuntimeError("GPU baseline requires a working CUDA device")
        if fixed_plan is None:
            plan, probe = self._choose(stages, image.shape, remaining_ms, placement, fusion)
        else:
            plan, probe = fixed_plan, False
        steps, shapes, predicted = plan
        uses_gpu = any(step.backend != "cpu" for step in steps)
        planning_ms = (perf_counter() - started) * 1000
        if probe and remaining_ms is not None and predicted + planning_ms > remaining_ms:
            planned_at = perf_counter()
            steps, shapes, predicted = self.plan(stages, image.shape, placement="cpu")
            planning_ms += (perf_counter() - planned_at) * 1000
            uses_gpu = probe = False
        waiting_at = perf_counter()
        acquired = uses_gpu and self.gpu_slot.acquire(blocking=placement != "adaptive")
        gpu_wait_ms = (perf_counter() - waiting_at) * 1000 if uses_gpu else 0.0
        if uses_gpu and not acquired:
            planned_at = perf_counter()
            steps, shapes, predicted = self.plan(stages, image.shape, placement="cpu")
            planning_ms += (perf_counter() - planned_at) * 1000
            probe = False
        if placement == "adaptive":
            with self.lock:
                self.frames_since_probe = 0 if acquired else self.frames_since_probe + 1
        try:
            if acquired:
                with self.cupy.cuda.Stream(non_blocking=True):
                    output, stages_metrics, transfers = self._execute(image, stages, steps, shapes)
            else:
                output, stages_metrics, transfers = self._execute(image, stages, steps, shapes)
        finally:
            if acquired:
                self.gpu_slot.release()
        elapsed = (perf_counter() - started) * 1000
        compute = sum(stage["elapsed_ms"] for stage in stages_metrics)
        transfer = sum(item["elapsed_ms"] for item in transfers)
        predicted_total = predicted + planning_ms + gpu_wait_ms
        return output, {
            "predicted_ms": predicted,
            "predicted_deadline_met": (
                None if remaining_ms is None else predicted_total <= remaining_ms
            ),
            "elapsed_ms": elapsed, "planning_ms": planning_ms, "gpu_wait_ms": gpu_wait_ms,
            "compute_ms": compute, "transfer_ms": transfer,
            "runtime_overhead_ms": max(0.0, elapsed - planning_ms - gpu_wait_ms - compute - transfer),
            "probe": probe, "gpu_busy_at_plan": gpu_busy_at_plan,
            "stages": stages_metrics, "transfers": transfers,
        }
