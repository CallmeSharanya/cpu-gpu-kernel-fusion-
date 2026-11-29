"""Compare placement policies with periodic arrivals and controlled CUDA load."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import platform
from threading import Event
from time import perf_counter, sleep

import cv2
import numpy as np

from cpu_gpu_kernel_fusion.operations import parse_pipeline
from cpu_gpu_kernel_fusion.runtime.inputs import load_frames
from cpu_gpu_kernel_fusion.runtime.scheduler import Scheduler


def _load_gpu(cupy, busy, stopping, ready, size):
    with cupy.cuda.Stream(non_blocking=True) as stream:
        matrix = cupy.ones((size, size), dtype=cupy.float32)
        result = cupy.empty_like(matrix)
        cupy.matmul(matrix, matrix, out=result)
        stream.synchronize()
        ready.set()
        iterations = 0
        while not stopping.is_set():
            if busy.wait(0.01) and not stopping.is_set():
                cupy.matmul(matrix, matrix, out=result)
                stream.synchronize()
                iterations += 1
        return iterations


def _request(scheduler, image, stages, policy, fixed_plan, arrival, deadline_ms):
    queue_ms = (perf_counter() - arrival) * 1000
    output, metrics = scheduler.run(
        image, stages, remaining_ms=deadline_ms - queue_ms,
        placement=policy, fixed_plan=fixed_plan, fusion=False,
    )
    latency = (perf_counter() - arrival) * 1000
    return output, dict(metrics, queue_ms=queue_ms, latency_ms=latency,
                        deadline_met=latency <= deadline_ms)


def run_trial(image, stages, reference, args, policy):
    scheduler = Scheduler(args.samples, enable_gpu=not args.cpu_only)
    if not args.cpu_only and scheduler.cupy is None:
        raise RuntimeError("This benchmark requires CUDA. Use --cpu-only for a CPU smoke test.")

    # All GPU-capable policies start with the same isolated calibration passes.
    if scheduler.cupy is not None:
        for _ in range(5):
            scheduler.run(image, stages, placement="cpu", fusion=False)
            scheduler.run(image, stages, placement="gpu", fusion=False)
    else:
        for _ in range(5):
            scheduler.run(image, stages, placement="cpu")
    if policy == "static":
        fixed_plan = scheduler.plan(stages, image.shape, fusion=False)
    else:
        fixed_plan = None

    busy, stopping, ready = Event(), Event(), Event()
    pending = []
    with ThreadPoolExecutor(max_workers=1) as background, ThreadPoolExecutor(
        max_workers=args.workers
    ) as workers:
        load = None
        try:
            if scheduler.cupy is not None:
                load = background.submit(_load_gpu, scheduler.cupy, busy, stopping, ready,
                                         args.load_size)
                while not ready.wait(0.05):
                    if load.done():
                        load.result()

            start = perf_counter()
            for index in range(3 * args.frames_per_phase):
                arrival = start + index * args.period_ms / 1000
                sleep(max(0, arrival - perf_counter()))
                phase = index // args.frames_per_phase
                if phase == 1:
                    busy.set()
                else:
                    busy.clear()
                submitted = perf_counter()
                future = workers.submit(
                    _request, scheduler, image, stages, policy, fixed_plan, arrival, args.deadline_ms
                )
                pending.append((phase, (submitted - arrival) * 1000, future))
            # Keep each phase the same nominal duration, including the final phase.
            sleep(max(0, start + len(pending) * args.period_ms / 1000 - perf_counter()))
        finally:
            stopping.set()
            busy.set()
        load_iterations = load.result() if load is not None else 0

    rows = []
    for index, (phase, submit_lag, future) in enumerate(pending):
        output, metrics = future.result()
        max_error = int(np.max(np.abs(output.astype(np.int16) - reference)))
        rows.append(dict(metrics, frame=index, phase=("idle", "busy", "recovery")[phase],
                         submit_lag_ms=submit_lag, max_pixel_error=max_error))
    phases = {}
    for label in ("idle", "busy", "recovery"):
        frames = [row for row in rows if row["phase"] == label]
        phases[label] = {
            "p95_latency_ms": float(np.percentile([row["latency_ms"] for row in frames], 95)),
            "miss_rate": sum(not row["deadline_met"] for row in frames) / len(frames),
            "gpu_frame_count": sum(
                any(stage["backend"] != "cpu" for stage in row["stages"]) for row in frames
            ),
        }
    valid = all(row["max_pixel_error"] <= args.max_pixel_error for row in rows)
    resumed_at = next(
        (row["frame"] - 2 * args.frames_per_phase for row in rows
         if row["phase"] == "recovery"
         and any(stage["backend"] != "cpu" for stage in row["stages"])),
        None,
    )
    cuda = None
    if scheduler.cupy is not None:
        runtime = scheduler.cupy.cuda.runtime
        device = runtime.getDeviceProperties(runtime.getDevice())["name"]
        cuda = {
            "device": device.decode(errors="replace") if isinstance(device, bytes) else device,
            "driver_version": runtime.driverGetVersion(),
            "cupy_version": scheduler.cupy.__version__,
        }
    return {"policy": policy, "cuda": cuda, "quality_pass": valid, "load_iterations": load_iterations,
            "first_gpu_frame_in_recovery": resumed_at, "phases": phases, "frames": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="A grayscale or color image")
    parser.add_argument("--pipeline", type=Path, required=True, help="JSON operation list")
    parser.add_argument("--samples", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--period-ms", type=float, default=33.333)
    parser.add_argument("--deadline-ms", type=float, default=33.333)
    parser.add_argument("--frames-per-phase", type=int, default=60)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--load-size", type=int, default=2048)
    parser.add_argument("--max-pixel-error", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--cpu-only", action="store_true", help="Smoke-test the harness without CUDA")
    args = parser.parse_args()
    if (not all(np.isfinite(x) and x > 0 for x in (args.deadline_ms, args.period_ms))
            or min(args.frames_per_phase, args.workers, args.repeats, args.load_size) < 1
            or not 0 <= args.max_pixel_error <= 255):
        parser.error("Timing and count arguments must be positive and pixel error in 0..255")
    if not args.input.is_file():
        parser.error("--input must be an image file")
    image, = load_frames(args.input)
    stages = parse_pipeline(json.loads(args.pipeline.read_text(encoding="utf-8-sig")))
    reference = image
    for stage in stages:
        reference = stage.bind()(reference)
    policies = ["cpu"] if args.cpu_only else ["cpu", "gpu", "static", "adaptive"]
    trials = []
    for repeat in range(args.repeats):
        offset = repeat % len(policies)
        for policy in policies[offset:] + policies[:offset]:
            trials.append(dict(run_trial(image, stages, reference, args, policy), repeat=repeat))
    report = dict(
        settings=vars(args), shape=list(image.shape),
        input_sha256=hashlib.sha256(image.tobytes()).hexdigest(),
        environment={"platform": platform.platform(), "python": platform.python_version(),
                     "numpy": np.__version__, "opencv": cv2.__version__},
        pipeline=[{"op": stage.op, "params": dict(stage.params)} for stage in stages],
        trials=trials,
    )
    args.output.write_text(json.dumps(report, default=str, indent=2) + "\n", encoding="utf-8")
    if not all(trial["quality_pass"] for trial in trials):
        parser.exit(1, f"Output tolerance failed. See {args.output}\n")


if __name__ == "__main__":
    main()
