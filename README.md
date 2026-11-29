# Background processing service

Install the project with `python -m pip install -e .`. An NVIDIA CUDA environment can install the optional dependencies with `python -m pip install -e ".[cuda]"`.

Start the local service from the project directory.

```powershell
python -m cpu_gpu_kernel_fusion.api --cpu-only --samples results/profile/stage_samples.csv
```

The service listens on `127.0.0.1:8000` by default. Remove `--cpu-only` to allow CUDA placement when available.

Send a JSON request to `POST /process`. Use exactly one of `image` (base64 image bytes), `batch` (an array of base64 images), or `video` (base64 video bytes). For example, the request for a single image has this shape.

```json
{
  "image": "<base64-encoded PNG or JPEG>",
  "pipeline": [
    {"op": "resize", "params": {"width": 640, "height": 480}},
    {"op": "denoise", "params": {"kernel_size": 3}},
    {"op": "edge"},
    {"op": "threshold", "params": {"threshold_value": 100}}
  ],
  "deadline_ms": 100
}
```

The HTTP 202 response includes a job ID and a polling URL. Poll `GET /jobs/<id>` for the queued, running, completed, or failed state. A completed job returns base64 PNGs in frame order along with predicted and observed timings, device transfers, and deadline flags. The deadline is measured from enqueue through output encoding for the entire job. Work continues after a missed deadline so results and timings remain available. The queue accepts up to 16 active jobs and retains up to 16 completed results in memory.

Placement minimizes estimated frame latency across available backends, including device transfers and returning the output to the CPU. It runs once per frame and can select a fused GPU kernel for adjacent 3×3 denoise and edge operations. The GPU path is serialized across jobs and uses a CUDA stream for each GPU-containing frame. CPU work can run concurrently across jobs. Profiler CSV rows seed matching operation, input shape, output shape, dtype, and backend estimates. Live measurements additionally distinguish operation parameters and update a rolling p95 and EWMA. Initial costs without matching samples are heuristic.

The existing experiment commands remain available. The fixed-plan runtime now takes real input via `fusion-run --input path/to/image-or-folder`, or `fusion-run --input path/to/video.mp4 --video`. Smoke and profiler commands still support synthetic experiment inputs. Their configuration accepts the legacy flat settings or `input_width`, `input_height`, and a `pipeline` list.


## Deadline and timing semantics

The API accepts an optional `frame_deadline_ms` alongside the existing job deadline.
For a batch or uploaded video, a frame's budget starts when a worker requests that
frame from the decoder. The job clock starts at enqueue and includes queueing.
The trace reports queue wait, decoding, planning, GPU-slot wait, stage compute,
transfers, remaining runtime overhead, and PNG encoding. Job and frame deadline
outcomes are reported separately.

The adaptive policy reserves GPU capacity when the estimated CPU plan fits in
half the remaining budget. With tighter budgets it selects the fastest estimated
available route. It falls back to CPU if another job already holds the GPU slot.
After 16 CPU selections it can try a GPU route when the predicted cost fits the
budget. Live GPU stage and transfer timings expire after two seconds without a sample, so old
contention measurements do not determine placement indefinitely. These are
best-effort decisions. Estimates can miss, and the service still returns late results.

Adaptive placement keeps resize and Gaussian kernels larger than 3 on the CPU.
The GPU Gaussian path for a 3?3 kernel uses the same coefficients and reflected
border as the CPU reference. The GPU Sobel path also uses reflected borders.
The fixed-plan runner still accepts historical plans.

## Controlled contention experiment

Run the benchmark on a CUDA machine. It uses periodic arrivals of a decoded
image and measures latency from scheduled arrival to a host output array. Its
latency includes worker-queue delay and excludes HTTP, decoding, and PNG encoding.
The busy phase runs synchronized matrix multiplications in a separate CUDA stream.
The resulting JSON includes per-frame routes, timing breakdowns, max pixel error,
and per-phase p95 latency and miss rate.

Save a pipeline JSON list as `pipeline.json`. Start with resize, 3?3 denoise,
and edge, and use dimensions large enough for idle calibration to find a mixed
CPU?GPU plan. The default comparison disables fusion to isolate placement.

```powershell
python -m cpu_gpu_kernel_fusion.runtime.benchmark --input photo.png --pipeline pipeline.json --output contention.json --period-ms 33.333 --deadline-ms 33.333
```

The four policies are CPU-only, GPU for every eligible stage, an idle-calibrated
static plan (which can be mixed), and adaptive placement. The JSON records the actual routes
so you can see when two policies select the same steps. The benchmark compares
every output against the all-CPU reference and fails if any pixel exceeds
`--max-pixel-error` (default 1). Choose the tolerance before collecting results.
Use `--cpu-only` to verify the harness without CUDA. That mode runs only the CPU
policy and injects no GPU load. Repeat across input images, frame sizes, load sizes,
and deadlines before making a claim about contention or real-time performance.
