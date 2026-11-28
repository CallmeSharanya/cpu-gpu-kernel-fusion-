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
