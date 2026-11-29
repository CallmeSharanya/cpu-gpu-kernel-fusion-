"""HTTP ingestion for the local background processing service."""

import argparse
import base64
import binascii
import json
from pathlib import Path
from wsgiref.simple_server import make_server

from cpu_gpu_kernel_fusion.operations import parse_pipeline
from cpu_gpu_kernel_fusion.runtime.inputs import decode_image, uploaded_video_frames
from cpu_gpu_kernel_fusion.runtime.jobs import JobQueue, QueueFull
from cpu_gpu_kernel_fusion.runtime.scheduler import Scheduler

MAX_BODY = 24 * 1024 * 1024


def _decode(data):
    if not isinstance(data, str):
        raise ValueError("Uploads must be base64 strings")
    try:
        return base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError) as error:
        raise ValueError("Invalid base64 upload") from error


def _submission(body):
    if not isinstance(body, dict):
        raise ValueError("Request must be a JSON object")
    keys = set(body) & {"image", "batch", "video"}
    required = keys | {"pipeline", "deadline_ms"}
    if len(keys) != 1 or not required <= body.keys() <= required | {"frame_deadline_ms"}:
        raise ValueError("Supply pipeline, deadline_ms, and exactly one of image, batch or video")
    stages = parse_pipeline(body["pipeline"])
    if len(stages) > 64:
        raise ValueError("Pipeline exceeds 64 operations")
    for stage in stages:
        height, width = stage.output_shape((1, 1))
        if height * width > 16_000_000:
            raise ValueError("Resize exceeds the pixel limit")
        if stage.params.get("kernel_size", 1) > 255:
            raise ValueError("Denoise kernel exceeds 255 pixels")
    deadline = body["deadline_ms"]
    if type(deadline) not in (int, float) or not 0 < deadline <= 86_400_000:
        raise ValueError("deadline_ms must be positive and at most 86400000")
    frame_deadline = body.get("frame_deadline_ms")
    if "frame_deadline_ms" in body and (
        type(frame_deadline) not in (int, float) or not 0 < frame_deadline <= 86_400_000
    ):
        raise ValueError("frame_deadline_ms must be positive and at most 86400000")
    kind = keys.pop()
    if kind == "video":
        frames = uploaded_video_frames(_decode(body[kind]))
    else:
        uploads = body[kind] if kind == "batch" else [body[kind]]
        if not isinstance(uploads, list) or not 1 <= len(uploads) <= 300:
            raise ValueError("Batch requires between 1 and 300 images")
        payloads = [_decode(upload) for upload in uploads]
        frames = (decode_image(payload) for payload in payloads)
    return frames, stages, deadline, frame_deadline


def create_app(jobs):
    def app(environ, start_response):
        def respond(status, result):
            payload = json.dumps(result).encode()
            start_response(status, [("Content-Type", "application/json"),
                                    ("Content-Length", str(len(payload)))])
            return [payload]

        path = environ["PATH_INFO"]
        method = environ["REQUEST_METHOD"]
        if method == "POST" and path == "/process":
            try:
                size = int(environ.get("CONTENT_LENGTH") or 0)
                if size > MAX_BODY:
                    return respond("413 Payload Too Large", {"error": "Request exceeds 24 MiB"})
                if size <= 0:
                    raise ValueError("Expected a JSON request body")
                body = json.loads(environ["wsgi.input"].read(size))
                job_id = jobs.submit(*_submission(body))
            except ValueError as error:
                return respond("400 Bad Request", {"error": str(error)})
            except QueueFull as error:
                return respond("503 Service Unavailable", {"error": str(error)})
            return respond("202 Accepted", {"id": job_id, "url": f"/jobs/{job_id}"})
        if method == "GET" and path.startswith("/jobs/"):
            result = jobs.get(path.removeprefix("/jobs/"))
            if result is not None:
                if result["status"] == "completed":
                    result = {**result, "frames": [
                        {"metrics": frame["metrics"],
                         "png": base64.b64encode(frame["png"]).decode("ascii")}
                        for frame in result["frames"]
                    ]}
                return respond("200 OK", result)
        return respond("404 Not Found", {"error": "Route or job not found"})

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--samples", type=Path)
    parser.add_argument("--cpu-only", action="store_true")
    args = parser.parse_args()
    jobs = JobQueue(Scheduler(args.samples, enable_gpu=not args.cpu_only), workers=args.workers)
    try:
        with make_server("127.0.0.1", args.port, create_app(jobs)) as server:
            print(f"Listening on http://127.0.0.1:{server.server_port}", flush=True)
            server.serve_forever()
    finally:
        jobs.close()


if __name__ == "__main__":
    main()
