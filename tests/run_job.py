import base64
import time
import urllib.request
import json

BASE_URL = "http://127.0.0.1:8000"
INPUT_IMAGE = "sample_flower.png"
OUTPUT_IMAGE = "output_frame_0.png"


def main():
    # 1. Read local image and encode as raw Base64 string (no data:image/... prefix)
    with open(INPUT_IMAGE, "rb") as f:
        b64_image = base64.b64encode(f.read()).decode("utf-8")

    # 2. Build request payload matching POST /process schema
    payload = {
        "image": b64_image,
        "pipeline": [
            {"op": "resize", "params": {"width": 640, "height": 480}},
            {"op": "denoise", "params": {"kernel_size": 3}},
            {"op": "edge"},
            {"op": "threshold", "params": {"threshold_value": 100}},
        ],
        "deadline_ms": 100,
    }

    # 3. Submit job -> expect HTTP 202
    req = urllib.request.Request(
        f"{BASE_URL}/process",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req) as resp:
        job_info = json.loads(resp.read().decode("utf-8"))

    job_id = job_info["id"]
    print(f"Submitted job: {job_id} | Initial status: {job_info.get('status')}")

    # 4. Poll GET /jobs/<id> until completed or failed
    while True:
        with urllib.request.urlopen(f"{BASE_URL}/jobs/{job_id}") as resp:
            job_state = json.loads(resp.read().decode("utf-8"))

        status = job_state.get("status")
        print(f"Status: {status}")

        if status in ("completed", "failed"):
            break
        time.sleep(0.25)

    # 5. Inspect timing/deadline info and decode first output frame if completed
    print("Job summary:", json.dumps({k: v for k, v in job_state.items() if k != "frames"}, indent=2))

    frames = job_state.get("frames") or job_state.get("outputs") or []
    if status == "completed" and frames:
        first_frame = frames[0]
        if isinstance(first_frame, dict):
            print("First frame keys:", list(first_frame.keys()))
            b64_out = (
                first_frame.get("image")
                or first_frame.get("png")
                or first_frame.get("png_base64")
                or first_frame.get("b64")
                or first_frame.get("frame")
                or first_frame.get("data")
            )
        else:
            b64_out = first_frame

        if not b64_out:
            print("Full job_state for inspection:", json.dumps(job_state, indent=2))
            return

        if isinstance(b64_out, str) and "," in b64_out and b64_out.lstrip().startswith("data:"):
            b64_out = b64_out.split(",", 1)[1]

        with open(OUTPUT_IMAGE, "wb") as out_f:
            out_f.write(base64.b64decode(b64_out))
        print(f"Saved decoded output to {OUTPUT_IMAGE}")


if __name__ == "__main__":
    main()