"""Run one frame through a serialized placement plan."""

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from cpu_gpu_kernel_fusion.config import PipelineConfig
from cpu_gpu_kernel_fusion.metadata import build_run_metadata
from cpu_gpu_kernel_fusion.runtime.inputs import load_frames
from cpu_gpu_kernel_fusion.planner.dp import (
    PlacementPlan,
    StagePlacement,
)

from cpu_gpu_kernel_fusion.runtime.runner import execute_plan


def _load_plan(path: Path) -> PlacementPlan:
    raw: Any = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Placement plan must be a JSON object")
    try:
        placements_data = raw["placements"]
        start_device = raw["start_device"]
        end_device = raw["end_device"]
        total_ms = float(raw.get("total_cost_ms", raw.get("total_p95_ms")))
        final_transition_ms = float(raw["final_transition_ms"])
        cost_statistic = raw.get("cost_statistic", "p95")
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Placement plan is missing required fields") from error
    if not isinstance(placements_data, list):
        raise ValueError("Placement plan placements must be a list")
    if start_device not in ("cpu", "gpu") or end_device not in ("cpu", "gpu"):
        raise ValueError("Placement plan devices must be 'cpu' or 'gpu'")
    if cost_statistic not in ("p95", "mean"):
        raise ValueError("Placement plan cost_statistic must be 'p95' or 'mean'")
    if not math.isfinite(total_ms) or total_ms < 0:
        raise ValueError("Placement plan total cost must be finite and non-negative")
    if not math.isfinite(final_transition_ms) or final_transition_ms < 0:
        raise ValueError("Placement plan final transition cost must be finite and non-negative")

    placements = []
    try:
        for item in placements_data:
            device = item["device"]
            if device not in ("cpu", "gpu"):
                raise ValueError("Placement plan contains an unsupported device")
            compute_ms = float(item.get("compute_cost_ms", item.get("compute_p95_ms")))
            transition_ms = float(item["transition_ms"])
            if (
                not math.isfinite(compute_ms)
                or compute_ms < 0
                or not math.isfinite(transition_ms)
                or transition_ms < 0
            ):
                raise ValueError("Placement costs must be finite and non-negative")
            placements.append(
                StagePlacement(
                    stage=item["stage"],
                    device=device,
                    compute_cost_ms=compute_ms,
                    transition_ms=transition_ms,
                )
            )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Placement plan contains an invalid stage placement") from error

    return PlacementPlan(
        placements=tuple(placements),
        final_transition_ms=final_transition_ms,
        total_ms=total_ms,
        start_device=start_device,
        end_device=end_device,
        cost_statistic=cost_statistic,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.json"))
    parser.add_argument(
        "--plan", type=Path, default=Path("results/placement_plan.json")
    )
    parser.add_argument("--output-dir", type=Path, default=Path("results/runtime"))
    args = parser.parse_args()

    config = PipelineConfig.from_json(args.config)
    plan = _load_plan(args.plan)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with_frames = False
    frames = load_frames(args.input, video=args.video)
    try:
        for index, image in enumerate(frames):
            with_frames = True
            metadata = build_run_metadata(config)
            result = execute_plan(image, config, plan)
            metadata["runtime"] = {
                "planned_cost_ms": plan.total_ms,
                "planned_cost_statistic": plan.cost_statistic,
                "total_elapsed_ms": result.total_elapsed_ms,
                "stages": [asdict(measurement) for measurement in result.stages],
                "transfers": [asdict(measurement) for measurement in result.transfers],
            }
            metadata["result"] = {
                "output_shape": list(result.output.shape),
                "output_dtype": str(result.output.dtype),
                "output_sha256": hashlib.sha256(result.output.tobytes()).hexdigest(),
            }
            filename = "runtime_trace.json" if index == 0 else f"runtime_trace_{index}.json"
            trace_path = args.output_dir / filename
            trace_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    finally:
        frames.close()
    if not with_frames:
        parser.error("Input contains no frames")
    print(f"Runtime execution complete: {args.output_dir}")


if __name__ == "__main__":
    main()
