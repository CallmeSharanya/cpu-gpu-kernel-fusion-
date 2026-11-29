"""Generate a scheduler-baseline placement from profiler measurements."""

import argparse
import json
from pathlib import Path
from typing import Any

from cpu_gpu_kernel_fusion.planner.baselines import (
    all_cpu_plan,
    all_gpu_plan,
    fixed_threshold_plan,
    heft_style_plan,
    mean_cost_plan,
)
from cpu_gpu_kernel_fusion.planner.cost_model import CostModel, Transition


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, default=Path("results/profile/stage_samples.csv"))
    parser.add_argument("--transfers", type=Path)
    parser.add_argument(
        "--strategy",
        choices=("all-cpu", "all-gpu", "fixed-threshold", "heft", "mean-cost"),
        required=True,
    )
    parser.add_argument("--pixel-count", type=int)
    parser.add_argument("--pixel-threshold", type=int)
    parser.add_argument("--start-device", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--end-device", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--output", type=Path, default=Path("results/baseline_plan.json"))
    args = parser.parse_args()

    transitions: dict[Transition, float] = {}
    if args.transfers is not None:
        transfer_data: Any = json.loads(args.transfers.read_text(encoding="utf-8"))
        if not isinstance(transfer_data, dict):
            raise ValueError("Transfer costs must be a JSON object")
        expected = {"cpu_to_gpu_ms", "gpu_to_cpu_ms"}
        if set(transfer_data) != expected:
            raise ValueError(f"Transfer cost JSON must contain keys {sorted(expected)}")
        transitions = {
            ("cpu", "gpu"): float(transfer_data["cpu_to_gpu_ms"]),
            ("gpu", "cpu"): float(transfer_data["gpu_to_cpu_ms"]),
        }

    statistic = "mean" if args.strategy == "mean-cost" else "p95"
    costs = CostModel.from_samples_csv(args.samples, transitions, statistic)
    stages = tuple(costs.stage_cost_ms)
    if args.strategy == "all-cpu":
        plan = all_cpu_plan(stages, costs, args.start_device, args.end_device)
    elif args.strategy == "all-gpu":
        plan = all_gpu_plan(stages, costs, args.start_device, args.end_device)
    elif args.strategy == "fixed-threshold":
        if args.pixel_count is None or args.pixel_threshold is None:
            raise ValueError(
                "fixed-threshold requires --pixel-count and --pixel-threshold"
            )
        plan = fixed_threshold_plan(
            stages,
            costs,
            args.pixel_count,
            args.pixel_threshold,
            args.start_device,
            args.end_device,
        )
    elif args.strategy == "heft":
        plan = heft_style_plan(stages, costs, args.start_device, args.end_device)
    else:
        plan = mean_cost_plan(stages, costs, args.start_device, args.end_device)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    output = {
        "strategy": args.strategy,
        "total_cost_ms": plan.total_ms,
        "cost_statistic": plan.cost_statistic,
        "start_device": plan.start_device,
        "end_device": plan.end_device,
        "final_transition_ms": plan.final_transition_ms,
        "placements": [
            {
                "stage": item.stage,
                "device": item.device,
                "compute_cost_ms": item.compute_cost_ms,
                "transition_ms": item.transition_ms,
            }
            for item in plan.placements
        ],
    }
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(f"{args.strategy} baseline plan saved to {args.output}")


if __name__ == "__main__":
    main()
