"""Build a placement plan from profiler samples and optional transfer costs."""

import argparse
import json
from pathlib import Path

from cpu_gpu_kernel_fusion.planner.cost_model import CostModel, Transition
from cpu_gpu_kernel_fusion.planner.dp import PlacementPlanner


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, default=Path("results/profile/stage_samples.csv"))
    parser.add_argument("--transfers", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/placement_plan.json"))
    parser.add_argument("--start-device", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--end-device", choices=("cpu", "gpu"), default="cpu")
    args = parser.parse_args()

    transition_ms: dict[Transition, float] = {}
    if args.transfers is not None:
        raw_transfers = json.loads(args.transfers.read_text(encoding="utf-8"))
        if not isinstance(raw_transfers, dict):
            raise ValueError("Transfer costs must be a JSON object")
        expected = {"cpu_to_gpu_ms", "gpu_to_cpu_ms"}
        if set(raw_transfers) != expected:
            raise ValueError(f"Transfer cost JSON must contain keys {sorted(expected)}")
        transition_ms = {
            ("cpu", "gpu"): float(raw_transfers["cpu_to_gpu_ms"]),
            ("gpu", "cpu"): float(raw_transfers["gpu_to_cpu_ms"]),
        }

    costs = CostModel.from_samples_csv(args.samples, transition_ms)
    stages = list(costs.stage_cost_ms)
    plan = PlacementPlanner().plan(
        stages,
        costs,
        start_device=args.start_device,
        end_device=args.end_device,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = {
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
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Placement plan saved to {args.output}")


if __name__ == "__main__":
    main()
