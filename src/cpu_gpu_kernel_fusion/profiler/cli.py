"""Command-line entry point for repeated CPU stage profiling."""

import argparse
import csv
import json
from pathlib import Path

from cpu_gpu_kernel_fusion.config import PipelineConfig
from cpu_gpu_kernel_fusion.contracts import CSV_COLUMNS
from cpu_gpu_kernel_fusion.metadata import build_run_metadata
from cpu_gpu_kernel_fusion.pipeline import deterministic_image
from cpu_gpu_kernel_fusion.profiler.runner import profile_cpu_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/profile"))
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--repetitions", type=int, default=30)
    args = parser.parse_args()

    config = PipelineConfig.from_json(args.config)
    metadata = build_run_metadata(config)
    image = deterministic_image(config.input_width, config.input_height)
    run_id, measurements, summary = profile_cpu_pipeline(
        image, config, warmups=args.warmups, repetitions=args.repetitions
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    samples_path = args.output_dir / "stage_samples.csv"
    with samples_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for measurement in measurements:
            writer.writerow(
                {
                    "run_id": run_id,
                    "stage": measurement.stage,
                    "backend": measurement.backend,
                    "iteration": measurement.iteration,
                    "input_shape": measurement.input_shape,
                    "output_shape": measurement.output_shape,
                    "dtype": measurement.dtype,
                    "elapsed_ms": f"{measurement.elapsed_ms:.6f}",
                }
            )

    metadata["run_id"] = run_id
    metadata["profiling"] = {
        "warmups_per_stage": args.warmups,
        "repetitions_per_stage": args.repetitions,
        "summary": summary,
    }
    metadata["result"] = {"raw_samples_csv": samples_path.name}
    metadata_path = args.output_dir / "profile_metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(f"CPU profiling complete: {samples_path} and {metadata_path}")


if __name__ == "__main__":
    main()
