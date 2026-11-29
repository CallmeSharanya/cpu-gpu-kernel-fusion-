"""Command-line entry point for the CPU-only pipeline smoke run."""

import argparse
import csv
import json
from pathlib import Path

from cpu_gpu_kernel_fusion.config import PipelineConfig
from cpu_gpu_kernel_fusion.contracts import CSV_COLUMNS
from cpu_gpu_kernel_fusion.metadata import build_run_metadata
from cpu_gpu_kernel_fusion.pipeline import deterministic_image, run_cpu_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/smoke"))
    args = parser.parse_args()

    config = PipelineConfig.from_json(args.config)
    metadata = build_run_metadata(config)
    image = deterministic_image(config.input_width, config.input_height)
    output, measurements = run_cpu_pipeline(image, config)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = args.output_dir / "stage_timings.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for measurement in measurements:
            writer.writerow(
                {
                    "run_id": metadata["run_id"],
                    "stage": measurement.stage,
                    "backend": measurement.backend,
                    "iteration": measurement.iteration,
                    "input_shape": measurement.input_shape,
                    "output_shape": measurement.output_shape,
                    "dtype": measurement.dtype,
                    "elapsed_ms": f"{measurement.elapsed_ms:.6f}",
                }
            )

    metadata["result"] = {
        "output_shape": list(output.shape),
        "output_dtype": str(output.dtype),
        "timings_csv": csv_path.name,
    }
    metadata_path = args.output_dir / "run_metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(f"CPU smoke run complete: {csv_path} and {metadata_path}")


if __name__ == "__main__":
    main()
