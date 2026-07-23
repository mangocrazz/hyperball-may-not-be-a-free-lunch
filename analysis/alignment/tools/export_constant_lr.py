#!/usr/bin/env python3
"""Export the completed constant-matrix-LR MuonWD/MuonH pair to CSV."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from tools.export_from_tensorboard import (  # noqa: E402
    TOKENS_PER_STEP,
    read_exact_scalars,
    relative_source,
    require_complete,
)


STEPS = 3040
TAGS = (
    "update-learning-rate",
    "effective-lr/eta_eff_phi/matrix",
)
RUN_SPECS = (
    {
        "optimizer_key": "muonwd",
        "optimizer": "MuonWD",
        "run": (
            "outputs/effective_lr/constant/tensorboard/"
            "muonwd-seed0-steps3040"
        ),
        "weight_decay": 0.0125,
    },
    {
        "optimizer_key": "muonh",
        "optimizer": "MuonH",
        "run": (
            "outputs/effective_lr/constant/tensorboard/"
            "muonh-seed0-steps3040"
        ),
        "weight_decay": 0.0,
    },
)


def export(repo_root: Path, output_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    frames: list[pd.DataFrame] = []
    provenance: list[dict] = []
    steps = np.arange(1, STEPS + 1, dtype=np.int64)

    for spec in RUN_SPECS:
        run_dir = repo_root / spec["run"]
        print(f"[constant-lr] reading {relative_source(run_dir, repo_root)}", flush=True)
        series, files = read_exact_scalars(run_dir, TAGS, STEPS)
        for tag in TAGS:
            require_complete(series[tag], 1, STEPS, f"{spec['run']} {tag}")

        frames.append(
            pd.DataFrame(
                {
                    "schedule_key": "constant_matrix_lr0025",
                    "schedule": "Constant matrix LR (0.025)",
                    "optimizer_key": spec["optimizer_key"],
                    "optimizer": spec["optimizer"],
                    "seed": 0,
                    "world_size": 16,
                    "step": steps,
                    "tokens_b": steps * TOKENS_PER_STEP / 1e9,
                    "configured_matrix_lr": series["update-learning-rate"][1 : STEPS + 1],
                    "eta_eff_phi": series["effective-lr/eta_eff_phi/matrix"][1 : STEPS + 1],
                    "matrix_weight_decay": spec["weight_decay"],
                    "source_run": relative_source(run_dir, repo_root),
                }
            )
        )
        provenance.append(
            {
                "dataset": "nominal_effective_lr_constant_schedule",
                "role": "constant nominal matrix-LR trajectory",
                "run_name": run_dir.name,
                "optimizer": spec["optimizer"],
                "schedule": "Constant matrix LR (0.025)",
                "seed": 0,
                "world_size": 16,
                "expected_steps": STEPS,
                "observed_steps": STEPS,
                "event_files": len(files),
                "event_bytes": sum(path.stat().st_size for path in files),
                "source_run": relative_source(run_dir, repo_root),
            }
        )

    result = pd.concat(frames, ignore_index=True)
    provenance_frame = pd.DataFrame(provenance)
    output_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(
        output_dir / "nominal_effective_lr_constant_schedule.csv",
        index=False,
        float_format="%.12g",
    )
    provenance_frame.to_csv(
        output_dir / "nominal_effective_lr_constant_provenance.csv",
        index=False,
    )
    return result, provenance_frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--output-dir", type=Path, default=HERE / "data")
    args = parser.parse_args()
    data, provenance = export(args.repo_root.resolve(), args.output_dir.resolve())
    print(f"Wrote {len(data)} rows and {len(provenance)} provenance rows")


if __name__ == "__main__":
    main()
