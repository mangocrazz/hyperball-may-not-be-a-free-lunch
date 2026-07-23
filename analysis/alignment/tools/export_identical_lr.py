#!/usr/bin/env python3
"""Export the strict same-nominal-LR MuonWD/MuonH comparison.

The plotting script consumes only the generated CSV. This optional exporter
keeps the CSV traceable to the original TensorBoard event streams.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from export_from_tensorboard import (  # noqa: E402
    TOKENS_PER_STEP,
    read_exact_scalars,
    relative_source,
    require_complete,
)


STEPS = 3040
TAGS = (
    "update-learning-rate",
    "effective-lr/angular/matrix",
    "effective-lr/eta_eff_phi/matrix",
    "effective-lr/u_fro_norm/matrix",
    "train/loss",
    "validation/loss",
    "run/world_size",
)
RUN_SPECS = (
    {
        "optimizer_key": "muonwd",
        "optimizer": "MuonWD",
        "run": (
            "outputs/effective_lr/power12/tensorboard/"
            "muonwd-seed0-steps3040"
        ),
        "weight_decay": 0.0125,
    },
    {
        "optimizer_key": "muonh",
        "optimizer": "MuonH",
        "run": (
            "outputs/effective_lr/power12/tensorboard/"
            "muonh-seed0-steps3040"
        ),
        "weight_decay": 0.0,
    },
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def export(repo_root: Path, output_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    frames: list[pd.DataFrame] = []
    provenance: list[dict] = []
    schedules: list[np.ndarray] = []

    for spec in RUN_SPECS:
        run_dir = repo_root / spec["run"]
        print(f"[identical-lr] reading {relative_source(run_dir, repo_root)}", flush=True)
        series, files = read_exact_scalars(run_dir, TAGS, STEPS)
        for tag in TAGS[:5]:
            require_complete(series[tag], 1, STEPS, f"{spec['run']} {tag}")

        steps = np.arange(1, STEPS + 1, dtype=np.int64)
        nominal_lr = series["update-learning-rate"][1 : STEPS + 1]
        schedules.append(nominal_lr)
        world_size = series["run/world_size"][0]
        frames.append(
            pd.DataFrame(
                {
                    "schedule_key": "identical_power_1p2",
                    "schedule": "Identical power 1.2",
                    "optimizer_key": spec["optimizer_key"],
                    "optimizer": spec["optimizer"],
                    "seed": 0,
                    "world_size": int(world_size) if math.isfinite(world_size) else "",
                    "step": steps,
                    "tokens_b": steps * TOKENS_PER_STEP / 1e9,
                    "configured_matrix_lr": nominal_lr,
                    "angular_effective_lr_rad": series["effective-lr/angular/matrix"][
                        1 : STEPS + 1
                    ],
                    "eta_eff_phi": series["effective-lr/eta_eff_phi/matrix"][
                        1 : STEPS + 1
                    ],
                    "u_fro_norm": series["effective-lr/u_fro_norm/matrix"][
                        1 : STEPS + 1
                    ],
                    "train_loss": series["train/loss"][1 : STEPS + 1],
                    "validation_loss": series["validation/loss"][1 : STEPS + 1],
                    "matrix_weight_decay": spec["weight_decay"],
                    "source_run": relative_source(run_dir, repo_root),
                }
            )
        )
        provenance.append(
            {
                "dataset": "nominal_effective_lr_identical_schedule",
                "role": "strict same-nominal-LR trajectory",
                "run_name": run_dir.name,
                "optimizer": spec["optimizer"],
                "schedule": "Identical power 1.2",
                "seed": 0,
                "world_size": int(world_size) if math.isfinite(world_size) else "",
                "expected_steps": STEPS,
                "observed_steps": int(
                    np.isfinite(series["effective-lr/eta_eff_phi/matrix"][1:]).sum()
                ),
                "event_files": len(files),
                "event_bytes": sum(path.stat().st_size for path in files),
                "source_run": relative_source(run_dir, repo_root),
            }
        )

    max_schedule_delta = float(np.max(np.abs(schedules[0] - schedules[1])))
    if max_schedule_delta > 1e-12:
        raise ValueError(
            "strict comparison is invalid: MuonWD and MuonH nominal LR differ; "
            f"max abs delta={max_schedule_delta:.12g}"
        )

    result = pd.concat(frames, ignore_index=True)
    provenance_frame = pd.DataFrame(provenance)
    output_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(
        output_dir / "nominal_effective_lr_identical_schedule.csv",
        index=False,
        float_format="%.12g",
    )
    provenance_frame.to_csv(
        output_dir / "nominal_effective_lr_identical_provenance.csv",
        index=False,
    )
    return result, provenance_frame


def update_summary(output_dir: Path, rows: int, provenance_rows: int) -> dict:
    summary_path = output_dir / "export_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    else:
        summary = {
            "schema_version": 1,
            "exported_at_utc": "2026-07-22",
            "tokens_per_step": TOKENS_PER_STEP,
            "files": {},
        }
    summary["schema_version"] = max(int(summary.get("schema_version", 1)), 2)
    summary["nominal_effective_lr_identical_schedule_rows"] = rows
    summary["nominal_effective_lr_identical_provenance_rows"] = provenance_rows
    for name in (
        "nominal_effective_lr_identical_schedule.csv",
        "nominal_effective_lr_identical_provenance.csv",
    ):
        path = output_dir / name
        summary.setdefault("files", {})[name] = {
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
        }
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    package_root = Path(__file__).resolve().parents[1]
    default_repo_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=default_repo_root)
    parser.add_argument("--output-dir", type=Path, default=package_root / "data")
    args = parser.parse_args()

    data, provenance = export(args.repo_root.resolve(), args.output_dir.resolve())
    summary = update_summary(args.output_dir.resolve(), len(data), len(provenance))
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
