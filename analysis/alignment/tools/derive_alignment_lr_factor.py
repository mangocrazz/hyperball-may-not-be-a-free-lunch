#!/usr/bin/env python3
"""Derive equivalent alignment LR factors from the exported absolute LRs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent
TRAIN_STEPS = 3250
LR_STATS = ("mean", "p10", "p50", "p90", "p99", "min", "max")
DIRECTION_CONFIG = {
    "muonwd_target_to_muonh": {
        "alignment": "MuonH align WD",
        "base_optimizer": "MuonH",
        "initial_lr": 0.018,
        "cooldown_frac": 1.0,
        "base_schedule": "0.018 * (1 - scheduler_step / 3250)",
    },
    "muonh_target_to_muonwd": {
        "alignment": "MuonWD align H",
        "base_optimizer": "MuonWD",
        "initial_lr": 0.025,
        "cooldown_frac": 0.7,
        "base_schedule": "0.025 plateau for first 30%, then linear cooldown",
    },
}


def scheduled_lr(scheduler_step: np.ndarray, initial_lr: float, cooldown_frac: float):
    progress = scheduler_step / TRAIN_STEPS
    eta = np.where(
        progress < 1.0 - cooldown_frac,
        1.0,
        (1.0 - progress) / cooldown_frac,
    )
    return initial_lr * eta


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def derive(source: Path) -> pd.DataFrame:
    data = pd.read_csv(source)
    required = {
        "direction_key",
        "direction",
        "target_optimizer",
        "candidate_optimizer",
        "step",
        "tokens_b",
        "matrix_count",
        *(f"applied_lr_{stat}" for stat in LR_STATS),
    }
    missing = sorted(required - set(data.columns))
    if missing:
        raise ValueError(f"source CSV is missing required columns: {missing}")
    if set(data["direction_key"].unique()) != set(DIRECTION_CONFIG):
        raise ValueError("source CSV directions do not match the two alignment directions")
    if len(data) != 2 * TRAIN_STEPS:
        raise ValueError(f"expected {2 * TRAIN_STEPS} rows, found {len(data)}")

    frames = []
    for direction_key, config in DIRECTION_CONFIG.items():
        frame = data[data["direction_key"] == direction_key].sort_values("step").copy()
        expected_steps = np.arange(1, TRAIN_STEPS + 1)
        if not np.array_equal(frame["step"].to_numpy(), expected_steps):
            raise ValueError(f"{direction_key} does not contain the exact 1..3250 step grid")

        scheduler_step = frame["step"].to_numpy(dtype=np.int64) - 1
        base_lr = scheduled_lr(
            scheduler_step,
            float(config["initial_lr"]),
            float(config["cooldown_frac"]),
        )
        if not np.isfinite(base_lr).all() or not (base_lr > 0).all():
            raise ValueError(f"{direction_key} produced an invalid base LR")

        output = pd.DataFrame(
            {
                "direction_key": direction_key,
                "direction": frame["direction"].to_numpy(),
                "alignment": config["alignment"],
                "target_optimizer": frame["target_optimizer"].to_numpy(),
                "aligned_optimizer": config["base_optimizer"],
                "step": frame["step"].to_numpy(dtype=np.int64),
                "scheduler_step": scheduler_step,
                "tokens_b": frame["tokens_b"].to_numpy(dtype=float),
                "matrix_count": frame["matrix_count"].to_numpy(dtype=np.int64),
                "base_lr": base_lr,
                "base_schedule": config["base_schedule"],
                "factor_definition": "aligned_applied_lr / unaligned_candidate_scheduled_lr",
            }
        )
        for stat in LR_STATS:
            applied = frame[f"applied_lr_{stat}"].to_numpy(dtype=float)
            output[f"aligned_lr_{stat}"] = applied
            output[f"factor_{stat}"] = applied / base_lr
        frames.append(output)

    result = pd.concat(frames, ignore_index=True)
    numeric = result.select_dtypes(include=[np.number]).to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("derived CSV contains non-finite numeric values")
    return result


def update_summary(summary_path: Path, output_path: Path, rows: int) -> None:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["alignment_lr_factor_rows"] = rows
    summary["files"][output_path.name] = {
        "bytes": output_path.stat().st_size,
        "sha256": sha256(output_path),
    }
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=PACKAGE / "data/hyperball_conversion.csv")
    parser.add_argument("--output", type=Path, default=PACKAGE / "data/alignment_lr_factor.csv")
    parser.add_argument("--summary", type=Path, default=PACKAGE / "data/export_summary.json")
    args = parser.parse_args()

    result = derive(args.source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False, float_format="%.12g")
    update_summary(args.summary, args.output, len(result))
    print(f"Wrote {args.output} ({len(result)} rows)")


if __name__ == "__main__":
    main()
