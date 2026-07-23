#!/usr/bin/env python3
"""Plot four interpretable sources of effective-LR change as separate curves.

The requested grouping is:
  external LR schedule, parameter-update angle, parameter norm, update norm.
The plotted y-values are absolute cumulative effects; the exported CSV retains
the signed effects so their sum can be checked against the direct curve.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from openai_style import (
    SOURCE_BLUE,
    SOURCE_GREEN,
    SOURCE_PURPLE,
    SOURCE_VERMILLION,
    configure,
    save_figure,
)


HERE = Path(__file__).resolve().parent
OPTIMIZERS = {"muonwd": "MuonWD", "muonh": "MuonH"}
COLORS = (SOURCE_BLUE, SOURCE_VERMILLION, SOURCE_GREEN, SOURCE_PURPLE)
LABELS = (
    r"$|L_{\eta}|$ (external LR schedule)",
    r"$|L_{\angle}|$ (parameter--update angle)",
    r"$|L_W|$ (parameter norm)",
    r"$|L_u|$ (update norm)",
)
SIGNED_COLUMNS = (
    "external_lr_schedule",
    "parameter_update_angle",
    "parameter_norm",
    "update_norm",
)


def group_sources(data: pd.DataFrame) -> pd.DataFrame:
    """Return signed grouped cumulative effects at each training step.

    ``external_lr_schedule`` includes log(eta/eta0), the eta-dependent
    denominator correction, and the alpha correction.  The latter is nonzero
    for MuonWD because alpha=1-eta*weight_decay; it is externally induced by
    the LR schedule and belongs in this bucket.
    """
    out = pd.DataFrame({"step": data["step"].to_numpy(dtype=np.float64)})
    out["external_lr_schedule"] = (
        data["schedule_log_eta_ratio"].to_numpy(dtype=np.float64)
        + data["schedule_denominator_cumulative"].to_numpy(dtype=np.float64)
        + data["alpha_cumulative"].to_numpy(dtype=np.float64)
    )
    out["parameter_update_angle"] = (
        data["C1"].to_numpy(dtype=np.float64)
        + data["C4"].to_numpy(dtype=np.float64)
    )
    out["parameter_norm"] = data["C2"].to_numpy(dtype=np.float64)
    out["update_norm"] = data["C3"].to_numpy(dtype=np.float64)
    out["direct_log_eta_eff_ratio"] = data["direct_log_eta_eff_ratio"].to_numpy(dtype=np.float64)
    out["signed_reconstruction"] = out[list(SIGNED_COLUMNS)].sum(axis=1)
    return out


def make_figure(data: pd.DataFrame, *, max_step: int, log_y: bool):
    data = data.sort_values("step").drop_duplicates("step", keep="last")
    steps = data["step"].to_numpy(dtype=np.float64)
    visible = steps <= max_step
    figure, axis = plt.subplots(figsize=(6.5, 2.0))
    for column, label, color in zip(SIGNED_COLUMNS, LABELS, COLORS, strict=True):
        values = np.abs(data[column].to_numpy(dtype=np.float64))
        values[~np.isfinite(values)] = np.nan
        if log_y:
            values[values <= 0.0] = np.nan
        axis.plot(
            steps[visible],
            values[visible],
            color=color,
            linewidth=0.7,
            label=label,
        )
    axis.set_xlabel("Training Step", fontsize=13)
    axis.set_ylabel(r"Absolute cumulative effect $|L_j|$", fontsize=12)
    axis.set_xlim(0, max_step)
    if log_y:
        axis.set_yscale("log")
        axis.text(0.02, 0.97, "log scale", transform=axis.transAxes, fontsize=8, va="top")
    axis.tick_params(axis="both", labelsize=10)
    axis.grid(True, which="both", ls="--", alpha=0.7)
    axis.legend(
        fontsize=7.2,
        loc="upper left",
        bbox_to_anchor=(0.015, 0.98),
        borderaxespad=0.0,
        frameon=True,
        framealpha=0.88,
        facecolor="white",
        edgecolor="none",
        borderpad=0.35,
        labelspacing=0.25,
        handlelength=1.7,
    )
    figure.subplots_adjust(left=0.12, right=0.98, bottom=0.24, top=0.98)
    return figure


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=HERE / "data")
    parser.add_argument("--output-dir", type=Path, default=HERE / "figures")
    parser.add_argument("--optimizer", choices=tuple(OPTIMIZERS), required=True)
    parser.add_argument("--log-y", action="store_true")
    parser.add_argument("--max-step", type=int, default=3040)
    args = parser.parse_args()

    csv_path = args.csv
    if csv_path.is_dir():
        csv_path = csv_path / f"decomposition_terms_{args.optimizer}_linear018.csv"
    raw = pd.read_csv(csv_path)
    required = {
        "step", "C1", "C2", "C3", "C4", "schedule_log_eta_ratio",
        "schedule_denominator_cumulative", "alpha_cumulative",
        "direct_log_eta_eff_ratio",
    }
    missing = sorted(required - set(raw.columns))
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")

    grouped = group_sources(raw)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_out = args.output_dir.parent / "data" / f"source_contributions_{args.optimizer}_linear018.csv"
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    grouped.to_csv(csv_out, index=False, float_format="%.17g")
    valid = np.isfinite(grouped["direct_log_eta_eff_ratio"]) & np.isfinite(grouped["signed_reconstruction"])
    if valid.any():
        error = np.abs(
            grouped.loc[valid, "direct_log_eta_eff_ratio"]
            - grouped.loc[valid, "signed_reconstruction"]
        )
        print(f"{OPTIMIZERS[args.optimizer]} max reconstruction error: {error.max():.6g}")
    print(f"Wrote {csv_out}")

    family, font_path = configure()
    scale_suffix = "log" if args.log_y else "linear"
    stem = args.output_dir / f"source_contributions_{args.optimizer}_linear018_{scale_suffix}"
    figure = make_figure(grouped, max_step=args.max_step, log_y=args.log_y)
    for output in save_figure(figure, stem, family, font_path, tight=False):
        print(f"Wrote {output}")
    plt.close(figure)


if __name__ == "__main__":
    main()
