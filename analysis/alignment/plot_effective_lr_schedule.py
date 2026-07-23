#!/usr/bin/env python3
"""Plot configured and measured effective LR as three standalone figures."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd

from openai_style import BLACK, BLUE, CORAL, GREEN, configure, save_figure


HERE = Path(__file__).resolve().parent
OPTIMIZER_COLORS = {"Muon": BLUE, "Muon + WD": GREEN, "MuonH": CORAL}
OPTIMIZER_LABELS = {"Muon": "Muon", "Muon + WD": "MuonWD", "MuonH": "MuonH"}
SCHEDULE_STYLES = {"Native schedulers": "-", "Shared power 1.2": (0, (5, 2.5))}
SCHEDULE_LABELS = {"Native schedulers": "Native", "Shared power 1.2": "Power 1.2"}
METRICS = (
    ("configured_lr", "configured_matrix_lr", "Matrix LR", 1.0, False),
    (
        "angular_displacement",
        "angular_effective_lr_rad",
        "Angular Step (mrad)",
        1e3,
        True,
    ),
    (
        "geometry_normalized_lr",
        "eta_eff_phi",
        r"Effective LR ($\times 10^{-5}$)",
        1e5,
        True,
    ),
)
REQUIRED_COLUMNS = {
    "schedule",
    "optimizer",
    "step",
    "tokens_b",
    "configured_matrix_lr",
    "angular_effective_lr_rad",
    "eta_eff_phi",
}


def rolling_mean(frame: pd.DataFrame, column: str, window: int) -> pd.Series:
    return frame[column].rolling(window, center=True, min_periods=1).mean()


def make_metric_figure(
    data: pd.DataFrame,
    column: str,
    ylabel: str,
    scale: float,
    smooth: bool,
    min_step: int,
    max_step: int,
    smooth_window: int,
):
    figure, axis = plt.subplots(figsize=(4.7, 3.2))
    order = ["Muon", "Muon + WD", "MuonH"]
    schedule_order = ["Native schedulers", "Shared power 1.2"]
    for optimizer in order:
        for schedule in schedule_order:
            frame = data[(data["optimizer"] == optimizer) & (data["schedule"] == schedule)].sort_values("step")
            if frame.empty:
                raise ValueError(f"missing series: optimizer={optimizer}, schedule={schedule}")
            full_x = frame["step"].to_numpy(dtype=int)
            visible = (full_x >= min_step) & (full_x <= max_step)
            if not visible.any():
                raise ValueError(
                    f"no visible points for {optimizer}/{schedule} in "
                    f"step range {min_step}..{max_step}"
                )
            if smooth:
                values = rolling_mean(frame, column, smooth_window).to_numpy(dtype=float)
            else:
                values = frame[column].to_numpy(dtype=float)
            axis.plot(
                full_x[visible],
                values[visible] * scale,
                color=OPTIMIZER_COLORS[optimizer],
                linestyle=SCHEDULE_STYLES[schedule],
                linewidth=0.5,
            )

    optimizer_handles = [
        Line2D(
            [0],
            [0],
            color=OPTIMIZER_COLORS[name],
            linewidth=0.8,
            label=OPTIMIZER_LABELS[name],
        )
        for name in order
    ]
    schedule_handles = [
        Line2D(
            [0],
            [0],
            color=BLACK,
            linestyle=SCHEDULE_STYLES[name],
            linewidth=0.8,
            label=SCHEDULE_LABELS[name],
        )
        for name in schedule_order
    ]
    axis.set_xlabel("Training Step", fontsize=13)
    axis.set_ylabel(ylabel, fontsize=13)
    axis.set_xlim(min_step, max_step)
    axis.tick_params(axis="both", labelsize=11)
    axis.grid(True, which="both", ls="--", alpha=0.7)
    axis.legend(
        handles=optimizer_handles + schedule_handles,
        fontsize=10,
        ncol=2,
        loc="upper right",
    )
    figure.tight_layout()
    return figure


def build_figures(
    data: pd.DataFrame,
    min_step: int,
    max_step: int,
    smooth_window: int,
):
    family, font_path = configure()
    figures = []
    for suffix, column, ylabel, scale, smooth in METRICS:
        figure = make_metric_figure(
            data,
            column,
            ylabel,
            scale,
            smooth,
            min_step,
            max_step,
            smooth_window,
        )
        figures.append((suffix, figure))
    return figures, family, font_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=HERE / "data/effective_lr_schedule.csv")
    parser.add_argument("--output", type=Path, default=HERE / "figures/effective_lr_schedule")
    parser.add_argument("--min-step", type=int, default=500)
    parser.add_argument("--max-step", type=int, default=3040)
    parser.add_argument("--smooth-window", type=int, default=25)
    args = parser.parse_args()
    data = pd.read_csv(args.csv)
    missing = sorted(REQUIRED_COLUMNS - set(data.columns))
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")
    if args.smooth_window < 1:
        raise ValueError("--smooth-window must be positive")
    if args.min_step < 0:
        raise ValueError("--min-step must be non-negative")
    if args.max_step < args.min_step:
        raise ValueError("--max-step must be greater than or equal to --min-step")
    figures, family, font_path = build_figures(
        data, args.min_step, args.max_step, args.smooth_window
    )
    for suffix, figure in figures:
        output_stem = args.output.with_name(f"{args.output.name}_{suffix}")
        outputs = save_figure(figure, output_stem, family, font_path)
        plt.close(figure)
        for output in outputs:
            print(f"Wrote {output}")


if __name__ == "__main__":
    main()
