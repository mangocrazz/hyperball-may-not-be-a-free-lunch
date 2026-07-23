#!/usr/bin/env python3
"""Plot one equivalent per-matrix LR-factor figure per alignment direction."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from openai_style import GREEN, PURPLE, configure, save_figure


HERE = Path(__file__).resolve().parent
DIRECTIONS = (
    ("muonwd_target_to_muonh", "MuonH align WD", GREEN),
    ("muonh_target_to_muonwd", "MuonWD align H", PURPLE),
)
REQUIRED_COLUMNS = {
    "direction_key",
    "step",
    "factor_mean",
    "factor_p10",
    "factor_p90",
}


def rolling_mean(values: pd.Series, window: int) -> np.ndarray:
    return values.rolling(window, center=True, min_periods=1).mean().to_numpy()


def make_factor_figure(
    frame: pd.DataFrame,
    label: str,
    color: str,
    smooth_window: int,
    min_step: int,
):
    figure, axis = plt.subplots(figsize=(4.7, 3.2))

    full_x = frame["step"].to_numpy(dtype=int)
    visible = full_x >= min_step
    if not visible.any():
        raise ValueError(
            f"--min-step {min_step} is beyond the final CSV step {int(full_x[-1])}"
        )

    # Smooth before cropping so the first visible point retains its full
    # centered-window context from the hidden pre-500 data.
    mean = rolling_mean(frame["factor_mean"], smooth_window)[visible]
    p10 = rolling_mean(frame["factor_p10"], smooth_window)[visible]
    p90 = rolling_mean(frame["factor_p90"], smooth_window)[visible]
    x = full_x[visible]
    axis.fill_between(x, p10, p90, color=color, alpha=0.12, linewidth=0)
    axis.plot(x, mean, color=color, linewidth=0.5, label=label)

    axis.axhline(1.0, color="#666666", linewidth=0.5, linestyle=(0, (3, 3)))
    axis.set_xlabel("Training Step", fontsize=13)
    axis.set_ylabel("Equivalent LR Factor", fontsize=13)
    axis.set_xlim(min_step, int(full_x[-1]))
    axis.tick_params(axis="both", labelsize=11)
    axis.grid(True, which="both", ls="--", alpha=0.7)
    axis.legend(fontsize=11, loc="upper right")
    figure.tight_layout()
    return figure


def build_figures(data: pd.DataFrame, smooth_window: int, min_step: int):
    family, font_path = configure()
    figures = []
    for direction_key, label, color in DIRECTIONS:
        frame = data[data["direction_key"] == direction_key].sort_values("step")
        if frame.empty:
            raise ValueError(f"missing alignment direction: {direction_key}")
        figure = make_factor_figure(frame, label, color, smooth_window, min_step)
        suffix = label.lower().replace(" ", "_")
        figures.append((suffix, figure))
    return figures, family, font_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=HERE / "data/alignment_lr_factor.csv")
    parser.add_argument("--output", type=Path, default=HERE / "figures/alignment_lr_factor")
    parser.add_argument("--smooth-window", type=int, default=25)
    parser.add_argument("--min-step", type=int, default=500)
    args = parser.parse_args()

    data = pd.read_csv(args.csv)
    missing = sorted(REQUIRED_COLUMNS - set(data.columns))
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")
    if args.smooth_window < 1:
        raise ValueError("--smooth-window must be positive")
    if args.min_step < 0:
        raise ValueError("--min-step must be non-negative")

    figures, family, font_path = build_figures(data, args.smooth_window, args.min_step)
    for suffix, figure in figures:
        output_stem = args.output.with_name(f"{args.output.name}_{suffix}")
        outputs = save_figure(figure, output_stem, family, font_path)
        plt.close(figure)
        for output in outputs:
            print(f"Wrote {output}")


if __name__ == "__main__":
    main()
