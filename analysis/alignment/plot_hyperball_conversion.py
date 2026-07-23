#!/usr/bin/env python3
"""Plot two Hyperball/non-Hyperball alignment figures from one CSV."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from openai_style import BLUE, CORAL, GREEN, PURPLE, configure, save_figure


HERE = Path(__file__).resolve().parent
MUONWD_TARGET = "MuonWD target -> MuonH candidate"
MUONH_TARGET = "MuonH target -> MuonWD candidate"
CONVERTED_STYLE = (0, (5, 2.5))
REQUIRED_COLUMNS = {
    "direction",
    "step",
    "target_train_loss",
    "candidate_train_loss",
}


def rolling_mean(frame: pd.DataFrame, column: str, window: int) -> pd.Series:
    return frame[column].rolling(window, center=True, min_periods=1).mean()


def make_alignment_figure(
    x: np.ndarray,
    muonwd_reference: np.ndarray,
    muonh_reference: np.ndarray,
    aligned: np.ndarray,
    aligned_label: str,
    aligned_color: str,
    min_step: int,
    y_limits: tuple[float, float],
):
    figure, axis = plt.subplots(figsize=(4.7, 3.2))

    # Match the supplied compact Matplotlib template: one axes, linewidth=0.5,
    # three plain lines, explicit labels, dashed grid, and no title.
    axis.plot(x, muonwd_reference, color=BLUE, linewidth=0.5, label="MuonWD")
    axis.plot(x, muonh_reference, color=CORAL, linewidth=0.5, label="MuonH")
    axis.plot(
        x,
        aligned,
        color=aligned_color,
        linewidth=0.5,
        linestyle=CONVERTED_STYLE,
        label=aligned_label,
    )
    axis.set_xlabel("Training Step", fontsize=13)
    axis.set_ylabel("Training Loss", fontsize=13)
    axis.set_xlim(min_step, int(x[-1]))
    axis.set_ylim(*y_limits)
    axis.tick_params(axis="both", labelsize=11)
    axis.grid(True, which="both", ls="--", alpha=0.7)
    axis.legend(fontsize=11, loc="upper right")
    figure.tight_layout()
    return figure


def build_figures(data: pd.DataFrame, smooth_window: int, min_step: int):
    family, font_path = configure()
    wd_target = data[data["direction"] == MUONWD_TARGET].sort_values("step")
    h_target = data[data["direction"] == MUONH_TARGET].sort_values("step")
    if len(wd_target) != len(h_target) or not np.array_equal(
        wd_target["step"].to_numpy(), h_target["step"].to_numpy()
    ):
        raise ValueError("the two conversion directions must contain identical step grids")

    full_x = wd_target["step"].to_numpy()
    visible = full_x >= min_step
    if not visible.any():
        raise ValueError(
            f"--min-step {min_step} is beyond the final CSV step {int(full_x[-1])}"
        )

    # Smooth on the complete trajectory before cropping so the first visible
    # points retain their real centered-window context from steps before 500.
    x = full_x[visible]
    muonwd_reference = rolling_mean(
        wd_target, "target_train_loss", smooth_window
    ).to_numpy()[visible]
    muonh_aligns_muonwd = rolling_mean(
        wd_target, "candidate_train_loss", smooth_window
    ).to_numpy()[visible]
    muonh_reference = rolling_mean(
        h_target, "target_train_loss", smooth_window
    ).to_numpy()[visible]
    muonwd_aligns_muonh = rolling_mean(
        h_target, "candidate_train_loss", smooth_window
    ).to_numpy()[visible]

    all_losses = np.concatenate(
        [
            muonwd_reference,
            muonh_reference,
            muonh_aligns_muonwd,
            muonwd_aligns_muonh,
        ]
    )
    loss_min = float(np.nanmin(all_losses))
    loss_max = float(np.nanmax(all_losses))
    padding = 0.03 * (loss_max - loss_min)
    y_limits = (loss_min - padding, loss_max + padding)

    align_wd_figure = make_alignment_figure(
        x,
        muonwd_reference,
        muonh_reference,
        muonh_aligns_muonwd,
        "MuonH align WD",
        GREEN,
        min_step,
        y_limits,
    )
    align_h_figure = make_alignment_figure(
        x,
        muonwd_reference,
        muonh_reference,
        muonwd_aligns_muonh,
        "MuonWD align H",
        PURPLE,
        min_step,
        y_limits,
    )
    return (
        ("muonh_align_wd", align_wd_figure),
        ("muonwd_align_h", align_h_figure),
    ), family, font_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=HERE / "data/hyperball_conversion.csv")
    parser.add_argument(
        "--output",
        type=Path,
        default=HERE / "figures/hyperball_conversion",
        help="base output path; direction-specific suffixes are added automatically",
    )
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
    figures, family, font_path = build_figures(
        data, args.smooth_window, args.min_step
    )
    for suffix, figure in figures:
        output_stem = args.output.with_name(f"{args.output.name}_{suffix}")
        outputs = save_figure(figure, output_stem, family, font_path)
        plt.close(figure)
        for output in outputs:
            print(f"Wrote {output}")


if __name__ == "__main__":
    main()
