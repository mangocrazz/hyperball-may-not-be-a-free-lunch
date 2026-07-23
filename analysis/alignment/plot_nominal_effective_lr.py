#!/usr/bin/env python3
"""Plot nominal and measured effective LR for the strict same-LR pair."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from openai_style import configure, save_figure


HERE = Path(__file__).resolve().parent
REQUIRED_COLUMNS = {
    "optimizer",
    "step",
    "configured_matrix_lr",
    "eta_eff_phi",
}
SERIES = (
    {"optimizer": "MuonWD", "color": "#1F4E8C", "linestyle": "-"},
    {"optimizer": "MuonH", "color": "#B5472F", "linestyle": (0, (5, 2.5))},
)


def rolling_mean(frame: pd.DataFrame, column: str, window: int) -> pd.Series:
    return frame[column].rolling(window, center=True, min_periods=1).mean()


def make_figure(
    data: pd.DataFrame,
    *,
    column: str,
    ylabel: str,
    scale: float,
    smooth_window: int | None,
    min_step: int,
    max_step: int,
):
    figure, axis = plt.subplots(figsize=(4.7, 3.2))
    for spec in SERIES:
        frame = data[data["optimizer"] == spec["optimizer"]].sort_values("step")
        if frame.empty:
            raise ValueError(f"missing optimizer series: {spec['optimizer']}")
        visible = frame["step"].between(min_step, max_step)
        if not visible.any():
            raise ValueError(
                f"no visible points for {spec['optimizer']} in {min_step}..{max_step}"
            )
        values = (
            rolling_mean(frame, column, smooth_window)
            if smooth_window is not None
            else frame[column]
        )
        axis.plot(
            frame.loc[visible, "step"],
            values.loc[visible] * scale,
            color=spec["color"],
            linestyle=spec["linestyle"],
            linewidth=1.1,
            label=spec["optimizer"],
        )

    axis.set_xlabel("Training Step", fontsize=13)
    axis.set_ylabel(ylabel, fontsize=13)
    axis.set_xlim(min_step, max_step)
    axis.tick_params(axis="both", labelsize=11)
    axis.grid(True, which="both", ls="--", alpha=0.7)
    axis.legend(fontsize=11, loc="upper right")
    figure.tight_layout()
    return figure


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv",
        type=Path,
        default=HERE / "data/nominal_effective_lr_identical_schedule.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=HERE / "figures",
    )
    parser.add_argument(
        "--name-suffix",
        default="identical_schedule",
        help="suffix for nominal_lr_<suffix> and effective_lr_<suffix>",
    )
    parser.add_argument("--min-step", type=int, default=0)
    parser.add_argument("--max-step", type=int, default=3040)
    parser.add_argument("--smooth-window", type=int, default=25)
    args = parser.parse_args()

    if args.smooth_window < 1:
        raise ValueError("--smooth-window must be positive")
    if args.min_step < 0 or args.max_step < args.min_step:
        raise ValueError("invalid step range")
    data = pd.read_csv(args.csv)
    missing = sorted(REQUIRED_COLUMNS - set(data.columns))
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")

    family, font_path = configure()
    figures = (
        (
            f"nominal_lr_{args.name_suffix}",
            make_figure(
                data,
                column="configured_matrix_lr",
                ylabel="Nominal Matrix LR",
                scale=1.0,
                smooth_window=None,
                min_step=args.min_step,
                max_step=args.max_step,
            ),
        ),
        (
            f"effective_lr_{args.name_suffix}",
            make_figure(
                data,
                column="eta_eff_phi",
                ylabel=r"Effective LR ($\times 10^{-5}$)",
                scale=1e5,
                smooth_window=args.smooth_window,
                min_step=args.min_step,
                max_step=args.max_step,
            ),
        ),
    )
    for name, figure in figures:
        # Keep both constant-LR figures on the exact same 4.7 x 3.2 canvas.
        outputs = save_figure(
            figure,
            args.output_dir / name,
            family,
            font_path,
            tight=False,
        )
        plt.close(figure)
        for output in outputs:
            print(f"Wrote {output}")


if __name__ == "__main__":
    main()
