#!/usr/bin/env python3
"""Plot norm and angular effective learning rates for the linear-LR pair."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from openai_style import BLUE, CORAL, configure, save_figure


HERE = Path(__file__).resolve().parent
SERIES = (
    ("MuonWD", BLUE, "-"),
    ("MuonH", CORAL, "--"),
)


def make_figure(
    data: pd.DataFrame,
    column: str,
    ylabel: str,
    *,
    scale: float = 1.0,
    max_step: int,
):
    figure, axis = plt.subplots(figsize=(4.7, 3.2))
    for optimizer, color, linestyle in SERIES:
        frame = data[data["optimizer"] == optimizer].sort_values("step")
        if frame.empty:
            raise ValueError(f"missing optimizer series: {optimizer}")
        visible = frame["step"].between(0, max_step)
        axis.plot(
            frame.loc[visible, "step"],
            frame.loc[visible, column] * scale,
            color=color,
            linestyle=linestyle,
            linewidth=0.5,
            label=optimizer,
        )
    axis.set_xlabel("Training Step", fontsize=13)
    axis.set_ylabel(ylabel, fontsize=13)
    axis.set_xlim(0, max_step)
    axis.tick_params(axis="both", labelsize=11)
    axis.grid(True, which="both", ls="--", alpha=0.7)
    axis.legend(fontsize=11, loc="best", frameon=False)
    figure.tight_layout()
    return figure


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=HERE / "data/linear_lr018_effective_lr.csv")
    parser.add_argument("--output-dir", type=Path, default=HERE / "figures")
    parser.add_argument("--max-step", type=int, default=3040)
    args = parser.parse_args()
    data = pd.read_csv(args.csv)
    required = {"optimizer", "step", "eta_eff_norm", "eta_eff_phi"}
    missing = sorted(required - set(data.columns))
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")

    family, font_path = configure()
    figures = (
        (
            "effective_lr_norm_linear018",
            make_figure(
                data,
                "eta_eff_norm",
                r"Norm effective LR ($\eta_{\rm eff}$)",
                max_step=args.max_step,
            ),
        ),
        (
            "effective_lr_angular_linear018",
            make_figure(
                data,
                "eta_eff_phi",
                r"Angular effective LR ($\eta_{\rm eff,\phi}$)",
                scale=1e5,
                max_step=args.max_step,
            ),
        ),
    )
    for stem, figure in figures:
        for output in save_figure(
            figure,
            args.output_dir / stem,
            family,
            font_path,
            tight=False,
        ):
            print(f"Wrote {output}")
        plt.close(figure)


if __name__ == "__main__":
    main()
