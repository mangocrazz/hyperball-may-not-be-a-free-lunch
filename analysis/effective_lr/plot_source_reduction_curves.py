#!/usr/bin/env python3
"""Plot source contributions as equivalent effective-LR reduction percentages."""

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
SOURCE_COLUMNS = (
    "external_lr_schedule",
    "parameter_update_angle",
    "parameter_norm",
    "update_norm",
)
SOURCE_LABELS = (
    r"External LR schedule",
    r"Parameter--update angle",
    r"Parameter norm",
    r"Update norm",
)


def make_figure(data: pd.DataFrame, *, max_step: int):
    data = data.sort_values("step").drop_duplicates("step", keep="last")
    steps = data["step"].to_numpy(dtype=np.float64)
    visible = steps <= max_step
    figure, axis = plt.subplots(figsize=(6.5, 3.4))
    for column, label, color in zip(SOURCE_COLUMNS, SOURCE_LABELS, COLORS, strict=True):
        signed_log_effect = data[column].to_numpy(dtype=np.float64)
        reduction = 100.0 * (1.0 - np.exp(signed_log_effect))
        reduction[~np.isfinite(reduction)] = np.nan
        axis.plot(
            steps[visible],
            reduction[visible],
            color=color,
            linewidth=1.5,
            label=label,
        )
    axis.set_xlabel("Training Step", fontsize=13)
    axis.set_ylabel(r"$R_j$ (\%)", fontsize=12)
    axis.set_xlim(0, max_step)
    axis.set_ylim(-2, 102)
    axis.set_yticks([0, 20, 40, 60, 80, 100])
    axis.tick_params(axis="both", labelsize=10)
    axis.grid(True, which="both", ls="--", alpha=0.7)
    axis.legend(
        fontsize=8.2,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.03),
        ncol=2,
        borderaxespad=0.0,
        frameon=True,
        framealpha=1.0,
        facecolor="white",
        edgecolor="none",
        borderpad=0.35,
        labelspacing=0.3,
        columnspacing=1.2,
        handlelength=2.2,
    )
    figure.subplots_adjust(left=0.12, right=0.98, bottom=0.16, top=0.78)
    return figure


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=HERE / "data")
    parser.add_argument("--output-dir", type=Path, default=HERE / "figures")
    parser.add_argument("--optimizer", choices=tuple(OPTIMIZERS), required=True)
    parser.add_argument("--max-step", type=int, default=3040)
    args = parser.parse_args()
    csv_path = args.csv
    if csv_path.is_dir():
        csv_path = csv_path / f"source_contributions_{args.optimizer}_linear018.csv"
    data = pd.read_csv(csv_path)
    missing = sorted(set(SOURCE_COLUMNS) - set(data.columns))
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")

    family, font_path = configure()
    stem = args.output_dir / f"source_contributions_{args.optimizer}_linear018_reduction"
    figure = make_figure(data, max_step=args.max_step)
    for output in save_figure(figure, stem, family, font_path, tight=False):
        print(f"Wrote {output}")
    plt.close(figure)


if __name__ == "__main__":
    main()
