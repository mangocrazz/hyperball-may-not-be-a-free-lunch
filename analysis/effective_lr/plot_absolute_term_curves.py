#!/usr/bin/env python3
"""Plot absolute per-term effective-LR contributions as separate curves."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from openai_style import BLUE, CORAL, GREEN, PURPLE, configure, save_figure


HERE = Path(__file__).resolve().parent
OPTIMIZERS = {"muonwd": "MuonWD", "muonh": "MuonH"}
TERM_COLORS = (BLUE, CORAL, GREEN, PURPLE)
TERM_LABELS = (
    r"$|C_1|$ (numerator: $c$)",
    r"$|C_2|$ (weight norm)",
    r"$|C_3|$ (momentum magnitude)",
    r"$|C_4|$ (correlation in denominator)",
)
TERM_COLUMNS = ("C1", "C2", "C3", "C4")
INSTANT_LABELS = (
    r"$|T_1|$ (numerator: $c$)",
    r"$|T_2|$ (weight norm)",
    r"$|T_3|$ (momentum magnitude)",
    r"$|T_4|$ (correlation in denominator)",
)
INSTANT_COLUMNS = ("T1", "T2", "T3", "T4")


def make_figure(
    data: pd.DataFrame,
    columns: tuple[str, ...],
    labels: tuple[str, ...],
    *,
    max_step: int,
    log_y: bool,
    ylabel: str,
):
    data = data.sort_values("step").drop_duplicates("step", keep="last")
    steps = data["step"].to_numpy(dtype=np.float64)
    visible = steps <= max_step
    figure, axis = plt.subplots(figsize=(8.0, 3.2))
    for column, label, color in zip(columns, labels, TERM_COLORS, strict=True):
        values = np.abs(data[column].to_numpy(dtype=np.float64))
        values[~np.isfinite(values)] = np.nan
        if log_y:
            values[values <= 0.0] = np.nan
        axis.plot(
            steps[visible],
            values[visible],
            color=color,
            linewidth=0.65,
            label=label,
        )
    axis.set_xlabel("Training Step", fontsize=13)
    axis.set_ylabel(ylabel, fontsize=12)
    axis.set_xlim(0, max_step)
    if log_y:
        axis.set_yscale("log")
        axis.text(0.02, 0.97, "log scale", transform=axis.transAxes, fontsize=8, va="top")
    axis.tick_params(axis="both", labelsize=10)
    axis.grid(True, which="both", ls="--", alpha=0.7)
    axis.legend(
        fontsize=7.6,
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        borderaxespad=0.0,
        frameon=False,
    )
    figure.subplots_adjust(left=0.10, right=0.64, bottom=0.18, top=0.98)
    return figure


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=HERE / "data")
    parser.add_argument("--output-dir", type=Path, default=HERE / "figures")
    parser.add_argument("--optimizer", choices=tuple(OPTIMIZERS), required=True)
    parser.add_argument("--quantity", choices=("cumulative", "instantaneous"), default="cumulative")
    parser.add_argument("--log-y", action="store_true", help="use a logarithmic y-axis to expose small terms")
    parser.add_argument("--max-step", type=int, default=3040)
    args = parser.parse_args()

    csv_path = args.csv
    if csv_path.is_dir():
        csv_path = csv_path / f"decomposition_terms_{args.optimizer}_linear018.csv"
    data = pd.read_csv(csv_path)
    if args.quantity == "cumulative":
        columns, labels = TERM_COLUMNS, TERM_LABELS
        ylabel = r"$|C_i|$"
        suffix = "cumulative"
    else:
        columns, labels = INSTANT_COLUMNS, INSTANT_LABELS
        ylabel = r"$|T_i|$"
        suffix = "instantaneous"
    missing = sorted(set(columns) - set(data.columns))
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")

    family, font_path = configure()
    scale_suffix = "log" if args.log_y else "linear"
    stem = args.output_dir / f"absolute_terms_{args.optimizer}_linear018_{suffix}_{scale_suffix}"
    figure = make_figure(
        data,
        columns,
        labels,
        max_step=args.max_step,
        log_y=args.log_y,
        ylabel=ylabel,
    )
    for output in save_figure(figure, stem, family, font_path, tight=False):
        print(f"Wrote {output}")
    plt.close(figure)


if __name__ == "__main__":
    main()
