#!/usr/bin/env python3
"""Clear two-panel version of the linear-LR decomposition figure.

Top: geometry-only cumulative contributions, with the nominal LR numerator
schedule removed from the direct curve. Bottom: the nominal schedule and the
full direct effective-LR decay. A small inset keeps the first 150 steps visible.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from openai_style import BLACK, BLUE, CORAL, GREEN, PURPLE, configure, save_figure


HERE = Path(__file__).resolve().parent
OPTIMIZERS = {"muonwd": "MuonWD", "muonh": "MuonH"}
TERM_COLORS = (BLUE, CORAL, GREEN, PURPLE)
TERM_LABELS = (
    r"$C_1$ (numerator: $c$)",
    r"$C_2$ (weight norm)",
    r"$C_3$ (momentum magnitude)",
    r"$C_4$ (correlation in denominator)",
)


def _finite(values: pd.Series | np.ndarray) -> np.ndarray:
    return np.asarray(values, dtype=np.float64)


def _geometry_curves(data: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    terms = data[["C1", "C2", "C3", "C4"]].to_numpy(dtype=np.float64)
    cumulative_sum = terms.sum(axis=1)
    schedule = data["schedule_log_eta_ratio"].to_numpy(dtype=np.float64)
    direct = data["direct_log_eta_eff_ratio"].to_numpy(dtype=np.float64)
    geometry_direct = np.full_like(direct, np.nan)
    valid = np.isfinite(direct) & np.isfinite(schedule)
    geometry_direct[valid] = direct[valid] - schedule[valid]
    # The denominator eta/alpha corrections are already integrated by the
    # decomposition script. They are separate from log(eta/eta0).
    geometry_reconstruction = cumulative_sum.copy()
    geometry_reconstruction += data["schedule_denominator_cumulative"].to_numpy(dtype=np.float64)
    geometry_reconstruction += data["alpha_cumulative"].to_numpy(dtype=np.float64)
    geometry_reconstruction[~valid] = np.nan
    return terms, cumulative_sum, geometry_direct, geometry_reconstruction


def _draw_geometry(axis, time, terms, cumulative_sum, geometry_direct, geometry_reconstruction):
    axis.stackplot(
        time,
        *terms.T,
        colors=TERM_COLORS,
        alpha=0.50,
        linewidth=0.0,
    )
    boundaries = np.cumsum(terms, axis=1)
    for index in range(boundaries.shape[1]):
        axis.plot(time, boundaries[:, index], color=TERM_COLORS[index], linewidth=0.45, alpha=0.95)
    axis.plot(time, geometry_direct, color=BLACK, linewidth=0.9)
    axis.plot(
        time,
        geometry_reconstruction,
        color="#D1495B",
        linestyle=(0, (5, 1, 1, 1)),
        linewidth=0.7,
    )
    axis.set_ylabel(r"Geometry $\Delta\log(\eta_{\rm eff}/\eta)$", fontsize=11)
    axis.grid(True, which="both", ls="--", alpha=0.65)


def _draw_schedule(axis, time, schedule, direct, geometry_direct):
    axis.plot(time, schedule, color=BLUE, linewidth=0.75)
    axis.plot(time, direct, color=BLACK, linewidth=0.9)
    axis.plot(time, geometry_direct, color=CORAL, linestyle="--", linewidth=0.65)
    axis.set_ylabel(r"Cumulative $\Delta\log$", fontsize=11)
    axis.set_xlabel("Training Step", fontsize=11)
    axis.grid(True, which="both", ls="--", alpha=0.65)


def _draw_inset(parent, time, terms, geometry_direct, geometry_reconstruction, stop: int = 150):
    inset = parent.inset_axes([0.16, 0.16, 0.32, 0.37])
    visible = time <= stop
    short_time = time[visible]
    short_terms = terms[visible]
    inset.stackplot(short_time, *short_terms.T, colors=TERM_COLORS, alpha=0.50, linewidth=0.0)
    inset.plot(short_time, geometry_direct[visible], color=BLACK, linewidth=0.7)
    inset.plot(
        short_time,
        geometry_reconstruction[visible],
        color="#D1495B",
        linestyle=(0, (4, 1, 1, 1)),
        linewidth=0.55,
    )
    inset.set_xlim(0, stop)
    inset.tick_params(labelsize=6, length=2)
    inset.grid(True, ls="--", alpha=0.35)
    inset.text(0.04, 0.93, "steps 0–150", transform=inset.transAxes, fontsize=6.5, va="top")
    return inset


def make_figure(data: pd.DataFrame, max_step: int):
    data = data.sort_values("step").drop_duplicates("step", keep="last")
    time = data["step"].to_numpy(dtype=np.float64)
    terms, cumulative_sum, geometry_direct, geometry_reconstruction = _geometry_curves(data)
    schedule = data["schedule_log_eta_ratio"].to_numpy(dtype=np.float64)
    direct = data["direct_log_eta_eff_ratio"].to_numpy(dtype=np.float64)
    visible = time <= max_step
    time = time[visible]
    terms = terms[visible]
    cumulative_sum = cumulative_sum[visible]
    geometry_direct = geometry_direct[visible]
    geometry_reconstruction = geometry_reconstruction[visible]
    schedule = schedule[visible]
    direct = direct[visible]

    figure, (top, bottom) = plt.subplots(
        2,
        1,
        figsize=(5.8, 5.5),
        sharex=True,
        gridspec_kw={"height_ratios": (1.15, 0.85), "hspace": 0.10},
    )
    _draw_geometry(top, time, terms, cumulative_sum, geometry_direct, geometry_reconstruction)
    _draw_inset(top, time, terms, geometry_direct, geometry_reconstruction)
    _draw_schedule(bottom, time, schedule, direct, geometry_direct)
    top.set_xlim(0, max_step)
    bottom.set_xlim(0, max_step)
    top.tick_params(axis="both", labelsize=8.5)
    bottom.tick_params(axis="both", labelsize=8.5)
    panel_box = {"facecolor": "white", "edgecolor": "none", "alpha": 0.75, "pad": 1.5}
    top.text(0.012, 0.96, "(a)", transform=top.transAxes, fontsize=10, fontweight="bold", va="top", bbox=panel_box)
    bottom.text(0.012, 0.94, "(b)", transform=bottom.transAxes, fontsize=10, fontweight="bold", va="top", bbox=panel_box)

    handles = [Patch(facecolor=color, edgecolor="none", alpha=0.50, label=label)
               for color, label in zip(TERM_COLORS, TERM_LABELS, strict=True)]
    handles.extend(
        [
            Line2D([0], [0], color=BLACK, linewidth=0.9, label=r"Direct geometry $\Delta\log(\eta_{\rm eff}/\eta)$"),
            Line2D([0], [0], color=BLACK, linewidth=0.9, label=r"Direct full $\Delta\log\eta_{\rm eff}$"),
            Line2D([0], [0], color="#D1495B", linestyle=(0, (5, 1, 1, 1)), linewidth=0.7, label="Geometry reconstruction"),
            Line2D([0], [0], color=BLUE, linewidth=0.75, label=r"Nominal $\log(\eta/\eta_0)$"),
            Line2D([0], [0], color=CORAL, linestyle="--", linewidth=0.65, label="Geometry-only direct"),
        ]
    )
    figure.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.012),
        ncol=2,
        fontsize=7.4,
        frameon=False,
        handlelength=2.4,
        columnspacing=1.1,
    )
    figure.subplots_adjust(left=0.14, right=0.985, top=0.985, bottom=0.31)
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
        csv_path = csv_path / f"decomposition_terms_{args.optimizer}_linear018.csv"
    data = pd.read_csv(csv_path)
    required = {
        "step", "C1", "C2", "C3", "C4", "schedule_log_eta_ratio",
        "schedule_denominator_cumulative", "alpha_cumulative",
        "direct_log_eta_eff_ratio",
    }
    missing = sorted(required - set(data.columns))
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")
    family, font_path = configure()
    stem = args.output_dir / f"decomposition_{args.optimizer}_linear018_recommended"
    figure = make_figure(data, args.max_step)
    for output in save_figure(figure, stem, family, font_path, tight=False):
        print(f"Wrote {output}")
    plt.close(figure)


if __name__ == "__main__":
    main()
