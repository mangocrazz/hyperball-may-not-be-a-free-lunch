#!/usr/bin/env python3
"""Plot the cumulative T1--T4 effective-LR decomposition.

The four requested terms are stacked as cumulative areas.  Because the new
experiment deliberately makes eta decay, the exact logarithmic derivative also
contains d log(eta)/dt, which is not one of the four supplied terms.  The plot
therefore overlays the direct black curve, the four-term sum, and the
four-term sum plus the schedule contribution so this distinction is visible.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from openai_style import BLUE, CORAL, GREEN, PURPLE, BLACK, configure, save_figure


HERE = Path(__file__).resolve().parent
OPTIMIZERS = {"muonwd": "MuonWD", "muonh": "MuonH"}
TERM_COLORS = (BLUE, CORAL, GREEN, PURPLE)
TERM_LABELS = (
    r"$C_1$ (numerator: $c$)",
    r"$C_2$ (weight norm)",
    r"$C_3$ (momentum magnitude)",
    r"$C_4$ (correlation in denominator)",
)


def cumulative_trapezoid(values: np.ndarray, time: np.ndarray) -> np.ndarray:
    result = np.zeros_like(values, dtype=np.float64)
    result[1:] = np.cumsum(
        0.5 * (values[1:] + values[:-1]) * np.diff(time), dtype=np.float64
    )
    return result


def derive(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.sort_values("step").drop_duplicates("step", keep="last").copy()
    t = frame["step"].to_numpy(dtype=np.float64)
    weight = frame["weight_norm"].to_numpy(dtype=np.float64)
    update = frame["update_norm"].to_numpy(dtype=np.float64)
    cosine = np.clip(frame["cosine"].to_numpy(dtype=np.float64), -1.0, 1.0)
    eta = frame["configured_matrix_lr"].to_numpy(dtype=np.float64)
    alpha = frame["alpha"].to_numpy(dtype=np.float64)

    d_weight = np.gradient(weight, t, edge_order=1)
    d_update = np.gradient(update, t, edge_order=1)
    d_cosine = np.gradient(cosine, t, edge_order=1)
    d_eta = np.gradient(eta, t, edge_order=1)
    d_alpha = np.gradient(alpha, t, edge_order=1)
    one_minus_c2 = np.maximum(1.0 - cosine * cosine, 1e-30)
    denominator = alpha * weight - cosine * eta * update
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        t1 = -(cosine / one_minus_c2) * d_cosine
        t2 = -(alpha * d_weight) / denominator
        t3 = (eta * cosine * d_update) / denominator
        t4 = (eta * update * d_cosine) / denominator
        # These two terms are zero under the constant-eta/constant-alpha
        # assumptions in the supplied derivation.  The present experiment
        # intentionally violates both assumptions for MuonWD, so retaining
        # them lets the direct black curve be reconstructed exactly while the
        # requested T1--T4 areas remain unchanged.
        t_eta_den = (cosine * update * d_eta) / denominator
        t_alpha = -(weight * d_alpha) / denominator

        direct_eta_eff = eta * np.sqrt(one_minus_c2) / denominator
        direct_log = np.full_like(direct_eta_eff, np.nan)
        valid_direct = np.isfinite(direct_eta_eff) & (direct_eta_eff > 0.0)
        first_positive = np.flatnonzero(valid_direct)
        if first_positive.size:
            eta0 = direct_eta_eff[first_positive[0]]
            direct_log[valid_direct] = np.log(direct_eta_eff[valid_direct] / eta0)

        schedule_log = np.full_like(eta, np.nan)
        valid_eta = np.isfinite(eta) & (eta > 0.0)
        if valid_eta.any():
            eta_initial = eta[np.flatnonzero(valid_eta)[0]]
            schedule_log[valid_eta] = np.log(eta[valid_eta] / eta_initial)

    terms = np.column_stack((t1, t2, t3, t4))
    cumulative = np.column_stack(
        [cumulative_trapezoid(terms[:, index], t) for index in range(4)]
    )
    four_term_sum = np.sum(cumulative, axis=1)
    # Keep the final zero-LR point masked.  Replacing its undefined
    # log(eta/eta0) with zero would create a spurious vertical jump at the
    # right edge of the plot.
    with_schedule = np.full_like(four_term_sum, np.nan)
    valid_schedule = np.isfinite(schedule_log)
    with_schedule[valid_schedule] = four_term_sum[valid_schedule] + schedule_log[valid_schedule]
    schedule_den_cumulative = cumulative_trapezoid(t_eta_den, t)
    alpha_cumulative = cumulative_trapezoid(t_alpha, t)
    full_reconstruction = np.full_like(four_term_sum, np.nan)
    full_reconstruction[valid_schedule] = (
        with_schedule[valid_schedule]
        + schedule_den_cumulative[valid_schedule]
        + alpha_cumulative[valid_schedule]
    )
    return pd.DataFrame(
        {
            "step": t,
            "T1": t1,
            "T2": t2,
            "T3": t3,
            "T4": t4,
            "T_eta_denominator": t_eta_den,
            "T_alpha": t_alpha,
            "C1": cumulative[:, 0],
            "C2": cumulative[:, 1],
            "C3": cumulative[:, 2],
            "C4": cumulative[:, 3],
            "four_term_sum": four_term_sum,
            "schedule_log_eta_ratio": schedule_log,
            "four_term_plus_schedule": with_schedule,
            "schedule_denominator_cumulative": schedule_den_cumulative,
            "alpha_cumulative": alpha_cumulative,
            "full_reconstruction": full_reconstruction,
            "direct_log_eta_eff_ratio": direct_log,
            "direct_eta_eff": direct_eta_eff,
            "denominator": denominator,
        }
    )


def make_figure(derived: pd.DataFrame, optimizer: str, max_step: int):
    visible = derived["step"].between(0, max_step).to_numpy()
    time = derived.loc[visible, "step"].to_numpy(dtype=np.float64)
    areas = [derived.loc[visible, f"C{i}"].to_numpy(dtype=np.float64) for i in range(1, 5)]
    figure, axis = plt.subplots(figsize=(4.7, 3.2))
    axis.stackplot(
        time,
        *areas,
        colors=TERM_COLORS,
        alpha=0.52,
        labels=TERM_LABELS,
        linewidth=0.0,
    )
    direct = derived.loc[visible, "direct_log_eta_eff_ratio"].to_numpy(dtype=np.float64)
    four = derived.loc[visible, "four_term_sum"].to_numpy(dtype=np.float64)
    exact = derived.loc[visible, "four_term_plus_schedule"].to_numpy(dtype=np.float64)
    full = derived.loc[visible, "full_reconstruction"].to_numpy(dtype=np.float64)
    axis.plot(time, direct, color=BLACK, linewidth=0.9, label=r"Direct $log(\eta_{\rm eff}/\eta_{\rm eff,0})$")
    axis.plot(time, four, color="#777777", linestyle=(0, (3, 2)), linewidth=0.65, label=r"$\sum_i C_i$")
    axis.plot(time, exact, color="#222222", linestyle=(0, (1, 2)), linewidth=0.65, label=r"$\sum_i C_i + \log(\eta/\eta_0)$")
    axis.plot(time, full, color="#D1495B", linestyle=(0, (5, 1, 1, 1)), linewidth=0.65, label=r"$\sum_i C_i+$ schedule/$\alpha$ terms")
    axis.set_xlabel("Training Step", fontsize=13)
    axis.set_ylabel(r"Cumulative log contribution", fontsize=13)
    axis.set_xlim(0, max_step)
    axis.tick_params(axis="both", labelsize=10)
    axis.grid(True, which="both", ls="--", alpha=0.7)
    axis.legend(fontsize=7.3, loc="best", frameon=False)
    figure.tight_layout()
    return figure


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=HERE / "data/linear_lr018_effective_lr.csv")
    parser.add_argument("--output-dir", type=Path, default=HERE / "figures")
    parser.add_argument("--derived-dir", type=Path, default=HERE / "data")
    parser.add_argument("--optimizer", choices=tuple(OPTIMIZERS), required=True)
    parser.add_argument("--max-step", type=int, default=3040)
    args = parser.parse_args()

    data = pd.read_csv(args.csv)
    label = OPTIMIZERS[args.optimizer]
    frame = data[data["optimizer_key"] == args.optimizer]
    if frame.empty:
        raise ValueError(f"CSV has no {label} rows")
    required = {"step", "weight_norm", "update_norm", "cosine", "configured_matrix_lr", "alpha"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")
    derived = derive(frame)
    args.derived_dir.mkdir(parents=True, exist_ok=True)
    derived_path = args.derived_dir / f"decomposition_terms_{args.optimizer}_linear018.csv"
    derived.to_csv(derived_path, index=False, float_format="%.17g")
    print(f"Wrote {derived_path}")

    family, font_path = configure()
    stem = args.output_dir / f"decomposition_{args.optimizer}_linear018"
    figure = make_figure(derived, label, args.max_step)
    for output in save_figure(figure, stem, family, font_path, tight=False):
        print(f"Wrote {output}")
    plt.close(figure)


if __name__ == "__main__":
    main()
