#!/usr/bin/env python3
"""Recreate the four pretraining-schedule panels from released CSV data."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
FIGURES = HERE / "figures"
MIN_STEP = 500
MAX_STEP = 3250
COLORS = {
    "MuonWD": "#1f77b4",
    "MuonH": "#2ca02c",
    "MuonH-Z": "#9467bd",
    "MuonH-Ours": "#e76f51",
    "Muon": "#1f77b4",
    "MuonH-Quad": "#9467bd",
    "MuonH-SuperExp": "#e76f51",
}


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def grouped(rows: list[dict[str, str]], value_column: str) -> dict[str, list[tuple[int, float]]]:
    result: dict[str, list[tuple[int, float]]] = {}
    for row in rows:
        step = int(row["step"])
        if MIN_STEP <= step <= MAX_STEP:
            result.setdefault(row["label"], []).append((step, float(row[value_column])))
    for values in result.values():
        values.sort()
    return result


def save_panel(
    series: dict[str, list[tuple[int, float]]],
    order: tuple[str, ...],
    ylabel: str,
    stem: str,
) -> None:
    figure, axis = plt.subplots(figsize=(4.7, 3.2))
    for label in order:
        values = series[label]
        axis.plot(
            [step for step, _ in values],
            [value for _, value in values],
            label=label,
            color=COLORS[label],
            linewidth=0.8,
        )
    axis.set_xlim(MIN_STEP, MAX_STEP)
    axis.set_xlabel("Step")
    axis.set_ylabel(ylabel)
    axis.grid(True, linestyle="--", linewidth=0.5, alpha=0.45)
    axis.legend(loc="upper right", frameon=True)
    figure.tight_layout(pad=0.45)
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURES / f"{stem}.pdf", bbox_inches="tight")
    figure.savefig(FIGURES / f"{stem}.png", dpi=220, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.labelsize": 13,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 8.2,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    first_order = ("MuonWD", "MuonH", "MuonH-Z", "MuonH-Ours")
    validation = grouped(
        read_rows(DATA / "val_loss_500_3250_four_runs.csv"),
        "validation_loss",
    )
    learning_rate = grouped(
        read_rows(DATA / "matrix_lr_500_3250_four_runs.csv"),
        "learning_rate",
    )
    save_panel(validation, first_order, "Validation loss", "val1")
    save_panel(learning_rate, first_order, "Matrix learning rate", "lr2")

    released = read_rows(DATA / "01_02_07_08_scalars.csv")
    second_order = ("Muon", "MuonH", "MuonH-Quad", "MuonH-SuperExp")
    second_validation = grouped(
        [row for row in released if row["metric"] == "lm loss validation"],
        "value",
    )
    second_lr = grouped(
        [row for row in released if row["metric"] == "lr/optimizer1_group0"],
        "value",
    )
    save_panel(second_validation, second_order, "Validation loss", "val3")
    save_panel(second_lr, second_order, "LR", "lr4")

    for stem in ("val1", "lr2", "val3", "lr4"):
        print(f"Wrote {FIGURES / (stem + '.pdf')}")


if __name__ == "__main__":
    main()
