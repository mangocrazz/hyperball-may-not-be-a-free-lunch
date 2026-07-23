#!/usr/bin/env python3
"""Export both paper schedule comparisons from local TensorBoard event files."""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path

from tensorboard.backend.event_processing.event_file_loader import RawEventFileLoader
from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.util import tensor_util


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]


@dataclass(frozen=True)
class Run:
    group: str
    run_id: str
    label: str
    mode: str
    seed: int
    validation_tag: str
    lr_tag: str

    @property
    def run_name(self) -> str:
        return f"{self.mode}-seed{self.seed}-steps3250"


RUNS = (
    Run("first", "standard_muonwd", "MuonWD", "record_muonwd", 0, "validation/loss", "lr/optimizer1_group0"),
    Run("first", "standard_muonh", "MuonH", "record_muonh", 0, "validation/loss", "lr/optimizer1_group0"),
    Run("first", "muonh_w100_p05", "MuonH-Z", "muonh_z", 1, "validation/loss", "lr/matrix"),
    Run("first", "muonh_w100_h100_p04", "MuonH-Ours", "muonh_ours", 1, "validation/loss", "lr/matrix"),
    Run("second", "01", "Muon", "official_muon", 0, "lm loss validation", "lr/optimizer1_group0"),
    Run("second", "02", "MuonH", "official_muonh", 0, "lm loss validation", "lr/optimizer1_group0"),
    Run("second", "07", "MuonH-Quad", "quadratic", 0, "lm loss validation", "lr/optimizer1_group0"),
    Run("second", "08", "MuonH-SuperExp", "superexp", 0, "lm loss validation", "lr/optimizer1_group0"),
)


def scalar_value(value) -> float:
    if value.HasField("tensor") and value.tensor.dtype:
        array = tensor_util.make_ndarray(value.tensor)
        if array.size == 1:
            return float(array.reshape(-1)[0])
    return float(value.simple_value)


def load_scalars(run_dir: Path, tags: tuple[str, ...]) -> dict[str, list[tuple[int, float, float, str]]]:
    event_files = sorted(run_dir.glob("events.out.tfevents.*"))
    if not event_files:
        raise FileNotFoundError(f"no TensorBoard event files under {run_dir}")
    latest: dict[str, dict[int, tuple[float, float, str]]] = {tag: {} for tag in tags}
    for event_file in event_files:
        for raw_event in RawEventFileLoader(str(event_file)).Load():
            event = Event.FromString(raw_event)
            step = int(event.step)
            for value in event.summary.value:
                if value.tag not in latest:
                    continue
                scalar = scalar_value(value)
                if not math.isfinite(scalar):
                    raise ValueError(f"non-finite {value.tag} at step {step} in {event_file}")
                candidate = (float(event.wall_time), scalar, event_file.name)
                previous = latest[value.tag].get(step)
                if previous is None or candidate[0] >= previous[0]:
                    latest[value.tag][step] = candidate
    result: dict[str, list[tuple[int, float, float, str]]] = {}
    for tag, by_step in latest.items():
        if not by_step:
            raise KeyError(f"{tag!r} is absent from {run_dir}")
        result[tag] = [
            (step, value, wall_time, source)
            for step, (wall_time, value, source) in sorted(by_step.items())
        ]
    return result


def relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path.resolve())


def write_rows(path: Path, fields: tuple[str, ...], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {path} ({len(rows)} rows)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs-root", type=Path, default=REPO_ROOT / "outputs/schedules")
    parser.add_argument("--output-dir", type=Path, default=HERE / "data")
    args = parser.parse_args()

    first_validation: list[dict[str, object]] = []
    first_lr: list[dict[str, object]] = []
    second: list[dict[str, object]] = []
    for run in RUNS:
        run_dir = args.outputs_root / run.mode / "tensorboard" / run.run_name
        data = load_scalars(run_dir, (run.validation_tag, run.lr_tag))
        if run.group == "first":
            for step, value, wall_time, source in data[run.validation_tag]:
                if 500 <= step <= 3250:
                    first_validation.append(
                        {
                            "run_id": run.run_id,
                            "label": run.label,
                            "step": step,
                            "wall_time": wall_time,
                            "validation_loss": value,
                            "event_file": source,
                            "log_dir": relative(run_dir),
                        }
                    )
            for step, value, wall_time, source in data[run.lr_tag]:
                if 500 <= step <= 3250:
                    first_lr.append(
                        {
                            "run_id": run.run_id,
                            "label": run.label,
                            "step": step,
                            "wall_time": wall_time,
                            "learning_rate": value,
                            "tag": run.lr_tag,
                            "source": source,
                            "log_dir": relative(run_dir),
                        }
                    )
        else:
            for tag in (run.validation_tag, run.lr_tag):
                for step, value, wall_time, _ in data[tag]:
                    second.append(
                        {
                            "run_id": run.run_id,
                            "run_name": run.run_name,
                            "label": run.label,
                            "metric": tag,
                            "step": step,
                            "value": value,
                            "wall_time": wall_time,
                        }
                    )

    output_dir = args.output_dir.resolve()
    write_rows(
        output_dir / "val_loss_500_3250_four_runs.csv",
        ("run_id", "label", "step", "wall_time", "validation_loss", "event_file", "log_dir"),
        first_validation,
    )
    write_rows(
        output_dir / "matrix_lr_500_3250_four_runs.csv",
        ("run_id", "label", "step", "wall_time", "learning_rate", "tag", "source", "log_dir"),
        first_lr,
    )
    write_rows(
        output_dir / "01_02_07_08_scalars.csv",
        ("run_id", "run_name", "label", "metric", "step", "value", "wall_time"),
        second,
    )


if __name__ == "__main__":
    main()
