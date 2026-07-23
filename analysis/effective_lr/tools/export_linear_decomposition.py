#!/usr/bin/env python3
"""Export the linear-0.18-to-zero TensorBoard runs to plotting CSV files.

The plotting scripts intentionally read only the CSV and do not import
TensorBoard.  This exporter is the reproducible bridge from live event files to
the portable data package.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
from pathlib import Path

import numpy as np
import pandas as pd
from tensorboard.compat.proto import event_pb2
from tensorboard.util import tensor_util


TAGS = (
    "decomposition/weight_norm/matrix",
    "decomposition/update_norm/matrix",
    "decomposition/cosine/matrix",
    "decomposition/eta/matrix",
    "decomposition/alpha/matrix",
    "effective-lr/norm/matrix",
    "effective-lr/angular/matrix",
    "effective-lr/angular-deg/matrix",
    "effective-lr/eta_eff_phi/matrix",
)
STEPS = 3040
RUNS = (
    ("MuonWD", "muonwd", "outputs/effective_lr/linear/tensorboard/muonwd-seed0-steps3040"),
    ("MuonH", "muonh", "outputs/effective_lr/linear/tensorboard/muonh-seed0-steps3040"),
)


def scalar_value(value) -> float | None:
    if value.HasField("tensor") and value.tensor.dtype:
        array = tensor_util.make_ndarray(value.tensor)
        if array.size == 1:
            return float(array.reshape(-1)[0])
    if value.HasField("simple_value"):
        return float(value.simple_value)
    return None


def event_files(run_dir: Path) -> list[Path]:
    files = sorted(
        run_dir.glob("events.out.tfevents.*"),
        key=lambda path: (path.stat().st_mtime_ns, path.name),
    )
    if not files:
        raise FileNotFoundError(f"no TensorBoard event files under {run_dir}")
    return files


def read_scalars(run_dir: Path) -> tuple[dict[str, np.ndarray], list[Path]]:
    arrays = {tag: np.full(STEPS + 1, np.nan, dtype=np.float64) for tag in TAGS}
    tag_set = set(TAGS)
    needles = tuple(tag.encode("utf-8") for tag in TAGS)
    files = event_files(run_dir)
    for event_file in files:
        with event_file.open("rb", buffering=4 * 1024 * 1024) as handle:
            limit = os.fstat(handle.fileno()).st_size
            while handle.tell() + 12 <= limit:
                header = handle.read(8)
                if len(header) != 8:
                    break
                length = struct.unpack("<Q", header)[0]
                handle.read(4)
                if handle.tell() + length + 4 > limit:
                    break
                payload = handle.read(length)
                handle.read(4)
                if not any(needle in payload for needle in needles):
                    continue
                try:
                    event = event_pb2.Event.FromString(payload)
                except Exception:
                    continue
                step = int(event.step)
                if not 0 <= step <= STEPS:
                    continue
                for item in event.summary.value:
                    if item.tag not in tag_set:
                        continue
                    value = scalar_value(item)
                    if value is not None:
                        # Newer event files overwrite duplicate points from an
                        # interrupted/resumed attempt deterministically.
                        arrays[item.tag][step] = value
    return arrays, files


def require_complete(array: np.ndarray, name: str) -> None:
    missing = np.flatnonzero(~np.isfinite(array[1:])) + 1
    if missing.size:
        preview = ", ".join(map(str, missing[:10]))
        raise ValueError(f"{name}: {missing.size} missing/nonfinite steps ({preview})")


def export(repo_root: Path, output_dir: Path) -> None:
    rows: list[pd.DataFrame] = []
    provenance: list[dict] = []
    for optimizer, key, relative_run in RUNS:
        run_dir = repo_root / relative_run
        print(f"[export] reading {run_dir}", flush=True)
        series, files = read_scalars(run_dir)
        for tag, values in series.items():
            require_complete(values, f"{relative_run} {tag}")
        steps = np.arange(1, STEPS + 1, dtype=np.int64)
        frame = pd.DataFrame(
            {
                "optimizer": optimizer,
                "optimizer_key": key,
                "seed": 0,
                "step": steps,
                "configured_matrix_lr": series["decomposition/eta/matrix"][1:],
                "weight_norm": series["decomposition/weight_norm/matrix"][1:],
                "update_norm": series["decomposition/update_norm/matrix"][1:],
                "cosine": series["decomposition/cosine/matrix"][1:],
                "alpha": series["decomposition/alpha/matrix"][1:],
                "eta_eff_norm": series["effective-lr/norm/matrix"][1:],
                "angular_effective_lr_rad": series["effective-lr/angular/matrix"][1:],
                "angular_effective_lr_deg": series["effective-lr/angular-deg/matrix"][1:],
                "eta_eff_phi": series["effective-lr/eta_eff_phi/matrix"][1:],
                "source_run": relative_run,
            }
        )
        rows.append(frame)
        provenance.append(
            {
                "optimizer": optimizer,
                "seed": 0,
                "steps": STEPS,
                "source_run": relative_run,
                "event_files": [str(path) for path in files],
                "schedule": "matrix eta: 0.18 * (1 - (step-1)/(3040-1)); final logged eta=0",
                "tags": list(TAGS),
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    data = pd.concat(rows, ignore_index=True)
    data.to_csv(output_dir / "linear_lr018_effective_lr.csv", index=False, float_format="%.17g")
    (output_dir / "linear_lr018_provenance.json").write_text(
        json.dumps(provenance, indent=2), encoding="utf-8"
    )
    print(f"Wrote {output_dir / 'linear_lr018_effective_lr.csv'} ({len(data)} rows)")


def main() -> None:
    here = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=here.parents[1])
    parser.add_argument("--output-dir", type=Path, default=here / "data")
    args = parser.parse_args()
    export(args.repo_root, args.output_dir)


if __name__ == "__main__":
    main()
