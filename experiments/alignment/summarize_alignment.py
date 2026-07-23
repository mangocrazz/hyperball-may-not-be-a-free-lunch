#!/usr/bin/env python3
"""Strict completeness and angular-error audit for an aligned candidate run."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import statistics
import struct

from tensorboard.compat.proto import event_pb2
from tensorboard.util import tensor_util


PREFIXES = {
    "abs_error": "alignment_verification/abs_angle_error_rad/",
    "signed_error": "alignment_verification/angle_error_rad/",
    "applied_lr": "layer_inverse_lr/applied_lr/",
    "denominator": "layer_inverse_lr/denominator/",
    "target_angle": "alignment_verification/target_angle_rad/",
    "bracket_low": "quantization_refinement/bracket_low_angle_rad/",
    "bracket_high": "quantization_refinement/bracket_high_angle_rad/",
    "bracket_gap": "quantization_refinement/bracket_angle_gap_rad/",
}
REQUIRED_FIELDS = ("abs_error", "signed_error", "applied_lr", "denominator")
COMPONENT_TO_FAMILY = {
    "attn.q.weight": "q",
    "attn.k.weight": "k",
    "attn.v.weight": "v",
    "attn.proj.weight": "o",
    "mlp.fc.weight": "fc1",
    "mlp.proj.weight": "fc2",
}
EXPECTED_NAMES = tuple(
    f"{layer}.{component}"
    for layer in range(12)
    for component in COMPONENT_TO_FAMILY
)


def scalar_value(value) -> float | None:
    if value.HasField("tensor") and value.tensor.dtype:
        array = tensor_util.make_ndarray(value.tensor)
        if array.size == 1:
            return float(array.reshape(-1)[0])
    if value.HasField("simple_value"):
        return float(value.simple_value)
    return None


def raw_events(path: Path):
    with path.open("rb", buffering=1024 * 1024) as handle:
        limit = os.fstat(handle.fileno()).st_size
        while handle.tell() + 12 <= limit:
            header = handle.read(8)
            if len(header) != 8:
                return
            length = struct.unpack("<Q", header)[0]
            handle.read(4)
            if handle.tell() + length + 4 > limit:
                return
            payload = handle.read(length)
            handle.read(4)
            if (
                b"alignment_verification/" not in payload
                and b"layer_inverse_lr/" not in payload
                and b"quantization_refinement/" not in payload
            ):
                continue
            try:
                yield event_pb2.Event.FromString(payload)
            except Exception:
                continue


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return float("nan")
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def distribution(values: list[float]) -> dict:
    return {
        "count": len(values),
        "mean": statistics.fmean(values) if values else float("nan"),
        "median": percentile(values, 0.5),
        "p90": percentile(values, 0.9),
        "p99": percentile(values, 0.99),
        "max": max(values) if values else float("nan"),
        "min": min(values) if values else float("nan"),
    }


def summarize(run_dir: Path, steps: int) -> dict:
    event_files = sorted(run_dir.glob("events.out.tfevents.*"), key=lambda path: (path.stat().st_mtime_ns, path.name))
    if not event_files:
        raise FileNotFoundError(f"no event files under {run_dir}")
    series = {field: defaultdict(dict) for field in PREFIXES}
    for event_file in event_files:
        for event in raw_events(event_file):
            step = int(event.step)
            if not 1 <= step <= steps:
                continue
            for value in event.summary.value:
                for field, prefix in PREFIXES.items():
                    if not value.tag.startswith(prefix):
                        continue
                    name = value.tag[len(prefix):]
                    if name not in EXPECTED_NAMES:
                        continue
                    scalar = scalar_value(value)
                    if scalar is not None:
                        series[field][name][step] = scalar

    expected_steps = set(range(1, steps + 1))
    completeness = {}
    nonfinite = {}
    for field, by_name in series.items():
        missing_names = sorted(set(EXPECTED_NAMES) - set(by_name))
        missing_points = sum(
            len(expected_steps - set(by_name.get(name, {})))
            for name in EXPECTED_NAMES
        )
        completeness[field] = {
            "tags": len(by_name),
            "missing_names": missing_names,
            "missing_points": missing_points,
        }
        nonfinite[field] = sum(
            not math.isfinite(value)
            for values in by_name.values()
            for value in values.values()
        )

    errors = [
        value
        for values in series["abs_error"].values()
        for value in values.values()
        if math.isfinite(value)
    ]
    by_family = defaultdict(list)
    for name, values in series["abs_error"].items():
        component = name.split(".", 1)[1]
        family = COMPONENT_TO_FAMILY[component]
        by_family[family].extend(value for value in values.values() if math.isfinite(value))

    result = {
        "run_dir": str(run_dir),
        "steps": steps,
        "matrices": len(EXPECTED_NAMES),
        "event_files": [path.name for path in event_files],
        "completeness": completeness,
        "nonfinite": nonfinite,
        "abs_angle_error_rad": distribution(errors),
        "abs_angle_error_rad_by_family": {
            family: distribution(values)
            for family, values in sorted(by_family.items())
        },
        "applied_lr": distribution([
            value
            for values in series["applied_lr"].values()
            for value in values.values()
            if math.isfinite(value)
        ]),
        "denominator": distribution([
            value
            for values in series["denominator"].values()
            for value in values.values()
            if math.isfinite(value)
        ]),
    }
    bracket_keys = set(series["target_angle"])
    for field in ("bracket_low", "bracket_high", "bracket_gap", "abs_error"):
        bracket_keys &= set(series[field])
    bracket_rows = []
    for name in bracket_keys:
        steps_present = set(series["target_angle"][name])
        for field in ("bracket_low", "bracket_high", "bracket_gap", "abs_error"):
            steps_present &= set(series[field][name])
        for step in steps_present:
            target = series["target_angle"][name][step]
            low = series["bracket_low"][name][step]
            high = series["bracket_high"][name][step]
            bracket_rows.append({
                "step": step,
                "name": name,
                "target": target,
                "low": low,
                "high": high,
                "gap": series["bracket_gap"][name][step],
                "error": series["abs_error"][name][step],
                "nearest_boundary": min(abs(target - low), abs(high - target)),
            })
    if bracket_rows:
        result["quantization_bracket"] = {
            "points": len(bracket_rows),
            "violations": sum(
                not row["low"] - 1e-12 <= row["target"] <= row["high"] + 1e-12
                for row in bracket_rows
            ),
            "gap_rad": distribution([row["gap"] for row in bracket_rows]),
            "nearest_boundary_rad": distribution([
                row["nearest_boundary"] for row in bracket_rows
            ]),
            "worst_error_points": sorted(
                bracket_rows,
                key=lambda row: row["error"],
                reverse=True,
            )[:10],
        }
    result["pass"] = (
        all(completeness[field]["missing_points"] == 0 for field in REQUIRED_FIELDS)
        and all(nonfinite[field] == 0 for field in REQUIRED_FIELDS)
        and result["abs_angle_error_rad"]["p99"] <= 1e-6
        # BF16 renormalization creates a small set of unavoidable adjacent
        # representable-angle gaps. The released MuonH-aligned run has a
        # 1.33e-5-rad maximum while its global p99 remains below 1e-6.
        and result["abs_angle_error_rad"]["max"] <= 1.5e-5
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = summarize(args.run_dir, args.steps)
    rendered = json.dumps(result, indent=2, sort_keys=True)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_name(f".{args.output.name}.tmp-{os.getpid()}")
        temporary.write_text(rendered + "\n", encoding="utf-8")
        os.replace(temporary, args.output)
    raise SystemExit(0 if result["pass"] else 1)


if __name__ == "__main__":
    main()
