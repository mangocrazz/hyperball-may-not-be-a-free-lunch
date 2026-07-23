#!/usr/bin/env python3
"""Export a strict [step, matrix] angle table from real TensorBoard events."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import struct

from tensorboard.compat.proto import event_pb2
from tensorboard.util import tensor_util


PREFIX = "layer_effective_lr_angle/rad_per_step/"
COMPONENTS = (
    "attn.q.weight",
    "attn.k.weight",
    "attn.v.weight",
    "attn.proj.weight",
    "mlp.fc.weight",
    "mlp.proj.weight",
)
EXPECTED_NAMES = tuple(f"{layer}.{component}" for layer in range(12) for component in COMPONENTS)


def scalar_value(value) -> float | None:
    if value.HasField("tensor") and value.tensor.dtype:
        array = tensor_util.make_ndarray(value.tensor)
        if array.size == 1:
            return float(array.reshape(-1)[0])
    if value.HasField("simple_value"):
        return float(value.simple_value)
    return None


def raw_events(path: Path):
    """Read a fixed snapshot of a TFRecord event file without slow Python CRC."""

    with path.open("rb", buffering=1024 * 1024) as handle:
        limit = os.fstat(handle.fileno()).st_size
        while handle.tell() + 12 <= limit:
            header = handle.read(8)
            if len(header) != 8:
                return
            length = struct.unpack("<Q", header)[0]
            handle.read(4)  # length CRC
            if handle.tell() + length + 4 > limit:
                return
            payload = handle.read(length)
            handle.read(4)  # data CRC
            if PREFIX.encode() not in payload:
                continue
            try:
                yield event_pb2.Event.FromString(payload)
            except Exception:
                continue


def export(run_dir: Path, steps: int, output: Path, source_mode: str) -> dict:
    event_files = sorted(run_dir.glob("events.out.tfevents.*"), key=lambda path: (path.stat().st_mtime_ns, path.name))
    if not event_files:
        raise FileNotFoundError(f"no TensorBoard event files under {run_dir}")

    values: dict[str, dict[int, float]] = {name: {} for name in EXPECTED_NAMES}
    duplicates = 0
    for event_file in event_files:
        for event in raw_events(event_file):
            step = int(event.step)
            if not 1 <= step <= steps:
                continue
            for value in event.summary.value:
                if not value.tag.startswith(PREFIX):
                    continue
                name = value.tag[len(PREFIX):]
                if name not in values:
                    raise ValueError(f"unexpected matrix target tag: {name}")
                angle = scalar_value(value)
                if angle is None or not math.isfinite(angle) or not 0 <= angle < math.pi / 2:
                    raise ValueError(f"invalid target angle at step={step}, name={name}: {angle}")
                previous = values[name].get(step)
                if previous is not None:
                    duplicates += 1
                    if not math.isclose(previous, angle, rel_tol=2e-6, abs_tol=2e-8):
                        raise ValueError(
                            f"conflicting replayed target at step={step}, name={name}: "
                            f"{previous} vs {angle}"
                        )
                values[name][step] = angle

    required_steps = set(range(1, steps + 1))
    missing = {
        name: sorted(required_steps - set(by_step))
        for name, by_step in values.items()
        if set(by_step) != required_steps
    }
    if missing:
        preview = {name: absent[:8] for name, absent in list(missing.items())[:8]}
        raise ValueError(f"target table is incomplete: {preview}")

    rows = [
        [values[name][step] for name in EXPECTED_NAMES]
        for step in range(1, steps + 1)
    ]
    payload = {
        "schema_version": 1,
        "source": {
            "mode": source_mode,
            "run_dir": str(run_dir),
            "event_files": [
                {"name": path.name, "bytes": path.stat().st_size}
                for path in event_files
            ],
            "metric": PREFIX,
            "duplicate_replay_values": duplicates,
        },
        "train_steps": steps,
        "parameter_names": list(EXPECTED_NAMES),
        "target_radians": rows,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.tmp-{os.getpid()}")
    temporary.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    os.replace(temporary, output)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-mode", required=True)
    args = parser.parse_args()
    payload = export(args.run_dir, args.steps, args.output, args.source_mode)
    print(json.dumps({
        "output": str(args.output),
        "steps": payload["train_steps"],
        "matrices": len(payload["parameter_names"]),
        "duplicates": payload["source"]["duplicate_replay_values"],
    }, sort_keys=True))


if __name__ == "__main__":
    main()
