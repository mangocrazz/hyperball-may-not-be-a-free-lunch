#!/usr/bin/env python3
"""Export the fixed plotting CSVs from the original TensorBoard event streams.

The plotting programs do not import this module and do not need TensorBoard.
This exporter is retained only so that every CSV cell has a reproducible path
back to the live experiment logs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import struct

import numpy as np
import pandas as pd
from tensorboard.compat.proto import event_pb2
from tensorboard.util import tensor_util


TOKENS_PER_STEP = 524_288
MATRIX_COMPONENTS = (
    "attn.q.weight",
    "attn.k.weight",
    "attn.v.weight",
    "attn.proj.weight",
    "mlp.fc.weight",
    "mlp.proj.weight",
)
MATRIX_NAMES = tuple(
    f"{layer}.{component}"
    for layer in range(12)
    for component in MATRIX_COMPONENTS
)
MATRIX_INDEX = {name: index for index, name in enumerate(MATRIX_NAMES)}

SCHEDULE_TAGS = (
    "update-learning-rate",
    "effective-lr/angular/matrix",
    "effective-lr/eta_eff_phi/matrix",
    "effective-lr/u_fro_norm/matrix",
    "geometry/matrix_total_norm_ratio",
    "train/loss",
    "validation/loss",
    "run/world_size",
)

CANDIDATE_PREFIXES = {
    "applied_lr": "layer_inverse_lr/applied_lr/",
    "target_angle": "alignment_verification/target_angle_rad/",
    "actual_angle": "alignment_verification/actual_angle_rad/",
    "signed_angle_error": "alignment_verification/angle_error_rad/",
    "abs_angle_error": "alignment_verification/abs_angle_error_rad/",
}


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


def raw_events(path: Path, needles: tuple[bytes, ...]):
    """Stream selected TFRecord payloads without loading a giant event file."""
    with path.open("rb", buffering=4 * 1024 * 1024) as handle:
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
            handle.read(4)  # payload CRC
            if not any(needle in payload for needle in needles):
                continue
            try:
                yield event_pb2.Event.FromString(payload)
            except Exception:
                continue


def empty_series(max_step: int, tags: tuple[str, ...]) -> dict[str, np.ndarray]:
    return {tag: np.full(max_step + 1, np.nan, dtype=np.float64) for tag in tags}


def read_exact_scalars(
    run_dir: Path,
    tags: tuple[str, ...],
    max_step: int,
) -> tuple[dict[str, np.ndarray], list[Path]]:
    values = empty_series(max_step, tags)
    tag_set = set(tags)
    files = event_files(run_dir)
    needles = tuple(tag.encode("utf-8") for tag in tags)
    # Files are oldest to newest, so a resumed run deterministically overwrites
    # duplicate (tag, step) points with the newest event value.
    for event_file in files:
        for event in raw_events(event_file, needles):
            step = int(event.step)
            if not 0 <= step <= max_step:
                continue
            for item in event.summary.value:
                if item.tag not in tag_set:
                    continue
                scalar = scalar_value(item)
                if scalar is not None:
                    values[item.tag][step] = scalar
    return values, files


def require_complete(array: np.ndarray, start: int, stop: int, description: str) -> None:
    missing = np.flatnonzero(~np.isfinite(array[start : stop + 1])) + start
    if missing.size:
        preview = ", ".join(map(str, missing[:10]))
        raise ValueError(f"{description}: {missing.size} missing/nonfinite steps ({preview})")


def relative_source(path: Path, repo_root: Path) -> str:
    try:
        return str(path.resolve().relative_to(repo_root.resolve()))
    except ValueError:
        return str(path.resolve())


def export_effective_lr(repo_root: Path, output_dir: Path) -> tuple[pd.DataFrame, list[dict]]:
    run_specs = (
        {
            "schedule_key": "native_5000",
            "schedule": "Native schedulers",
            "optimizer_key": "muon",
            "optimizer": "Muon",
            "run": "tb_logs/muon3_efflr_alignstep_native_v2/muon-seed0-steps5000",
            "steps": 5000,
            "initial_lr": 0.025,
            "weight_decay": 0.0,
        },
        {
            "schedule_key": "native_5000",
            "schedule": "Native schedulers",
            "optimizer_key": "muonwd",
            "optimizer": "Muon + WD",
            "run": "tb_logs/muon3_efflr_alignstep_native_v2/muonwd-seed0-steps5000",
            "steps": 5000,
            "initial_lr": 0.025,
            "weight_decay": 0.0125,
        },
        {
            "schedule_key": "native_5000",
            "schedule": "Native schedulers",
            "optimizer_key": "muonh",
            "optimizer": "MuonH",
            "run": "tb_logs/muon3_efflr_alignstep_native_v2/muonh-seed0-steps5000",
            "steps": 5000,
            "initial_lr": 0.030,
            "weight_decay": 0.0,
        },
        {
            "schedule_key": "shared_power_1p2",
            "schedule": "Shared power 1.2",
            "optimizer_key": "muon",
            "optimizer": "Muon",
            "run": "tb_logs/muon3_efflr_power12_8gpu/muon-seed0-steps3040",
            "steps": 3040,
            "initial_lr": 0.025,
            "weight_decay": 0.0,
        },
        {
            "schedule_key": "shared_power_1p2",
            "schedule": "Shared power 1.2",
            "optimizer_key": "muonwd",
            "optimizer": "Muon + WD",
            "run": "tb_logs/muon3_efflr_power12_8gpu/muonwd-seed0-steps3040",
            "steps": 3040,
            "initial_lr": 0.025,
            "weight_decay": 0.0125,
        },
        {
            "schedule_key": "shared_power_1p2",
            "schedule": "Shared power 1.2",
            "optimizer_key": "muonh",
            "optimizer": "MuonH",
            "run": "tb_logs/muon3_efflr_power12_8gpu/muonh-seed0-steps3040",
            "steps": 3040,
            "initial_lr": 0.030,
            "weight_decay": 0.0,
        },
    )
    frames: list[pd.DataFrame] = []
    provenance: list[dict] = []
    for spec in run_specs:
        run_dir = repo_root / spec["run"]
        print(f"[effective-lr] reading {relative_source(run_dir, repo_root)}", flush=True)
        series, files = read_exact_scalars(run_dir, SCHEDULE_TAGS, spec["steps"])
        for tag in (
            "update-learning-rate",
            "effective-lr/angular/matrix",
            "effective-lr/eta_eff_phi/matrix",
            "effective-lr/u_fro_norm/matrix",
            "train/loss",
        ):
            require_complete(series[tag], 1, spec["steps"], f"{spec['run']} {tag}")

        steps = np.arange(1, spec["steps"] + 1, dtype=np.int64)
        frame = pd.DataFrame(
            {
                "schedule_key": spec["schedule_key"],
                "schedule": spec["schedule"],
                "optimizer_key": spec["optimizer_key"],
                "optimizer": spec["optimizer"],
                "seed": 0,
                "step": steps,
                "tokens_b": steps * TOKENS_PER_STEP / 1e9,
                "configured_matrix_lr": series["update-learning-rate"][1 : spec["steps"] + 1],
                "configured_lr_fraction": (
                    series["update-learning-rate"][1 : spec["steps"] + 1]
                    / spec["initial_lr"]
                ),
                "angular_effective_lr_rad": series["effective-lr/angular/matrix"][1 : spec["steps"] + 1],
                "eta_eff_phi": series["effective-lr/eta_eff_phi/matrix"][1 : spec["steps"] + 1],
                "u_fro_norm": series["effective-lr/u_fro_norm/matrix"][1 : spec["steps"] + 1],
                "matrix_norm_ratio": series["geometry/matrix_total_norm_ratio"][1 : spec["steps"] + 1],
                "train_loss": series["train/loss"][1 : spec["steps"] + 1],
                "validation_loss": series["validation/loss"][1 : spec["steps"] + 1],
                "matrix_weight_decay": spec["weight_decay"],
                "source_run": relative_source(run_dir, repo_root),
            }
        )
        frames.append(frame)
        world = series["run/world_size"][0]
        provenance.append(
            {
                "dataset": "effective_lr_schedule",
                "role": "optimizer trajectory",
                "run_name": run_dir.name,
                "optimizer": spec["optimizer"],
                "schedule": spec["schedule"],
                "seed": 0,
                "world_size": int(world) if math.isfinite(world) else "",
                "expected_steps": spec["steps"],
                "observed_steps": int(np.isfinite(series["effective-lr/angular/matrix"]).sum()),
                "event_files": len(files),
                "event_bytes": sum(path.stat().st_size for path in files),
                "source_run": relative_source(run_dir, repo_root),
            }
        )

    result = pd.concat(frames, ignore_index=True)
    result.to_csv(output_dir / "effective_lr_schedule.csv", index=False, float_format="%.12g")
    return result, provenance


def read_candidate(
    run_dir: Path,
    max_step: int,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], list[Path]]:
    exact_tags = ("train/loss", "validation/loss", "run/world_size")
    exact = empty_series(max_step, exact_tags)
    matrices = {
        field: np.full((max_step + 1, len(MATRIX_NAMES)), np.nan, dtype=np.float64)
        for field in CANDIDATE_PREFIXES
    }
    files = event_files(run_dir)
    needles = tuple(tag.encode("utf-8") for tag in exact_tags) + tuple(
        prefix.encode("utf-8") for prefix in CANDIDATE_PREFIXES.values()
    )
    exact_set = set(exact_tags)
    for event_file in files:
        for event in raw_events(event_file, needles):
            step = int(event.step)
            if not 0 <= step <= max_step:
                continue
            for item in event.summary.value:
                scalar = None
                if item.tag in exact_set:
                    scalar = scalar_value(item)
                    if scalar is not None:
                        exact[item.tag][step] = scalar
                    continue
                for field, prefix in CANDIDATE_PREFIXES.items():
                    if not item.tag.startswith(prefix):
                        continue
                    matrix_name = item.tag[len(prefix) :]
                    matrix_index = MATRIX_INDEX.get(matrix_name)
                    if matrix_index is None:
                        break
                    scalar = scalar_value(item)
                    if scalar is not None:
                        matrices[field][step, matrix_index] = scalar
                    break
    return exact, matrices, files


def finite_quantile(values: np.ndarray, q: float, axis: int = 1) -> np.ndarray:
    return np.quantile(values, q, axis=axis)


def export_conversion(repo_root: Path, output_dir: Path) -> tuple[pd.DataFrame, list[dict]]:
    root = repo_root / "outputs/alignment/steps3250/tensorboard"
    steps = 3250
    specs = (
        {
            "direction_key": "muonwd_target_to_muonh",
            "direction": "MuonWD target -> MuonH candidate",
            "target_optimizer": "Muon + WD",
            "candidate_optimizer": "MuonH",
            "solver": "BF16-aware, 20 refinements",
            "target_run": root / "reference_muonwd-seed0-steps3250",
            "candidate_run": root / "muonh_matches_muonwd-seed0-steps3250-qaware20",
        },
        {
            "direction_key": "muonh_target_to_muonwd",
            "direction": "MuonH target -> MuonWD candidate",
            "target_optimizer": "MuonH",
            "candidate_optimizer": "Muon + WD",
            "solver": "closed form",
            "target_run": root / "reference_muonh-seed0-steps3250",
            "candidate_run": root / "muonwd_matches_muonh-seed0-steps3250-closedform",
        },
    )
    frames: list[pd.DataFrame] = []
    provenance: list[dict] = []
    for spec in specs:
        print(f"[conversion] reading target {relative_source(spec['target_run'], repo_root)}", flush=True)
        target, target_files = read_exact_scalars(
            spec["target_run"],
            ("train/loss", "validation/loss", "run/world_size"),
            steps,
        )
        print(f"[conversion] reading candidate {relative_source(spec['candidate_run'], repo_root)}", flush=True)
        candidate, matrices, candidate_files = read_candidate(spec["candidate_run"], steps)
        require_complete(target["train/loss"], 1, steps, f"{spec['target_run']} train/loss")
        require_complete(candidate["train/loss"], 1, steps, f"{spec['candidate_run']} train/loss")
        for field, values in matrices.items():
            missing = int((~np.isfinite(values[1 : steps + 1])).sum())
            if missing:
                raise ValueError(f"{spec['candidate_run']} {field}: {missing} missing/nonfinite matrix points")

        index = np.arange(1, steps + 1, dtype=np.int64)
        applied = matrices["applied_lr"][1 : steps + 1]
        target_angle = matrices["target_angle"][1 : steps + 1]
        actual_angle = matrices["actual_angle"][1 : steps + 1]
        signed_error = matrices["signed_angle_error"][1 : steps + 1]
        abs_error = matrices["abs_angle_error"][1 : steps + 1]
        target_loss = target["train/loss"][1 : steps + 1]
        candidate_loss = candidate["train/loss"][1 : steps + 1]
        frame = pd.DataFrame(
            {
                "direction_key": spec["direction_key"],
                "direction": spec["direction"],
                "target_optimizer": spec["target_optimizer"],
                "candidate_optimizer": spec["candidate_optimizer"],
                "solver": spec["solver"],
                "seed": 0,
                "step": index,
                "tokens_b": index * TOKENS_PER_STEP / 1e9,
                "matrix_count": len(MATRIX_NAMES),
                "applied_lr_mean": applied.mean(axis=1),
                "applied_lr_p10": finite_quantile(applied, 0.10),
                "applied_lr_p50": finite_quantile(applied, 0.50),
                "applied_lr_p90": finite_quantile(applied, 0.90),
                "applied_lr_p99": finite_quantile(applied, 0.99),
                "applied_lr_min": applied.min(axis=1),
                "applied_lr_max": applied.max(axis=1),
                "target_angle_mean_rad": target_angle.mean(axis=1),
                "target_angle_p50_rad": finite_quantile(target_angle, 0.50),
                "target_angle_p99_rad": finite_quantile(target_angle, 0.99),
                "actual_angle_mean_rad": actual_angle.mean(axis=1),
                "actual_angle_p50_rad": finite_quantile(actual_angle, 0.50),
                "actual_angle_p99_rad": finite_quantile(actual_angle, 0.99),
                "signed_angle_error_mean_rad": signed_error.mean(axis=1),
                "abs_angle_error_mean_rad": abs_error.mean(axis=1),
                "abs_angle_error_p50_rad": finite_quantile(abs_error, 0.50),
                "abs_angle_error_p90_rad": finite_quantile(abs_error, 0.90),
                "abs_angle_error_p99_rad": finite_quantile(abs_error, 0.99),
                "abs_angle_error_max_rad": abs_error.max(axis=1),
                "target_train_loss": target_loss,
                "candidate_train_loss": candidate_loss,
                "abs_train_loss_gap": np.abs(target_loss - candidate_loss),
                "target_validation_loss": target["validation/loss"][1 : steps + 1],
                "candidate_validation_loss": candidate["validation/loss"][1 : steps + 1],
                "abs_validation_loss_gap": np.abs(
                    target["validation/loss"][1 : steps + 1]
                    - candidate["validation/loss"][1 : steps + 1]
                ),
                "target_source_run": relative_source(spec["target_run"], repo_root),
                "candidate_source_run": relative_source(spec["candidate_run"], repo_root),
            }
        )
        frames.append(frame)

        for role, run_dir, files, scalar_source in (
            ("target reference", spec["target_run"], target_files, target),
            ("converted candidate", spec["candidate_run"], candidate_files, candidate),
        ):
            world = scalar_source["run/world_size"][0]
            provenance.append(
                {
                    "dataset": "hyperball_conversion",
                    "role": role,
                    "run_name": run_dir.name,
                    "optimizer": (
                        spec["target_optimizer"] if role == "target reference" else spec["candidate_optimizer"]
                    ),
                    "schedule": spec["direction"],
                    "seed": 0,
                    "world_size": int(world) if math.isfinite(world) else "",
                    "expected_steps": steps,
                    "observed_steps": int(np.isfinite(scalar_source["train/loss"][1:]).sum()),
                    "event_files": len(files),
                    "event_bytes": sum(path.stat().st_size for path in files),
                    "source_run": relative_source(run_dir, repo_root),
                }
            )

    result = pd.concat(frames, ignore_index=True)
    result.to_csv(output_dir / "hyperball_conversion.csv", index=False, float_format="%.12g")
    return result, provenance


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    package_root = Path(__file__).resolve().parents[1]
    default_repo_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=default_repo_root)
    parser.add_argument("--output-dir", type=Path, default=package_root / "data")
    parser.add_argument(
        "--section",
        choices=("alignment", "legacy-effective-lr", "all"),
        default="alignment",
        help=(
            "export the paper alignment runs by default; the legacy effective-LR "
            "comparison requires the six original tb_logs runs"
        ),
    )
    args = parser.parse_args()
    repo_root = args.repo_root.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    provenance_rows: list[dict] = []
    summary = {
        "schema_version": 2,
        "exported_at_utc": "2026-07-23",
        "tokens_per_step": TOKENS_PER_STEP,
        "files": {},
    }
    if args.section in ("legacy-effective-lr", "all"):
        effective_lr, provenance = export_effective_lr(repo_root, output_dir)
        provenance_rows.extend(provenance)
        summary["effective_lr_schedule_rows"] = len(effective_lr)
    if args.section in ("alignment", "all"):
        conversion, provenance = export_conversion(repo_root, output_dir)
        provenance_rows.extend(provenance)
        summary["hyperball_conversion_rows"] = len(conversion)

    provenance = pd.DataFrame(provenance_rows)
    provenance.to_csv(output_dir / "provenance.csv", index=False)
    summary["provenance_rows"] = len(provenance)
    exported_names = ["provenance.csv"]
    if args.section in ("legacy-effective-lr", "all"):
        exported_names.append("effective_lr_schedule.csv")
    if args.section in ("alignment", "all"):
        exported_names.append("hyperball_conversion.csv")
    for name in exported_names:
        path = output_dir / name
        summary["files"][name] = {"bytes": path.stat().st_size, "sha256": sha256(path)}
    (output_dir / "export_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
