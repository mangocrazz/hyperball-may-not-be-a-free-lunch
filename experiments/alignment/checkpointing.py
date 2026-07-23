"""Atomic, rank-aware checkpoints for the idle-pool optimizer comparison."""

from __future__ import annotations

import hashlib
import json
import os
import random
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist


TRACKER = ".checkpoint-complete"


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _rank() -> int:
    return dist.get_rank() if dist.is_available() and dist.is_initialized() else 0


def _world_size() -> int:
    return dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1


def _barrier() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def _fsync_file(path: Path) -> None:
    with path.open("rb") as handle:
        os.fsync(handle.fileno())


def _fsync_dir(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _atomic_torch_save(payload: Any, path: Path) -> None:
    temporary = path.with_name(f".{path.name}.tmp-{uuid.uuid4().hex}")
    torch.save(payload, temporary)
    _fsync_file(temporary)
    os.replace(temporary, path)


def _atomic_text(value: str, path: Path) -> None:
    temporary = path.with_name(f".{path.name}.tmp-{uuid.uuid4().hex}")
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(value)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    _fsync_dir(path.parent)


@dataclass(frozen=True)
class ResumeState:
    completed_step: int = 0
    training_time: float = 0.0
    skipped_steps: int = 0
    checkpoint_token: str | None = None


class CheckpointManager:
    def __init__(self, directory: str | Path, interval: int, config: dict[str, Any]):
        self.directory = Path(directory)
        self.interval = int(interval)
        self.config = json.loads(json.dumps(config, sort_keys=True))
        if not self.directory.is_absolute():
            raise ValueError("CHECKPOINT_DIR must be absolute")
        if self.interval <= 0:
            raise ValueError("CHECKPOINT_INTERVAL must be positive")
        if _rank() == 0:
            self.directory.mkdir(parents=True, exist_ok=True)
        _barrier()

    @property
    def tracker(self) -> Path:
        return self.directory / TRACKER

    def should_save(self, completed_step: int, final_step: int) -> bool:
        return completed_step > 0 and (
            completed_step % self.interval == 0 or completed_step == final_step
        )

    def load(
        self,
        model: torch.nn.Module,
        optimizers: list[torch.optim.Optimizer],
    ) -> ResumeState:
        if len(optimizers) != 2:
            raise ValueError("checkpoint contract expects Adam auxiliary + one matrix optimizer")
        if not self.tracker.exists():
            return ResumeState()

        token = self.tracker.read_text(encoding="utf-8").strip()
        if not token or Path(token).name != token:
            raise RuntimeError(f"invalid checkpoint tracker token: {token!r}")
        target = self.directory / token
        manifest_path = target / "manifest.json"
        common_path = target / "common.pt"
        rank_path = target / f"rank_{_rank():05d}.pt"
        for path in (manifest_path, common_path, rank_path):
            if not path.is_file():
                raise RuntimeError(f"committed checkpoint is incomplete: missing {path}")

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("world_size") != _world_size():
            raise RuntimeError(
                f"world-size mismatch: checkpoint={manifest.get('world_size')} runtime={_world_size()}"
            )
        if manifest.get("config") != self.config:
            raise RuntimeError("checkpoint configuration does not match the current task")

        device = next(model.parameters()).device
        common = torch.load(common_path, map_location=device, weights_only=False)
        local = torch.load(rank_path, map_location=device, weights_only=False)
        model.load_state_dict(common["model"], strict=True)
        optimizers[0].load_state_dict(common["optimizer_aux"])
        optimizers[1].load_state_dict(local["optimizer_matrix"])

        torch.set_rng_state(local["torch_rng_cpu"].cpu())
        if torch.cuda.is_available():
            # ``map_location=device`` also moves the serialized RNG state onto
            # CUDA, while torch.cuda.set_rng_state requires a CPU ByteTensor.
            torch.cuda.set_rng_state(local["torch_rng_cuda"].cpu(), device=device)
        random.setstate(local["python_rng"])
        _barrier()

        completed_step = int(common["scheduler"]["completed_step"])
        data_step = int(common["data_progress"]["consumed_steps"])
        if data_step != completed_step:
            raise RuntimeError(
                f"data/scheduler progress mismatch: data={data_step} scheduler={completed_step}"
            )
        return ResumeState(
            completed_step=completed_step,
            training_time=float(common["training_time"]),
            skipped_steps=int(common["skipped_steps"]),
            checkpoint_token=token,
        )

    def save(
        self,
        model: torch.nn.Module,
        optimizers: list[torch.optim.Optimizer],
        completed_step: int,
        training_time: float,
        skipped_steps: int,
        tokens_per_step: int,
    ) -> str:
        if len(optimizers) != 2:
            raise ValueError("checkpoint contract expects Adam auxiliary + one matrix optimizer")
        rank = _rank()
        token = f"step_{completed_step:09d}"
        temporary_name = None
        if rank == 0:
            temporary_name = f".{token}.tmp-{int(time.time())}-{uuid.uuid4().hex}"
        if _world_size() > 1:
            values = [temporary_name]
            dist.broadcast_object_list(values, src=0)
            temporary_name = values[0]
        assert temporary_name is not None
        temporary = self.directory / temporary_name
        target = self.directory / token
        if rank == 0:
            if target.exists():
                raise RuntimeError(f"immutable checkpoint target already exists: {target}")
            temporary.mkdir(parents=False, exist_ok=False)
        _barrier()

        device = next(model.parameters()).device
        local_payload = {
            "schema_version": 1,
            "rank": rank,
            "optimizer_matrix": optimizers[1].state_dict(),
            "torch_rng_cpu": torch.get_rng_state(),
            "torch_rng_cuda": (
                torch.cuda.get_rng_state(device=device) if torch.cuda.is_available() else None
            ),
            "python_rng": random.getstate(),
        }
        _atomic_torch_save(local_payload, temporary / f"rank_{rank:05d}.pt")

        if rank == 0:
            common_payload = {
                "schema_version": 1,
                "model": model.state_dict(),
                "optimizer_aux": optimizers[0].state_dict(),
                "scheduler": {"completed_step": int(completed_step)},
                "data_progress": {
                    "consumed_steps": int(completed_step),
                    "consumed_tokens": int(completed_step) * int(tokens_per_step),
                },
                "training_time": float(training_time),
                "skipped_steps": int(skipped_steps),
                "mixed_precision_scaler": None,
            }
            _atomic_torch_save(common_payload, temporary / "common.pt")
        _barrier()

        if rank == 0:
            manifest = {
                "schema_version": 1,
                "token": token,
                "completed_step": int(completed_step),
                "world_size": _world_size(),
                "config": self.config,
                "rank_files": [f"rank_{index:05d}.pt" for index in range(_world_size())],
            }
            manifest_path = temporary / "manifest.json"
            with manifest_path.open("w", encoding="utf-8") as handle:
                json.dump(manifest, handle, indent=2, sort_keys=True)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            _fsync_dir(temporary)
            os.replace(temporary, target)
            _fsync_dir(self.directory)
            _atomic_text(token + "\n", self.tracker)
        _barrier()
        return token
