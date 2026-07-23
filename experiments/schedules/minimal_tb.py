"""Minimal live TensorBoard logging for the Track-3 record-best runs."""

from __future__ import annotations

import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch.utils.tensorboard import SummaryWriter


class LossLRMetrics:
    """Log only global train/validation loss and the four optimizer LRs."""

    LR_NAMES = ("aux_embed", "aux_head", "aux_scalar", "matrix")

    def __init__(self, variant: str):
        self.variant = variant
        self.rank = dist.get_rank()
        self.flush_interval = int(os.environ.get("TB_FLUSH_INTERVAL", "25"))
        if self.flush_interval <= 0:
            raise ValueError("TB_FLUSH_INTERVAL must be positive")
        self.writer: SummaryWriter | None = None
        self.train_loss = float("nan")

    def initialize(self, model, optimizers, train_steps: int, batch_size: int) -> None:
        del model, optimizers, train_steps, batch_size
        if self.rank != 0:
            return
        root = Path(os.environ["TB_LOG_ROOT"])
        run_name = os.environ["TB_RUN_NAME"]
        log_dir = root / run_name
        log_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(log_dir=str(log_dir))

    def step_start(self) -> None:
        return

    def before_step(
        self,
        step: int,
        train_loss_sum: torch.Tensor,
        loss_metric_sums: torch.Tensor | None = None,
    ) -> None:
        del step, loss_metric_sums
        reduced_loss = train_loss_sum.detach().float().clone()
        dist.all_reduce(reduced_loss, op=dist.ReduceOp.SUM)
        batch_size = int(os.environ.get("TB_BATCH_SIZE", str(8 * 64 * 1024)))
        self.train_loss = reduced_loss.item() / batch_size

    def after_step(self, step: int, optimizers, batch_size: int) -> None:
        del batch_size
        if self.rank != 0 or self.writer is None:
            return
        groups = [group for optimizer in optimizers for group in optimizer.param_groups]
        if len(groups) != len(self.LR_NAMES):
            raise RuntimeError(
                f"minimal Track-3 logger expected {len(self.LR_NAMES)} optimizer groups, "
                f"found {len(groups)}"
            )
        self.writer.add_scalar("train/loss", self.train_loss, step)
        for name, group in zip(self.LR_NAMES, groups, strict=True):
            self.writer.add_scalar(f"lr/{name}", group["lr"], step)
        if step % self.flush_interval == 0:
            self.writer.flush()

    def maybe_log_scale_inv(self, step: int, val_inputs, val_targets) -> None:
        del step, val_inputs, val_targets

    def log_validation(self, step: int, val_loss: torch.Tensor, training_time: float) -> None:
        del training_time
        if self.rank != 0 or self.writer is None:
            return
        self.writer.add_scalar("validation/loss", val_loss.item(), step)
        self.writer.flush()

    def close(self) -> None:
        if self.rank == 0 and self.writer is not None:
            self.writer.flush()
            self.writer.close()
