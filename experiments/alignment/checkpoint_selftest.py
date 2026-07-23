#!/usr/bin/env python3
"""Two-rank CPU smoke test for rank-local optimizer/RNG checkpoint recovery."""

from __future__ import annotations

import os
import random
import shutil
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist

from checkpointing import CheckpointManager


class Toy(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.aux = torch.nn.Linear(4, 3)
        self.matrix = torch.nn.ParameterList([
            torch.nn.Parameter(torch.randn(3, 3)),
            torch.nn.Parameter(torch.randn(3, 3)),
        ])


def build() -> tuple[Toy, list[torch.optim.Optimizer]]:
    model = Toy()
    optimizers = [
        torch.optim.AdamW(model.aux.parameters(), lr=0.01),
        torch.optim.SGD(model.matrix.parameters(), lr=0.02, momentum=0.9),
    ]
    return model, optimizers


def main() -> None:
    dist.init_process_group("gloo")
    rank = dist.get_rank()
    torch.manual_seed(100 + rank)
    random.seed(200 + rank)

    root = tempfile.mkdtemp(prefix="muon3-checkpoint-selftest-") if rank == 0 else None
    roots = [root]
    dist.broadcast_object_list(roots, src=0)
    checkpoint_dir = Path(roots[0]) / "checkpoint"

    model, optimizers = build()
    model.matrix[rank].grad = torch.ones_like(model.matrix[rank]) * (rank + 1)
    optimizers[1].step()
    expected_matrix_state = optimizers[1].state_dict()
    manager = CheckpointManager(checkpoint_dir, 1, {"test": "two-rank", "world_size": 2})
    manager.save(
        model,
        optimizers,
        completed_step=7,
        training_time=1.25,
        skipped_steps=0,
        tokens_per_step=16,
    )
    expected_random = torch.rand(4)

    torch.manual_seed(999)
    random.seed(999)
    restored_model, restored_optimizers = build()
    restored = manager.load(restored_model, restored_optimizers)
    assert restored.completed_step == 7
    assert restored_optimizers[1].state_dict()["state"].keys() == expected_matrix_state["state"].keys()
    assert torch.equal(torch.rand(4), expected_random)
    assert (checkpoint_dir / ".checkpoint-complete").read_text().strip() == "step_000000007"

    dist.barrier()
    if rank == 0:
        shutil.rmtree(roots[0])
        print("two-rank checkpoint recovery self-test passed")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
