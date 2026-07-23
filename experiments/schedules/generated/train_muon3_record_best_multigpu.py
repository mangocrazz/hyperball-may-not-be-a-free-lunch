"""Execute the record-best trainer with validated 16/32-GPU support.

The active 8-GPU idle task may need to resume from a checkpoint whose config
hash includes the original trainer source. Keep that source byte-for-byte
stable and build this multi-GPU variant in memory instead.
"""

from __future__ import annotations

import os
from pathlib import Path


BASE_TRAINER = Path(__file__).with_name("train_muon3_record_best.py")


def _replace_once(source: str, old: str, new: str, label: str) -> str:
    count = source.count(old)
    if count != 1:
        raise RuntimeError(f"expected one {label} anchor in {BASE_TRAINER}, found {count}")
    return source.replace(old, new, 1)


def build_effective_source() -> str:
    source = BASE_TRAINER.read_text(encoding="utf-8")
    source = _replace_once(
        source,
        "with open(sys.argv[0]) as f:\n"
        "    code = f.read() # read the code of this file ASAP, for logging\n",
        "code = _EFFECTIVE_SOURCE  # transformed source used for logging/checkpoint identity\n",
        "source-identity",
    )
    source = _replace_once(
        source,
        "# this code can be run equivalently with 1, 2, 4, or 8 gpus.\n"
        "assert 8 % dist.get_world_size() == 0\n",
        "# Preserve the 512-sequence global batch while allowing multi-node runs.\n"
        "world_size = dist.get_world_size()\n"
        "expected_world_size = int(os.environ.get('TRACK3_EXPECTED_WORLD_SIZE', '16'))\n"
        "if world_size != expected_world_size:\n"
        "    raise ValueError(f'expected world_size={expected_world_size}, got {world_size}')\n"
        "if world_size not in (8, 16, 32) or 512 % world_size != 0:\n"
        "    raise ValueError(f'unsupported Track-3 world_size={world_size}')\n",
        "world-size",
    )
    source = _replace_once(
        source,
        "mbs = 64\n",
        "mbs = (batch_size // 1024) // dist.get_world_size()\n",
        "microbatch-size",
    )
    source = _replace_once(
        source,
        "def set_hparams(step):\n",
        "def _two_cycle_sqrt_hold_eta(step, warmup_steps, restart_step, hold_steps, decay_end_step, floor_lr, peak_lr):\n"
        "    if not 1 <= warmup_steps < restart_step < decay_end_step:\n"
        "        raise ValueError(\n"
        "            f'invalid hold-cycle boundaries: warmup_steps={warmup_steps}, '\n"
        "            f'restart_step={restart_step}, decay_end_step={decay_end_step}'\n"
        "        )\n"
        "    if hold_steps <= 0 or restart_step + hold_steps > decay_end_step:\n"
        "        raise ValueError(f'invalid hold_steps={hold_steps}')\n"
        "    if not 0.0 < floor_lr < peak_lr:\n"
        "        raise ValueError(f'invalid floor_lr={floor_lr} for peak_lr={peak_lr}')\n"
        "    floor_eta = floor_lr / peak_lr\n"
        "    if step < 0:\n"
        "        raise ValueError(f'schedule step must be nonnegative, got {step}')\n"
        "    if step < warmup_steps:\n"
        "        return (step + 1) / warmup_steps\n"
        "    if step < restart_step:\n"
        "        first_decay_steps = restart_step - warmup_steps - 1\n"
        "        if first_decay_steps <= 0:\n"
        "            raise ValueError('first sqrt decay needs at least two update indices')\n"
        "        progress = (step - warmup_steps) / first_decay_steps\n"
        "        return floor_eta + (1.0 - floor_eta) * (1.0 - math.sqrt(progress))\n"
        "    second_decay_start = restart_step + hold_steps\n"
        "    if step < second_decay_start:\n"
        "        return 1.0\n"
        "    if step <= decay_end_step:\n"
        "        progress = (step - second_decay_start) / (decay_end_step - second_decay_start)\n"
        "        return floor_eta + (1.0 - floor_eta) * (1.0 - math.sqrt(progress))\n"
        "    return floor_eta\n"
        "\n"
        "def set_hparams(step):\n",
        "hold-schedule-function",
    )
    source = _replace_once(
        source,
        "        else:\n"
        "            raise ValueError(f\"unknown TRACK3_MUONH_SCHEDULE={schedule!r}\")\n",
        "        elif schedule == 'two_cycle_sqrt_hold':\n"
        "            matrix_eta = _two_cycle_sqrt_hold_eta(\n"
        "                step,\n"
        "                int(os.environ.get('TRACK3_MUONH_WARMUP_STEPS', '200')),\n"
        "                int(os.environ.get('TRACK3_MUONH_CYCLE2_START', '1000')),\n"
        "                int(os.environ.get('TRACK3_MUONH_HOLD_STEPS', '100')),\n"
        "                int(os.environ.get('TRACK3_MUONH_ZERO_STEP', '3200')),\n"
        "                float(os.environ.get('TRACK3_MUONH_FLOOR_LR', '1e-5')),\n"
        "                float(os.environ.get('TRACK3_MUONH_LR', '0.03')),\n"
        "            )\n"
        "        else:\n"
        "            raise ValueError(f\"unknown TRACK3_MUONH_SCHEDULE={schedule!r}\")\n",
        "hold-schedule-branch",
    )
    source = _replace_once(
        source,
        "    \"muonh_cycle2_start\": int(os.environ.get(\"TRACK3_MUONH_CYCLE2_START\", \"1500\")),\n",
        "    \"muonh_cycle2_start\": int(os.environ.get(\"TRACK3_MUONH_CYCLE2_START\", \"1500\")),\n"
        "    \"muonh_hold_steps\": int(os.environ.get(\"TRACK3_MUONH_HOLD_STEPS\", \"0\")),\n"
        "    \"muonh_floor_lr\": float(os.environ.get(\"TRACK3_MUONH_FLOOR_LR\", \"1e-5\")),\n",
        "hold-checkpoint-config",
    )
    return source


def main() -> None:
    effective_source = build_effective_source()
    compiled = compile(effective_source, str(BASE_TRAINER), "exec")
    if os.environ.get("TRACK3_TRANSFORM_ONLY", "0") == "1":
        print("multi-GPU transformed trainer compiled successfully")
        return
    namespace = {
        "__name__": "__main__",
        "__file__": str(BASE_TRAINER),
        "_EFFECTIVE_SOURCE": effective_source,
    }
    exec(compiled, namespace)


if __name__ == "__main__":
    main()
