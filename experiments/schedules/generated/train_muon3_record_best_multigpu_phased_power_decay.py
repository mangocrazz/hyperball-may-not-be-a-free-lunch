"""Execute the multi-GPU trainer with a configurable first phase and power decay."""

from __future__ import annotations

import os
from pathlib import Path

import train_muon3_record_best_multigpu as multigpu


BASE_TRAINER = Path(__file__).with_name("train_muon3_record_best.py")


def _replace_once(source: str, old: str, new: str, label: str) -> str:
    count = source.count(old)
    if count != 1:
        raise RuntimeError(f"expected one {label} anchor in effective trainer, found {count}")
    return source.replace(old, new, 1)


def build_effective_source() -> str:
    source = multigpu.build_effective_source()
    source = _replace_once(
        source,
        "def set_hparams(step):\n",
        "def _phased_power_decay_eta(step, first_phase_steps, hold_steps, decay_end_step, floor_lr, peak_lr, power, first_phase):\n"
        "    decay_origin = first_phase_steps + hold_steps - 1\n"
        "    if first_phase_steps < 2 or decay_origin >= decay_end_step:\n"
        "        raise ValueError(\n"
        "            f'invalid phased-power boundaries: first_phase_steps={first_phase_steps}, '\n"
        "            f'hold_steps={hold_steps}, decay_end_step={decay_end_step}'\n"
        "        )\n"
        "    if hold_steps < 0:\n"
        "        raise ValueError(f'invalid hold_steps={hold_steps}')\n"
        "    if not 0.0 < floor_lr < peak_lr:\n"
        "        raise ValueError(f'invalid floor_lr={floor_lr} for peak_lr={peak_lr}')\n"
        "    if power <= 0.0:\n"
        "        raise ValueError(f'invalid decay power={power}')\n"
        "    if first_phase not in ('warmup', 'hold_max'):\n"
        "        raise ValueError(f'invalid first_phase={first_phase!r}')\n"
        "    if step < 0:\n"
        "        raise ValueError(f'schedule step must be nonnegative, got {step}')\n"
        "    if step < first_phase_steps:\n"
        "        if first_phase == 'warmup':\n"
        "            progress = step / (first_phase_steps - 1)\n"
        "            lr = floor_lr + (peak_lr - floor_lr) * progress\n"
        "            return lr / peak_lr\n"
        "        return 1.0\n"
        "    if step <= decay_origin:\n"
        "        return 1.0\n"
        "    if step <= decay_end_step:\n"
        "        progress = (step - decay_origin) / (decay_end_step - decay_origin)\n"
        "        lr = floor_lr + (peak_lr - floor_lr) * (1.0 - progress ** power)\n"
        "        return lr / peak_lr\n"
        "    return floor_lr / peak_lr\n"
        "\n"
        "def set_hparams(step):\n",
        "phased-power-decay-function",
    )
    source = _replace_once(
        source,
        "        else:\n"
        "            raise ValueError(f\"unknown TRACK3_MUONH_SCHEDULE={schedule!r}\")\n",
        "        elif schedule == 'phased_power_decay':\n"
        "            matrix_eta = _phased_power_decay_eta(\n"
        "                step,\n"
        "                int(os.environ.get('TRACK3_MUONH_WARMUP_STEPS', '100')),\n"
        "                int(os.environ.get('TRACK3_MUONH_HOLD_STEPS', '0')),\n"
        "                int(os.environ.get('TRACK3_MUONH_ZERO_STEP', '3200')),\n"
        "                float(os.environ.get('TRACK3_MUONH_FLOOR_LR', '1e-5')),\n"
        "                float(os.environ.get('TRACK3_MUONH_LR', '0.03')),\n"
        "                float(os.environ.get('TRACK3_MUONH_DECAY_POWER', '0.5')),\n"
        "                os.environ.get('TRACK3_MUONH_FIRST_PHASE', 'warmup'),\n"
        "            )\n"
        "        else:\n"
        "            raise ValueError(f\"unknown TRACK3_MUONH_SCHEDULE={schedule!r}\")\n",
        "phased-power-decay-branch",
    )
    source = _replace_once(
        source,
        "    \"muonh_floor_lr\": float(os.environ.get(\"TRACK3_MUONH_FLOOR_LR\", \"1e-5\")),\n",
        "    \"muonh_floor_lr\": float(os.environ.get(\"TRACK3_MUONH_FLOOR_LR\", \"1e-5\")),\n"
        "    \"muonh_decay_power\": float(os.environ.get(\"TRACK3_MUONH_DECAY_POWER\", \"0.5\")),\n"
        "    \"muonh_first_phase\": os.environ.get(\"TRACK3_MUONH_FIRST_PHASE\", \"warmup\"),\n",
        "phased-power-decay-checkpoint-config",
    )
    return source


def main() -> None:
    effective_source = build_effective_source()
    compiled = compile(effective_source, str(BASE_TRAINER), "exec")
    if os.environ.get("TRACK3_TRANSFORM_ONLY", "0") == "1":
        print("phased-power-decay multi-GPU transformed trainer compiled successfully")
        return
    namespace = {
        "__name__": "__main__",
        "__file__": str(BASE_TRAINER),
        "_EFFECTIVE_SOURCE": effective_source,
    }
    exec(compiled, namespace)


if __name__ == "__main__":
    main()
