"""Add the endpoint-exact warmup/super-exponential/linear MuonH schedule."""

from __future__ import annotations

import math
import os
from pathlib import Path


BASE_TRAINER = (
    Path(__file__).resolve().parent
    / "generated"
    / "train_muon3_record_best.py"
)


def _replace_once(source: str, old: str, new: str, label: str) -> str:
    count = source.count(old)
    if count != 1:
        raise RuntimeError(f"expected one {label} anchor in {BASE_TRAINER}, found {count}")
    return source.replace(old, new, 1)


def schedule_source() -> str:
    return '''def _warmup_superexp_linear_eta(
    step,
    base_lr,
    peak_lr,
    warmup_steps,
    switch_step,
    schedule_end_step,
    poly_power,
    switch_scale,
):
    """Return LR/base_lr for a continuous three-stage MuonH schedule.

    Stage 1 linearly interpolates base_lr -> peak_lr. Stage 2 uses a
    power-warped exponential and exactly reaches base_lr*switch_scale. Stage 3
    linearly reaches zero. Updates after schedule_end_step remain at zero.
    """
    if base_lr <= 0.0 or peak_lr < base_lr:
        raise ValueError(f"invalid LR bounds: base_lr={base_lr}, peak_lr={peak_lr}")
    if not 0 < warmup_steps < switch_step < schedule_end_step:
        raise ValueError(
            "invalid schedule boundaries: "
            f"warmup_steps={warmup_steps}, switch_step={switch_step}, "
            f"schedule_end_step={schedule_end_step}"
        )
    if poly_power <= 0.0:
        raise ValueError(f"poly_power must be positive, got {poly_power}")
    if not 0.0 < switch_scale < 1.0:
        raise ValueError(f"switch_scale must lie in (0, 1), got {switch_scale}")
    if step < 0:
        raise ValueError(f"schedule step must be nonnegative, got {step}")

    switch_lr = base_lr * switch_scale
    if step <= warmup_steps:
        q = step / warmup_steps
        lr = base_lr + (peak_lr - base_lr) * q
    elif step <= switch_step:
        q = (step - warmup_steps) / (switch_step - warmup_steps)
        lr = peak_lr * (switch_lr / peak_lr) ** (q ** poly_power)
    elif step <= schedule_end_step:
        q = (step - switch_step) / (schedule_end_step - switch_step)
        lr = switch_lr * (1.0 - q)
    else:
        lr = 0.0
    return lr / base_lr


'''


def load_schedule_functions() -> dict[str, object]:
    namespace: dict[str, object] = {"math": math}
    exec(compile(schedule_source(), "<superexp-muonh-schedule>", "exec"), namespace)
    return namespace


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
        "def set_hparams(step):\n",
        schedule_source() + "def set_hparams(step):\n",
        "schedule-functions",
    )
    source = _replace_once(
        source,
        "        else:\n"
        "            raise ValueError(f\"unknown TRACK3_MUONH_SCHEDULE={schedule!r}\")\n",
        "        elif schedule == \"warmup_superexp_linear\":\n"
        "            matrix_eta = _warmup_superexp_linear_eta(\n"
        "                step,\n"
        "                float(os.environ.get(\"TRACK3_MUONH_BASE_LR\", \"0.018\")),\n"
        "                float(os.environ.get(\"TRACK3_MUONH_PEAK_LR\", \"0.03\")),\n"
        "                int(os.environ.get(\"TRACK3_MUONH_WARMUP_STEPS\", \"1000\")),\n"
        "                int(os.environ.get(\"TRACK3_MUONH_SWITCH_STEP\", \"2000\")),\n"
        "                int(os.environ.get(\"TRACK3_MUONH_SCHEDULE_END_STEP\", \"3000\")),\n"
        "                float(os.environ.get(\"TRACK3_MUONH_POLY_POWER\", \"2\")),\n"
        "                float(os.environ.get(\"TRACK3_MUONH_SWITCH_SCALE\", \"0.1\")),\n"
        "            )\n"
        "        else:\n"
        "            raise ValueError(f\"unknown TRACK3_MUONH_SCHEDULE={schedule!r}\")\n",
        "superexp-schedule-branch",
    )
    source = _replace_once(
        source,
        "    \"muonh_zero_step\": int(os.environ.get(\"TRACK3_MUONH_ZERO_STEP\", \"3200\")),\n",
        "    \"muonh_zero_step\": int(os.environ.get(\"TRACK3_MUONH_ZERO_STEP\", \"3200\")),\n"
        "    \"muonh_base_lr\": float(os.environ.get(\"TRACK3_MUONH_BASE_LR\", \"0.018\")),\n"
        "    \"muonh_peak_lr\": float(os.environ.get(\"TRACK3_MUONH_PEAK_LR\", \"0.03\")),\n"
        "    \"muonh_switch_step\": int(os.environ.get(\"TRACK3_MUONH_SWITCH_STEP\", \"2000\")),\n"
        "    \"muonh_schedule_end_step\": int(os.environ.get(\"TRACK3_MUONH_SCHEDULE_END_STEP\", \"3000\")),\n"
        "    \"muonh_poly_power\": float(os.environ.get(\"TRACK3_MUONH_POLY_POWER\", \"2\")),\n"
        "    \"muonh_switch_scale\": float(os.environ.get(\"TRACK3_MUONH_SWITCH_SCALE\", \"0.1\")),\n",
        "superexp-checkpoint-config",
    )
    return source


def main() -> None:
    effective_source = build_effective_source()
    compiled = compile(effective_source, str(BASE_TRAINER), "exec")
    if os.environ.get("TRACK3_TRANSFORM_ONLY", "0") == "1":
        print("super-exponential MuonH trainer transformed and compiled successfully")
        return
    namespace = {
        "__name__": "__main__",
        "__file__": str(BASE_TRAINER),
        "_EFFECTIVE_SOURCE": effective_source,
    }
    exec(compiled, namespace)


if __name__ == "__main__":
    main()
