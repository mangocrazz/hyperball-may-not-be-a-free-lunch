"""Add an endpoint-exact warmup then quadratic-decay MuonH schedule."""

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
    return '''def _warmup_quadratic_zero_eta(step, warmup_steps, decay_end_step):
    """Warm up for ``warmup_steps`` updates, then decay as (1-q)**2."""
    if not 1 <= warmup_steps < decay_end_step:
        raise ValueError(
            f"invalid quadratic boundaries: warmup_steps={warmup_steps}, "
            f"decay_end_step={decay_end_step}"
        )
    if step < 0:
        raise ValueError(f"schedule step must be nonnegative, got {step}")
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    if step <= decay_end_step:
        decay_origin = warmup_steps - 1
        q = (step - decay_origin) / (decay_end_step - decay_origin)
        return (1.0 - q) ** 2
    return 0.0


'''


def load_schedule_functions() -> dict[str, object]:
    namespace: dict[str, object] = {"math": math}
    exec(compile(schedule_source(), "<quadratic-muonh-schedule>", "exec"), namespace)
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
        "        elif schedule == \"warmup_quadratic_zero\":\n"
        "            matrix_eta = _warmup_quadratic_zero_eta(\n"
        "                step,\n"
        "                int(os.environ.get(\"TRACK3_MUONH_WARMUP_STEPS\", \"200\")),\n"
        "                int(os.environ.get(\"TRACK3_MUONH_ZERO_STEP\", \"3200\")),\n"
        "            )\n"
        "        else:\n"
        "            raise ValueError(f\"unknown TRACK3_MUONH_SCHEDULE={schedule!r}\")\n",
        "quadratic-schedule-branch",
    )
    source = _replace_once(
        source,
        "    \"muonh_zero_step\": int(os.environ.get(\"TRACK3_MUONH_ZERO_STEP\", \"3200\")),\n",
        "    \"muonh_zero_step\": int(os.environ.get(\"TRACK3_MUONH_ZERO_STEP\", \"3200\")),\n"
        "    \"muonh_decay_power\": float(os.environ.get(\"TRACK3_MUONH_DECAY_POWER\", \"2\")),\n",
        "quadratic-checkpoint-config",
    )
    return source


def main() -> None:
    effective_source = build_effective_source()
    compiled = compile(effective_source, str(BASE_TRAINER), "exec")
    if os.environ.get("TRACK3_TRANSFORM_ONLY", "0") == "1":
        print("quadratic MuonH trainer transformed and compiled successfully")
        return
    namespace = {
        "__name__": "__main__",
        "__file__": str(BASE_TRAINER),
        "_EFFECTIVE_SOURCE": effective_source,
    }
    exec(compiled, namespace)


if __name__ == "__main__":
    main()
