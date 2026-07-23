#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

python -m compileall -q "${ROOT}/analysis" "${ROOT}/experiments"
bash -n "${ROOT}/experiments/effective_lr/run.sh"
bash -n "${ROOT}/experiments/alignment/run.sh"
bash -n "${ROOT}/experiments/alignment/run_pipeline.sh"
bash -n "${ROOT}/experiments/schedules/run.sh"
bash -n "${ROOT}/scripts/reproduce_figures.sh"

REPRO_DRY_RUN=1 bash "${ROOT}/experiments/effective_lr/run.sh" linear muonwd
REPRO_DRY_RUN=1 bash "${ROOT}/experiments/alignment/run.sh" muonh_matches_muonwd
REPRO_DRY_RUN=1 bash "${ROOT}/experiments/schedules/run.sh" muonh_ours

PYTHONPATH="${ROOT}/experiments/alignment" python "${ROOT}/experiments/alignment/test_alignment_math.py"
PYTHONPATH="${ROOT}/experiments/alignment" torchrun --standalone --nproc_per_node=2 \
  "${ROOT}/experiments/alignment/checkpoint_selftest.py"
TRACK3_TRANSFORM_ONLY=1 PYTHONPATH="${ROOT}/experiments/schedules:${ROOT}/experiments/schedules/generated" \
  python "${ROOT}/experiments/schedules/quadratic_schedule_trainer.py"
TRACK3_TRANSFORM_ONLY=1 PYTHONPATH="${ROOT}/experiments/schedules:${ROOT}/experiments/schedules/generated" \
  python "${ROOT}/experiments/schedules/superexp_schedule_trainer.py"
TRACK3_TRANSFORM_ONLY=1 PYTHONPATH="${ROOT}/experiments/schedules:${ROOT}/experiments/schedules/generated" \
  python "${ROOT}/experiments/schedules/generated/train_muon3_record_best_multigpu_power_decay.py"
TRACK3_TRANSFORM_ONLY=1 PYTHONPATH="${ROOT}/experiments/schedules:${ROOT}/experiments/schedules/generated" \
  python "${ROOT}/experiments/schedules/generated/train_muon3_record_best_multigpu_phased_power_decay.py"

echo "Smoke checks passed."
