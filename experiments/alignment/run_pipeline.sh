#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
STEPS="${ALIGNMENT_TRAIN_STEPS:-3250}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${ROOT}/outputs/alignment/steps${STEPS}}"
TARGET_ROOT="${OUTPUT_ROOT}/targets"
TB_ROOT="${OUTPUT_ROOT}/tensorboard"

export ALIGNMENT_TRAIN_STEPS="${STEPS}"
export ALIGNMENT_STOP_AFTER="${STEPS}"
export OUTPUT_ROOT

bash "${SCRIPT_DIR}/run.sh" reference_muonwd
bash "${SCRIPT_DIR}/run.sh" reference_muonh

python "${SCRIPT_DIR}/export_angle_targets.py" \
  --run-dir "${TB_ROOT}/reference_muonwd-seed0-steps${STEPS}" \
  --steps "${STEPS}" \
  --output "${TARGET_ROOT}/reference_muonwd.json" \
  --source-mode reference_muonwd
python "${SCRIPT_DIR}/export_angle_targets.py" \
  --run-dir "${TB_ROOT}/reference_muonh-seed0-steps${STEPS}" \
  --steps "${STEPS}" \
  --output "${TARGET_ROOT}/reference_muonh.json" \
  --source-mode reference_muonh

ALIGNMENT_TARGET_ROOT="${TARGET_ROOT}" \
ALIGNMENT_QUANTIZATION_AWARE=1 \
ALIGNMENT_REFINEMENT_ITERATIONS=20 \
ALIGNMENT_RUN_SUFFIX=qaware20 \
bash "${SCRIPT_DIR}/run.sh" muonh_matches_muonwd

ALIGNMENT_TARGET_ROOT="${TARGET_ROOT}" \
ALIGNMENT_QUANTIZATION_AWARE=0 \
ALIGNMENT_REFINEMENT_ITERATIONS=0 \
ALIGNMENT_RUN_SUFFIX=closedform \
bash "${SCRIPT_DIR}/run.sh" muonwd_matches_muonh

python "${SCRIPT_DIR}/summarize_alignment.py" \
  --run-dir "${TB_ROOT}/muonh_matches_muonwd-seed0-steps${STEPS}-qaware20" \
  --steps "${STEPS}" \
  --output "${OUTPUT_ROOT}/muonh_matches_muonwd_summary.json"
python "${SCRIPT_DIR}/summarize_alignment.py" \
  --run-dir "${TB_ROOT}/muonwd_matches_muonh-seed0-steps${STEPS}-closedform" \
  --steps "${STEPS}" \
  --output "${OUTPUT_ROOT}/muonwd_matches_muonh_summary.json"
