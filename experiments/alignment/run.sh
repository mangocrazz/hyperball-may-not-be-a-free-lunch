#!/usr/bin/env bash
set -euo pipefail

MODE="${1:?usage: run.sh reference_muonwd|reference_muonh|muonh_matches_muonwd|muonwd_matches_muonh}"
case "${MODE}" in
  reference_muonwd|reference_muonh|muonh_matches_muonwd|muonwd_matches_muonh) ;;
  *) echo "unknown alignment mode: ${MODE}" >&2; exit 2 ;;
esac

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
STEPS="${ALIGNMENT_TRAIN_STEPS:-3250}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${ROOT}/outputs/alignment/steps${STEPS}}"

export ALIGNMENT_MODE="${MODE}"
export ALIGNMENT_TRAIN_STEPS="${STEPS}"
export ALIGNMENT_STOP_AFTER="${ALIGNMENT_STOP_AFTER:-${STEPS}}"
export ALIGNMENT_INIT_PROFILE=shared_nonzero
export ALIGNMENT_MUONWD_LR="${ALIGNMENT_MUONWD_LR:-0.025}"
export ALIGNMENT_MUONWD_WEIGHT_DECAY="${ALIGNMENT_MUONWD_WEIGHT_DECAY:-0.05}"
export ALIGNMENT_MUONWD_COOLDOWN_FRAC="${ALIGNMENT_MUONWD_COOLDOWN_FRAC:-0.7}"
export ALIGNMENT_MUONH_LR="${ALIGNMENT_MUONH_LR:-0.018}"
export ALIGNMENT_MUONH_COOLDOWN_FRAC="${ALIGNMENT_MUONH_COOLDOWN_FRAC:-1.0}"
export ALIGNMENT_MATRIX_MOMENTUM="${ALIGNMENT_MATRIX_MOMENTUM:-0.95}"
export ALIGNMENT_QUANTIZATION_AWARE="${ALIGNMENT_QUANTIZATION_AWARE:-0}"
export ALIGNMENT_REFINEMENT_ITERATIONS="${ALIGNMENT_REFINEMENT_ITERATIONS:-12}"
export ALIGNMENT_AUX_EMBED_LR="${ALIGNMENT_AUX_EMBED_LR:-0.910}"
export ALIGNMENT_AUX_HEAD_LR="${ALIGNMENT_AUX_HEAD_LR:-0.0064}"
export ALIGNMENT_AUX_SCALAR_LR="${ALIGNMENT_AUX_SCALAR_LR:-0.0195}"
export ALIGNMENT_AUX_WEIGHT_DECAY="${ALIGNMENT_AUX_WEIGHT_DECAY:-0.001}"
export ALIGNMENT_AUX_COOLDOWN_FRAC="${ALIGNMENT_AUX_COOLDOWN_FRAC:-0.85}"
export ALIGNMENT_ADAM_BETA1="${ALIGNMENT_ADAM_BETA1:-0.8}"
export ALIGNMENT_ADAM_BETA2="${ALIGNMENT_ADAM_BETA2:-0.95}"
export ALIGNMENT_ADAM_EPS="${ALIGNMENT_ADAM_EPS:-1e-10}"

TARGET_ROOT="${ALIGNMENT_TARGET_ROOT:-${SCRIPT_DIR}/targets/steps${STEPS}}"
case "${MODE}" in
  muonh_matches_muonwd)
    export ALIGNMENT_TARGET_FILE="${ALIGNMENT_TARGET_FILE:-${TARGET_ROOT}/reference_muonwd.json}"
    ;;
  muonwd_matches_muonh)
    export ALIGNMENT_TARGET_FILE="${ALIGNMENT_TARGET_FILE:-${TARGET_ROOT}/reference_muonh.json}"
    ;;
  *)
    unset ALIGNMENT_TARGET_FILE || true
    ;;
esac

export TRACK3_SEED="${TRACK3_SEED:-0}"
RUN_SUFFIX="${ALIGNMENT_RUN_SUFFIX:+-${ALIGNMENT_RUN_SUFFIX}}"
export TRACK3_RESUME="${TRACK3_RESUME:-auto}"
export CENTERED_LOGIT_REG_WEIGHT=0
export TB_DIAG_INTERVAL=1
export TB_FLUSH_INTERVAL=1
export TB_LOG_OPTIMIZER_COSINE=1
export TB_SCALE_INV_INTERVAL=0
export TB_LOG_ROOT="${TB_LOG_ROOT:-${OUTPUT_ROOT}/tensorboard}"
export TB_RUN_NAME="${TB_RUN_NAME:-${MODE}-seed${TRACK3_SEED}-steps${ALIGNMENT_STOP_AFTER}${RUN_SUFFIX}}"
export TB_OPTIMIZER_LABEL="${MODE}"
export CHECKPOINT_INTERVAL="${CHECKPOINT_INTERVAL:-250}"
export CHECKPOINT_DIR="${CHECKPOINT_DIR:-${OUTPUT_ROOT}/checkpoints/${MODE}-seed${TRACK3_SEED}${RUN_SUFFIX}}"
export TB_SOURCE_SCRIPT="${SCRIPT_DIR}/train.py"
export PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH:-}"

GPUS_PER_NODE="${GPUS_PER_NODE:-8}"
NNODES="${PET_NNODES:-${NNODES:-1}}"
NODE_RANK="${PET_NODE_RANK:-${NODE_RANK:-0}}"
MASTER_ADDR="${PET_MASTER_ADDR:-${MASTER_ADDR:-127.0.0.1}}"
MASTER_PORT="${PET_MASTER_PORT:-${MASTER_PORT:-6000}}"
DISTRIBUTED_ARGS=(
  --nproc_per_node "${GPUS_PER_NODE}"
  --nnodes "${NNODES}"
  --node_rank "${NODE_RANK}"
  --master_addr "${MASTER_ADDR}"
  --master_port "${MASTER_PORT}"
)

echo "[alignment] mode=${MODE} steps=${ALIGNMENT_STOP_AFTER}/${STEPS} seed=${TRACK3_SEED}"
echo "[alignment] target=${ALIGNMENT_TARGET_FILE:-none} qaware=${ALIGNMENT_QUANTIZATION_AWARE} refinements=${ALIGNMENT_REFINEMENT_ITERATIONS}"
echo "[alignment] topology=${NNODES}x${GPUS_PER_NODE} tensorboard=${TB_LOG_ROOT}/${TB_RUN_NAME}"
if [[ "${REPRO_DRY_RUN:-0}" == "1" ]]; then
  printf '[launch] torchrun'
  printf ' %q' "${DISTRIBUTED_ARGS[@]}" "${SCRIPT_DIR}/train.py"
  printf '\n'
  exit 0
fi

cd "${ROOT}"
if ! compgen -G "data/fineweb10B/fineweb_train_*.bin" >/dev/null; then
  echo "FineWeb10B shards are missing; run: python data/cached_fineweb10B.py 103" >&2
  exit 1
fi
exec torchrun "${DISTRIBUTED_ARGS[@]}" "${SCRIPT_DIR}/train.py"
