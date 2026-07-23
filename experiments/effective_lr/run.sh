#!/usr/bin/env bash
set -euo pipefail

PROTOCOL="${1:?usage: run.sh constant|power12|linear muonwd|muonh}"
ARM="${2:?usage: run.sh constant|power12|linear muonwd|muonh}"
case "${PROTOCOL}" in
  constant|power12|linear) ;;
  *) echo "unknown protocol: ${PROTOCOL}" >&2; exit 2 ;;
esac
case "${ARM}" in
  muonwd|muonh) ;;
  *) echo "unknown arm: ${ARM}" >&2; exit 2 ;;
esac

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
OUTPUT_ROOT="${OUTPUT_ROOT:-${ROOT}/outputs/effective_lr/${PROTOCOL}}"

export TRACK3_SEED="${TRACK3_SEED:-0}"
export TRACK3_TRAIN_STEPS_OVERRIDE="${TRACK3_TRAIN_STEPS_OVERRIDE:-3040}"
export TRACK3_STOP_AFTER="${TRACK3_STOP_AFTER:-${TRACK3_TRAIN_STEPS_OVERRIDE}}"
export TRACK3_FINAL_SCHEDULE_STEPS="${TRACK3_FINAL_SCHEDULE_STEPS:-3105}"
export TRACK3_FINAL_LR_POWER="${TRACK3_FINAL_LR_POWER:-1.2}"
export TRACK3_ADAM_EMBED_POWER_C="${TRACK3_ADAM_EMBED_POWER_C:-4.976805410800738e-05}"
export TRACK3_ADAM_PROJ_POWER_C="${TRACK3_ADAM_PROJ_POWER_C:-5.184172302917436e-07}"
export TRACK3_ADAM_OTHER_POWER_C="${TRACK3_ADAM_OTHER_POWER_C:-1.6589351369335795e-06}"
export TRACK3_MUON_POWER_C="${TRACK3_MUON_POWER_C:-3.3169534699576625e-06}"
export TRACK3_SHARED_NONZERO_INIT=1
export TRACK3_RESUME="${TRACK3_RESUME:-auto}"
export TRACK3_MUON_MOMENTUM=0.95
export TRACK3_MUONH_MOMENTUM=0.95
export TRACK3_MUONH_REFERENCE_COMMIT=cc7b00acdb4206225f9786bd28fe959ec875f7ab
export TRACK3_AUX_EMBED_LR=0.910
export TRACK3_AUX_HEAD_LR=0.0064
export TRACK3_AUX_SCALAR_LR=0.0195
export TRACK3_AUX_WEIGHT_DECAY=0.001
export CENTERED_LOGIT_REG_WEIGHT=0
export TB_SCALE_INV_INTERVAL=0
export TB_LOG_OPTIMIZER_COSINE=1
export TB_FLUSH_INTERVAL=1

case "${ARM}" in
  muonwd)
    export TRACK3_OPTIMIZER=muon
    export TRACK3_MUON_MATRIX_WEIGHT_DECAY=0.0125
    ;;
  muonh)
    export TRACK3_OPTIMIZER=muonh
    export TRACK3_MUON_MATRIX_WEIGHT_DECAY=0
    ;;
esac

case "${PROTOCOL}" in
  constant)
    export TRACK3_LR_SCHEDULE=constant_matrix
    export TRACK3_MUON_LR=0.025
    export TRACK3_MUONH_LR=0.025
    export TRACK3_SKIP_VALIDATION=1
    export TB_MINIMAL_EFFLR_ONLY=1
    export TB_DECOMPOSITION_ONLY=0
    ;;
  power12)
    export TRACK3_LR_SCHEDULE=power
    export TRACK3_MUON_LR=0.025
    export TRACK3_MUONH_LR=0.025
    export TRACK3_SKIP_VALIDATION=0
    export TB_MINIMAL_EFFLR_ONLY=0
    export TB_DECOMPOSITION_ONLY=0
    ;;
  linear)
    export TRACK3_LR_SCHEDULE=linear_matrix
    export TRACK3_LINEAR_MATRIX_LR=0.18
    export TRACK3_MUON_LR=0.18
    export TRACK3_MUONH_LR=0.18
    export TRACK3_SKIP_VALIDATION=1
    export TB_MINIMAL_EFFLR_ONLY=0
    export TB_DECOMPOSITION_ONLY=1
    ;;
esac

export TB_DIAG_INTERVAL="${TB_DIAG_INTERVAL:-1}"
export TB_LOG_ROOT="${TB_LOG_ROOT:-${OUTPUT_ROOT}/tensorboard}"
export TB_RUN_NAME="${TB_RUN_NAME:-${ARM}-seed${TRACK3_SEED}-steps${TRACK3_STOP_AFTER}}"
export TB_OPTIMIZER_LABEL="${ARM}"
export TB_SOURCE_SCRIPT="${SCRIPT_DIR}/train.py"
export CHECKPOINT_INTERVAL="${CHECKPOINT_INTERVAL:-250}"
export CHECKPOINT_DIR="${CHECKPOINT_DIR:-${OUTPUT_ROOT}/checkpoints/${ARM}-seed${TRACK3_SEED}}"
export PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH:-}"

GPUS_PER_NODE="${GPUS_PER_NODE:-8}"
NNODES="${PET_NNODES:-${NNODES:-2}}"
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

echo "[effective-lr] protocol=${PROTOCOL} arm=${ARM} seed=${TRACK3_SEED} steps=${TRACK3_STOP_AFTER}"
echo "[effective-lr] topology=${NNODES}x${GPUS_PER_NODE} tensorboard=${TB_LOG_ROOT}/${TB_RUN_NAME}"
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
