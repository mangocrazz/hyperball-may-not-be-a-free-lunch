#!/usr/bin/env bash
set -euo pipefail

MODE="${1:?usage: run.sh record_muonwd|record_muonh|muonh_z|muonh_ours|official_muon|official_muonh|quadratic|superexp}"
case "${MODE}" in
  record_muonwd|record_muonh|muonh_z|muonh_ours|official_muon|official_muonh|quadratic|superexp) ;;
  *) echo "unknown schedule mode: ${MODE}" >&2; exit 2 ;;
esac

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
OUTPUT_ROOT="${OUTPUT_ROOT:-${ROOT}/outputs/schedules/${MODE}}"

export TRACK3_TRAIN_STEPS_OVERRIDE=3250
export TRACK3_STOP_AFTER=3250
export TRACK3_RESUME="${TRACK3_RESUME:-auto}"
export CHECKPOINT_INTERVAL="${CHECKPOINT_INTERVAL:-250}"
export TRACK3_MUON_MOMENTUM=0.95
export TRACK3_MUONH_MOMENTUM=0.95
export TRACK3_ADAM_BETA1=0.8
export TRACK3_ADAM_BETA2=0.95
export TRACK3_ADAM_EPS=1e-10
export CENTERED_LOGIT_REG_WEIGHT=0
export TB_DIAG_INTERVAL="${TB_DIAG_INTERVAL:-1}"
export TB_FLUSH_INTERVAL="${TB_FLUSH_INTERVAL:-1}"
export TB_LOG_OPTIMIZER_COSINE=1
export TB_SCALE_INV_INTERVAL=0
export TRACK3_LOSS_LR_ONLY=0
export TRACK3_VAL_INTERVAL=125
export TRACK3_SHARED_NONZERO_INIT=0
TRAINER="${SCRIPT_DIR}/generated/train_muon3_record_best.py"
DEFAULT_NNODES=1

case "${MODE}" in
  record_muonwd)
    export TRACK3_SEED=0
    export TRACK3_OPTIMIZER=muon
    export TRACK3_INIT_PROFILE=muon_tuned_baseline
    export TRACK3_MUON_LR=0.025
    export TRACK3_MUON_MATRIX_WEIGHT_DECAY=0.05
    export TRACK3_AUX_EMBED_LR=0.7
    export TRACK3_AUX_HEAD_LR=0.004
    export TRACK3_AUX_SCALAR_LR=0.015
    export TRACK3_AUX_WEIGHT_DECAY=0.001
    export TRACK3_AUX_COOLDOWN_FRAC=0.7
    export TRACK3_COOLDOWN_FRAC=0.7
    ;;
  record_muonh)
    export TRACK3_SEED=0
    export TRACK3_OPTIMIZER=muonh
    export TRACK3_INIT_PROFILE=muonh_tuned_aux
    export TRACK3_SHARED_NONZERO_INIT=1
    export TRACK3_MUON_MATRIX_WEIGHT_DECAY=0
    export TRACK3_MUONH_LR=0.018
    export TRACK3_MUONH_SCHEDULE=linear
    export TRACK3_MUONH_MATRIX_COOLDOWN_FRAC=1.0
    export TRACK3_AUX_EMBED_LR=0.910
    export TRACK3_AUX_HEAD_LR=0.0064
    export TRACK3_AUX_SCALAR_LR=0.0195
    export TRACK3_AUX_WEIGHT_DECAY=0.001
    export TRACK3_AUX_COOLDOWN_FRAC=0.85
    ;;
  muonh_z)
    export TRACK3_SEED=1
    export TRACK3_OPTIMIZER=muonh
    export TRACK3_INIT_PROFILE=muonh_tuned_aux
    export TRACK3_SHARED_NONZERO_INIT=1
    export TRACK3_MUON_MATRIX_WEIGHT_DECAY=0
    export TRACK3_MUONH_LR=0.03
    export TRACK3_MUONH_SCHEDULE=power_decay
    export TRACK3_MUONH_WARMUP_STEPS=100
    export TRACK3_MUONH_ZERO_STEP=3200
    export TRACK3_MUONH_FLOOR_LR=1e-5
    export TRACK3_MUONH_DECAY_POWER=0.5
    export TRACK3_AUX_EMBED_LR=0.910
    export TRACK3_AUX_HEAD_LR=0.0064
    export TRACK3_AUX_SCALAR_LR=0.0195
    export TRACK3_AUX_WEIGHT_DECAY=0.001
    export TRACK3_AUX_COOLDOWN_FRAC=0.85
    export TRACK3_VAL_INTERVAL=25
    export TRACK3_LOSS_LR_ONLY=1
    export TRACK3_EXPECTED_WORLD_SIZE=16
    TRAINER="${SCRIPT_DIR}/generated/train_muon3_record_best_multigpu_power_decay.py"
    DEFAULT_NNODES=2
    ;;
  muonh_ours)
    export TRACK3_SEED=1
    export TRACK3_OPTIMIZER=muonh
    export TRACK3_INIT_PROFILE=muonh_tuned_aux
    export TRACK3_SHARED_NONZERO_INIT=1
    export TRACK3_MUON_MATRIX_WEIGHT_DECAY=0
    export TRACK3_MUONH_LR=0.03
    export TRACK3_MUONH_SCHEDULE=phased_power_decay
    export TRACK3_MUONH_FIRST_PHASE=warmup
    export TRACK3_MUONH_WARMUP_STEPS=100
    export TRACK3_MUONH_HOLD_STEPS=100
    export TRACK3_MUONH_ZERO_STEP=3200
    export TRACK3_MUONH_FLOOR_LR=1e-5
    export TRACK3_MUONH_DECAY_POWER=0.4
    export TRACK3_AUX_EMBED_LR=0.910
    export TRACK3_AUX_HEAD_LR=0.0064
    export TRACK3_AUX_SCALAR_LR=0.0195
    export TRACK3_AUX_WEIGHT_DECAY=0.001
    export TRACK3_AUX_COOLDOWN_FRAC=0.85
    export TRACK3_VAL_INTERVAL=25
    export TRACK3_LOSS_LR_ONLY=1
    export TRACK3_EXPECTED_WORLD_SIZE=16
    TRAINER="${SCRIPT_DIR}/generated/train_muon3_record_best_multigpu_phased_power_decay.py"
    DEFAULT_NNODES=2
    ;;
  official_muon)
    export TRACK3_SEED=0
    export TRACK3_OPTIMIZER=muon
    export TRACK3_INIT_PROFILE=muon_tuned_baseline
    export TRACK3_MUON_LR=0.035
    export TRACK3_MUON_MATRIX_WEIGHT_DECAY=0.025
    export TRACK3_AUX_EMBED_LR=0.3
    export TRACK3_AUX_HEAD_LR=0.003125
    export TRACK3_AUX_SCALAR_LR=0.01
    export TRACK3_AUX_WEIGHT_DECAY=0
    export TRACK3_AUX_COOLDOWN_FRAC=0.7
    export TRACK3_COOLDOWN_FRAC=0.7
    ;;
  official_muonh)
    export TRACK3_SEED=0
    export TRACK3_OPTIMIZER=muonh
    export TRACK3_INIT_PROFILE=muonh_tuned_aux
    export TRACK3_SHARED_NONZERO_INIT=1
    export TRACK3_MUON_MATRIX_WEIGHT_DECAY=0
    export TRACK3_MUONH_LR=0.018
    export TRACK3_MUONH_SCHEDULE=linear
    export TRACK3_MUONH_MATRIX_COOLDOWN_FRAC=1.0
    export TRACK3_AUX_EMBED_LR=0.3
    export TRACK3_AUX_HEAD_LR=0.003125
    export TRACK3_AUX_SCALAR_LR=0.01
    export TRACK3_AUX_WEIGHT_DECAY=0
    export TRACK3_AUX_COOLDOWN_FRAC=0.4
    ;;
  quadratic)
    export TRACK3_SEED=0
    export TRACK3_OPTIMIZER=muonh
    export TRACK3_INIT_PROFILE=muonh_tuned_aux
    export TRACK3_SHARED_NONZERO_INIT=1
    export TRACK3_MUON_MATRIX_WEIGHT_DECAY=0
    export TRACK3_MUONH_LR=0.04
    export TRACK3_MUONH_SCHEDULE=warmup_quadratic_zero
    export TRACK3_MUONH_WARMUP_STEPS=200
    export TRACK3_MUONH_ZERO_STEP=3200
    export TRACK3_MUONH_DECAY_POWER=2
    export TRACK3_AUX_EMBED_LR=0.91
    export TRACK3_AUX_HEAD_LR=0.0064
    export TRACK3_AUX_SCALAR_LR=0.0195
    export TRACK3_AUX_WEIGHT_DECAY=0.001
    export TRACK3_AUX_COOLDOWN_FRAC=0.85
    TRAINER="${SCRIPT_DIR}/quadratic_schedule_trainer.py"
    ;;
  superexp)
    export TRACK3_SEED=0
    export TRACK3_OPTIMIZER=muonh
    export TRACK3_INIT_PROFILE=muonh_tuned_aux
    export TRACK3_SHARED_NONZERO_INIT=1
    export TRACK3_MUON_MATRIX_WEIGHT_DECAY=0
    export TRACK3_MUONH_LR=0.018
    export TRACK3_MUONH_SCHEDULE=warmup_superexp_linear
    export TRACK3_MUONH_BASE_LR=0.018
    export TRACK3_MUONH_PEAK_LR=0.03
    export TRACK3_MUONH_WARMUP_STEPS=1000
    export TRACK3_MUONH_SWITCH_STEP=2000
    export TRACK3_MUONH_SCHEDULE_END_STEP=3200
    export TRACK3_MUONH_ZERO_STEP=3200
    export TRACK3_MUONH_POLY_POWER=2
    export TRACK3_MUONH_SWITCH_SCALE=0.1
    export TRACK3_AUX_EMBED_LR=0.91
    export TRACK3_AUX_HEAD_LR=0.0064
    export TRACK3_AUX_SCALAR_LR=0.0195
    export TRACK3_AUX_WEIGHT_DECAY=0.001
    export TRACK3_AUX_COOLDOWN_FRAC=0.85
    TRAINER="${SCRIPT_DIR}/superexp_schedule_trainer.py"
    ;;
esac

export TB_LOG_ROOT="${TB_LOG_ROOT:-${OUTPUT_ROOT}/tensorboard}"
export TB_RUN_NAME="${TB_RUN_NAME:-${MODE}-seed${TRACK3_SEED}-steps3250}"
export TB_OPTIMIZER_LABEL="${MODE}"
export TB_SOURCE_SCRIPT="${TRAINER}"
export CHECKPOINT_DIR="${CHECKPOINT_DIR:-${OUTPUT_ROOT}/checkpoints}"
export PYTHONPATH="${SCRIPT_DIR}:${SCRIPT_DIR}/generated:${PYTHONPATH:-}"

GPUS_PER_NODE="${GPUS_PER_NODE:-8}"
NNODES="${PET_NNODES:-${NNODES:-${DEFAULT_NNODES}}}"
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

echo "[schedule] mode=${MODE} seed=${TRACK3_SEED} steps=${TRACK3_STOP_AFTER}"
echo "[schedule] topology=${NNODES}x${GPUS_PER_NODE} trainer=${TRAINER}"
echo "[schedule] tensorboard=${TB_LOG_ROOT}/${TB_RUN_NAME}"
if [[ "${REPRO_DRY_RUN:-0}" == "1" ]]; then
  printf '[launch] torchrun'
  printf ' %q' "${DISTRIBUTED_ARGS[@]}" "${TRAINER}"
  printf '\n'
  exit 0
fi

cd "${ROOT}"
if ! compgen -G "data/fineweb10B/fineweb_train_*.bin" >/dev/null; then
  echo "FineWeb10B shards are missing; run: python data/cached_fineweb10B.py 103" >&2
  exit 1
fi
exec torchrun "${DISTRIBUTED_ARGS[@]}" "${TRAINER}"
