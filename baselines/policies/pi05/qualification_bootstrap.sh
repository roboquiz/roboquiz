#!/usr/bin/env bash
# Shared by qualification entrypoints; sourced after MODE is declared.
set -euo pipefail
QUAL_SOURCE=${QUAL_SOURCE:?}
ENV_DIR=${ENV_DIR:?}
AIHC_JOB_NAME=${AIHC_JOB_NAME:?}
[[ "$AIHC_JOB_NAME" =~ ^[A-Za-z0-9_.-]+$ ]] || exit 2
export PI05_NUMERICS_DIR=${PI05_NUMERICS_DIR:-$QUAL_RUNTIME/numerics/$AIHC_JOB_NAME/$MODE/node_$NODE}
if [[ "$MODE" == reload || "$MODE" == reload_comparison ]]; then
  export PI05_NUMERICS_MODE=replay
  export PI05_REPLAY_PROFILE=${PI05_REPLAY_PROFILE:-$QUAL_REFERENCE/numerical_profile.json}
fi
if [[ "${PI05_GPU_BOOTSTRAPPED:-0}" != 1 ]]; then
  exec bash "$QUAL_SOURCE/gpu_runtime.sh" bash "${BASH_SOURCE[1]}" "$@"
fi
LOG_DIR="$QUAL_OUT/job_logs/$AIHC_JOB_NAME/$MODE/node_$NODE"
mkdir -p "$(dirname "$LOG_DIR")"
mkdir "$LOG_DIR"
export PI05_LOGGING_ACTIVE=1
exec > >(tee "$LOG_DIR/entrypoint.log") 2>&1
trap 'status=$?; echo "$status" > "$LOG_DIR/exit_status.txt"' EXIT
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$QUAL_SOURCE/openpi/src:$QUAL_SOURCE/openpi/packages/openpi-client/src"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=disabled
TASK_CACHE="/tmp/pi05_qualification_${AIHC_JOB_NAME}_node_${NODE}"
mkdir -p "$TASK_CACHE/hf" "$TASK_CACHE/jax"
export HF_DATASETS_CACHE="$TASK_CACHE/hf"
export JAX_COMPILATION_CACHE_DIR="$TASK_CACHE/jax"
