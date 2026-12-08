#!/usr/bin/env bash
# Formal 2-node x8 training, separate from prior failed runs and debug outputs.
exec 2>&1
set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[[ $# == 0 ]] || { echo '[STOP] Configure this launcher through environment variables, not positional arguments'; exit 2; }
export FASTWAM_PYAV_LOGGING=disabled FASTWAM_NO_CHECKPOINTS=0
export FASTWAM_OUTPUT="${FASTWAM_OUTPUT:-${OUTPUT_DIR:-./outputs}}"
export FASTWAM_STEPS="${FASTWAM_STEPS:-70000}"
export FASTWAM_MICRO="${FASTWAM_MICRO:-4}" FASTWAM_ACCUM="${FASTWAM_ACCUM:-6}"
export DATA_WORKERS="${DATA_WORKERS:-2}" WANDB_MODE="${WANDB_MODE:-offline}"
echo '[FORMAL TRAIN] FastWAM; PyAV fix enabled; standard torchrun launcher; full checkpoints every 5000 optimizer steps'
exec bash "$HERE/train_16gpu_ib.sh" "$@"
