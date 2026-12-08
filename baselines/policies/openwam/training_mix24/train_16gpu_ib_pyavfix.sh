#!/usr/bin/env bash
# Formal 2-node x8 training, separate from prior failed runs and debug outputs.
exec 2>&1
set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[[ $# == 0 ]] || { echo '[STOP] Configure this launcher through environment variables, not positional arguments'; exit 2; }
export OPENWAM_PYAV_LOGGING=disabled OPENWAM_NO_CHECKPOINTS=0
export OPENWAM_OUTPUT="${OPENWAM_OUTPUT:-${OUTPUT_DIR:-./outputs}}"
export OPENWAM_OPT_STEPS="${OPENWAM_OPT_STEPS:-70000}"
export OPENWAM_MICRO="${OPENWAM_MICRO:-4}" OPENWAM_ACCUM="${OPENWAM_ACCUM:-6}"
export DATA_WORKERS="${DATA_WORKERS:-2}" WANDB_MODE="${WANDB_MODE:-offline}"
echo '[FORMAL TRAIN] OpenWAM; PyAV fix enabled; full checkpoints every 5000 optimizer steps; no automatic pruning'
exec bash "$HERE/train_16gpu_ib.sh" "$@"
