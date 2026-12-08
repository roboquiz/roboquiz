#!/usr/bin/env bash
# Focused validation of the observed FFmpeg teardown / Python-GIL deadlock.
exec 2>&1
set -Eeuo pipefail
trap 'rc=$?; echo "[PYAV DEBUG EXIT] node=${NODE_RANK:-${RANK:-unset}} code=$rc"' EXIT
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[[ $# == 0 || ( $# == 1 && "$1" == --with-control ) ]] || { echo "Usage: bash $0 [--with-control]"; exit 2; }
export NODE_RANK="${NODE_RANK:-${RANK:-}}"
[[ "${NNODES:-${WORLD_SIZE:-2}}" == 2 && "$NODE_RANK" =~ ^[01]$ ]] || { echo '[STOP] Allocate 2 nodes x 8 GPUs'; exit 2; }
: "${MASTER_ADDR:?Platform must supply MASTER_ADDR}"
: "${MASTER_PORT:?Platform must supply MASTER_PORT}"
export OW_PYAV_DATA_STEPS="${OW_PYAV_DATA_STEPS:-500}"
export OW_PYAV_TRAIN_STEPS="${OW_PYAV_TRAIN_STEPS:-250}"
export OW_PYAV_CONTROL_STEPS="${OW_PYAV_CONTROL_STEPS:-250}"
export OW_PYAV_OUTPUT_ROOT="${OW_PYAV_OUTPUT_ROOT:-${OUTPUT_DIR:-./outputs}}"
export OW_DEBUG_CHECKPOINT=0
PYTHON_BIN="${OPENWAM_PYTHON:-${OPENWAM_VENV:-./runs/openwam}/bin/python}"
echo "[BOOT] PyAV fix validation: nodes=2 GPUs/node=8 data=$OW_PYAV_DATA_STEPS real_train=$OW_PYAV_TRAIN_STEPS; no checkpoints"
"$PYTHON_BIN" "$HERE/pyav_debug_campaign.py" "$@"
