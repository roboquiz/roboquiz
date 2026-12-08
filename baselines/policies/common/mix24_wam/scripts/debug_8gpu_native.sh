#!/usr/bin/env bash
# Submit once on ONE eight-GPU node. Uses the real model and original decoder.
set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export WORK_ROOT="${WORK_ROOT:-./upstream_sources}"
PYTHON_BIN="${COSMOS_PYTHON:-$WORK_ROOT/venvs/cosmos3-ready-v2/bin/python}"
export COSMOS_PYSPY="${COSMOS_PYSPY:-$WORK_ROOT/runtimes/robodojo-debug-tools/bin/py-spy}"
export DEBUG_REPLAY_RANK_BASE="${DEBUG_REPLAY_RANK_BASE:-16}"
[[ "$DEBUG_REPLAY_RANK_BASE" =~ ^(0|8|16)$ ]] || { echo '[STOP] Replay rank base must be 0, 8 or 16'; exit 2; }
[[ -z "${RESUME_CHECKPOINT:-}" ]] || { echo '[STOP] Debug must start fresh'; exit 2; }
export MIX_STEPS="${MIX_STEPS:-100}" DATA_WORKERS=2
[[ "$MIX_STEPS" =~ ^[1-9][0-9]*$ ]] && (( MIX_STEPS <= 1000 )) || { echo '[STOP] Native debug requires 1..1000 steps'; exit 2; }
[[ "${NNODES:-${WORLD_SIZE:-1}}" == 1 ]] || { echo '[STOP] Submit on one eight-GPU node'; exit 2; }
export COSMOS_DIAGNOSTIC_ONLY=1 COSMOS_TRAIN_ENTRY="$HERE/debug_8gpu_native_entry.py"
export WANDB_MODE=offline
export COSMOS_DATALOADER_TIMEOUT=180 COSMOS_WORKER_TRACE_SAMPLES=4096
export MIX_OUTPUT="${MIX_OUTPUT:-${OUTPUT_DIR:-./outputs}/native-debug_$(date -u +%Y%m%dT%H%M%S)_${HOSTNAME:-node}_$$}"
if [[ "${DRY_RUN:-0}" != 1 ]]; then
 [[ -x "$COSMOS_PYSPY" ]] || { echo "[STOP] Missing profiler: $COSMOS_PYSPY"; exit 2; }
 mkdir -p "$MIX_OUTPUT/_diagnostics/native"
 # Fail before allocating model memory if the cloud container forbids ptrace.
 "$PYTHON_BIN" "$HERE/native_worker_capture.py" "$MIX_OUTPUT/_diagnostics/native/preflight.txt"
fi
printf '[DEBUG] Real 8-GPU GB48 training; 6 microsteps/step; replay original ranks %s..%s; no checkpoints\n' "$DEBUG_REPLAY_RANK_BASE" "$((DEBUG_REPLAY_RANK_BASE+7))"
printf '[DEBUG] %s steps cover %s samples/rank (original 24-GPU first %s steps); native dumps at 45s and 90s; output=%s\n' "$MIX_STEPS" "$((MIX_STEPS*6))" "$((MIX_STEPS*3))" "$MIX_OUTPUT"
exec bash "$HERE/train_8gpu_mix24_gb48.sh"
