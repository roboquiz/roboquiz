#!/usr/bin/env bash
# Controlled fresh short run: identical 24-GPU training with fewer data workers.
# The scheduler must run this command on all three nodes.
exec 2>&1
set -Eeuo pipefail
trap 'rc=$?; printf "[ERROR] debug node=%s line=%s exit=%s command=%s\n" "${NODE_RANK:-${RANK:-unset}}" "$LINENO" "$rc" "$BASH_COMMAND"' ERR
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${MASTER_ADDR:?Platform must supply MASTER_ADDR}"
: "${MASTER_PORT:?Platform must supply MASTER_PORT}"
NODE="${NODE_RANK:-${RANK:-}}"
[[ "$NODE" =~ ^[012]$ ]] || { echo '[STOP] Expected node rank 0, 1, or 2'; exit 2; }
DIAG_WORKERS="${DIAG_WORKERS:-2}"
[[ "$DIAG_WORKERS" =~ ^[24]$ ]] || { echo '[STOP] DIAG_WORKERS must be 2 or 4'; exit 2; }
[[ -z "${RESUME_CHECKPOINT:-}" ]] || { echo '[STOP] This is a fresh diagnostic run; unset RESUME_CHECKPOINT'; exit 2; }
[[ "$MASTER_ADDR" =~ ^[a-zA-Z0-9._-]+$ && "$MASTER_PORT" =~ ^[0-9]+$ ]] || { echo '[STOP] Invalid rendezvous address'; exit 2; }
export COSMOS_DIAGNOSTIC_ONLY=1 DATA_WORKERS="$DIAG_WORKERS" MIX_STEPS=64 MIX_MICRO=8 WANDB_MODE=offline
export COSMOS_DATALOADER_TIMEOUT=180 COSMOS_STALL_DIAGNOSTICS_SECONDS=120
export COSMOS_WORKER_STALL_SECONDS=30 COSMOS_WORKER_TRACE_SAMPLES=512
export MIX_OUTPUT="${OUTPUT_DIR:-./outputs}"
printf '[DEBUG BOOT] node=%s workers/gpu=%s steps=%s global_batch=384 micro=8 accumulation=2 checkpoints=disabled\n' "$NODE" "$DATA_WORKERS" "$MIX_STEPS"
printf '[DEBUG OUTPUT] %s\n' "$MIX_OUTPUT"
exec bash "$HERE/train_24gpu_ib_70k_lr40k_floor.sh"
