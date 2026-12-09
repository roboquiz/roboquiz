#!/usr/bin/env bash
# Run once on each node through the scheduler; no model, GPU or dataset writes.
exec 2>&1
set -Eeuo pipefail
trap 'rc=$?; printf "[ERROR] node=%s line=%s exit=%s command=%s\n" "${NODE_RANK:-unset}" "$LINENO" "$rc" "$BASH_COMMAND"' ERR
trap 'rc=$?; printf "[EXIT] node=%s code=%s\n" "${NODE_RANK:-unset}" "$rc"' EXIT
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${COSMOS_PYTHON:-${WORK_ROOT:-./upstream_sources}/venvs/cosmos3-ready-v2/bin/python}"
export MIX_DATA="${MIX_DATA:-${ROBOQUIZ_DATA_ROOT:-${ROBOEXAM_DATA_ROOT:-./data}}}"
export EXACT_OUTPUT_ROOT="${EXACT_OUTPUT_ROOT:-${OUTPUT_DIR:-./outputs}}"
export EXACT_WORKERS="${EXACT_WORKERS:-16}" EXACT_REPEATS="${EXACT_REPEATS:-3}" EXACT_TIMEOUT="${EXACT_TIMEOUT:-40}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-eth0}"
[[ -x "$PYTHON_BIN" && -f "$HERE/probe_exact_failures.py" && -f "$MIX_DATA/COMPLETE.json" ]] || { echo '[STOP] Missing Python, probe code or Mix24 dataset'; exit 2; }
[[ "$EXACT_WORKERS" =~ ^[0-9]+$ && "$EXACT_REPEATS" =~ ^[0-9]+$ && "$EXACT_TIMEOUT" =~ ^[0-9]+$ ]] || { echo '[STOP] Invalid probe parameters'; exit 2; }
(( EXACT_WORKERS >= 1 && EXACT_WORKERS <= 32 && EXACT_REPEATS >= 1 && EXACT_REPEATS <= 100 && EXACT_TIMEOUT >= 5 )) || { echo '[STOP] Probe parameters out of range'; exit 2; }
if [[ "${EXACT_LOCAL:-0}" == 1 ]]; then
 export NODE_RANK=0
 echo '[BOOT] Single-node local diagnostic; no distributed communication or GPU training'
 exec "$PYTHON_BIN" "$HERE/probe_exact_failures.py"
fi
NODE_RANK="${NODE_RANK:-${RANK:-}}"; export NODE_RANK
NNODES="${NNODES:-${WORLD_SIZE:-3}}"
[[ "$NNODES" == 3 && "$NODE_RANK" =~ ^[012]$ ]] || { echo '[STOP] Need 3 nodes and NODE_RANK/RANK=0,1,2'; exit 2; }
: "${MASTER_ADDR:?Scheduler must set MASTER_ADDR}"
: "${MASTER_PORT:?Scheduler must set MASTER_PORT}"
unset WORLD_SIZE RANK LOCAL_RANK LOCAL_WORLD_SIZE GROUP_RANK
printf '[BOOT] Targeted video probe node=%s, 3 nodes, %s workers/node, %s repeats, %ss per-stage timeout; no model or GPU\n' "$NODE_RANK" "$EXACT_WORKERS" "$EXACT_REPEATS" "$EXACT_TIMEOUT"
exec "$PYTHON_BIN" -m torch.distributed.run --nnodes=3 --node_rank="$NODE_RANK" --nproc_per_node=1 --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT" "$HERE/probe_exact_failures.py" --distributed
