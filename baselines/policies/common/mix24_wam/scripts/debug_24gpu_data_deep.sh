#!/usr/bin/env bash
# Execute this same command on each of three 8-GPU scheduler nodes.
exec 2>&1
set -Eeuo pipefail
trap 'rc=$?; printf "[ERROR] node=%s line=%s exit=%s command=%s\n" "${NODE_RANK:-unset}" "$LINENO" "$rc" "$BASH_COMMAND"' ERR
trap 'rc=$?; printf "[EXIT] node=%s exit=%s log=%s\n" "${NODE_RANK:-unset}" "$rc" "${DEEP_RUN_LOG:-not-created}"' EXIT
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${COSMOS_PYTHON:-${WORK_ROOT:-./upstream_sources}/venvs/cosmos3-ready-v2/bin/python}"
export COSMOS_LEGACY_TRAIN="${COSMOS_LEGACY_TRAIN:-$HERE/legacy}"
export MIX_DATA="${MIX_DATA:-${ROBOQUIZ_DATA_ROOT:-${ROBOEXAM_DATA_ROOT:-./data}}}"
export DEEP_STEPS="${DEEP_STEPS:-400}" DEEP_START_STEP="${DEEP_START_STEP:-0}"
export DEEP_MICRO=8 DEEP_ACCUM=2 DEEP_WORKERS="${DEEP_WORKERS:-2}"
export DEEP_TIMEOUT="${DEEP_TIMEOUT:-180}" DEEP_WARN="${DEEP_WARN:-30}"
export DEEP_PERIOD_SECONDS="${DEEP_PERIOD_SECONDS:-10.5}" DEEP_PIN_MEMORY="${DEEP_PIN_MEMORY:-1}"
export DEEP_EXPECTED_WORLD=24 DEEP_SAMPLER_WORLD=24
NODE_RANK="${NODE_RANK:-${RANK:-}}"; export NODE_RANK
NNODES="${NNODES:-${WORLD_SIZE:-3}}"
[[ "$NNODES" == 3 && "$NODE_RANK" =~ ^[012]$ ]] || { echo '[STOP] Need three nodes with NODE_RANK=0,1,2'; exit 2; }
: "${MASTER_ADDR:?Platform must supply MASTER_ADDR}"
: "${MASTER_PORT:?Platform must supply MASTER_PORT}"
[[ "$MASTER_ADDR" =~ ^[a-zA-Z0-9._-]+$ && "$MASTER_PORT" =~ ^[0-9]+$ ]] || { echo '[STOP] Invalid master address/port'; exit 2; }
[[ "$DEEP_STEPS" =~ ^[1-9][0-9]*$ && "$DEEP_START_STEP" =~ ^[0-9]+$ && "$DEEP_WORKERS" =~ ^[124]$ ]] || { echo '[STOP] Invalid steps/start/workers'; exit 2; }
(( DEEP_STEPS <= 1000 && MASTER_PORT > 0 && MASTER_PORT <= 65535 )) || { echo '[STOP] Diagnostic is limited to 1000 steps'; exit 2; }
[[ -x "$PYTHON_BIN" && -f "$HERE/deep_data_probe.py" && -f "$MIX_DATA/COMPLETE.json" && -f "$MIX_DATA/meta/consumption_stats_ee20_affine.v1.json" ]] || { echo '[STOP] Required Python/code/data is missing'; exit 2; }
OUT_ROOT="${DEEP_OUTPUT_ROOT:-${OUTPUT_DIR:-./outputs}}"
JOB_ROOT="$OUT_ROOT/${MASTER_ADDR}_${MASTER_PORT}"
mkdir -p "$JOB_ROOT"
NODE_DIR="$(mktemp -d "$JOB_ROOT/node${NODE_RANK}.XXXXXX")"
DEEP_RUN_LOG="$NODE_DIR/launcher.log"
exec > >(tee -a "$DEEP_RUN_LOG") 2>&1
export DEEP_LOG_DIR="$NODE_DIR/traces"
export TMPDIR="$(mktemp -d /tmp/cdp.XXXXXX)"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export RDMA_RUNTIME_ROOT="${RDMA_RUNTIME_ROOT:-${WORK_ROOT:-./upstream_sources}/runtimes/rdma-core-ubuntu2204-v1}"
export RDMAV_DRIVERS="$RDMA_RUNTIME_ROOT/lib/libmlx5"
export LD_LIBRARY_PATH="$RDMA_RUNTIME_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export NCCL_NET=IB NCCL_NET_PLUGIN=none NCCL_IB_DISABLE=0
export NCCL_IB_HCA="${NCCL_IB_HCA:-=mlx5_1,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7,mlx5_8}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-=eth0}"
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET NCCL_DEBUG_FILE="$NODE_DIR/nccl_%h_%p.log"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
unset WORLD_SIZE RANK LOCAL_RANK LOCAL_WORLD_SIZE GROUP_RANK COSMOS_WORKER_TRACE_ROOT
printf '[BOOT] data-only 3x8; start_step=%s count=%s micro=8 accum=2 workers=%s pace=%ss pin=%s timeout=%ss\n' "$DEEP_START_STEP" "$DEEP_STEPS" "$DEEP_WORKERS" "$DEEP_PERIOD_SECONDS" "$DEEP_PIN_MEMORY" "$DEEP_TIMEOUT"
printf '[OUTPUT] job=%s node=%s tmp=%s\n' "$JOB_ROOT" "$NODE_DIR" "$TMPDIR"
"$PYTHON_BIN" "$COSMOS_LEGACY_TRAIN/rdma_preflight.py" --static
"$PYTHON_BIN" -m torch.distributed.run --nnodes=3 --node_rank="$NODE_RANK" --nproc_per_node=8 --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT" "$HERE/deep_data_probe.py"
"$PYTHON_BIN" "$COSMOS_LEGACY_TRAIN/rdma_preflight.py" --evidence "$NODE_DIR"
echo '[DONE] deep data diagnostic completed; no checkpoint or training data modified'
