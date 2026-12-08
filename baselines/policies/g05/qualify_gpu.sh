#!/usr/bin/env bash
set -euo pipefail
: "${G05_QUAL_OUT:?qualification evidence destination required}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$SCRIPT_DIR:$SCRIPT_DIR/G05/src:$SCRIPT_DIR/G05:$SCRIPT_DIR/G05/scripts:${PYTHONPATH:-}"
export NCCL_DEBUG=INFO NCCL_IB_DISABLE=0
export XDG_CACHE_HOME="${G05_QUAL_CACHE:-./runs/cache}"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton/$(hostname)"
export HF_HOME="$XDG_CACHE_HOME/hf"
mkdir -p "$TRITON_CACHE_DIR" "$HF_HOME"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-eth0}"
export NCCL_DEBUG_FILE="$G05_QUAL_OUT/nccl.%h.%p.log"
E="${G05_PYTHON:-./runs/bin/python}"
NNODES="${NNODES:-${MLP_WORKER_NUM:-1}}"
NODE_RANK="${NODE_RANK:-${RANK:-${MLP_ROLE_INDEX:-0}}}"
MASTER_ADDR="${MASTER_ADDR:-${MLP_WORKER_0_HOST:-127.0.0.1}}"
MASTER_PORT="${MASTER_PORT:-${MLP_WORKER_0_PORT:-29513}}"
[[ "$NNODES" -le 2 ]] || { echo 'Only2 GPU qualification authorized'; exit 2; }
[[ "${G05_RUN_MODE:-review}" != formal ]] || { echo 'Formal mode forbidden in qualification'; exit 2; }
mkdir -p "$G05_QUAL_OUT/node_$NODE_RANK"
exec > >(tee -a "$G05_QUAL_OUT/node_$NODE_RANK/entrypoint.log") 2>&1
trap 'status=$?; echo "$status" > "$G05_QUAL_OUT/node_$NODE_RANK/exit_status.txt"' EXIT
echo "[qualification] nnodes=$NNODES node_rank=$NODE_RANK master=$MASTER_ADDR:$MASTER_PORT host=$(hostname)"
nvidia-smi --query-gpu=index,name,uuid,pci.bus_id,memory.total,memory.used --format=csv
"$E" -c 'import sys,torch,accelerate; print(sys.executable,torch.__version__,torch.version.cuda,accelerate.__version__); assert torch.cuda.is_available(); assert torch.version.cuda=="12.8"; assert torch.cuda.device_count()==1'
# One GPU per node, no optimizer update, external AIHC timeout bounds allocated time.
"$E" -m torch.distributed.run --nproc-per-node=1 --nnodes="$NNODES" \
  --node-rank="$NODE_RANK" --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
  "$SCRIPT_DIR/benchmark2027_qualify.py" --mode gpu --evidence "$G05_QUAL_OUT"
