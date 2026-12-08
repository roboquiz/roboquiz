#!/usr/bin/env bash
set -euo pipefail
ENV_DIR=${ENV_DIR:?}
QUAL_OUT=${QUAL_OUT:?}
QUAL_RUNTIME=${QUAL_RUNTIME:?}
QUAL_SOURCE=${QUAL_SOURCE:?}
QUAL_SNAPSHOT=${QUAL_SNAPSHOT:?}
MODE=${QUAL_MODE:?}
NODE=${RANK:-0}
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/qualification_bootstrap.sh"
nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total,memory.used --format=csv
if [[ "$MODE" == distributed ]]; then
  [[ "${WORLD_SIZE:?}" == 2 ]] || { echo "Expected two scheduler replicas" >&2; exit 2; }
  export NODE_RANK="$NODE"
  export NCCL_NET=IB NCCL_IB_DISABLE=0 NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET,GRAPH
  mkdir -p "$QUAL_OUT/distributed"
  export NCCL_DEBUG_FILE="$QUAL_OUT/distributed/nccl.%h.%p.log"
  dpkg-query -W rdma-core libibverbs1 ibverbs-providers librdmacm1 || true
  ibv_devinfo -l || true
  rdma link || true
  "$ENV_DIR/bin/python" -u "$QUAL_SOURCE/benchmark2027_qualify_gpu.py" \
    --mode distributed --out "$QUAL_OUT" --runtime "$QUAL_RUNTIME" --source-snapshot "$QUAL_SNAPSHOT"
  if [[ "$NODE" == 0 ]]; then
    # JAX distributed process has exited; this is a genuinely fresh single-GPU
    # reload of the distributed export, confined to this pod's owned devices.
    env -u XLA_FLAGS -u PI05_GPU_BOOTSTRAPPED PI05_NUMERICS_MODE=replay \
      PI05_REPLAY_PROFILE="$QUAL_REFERENCE/numerical_profile.json" \
      PI05_NUMERICS_DIR="$QUAL_RUNTIME/numerics/${AIHC_JOB_NAME}/reload_node_0" \
      CUDA_VISIBLE_DEVICES=0 bash "$QUAL_SOURCE/gpu_runtime.sh" "$ENV_DIR/bin/python" -u "$QUAL_SOURCE/benchmark2027_qualify_gpu.py" \
      --mode reload --out "$QUAL_OUT" --runtime "$QUAL_RUNTIME" --source-snapshot "$QUAL_SNAPSHOT" \
      --checkpoint "$QUAL_OUT/distributed/checkpoints/000000" --reference "$QUAL_REFERENCE"
  fi
elif [[ "$MODE" == numerics ]]; then
  EXTRA=()
  [[ -z "${QUAL_EXPECTED_ACTIONS:-}" ]] || EXTRA+=(--expected-actions "$QUAL_EXPECTED_ACTIONS")
  "$ENV_DIR/bin/python" -u "$QUAL_SOURCE/benchmark2027_qualify_gpu.py" \
    --mode numerics --out "$QUAL_OUT" --runtime "$QUAL_RUNTIME" --source-snapshot "$QUAL_SNAPSHOT" \
    --checkpoint "${QUAL_CHECKPOINT:?}" --reference "${QUAL_REFERENCE:?}" "${EXTRA[@]}"
else
  [[ "$MODE" == single ]] || { echo "Unknown qualification mode" >&2; exit 2; }
  "$ENV_DIR/bin/python" -u "$QUAL_SOURCE/benchmark2027_qualify_gpu.py" \
    --mode single --out "$QUAL_OUT" --runtime "$QUAL_RUNTIME" --source-snapshot "$QUAL_SNAPSHOT"
fi
