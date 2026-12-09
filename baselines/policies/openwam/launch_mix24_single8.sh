#!/usr/bin/env bash
set -euo pipefail
POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_DIR="${OPENWAM_UV_ENV:-./runs}"
RUN_ROOT="${OPENWAM_RUN_ROOT:?}"
CACHE_ROOT="${OPENWAM_RUNTIME_CACHE_ROOT:?}"
JOB_NAME="${AIHC_JOB_NAME:?}"
[[ "$JOB_NAME" =~ ^[A-Za-z0-9_.-]+$ ]] || exit 2
mkdir -p "$RUN_ROOT/logs" "$CACHE_ROOT"
exec > >(tee "$RUN_ROOT/logs/entrypoint.log") 2>&1
trap 'status=$?; printf "%s\n" "$status" > "$RUN_ROOT/logs/exit_status.txt"' EXIT
ulimit -c 0
export CUDA_HOME="$ENV_DIR/cuda-12.8"
[[ -x "$CUDA_HOME/bin/nvcc" ]] || { echo "Missing own CUDA toolkit"; exit 2; }
"$CUDA_HOME/bin/nvcc" -V | grep -q 'release 12\.8,' || exit 2
NVIDIA="$ENV_DIR/lib/python3.13/site-packages/nvidia"
CUDNN="$NVIDIA/cudnn/lib"
export LD_PRELOAD="$NVIDIA/cuda_runtime/lib/libcudart.so.12"
[[ -s "$LD_PRELOAD" ]] || exit 2
for LIB in libcudnn.so.9 libcudnn_graph.so.9 libcudnn_ops.so.9 libcudnn_cnn.so.9 libcudnn_adv.so.9 libcudnn_engines_precompiled.so.9 libcudnn_engines_runtime_compiled.so.9 libcudnn_heuristic.so.9; do
  [[ -s "$CUDNN/$LIB" ]] || { echo "Incomplete cuDNN $LIB"; exit 2; }
  export LD_PRELOAD="$LD_PRELOAD:$CUDNN/$LIB"
done
CUDA_SEARCH="$CUDNN"
for LIB_DIR in "$NVIDIA"/*/lib; do
  [[ -d "$LIB_DIR" ]] && CUDA_SEARCH="$CUDA_SEARCH:$LIB_DIR"
done
export LD_LIBRARY_PATH="$CUDA_SEARCH:${LD_LIBRARY_PATH:-}"
export PATH="$ENV_DIR/bin:$CUDA_HOME/bin:$PATH"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$(cd "$POLICY_DIR/../../.." && pwd):$POLICY_DIR/OpenWAM:$POLICY_DIR/OpenWAM/third_party"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export OPENWAM_PYTHON="$ENV_DIR/bin/python"
export OPENWAM_DATA_FORMAT=benchmark2027_ee20
export OPENWAM_TRAIN_CONFIG_NAME=benchmark2027_openwam_ee20_sdk_single8
export OPENWAM_DATASET_DIR=${ROBOQUIZ_TRAIN_DATA_ROOT:-${ROBOEXAM_TRAIN_DATA_ROOT:-./data/clean2400}}
export OPENWAM_NORMALIZATION_STATS_PATH="$RUN_ROOT/preparation/normalization_stats.npy"
export OPENWAM_FINETUNE_CKPT_PATH="${OPENWAM_FINETUNE_CKPT_PATH:?Set OPENWAM_FINETUNE_CKPT_PATH to the checkpoint}"
export NNODES=1 NODE_RANK=0
unset OPENWAM_RESUME_CKPT_PATH
export NCCL_DEBUG=WARN NCCL_IB_DISABLE=0 NPROC_PER_NODE=8
echo "JOB_NAME=$JOB_NAME SOURCE_COMMIT=${SOURCE_COMMIT:?} HOST=$(hostname) DATE=$(date -Is)"
nvidia-smi --query-gpu=index,name,uuid,memory.total,memory.used --format=csv
"$ENV_DIR/bin/python" - <<'PY'
import torch, accelerate, deepspeed, sys
print(dict(python=sys.executable, torch=torch.__version__, cuda_build=torch.version.cuda,
           cuda_available=torch.cuda.is_available(), gpu_count=torch.cuda.device_count(),
           accelerate=accelerate.__version__, deepspeed=deepspeed.__version__), flush=True)
assert torch.__version__ == "2.7.1+cu128" and torch.version.cuda == "12.8"
assert torch.cuda.is_available() and torch.cuda.device_count() == 8
PY
printf '%s  %s\n' '180a02653118b0f96da28a9cae9ec7b4c1c1e6cd0e4608b56c7b4884f8001d3d' "$OPENWAM_FINETUNE_CKPT_PATH/checkpoint_step_154000.safetensors" | sha256sum -c -
batches=(32 16 8 4 2 1)
accums=(1 2 4 8 16 32)
for attempt in "${!batches[@]}"; do
  batch="${batches[$attempt]}"
  accum="${accums[$attempt]}"
  ATTEMPT_DIR="$RUN_ROOT/attempt_$((attempt+1))_b${batch}_a${accum}"
  mkdir "$ATTEMPT_DIR"
  CACHE_DIR="$CACHE_ROOT/$JOB_NAME/attempt_$((attempt+1))"
  mkdir -p "$CACHE_DIR/tmp" "$CACHE_DIR/torch_extensions" "$CACHE_DIR/triton"
  export TMPDIR="$CACHE_DIR/tmp" TORCH_EXTENSIONS_DIR="$CACHE_DIR/torch_extensions" TRITON_CACHE_DIR="$CACHE_DIR/triton"
  export OPENWAM_OUTPUT_DIR="$ATTEMPT_DIR/native"
  export OPENWAM_TRAIN_OVERRIDES="training.batch_size=$batch training.gradient_accumulation_steps=$accum"
  echo "ATTEMPT=$((attempt+1)) MICROBATCH=$batch ACCUM=$accum GLOBAL_BATCH=256 OUTPUT=$OPENWAM_OUTPUT_DIR"
  set +e
  bash "$POLICY_DIR/train.sh" RoboDojo mix24 arx_x5 ee 0 0,1,2,3,4,5,6,7 8 2>&1 | tee "$ATTEMPT_DIR/train.log"
  status="${PIPESTATUS[0]}"
  set -e
  echo "$status" > "$ATTEMPT_DIR/exit_status.txt"
  if [[ "$status" == 0 ]]; then
    "$ENV_DIR/bin/python" - "$RUN_ROOT" "$ATTEMPT_DIR" "$batch" "$accum" <<'PY'
import json,sys
from pathlib import Path
root,attempt=map(Path,sys.argv[1:3])
(root/"selected_attempt.json").write_text(json.dumps({
 "attempt":attempt.name,"microbatch_per_gpu":int(sys.argv[3]),
 "gradient_accumulation_steps":int(sys.argv[4]),"effective_batch":256,
 "status":"SUCCEEDED","checkpoint_root":str(attempt/"native")},indent=2))
PY
    exit 0
  fi
  OOM=0
  if grep -Eiq 'CUDA out of memory|torch.OutOfMemoryError|CUDNN_STATUS_ALLOC_FAILED|out of memory' "$ATTEMPT_DIR/train.log"; then OOM=1; fi
  EARLY="$("$ENV_DIR/bin/python" - "$ATTEMPT_DIR/native/progress.jsonl" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1])
rows=[json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []
print(int(not rows or max(r.get("optimizer_step",0) for r in rows) < 3))
PY
)"
  echo "ATTEMPT_FAILED exit=$status oom=$OOM early=$EARLY"
  if [[ "$OOM" != 1 || "$EARLY" != 1 || "$attempt" == 5 ]]; then
    exit "$status"
  fi
done
