#!/usr/bin/env bash
set -euo pipefail
ENV_DIR="${OPENWAM_UV_ENV:-./runs}"
POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_PARENT="$(cd "$POLICY_DIR/../../.." && pwd)"
JOB=${AIHC_JOB_NAME:?}
CASE=${QUAL_CASE:?}
[[ "$JOB" =~ ^[A-Za-z0-9_.-]+$ && "$CASE" =~ ^[A-Za-z0-9_.-]+$ ]] || exit 2
LOG_DIR="${QUAL_LOG_ROOT:?}/$JOB/$CASE"
mkdir -p "$(dirname "$LOG_DIR")"
mkdir "$LOG_DIR"
exec > >(tee "$LOG_DIR/entrypoint.log") 2>&1
trap 'status=$?; echo "$status" > "$LOG_DIR/exit_status.txt"' EXIT
ulimit -c 0
# This is also the toolkit path selected by benchmark2027_train.py. Runtime
# libraries below always come from this OpenWAM uv environment.
export CUDA_HOME=${OPENWAM_CUDA_HOME:-$ENV_DIR/cuda-12.8}
[[ -x "$CUDA_HOME/bin/nvcc" ]] || { echo "Missing CUDA toolkit: $CUDA_HOME"; exit 2; }
"$CUDA_HOME/bin/nvcc" -V | grep -q 'release 12\.8,' || exit 2
CACHE_DIR="${OPENWAM_RUNTIME_CACHE_ROOT:-./runs/cache}"
mkdir -p "$CACHE_DIR"/{tmp,torch_extensions,triton}
export TMPDIR="$CACHE_DIR/tmp" TORCH_EXTENSIONS_DIR="$CACHE_DIR/torch_extensions" TRITON_CACHE_DIR="$CACHE_DIR/triton"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$XPL_PARENT:$POLICY_DIR/OpenWAM:$POLICY_DIR/OpenWAM/third_party"
NVIDIA="$ENV_DIR/lib/python3.13/site-packages/nvidia"
CUDNN="$NVIDIA/cudnn/lib"
export LD_PRELOAD="$NVIDIA/cuda_runtime/lib/libcudart.so.12"
[[ -s "$LD_PRELOAD" ]] || exit 2
for LIB in libcudnn.so.9 libcudnn_graph.so.9 libcudnn_ops.so.9 libcudnn_cnn.so.9 libcudnn_adv.so.9 libcudnn_engines_precompiled.so.9 libcudnn_engines_runtime_compiled.so.9 libcudnn_heuristic.so.9; do
  [[ -s "$CUDNN/$LIB" ]] || { echo "Incomplete cuDNN: $LIB"; exit 2; }
  export LD_PRELOAD="$LD_PRELOAD:$CUDNN/$LIB"
done
CUDA_SEARCH="$CUDNN"
for LIB_DIR in "$NVIDIA"/*/lib; do
  [[ -d "$LIB_DIR" ]] && CUDA_SEARCH="$CUDA_SEARCH:$LIB_DIR"
done
export LD_LIBRARY_PATH="$CUDA_SEARCH:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export PATH="$ENV_DIR/bin:$CUDA_HOME/bin:$PATH"
nvidia-smi --query-gpu=index,name,uuid,memory.total,memory.used --format=csv
"$ENV_DIR/bin/python" -u "$POLICY_DIR/benchmark2027_qualify_gpu.py" "$@"
