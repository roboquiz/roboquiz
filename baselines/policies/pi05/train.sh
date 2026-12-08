#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 6 ]]; then
  echo "Usage: $0 <bench_name> <ckpt_name> <env_cfg_type> <action_type> <seed> <gpu_id>" >&2
  exit 1
fi

bench_name=$1
ckpt_name=$2
env_cfg_type=$3
action_type=$4
seed=$5
gpu_id=$6

POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Prepared EE20 data must bypass the legacy converter and uv project environment.
if [[ "${OPENPI_DATA_FORMAT:-}" == "benchmark2027_ee20" || "${OPENPI_DATA_FORMAT:-}" == "benchmark2027_joint14" ]]; then
  EE20_ENV="${OPENPI_UV_ENV:-./runs}"
  [[ -x "${EE20_ENV}/bin/python" ]] || { echo "Missing independent uv environment: ${EE20_ENV}" >&2; exit 1; }
  export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
  if [[ "${OPENPI_DRY_RUN:-0}" == 1 || " ${*} " == *" --dry-run "* ]]; then
    exec "${EE20_ENV}/bin/python" "${POLICY_DIR}/benchmark2027_train.py" "$@"
  fi
  [[ "$ckpt_name" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || exit 2
  export ENV_DIR="$EE20_ENV"
  RUN_RUNTIME="./runs"
  export PI05_NUMERICS_DIR=${PI05_NUMERICS_DIR:-$RUN_RUNTIME/numerics/node_${NODE_RANK:-${RANK:-0}}}
  export PI05_LOG_ROOT="$RUN_RUNTIME/job_logs"
  exec bash "$POLICY_DIR/gpu_runtime.sh" "$EE20_ENV/bin/python" "$POLICY_DIR/benchmark2027_train.py" "$@"
fi

# ckpt_setting is the run directory name; pass it verbatim as ckpt_name to eval.sh.
ckpt_setting="${bench_name}-${ckpt_name}-${env_cfg_type}-${action_type}-${seed}"
ckpt_dir="${POLICY_DIR}/checkpoints/${ckpt_setting}"
train_config_name="${OPENPI_TRAIN_CONFIG_NAME:-pi05_base_aloha_full_sim_arx-x5_seed_0}"
lerobot_repo_id="${OPENPI_LEROBOT_REPO_ID:-${bench_name}-${ckpt_name}-${env_cfg_type}-${action_type}}"
gpu_count=$(awk -F',' '{print NF}' <<<"${gpu_id}")
fsdp_devices="${OPENPI_FSDP_DEVICES:-$(( gpu_count < 2 ? 1 : 2 ))}"

mkdir -p "${ckpt_dir}"
export CUDA_VISIBLE_DEVICES="${gpu_id}"

# LeRobot loads parquet via HuggingFace datasets, which builds pyarrow mmap cache
# under HF_DATASETS_CACHE. Keep dataset on shared storage, but use per-host local
# cache to avoid NFS lock contention when multiple nodes train concurrently.
LOCAL_CACHE_ROOT="${OPENPI_LOCAL_CACHE_ROOT:-/tmp/openpi-cache-$(hostname)}"
mkdir -p "${LOCAL_CACHE_ROOT}/hf/datasets" "${LOCAL_CACHE_ROOT}/jax"
export HF_DATASETS_CACHE="${LOCAL_CACHE_ROOT}/hf/datasets"
export JAX_COMPILATION_CACHE_DIR="${LOCAL_CACHE_ROOT}/jax"

echo "[Pi_05] train_config_name=${train_config_name}"
echo "[Pi_05] lerobot_repo_id=${lerobot_repo_id}"
echo "[Pi_05] fsdp_devices=${fsdp_devices}"
echo "[Pi_05] local_cache_root=${LOCAL_CACHE_ROOT}"
echo "[Pi_05] checkpoint_dir=${ckpt_dir}"

cd "${POLICY_DIR}/openpi/"
XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.9}" \
  uv run scripts/train.py "${train_config_name}" \
    --exp-name="${ckpt_setting}" \
    --data.repo-id="${lerobot_repo_id}" \
    --fsdp-devices="${fsdp_devices}" \
    --checkpoint-dir-override="${ckpt_dir}" \
    --seed="${seed}" \
    --overwrite
