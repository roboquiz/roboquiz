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
PY_BIN="${XVLA_PYTHON:-python3}"
if [[ -n "${XVLA_EE20_PROFILE:-}" && "${XVLA_FORMAL_LAUNCH:-0}" == "1" ]]; then
  exec "${XVLA_PYTHON:-${XVLA_ENV_DIR:-./runs/xvla-env}/bin/python}" \
    "$POLICY_DIR/benchmark2027_launch.py" "$@" --profile "$XVLA_EE20_PROFILE"
fi

# ckpt_setting is the run directory name; pass it verbatim as ckpt_name to eval.sh.
ckpt_setting="${bench_name}-${ckpt_name}-${env_cfg_type}-${action_type}-${seed}"
ckpt_dir="${XVLA_OUTPUT_DIR:-${POLICY_DIR}/checkpoints/${ckpt_setting}}"
model_path="${XVLA_MODEL_PATH:?set XVLA_MODEL_PATH to your X-VLA-Pt pretrained weights dir}"

mkdir -p "${ckpt_dir}"
export CUDA_VISIBLE_DEVICES="${gpu_id}"
IFS=',' read -ra _gpu_arr <<< "${gpu_id}"
num_gpus="${XVLA_NUM_GPUS:-${#_gpu_arr[@]}}"

echo "[X_VLA] checkpoint_dir=${ckpt_dir} gpus=${gpu_id} (num_processes=${num_gpus})"

accel_cmd=(
  "${PY_BIN}" -m accelerate.commands.launch
  --mixed_precision bf16
  --num_processes "${num_gpus}"
)
if [[ "${num_gpus}" -gt 1 ]]; then
  accel_cmd+=(--multi_gpu)
fi

if [[ -n "${XVLA_EE20_PROFILE:-}" ]]; then
  iters="${XVLA_ITERS:-100000}"
  save_interval="${XVLA_SAVE_INTERVAL:-5000}"
  if [[ "${save_interval}" != "5000" || $((iters % 5000)) -ne 0 ]]; then
    export XVLA_ALLOW_CUSTOM_INTERVAL=1
  fi
  train_data_root="${XVLA_META_PATH:-${ROBOQUIZ_TRAIN_DATA_ROOT:-${ROBOEXAM_TRAIN_DATA_ROOT:-${ROBOQUIZ_DATA_ROOT:-./data}/data/train}}}"
  train_args=(
    "${POLICY_DIR}/xvla/train.py"
    --models "${model_path}"
    --train_metas_path "${train_data_root}"
    --ee20_profile "${XVLA_EE20_PROFILE}"
    --domain_id "${XVLA_DOMAIN_ID:-0}"
    --learning_rate "${XVLA_LR:-1e-4}"
    --learning_coef "${XVLA_LR_COEF:-0.1}"
    --weight_decay "${XVLA_WEIGHT_DECAY:-0.01}"
    --iters "${iters}"
    --freeze_steps "${XVLA_FREEZE_STEPS:-1000}"
    --warmup_steps "${XVLA_WARMUP_STEPS:-1000}"
    --use_lr_warmup
    --batch_size "${XVLA_BATCH_SIZE:-16}"
    --output_dir "${ckpt_dir}"
    --seed "${seed}"
    --save_interval "${save_interval}"
    --checkpoint_mode "${XVLA_CHECKPOINT_MODE:-model_only}"
    --num_workers "${XVLA_NUM_WORKERS:-4}"
  )
  if [[ -n "${XVLA_RESUME_FROM:-}" ]]; then
    train_args+=(--resume_from "${XVLA_RESUME_FROM}")
  fi
  "${accel_cmd[@]}" "${train_args[@]}"
else
  meta_path="${XVLA_META_PATH:-${POLICY_DIR}/xvla/meta.json}"
  echo "[X_VLA] meta_path=${meta_path}"
  "${accel_cmd[@]}" \
      "${POLICY_DIR}/xvla/train.py" \
      --models "${model_path}" \
      --train_metas_path "${meta_path}" \
      --learning_rate "${XVLA_LR:-1e-4}" \
      --learning_coef "${XVLA_LR_COEF:-0.1}" \
      --iters "${XVLA_ITERS:-100000}" \
      --freeze_steps "${XVLA_FREEZE_STEPS:-1000}" \
      --warmup_steps "${XVLA_WARMUP_STEPS:-2000}" \
      --batch_size "${XVLA_BATCH_SIZE:-32}" \
      --output_dir "${ckpt_dir}" \
      --seed "${seed}" \
      --save_interval "${XVLA_SAVE_INTERVAL:-1000}"
fi

if [[ -d "${model_path}" ]]; then
  for step_dir in "${ckpt_dir}"/ckpt-*/; do
    [[ -d "${step_dir}" ]] || continue
    for fname in preprocessor_config.json tokenizer_config.json tokenizer.json \
                 vocab.json merges.txt special_tokens_map.json added_tokens.json; do
      if [[ -f "${model_path}/${fname}" && ! -e "${step_dir}${fname}" ]]; then
        cp "${model_path}/${fname}" "${step_dir}${fname}"
      fi
    done
  done
fi
