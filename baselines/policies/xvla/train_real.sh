#!/usr/bin/env bash
set -euo pipefail

POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${POLICY_DIR}/../../.." && pwd)"
# shellcheck source=../common/real_train_lib.sh
source "${POLICY_DIR}/../common/real_train_lib.sh"
rq_parse_common_flags "$@"

UPSTREAM_DIR="${XVLA_ROOT:-${POLICY_DIR}/xvla}"
if [[ ! -d "${UPSTREAM_DIR}/models" ]]; then
  echo "[xvla] ERROR: Missing X-VLA checkout at ${UPSTREAM_DIR}. Run: bash baselines/setup_baseline.sh xvla" >&2
  exit 2
fi

PREPARED_DIR="${ROBOQUIZ_PREPARED_DIR:-${REPO_ROOT}/data/real_train_prepared}"
PY_BIN="${XVLA_PYTHON:-${UPSTREAM_DIR}/.venv/bin/python}"
[[ -x "${PY_BIN}" ]] || PY_BIN="python3"
PYTHON_BIN="${PY_BIN}"
rq_ensure_prepared "${REPO_ROOT}" "${PREPARED_DIR}"

XVLA_MODEL_PATH="${XVLA_MODEL_PATH:-${REPO_ROOT}/ckpt/X-VLA-Pt}"
XVLA_META_PATH="${XVLA_META_PATH:-${PREPARED_DIR}/xvla_meta/train.json}"
XVLA_VAL_META_PATH="${XVLA_VAL_META_PATH:-${PREPARED_DIR}/xvla_meta/validation.json}"
XVLA_OUTPUT_DIR="${XVLA_OUTPUT_DIR:-${REPO_ROOT}/outputs/xvla_real}"
NPROC="${XVLA_NUM_PROCESSES:-$(rq_resolve_nproc)}"

for req in "${XVLA_META_PATH}" "${XVLA_VAL_META_PATH}"; do
  [[ -f "$req" ]] || { echo "[xvla] ERROR: Missing prepared artifact: $req" >&2; exit 2; }
done

LAUNCH_ARGS=(--num_processes "${NPROC}" --num_machines 1 --dynamo_backend no --mixed_precision bf16)
if (( NPROC > 1 )); then
  LAUNCH_ARGS+=(--multi_gpu)
fi

CMD=("${PY_BIN}" -m accelerate.commands.launch "${LAUNCH_ARGS[@]}"
  "${UPSTREAM_DIR}/train.py"
  --models "${XVLA_MODEL_PATH}"
  --train_metas_path "${XVLA_META_PATH}"
  --val_metas_path "${XVLA_VAL_META_PATH}"
  --output_dir "${XVLA_OUTPUT_DIR}"
  --batch_size "${XVLA_BATCH_SIZE:-2}"
  --num_workers "${XVLA_NUM_WORKERS:-2}"
  --iters "${XVLA_ITERS:-30000}"
  --learning_rate "${XVLA_LEARNING_RATE:-1e-4}"
  --learning_coef "${XVLA_LEARNING_COEF:-0.1}"
  --freeze_steps "${XVLA_FREEZE_STEPS:-1000}"
  --warmup_steps "${XVLA_WARMUP_STEPS:-1000}"
  --use_cosine_decay
  --save_interval "${XVLA_SAVE_INTERVAL:-1000}"
  --val_interval "${XVLA_VAL_INTERVAL:-500}"
  --val_batches "${XVLA_VAL_BATCHES:-24}"
  --seed "${XVLA_SEED:-0}"
  ${PASSTHROUGH_ARGS[@]+"${PASSTHROUGH_ARGS[@]}"})

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[xvla] DRY-RUN command: ${CMD[*]}"
  exit 0
fi

[[ -f "${XVLA_MODEL_PATH}/config.json" ]] || { echo "[xvla] ERROR: Missing base checkpoint XVLA_MODEL_PATH=${XVLA_MODEL_PATH}/config.json" >&2; exit 2; }
export PYTHONPATH="${UPSTREAM_DIR}:${XVLA_OVERLAY:+${XVLA_OVERLAY}:}${POLICY_DIR}:${PYTHONPATH:-}"
mkdir -p "${XVLA_OUTPUT_DIR}"
cd "${POLICY_DIR}"

if [[ "${XVLA_PREFLIGHT:-1}" == "1" ]]; then
  echo "[xvla] Running single-batch GPU preflight..."
  "${PY_BIN}" "${POLICY_DIR}/preflight_real.py" --models "${XVLA_MODEL_PATH}" --metas "${XVLA_META_PATH}"
  if [[ "${XVLA_PREFLIGHT_ONLY:-0}" == "1" ]]; then
    echo "[xvla] Preflight-only mode complete."
    exit 0
  fi
fi

exec "${CMD[@]}"
