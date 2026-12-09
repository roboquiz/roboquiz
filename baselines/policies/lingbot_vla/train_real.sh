#!/usr/bin/env bash
set -euo pipefail

POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${POLICY_DIR}/../../.." && pwd)"
# shellcheck source=../common/real_train_lib.sh
source "${POLICY_DIR}/../common/real_train_lib.sh"
rq_parse_common_flags "$@"

UPSTREAM_DIR="${LINGBOT_VLA_ROOT:-${POLICY_DIR}/lingbot_vla}"
if [[ ! -d "${UPSTREAM_DIR}/lingbotvla" ]]; then
  echo "[lingbot_vla] ERROR: Missing LingBot-VLA checkout at ${UPSTREAM_DIR}. Run: bash baselines/setup_baseline.sh lingbot_vla" >&2
  exit 2
fi

PREPARED_DIR="${ROBOQUIZ_PREPARED_DIR:-${REPO_ROOT}/data/real_train_prepared}"
PY_BIN="${LINGBOT_VLA_PYTHON:-python3}"
PYTHON_BIN="${PY_BIN}"
rq_ensure_prepared "${REPO_ROOT}" "${PREPARED_DIR}"

MODEL_PATH="${LINGBOT_VLA_MODEL_PATH:-${REPO_ROOT}/ckpt/lingbot_vla}"
TOKENIZER_PATH="${LINGBOT_VLA_TOKENIZER_PATH:-${REPO_ROOT}/ckpt/qwen25_vl_3b}"
CONFIG_PATH="${LINGBOT_VLA_CONFIG_PATH:-configs/vla/robomind_real.yaml}"
DATA_PATH="${LINGBOT_VLA_DATA_PATH:-${PREPARED_DIR}/train_manifest.json}"
NORM_STATS="${LINGBOT_VLA_NORM_STATS_FILE:-${PREPARED_DIR}/stats/lingbot_vla/lingbot_vla_norm_stats.json}"
OUTPUT_DIR="${LINGBOT_VLA_OUTPUT_DIR:-${REPO_ROOT}/outputs/lingbot_vla_real}"

for req in "${UPSTREAM_DIR}/${CONFIG_PATH}" "${DATA_PATH}" "${NORM_STATS}"; do
  [[ -f "$req" ]] || { echo "[lingbot_vla] ERROR: Missing prerequisite: $req" >&2; exit 2; }
done

CMD=(bash "${UPSTREAM_DIR}/train.sh"
  tasks/vla/train_lingbotvla.py
  "${CONFIG_PATH}"
  --model.model_path "${MODEL_PATH}"
  --model.tokenizer_path "${TOKENIZER_PATH}"
  --data.train_path "${DATA_PATH}"
  --data.norm_stats_file "${NORM_STATS}"
  --train.output_dir "${OUTPUT_DIR}"
  --train.seed "${LINGBOT_VLA_SEED:-42}"
  ${PASSTHROUGH_ARGS[@]+"${PASSTHROUGH_ARGS[@]}"})

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[lingbot_vla] DRY-RUN command: ${CMD[*]}"
  exit 0
fi

[[ -f "${MODEL_PATH}/model.safetensors" ]] || { echo "[lingbot_vla] ERROR: Missing weights LINGBOT_VLA_MODEL_PATH=${MODEL_PATH}/model.safetensors" >&2; exit 2; }
[[ -f "${TOKENIZER_PATH}/tokenizer.json" ]] || { echo "[lingbot_vla] ERROR: Missing tokenizer LINGBOT_VLA_TOKENIZER_PATH=${TOKENIZER_PATH}/tokenizer.json" >&2; exit 2; }

export PYTHONPATH="${UPSTREAM_DIR}:${LINGBOT_VLA_OVERLAY:+${LINGBOT_VLA_OVERLAY}:}${LINGBOT_LEROBOT_ROOT:+${LINGBOT_LEROBOT_ROOT}:}${PYTHONPATH:-}"
mkdir -p "${OUTPUT_DIR}"
cd "${UPSTREAM_DIR}"
exec "${CMD[@]}"
