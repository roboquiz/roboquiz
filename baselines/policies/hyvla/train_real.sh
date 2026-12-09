#!/usr/bin/env bash
set -euo pipefail

POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${POLICY_DIR}/../../.." && pwd)"
# shellcheck source=../common/real_train_lib.sh
source "${POLICY_DIR}/../common/real_train_lib.sh"
rq_parse_common_flags "$@"

UPSTREAM_DIR="${HY_VLA_ROOT:-${POLICY_DIR}/Hy-Embodied-0.5-VLA}"
if [[ ! -d "${UPSTREAM_DIR}/hy_vla" ]]; then
  echo "[hyvla] ERROR: Missing Hy-VLA checkout at ${UPSTREAM_DIR}. Run: bash baselines/setup_baseline.sh hyvla" >&2
  exit 2
fi

PREPARED_DIR="${ROBOQUIZ_PREPARED_DIR:-${REPO_ROOT}/data/real_train_prepared}"
PY_BIN="${HYVLA_PYTHON:-${UPSTREAM_DIR}/.venv/bin/python}"
[[ -x "${PY_BIN}" ]] || PY_BIN="python3"
PYTHON_BIN="${PY_BIN}"
rq_ensure_prepared "${REPO_ROOT}" "${PREPARED_DIR}"

TRAIN_MANIFEST="${HYVLA_TRAIN_MANIFEST:-${PREPARED_DIR}/train_manifest.json}"
VAL_MANIFEST="${HYVLA_VAL_MANIFEST:-${PREPARED_DIR}/validation_manifest.json}"
NORM_PATH="${HYVLA_NORM_PATH:-${PREPARED_DIR}/stats/hyvla/norm_stats.pkl}"
PRETRAIN_PATH="${HYVLA_PRETRAIN_PATH:-${REPO_ROOT}/ckpt/hyvla_umi}"
OUTPUT_DIR="${HYVLA_OUTPUT_DIR:-${REPO_ROOT}/outputs/hyvla_real}"

for req in "${TRAIN_MANIFEST}" "${VAL_MANIFEST}" "${NORM_PATH}"; do
  [[ -f "$req" ]] || { echo "[hyvla] ERROR: Missing prepared artifact: $req" >&2; exit 2; }
done

NPROC="$(rq_resolve_nproc)"
LAUNCH_ARGS=(--num_machines 1 --num_processes "${NPROC}" --machine_rank 0
  --main_process_ip "${MASTER_ADDR:-127.0.0.1}" --main_process_port "${MASTER_PORT:-29638}")
if (( NPROC > 1 )); then
  LAUNCH_ARGS=(--multi_gpu "${LAUNCH_ARGS[@]}")
fi

CMD=("${PY_BIN}" -m accelerate.commands.launch "${LAUNCH_ARGS[@]}"
  "${UPSTREAM_DIR}/scripts/train_real_converge.py"
  --pretrain "${PRETRAIN_PATH}"
  --output "${OUTPUT_DIR}"
  --train-manifest "${TRAIN_MANIFEST}"
  --val-manifest "${VAL_MANIFEST}"
  --norm "${NORM_PATH}"
  --max-steps "${HYVLA_MAX_STEPS:-60000}"
  --min-steps "${HYVLA_MIN_STEPS:-15000}"
  --eval-every "${HYVLA_EVAL_EVERY:-1000}"
  --batch-size "${HYVLA_BATCH_SIZE:-4}"
  --workers "${HYVLA_WORKERS:-4}"
  --learning-rate "${HYVLA_LR:-5e-5}"
  ${PASSTHROUGH_ARGS[@]+"${PASSTHROUGH_ARGS[@]}"})

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[hyvla] DRY-RUN command: ${CMD[*]}"
  exit 0
fi

[[ -d "${PRETRAIN_PATH}" ]] || { echo "[hyvla] ERROR: Missing pretrained checkpoint HYVLA_PRETRAIN_PATH=${PRETRAIN_PATH}" >&2; exit 2; }
export PYTHONPATH="${UPSTREAM_DIR}:${PYTHONPATH:-}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export TOKENIZERS_PARALLELISM=false
mkdir -p "${OUTPUT_DIR}"
cd "${UPSTREAM_DIR}"
exec "${CMD[@]}"
