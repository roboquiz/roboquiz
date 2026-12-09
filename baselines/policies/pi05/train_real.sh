#!/usr/bin/env bash
set -euo pipefail

POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${POLICY_DIR}/../../.." && pwd)"
# shellcheck source=../common/real_train_lib.sh
source "${POLICY_DIR}/../common/real_train_lib.sh"
rq_parse_common_flags "$@"

UPSTREAM_DIR="${OPENPI_ROOT:-${POLICY_DIR}/openpi}"
if [[ ! -d "${UPSTREAM_DIR}/src/openpi" ]]; then
  echo "[pi05] ERROR: Missing OpenPI checkout at ${UPSTREAM_DIR}. Run: bash baselines/setup_baseline.sh pi05" >&2
  exit 2
fi

PREPARED_DIR="${ROBOQUIZ_PREPARED_DIR:-${REPO_ROOT}/data/real_train_prepared}"
PY_BIN="${OPENPI_PYTHON:-${UPSTREAM_DIR}/.venv/bin/python}"
[[ -x "${PY_BIN}" ]] || PY_BIN="python3"
PYTHON_BIN="${PY_BIN}"
rq_ensure_prepared "${REPO_ROOT}" "${PREPARED_DIR}"

export OPENPI_REAL_TRAIN_MANIFEST="${OPENPI_REAL_TRAIN_MANIFEST:-${PREPARED_DIR}/train_manifest.json}"
export OPENPI_REAL_VAL_MANIFEST="${OPENPI_REAL_VAL_MANIFEST:-${PREPARED_DIR}/validation_manifest.json}"
export OPENPI_REAL_ASSETS_DIR="${OPENPI_REAL_ASSETS_DIR:-${PREPARED_DIR}/stats/pi05}"
export OPENPI_REAL_RUN_DIR="${OPENPI_REAL_RUN_DIR:-${REPO_ROOT}/outputs/pi05_real}"
export OPENPI_BASE_PARAMS_PATH="${OPENPI_BASE_PARAMS_PATH:-${REPO_ROOT}/ckpt/pi05_base/params}"

for req in "${OPENPI_REAL_TRAIN_MANIFEST}" "${OPENPI_REAL_VAL_MANIFEST}" "${OPENPI_REAL_ASSETS_DIR}/robomind_real3_train1500/norm_stats.json"; do
  [[ -f "$req" ]] || { echo "[pi05] ERROR: Missing prepared artifact: $req" >&2; exit 2; }
done

NPROC="$(rq_resolve_nproc)"
CMD=("${PY_BIN}" "${UPSTREAM_DIR}/scripts/train_real.py" pi05_robomind_real3_full
  "--exp-name=${OPENPI_EXP_NAME:-pi05_robomind_real}"
  "--fsdp_devices=${OPENPI_FSDP_DEVICES:-${NPROC}}"
  ${PASSTHROUGH_ARGS[@]+"${PASSTHROUGH_ARGS[@]}"})

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[pi05] DRY-RUN command: ${CMD[*]}"
  exit 0
fi

[[ -e "${OPENPI_BASE_PARAMS_PATH}" ]] || { echo "[pi05] ERROR: Missing base weights OPENPI_BASE_PARAMS_PATH=${OPENPI_BASE_PARAMS_PATH}" >&2; exit 2; }
export PYTHONPATH="${UPSTREAM_DIR}/src:${PYTHONPATH:-}"
mkdir -p "${OPENPI_REAL_RUN_DIR}"
cd "${UPSTREAM_DIR}"
exec "${CMD[@]}"
