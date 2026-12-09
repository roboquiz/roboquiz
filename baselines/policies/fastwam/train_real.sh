#!/usr/bin/env bash
set -euo pipefail

POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${POLICY_DIR}/../../.." && pwd)"
# shellcheck source=../common/real_train_lib.sh
source "${POLICY_DIR}/../common/real_train_lib.sh"
rq_parse_common_flags "$@"

UPSTREAM_DIR="${FASTWAM_ROOT:-${POLICY_DIR}/FastWAM}"
if [[ ! -d "${UPSTREAM_DIR}/src/fastwam" ]]; then
  echo "[fastwam] ERROR: Missing FastWAM checkout at ${UPSTREAM_DIR}. Run: bash baselines/setup_baseline.sh fastwam" >&2
  exit 2
fi

PREPARED_DIR="${ROBOQUIZ_PREPARED_DIR:-${REPO_ROOT}/data/real_train_prepared}"
PY_BIN="${FASTWAM_PYTHON:-${UPSTREAM_DIR}/.venv/bin/python}"
[[ -x "${PY_BIN}" ]] || PY_BIN="python3"
PYTHON_BIN="${PY_BIN}"
rq_ensure_prepared "${REPO_ROOT}" "${PREPARED_DIR}"

export FASTWAM_TRAIN_MANIFEST="${FASTWAM_TRAIN_MANIFEST:-${PREPARED_DIR}/train_manifest.json}"
export FASTWAM_VAL_MANIFEST="${FASTWAM_VAL_MANIFEST:-${PREPARED_DIR}/validation_manifest.json}"
export FASTWAM_STATS_PATH="${FASTWAM_STATS_PATH:-${PREPARED_DIR}/stats/fastwam/dataset_stats.json}"
export OUTPUT="${FASTWAM_OUTPUT_DIR:-${REPO_ROOT}/outputs/fastwam_real}"
export DIFFSYNTH_MODEL_BASE_PATH="${DIFFSYNTH_MODEL_BASE_PATH:-${REPO_ROOT}/ckpt/fastwam}"
export DIFFSYNTH_SKIP_DOWNLOAD="${DIFFSYNTH_SKIP_DOWNLOAD:-true}"
export PYTHON="${PY_BIN}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-$(rq_resolve_nproc)}"

for req in "${FASTWAM_TRAIN_MANIFEST}" "${FASTWAM_VAL_MANIFEST}" "${FASTWAM_STATS_PATH}"; do
  [[ -f "$req" ]] || { echo "[fastwam] ERROR: Missing prepared artifact: $req" >&2; exit 2; }
done

CMD=(bash "${UPSTREAM_DIR}/scripts/run_robomind_real_training.sh"
  "data.train.stats_path=${FASTWAM_STATS_PATH}"
  "data.val.stats_path=${FASTWAM_STATS_PATH}"
  ${PASSTHROUGH_ARGS[@]+"${PASSTHROUGH_ARGS[@]}"})

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[fastwam] DRY-RUN command: ${CMD[*]}"
  exit 0
fi

[[ -d "${DIFFSYNTH_MODEL_BASE_PATH}" ]] || { echo "[fastwam] ERROR: Missing pretrained models DIFFSYNTH_MODEL_BASE_PATH=${DIFFSYNTH_MODEL_BASE_PATH}" >&2; exit 2; }
mkdir -p "${OUTPUT}"
cp -f "${FASTWAM_STATS_PATH}" "${OUTPUT}/dataset_stats.json"
cd "${UPSTREAM_DIR}"
exec "${CMD[@]}"
