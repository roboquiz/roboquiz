#!/usr/bin/env bash
set -euo pipefail

POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${POLICY_DIR}/../../.." && pwd)"
# shellcheck source=../common/real_train_lib.sh
source "${POLICY_DIR}/../common/real_train_lib.sh"
rq_parse_common_flags "$@"

UPSTREAM_DIR="${OPENWAM_ROOT:-${POLICY_DIR}/OpenWAM}"
if [[ ! -d "${UPSTREAM_DIR}/openwam" ]]; then
  echo "[openwam] ERROR: Missing OpenWAM checkout at ${UPSTREAM_DIR}. Run: bash baselines/setup_baseline.sh openwam" >&2
  exit 2
fi

PREPARED_DIR="${ROBOQUIZ_PREPARED_DIR:-${REPO_ROOT}/data/real_train_prepared}"
PY_BIN="${OPENWAM_PYTHON:-python3}"
PYTHON_BIN="${PY_BIN}"
rq_ensure_prepared "${REPO_ROOT}" "${PREPARED_DIR}"

DATASET_DIR="${OPENWAM_DATASET_DIR:-${ROBOQUIZ_REAL_TRAIN_DATA_ROOT:-${REPO_ROOT}/data/real_train}}"
TRAIN_MANIFEST="${OPENWAM_TRAIN_MANIFEST:-${PREPARED_DIR}/train_manifest.json}"
VAL_MANIFEST="${OPENWAM_VAL_MANIFEST:-${PREPARED_DIR}/validation_manifest.json}"
STATS_PATH="${OPENWAM_STATS_PATH:-${PREPARED_DIR}/stats/openwam/normalization_stats.npy}"
FINETUNE_CKPT="${OPENWAM_FINETUNE_CKPT_PATH:-${REPO_ROOT}/ckpt/openwam}"
OUTPUT_DIR="${OPENWAM_OUTPUT_PATH:-${REPO_ROOT}/outputs/openwam_real}"

for req in "${TRAIN_MANIFEST}" "${VAL_MANIFEST}" "${STATS_PATH}"; do
  [[ -f "$req" ]] || { echo "[openwam] ERROR: Missing prepared artifact: $req" >&2; exit 2; }
done

export NPROC_PER_NODE="${NPROC_PER_NODE:-$(rq_resolve_nproc)}"
CMD=(bash "${UPSTREAM_DIR}/scripts/train.sh"
  "dataloader=robomind_real"
  "dataloader.dataset_dir=${DATASET_DIR}"
  "dataloader.manifest=${TRAIN_MANIFEST}"
  "dataloader.validation_manifest=${VAL_MANIFEST}"
  "dataloader.stats_path=${STATS_PATH}"
  "dataloader.gripper_open_stroke=${OPENWAM_GRIPPER_OPEN_STROKE:-0.08}"
  "dataloader.action_mode=eef"
  "dataloader.unify_action=true"
  'dataloader.unify_action_map=["0-9","34-43"]'
  "dataloader.unify_state_map=null"
  "dataloader.num_frames=${OPENWAM_NUM_FRAMES:-33}"
  "dataloader.video_stride=${OPENWAM_VIDEO_STRIDE:-4}"
  "dataloader.window_stride=${OPENWAM_WINDOW_STRIDE:-8}"
  "dataloader.height=${OPENWAM_VIDEO_HEIGHT:-384}"
  "dataloader.width=${OPENWAM_VIDEO_WIDTH:-320}"
  "dataloader.multiview=true"
  "dataloader.normalize_mode=${OPENWAM_NORMALIZE_MODE:-quantile}"
  "training.finetune_ckpt_path=${FINETUNE_CKPT}"
  "training.output_path=${OUTPUT_DIR}"
  "training.num_epochs=${OPENWAM_NUM_EPOCHS:-5}"
  "training.max_steps=${OPENWAM_MAX_STEPS:-30000}"
  "training.save_steps=${OPENWAM_SAVE_STEPS:-2000}"
  "training.batch_size=${OPENWAM_BATCH_SIZE:-2}"
  "training.save_full_states_for_resume=true"
  "project.seed=${OPENWAM_SEED:-42}"
  "project.name=${OPENWAM_PROJECT_NAME:-robomind_real_openwam}"
  ${PASSTHROUGH_ARGS[@]+"${PASSTHROUGH_ARGS[@]}"})

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[openwam] DRY-RUN command: ${CMD[*]}"
  exit 0
fi

[[ -f "${FINETUNE_CKPT}/config.yaml" ]] || { echo "[openwam] ERROR: Missing OpenWAM checkpoint config at ${FINETUNE_CKPT}/config.yaml" >&2; exit 2; }
mkdir -p "${OUTPUT_DIR}"
cd "${UPSTREAM_DIR}"
exec "${CMD[@]}"
