#!/usr/bin/env bash
# Source this explicit profile before train.sh; inspection is the default.
export OPENDM_UV_ENV=./runs
export OPENDM_PYTHON="$OPENDM_UV_ENV/bin/python"
export DM05_DATASET_ROOT=${ROBOQUIZ_TRAIN_DATA_ROOT:-${ROBOEXAM_TRAIN_DATA_ROOT:-./data/clean2400}}
export DM05_BASE="${DM05_BASE:-./pretrained_models/dm05}"
export DM05_ACTION_REPRESENTATION=joint14_abs
export DM05_TRAIN_WORLD_SIZE="${DM05_TRAIN_WORLD_SIZE:-8}"
export DM05_GLOBAL_BATCH="${DM05_GLOBAL_BATCH:-128}"
export DM05_MICROBATCH="${DM05_MICROBATCH:-8}"
export DM05_RUN_MODE=inspect
export OPENDM_DEPLOY_CONFIG="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/deploy_joint14.yml"
