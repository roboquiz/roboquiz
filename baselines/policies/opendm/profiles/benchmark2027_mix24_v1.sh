#!/usr/bin/env bash
export OPENDM_UV_ENV=./runs
export OPENDM_PYTHON="${OPENDM_UV_ENV}/bin/python"
export DM05_DATASET_ROOT=${ROBOQUIZ_TRAIN_DATA_ROOT:-${ROBOEXAM_TRAIN_DATA_ROOT:-./data/clean2400}}
export DM05_BASE="${DM05_BASE:-./pretrained_models/dm05}"
export DM05_RUN_MODE=inspect
