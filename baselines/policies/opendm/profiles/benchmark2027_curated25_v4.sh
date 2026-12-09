#!/usr/bin/env bash
export OPENDM_UV_ENV=./runs
export OPENDM_PYTHON="${OPENDM_UV_ENV}/bin/python"
export DM05_DATASET_ROOT="${DM05_DATASET_ROOT:-${ROBOQUIZ_DATA_ROOT:-${ROBOEXAM_DATA_ROOT:-./data}}/pi05_ee20_curated25_clean100_control25hz_gripper01_20261010_v4}"
export DM05_BASE="${DM05_BASE:-./pretrained_models/dm05}"
export DM05_RUN_MODE=inspect
