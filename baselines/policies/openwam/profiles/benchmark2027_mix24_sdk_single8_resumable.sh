# Source only; does not start training.
export OPENWAM_DATA_FORMAT=benchmark2027_ee20
export OPENWAM_TRAIN_CONFIG_NAME=benchmark2027_openwam_ee20_sdk_single8_resumable
export OPENWAM_DATASET_DIR="${ROBOQUIZ_TRAIN_DATA_ROOT:-${ROBOEXAM_TRAIN_DATA_ROOT:-./data/clean2400}}"
export OPENWAM_FINETUNE_CKPT_PATH="./runs"
# Set OPENWAM_NORMALIZATION_STATS_PATH and OPENWAM_OUTPUT_DIR for a NEW run.
# For exact resume, unset OPENWAM_FINETUNE_CKPT_PATH and set
# OPENWAM_RESUME_CKPT_PATH to that same existing OPENWAM_OUTPUT_DIR.
