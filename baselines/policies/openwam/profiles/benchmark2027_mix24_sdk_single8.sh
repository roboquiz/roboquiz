# Source only; does not start training.
export OPENWAM_DATA_FORMAT=benchmark2027_ee20
export OPENWAM_TRAIN_CONFIG_NAME=benchmark2027_openwam_ee20_sdk_single8
export OPENWAM_DATASET_DIR="${ROBOQUIZ_TRAIN_DATA_ROOT:-${ROBOEXAM_TRAIN_DATA_ROOT:-./data/clean2400}}"
export OPENWAM_FINETUNE_CKPT_PATH="./runs"
# Set OPENWAM_NORMALIZATION_STATS_PATH and OPENWAM_OUTPUT_DIR for the new run.
