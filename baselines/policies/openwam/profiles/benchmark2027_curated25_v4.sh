# Source this file; it does not start training or select GPUs.
export OPENWAM_DATA_FORMAT=benchmark2027_ee20
export OPENWAM_TRAIN_CONFIG_NAME=benchmark2027_openwam_ee20_16gpu
export OPENWAM_DATASET_DIR="${ROBOQUIZ_DATA_ROOT:-${ROBOEXAM_DATA_ROOT:-./data}}/dataset"
export OPENWAM_NORMALIZATION_STATS_PATH="./checkpoints/training"
export OPENWAM_FINETUNE_CKPT_PATH="./runs"
# Set OPENWAM_PYTHON and an unused absolute OPENWAM_OUTPUT_DIR explicitly.
