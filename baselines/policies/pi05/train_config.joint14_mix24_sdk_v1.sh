# Source before XPolicyLab's standard six-argument train.sh.
export OPENPI_DATA_FORMAT=benchmark2027_joint14
export OPENPI_JOINT14_PROFILE=joint14_mix24_sdk_v1
export OPENPI_UV_ENV=./runs
export OPENPI_GLOBAL_BATCH=256
export OPENPI_SAVE_INTERVAL=5000
export OPENPI_CHECKPOINT_MODE="${OPENPI_CHECKPOINT_MODE:-full}"
export OPENPI_FSDP_DEVICES=8
export OPENPI_NUM_WORKERS=16
export OPENPI_LOADER_BATCH_SIZE=32
export OPENPI_TRAIN_CONFIG_NAME=pi05_joint14_mix24_sdk_v1
