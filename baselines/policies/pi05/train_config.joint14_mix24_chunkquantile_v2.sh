# Source before the standard six-argument train.sh; this file does not launch work.
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/train_config.joint14_mix24_sdk_v1.sh"
export OPENPI_JOINT14_PROFILE=joint14_mix24_chunkquantile_v2
export OPENPI_TRAIN_CONFIG_NAME=pi05_joint14_mix24_chunkquantile_v2
