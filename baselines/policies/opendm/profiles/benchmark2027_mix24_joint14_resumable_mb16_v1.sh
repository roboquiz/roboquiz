#!/usr/bin/env bash
# Configuration only; inherits inspect mode and never starts a training job.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/benchmark2027_mix24_joint14_v1.sh"
export DM05_TRAIN_WORLD_SIZE=8 DM05_MICROBATCH=16 DM05_GLOBAL_BATCH=128
export DM05_CHECKPOINT_MODE=full_state
