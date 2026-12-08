#!/usr/bin/env bash
set -euo pipefail
ENV_DIR=${ENV_DIR:?}
QUAL_OUT=${QUAL_OUT:?}
QUAL_RUNTIME=${QUAL_RUNTIME:?}
QUAL_SOURCE=${QUAL_SOURCE:?}
QUAL_SNAPSHOT=${QUAL_SNAPSHOT:?}
MODE=reload_comparison
NODE=${RANK:-0}
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/qualification_bootstrap.sh"
nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total,memory.used --format=csv
"$ENV_DIR/bin/python" -u "$QUAL_SOURCE/benchmark2027_compare_reload.py" \
  --out "$QUAL_OUT" --runtime "$QUAL_RUNTIME" --source-snapshot "$QUAL_SNAPSHOT" \
  --old-checkpoint "$QUAL_REFERENCE/checkpoints/000000" \
  --new-checkpoint "$QUAL_NEW_CHECKPOINT" --reference "$QUAL_REFERENCE"
