#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${G05_AUDIT_DIR:?set a fresh audit directory outside Git}"
export PYTHONPATH="$SCRIPT_DIR:$SCRIPT_DIR/G05/src:$SCRIPT_DIR/G05:$SCRIPT_DIR/G05/scripts:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4
exec "${G05_PYTHON:-./runs/bin/python}" \
  "$SCRIPT_DIR/benchmark2027_qualify.py" --mode cpu --evidence "$G05_AUDIT_DIR"
