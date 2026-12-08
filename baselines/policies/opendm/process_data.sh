#!/usr/bin/env bash
set -euo pipefail
POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${OPENDM_PYTHON:-${OPENDM_UV_ENV:-./runs}/bin/python}"
export CUDA_VISIBLE_DEVICES=''
export PYTHONPATH="${POLICY_DIR}/opendm:${POLICY_DIR}${PYTHONPATH:+:$PYTHONPATH}"
# The data are already control-aligned. Never reconvert, shift targets, or recalculate stats here.
exec "$PYTHON" "${POLICY_DIR}/benchmark2027_qualify.py" --mode cpu \
    --out "${DM05_AUDIT_DIR:?Required audit directory outside Git}"
