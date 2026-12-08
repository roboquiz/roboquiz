#!/usr/bin/env bash
set -euo pipefail
TASK_RUNTIME_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Installed as runtime/scripts/deploy.sh. The runtime owner provisions .venv.
TASK_XVLA_ROOT="${XVLA_ROOT:-/mnt/gyc/benchmark2027/roboexam/XPolicyLab/policy/X_VLA/xvla}"
TASK_XVLA_ASSETS="${XVLA_PROCESSOR_PATH:-/mnt/gyc_ckp/benchmark2027/checkpoints/derived/real_baseline_assets_20261101/xvla}"
TASK_XVLA_META="${XVLA_TRAINING_METADATA:-/mnt/gyc_ckp/benchmark2027/data/generated/robomind_real3_20261101/xvla_meta/train.json}"
TASK_XVLA_PYTHON="${XVLA_PYTHON:-${TASK_RUNTIME_ROOT}/.venv/bin/python}"
cd "${TASK_RUNTIME_ROOT}"
exec "${TASK_XVLA_PYTHON}" -m tools.xvla_eval_server.server \
  --xvla-root "${TASK_XVLA_ROOT}" --processor-path "${TASK_XVLA_ASSETS}" \
  --training-metadata "${TASK_XVLA_META}" --host 127.0.0.1 "$@"
