#!/usr/bin/env bash
set -euo pipefail
TASK_RUNTIME_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Installed as runtime/scripts/deploy.sh. The runtime owner provisions .venv.
TASK_XVLA_ROOT="${XVLA_ROOT:?Set XVLA_ROOT to the installed X-VLA source}"
TASK_XVLA_ASSETS="${XVLA_PROCESSOR_PATH:?Set XVLA_PROCESSOR_PATH to the matching processor directory}"
TASK_XVLA_META="${XVLA_TRAINING_METADATA:?Set XVLA_TRAINING_METADATA to the matching training metadata file}"
TASK_XVLA_PYTHON="${XVLA_PYTHON:-${TASK_RUNTIME_ROOT}/.venv/bin/python}"
cd "${TASK_RUNTIME_ROOT}"
exec "${TASK_XVLA_PYTHON}" -m tools.xvla_eval_server.server \
  --xvla-root "${TASK_XVLA_ROOT}" --processor-path "${TASK_XVLA_ASSETS}" \
  --training-metadata "${TASK_XVLA_META}" --host 127.0.0.1 "$@"
