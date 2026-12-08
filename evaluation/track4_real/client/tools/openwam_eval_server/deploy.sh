#!/usr/bin/env bash
# Matches evaluator scripts/deploy.sh: --ckpt-dir, --device and --port.
set -euo pipefail
script_path="$(readlink -f -- "${BASH_SOURCE[0]}")"
service_root="$(cd -- "$(dirname -- "$script_path")/../.." && pwd)"
python_bin="${OPENWAM_PYTHON:-/root/miniforge/bin/python3.12}"
exec "$python_bin" "$service_root/tools/openwam_eval_server/launch.py" --runtime-root "$service_root" "$@"
