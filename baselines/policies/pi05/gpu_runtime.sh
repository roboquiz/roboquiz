#!/usr/bin/env bash
# Re-exec before importing Torch/JAX; no training loop is started here.
set -euo pipefail
POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_DIR="${ENV_DIR:-${OPENPI_UV_ENV:-./runs}}"
ulimit -c 0
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
[[ -x "$ENV_DIR/bin/python" ]] || { echo "Missing Pi05 GPU interpreter" >&2; exit 2; }
[[ -n "${PI05_NUMERICS_DIR:-}" ]] || { echo "PI05_NUMERICS_DIR is required" >&2; exit 2; }
if [[ "${PI05_GPU_BOOTSTRAPPED:-0}" != 1 ]]; then
  BOOTSTRAP_EXPORTS=$("$ENV_DIR/bin/python" "$POLICY_DIR/benchmark2027_runtime.py" --shell)
  eval "$BOOTSTRAP_EXPORTS"
fi
if [[ -n "${PI05_LOG_ROOT:-}" && "${PI05_LOGGING_ACTIVE:-0}" != 1 ]]; then
  JOB=${AIHC_JOB_NAME:-local_pid_$$}
  [[ "$JOB" =~ ^[A-Za-z0-9_.-]+$ ]] || exit 2
  LOG_DIR="$PI05_LOG_ROOT/$JOB/node_${NODE_RANK:-${RANK:-0}}"
  mkdir -p "$(dirname "$LOG_DIR")"
  mkdir "$LOG_DIR" # Reusing a log identity is a hard error, never tee-truncate it.
  export PI05_LOGGING_ACTIVE=1
  exec > >(tee "$LOG_DIR/entrypoint.log") 2>&1
  trap 'status=$?; echo "$status" > "$LOG_DIR/exit_status.txt"' EXIT
fi
"$@"
