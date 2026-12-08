#!/usr/bin/env bash
# Pi0.5 launcher matching the evaluator's existing scripts/deploy.sh contract.
set -euo pipefail

checkpoint=''
asset_id=''
protocol='json'
device='cuda:0'
port='8849'
while (($#)); do
  case "$1" in
    --ckpt-dir) checkpoint="$2"; shift 2 ;;
    --asset-id) asset_id="$2"; shift 2 ;;
    --protocol) protocol="$2"; shift 2 ;;
    --device) device="$2"; shift 2 ;;
    --port) port="$2"; shift 2 ;;
    *) echo "Unsupported argument: $1" >&2; exit 2 ;;
  esac
done
[[ -d "$checkpoint" ]] || { echo 'Checkpoint directory is required' >&2; exit 2; }
[[ "$device" =~ ^cuda:([0-9]+)$ ]] || { echo 'Expected --device cuda:N' >&2; exit 2; }
gpu_index="${BASH_REMATCH[1]}"
[[ "$port" =~ ^[0-9]+$ ]] && ((port > 0 && port < 65536)) || { echo 'Invalid port' >&2; exit 2; }

script_path="$(readlink -f -- "${BASH_SOURCE[0]}")"
service_root="$(cd -- "$(dirname -- "$script_path")/../.." && pwd)"
python_bin="${PI05_PYTHON:-python3}"
openpi_root="${PI05_OPENPI_ROOT:?Set PI05_OPENPI_ROOT to the installed OpenPI source}"
command -v "$python_bin" >/dev/null && [[ -d "$openpi_root/src/openpi" ]] || {
  echo 'Set PI05_PYTHON and PI05_OPENPI_ROOT to the installed Pi0.5 runtime' >&2
  exit 2
}

export CUDA_VISIBLE_DEVICES="$gpu_index"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=8
export PYTHONUNBUFFERED=1
cd -- "$service_root"
model_args=(--protocol "$protocol")
if [[ -n "$asset_id" ]]; then
  model_args+=(--asset-id "$asset_id")
fi
exec "$python_bin" -m tools.pi05_eval_server.server \
  --host 127.0.0.1 --port "$port" \
  --openpi-root "$openpi_root" --checkpoint "$checkpoint" \
  --config-name pi05_robomind_real3_full --num-inference-steps 10 "${model_args[@]}"
