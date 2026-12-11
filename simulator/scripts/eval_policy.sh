#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SIM_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$SIM_DIR/.." && pwd)"

export PYTHONPATH="${SIM_DIR}:${REPO_ROOT}:${REPO_ROOT}/baselines/policies/common:${SIM_DIR}/XPolicyLab:${PYTHONPATH:-}"
echo "[INFO] PYTHONPATH=${PYTHONPATH}"

if [[ $# -lt 5 ]]; then
  echo "Usage: bash simulator/scripts/eval_policy.sh <task_name> <env_cfg_type> <device_id> <policy_name> <port> [extra-args...]" >&2
  exit 1
fi

task_name="$1"
env_cfg_type="$2"
device_id="$3"
policy_name="$4"
port="$5"
shift 5

host="localhost"
protocol="ws"
policy_server_url=""
additional_info="default"
seed="0"
extra_args=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --host) host="$2"; shift 2 ;;
    --protocol) protocol="$2"; shift 2 ;;
    --policy_server_url|--policy-server-url) policy_server_url="$2"; shift 2 ;;
    --additional_info|--additional-info) additional_info="$2"; shift 2 ;;
    --seed) seed="$2"; shift 2 ;;
    *) extra_args+=("$1"); shift ;;
  esac
done

if [[ -z "$policy_server_url" ]]; then
  policy_server_url="ws://${host}:${port}"
fi

cd "$SIM_DIR"
PYTHON_BIN="${ROBOQUIZ_SIM_PYTHON:-python}"
cfg_file="./env_cfg/${env_cfg_type}.yml"
[[ -f "$cfg_file" ]] || { echo "[ERROR] Config file not found: $cfg_file" >&2; exit 1; }
sim_cfg_name="$("$PYTHON_BIN" -c "import sys,yaml;print(yaml.safe_load(open(sys.argv[1]))['config']['sim'])" "$cfg_file")"
sim_cfg_file="./env_cfg/sim/${sim_cfg_name}.yml"
num_envs="$("$PYTHON_BIN" -c "import sys,yaml;print(yaml.safe_load(open(sys.argv[1])).get('scene',{}).get('num_envs',1))" "$sim_cfg_file")"

export CUDA_VISIBLE_DEVICES="${device_id}"
export ROBODOJO_RUN_ID="${ROBODOJO_RUN_ID:-$(date +%Y-%m-%d_%H-%M-%S)_$$}"

KIT_ARGS="--enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera"
exec "$PYTHON_BIN" -u src/eval_client/main.py \
  --task_name "$task_name" \
  --env_cfg_type "$env_cfg_type" \
  --num_envs "$num_envs" \
  --enable_cameras \
  --kit_args "$KIT_ARGS" \
  --device_id "$device_id" \
  --policy_name "$policy_name" \
  --port "$port" \
  --protocol "$protocol" \
  --policy_server_url "$policy_server_url" \
  --additional_info "$additional_info" \
  --seed "$seed" \
  --host "$host" \
  --headless \
  "${extra_args[@]}"
