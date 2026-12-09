#!/bin/bash
set -euo pipefail
bench_name=$1
task_name=$2
ckpt_name=$3
env_cfg_type=$4
action_type=$5
seed=$6
env_gpu_id=$7
eval_env_conda_env=$8
additional_info=$9
policy_server_port=${10}
policy_server_ip=${11:-"localhost"}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
if [[ -f "${XPL_ROOT}/setup_policy_server.py" ]]; then
  BENCH_ROOT="$(cd "${XPL_ROOT}/.." && pwd)"
  policy_name="$(basename "${SCRIPT_DIR}")"
  yaml_file="${XVLA_DEPLOY_CONFIG:-${XPL_ROOT}/policy/${policy_name}/deploy.yml}"
else
  XPL_ROOT="$(cd "${SCRIPT_DIR}/../common" && pwd)"
  BENCH_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
  policy_name="${XVLA_POLICY_NAME:-X_VLA}"
  yaml_file="${XVLA_DEPLOY_CONFIG:-${SCRIPT_DIR}/deploy.yml}"
fi
UTILS_DIR="${XPL_ROOT}/utils"

echo "[CLIENT] policy=${policy_name}, task=${task_name}, server=${policy_server_ip}:${policy_server_port}"

bash "${UTILS_DIR}/setup_env_client.sh" \
    "${UTILS_DIR}" \
    "${yaml_file}" \
    "${eval_env_conda_env}" \
    "${policy_server_port}" \
    "${bench_name}" \
    "${task_name}" \
    "${env_cfg_type}" \
    "${policy_name}" \
    "${additional_info}" \
    "${BENCH_ROOT}" \
    "${seed}" \
    "${env_gpu_id}" \
    "${policy_server_ip}"