#!/usr/bin/env bash
set -euo pipefail
POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if (($# < 6)); then
    echo 'Usage: train.sh bench_name run_id env_cfg_type action_type seed gpu_id' >&2
    exit 2
fi
[[ "$1" == RoboDojo && "$3" == arx_x5 && ( "$4" == ee || "$4" == joint ) && "$5" == 0 ]] || {
    echo 'Supported profiles are RoboDojo/arx_x5/{ee,joint}/seed0' >&2; exit 2;
}
if [[ "$4" == joint ]]; then
    EXPECTED_REPRESENTATION=joint14_abs
    export DM05_DATASET_ROOT="${DM05_DATASET_ROOT:-${ROBOQUIZ_TRAIN_DATA_ROOT:-${ROBOEXAM_TRAIN_DATA_ROOT:-./data/clean2400}}}"
    export DM05_TRAIN_WORLD_SIZE="${DM05_TRAIN_WORLD_SIZE:-8}"
    export DM05_GLOBAL_BATCH="${DM05_GLOBAL_BATCH:-128}"
    export DM05_MICROBATCH="${DM05_MICROBATCH:-8}"
else
    EXPECTED_REPRESENTATION=ee20_rot6d
fi
export DM05_ACTION_REPRESENTATION="${DM05_ACTION_REPRESENTATION:-$EXPECTED_REPRESENTATION}"
[[ "$DM05_ACTION_REPRESENTATION" == "$EXPECTED_REPRESENTATION" ]] || {
    echo 'action_type and DM05_ACTION_REPRESENTATION disagree' >&2; exit 2;
}
SOURCE_ROOT="$(cd "${POLICY_DIR}/../.." && pwd)"
ROBO_ROOT="$(cd "$SOURCE_ROOT/.." && pwd)"
REGISTRY="$POLICY_DIR/../common/utils/robot/_robot_info.json"
if [[ ! -f "$REGISTRY" ]]; then
    REGISTRY="$SOURCE_ROOT/utils/robot/_robot_info.json"
fi
JOINT_DIM="$(python3 - "$REGISTRY" "$3" <<'PYDIM'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as stream:
    robot = json.load(stream)[sys.argv[2]]
print(sum(robot["arm_dim"]) + sum(robot["ee_dim"]))
PYDIM
)"
[[ "$JOINT_DIM" == 14 ]] || { echo 'Unexpected ARX5 robot registry' >&2; exit 2; }
# EE20 and Joint14 use separate data/processor contracts over the same native trainer.
PYTHON="${OPENDM_PYTHON:-${OPENDM_UV_ENV:-./runs}/bin/python}"
export CUDA_VISIBLE_DEVICES="$6"
export PYTHONPATH="${POLICY_DIR}/opendm:${POLICY_DIR}:$SOURCE_ROOT:$ROBO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export DM05_CHECKPOINT_MODE="${DM05_CHECKPOINT_MODE:-full_state}"
MODE="${DM05_RUN_MODE:-inspect}"
if [[ "$MODE" == inspect ]]; then
    exec "$PYTHON" "${POLICY_DIR}/benchmark2027_train.py"
fi
FLAGS=()
case "$MODE" in
    qualification) FLAGS=(--qualification-steps "${DM05_QUALIFICATION_STEPS:-1}") ;;
    formal) FLAGS=(--formal) ;;
    *) echo 'Unknown DM05_RUN_MODE' >&2; exit 2 ;;
esac
FLAGS+=(--checkpoint-mode "$DM05_CHECKPOINT_MODE")
if [[ -n "${DM05_RESUME_FROM_CHECKPOINT:-}" ]]; then
    FLAGS+=(--resume-from-checkpoint "$DM05_RESUME_FROM_CHECKPOINT")
fi
FLAGS+=(--output "${DM05_OUTPUT:?Required fresh output outside Git}")
IFS=',' read -ra GPUS <<< "$6"
NPROC="${#GPUS[@]}"
exec "$PYTHON" -m torch.distributed.run \
    --nnodes="${NNODES:-1}" --node_rank="${NODE_RANK:-0}" --nproc_per_node="$NPROC" \
    --master_addr="${MASTER_ADDR:-127.0.0.1}" --master_port="${MASTER_PORT:-23456}" \
    --max_restarts=0 "${POLICY_DIR}/benchmark2027_train.py" "${FLAGS[@]}"
