#!/usr/bin/env bash
set -euo pipefail

LOCAL_PORT="${TIANYI_ORCHESTRATOR_LOCAL_PORT:-5055}"
REMOTE_PORT="${TIANYI_ORCHESTRATOR_REMOTE_PORT:-5055}"
REMOTE_REPO="${TIANYI_REMOTE_REPO:-/home/nvidia/bmk_infra}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TOOLS_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
SHARED_DIR="$TOOLS_DIR/songling_eval_orchestrator"

run_local() {
    source /opt/ros/jazzy/setup.bash
    exec /usr/bin/python3 "$SCRIPT_DIR/app.py" \
        --host 0.0.0.0 \
        --port "$REMOTE_PORT"
}

if [[ "$(id -un)" == "nvidia" && -d /opt/ros/jazzy ]]; then
    echo "Tianyi Evaluation Orchestrator：http://0.0.0.0:$REMOTE_PORT"
    run_local
fi

TARGET="${TIANYI_EVAL_TARGET:?Set TIANYI_EVAL_TARGET to the Tianyi SSH destination}"

remote_tianyi="$REMOTE_REPO/tools/tianyi_eval_orchestrator"
remote_shared="$REMOTE_REPO/tools/songling_eval_orchestrator"
ssh -o ConnectTimeout=8 "$TARGET" \
    "mkdir -p '$remote_tianyi/tests' '$remote_shared/templates' '$remote_shared/static'"

scp -q -o ConnectTimeout=8 \
    "$SCRIPT_DIR/app.py" \
    "$SCRIPT_DIR/runtime.py" \
    "$SCRIPT_DIR/rosbag_eval.yaml" \
    "$TARGET:$remote_tianyi/"
scp -q -o ConnectTimeout=8 \
    "$SHARED_DIR/app.py" \
    "$SHARED_DIR/core.py" \
    "$SHARED_DIR/tasks.json" \
    "$SHARED_DIR/rosbag_eval.yaml" \
    "$TARGET:$remote_shared/"
scp -q -o ConnectTimeout=8 \
    "$SHARED_DIR/templates/index.html" \
    "$TARGET:$remote_shared/templates/"
scp -q -o ConnectTimeout=8 \
    "$SHARED_DIR/static/app.js" \
    "$SHARED_DIR/static/style.css" \
    "$TARGET:$remote_shared/static/"

remote_command="$(
    printf '%q ' \
        env "PYTHONPATH=$REMOTE_REPO" \
        /usr/bin/python3 "$remote_tianyi/app.py" \
        --host 127.0.0.1 \
        --port "$REMOTE_PORT"
)"

echo "Tianyi Evaluation Orchestrator：http://localhost:$LOCAL_PORT"
echo "远端：$TARGET　录制：本工具独占 ros2 bag record"
echo "按 Ctrl+C 同时关闭 SSH 隧道和远端网页；活动 rollout 会先尝试安全停止。"

exec ssh -tt \
    -o ExitOnForwardFailure=yes \
    -o ConnectTimeout=8 \
    -o ServerAliveInterval=5 \
    -o ServerAliveCountMax=3 \
    -L "$LOCAL_PORT:127.0.0.1:$REMOTE_PORT" \
    "$TARGET" \
    "source /opt/ros/jazzy/setup.bash && exec $remote_command"
