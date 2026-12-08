#!/usr/bin/env bash
set -euo pipefail

LOCAL_PORT="${TIANYI_EVAL_LOCAL_PORT:-5053}"
REMOTE_PORT="${TIANYI_EVAL_REMOTE_PORT:-5053}"
REMOTE_DIR="${TIANYI_EVAL_REMOTE_DIR:-/home/nvidia/.local/share/bmk_infra/tianyi_eval_layout_generator}"
LAYOUT_DIR="${TIANYI_EVAL_LAYOUT_DIR:-/home/nvidia/tianyi_eval_layouts}"
REFERENCE_DIR="${TIANYI_EVAL_REFERENCE_DIR:-/home/nvidia/tianyi_eval_reference_frames}"
TOPIC="${TIANYI_EVAL_TOPIC:-/ob_camera_head/color/image_raw/compressed}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CORE_APP="$SCRIPT_DIR/../songling_eval_layout_generator/app.py"

is_local_tianyi() {
    [[ "$(id -un)" == "nvidia" && -d /opt/ros/jazzy ]]
}

install_app() {
    local destination="$1"
    mkdir -p "$destination"
    cp -f "$SCRIPT_DIR/app.py" "$destination/app.py"
    cp -f "$CORE_APP" "$destination/layout_core.py"
}

run_local_app() {
    local host="$1"
    source /opt/ros/jazzy/setup.bash
    exec /usr/bin/python3 "$REMOTE_DIR/app.py" \
        --host "$host" \
        --port "$REMOTE_PORT" \
        --topic "$TOPIC" \
        --layout-dir "$LAYOUT_DIR" \
        --reference-dir "$REFERENCE_DIR"
}

if is_local_tianyi; then
    install_app "$REMOTE_DIR"
    echo "Tianyi Evaluation Layout Generator：http://0.0.0.0:$REMOTE_PORT"
    echo "按 Ctrl+C 停止服务。"
    run_local_app 0.0.0.0
fi

TARGET="${TIANYI_EVAL_TARGET:?Set TIANYI_EVAL_TARGET to the Tianyi SSH destination}"

ssh -o ConnectTimeout=8 "$TARGET" "mkdir -p '$REMOTE_DIR'"
scp -q -o ConnectTimeout=8 "$SCRIPT_DIR/app.py" "$TARGET:$REMOTE_DIR/app.py"
scp -q -o ConnectTimeout=8 "$CORE_APP" "$TARGET:$REMOTE_DIR/layout_core.py"

remote_command="$(
    printf '%q ' \
        /usr/bin/python3 "$REMOTE_DIR/app.py" \
        --host 127.0.0.1 \
        --port "$REMOTE_PORT" \
        --topic "$TOPIC" \
        --layout-dir "$LAYOUT_DIR" \
        --reference-dir "$REFERENCE_DIR"
)"

echo "Tianyi Evaluation Layout Generator：http://localhost:$LOCAL_PORT"
echo "远端：$TARGET　Topic：$TOPIC　Reference：$REFERENCE_DIR"
echo "按 Ctrl+C 同时关闭 SSH 隧道和远端服务。"

exec ssh -tt \
    -o ExitOnForwardFailure=yes \
    -o ConnectTimeout=8 \
    -o ServerAliveInterval=5 \
    -o ServerAliveCountMax=3 \
    -L "$LOCAL_PORT:127.0.0.1:$REMOTE_PORT" \
    "$TARGET" \
    "source /opt/ros/jazzy/setup.bash && exec $remote_command"
