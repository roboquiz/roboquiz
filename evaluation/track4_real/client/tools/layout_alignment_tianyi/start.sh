#!/usr/bin/env bash
set -euo pipefail

LOCAL_PORT="${TIANYI_LOCAL_PORT:-5051}"
REMOTE_PORT="${TIANYI_REMOTE_PORT:-5051}"
REMOTE_DIR="${TIANYI_REMOTE_DIR:-/home/nvidia/.local/share/bmk_infra/layout_alignment_tianyi}"
CALIBRATION_DIR="${TIANYI_CALIBRATION_DIR:-/home/nvidia/Documents/camera_calibration}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GRIPPER_URDF="${TIANYI_GRIPPER_URDF:-$SCRIPT_DIR/../../third_party/tianyi2.5_robotiq_URDF/tianyi2.0_robotiq_URDF/urdf/TY25-00-URDF_20260604.urdf}"
GRIPPER_MESH_DIR="${TIANYI_GRIPPER_MESH_DIR:-$(dirname "$GRIPPER_URDF")/../meshes}"

is_local_tianyi() {
    [[ "$(id -un)" == "nvidia" && -d /opt/ros/jazzy ]]
}

data_args=()
if [[ -n "${TIANYI_DATA_DIR:-}" ]]; then
    data_args+=(--data-dir "$TIANYI_DATA_DIR")
    data_args+=(--save-dir "${TIANYI_SAVE_DIR:-$TIANYI_DATA_DIR/marked_images}")
elif [[ -n "${TIANYI_SAVE_DIR:-}" ]]; then
    data_args+=(--save-dir "$TIANYI_SAVE_DIR")
fi

run_app() {
    local host="$1"
    source /opt/ros/jazzy/setup.bash
    exec /usr/bin/python3 "$REMOTE_DIR/app.py" \
        --host "$host" --port "$REMOTE_PORT" \
        "${data_args[@]}" \
        --calibration-dir "$CALIBRATION_DIR" \
        --gripper-urdf "$REMOTE_DIR/gripper.urdf" \
        --gripper-mesh-dir "$REMOTE_DIR/meshes"
}

if is_local_tianyi; then
    mkdir -p "$REMOTE_DIR/meshes"
    cp -f "$SCRIPT_DIR/app.py" "$REMOTE_DIR/app.py"
    cp -f "$GRIPPER_URDF" "$REMOTE_DIR/gripper.urdf"
    cp -f \
        "$GRIPPER_MESH_DIR/inner_l_finger_fine.STL" \
        "$GRIPPER_MESH_DIR/inner_r_finger_fine.STL" \
        "$REMOTE_DIR/meshes/"
    echo "本机天轶对齐工具：http://0.0.0.0:$REMOTE_PORT"
    echo "HDF5 目录未指定时会读取 ~/Documents/configuration.toml。"
    echo "按 Ctrl+C 停止服务。"
    run_app 0.0.0.0
fi

TARGET="${TIANYI_TARGET:?Set TIANYI_TARGET to the Tianyi SSH destination}"

ssh "$TARGET" "mkdir -p '$REMOTE_DIR/meshes'"
scp -q "$SCRIPT_DIR/app.py" "$TARGET:$REMOTE_DIR/app.py"
scp -q "$GRIPPER_URDF" "$TARGET:$REMOTE_DIR/gripper.urdf"
scp -q \
    "$GRIPPER_MESH_DIR/inner_l_finger_fine.STL" \
    "$GRIPPER_MESH_DIR/inner_r_finger_fine.STL" \
    "$TARGET:$REMOTE_DIR/meshes/"

remote_data_args=""
if ((${#data_args[@]})); then
    remote_data_args="$(printf '%q ' "${data_args[@]}")"
fi

echo "天轶对齐工具：http://localhost:$LOCAL_PORT"
echo "按 Ctrl+C 同时关闭 SSH 隧道和远端服务。"

exec ssh -tt \
    -o ExitOnForwardFailure=yes \
    -o ServerAliveInterval=5 \
    -o ServerAliveCountMax=3 \
    -L "$LOCAL_PORT:127.0.0.1:$REMOTE_PORT" \
    "$TARGET" \
    "source /opt/ros/jazzy/setup.bash && exec /usr/bin/python3 '$REMOTE_DIR/app.py' \
        --host 127.0.0.1 --port '$REMOTE_PORT' \
        $remote_data_args \
        --calibration-dir '$CALIBRATION_DIR' \
        --gripper-urdf '$REMOTE_DIR/gripper.urdf' \
        --gripper-mesh-dir '$REMOTE_DIR/meshes'"
