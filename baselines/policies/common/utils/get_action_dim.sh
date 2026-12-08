#!/bin/bash
set -e

ROOT_DIR="$1"
env_cfg_type="$2"

python3 -c '
import sys, os, json

root_dir = sys.argv[1]
env_cfg_type = sys.argv[2]

registry = os.path.join(root_dir, "baselines", "policies", "common", "utils", "robot", "_robot_info.json")
if not os.path.isfile(registry):
    registry = os.path.join(root_dir, "XPolicyLab", "utils", "robot", "_robot_info.json")
with open(registry, encoding="utf-8") as stream:
    robot_action_dim_info = json.load(stream)[env_cfg_type]

print(sum(robot_action_dim_info["arm_dim"]) + sum(robot_action_dim_info["ee_dim"]))
' "${ROOT_DIR}" "${env_cfg_type}"