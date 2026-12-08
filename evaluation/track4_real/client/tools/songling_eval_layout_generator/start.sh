#!/usr/bin/env bash
set -e

source /opt/ros/noetic/setup.bash
exec python3 "$(dirname "$0")/app.py" --port 5052 "$@"
