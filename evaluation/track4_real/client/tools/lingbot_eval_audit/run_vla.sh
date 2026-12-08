#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "${LINGBOT_AUDIT_PYTHON:-python3}" "$script_dir/audit.py" --model vla "$@"
