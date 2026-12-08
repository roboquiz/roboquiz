#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

exec python3 "$REPO_ROOT/scripts/download_data.py" \
  --components assets eval_scenes \
  --link-simulator-assets \
  "$@"
