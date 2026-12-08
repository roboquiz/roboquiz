#!/usr/bin/env bash
# Local-only W&B relay: reads the two existing offline runs, never starts training.
set +x
set -Eeuo pipefail
umask 077
STATE=./upstream_sources
mkdir -p "$STATE"
exec 9>"$STATE/sync.lock"
flock -n 9 || { echo '[STOP] A local Mix24 W&B relay already holds the lock'; exit 2; }
exec > >(tee -a "$STATE/sync.log") 2>&1
trap 'rc=$?; printf "[SYNC EXIT] code=%s\n" "$rc"' EXIT
export http_proxy=http://192.168.48.6:23180 https_proxy=http://192.168.48.6:23180
export HTTP_PROXY="$http_proxy" HTTPS_PROXY="$https_proxy"
export NO_PROXY=localhost,127.0.0.1 no_proxy=localhost,127.0.0.1
export WANDB_MODE=online WANDB_BASE_URL=https://api.wandb.ai
unset WANDB_SERVICE WANDB_RUN_ID WANDB_SWEEP_ID
IFS= read -r WANDB_API_KEY < ${ROBOEXAM_DATA_ROOT:-./data} || [[ -n "${WANDB_API_KEY:-}" ]]
export WANDB_API_KEY
export WANDB_DIR="$STATE" WANDB_CACHE_DIR="$STATE/cache" WANDB_CONFIG_DIR="$STATE/config"
export XDG_CACHE_HOME="$STATE/xdg_cache" XDG_CONFIG_HOME="$STATE/xdg_config"
mkdir -p "$WANDB_CACHE_DIR" "$WANDB_CONFIG_DIR" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME"
PYTHON=./upstream_sources
OPENWAM_RUN=${OUTPUT_DIR:-./outputs}
FASTWAM_RUN=${OUTPUT_DIR:-./outputs}
[[ -s "$OPENWAM_RUN/run-ybs0ll0r.wandb" && -s "$FASTWAM_RUN/run-7wg37ky9.wandb" ]]
echo '[SYNC START] Existing offline runs -> W&B; live relay only; training remains untouched'
"$PYTHON" -m wandb beta sync --live --yes -n 2 \
  --entity windwhisper-the-university-of-hong-kong \
  "$OPENWAM_RUN" "$FASTWAM_RUN"
