#!/usr/bin/env bash
# Next diagnostic: one uninterrupted 1000-step run on one eight-GPU node.
set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export MIX_STEPS=1000 DEBUG_REPLAY_RANK_BASE=16
export MIX_OUTPUT="${MIX_OUTPUT:-${OUTPUT_DIR:-./outputs} -u +%Y%m%dT%H%M%S)_${HOSTNAME:-node}_$$}"
exec bash "$HERE/debug_8gpu_native.sh"
