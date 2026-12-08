#!/usr/bin/env bash
# Public Pelican-Sim MV13 inference entry.
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export VENV_BIN="$root/.venv/bin"
export HF_HOME="$root/hf_cache"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
export HF_HUB_OFFLINE=1
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export CKPT_PATH="$root/checkpoints/2b_action_inject_moe_shared_dense_e8k2_from_i2v_mixed140k_uniembodied_ft_13f_s124_mv_fill/iter_000228000/model_ema_bf16.pt"
export ITER=iter_000228000
export JOB_DIR="${CKPT_PATH%/*}"

if [[ ! -r "$CKPT_PATH" || ! -x "$VENV_BIN/python" ]]; then
  printf 'Pelican-Sim MV13 checkpoint or bundled Python is missing under %s\n' "$root" >&2
  exit 1
fi

if [[ "${1:-}" == --check ]]; then
  cd "$root"
  export CUDA_VISIBLE_DEVICES=
  export PATH="$VENV_BIN:$PATH"
  export PYTHONPATH="$root/packages/cosmos-oss:$root/packages/cosmos-cuda:$root/packages/cosmos-gradio:$root"
  "$VENV_BIN/python" examples/action_inject_inference_from_dataset.py --help >/dev/null
  printf 'Pelican-Sim MV13 checkpoint: %s\n' "$CKPT_PATH"
  exit 0
fi

if [[ -z "${OUT_DIR:-}" ]]; then
  OUT_DIR="$(mktemp -d "${TMPDIR:-/tmp}/pelican_sim_mv13.XXXXXXXX")"
elif [[ "$OUT_DIR" != /* ]]; then
  OUT_DIR="$PWD/$OUT_DIR"
fi
export OUT_DIR
export IMAGINAIRE_OUTPUT_ROOT="${IMAGINAIRE_OUTPUT_ROOT:-$OUT_DIR}"
exec "$root/infer_robodojo_mv.sh" "$@"

