#!/usr/bin/env bash
# Shared helper functions for Track 4 real-robot training launchers.

rq_parse_common_flags() {
  DRY_RUN="${ROBOQUIZ_DRY_RUN:-0}"
  PASSTHROUGH_ARGS=()
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --dry-run)
        DRY_RUN=1
        shift
        ;;
      *)
        PASSTHROUGH_ARGS+=("$1")
        shift
        ;;
    esac
  done
}

rq_resolve_nproc() {
  if [[ -n "${NPROC_PER_NODE:-}" ]]; then
    echo "${NPROC_PER_NODE}"
    return
  fi
  if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    awk -F',' '{print NF}' <<<"${CUDA_VISIBLE_DEVICES}"
    return
  fi
  if command -v nvidia-smi >/dev/null 2>&1; then
    local n
    n="$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ')"
    if [[ -n "$n" && "$n" -gt 0 ]]; then
      echo "$n"
      return
    fi
  fi
  echo 1
}

rq_ensure_prepared() {
  local repo_root="$1"
  local prepared_dir="$2"
  local split="${ROBOQUIZ_SPLIT:-songling3}"
  local data_root="${ROBOQUIZ_REAL_TRAIN_DATA_ROOT:-${repo_root}/data/real_train}"
  local py_bin="${PYTHON_BIN:-python3}"

  if [[ -f "${prepared_dir}/train_manifest.json" && -f "${prepared_dir}/prepared_summary.json" ]]; then
    return 0
  fi

  if [[ ! -d "${data_root}" ]]; then
    echo "[real-train] ERROR: Missing prepared directory (${prepared_dir}) and missing raw data root (${data_root})." >&2
    echo "[real-train] Run: python3 scripts/download_data.py --source auto --components real_train" >&2
    echo "[real-train] Then: python3 baselines/policies/common/prepare_real_train.py --data-root <path> --output-dir ${prepared_dir}" >&2
    exit 2
  fi

  local prep_cmd=("${py_bin}" "${repo_root}/baselines/policies/common/prepare_real_train.py"
    --data-root "${data_root}"
    --split "${split}"
    --output-dir "${prepared_dir}")
  if [[ "${ROBOQUIZ_ALLOW_PARTIAL:-0}" == "1" ]]; then
    prep_cmd+=(--allow-partial)
  fi
  if [[ -n "${ROBOQUIZ_TASKS:-}" ]]; then
    # shellcheck disable=SC2206
    prep_cmd+=(--tasks ${ROBOQUIZ_TASKS})
  fi
  echo "[real-train] Preparing manifests & stats into ${prepared_dir}..."
  "${prep_cmd[@]}" >/dev/null
}
