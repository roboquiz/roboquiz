#!/usr/bin/env bash
# Run once per node on a 2x8 A800 allocation. Independent diagnostic outputs.
exec 2>&1
set -Eeuo pipefail
debug_error() {
 local rc="$1" line="$2"
 printf '[ERROR] node=%s line=%s exit=%s\n' "${NODE_RANK:-unset}" "$line" "$rc"
 if [[ -n "${OW_DEBUG_JOB:-}" && -n "${PYTHON_BIN:-}" ]]; then
  "$PYTHON_BIN" "$HERE/debug_report.py" --bootstrap-failure "$OW_DEBUG_JOB" "${NODE_RANK:-unset}" "$line" "$rc" || true
  "$PYTHON_BIN" "$HERE/debug_report.py" "$OW_DEBUG_JOB" || true
 fi
}
trap 'debug_error "$?" "$LINENO"' ERR
trap 'rc=$?; printf "[EXIT] node=%s code=%s log=%s\n" "${NODE_RANK:-unset}" "$rc" "${TRAIN_LOG:-not-created}"' EXIT
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export OPENWAM_TASK_ROOT="$HERE"
export OPENWAM_SOURCE="${OPENWAM_SOURCE:-${OPENWAM_SOURCE:-./baselines/third_party_clones/openwam}}"
OPENWAM_VENV="${OPENWAM_VENV:-./runs/openwam}"
PYTHON_BIN="${OPENWAM_PYTHON:-$OPENWAM_VENV/bin/python}"
export OPENWAM_FOUNDATION="${OPENWAM_FOUNDATION:?Set OPENWAM_FOUNDATION to the foundation checkpoint}"
export MIX_DATA="${MIX_DATA:-${ROBOQUIZ_DATA_ROOT:-${ROBOEXAM_DATA_ROOT:-./data}}}"
export OPENWAM_STATS="${OPENWAM_STATS:?Set OPENWAM_STATS to the normalization stats file}"
export OW_DEBUG_STEPS="${OW_DEBUG_STEPS:-250}" OW_DEBUG_DATA_STEPS="${OW_DEBUG_DATA_STEPS:-250}" OW_DEBUG_FIXED_STEPS="${OW_DEBUG_FIXED_STEPS:-250}"
export OW_DEBUG_CHECKPOINT="${OW_DEBUG_CHECKPOINT:-1}" OW_DEBUG_WARN="${OW_DEBUG_WARN:-30}" OW_DEBUG_HARD="${OW_DEBUG_HARD:-180}"
export OW_DEBUG_MP_CONTEXT="${OW_DEBUG_MP_CONTEXT:-fork}" OW_DEBUG_COMM_ITERS="${OW_DEBUG_COMM_ITERS:-5}"
export OW_DEBUG_PLAN="${OW_DEBUG_PLAN:-full}" OPENWAM_PYAV_LOGGING="${OPENWAM_PYAV_LOGGING:-disabled}"
export OW_DEBUG_CAPTURE_GRACE="${OW_DEBUG_CAPTURE_GRACE:-30}" OW_DEBUG_STAGE_TIMEOUT="${OW_DEBUG_STAGE_TIMEOUT:-5400}"
export COSMOS_PYSPY="${COSMOS_PYSPY:-${WORK_ROOT:-./upstream_sources}/runtimes/robodojo-debug-tools/bin/py-spy}"
export OPENWAM_MICRO="${OPENWAM_MICRO:-4}" OPENWAM_ACCUM="${OPENWAM_ACCUM:-6}" OPENWAM_OPT_STEPS="$OW_DEBUG_STEPS"
export DATA_WORKERS="${DATA_WORKERS:-2}" DATA_TIMEOUT="${DATA_TIMEOUT:-180}" WANDB_MODE="${WANDB_MODE:-offline}"
export OPENWAM_NO_CHECKPOINTS=1
export OPENWAM_TEXT_OFFLOAD="${OPENWAM_TEXT_OFFLOAD:-false}"
NODE_RANK="${NODE_RANK:-${RANK:-}}"; export NODE_RANK
NNODES="${NNODES:-${WORLD_SIZE:-2}}"
[[ "$NNODES" == 2 && "$NODE_RANK" =~ ^[01]$ ]] || { echo '[STOP] Expected 2 nodes and NODE_RANK=0,1'; exit 2; }
: "${MASTER_ADDR:?Platform must supply MASTER_ADDR}"
: "${MASTER_PORT:?Platform must supply MASTER_PORT}"
[[ "$MASTER_PORT" =~ ^[0-9]+$ ]] && (( MASTER_PORT > 0 && MASTER_PORT <= 65530 )) || { echo '[STOP] MASTER_PORT must leave room for 5 diagnostic ports'; exit 2; }
export OW_DEBUG_JOB="${OW_DEBUG_OUTPUT_ROOT:-${OUTPUT_DIR:-./outputs}}"
export OPENWAM_OUTPUT="$OW_DEBUG_JOB/artifacts"
PROBE_PORT="${RDMA_PROBE_MASTER_PORT:-$((MASTER_PORT+1))}"
[[ "$PROBE_PORT" =~ ^[0-9]+$ ]] && (( PROBE_PORT > 0 && PROBE_PORT <= 65535 && PROBE_PORT != MASTER_PORT )) || { echo '[STOP] Invalid probe port'; exit 2; }
[[ "$OPENWAM_MICRO" =~ ^[1-9][0-9]*$ && "$OPENWAM_ACCUM" =~ ^[1-9][0-9]*$ && "$OPENWAM_OPT_STEPS" =~ ^[1-9][0-9]*$ && "$DATA_WORKERS" =~ ^[0-9]+$ && "$DATA_TIMEOUT" =~ ^[1-9][0-9]*$ ]] || { echo '[STOP] Invalid training settings'; exit 2; }
(( 16 * OPENWAM_MICRO * OPENWAM_ACCUM == 384 )) || { echo '[STOP] Require global batch 384'; exit 2; }
for value in "$OW_DEBUG_STEPS" "$OW_DEBUG_DATA_STEPS" "$OW_DEBUG_FIXED_STEPS"; do
 [[ "$value" =~ ^[1-9][0-9]*$ ]] && (( value <= 1000 )) || { echo '[STOP] Debug stage steps must be 1..1000'; exit 2; }
done
[[ "$OW_DEBUG_CHECKPOINT" =~ ^[01]$ && "$OW_DEBUG_MP_CONTEXT" =~ ^(fork|spawn)$ ]] || { echo '[STOP] Invalid checkpoint/context setting'; exit 2; }
[[ "$OW_DEBUG_PLAN" =~ ^(full|data|data-real)$ && "$OPENWAM_PYAV_LOGGING" =~ ^(disabled|original)$ ]] || { echo '[STOP] Invalid plan/PyAV policy'; exit 2; }
[[ -x "$COSMOS_PYSPY" ]] || { echo "[STOP] Missing native profiler: $COSMOS_PYSPY"; exit 2; }
[[ "$OPENWAM_NO_CHECKPOINTS" == 0 || "$OPENWAM_NO_CHECKPOINTS" == 1 ]] || { echo '[STOP] OPENWAM_NO_CHECKPOINTS must be 0 or 1'; exit 2; }
[[ "$OPENWAM_TEXT_OFFLOAD" == true || "$OPENWAM_TEXT_OFFLOAD" == false ]] || { echo '[STOP] OPENWAM_TEXT_OFFLOAD must be true or false'; exit 2; }
if [[ "$OPENWAM_NO_CHECKPOINTS" == 1 ]]; then
 [[ -z "${OPENWAM_RESUME_DIR:-}" ]] || { echo '[STOP] No-checkpoint diagnostic cannot resume an existing run'; exit 2; }
fi
for file in "$PYTHON_BIN" "$OPENWAM_SOURCE/scripts/train.py" "$OPENWAM_FOUNDATION/config.yaml" "$OPENWAM_FOUNDATION/checkpoint_step_154000.safetensors" "$OPENWAM_FOUNDATION/tokenizer/google/umt5-xxl/spiece.model" "$MIX_DATA/COMPLETE.json" "$MIX_DATA/meta/consumption_stats_ee20_affine.v1.json" "$OPENWAM_STATS"; do
 [[ -f "$file" ]] || { echo "[STOP] Missing required asset: $file"; exit 2; }
done
[[ "$(stat -c %s "$OPENWAM_FOUNDATION/checkpoint_step_154000.safetensors")" == 24813767464 ]] || { echo '[STOP] Foundation checkpoint size mismatch'; exit 2; }
export http_proxy="${COSMOS_HTTP_PROXY:-${http_proxy:-${HTTP_PROXY:-}}}" https_proxy="${COSMOS_HTTPS_PROXY:-${https_proxy:-${HTTPS_PROXY:-}}}"
export HTTP_PROXY="$http_proxy" HTTPS_PROXY="$https_proxy"
export NO_PROXY="${NO_PROXY:+$NO_PROXY,}localhost,127.0.0.1,$MASTER_ADDR"; export no_proxy="$NO_PROXY"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false HYDRA_FULL_ERROR=1
unset PYTHONPATH LD_PRELOAD
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export RDMA_RUNTIME_ROOT="${RDMA_RUNTIME_ROOT:-${WORK_ROOT:-./upstream_sources}/runtimes/rdma-core-ubuntu2204-v1}"
export RDMAV_DRIVERS="$RDMA_RUNTIME_ROOT/lib/libmlx5"
OPENWAM_GRAPHICS_ROOT="$("$PYTHON_BIN" "$HERE/graphics_runtime.py")"
export OPENWAM_GRAPHICS_ROOT
export LD_LIBRARY_PATH="$OPENWAM_VENV/lib/python3.12/site-packages/nvidia/cudnn/lib:$RDMA_RUNTIME_ROOT/lib:$OPENWAM_GRAPHICS_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export NCCL_NET=IB NCCL_NET_PLUGIN=none NCCL_IB_DISABLE=0
export NCCL_IB_HCA="${NCCL_IB_HCA:-=mlx5_1,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7,mlx5_8}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-=eth0}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
export OPENWAM_TEXT_CACHE=1 OPENWAM_FAST_INPUT=1
unset WORLD_SIZE RANK LOCAL_RANK LOCAL_WORLD_SIZE GROUP_RANK COSMOS_WORKER_TRACE_ROOT
COMMON=(--nnodes=2 --node_rank="$NODE_RANK" --nproc_per_node=8 --master_addr="$MASTER_ADDR")
MICRO_STEPS="$((OPENWAM_OPT_STEPS * OPENWAM_ACCUM))"
SAVE_MICRO="$((5000 * OPENWAM_ACCUM))"
ARGS=(model=dual_system dataloader=robodojo dataloader.type=mix24_sdk_ee20
 "dataloader.dataset_dir=$MIX_DATA" "+dataloader.source_stats_path=$MIX_DATA/meta/consumption_stats_ee20_affine.v1.json"
 "+dataloader.normalization_stats_path=$OPENWAM_STATS" dataloader.normalize_mode=min-max dataloader.unify_action=true
 'dataloader.unify_action_map=["0-9","34-43"]' dataloader.num_frames=33 dataloader.video_stride=4 dataloader.color_jitter.enabled=false
 model.architecture.action_dim=80 model.architecture.state_dim=80 model.architecture.variant=joint_self_attn
 model.architecture.attention_mask_mode=mutual training.speed_preset=null training.num_epochs=null
 "training.batch_size=$OPENWAM_MICRO" "training.gradient_accumulation_steps=$OPENWAM_ACCUM" "training.max_steps=$MICRO_STEPS"
 "training.dataset_num_workers=$DATA_WORKERS" training.learning_rate=0.0001 training.weight_decay=0.01
 training.adam_betas='[0.9,0.95]' training.mixed_precision=bf16 training.zero_stage=2
 "training.text_encoder_offload=$OPENWAM_TEXT_OFFLOAD"
 training.use_gradient_checkpointing=true training.lr_scheduler=cosine training.warmup_ratio=0.05 training.lr_min_ratio=0.01
 "training.save_steps=$SAVE_MICRO" training.save_full_states_for_resume=true training.keep_last_k_ckpts=15
 "training.output_path=$OPENWAM_OUTPUT" "project.output_dir=$OPENWAM_OUTPUT/_hydra" project.seed=42
 project.wandb.project=openwam-mix24-alpha project.wandb.run_name=alpha-mix24-16gpu-gb384
 hydra.output_subdir=null "hydra.run.dir=$OPENWAM_OUTPUT/_hydra")
if [[ "$OPENWAM_NO_CHECKPOINTS" == 1 ]]; then
 ARGS+=(training.save_steps=0 training.save_full_states_for_resume=false)
fi
if [[ -n "${OPENWAM_RESUME_DIR:-}" ]]; then
 [[ -f "$OPENWAM_RESUME_DIR/config.yaml" ]] || { echo '[STOP] Resume run config missing'; exit 2; }
 ARGS+=(training.finetune_ckpt_path=null "training.resume_ckpt_path=$OPENWAM_RESUME_DIR")
else
 ARGS+=("training.finetune_ckpt_path=$OPENWAM_FOUNDATION" training.resume_ckpt_path=null)
fi
printf '[BOOT] OpenWAM-alpha foundation -> Mix24; nodes=2 GPUs/node=8 micro=%s accum=%s GB=384 opt_steps=%s (micro=%s) workers/gpu=%s data_timeout=%ss text_offload=%s\n' "$OPENWAM_MICRO" "$OPENWAM_ACCUM" "$OPENWAM_OPT_STEPS" "$MICRO_STEPS" "$DATA_WORKERS" "$DATA_TIMEOUT" "$OPENWAM_TEXT_OFFLOAD"
printf '[ASSETS] foundation=%s data=%s stats=%s output=%s\n' "$OPENWAM_FOUNDATION" "$MIX_DATA" "$OPENWAM_STATS" "$OPENWAM_OUTPUT"
printf '[DEBUG PLAN] environment/native preflight -> RDMA stress -> data=%s updates' "$OW_DEBUG_DATA_STEPS"
if [[ "$OW_DEBUG_PLAN" == full ]]; then
 printf ' -> fixed=%s updates + checkpoint roundtrip=%s' "$OW_DEBUG_FIXED_STEPS" "$OW_DEBUG_CHECKPOINT"
fi
if [[ "$OW_DEBUG_PLAN" != data ]]; then
 printf ' -> real=%s updates' "$OW_DEBUG_STEPS"
fi
printf '; profiler=%s\n' "$COSMOS_PYSPY"
printf '[DEBUG SELECTION] plan=%s PyAV_python_callback=%s; fork/workers/batch/LR unchanged\n' "$OW_DEBUG_PLAN" "$OPENWAM_PYAV_LOGGING"
if [[ "$OW_DEBUG_PLAN" == full && "$OW_DEBUG_CHECKPOINT" == 1 ]]; then
 echo '[DISK] Checkpoint roundtrip writes one full model+optimizer copy; allow at least 150GB quota. It is saved only under this debug campaign, never over production checkpoints.'
fi
if [[ "${DRY_RUN:-0}" == 1 ]]; then
 printf '[DRY RUN] '; printf '%q ' "$PYTHON_BIN" -m torch.distributed.run "${COMMON[@]}" --master_port="$MASTER_PORT" "$HERE/debug_entry.py" "${ARGS[@]}"; printf '\n'; exit 0
fi
mkdir -p "$OPENWAM_OUTPUT/_launch/node$NODE_RANK"
LOG_DIR="$(mktemp -d "$OPENWAM_OUTPUT/_launch/node$NODE_RANK/run.XXXXXX")"
TRAIN_LOG="$LOG_DIR/train.log"
exec > >(tee -a "$TRAIN_LOG") 2>&1
printf '[LOG] %s\n' "$TRAIN_LOG"
export WANDB_DIR="$OPENWAM_OUTPUT"
export XDG_CACHE_HOME="$LOG_DIR/cache/xdg" XDG_CONFIG_HOME="$LOG_DIR/cache/config" XDG_DATA_HOME="$LOG_DIR/cache/data"
export HF_HOME="$LOG_DIR/cache/huggingface" HF_HUB_CACHE="$LOG_DIR/cache/huggingface/hub" HF_MODULES_CACHE="$LOG_DIR/cache/huggingface/modules"
export TORCH_HOME="$LOG_DIR/cache/torch" TORCH_EXTENSIONS_DIR="$LOG_DIR/cache/torch_extensions" TORCHINDUCTOR_CACHE_DIR="$LOG_DIR/cache/torchinductor" TRITON_CACHE_DIR="$LOG_DIR/cache/triton"
export CUDA_CACHE_PATH="$LOG_DIR/cache/cuda" NUMBA_CACHE_DIR="$LOG_DIR/cache/numba" WANDB_CACHE_DIR="$LOG_DIR/cache/wandb" WANDB_CONFIG_DIR="$LOG_DIR/cache/wandb_config"
# Python multiprocessing creates AF_UNIX sockets inside TMPDIR. A long shared
# output path exceeds Linux's socket path limit and silently stalls the queue.
# Use a private, short node-local directory; long-lived caches remain shared.
export TMPDIR="$(mktemp -d /tmp/ow.XXXXXX)"
DEBUG_LOCAL_ROOT="$TMPDIR"
mkdir -p "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" "$HF_HOME" "$HF_HUB_CACHE" "$HF_MODULES_CACHE" "$TORCH_HOME" "$TORCH_EXTENSIONS_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH" "$NUMBA_CACHE_DIR" "$WANDB_CACHE_DIR" "$WANDB_CONFIG_DIR"
printf '[ENV] python=%s graphics=%s rdma=%s cache=%s tmp=%s user_site=disabled\n' "$PYTHON_BIN" "$OPENWAM_GRAPHICS_ROOT" "$RDMA_RUNTIME_ROOT" "$LOG_DIR/cache" "$TMPDIR"
unset COSMOS_WORKER_TRACE_ROOT
export TORCH_FR_BUFFER_SIZE=5000 TORCH_NCCL_TRACE_BUFFER_SIZE=5000 TORCH_NCCL_DUMP_ON_TIMEOUT=1
export TORCH_FR_DUMP_TEMP_FILE="$OPENWAM_OUTPUT/_diagnostics/node$NODE_RANK/nccl_trace_rank_"
mkdir -p "$OPENWAM_OUTPUT/_diagnostics/node$NODE_RANK"
"$PYTHON_BIN" "$HERE/debug_report.py" --environment "$LOG_DIR/environment.json"
"$PYTHON_BIN" "$HERE/../../common/mix24_wam/scripts/native_worker_capture.py" "$LOG_DIR/native_capture_preflight.txt"

run_stage() {
 local stage="$1" steps="$2" port="$3"
 export OW_DEBUG_STAGE="$stage" OW_DEBUG_LOCAL="$DEBUG_LOCAL_ROOT/$stage" OW_DEBUG_SHARED="$LOG_DIR/evidence/$stage"
 export TMPDIR="$OW_DEBUG_LOCAL"
 mkdir -p "$OW_DEBUG_LOCAL" "$OW_DEBUG_SHARED"
 printf '[STAGE START] node=%s stage=%s local=%s evidence=%s\n' "$NODE_RANK" "$stage" "$OW_DEBUG_LOCAL" "$OW_DEBUG_SHARED"
 local command
 if [[ "$stage" == preflight ]]; then
  command=(env RANK="$((NODE_RANK*8))" "$PYTHON_BIN" "$HERE/debug_entry.py")
 elif [[ "$stage" == communication ]]; then
  command=("$PYTHON_BIN" -m torch.distributed.run "${COMMON[@]}" --master_port="$port" "$HERE/debug_entry.py")
 elif [[ "$stage" == rdma ]]; then
  command=("$PYTHON_BIN" -m torch.distributed.run "${COMMON[@]}" --master_port="$port" "$HERE/rdma_probe_16gpu.py")
 else
  command=("$PYTHON_BIN" -m torch.distributed.run "${COMMON[@]}" --master_port="$port" "$HERE/debug_entry.py" "${ARGS[@]}"
   "training.max_steps=$((steps*OPENWAM_ACCUM))" "training.output_path=$OW_DEBUG_JOB/artifacts/$stage"
   "project.output_dir=$OW_DEBUG_JOB/artifacts/$stage/_hydra" "hydra.run.dir=$OW_DEBUG_JOB/artifacts/$stage/_hydra")
 fi
 if "$PYTHON_BIN" "$HERE/debug_supervisor.py" "${command[@]}"; then
  echo "[STAGE PASS] node=$NODE_RANK stage=$stage"
 else
  local rc=$?
  "$PYTHON_BIN" "$HERE/debug_report.py" "$OW_DEBUG_JOB" || true
  exit "$rc"
 fi
}

run_stage preflight 1 "$MASTER_PORT"
"$PYTHON_BIN" "$HERE/../../common/mix24_wam/scripts/legacy/rdma_preflight.py" --static
PROBE_DIR="$LOG_DIR/rdma"; mkdir -p "$PROBE_DIR"
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET NCCL_DEBUG_FILE="$PROBE_DIR/nccl_%h_%p.log"
run_stage rdma 1 "$PROBE_PORT"
"$PYTHON_BIN" "$HERE/../../common/mix24_wam/scripts/legacy/rdma_preflight.py" --evidence "$PROBE_DIR"
unset NCCL_DEBUG_FILE
export NCCL_DEBUG=WARN
cd "$OPENWAM_SOURCE"
run_stage communication 1 "$((MASTER_PORT+2))"
run_stage data "$OW_DEBUG_DATA_STEPS" "$((MASTER_PORT+3))"
if [[ "$OW_DEBUG_PLAN" == full ]]; then
 run_stage fixed "$OW_DEBUG_FIXED_STEPS" "$((MASTER_PORT+4))"
fi
if [[ "$OW_DEBUG_PLAN" != data ]]; then
 run_stage real "$OW_DEBUG_STEPS" "$((MASTER_PORT+5))"
fi
"$PYTHON_BIN" "$HERE/debug_report.py" "$OW_DEBUG_JOB"
echo '[DEBUG DONE] All selected controls passed; this is not proof a rare stall cannot recur'
