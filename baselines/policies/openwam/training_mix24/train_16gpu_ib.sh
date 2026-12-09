#!/usr/bin/env bash
# Run this command once per node on a 2x8 A800 allocation.
exec 2>&1
set -Eeuo pipefail
trap 'rc=$?; printf "[ERROR] node=%s line=%s exit=%s command=%s\n" "${NODE_RANK:-unset}" "$LINENO" "$rc" "$BASH_COMMAND"' ERR
trap 'rc=$?; printf "[EXIT] node=%s code=%s log=%s\n" "${NODE_RANK:-unset}" "$rc" "${TRAIN_LOG:-not-created}"' EXIT
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export OPENWAM_TASK_ROOT="$HERE"
export OPENWAM_SOURCE="${OPENWAM_SOURCE:-${OPENWAM_SOURCE:-./baselines/third_party_clones/openwam}}"
OPENWAM_VENV="${OPENWAM_VENV:-./runs/openwam}"
PYTHON_BIN="${OPENWAM_PYTHON:-$OPENWAM_VENV/bin/python}"
export OPENWAM_FOUNDATION="${OPENWAM_FOUNDATION:?Set OPENWAM_FOUNDATION to the foundation checkpoint}"
export MIX_DATA="${MIX_DATA:-${ROBOQUIZ_DATA_ROOT:-${ROBOEXAM_DATA_ROOT:-./data}}}"
export OPENWAM_STATS="${OPENWAM_STATS:?Set OPENWAM_STATS to the normalization stats file}"
export OPENWAM_OUTPUT="${OPENWAM_OUTPUT:-${OUTPUT_DIR:-./outputs}}"
export OPENWAM_MICRO="${OPENWAM_MICRO:-4}" OPENWAM_ACCUM="${OPENWAM_ACCUM:-6}" OPENWAM_OPT_STEPS="${OPENWAM_OPT_STEPS:-70000}"
export DATA_WORKERS="${DATA_WORKERS:-2}" DATA_TIMEOUT="${DATA_TIMEOUT:-180}" WANDB_MODE="${WANDB_MODE:-offline}"
export OPENWAM_NO_CHECKPOINTS="${OPENWAM_NO_CHECKPOINTS:-0}"
export OPENWAM_PYAV_LOGGING="${OPENWAM_PYAV_LOGGING:-disabled}"
[[ "$OPENWAM_PYAV_LOGGING" =~ ^(disabled|original)$ ]] || { echo '[STOP] Invalid OPENWAM_PYAV_LOGGING'; exit 2; }
export OPENWAM_TEXT_OFFLOAD="${OPENWAM_TEXT_OFFLOAD:-false}"
NODE_RANK="${NODE_RANK:-${RANK:-}}"; export NODE_RANK
NNODES="${NNODES:-${WORLD_SIZE:-2}}"
[[ "$NNODES" == 2 && "$NODE_RANK" =~ ^[01]$ ]] || { echo '[STOP] Expected 2 nodes and NODE_RANK=0,1'; exit 2; }
: "${MASTER_ADDR:?Platform must supply MASTER_ADDR}"
: "${MASTER_PORT:?Platform must supply MASTER_PORT}"
[[ "$MASTER_PORT" =~ ^[0-9]+$ ]] && (( MASTER_PORT > 0 && MASTER_PORT < 65535 )) || { echo '[STOP] Invalid MASTER_PORT'; exit 2; }
PROBE_PORT="${RDMA_PROBE_MASTER_PORT:-$((MASTER_PORT+1))}"
[[ "$PROBE_PORT" =~ ^[0-9]+$ ]] && (( PROBE_PORT > 0 && PROBE_PORT <= 65535 && PROBE_PORT != MASTER_PORT )) || { echo '[STOP] Invalid probe port'; exit 2; }
[[ "$OPENWAM_MICRO" =~ ^[1-9][0-9]*$ && "$OPENWAM_ACCUM" =~ ^[1-9][0-9]*$ && "$OPENWAM_OPT_STEPS" =~ ^[1-9][0-9]*$ && "$DATA_WORKERS" =~ ^[0-9]+$ && "$DATA_TIMEOUT" =~ ^[1-9][0-9]*$ ]] || { echo '[STOP] Invalid training settings'; exit 2; }
(( 16 * OPENWAM_MICRO * OPENWAM_ACCUM == 384 )) || { echo '[STOP] Require global batch 384'; exit 2; }
(( OPENWAM_OPT_STEPS <= 70000 )) || { echo '[STOP] This recipe supports at most 70000 optimizer updates'; exit 2; }
[[ "$OPENWAM_NO_CHECKPOINTS" == 0 || "$OPENWAM_NO_CHECKPOINTS" == 1 ]] || { echo '[STOP] OPENWAM_NO_CHECKPOINTS must be 0 or 1'; exit 2; }
[[ "$OPENWAM_TEXT_OFFLOAD" == true || "$OPENWAM_TEXT_OFFLOAD" == false ]] || { echo '[STOP] OPENWAM_TEXT_OFFLOAD must be true or false'; exit 2; }
if [[ "$OPENWAM_NO_CHECKPOINTS" == 1 ]]; then
 (( OPENWAM_OPT_STEPS <= 100 )) || { echo '[STOP] No-checkpoint diagnostic limited to 100 optimizer updates'; exit 2; }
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
unset WORLD_SIZE RANK LOCAL_RANK LOCAL_WORLD_SIZE GROUP_RANK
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
printf '[CHECKPOINT] every 5000 optimizer steps; full optimizer states retained; diagnostic_no_checkpoints=%s; W&B=%s\n' "$OPENWAM_NO_CHECKPOINTS" "$WANDB_MODE"
printf '[PYAV] Python logging callback policy=%s; reset before every camera decode\n' "$OPENWAM_PYAV_LOGGING"
if [[ "${DRY_RUN:-0}" == 1 ]]; then
 printf '[DRY RUN] '; printf '%q ' "$PYTHON_BIN" -m torch.distributed.run "${COMMON[@]}" --master_port="$MASTER_PORT" "$HERE/train_entry.py" "${ARGS[@]}"; printf '\n'; exit 0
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
mkdir -p "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" "$HF_HOME" "$HF_HUB_CACHE" "$HF_MODULES_CACHE" "$TORCH_HOME" "$TORCH_EXTENSIONS_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH" "$NUMBA_CACHE_DIR" "$WANDB_CACHE_DIR" "$WANDB_CONFIG_DIR"
printf '[ENV] python=%s graphics=%s rdma=%s cache=%s tmp=%s user_site=disabled\n' "$PYTHON_BIN" "$OPENWAM_GRAPHICS_ROOT" "$RDMA_RUNTIME_ROOT" "$LOG_DIR/cache" "$TMPDIR"
export COSMOS_WORKER_TRACE_ROOT="$OPENWAM_OUTPUT/_diagnostics/node$NODE_RANK/workers"
export TORCH_NCCL_TRACE_BUFFER_SIZE="${TORCH_NCCL_TRACE_BUFFER_SIZE:-2000}" TORCH_NCCL_DUMP_ON_TIMEOUT=1
export TORCH_FR_DUMP_TEMP_FILE="$OPENWAM_OUTPUT/_diagnostics/node$NODE_RANK/nccl_trace_rank_"
"$PYTHON_BIN" "$HERE/check_environment.py"
"$PYTHON_BIN" "$HERE/../../common/mix24_wam/scripts/legacy/rdma_preflight.py" --static
PROBE_DIR="$LOG_DIR/rdma"; mkdir -p "$PROBE_DIR"
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET NCCL_DEBUG_FILE="$PROBE_DIR/nccl_%h_%p.log"
"$PYTHON_BIN" -m torch.distributed.run "${COMMON[@]}" --master_port="$PROBE_PORT" "$HERE/rdma_probe_16gpu.py"
"$PYTHON_BIN" "$HERE/../../common/mix24_wam/scripts/legacy/rdma_preflight.py" --evidence "$PROBE_DIR"
unset NCCL_DEBUG_FILE
export NCCL_DEBUG=WARN
echo '[TRAIN] RDMA verified; starting official OpenWAM-alpha finetuning'
cd "$OPENWAM_SOURCE"
exec "$PYTHON_BIN" -m torch.distributed.run "${COMMON[@]}" --master_port="$MASTER_PORT" "$HERE/train_entry.py" "${ARGS[@]}"
