#!/usr/bin/env bash
# Scheduler runs once on each of 2 nodes, 8 GPUs/node.
exec 2>&1
set -Eeuo pipefail
trap 'rc=$?; printf "[ERROR] node=%s line=%s exit=%s command=%s\n" "${NODE_RANK:-unset}" "$LINENO" "$rc" "$BASH_COMMAND"' ERR
trap 'rc=$?; printf "[EXIT] node=%s code=%s log=%s\n" "${NODE_RANK:-unset}" "$rc" "${TRAIN_LOG:-not-created}"' EXIT
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export FASTWAM_SOURCE="${FASTWAM_SOURCE:-${FASTWAM_SOURCE:-./baselines/third_party_clones/fastwam}}"
FASTWAM_VENV="${FASTWAM_VENV:-./runs/fastwam}"
PYTHON_BIN="${FASTWAM_PYTHON:-$FASTWAM_VENV/bin/python}"
export DIFFSYNTH_MODEL_BASE_PATH="${DIFFSYNTH_MODEL_BASE_PATH:?Set DIFFSYNTH_MODEL_BASE_PATH to the model directory}"
export FASTWAM_ACTION_DIT="${FASTWAM_ACTION_DIT:-$DIFFSYNTH_MODEL_BASE_PATH/ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt}"
export MIX_DATA="${MIX_DATA:-${ROBOQUIZ_DATA_ROOT:-${ROBOEXAM_DATA_ROOT:-./data}}}"
export FASTWAM_OUTPUT="${FASTWAM_OUTPUT:-${OUTPUT_DIR:-./outputs}}"
export FASTWAM_MICRO="${FASTWAM_MICRO:-4}" FASTWAM_ACCUM="${FASTWAM_ACCUM:-6}" FASTWAM_STEPS="${FASTWAM_STEPS:-70000}"
export DATA_WORKERS="${DATA_WORKERS:-2}" WANDB_MODE="${WANDB_MODE:-offline}"
export FASTWAM_DATA_TIMEOUT="${FASTWAM_DATA_TIMEOUT:-180}"
export FASTWAM_NO_CHECKPOINTS="${FASTWAM_NO_CHECKPOINTS:-0}"
export FASTWAM_PYAV_LOGGING="${FASTWAM_PYAV_LOGGING:-disabled}"
[[ "$FASTWAM_PYAV_LOGGING" =~ ^(disabled|original)$ ]] || { echo '[STOP] Invalid FASTWAM_PYAV_LOGGING'; exit 2; }
NODE_RANK="${NODE_RANK:-${RANK:-}}"; export NODE_RANK
NNODES="${NNODES:-${WORLD_SIZE:-2}}"
[[ "$NNODES" == 2 && "$NODE_RANK" =~ ^[01]$ ]] || { echo '[STOP] Expected two nodes, NODE_RANK/RANK=0,1'; exit 2; }
: "${MASTER_ADDR:?Scheduler must set MASTER_ADDR}"
: "${MASTER_PORT:?Scheduler must set MASTER_PORT}"
[[ "$MASTER_PORT" =~ ^[0-9]+$ ]] && (( MASTER_PORT > 0 && MASTER_PORT < 65535 )) || { echo '[STOP] Invalid MASTER_PORT'; exit 2; }
PROBE_PORT="${RDMA_PROBE_MASTER_PORT:-$((MASTER_PORT+1))}"
[[ "$PROBE_PORT" =~ ^[0-9]+$ ]] && (( PROBE_PORT > 0 && PROBE_PORT <= 65535 && PROBE_PORT != MASTER_PORT )) || { echo '[STOP] Invalid RDMA probe port'; exit 2; }
[[ "$FASTWAM_MICRO" =~ ^[1-9][0-9]*$ && "$FASTWAM_ACCUM" =~ ^[1-9][0-9]*$ && "$FASTWAM_STEPS" =~ ^[1-9][0-9]*$ && "$DATA_WORKERS" =~ ^[0-9]+$ ]] || { echo '[STOP] Invalid batch/steps/workers'; exit 2; }
(( 16 * FASTWAM_MICRO * FASTWAM_ACCUM == 384 && FASTWAM_STEPS <= 70000 )) || { echo '[STOP] Require GB384 and steps <= 70000'; exit 2; }
[[ "$FASTWAM_NO_CHECKPOINTS" == 0 || "$FASTWAM_NO_CHECKPOINTS" == 1 ]] || { echo '[STOP] Invalid FASTWAM_NO_CHECKPOINTS'; exit 2; }
if [[ "$FASTWAM_NO_CHECKPOINTS" == 1 ]]; then
 (( FASTWAM_STEPS <= 100 )) || { echo '[STOP] No-checkpoint diagnostics are limited to 100 steps'; exit 2; }
 [[ -z "${FASTWAM_RESUME_STATE:-}" ]] || { echo '[STOP] No-checkpoint diagnostics cannot resume'; exit 2; }
fi
MODEL_DIR="$DIFFSYNTH_MODEL_BASE_PATH/Wan-AI/Wan2.2-TI2V-5B"
COMMON_DIR="$DIFFSYNTH_MODEL_BASE_PATH/DiffSynth-Studio/Wan-Series-Converted-Safetensors"
TOKEN_DIR="$DIFFSYNTH_MODEL_BASE_PATH/Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl"
for file in "$PYTHON_BIN" "$FASTWAM_SOURCE/scripts/train.py" "$FASTWAM_SOURCE/scripts/accelerate_configs/accelerate_zero1_ds.yaml" "$FASTWAM_ACTION_DIT" "$MODEL_DIR/diffusion_pytorch_model-00001-of-00003.safetensors" "$MODEL_DIR/diffusion_pytorch_model-00002-of-00003.safetensors" "$MODEL_DIR/diffusion_pytorch_model-00003-of-00003.safetensors" "$COMMON_DIR/Wan2.2_VAE.safetensors" "$COMMON_DIR/models_t5_umt5-xxl-enc-bf16.safetensors" "$TOKEN_DIR/tokenizer.json" "$MIX_DATA/COMPLETE.json" "$MIX_DATA/meta/consumption_stats_ee20_affine.v1.json"; do
 [[ -f "$file" && -s "$file" ]] || { echo "[STOP] Missing/empty required asset: $file"; exit 2; }
done
# Cloud nodes do not activate this conda environment. Keep child executables
# on the same environment as the explicit Python interpreter.
export PATH="$(dirname "$PYTHON_BIN"):$PATH"
export http_proxy="${COSMOS_HTTP_PROXY:-${http_proxy:-${HTTP_PROXY:-}}}" https_proxy="${COSMOS_HTTPS_PROXY:-${https_proxy:-${HTTPS_PROXY:-}}}"
export HTTP_PROXY="$http_proxy" HTTPS_PROXY="$https_proxy"
export NO_PROXY="${NO_PROXY:+$NO_PROXY,}localhost,127.0.0.1,$MASTER_ADDR"; export no_proxy="$NO_PROXY"
export DIFFSYNTH_SKIP_DOWNLOAD=true HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false HYDRA_FULL_ERROR=1
unset PYTHONPATH LD_PRELOAD
export PYTHONPATH="$HERE:$FASTWAM_SOURCE/src"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export RDMA_RUNTIME_ROOT="${RDMA_RUNTIME_ROOT:-${WORK_ROOT:-./upstream_sources}/runtimes/rdma-core-ubuntu2204-v1}"
export RDMAV_DRIVERS="$RDMA_RUNTIME_ROOT/lib/libmlx5"
FASTWAM_GRAPHICS_ROOT="$("$PYTHON_BIN" "$HERE/../../openwam/training_mix24/graphics_runtime.py")"
export FASTWAM_GRAPHICS_ROOT
export LD_LIBRARY_PATH="$FASTWAM_VENV/lib:$RDMA_RUNTIME_ROOT/lib:$FASTWAM_GRAPHICS_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export NCCL_NET=IB NCCL_NET_PLUGIN=none NCCL_IB_DISABLE=0
export NCCL_IB_HCA="${NCCL_IB_HCA:-=mlx5_1,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7,mlx5_8}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-=eth0}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
unset WORLD_SIZE RANK LOCAL_RANK LOCAL_WORLD_SIZE GROUP_RANK
ARGS=(task=robotwin_uncond_3cam_384_1e-4 "output_dir=$FASTWAM_OUTPUT" "batch_size=$FASTWAM_MICRO"
 "gradient_accumulation_steps=$FASTWAM_ACCUM" "max_steps=$FASTWAM_STEPS" "num_workers=$DATA_WORKERS"
 model.load_text_encoder=true "model.action_dit_pretrained_path=$FASTWAM_ACTION_DIT"
 data.train.processor.action_output_dim=20 data.train.processor.proprio_output_dim=20
 learning_rate=0.0001 lr_scheduler_type=cosine weight_decay=0.01 num_epochs=5
 save_every=5000 eval_every=0 log_every=10 mixed_precision=bf16 seed=42
 wandb.enabled=true "wandb.mode=$WANDB_MODE" wandb.project=fastwam-mix24 wandb.name=fastwam-mix24-16gpu-gb384)
if [[ -n "${FASTWAM_RESUME_STATE:-}" ]]; then
 [[ -f "$FASTWAM_RESUME_STATE/trainer_state.json" ]] || { echo '[STOP] Missing resume trainer_state.json'; exit 2; }
 ARGS+=("resume=$FASTWAM_RESUME_STATE")
elif [[ -f "$FASTWAM_OUTPUT/config.yaml" ]]; then
 echo '[STOP] Existing run configuration; set FASTWAM_RESUME_STATE or choose a different FASTWAM_OUTPUT'; exit 2
fi
LAUNCH=("$PYTHON_BIN" -m accelerate.commands.launch --config_file "$FASTWAM_SOURCE/scripts/accelerate_configs/accelerate_zero1_ds.yaml"
 --num_machines=2 --num_processes=16 --machine_rank="$NODE_RANK" --main_process_ip="$MASTER_ADDR" --main_process_port="$MASTER_PORT"
 --deepspeed_multinode_launcher=standard --same_network "$HERE/train_entry.py" "${ARGS[@]}")
printf '[BOOT] official FastWAM Wan2.2+ActionDiT -> Mix24; 2x8 micro=%s accum=%s GB384 optimizer_steps=%s; local frozen T5, 9f, EE20\n' "$FASTWAM_MICRO" "$FASTWAM_ACCUM" "$FASTWAM_STEPS"
printf '[ASSETS] code=%s model=%s action_dit=%s data=%s output=%s\n' "$FASTWAM_SOURCE" "$DIFFSYNTH_MODEL_BASE_PATH" "$FASTWAM_ACTION_DIT" "$MIX_DATA" "$FASTWAM_OUTPUT"
printf '[SCHEDULE] cosine warmup=2000 optimizer steps, 1%% floor reached at 40000 and held; full checkpoint every 5000; W&B=%s; no validation split\n' "$WANDB_MODE"
printf '[PYAV] Python logging callback policy=%s; reset before every camera decode\n' "$FASTWAM_PYAV_LOGGING"
if [[ "${DRY_RUN:-0}" == 1 ]]; then printf '[DRY RUN] '; printf '%q ' "${LAUNCH[@]}"; printf '\n'; exit 0; fi
mkdir -p "$FASTWAM_OUTPUT/_launch/node$NODE_RANK"
LOG_DIR="$(mktemp -d "$FASTWAM_OUTPUT/_launch/node$NODE_RANK/run.XXXXXX")"
TRAIN_LOG="$LOG_DIR/train.log"
exec > >(tee -a "$TRAIN_LOG") 2>&1
printf '[LOG] %s\n' "$TRAIN_LOG"
export TMPDIR="$(mktemp -d /tmp/fw.XXXXXX)"
export HF_HOME="$LOG_DIR/cache/huggingface" XDG_CACHE_HOME="$LOG_DIR/cache/xdg" WANDB_DIR="$FASTWAM_OUTPUT"
export TRITON_CACHE_DIR="$LOG_DIR/cache/triton" TORCH_EXTENSIONS_DIR="$LOG_DIR/cache/torch_extensions"
export XDG_CONFIG_HOME="$LOG_DIR/cache/xdg_config" XDG_DATA_HOME="$LOG_DIR/cache/xdg_data"
export WANDB_CONFIG_DIR="$LOG_DIR/cache/wandb_config" WANDB_CACHE_DIR="$LOG_DIR/cache/wandb" TORCH_HOME="$LOG_DIR/cache/torch"
mkdir -p "$HF_HOME" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" "$WANDB_CONFIG_DIR" "$WANDB_CACHE_DIR" "$TORCH_HOME" "$TRITON_CACHE_DIR" "$TORCH_EXTENSIONS_DIR"
export COSMOS_WORKER_TRACE_ROOT="$FASTWAM_OUTPUT/_diagnostics/node$NODE_RANK/workers"
export COSMOS_WORKER_STALL_SECONDS="${COSMOS_WORKER_STALL_SECONDS:-30}" COSMOS_WORKER_TRACE_SAMPLES="${COSMOS_WORKER_TRACE_SAMPLES:-4096}"
export TORCH_NCCL_TRACE_BUFFER_SIZE=2000 TORCH_NCCL_DUMP_ON_TIMEOUT=1
# Validate the actual multi-node Accelerate branch before loading models/data.
# The platform already starts this script on both nodes; never use pdsh/SSH.
cd "$FASTWAM_SOURCE"
"$PYTHON_BIN" "$HERE/check_launcher.py" "${LAUNCH[@]:3}"
"$PYTHON_BIN" "$HERE/check_environment.py"
"$PYTHON_BIN" "$HERE/../../common/mix24_wam/scripts/legacy/rdma_preflight.py" --static
PROBE_DIR="$LOG_DIR/rdma"; mkdir -p "$PROBE_DIR"
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET NCCL_DEBUG_FILE="$PROBE_DIR/nccl_%h_%p.log"
"$PYTHON_BIN" -m torch.distributed.run --nnodes=2 --node_rank="$NODE_RANK" --nproc_per_node=8 --master_addr="$MASTER_ADDR" --master_port="$PROBE_PORT" "$HERE/rdma_probe.py"
"$PYTHON_BIN" "$HERE/../../common/mix24_wam/scripts/legacy/rdma_preflight.py" --evidence "$PROBE_DIR"
unset NCCL_DEBUG_FILE
export NCCL_DEBUG=WARN
echo '[TRAIN] RDMA verified; starting official FastWAM'
cd "$FASTWAM_SOURCE"
exec "${LAUNCH[@]}"
