#!/usr/bin/env bash
# Scheduler runs this same command once on each of three 8-GPU nodes.
exec 2>&1
set -Eeuo pipefail
trap 'rc=$?; printf "[ERROR] line=%s exit=%s command=%s\n" "$LINENO" "$rc" "$BASH_COMMAND"' ERR
trap 'rc=$?; printf "[EXIT] node=%s code=%s\n" "${NODE_RANK:-unset}" "$rc"' EXIT
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export WORK_ROOT="${WORK_ROOT:-./upstream_sources"
export COSMOS_LEGACY_TRAIN="${COSMOS_LEGACY_TRAIN:-$HERE/legacy}"
export FASTUNIDIT_ROOT="${FASTUNIDIT_ROOT:-$WORK_ROOT/sources/fastunidit-61612d6}"
PYTHON_BIN="${COSMOS_PYTHON:-$WORK_ROOT/venvs/cosmos3-ready-v2/bin/python}"
export MIX_DATA="${MIX_DATA:-${ROBOEXAM_DATA_ROOT:-./data}"
export MIX_OUTPUT="${MIX_OUTPUT:-${OUTPUT_DIR:-./outputs}"
export MIX_MICRO=1 MIX_STEPS="${MIX_STEPS:-70000}"
export DATA_WORKERS="${DATA_WORKERS:-2}"
export WANDB_MODE="${WANDB_MODE:-offline}"
ENTRY_SHA256="$("$PYTHON_BIN" -c 'import hashlib,sys; print(hashlib.file_digest(open(sys.argv[1], "rb"), "sha256").hexdigest())' "$HERE/mix24_gb48_entry.py")"
export MIX_RECIPE_ID="edge_mix24_gb48_lr40k_floor_to70k_early200_v1_$ENTRY_SHA256"
NODE_RANK="${NODE_RANK:-${RANK:-}}"; export NODE_RANK
NNODES="${NNODES:-${WORLD_SIZE:-3}}"
[[ "$NNODES" == 3 && "$NODE_RANK" =~ ^[012]$ ]] || { echo '[STOP] Expected three nodes, RANK/NODE_RANK=0,1,2'; exit 2; }
: "${MASTER_ADDR:?Platform must supply MASTER_ADDR}"
: "${MASTER_PORT:?Platform must supply MASTER_PORT}"
[[ "$MASTER_PORT" =~ ^[0-9]+$ ]] && (( MASTER_PORT > 0 && MASTER_PORT < 65535 )) || { echo '[STOP] Invalid MASTER_PORT'; exit 2; }
PROBE_PORT="${RDMA_PROBE_MASTER_PORT:-$((MASTER_PORT+1))}"
[[ "$PROBE_PORT" =~ ^[0-9]+$ ]] && (( PROBE_PORT > 0 && PROBE_PORT <= 65535 && PROBE_PORT != MASTER_PORT )) || { echo '[STOP] Invalid RDMA probe port'; exit 2; }
[[ "$MIX_MICRO" =~ ^(1|2|4|8|16)$ ]] || { echo '[STOP] micro batch must be one of 1,2,4,8,16'; exit 2; }
[[ "$DATA_WORKERS" =~ ^[0-9]+$ ]] || { echo '[STOP] DATA_WORKERS must be a nonnegative integer'; exit 2; }
[[ "$MIX_STEPS" =~ ^[1-9][0-9]*$ ]] && (( MIX_STEPS <= 70000 )) || { echo '[STOP] Steps must be between 1 and 70000'; exit 2; }
(( 48 % (24*MIX_MICRO) == 0 )) || { echo '[STOP] invalid global batch'; exit 2; }
if [[ -z "${MODEL_ROOT:-}" ]]; then
 for candidate in ./upstream_sources ./pretrained_models/cosmos3 ./pretrained_models/cosmos3 ./pretrained_models/cosmos3 do
  if [[ -f "$candidate/Cosmos3-Edge-dcp/model/.metadata" ]]; then MODEL_ROOT="$candidate"; break; fi
 done
fi
: "${MODEL_ROOT:?Mount official Edge assets or set MODEL_ROOT}"
export MODEL_ROOT
for f in "$MODEL_ROOT/Cosmos3-Edge-dcp/model/.metadata" "$MODEL_ROOT/Cosmos3-Edge-dcp/model/config.json" "$MODEL_ROOT/Cosmos3-Edge-hf/processor_config.json" "$MODEL_ROOT/Wan2.2-TI2V-5B/Wan2.2_VAE.pth" "$MIX_DATA/COMPLETE.json" "$MIX_DATA/meta/consumption_stats_ee20_affine.v1.json" "$PYTHON_BIN"; do
 [[ -f "$f" ]] || { echo "[STOP] Missing $f"; exit 2; }
done
export http_proxy="${COSMOS_HTTP_PROXY:-http://192.168.32.28:18000}" https_proxy="${COSMOS_HTTPS_PROXY:-http://192.168.32.28:18000}"
export HTTP_PROXY="$http_proxy" HTTPS_PROXY="$https_proxy"
export NO_PROXY="${NO_PROXY:+$NO_PROXY,}localhost,127.0.0.1,$MASTER_ADDR"; export no_proxy="$NO_PROXY"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export RDMA_RUNTIME_ROOT="${RDMA_RUNTIME_ROOT:-$WORK_ROOT/runtimes/rdma-core-ubuntu2204-v1}"
export RDMAV_DRIVERS="$RDMA_RUNTIME_ROOT/lib/libmlx5"
export LD_LIBRARY_PATH="$WORK_ROOT/venvs/cosmos3-ready-v2/lib/python3.12/site-packages/nvidia/cudnn/lib:$RDMA_RUNTIME_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export NCCL_NET=IB NCCL_NET_PLUGIN=none NCCL_IB_DISABLE=0
export NCCL_IB_HCA="${NCCL_IB_HCA:-=mlx5_1,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7,mlx5_8}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-=eth0}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1 NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET
export COSMOS_ALLOW_TRAIN_DENSE_SINGLE_SAMPLE=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export COSMOS_DATALOADER_TIMEOUT="${COSMOS_DATALOADER_TIMEOUT:-180}"
export COSMOS_STALL_DIAGNOSTICS_SECONDS="${COSMOS_STALL_DIAGNOSTICS_SECONDS:-120}"
export COSMOS_WORKER_TRACE_ROOT="$MIX_OUTPUT/_diagnostics/workers"
export COSMOS_WORKER_STALL_SECONDS="${COSMOS_WORKER_STALL_SECONDS:-30}"
export COSMOS_WORKER_TRACE_SAMPLES="${COSMOS_WORKER_TRACE_SAMPLES:-4096}"
export TORCH_NCCL_TRACE_BUFFER_SIZE="${TORCH_NCCL_TRACE_BUFFER_SIZE:-2000}"
export TORCH_NCCL_DUMP_ON_TIMEOUT=1
unset WORLD_SIZE RANK LOCAL_RANK LOCAL_WORLD_SIZE GROUP_RANK
printf '[BOOT] native Edge, 3x8 A800; EE20 9f; GB48 micro=%s accumulation=%s workers/gpu=%s steps=%s lr_cycle=40000 then constant floor\n' "$MIX_MICRO" "$((48/24/MIX_MICRO))" "$DATA_WORKERS" "$MIX_STEPS"
printf '[ASSETS] model=%s data=%s output=%s\n' "$MODEL_ROOT" "$MIX_DATA" "$MIX_OUTPUT"
printf '[TRACKING] W&B mode=%s; local metrics=%s/metrics.jsonl; progress every 10 steps\n' "$WANDB_MODE" "$MIX_OUTPUT"
printf '[DIAGNOSTICS] stalled phase=%ss; data loader timeout=%ss; output=%s/_diagnostics\n' "$COSMOS_STALL_DIAGNOSTICS_SECONDS" "$COSMOS_DATALOADER_TIMEOUT" "$MIX_OUTPUT"
printf '[DATA DEBUG] worker stall=%ss; detailed first samples/worker=%s; traces=%s\n' "$COSMOS_WORKER_STALL_SECONDS" "$COSMOS_WORKER_TRACE_SAMPLES" "$COSMOS_WORKER_TRACE_ROOT"
COMMON=(--nnodes=3 --node_rank="$NODE_RANK" --nproc_per_node=8 --master_addr="$MASTER_ADDR")
TRAIN=("$PYTHON_BIN" -m torch.distributed.run "${COMMON[@]}" --master_port="$MASTER_PORT" "$HERE/mix24_gb48_entry.py"
 --source "$FASTUNIDIT_ROOT" --variant native --base "$MODEL_ROOT/Cosmos3-Edge-dcp" --processor "$MODEL_ROOT/Cosmos3-Edge-hf"
 --vae "$MODEL_ROOT/Wan2.2-TI2V-5B/Wan2.2_VAE.pth" --data "$MIX_DATA" --stats "$MIX_DATA/meta/consumption_stats_ee20_affine.v1.json"
 --output "$MIX_OUTPUT" --training-protocol full3500 --action-representation absolute_ee_rot6d --sampling task_episode
 --global-batch 48 --micro-batch-per-gpu "$MIX_MICRO" --max-steps "$MIX_STEPS" --video-frames 9 --video-frame-stride 4
 --image-augmentation none --prompt-format action_json_horizon_v1 --cfg-dropout-rate 0.1 --ema --activation-checkpointing none
 --learning-rate 0.00005 --weight-decay 0.05 --action-head-lr-multiplier 5 --lr-schedule lambda_linear
 --lr-cycle-steps 40000 --lr-extension constant_floor_full_run --lr-warmup-steps 1000 --lr-max-factor 1 --lr-min-factor 0.1 --save-every 5000
 --workers "$DATA_WORKERS" --progress-every 10 --seed 42 --wandb-mode "$WANDB_MODE"
 --wandb-key-file "${WANDB_KEY_FILE:-${ROBOEXAM_DATA_ROOT:-./data}" --wandb-project "${WANDB_PROJECT:-cosmos3-uniembodied-policy}"
 --wandb-group mix24-full2400-ee20 --wandb-name edge-native-24gpu-gb48-f9-70k-lr40k-floor-seed42)
if [[ "${COSMOS_DIAGNOSTIC_ONLY:-0}" == 1 ]]; then
 (( MIX_STEPS <= 100 )) || { echo '[STOP] Diagnostic runs are limited to 100 steps'; exit 2; }
 [[ -z "${RESUME_CHECKPOINT:-}" ]] || { echo '[STOP] Diagnostic runs must start from base'; exit 2; }
 TRAIN+=(--diagnostic-no-checkpoints)
fi
if [[ -n "${RESUME_CHECKPOINT:-}" ]]; then
 [[ -f "$RESUME_CHECKPOINT/.metadata" && -f "$RESUME_CHECKPOINT/run.json" ]] || { echo "[STOP] Resume checkpoint incomplete: $RESUME_CHECKPOINT"; exit 2; }
 "$PYTHON_BIN" -c 'import json,sys; m=json.load(open(sys.argv[1])); assert m.get("world_size")==24 and m.get("global_batch")==48 and m.get("micro_batch_per_gpu")==1 and m.get("gb48_early_save_every")==200, "Expected a compatible 24-GPU GB48 checkpoint from this recipe"' "$RESUME_CHECKPOINT/run.json"
 TRAIN+=(--resume "$RESUME_CHECKPOINT")
fi
if [[ -z "${RESUME_CHECKPOINT:-}" && -e "$MIX_OUTPUT/run.json" ]]; then
 echo "[STOP] Existing run at $MIX_OUTPUT; provide RESUME_CHECKPOINT or choose a new MIX_OUTPUT"; exit 2
fi
if [[ "${DRY_RUN:-0}" == 1 ]]; then printf '[DRY RUN] '; printf '%q ' "${TRAIN[@]}"; printf '\n'; exit 0; fi
mkdir -p "$MIX_OUTPUT/_launch/node$NODE_RANK"
exec > >(tee -a "$MIX_OUTPUT/_launch/node$NODE_RANK/launcher.log") 2>&1
mkdir -p "$MIX_OUTPUT/_diagnostics"
export TORCH_FR_DUMP_TEMP_FILE="$MIX_OUTPUT/_diagnostics/nccl_trace_rank_"
export TORCH_NCCL_DEBUG_INFO_TEMP_FILE="$TORCH_FR_DUMP_TEMP_FILE"
export HF_HOME="$MIX_OUTPUT/_cache/huggingface" TORCH_HOME="$MIX_OUTPUT/_cache/torch"
export TRITON_CACHE_DIR="$MIX_OUTPUT/_cache/triton-node$NODE_RANK"
"$PYTHON_BIN" "$COSMOS_LEGACY_TRAIN/check_environment.py" --source "$FASTUNIDIT_ROOT" --gpu-count 8
"$PYTHON_BIN" "$COSMOS_LEGACY_TRAIN/rdma_preflight.py" --static
PROBE_DIR="$MIX_OUTPUT/_launch/node$NODE_RANK/rdma-$(date +%s%N)"; mkdir -p "$PROBE_DIR"
export NCCL_DEBUG_FILE="$PROBE_DIR/nccl_%h_%p.log"
"$PYTHON_BIN" -m torch.distributed.run "${COMMON[@]}" --master_port="$PROBE_PORT" "$HERE/rdma24.py"
"$PYTHON_BIN" "$COSMOS_LEGACY_TRAIN/rdma_preflight.py" --evidence "$PROBE_DIR"
unset NCCL_DEBUG_FILE
echo '[TRAIN] RDMA confirmed; starting native Edge'
exec "${TRAIN[@]}"
