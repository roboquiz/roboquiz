#!/usr/bin/env bash
# Run the same command on each allocated node. No data/model downloads.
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
export MIX_MICRO="${MIX_MICRO:-12}" MIX_STEPS="${MIX_STEPS:-70000}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export MIX_RECIPE_ID="edge_mix24_gb384_lr40k_floor_to70k_v1"
NODE_RANK="${NODE_RANK:-${RANK:-}}"; export NODE_RANK
NNODES="${NNODES:-${WORLD_SIZE:-2}}"
[[ "$NNODES" == 2 && "$NODE_RANK" =~ ^[01]$ ]] || { echo '[STOP] Expected two nodes, RANK/NODE_RANK=0,1'; exit 2; }
: "${MASTER_ADDR:?Platform must supply MASTER_ADDR}"
: "${MASTER_PORT:?Platform must supply MASTER_PORT}"
[[ "$MASTER_PORT" =~ ^[0-9]+$ ]] && (( MASTER_PORT > 0 && MASTER_PORT < 65535 )) || { echo '[STOP] Invalid MASTER_PORT'; exit 2; }
PROBE_PORT="${RDMA_PROBE_MASTER_PORT:-$((MASTER_PORT+1))}"
[[ "$PROBE_PORT" =~ ^[0-9]+$ ]] && (( PROBE_PORT > 0 && PROBE_PORT <= 65535 && PROBE_PORT != MASTER_PORT )) || { echo '[STOP] Invalid RDMA probe port'; exit 2; }
[[ "$MIX_MICRO" =~ ^(1|2|3|4|6|8|12|24)$ ]] || { echo '[STOP] Invalid micro batch'; exit 2; }
[[ "$MIX_STEPS" =~ ^[1-9][0-9]*$ ]] && (( MIX_STEPS <= 70000 )) || { echo '[STOP] This recipe supports at most its 70k LR cycle'; exit 2; }
(( 384 % (16*MIX_MICRO) == 0 )) || { echo '[STOP] micro must divide 384 / 16'; exit 2; }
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
unset WORLD_SIZE RANK LOCAL_RANK LOCAL_WORLD_SIZE GROUP_RANK
printf '[BOOT] native Edge, 2x8 A800; EE20 9f; GB384 micro=%s accumulation=%s steps=%s lr_cycle=40000 then constant floor\n' "$MIX_MICRO" "$((384/16/MIX_MICRO))" "$MIX_STEPS"
printf '[ASSETS] model=%s data=%s output=%s\n' "$MODEL_ROOT" "$MIX_DATA" "$MIX_OUTPUT"
printf '[TRACKING] W&B mode=%s; local metrics=%s/metrics.jsonl; progress every 10 steps\n' "$WANDB_MODE" "$MIX_OUTPUT"
COMMON=(--nnodes=2 --node_rank="$NODE_RANK" --nproc_per_node=8 --master_addr="$MASTER_ADDR")
TRAIN=("$PYTHON_BIN" -m torch.distributed.run "${COMMON[@]}" --master_port="$MASTER_PORT" "$HERE/mix24_train.py"
 --source "$FASTUNIDIT_ROOT" --variant native --base "$MODEL_ROOT/Cosmos3-Edge-dcp" --processor "$MODEL_ROOT/Cosmos3-Edge-hf"
 --vae "$MODEL_ROOT/Wan2.2-TI2V-5B/Wan2.2_VAE.pth" --data "$MIX_DATA" --stats "$MIX_DATA/meta/consumption_stats_ee20_affine.v1.json"
 --output "$MIX_OUTPUT" --training-protocol full3500 --action-representation absolute_ee_rot6d --sampling task_episode
 --global-batch 384 --micro-batch-per-gpu "$MIX_MICRO" --max-steps "$MIX_STEPS" --video-frames 9 --video-frame-stride 4
 --image-augmentation none --prompt-format action_json_horizon_v1 --cfg-dropout-rate 0.1 --ema --activation-checkpointing none
 --learning-rate 0.00005 --weight-decay 0.05 --action-head-lr-multiplier 5 --lr-schedule lambda_linear
 --lr-cycle-steps 40000 --lr-extension constant_floor_full_run --lr-warmup-steps 1000 --lr-max-factor 1 --lr-min-factor 0.1 --save-every 5000
 --workers "${DATA_WORKERS:-4}" --progress-every 10 --seed 42 --wandb-mode "$WANDB_MODE"
 --wandb-key-file "${WANDB_KEY_FILE:-${ROBOEXAM_DATA_ROOT:-./data}" --wandb-project "${WANDB_PROJECT:-cosmos3-uniembodied-policy}"
 --wandb-group mix24-full2400-ee20 --wandb-name edge-native-gb384-f9-70k-lr40k-floor-seed42)
if [[ -n "${RESUME_CHECKPOINT:-}" ]]; then
 [[ -f "$RESUME_CHECKPOINT/.metadata" && -f "$RESUME_CHECKPOINT/run.json" ]] || { echo "[STOP] Resume checkpoint is incomplete: $RESUME_CHECKPOINT"; exit 2; }
 TRAIN+=(--resume "$RESUME_CHECKPOINT")
fi
if [[ "${DRY_RUN:-0}" == 1 ]]; then printf '[DRY RUN] '; printf '%q ' "${TRAIN[@]}"; printf '\n'; exit 0; fi
mkdir -p "$MIX_OUTPUT/_launch/node$NODE_RANK"
exec > >(tee -a "$MIX_OUTPUT/_launch/node$NODE_RANK/launcher.log") 2>&1
export HF_HOME="$MIX_OUTPUT/_cache/huggingface" TORCH_HOME="$MIX_OUTPUT/_cache/torch"
export TRITON_CACHE_DIR="$MIX_OUTPUT/_cache/triton-node$NODE_RANK"
"$PYTHON_BIN" "$COSMOS_LEGACY_TRAIN/check_environment.py" --source "$FASTUNIDIT_ROOT" --gpu-count 8
"$PYTHON_BIN" "$COSMOS_LEGACY_TRAIN/rdma_preflight.py" --static
PROBE_DIR="$MIX_OUTPUT/_launch/node$NODE_RANK/rdma-$(date +%s%N)"; mkdir -p "$PROBE_DIR"
export NCCL_DEBUG_FILE="$PROBE_DIR/nccl_%h_%p.log"
"$PYTHON_BIN" -m torch.distributed.run "${COMMON[@]}" --master_port="$PROBE_PORT" "$HERE/rdma16.py"
"$PYTHON_BIN" "$COSMOS_LEGACY_TRAIN/rdma_preflight.py" --evidence "$PROBE_DIR"
unset NCCL_DEBUG_FILE
echo '[TRAIN] RDMA confirmed; starting native Edge'
exec "${TRAIN[@]}"
