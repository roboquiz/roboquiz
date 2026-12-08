#!/usr/bin/env bash
# Single-node eight-A800 entry; GB48, 40k decay, constant floor to 70k.
exec 2>&1
set -Eeuo pipefail
trap 'rc=$?; printf "[ERROR] line=%s exit=%s command=%s\n" "$LINENO" "$rc" "$BASH_COMMAND"' ERR
trap 'rc=$?; printf "[EXIT] code=%s log=%s\n" "$rc" "${TRAIN_LOG:-not-created}"' EXIT
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export WORK_ROOT="${WORK_ROOT:-./upstream_sources"
export COSMOS_LEGACY_TRAIN="${COSMOS_LEGACY_TRAIN:-$HERE/legacy}"
export FASTUNIDIT_ROOT="${FASTUNIDIT_ROOT:-$WORK_ROOT/sources/fastunidit-61612d6}"
COSMOS_VENV="${COSMOS_VENV:-$WORK_ROOT/venvs/cosmos3-ready-v2}"
PYTHON_BIN="${COSMOS_PYTHON:-$COSMOS_VENV/bin/python}"
export MIX_DATA="${MIX_DATA:-${ROBOEXAM_DATA_ROOT:-./data}"
export MIX_OUTPUT="${MIX_OUTPUT:-${OUTPUT_DIR:-./outputs}"
export MIX_MICRO=1 MIX_STEPS="${MIX_STEPS:-70000}"
export DATA_WORKERS="${DATA_WORKERS:-2}" WANDB_MODE="${WANDB_MODE:-offline}"
NNODES="${NNODES:-${WORLD_SIZE:-1}}"
[[ "$NNODES" == 1 ]] || { echo '[STOP] This entry needs exactly one node with eight GPUs'; exit 2; }
[[ "$DATA_WORKERS" =~ ^[0-9]+$ ]] || { echo '[STOP] DATA_WORKERS must be a nonnegative integer'; exit 2; }
[[ "$MIX_STEPS" =~ ^[1-9][0-9]*$ ]] && (( MIX_STEPS <= 70000 )) || { echo '[STOP] Steps must be between 1 and 70000'; exit 2; }
(( 48 % (8*MIX_MICRO) == 0 )) || { echo '[STOP] Invalid batch configuration'; exit 2; }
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
export NO_PROXY="${NO_PROXY:+$NO_PROXY,}localhost,127.0.0.1"; export no_proxy="$NO_PROXY"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export LD_LIBRARY_PATH="$COSMOS_VENV/lib/python3.12/site-packages/nvidia/cudnn/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1 NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export COSMOS_ALLOW_TRAIN_DENSE_SINGLE_SAMPLE=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export COSMOS_DATALOADER_TIMEOUT="${COSMOS_DATALOADER_TIMEOUT:-180}"
export COSMOS_STALL_DIAGNOSTICS_SECONDS="${COSMOS_STALL_DIAGNOSTICS_SECONDS:-120}"
export COSMOS_WORKER_TRACE_ROOT="$MIX_OUTPUT/_diagnostics/workers"
export COSMOS_WORKER_STALL_SECONDS="${COSMOS_WORKER_STALL_SECONDS:-30}"
export COSMOS_WORKER_TRACE_SAMPLES="${COSMOS_WORKER_TRACE_SAMPLES:-4096}"
export TORCH_NCCL_TRACE_BUFFER_SIZE="${TORCH_NCCL_TRACE_BUFFER_SIZE:-2000}" TORCH_NCCL_DUMP_ON_TIMEOUT=1
unset WORLD_SIZE RANK LOCAL_RANK LOCAL_WORLD_SIZE GROUP_RANK
printf '[BOOT] native Edge, 1x8 A800; EE20 9f; GB48 micro=%s accumulation=%s workers/gpu=%s steps=%s; LR decays to 40k then constant\n' "$MIX_MICRO" "$((48/8/MIX_MICRO))" "$DATA_WORKERS" "$MIX_STEPS"
printf '[ASSETS] model=%s data=%s output=%s\n' "$MODEL_ROOT" "$MIX_DATA" "$MIX_OUTPUT"
if [[ "${COSMOS_DIAGNOSTIC_ONLY:-0}" == 1 ]]; then
 printf '[CHECKPOINT] disabled for diagnostic run\n'
else
 printf '[CHECKPOINT] early=50,100,150,200,400,600,800,1000,1500,2000; then every 5000 steps\n'
fi
printf '[DEBUG] loader timeout=%ss; stage stall=%ss; worker trace=%s\n' "$COSMOS_DATALOADER_TIMEOUT" "$COSMOS_STALL_DIAGNOSTICS_SECONDS" "$COSMOS_WORKER_TRACE_ROOT"
TRAIN=("$PYTHON_BIN" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=8 "${COSMOS_TRAIN_ENTRY:-$HERE/mix24_gb48_8gpu_entry.py}"
 --source "$FASTUNIDIT_ROOT" --variant native --base "$MODEL_ROOT/Cosmos3-Edge-dcp" --processor "$MODEL_ROOT/Cosmos3-Edge-hf"
 --vae "$MODEL_ROOT/Wan2.2-TI2V-5B/Wan2.2_VAE.pth" --data "$MIX_DATA" --stats "$MIX_DATA/meta/consumption_stats_ee20_affine.v1.json"
 --output "$MIX_OUTPUT" --training-protocol full3500 --action-representation absolute_ee_rot6d --sampling task_episode
 --global-batch 48 --micro-batch-per-gpu "$MIX_MICRO" --max-steps "$MIX_STEPS" --video-frames 9 --video-frame-stride 4
 --image-augmentation none --prompt-format action_json_horizon_v1 --cfg-dropout-rate 0.1 --ema --activation-checkpointing none
 --learning-rate 0.00005 --weight-decay 0.05 --action-head-lr-multiplier 5 --lr-schedule lambda_linear
 --lr-cycle-steps 40000 --lr-extension constant_floor_full_run --lr-warmup-steps 1000 --lr-max-factor 1 --lr-min-factor 0.1 --save-every 5000
 --workers "$DATA_WORKERS" --progress-every 10 --seed 42 --wandb-mode "$WANDB_MODE"
 --wandb-key-file "${WANDB_KEY_FILE:-${ROBOEXAM_DATA_ROOT:-./data}" --wandb-project "${WANDB_PROJECT:-cosmos3-uniembodied-policy}"
 --wandb-group mix24-full2400-ee20 --wandb-name edge-native-8gpu-gb48-f9-70k-lr40k-floor-seed42)
if [[ "${COSMOS_DIAGNOSTIC_ONLY:-0}" == 1 ]]; then
 DIAGNOSTIC_LIMIT=100
 if [[ "${COSMOS_TRAIN_ENTRY:-}" == "$HERE/debug_8gpu_native_entry.py" ]]; then DIAGNOSTIC_LIMIT=1000; fi
 (( MIX_STEPS <= DIAGNOSTIC_LIMIT )) && [[ -z "${RESUME_CHECKPOINT:-}" ]] || { echo "[STOP] Diagnostic requires a fresh run of at most $DIAGNOSTIC_LIMIT steps"; exit 2; }
 TRAIN+=(--diagnostic-no-checkpoints)
fi
if [[ -n "${RESUME_CHECKPOINT:-}" ]]; then
 [[ -f "$RESUME_CHECKPOINT/.metadata" && -f "$RESUME_CHECKPOINT/run.json" ]] || { echo "[STOP] Resume checkpoint incomplete: $RESUME_CHECKPOINT"; exit 2; }
 "$PYTHON_BIN" -c 'import json,sys; m=json.load(open(sys.argv[1])); assert m.get("world_size")==8 and m.get("global_batch")==48 and m.get("micro_batch_per_gpu")==1 and m.get("gb48_8gpu_early_steps")==[50,100,150,200,400,600,800,1000,1500,2000], "Expected an 8-GPU GB48 checkpoint produced by this recipe"' "$RESUME_CHECKPOINT/run.json"
 TRAIN+=(--resume "$RESUME_CHECKPOINT")
fi
if [[ -z "${RESUME_CHECKPOINT:-}" && -e "$MIX_OUTPUT/run.json" ]]; then
 echo "[STOP] Existing run at $MIX_OUTPUT; set RESUME_CHECKPOINT or choose a new MIX_OUTPUT"; exit 2
fi
if [[ "${DRY_RUN:-0}" == 1 ]]; then printf '[DRY RUN] '; printf '%q ' "${TRAIN[@]}"; printf '\n'; exit 0; fi
mkdir -p "$MIX_OUTPUT/_launch/8gpu"
NODE_LOG_DIR="$(mktemp -d "$MIX_OUTPUT/_launch/8gpu/launch.XXXXXX")"
TRAIN_LOG="$NODE_LOG_DIR/train.log"
exec > >(tee -a "$TRAIN_LOG") 2>&1
printf '[LOG] %s\n' "$TRAIN_LOG"
export HF_HOME="$MIX_OUTPUT/_cache/huggingface" TORCH_HOME="$MIX_OUTPUT/_cache/torch"
export TRITON_CACHE_DIR="$MIX_OUTPUT/_cache/triton-8gpu"
mkdir -p "$MIX_OUTPUT/_diagnostics"
export TORCH_FR_DUMP_TEMP_FILE="$MIX_OUTPUT/_diagnostics/nccl_trace_rank_"
export TORCH_NCCL_DEBUG_INFO_TEMP_FILE="$TORCH_FR_DUMP_TEMP_FILE"
if [[ "${WANDB_MODE:-online}" == online && ! -s "${WANDB_KEY_FILE:-${ROBOEXAM_DATA_ROOT:-./data}" ]]; then
 echo '[STOP] W&B key file missing or empty'; exit 2
fi
"$PYTHON_BIN" "$COSMOS_LEGACY_TRAIN/check_environment.py" --source "$FASTUNIDIT_ROOT" --gpu-count 8
echo '[TRAIN] Starting native Edge; single-node run does not require inter-node RDMA'
exec "${TRAIN[@]}"
