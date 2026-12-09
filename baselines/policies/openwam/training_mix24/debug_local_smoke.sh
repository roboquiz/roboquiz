#!/usr/bin/env bash
# Developer-only 2-GPU validation; not the cloud experiment recipe.
exec 2>&1
set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export OPENWAM_SOURCE=${OPENWAM_SOURCE:-./baselines/third_party_clones/openwam}
: "${OPENWAM_FOUNDATION:?Set OPENWAM_FOUNDATION to the foundation checkpoint}"
export OPENWAM_FOUNDATION
: "${OPENWAM_STATS:?Set OPENWAM_STATS to the normalization stats file}"
export OPENWAM_STATS
export MIX_DATA=${ROBOQUIZ_DATA_ROOT:-${ROBOEXAM_DATA_ROOT:-./data}}
PYTHON_BIN="${OPENWAM_PYTHON:-${OPENWAM_VENV:-./runs/openwam}/bin/python}"
export COSMOS_PYSPY="${COSMOS_PYSPY:-${WORK_ROOT:-./upstream_sources}/runtimes/robodojo-debug-tools/bin/py-spy}"
export OW_DEBUG_STAGE="${1:-data}" OW_DEBUG_DATA_STEPS=2 OW_DEBUG_STEPS=2 OW_DEBUG_FIXED_STEPS=2
export OW_DEBUG_WARN=30 OW_DEBUG_HARD=180 OW_DEBUG_CHECKPOINT=0 OW_DEBUG_CAPTURE_GRACE=5 OW_DEBUG_STAGE_TIMEOUT=900
export DATA_WORKERS=2 DATA_TIMEOUT=180 NODE_RANK=0
mkdir -p "${OUTPUT_DIR:-./outputs}"
export OW_DEBUG_JOB="$(mktemp -d "${OUTPUT_DIR:-./outputs}/ow-debug.XXXXXX")"
export OW_DEBUG_SHARED="$OW_DEBUG_JOB/evidence" OW_DEBUG_LOCAL="$(mktemp -d /tmp/owdbg.XXXXXX)"
export TMPDIR="$OW_DEBUG_LOCAL"
export CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=4 NCCL_IB_DISABLE=1 NCCL_DEBUG=WARN
export PYTORCH_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENWAM_TEXT_CACHE=1 OPENWAM_FAST_INPUT=1 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
unset PYTHONPATH LD_PRELOAD COSMOS_WORKER_TRACE_ROOT
OPENWAM_GRAPHICS_ROOT="$("$PYTHON_BIN" "$HERE/graphics_runtime.py")"
export OPENWAM_GRAPHICS_ROOT
export LD_LIBRARY_PATH="$OPENWAM_GRAPHICS_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cd "$OPENWAM_SOURCE"
exec "$PYTHON_BIN" "$HERE/debug_supervisor.py" "$PYTHON_BIN" -m torch.distributed.run --standalone --nproc_per_node=2 "$HERE/debug_entry.py" \
 model=dual_system dataloader=robodojo dataloader.type=mix24_sdk_ee20 "dataloader.dataset_dir=$MIX_DATA" \
 "+dataloader.source_stats_path=$MIX_DATA/meta/consumption_stats_ee20_affine.v1.json" "+dataloader.normalization_stats_path=$OPENWAM_STATS" \
 dataloader.normalize_mode=min-max dataloader.unify_action=true 'dataloader.unify_action_map=["0-9","34-43"]' \
 dataloader.num_frames=33 dataloader.video_stride=4 dataloader.color_jitter.enabled=false \
 model.architecture.action_dim=80 model.architecture.state_dim=80 model.architecture.variant=joint_self_attn model.architecture.attention_mask_mode=mutual \
 training.speed_preset=null training.num_epochs=null training.max_steps=2 training.batch_size=1 training.gradient_accumulation_steps=1 \
 training.dataset_num_workers=2 training.mixed_precision=bf16 training.zero_stage=2 training.text_encoder_offload=true training.save_steps=0 \
 "training.finetune_ckpt_path=$OPENWAM_FOUNDATION" "training.output_path=$OW_DEBUG_JOB/model" "project.output_dir=$OW_DEBUG_JOB/hydra" \
 project.wandb.project=null project.seed=42 hydra.output_subdir=null "hydra.run.dir=$OW_DEBUG_JOB/hydra"
