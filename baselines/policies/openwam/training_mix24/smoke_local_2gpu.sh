#!/usr/bin/env bash
# Diagnostic only: 2 A800, no checkpoint, local writable output.
set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export OPENWAM_SOURCE=${OPENWAM_SOURCE:-./baselines/third_party_clones/openwam}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENWAM_TEXT_CACHE=1 OPENWAM_FAST_INPUT=1 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
export CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=4 NCCL_DEBUG=WARN PYTORCH_ALLOC_CONF=expandable_segments:True
unset PYTHONPATH LD_PRELOAD
export OPENWAM_GRAPHICS_ROOT="$(./upstream_sources "$HERE/graphics_runtime.py")"
export LD_LIBRARY_PATH="./upstream_sources"
DATA=${ROBOQUIZ_DATA_ROOT:-${ROBOEXAM_DATA_ROOT:-./data}}
OUT=./upstream_sources
cd "$OPENWAM_SOURCE"
exec ./upstream_sources -m torch.distributed.run --standalone --nproc_per_node=2 "$HERE/train_entry.py" \
 model=dual_system dataloader=robodojo dataloader.type=mix24_sdk_ee20 "dataloader.dataset_dir=$DATA" \
 "+dataloader.source_stats_path=$DATA/meta/consumption_stats_ee20_affine.v1.json" \
 +dataloader.normalization_stats_path=./upstream_sources \
 dataloader.color_jitter.enabled=false training.speed_preset=null training.num_epochs=null \
 training.max_steps=2 "training.batch_size=${SMOKE_MICRO:-1}" training.gradient_accumulation_steps=1 \
 "training.dataset_num_workers=${SMOKE_WORKERS:-2}" training.mixed_precision=bf16 training.zero_stage=2 training.text_encoder_offload=true training.save_steps=0 \
 training.finetune_ckpt_path=./upstream_sources \
 "training.output_path=$OUT" "project.output_dir=$OUT/hydra" project.wandb.project=null \
 hydra.output_subdir=null "hydra.run.dir=$OUT/hydra"
