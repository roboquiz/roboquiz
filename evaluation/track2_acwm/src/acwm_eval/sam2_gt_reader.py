"""Estimated GT-video robot masks from frozen SAM2.1 and reviewed initial prompts.

The adapter replaces only upstream file decoding with lossless RGB tensors.
It preserves the upstream PIL resize/float32 normalization and video state
initialization. No prediction video enters this reader, and masks are not
simulator segmentation or automatically qualified labels.
"""
from contextlib import contextmanager
import importlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
import torch


def lossless_loader(video_path, image_size, offload_video_to_cpu,
                    img_mean=(.485,.456,.406), img_std=(.229,.224,.225),
                    async_loading_frames=False, compute_device=torch.device("cuda")):
    video=np.asarray(video_path)
    if video.dtype != np.uint8 or video.ndim!=4 or video.shape[-1]!=3 or async_loading_frames:
        raise ValueError("synchronous lossless THWC RGB is required")
    images=torch.zeros(len(video),3,image_size,image_size,dtype=torch.float32)
    for i,frame in enumerate(video):
        # Upstream _load_img_as_tensor uses the same PIL RGB default BICUBIC,
        # uint8 resize, float64 /255, then assignment into float32 storage.
        x=np.array(Image.fromarray(frame).convert("RGB").resize((image_size,image_size)))/255.
        images[i]=torch.from_numpy(x).permute(2,0,1)
    mean=torch.tensor(img_mean,dtype=torch.float32)[:,None,None]
    std=torch.tensor(img_std,dtype=torch.float32)[:,None,None]
    if not offload_video_to_cpu:
        images=images.to(compute_device);mean=mean.to(compute_device);std=std.to(compute_device)
    images-=mean;images/=std
    return images,video.shape[1],video.shape[2]


@contextmanager
def lossless_decode(module):
    original=module.load_video_frames
    module.load_video_frames=lossless_loader
    try:yield
    finally:module.load_video_frames=original


class EstimatedGTMaskReader:
    def __init__(self, qualification, weight, *, device="cuda:0"):
        from acwm_eval.openloop_readers import file_sha256
        root=Path(qualification["source_root"])
        assert subprocess.check_output(["git","-C",str(root),"rev-parse","HEAD"],text=True).strip()==qualification["source_commit"]
        assert not subprocess.check_output(["git","-C",str(root),"status","--porcelain","--untracked-files=no"],text=True).strip()
        for relative,digest in qualification["source_files"].items():
            assert file_sha256(root/relative)==digest
        assert Path(weight["path"]).stat().st_size==weight["bytes"] and file_sha256(weight["path"])==weight["sha256"]
        sys.path.insert(0,str(root))
        from sam2.build_sam import build_sam2_video_predictor
        self.module=importlib.import_module("sam2.sam2_video_predictor")
        # Explicitly freeze native postprocessing without the optional CUDA
        # connected-components hole-fill extension or silent fallback.
        self.model=build_sam2_video_predictor(qualification["model_config"],weight["path"],device=device,
            apply_postprocessing=False,hydra_overrides_extra=[
                "++model.sam_mask_decoder_extra_args.dynamic_multimask_via_stability=true",
                "++model.sam_mask_decoder_extra_args.dynamic_multimask_stability_delta=0.05",
                "++model.sam_mask_decoder_extra_args.dynamic_multimask_stability_thresh=0.98",
                "++model.binarize_mask_from_pts_for_mem_enc=true",
                "++model.fill_hole_area=0"])
        self.model.eval()
        for p in self.model.parameters():p.requires_grad_(False)

    @torch.inference_mode()
    def estimate(self, gt_video, prompts):
        with lossless_decode(self.module):
            state=self.model.init_state(gt_video,offload_video_to_cpu=True,offload_state_to_cpu=False,async_loading_frames=False)
        for obj in prompts:
            self.model.add_new_points_or_box(state,frame_idx=0,obj_id=obj["object_id"],
                points=np.asarray(obj["points_xy"],np.float32),labels=np.asarray(obj["labels"],np.int32),
                box=np.asarray(obj["box_xyxy"],np.float32),normalize_coords=True)
        logits=[];ids=None
        for frame_idx,obj_ids,mask_logits in self.model.propagate_in_video(state,start_frame_idx=0):
            assert frame_idx==len(logits)
            ids=list(obj_ids);x=mask_logits[:,0].float().cpu().numpy()
            assert x.shape==(len(prompts),*gt_video.shape[1:3]) and np.isfinite(x).all()
            logits.append(x)
        assert len(logits)==len(gt_video)
        x=np.stack(logits)
        return {"logits":x,"robot_mask":np.any(x>0,axis=1),"object_ids":np.asarray(ids),
                "mask_threshold":0.,"estimated_GT":True,"simulator_GT":False,
                "review_status":"OVERLAY_REVIEW_PENDING","fill_hole_area":0,"input_domain":"GT_ONLY"}
