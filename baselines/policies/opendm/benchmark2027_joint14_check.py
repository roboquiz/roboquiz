"""CPU-only Joint14 contract acceptance. Never starts a model or simulator."""
from pathlib import Path
import json
import time

import numpy as np
import torch


def cpu_joint14(out):
    from benchmark2027_train import (make_data, load_processor, make_training_collator,
                                    load_saved_action_processor, recipe)
    from benchmark2027_joint14 import joint14_action_chunk, STATS_SHA, GRIPPERS
    from opendm.model.dm05.dm05_arch import masked_flow_inputs, masked_flow_loss
    if torch.cuda.is_available():
        raise RuntimeError("CPU contract checks require CUDA_VISIBLE_DEVICES=''")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    ds, bridge = make_data(load_processor())
    collator = make_training_collator(bridge)
    valid_rows = 0
    scenes = {}
    samples = []
    first = None
    for i, episode in enumerate(ds.episodes):
        table = ds.table(i)
        row = table.to_pydict()
        size = episode["length"]
        assert row["index"] == list(range(episode["dataset_from_index"],episode["dataset_to_index"]))
        assert row["frame_index"] == list(range(size)) and set(row["episode_index"]) == {i}
        state = np.asarray(row["observation.joint"], np.float32)
        action = np.asarray(row["action.joint"], np.float32)
        valid = np.asarray(row["action.joint_valid"], bool).reshape(-1)
        valid &= ~np.asarray(row["source.terminal_padding"], bool).reshape(-1)
        assert state.shape == action.shape == (size,14)
        assert np.isfinite(state).all() and np.isfinite(action[valid]).all()
        assert np.all((state[:,GRIPPERS] >= -1e-5) & (state[:,GRIPPERS] <= 1.00001))
        assert np.all((action[valid][:,GRIPPERS] >= -1e-5) & (action[valid][:,GRIPPERS] <= 1.00001))
        valid_rows += int(valid.sum())
        scene_ids = set(np.asarray(row["source.scene_id"]).reshape(-1).tolist())
        assert len(scene_ids)==1
        scene = int(next(iter(scene_ids)))
        if scene not in scenes:
            scenes[scene] = dict(episodes=0, frames=0, valid_rows=0)
            for local in sorted({0,size//2,size-1}):
                index=episode["dataset_from_index"]+local
                sample=ds[index]
                assert sample["action"].shape == sample["action_mask"].shape == (1,50,32)
                assert not sample["action_mask"][...,14:].any()
                assert torch.isfinite(sample["action"]).all()
                expected, mask = joint14_action_chunk(table,local)
                restored=bridge.normalizer.denormalize(sample["action"][0].numpy())
                np.testing.assert_allclose(restored[mask],expected[mask],atol=2e-6,rtol=0)
                np.testing.assert_array_equal(sample["action_mask"][0,:,:14].numpy(),mask)
                assert (sample["action"][~sample["action_mask"]]==0).all()
                batch=collator([sample])
                assert all(np.isfinite(v) for v in batch["_target_continuity"].values())
                samples.append(dict(episode=i,scene=scene,local=local,
                                    valid_elements=int(mask.sum()),token_length=sample["input_ids"].shape[-1]))
                if first is None:
                    first=sample
        scenes[scene]["episodes"]+=1
        scenes[scene]["frames"]+=size
        scenes[scene]["valid_rows"]+=int(valid.sum())
    assert len(ds.episodes)==2400 and len(scenes)==24 and all(v["episodes"]==100 for v in scenes.values())
    assert len(ds)==1437987 and valid_rows==1436655
    torch.manual_seed(0)
    target=torch.randn(2,50,32)
    mask=torch.rand_like(target)>.3
    mask[...,14:]=False
    mask[1]=False
    noise=torch.randn_like(target)
    timestep=torch.tensor([.2,.8])
    poison=torch.where(mask,target,torch.full_like(target,float("nan")))
    x,u,m=masked_flow_inputs(target,mask,noise,timestep)
    y,v,_=masked_flow_inputs(poison,mask,noise,timestep)
    assert torch.equal(x,y) and torch.equal(u,v) and (x[~m]==0).all() and (u[~m]==0).all()
    pred=torch.randn_like(target,requires_grad=True)
    loss=masked_flow_loss(pred,u,m);loss.backward()
    assert torch.isfinite(loss) and (pred.grad[~m]==0).all()
    assert masked_flow_loss(pred.detach(),u,torch.zeros_like(m))==0
    saved=out/"processor_cpu"
    bridge.save_pretrained(saved)
    reload=load_saved_action_processor(load_processor(saved),saved)
    episode=ds.episodes[0];raw,action,valid,text,episode=ds.raw(0)
    repeated=reload(ds.images(0,episode),np.asarray(raw["observation.joint"]),text,action,valid)
    for key in first:
        assert torch.equal(first[key],repeated[key]),key
    report=dict(PASS=True,environment="CPU only; not GPU qualification",episodes=2400,
                scenes=scenes,frames=len(ds),valid_joint_targets=valid_rows,physical_dim=14,
                internal_dim=32,padding_dimensions=18,action_representation="joint14_abs",
                sampled_processors=samples,all_numeric_rows_checked=True,
                video_scope="24 scenes x first/middle/last of first episode; no full video decode",
                stats_sha256=STATS_SHA,mask_poison_invariance=True,padding_gradient_zero=True,
                processor_save_reload_exact=True,full_model_gpu_save_reload="NOT_RUN",
                base_strict_gpu_forward="NOT_RUN",recipe=recipe(),seconds=time.time()-started,
                formal_training_started=False,rollout_started=False)
    (out/"cpu_result.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k not in ["scenes","sampled_processors","recipe"]}),flush=True)
