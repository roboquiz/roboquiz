"""Bounded native-model qualification. Never calls the formal training loop."""
from __future__ import annotations
import argparse
import copy
import json
import os
import socket
import time
from pathlib import Path
import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from benchmark2027_data import EE20Dataset,EE20Normalizer,STATS_SHA,sha256,ee20_to_robodojo
from benchmark2027_train import compose_config,validate_contract


def mask_contract():
    from g05.models.g05.helpers.fm_helper import FMHelper
    from types import SimpleNamespace
    cfg=OmegaConf.create(dict(time_convention='pi_convention',num_inference_steps=10,horizon_steps=4,
        action_dim=5,fm_weight=1.,final_action_clip_value=None,flow_sig_min=.001,padding_action_weight=0.,
        zero_pad_action_target=True,joint_training=False,num_flow_samples=2,flow_sampling='beta',strict_valid_action=True))
    helper=FMHelper(cfg)
    class Expert(torch.nn.Module):
        def __init__(self):
            super().__init__();self.p=torch.nn.Parameter(torch.ones(()))
            self.layers=[SimpleNamespace(mlp=SimpleNamespace(gate_proj=SimpleNamespace(weight=self.p)))]
        def embed(self,x):self.seen=x.detach().clone();return x
        def encode_time(self,t):return t
        def forward(self,inputs_embeds,**kw):return inputs_embeds*self.p
        def decode(self,x):return x
    class Policy:
        def __init__(self):self.action_expert=Expert();self.attn_implementation='eager'
        def build_action_mask_and_position_ids(self,prefix,**kw):
            return torch.ones(1,1,4,6),torch.arange(4)[None]
    model=Policy();actions=torch.ones(1,4,5);pad=torch.tensor([[False,False,True,True]])
    dim=torch.tensor([[False,False,False,True,True]])
    valid=~pad[...,None]&~dim[:,None,:]
    poisoned=torch.where(valid,actions,float('nan'))
    torch.manual_seed(7)
    loss=helper.train_step(model,[],torch.ones(1,2),torch.arange(2)[None],poisoned,pad,dim,torch.float32)
    loss.backward();assert torch.isfinite(loss) and torch.isfinite(model.action_expert.p.grad)
    assert (model.action_expert.seen[~valid.repeat(2,1,1)]==0).all()
    clean=torch.where(valid,actions,0.)
    torch.manual_seed(7)
    other=helper.train_step(model,[],torch.ones(1,2),torch.arange(2)[None],clean,pad,dim,torch.float32)
    torch.testing.assert_close(loss,other,atol=0,rtol=0)
    zero=helper.cal_fm_loss(torch.full_like(actions,float('nan')),actions,actions,torch.ones_like(pad),dim)
    assert zero.item()==0 and torch.isfinite(zero)
    from benchmark2027_data import mask_ar_labels
    labels=torch.arange(24).reshape(2,12)
    pads=torch.tensor([[False,False,False,False],[False,False,False,True]])
    masked=mask_ar_labels(labels,pads)
    assert torch.equal(masked[0],labels[0]) and (masked[1]==-100).all()
    return dict(ar_invalid_chunk_labels_ignored=True,mask_poison_invariant=True,invalid_noise_and_xt_zero=True,invalid_dim_zero=True,all_invalid_loss=zero.item(),finite_backward=True)


def cpu_check(cfg,out):
    processor=instantiate(cfg.model.processor);processor.eval()
    ds=EE20Dataset(cfg.data.root,processor,action_size=cfg.data.action_size)
    norm=EE20Normalizer(ds.root/'meta/stats.json',STATS_SHA)
    # Footer + validity-only scan, never full video decoding or data rewriting.
    import pyarrow.parquet as pq
    data_files=set();video_files=set();expected_from=0
    for episode in ds.episodes:
        assert episode['dataset_from_index']==expected_from
        expected_from=episode['dataset_to_index']
        data_files.add(ds.root/ds.info['data_path'].format(
            chunk_index=episode['data/chunk_index'],file_index=episode['data/file_index']))
        for cam in ('cam_head','cam_left_wrist','cam_right_wrist'):
            key='observation.images.'+cam
            video_files.add(ds.root/ds.info['video_path'].format(video_key=key,
                chunk_index=episode[f'videos/{key}/chunk_index'],file_index=episode[f'videos/{key}/file_index']))
    rows=valid_rows=0
    for path in sorted(data_files):
        table=pq.read_table(path,columns=['supervision.ee_valid','source.terminal_padding'])
        rows+=table.num_rows
        valid_rows+=int((np.asarray(table['supervision.ee_valid']) & ~np.asarray(table['source.terminal_padding'])).sum())
    assert rows==len(ds) and expected_from==rows and valid_rows==2921897
    assert len(video_files)==7500 and all(path.is_file() and path.stat().st_size>0 for path in video_files)
    inventory=dict(parquet_files=len(data_files),frames=rows,valid_rows=valid_rows,video_files=len(video_files),
                   video_bytes=sum(path.stat().st_size for path in video_files),full_video_decode=False,
                   info_sha256=sha256(ds.root/'meta/info.json'),stats_sha256=STATS_SHA)
    (out/'data_inventory.json').write_text(json.dumps(inventory,indent=2)+'\n')
    windows=[]
    # All25 scenes, start/middle/end; only six bounded three-camera decodes.
    for e in ds.episodes[::100]:
        for local in (0,e['length']//2,e['length']-1):
            idx=e['dataset_from_index']+local
            row,a,mask,language,ep=ds.raw(idx)
            assert a.shape==(32,20) and mask.shape==a.shape
            assert np.isfinite(a).all() and np.isfinite(row['observation.state']).all()
            x=norm.normalize(a,'action');x=np.where(mask,x,0)
            np.testing.assert_allclose(x[...,np.r_[3:9,13:19]],a[...,np.r_[3:9,13:19]],rtol=0,atol=0)
            assert not mask[max(0,e['length']-local):].any()
            if mask.any():
                bridge=ee20_to_robodojo(a[mask.all(-1)])
                assert bridge.shape[-1]==16
                np.testing.assert_allclose(np.linalg.norm(bridge[:,3:7],axis=-1),1,atol=1e-6)
            windows.append(dict(episode=e['episode_index'],index=idx,valid=int(mask[:,0].sum()),language=language))
    shapes=[]
    for ep_idx in (0,1200,2400):
        e=ds.episodes[ep_idx]
        for index in (e['dataset_from_index'],e['dataset_to_index']-1):
            sample=ds[index]
            assert sample['action'].shape==(32,27)
            assert torch.isfinite(sample['action']).all() and sample['proprio'].shape==(1,27)
            assert (sample['action'][sample['action_is_pad']]==0).all()
            assert sample['action_dim_is_pad'][20:].all() and (sample['action'][:,20:]==0).all()
            assert (sample['proprio'][:,20:]==0).all()
            assert isinstance(sample['samples']['command'],str) and sample['samples']['command']
            # Native inverse action normalization, merger and RGB transforms.
            inv=processor.postprocess(dict(action=sample['action'][None],proprio=sample['proprio'][None]))['action']
            assert sum(v.shape[-1] for v in inv.values())==20
            shapes.append(dict(index=index,pixels={k:list(v.shape) for k,v in sample['pixel_values'].items()}))
    result=dict(status='PASS',qualification='CPU contract only',training_started=False,
        python=__import__('sys').executable,torch=torch.__version__,torch_cuda_build=torch.version.cuda,
        cuda_available=torch.cuda.is_available(),episodes=len(ds.episodes),frames=len(ds),videos=len(video_files),valid_rows=valid_rows,inventory=inventory,
        stats_sha256=sha256(ds.root/'meta/stats.json'),data_windows=windows,processor_samples=shapes,mask=mask_contract())
    (out/'cpu_result.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def move(data,device):
    if isinstance(data,torch.Tensor):return data.to(device)
    if isinstance(data,dict):return {k:move(v,device) for k,v in data.items()}
    if isinstance(data,list):return [move(v,device) for v in data]
    if isinstance(data,tuple):return tuple(move(v,device) for v in data)
    return data


def gpu_check(cfg,out):
    import torch.distributed as dist
    from datetime import timedelta
    from benchmark2027_checkpoint import strict_load,save_model_only,load_bundle
    from g05.utils.data.data_utils import collate_fn_pad_sequences
    assert torch.cuda.is_available() and torch.version.cuda=='12.8'
    rank=int(os.environ.get('RANK','0'));local=int(os.environ.get('LOCAL_RANK','0'));world=int(os.environ.get('WORLD_SIZE','1'))
    assert world<=2
    torch.cuda.set_device(local);device=f'cuda:{local}'
    from accelerate import Accelerator, InitProcessGroupKwargs
    accelerator=Accelerator(mixed_precision='bf16',kwargs_handlers=[InitProcessGroupKwargs(timeout=timedelta(minutes=15))])
    assert accelerator.num_processes==world and accelerator.local_process_index==local
    began=time.monotonic()
    from importlib.metadata import version
    identity=dict(rank=rank,world_size=world,host=socket.gethostname(),python=__import__('sys').executable,
        torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(local),
        gpu_count=torch.cuda.device_count(),memory_bytes=torch.cuda.get_device_properties(local).total_memory,
        accelerate=version('accelerate'),fla=version('flash-linear-attention'),
        fla_core=version('fla-core'),liger=version('liger-kernel'),triton=version('triton'),
        training_started=False)
    (out/f'identity.rank{rank}.json').write_text(json.dumps(identity,indent=2)+'\n')
    if world>1:
        v=torch.full((1024*1024,),float(rank+1),device=device)
        for _ in range(4):dist.all_reduce(v);v.fill_(rank+1)
        v.fill_(rank+1);dist.all_reduce(v)
        assert v[0].item()==sum(range(1,world+1))
        del v
        (out/f'collective.rank{rank}.json').write_text(json.dumps(dict(
            status='PASS',rank=rank,world_size=world,all_reduces=5,
            elements_per_collective=1024*1024,training_started=False),indent=2)+'\n')
    model=strict_load(cfg.model.model_arch,cfg.model.pretrained_ckpt,device)
    model.apply_fp32_params()
    init=model.initialization_audit
    (out/f'strict_load.rank{rank}.json').write_text(json.dumps(init,indent=2)+'\n')
    processor=instantiate(cfg.model.processor);processor.eval()
    ds=EE20Dataset(cfg.data.root,processor,action_size=32)
    sample=ds[0 if rank==0 else ds.episodes[0]["dataset_to_index"]-1]
    batch=collate_fn_pad_sequences([sample],padding_input_id=processor.pad_token_id)
    batch=move(batch,device)
    # This is a zero-optimizer-update persistence test. Establish its reference
    # from the strict base in a cold inference context, matching the standalone
    # reload process. A train-first context can have different runtime kernels;
    # do not silently attribute that numerical difference to serialization.
    model.eval();torch.manual_seed(123)
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        before=model.predict_action(copy.deepcopy(batch),action_source='fm')['action'].detach().float().cpu()
    assert before.shape==(1,32,27) and torch.isfinite(before).all()
    model.train()
    # Real native base forward and backward without any optimizer or update.
    train_model=torch.nn.parallel.DistributedDataParallel(model,device_ids=[local],find_unused_parameters=True) if world>1 else model
    torch.manual_seed(7)
    print(f'[qualification rank={rank}] native forward begin',flush=True)
    with torch.autocast('cuda',dtype=torch.bfloat16):loss,metrics=train_model(copy.deepcopy(batch))
    assert torch.isfinite(loss)
    print(f'[qualification rank={rank}] native backward begin loss={float(loss.detach())}',flush=True)
    loss.backward()
    print(f'[qualification rank={rank}] native backward completed',flush=True)
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    loss_value=float(loss.detach())
    (out/f'forward_backward.rank{rank}.json').write_text(json.dumps(dict(
        status='PASS',rank=rank,loss=loss_value,gradients_finite=True,
        action_shape=list(batch['action'].shape),
        padded_frames=int(batch['action_is_pad'].sum()),
        padded_dimensions=int(batch['action_dim_is_pad'].sum()),
        optimizer_steps=0,training_started=False),indent=2)+'\n')
    model.zero_grad(set_to_none=True)
    if world>1:dist.barrier()
    # Check that the zero-update gradient qualification preserves that context.
    model.eval();torch.manual_seed(123)
    print(f'[qualification rank={rank}] fixed-noise FM inference begin',flush=True)
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        after_backward=model.predict_action(copy.deepcopy(batch),action_source='fm')['action'].detach().float().cpu()
    torch.testing.assert_close(before,after_backward,atol=0,rtol=0)
    if rank==0:
        print('[qualification rank=0] model-only export begin',flush=True)
        bundle=save_model_only(out/'model_only',model=model,step=0,cfg=cfg)
        print(f'[qualification rank=0] model-only export completed {bundle}',flush=True)
        np.save(out/'fixed_before.npy',before.numpy())
        torch.save(move(batch,'cpu'),out/'fixed_batch.pt')
        (out/'bundle_path.txt').write_text(str(bundle)+'\n')
    if world>1:dist.barrier()
    del train_model,model,batch,loss,metrics
    import gc;gc.collect();torch.cuda.empty_cache()
    # Fresh interpreter: no inherited model/tokenizer objects or module cache.
    if rank==0:
        import subprocess,sys
        env=os.environ.copy()
        for key in ('RANK','LOCAL_RANK','WORLD_SIZE','LOCAL_WORLD_SIZE','MASTER_ADDR','MASTER_PORT','GROUP_RANK','ROLE_RANK','ROLE_WORLD_SIZE'):
            env.pop(key,None)
        subprocess.run([sys.executable,str(Path(__file__).resolve()),'--mode','reload','--evidence',str(out)],
                       env=env,check=True,timeout=900)
        reload_result=json.loads((out/'reload_result.json').read_text())
        result=dict(status='PASS',strict_load=init,loss=loss_value,
            reference_protocol='cold strict base vs independent cold model-only reload; zero optimizer updates',
            fixed_input_bitwise_equal=reload_result['fixed_input_bitwise_equal'],independent_reload_process=True,
            physical_shape=reload_result['physical_shape'],quaternion_shape=reload_result['quaternion_shape'],
            gpu_peak_bytes=torch.cuda.max_memory_allocated(),elapsed_seconds=time.monotonic()-began,
            distributed_world_size=world,training_started=False,optimizer_steps=0,
            optimizer_resume_supported=False,model_only_inference_checkpoint=True)
        (out/'gpu_result.json').write_text(json.dumps(result,indent=2)+'\n')
    if world>1:dist.barrier();dist.destroy_process_group()
    return identity


def reload_check(cfg,out):
    from benchmark2027_checkpoint import load_bundle
    from g05.utils.data.data_utils import collate_fn_pad_sequences
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    model,processor,reload_cfg=load_bundle(out/'model_only/checkpoints/000000','cuda:0')
    ds=EE20Dataset(cfg.data.root,processor,action_size=32)
    batch=collate_fn_pad_sequences([ds[0]],padding_input_id=processor.pad_token_id)
    frozen=torch.load(out/'fixed_batch.pt',map_location='cpu',weights_only=True)
    for key in ('action','proprio','action_is_pad','action_dim_is_pad'):
        torch.testing.assert_close(batch[key],frozen[key],atol=0,rtol=0)
    for key in batch['pixel_values']:
        torch.testing.assert_close(batch['pixel_values'][key],frozen['pixel_values'][key],atol=0,rtol=0)
    batch=move(batch,'cuda:0');torch.manual_seed(123)
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        after=model.predict_action(copy.deepcopy(batch),action_source='fm')['action'].detach().float().cpu()
    before=torch.from_numpy(np.load(out/'fixed_before.npy'))
    np.save(out/'fixed_after.npy',after.numpy())
    # Persist numerical differences before the predeclared exact assertion.
    comparison=dict(max_abs=float((after-before).abs().max()),mean_abs=float((after-before).abs().mean()),
                    bitwise_equal=torch.equal(after,before),pid=os.getpid(),host=socket.gethostname())
    (out/'reload_comparison.json').write_text(json.dumps(comparison,indent=2)+'\n')
    torch.testing.assert_close(before,after,atol=0,rtol=0)
    normalizer=EE20Normalizer(Path(reload_cfg.model.processor.stats_path),STATS_SHA)
    physical=normalizer.denormalize(after.numpy());poses=ee20_to_robodojo(physical)
    assert physical.shape==(1,32,20) and poses.shape==(1,32,16)
    # Exercise the production native inferencer with observation only, without
    # action labels/masks inherited from a training batch.
    from benchmark2027_data import split_parts
    from g05.models.g05.inferencer import PolicyInferencer
    row,_,_,language,episode=ds.raw(0)
    observation=dict(images=ds.images(0,episode),
        state=split_parts(torch.tensor(row['observation.state'],dtype=torch.float32)[None]),
        state_is_pad=torch.zeros(1,dtype=torch.bool),image_is_pad=torch.zeros(1,dtype=torch.bool),
        idx=0,task=language,frequency=25.,embodiment='robodojo_ee20')
    request_sample=processor.preprocess(copy.deepcopy(observation))
    assert 'action' not in request_sample
    assert request_sample['action_dim_is_pad'][20:].all() and not request_sample['action_dim_is_pad'][:20].any()
    torch.manual_seed(123)
    request=PolicyInferencer(model,processor,device='cuda:0',action_source='fm').infer([observation])[0]
    request_physical=np.concatenate([request[k].detach().cpu().numpy() for k in
        ('left_ee_pose','left_gripper','right_ee_pose','right_gripper')],axis=-1)
    if request_physical.ndim==2:request_physical=request_physical[None]
    request_equal=np.array_equal(request_physical,physical)
    (out/'observation_only_comparison.json').write_text(json.dumps(dict(
        bitwise_equal=request_equal,max_abs=float(np.max(np.abs(request_physical-physical))),
        inactive_action_slots_masked=True),indent=2)+'\n')
    np.testing.assert_array_equal(request_physical,physical)
    np.save(out/'fixed_physical.npy',physical);np.save(out/'fixed_wxyz.npy',poses)
    result=dict(status='PASS',fixed_input_bitwise_equal=True,independent_process=True,pid=os.getpid(),
                observation_only_native_inferencer=True,observation_only_bitwise_equal=request_equal,
                physical_shape=list(physical.shape),quaternion_shape=list(poses.shape),training_started=False)
    (out/'reload_result.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--mode',choices=['cpu','gpu','reload'],required=True)
    parser.add_argument('--evidence',required=True);args=parser.parse_args()
    out=Path(args.evidence);out.mkdir(parents=True,exist_ok=True)
    cfg=compose_config(profile='benchmark2027_ee20_curated25_v4')
    validate_contract(cfg,require_assets=args.mode=='gpu')
    result={'cpu':cpu_check,'gpu':gpu_check,'reload':reload_check}[args.mode](cfg,out)
    print(json.dumps({k:v for k,v in result.items() if k not in ('data_windows','processor_samples')},indent=2))

if __name__=='__main__':main()
