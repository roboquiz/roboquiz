"""Bounded real-Pi05 GPU qualification. Never calls trainer.main or updates weights."""
from __future__ import annotations
import argparse
import dataclasses
import gc
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import traceback
import types

P = Path(__file__).resolve().parent
SOURCE = P / "openpi"
sys.path[:0] = [str(SOURCE/"src"),str(SOURCE/"packages/openpi-client/src")]


def write_json(path, data):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+".partial")
    temporary.write_text(json.dumps(data,indent=2,default=str))
    os.replace(temporary,path)


def scalar_dict(values):
    import numpy as np
    return {k:float(np.asarray(v)) for k,v in values.items()}


def tree_sha(params):
    import numpy as np
    from flax import traverse_util
    digest=hashlib.sha256()
    for key,value in sorted(traverse_util.flatten_dict(params).items()):
        array=np.ascontiguousarray(value)
        digest.update(json.dumps([list(key),list(array.shape),str(array.dtype)]).encode())
        raw=memoryview(array.view(np.uint8).reshape(-1))
        for offset in range(0,len(raw),16*1024*1024):
            digest.update(raw[offset:offset+16*1024*1024])
    return digest.hexdigest()


class Audit:
    def __init__(self,args,rank):
        self.args=args
        self.rank=rank
        self.stage=Path(args.out)/args.mode
        self.node=self.stage/f"node_{rank}"
        self.node.mkdir(parents=True,exist_ok=False)
        self.record=dict(mode=args.mode,rank=rank,host=socket.gethostname(),
            qualification_only=True,training_started=False,optimizer_updates=0,rollout_started=False,
            source_commit=os.environ.get("SOURCE_COMMIT"),phases={})
        self.save()
    def save(self):
        write_json(self.node/"qualification.json",self.record)
    def event(self,name,**details):
        print(json.dumps(dict(unix_time=time.time(),rank=self.rank,event=name,**details),default=str),flush=True)
    def phase(self,name,fn):
        self.event(name+"_start")
        start=time.monotonic()
        result=fn()
        if "jax" in sys.modules:
            result=sys.modules["jax"].block_until_ready(result)
        self.record["phases"][name]=dict(status="PASS",seconds=time.monotonic()-start)
        self.save()
        self.event(name+"_pass",seconds=time.monotonic()-start)
        return result


def config_for(args,stage):
    from openpi.training import config
    c=config.get_config("pi05_ee20_"+args.population)
    return dataclasses.replace(c,exp_name="qualification_"+stage,
        checkpoint_dir_override=str(Path(args.out)/stage/"checkpoints"),
        model_only_runtime_cache=str(Path(args.runtime)/stage/"model_export"),
        source_snapshot=args.source_snapshot,
        policy_metadata=dict(qualification_only=True,training_started=False,optimizer_updates=0,
            actual_forward_batch=256 if stage=="distributed" else 1,
            reference_training_batch=256,
            ema_state="initialized_equal_to_params_no_updates" if c.ema_decay is not None else "disabled",
            training_image_augmentation=bool(c.model.image_augmentation)))


def strict_load(c,audit):
    import jax
    from flax import nnx
    spec=importlib.util.spec_from_file_location("qualification_native_train",SOURCE/"scripts/train.py")
    native=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    shapes=nnx.state(nnx.eval_shape(c.model.create,jax.random.key(0))).to_pure_dict()
    params=audit.phase("strict_real_3B_pretrained_payload_load",
        lambda:native._load_weights_and_validate(c.weight_loader,shapes))
    from flax import traverse_util
    flat=traverse_util.flatten_dict(params)
    assert len(flat)==51 and sum(v.size for v in flat.values())==3353433872
    audit.record["base"]=dict(path=c.weight_loader.params_path,tensor_groups=len(flat),
        parameter_count=sum(v.size for v in flat.values()),payload_sha256=tree_sha(params))
    audit.record["pretrained_action_heads"]={
        "/".join(k):dict(shape=list(v.shape),sha256=hashlib.sha256(v.tobytes()).hexdigest())
        for k,v in flat.items() if k[0] in ("action_in_proj","action_out_proj")}
    audit.save()
    return params


def sample_data(c,audit):
    import numpy as np
    from openpi.training import data_loader
    data=c.data.create(c.assets_dirs,c.model)
    ds=data_loader.create_torch_dataset(data,50,c.model)
    raw=ds[0]
    transformed=data_loader.transform_dataset(ds,data)[0]
    fixed=dict(state=np.asarray(raw["observation.state"]),
        images={name:np.asarray(raw[key]) for name,key in (
            ("cam_high","observation.images.cam_head"),
            ("cam_left_wrist","observation.images.cam_left_wrist"),
            ("cam_right_wrist","observation.images.cam_right_wrist"))},
        prompt=raw["task"])
    assert isinstance(fixed["prompt"],str) and not fixed["prompt"].isdigit()
    archive=dict(state=fixed["state"],prompt=np.asarray(fixed["prompt"]),**fixed["images"])
    np.savez_compressed(audit.stage/"fixed_observation.npz",**archive)
    audit.record["data"]=dict(root=data.dataset_root,normalization_epsilon=data.normalization_epsilon,
        action_shape=list(transformed["actions"].shape),
        mask_shape=list(transformed["action_loss_mask"].shape),
        mask_valid_cells=int(transformed["action_loss_mask"].sum()),source_sample_index=0)
    audit.save()
    return data,transformed,fixed


def load_fixed(path):
    import numpy as np
    with np.load(path,allow_pickle=False) as file:
        return dict(state=file["state"],prompt=str(file["prompt"]),
            images={k:file[k] for k in ("cam_high","cam_left_wrist","cam_right_wrist")})


def forward_function(model,mesh=None,data_sharding=None):
    import jax
    import jax.numpy as jnp
    from flax import nnx
    graph,state=nnx.split(model)
    def forward(params,observation,actions):
        actual=nnx.merge(graph,params)
        loss,diagnostics=actual.compute_loss(jax.random.key(0),observation,actions,
                                             train=False,return_diagnostics=True)
        return jnp.mean(loss),diagnostics
    if mesh is None:
        return jax.jit(forward),state
    replica=jax.sharding.NamedSharding(mesh,jax.sharding.PartitionSpec())
    state_sharding=jax.tree.map(lambda x:x.sharding,state)
    return jax.jit(forward,in_shardings=(state_sharding,data_sharding,data_sharding),
                   out_shardings=(replica,replica)),state


def assert_finite_forward(result):
    import jax
    import numpy as np
    jax.block_until_ready(result)
    loss,diag=result
    assert np.isfinite(np.asarray(loss)).all()
    assert all(np.isfinite(np.asarray(value)).all() for value in diag.values())
    return dict(loss=float(np.asarray(loss)),**scalar_dict(diag))


def reference_policy(c,data,params):
    import jax
    import jax.numpy as jnp
    from openpi import transforms
    from openpi.policies import policy
    model=c.model.load(jax.tree.map(lambda x:x.astype(jnp.bfloat16),params))
    return policy.Policy(model,
        transforms=[*data.data_transforms.inputs,
            transforms.Normalize(data.norm_stats,use_quantiles=False,epsilon=0.0),
            *data.model_transforms.inputs],
        output_transforms=[*data.model_transforms.outputs,
            transforms.Unnormalize(data.norm_stats,use_quantiles=False,epsilon=0.0),
            *data.data_transforms.outputs])


def check_action(action):
    import numpy as np
    from openpi.policies.ee20_bridge import prepare_robodojo_chunk
    from openpi.policies.ee20_continuity import continuity_metrics
    assert action.shape==(50,20) and np.isfinite(action).all()
    poses,bridge=prepare_robodojo_chunk(action)
    assert poses.shape==(50,16) and np.isfinite(poses).all()
    bridge["continuity_physical"]=continuity_metrics(action,np.ones(50,dtype=bool))
    return bridge


def verify_checkpoint(path):
    from openpi.training import model_only
    path=Path(path)
    manifest=json.loads((path/"checkpoint_manifest.json").read_text())
    assert manifest["optimizer_updates"]==0
    assert not manifest["optimizer_resume_supported"] and manifest["model_only_inference_checkpoint"]
    bad=("training_state","opt_state","optimizer","rng_state","pytorch_model_fsdp","ocdbt")
    files=[p for p in path.rglob("*") if p.is_file()]
    assert not any(any(v in str(p.relative_to(path)) for v in bad) for p in files)
    assert manifest["model_sha256"]==model_only.sha256(path/"model.safetensors")
    assert manifest["temporary_model_shards_removed"]
    return dict(path=str(path),bytes=sum(p.stat().st_size for p in files),files=len(files),
                manifest=manifest,no_training_state=True,no_optimizer_or_DCP_files=True)


def reload_policy(c,checkpoint):
    from openpi.training import config
    from openpi.policies import policy_config
    # A standalone model-only checkpoint cannot depend on the source dataset or
    # mutable external tokenizer/statistics. This path deliberately does not exist.
    frozen=dataclasses.replace(c.data,dataset_root="/NOT_USED_QUALIFICATION_DATASET",
        assets=config.AssetsConfig(assets_dir=str(Path(checkpoint)/"assets"),
                                   asset_id="benchmark2027_ee20"),
        tokenizer_path=str(Path(checkpoint)/"tokenizer"))
    return policy_config.create_trained_policy(dataclasses.replace(c,data=frozen),checkpoint)


def hardware_identity(audit,expected):
    import torch
    # Check the scheduler's device view before JAX allocates on any GPU.
    assert torch.cuda.is_available() and torch.cuda.device_count()==expected
    # Torch is the CPU reader/serializer, not this pipeline's GPU backend.
    import jax
    from jax.extend import backend
    devices=jax.local_devices()
    assert len(devices)==expected and all(d.platform=="gpu" for d in devices)
    gpu=[]
    for i in range(expected):
        p=torch.cuda.get_device_properties(i)
        gpu.append(dict(cuda_index=i,name=p.name,total_memory=p.total_memory,
                         uuid=str(getattr(p,"uuid","UNAVAILABLE"))))
        assert p.total_memory>=79*1024**3
    import ctypes
    runtime=Path(sys.prefix)/"cuda128_runtime/nvidia/cuda_runtime/lib/libcudart.so.12"
    dll=ctypes.CDLL(str(runtime))
    cuda_version=ctypes.c_int()
    assert dll.cudaRuntimeGetVersion(ctypes.byref(cuda_version))==0
    assert cuda_version.value==12080, f"Actual CUDA runtime must be12.8: {cuda_version.value}"
    from jax_cuda12_plugin import _versions
    assert _versions.cuda_runtime_get_version()==12080
    versions={}
    for package in ("jax","jaxlib","jax-cuda12-plugin","jax-cuda12-pjrt","torch",
                    "torchvision","flax","orbax-checkpoint","lerobot","numpy","accelerate"):
        versions[package]=importlib.metadata.version(package)
    audit.record["environment"]=dict(python=sys.executable,prefix=sys.prefix,versions=versions,
        torch_import=torch.__file__,torch_reader_cuda_build=torch.version.cuda,
        qualification_backend="native_JAX_CUDA",actual_cuda_runtime_version=cuda_version.value,
        jax_local_devices=[str(x) for x in devices],
        jax_backend_platform_version=backend.get_backend().platform_version,
        CUDA_libraries_mapped=sorted(set(line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
            if any(x in line for x in ("libcudart","libcudnn","libnccl","libcublas")))),
        GPUs=gpu,CPU_affinity=list(os.sched_getaffinity(0)),
        selected_env={k:os.environ.get(k) for k in (
            "CUDA_VISIBLE_DEVICES","NVIDIA_VISIBLE_DEVICES","RANK","WORLD_SIZE","MASTER_ADDR",
            "MASTER_PORT","NCCL_NET","NCCL_IB_DISABLE","NCCL_DEBUG_FILE","PYTHONPATH")})
    audit.save()
    from benchmark2027_runtime import library_identity, write_new
    audit.record["numerical_runtime"] = library_identity()
    write_new(Path(os.environ["PI05_NUMERICS_DIR"])/"runtime_identity.json",audit.record["numerical_runtime"])
    audit.save()


def small_GPU_kernels():
    import jax
    import jax.numpy as jnp
    import numpy as np
    left=jnp.ones((128,128),jnp.bfloat16)
    product=jax.jit(lambda a,b:a@b)(left,left)
    np.testing.assert_array_equal(np.asarray(product),np.full((128,128),128))
    image=jnp.ones((1,16,16,3),jnp.float32)
    kernel=jnp.ones((3,3,3,8),jnp.float32)
    conv=jax.jit(lambda x,w:jax.lax.conv_general_dilated(
        x,w,(1,1),"VALID",dimension_numbers=("NHWC","HWIO","NHWC")))(image,kernel)
    np.testing.assert_array_equal(np.asarray(conv),np.full((1,14,14,8),27))
    return dict(matmul=True,convolution=True)


def single(args,audit):
    import jax
    import jax.numpy as jnp
    import numpy as np
    from flax import nnx
    from openpi.models import model as model_lib
    from openpi.training import model_only
    hardware_identity(audit,1)
    audit.record["small_GPU_kernels"]=audit.phase("GPU_matmul_convolution",small_GPU_kernels)
    c=config_for(args,"single")
    data,batch,fixed=audit.phase("native_data_processor_sample",lambda:sample_data(c,audit))
    params=strict_load(c,audit)
    device_params=audit.phase("real_3B_parameters_to_GPU",
        lambda:jax.block_until_ready(jax.tree.map(jax.device_put,params)))
    model=c.model.load(device_params)
    batch=jax.tree.map(lambda x:jax.device_put(np.asarray(x)[None,...]),batch)
    observation=model_lib.Observation.from_dict(batch)
    actions=batch["actions"]
    forward,state=forward_function(model)
    result=audit.phase("real_3B_forward",lambda:forward(state,observation,actions))
    metrics=assert_finite_forward(result)
    corrupted=jnp.where(observation.action_loss_mask,actions,jnp.nan)
    other=audit.phase("real_3B_invalid_payload_control",lambda:forward(state,observation,corrupted))
    assert_finite_forward(other)
    np.testing.assert_array_equal(np.asarray(result[0]),np.asarray(other[0]))
    empty=dataclasses.replace(observation,action_loss_mask=jnp.zeros_like(observation.action_loss_mask))
    none=audit.phase("real_3B_all_invalid_control",lambda:forward(state,empty,corrupted))
    assert assert_finite_forward(none)["loss"]==0
    audit.record["forward_metrics"]=metrics
    policy=reference_policy(c,data,device_params)
    noise=np.random.default_rng(0).standard_normal((50,32)).astype(np.float32)
    output=audit.phase("real_3B_fixed_observation_inference",
                       lambda:policy.infer(fixed,noise=noise)["actions"])
    audit.record["bridge"]=check_action(output)
    np.save(audit.stage/"reference_actions.npy",output,allow_pickle=False)
    np.save(audit.stage/"fixed_noise.npy",noise,allow_pickle=False)
    from benchmark2027_runtime import fingerprint, freeze_or_check
    audit.record["numerical_profile"] = freeze_or_check(
        fingerprint(policy,policy._input_transform(jax.tree.map(lambda x:x,fixed)),noise),
        audit.record["numerical_runtime"],audit.stage)
    audit.save()
    wrapper=types.SimpleNamespace(params=nnx.state(model),
        ema_params=nnx.state(model) if c.ema_decay is not None else None)
    loader=types.SimpleNamespace(data_config=lambda:data)
    audit.phase("native_model_only_export",lambda:model_only.save_model_only(wrapper,loader,c,0))
    checkpoint=c.checkpoint_dir/"000000"
    audit.record["checkpoint"]=verify_checkpoint(checkpoint)
    assert not (Path(c.model_only_runtime_cache)/"model_export_000000").exists()
    recovered=audit.phase("independent_full_parameter_restore",
        lambda:model_lib.restore_params(checkpoint/"params",restore_type=np.ndarray))
    restored_sha=tree_sha(recovered)
    assert restored_sha==audit.record["base"]["payload_sha256"]
    audit.record["restored_parameter_payload_sha256"]=restored_sha
    del recovered,wrapper,policy,model,device_params,params,forward,state,batch,observation,actions,result,other,none
    gc.collect()
    jax.clear_caches()
    reloaded=audit.phase("native_policy_processor_tokenizer_reload",lambda:reload_policy(c,checkpoint))
    action=audit.phase("native_reloaded_fixed_observation_inference",
                       lambda:reloaded.infer(fixed,noise=noise)["actions"])
    np.testing.assert_allclose(action,output,rtol=1e-5,atol=1e-5)
    audit.record["roundtrip"]=dict(max_absolute_action_error=float(np.max(np.abs(action-output))),
        all_parameters_exact=True,source_dataset_required=False,
        action_sha256=hashlib.sha256(action.tobytes()).hexdigest(),bridge=check_action(action))
    audit.save()


def rdma_counters():
    values={}
    for path in Path("/sys/class/infiniband").glob("*/ports/*/counters/port_*_data"):
        try:values[str(path)]=int(path.read_text())
        except (OSError,ValueError):pass
    return values


def distributed(args,audit):
    import jax
    import jax.numpy as jnp
    import numpy as np
    from flax import nnx
    from jax.experimental import multihost_utils
    from openpi.training import sharding,data_loader,model_only
    from openpi.models import model as model_lib
    assert jax.process_count()==2 and jax.device_count()==16
    hardware_identity(audit,8)
    assert os.environ.get("NCCL_NET")=="IB" and os.environ.get("NCCL_IB_DISABLE")=="0"
    before=rdma_counters()
    mesh=sharding.make_mesh(8)
    data_sharding=jax.sharding.NamedSharding(mesh,jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    replica=jax.sharding.NamedSharding(mesh,jax.sharding.PartitionSpec())
    local=np.full((8,4*1024*1024),jax.process_index()+1,dtype=np.float32)
    global_array=jax.make_array_from_process_local_data(data_sharding,local)
    reduce=jax.jit(lambda x:x.sum(axis=0),in_shardings=data_sharding,out_shardings=replica)
    result=audit.phase("JAX_16GPU_cross_node_allreduce",lambda:jax.block_until_ready(reduce(global_array)))
    np.testing.assert_array_equal(np.asarray(result),np.full(4*1024*1024,24,dtype=np.float32))
    times=[]
    for _ in range(3):
        start=time.monotonic()
        jax.block_until_ready(reduce(global_array))
        times.append(time.monotonic()-start)
    after=rdma_counters()
    audit.record["collective"]=dict(global_device_count=16,process_count=2,
        output_MiB=16,seconds=times,correct_sum=24,NCCL_NET="IB",
        HCA_counter_delta={k:after[k]-before[k] for k in before.keys()&after.keys()})
    del global_array,local,result
    c=config_for(args,"distributed")
    # Real native loader and real registered global batch; no optimizer update.
    loader=audit.phase("native_global256_dataloader",lambda:data_loader.create_data_loader(
        dataclasses.replace(c,num_workers=4),sharding=data_sharding,shuffle=False,num_batches=1))
    raw_loader=loader._data_loader.torch_loader
    sampler_indices=np.asarray(list(raw_loader.sampler)[:128],dtype=np.int64)
    gathered=np.asarray(multihost_utils.process_allgather(sampler_indices))
    assert gathered.shape==(2,128) and not set(gathered[0])&set(gathered[1])
    observation,actions=audit.phase("native_global256_batch",lambda:next(iter(loader)))
    assert observation.state.shape==(256,32) and actions.shape==(256,50,32)
    audit.record["native_batch"]=dict(global_batch=256,local_batch=128,GPUs_per_node=8,
        fsdp_devices=8,actual_process_sampler_disjoint=True,
        local_first_indices=sampler_indices[:8].tolist())
    params=strict_load(c,audit)
    shapes=jax.tree.map(lambda x:jax.ShapeDtypeStruct(x.shape,x.dtype),params)
    specs=sharding.fsdp_sharding(shapes,mesh)
    def put(value,spec):
        return jax.make_array_from_callback(value.shape,spec,lambda index:value[index])
    device_params=audit.phase("native_FSDP_parameter_initialization",
        lambda:jax.block_until_ready(jax.tree.map(put,params,specs)))
    model=c.model.load(device_params)
    forward,state=forward_function(model,mesh,data_sharding)
    with sharding.set_mesh(mesh):
        result=audit.phase("native_global256_real_3B_forward",lambda:forward(state,observation,actions))
        baseline=assert_finite_forward(result)
    audit.record["forward_metrics"]=baseline
    wrapper=types.SimpleNamespace(params=nnx.state(model),
        ema_params=nnx.state(model) if c.ema_decay is not None else None)
    audit.phase("distributed_parameter_only_export",lambda:model_only.save_model_only(wrapper,loader,c,0))
    checkpoint=c.checkpoint_dir/"000000"
    if audit.rank==0:
        audit.record["checkpoint"]=verify_checkpoint(checkpoint)
    assert not (Path(c.model_only_runtime_cache)/"model_export_000000").exists()
    restored=audit.phase("distributed_checkpoint_full_parameter_restore",
        lambda:model_lib.restore_params(checkpoint/"params",restore_type=np.ndarray))
    assert tree_sha(restored)==audit.record["base"]["payload_sha256"]
    reloaded=jax.tree.map(put,restored,specs)
    loaded_model=c.model.load(reloaded)
    new_state=nnx.state(loaded_model)
    with sharding.set_mesh(mesh):
        repeat=audit.phase("native_global256_reloaded_forward",
            lambda:forward(new_state,observation,actions))
        recovered=assert_finite_forward(repeat)
    np.testing.assert_allclose(recovered["loss"],baseline["loss"],rtol=1e-6,atol=1e-6)
    audit.record["roundtrip"]=dict(all_parameters_exact=True,forward_before=baseline,
        forward_after=recovered,loss_absolute_error=abs(recovered["loss"]-baseline["loss"]))
    audit.save()
    multihost_utils.sync_global_devices("GPU-qualification-complete")
    jax.distributed.shutdown()


def reload_only(args,audit):
    import numpy as np
    hardware_identity(audit,1)
    c=config_for(args,"reload")
    checkpoint=Path(args.checkpoint)
    audit.record["checkpoint"]=verify_checkpoint(checkpoint)
    fixed=load_fixed(Path(args.reference)/"fixed_observation.npz")
    noise=np.load(Path(args.reference)/"fixed_noise.npy",allow_pickle=False)
    expected=np.load(Path(args.reference)/"reference_actions.npy",allow_pickle=False)
    actual_policy=audit.phase("fresh_process_native_policy_reload",lambda:reload_policy(c,checkpoint))
    import jax
    from benchmark2027_runtime import fingerprint, freeze_or_check
    if os.environ["PI05_NUMERICS_MODE"] != "replay":
        raise RuntimeError("Cross-process golden comparison requires frozen numerical replay")
    freeze_or_check(fingerprint(actual_policy,actual_policy._input_transform(jax.tree.map(lambda x:x,fixed)),noise),
                    audit.record["numerical_runtime"],audit.stage)
    action=audit.phase("fresh_process_real_3B_inference",
                       lambda:actual_policy.infer(fixed,noise=noise)["actions"])
    np.testing.assert_allclose(action,expected,rtol=1e-5,atol=1e-5)
    audit.record["roundtrip"]=dict(max_absolute_action_error=float(np.max(np.abs(action-expected))),
        bridge=check_action(action),source_dataset_required=False,base_weight_path_required=False)
    audit.save()


def numerics(args,audit):
    """Read-only full-sampler comparison using existing weights, no save/update."""
    import jax
    import numpy as np
    from benchmark2027_runtime import fingerprint, freeze_or_check
    hardware_identity(audit,1)
    c=config_for(args,"numerics")
    fixed=load_fixed(Path(args.reference)/"fixed_observation.npz")
    noise=np.load(Path(args.reference)/"fixed_noise.npy",allow_pickle=False)
    actual=audit.phase("native_policy_reload",lambda:reload_policy(c,Path(args.checkpoint)))
    contract=fingerprint(actual,actual._input_transform(jax.tree.map(lambda x:x,fixed)),noise)
    if os.environ["PI05_NUMERICS_MODE"]=="replay":
        freeze_or_check(contract,audit.record["numerical_runtime"],audit.stage)
    action=audit.phase("full_sampler",lambda:actual.infer(fixed,noise=noise)["actions"])
    repeat=audit.phase("full_sampler_repeat",lambda:actual.infer(fixed,noise=noise)["actions"])
    from benchmark2027_runtime import library_identity
    assert library_identity()==audit.record["numerical_runtime"]
    np.testing.assert_array_equal(action,repeat)
    np.save(audit.stage/"actions.npy",action,allow_pickle=False)
    audit.record["repeat_max_abs"]=float(np.max(abs(action-repeat)))
    audit.record["bridge"]=check_action(action)
    if os.environ["PI05_NUMERICS_MODE"]=="capture":
        audit.record["numerical_profile"]=freeze_or_check(contract,audit.record["numerical_runtime"],audit.stage)
    if args.expected_actions:
        expected=np.load(args.expected_actions,allow_pickle=False)
        audit.record["controlled_reference_max_abs"]=float(np.max(abs(action-expected)))
        audit.save()
        np.testing.assert_allclose(action,expected,rtol=1e-5,atol=1e-5)
    historical=np.load(Path(args.reference)/"reference_actions.npy",allow_pickle=False)
    audit.record["historical_reference_diagnostic_max_abs"]=float(np.max(abs(action-historical)))
    audit.record["historical_reference_unchanged"]=True
    audit.save()


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument("--mode",choices=("single","distributed","reload","numerics"),required=True)
    parser.add_argument("--population",choices=("official26","curated25_v4"),default="official26")
    parser.add_argument("--out",required=True)
    parser.add_argument("--runtime",required=True)
    parser.add_argument("--source-snapshot",required=True)
    parser.add_argument("--checkpoint")
    parser.add_argument("--reference")
    parser.add_argument("--expected-actions")
    args=parser.parse_args()
    rank=int(os.environ.get("NODE_RANK",os.environ.get("RANK","0"))) if args.mode=="distributed" else 0
    from benchmark2027_runtime import ensure_bootstrap
    ensure_bootstrap(Path(args.runtime)/"numerics"/f"node_{rank}")
    audit=Audit(args,rank)
    try:
        if args.mode=="distributed":
            # Check assigned GPUs before initializing JAX on them.
            import torch
            assert torch.cuda.device_count()==8
            for name in ("HTTP_PROXY","HTTPS_PROXY","ALL_PROXY","http_proxy","https_proxy","all_proxy"):
                os.environ.pop(name,None)
            import jax
            host=os.environ["MASTER_ADDR"]
            master=socket.gethostbyname(host)
            port=int(os.environ.get("MASTER_PORT","23456"))
            jax.distributed.initialize(coordinator_address=f"{master}:{port}",
                num_processes=2,process_id=rank,local_device_ids=list(range(8)),
                initialization_timeout=300)
            distributed(args,audit)
        elif args.mode=="single":
            single(args,audit)
        elif args.mode=="numerics":
            numerics(args,audit)
        else:
            reload_only(args,audit)
        audit.record["status"]="PASS"
        audit.save()
        audit.event("qualification_complete",status="PASS")
    except BaseException:
        audit.record["status"]="FAIL"
        audit.record["original_failure"]=traceback.format_exc()
        audit.save()
        print(audit.record["original_failure"],file=sys.stderr,flush=True)
        raise


if __name__=="__main__":
    main()
