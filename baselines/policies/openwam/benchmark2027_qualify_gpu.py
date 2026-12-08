"""Bounded native OpenWAM full-sampler save/reload qualification, no optimizer."""
from __future__ import annotations
import argparse
import contextlib
import gc
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

POLICY = Path(__file__).resolve().parent
ROOT = POLICY / "OpenWAM"
sys.path.insert(0, str(ROOT))
FOUNDATION = Path("./runs")
WEIGHT_SHA = "180a02653118b0f96da28a9cae9ec7b4c1c1e6cd0e4608b56c7b4884f8001d3d"


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(16 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2, default=str))
    os.replace(temporary, path)


def prepare(args):
    import numpy as np
    from PIL import Image
    from omegaconf import OmegaConf
    from openwam.dataloader.benchmark2027_ee20 import transform_eef20
    from openwam.deploy.obs_preprocess import ObsPreprocessor
    out = Path(args.fixture)
    out.mkdir(parents=True, exist_ok=False)
    cfg = OmegaConf.load(FOUNDATION / "config.yaml")
    # Keep every Foundation model component/head; select the existing EE20 processor.
    cfg.dataloader = OmegaConf.load(ROOT / "configs/dataloader/benchmark2027_ee20.yaml")
    # Published /path/to placeholders are resource locations, never initialization weights.
    cfg.model.video_backbone.model_path = str(out)
    cfg.model.video_backbone.encoder.model_path = str(out)
    cfg.training.finetune_ckpt_path = None
    cfg.training.resume_ckpt_path = None
    cfg.training.save_full_states_for_resume = False
    cfg.training.save_steps = 5000
    stats = Path(cfg.dataloader.normalization_stats_path)
    shutil.copy2(stats, out / "normalization_stats.npy")
    shutil.copytree(FOUNDATION / "tokenizer", out / "tokenizer")
    OmegaConf.save(cfg, out / "config.yaml")
    with np.load(args.fixed_observation, allow_pickle=False) as source:
        mapping = dict(head_camera="cam_high", left_wrist_camera="cam_left_wrist", right_wrist_camera="cam_right_wrist")
        images = {}
        for dest, key in mapping.items():
            array = source[key]
            if array.shape[0] == 3 and array.shape[-1] != 3:
                array = np.moveaxis(array, 0, -1)
            if np.issubdtype(array.dtype, np.floating):
                array = np.clip(array * 255, 0, 255).astype(np.uint8)
            images[dest] = Image.fromarray(np.ascontiguousarray(array), mode="RGB")
        state = transform_eef20(source["state"][None])[0].astype(np.float32)
        payload = dict(images=images, state=state, prompt=str(source["prompt"]))
    actual = ObsPreprocessor.from_cfg(cfg).preprocess(payload)
    np.savez_compressed(out / "fixed_input.npz", image=np.asarray(actual["image"]),
                        state=actual["state"], prompt=np.asarray(actual["prompt"]))
    write(out / "fixture_manifest.json", dict(source_observation=args.fixed_observation,
        source_observation_sha256=sha(args.fixed_observation), RGB=True,
        extra_action_shift=0, state_frame="per_arm_robot_base",
        fixture_sha256=sha(out / "fixed_input.npz"), normalization_sha256=sha(out / "normalization_stats.npy"),
        physical_action_dim=20, internal_action_dim=80, horizon=32, denoise_steps=10,
        source_commit=os.environ.get("SOURCE_COMMIT"), training_started=False, rollout_started=False))


def tensor_hash(tensor):
    import torch
    value = tensor.detach().cpu().contiguous()
    return hashlib.sha256(value.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def state_manifest(architecture):
    return {key:dict(shape=list(tensor.shape),dtype=str(tensor.dtype),sha256=tensor_hash(tensor))
            for key,tensor in sorted(architecture.state_dict().items())}


def check_pretrained(architecture, weight):
    import torch
    from safetensors import safe_open
    loaded = state_manifest(architecture)
    with safe_open(str(weight), framework="pt", device="cpu") as file:
        if set(loaded) != set(file.keys()):
            raise RuntimeError("Strict checkpoint key set changed")
        for key in file.keys():
            tensor = file.get_tensor(key)
            # Native VAE paths may retain FP32 parameters. BF16 -> FP32 is exact;
            # require identical promoted bits rather than confusing dtype with bad weights.
            if loaded[key]["dtype"] == "torch.float32" and tensor.dtype == torch.bfloat16:
                tensor = tensor.float()
            if loaded[key]["sha256"] != tensor_hash(tensor):
                raise RuntimeError(f"Actual loaded tensor differs from Foundation: {key}")
    return loaded


def runtime_identity():
    import ctypes
    import importlib.metadata
    import torch
    import accelerate
    assert torch.__version__ == "2.7.1+cu128" and torch.version.cuda == "12.8"
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    runtime=ctypes.CDLL(str(Path(sys.prefix)/"lib/python3.13/site-packages/nvidia/cuda_runtime/lib/libcudart.so.12"))
    actual_cuda=ctypes.c_int()
    assert runtime.cudaRuntimeGetVersion(ctypes.byref(actual_cuda))==0 and actual_cuda.value==12080
    prop = torch.cuda.get_device_properties(0)
    assert prop.total_memory >= 79 * 1024**3
    cudnn = Path(sys.prefix) / "lib/python3.13/site-packages/nvidia/cudnn/lib"
    nvcc = Path(os.environ["CUDA_HOME"]) / "bin/nvcc"
    nvcc_version = subprocess.check_output([str(nvcc), "-V"], text=True, timeout=30)
    assert "release 12.8," in nvcc_version
    mapped = sorted({line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines() if "/libcudnn" in line})
    assert mapped and all(Path(p).resolve().parent == cudnn.resolve() for p in mapped), mapped
    return dict(python=sys.executable,version=sys.version,torch=torch.__version__,cuda=torch.version.cuda,actual_cuda=actual_cuda.value,
        accelerate=accelerate.__version__,cudnn=torch.backends.cudnn.version(),cudnn_mapped=mapped,
        GPU=dict(name=prop.name,uuid=str(getattr(prop,"uuid","UNAVAILABLE")),memory=prop.total_memory),
        packages={p:importlib.metadata.version(p) for p in ("transformers","diffusers","numpy","safetensors")},
        cuda_home=os.environ["CUDA_HOME"],nvcc_version=nvcc_version,nvcc_sha256=sha(nvcc),
        source=str(ROOT),compile_enabled=False,dit_cache_enabled=False,decode_video=False,
        full_joint_denoise_steps=10,cudnn_benchmark=torch.backends.cudnn.benchmark,
        cudnn_deterministic=torch.backends.cudnn.deterministic,
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32)


@contextlib.contextmanager
def observe_noise(destination, label):
    """Observe native draws without replacing tensors, generators, or sampler math."""
    import torch
    import numpy as np
    original = {name:getattr(torch,name) for name in ("randn","randn_like")}
    records = []
    def wrap(name):
        def draw(*args,**kwargs):
            value = original[name](*args,**kwargs)
            raw = value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
            filename=f"{label}_noise_{len(records):02d}.npy"
            np.save(destination/filename,raw,allow_pickle=False)
            records.append(dict(operation=name,shape=list(value.shape),dtype=str(value.dtype),
                sha256=hashlib.sha256(raw.tobytes()).hexdigest(),file=filename))
            return value
        return draw
    for name in original:setattr(torch,name,wrap(name))
    try:yield records
    finally:
        for name,fn in original.items():setattr(torch,name,fn)


def build_engine(directory, weight_name=None):
    from omegaconf import OmegaConf
    from openwam.deploy.model_loader import load_from_checkpoint_dir
    from openwam.deploy.server import merge_deploy_cfg
    from openwam.deploy.engine import JointInferenceEngine
    validate_tokenizer_assets(OmegaConf.load(Path(directory)/"config.yaml"),Path(directory))
    cfg, architecture = load_from_checkpoint_dir(str(directory),device="cuda:0",ckpt_name=weight_name)
    # Match this branch's XPolicyLab adapter correctness settings.
    deploy=OmegaConf.create(dict(inference=dict(denoise_steps=10,denoise_mode="sync",inference_mode="sync",
        num_frames=33,video_num_frames=9,height=384,width=320),optimization=dict(decode_video=False,
        dit_cache=dict(enabled=False),compile=dict(enabled=False),prompt_embed_cache=dict(enabled=True,maxsize=32))))
    cfg=merge_deploy_cfg(cfg,deploy)
    assert not architecture.training
    return cfg,architecture,JointInferenceEngine(cfg,architecture=architecture)


def validate_tokenizer_assets(cfg, directory):
    from omegaconf import OmegaConf
    subdir=OmegaConf.select(cfg,"model.video_backbone.tokenizer.subdir",default=None)
    if subdir:
        path=Path(directory)/str(subdir)
        if not path.is_dir() or not any(p.is_file() for p in path.rglob("*")):
            raise FileNotFoundError(f"Required checkpoint-local tokenizer missing: {path}")


def full_sample(engine, fixture, out, label):
    import numpy as np
    from PIL import Image
    with np.load(fixture/"fixed_input.npz",allow_pickle=False) as file:
        conditions=dict(first_frame_image=[Image.fromarray(file["image"],mode="RGB")],
                        prompt=str(file["prompt"]),proprio=file["state"],seed=42,tiled=True)
    with observe_noise(out,label) as noise:
        result=engine.generate(conditions)
    actions=result["actions"]
    if hasattr(actions,"detach"):actions=actions.detach().float().cpu().numpy()
    actions=np.asarray(actions)
    assert actions.shape==(32,20) and np.isfinite(actions).all(),actions.shape
    assert noise, "No native sampling noise was observed"
    np.save(out/(label+"_actions.npy"),actions,allow_pickle=False)
    return actions,noise


def run(args):
    import numpy as np
    import torch
    from accelerate import Accelerator
    from omegaconf import OmegaConf
    from openwam.train.utils.checkpointing import save_weights
    out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    record=dict(mode=args.mode,source_commit=os.environ.get("SOURCE_COMMIT"),training_started=False,
                optimizer_updates=0,rollout_started=False,phases={})
    def save():write(out/"qualification.json",record)
    def phase(name,fn):
        print(name+"_start",flush=True);start=time.monotonic();value=fn()
        torch.cuda.synchronize();record["phases"][name]=dict(status="PASS",seconds=time.monotonic()-start)
        save();print(name+"_pass",flush=True);return value
    save()
    try:
        record["environment"]=runtime_identity();save()
        def preflight_accelerate():
            probe=torch.nn.Linear(2,2,device="cuda",dtype=torch.bfloat16).eval()
            state=Accelerator(mixed_precision="bf16").get_state_dict(probe)
            assert set(state)=={"weight","bias"} and all(torch.isfinite(v).all() for v in state.values())
        phase("native_accelerate_state_dict_preflight",preflight_accelerate)
        torch.manual_seed(0)
        fixture=Path(args.fixture)
        if args.mode=="baseline":
            weight=FOUNDATION/"checkpoint_step_154000.safetensors"
            assert sha(weight)==WEIGHT_SHA
            record["foundation"]=dict(path=str(weight),sha256=WEIGHT_SHA)
            cfg,architecture,engine=phase("strict_Foundation_load",lambda:build_engine(fixture,str(weight)))
            actual=phase("all_2089_loaded_tensor_hashes",lambda:check_pretrained(architecture,weight))
            assert len(actual)==2089
            write(out/"loaded_tensor_manifest.json",actual)
        else:
            artifact=Path(args.artifact)
            cfg,architecture,engine=phase("independent_native_reload",lambda:build_engine(artifact,"checkpoint_step_0.safetensors"))
            loaded=phase("independent_loaded_tensor_hashes",lambda:state_manifest(architecture))
            expected_manifest=Path(args.expected_actions).parent/"loaded_tensor_manifest.json"
            assert loaded==json.loads(expected_manifest.read_text())
            write(out/"loaded_tensor_manifest.json",loaded)
        before,noise=phase("full_10_step_joint_inference",lambda:full_sample(engine,fixture,out,"first"))
        repeat,repeat_noise=phase("full_10_step_repeat",lambda:full_sample(engine,fixture,out,"repeat"))
        np.testing.assert_allclose(before,repeat,rtol=1e-5,atol=1e-5)
        noise_key=lambda items:[{k:v for k,v in n.items() if k!="file"} for n in items]
        assert noise_key(noise)==noise_key(repeat_noise)
        record["repeat_max_abs"]=float(np.max(abs(before-repeat)))
        record["initial_noise"]=noise_key(noise)
        if args.mode=="baseline":
            artifact=Path(args.artifact);artifact.mkdir(parents=True,exist_ok=False)
            architecture.save_assets_for_deployment(str(artifact),cfg)
            validate_tokenizer_assets(cfg,artifact)
            OmegaConf.save(cfg,artifact/"config.yaml")
            shutil.copy2(fixture/"normalization_stats.npy",artifact/"normalization_stats.npy")
            shutil.copy2(os.environ["SOURCE_SNAPSHOT"],artifact/"source_snapshot.tar")
            phase("native_model_only_save",lambda:save_weights(Accelerator(mixed_precision="bf16"),architecture,str(artifact),0,final=True))
            receipt=json.loads((artifact/"checkpoint_step_0.manifest.json").read_text())
            assert sha(artifact/receipt["weight_file"])==receipt["sha256"]
            for asset in receipt["deploy_assets"]:
                assert sha(artifact/asset["path"])==asset["sha256"]
            del architecture,engine;gc.collect();torch.cuda.empty_cache()
            cfg,architecture,engine=phase("same_process_independent_reload",lambda:build_engine(artifact,"checkpoint_step_0.safetensors"))
            reloaded_state=phase("saved_payload_tensor_hashes",lambda:state_manifest(architecture))
            assert reloaded_state==actual
            recovered,recovered_noise=phase("reloaded_full_10_step_joint_inference",lambda:full_sample(engine,fixture,out,"reloaded"))
            np.testing.assert_allclose(recovered,before,rtol=1e-5,atol=1e-5)
            assert noise_key(noise)==noise_key(recovered_noise)
            record["save_reload_max_abs"]=float(np.max(abs(recovered-before)))
            expected_file=out/"first_actions.npy"
        else:
            expected_file=Path(args.expected_actions)
            expected=np.load(expected_file,allow_pickle=False)
            record["cross_process_max_abs"]=float(np.max(abs(before-expected)));save()
            np.testing.assert_allclose(before,expected,rtol=1e-5,atol=1e-5)
            expected_record=json.loads((expected_file.parent/"qualification.json").read_text())
            assert record["initial_noise"]==expected_record["initial_noise"]
        # This is a bridge preflight, not a simulator execution.
        from openwam.dataloader.utils.poses import eef20_to_arms
        poses=eef20_to_arms(before)
        assert all(np.isfinite(value).all() for value in poses)
        for pose in (poses[0],poses[2]):
            np.testing.assert_allclose(np.linalg.norm(pose[:,3:7],axis=-1),1,rtol=1e-5,atol=1e-5)
        record["bridge"]=dict(physical_action_dim=20,quaternion_order="wxyz",finite=True)
        bad=[str(p.relative_to(artifact)) for p in artifact.rglob("*") if any(k in str(p.relative_to(artifact)) for k in ("training_state","optimizer","accel_state","pytorch_model_fsdp","rng_state"))]
        assert not bad
        record["artifact"]=dict(path=str(artifact),bytes=sum(p.stat().st_size for p in artifact.rglob("*") if p.is_file()),forbidden_files=bad,model_only_inference_checkpoint=True,optimizer_resume_supported=False)
        record["environment_after"]=runtime_identity()
        record["peak_allocated_bytes"]=torch.cuda.max_memory_allocated()
        record["peak_reserved_bytes"]=torch.cuda.max_memory_reserved()
        record["status"]="PASS";save()
    except BaseException:
        record["status"]="FAIL";record["original_failure"]=traceback.format_exc();save();raise


if __name__=="__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument("--mode",choices=("prepare","baseline","reload"),required=True)
    parser.add_argument("--fixture",required=True)
    parser.add_argument("--fixed-observation")
    parser.add_argument("--out")
    parser.add_argument("--artifact")
    parser.add_argument("--expected-actions")
    args=parser.parse_args()
    prepare(args) if args.mode=="prepare" else run(args)
