"""Authenticated single-GPU LingBot-VA fixed-action prediction service."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
import json
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import time

import numpy as np

CODE = Path("./baselines/third_party_clones/lingbot_va")
CKPT = Path("./checkpoints/acwm")
BASE = Path("./checkpoints/derived")
DATA = Path("./data/acwm_dataset")
from .config import RUN,JOB,GPU_UUID
from .resources import check_budget
CAMS = ("cam_head", "cam_left_wrist", "cam_right_wrist")


class Backend:
    def __init__(self):
        sys.path.insert(0, str(CODE))
        import torch
        from safetensors.torch import load_file
        from benchmark2027.scripts.evaluate_fdm_videos import encode_initial, decode_prediction
        from wan_va.acwm.checkpoint import strict_load_transformer
        from wan_va.acwm.contract import normalize_and_scatter, group_transition_actions, sha256_file
        from wan_va.acwm.fdm import FixedActionPredictor
        from wan_va.modules.utils import load_vae
        from wan_va.utils.scheduler import FlowMatchScheduler
        self.torch, self.load_file = torch, load_file
        self.encode, self.decode = encode_initial, decode_prediction
        self.normalize, self.group, self.sha = normalize_and_scatter, group_transition_actions, sha256_file
        self.stats = json.loads((CKPT / "normalization.json").read_text())
        manifest = json.loads((CKPT / "checkpoint_manifest.json").read_text())
        for file, key in [(CKPT / "transformer/config.json", "config_sha256"), (CKPT / "normalization.json", "normalization_sha256")]:
            if sha256_file(file) != manifest[key]:raise ValueError("Checkpoint component digest changed")
        self.device = torch.device("cuda:0")
        if os.environ.get('PYRUALEAN_DEVICE_IDENTITY'):
            from .leased_entry import verify_torch_device
            verify_torch_device()
        self.model, audit = strict_load_transformer(str(CKPT / "transformer"), dtype=torch.bfloat16, attn_mode="torch")
        self.model = self.model.to(self.device).eval()
        self.vae = load_vae(str(BASE / "vae"), torch.bfloat16, self.device).eval()
        self.predictor = FixedActionPredictor(self.model, FlowMatchScheduler(shift=5, sigma_min=0, extra_one_step=True))
        text_index = json.loads((DATA / "text_embeddings/index.json").read_text())
        self.texts = text_index.get("entries", text_index)
        self.cache = {}
        self.audit = dict(checkpoint=str(CKPT), checkpoint_step=50000,
                          expected_weight_sha256=manifest["weight_sha256"], strict_load_audit=audit,
                          source_commit=subprocess.check_output(["git", "-C", str(CODE), "rev-parse", "HEAD"], text=True).strip(),
                          gpu_uuid=str(torch.cuda.get_device_properties(0).uuid), torch=torch.__version__,
                          steps=25, seed_base=0, window_seeds=list(range(32)),future_samples_per_action=1,
                          separate_camera_vae=True, wrists_above_head_latent_layout=True)

    def text_embedding(self, instruction):
        key = hashlib.sha256(instruction.encode()).hexdigest()
        if key not in self.cache:
            record = self.texts[key]
            if record["instruction"] != instruction:raise ValueError("Instruction hash mismatch")
            path = DATA / record["path"]
            if self.sha(path) != record["sha256"]:raise ValueError("Text embedding file changed")
            value = self.load_file(str(path))["text_emb"][None].to(self.device, self.torch.bfloat16)
            if tuple(value.shape) != (1, 512, 4096):raise ValueError("Text embedding geometry mismatch")
            self.cache[key] = value
        return self.cache[key]

    def predict(self, payload):
        metadata = json.loads(str(payload["metadata"].item()))
        window=int(metadata["window_index"])
        if not 0 <= window < 32:raise ValueError("Complete adaptive forecast supports at most 1024 controls / 32 windows")
        seed=window
        instruction = metadata["instruction"]
        actions = np.asarray(payload["actions"], dtype=np.float32)
        if actions.shape != (32, 20) or not np.isfinite(actions).all():raise ValueError("Expected finite prescribed [32,20]")
        for offset in (0, 10):
            c1,c2=actions[:,offset+3:offset+6],actions[:,offset+6:offset+9]
            if (np.abs(np.linalg.norm(c1,axis=1)-1)>2e-3).any() or (np.abs(np.linalg.norm(c2,axis=1)-1)>2e-3).any() or (np.abs((c1*c2).sum(1))>2e-3).any():
                raise ValueError("Invalid column-major rot6D")
            if (actions[:,offset+9]<0).any() or (actions[:,offset+9]>1).any():raise ValueError("Invalid physical gripper01")
        rgb = [np.asarray(payload[c]) for c in CAMS]
        for array, shape in zip(rgb, [(256,320,3),(128,160,3),(128,160,3)]):
            if array.shape != shape or array.dtype != np.uint8:raise ValueError("Input RGB shape/dtype mismatch")
        started = time.monotonic()
        torch=self.torch
        with torch.inference_mode():
            initial = self.encode(self.vae, rgb, self.device)
            a, mask = self.normalize(actions, np.ones(32,dtype=bool), self.stats)
            a, mask = self.group(a, mask)
            if int(mask.sum()) != 640 or mask[:,0].any() or a[~mask].any():raise ValueError("Native action mask invariant failed")
            embedding = self.text_embedding(instruction)
            z = self.predictor.predict(initial, a[None].to(self.device,torch.bfloat16),
                                       mask[None].to(self.device), embedding, steps=25, seed=seed,
                                       session_id=metadata["plan_id"])
            if not torch.equal(z[:,:,:1], initial) or self.predictor.session_id is not None:
                raise RuntimeError("Initial conditioning/session reset invariant failed")
            parts = self.decode(self.vae,z)
        result = dict(plan_id=metadata["plan_id"], snapshot_hash=metadata["snapshot_hash"],
                      instruction_sha256=hashlib.sha256(instruction.encode()).hexdigest(),
                      action_sha256=hashlib.sha256(actions.tobytes()).hexdigest(),
                      seconds=time.monotonic()-started, steps=25, seed=seed,window_index=window,
                      base_plan_id=metadata["base_plan_id"],condition_kind=metadata["condition_kind"],
                      input_image_sha256={c:hashlib.sha256(a.tobytes()).hexdigest() for c,a in zip(CAMS,rgb)},
                      frames_per_camera=9, timestamps_s=(np.arange(9)*4/25).tolist(),
                      checkpoint_step=50000, initial_latent_preserved=True,
                      cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      model_condition_semantics=metadata["model_condition_semantics"])
        output=BytesIO();np.savez_compressed(output,metadata=json.dumps(result),**dict(zip(CAMS,parts)))
        with (RUN/"acwm_requests.jsonl").open("a") as stream:stream.write(json.dumps(result)+"\n")
        return output.getvalue()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--port",type=int,default=19391)
    p.add_argument("--runtime-limit",type=int,default=10800)
    p.add_argument("--split",choices=["development","test"],default="development")
    p.add_argument("--attempt",default="service_01");args=p.parse_args()
    started=time.time()
    check_budget(args.split)
    service_run=RUN/"service_attempts"/args.attempt
    service_run.mkdir(parents=True,exist_ok=False)
    token_path=JOB/"acwm.token"
    if not token_path.exists():
        fd=os.open(token_path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
        os.write(fd,secrets.token_urlsafe(32).encode());os.close(fd)
    token=token_path.read_text().strip()
    inventory=subprocess.check_output(["nvidia-smi","--id="+GPU_UUID,"--query-gpu=uuid,memory.used","--format=csv,noheader,nounits"],text=True).strip()
    uuid,memory=[x.strip() for x in inventory.split(",")]
    if uuid!=GPU_UUID:raise RuntimeError("Allocated GPU identity mismatch")
    lock=open("/tmp/idle-gpu-"+uuid+".lock","a+")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    processes=subprocess.check_output(["nvidia-smi","--id="+GPU_UUID,"--query-compute-apps=pid","--format=csv,noheader"],text=True).strip()
    if processes or int(memory)>512:raise RuntimeError("GPU not idle before qualification startup")
    (service_run/"process.json").write_text(json.dumps(dict(pid=os.getpid(),host=__import__("socket").gethostname(),gpu_uuid=uuid,started_unix=started,port=args.port,runtime_limit=args.runtime_limit),indent=2)+"\n")
    resources=RUN/"resource_sessions";resources.mkdir(exist_ok=True)
    (resources/(args.attempt+".start.json")).write_text(json.dumps(dict(pid=os.getpid(),gpu_uuid=uuid,started_unix=started,split=args.split,kind="acwm_service"))+"\n")
    def stop(*_):raise KeyboardInterrupt
    signal.signal(signal.SIGALRM,stop);signal.signal(signal.SIGTERM,stop);signal.alarm(args.runtime_limit)
    try:
        backend=Backend()
        (service_run/"ready.json").write_text(json.dumps(backend.audit,indent=2,default=str)+"\n")
        (RUN/"acwm_current.json").write_text(json.dumps(dict(attempt=args.attempt,pid=os.getpid(),ready=str(service_run/"ready.json"),gpu_uuid=uuid,port=args.port,split=args.split),indent=2)+"\n")
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*args):pass
            def do_GET(self):
                data=json.dumps(dict(ready=True,checkpoint_step=50000)).encode()
                self.send_response(200);self.end_headers();self.wfile.write(data)
            def do_POST(self):
                if not hmac.compare_digest(self.headers.get("Authorization",""),"Bearer "+token):
                    self.send_error(401);return
                try:
                    check_budget(args.split)
                    length=int(self.headers.get("Content-Length","0"))
                    if not 0<length<=5_000_000:raise ValueError("Invalid request size")
                    with np.load(BytesIO(self.rfile.read(length)),allow_pickle=False) as payload:data=backend.predict(payload)
                    self.send_response(200);self.send_header("Content-Type","application/octet-stream");self.end_headers();self.wfile.write(data)
                except Exception as exc:
                    data=json.dumps(dict(error=type(exc).__name__+": "+str(exc))).encode()
                    self.send_response(422);self.end_headers();self.wfile.write(data)
        server=HTTPServer(("0.0.0.0",args.port),Handler)
        print("ACWM_READY",json.dumps(dict(port=args.port,checkpoint_step=50000,gpu_uuid=uuid)),flush=True)
        server.serve_forever()
    finally:
        elapsed=time.time()-started
        (service_run/"release.json").write_text(json.dumps(dict(pid=os.getpid(),gpu_uuid=uuid,elapsed_gpu_seconds=elapsed,ended_unix=time.time()),indent=2)+"\n")
        (resources/(args.attempt+".release.json")).write_text(json.dumps(dict(pid=os.getpid(),gpu_uuid=uuid,elapsed_gpu_seconds=elapsed,ended_unix=time.time()),indent=2)+"\n")
        fcntl.flock(lock,fcntl.LOCK_UN);lock.close()


if __name__=="__main__":main()
