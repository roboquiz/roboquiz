"""Run a branch-specific ACWM service inside one independent A800 allocation."""
import argparse
from http.server import HTTPServer
from pathlib import Path
import signal
import socket
import time

from pyrualean_full.acwm_server import handler_for, load_backend

from .common import file_ref, read, require, write


def verify_platform_device():
    """Compare the AIHC container's only A800 with CUDA's visible UUID."""
    import subprocess
    import torch

    raw=subprocess.check_output(["nvidia-smi","--query-gpu=uuid,name,pci.bus_id","--format=csv,noheader"],text=True)
    lines=raw.strip().splitlines()
    require(len(lines)==1 and torch.cuda.device_count()==1,"AIHC branch service requires one GPU")
    nvml,name,pci=(x.strip() for x in lines[0].split(","))
    cuda=str(torch.cuda.get_device_properties(0).uuid)
    require("A800" in name and nvml.lower().removeprefix("gpu-")==cuda.lower().removeprefix("gpu-"),
            "AIHC NVML and CUDA GPU identities differ")
    return dict(nvml_uuid=nvml,cuda_uuid=cuda,pci=pci)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",required=True)
    cfg=read(parser.parse_args().config)
    out=Path(cfg["output"])
    out.mkdir(exist_ok=False,parents=True)
    key=Path(cfg["token_file"])
    require(key.stat().st_mode & 0o077 == 0,"Private branch service token required")
    backend=load_backend(cfg["backend"],cfg["options"])
    require(backend.capabilities["model_id"]==cfg["model_id"],"Branch checkpoint identity changed")
    server=HTTPServer(("0.0.0.0",cfg["port"]),handler_for(backend,key.read_text().strip(),out))
    server.timeout=1
    url=f"http://{socket.gethostbyname(socket.gethostname())}:{cfg['port']}"
    write(out/"client.json",dict(url=url,token_file=str(key),expected_model_id=cfg["model_id"],timeout_s=180))
    write(out/"ready.json",dict(condition=cfg["condition"],capabilities=backend.capabilities,client=file_ref(out/"client.json")))
    stop=False
    def request_stop(*_):
        nonlocal stop
        stop=True
    signal.signal(signal.SIGTERM,request_stop)
    deadline=time.monotonic()+cfg["serving_limit_s"]
    try:
        while not stop and time.monotonic()<deadline and not (out/"stop").exists():
            server.handle_request()
    finally:
        server.server_close()
        write(out/"closed.json",dict(unix=time.time()))


if __name__=="__main__":
    main()
