"""Verify actual runtime imports, not merely the existence of bin/python."""
import argparse
import importlib
import importlib.metadata
import json
import os
import sys
from pathlib import Path


def check(source, gpu_count=None):
    from runtime import configure
    configure(source)
    import torch
    import torchvision
    import transformers
    for module in ("diffusers", "hydra", "pyarrow", "av", "pandas", "scipy",
                   "einops", "accelerate", "qwen_vl_utils", "websockets",
                   "cosmos_integration.model", "cosmos_integration.qwen35_conditioner",
                   "cosmos_framework.inference.model"):
        importlib.import_module(module)
    from transformers import Qwen3_5ForConditionalGeneration  # noqa: F401
    if not torch.__version__.startswith("2.10.0") or torch.version.cuda != "12.8":
        raise RuntimeError(f"Need Torch 2.10.0/cu128, got {torch.__version__}/{torch.version.cuda}")
    if transformers.__version__ != "5.6.2":
        raise RuntimeError(f"Need transformers 5.6.2, got {transformers.__version__}")
    if torch.backends.cudnn.version() != 92000:
        raise RuntimeError(f"Need loaded cuDNN 9.20, got {torch.backends.cudnn.version()}")
    count = torch.cuda.device_count()
    if gpu_count is not None and count != gpu_count:
        raise RuntimeError(f"Need {gpu_count} visible CUDA GPUs, got {count}")
    if gpu_count:
        # Check every assigned GPU with a tiny operation, not just NVML presence.
        for index in range(count):
            with torch.cuda.device(index):
                x = torch.ones((8, 8), device=f"cuda:{index}")
                if not torch.isfinite(x @ x).all():
                    raise RuntimeError(f"CUDA smoke failed on GPU {index}")
    result = {"ready": True, "python": sys.executable, "prefix": sys.prefix,
              "base_prefix": sys.base_prefix, "torch": torch.__version__,
              "torchvision": torchvision.__version__, "transformers": transformers.__version__,
              "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
              "visible_gpus_at_check": count,
              "packages": {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()}}
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True)
    p.add_argument("--gpu-count", type=int)
    p.add_argument("--publish", type=Path)
    a = p.parse_args()
    result = check(a.source, a.gpu_count)
    if a.publish:
        temp = a.publish.with_name(a.publish.name+f".tmp.{os.getpid()}")
        temp.write_text(json.dumps(result, indent=2)+"\n")
        os.replace(temp, a.publish)
    print(json.dumps({k: v for k, v in result.items() if k != "packages"}), flush=True)
