"""Keep fixed-input FP32 inference independent of training's cuDNN tuning flag."""
from contextlib import contextmanager
import torch

def backend_identity():
    return {
        "cuda_autocast":torch.is_autocast_enabled(),
        "cudnn_enabled":torch.backends.cudnn.enabled,
        "cudnn_benchmark":torch.backends.cudnn.benchmark,
        "cudnn_deterministic":torch.backends.cudnn.deterministic,
        "cudnn_allow_tf32":torch.backends.cudnn.allow_tf32,
        "matmul_allow_tf32":torch.backends.cuda.matmul.allow_tf32,
        "float32_matmul_precision":torch.get_float32_matmul_precision(),
    }

@contextmanager
def fixed_fp32_inference():
    # Preserve every training flag on exit. Do not enable training determinism,
    # change TF32 policy, or relax the saved/reloaded inference criterion.
    with torch.no_grad(), torch.autocast("cuda",enabled=False), torch.backends.cudnn.flags(
        enabled=torch.backends.cudnn.enabled,benchmark=False,
        benchmark_limit=torch.backends.cudnn.benchmark_limit,
        deterministic=torch.backends.cudnn.deterministic,
        allow_tf32=torch.backends.cudnn.allow_tf32,
    ):
        yield
