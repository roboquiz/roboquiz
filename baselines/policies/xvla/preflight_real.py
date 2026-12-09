"""One-batch GPU preflight for the real-data XVLA launcher.

This intentionally exercises the same model, processor, data reader, CUDA
convolution and backward path used by training.  It runs before distributed
launch so a missing dependency or incompatible CUDA stack fails before all
workers are started.
"""
from __future__ import annotations

import argparse
import time

import torch

from datasets import create_dataloader
from models.modeling_xvla import XVLA
from models.processing_xvla import XVLAProcessor


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--models", required=True)
    p.add_argument("--metas", required=True)
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("XVLA preflight requires CUDA")
    device = torch.device("cuda:0")
    # Exercise a small CUDA kernel before loading the full model.
    x = torch.randn(1, 3, 16, 16, device=device)
    w = torch.randn(4, 3, 3, 3, device=device)
    torch.nn.functional.conv2d(x, w)
    print(
        f"[xvla-preflight] device={torch.cuda.get_device_name(0)} "
        f"torch={torch.__version__} cudnn={torch.backends.cudnn.version()}",
        flush=True,
    )
    start = time.time()
    model = XVLA.from_pretrained(args.models).to(device)
    processor = XVLAProcessor.from_pretrained(args.models)
    loader = create_dataloader(
        batch_size=1,
        metas_path=args.metas,
        num_actions=model.num_actions,
        action_mode=model.action_mode,
        training=False,
        num_workers=0,
    )
    batch = next(iter(loader))
    language = processor.encode_language(batch["language_instruction"])
    batch.pop("language_instruction", None)
    inputs = {**batch, **language}
    inputs = {key: value.to(device, non_blocking=True) for key, value in inputs.items()}
    model.train()
    output = model(**inputs)
    loss = sum(output.values())
    loss.backward()
    print(
        f"[xvla-preflight] batch image={tuple(batch['image_input'].shape)} "
        f"action={tuple(batch['action'].shape)} loss={float(loss.detach()):.5f} "
        f"elapsed={time.time() - start:.1f}s OK",
        flush=True,
    )


if __name__ == "__main__":
    main()
