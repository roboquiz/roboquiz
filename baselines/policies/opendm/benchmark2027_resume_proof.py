"""Bounded distributed continuous-vs-resumed proof using the real DM05 base.

Not a formal training entry. At most four optimizer updates; only the continuous
branch's step2 is exported. End-state hashes include every local parameter and
optimizer tensor, LR scheduler, CPU/CUDA/Python/NumPy RNG, and actual model inputs.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import random

import numpy as np
import torch
import torch.distributed as dist
from transformers import TrainerCallback
import benchmark2027_train as training
from benchmark2027_checkpoint import validate_resume


def fingerprint(value):
    h = hashlib.sha256()

    def visit(x):
        if torch.is_tensor(x):
            t = x.detach().cpu().contiguous()
            h.update(str((t.dtype, tuple(t.shape))).encode())
            # Bound extra host memory while hashing real multi-GB shards.
            raw = t.reshape(-1).view(torch.uint8).numpy()
            for start in range(0, raw.size, 16 * 1024 * 1024):
                h.update(memoryview(raw[start:start + 16 * 1024 * 1024]))
        elif isinstance(x, np.ndarray):
            h.update(str((x.dtype, x.shape)).encode()); h.update(x.tobytes())
        elif isinstance(x, dict):
            for k in sorted(x, key=str): h.update(str(k).encode()); visit(x[k])
        elif isinstance(x, (tuple, list)):
            for v in x: visit(v)
        else:
            h.update(repr(x).encode())
    visit(value)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--resume-from-checkpoint", type=Path)
    a = p.parse_args()
    assert os.environ.get("DM05_CHECKPOINT_MODE") == "full_state"
    assert int(os.environ["WORLD_SIZE"]) == 8
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    if a.resume_from_checkpoint:
        validate_resume(a.resume_from_checkpoint, training.recipe(), hash_payload=rank == 0)
    dist.barrier()
    if rank == 0: a.output.mkdir(exist_ok=False, parents=True)
    dist.barrier()
    exp = training.make_experiment(a.output, qualification_steps=4,
                                   resume_from_checkpoint=a.resume_from_checkpoint)
    # Same native model/optimizer/precision/data as formal; six updates total
    # across continuous4 + resumed2. Only save the one reference checkpoint.
    exp.trainer_config.save_steps = 2
    exp.qualification_inference_reference = True
    exp._initialize_train()
    trainer = exp.trainer
    inputs_seen = []
    native_compute = trainer.compute_loss

    def compute(model, inputs, *args, **kwargs):
        inputs_seen.append(dict(step=trainer.state.global_step + 1,
                                sha256=fingerprint({k: v for k, v in inputs.items() if k != "_target_continuity"})))
        return native_compute(model, inputs, *args, **kwargs)
    trainer.compute_loss = compute

    class EndProof(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            # Native DefaultFlowCallback has already selected its save points.
            # The uninterrupted branch saves step2 only; resumed writes no cp.
            control.should_save = not a.resume_from_checkpoint and state.global_step == 2

        def on_train_end(self, args, state, control, **kwargs):
            parameter_digest = fingerprint(dict(trainer.model_wrapped.named_parameters()))
            optimizer_digest = fingerprint(trainer.optimizer.state_dict())
            rng = dict(cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all(),
                       python=random.getstate(), numpy=np.random.get_state())
            record = dict(rank=rank, optimizer_step=state.global_step,
                          parameter_sha256=parameter_digest, optimizer_sha256=optimizer_digest,
                          scheduler_sha256=fingerprint(trainer.lr_scheduler.state_dict()),
                          rng_sha256=fingerprint(rng), actual_inputs=inputs_seen,
                          microbatch=args.per_device_train_batch_size,
                          accumulation=args.gradient_accumulation_steps,
                          world_size=args.world_size, formal_training=False)
            (a.output / f"continuation.rank{rank}.json").write_text(json.dumps(record, indent=2) + "\n")
    trainer.add_callback(EndProof())
    trainer.train(resume_from_checkpoint=str(a.resume_from_checkpoint) if a.resume_from_checkpoint else None)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
