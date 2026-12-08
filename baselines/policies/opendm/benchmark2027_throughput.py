"""Bounded 8-GPU microbatch timing probe using the native OpenDM trainer."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import time

def make_probe_experiment(output, steps=30):
    from benchmark2027_train import make_experiment, runtime_plan
    plan = runtime_plan(int(os.environ.get("WORLD_SIZE", "8")))
    if (plan["world_size"], plan["global_batch"], plan["microbatch"], plan["accumulation_steps"]) != (8, 128, 16, 1):
        raise ValueError("This probe requires exactly8 GPUs x microbatch16 x accumulation1")
    if steps != 30:
        raise ValueError("Bounded probe is exactly30 optimizer updates")
    experiment = make_experiment(output, qualification_steps=steps)
    experiment.trainer_config.save_strategy = "no"
    experiment.trainer_config.logging_steps = 1
    return experiment


def main():
    import torch
    import torch.distributed as dist
    from transformers import TrainerCallback
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    rank = int(os.environ["RANK"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    status = torch.tensor([0], device="cuda")
    if rank == 0:
        try:
            args.output.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            status[0] = 1
    dist.broadcast(status, src=0)
    if status.item():
        raise ValueError("Probe output exists; fresh identity required")
    dist.barrier()
    experiment = make_probe_experiment(args.output)
    experiment._initialize_train()
    trainer = experiment.trainer
    assert trainer.args.save_strategy.value == "no"
    assert trainer.args.max_steps == 30
    assert trainer.args.per_device_train_batch_size == 16
    assert trainer.args.gradient_accumulation_steps == 1

    def reject_persistence(*unused, **kw):
        raise RuntimeError("Throughput probe must not persist model or training state")
    trainer._save_checkpoint = reject_persistence
    trainer.save_state = reject_persistence
    trainer.accelerator.save_state = reject_persistence

    class Timing(TrainerCallback):
        def on_train_begin(self, train_args, state, control, **kwargs):
            torch.cuda.synchronize()
            self.previous = time.perf_counter()
            self.intervals = []
            self.probe = next(p for p in trainer.model_wrapped.parameters() if p.requires_grad and p.numel())
            count = min(4096, self.probe.numel())
            self.indices = torch.arange(count, device=self.probe.device, dtype=torch.long) * (self.probe.numel()-1) // max(count-1,1)
            self.before = self.digest()

        def digest(self):
            value = self.probe.detach().flatten()[self.indices].float().cpu().numpy()
            return hashlib.sha256(value.tobytes()).hexdigest()

        def on_step_end(self, train_args, state, control, **kwargs):
            torch.cuda.synchronize()
            elapsed = time.perf_counter()-self.previous
            value = torch.tensor([elapsed], device="cuda", dtype=torch.float64)
            dist.all_reduce(value, op=dist.ReduceOp.MAX)
            elapsed = float(value.item())
            self.intervals.append(elapsed)
            record = dict(rank=rank, step=state.global_step, seconds=elapsed,
                          peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
                          peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
                          unix=time.time(), global_batch=128, microbatch=16, accumulation=1)
            with (args.output / f"timings.rank{rank}.jsonl").open("a") as f:
                f.write(json.dumps(record, allow_nan=False)+"\n")
            self.previous = time.perf_counter()

        def on_train_end(self, train_args, state, control, **kwargs):
            stable = self.intervals[5:]
            assert state.global_step == 30 and len(stable) == 25
            assert all(math.isfinite(v) and v>0 for v in stable)
            after = self.digest()
            assert after != self.before, "No measured parameter update"
            forbidden = [str(p.relative_to(args.output)) for p in args.output.rglob("*")
                         if p.name.startswith("checkpoint-") or any(s in p.name for s in
                         ("optimizer", "training_state", ".distcp", "pytorch_model_fsdp", "rng_state", "scheduler.pt", "model.safetensors"))]
            assert not forbidden, forbidden
            mean = statistics.mean(stable)
            summary = dict(PASS=True, role="microbatch_throughput_probe", formal_training_started=False,
                           optimizer_updates=30, warmup_updates_discarded=5, timed_updates=25,
                           world_size=8, global_batch=128, microbatch=16, accumulation=1,
                           mean_seconds_per_step=mean, median_seconds_per_step=statistics.median(stable),
                           p95_seconds_per_step=sorted(stable)[math.ceil(.95*len(stable))-1],
                           examples_per_second=128/mean, projected_60k_hours=60000*mean/3600,
                           peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
                           peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
                           sampled_parameter_changed=True, probe_before=self.before, probe_after=after,
                           checkpoint_writes=0, forbidden_artifacts=forbidden, rank=rank, unix=time.time())
            (args.output/f"probe_summary.rank{rank}.json").write_text(json.dumps(summary,indent=2))
    trainer.add_callback(Timing())
    trainer.train(resume_from_checkpoint=None)
    dist.destroy_process_group()


if __name__ == "__main__":
    from torch.distributed.elastic.multiprocessing.errors import record
    record(main)()
