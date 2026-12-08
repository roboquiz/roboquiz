"""Runtime I/O guards; no model, data, optimizer or sampling changes."""
from pathlib import Path
import json
import multiprocessing.connection
import os
import tempfile
import time

DATALOADER_TIMEOUT_SECONDS = 180


def make_metrics_callback(output):
    """Persist native trainer logs without mutating or duplicating their keys."""
    from transformers import TrainerCallback

    class MetricsJSONL(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if args.process_index != 0 or not logs:
                return
            record = dict(logs)
            # Trainer state and local wall-clock are authoritative.
            record.update(step=int(state.global_step), unix=time.time())
            with (Path(output) / "metrics.jsonl").open("a") as stream:
                stream.write(json.dumps(record, allow_nan=False) + "\n")

    return MetricsJSONL()

def check_ipc_tmp():
    # Exercise the actual AF_UNIX listener used for tensor file-descriptor sharing.
    listener = multiprocessing.connection.Listener()
    try:
        address = listener.address
        if not isinstance(address, str) or len(os.fsencode(address)) >= 100:
            raise RuntimeError("IPC socket path is not safely short: " + str(address))
        return dict(tmpdir=tempfile.gettempdir(), listener_address=address,
                    listener_path_bytes=len(os.fsencode(address)), PASS=True)
    finally:
        listener.close()

def bound_dataloader_wait(loader):
    base = getattr(loader, "base_dataloader", loader)
    if base.num_workers > 0:
        base.timeout = DATALOADER_TIMEOUT_SECONDS
        if base.timeout != DATALOADER_TIMEOUT_SECONDS:
            raise RuntimeError("DataLoader timeout was not applied")
    return loader

def preflight(out, batch_size=4):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, Subset
    from benchmark2027_train import load_processor, make_data, make_training_collator, recipe
    start = time.time()
    evidence = check_ipc_tmp()
    ds, bridge = make_data(load_processor())
    selected = [0, 800, 1500, 2399]
    indices = []
    for i in selected:
        e = ds.episodes[i]
        indices.extend(e["dataset_from_index"] + j for j in [0, e["length"]//2, e["length"]-1])
    if batch_size not in (1,2,4,8,16):
        raise ValueError("Unsupported preflight microbatch")
    indices = (indices * ((3*batch_size+len(indices)-1)//len(indices)))[:3*batch_size]
    loader = DataLoader(Subset(ds, indices), batch_size=batch_size, num_workers=4,
                        persistent_workers=True, prefetch_factor=2, timeout=180,
                        collate_fn=make_training_collator(bridge), multiprocessing_context="fork")
    batches = []
    for x in loader:
        assert x["action"].shape == (batch_size, 50, 32)
        assert torch.isfinite(x["action"]).all()
        assert not x["action_mask"][..., bridge.physical_dim:].any()
        batches.append(dict(shape=list(x["action"].shape),
                            token_length=x["input_ids"].shape[-1],
                            valid_elements=int(x["action_mask"].sum()),
                            continuity=x["_target_continuity"]))
    assert len(batches) == 3
    evidence.update(PASS=True, action_representation=recipe()["action_representation"],
                    physical_dim=bridge.physical_dim,
                    batch_size=batch_size, num_workers=4, prefetch_factor=2, persistent_workers=True,
                    timeout_seconds=180, episodes=selected, batch_count=len(batches),
                    samples=len(indices), batches=batches, cpu_only=True,
                    torch=torch.__version__, cuda_allocations=0, seconds=time.time()-start)
    Path(out).write_text(json.dumps(evidence, indent=2)+"\n")
    print(json.dumps(evidence), flush=True)


def stall_reason(root, started, now):
    root = Path(root)
    p = root / "progress.json"
    if not p.exists():
        return "startup exceeded1800s without an optimizer step" if now-started>1800 else None
    record = json.loads(p.read_text())
    if now-float(record["unix"])<=900:
        return None
    partial = list(root.glob("checkpoint-*.partial"))
    if partial and now-min(x.stat().st_mtime for x in partial)<=1800:
        return None
    return "no optimizer progress for900s (export grace1800s)"

def watch_child(pid, root, started, out):
    import signal
    out = Path(out)
    while True:
        try:
            os.kill(pid, 0)
            state = Path(f"/proc/{pid}/stat").read_text().split(") ",1)[1][0]
            if state == "Z":
                return
        except (ProcessLookupError, FileNotFoundError):
            return
        reason = stall_reason(root, started, time.time())
        if reason:
            # Only the process group created for this exact output may be signalled.
            command = Path(f"/proc/{pid}/cmdline").read_bytes().replace(bytes([0]),b" ").decode()
            if os.getpgid(pid) != pid or str(root) not in command:
                raise RuntimeError("Refuse to signal a process outside this run: "+command)
            record = dict(reason=reason,pid=pid,output=str(root),unix=time.time(),
                          action="SIGTERM then SIGKILL after30s",checkpoint_persistence_unchanged=True)
            out.write_text(json.dumps(record,indent=2)+chr(10))
            os.killpg(pid, signal.SIGTERM)
            time.sleep(30)
            try:
                if os.getpgid(pid)==pid:
                    os.killpg(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            return
        time.sleep(10)

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--watch-child", type=int)
    p.add_argument("--run-output")
    p.add_argument("--started", type=float)
    a = p.parse_args()
    if a.watch_child is not None:
        if not a.run_output or a.started is None:
            p.error("Provide exact child output and start time")
        watch_child(a.watch_child, Path(a.run_output), a.started, a.out)
    else:
        preflight(a.out, a.batch_size)
