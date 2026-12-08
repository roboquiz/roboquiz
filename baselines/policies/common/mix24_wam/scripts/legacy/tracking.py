"""Rank-zero experiment tracking; credentials never enter config or log output."""
import json
import os
import shlex
import sys
import time
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path


def read_api_key(path):
    """Accept a plain key or WANDB_API_KEY=... line, without executing a shell."""
    value = Path(path).read_text().strip()
    if value.startswith("export "):
        value = value[7:].strip()
    if value.startswith("WANDB_API_KEY="):
        parts = shlex.split(value.split("=", 1)[1])
        if len(parts) != 1:
            raise ValueError("Invalid W&B key file format")
        value = parts[0]
    if not value or any(c.isspace() for c in value):
        raise ValueError("Invalid W&B key file format")
    return value


def check_tracking(mode, key_file):
    import wandb
    import tqdm
    if mode == "online":
        read_api_key(key_file)
    return dict(wandb=wandb.__version__, tqdm=tqdm.__version__, mode=mode)


class TrainingTracker:
    def __init__(self, args, metadata):
        self.run = None
        if args.wandb_mode == "disabled":
            return
        import wandb
        # Explicit config allowlist: no environment dump, credentials, source
        # archive, console capture, training samples, or checkpoint upload.
        config_keys = (
            "variant", "seed", "global_batch", "world_size", "grad_accumulation",
            "max_steps", "learning_rate", "weight_decay", "condition_tokens",
            "contract", "fps", "action_steps", "video_frames", "domain_id",
            "training_protocol", "training_episodes", "training_windows",
            "training_frames", "action_representation", "action_normalization",
            "action_head_lr_multiplier", "source_commit", "stats_sha256",
            "initialization", "paper_pt_init_provenance_verified", "smoke",
            "episodes_per_task", "subset_manifest_sha256", "video_frame_stride",
            "image_augmentation", "sampling", "prompt_format", "cfg_dropout_rate",
            "ema", "activation_checkpointing", "lr_schedule", "lr_cycle_steps",
            "lr_max_factor", "lr_min_factor",
            "lr_warmup_steps", "action_dim", "source_action_dim", "data_revision",
            "training_task_count", "training_task_indices", "evaluation_task_indices",
            "task_diversity_experiment",
            "lr_extension", "lr_extension_start_step",
        )
        settings = dict(disable_git=True, disable_code=True, save_code=False,
                        console="off", init_timeout=60, x_disable_meta=True)
        if args.wandb_mode == "online":
            settings["api_key"] = read_api_key(args.wandb_key_file)
        try:
            self.run = wandb.init(
                project=args.wandb_project, entity=args.wandb_entity or None,
                group=args.wandb_group, name=args.wandb_name or f"{args.variant}-seed{args.seed}",
                id=metadata["wandb_run_id"], resume="allow" if args.wandb_mode == "online" else None,
                allow_val_change=bool(getattr(args, "resume", None)),
                dir=str(args.output), mode=args.wandb_mode, job_type="train",
                config={k:metadata[k] for k in config_keys if k in metadata},
                save_code=False, settings=wandb.Settings(**settings))
        except Exception as error:
            # Do not echo SDK error bodies or the key into torchrun tracebacks.
            raise RuntimeError(f"W&B initialization failed ({type(error).__name__}); check credentials/proxy") from None
        self.run.define_metric("step")
        self.run.define_metric("*", step_metric="step")
        reference = dict(id=self.run.id, project=self.run.project, entity=self.run.entity,
                         mode=args.wandb_mode, url=self.run.url if args.wandb_mode == "online" else None)
        (args.output/"wandb_run.json").write_text(json.dumps(reference, indent=2)+"\n")
        print("[WANDB] "+json.dumps(reference), flush=True)

    def log(self, record):
        if self.run:
            fields = {"step": record["step"]}
            for key in ("loss", "video_loss", "action_loss", "grad_norm", "lr", "action_head_lr",
                        "lr_factor"):
                if key in record:
                    fields[f"train/{key}"] = record[key]
            for key in ("seconds", "checkpoint_seconds", "max_memory_gib", "samples_per_second",
                        "elapsed_seconds", "remaining_seconds", "fraction", "epochs_equivalent"):
                if key in record:
                    fields[f"progress/{key}"] = record[key]
            self.run.log(fields, step=record["step"])

    def finish(self, exit_code=0):
        if self.run:
            self.run.finish(exit_code=exit_code)


class StepProgress:
    """tqdm on a terminal; newline progress+ETA in cloud log collectors."""
    def __init__(self, total, initial=0, every=10, save_every=2000, stream=None, clock=time.monotonic):
        from tqdm.auto import tqdm
        self.total, self.initial = total, initial
        self.every, self.save_every = every, save_every
        self.stream, self.clock = stream or sys.stdout, clock
        self.started = clock()
        self.step_times, self.save_times = deque(maxlen=50), []
        self.tty = self.stream.isatty()
        self.bar = tqdm(total=total, initial=initial, desc="Optimizer steps", unit="step",
                        file=self.stream, disable=not self.tty, dynamic_ncols=True)

    def update(self, record):
        step = record["step"]
        self.step_times.append(record["seconds"])
        if record.get("checkpoint_seconds", 0) > 0:
            self.save_times.append(record["checkpoint_seconds"])
        seconds_per_step = sum(self.step_times)/len(self.step_times)
        saves_left = self.total//self.save_every - step//self.save_every
        if self.total % self.save_every and step < self.total:
            saves_left += 1
        save_average = sum(self.save_times)/len(self.save_times) if self.save_times else 0
        remaining = max(0., (self.total-step)*seconds_per_step + saves_left*save_average)
        record.update(elapsed_seconds=self.clock()-self.started, remaining_seconds=remaining,
                      fraction=step/self.total,
                      eta_utc=(datetime.now(timezone.utc)+timedelta(seconds=remaining)).isoformat())
        if self.tty:
            self.bar.update(step-self.bar.n)
            self.bar.set_postfix(loss=f"{record['loss']:.4f}", eta=self.duration(remaining))
        elif (step <= self.initial+3 or step % self.every == 0
              or record.get("checkpoint_seconds", 0) > 0 or step == self.total):
            print(f"[PROGRESS] {step}/{self.total} ({100*step/self.total:.2f}%) | "
                  f"elapsed={self.duration(record['elapsed_seconds'])} | ETA={self.duration(remaining)} | "
                  f"{seconds_per_step:.2f}s/step | loss={record['loss']:.5f} | "
                  f"estimated_finish_utc={record['eta_utc']}", file=self.stream, flush=True)
        return record

    @staticmethod
    def duration(seconds):
        seconds = max(0, int(seconds))
        hours, seconds = divmod(seconds, 3600)
        minutes, seconds = divmod(seconds, 60)
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"

    def close(self):
        self.bar.close()
