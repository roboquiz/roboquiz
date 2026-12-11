"""Track 2 · Physical Foresight: IRASim training, forecasting, and scoring."""
from __future__ import annotations

import json
import sys

from .common import ROOT, absolute, add_action, add_track, gpu_list, location, positive, python_bin, pythonpath, task_ids

T2 = ROOT / "evaluation/track2_acwm"
IRASIM = ROOT / "baselines/acwm/irasim"


def register(tracks):
    actions = add_track(tracks, "t2", "Physical Foresight", run)
    tasks = task_ids()
    for name, text in (("train", "Train and export IRASim."), ("eval", "Score forecasts or generate them from IRASim weights."),
                       ("run", "Train IRASim, generate forecasts, and score them.")):
        p = add_action(actions, name, text)
        p.add_argument("--work-dir", help="Training artifacts, forecasts and/or metrics (default: outputs/t2).")
        p.add_argument("--python", help="Python in the IRASim or scoring environment.")
        p.add_argument("--gpus", type=gpu_list, default="0")
        p.add_argument("--vae", help="Local SDXL model directory, required for training and forecasting.")
        p.add_argument("--split", help="IRASim training split directory containing normalization_stats.json.")
        if name in {"train", "run"}:
            p.add_argument("--train-data", help="LeRobot v3 training root.")
            p.add_argument("--config", help="IRASim training YAML (default: configs/threeview.yaml of IRASim).")
            p.add_argument("--steps", type=positive, default=300000, help="Total optimizer steps (default: 300000).")
            init = p.add_mutually_exclusive_group(required=True)
            init.add_argument("--init", help="IRASim initialization checkpoint.")
            init.add_argument("--from-scratch", action="store_true")
        if name in {"eval", "run"}:
            p.add_argument("--eval-python", help="Optional separate scorer Python with the Track 2 dependencies.")
            p.add_argument("--eval-data", help="LeRobot v3 evaluation root containing EVALUATION_INDEX.json.")
            p.add_argument("--anypos-ckpt")
            p.add_argument("--anypos-repo")
            p.add_argument("--skip-anypos", action="store_true", help="Pixel metrics only; skip end-effector scoring.")
            p.add_argument("--task", choices=tasks, action="append", metavar="TASK", help="Forecast a subset from IRASim; repeat to select tasks.")
            p.add_argument("--require-full", action="store_true", help="Fail unless every released case has three scored views.")
        if name == "eval":
            inputs = p.add_mutually_exclusive_group(required=True)
            inputs.add_argument("--pred-dir", help="Score existing prediction MP4s from any model.")
            inputs.add_argument("--checkpoint", help="Exported IRASim inference checkpoint; generate and score forecasts.")


def run(a, flow):
    train = a.action in {"train", "run"}
    score = a.action in {"eval", "run"}
    forecast = a.action == "run" or (a.action == "eval" and a.checkpoint is not None)
    work = absolute(a.work_dir or ROOT / "outputs/t2")
    train_root = location(getattr(a, "train_data", None), "ROBOQUIZ_TRAIN_DATA_ROOT", flow.data / "data/train")
    eval_root = location(getattr(a, "eval_data", None), "ROBOQUIZ_EVAL_DATA_ROOT", flow.data / "data/eval")
    split = absolute(a.split or IRASIM / "configs/clean2400_group90_10")
    stats = split / "normalization_stats.json"
    vae = absolute(a.vae) if a.vae else None
    py = python_bin(a.python or sys.executable)
    distributed = [py, "-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={len(a.gpus.split(','))}"]
    gpu_env = {"CUDA_VISIBLE_DEVICES": a.gpus}
    inference_ckpt = work / "irasim_inference.pt" if train else absolute(a.checkpoint) if forecast else None
    predictions = work / "predictions" if forecast else absolute(a.pred_dir) if score else None
    if train or forecast:
        if not vae:
            raise ValueError("Provide --vae pointing at the local SDXL directory for IRASim.")
        flow.require(vae / "vae/config.json", "Expected the SDXL VAE under --vae/vae/.")
        flow.require(stats, "Select the matching IRASim training split with --split.")
        flow.require(IRASIM / "vendor/IRASim", "Run bash baselines/setup_baseline.sh irasim.", directory=True)
    if train:
        flow.require(train_root, "Download the train component or pass --train-data.", directory=True)
        for name in ("train_members.jsonl", "val_members.jsonl"):
            flow.require(split / name, "Select the matching IRASim training split with --split.")
        if a.init:
            flow.require(absolute(a.init), "Provide an existing IRASim initialization checkpoint.")
        train_cfg = absolute(a.config or IRASIM / "configs/threeview.yaml")
        flow.require(train_cfg, "Provide an existing IRASim training config.")
        for path in (work / "training", work / "prepared_train" / "manifest.json", inference_ckpt):
            flow.fresh(path)
    if forecast:
        flow.fresh(work / "prepared_eval" / "manifest.json")
        flow.fresh(predictions)
    if score:
        flow.require(eval_root / "EVALUATION_INDEX.json", "Download the eval component or pass --eval-data.")
        if a.task and (not forecast or a.require_full):
            raise ValueError("Use --task only when generating IRASim forecasts, without --require-full.")
        if not forecast:
            flow.require(predictions, "Point --pred-dir at the three-view prediction directory.", directory=True)
        if a.action == "eval" and forecast:
            flow.require(inference_ckpt, "Use the IRASim inference checkpoint produced by t2 train.")
        if not a.skip_anypos:
            anypos_ckpt = location(a.anypos_ckpt, "ROBOQUIZ_ANYPOS_CKPT",
                                   flow.data / "ckpt/track2_acwm/anypos_clean2400_v5/final.pt")
            anypos_repo = location(a.anypos_repo, "ROBOQUIZ_ANYPOS_REPO", ROOT / "baselines/acwm/anypos_reader/AnyPos")
            flow.require(anypos_ckpt, "Download ckpt_track2 or pass --anypos-ckpt.")
            flow.require(anypos_repo, "Run bash baselines/setup_baseline.sh anypos_reader or pass --anypos-repo.", directory=True)

    def irasim(label, *args):
        flow.run(f"T2 · {label}", *args, cwd=IRASIM, env=gpu_env)

    if train:
        prepared, cache = work / "prepared_train", work / "latents_train"
        init = ["--init", absolute(a.init)] if a.init else ["--from-scratch"]
        irasim("Prepare training manifests", py, "prepare.py", "--data", train_root, "--split", split,
               "--stats", stats, "--output", prepared)
        irasim("Encode training videos", *distributed, "encode.py", "--prepared", prepared, "--cache", cache, "--vae", vae)
        irasim("Train IRASim", *distributed, "train.py", "--config", train_cfg, "--prepared", prepared,
               "--cache", cache, *init, "--output", work / "training", "--steps", a.steps)
        irasim("Export inference weights", py, "export.py", "--checkpoint", work / f"training/{a.steps:07d}.pt",
               "--output", inference_ckpt)
    if forecast:
        prepared = work / "prepared_eval"
        task_filter = ["--tasks", *a.task] if a.task else []
        irasim("Prepare evaluation manifests", py, "prepare.py", "--evaluation", "--data", eval_root,
               "--stats", stats, "--output", prepared, *task_filter)
        irasim("Generate three-view forecasts", *distributed, "infer.py", "--prepared", prepared,
               "--checkpoint", inference_ckpt, "--vae", vae, "--output", predictions)
    if score:
        extra = ["--skip-anypos"] if a.skip_anypos else ["--anypos-ckpt", anypos_ckpt, "--anypos-repo", anypos_repo]
        report = work / "metrics_summary.json"
        flow.run("T2 · Score forecasts", python_bin(a.eval_python) if a.eval_python else py, "-m", "acwm_eval.evaluate_cli",
                 "--pred-dir", predictions, "--eval-data-root", eval_root, "--output", report, *extra,
                 env={**gpu_env, "PYTHONPATH": pythonpath(T2 / "src")})
        if not flow.preview:
            metrics = json.loads(report.read_text())
            count = metrics["episodes_evaluated"]
            streams = {k: v["episodes"] for k, v in metrics["video_quality"]["per_camera"].items()}
            full = count == 600 and all(streams.get(k) == 600 for k in ("head", "left_wrist", "right_wrist"))
            print(f"[T2] {count}/600 cases scored; views per camera: {streams}. Report: {report}")
            if a.require_full and not full:
                raise ValueError("Expected all 600 cases with three views per case; partial report retained.")
