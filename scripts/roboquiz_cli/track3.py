"""Track 3 · Simulation Deployment: OpenWAM training and simulation evaluation."""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
from urllib.parse import urlsplit
from uuid import uuid4

from .common import (
    POLICIES, ROOT, absolute, add_action, add_track, gpu_id, gpu_list, location,
    positive, python_bin, pythonpath, slug, task_ids, websocket,
)

OPENWAM = POLICIES / "openwam"
FAMILIES = ("id", "ood/visual", "ood/semantic", "ood/behavior", "failure")


def check_port(port):
    with socket.socket() as probe:
        try:
            probe.bind(("127.0.0.1", port))
        except OSError as exc:
            raise ValueError(f"Local port {port} is unavailable. Choose another --port.") from exc


@contextmanager
def policy_server(flow, args, env, port, logfile, timeout):
    args = flow.command("T3 · Start local policy server", args, ROOT, env)
    print(f"[T3] Waiting for port {port}; server log: {logfile}", flush=True)
    if flow.preview:
        yield
        return
    check_port(port)
    with logfile.open("w") as log:
        proc = subprocess.Popen(args, cwd=ROOT, env=os.environ | env, stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True)
        try:
            deadline = time.monotonic() + timeout
            while True:
                if proc.poll() is not None:
                    raise ValueError(f"Policy server exited with status {proc.returncode}; see {logfile}.")
                if time.monotonic() >= deadline:
                    raise ValueError(f"Policy server did not listen within {timeout}s; see {logfile}.")
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                        break
                except OSError:
                    time.sleep(0.25)
            yield
            if proc.poll() is not None:
                raise ValueError(f"Policy server stopped during evaluation; see {logfile}.")
        finally:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()


def register(tracks):
    actions = add_track(tracks, "t3", "Simulation Deployment", run)
    tasks = task_ids()
    for name, text in (("train", "Train OpenWAM with the single-node eight-GPU recipe."),
                       ("eval", "Evaluate a WebSocket policy in Isaac Sim."),
                       ("run", "Train OpenWAM, start its server, and evaluate in Isaac Sim.")):
        p = add_action(actions, name, text)
        p.add_argument("--work-dir", default=ROOT / "outputs/t3", help="Run directory (default: outputs/t3).")
        p.add_argument("--openwam-root", help="Pinned OpenWAM checkout (for the built-in recipe).")
        p.add_argument("--policy-python", help="Python in the OpenWAM environment.")
        if name in {"train", "run"}:
            p.add_argument("--train-data", help="Validated SDK EE20 LeRobot v3 training export.")
            p.add_argument("--init", required=True, help="OpenWAM Foundation step 154000 directory.")
            p.add_argument("--stats", help="Frozen OpenWAM normalization file; computed from training data if omitted.")
            p.add_argument("--gpus", type=gpu_list, default="0,1,2,3,4,5,6,7")
            p.add_argument("--microbatch", type=positive, default=4, help="Per-GPU batch size, a divisor of 32 (default: 4).")
        if name in {"eval", "run"}:
            p.add_argument("--task", choices=tasks, action="append", metavar="TASK", help="Repeat to select tasks (default: all 24).")
            p.add_argument("--split", choices=("all", *FAMILIES), default="all")
            p.add_argument("--assets-dir")
            p.add_argument("--scenes-dir")
            p.add_argument("--eval-data", help="Evaluation data for reference-based efficiency metrics.")
            p.add_argument("--sim-python", help="Python in the Isaac Sim environment.")
            p.add_argument("--sim-gpu", type=gpu_id, default=0)
            p.add_argument("--policy-gpu", type=gpu_id, default=1, help="GPU for the managed OpenWAM server.")
            p.add_argument("--port", type=positive, default=9999, help="Port for the managed OpenWAM server.")
            p.add_argument("--server-timeout", type=positive, default=600)
            p.add_argument("--run-id", type=slug, help="Override the simulator result ID.")
        if name == "eval":
            inputs = p.add_mutually_exclusive_group(required=True)
            inputs.add_argument("--ws-url", type=websocket, help="Use an already running policy server, local or remote.")
            inputs.add_argument("--checkpoint", help="Start a server from the completed 60k OpenWAM run directory.")
            p.add_argument("--policy", type=slug, help="Simulator policy adapter name (required with --ws-url).")


def run(a, flow):
    if a.action == "eval" and bool(a.ws_url) != bool(a.policy):
        raise ValueError("t3 eval requires --policy with --ws-url. --checkpoint selects the bundled adapter.")
    train = a.action in {"train", "run"}
    evaluate = a.action in {"eval", "run"}
    managed = a.action == "run" or (a.action == "eval" and a.checkpoint is not None)
    work = absolute(a.work_dir)
    source = location(a.openwam_root, "OPENWAM_ROOT", OPENWAM / "OpenWAM")
    ckpt = work / "checkpoints/training/native" if train else absolute(a.checkpoint) if managed else None
    if train or managed:
        flow.require(source / "openwam/__init__.py", "Run bash baselines/setup_baseline.sh openwam.")
        policy_py = python_bin(a.policy_python or os.environ.get("OPENWAM_PYTHON") or sys.executable)
    if train:
        data = location(a.train_data, "ROBOQUIZ_TRAIN_DATA_ROOT", flow.data / "data/train")
        base = absolute(a.init)
        if len(a.gpus.split(",")) != 8 or 32 % a.microbatch != 0:
            raise ValueError("The OpenWAM single-node recipe requires eight GPUs and --microbatch dividing 32.")
        flow.fresh(ckpt)
        flow.require(data / "meta/info.json", "Download the SDK EE20 training dataset or pass --train-data.")
        flow.require(base / "checkpoint_step_154000.safetensors", "Point --init at the OpenWAM Foundation step 154000 directory.")
        stats = absolute(a.stats) if a.stats else work / "preparation/normalization_stats.npy"
        if a.stats:
            flow.require(stats, "Pass the OpenWAM normalization file for the selected training set.")
        else:
            flow.fresh(stats)
            for name in ("meta/export_validation.json", "POLICY_CONSUMPTION.json", "PAYLOAD_HASHES.json"):
                flow.require(data / name, "Use the validated SDK training export, or provide matching --stats.")
    if evaluate:
        assets = location(a.assets_dir, "ROBOQUIZ_ASSETS_DIR", flow.data / "Assets")
        scenes = location(a.scenes_dir, "ROBOQUIZ_EVAL_SCENES_DIR", flow.data / "eval_scenes")
        eval_data = location(a.eval_data, "ROBOQUIZ_EVAL_DATA_ROOT", flow.data / "data/eval")
        flow.require(assets, "Download the assets component or pass --assets-dir.", directory=True)
        flow.require(scenes, "Download the eval_scenes component or pass --scenes-dir.", directory=True)
        requested = a.task or list(task_ids())
        tasks = list(dict.fromkeys(requested))
        families = FAMILIES if a.split == "all" else [a.split]
        for task in tasks:
            for family in families:
                directory = scenes / task / family
                directories = [directory]
                if family == "ood/behavior":
                    directories.append(scenes / task / "ood/behavioral")
                if not flow.preview and sum(len(list(d.glob("episode_*/layout.json"))) for d in directories) != 5:
                    raise ValueError(f"Expected five released layouts for {task}/{family} under {scenes}. "
                                     "Download eval_scenes for that task or select a complete --task/--split.")
        sim_py = python_bin(a.sim_python or os.environ.get("ROBOQUIZ_SIM_PYTHON") or sys.executable)
        if managed and a.port > 65535:
            raise ValueError("--port must not exceed 65535.")
        url = f"ws://127.0.0.1:{a.port}" if managed else a.ws_url
        endpoint = urlsplit(url)
        port = endpoint.port or (443 if endpoint.scheme == "wss" else 80)
        if managed and not flow.preview:
            check_port(port)
        policy = "OpenWAM" if managed else a.policy
        run_id = a.run_id or ("preview" if flow.preview else time.strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:8])
        results_dir = work / "evaluation"
        env = {"ROBOQUIZ_EVAL_RESULTS_DIR": str(results_dir), "ROBOQUIZ_ASSETS_DIR": str(assets), "ROBOQUIZ_EVAL_SCENES_DIR": str(scenes),
               "ROBOQUIZ_EVAL_DATA_ROOT": str(eval_data), "ROBOQUIZ_EVAL_SPLIT": a.split,
               "ROBOQUIZ_LAYOUT_PATH": "", "ROBOEXAM_LAYOUT_PATH": "", "ROBOQUIZ_SIM_PYTHON": sim_py,
               "EVAL_NUM": "native", "ROBODOJO_RUN_ID": run_id}
        print(f"[T3] Planned coverage: {len(tasks) * len(families) * 5}/600 cases (run ID: {run_id}).", flush=True)
        if not eval_data.is_dir():
            print("[T3] Evaluation videos are absent; reference-based efficiency metrics need the eval component.", flush=True)
    if train:
        if not flow.preview:
            work.mkdir(parents=True, exist_ok=True)
        if not a.stats:
            flow.run("T3 · Fit OpenWAM normalization", policy_py, OPENWAM / "build_benchmark2027_sdk_stats.py",
                     "--dataset", data, "--output", stats, env={"PYTHONPATH": pythonpath(source, ROOT)})
        flow.run("T3 · Train OpenWAM", "bash", OPENWAM / "train.sh", "RoboQuiz", "native", "arx_x5", "ee", 0, a.gpus, 8,
                 cwd=work, env={"OPENWAM_DATA_FORMAT": "benchmark2027_ee20", "OPENWAM_ROOT": str(source),
                                "OPENWAM_PYTHON": policy_py, "OPENWAM_DATASET_DIR": str(data),
                                "OPENWAM_FINETUNE_CKPT_PATH": str(base), "OPENWAM_OUTPUT_DIR": str(ckpt),
                                "OPENWAM_NORMALIZATION_STATS_PATH": str(stats), "OPENWAM_DRY_RUN": "0",
                                "OPENWAM_TRAIN_CONFIG_NAME": "benchmark2027_openwam_ee20_sdk_single8",
                                "OPENWAM_TRAIN_OVERRIDES": f"training.batch_size={a.microbatch} training.gradient_accumulation_steps={32 // a.microbatch}",
                                "NNODES": "1", "NODE_RANK": "0", "WANDB_MODE": "disabled"})
        flow.require(ckpt / "checkpoint_step_60000.safetensors", "The OpenWAM trainer did not produce its final checkpoint.")
        print(f"[T3] OpenWAM checkpoint directory: {ckpt}", flush=True)
    if not evaluate:
        return
    server = nullcontext()
    if managed:
        flow.require(ckpt / "config.yaml", "Use the native OpenWAM checkpoint directory produced by t3 train.")
        final = ckpt / "checkpoint_step_60000.safetensors"
        flow.require(final, "Use a completed OpenWAM training directory at step 60000.")
        if not flow.preview and any(
            (m := re.fullmatch(r"checkpoint_step_(\d+)\.safetensors", p.name)) and int(m[1]) > 60000
            for p in ckpt.iterdir()
        ):
            raise ValueError(f"More recent weights exist in {ckpt}. Use a directory from the 60,000-step recipe.")
        if not flow.preview:
            work.mkdir(parents=True, exist_ok=True)
        server = policy_server(
            flow,
            [policy_py, POLICIES / "common/setup_policy_server.py", "--config-path", OPENWAM / "deploy.yml",
             "--host", "127.0.0.1", "--port", port, "--overrides", "bench_name=RoboQuiz", f"task_name={tasks[0]}",
             "env_cfg_type=arx_x5", "action_dim=16", f"ckpt_dir={ckpt}", f"openwam_root={source}"],
            {"CUDA_VISIBLE_DEVICES": str(a.policy_gpu), "PYTHONPATH": pythonpath(POLICIES / "common", ROOT)},
            port, work / f"policy-server-{run_id}.log", a.server_timeout,
        )
    coverage = {}
    label = f"roboquiz-{a.split.replace('/', '-')}"
    result_root = results_dir / "RoboDojo"
    with server:
        for task in tasks:
            flow.run(f"T3 · Evaluate {task}", "bash", "simulator/scripts/eval_policy.sh", task, "arx_x5", a.sim_gpu,
                     policy, port, "--policy-server-url", url, "--additional-info", label, env=env)
            if not flow.preview:
                report = result_root / task / policy / "arx_x5" / f"0_{label}" / run_id / "_result.json"
                coverage[task] = json.loads(report.read_text()).get("eval_time", 0) if report.is_file() else 0
    print(f"[T3] Task results: {result_root}/<task>/{policy}/arx_x5/0_{label}/{run_id}/_result.json", flush=True)
    if not flow.preview:
        expected = len(families) * 5
        incomplete = {task: count for task, count in coverage.items() if count != expected}
        print(f"[T3] {sum(coverage.values())}/{len(tasks) * expected} requested cases scored.", flush=True)
        if incomplete:
            raise ValueError(f"Incomplete task coverage (expected {expected} each): {incomplete}. Partial results retained.")
