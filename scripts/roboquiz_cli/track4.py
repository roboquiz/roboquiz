"""Track 4 · Real-World Deployment: fine-tuning and pre-submission verification."""
from __future__ import annotations

import sys

from .common import POLICIES, ROOT, absolute, add_action, add_track, gpu_list, location, python_bin, websocket

T4 = ROOT / "evaluation/track4_real"
REAL_POLICIES = {
    "pi05": ("OPENPI_PYTHON", "OPENPI_REAL_RUN_DIR"),
    "fastwam": ("FASTWAM_PYTHON", "FASTWAM_OUTPUT_DIR"),
    "hyvla": ("HYVLA_PYTHON", "HYVLA_OUTPUT_DIR"),
    "xvla": ("XVLA_PYTHON", "XVLA_OUTPUT_DIR"),
    "openwam": ("OPENWAM_PYTHON", "OPENWAM_OUTPUT_PATH"),
    "lingbot_vla": ("LINGBOT_VLA_PYTHON", "LINGBOT_VLA_OUTPUT_DIR"),
}


def register(tracks):
    actions = add_track(tracks, "t4", "Real-World Deployment", run)
    p = add_action(actions, "train", "Prepare manifests and fine-tune a policy on the real-robot demonstrations.")
    p.add_argument("--policy", choices=tuple(REAL_POLICIES), required=True)
    p.add_argument("--split", choices=("songling3", "button_only", "all22"), default="songling3")
    p.add_argument("--train-data", help="Real-robot LeRobot v3 root.")
    p.add_argument("--work-dir", help="Output directory (default: outputs/t4/<policy>).")
    p.add_argument("--python", help="Python for the selected policy environment.")
    p.add_argument("--gpus", type=gpu_list, default="0")
    p = add_action(actions, "verify", "Verify the policy server contract before hosted physical evaluation.",
                   data=False, aliases=("eval",))
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--offline", action="store_true", help="Test both interfaces with in-process mocks.")
    mode.add_argument("--ws-url", type=websocket, help="Test a running policy server with synthetic observations.")
    p.add_argument("--interface", choices=("joint14", "eef20"), help="Required with --ws-url.")
    p.add_argument("--python", help="Python for the contract verifier.")
    p.add_argument("--output", help="Write the contract verification report to this JSON file.")


def run(a, flow):
    py = python_bin(a.python or sys.executable)
    if a.action in {"verify", "eval"}:
        if bool(a.ws_url) != bool(a.interface):
            raise ValueError("t4 verify requires --offline or both --ws-url and --interface.")
        opts = ["--offline"] if a.offline else ["--ws-url", a.ws_url, "--interface", a.interface]
        if a.output:
            opts.extend(["--output", absolute(a.output)])
        flow.run("T4 · Verify the policy server contract", py, T4 / "verify_server_contract.py", *opts)
        print("[T4] Only the WebSocket contract is checked here. For official scores, follow "
              "evaluation/track4_real/README.md#hosted-real-robot-evaluation-submission-guide.", flush=True)
        return
    data = location(a.train_data, "ROBOQUIZ_REAL_TRAIN_DATA_ROOT", flow.data / "data/real_train")
    work = absolute(a.work_dir or ROOT / "outputs/t4" / a.policy)
    prepared = work / "prepared"
    flow.require(data, "Download the real_train component or pass --train-data.", directory=True)
    flow.run("T4 · Prepare real-robot training manifests", sys.executable, POLICIES / "common/prepare_real_train.py",
             "--data-root", data, "--output-dir", prepared, "--split", a.split)
    py_key, out_key = REAL_POLICIES[a.policy]
    env = {"ROBOQUIZ_PREPARED_DIR": str(prepared), "ROBOQUIZ_REAL_TRAIN_DATA_ROOT": str(data),
           "ROBOQUIZ_DRY_RUN": "0", "CUDA_VISIBLE_DEVICES": a.gpus, "NPROC_PER_NODE": str(len(a.gpus.split(","))),
           out_key: str(work / "training")}
    if a.python:
        env[py_key] = py
    flow.run(f"T4 · Train {a.policy}", "bash", POLICIES / a.policy / "train_real.sh", env=env)
    print(f"[T4] Policy output: {work / 'training'}. Deploy your checkpoint and run t4 verify before submitting.", flush=True)
