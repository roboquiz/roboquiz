"""Versioned campaign controls and independent single-card submission."""

import copy
import fcntl
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import time

from . import backend
from .common import file_ref, read, require, write

ROOT = Path("./runs/evaluation")
MOTUS_CONFIG = Path(
    "./runs/evaluation"
)
MOTUS_PYTHON = "./envs/wm_python"


def init(run, release):
    run, release = Path(run), Path(release)
    run.resolve().relative_to(ROOT / "runs")
    run.mkdir(parents=True, exist_ok=False)
    write(
        run / "campaign.json",
        {
            "schema": "decision_replay.campaign.v2",
            "created_unix": time.time(),
            "release": file_ref(release / "release.json"),
            "release_root": str(release),
            "authorization": "2026-11-12 user delegated large-scale call-level evaluation",
            "maximum_concurrent_A800_cards": 8,
            "gpus_per_job": 1,
            "historical_lingbot": "reuse actual archived actions and execution only; never regenerate or reexecute",
            "oracle": "independent cold process executing pre-forecast A0",
            "historical_first_step_fidelity": "diagnostic, not universal qualification gate",
            "new_branches": "independent process per A0 or actual policy execution",
            "unit": "one forecast call; other predictions unchanged",
            "new_VLM_route": "deepseek official / deepseek-flash",
            "old_usage": [file_ref(ROOT / "runs/pipeline_acceptance_20261111_v2/resource_closeout.json")],
            "scale_policy": "single-replica real smoke, then measured replica/memory ladder and batches",
            "failure_policy": (
                "retain failure, isolate engineering repair, check actual postconditions, resume compatible stages"
            ),
            "phases": ["inputs_ready", "prediction_generated", "response_received", "executed", "scored"],
            "full_episode_replay": False,
        },
    )
    return run


def submit(run, name, children, timeout_s=7200, image=None, extra_mounts=None):
    requests = [dict(name=name, children=children, timeout_s=timeout_s, image=image, extra_mounts=extra_mounts)]
    result = submit_batch(run, requests)
    require(len(result) == 1, "Owned single-card task limit reached, including queued tasks")
    return result[0]


def submit_batch(run, requests):
    """Create independent one-card allocations under one capacity observation and lock."""
    run = Path(run)
    with (ROOT / "runs/.submission.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        capacity_path = run / "resource_capacity.json"
        capacity_evidence = read(capacity_path) if capacity_path.is_file() else None
        maximum = backend.capacity(run, evidence=capacity_evidence)
        require(isinstance(maximum, int) and maximum > 0, "Missing campaign capacity authorization")
        open_jobs = backend.owned_open_jobs(run, maximum)
        receipts = []
        for request in requests[: max(0, maximum - len(open_jobs))]:
            receipt = _submit_owned(run, maximum, capacity_evidence, list(open_jobs), **request)
            receipts.append(receipt)
            open_jobs.append(receipt["job_id"])
        return receipts


def _submit_owned(run, maximum, capacity_evidence, open_jobs, name, children, timeout_s, image=None, extra_mounts=None):
    stage = run / "gpu_jobs" / name
    backend.validate_submission_stage(ROOT / "runs", stage)
    stage.mkdir(parents=True, exist_ok=False)
    shutil.copy2(Path(__file__).with_name("campaign_gpu.py"), stage / "campaign_gpu.py")
    spec = {"output": str(stage / "execution"), "children": children, "timeout_s": timeout_s}
    spec["maximum_concurrent_A800_cards"] = maximum
    if capacity_evidence is not None:
        spec["capacity_evidence"] = capacity_evidence
    write(stage / "worker_spec.json", spec)
    template = copy.deepcopy(read(backend.PILOT / "platform/native_ds_aihc_decision_pilot_BLANK_010_20261111.job.json"))
    template["name"] = name
    template["priority"] = "high"
    template["jobSpec"]["envs"][0]["value"] = name
    template["jobSpec"]["command"] = shlex.join(
        [
            "/usr/bin/setpriv",
            "--bounding-set=-all",
            "--no-new-privs",
            "--inh-caps=-all",
            "--ambient-caps=-all",
            "--",
            backend.PYTHON,
            "-u",
            str(stage / "campaign_gpu.py"),
            "--spec",
            str(stage / "worker_spec.json"),
        ]
    )
    if image:
        template["jobSpec"]["image"] = image
    mount = template["datasources"][-1]
    mount["mountPath"] = str(run)
    mount["sourcePath"] = "./storage/" + str(run.relative_to("./runs"))
    for extra in extra_mounts or []:
        template["datasources"].append(extra)
    require(
        all(x["options"]["readOnly"] or x["mountPath"] == str(run) for x in template["datasources"]),
        "only this campaign run may be writable",
    )
    backend.apply_dataset_mounts(template, run, stage)
    write(stage / "job_spec.json", template)
    result = subprocess.run(
        backend.CLI + ["job", "create", "-p", backend.POOL, "-f", str(stage / "job_spec.json")],
        capture_output=True,
        text=True,
        check=False,
    )
    write(
        stage / "submission_attempt.json",
        {"returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr},
    )
    require(result.returncode == 0, "AIHC submission failed; inspect retained attempt")
    ids = set(re.findall(r"\bjob-[a-z0-9]+\b", result.stdout))
    require(len(ids) == 1, "Ambiguous platform identity; inspect before retry")
    item = {
        "job_id": ids.pop(),
        "name": name,
        "gpus": 1,
        "run_root": str(run),
        "stage": str(stage),
        "created_unix": time.time(),
        "open_jobs_before": open_jobs,
        "spec": file_ref(stage / "worker_spec.json"),
        "job_spec": file_ref(stage / "job_spec.json"),
        "supervisor": file_ref(stage / "campaign_gpu.py"),
    }
    write(stage / "submission.json", item)
    return item


def motus_child(config):
    config = Path(config)
    cfg = read(config)
    python = cfg.get("python", MOTUS_PYTHON)
    probe = (
        "import torch; assert torch.cuda.device_count()==1; "
        "assert torch.prod(torch.tensor([[1,2,3],[2,3,4]],dtype=torch.int64,device='cuda'),dim=1).sum().item()==30; "
        "print('CUDA_NVRTC_PREFLIGHT_PASS',torch.__version__,torch.version.cuda,flush=True)"
    )
    native = [
        python,
        "-u",
        "-m",
        "acwm_eval.instruction600_replay_v1",
        "worker",
        "--config",
        str(config),
        "--rank",
        "0",
    ]
    command = shlex.join([python, "-c", probe]) + " && exec " + shlex.join(native)
    return {
        "command": ["bash", "-c", command],
        "env": {
            "PYTHONPATH": cfg["pythonpath"],
            "CUDA_HOME": "./envs/wm_python",
            "LD_LIBRARY_PATH": str(backend.PILOT / "runtime_libraries/nvrtc_12_8_61/lib"),
        },
    }
