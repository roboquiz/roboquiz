"""Independent AIHC dispatch using the accepted scheduler/device/physics adapter."""

from concurrent.futures import ThreadPoolExecutor
import copy
import fcntl
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import time

from .common import file_ref, read, references, require, rows, verify, write

PILOT = Path("./runs/evaluation")
PYTHON = "python3"
SOURCE = (
    "./runs/caches"
)
CLI = ["aihc", "-C", "./workspace"]
POOL = "default-pool"
TERMINAL = {"Succeeded", "Failed", "Terminated"}


def legacy_dir():
    return Path(__file__).parent / "legacy"


def cpu_script(name, args, log):
    log = Path(log)
    if log.exists():
        log = log.with_name(log.stem + ".attempt_" + str(time.time_ns()) + log.suffix)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=SOURCE + "/src:" + str(legacy_dir()))
    result = subprocess.run(
        [PYTHON, str(legacy_dir() / name), *map(str, args)], env=env, text=True, capture_output=True, check=False
    )
    write(
        log,
        {
            "script": file_ref(legacy_dir() / name),
            "arguments": list(map(str, args)),
            "returncode": result.returncode,
            "stdout": result.stdout,
            "stderr": result.stderr,
        },
    )
    require(result.returncode == 0, f"Adapter failed; preserved evidence: {log}")


def platform_status(job_id):
    result = subprocess.run(
        CLI + ["job", "get", job_id, "-p", POOL, "--pods"], capture_output=True, text=True, check=False, timeout=25
    )
    require(result.returncode == 0, f"Cannot verify owned platform job {job_id}")
    match = re.search(r"^    status:\s*(\w+)", result.stdout, re.M)
    require(match is not None, "Platform response contains no job status")
    status = match[1]
    if status in {"Abnormal", "Stopping", "ManualTermination"} and released_stopped_pod(result.stdout):
        return "Terminated", result.stdout + result.stderr
    if status == "ManualTermination":
        finished = re.search(r'^    finishedat:\s*"?([^"\n]*)', result.stdout, re.M)
        pods = re.findall(r"^\s+podstatus:\s*\n\s+status:\s*(\w+)", result.stdout, re.M)
        released = bool(finished and finished[1].strip()) and all(
            state in {"Stopped", "Succeeded", "Failed"} for state in pods
        )
        status = "Terminated" if released else "Stopping"
    return status, result.stdout + result.stderr


def released_stopped_pod(raw):
    """A disabled-restart single Pod can release its device before the job status settles."""
    return (
        re.search(r"^    enablefaulttolerance: false\s*$", raw, re.M) is not None
        and re.search(r"^        totalitems: 1\s*$", raw, re.M) is not None
        and re.search(r"^\s+BAIDU_COM_DEVICE_ASSIGNED: \"false\"\s*$", raw, re.M) is not None
        and re.search(r"^\s+podphase: Stopped\s*$", raw, re.M) is not None
        and re.search(r"^\s+restartcount: 0\s*$", raw, re.M) is not None
        and re.search(r'^ {8,}finishedat: "[^"\n]+"\s*$', raw, re.M) is not None
    )


def capacity(run, *, evidence=None):
    run = Path(run)
    config = read(run / "campaign.json") if (run / "campaign.json").exists() else None
    maximum = config["maximum_concurrent_A800_cards"] if config else 4
    extension = run / "resource_capacity.json"
    if evidence is not None or extension.exists():
        value = evidence if evidence is not None else read(extension)
        verify(value["authorization"])
        auth = read(value["authorization"]["path"])
        if auth.get("resource_policy") == "all_currently_idle":
            require(
                auth["run_root"] == str(run) and auth["pool"] == POOL and auth["queue_id"] == "queue-3dsm2cek7y6k",
                "Wrong idle-resource authorization",
            )
            verify(value["capacity_observation"])
            observed = read(value["capacity_observation"]["path"])
            maximum = value["effective_maximum_concurrent_A800_cards"]
            require(
                maximum == observed["effective_capacity"]
                and maximum == max(observed["owned_live"], observed["owned_running"] + observed["idle_gpu"]),
                "Idle capacity accounting mismatch",
            )
            require(0 <= maximum <= observed["queue_gpu_capacity"], "Invalid idle capacity")
            return maximum
        require(
            auth["run_root"] == str(run) and auth["maximum_concurrent_A800_cards"] == 16,
            "Invalid extended resource authorization",
        )
        maximum = value["effective_maximum_concurrent_A800_cards"]
        require(maximum in (8, 16), "Invalid effective GPU capacity")
        if maximum == 16:
            verify(value["api_concurrency_evidence"])
            proof = read(value["api_concurrency_evidence"]["path"])
            require(
                proof["passed"] and proof["actual_overlapping_requests"] >= 2,
                "Extra GPUs require actual API concurrency evidence",
            )
    require(maximum in (4, 8, 16), "Unsupported resource authorization")
    return maximum


def refresh_idle_capacity(run, live):
    """Reserve only currently unallocated train22 cards; pending owned jobs consume slots."""
    run = Path(run)
    current = read(run / "resource_capacity.json")
    verify(current["authorization"])
    auth = read(current["authorization"]["path"])
    require(auth.get("resource_policy") == "all_currently_idle", "No idle-resource authorization")
    result = subprocess.run(
        CLI + ["queue", "get", auth["queue_id"], "-p", POOL], text=True, capture_output=True, timeout=25, check=False
    )
    require(result.returncode == 0, "Cannot read current queue allocation")

    def count(section):
        match = re.search(r"^    " + section + r":\n(.*?)(?=^    \w|\Z)", result.stdout, re.M | re.S)
        require(match is not None, "Missing queue resource section")
        cards = re.findall(r'acceleratorcount: "?(\d+)"?\n\s+acceleratortype: NVIDIA A800-SXM4-80GB', match[1])
        require(len(cards) == 1, "Ambiguous A800 queue resources")
        return int(cards[0])

    total, allocated = count("capability"), count("allocated")
    idle = max(0, total - allocated)
    running = sum(x["status"] == "Running" for x in live)
    effective = max(len(live), running + idle)
    require(effective <= total, "Owned accounting exceeds physical queue")
    report = dict(
        unix=time.time(),
        queue_gpu_capacity=total,
        queue_gpu_allocated=allocated,
        idle_gpu=idle,
        owned_live=len(live),
        owned_running=running,
        effective_capacity=effective,
        platform_text=result.stdout + result.stderr,
    )
    path = run / "eval500_20261112_v1/idle_capacity_observations" / (str(time.time_ns()) + ".json")
    write(path, report)
    current.update(effective_maximum_concurrent_A800_cards=effective, capacity_observation=file_ref(path))
    temporary = run / f"resource_capacity.{time.time_ns()}.writing"
    temporary.write_text(__import__("json").dumps(current, indent=2))
    temporary.replace(run / "resource_capacity.json")
    return effective


ARTIFACT_DIRECTORIES = {
    "execution",
    "runtime",
    "resources",
    "platform",
    "platform_cache",
    "__pycache__",
    "environments",
    "predictions",
    "pelican_predictions",
    "prepared_inputs",
    "inputs",
    "ctrl_inputs",
    "irasim_inputs",
    "pelican_inputs",
    "pelican_inputs_geometry_v2",
    "irasim_prepared",
}


def validate_submission_stage(runs, stage):
    relative = Path(stage).resolve().relative_to(Path(runs).resolve())
    require(not (set(relative.parts) & ARTIFACT_DIRECTORIES), "Submission stage is inside an artifact-only directory")


def owned_open_jobs(run, maximum):
    """Conservative admission under the caller's shared submission lock.

    Unknown and uncached jobs occupy a slot. Only a verified terminal state
    frees one. Poll concurrently only when this upper bound has no free slot.
    """
    run = Path(run)
    records = {}
    for path in owned_submissions(run.parent):
        item = read(path)
        require(item.get("gpus") == 1, "Owned GPU accounting requires one-card receipts")
        records[item["job_id"]] = item
    pending = []
    for job in records:
        cache = run / "platform_cache" / (job + ".json")
        if cache.exists() and read(cache)["status"] in TERMINAL:
            continue
        pending.append(job)
    if len(pending) < maximum:
        return pending

    def refresh(job):
        try:
            status, raw = platform_status(job)
        except Exception:
            return job  # A timeout or query failure never releases a slot.
        if status not in TERMINAL:
            return job
        cache = run / "platform_cache" / (job + ".json")
        if not cache.exists():
            try:
                write(cache, {"job_id": job, "status": status, "text": raw, "unix": time.time()})
            except FileExistsError:
                require(read(cache)["status"] in TERMINAL, "Conflicting terminal cache")
        return None

    with ThreadPoolExecutor(max_workers=8) as pool:
        return [job for job in pool.map(refresh, pending) if job is not None]


def owned_submissions(runs):
    """Enumerate control-plane receipts without traversing simulator artifacts."""
    pruned = ARTIFACT_DIRECTORIES
    result = []
    for directory, children, files in os.walk(runs):
        children[:] = [name for name in children if name not in pruned]
        if "submission.json" in files:
            result.append(Path(directory) / "submission.json")
    return result


def apply_dataset_mounts(template, run, stage):
    """Apply an explicitly selected and audited AIHC dataset mount plan."""
    plan_path = os.environ.get("DECISION_REPLAY_DATASET_MOUNT_PLAN")
    if not plan_path:
        return
    plan_ref = file_ref(plan_path)
    plan = read(plan_path)
    require(plan["run_root"] == str(run), "Dataset plan belongs to a different run")
    mounts = template["datasources"]
    if plan.get("guard_run_writes"):
        require(len(mounts) == 4 and mounts[-1]["mountPath"] == str(run), "Unexpected writable submount")
        mounts.pop()
        guard = Path(stage) / "replay_write_scope_v1.py"
        shutil.copy2(legacy_dir() / guard.name, guard)
        command = shlex.split(template["jobSpec"]["command"])
        split = command.index("--") + 1
        command[split:split] = [
            PYTHON,
            "-u",
            str(guard),
            str(run),
            str(stage),
            str(PILOT / "platform/native_ds_aihc_decision_pilot_BLANK_010_20261111.job.json"),
        ]
        template["jobSpec"]["command"] = shlex.join(command)
        write(Path(stage) / "write_scope_code.json", file_ref(guard))
    for mount in mounts:
        entry = plan["by_mount_path"].get(mount["mountPath"])
        require(entry is not None, "No registered dataset for required mount")
        require(entry["storage_path"] == mount["sourcePath"], "Dataset storage path mismatch")
        guarded = plan.get("guard_run_writes") and mount["mountPath"] == "./runs"
        require(guarded or entry["read_only"] == mount["options"]["readOnly"], "Dataset permission mismatch")
        mount.clear()
        mount.update(
            type="dataset",
            id=entry["dataset_id"],
            mountPath=entry["mount_path"],
            options=dict(readOnly=entry["read_only"], datasetVersion=entry["version"]),
        )
        if entry.get("dataset_subpath"):
            mount["sourcePath"] = entry["dataset_subpath"]
    write(Path(stage) / "dataset_mount_plan.json", plan_ref)


def agent_closed_loop_path(stage, case_path):
    stage, origin = Path(stage).resolve(), Path(case_path).resolve().parent
    local = stage / "local_closed_loop_protocol.json"
    if stage.parent == origin and re.fullmatch(r"continuation_\d{3}", stage.name):
        parent = origin / local.name
        if parent.is_file():
            require(
                not local.exists() or file_ref(local)["sha256"] == file_ref(parent)["sha256"],
                "Recovery changes the frozen parent protocol",
            )
            return parent
        require(not local.exists(), "Recovery introduces a different execution protocol")
    return local


def validate_platform_stop(record, prior, resident_queue):
    """Confirm that AIHC stopped the exact Pod and disabled restart."""
    from .common import references

    prior, resident_queue = Path(prior).resolve(), Path(resident_queue).resolve()
    record = read(verify(record)["path"])
    matches = [row for row in record["rows"] if Path(row["stage"]).resolve() == prior]
    require(len(matches) == 1, "Platform stop evidence does not name the failed replay")
    row = matches[0]
    for bound in references(row):
        verify(bound)
    entry = Path(row["entry"]["path"])
    claim = Path(row["claim"]["path"])
    require(entry.parent == resident_queue / "ready"
            and claim.parent == resident_queue / "claimed" / entry.stem, "Wrong lost queue claim")
    running = read(claim)
    require(running["allocation_job_id"] == record["job_id"]
            and read(entry)["stage"] == str(prior), "Lost allocation or stage identity differs")
    retired = record.get("expired_missing_allocation")
    if retired:
        old = read(verify(retired["old"])["path"])
        replacement = read(verify(retired["replacement"])["path"])
        old_stage, replacement_stage = Path(old["stage"]), Path(replacement["stage"])
        require(old["job_id"] == record["job_id"] and old["gpus"] == replacement["gpus"] == 1
                and old_stage.is_relative_to(prior.parents[3] / "gpu_jobs")
                and replacement_stage.is_relative_to(prior.parents[3] / "gpu_jobs")
                and old["created_unix"] < replacement["created_unix"]
                and verify(retired["heartbeat"]) == file_ref(old_stage / "execution/heartbeat.json")
                and Path(retired["heartbeat"]["path"]).stat().st_mtime < replacement["created_unix"],
                "Missing allocation has no same-run replacement")
        old_dev, new_dev = [read(verify(ref)["path"]) for ref in retired["devices"]]
        require(all(d["single_card"] and len(d["device"]) == 1 for d in (old_dev, new_dev))
                and old_dev["device"][0].split(",")[0] == new_dev["device"][0].split(",")[0],
                "Missing allocation device was not reassigned")
        lookup = subprocess.run(CLI + ["job", "get", old["job_id"], "-p", POOL, "--pods"],
                                capture_output=True, text=True, timeout=25)
        text = lookup.stdout + lookup.stderr
        require(lookup.returncode != 0 and f"Code: JobNotFound; Message: Job {old['job_id']} not found" in text
                and platform_status(replacement["job_id"])[0] in TERMINAL,
                "Missing allocation or replacement is still open")
        state = prior / "execution/agent_state.json"
        require(state.is_file() and read(state)["actions_executed"] == 0
                and not (prior / "execution/executed_tools.json").exists()
                and not (prior / "execution/continuation").exists(),
                "Missing allocation already executed a policy prefix")
        status = "Terminated"
    else:
        status, text = platform_status(record["job_id"])
    stopped = (
        status in {"Abnormal", "Stopping"} and "podphase: Stopped" in text
        and '"faultTolerance":false' in text and "restartcount: 0" in text
        and re.search(r'^ {8,}finishedat: "[^"\n]+"\s*$', text, re.M) is not None
    )
    require(status in TERMINAL or stopped, "Original allocation can still run")
    branch = prior / "execution/branch_result.json"
    partial = row.get("empty_branch_result")
    if partial:
        require(verify(partial) == file_ref(branch) and branch.stat().st_size == 0,
                "Interrupted result has content requiring independent review")
    require(not (prior / "result.json").exists() and not (prior / "resident_execution.json").exists()
            and (not branch.exists() or partial), "Lost replay has retained execution to review")
    return running


def submit(
    run,
    stage,
    case_path,
    mode,
    *,
    response=None,
    frames=None,
    outcome=None,
    generation=None,
    continuation=False,
    steps=None,
    history_capture=False,
    followup_service=None,
    resident=None,
    resident_queue=None,
    resident_cold_protocol=None,
    resident_geometry_protocol=None,
    resident_pelican_protocol=None,
    resident_init_recovery=None,
    resident_client_crash_recovery=None,
    resident_probe_region_recovery=None,
    resident_platform_loss=None,
    resident_boundary_recovery=None,
    resident_anchor_read_recovery=None,
    resident_dispatch_recovery=None,
    resident_followup_renewal_recovery=None,
    resident_memory_guard_recovery=None,
    resident_balance_restart=None,
    resident_source_import_recovery=None,
    resident_branch_forecast_recovery=None,
    resident_branch_oracle=None,
    classification_prompt_restore=None,
):
    run, stage = Path(run), Path(stage)
    if resident_cold_protocol is not None:
        require(mode == "plan" and resident_queue is not None, "Cold protocol requires a resident plan")
        resident_cold_protocol = Path(resident_cold_protocol).resolve()
        require(resident_cold_protocol.parent == stage.resolve(), "Cold protocol belongs to a different stage")
    if resident_geometry_protocol is not None:
        require(mode == "geometry" and resident_queue is not None, "Geometry protocol requires a resident probe")
        resident_geometry_protocol = Path(resident_geometry_protocol).resolve()
        require(resident_geometry_protocol.parent == stage.resolve(), "Geometry protocol belongs to a different stage")
    if resident_pelican_protocol is not None:
        require(mode == "pelican" and resident_queue is not None, "Pelican protocol requires a resident allocation")
        resident_pelican_protocol = Path(resident_pelican_protocol).resolve()
        require(resident_pelican_protocol.parent == stage.resolve(), "Pelican protocol belongs to another stage")
    if resident_branch_oracle is not None:
        require(mode == "plan" and resident_queue is not None, "Oracle requires a separate resident simulation")
        resident_branch_oracle = file_ref(resident_branch_oracle)
        oracle = read(resident_branch_oracle["path"])
        live = Path(oracle["execution_root"]).resolve()
        stage.resolve().relative_to(run.resolve())
        require(stage.resolve().is_relative_to(run / "eval500_20261112_v1/action_step_branch_oracle_v1/stages"),
                "Oracle output outside the isolated simulator directory")
        Path(resident_branch_oracle["path"]).resolve().relative_to(live)
        prior = read(live.parent / "job_config.json")
        source = read(case_path)
        capture = read(oracle["capture"])
        native = Path(capture["snapshot_directory"]) / "manifest.json"
        require(prior.get("branch_forecast_condition") == "gt" and capture["passed"]
                and capture["step"] == oracle["native_step"] == source["anchor_step"]
                and source["snapshot"] == file_ref(native)
                and source["case_id"] == oracle["case_id"]
                and capture["snapshot_fingerprint"] == oracle["snapshot"], "Oracle snapshot is not the active GT branch")
        require(all(source[k] == oracle["source_case"][k] for k in ("case_id","directory","forecast_id")),
                "Oracle boot source changed")
        for name, item in read(native)["files"].items():
            verify(dict(path=str(native.parent/name),**item))
    if resident_queue is not None:
        resident_queue = Path(resident_queue).resolve()
        resident_queue.relative_to(run.resolve())
        require(
            (
                mode == "agent"
                or any(
                    p is not None
                    for p in (
                        resident_cold_protocol,
                        resident_geometry_protocol,
                        resident_pelican_protocol, resident_branch_oracle,
                        resident if mode == "resident" else None,
                    )
                )
            )
            and resident_queue.is_dir(),
            "Invalid resident replay queue",
        )
        require(not (stage / "submission.json").exists(), "Stage already owns an AIHC job")
    closed_loop = agent_closed_loop_path(stage, case_path) if mode == "agent" else None
    validation = read(closed_loop).get("isolated_validation") if closed_loop and closed_loop.is_file() else None
    if validation:
        require(mode == "agent" and resident_queue is not None and continuation,
                "Isolated validation requires one resident action branch")
        paths = {
            "execution_opportunity_v1": "action_step_execution_opportunity_diagnostic_v1",
            "single_view_paired_v1": "action_step_single_view_paired_pilot_v1",
        }
        directory = paths[validation["kind"]]
        if validation.get("joint200_extension"):
            require(validation["kind"] == "execution_opportunity_v1", "Wrong extended cohort protocol")
            directory = "action_step_joint200_execution_opportunity_v1"
        root = run / "eval500_20261112_v1" / directory
        selection = verify(validation["selection"])
        require(selection == file_ref(root / "selection.json")
                and stage.is_relative_to(root / "cases")
                and validation["condition"] == stage.parent.name,
                "Validation outside the declared isolated run")
        row, = [r for r in read(selection["path"])["rows"]
                if r["case_id"] == read(case_path)["case_id"]
                and (validation["kind"] == "single_view_paired_v1" or r["condition"] == stage.parent.name)]
        source = row["conditions"][stage.parent.name] if validation["kind"] == "single_view_paired_v1" else row
        frozen = read(closed_loop)
        require(frozen["action_goal"] == source["action_goal"] and frozen["action_a0"] == source["action_a0"]
                and file_ref(frames) == source["frames"]
                and file_ref(case_path)["sha256"] == file_ref(Path(source["stage"]) / "source_case.json")["sha256"],
                "Validation changed a frozen replay input")
        if validation["kind"] == "execution_opportunity_v1":
            require(file_ref(response) == source["first_response"] and validation["original"] == source,
                    "Diagnostic must reuse the selected first and second replies")
    if resident_init_recovery is not None:
        require(mode == "agent" and resident_queue is not None, "Initialization recovery requires a resident agent")
        previous = Path(resident_init_recovery).resolve()
        require(previous.parent == stage.parent.resolve() and previous != stage.resolve(), "Wrong recovery branch")
        previous_config = read(previous / "job_config.json")
        previous_ready = read(previous / "resident_queue_receipt.json")
        previous_terminal = read(previous / "resident_execution.json")
        base_name = f"{previous_ready['case_id']}__{stage.parent.name}"
        ready_name = Path(previous_ready["entry"]).stem.removeprefix("00_")
        service_recovery = previous_config.get("resident_followup_renewal_recovery")
        allowed_names = {base_name}
        if ready_name == base_name + "__source_pad_alias1":
            alias_goal = read(verify(read(closed_loop)["action_goal"])["path"])
            require(alias_goal["case_id"] == "native_ds_v14_5b07_093_arrange_largest_number_ID5_C_01_fbe8125__f008"
                    and alias_goal["pad"] == "mat_3"
                    and alias_goal["source_pad_alias"]["source_call_id"] == "call_00_6c3yy6b6b5kco96uakiccugs",
                    "Prior digit-pad replay does not bind the verified source alias")
            allowed_names.add(ready_name)
        anchor_recovery = previous_config.get("resident_anchor_read_recovery")
        if anchor_recovery and ready_name == base_name + "__anchor_read1":
            for key in ("failure", "previous_config", "anchor_read_plan"):
                verify(anchor_recovery[key])
            plan = read(anchor_recovery["anchor_read_plan"]["path"])
            fixed_head = plan["time_invariant_head_camera"] and all(x["camera"] == "cam_head" for x in plan["reads"])
            source_wrist = (
                previous_ready["case_id"] == "native_ds_v14_5oodC_202_stack_bowls_S5_C_01_fbe8125__f002"
                and previous_ready["condition"] == "archived"
                and plan.get("source_wrist_at_anchor")
                and plan["source_read_at_anchor_proven"] and plan["no_later_source_controls"]
                and len(plan["reads"]) == 1 and plan["reads"][0]["camera"] == "cam_left_wrist"
            )
            require(plan["case_id"] == previous_ready["case_id"] and (fixed_head or source_wrist),
                    "Prior anchor recovery did not preserve its verified source camera")
            allowed_names.add(ready_name)
        if service_recovery:
            verify(service_recovery["failure"])
            verify(service_recovery["previous_terminal"])
            require(service_recovery["policy_calls_before_failure"] == 0
                    and service_recovery["service_renewal"]["native_contract_equal"],
                    "Prior service recovery does not prove unchanged policy inputs")
            allowed_names.add(base_name + "__followup_renewal1")
        memory_recovery = previous_config.get("resident_memory_guard_recovery")
        if memory_recovery and ready_name == base_name + "__memory_guard1":
            memory = read(verify(memory_recovery)["path"])
            require(read(verify(memory["failed_terminal"])["path"])["status"] == "Failed",
                    "Prior memory retry does not bind its interruption")
            allowed_names.add(ready_name)
        platform_recovery = previous_config.get("resident_platform_loss")
        if platform_recovery and ready_name == base_name + "__platform_stop1":
            verify(platform_recovery["prior_config"])
            verify(platform_recovery["evidence"])
            require(platform_recovery["restarted_from_unchanged_anchor"], "Platform retry input identity changed")
            allowed_names.add(ready_name)
        dispatch_recovery = previous_config.get("resident_dispatch_recovery")
        if dispatch_recovery and ready_name == base_name + "__dispatch_recovery1":
            for key in ("previous", "failure", "old_runtime"):
                verify(dispatch_recovery[key])
            launched = dispatch_recovery["new_runtime"]
            immutable_launch = previous / "runtime" / Path(launched["path"]).name
            verify(dict(launched, path=str(immutable_launch)))
            require(dispatch_recovery["bounded_attempt"] == 1, "Unexpected prior dispatch retry")
            for key in ("printed_binding", "sorting_anchor_pose"):
                for ref in references(dispatch_recovery.get(key)):
                    verify(ref)
            allowed_names.add(ready_name)
        if dispatch_recovery and ready_name == base_name + "__pepper_grasp1":
            for key in ("previous", "failure", "old_runtime"):
                verify(dispatch_recovery[key])
            original_binding = read(previous_config["case"])["historical_pepper_grasp_bindings"]
            require(dispatch_recovery["bounded_attempt"] == 1
                    and dispatch_recovery["pepper_grasp_bindings"] == original_binding,
                    "Pepper startup retry must preserve the verified historical bindings")
            for ref in references(original_binding):
                verify(ref)
            runtime = dispatch_recovery["new_runtime"]
            verify(dict(runtime, path=str(previous/"runtime"/Path(runtime["path"]).name)))
            allowed_names.add(ready_name)
        prior_init = previous_config.get("resident_init_recovery")
        purple_blank_lease_retry = (
            previous_ready["case_id"] == "native_ds_v14_5oodC_176_pack_mixed_objects_into_box_v1_B4_C_01_fbe8125_nr3__f006"
            and previous_ready["condition"] == "blank"
            and ready_name == base_name + "__lease_preflight1"
            and prior_init and "preflight_worker_log" in prior_init
        )
        if purple_blank_lease_retry:
            require(prior_init["bounded_attempt"] == 1 and (previous / "execution").is_dir(),
                    "The new failure must be after the first lease retry")
            for ref in references(prior_init):
                verify(ref)
            allowed_names.add(ready_name)
        if prior_init and not (previous / "execution").exists() and ready_name == base_name + "__init_recovery1":
            verify(prior_init["previous_terminal"])
            verify(prior_init["previous_config"])
            require(prior_init.get("bounded_attempt") == 1 and "native_client" in prior_init,
                    "A second initialization retry requires a different prior failure")
            verify(prior_init["native_client"])
            allowed_names.add(ready_name)
        forecast_recovery = previous_config.get("resident_branch_forecast_recovery")
        if forecast_recovery and ready_name == base_name + f"__branch_forecast{forecast_recovery['bounded_attempt']}":
            verify(forecast_recovery["frozen_first_response"])
            require(forecast_recovery["affected_from_round"] == 2
                    and forecast_recovery["frozen_second_inbox"] is None,
                    "Layout retry needs the original first-round binding")
            allowed_names.add(ready_name)
        require(
            previous_ready["case_id"] == read(case_path)["case_id"]
            and Path(previous_ready["entry"]).parent == resident_queue / "ready"
            and ready_name in allowed_names
            and previous_terminal["status"] == "Failed"
            and not (previous / "execution/agent_state.json").exists()
            and not (previous / "result.json").exists(),
            "Original resident action did not fail before the first observation",
        )
        driver_path = run / "resources" / previous_config["name"] / "owner/driver.log"
        client_path = previous / "execution/robodojo_eval_client.log"
        if not (previous / "execution").exists():
            owner = driver_path.parent
            claim_dir = resident_queue / "claimed" / Path(previous_ready["entry"]).stem
            purple_grasp_blank = (
                previous_ready["case_id"] == "native_ds_v14_5oodC_176_pack_mixed_objects_into_box_v1_B4_C_01_fbe8125_nr3__f006"
                and previous_ready["condition"] == "blank" and ready_name == base_name
                and previous.name == "0002" and previous_terminal["worker"] == "replay_action_step_pool_v1_w1038"
            )
            require(
                previous_terminal == read(claim_dir / "terminal.json")
                and (previous_terminal["worker"].endswith(("_supp1", "_supp2")) or purple_grasp_blank)
                and not (owner / "child.json").exists() and not driver_path.exists(),
                "Original claim did not stop before child launch",
            )
            marker = "ValueError: leased GPU is no longer idle or its UUID/host/index binding changed"
            early = owner / "primary_failure_before_cleanup.json"
            if early.exists():
                failed_preflight = read(early)
                owner_result = read(owner / "result.json")
                require(failed_preflight["request"] == owner_result["request"] == str(owner.parent / "request.json")
                        and failed_preflight["passed"] is False
                        and owner_result["native_task_success_claimed"] is False
                        and "lease.preflight();lease.mark_started()" in failed_preflight["error"]
                        and failed_preflight["error"].rstrip().endswith(marker),
                        "No qualifying resident GPU preflight failure")
                startup_evidence = dict(preflight=file_ref(early), owner_result=file_ref(owner / "result.json"))
            else:
                worker_log = claim_dir / "worker.log"
                trace = worker_log.read_text(errors="replace")
                require(str(previous / "runtime/resource_owner_replay_v1.py") in trace
                        and "with queue.acquire(request) as lease:" in trace
                        and "session.preflight()" in trace and trace.rstrip().endswith(marker),
                        "No qualifying lease-acquisition failure before resource ownership")
                startup_evidence = dict(preflight_worker_log=file_ref(worker_log))
            startup_evidence["queue_terminal"] = file_ref(claim_dir / "terminal.json")
        else:
            early_staging = previous / "execution/driver_outcome.json"
            report = read(early_staging) if early_staging.exists() else {}
            if ("cannot access local variable 'original'" in report.get("exception", "")
                    and report.get("actual_policy_calls") == 0
                    and not (previous / "execution/host.json").exists()
                    and not (previous / "execution/branch_result.json").exists()
                    and 'value=original(bench,source,xpolicylab,**options)' in report.get("traceback", "")):
                from symtable import symtable

                old_entry = previous / "runtime/pilot_branch_v1.py"
                fixed_entry = legacy_dir() / "pilot_branch_v1.py"
                def layout_scope(path):
                    root = symtable(path.read_text(), str(path), "exec")
                    main, = [child for child in root.get_children() if child.get_name() == "main"]
                    layout, = [child for child in main.get_children() if child.get_name() == "stage"]
                    return layout.lookup("original")
                require(layout_scope(old_entry).is_local() and layout_scope(fixed_entry).is_free(),
                        "Layout callback shadowing was not corrected")
                startup_evidence = dict(staging_failure=file_ref(early_staging),
                    old_entry=file_ref(old_entry), fixed_entry=file_ref(fixed_entry))
            else:
                driver, client = driver_path.read_text(), client_path.read_text(errors="replace")
                require(
                    "before its first observation" in driver
                    and (
                        "Segmentation fault" in client
                        or "CUDA_ERROR_STREAM_CAPTURE_INVALIDATED" in client
                        or "operation failed due to a previous error during capture" in client
                    ),
                    "No qualifying native startup failure",
                )
                startup_evidence = dict(driver=file_ref(driver_path), native_client=file_ref(client_path))
        require(
            file_ref(case_path)["sha256"] == file_ref(previous_config["case"])["sha256"]
            and str(response) == previous_config["response"]
            and str(frames) == previous_config["condition_frames"]
            and str(outcome) == previous_config["outcome_protocol"]
            and file_ref(closed_loop)["sha256"] == previous_config["local_closed_loop_protocol"]["sha256"],
            "Initialization retry changes frozen inputs",
        )
        recovery_proof = dict(
            previous_terminal=file_ref(previous / "resident_execution.json"),
            previous_config=file_ref(previous / "job_config.json"),
            **startup_evidence,
            bounded_attempt=1,
            scope="same immutable inputs, new process",
        )
    if resident_probe_region_recovery is not None:
        require(mode == "agent" and resident_queue is not None and resident_init_recovery is None,
                "The colour probe recovery requires a resident action branch")
        previous = Path(resident_probe_region_recovery).resolve()
        require(previous.parent == stage.parent.resolve() and int(previous.name) < int(stage.name)
                and not (previous / "result.json").exists(), "Wrong original colour probe branch")
        old = read(previous / "job_config.json")
        prior_receipt = read(previous / "resident_queue_receipt.json")
        entry = Path(prior_receipt["entry"])
        require(entry.parent == resident_queue / "ready" and read(entry)["stage"] == str(previous)
                and read(previous / "resident_execution.json")["status"] == "Succeeded"
                and not old.get("resident_probe_region_recovery"), "Missing completed original colour probe branch")
        execution = previous / "execution"
        tools = execution / "executed_tools.json"
        terminal = execution / "branch_result.json"
        continuation = execution / "continuation_record.json"
        branch = read(terminal)
        failures = [t for t in read(tools) if t["round"] in (1, 2) and
                    'hit = in_region(scene["regions"][-1])' in t["result"].get("exception", "")
                    and t["result"]["exception"].rstrip().endswith("IndexError: list index out of range")]
        require(branch["status"] == "completed" and branch["decision"]["tools"] == read(tools)
                and len(failures) == 1 and verify(read(continuation)["responses"][0]) == file_ref(response),
                "Original exception is not the verified SDK probe error")
        prior_mailbox = None
        if failures[0]["round"] == 2:
            box = execution / "continuation/round_02"
            inbox, outbox = read(box / "inbox.json"), read(box / "outbox.json")
            record = read(continuation)
            require(record["rounds"] == 2 and outbox["next_round"] == 2
                    and verify(inbox["response"]) == verify(record["responses"][1])
                    and verify(outbox["responses"][0]) == file_ref(response),
                    "Second reply is not bound to the original successful first round")
            verify(inbox["request"])
            verify(outbox["state_after_round"])
            prior_mailbox = dict(outbox=file_ref(box / "outbox.json"), inbox=file_ref(box / "inbox.json"))
        require(file_ref(case_path)["sha256"] == file_ref(old["case"])["sha256"]
                and str(response) == old["response"] and str(frames) == old["condition_frames"]
                and str(outcome) == old["outcome_protocol"]
                and file_ref(closed_loop)["sha256"] == old["local_closed_loop_protocol"]["sha256"],
                "Colour probe recovery changes frozen action inputs")
        probe_region_proof = dict(tools=file_ref(tools), branch=file_ref(terminal), first_reply=file_ref(response),
                                  continuation=file_ref(continuation), prior_config=file_ref(previous / "job_config.json"),
                                  exception_call=failures[0]["call_id"], first_invalid_round=failures[0]["round"],
                                  bounded_attempt=1, **(prior_mailbox or {}))
    if resident_client_crash_recovery is not None:
        require(mode == "agent" and resident_queue is not None
                and not any(x is not None for x in (resident_init_recovery, resident_platform_loss,
                    resident_boundary_recovery, resident_anchor_read_recovery, resident_dispatch_recovery,
                    resident_followup_renewal_recovery, resident_memory_guard_recovery,
                    resident_balance_restart, resident_source_import_recovery, resident_branch_forecast_recovery)),
                "Client crash recovery requires one scoped resident replay")
        evidence_ref = verify(resident_client_crash_recovery)
        evidence = read(evidence_ref["path"])
        prior = Path(evidence["prior"]).resolve()
        require(prior.parent == stage.parent.resolve() and int(prior.name) < int(stage.name),
                "Wrong crashed client branch")
        old = read(prior / "job_config.json")
        receipt = read(prior / "resident_queue_receipt.json")
        entry = Path(receipt["entry"])
        original_terminal = prior / "resident_execution.json"
        require(entry.parent == resident_queue / "ready"
                and read(entry)["stage"] == str(prior)
                and read(original_terminal) == read(resident_queue / "claimed" / entry.stem / "terminal.json")
                and read(original_terminal)["status"] == "Succeeded"
                and not old.get("resident_client_crash_recovery")
                and not (prior / "result.json").exists(),
                "Original resident crash evidence is no longer current")
        execution = prior / "execution"
        client = execution / "robodojo_eval_client.log"
        tools = execution / "executed_tools.json"
        continuation = execution / "continuation_record.json"
        require(verify(evidence["simulator_client"]) == file_ref(client)
                and verify(evidence["tools"]) == file_ref(tools)
                and verify(evidence["continuation"]) == file_ref(continuation)
                and evidence["first_invalid_tool_round"] == 1
                and evidence["measured_result_available"] is False,
                "Original crash files differ from the audit")
        branch = read(execution / "branch_result.json")
        failures = [item for item in read(tools) if "the evaluation client did not answer in 600 s"
                    in item["result"].get("exception", "")]
        require(branch["status"] == "completed" and branch["decision"]["tools"] == read(tools)
                and failures and min(item["round"] for item in failures) == 1
                and evidence["traceback_line"] in client.read_text(errors="replace").splitlines()
                and "Segmentation fault (core dumped)" in " ".join(evidence["traceback_line"].split())
                and str(execution) in evidence["traceback_line"],
                "First-round tool timeout is not bound to the original client crash")
        require(file_ref(case_path)["sha256"] == file_ref(old["case"])["sha256"]
                and str(response) == old["response"] and str(frames) == old["condition_frames"]
                and str(outcome) == old["outcome_protocol"]
                and file_ref(closed_loop)["sha256"] == old["local_closed_loop_protocol"]["sha256"]
                and verify(evidence["first_reply"]) == file_ref(response)
                and verify(read(continuation)["responses"][0]) == file_ref(response),
                "Client crash recovery changes a frozen input")
        for path in prior.parent.glob("*/resident_queue_receipt.json"):
            require(int(path.parent.name) <= int(prior.name), "A newer resident attempt already exists")
        client_crash_recovery = dict(previous_terminal=file_ref(original_terminal), evidence=evidence_ref,
            first_reply_reused=True, invalid_continuation_from_round=2, bounded_attempt=1)
    if resident_platform_loss is not None:
        require(resident_queue is not None and mode in {"agent", "plan"} and resident_init_recovery is None,
                "Platform recovery requires one scoped resident replay")
        prior = Path(resident_platform_loss["prior"]).resolve()
        require(prior.parent == stage.parent.resolve() and prior != stage.resolve(), "Wrong lost replay branch")
        stopped = validate_platform_stop(resident_platform_loss["proof"], prior, resident_queue)
        previous = read(prior / "job_config.json")
        require(previous["mode"] == mode and file_ref(previous["case"])["sha256"] == file_ref(case_path)["sha256"]
                and str(outcome) == previous["outcome_protocol"], "Platform recovery changed original replay inputs")
        if mode == "agent":
            require(str(response) == previous["response"] and str(frames) == previous["condition_frames"]
                    and file_ref(closed_loop)["sha256"] == previous["local_closed_loop_protocol"]["sha256"],
                    "Platform recovery changed agent prediction or policy")
        else:
            require(resident_cold_protocol is not None
                    and read(resident_cold_protocol)["role"] == read(previous["local_closed_loop_protocol"]["path"])["role"],
                    "Platform recovery changed the independent A0 role")
        platform_recovery_proof = dict(prior_config=file_ref(prior / "job_config.json"),
            evidence=resident_platform_loss["proof"], original_job_id=stopped["allocation_job_id"],
            restarted_from_unchanged_anchor=True)
    if resident_boundary_recovery is not None:
        require(mode == "agent" and resident_queue is not None
                and resident_init_recovery is None and resident_platform_loss is None,
                "Boundary recovery requires an independent action replay")
        prior = Path(resident_boundary_recovery).resolve()
        require(prior.parent == stage.parent.resolve() and prior != stage.resolve(), "Wrong boundary replay stage")
        previous = read(prior / "job_config.json")
        old_protocol = read(verify(previous["local_closed_loop_protocol"])["path"])
        old_goal = read(verify(old_protocol["action_goal"])["path"])
        receipt = read(prior / "resident_queue_receipt.json")
        terminal = read(prior / "resident_execution.json")
        require(old_goal["kind"] == "release_into_native_box" and receipt["mode"] == "agent"
                and Path(receipt["entry"]).parent == resident_queue / "ready"
                and terminal["status"] in {"Failed", "Succeeded"}
                and not (prior / "result.json").exists(), "No completed boundary failure to replace")
        client = prior / "execution/robodojo_eval_client.log"
        tools = prior / "execution/executed_tools.json"
        marker = "assert metric['action_step']==source_start+measured and observer.last_tick[0]==tick"
        require(marker in client.read_text(errors="replace") and "AssertionError" in client.read_text(errors="replace")
                and any("the evaluation client did not answer" in str(x["result"].get("exception"))
                        for x in read(tools)), "Original failure is not the proved sample-clock gap")
        require(
            file_ref(case_path)["sha256"] == file_ref(previous["case"])["sha256"]
            and str(response) == previous["response"] and str(frames) == previous["condition_frames"]
            and str(outcome) == previous["outcome_protocol"]
            and file_ref(closed_loop)["sha256"] == previous["local_closed_loop_protocol"]["sha256"],
            "Boundary retry changed the frozen inputs",
        )
        old_code = prior / "runtime/replay_pack_release_v1.py"
        fix = legacy_dir() / old_code.name
        require(file_ref(old_code)["sha256"] != file_ref(fix)["sha256"]
                and "def observe_at_control(" in fix.read_text(), "Fixed boundary sampler is not staged")
        boundary_recovery_proof = dict(client=file_ref(client), tools=file_ref(tools), old_runtime=file_ref(old_code),
                                       original_terminal=file_ref(prior / "resident_execution.json"),
                                       corrected_runtime=file_ref(fix), bounded_attempt=1)
    if resident_anchor_read_recovery is not None:
        require(mode == "agent" and resident_queue is not None
                and not any(x is not None for x in (resident_init_recovery, resident_platform_loss,
                                                     resident_boundary_recovery)),
                "Anchor read recovery requires its own agent branch")
        prior = Path(resident_anchor_read_recovery).resolve()
        require(prior.parent == stage.parent.resolve() and prior != stage.resolve(), "Wrong prior branch")
        old_config = read(prior / "job_config.json")
        old_protocol = read(verify(old_config["local_closed_loop_protocol"])["path"])
        recovered_protocol = read(closed_loop)
        plan = recovered_protocol.pop("anchor_readonly_plan")
        previous_plan = old_protocol.pop("anchor_readonly_plan", None)
        require(recovered_protocol == old_protocol, "Anchor read recovery changed the evaluation protocol")
        new_plan = read(verify(plan)["path"])
        if previous_plan:
            inherited = dict(new_plan)
            images = inherited.pop("archived_images", [])
            old_plan = read(verify(previous_plan)["path"])
            digit_image = (
                new_plan["case_id"] == "native_ds_v14_6repair_arrange_largest_number_S5_C_01_fbe8125__f016"
                and stage.parent.name == "motus" and prior.name == "0003"
                and inherited == old_plan and len(images) == 1 and images[0]["name"] == "im"
                and images[0].get("source_head_helper")
            )
            equation_scalar = (
                new_plan["case_id"] == "native_ds_v14_6repair_solve_equation_V5_C_01_fbe8125__f005"
                and stage.parent.name == "blank" and prior.name == "0005"
                and new_plan["intrinsic_bindings"][:-1] == old_plan.get("intrinsic_bindings", [])
                and {**old_plan, "intrinsic_bindings":new_plan["intrinsic_bindings"]} == new_plan
                and new_plan["intrinsic_bindings"][-1]["name"] == "fl"
                and new_plan["intrinsic_bindings"][-1]["cast_float"] is True
            )
            require(digit_image or equation_scalar, "Unexpected extension to prior historical read bindings")
        source_wrist = (
            new_plan["case_id"] == "native_ds_v14_5oodC_202_stack_bowls_S5_C_01_fbe8125__f002"
            and stage.parent.name == "archived" and new_plan.get("source_wrist_at_anchor")
            and new_plan["source_read_at_anchor_proven"] and new_plan["no_later_source_controls"]
            and len(new_plan["reads"]) == 1 and new_plan["reads"][0]["camera"] == "cam_left_wrist"
        )
        require(source_wrist or (new_plan["time_invariant_head_camera"] is True
                and all(x["camera"] == "cam_head" for x in new_plan["reads"])),
                "Recovery requires a source-proven camera read")
        driver = prior / "execution/driver_outcome.json"
        failure = read(driver)
        same_source = file_ref(case_path)["sha256"] == file_ref(old_config["case"])["sha256"]
        additional_binding = None
        if not same_source:
            from .legacy.replay_policy_v1 import printed_forecast_pose

            prior_case = read(old_config["case"])
            patched = read(case_path)
            binding = patched.pop("historical_printed_forecast_pose", None)
            consumer = prior_case.get("successful_consumer") or prior_case["consumer"]
            require(patched == prior_case and binding is not None
                    and prior_case["case_id"] == "native_ds_REC1_build_tower_REC5_C_01_20261110__f003"
                    and failure["exception"] == repr(ValueError("unresolved original Python bindings: ['gpC', 'proj']"))
                    and new_plan["source_request"] == consumer["request"]
                    and any(item["name"] == "proj" for item in new_plan["source_definitions"]),
                    "Unexpected added binding during anchor read recovery")
            messages = read(verify(consumer["request"])["path"])["request"]["messages"]
            name, _ = printed_forecast_pose(dict(prior_case, historical_printed_forecast_pose=binding), messages)
            require(name == "gpC", "Wrong archived pose")
            additional_binding = binding
        require(str(response) == old_config["response"] and str(frames) == old_config["condition_frames"]
                and str(outcome) == old_config["outcome_protocol"], "Anchor read recovery changed the inputs")
        prior_receipt = read(prior / "resident_queue_receipt.json")
        terminal = read(prior / "resident_execution.json")
        require(Path(prior_receipt["entry"]).parent == resident_queue / "ready"
                and terminal["status"] == "Failed" and not (prior / "result.json").exists()
                and failure["actual_policy_calls"] == 0
                and "unresolved original Python bindings" in failure["exception"]
                and read(prior / "execution/agent_state.json")["actions_executed"] == 0,
                "Prior attempt is not an unexecuted historical binding failure")
        anchor_recovery_proof = dict(previous_config=file_ref(prior / "job_config.json"),
                                     failure=file_ref(driver), anchor_read_plan=plan,
                                     bounded_attempt=2 if previous_plan else 1)
        if additional_binding is not None:
            anchor_recovery_proof["printed_binding"] = additional_binding
    if resident_followup_renewal_recovery is not None:
        from .followup_route import closeout, resolve

        require(mode == "agent" and resident_queue is not None and not any(x is not None for x in (
            resident_init_recovery, resident_platform_loss, resident_boundary_recovery,
            resident_anchor_read_recovery, resident_dispatch_recovery)),
            "Wrong followup service renewal recovery")
        prior = Path(resident_followup_renewal_recovery).resolve()
        require(prior.parent == stage.parent.resolve() and prior != stage.resolve(), "Wrong prior action branch")
        previous = read(prior / "job_config.json")
        receipt = read(prior / "resident_queue_receipt.json")
        terminal = prior / "resident_execution.json"
        report = prior / "execution/driver_outcome.json"
        failure = read(report)
        require(Path(receipt["entry"]).parent == resident_queue / "ready"
                and read(terminal)["status"] == "Failed" and not (prior / "result.json").exists()
                and not (prior / "execution/branch_result.json").exists()
                and failure["actual_policy_calls"] == 0
                and failure["exception"] in {"URLError(TimeoutError('timed out'))",
                                             "URLError(ConnectionRefusedError(111, 'Connection refused'))"}
                and "replay_policy_v1.py" in failure["traceback"]
                and "toolkit.client_factory(service_config).health()" in failure["traceback"],
                "Prior failure is outside the followup capability handshake")
        old_service = Path(verify(previous["followup_service"])["path"])
        current, renewal = resolve(run, old_service)
        require(renewal and closeout(old_service) is not None and current != old_service
                and Path(followup_service).resolve() == current.resolve(), "No qualified same-checkpoint renewal")
        require(file_ref(case_path)["sha256"] == file_ref(previous["case"])["sha256"]
                and str(response) == previous["response"] and str(frames) == previous["condition_frames"]
                and str(outcome) == previous["outcome_protocol"]
                and file_ref(closed_loop)["sha256"] == previous["local_closed_loop_protocol"]["sha256"],
                "Service recovery changes the frozen case, frames, response, or action protocol")
        followup_recovery_proof = dict(previous_config=file_ref(prior / "job_config.json"),
            previous_terminal=file_ref(terminal), failure=file_ref(report), service_renewal=renewal,
            policy_calls_before_failure=0, bounded_attempt=1)
    if resident_memory_guard_recovery is not None:
        require(mode == "agent" and resident_queue is not None and not any(x is not None for x in (
            resident_init_recovery, resident_platform_loss, resident_boundary_recovery,
            resident_anchor_read_recovery, resident_dispatch_recovery, resident_followup_renewal_recovery)),
            "Wrong resident memory recovery")
        evidence = read(verify(resident_memory_guard_recovery)["path"])
        prior = Path(evidence["stage"]).resolve()
        require(prior.parent == stage.parent.resolve() and prior != stage.resolve(), "Wrong interrupted action")
        old = read(prior / "job_config.json")
        failed = read(verify(evidence["failed_terminal"])["path"])
        predictor = read(verify(evidence["predictor_terminal"])["path"])
        guard = evidence["guard_sample"]
        guard_log = verify(evidence["guard_log"])
        require(Path(evidence["failed_terminal"]["path"]) == prior / "resident_execution.json"
                and failed["status"] == "Failed" and failed["worker"].endswith("_supp1")
                and guard["reason"] == "GPU identity or memory guard"
                and guard["used_MiB"] >= .75 * guard["total_MiB"]
                and guard in rows(guard_log["path"])
                and failed["started_unix"] <= guard["unix"] <= failed["ended_unix"] < guard["unix"] + 5
                and predictor["started_unix"] <= guard["unix"] <= predictor["ended_unix"]
                and predictor["allocation_job_id"] == failed["allocation_job_id"]
                and predictor["gpu_uuid"] == failed["gpu_uuid"]
                and "__pelican_prediction" in Path(evidence["predictor_terminal"]["path"]).parent.name
                and not (prior / "result.json").exists()
                and not any((prior / "execution/continuation").glob("round_*/inbox.json")),
                "No verified same-card prediction interruption before a continuation reply")
        require(file_ref(case_path)["sha256"] == file_ref(old["case"])["sha256"]
                and str(response) == old["response"] and str(frames) == old["condition_frames"]
                and str(outcome) == old["outcome_protocol"]
                and file_ref(closed_loop)["sha256"] == old["local_closed_loop_protocol"]["sha256"],
                "Memory recovery changes the frozen action inputs")
    if resident_balance_restart is not None:
        evidence = read(verify(resident_balance_restart)["path"])
        prior = Path(evidence["stage"]).resolve()
        require(mode == "agent" and resident_queue is not None and prior.parent == stage.parent.resolve()
                and prior != stage.resolve(), "Wrong official balance restart")
        old = read(prior / "job_config.json")
        terminal_path = prior / "resident_execution.json"
        if terminal_path.exists():
            require(read(terminal_path)["status"] == "Failed", "Original branch already completed")
        else:
            validate_platform_stop(evidence["platform_stop"], prior, resident_queue)
        rejection = read(verify(evidence["response"])["path"])
        outbox = read(verify(evidence["outbox"])["path"])
        require(not (prior / "result.json").exists()
                and rejection["status"] == 402 and "Insufficient Balance" in rejection["error"]
                and outbox["next_round"] == 2 and outbox["actions_executed"] == evidence["completed_controls"]
                and outbox["execution_protocol"] == "action_step_v1_two_plus_one"
                and len(outbox["responses"]) == 1 and outbox["responses"][0]["path"] == old["response"],
                "Prior branch lacks the original usable first reply and rejected second round")
        require(file_ref(case_path)["sha256"] == file_ref(old["case"])["sha256"]
                and str(response) == old["response"] and str(frames) == old["condition_frames"]
                and str(outcome) == old["outcome_protocol"]
                and file_ref(closed_loop)["sha256"] == old["local_closed_loop_protocol"]["sha256"],
                "Official balance restart changes the frozen first round")
        for ref in references(evidence):
            verify(ref)
    if resident_source_import_recovery is not None:
        require(mode == "agent" and resident_queue is not None
                and not any(x is not None for x in (resident_init_recovery, resident_platform_loss,
                    resident_boundary_recovery, resident_anchor_read_recovery, resident_dispatch_recovery,
                    resident_followup_renewal_recovery, resident_memory_guard_recovery, resident_balance_restart)),
                "Source import recovery needs its own resident replay")
        prior = Path(resident_source_import_recovery).resolve()
        require(prior.parent == stage.parent.resolve() and prior != stage.resolve(), "Wrong source import branch")
        old = read(prior / "job_config.json")
        old_protocol = read(verify(old["local_closed_loop_protocol"])["path"])
        current = read(closed_loop)
        plan_ref = verify(current.pop("anchor_readonly_plan"))
        after = read(plan_ref["path"])
        import_proof = after.pop("successful_scipy_import")
        before_ref = old_protocol.pop("anchor_readonly_plan", None)
        require(current == old_protocol, "Source import recovery changes the action protocol")
        require(file_ref(case_path)["sha256"] == file_ref(old["case"])["sha256"]
                and str(response) == old["response"] and str(frames) == old["condition_frames"]
                and str(outcome) == old["outcome_protocol"], "Source import recovery changes the frozen inputs")
        prior_branch = prior / "execution/branch_result.json"
        prior_box = prior / "execution/continuation/round_02"
        finished = read(prior_branch)
        decision = finished["decision"]
        binding = import_proof.get("binding", "ndimage")
        require(binding in {"ndimage", "ndi"}, "Unexpected archived scipy alias")
        errors = [t for t in decision["tools"] if f"name '{binding}' is not defined" in
                  (t["result"].get("exception") or "")]
        require(read(prior / "resident_execution.json")["status"] == "Succeeded"
                and not (prior / "result.json").exists() and finished["status"] == "completed"
                and decision["response_rounds"] == 2 and decision["simulator_state"]["actions_executed"] == 0,
                "Prior trace is not a completed zero-control branch")
        if before_ref is not None:
            require(after == read(verify(before_ref)["path"]) and any(t["round"] == 2 for t in errors)
                    and old.get("resident_balance_restart"), "Prior trace does not prove a second-round import gap")
            source_import_recovery = dict(prior_branch=file_ref(prior_branch), outbox=file_ref(prior_box / "outbox.json"),
                inbox=file_ref(prior_box / "inbox.json"), balance=file_ref(prior_box / "official_balance_prefix_verified.json"),
                bounded_attempt=1)
        else:
            case = read(case_path)
            consumer = case.get("successful_consumer") or case["consumer"]
            case_routes = {
                ("native_ds_v14_6repair_solve_equation_V5_C_01_fbe8125__f005", "motus"):
                    ("ndimage", "action_step_equation_pad_v1/source_import_recovery/plan.json"),
                ("native_ds_v14_6repair_solve_equation_B1_C_01_fbe8125__f001", "archived"):
                    ("ndi", "action_step_equation_b1_source_import_v1/plan.json"),
            }
            expected_binding, audit_path = case_routes[case["case_id"], read(stage / "fresh_config.json")["condition"]]
            audited = read(run / "eval500_20261112_v1" / audit_path)
            require(binding == expected_binding
                    and len(errors) == 1 and errors[0]["round"] == 1
                    and errors[0]["arguments"]["code"].count(f"{binding}.label") == 1
                    and sum(t["round"] == 1 for t in decision["tools"]) == 1
                    and after["case_id"] == case["case_id"] and after["anchor_step"] == case["anchor_step"]
                    and after["source_request"] == consumer["request"]
                    and after["source_events"] == audited["source_events"]
                    and import_proof == audited["successful_scipy_import"]
                    and not after["reads"] and after["time_invariant_head_camera"]
                    and after["source_implementation_refs"] == audited["source_implementation_refs"]
                    and set(after) == {"case_id", "anchor_step", "source_request", "source_events",
                        "source_read_at_anchor_proven", "time_invariant_head_camera", "source_implementation_refs", "reads"},
                    "Unproved first-round source import recovery")
            if binding == "ndi":
                from .legacy.replay_anchor_reads_v1 import restore_successful_scipy_import

                namespace = {}
                messages = read(verify(consumer["request"])["path"])["request"]["messages"]
                require(restore_successful_scipy_import(messages, import_proof, namespace) == binding
                        and namespace[binding].__name__ == "scipy.ndimage",
                        "Original scipy alias was not restored")
            require(verify(read(prior / "execution/continuation_record.json")["responses"][0]) == file_ref(response),
                    "Prior first official reply changed")
            previous_receipt = read(prior / "resident_queue_receipt.json")
            require(Path(previous_receipt["entry"]).parent == resident_queue / "ready"
                    and all(int(path.parent.name) <= int(prior.name) for path in prior.parent.glob("*/resident_queue_receipt.json")),
                    "A newer resident attempt already exists")
            source_import_recovery = dict(prior_branch=file_ref(prior_branch), anchor_read_plan=plan_ref,
                first_reply=file_ref(response), first_invalid_round=1, bounded_attempt=1)
    if resident_branch_forecast_recovery is not None:
        from .forecast_lineage import audit

        require(mode == "agent" and resident_queue is not None and (run / "branch_forecast_protocol_v1.json").exists(),
                "Branch forecast replay requires the new routing contract")
        prior = Path(resident_branch_forecast_recovery).resolve()
        require(prior.parent == stage.parent.resolve() and prior != stage.resolve(), "Wrong old forecast branch")
        old = read(prior / "job_config.json")
        condition = read(stage / "fresh_config.json")["condition"]
        lineage = audit(prior / "execution", condition)
        affected = [item["round"] for key in ("consumed", "gates", "pending") for item in lineage[key]
                    if not item["condition_matches"]]
        require(affected and min(affected) in (2, 3), "Prior branch has no incompatible forecast delivery")
        affected_from = min(affected)
        original_protocol = read(verify(old["local_closed_loop_protocol"])["path"])
        revised_protocol = read(closed_loop)
        if revised_protocol != original_protocol:
            plan_ref = revised_protocol.pop("anchor_readonly_plan")
            plan = read(verify(plan_ref)["path"])
            require(revised_protocol == original_protocol and "anchor_readonly_plan" not in original_protocol
                    and plan["case_id"] == read(case_path)["case_id"] and plan["time_invariant_head_camera"]
                    and len(plan["source_implementation_refs"]) == 2
                    and all(item["camera"] == "cam_head" for item in plan["reads"]),
                    "Branch forecast replay changes the frozen protocol")
            for ref in references(plan):
                verify(ref)
        require(file_ref(case_path)["sha256"] == file_ref(old["case"])["sha256"]
                and str(response) == old["response"] and str(frames) == old["condition_frames"]
                and str(outcome) == old["outcome_protocol"],
                "Branch forecast replay changes an input before the new forecast")
        outbox = prior / f"execution/continuation/round_{affected_from:02d}/outbox.json"
        observed = []
        for earlier in prior.parent.glob("*/resident_queue_receipt.json"):
            if earlier.parent in (prior, stage):
                continue
            entry = Path(read(earlier)["entry"])
            if not entry.is_file() or read(entry)["stage"] != str(earlier.parent):
                continue
            recovery = read(earlier.parent / "job_config.json").get("resident_branch_forecast_recovery")
            if recovery and recovery["prior"] == str(prior):
                require((earlier.parent / "resident_execution.json").is_file(),
                        "A branch-route replay is already running")
                observed.append(recovery)
        if len(observed) > 1:
            require(len(observed) == 2 and condition == "motus",
                    "The bounded branch-route engineering retry was already used")
            latest = max((p.parent for p in prior.parent.glob("*/resident_queue_receipt.json")
                          if p.parent not in (prior, stage)), key=lambda p: int(p.name))
            cfg = read(latest / "job_config.json")
            gap = read(latest / "execution/branch_forecast_engineering_gap.json")
            archived_failure = run / "followup_service/branch_motus_v7/service/failures.jsonl"
            errors = list(rows(archived_failure))
            route = read(run / "followup_service/branch_routes/motus.json")
            require(cfg["resident_branch_forecast_recovery"]["prior"] == str(prior)
                    and cfg["resident_branch_forecast_recovery"]["bounded_attempt"] == 2
                    and read(latest / "resident_execution.json")["status"] == "Failed"
                    and gap["round"] == 1 and gap["error"] == "Qualified motus service failed to return bound frames"
                    and not list((latest / "execution/continuation").glob("*/inbox.json"))
                    and len(errors) == 1 and "multiple values for keyword argument 'seed'" in errors[0]["error"]
                    and "branch_motus_v8" in verify(route["ready"])["path"],
                    "Extra Motus retry requires the confirmed metadata fix and no valid continuation")
        preserved_second = (file_ref(prior / "execution/continuation/round_02/inbox.json")
                            if affected_from == 3 else None)
        branch_forecast_recovery = dict(prior=str(prior), outbox=file_ref(outbox), lineage=lineage,
            frozen_first_response=file_ref(response), frozen_second_inbox=preserved_second,
            affected_from_round=affected_from, bounded_attempt=1+len(observed))
    prompt_restore = None
    if classification_prompt_restore is not None:
        require(mode in {"agent", "plan", "geometry"} and resident_queue is not None,
                "Classification prompt qualification requires a resident branch")
        prompt_restore = file_ref(classification_prompt_restore)
        prompt = read(prompt_restore["path"])
        expected = {"source_audit", "cold_validation"} | ({"action_goal"} if mode in {"plan", "geometry"} else set())
        require(set(prompt) in (expected, expected | {"cold_action_A0"})
                and (mode == "agent" or "cold_action_A0" not in prompt),
                "Unknown prompt restoration inputs")
        source_audit = read(verify(prompt["source_audit"])["path"])
        cold_validation = read(verify(prompt["cold_validation"])["path"])
        case = read(case_path)
        goal_ref = prompt["action_goal"] if mode in {"plan", "geometry"} else read(closed_loop)["action_goal"]
        goal = read(verify(goal_ref)["path"])
        source, = [x for x in source_audit["rows"] if x["case_id"] == case["case_id"]]
        lift_recovery = goal["kind"] == "grasp_and_lift"
        require((goal["kind"] == "release_into_classification_basket" or lift_recovery)
                and source["snapshot"] == case["snapshot"]
                and cold_validation["source_audit"] == prompt["source_audit"],
                "Classification prompt restoration changed the anchor")
        if lift_recovery:
            require((mode in {"plan", "geometry"} or (mode == "agent" and "cold_action_A0" in prompt))
                    and source["action_goal"] == goal_ref and goal["legacy_contact"]
                    and goal["snapshot_hash"] == case["snapshot_hash"],
                    "Classification lift requires its frozen action and independent cold evidence")
        active = run / "eval500_20261112_v1/action_step_basket_release_v3/online_prompt_canary_qualified.json"

        def require_qualified_classification_audit(ref):
            if lift_recovery:
                require(source_audit["parent_source_audit"] == ref["source_audit"]
                        and cold_validation["parent_cold_validation"] == ref["cold_validation"],
                        "Classification lift does not extend the qualified restoration")
                parent_source = read(verify(ref["source_audit"])["path"])
                parent_validation = read(verify(ref["cold_validation"])["path"])
                require(all(row in source_audit["rows"] for row in parent_source["rows"])
                        and cold_validation["rows"] == parent_validation["rows"],
                        "Qualified classification witness changed")
            else:
                require(ref["source_audit"] == prompt["source_audit"]
                        and ref["cold_validation"] == prompt["cold_validation"],
                        "Classification cold source differs from the qualified restoration")

        if mode == "plan":
            cold_protocol = read(resident_cold_protocol)
            role = cold_protocol["role"]
            require(stage.name in {role, role + "_recovery1", role + "_allocation1", role + "_allocation2"}, "Wrong classification cold role")
            if stage.name.endswith(("_allocation1", "_allocation2")):
                require(lift_recovery, "Allocation separation is qualified for classification lifts")
                from .campaign_cold import allocation_recovery_child

                replacement, marker = allocation_recovery_child(stage.parent, role)
                require(stage == replacement and file_ref(marker) == cold_protocol["recovery"]
                        and read(marker)["prompt_restore"] == prompt_restore,
                        "Classification allocation recovery changed its inputs")
            if stage.name.endswith("_recovery1"):
                retry = read(verify(cold_protocol["recovery"])["path"])
                original = stage.parent / role
                original_config = read(verify(retry["original_config"])["path"])
                original_driver = read(verify(retry["original_driver_failure"])["path"])
                require(retry["original"] == role and retry["replacement"] == stage.name
                        and read(original / "resident_execution.json")["status"] == "Failed"
                        and original_config["classification_prompt_restore"] == prompt_restore
                        and original_driver["actual_policy_calls"] == 0,
                        "Classification cold retry changed its original restoration")
            if stage.parent.name == "0001":
                require(read(outcome).get("classification_source_audit") == prompt["source_audit"]
                        and stage.name == role,
                        "New classification cold role requires the frozen source outcome")
            else:
                repeat = int(stage.parent.name)
                prior = stage.parent.with_name(f"{repeat - 1:04d}" if lift_recovery else "0001") / role
                prior_report = read(prior / "execution/driver_outcome.json")
                prior_state = read(prior / "resident_execution.json")
                require((repeat in (2, 3) if lift_recovery else repeat == 2)
                        and prior_state["status"] == "Failed" and prior_report["actual_policy_calls"] == 0,
                        "Classification cold replacement requires a prior failed role")
                if lift_recovery:
                    require(not (prior / "classification_prompt_restore.json").exists()
                            and not read(prior / "job_config.json").get("classification_prompt_restore"),
                            "Classification lift recovery already attempted")
                outcome_ref = file_ref(outcome)
                original = read(prior / "job_config.json")
                prior_outcome = file_ref(original["outcome_protocol"])
                if outcome_ref != prior_outcome:
                    revised = read(outcome)
                    comparable = dict(revised)
                    require(comparable.pop("prior_classification_outcome") == prior_outcome
                            and comparable.pop("classification_source_audit") == prompt["source_audit"],
                            "Classification cold changed its original outcome protocol")
                    before = read(prior_outcome["path"])
                    alias = comparable.pop("native_classification_alias", None)
                    if alias is not None:
                        require(lift_recovery and before["task"] == "classify_objects_by_language_V"
                                and verify(alias) == source["source_task_alias"],
                                "Classification cold did not bind the original task alias")
                    comparable["anchor_native_score_value"] = before["anchor_native_score_value"]
                    require(comparable == before, "Classification cold changed more than the source adapter score")
            witness = read(active)
            live = read(verify(witness["live_prompt_restore"])["path"])
            ref = read(verify(live["supplied"])["path"])
            require_qualified_classification_audit(ref)
            require(live["passed"] and source["final_score"] == read(outcome)["anchor_native_score_value"],
                    "Classification cold source score differs")
            pilot_case = read(verify(witness["result"])["path"])["case_id"]
            pilot_source, = [x for x in source_audit["rows"] if x["case_id"] == pilot_case]
            require({x["sha256"] for x in source["native_implementation"]} ==
                    {x["sha256"] for x in pilot_source["native_implementation"]},
                    "Classification cold native implementation differs")
        elif mode == "geometry":
            require(resident_geometry_protocol is not None, "Classification geometry requires a frozen probe")
            old_probe = stage.parent / "geometry_probe_001"
            if stage == old_probe:
                protocol = read(resident_geometry_protocol)
                frozen = read(verify(protocol["frozen_scope"])["path"])
                fixed, = [x for x in frozen["rows"] if x["case_id"] == case["case_id"]]
                original = read(verify(fixed["source_case"])["path"])["source_call"]
                require(case == original and protocol["outcome_protocol"] == file_ref(outcome)
                        and read(outcome).get("classification_source_audit") == prompt["source_audit"],
                        "Initial classification geometry requires a bound source outcome")
            else:
                old_config = read(old_probe / "job_config.json")
                old_driver = read(old_probe / "execution/driver_outcome.json")
                prior_geometry = read(old_probe / "resident_geometry_protocol.json")
                geometry = read(resident_geometry_protocol)
                require(stage.name == "geometry_probe_prompt1"
                        and read(old_probe / "resident_execution.json")["status"] == "Failed"
                        and old_driver["actual_policy_calls"] == 0
                        and (old_driver.get("branch") or {}).get("exception") == repr(AssertionError(
                            "Prompt adapter state requires its own snapshot restoration qualification"))
                        and file_ref(case_path)["sha256"] == file_ref(old_config["case"])["sha256"],
                        "Classification geometry retry changed the original source")
                prior_outcome = prior_geometry["outcome_protocol"]
                if geometry != prior_geometry:
                    comparable_geometry = dict(geometry, outcome_protocol=prior_outcome)
                    require(comparable_geometry == prior_geometry and geometry["outcome_protocol"] == file_ref(outcome),
                            "Classification geometry changed the camera or action input")
                    revised = dict(read(outcome))
                    before = read(verify(prior_outcome)["path"])
                    require(revised.pop("prior_classification_outcome") == prior_outcome
                            and revised.pop("classification_source_audit") == prompt["source_audit"],
                            "Classification geometry outcome lacks its source score correction")
                    revised["anchor_native_score_value"] = before["anchor_native_score_value"]
                    require(revised == before, "Classification geometry changed more than the source adapter score")
            require(source["final_score"] == read(outcome)["anchor_native_score_value"],
                    "Classification geometry adapter score differs from its source")
            accepted = read(active)
            live = read(verify(accepted["live_prompt_restore"])["path"])
            live_inputs = read(verify(live["supplied"])["path"])
            pilot_case = read(verify(accepted["result"])["path"])["case_id"]
            require_qualified_classification_audit(live_inputs)
            require(live["passed"], "Classification geometry lacks a qualified native restoration")
            pilot_source, = [x for x in source_audit["rows"] if x["case_id"] == pilot_case]
            require({x["sha256"] for x in source["native_implementation"]} ==
                    {x["sha256"] for x in pilot_source["native_implementation"]},
                    "Classification geometry native implementation differs")
        elif "cold_action_A0" in prompt:
            accepted = read(active)
            live = read(verify(accepted["live_prompt_restore"])["path"])
            live_inputs = read(verify(live["supplied"])["path"])
            pilot_case = read(verify(accepted["result"])["path"])["case_id"]
            require_qualified_classification_audit(live_inputs)
            require(live["passed"] and source["final_score"] == read(outcome)["anchor_native_score_value"],
                    "Classification production source score differs")
            if lift_recovery:
                pilot_source, = [x for x in source_audit["rows"] if x["case_id"] == pilot_case]
                require({x["sha256"] for x in source["native_implementation"]} ==
                        {x["sha256"] for x in pilot_source["native_implementation"]},
                        "Classification lift uses a different native implementation")
            a0_ref = read(closed_loop)["action_a0"]
            require(prompt["cold_action_A0"] == a0_ref, "Classification condition does not bind its cold A0")
            a0 = read(verify(a0_ref)["path"])
            require(a0["case_id"] == case["case_id"] and a0["action_goal"] == goal_ref
                    and a0["label"] in {"feasible", "infeasible"}
                    and len(a0["repeats"]) == len({v["job_id"] for v in a0["repeats"]}) == 2,
                    "No independently qualified action A0 for this classification anchor")
            for repeat in a0["repeats"]:
                cold_branch = Path(verify(repeat["branch"])["path"]).parent
                cold_restore = read(cold_branch / "classification_prompt_restore.json")
                require(cold_restore["passed"] and cold_restore["source_audit"] == prompt["source_audit"]
                        and cold_restore["anchor_action_step"] == case["anchor_step"]
                        and cold_restore["restored_progress"] == source["progress_state"],
                        "Independent cold branch did not restore the source adapter")
        else:
            pilot_case = case["case_id"]
        witnesses = [x for x in cold_validation["rows"] if x["case_id"] == pilot_case]
        require(len(witnesses) == len({x["job_id"] for x in witnesses}) == 2,
                "Two independent native cold witnesses required")
        if mode == "agent" and resident_dispatch_recovery is None and "cold_action_A0" not in prompt:
            accepted = read(active)
            result = read(verify(accepted["result"])["path"])
            live_restore = read(verify(accepted["live_prompt_restore"])["path"])
            independent = read(verify(accepted["action_score"])["path"])
            require(result["case_id"] == case["case_id"] and result["comparison_eligible"]
                    and result["local_success"] and independent["passed"] and live_restore["passed"]
                    and live_restore["supplied"] == prompt_restore,
                    "Classification production needs a qualified same-anchor pilot")
        for item in [*source["causal_source_inputs"], *source["scene_input_refs"], *source["native_implementation"]]:
            verify(item)
        for item in witnesses:
            require(item["controls"] > 0, "Empty cold classification witness")
            for field in ("scene", "metrics", "native"):
                verify(item[field])
    if resident_dispatch_recovery is not None:
        require(mode == "agent" and resident_queue is not None
                and not any(x is not None for x in (resident_init_recovery, resident_platform_loss,
                        resident_boundary_recovery, resident_anchor_read_recovery)), "Wrong dispatch recovery")
        previous = Path(resident_dispatch_recovery).resolve()
        require(previous.parent == stage.parent.resolve() and previous != stage.resolve(), "Wrong dispatch branch")
        cfg = read(previous / "job_config.json")
        prior = read(previous / "resident_queue_receipt.json")
        failure = previous / "execution/driver_outcome.json"
        outcome_report = read(failure)
        reason = outcome_report["exception"]
        sorting_pose_recovery = None
        branch = outcome_report.get("branch") or {}
        prompt_sink_recovery = False
        pepper_proof = read(case_path).get("historical_pepper_grasp_bindings")
        if prompt_restore and pepper_proof is None:
            previous_runtime = previous / "runtime/replay_classification_prompt_v1.py"
            missing_sink = "assert rm._subtask_event_sink is not None and rm._subtask_start_tick is not None"
            prompt_sink_recovery = (cfg.get("classification_prompt_restore") == prompt_restore
                    and branch.get("exception") == "AssertionError()"
                    and missing_sink in branch.get("traceback", "")
                    and previous_runtime.is_file() and missing_sink in previous_runtime.read_text()
                    and "rm.set_subtask_event_sink(event_sink," in (legacy_dir() / previous_runtime.name).read_text())
            require((branch.get("exception") == repr(AssertionError(
                        "Prompt adapter state requires its own snapshot restoration qualification")) or prompt_sink_recovery)
                    and branch.get("actual_policy_calls") == 0
                    and not (previous / "execution/agent_state.json").exists(),
                    "Original failure was outside classification adapter initialization")

        marker = "assert np.allclose(anchor_capture['target']['pose'],action_goal['source_anchor_pose']"
        if branch.get("exception") == "AssertionError()" and marker in branch.get("traceback", ""):
            from .legacy.replay_pack_release_v1 import SORTING_BASKET_KIND, anchor_pose_equivalent
            import numpy as np

            goal = read(verify(read(closed_loop)["action_goal"])["path"])
            case = read(case_path)
            require(goal["kind"] == SORTING_BASKET_KIND and goal["snapshot_hash"] == case["snapshot_hash"]
                    and not (previous / "execution/agent_state.json").exists()
                    and branch.get("actual_policy_calls") == 0,
                    "Unreviewed sorting anchor failure")
            restore = read(previous / "execution/restore_full_readback.json")
            require(restore["settle_ticks_added"] == 0 and
                    all(x["shape_match"] and x["maximum_abs_error"] <= 1e-6 for x in restore["all_fields"].values()),
                    "Sorting anchor has physical drift")
            snapshot = verify(case["snapshot"])
            manifest = read(snapshot["path"])
            physics = Path(snapshot["path"]).parent / "physics.npz"
            physics_ref = file_ref(physics)
            declared = manifest["files"]["physics.npz"]
            require(declared["sha256"] == physics_ref["sha256"] and declared["bytes"] == physics_ref["bytes"],
                    "Sorting snapshot arrays changed")
            with np.load(physics, allow_pickle=False) as arrays:
                same, sign = anchor_pose_equivalent(arrays[f"object/{goal['sim_name']}/pose"],
                                                    goal["source_anchor_pose"])
            require(same and sign == -1, "Original sorting target did not use the opposite quaternion sign")
            sorting_pose_recovery = dict(snapshot=snapshot, physics=physics_ref, quaternion_sign=sign,
                                         prior_readback=file_ref(previous / "execution/restore_full_readback.json"))
        figurine_table_recovery = False
        if read(case_path)["case_id"] == "native_ds_v14_5oodC_195_place_between_references_S5_C_01_fbe8125_a2_nr3__f003":
            goal = read(verify(read(closed_loop)["action_goal"])["path"])
            marker = "assert native_table_release or (machine is None and legacy_proof is not None)"
            figurine_table_recovery = (
                branch.get("exception") == "AssertionError()"
                and branch.get("actual_policy_calls") == 0
                and marker in branch.get("traceback", "")
                and not (previous / "execution/agent_state.json").exists()
                and goal["case_id"] == read(case_path)["case_id"]
                and goal["native_task"] == "place_between_references"
                and goal["target"] == "figurine"
                and goal["requires_upright"] is True
                and goal["snapshot_hash"] == read(case_path)["snapshot_hash"]
            )
            if figurine_table_recovery:
                restore = read(previous / "execution/restore_full_readback.json")
                require(restore["settle_ticks_added"] == 0 and all(
                    x["shape_match"] and (x["maximum_abs_error"] is None or x["maximum_abs_error"] <= 1e-6)
                    for x in restore["all_fields"].values()), "Figurine anchor has physical drift")
        source_matches = file_ref(case_path)["sha256"] == file_ref(cfg["case"])["sha256"]
        require(pepper_proof is None or not source_matches, "Pepper binding must address a new source gap")
        printed_proof = None
        rim_proof = None
        if not source_matches and read(case_path).get("historical_bowl_rim_bindings"):
            from .legacy.replay_policy_v1 import archived_bowl_rim_bindings

            revised = read(case_path)
            rim_proof = revised.pop("historical_bowl_rim_bindings")
            previous_source = read(cfg["case"])
            require(revised == previous_source, "Bowl rim bindings changed other source fields")
            consumer = previous_source.get("successful_consumer") or previous_source["consumer"]
            messages = read(verify(consumer["request"])["path"])["request"]["messages"]
            recovered = archived_bowl_rim_bindings(dict(revised, historical_bowl_rim_bindings=rim_proof), messages)
            require(reason == repr(ValueError(f"unresolved original Python bindings: {sorted(recovered)!r}")),
                    "Recovered bowl variables differ from the failed bindings")
        elif not source_matches and pepper_proof is not None:
            from .legacy.replay_policy_v1 import archived_pepper_grasp_bindings

            revised = read(case_path)
            require(revised.pop("historical_pepper_grasp_bindings") == pepper_proof and revised == read(cfg["case"])
                    and prompt_restore and cfg.get("classification_prompt_restore") == prompt_restore
                    and read(previous/"execution/agent_state.json")["actions_executed"] == 0,
                    "Pepper recovery changed source or adapter state")
            consumer = revised.get("successful_consumer") or revised["consumer"]
            messages = read(verify(consumer["request"])["path"])["request"]["messages"]
            recovered = archived_pepper_grasp_bindings(dict(revised, historical_pepper_grasp_bindings=pepper_proof),messages)
            require(reason == repr(ValueError(f"unresolved original Python bindings: {sorted(recovered)!r}")),
                    "Recovered pepper variables differ from the failed bindings")
        elif not source_matches:
            from .legacy.replay_policy_v1 import printed_forecast_pose

            revised = read(case_path)
            binding = revised.pop("historical_printed_forecast_pose", None)
            previous_source = read(cfg["case"])
            require(binding is not None and revised == previous_source,
                    "Printed binding changed the original source case")
            consumer = previous_source.get("successful_consumer") or previous_source["consumer"]
            messages = read(verify(consumer["request"])["path"])["request"]["messages"]
            name, _ = printed_forecast_pose(dict(revised, historical_printed_forecast_pose=binding), messages)
            require(reason == repr(ValueError(f"unresolved original Python bindings: {[name]!r}")),
                    "Printed binding does not match the failed variable")
            printed_proof = binding
        colour_mask_repair = None
        for name in ("yellow_c", "blue_c"):
            if reason != repr(ValueError(f"unresolved original Python bindings: {[name]!r}")):
                continue
            cpu = stage / "closed_loop_context_cpu.json"
            context = read(cpu)
            implementation = legacy_dir() / "replay_policy_v1.py"
            require(read(case_path)["case_id"] == prior["case_id"]
                    and "play_stacking_toy" in prior["case_id"]
                    and context["runtime"] == file_ref(implementation)
                    and context["new_simulator_controls"] == 0
                    and name in context["context"]["restored_pure_bindings"]
                    and name not in context["context"]["unresolved_bindings"],
                    "Source colour predicate was not restored")
            definitions = [item for item in context["context"]["restored_colour_masks"] if item["name"] == name]
            require(definitions and definitions[-1]["statement"].startswith(f"{name} = lambda r, g, b:"),
                    "No final archived colour-mask definition")
            colour_mask_repair = dict(cpu=file_ref(cpu), definition=definitions[-1])
        grasp_argument_recovery = None
        grasp_cases = {
            "native_ds_REC1_build_tower_REC4_C_01_20261110_eng1__f005": {"gp", "np"},
            "native_ds_v14_5oodC_176_pack_mixed_objects_into_box_v1_B4_C_01_fbe8125_nr3__f009": {"gpR", "yawR"},
            "native_ds_v14_5oodC_176_pack_mixed_objects_into_box_v1_B4_C_01_fbe8125_nr3__f006": {"gpP", "oPw"},
            "native_ds_v14_6repair_arrange_largest_number_S5_C_01_fbe8125__f016": {"o5b"},
            "native_ds_v14_5oodC_202_stack_bowls_S5_C_01_fbe8125__f002": {"grip2", "yaw2", "u2"},
        }
        grasp_cases.update({
            "native_ds_v14_5b07_114_stack_bowls_ID5_C_01_fbe8125_a2__f001": {"gp"},
            "native_ds_v14_5oodC_147_build_tower_S4_C_01_fbe8125_nr3__f003": {"gp", "gx", "gy", "topz"},
            "native_ds_v14_5oodC_150_cover_blocks_S4_C_01_fbe8125__f001": {"gp"},
            "native_ds_v14_6repair_mirror_pair_layout_B1_C_01_fbe8125__f001": {"gp"},
            "native_ds_v14_5oodC_039_stack_bowls_S1_C_01_fbe8125__f010": {"gp"},
        })
        blue_button_case = "native_ds_v14_7upgrade_press_by_number_ID2_C_01_20261110__f002"
        grasp_cases[blue_button_case] = {"blue_xy", "blue_down"}
        star_grasp_case = "native_ds_v14_5oodC_049_play_stacking_toy_B1_C_01_fbe8125_nr2__f006"
        grasp_cases[star_grasp_case] = {"gpx", "o"}
        push_t_case = "native_ds_REC1_push_T_REC4_C_01_20261110__f007"
        grasp_cases[push_t_case] = {"Cp", "tree"}
        expected_grasp = grasp_cases.get(prior["case_id"])
        if expected_grasp and source_matches:
            from itertools import combinations

            missing = next((list(names) for size in range(1, len(expected_grasp)+1)
                            for names in combinations(sorted(expected_grasp), size)
                            if reason == repr(ValueError(f"unresolved original Python bindings: {list(names)!r}"))), None)
            if missing:
                from .legacy.replay_policy_v1 import (
                    restore_archived_blue_button, restore_archived_grasp_arguments, restore_archived_push_t_pad,
                    restore_archived_star_grasp,
                )

                case = read(case_path)
                consumer = case.get("successful_consumer") or case["consumer"]
                messages = read(verify(consumer["request"])["path"])["request"]["messages"]
                restore = {blue_button_case: restore_archived_blue_button,
                           star_grasp_case: restore_archived_star_grasp,
                           push_t_case: restore_archived_push_t_pad}.get(prior["case_id"], restore_archived_grasp_arguments)
                require(restore(case, messages, {}) == expected_grasp,
                        "Archived grasp does not bind the original plan")
                proof_path = stage / "closed_loop_context_cpu.json"
                cpu = read(proof_path)
                require(cpu["runtime"] == file_ref(legacy_dir() / "replay_policy_v1.py")
                        and cpu["new_simulator_controls"] == 0
                        and expected_grasp <= set(cpu["context"]["restored_pure_bindings"])
                        and not expected_grasp.intersection(cpu["context"]["unresolved_bindings"]),
                        "Archived grasp arguments remain unresolved")
                grasp_argument_recovery = dict(cpu=file_ref(proof_path), failed_bindings=missing,
                                               restored_bindings=sorted(expected_grasp))
        toolbox_move = (
            prior["case_id"] == "native_ds_REC1_store_tools_in_toolbox_REC1_C_01_20261110_eng2__f004"
            and reason == repr(ValueError("unresolved original Python bindings: ['mv']"))
        )
        if toolbox_move:
            cpu = read(stage / "closed_loop_context_cpu.json")
            require(cpu["runtime"] == file_ref(legacy_dir() / "replay_policy_v1.py")
                    and cpu["new_simulator_controls"] == 0
                    and "mv" in cpu["context"]["restored_pure_bindings"]
                    and "mv" not in cpu["context"]["unresolved_bindings"], "Source toolbox helper remains unresolved")
        digit_unprojection = (
            read(case_path)["case_id"] == "native_ds_v14_6repair_arrange_largest_number_S2_C_01_fbe8125_ir1__f014"
            and reason == repr(ValueError("unresolved original Python bindings: ['unproj']"))
        )
        if digit_unprojection:
            context = read(stage / "closed_loop_context_cpu.json")
            require(context["new_simulator_controls"] == 0
                    and context["runtime"] == file_ref(legacy_dir() / "replay_policy_v1.py")
                    and "unproj" in context["context"]["restored_pure_bindings"]
                    and "unproj" not in context["context"]["unresolved_bindings"],
                    "Archived digit unprojection has not been restored")
        push_t_prefix = None
        if (prior["case_id"] == push_t_case and prior["condition"] == "motus"
                and grasp_argument_recovery is not None):
            prior_run = previous / "execution"
            round_two = prior_run / "continuation/round_02"
            outbox = read(round_two / "outbox.json")
            inbox = read(round_two / "inbox.json")
            state = read(verify(outbox["state_after_round"])["path"])
            first = verify(read(previous / "execution_inputs.json")["item"]["response"])
            physics = prior_run / "action_step_release_physics.jsonl"
            from .common import rows

            controls = [sample["control"] for sample in rows(physics)]
            from .transport import validate_response

            validate_response(read(verify(inbox["response"])["path"]))
            verify(inbox["request"])
            require(previous.name == "0002" and grasp_argument_recovery["failed_bindings"] == ["Cp", "tree"]
                    and outbox["next_round"] == 2 and outbox["actions_executed"] == state["actions_executed"] == 41
                    and controls == list(range(1, 42))
                    and state["action_step"]["attempted"] is True and state["action_step"]["terminal"] is None
                    and len(outbox["responses"]) == 1 and verify(outbox["responses"][0]) == first
                    and verify(outbox["protocol"]) == file_ref(previous / "local_closed_loop_protocol.json")
                    and not (prior_run / "continuation/round_03").exists()
                    and not (prior_run / "branch_result.json").exists(),
                    "Motus continuation does not bind the original completed first round")
            push_t_prefix = dict(outbox=file_ref(round_two / "outbox.json"), inbox=file_ref(round_two / "inbox.json"),
                                 physics=file_ref(physics), controls=41)
        require(Path(prior["entry"]).parent == resident_queue / "ready" and
                read(previous / "resident_execution.json")["status"] == "Failed"
                and not (previous / "result.json").exists() and outcome_report["actual_policy_calls"] == 0
                and (sorting_pose_recovery is not None or figurine_table_recovery or prompt_restore
                     or push_t_prefix is not None or read(previous / "execution/agent_state.json")["actions_executed"] == 0)
                and (sorting_pose_recovery is not None or figurine_table_recovery or prompt_restore or printed_proof is not None
                     or rim_proof is not None or pepper_proof is not None or colour_mask_repair is not None or digit_unprojection
                     or grasp_argument_recovery is not None or toolbox_move or reason.startswith("JSONDecodeError(") or
                     reason in {repr(ValueError("unresolved original Python bindings: ['np']")),
                                repr(ValueError("unresolved original Python bindings: ['BR']"))}),
                "No zero-control dispatch compatibility failure")
        require((source_matches or printed_proof is not None or rim_proof is not None or pepper_proof is not None)
                and str(response) == cfg["response"] and str(frames) == cfg["condition_frames"]
                and str(outcome) == cfg["outcome_protocol"]
                and file_ref(closed_loop)["sha256"] == cfg["local_closed_loop_protocol"]["sha256"],
                "Dispatch recovery changed the original inputs")
        if prompt_sink_recovery:
            script = "replay_classification_prompt_v1.py"
        elif sorting_pose_recovery is not None or figurine_table_recovery or (prompt_restore and pepper_proof is None):
            script = "replay_sim_v1.py"
        else:
            script = "replay_closed_loop_v1.py" if reason.startswith("JSONDecodeError(") else "replay_policy_v1.py"
        old = file_ref(previous / "runtime" / script)
        new = file_ref(legacy_dir() / script)
        require(old["sha256"] != new["sha256"] or printed_proof is not None or rim_proof is not None or pepper_proof is not None, "No source dispatch repair")
        dispatch_recovery_proof = dict(previous=file_ref(previous / "resident_execution.json"),
                                       failure=file_ref(failure), old_runtime=old, new_runtime=new, bounded_attempt=1)
        if printed_proof is not None:
            dispatch_recovery_proof["printed_binding"] = printed_proof
        if rim_proof is not None:
            dispatch_recovery_proof["bowl_rim_bindings"] = rim_proof
        if pepper_proof is not None:
            dispatch_recovery_proof["pepper_grasp_bindings"] = pepper_proof
        if colour_mask_repair is not None:
            dispatch_recovery_proof["colour_mask_repair"] = colour_mask_repair
        if sorting_pose_recovery is not None:
            dispatch_recovery_proof["sorting_anchor_pose"] = sorting_pose_recovery
        if grasp_argument_recovery is not None:
            dispatch_recovery_proof["grasp_arguments"] = grasp_argument_recovery
        if push_t_prefix is not None:
            dispatch_recovery_proof["push_t_motus_prefix"] = push_t_prefix
    # Source mounts remain read-only. Only this run receives a writable submount.
    run.resolve().relative_to(Path("./runs/evaluation"))
    lockfile = stage / ".resident-admission.lock" if resident_queue is not None else run.parent / ".submission.lock"
    with lockfile.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        validate_submission_stage(run.parent, stage)
        require(not (stage / "resident_queue_receipt.json").exists(), "Stage already admitted to the resident queue")
        capacity_path = run / "resource_capacity.json"
        capacity_evidence = read(capacity_path) if capacity_path.is_file() else None
        maximum = capacity(run, evidence=capacity_evidence)
        open_jobs = [] if resident_queue is not None else owned_open_jobs(run, maximum)
        campaign = read(run / "campaign.json") if (run / "campaign.json").exists() else None
        require(
            resident_queue is not None or len(open_jobs) < maximum,
            "Owned GPU task limit reached, including queued jobs",
        )
        followup_renewal = None
        if followup_service:
            from .followup_route import resolve

            followup_service, followup_renewal = resolve(run, followup_service)
        runtime = stage / "runtime"
        shutil.copytree(legacy_dir(), runtime, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        prefix = "replay_fullgoal_" + mode if campaign else "decision_replay"
        name = prefix + "_" + str(time.time_ns()) + "_" + file_ref(case_path)["sha256"][:8]
        config = {
            "name": name,
            "case": str(case_path),
            "mode": mode,
            "runtime_limit_s": 2400,
            "pilot_gpu_seconds_cap": 86400 if campaign else 5400,
            "output_dir": str(stage / "execution"),
            "maximum_concurrent_A800_cards": maximum,
            "created_unix": time.time(),
            "prior_pilot_resource_closeout": file_ref(PILOT / "reports/resource_closeout_v1.json"),
            "budget_note": (
                "Campaign initial engineering batch guard 24 A800-hours; historical use retained, not reset."
                if campaign
                else "This run has a separate 1.5 A800-hour engineering allowance; "
                "prior pilot usage is retained, not reset."
            ),
        }
        full_authorization = run / "full_goal_20261112_v1" / "full_evaluation_authorization.json"
        if capacity_evidence is not None:
            full_authorization = Path(capacity_evidence["authorization"]["path"])
        if full_authorization.exists():
            authorization = read(full_authorization)
            require(
                authorization["full_evaluation"] is True
                and (
                    authorization.get("resource_policy") == "all_currently_idle"
                    or authorization.get("maximum_concurrent_A800_cards") == maximum
                )
                and authorization["run_root"] == str(run)
                and authorization["total_gpu_seconds_cap"] is None,
                "Invalid full-evaluation resource authorization",
            )
            config.update(
                pilot_gpu_seconds_cap=None,
                full_evaluation_authorization=file_ref(full_authorization),
                capacity_evidence=capacity_evidence,
                budget_note=(
                    f"User authorized full evaluation on at most {maximum} idle cards without a total card-hour cap; "
                    "retain cumulative accounting and finite per-job timeout. Prior usage is not reset."
                ),
            )
        if continuation:
            config["observation_continuation"] = True
        if closed_loop is not None and closed_loop.exists():
            protocol = read(closed_loop)
            require(
                protocol["execution_protocol"]
                in {
                    "local_closed_loop_v1",
                    "local_closed_loop_v2_five_replies",
                    "local_closed_loop_v3_three_replies",
                    "action_step_v1_two_plus_one",
                },
                "Unreviewed execution protocol",
            )
            require(protocol["case_id"] == read(case_path)["case_id"], "Closed-loop case mismatch")
            require(protocol["outcome_protocol"] == file_ref(outcome), "Closed-loop outcome changed")
            config["local_closed_loop_protocol"] = file_ref(closed_loop)
            config["observation_continuation"] = True
        if resident_cold_protocol is not None:
            protocol = read(resident_cold_protocol)
            require(protocol["execution_protocol"] == "cold_a0_replay_v1", "Unknown resident cold protocol")
            require(protocol["case_id"] == read(case_path)["case_id"], "Cold replay case differs")
            role = protocol["role"]
            require(role in ("A0_cold1", "A0_cold2"), "Wrong cold replay role")
            if stage.name != role:
                recovery = Path(verify(protocol["recovery"])["path"])
                allowed = {role + "_dataset1": f"{role}_platform_recovery_v1.json",
                           role + "_recovery1": "cold_recovery.json",
                           role + "_pod1": f"{role}_platform_stop_recovery_v1.json",
                           role + "_capacity1": f"{role}_platform_capacity_recovery_v1.json",
                           role + "_allocation1": f"{role}_allocation_recovery_v1.json",
                           role + "_allocation2": f"{role}_allocation_recovery_v1.json"}
                require(stage.name in allowed and recovery == stage.parent / allowed[stage.name],
                        "Cold replacement is not source-bound")
                source = read(recovery)
                expected_replacement = source["replacement"]
                if stage.name.endswith("_allocation2"):
                    expected_replacement = read(stage.parent/f"{role}_allocation_isolation_recovery_v1.json")["replacement"]
                require(source["original"] == role and expected_replacement == stage.name,
                        "Cold replacement identity changed")
                if stage.name.endswith("_allocation1") and protocol["case_id"] == "native_ds_REC1_imitate_sorting_sequence_REC5_C_01_20261110__f007":
                    from .campaign_cold import allocation_recovery_child

                    assigned_stage, assigned_proof = allocation_recovery_child(stage.parent, role)
                    require(assigned_stage == stage and assigned_proof == recovery,
                            "REC replacement must bind the distinct allocation")
                for ref in references(source):
                    verify(ref)
            require(protocol["outcome_protocol"] == file_ref(outcome), "Cold replay outcome changed")
            verify(protocol["cold_inputs"])
            require(Path(protocol["cold_inputs"]["path"]).parent == stage.parent, "Cold input belongs elsewhere")
            pour_retry = stage.parent / "pour_source_scope_retry.json"
            if pour_retry.is_file():
                proof = read(pour_retry)
                prior = Path(verify(proof["previous_cold_inputs"])["path"]).parent
                old = read(prior / "cold_inputs.json")
                current = read(verify(protocol["cold_inputs"])["path"])
                require(prior.parent == stage.parent.parent and prior != stage.parent
                        and all(current[k] == v for k, v in old.items() if k not in {"created_unix", "source_case"})
                        and verify(current["source_case"])["sha256"] == verify(old["source_case"])["sha256"]
                        and protocol["case_id"] == proof["case_id"],
                        "Pour cold retry changed a frozen input")
                for index, failure in enumerate(proof["failed_roles"], 1):
                    failed = prior / f"A0_cold{index}"
                    log = failed / "execution/robodojo_eval_client.log"
                    require(verify(failure["terminal"]) == file_ref(failed / "resident_execution.json")
                            and read(failure["terminal"]["path"])["status"] == "Failed"
                            and verify(failure["log"]) == file_ref(log)
                            and not (failed / "execution/branch_result.json").exists()
                            and "Pour restored stabilization is limited to the bound source and execution identities"
                            in log.read_text(errors="replace"), "No scoped Pour initialization failure")
                require(len(proof["failed_roles"]) == 2
                        and read(verify(proof["geometry_qualification"])["path"])["case_id"] == proof["case_id"],
                        "Pour cold retry requires both failed roles and the restored geometry")
                config["pour_cold_scope_recovery"] = file_ref(pour_retry)
            startup_pair = stage.parent / "cold_pair_startup_recovery_v1.json"
            if startup_pair.is_file():
                proof = read(startup_pair)
                prior = Path(verify(proof["previous_cold_inputs"])["path"]).parent
                old = read(prior / "cold_inputs.json")
                current = read(verify(protocol["cold_inputs"])["path"])
                require(prior.parent == stage.parent.parent and prior != stage.parent
                        and proof["case_id"] == protocol["case_id"] == current["case_id"]
                        and all(current[k] == v for k, v in old.items() if k not in {"created_unix", "source_case"})
                        and verify(current["source_case"])["sha256"] == verify(old["source_case"])["sha256"],
                        "Cold startup pair recovery changed a frozen input")
                require(len(proof["roles"]) == 2, "Recovery must prove both unavailable original roles")
                for index, witness in enumerate(proof["roles"], 1):
                    failed = prior / f"A0_cold{index}"
                    terminal = failed / "resident_execution.json"
                    driver = failed / "execution/driver_outcome.json"
                    log = failed / "execution/robodojo_eval_client.log"
                    detail = log.read_text(errors="replace")
                    require(verify(witness["terminal"]) == file_ref(terminal)
                            and verify(witness["driver"]) == file_ref(driver)
                            and verify(witness["log"]) == file_ref(log)
                            and read(terminal)["status"] == "Failed"
                            and read(driver)["actual_policy_calls"] == 0
                            and not (driver.parent / "branch_result.json").exists()
                            and "before its first observation" in read(driver).get("exception", "")
                            and ("Segmentation fault" in detail or
                                 ("cuda_graph.capture_end" in detail and "previous error during capture" in detail)),
                            "No measured pre-observation startup failure")
                config["cold_pair_startup_recovery"] = file_ref(startup_pair)
            # Existing resident workers verify the protocol through this config key.
            config["local_closed_loop_protocol"] = file_ref(resident_cold_protocol)
        if resident_branch_oracle is not None:
            config["resident_branch_oracle"] = resident_branch_oracle
            config["local_closed_loop_protocol"] = resident_branch_oracle
            protocol = oracle
        if resident_geometry_protocol is not None:
            protocol = read(resident_geometry_protocol)
            source = read(case_path)
            require(protocol["execution_protocol"] == "pelican_geometry_probe_v1", "Unknown resident geometry protocol")
            require(protocol["case_id"] == source["case_id"], "Geometry source case differs")
            native = read(verify(protocol["native_input"])["path"])
            require(
                native["case_id"] == source["case_id"]
                and native["snapshot_hash"] == source["snapshot_hash"]
                and native["anchor_step"] == source["anchor_step"]
                and not native["future_gt_used"],
                "Geometry input differs from original anchor",
            )
            require(
                protocol.get("outcome_protocol") == (file_ref(outcome) if outcome else None), "Geometry outcome changed"
            )
            if protocol.get("cloth_prefix_diagnostic"):
                profile = read(outcome)
                frozen = read(verify(protocol["frozen_scope"])["path"])
                selected, = [row for row in frozen["rows"] if row["case_id"] == source["case_id"]]
                require(read(verify(selected["source_case"])["path"])["source_call"] == source
                        and source["task"] == "fold_clothes" and profile["family"] == "cloth_source_prefix_probe_v1"
                        and profile["scope"] == source["case_id"]
                        and protocol.get("cloth_probe_repeat", 1) in (1, 2, 3, 4, 5, 6),
                        "Cloth diagnostic does not bind the original source case")
                prefix = read(verify(profile["source_prefix"])["path"])
                episode = Path(source["directory"]).parents[1]
                require(prefix["case_id"] == source["case_id"] and prefix["snapshot"] == source["snapshot"]
                        and len(prefix["controls"]) == source["anchor_step"]
                        and Path(verify(profile["effective_case"])["path"]) == episode / "effective_case_spec.json",
                        "Cloth diagnostic changes the original initialization or command prefix")
                if protocol.get("cloth_probe_repeat", 1) >= 3:
                    camera = verify(profile["source_anchor_cameras"])
                    require(camera == native["camera_t0"] and native["real_t0_equal_to_archived_t0"],
                            "Cloth camera diagnostic does not bind the original archived anchor image")
                if protocol.get("cloth_probe_repeat") in (5, 6):
                    rec = profile["rec_takeover"]
                    take = read(verify(rec["source_takeover"])["path"])
                    spec = read(verify(profile["effective_case"])["path"])
                    snapshot = read(verify(source["snapshot"])["path"])
                    require(source["case_id"].startswith("native_ds_REC1_fold_clothes_")
                            and rec["source_takeover"] == file_ref(episode / "rec24_takeover.json")
                            and take["passed"] and take["source_identity"] == spec["source_episode_id"]
                            and take["takeover_tick"] == spec["rec24"]["takeover"]["control_ticks"]
                            == snapshot["rec_control_clock"]["replayed_ticks"]
                            and take["control_prefix_sha256"] == spec["rec24"]["hdf5"]["control_sha256"]
                            and verify(rec["recording"])["path"] == spec["rec24"]["hdf5"]["path"],
                            "Cloth REC prefix does not bind the actual recorded takeover")
                    for ref in rec.values():
                        verify(ref)
                if protocol.get("cloth_probe_repeat") == 6:
                    prior = Path(protocol["rec_camera_retry_from"]).resolve()
                    require(prior.parent == stage.resolve().parent and prior != stage.resolve(), "Wrong REC cloth retry")
                    old = read(prior / "resident_geometry_protocol.json")
                    evidence = read(prior / "execution/cloth_rec_prefix_readback.json")
                    client = (prior / "execution/robodojo_eval_client.log").read_text(errors="replace")
                    require(old["cloth_probe_repeat"] == 5 and old["outcome_protocol"] == protocol["outcome_protocol"]
                            and read(prior / "resident_execution.json")["status"] == "Failed"
                            and evidence["recorded_ticks"] == take["takeover_tick"]
                            and "Segmentation fault" in client and not (prior / "execution/branch_result.json").exists(),
                            "REC cloth retry lacks a verified same-input interruption")
                if protocol.get("cloth_probe_repeat") == 4:
                    prior = Path(protocol["cloth_camera_retry_from"]).resolve()
                    require(prior.parent == stage.parent.resolve() and prior != stage.resolve(), "Wrong cloth retry")
                    old = read(prior / "resident_geometry_protocol.json")
                    result = read(prior / "resident_execution.json")
                    failure = read(prior / "execution/driver_outcome.json")
                    client = (prior / "execution/robodojo_eval_client.log").read_text(errors="replace")
                    require(old["cloth_probe_repeat"] == 3
                            and all(old[k] == protocol[k] for k in ("case_id","native_input","frozen_scope"))
                            and read(verify(old["outcome_protocol"])["path"]) == profile
                            and result["status"] == "Failed" and failure["actual_policy_calls"] == 0
                            and "before its first observation" in failure["exception"]
                            and "Segmentation fault" in client and not (prior / "execution/branch_result.json").exists(),
                            "Cloth retry must preserve an original pre-observation startup failure")

            if protocol.get("startup_recovery_from"):
                prior = Path(protocol["startup_recovery_from"]).resolve()
                require(prior.parent == stage.resolve().parent and stage.name == "geometry_probe_startup1"
                        and prior.name == "geometry_probe_001", "Wrong geometry startup retry")
                terminal = prior / "resident_execution.json"
                receipt = read(prior / "resident_queue_receipt.json")
                entry = Path(receipt["entry"])
                claim = resident_queue / "claimed" / entry.stem
                old = read(prior / "resident_geometry_protocol.json")
                require(entry.parent == resident_queue / "ready"
                        and read(entry)["stage"] == str(prior)
                        and read(terminal) == read(claim / "terminal.json")
                        and read(terminal)["status"] == "Failed"
                        and old == {k: v for k, v in protocol.items() if k != "startup_recovery_from"}
                        and file_ref(prior / "source_case.json")["sha256"] == file_ref(case_path)["sha256"],
                        "Original geometry request changed")
                client = prior / "execution/robodojo_eval_client.log"
                if not (prior / "execution").exists():
                    log = claim / "worker.log"
                    output = log.read_text(errors="replace")
                    marker = "ValueError: leased GPU is no longer idle or its UUID/host/index binding changed"
                    verified_preflight = ('"native_task_success_claimed": false' in output
                        or (output.rstrip().endswith(marker) and "session.preflight()" in output
                            and "queue.acquire(request)" in output and read(terminal)["returncode"] == 1))
                    require(marker in output and verified_preflight,
                            "Original geometry allocation did not fail in GPU preflight")
                    proof = dict(worker_log=file_ref(log))
                else:
                    driver = prior / "execution/driver_outcome.json"
                    outcome_failure = read(driver)
                    require("before its first observation" in outcome_failure["exception"]
                            and outcome_failure["actual_policy_calls"] == 0
                            and not (prior / "execution/anchor_geometry.json").exists()
                            and not (prior / "execution/branch_result.json").exists()
                            and any(message in client.read_text(errors="replace") for message in (
                                "Segmentation fault", "CUDA_ERROR_STREAM_CAPTURE_INVALIDATED",
                                "operation failed due to a previous error during capture")),
                            "Original geometry allocation lacks a confirmed startup failure")
                    proof = dict(driver=file_ref(driver), client=file_ref(client))
                config["geometry_startup_recovery"] = dict(prior=file_ref(terminal), **proof, bounded_attempt=1)
            if protocol.get("lease_interruption_from"):
                prior = Path(protocol["lease_interruption_from"]).resolve()
                require(prior.parent == stage.resolve().parent and stage.name == "geometry_probe_002"
                        and prior.name == "geometry_probe_001", "Wrong geometry interruption retry")
                stopped = read(prior / "resident_execution.json")
                old = read(prior / "resident_geometry_protocol.json")
                entry = Path(read(prior / "resident_queue_receipt.json")["entry"])
                worker = stopped["worker"]
                worker_terminal = resident_queue / "workers" / f"{worker}.terminal.json"
                worker_log = resident_queue / "claimed" / entry.stem / "worker.log"
                log = worker_log.read_text(errors="replace")
                terminal = read(worker_terminal)
                require(
                    entry.parent == resident_queue / "ready" and stopped["status"] == "Failed"
                    and stopped["returncode"] == -2 and not (prior / "execution").exists()
                    and terminal["gpu_uuid"] == stopped["gpu_uuid"]
                    and 0 <= terminal["ended_unix"] - stopped["ended_unix"] < 5
                    and "Owned resource runner terminated" in log and "nvidia-smi" in log
                    and old == {k: v for k, v in protocol.items() if k != "lease_interruption_from"}
                    and file_ref(prior / "source_case.json")["sha256"] == file_ref(case_path)["sha256"],
                    "Geometry retry must preserve inputs after the original worker stopped before simulation",
                )
                config["geometry_lease_interruption"] = dict(
                    prior=file_ref(prior / "resident_execution.json"), worker=file_ref(worker_terminal),
                    log=file_ref(worker_log), bounded_attempt=1,
                )
            if protocol.get("source_scope_recovery_from"):
                prior = Path(protocol["source_scope_recovery_from"]).resolve()
                require(prior.parent == stage.resolve().parent and prior != stage.resolve(), "Wrong geometry retry")
                failed = read(prior / "resident_execution.json")
                old = read(prior / "resident_geometry_protocol.json")
                old_log = prior / "execution/robodojo_eval_client.log"
                require(
                    failed["status"] == "Failed"
                    and old["case_id"] == protocol["case_id"]
                    and old["native_input"] == protocol["native_input"]
                    and old["outcome_protocol"] == protocol["outcome_protocol"]
                    and file_ref(prior / "source_case.json")["sha256"] == file_ref(case_path)["sha256"]
                    and "Pour restored stabilization is limited to the bound source and execution identities"
                    in old_log.read_text(errors="replace"),
                    "Original geometry probe did not fail at the Pour source execution binding",
                )
                config["pour_source_recovery_evidence"] = file_ref(old_log)
            config["local_closed_loop_protocol"] = file_ref(resident_geometry_protocol)
        if resident_pelican_protocol is not None:
            protocol = read(resident_pelican_protocol)
            from . import campaign_pelican

            require(
                protocol["execution_protocol"] == "pelican_native_prediction_v1", "Unknown resident native protocol"
            )
            require(protocol["case_id"] == read(case_path)["case_id"], "Pelican primary source case differs")
            manifest = read(verify(protocol["prediction_config"])["path"])
            ids = manifest["case_ids"]
            require(ids[0] == protocol["case_id"] and 1 <= len(ids) == len(set(ids)) <= 2, "Wrong Pelican batch")
            samples = [Path(p) for p in manifest["sample_directories"]]
            require(len(samples) == len(ids), "Missing Pelican batch input")
            for cid, sample in zip(ids, samples, strict=True):
                sample.resolve().relative_to(run.resolve())
                source = read(sample / "provenance.json")
                require(
                    source["case_id"] == cid and not source["actual_future_RGB_or_joint_state_used"],
                    "Pelican sample is not bound to a causal input",
                )
                verify(source["camera_qualification"])
            if protocol.get("branch_forecast_request"):
                request = read(verify(protocol["branch_forecast_request"])["path"])
                parent = Path(request["execution_root"]).parent
                parent_config = read(parent / "job_config.json")
                require(parent_config.get("branch_forecast_condition") == "pelican_sim"
                        and request["geometry_only"] and ids == [request["case_id"]]
                        and samples[0] == Path(protocol["branch_forecast_request"]["path"]).parent / "pelican_sample",
                        "Pelican branch prediction does not bind the waiting simulation")
                config["pelican_branch_forecast"] = protocol["branch_forecast_request"]
            child = campaign_pelican.child(run, ids[0], manifest["name"], sample_directory=samples)
            require(manifest["child"] == child, "Pelican native launcher differs from production builder")
            require(Path(manifest["output"]) == run / "pelican_predictions" / manifest["name"], "Wrong Pelican output")
            if protocol.get("cache_recovery_from"):
                previous = Path(protocol["cache_recovery_from"]).resolve()
                require(
                    previous.parent == stage.resolve().parent and previous != stage.resolve(), "Wrong Pelican retry"
                )
                old_config = read(previous / "native_config.json")
                old_result = read(previous / "resident_execution.json")
                name = read(previous / "job_config.json")["name"]
                driver = run / "resources" / name / "owner/driver.log"
                error = driver.read_text()
                require(
                    old_result["status"] == "Failed" and "Invalid cross-device link" in error and "/triton/" in error,
                    "Original Pelican error was not the Triton cache",
                )
                require(
                    all(old_config[key] == manifest[key] for key in ("case_ids", "sample_directories", "inputs")),
                    "Pelican cache recovery changes native inputs",
                )
                config["pelican_cache_recovery_evidence"] = file_ref(driver)
            if protocol.get("gpu_preflight_recovery_from"):
                prior = Path(protocol["gpu_preflight_recovery_from"]).resolve()
                require(prior.parent == stage.resolve().parent and prior != stage.resolve(), "Wrong GPU preflight retry")
                previous_config = read(prior / "native_config.json")
                stopped = prior / "resident_execution.json"
                receipt = read(prior / "resident_queue_receipt.json")
                worker_log = resident_queue / "claimed" / Path(receipt["entry"]).stem / "worker.log"
                require(read(stopped)["status"] == "Failed" and not (prior / "execution").exists()
                        and "leased GPU is no longer idle or its UUID/host/index binding changed" in worker_log.read_text()
                        and all(previous_config[k] == manifest[k] for k in ("case_ids","sample_directories","inputs")),
                        "Native prediction retry changed inputs or the earlier GPU preflight did not fail")
                config["pelican_gpu_preflight_recovery"] = file_ref(worker_log)
            config["local_closed_loop_protocol"] = file_ref(resident_pelican_protocol)
        route_path = run / "branch_forecast_protocol_v1.json"
        if mode == "agent" and closed_loop and route_path.is_file():
            frozen = read(closed_loop)
            if frozen["execution_protocol"] == "action_step_v1_two_plus_one":
                route = read(route_path)
                scope = read(verify(route["scope"])["path"])
                condition = read(stage / "fresh_config.json")["condition"]
                require(condition in route["later_forecast_by_condition"]
                        and any(row["case_id"] == frozen["case_id"] for row in scope["rows"]),
                        "Branch forecast route is outside the frozen evaluation")
                config["branch_forecast_protocol"] = file_ref(route_path)
                config["branch_forecast_condition"] = condition
                if condition == "ctrl_world":
                    cid=frozen["case_id"]
                    for history_root in ("ctrl_inputs_observed_v5","ctrl_inputs"):
                        receipt=run/history_root/cid/"input.json"
                        if not receipt.is_file():
                            continue
                        history=read(receipt)
                        proof=read(verify(history["history_qualification"])["path"])
                        if (proof["passed"] and not proof["future_after_anchor_used"]
                                and history["case_id"]==cid and history["anchor_step"]==read(case_path)["anchor_step"]):
                            config["branch_forecast_history"]=verify(proof["history"])
                            break
        if history_capture:
            require(mode == "replay" and isinstance(steps, int) and steps > 0, "History needs a finite real prefix")
            config["history_capture"] = True
        if steps is not None:
            require(isinstance(steps, int) and steps > 0, "Invalid explicit branch span")
            config["steps"] = steps
        if response:
            config.update(response=str(response), condition_frames=str(frames))
        if outcome:
            config["outcome_protocol"] = str(outcome)
        if followup_service:
            require(mode == "agent", "Followup forecasts require an actual policy branch")
            config["followup_service"] = file_ref(followup_service)
            if followup_renewal:
                config["followup_service_renewal"] = followup_renewal
        if generation:
            config["generation_config"] = str(generation)
        if resident:
            require(mode == "resident", "Resident manifest requires resident mode")
            config["resident_spec"] = file_ref(resident)
            if resident_queue is not None:
                protocol = read(resident)
                from .legacy.replay_resident_v1 import validate

                validate(protocol)
                require(protocol["schema"] == "pyrualean.action_resident_probe.v1"
                        and protocol["case_id"] == read(case_path)["case_id"]
                        and len(protocol["branches"]) == 2
                        and all(file_ref(row["case"])["sha256"] == file_ref(case_path)["sha256"]
                                for row in protocol["branches"]),
                        "Grouped probe must bind the same case and two frozen action conditions")
                config["local_closed_loop_protocol"] = config["resident_spec"]
        if resident_queue is not None:
            config["resident_queue"] = str(resident_queue)
        if resident_init_recovery is not None:
            config["resident_init_recovery"] = recovery_proof
        if resident_probe_region_recovery is not None:
            config["resident_probe_region_recovery"] = probe_region_proof
        if resident_client_crash_recovery is not None:
            config["resident_client_crash_recovery"] = client_crash_recovery
        if resident_platform_loss is not None:
            config["resident_platform_loss"] = platform_recovery_proof
        if resident_boundary_recovery is not None:
            config["resident_boundary_recovery"] = boundary_recovery_proof
        if resident_anchor_read_recovery is not None:
            config["resident_anchor_read_recovery"] = anchor_recovery_proof
        if resident_followup_renewal_recovery is not None:
            config["resident_followup_renewal_recovery"] = followup_recovery_proof
        if resident_dispatch_recovery is not None:
            config["resident_dispatch_recovery"] = dispatch_recovery_proof
        if resident_memory_guard_recovery is not None:
            config["resident_memory_guard_recovery"] = resident_memory_guard_recovery
        if resident_balance_restart is not None:
            config["resident_balance_restart"] = resident_balance_restart
        if resident_source_import_recovery is not None:
            # First-round import failure invalidates its second-round observation.
            key = ("resident_first_round_import_recovery" if source_import_recovery.get("first_invalid_round") == 1
                   else "resident_source_import_recovery")
            config[key] = source_import_recovery
        if resident_branch_forecast_recovery is not None:
            config["resident_branch_forecast_recovery"] = branch_forecast_recovery
        elif resident_init_recovery is not None and "staging_failure" in recovery_proof and forecast_recovery:
            config["resident_branch_forecast_recovery"] = forecast_recovery
        if prompt_restore:
            config["classification_prompt_restore"] = prompt_restore
            config["classification_prompt_sink_recovery"] = (resident_dispatch_recovery is not None
                                                               and prompt_sink_recovery)
        cp = stage / "job_config.json"
        write(cp, config)
        template_ref = file_ref(PILOT / "platform/native_ds_aihc_decision_pilot_BLANK_010_20261111.job.json")
        template = copy.deepcopy(read(template_ref["path"]))
        template["name"] = name
        template["priority"] = "high"
        template["jobSpec"]["envs"][0]["value"] = name
        template["jobSpec"]["envs"] += [
            {"name": "DECISION_REPLAY_RUN_ROOT", "value": str(run)},
            {"name": "DECISION_REPLAY_MATERIAL_CACHE", "value": str(PILOT / "runtime_libraries/material_cache_v1")},
        ]
        command = [
            "/usr/bin/setpriv",
            "--bounding-set=-all",
            "--no-new-privs",
            "--inh-caps=-all",
            "--ambient-caps=-all",
            "--",
            PYTHON,
            "-u",
            str(runtime / "pilot_resource_v1.py"),
            str(cp),
        ]
        template["jobSpec"]["command"] = shlex.join(command)
        mounts = template["datasources"]
        require(len(mounts) == 4 and mounts[-1]["mountPath"] == str(PILOT), "Unexpected platform mount template")
        mounts[-1]["mountPath"] = str(run)
        mounts[-1]["sourcePath"] = "./storage/" + str(
            run.relative_to("./runs")
        )
        require(all(m["options"]["readOnly"] for m in mounts[:-1]), "A frozen source mount is writable")
        apply_dataset_mounts(template, run, stage)
        jp = stage / "job_spec.json"
        write(jp, template)
        preflight_env = dict(
            os.environ,
            PYTHONDONTWRITEBYTECODE="1",
            DECISION_REPLAY_RUN_ROOT=str(run),
            DECISION_REPLAY_MATERIAL_CACHE=str(PILOT / "runtime_libraries/material_cache_v1"),
        )
        preflight = subprocess.run(
            [
                PYTHON,
                str(runtime / "pilot_resource_v1.py"),
                "--preflight",
                str(cp),
                str(stage / "preflight_request.json"),
            ],
            env=preflight_env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        write(
            stage / "preflight.json",
            {"returncode": preflight.returncode, "stdout": preflight.stdout, "stderr": preflight.stderr},
        )
        require(preflight.returncode == 0, "Production scheduler request preflight failed; no platform job submitted")
        if resident_queue is not None:
            require(
                resident_cold_protocol is not None
                or resident_geometry_protocol is not None
                or resident_pelican_protocol is not None
                or resident_branch_oracle is not None
                or (mode == "resident" and resident is not None)
                or (closed_loop is not None and closed_loop.is_file() and protocol.get("action_goal")),
                "Resident queue requires a frozen replay protocol",
            )
            condition = (
                "pelican_geometry"
                if resident_geometry_protocol is not None
                else (stage.parent.name if resident_cold_protocol is None else stage.name)
            )
            if mode == "resident":
                condition = "grouped_action_probe_" + stage.name
            if resident_pelican_protocol is not None:
                condition = "pelican_prediction"
                if config.get("pelican_branch_forecast"):
                    condition += "_" + manifest["name"]
            if resident_branch_oracle is not None:
                requester = Path(oracle["execution_root"]).parent.name
                occurrence = Path(resident_branch_oracle["path"]).parents[2].name
                condition = f"gt_oracle_{requester}_{occurrence}_{oracle['plan_id'][:16]}"
                if stage.name.endswith("_clock1"):
                    previous = stage.with_name(stage.name.removesuffix("_clock1"))
                    terminal = read(previous / "resident_execution.json")
                    prior = read(previous / "job_config.json")
                    restored = read(previous / "execution/restore_full_readback.json")
                    source_clock = read(oracle["capture"])["clock"]
                    require(terminal["status"] == "Succeeded"
                            and prior["resident_branch_oracle"] == resident_branch_oracle
                            and restored["clock"]["native_client_actions"] == source_clock["native_client_actions"]
                            and any(restored["clock"][key] != source_clock[key]
                                    for key in ("raw_sim_tick", "backend_control_tick")),
                            "GT clock retry requires the same request and a measured clock mismatch")
                    condition += "_clock1"
            task = {
                "stage": str(stage),
                "case_id": protocol["case_id"],
                "condition": condition,
                "mode": mode,
                "config": file_ref(cp),
                "preflight": file_ref(stage / "preflight_request.json"),
                "protocol": config["local_closed_loop_protocol"],
                "priority": template["priority"],
                "run_root": str(run),
            }
            suffix = ""
            if resident_init_recovery is not None:
                suffix = "__lease_preflight1" if ("preflight" in recovery_proof or "preflight_worker_log" in recovery_proof) else "__init_recovery1"
                if "staging_failure" in recovery_proof:
                    suffix = "__layout_callback1"
            if resident_init_recovery is None and mode == "agent" and protocol.get("action_goal") and protocol["case_id"] == "native_ds_v14_5b07_093_arrange_largest_number_ID5_C_01_fbe8125__f008":
                goal = read(verify(protocol["action_goal"])["path"])
                if goal.get("source_pad_alias", {}).get("source_call_id") == "call_00_6c3yy6b6b5kco96uakiccugs":
                    require(goal["pad"] == "mat_3", "Wrong native mat for the archived pad 3 alias")
                    suffix = "__source_pad_alias1"
            if resident_cold_protocol is not None and protocol["case_id"] in {
                "native_ds_REC1_push_T_REC4_C_01_20261110__f007",
                "native_ds_REC1_imitate_sorting_sequence_REC1_C_01_20261110_eng2__f003",
                "native_ds_REC1_imitate_sorting_sequence_REC4_C_01_20261110_eng2__f002",
                "native_ds_REC1_imitate_sorting_sequence_REC4_C_01_20261110_eng2__f006",
                "native_ds_REC1_imitate_sorting_sequence_REC5_C_01_20261110__f007",
            } and stage.parent.name != "0001":
                suffix = f"__prepare{stage.parent.name}"
            if config.get("cold_pair_startup_recovery"):
                suffix = f"__cold_startup_pair{stage.parent.name}"
            if config.get("pour_cold_scope_recovery"):
                suffix = "__pour_cold_scope1"
            if config.get("resident_probe_region_recovery"):
                suffix = "__probe_region1"
            if config.get("resident_client_crash_recovery"):
                suffix = "__client_crash1"
            if config.get("resident_platform_loss"):
                suffix = "__platform_stop1"
            if config.get("resident_memory_guard_recovery"):
                suffix = "__memory_guard1"
            if config.get("resident_balance_restart"):
                suffix = "__official_balance1"
            if resident_source_import_recovery is not None:
                suffix = "__source_import1"
            if resident_branch_forecast_recovery is not None:
                suffix = "__branch_forecast" + str(branch_forecast_recovery["bounded_attempt"])
            if config.get("resident_boundary_recovery"):
                suffix = "__boundary_sample1"
            if config.get("resident_anchor_read_recovery"):
                suffix = "__anchor_read" + str(anchor_recovery_proof["bounded_attempt"])
            if config.get("pelican_cache_recovery_evidence"):
                suffix = "__cache_recovery1"
            if config.get("pelican_gpu_preflight_recovery"):
                suffix = "__gpu_preflight_recovery1"
            if protocol.get("cloth_prefix_diagnostic") and protocol.get("cloth_probe_repeat", 1) > 1:
                suffix = f"__cloth_prefix_repeat{protocol['cloth_probe_repeat']}"
            if config.get("geometry_startup_recovery"):
                suffix = "__geometry_startup1"
            if config.get("geometry_lease_interruption"):
                suffix = "__geometry_lease1"
            if config.get("pour_source_recovery_evidence"):
                suffix = "__source_scope_recovery1"
            if config.get("resident_followup_renewal_recovery"):
                suffix = "__followup_renewal1"
            if config.get("resident_dispatch_recovery"):
                if config["resident_dispatch_recovery"].get("pepper_grasp_bindings"):
                    suffix = "__pepper_grasp1"
                else:
                    suffix = "__classification_prompt1" if prompt_restore else "__dispatch_recovery1"
            if config.get("classification_prompt_sink_recovery"):
                suffix = "__classification_prompt_sink1"
            if prompt_restore and mode == "plan":
                suffix = "__classification_cold2"
            if prompt_restore and mode == "geometry":
                suffix = "__classification_geometry1"
            action_validation = mode == "agent" and protocol.get("action_goal") and (
                read(verify(protocol["action_goal"])["path"])["kind"]
                in {"release_into_native_box", "numbered_button_press_release"}
            )
            if validation:
                suffix = ("__diagnostic_joint200" if validation.get("joint200_extension")
                          else "__diagnostic" if validation["kind"] == "execution_opportunity_v1"
                          else "__paired_view") + str(int(stage.name))
            queue_order = (
                "00_" if resident_pelican_protocol is not None or resident_branch_oracle is not None
                or config.get("pour_source_recovery_evidence")
                or action_validation else ""
            )
            entry = resident_queue / "ready" / f"{queue_order}{protocol['case_id']}__{condition}{suffix}.json"
            write(stage / "resident_queue_receipt.json", {"entry": str(entry), **task})
            write(entry, task)
            return {"status": "resident_queued", **task}
        result = subprocess.run(
            CLI + ["job", "create", "-p", POOL, "-f", str(jp)], capture_output=True, text=True, check=False
        )
        write(
            stage / "submission_attempt.json",
            {
                "returncode": result.returncode,
                "stdout": result.stdout,
                "stderr": result.stderr,
                "template": template_ref,
                "config": file_ref(cp),
                "spec": file_ref(jp),
            },
        )
        require(result.returncode == 0, "AIHC submission failed; preserve this attempt and use a new repeat")
        jobs = set(re.findall(r"\bjob-[a-z0-9]+\b", result.stdout))
        require(len(jobs) == 1, "Cannot determine submitted job identity; inspect submission_attempt before retry")
        record = {
            "job_id": jobs.pop(),
            "name": name,
            "gpus": 1,
            "run_root": str(run),
            "stage": str(stage),
            "config": file_ref(cp),
            "spec": file_ref(jp),
            "created_unix": time.time(),
            "open_jobs_before": open_jobs,
        }
        write(stage / "submission.json", record)
        return record


def collect_status(stage):
    stage = Path(stage)
    record = read(stage / "submission.json")
    status, text = platform_status(record["job_id"])
    write(stage / "platform" / f"{time.time_ns()}.json", {"job_id": record["job_id"], "status": status, "text": text})
    return {"job_id": record["job_id"], "status": status, "terminal": status in TERMINAL}
