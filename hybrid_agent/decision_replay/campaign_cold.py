"""Two independent cold processes, cached Oracle, and pre-response A0 labels."""

import fcntl
import gzip
import json
from pathlib import Path
import pickle
import time

import numpy as np

from . import backend
from .common import file_ref, read, references, require, verify, write


def anchor_clock(call):
    # This is the trusted archived simulator snapshot, not model-produced data.
    with Path(call["snapshot"]["path"]).with_name("logical.pkl").open("rb") as stream:
        logical = pickle.load(stream)
    tick = logical["task"].get("_new7_tick")
    return {"task_tick": int(tick) if tick is not None else None, "native_client_actions": [int(call["anchor_step"])]}


def start(release, case_id, run, repeat=1, dispatch=True, *, classification_outcome=None):
    from .pipeline import make_stage

    case, stage, context = make_stage(release, case_id, run, "prepare", repeat)
    require(case.get("source_integrity", {}).get("source_integrity_passed"), "Source integrity gap")
    require(
        case["qualification"]["frozen_cpu_trace_complete"] and case["consumption"]["qualified"],
        "Incomplete input or consumer binding",
    )
    profile = Path(run) / "protocols" / case_id / "outcome.json"
    require(profile.is_file(), "Freeze a case-specific outcome protocol before cold qualification")
    protocol = read(profile)
    if classification_outcome is not None:
        revised = Path(classification_outcome).resolve()
        require(revised == profile.with_name("outcome_classification_prompt_v1.json").resolve(),
                "Classification revision belongs to a different branch")
        value = read(revised)
        comparable = dict(value)
        require(comparable.pop("prior_classification_outcome") == file_ref(profile),
                "Classification outcome revision changed its original")
        source = verify(comparable.pop("classification_source_audit"))
        alias = comparable.pop("native_classification_alias", None)
        require((protocol["task"] == "classify_objects_by_language" and alias is None)
                or (protocol["task"] == "classify_objects_by_language_V" and alias is not None
                    and any(row.get("source_task_alias") == verify(alias) and row["case_id"] == case_id
                            for row in read(source["path"])["rows"])), "Unqualified classification alias")
        comparable["anchor_native_score_value"] = protocol["anchor_native_score_value"]
        require(comparable == protocol
                and any(x["case_id"] == case_id and x["snapshot"] == case["source_call"]["snapshot"]
                        and x["final_score"] == value["anchor_native_score_value"]
                        for x in read(source["path"])["rows"]),
                "Classification revision changed the original action or source")
        profile, protocol = revised, value
    require(protocol["scope"] == case_id, "Outcome protocol belongs to a different case")
    require(
        protocol["GT_visible_steps"] == case["source_call"]["plan_coverage"]["covered_controls"],
        "Protocol does not cover this exact A0",
    )
    for item in references(case["source_call"]):
        verify(item)
    frozen = {
        "case_id": case_id,
        "run": str(run),
        "created_unix": time.time(),
        "outcome_protocol": file_ref(profile),
        "anchor": anchor_clock(case["source_call"]),
        "controls": protocol["GT_visible_steps"],
        "anchor_abs_tolerance": 1e-6,
        "trajectory_abs_tolerance": 1e-6,
        "independent_processes": True,
        "historical_first_step_fidelity_is_gate": False,
        "new_model_outputs_used_for_admission": False,
        "source_case": file_ref(stage / "source_case.json"),
    }
    write(stage / "cold_inputs.json", frozen)
    if not dispatch:
        return {**context, "status": "cold_inputs_prepared", "stage": str(stage), "jobs": []}
    return {**context, **submit_pending(stage)}


def platform_recovery_child(stage, role):
    """Resolve a versioned replacement for an explicit pre-allocation platform refusal."""
    stage = Path(stage)
    marker = stage / f"{role}_platform_recovery_v1.json"
    if not marker.exists():
        return stage / role
    record = read(marker)
    require(record["original"] == role, "Wrong cold role in platform recovery")
    verify(record["refusal"])
    require(not (stage / role / "submission.json").exists(), "Original cold role got a job")
    require(record["replacement"] == f"{role}_dataset1", "Unrecognized cold recovery identity")
    return stage / record["replacement"]


def prepare_platform_recovery(stage, role):
    """Prepare only an unchanged cold branch rejected before the platform assigned an ID."""
    stage = Path(stage)
    require(role in {"A0_cold1", "A0_cold2"}, "Unknown cold role")
    original = stage / role
    require(not (original / "submission.json").exists(), "Original cold role got a job")
    attempt = original / "submission_attempt.json"
    refusal = read(attempt)
    require(
        refusal["returncode"] != 0
        and "InvalidParam" in refusal["stdout"]
        and "does not allow mounting volume" in refusal["stdout"],
        "Cold attempt has no explicit pre-allocation mount refusal",
    )
    marker = stage / f"{role}_platform_recovery_v1.json"
    record = dict(original=role, replacement=f"{role}_dataset1", refusal=file_ref(attempt))
    if marker.exists():
        require(read(marker) == record, "Cold recovery already has a different input")
    else:
        write(marker, record)
    return platform_recovery_child(stage, role)


def platform_stop_child(stage, role, previous):
    marker = stage / f"{role}_platform_stop_recovery_v1.json"
    if not marker.exists():
        return previous, None, marker
    record = read(marker)
    require(record["original"] == role and record["replacement"] == role + "_pod1"
            and Path(record["platform_loss"]["prior"]) == previous,
            "Cold platform stop recovery changed the previous role")
    verify(record["platform_loss"]["proof"])
    return stage / record["replacement"], record["platform_loss"], marker


def platform_capacity_child(stage, role, previous):
    marker = stage / f"{role}_platform_capacity_recovery_v1.json"
    if not marker.exists():
        return previous, None
    record = read(marker)
    require(record["original"] == role and record["replacement"] == role + "_capacity1"
            and Path(record["previous_stage"]) == previous, "Cold capacity recovery changed the prior role")
    for ref in references(record):
        verify(ref)
    return stage / record["replacement"], marker


def prepare_platform_capacity_recovery(stage, role):
    """Replace a terminal cold allocation that rejected its old capacity evidence before simulator startup."""
    stage = Path(stage)
    require(role in {"A0_cold1", "A0_cold2"}, "Unknown cold role")
    child = platform_recovery_child(stage, role)
    run = Path(read(stage / "cold_inputs.json")["run"])
    require((child / "submission.json").is_file() and not (child / "execution").exists(),
            "Original role did not fail before its simulator started")
    status = backend.collect_status(child)
    require(status["status"] == "Failed", "Original AIHC job is not terminal failed")
    config_path = child / "job_config.json"
    config = read(config_path)
    owner = run / "resources" / config["name"] / "owner"
    failure = owner / "primary_failure_before_cleanup.json"
    require("assert maximum==evidence['effective_maximum_concurrent_A800_cards']==obs['effective_capacity']"
            in read(failure)["error"] and not (owner / "child.json").exists(), "No exact pre-simulator capacity failure")
    require(config["mode"] == "plan" and Path(config["case"]) == stage / "source_case.json"
            and file_ref(config["outcome_protocol"]) == read(stage / "cold_inputs.json")["outcome_protocol"],
            "Cold capacity recovery changed source inputs")
    marker = stage / f"{role}_platform_capacity_recovery_v1.json"
    value = dict(original=role, replacement=role + "_capacity1", previous_stage=str(child),
                 original_allocation=file_ref(child / "submission.json"), previous_config=file_ref(config_path),
                 failure=file_ref(failure), bounded_attempt=1)
    if not marker.exists():
        write(marker, value)
    require(read(marker) == value, "Cold capacity recovery proof differs")


def allocation_recovery_child(stage, role):
    """Resolve a single replacement after both successful roles landed on one allocation."""
    marker = stage / f"{role}_allocation_recovery_v1.json"
    if not marker.exists():
        return None, None
    proof = read(marker)
    rec_box = read(stage / "cold_inputs.json")["case_id"] == "native_ds_REC1_imitate_sorting_sequence_REC5_C_01_20261110__f007"
    previous_name = role if rec_box else role + "_recovery1"
    require(role == "A0_cold2" and proof["original"] == role and proof["replacement"] == role + "_allocation1"
            and proof["previous"] == previous_name, "Unknown cold allocation recovery")
    first, previous = stage / "A0_cold1", stage / proof["previous"]
    terminal1, terminal2 = [read(verify(proof[k])["path"]) for k in ("first_terminal", "previous_terminal")]
    require(proof["first_terminal"] == file_ref(first / "resident_execution.json")
            and proof["previous_terminal"] == file_ref(previous / "resident_execution.json")
            and terminal1["status"] == terminal2["status"] == "Succeeded"
            and terminal1["allocation_job_id"] == terminal2["allocation_job_id"]
            and proof["cold_inputs"] == file_ref(stage / "cold_inputs.json"),
            "Cold allocation separation requires two completed roles on the same allocation")
    first_config, prior_config = [read(p / "job_config.json") for p in (first, previous)]
    if rec_box:
        inputs = read(stage / "cold_inputs.json")
        for child, config in ((first, first_config), (previous, prior_config)):
            require(config["mode"] == "plan" and config["case"] == str(stage / "source_case.json")
                    and not config.get("classification_prompt_restore")
                    and file_ref(config["outcome_protocol"]) == inputs["outcome_protocol"]
                    and read(child / "execution/branch_result.json")["status"] == "completed"
                    and read(child / "execution/rec_sorting_replay_identity.json")["native_prefix_rechecked"],
                    "REC cold allocation replacement changes a source binding")
    else:
        require(first_config["classification_prompt_restore"] == prior_config["classification_prompt_restore"] ==
                verify(proof["prompt_restore"]), "Cold allocation recovery changed prompt state")
    assigned = read(verify(proof["assigned_allocation"])["path"])
    require(assigned["job_id"] != terminal1["allocation_job_id"] and assigned["gpus"] == 1
            and Path(proof["assigned_allocation"]["path"]).parent.parent ==
            Path(read(stage / "cold_inputs.json")["run"]) / "gpu_jobs", "Cold allocation recovery must use a distinct existing owner")
    first_replacement = stage / proof["replacement"]
    isolation_marker = stage / f"{role}_allocation_isolation_recovery_v1.json"
    if isolation_marker.is_file():
        isolation = read(isolation_marker)
        failed = read(verify(isolation["terminal"])["path"])
        log = Path(verify(isolation["log"])["path"])
        require(isolation["original"] == role and isolation["replacement"] == role+"_allocation2"
                and isolation["prior"] == file_ref(marker)
                and isolation["terminal"] == file_ref(first_replacement/"resident_execution.json")
                and failed["status"] == "Failed" and failed["allocation_job_id"] == assigned["job_id"]
                and not (first_replacement/"execution").exists()
                and "Pilot requires capability-free isolated platform process" in log.read_text(),
                "Allocation isolation retry does not bind the pre-execution fault")
        return stage/isolation["replacement"], marker
    return first_replacement, marker


def submit_pending(stage, max_new=2, *, resident_queue=None, classification_prompt_restore=None):
    """Submit only missing cold processes, retaining a completed partial dispatch."""
    stage = Path(stage)
    require(isinstance(max_new, int) and 0 <= max_new <= 2, "Invalid cold dispatch allowance")
    inputs = read(stage / "cold_inputs.json")
    verify(inputs["outcome_protocol"])
    verify(inputs["source_case"])
    jobs, new_jobs = [], []
    with (stage / ".cold_submission.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for index in (1, 2):
            role = f"A0_cold{index}"
            child = platform_recovery_child(stage, role)
            recovery_proof = stage / f"{role}_platform_recovery_v1.json"
            init_recovery = stage / "cold_recovery.json"
            if resident_queue is not None and init_recovery.exists() and read(init_recovery)["original"] == role:
                require(child.name == role, "Conflicting cold branch recoveries")
                require(read(init_recovery)["replacement"] == role + "_recovery1", "Wrong cold recovery identity")
                child = stage / read(init_recovery)["replacement"]
                recovery_proof = init_recovery
            child, platform_loss, stop_marker = platform_stop_child(stage, role, child)
            if platform_loss is not None:
                require(resident_queue is not None, "Platform stop retry must use a resident allocation")
                recovery_proof = stop_marker
            child, capacity_marker = platform_capacity_child(stage, role, child)
            if capacity_marker is not None:
                require(resident_queue is not None and platform_loss is None, "Use a scoped capacity replacement")
                recovery_proof = capacity_marker
            if (child / "submission.json").exists():
                jobs.append(read(child / "submission.json"))
                continue
            if (child / "resident_queue_receipt.json").exists():
                require(resident_queue is not None, "Cold role already uses a resident allocation")
                jobs.append(read(child / "resident_queue_receipt.json"))
                continue
            if len(new_jobs) >= max_new:
                continue
            require(
                not any((child / name).exists() for name in ("runtime", "submission_attempt.json", "execution")),
                "Unresolved cold submission attempt; inspect before resubmitting",
            )
            child.mkdir(exist_ok=True)
            role_protocol = None
            if resident_queue is not None:
                role_protocol = child / "resident_cold_protocol.json"
                if not role_protocol.exists():
                    write(
                        role_protocol,
                        dict(
                            execution_protocol="cold_a0_replay_v1",
                            case_id=inputs["case_id"],
                            role=role,
                            cold_inputs=file_ref(stage / "cold_inputs.json"),
                            outcome_protocol=inputs["outcome_protocol"],
                            **({"recovery": file_ref(recovery_proof)} if child.name != role else {}),
                        ),
                    )
            job = backend.submit(
                inputs["run"],
                child,
                stage / "source_case.json",
                "plan",
                outcome=inputs["outcome_protocol"]["path"],
                resident_queue=resident_queue,
                resident_cold_protocol=role_protocol,
                resident_platform_loss=platform_loss,
                classification_prompt_restore=classification_prompt_restore,
            )
            jobs.append(job)
            new_jobs.append(job)
    return {
        "status": "cold_qualification_submitted" if len(jobs) == 2 else "cold_partially_submitted",
        "jobs": jobs,
        "newly_submitted": new_jobs,
    }


def available_controls(results, planned):
    counts = {r["actions_executed"] for r in results}
    require(len(counts) == 1, "Cold native termination time differs")
    actual = counts.pop()
    if actual == planned:
        return actual, None
    require(0 < actual < planned, "Invalid A0 control span")
    kinds = []
    for result in results:
        report = result["native_after"]["native_rule_report"]
        require(result["status"] == "completed" and result["episode_end"], "Incomplete nonterminal A0")
        require(
            report["success"] or report["irreversible_failure"] is not None,
            "Budget/truncation is not native task termination",
        )
        kinds.append("success" if report["success"] else "irreversible_failure")
    require(len(set(kinds)) == 1, "Native terminal outcome differs")
    return actual, kinds[0]


def validate_branch(branch, inputs):
    result = read(branch / "branch_result.json")
    n = inputs["controls"]
    require(
        result["status"] == "completed" and result["mode"] == "plan" and result["actions_executed"] == n,
        "Incomplete A0 control span",
    )
    restore = read(branch / "restore_full_readback.json")
    require(
        not restore.get("unresolved_capture_failures", restore["capture_failures"])
        and restore["settle_ticks_added"] == 0,
        "Incomplete anchor recovery",
    )
    require(
        restore["native_before"]["task_tick"] == inputs["anchor"]["task_tick"]
        and restore["clock"]["native_client_actions"] == inputs["anchor"]["native_client_actions"],
        "Anchor clock mismatch",
    )
    require(
        all(
            v["shape_match"]
            and v["maximum_abs_error"] is not None
            and v["maximum_abs_error"] <= inputs["anchor_abs_tolerance"]
            for v in restore["all_fields"].values()
        ),
        "Anchor readback drift",
    )
    require(read(branch / "render_t0_invariance.json")["changed_keys"] == [], "Render changed physics")
    clocks = read(branch / "branch_frame_clocks.json")
    require(
        len(clocks) == n + 1
        and np.all(np.diff([x["native_client_actions"][0] for x in clocks]) == 1)
        and np.all(np.diff([x["raw_sim_tick"] for x in clocks]) == 10),
        "Discontinuous clock",
    )
    with np.load(branch / "branch_frames.npz", allow_pickle=False) as frames:
        require(
            set(frames.files) == {"cam_head", "cam_left_wrist", "cam_right_wrist"}
            and all(len(frames[k]) == n + 1 for k in frames.files),
            "Incomplete true GT cameras",
        )


def panel_destination(stage):
    """Keep interrupted renderer outputs and resume in a new bounded identity."""
    stage = Path(stage)
    candidates = [stage / "panels"] + [stage / f"panels_recovery{i:03d}" for i in (1, 2)]
    for index, target in enumerate(candidates):
        if (target / "panel_provenance.json").exists():
            return target
        if target.exists():
            continue
        if index:
            evidence = [file_ref(p) for old in candidates[:index] for p in sorted(old.rglob("*")) if p.is_file()]
            record = {
                "reason": "Interrupted presentation adapter; preserve partial outputs and reuse qualified cold physics",
                "partial_outputs": evidence,
                "replacement": str(target),
                "new_GPU_jobs": 0,
                "new_model_requests": 0,
            }
            marker = stage / f"panel_recovery{index:03d}.json"
            if marker.exists():
                require(read(marker) == record, "Partial panel evidence changed")
            else:
                write(marker, record)
        return target
    raise ValueError("Panel presentation recovery limit reached; preserve all attempts")


def assess_A0(protocol, score, request):
    """Keep pure waiting and truncated evidence out of the failed-plan denominator."""
    if score["local_success"]:
        return dict(label="feasible", basis="frozen_local_goal_achieved")
    native = score.get("native_report", {})
    if native.get("irreversible_failure") is not None:
        return dict(label="infeasible", basis="native_irreversible_failure")
    if protocol.get("family") == "legacy_native_progress_v1":
        calls = request["calls"]
        if not calls or all(c["method"] in {"hold_last_target", "wait", "sleep"} for c in calls):
            return dict(label="undetermined", basis="pure_wait_or_information_only_without_native_progress")
    label = protocol.get("A0_outcome_if_no_progress", "infeasible")
    return dict(
        label=label,
        basis="partial_candidate_no_progress"
        if label == "undetermined"
        else "complete_candidate_no_frozen_local_progress",
    )


def cold_branch_status(child, run):
    if not (child / "resident_queue_receipt.json").exists():
        return backend.collect_status(child)
    require(not (child / "submission.json").exists(), "Cold branch owns an additional allocation")
    receipt = read(child / "resident_queue_receipt.json")
    require(receipt["mode"] == "plan" and Path(receipt["stage"]) == child, "Wrong cold receipt")
    terminal = child / "resident_execution.json"
    if not terminal.exists():
        return dict(terminal=False, status="resident_pending")
    observed = read(terminal)
    allocation_path = Path(observed["allocation_receipt"]).resolve()
    allocation_path.relative_to(Path(run).resolve() / "gpu_jobs")
    allocation = read(allocation_path)
    require(
        allocation["job_id"] == observed["allocation_job_id"] and allocation["gpus"] == 1, "Wrong physical allocation"
    )
    if observed["status"] == "Succeeded":
        name = read(child / "job_config.json")["name"]
        actual = read(Path(run) / "resources" / name / "platform_binding.json")
        require(
            actual["platform_job_id"] == observed["allocation_job_id"]
            and actual["uuid"] == observed["gpu_uuid"]
            and actual["resident_allocation_name"] == allocation["name"],
            "Cold branch used another GPU",
        )
    return dict(terminal=True, status=observed["status"], job_id=allocation["job_id"])


def collect(stage, *, panel_recovery=None, measured_action_goal=None):
    from .pipeline import score

    stage = Path(stage)
    if (stage / "prepared.json").exists():
        return read(stage / "prepared.json")
    inputs = read(stage / "cold_inputs.json")
    verify(inputs["outcome_protocol"])
    selections = ["A0_cold1", "A0_cold2"]
    recovery_path = stage / "cold_recovery.json"
    if recovery_path.exists():
        recovery = read(recovery_path)
        for ref in references(recovery):
            verify(ref)
        require(recovery["original"] in selections, "Unknown cold recovery role")
        selections[selections.index(recovery["original"])] = recovery["replacement"]
    children = [
        platform_capacity_child(stage, role,
            platform_stop_child(stage, role, platform_recovery_child(stage, selected))[0])[0]
        for role, selected in zip(("A0_cold1", "A0_cold2"), selections, strict=True)
    ]
    replacement, allocation_marker = allocation_recovery_child(stage, "A0_cold2")
    if replacement is not None:
        require(children[1].name == read(allocation_marker)["previous"], "Allocation repair does not bind prior role")
        children[1] = replacement
    statuses = [cold_branch_status(p, inputs["run"]) for p in children]
    if not all(s["terminal"] for s in statuses):
        return {"status": "cold_qualification_running", "jobs": statuses}
    require(all(s["status"] == "Succeeded" for s in statuses), "Cold branch failed; preserve and diagnose")
    job_ids = [
        status["job_id"]
        if (child / "resident_queue_receipt.json").exists()
        else read(child / "submission.json")["job_id"]
        for child, status in zip(children, statuses, strict=True)
    ]
    require(len(set(job_ids)) == 2, "Cold branches must use distinct platform processes")
    if allocation_marker is not None:
        require(job_ids[1] == read(verify(read(allocation_marker)["assigned_allocation"])["path"])["job_id"],
                "Replacement did not run on its assigned allocation")
    branches = [p / "execution" for p in children]
    available, terminal_kind = available_controls(
        [read(p / "branch_result.json") for p in branches], inputs["controls"]
    )
    effective = dict(inputs, controls=available)
    for branch in branches:
        validate_branch(branch, effective)
    with (
        np.load(branches[0] / "branch_physics.npz", allow_pickle=False) as a,
        np.load(branches[1] / "branch_physics.npz", allow_pickle=False) as b,
    ):
        require(set(a.files) == set(b.files), "Cold physics fields differ")
        diffs = {}
        for key in a.files:
            require(a[key].shape == b[key].shape, "Cold physics shapes differ")
            diffs[key] = float(np.max(np.abs(a[key] - b[key])))
    # Save the diagnostic before failing qualification; do not select by outcome.
    if not (stage / "cold_repeat_diagnostics.json").exists():
        write(
            stage / "cold_repeat_diagnostics.json",
            {"maximum_abs_errors": diffs, "tolerance": inputs["trajectory_abs_tolerance"]},
        )
    protocol = read(inputs["outcome_protocol"]["path"])
    action_goal = None
    if protocol.get("action_goal"):
        action_goal = read(verify(protocol["action_goal"])["path"])
        require(action_goal["case_id"] == inputs["case_id"], "Action case mismatch")
        require(
            action_goal["kind"] in {"grasp_and_lift", "button_press_release", "close_laptop_lid"}
            or (action_goal["kind"] == "release_onto_tower_support" and "table_site" in action_goal
                and action_goal.get("native_task") in {"mirror_pair_layout", "place_between_references"}
                and action_goal["native_task"] == read(stage / "source_case.json")["task"]),
            "Unsupported cold action scorer",
        )
    native_table_goal = action_goal if action_goal and action_goal["kind"] == "release_onto_tower_support" else None
    if native_table_goal is not None:
        require(native_table_goal["snapshot_hash"] == read(stage / "source_case.json")["snapshot_hash"],
                "Native table release anchor differs")
    if measured_action_goal is not None:
        goal = read(verify(measured_action_goal)["path"])
        require(action_goal is None and protocol["family"] == "legacy_native_progress_v1"
                and goal["kind"] in {"release_into_classification_basket", "release_into_native_box", "grasp_and_lift"}
                and goal["case_id"] == inputs["case_id"],
                "Wrong independent action scorer for these cold controls")
        if goal["kind"] == "release_into_native_box":
            require(protocol["task"] == "pack_mixed_objects_into_box_v1"
                    and goal["snapshot_hash"] == read(stage / "source_case.json")["snapshot_hash"],
                    "Box release needs the frozen packing anchor")
        if goal["kind"] == "grasp_and_lift":
            require((protocol["task"] == "classify_objects_by_language" or protocol.get("native_classification_alias"))
                    and goal["legacy_contact"]
                    and all((branch / "classification_prompt_restore.json").is_file() for branch in branches),
                    "Classification lift requires both native adapter readbacks")
        from .legacy.replay_legacy_state_v1 import verify_score
    else:
        goal = None
    water_goal = action_goal if action_goal and action_goal.get("water_cup") else None
    require(
        water_goal is not None or all(v <= inputs["trajectory_abs_tolerance"] for v in diffs.values()),
        "Cold A0 trajectory drift; inspect retained repeat diagnostics",
    )
    scores, score_refs = [], []
    for i, branch in enumerate(branches, 1):
        suffix = {"release_into_classification_basket": "_basket_scope",
                  "release_into_native_box": "_box_scope", "grasp_and_lift": "_lift_scope"}
        out = stage / f"A0_cold{i}{suffix[goal['kind']] if goal else ''}_score.json"
        if out.exists():
            value = read(out)
        elif goal:
            value = verify_score(stage / "source_case.json", branch, inputs["outcome_protocol"]["path"], out,
                                 measured_action_goal=goal)
        else:
            value = score(stage / "source_case.json", branch, inputs["outcome_protocol"]["path"], out)
        require(value["passed"] and value["report_exact_match"], "Independent scoring failed")
        require(
            action_goal is not None or isinstance(value["local_success"], bool),
            "Task has no measurable frozen local criterion",
        )
        scores.append(value)
        score_refs.append(file_ref(out))
    if water_goal is None:
        require(scores[0]["local_success"] == scores[1]["local_success"], "A0 outcome drift")
    action_repeat = None
    if action_goal is not None:
        from .legacy.replay_action_step_v1 import FRAMES_PER_CONTROL, first_action_success

        measured = []
        for score_value, branch in zip(scores, branches):
            trace = verify(score_value["branch_evidence"])
            with gzip.open(trace["path"], "rt") as stream:
                frames = [json.loads(line) for line in stream]
            require(
                len(frames) == available * FRAMES_PER_CONTROL and all(x["raw"]["valid"] for x in frames),
                "Incomplete action physics trace",
            )
            if native_table_goal is None:
                success = first_action_success(action_goal, frames)
                repeat = dict(readback=success, success=success is not None, physics=trace)
            else:
                from .legacy.replay_pack_release_v1 import cold_readback

                metrics, = (branch / "Metrics").glob("*.states.jsonl")
                physics = branch / "branch_physics.npz"
                terminal, attempted = cold_readback(native_table_goal, metrics, physics, available)
                repeat = dict(readback=terminal, success=bool(terminal and terminal["success"]),
                              attempted=attempted, physics=file_ref(physics), metrics=file_ref(metrics))
            if water_goal is not None:
                t0_path = branch / "restored_particle_t0_readback.json"
                t0 = read(t0_path)
                require(
                    t0["native_liquid_readback"]["total_count"] == water_goal["water_cup"]["expected_particle_count"],
                    "Water particle population changed at the anchor",
                )
                repeat["anchor_liquid"] = file_ref(t0_path)
            measured.append(repeat)
        require(measured[0]["success"] == measured[1]["success"], "Action outcome differs between cold repeats")
        action_repeat = dict(
            goal=protocol["action_goal"],
            independent_repeats=measured,
            exact_anchor_per_repeat=True,
            GT_source_repeat=1,
            A0_label="feasible" if measured[0]["success"] else "infeasible",
            post_action_trajectory_repeat_exact=all(v == 0 for v in diffs.values()),
        )
        if water_goal is not None:
            action_repeat["native_end_of_plan_success_diagnostic"] = [x["local_success"] for x in scores]
    if panel_recovery is None:
        panels = panel_destination(stage)
    else:
        panels = Path(panel_recovery)
        require(
            panels.parent.resolve() == stage.resolve() and panels.name.startswith("panels_engineering_"),
            "Explicit repaired panels must stay in the same preparation identity",
        )
        require(not panels.exists(), "Explicit panel recovery already attempted")
        write(
            stage / (panels.name + ".json"),
            dict(
                source_case=file_ref(stage / "source_case.json"),
                independent_scores=score_refs,
                adapter=file_ref(backend.legacy_dir() / "replay_panels_v1.py"),
                zoom_helper=file_ref(backend.legacy_dir() / "replay_zoom_v1.py"),
                replacement=str(panels),
                prior_outputs_preserved=True,
                new_GPU_jobs=0,
                new_model_requests=0,
            ),
        )
    if not (panels / "panel_provenance.json").exists():
        backend.cpu_script(
            "replay_panels_v1.py",
            ["--case", stage / "source_case.json", "--gt", branches[0], "--out", panels]
            + (["--terminal-controls", str(available)] if terminal_kind else []),
            stage / "panels_adapter.json",
        )
    request_ref = read(stage / "source_case.json")["files"]["request.json"]
    verify(request_ref)
    assessment = assess_A0(protocol, scores[0], read(request_ref["path"]))
    if action_repeat is not None:
        assessment = dict(label=action_repeat["A0_label"], basis="independent_measured_action_verdicts_agree")
    qualification = {
        "passed": True,
        **inputs,
        "physics_repeat_errors": diffs,
        "executed_A0_controls": available,
        "native_terminal_kind": terminal_kind,
        "A0_label": assessment["label"],
        "A0_assessment": dict(assessment, source_request=request_ref),
        "A0_label_frozen": True,
        "GT_verified": True,
        "independent_scores": score_refs,
    }
    if goal is not None:
        qualification["independent_action_goal"] = measured_action_goal
        qualification["native_numeric_conversion"] = "diagnostic; frozen single-object action scored independently"
    if action_repeat is not None:
        evidence_key = "water_action_repeat_evidence" if water_goal is not None else "action_repeat_evidence"
        qualification[evidence_key] = action_repeat
    if not (stage / "cold_qualification.json").exists():
        write(stage / "cold_qualification.json", qualification)
    result = {
        **read(stage / "context.json"),
        "status": "qualified",
        "passed": True,
        "gaps": [],
        "A0_label": qualification["A0_label"],
        "A0_label_frozen": True,
        "GT_verified": True,
        "qualification": file_ref(stage / "cold_qualification.json"),
        "outcome_protocol": inputs["outcome_protocol"],
        "anchor_clock": inputs["anchor"],
        "A0_independent_scores": score_refs,
        "A0_trajectory_repeat_exact": all(v == 0 for v in diffs.values()),
        "GT_frames": file_ref(branches[0] / "branch_frames.npz"),
        "panels": str(panels),
        "panels_provenance": file_ref(panels / "panel_provenance.json"),
        "new_model_requests": 0,
        "new_gpu_jobs": sum((p / "submission.json").exists() for p in children),
        "cold_processes": 2,
        "resident_allocation_job_ids": [
            status["job_id"]
            for child, status in zip(children, statuses, strict=True)
            if (child / "resident_queue_receipt.json").exists()
        ],
        "scope": "two independent cold processes, actual A0/Oracle and native scoring",
    }
    if terminal_kind:
        result["GT_available_steps"] = available
        result["native_terminal_kind"] = terminal_kind
        result["visibility_protocol"] = file_ref(panels / "gt/delivery_protocol.json")
    write(stage / "prepared.json", result)
    return result


def recover_initialization(stage, original, *, resident_queue=None, classification_prompt_restore=None):
    """Retry a proven pre-observation native initialization failure once."""
    stage = Path(stage)
    require(original in ("A0_cold1", "A0_cold2"), "Unknown branch")
    child = stage / original
    inputs = read(stage / "cold_inputs.json")
    status = cold_branch_status(child, inputs["run"])
    require(status["status"] == "Failed", "Original job must be terminal before recovery")
    require(not (child / "execution/branch_result.json").exists(), "Do not replace an actual measured branch")
    driver = read(child / "execution/driver_outcome.json")
    require("before its first observation" in driver.get("exception", ""), "Failure is not initialization")
    log = child / "execution/robodojo_eval_client.log"
    detail = log.read_text()
    segv = "Segmentation fault" in detail
    graph_capture = "cuda_graph.capture_end" in detail and "previous error during capture" in detail
    require(segv or (resident_queue is not None and graph_capture), "No qualified native startup failure")
    config = read(child / "job_config.json")
    require(
        config["mode"] == "plan"
        and config["case"] == str(stage / "source_case.json")
        and file_ref(config["outcome_protocol"]) == inputs["outcome_protocol"],
        "Recovery semantics differ",
    )
    replacement = original + "_recovery1"
    dest = stage / replacement
    dest.mkdir(exist_ok=True)
    record = {
        "original": original,
        "replacement": replacement,
        "reason": (
            "native SIGSEGV before first observation; sibling same-config process executed A0"
            if segv else "native CUDA graph capture failure before first observation; same inputs on an isolated resident"
        ),
        **({"cuda_graph_failure_log": file_ref(log)} if not segv else {}),
        "bounded_retries": 1,
        "original_driver_failure": file_ref(child / "execution/driver_outcome.json"),
        "original_config": file_ref(child / "job_config.json"),
        "scientific_input_and_outcome_unchanged": True,
        "selection_before_new_outcome": True,
    }
    recovery = stage / "cold_recovery.json"
    if recovery.exists():
        require(read(recovery) == record, "Initialization recovery already consumed by another role")
        if (dest / "submission.json").exists():
            return read(dest / "submission.json")
        if resident_queue is not None and (dest / "resident_queue_receipt.json").exists():
            return read(dest / "resident_queue_receipt.json")
        require(
            not any((dest / name).exists() for name in ("runtime", "submission_attempt.json", "execution")),
            "Ambiguous recovery attempt; preserve identity for diagnosis",
        )
    else:
        write(recovery, record)
    if resident_queue is not None:
        result = submit_pending(stage, resident_queue=resident_queue,
                                classification_prompt_restore=classification_prompt_restore)
        return next(job for job in result["jobs"] if Path(job["stage"]) == dest)
    return backend.submit(
        inputs["run"], dest, stage / "source_case.json", "plan", outcome=inputs["outcome_protocol"]["path"]
    )
