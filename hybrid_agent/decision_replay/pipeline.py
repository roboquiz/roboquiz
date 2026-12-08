"""Stage evidence and real execution are distinct from catalogue membership."""

import copy
import gzip
import json
from pathlib import Path
import time
import zlib

from . import backend, comparison_trials
from .binding import positions, prepare_request, wire, wire_sha
from .common import (
    code_identity,
    digest,
    file_ref,
    freeze_code_identity,
    load_case,
    object_sha,
    read,
    references,
    require,
    rows,
    safe_id,
    verify,
    write,
)
from .control_accounting import read_result as read_execution_result

BUTTON = "native_ds_v14_5b07_089_set_button_colors_ID4_C_01_fbe8125__f001"
ADAPTERS = {
    "blank": {"panels": True, "native_generation": "not_applicable"},
    "gt": {"panels": True, "native_generation": "real_simulator_A0"},
    "archived": {"panels": True, "native_generation": "source_archive_AA_control"},
    "lingbot_va": {
        "panels": True,
        "native_generation": "accepted_pilot_adapter",
        "camera_contract": "three_cameras",
        "action_contract": "EE20",
    },
    "motus": {
        "panels": True,
        "native_generation": "accepted_pilot_adapter",
        "camera_contract": "three_cameras",
        "action_contract": "EE20_with_own_AnyPos_feedback",
    },
    "ctrl_world": {"panels": False, "native_generation": "contract_only_not_executed"},
    "pelican": {
        "panels": False,
        "native_generation": "contract_only_not_executed",
        "gap": "head_only_and_joint14_to_unified28_requires_separate_common_protocol",
    },
}


def init_run(run, release, *, case_id=None, case_ref=None):
    run = Path(run).absolute()
    run.resolve().relative_to(Path("./runs/evaluation"))
    run.mkdir(parents=True, exist_ok=True)
    release_ref = file_ref(Path(release) / "release.json")
    campaign = read(run / "campaign.json") if (run / "campaign.json").exists() else None
    if not (run / "run.json").exists():
        write(
            run / "run.json",
            {
                "schema": "pyrualean.decision_replay.run.v1",
                "run_id": safe_id(run.name),
                "case_release": release_ref,
                "pipeline_code": code_identity(),
                "created_unix": time.time(),
                "new_requests_route": {
                    "route": "deepseek_official",
                    "endpoint": "https://api.deepseek.com/chat/completions",
                    "model": "deepseek-flash",
                    "concurrency": 1,
                },
                "adapters": ADAPTERS,
                "maximum_A800_cards": campaign["maximum_concurrent_A800_cards"] if campaign else 4,
                "scope": "authorized_call_campaign" if campaign else "pipeline_build_and_small_acceptance_only",
                "full_campaign_authorized": bool(campaign),
            },
        )
    existing = read(run / "run.json")
    if existing["case_release"] != release_ref:
        selector = run / "replay_case_release_extensions" / f"{safe_id(case_id)}.json" if case_id else None
        require(selector is not None and selector.is_file(), "Run already binds a different case release")
        selected = read(selector)
        require(selected["case_id"] == case_id and selected["original_release"] == existing["case_release"]
                and selected["case_release"] == release_ref and selected["case"] == case_ref,
                "Alternate release is not pinned for this case")
        manifest = read(verify(selected["scope"])["path"])
        row, = [x for x in manifest["rows"] if x["case_id"] == case_id]
        require(row["source_case"] == case_ref, "The alternate case differs from the fixed scope")
    return run


def stage_path(run, case_id, condition, repeat):
    require(repeat > 0, "repeat must be positive")
    return Path(run) / "cases" / safe_id(case_id) / safe_id(condition) / f"{repeat:04d}"


def make_stage(release, case_id, run, condition, repeat):
    case, cref, rref = load_case(release, case_id)
    run = init_run(run, release, case_id=case_id, case_ref=cref)
    stage = stage_path(run, case_id, condition, repeat)
    stage.mkdir(parents=True, exist_ok=False)
    context = {
        "case_id": case_id,
        "case": cref,
        "case_release": rref,
        "pipeline_code": code_identity(),
        "stratum": case["stratum"],
        "episode_identity": case["episode_identity"],
        "decision_group_id": case["decision_group_id"],
        "condition": condition,
        "repeat": repeat,
        "created_unix": time.time(),
    }
    write(stage / "context.json", context)
    legacy_case = copy.deepcopy(case["source_call"])
    if case["consumption"].get("qualified"):
        legacy_case["successful_consumer"] = case["consumption"]["consumer"]
    if condition != "prepare":
        from .legacy.replay_forecasts_v1 import freeze

        historical = freeze(legacy_case, release)
        if historical:
            legacy_case["historical_forecast_context"] = historical
    write(stage / "source_case.json", legacy_case)
    return case, stage, context


def score(case_path, branch, outcome, out):
    if read(outcome).get("family") == "legacy_native_progress_v1":
        from .legacy.replay_legacy_state_v1 import verify_score

        config = Path(branch).parent / "local_closed_loop_protocol.json"
        protocol = read(config) if config.is_file() else {}
        goal_ref = protocol.get("action_goal")
        goal = read(verify(goal_ref)["path"]) if goal_ref else None
        if goal and (goal["kind"] in {"release_into_classification_basket", "release_into_native_box"} or (
            goal["kind"] == "grasp_and_lift" and goal.get("legacy_contact")
            and (Path(branch) / "classification_prompt_restore.json").is_file()
        )):
            return verify_score(case_path, branch, outcome, out, measured_action_goal=goal)
        return verify_score(case_path, branch, outcome, out)
    evidence = Path(branch) / "new7_branch_evidence/physics_evidence.jsonl.gz"
    extra = []
    try:
        with gzip.open(evidence, "rb") as stream:
            stream.read()
    except EOFError:
        # Recover only a missing gzip trailer with a complete, newline-terminated control span.
        # Do not invent missing rows, interpolate values, or modify the archived bytes.
        raw = evidence.read_bytes()
        decoder = zlib.decompressobj(16 + zlib.MAX_WBITS)
        payload = decoder.decompress(raw)
        result = read(Path(branch) / "branch_result.json")
        controls = (
            result["actions_executed"]
            if result["mode"] != "agent"
            else result["decision"]["simulator_state"]["actions_executed"]
        )
        require(
            payload.endswith(b"\n") and len(payload.splitlines()) == controls * 10,
            "Truncated native evidence has missing rows; fresh execution required",
        )
        for line in payload.splitlines():
            json.loads(line)
        recovered = Path(out).with_suffix(".recovered.jsonl.gz")
        with recovered.open("xb") as stream:
            stream.write(gzip.compress(payload, mtime=0))
        require(gzip.decompress(recovered.read_bytes()) == payload, "Envelope repair changed payload")
        write(
            Path(out).with_suffix(".envelope_repair.json"),
            {
                "original": file_ref(evidence),
                "recovered": file_ref(recovered),
                "uncompressed_sha256": digest(payload),
                "rows": controls * 10,
                "payload_changed": False,
                "reason": "EOF after complete native rows; missing compression termination/trailer",
                "native_scoring_still_required": True,
            },
        )
        extra = ["--evidence", recovered]
    backend.cpu_script(
        "verify_native_score_v1.py",
        [
            "--case",
            case_path,
            "--run",
            branch,
            "--code",
            backend.legacy_dir(),
            "--outcome-protocol",
            outcome,
            "--out",
            out,
            *extra,
        ],
        Path(out).with_suffix(".adapter.json"),
    )
    result = read(out)
    require(result["passed"] and result["report_exact_match"], "Independent native score mismatch")
    return result


def verify_preparation_inputs(prep, stage):
    snapshot = freeze_code_identity(prep["pipeline_code"])
    write(Path(stage) / "preparation_code_readback.json", snapshot)
    artifacts = {k: v for k, v in prep.items() if k != "pipeline_code"}
    for ref in references(artifacts):
        verify(ref)


def prepare_case(release, case_id, run, repeat=1, reuse_pilot=None, reexecute=False):
    if (Path(run) / "campaign.json").exists():
        from .campaign_cold import start

        return start(release, case_id, run, repeat)
    case, stage, context = make_stage(release, case_id, run, "prepare", repeat)
    gaps = copy.deepcopy(case["gaps"])
    historical = case.get("historical_physical_diagnostic")
    if historical and not historical["historical_physics_qualified"]:
        gaps.append(
            {
                "stage": "physical_restoration",
                "code": "historical_physics_qualification_gap",
                "observed_A0_local_success": historical["observed_A0_local_success"],
                "evidence": case["physical_diagnostic_extension"],
            }
        )
    if not case.get("source_integrity", {}).get("source_integrity_passed", False):
        gaps.append(
            {"stage": "prepare", "code": "source_integrity_unqualified", "evidence": case.get("source_integrity")}
        )
    if not case["qualification"]["frozen_cpu_trace_complete"]:
        gaps.append({"stage": "prepare", "code": "frozen_cpu_input_incomplete"})
    if not case["consumption"]["qualified"]:
        gaps.append({"stage": "prepare", "code": "exact_consumer_unbound"})
    if (
        case_id != BUTTON
        or not reuse_pilot
        or not case.get("source_integrity", {}).get("source_integrity_passed", False)
    ):
        gaps.append(
            {
                "stage": "prepare",
                "code": "task_specific_physical_qualification_required",
                "detail": (
                    "Candidate retained. Source short-window, repeated A0, real GT and "
                    "a frozen local protocol must pass before a VLM request."
                ),
            }
        )
        result = {
            **context,
            "status": "engineering_gap",
            "passed": False,
            "gaps": gaps,
            "A0_label": "unqualified",
            "new_model_requests": 0,
            "new_gpu_jobs": 0,
        }
        write(stage / "prepared.json", result)
        return result
    pilot = Path(reuse_pilot)
    evidence = read(pilot / "reports/pilot_evidence_v4.json")
    point = next(x for x in evidence["points"] if case_id in x["case_ids"])
    cfg = read(verify(point["config"])["path"])
    old_case = read(cfg["case"])
    # Crucial: a successful outcome on another snapshot or another A0 cannot qualify this question.
    for key in ("case_id", "identity", "forecast_id", "anchor_step", "snapshot_hash", "plan_id"):
        require(old_case[key] == case["source_call"][key], f"Pilot source binding differs: {key}")
    require(old_case["snapshot"] == case["source_call"]["snapshot"], "Pilot snapshot differs")
    require(old_case["files"]["plan.npz"] == case["source_call"]["files"]["plan.npz"], "Pilot A0 differs")
    qpath = pilot / "protocol/button_ID4_f001_qualification_v1.json"
    q = read(qpath)
    require(
        q["case_id"] == case_id and q["passed"] and q["A0_label_frozen"] and q["GT_verified"], "Pilot not qualified"
    )
    require(q["new_model_outputs_used_for_admission"] is False, "Outcome-dependent A0 admission forbidden")
    for ref in references(q):
        verify(ref)
    for ref in references(case["source_call"]):
        verify(ref)
    branch = pilot / "pilot" / cfg["name"]
    import numpy as np

    a = np.load(branch / "A0_repeat1/branch_physics.npz", allow_pickle=False)
    b = np.load(branch / "A0_repeat2/branch_physics.npz", allow_pickle=False)
    require(
        set(a.files) == set(b.files) and all(np.array_equal(a[k], b[k]) for k in a.files),
        "Accepted button A0 repeat drift",
    )
    outcome = verify(q["outcome_protocol"])
    scores = []
    for name in ("A0_repeat1", "A0_repeat2"):
        sp = stage / f"{name}_score.json"
        item = score(stage / "source_case.json", branch / name, outcome["path"], sp)
        require(item["local_success"] == q["local_success"], "A0 label no longer matches native score")
        scores.append(file_ref(sp))
    # Generate fresh presentation artifacts from retained real A0 frames; no model or simulator rerun.
    backend.cpu_script(
        "replay_panels_v1.py",
        ["--case", stage / "source_case.json", "--gt", branch / "A0_repeat1", "--out", stage / "panels"],
        stage / "panels_adapter.json",
    )
    result = {
        **context,
        "status": "qualified",
        "passed": True,
        "gaps": gaps,
        "qualification": file_ref(qpath),
        "A0_label": q["A0_label"],
        "A0_label_frozen": True,
        "GT_verified": True,
        "outcome_protocol": outcome,
        "source_short_window": file_ref(branch / "source_replay_1/branch_result.json"),
        "A0_independent_scores": scores,
        "A0_trajectory_repeat_exact": True,
        "GT_frames": file_ref(branch / "A0_repeat1/branch_frames.npz"),
        "panels": str(stage / "panels"),
        "panels_provenance": file_ref(stage / "panels/panel_provenance.json"),
        "reused_evidence": file_ref(pilot / "reports/pilot_evidence_v4.json"),
        "scope": "one exact qualified button anchor; existing physical execution reverified, no new A0 GPU run",
        "new_model_requests": 0,
        "new_gpu_jobs": 0,
    }
    if reexecute:
        write(stage / "reused_qualification.json", result)
        write(
            stage / "qualification_inputs.json",
            {
                "original_branch": str(branch),
                "original_qualification": file_ref(qpath),
                "outcome_protocol": outcome,
                "anchor_abs_tolerance": 1e-6,
                "trajectory_abs_tolerance": 1e-6,
                "new_model_requests_before_label": 0,
            },
        )
        job = backend.submit(run, stage, stage / "source_case.json", "qualify", outcome=outcome["path"])
        return {**context, "status": "qualification_submitted", "passed": False, "job": job}
    write(stage / "prepared.json", result)
    return result


def verify_reused_request(case, item, stage):
    for key in ("request", "preparation", "response", "config"):
        verify(item[key])
    before = read(verify(case["consumption"]["consumer"]["request"])["path"])["request"]
    actual = read(item["request"]["path"])
    original_actual = copy.deepcopy(actual)
    loc = positions(before, case["source_call"])
    target_messages = set()
    modifications = []
    for pos in loc:
        mi, pi = pos["message_index"], pos["part_index"]
        require(
            actual["messages"][mi]["content"][pi]["type"] == "image_ref", "Response panels are not image references"
        )
        verify(actual["messages"][mi]["content"][pi])
        modifications.append({**pos, "replacement": actual["messages"][mi]["content"][pi]})
        actual["messages"][mi]["content"][pi] = before["messages"][mi]["content"][pi]
        target_messages.add((mi, pos["description_part_index"]))
    for mi, pi in target_messages:
        old = before["messages"][mi]["content"][pi]
        new = actual["messages"][mi]["content"][pi]
        if new != old:
            # Legacy accepted Blank uses this exact target-local note. Never discard arbitrary text differences.
            suffix = (
                " Future visual evidence is unavailable in this reply; "
                "blank future tiles carry no predicted observation. "
                "The REAL +0.00s tile is the unchanged real observation."
            )
            require(
                item["condition"].startswith("blank") and new == {**old, "text": old["text"] + suffix},
                "Unexpected description change",
            )
            actual["messages"][mi]["content"][pi] = old
    if item["route"] == "deepseek_official":
        require(actual["model"] == "deepseek-flash", "Wrong official model")
        actual["model"] = before["model"]
    # Archive blob directories differ, but their bytes and reconstructed wire body must be identical.
    require(wire(actual) == wire(before), "Reused request changed non-target content/history")
    prep = read(item["preparation"]["path"])
    require(wire_sha(original_actual) == prep["prepared_body_sha256"], "Reused wire body differs")
    response = read(item["response"]["path"])
    require(response["status"] == 200, "HTTP failure is not an executed proposal")
    archived_requests = Path(item["response"]["path"]).with_name(
        Path(item["response"]["path"]).name.replace("response_", "request_", 1)
    )
    wire_request = read(archived_requests)
    require(wire_request["request_sha256"] == prep["prepared_body_sha256"], "Response/request archive pair differs")
    write(
        stage / "request_binding.json",
        {
            "source_request": case["consumption"]["consumer"]["request"],
            "prepared": item["request"],
            "wire_request": file_ref(archived_requests),
            "response": item["response"],
            "positions": loc,
            "modifications": modifications,
            "history_and_other_forecasts_exact": True,
            "model": item["requested_model"],
            "route": item["route"],
            "new_http_requests": 0,
        },
    )


def finish_execution(stage, branch, item, prep):
    stage, branch = Path(stage), Path(branch)
    context = read(stage / "context.json")
    result = read(branch / "branch_result.json")
    require(result["status"] == "completed" and result["mode"] == "agent", "No completed simulator action branch")
    restore = read(branch / "restore_full_readback.json")
    require(
        not restore.get("unresolved_capture_failures", restore["capture_failures"])
        and restore["settle_ticks_added"] == 0,
        "Incomplete anchor restoration",
    )
    require(
        all(v["shape_match"] and v["maximum_abs_error"] <= 1e-6 for v in restore["all_fields"].values()),
        "Anchor field drift",
    )
    from .campaign_cold import anchor_clock

    anchor = anchor_clock(read(stage / "source_case.json"))
    require(
        restore["native_before"]["task_tick"] == anchor["task_tick"]
        and restore["clock"]["native_client_actions"] == anchor["native_client_actions"],
        "Wrong native clock",
    )
    require(read(branch / "render_t0_invariance.json")["changed_keys"] == [], "Rendering changed physical state")
    state = result["decision"]["simulator_state"]
    tools_path = branch / "executed_tools.json"
    tools = read(tools_path) if tools_path.exists() else []
    closed_path = stage / "local_closed_loop_protocol.json"
    closed = read(closed_path) if closed_path.exists() else None
    closed_record = read(branch / "continuation_record.json") if closed else None
    reviewed = {}
    reviewed_rejections = {}
    review_path = stage / "policy_tool_exception_review.json"
    if review_path.exists():
        require(closed and closed.get("action_goal"), "Policy review requires a frozen action branch")
        review = read(review_path)
        require(verify(review["tools"]) == file_ref(tools_path)
                and verify(review["branch"]) == file_ref(branch / "branch_result.json")
                and verify(review["protocol"]) == file_ref(closed_path),
                "Policy review belongs to a different execution")
        reviewed = {row["call_id"]: row["traceback"] for row in review["policy_exceptions"]}
        require(len(reviewed) == len(review["policy_exceptions"])
                and all(any(x["call_id"] == call_id and x["result"].get("exception") == error for x in tools)
                        for call_id, error in reviewed.items()), "Policy review does not match a tool exception")
        for row in review.get("policy_tool_rejections", []):
            call_id = row["call_id"]
            require(call_id not in reviewed_rejections, "Duplicate tool rejection review")
            tool, = [x for x in tools if x["call_id"] == call_id and x["result"].get("error") == row["error"]]
            round_index = tool["round"] - 1
            require(0 <= round_index < len(closed_record["responses"]), "Wrong tool rejection round")
            response = read(verify(closed_record["responses"][round_index])["path"])
            require(response["status"] == 200, "Tool rejection requires an actual model reply")
            choice = response["response"]["choices"][0]
            call, = [x["function"] for x in choice["message"]["tool_calls"] if x["id"] == call_id]
            raw = call["arguments"]
            require(call["name"] == tool["name"], "Rejected tool differs from the actual model reply")
            if row["reason"] == "truncated_json":
                require(choice["finish_reason"] == "length" and raw == tool["arguments"],
                        "Tool arguments did not come from the truncated reply")
                try:
                    json.loads(raw)
                except json.JSONDecodeError as error:
                    require(row["error"] == f"tool arguments are not valid JSON: {error}",
                            "Tool rejection differs from the JSON decoder")
                else:
                    require(False, "Reviewed tool arguments are valid JSON")
            else:
                require(row["reason"] == "unoffered_tool"
                        and row["error"] == f"unknown tool: {tool['name']}"
                        and json.loads(raw) == tool["arguments"], "Unsupported tool rejection")
                require(tool["round"] > 1, "Unoffered tool review requires a recorded continuation")
                directory = branch / "continuation" / f"round_{tool['round']:02d}"
                request = directory / "request/prepared_request.json"
                inbox = read(directory / "inbox.json")
                require(verify(row["request"]) == verify(inbox["request"]) == file_ref(request)
                        and verify(inbox["response"]) == verify(closed_record["responses"][round_index]),
                        "Tool rejection request differs from the recorded request")
                offered = {x["function"]["name"] for x in read(request)["tools"]}
                require(tool["name"] not in offered, "Rejected tool was offered to the model")
            reviewed_rejections[call_id] = row["error"]
    no_control = None
    if state["actions_executed"] == 0:
        from .zero_control import validate

        no_control = validate(
            branch, result, anchor, tools, reviewed_policy_exceptions=reviewed,
            reviewed_policy_rejections=reviewed_rejections,
        )
    if closed:
        require(closed_record["execution_protocol"] == closed["execution_protocol"], "Wrong executed protocol")
        require(closed_record["protocol"]["sha256"] == file_ref(closed_path)["sha256"], "Executed protocol changed")
        require(state["actions_executed"] <= closed["real_control_budget"], "Closed-loop real-control overrun")
        require(closed_record["rounds"] <= closed["response_round_budget"], "Closed-loop response overrun")
        require(read(branch / "scoring_observation_tail.json") == [], "Closed loop added post-stop physical controls")

    def unreviewed_exception(tool):
        error = tool["result"].get("exception")
        if not error or reviewed.get(tool["call_id"]) == error:
            return False
        bounded_stop = (
            closed
            and closed_record["stop_reason"] == "control_budget_exhausted"
            and state["actions_executed"] == closed["real_control_budget"]
            and "preregistered replay control budget exhausted" in str(error)
        )
        action_stop = (
            closed
            and closed.get("action_goal")
            and (
                (
                    closed_record["stop_reason"] == "measured_action_success"
                    and state.get("action_step", {}).get("success")
                    and "replay_action_step_success_stop" in str(error)
                )
                or (
                    closed_record["stop_reason"] == "completed_attempt_failed"
                    and "replay_action_step_completed_attempt_stop" in str(error)
                )
            )
        )
        return not (bounded_stop or action_stop)

    require(
        (tools or no_control) and not any(unreviewed_exception(x) for x in tools),
        "Tool execution exception; inspect as engineering or policy failure before scoring",
    )
    scoring = score(
        stage / "source_case.json", branch, prep["outcome_protocol"]["path"], stage / "independent_score.json"
    )
    state = result["decision"]["simulator_state"]
    tail = read(branch / "scoring_observation_tail.json")
    from .control_accounting import account_tail

    accounting = account_tail(tail, state, anchor["native_client_actions"][0], read(branch / "native_call_ledger.json"))
    scored_action = None
    if closed and closed.get("action_goal"):
        from .legacy.replay_action_step_v1 import FRAMES_PER_CONTROL, first_button_cycle, first_lid_close, first_lift

        verify(closed["action_goal"])
        verify(closed["action_a0"])
        goal, a0 = read(closed["action_goal"]["path"]), read(closed["action_a0"]["path"])
        require(a0["action_goal"] == closed["action_goal"], "A0 uses a different action")
        action_trace = None
        action_attempt_revision = None
        if goal["kind"] == "numbered_button_press_release":
            from .legacy.replay_numbered_button_v1 import readback

            controls = state["actions_executed"]
            trajectory = branch / "action_step_numbered_button_physics.jsonl"
            spring_rows = list(rows(trajectory)) if trajectory.exists() else []
            require([row["control"] for row in spring_rows] == list(range(1, controls + 1)),
                    "Numbered spring trace does not cover all controls")
            if spring_rows:
                require(all(row["raw_tick"] == spring_rows[0]["raw_tick"] + 10 * i
                            for i, row in enumerate(spring_rows)), "Numbered spring control clock changed")
                action_trace = file_ref(trajectory)
            terminal, attempted = readback(goal, [row["frame"] for row in spring_rows])
            require(terminal == state["action_step"]["terminal"] and attempted == state["action_step"]["attempted"],
                    "Independent numbered spring readback differs")
            require(terminal is None or terminal["control"] == controls,
                    "Controls continued after the measured spring cycle")
            physical = terminal if terminal and terminal["success"] else None
        elif goal["kind"] in {"release_into_native_box", "release_into_classification_basket",
                              "release_into_sorting_basket", "release_into_toolbox", "release_mug_on_peg", "release_onto_tower_support", "release_cover_cup", "release_nested_bowl", "slide_t_block", "release_digit_onto_pad"}:
            from .legacy.replay_pack_release_v1 import readback

            traces = list((branch / "Metrics").glob("*.states.jsonl"))
            require(len(traces) == 1, "Missing native contact trace for release")
            controls = state["actions_executed"]
            trajectory = branch / "action_step_release_physics.jsonl"
            release_rows = list(rows(trajectory)) if trajectory.exists() else []
            require([row["control"] for row in release_rows] == list(range(1, controls + 1)),
                    "Release physics does not cover the executed action")
            if release_rows:
                require(all(row["raw_tick"] == release_rows[0]["raw_tick"] + 10 * i
                            for i, row in enumerate(release_rows)), "Release physics clock is discontinuous")
                action_trace = file_ref(trajectory)
            if goal["kind"] == "slide_t_block":
                runtime = stage / "runtime/replay_pack_release_v1.py"
                if runtime.exists() and 'or displacement >= goal["contact_config"]["push_displacement_m"]' not in runtime.read_text():
                    from importlib.util import module_from_spec, spec_from_file_location

                    spec = spec_from_file_location(
                        "pyrualean_full.decision_replay.legacy.replay_pack_release_bound", runtime)
                    bound = module_from_spec(spec)
                    spec.loader.exec_module(bound)
                    old_terminal, old_attempted = bound.readback(
                        goal, traces[0], [row["physics"] for row in release_rows], controls)
                    require(old_terminal == state["action_step"]["terminal"]
                            and old_attempted == state["action_step"]["attempted"], "Original push scorer differs")
                    revised_terminal, revised_attempted = readback(
                        goal, traces[0], [row["physics"] for row in release_rows], controls)
                    gate = closed_record.get("action_third_reply_gate") or {}
                    require(revised_terminal == old_terminal
                            and (not gate.get("granted") or revised_attempted == old_attempted),
                            "Push movement readback changes stopping or the third-reply gate")
                    readback = bound.readback
                    action_attempt_revision = dict(original_attempted=old_attempted, attempted=revised_attempted,
                        terminal_unchanged=True, third_reply_gate_unchanged=True, original_scorer=file_ref(runtime))
            terminal, attempted = readback(goal, traces[0], [row["physics"] for row in release_rows], controls)
            require(terminal == state["action_step"]["terminal"] and attempted == state["action_step"]["attempted"],
                    "Independent release readback differs")
            require(terminal is None or terminal["control"] == controls,
                    "Controls continued after the measured release")
            physical = terminal if terminal and terminal["success"] else None
        elif goal.get("legacy_contact"):
            from .legacy.replay_legacy_lift_v1 import first_from_metrics

            traces = list((branch / "Metrics").glob("*.states.jsonl"))
            require(len(traces) == 1, "Missing unique legacy force and pose trace")
            action_trace = file_ref(traces[0])
            physical = first_from_metrics(goal, traces[0], state["actions_executed"])
        else:
            verify(scoring["branch_evidence"])
            with gzip.open(scoring["branch_evidence"]["path"], "rt") as stream:
                frames = [json.loads(line) for line in stream]
            require(len(frames) == state["actions_executed"] * FRAMES_PER_CONTROL, "Incomplete action readback")
            if goal["kind"] != "grasp_and_lift":
                scorer = {"button_press_release": first_button_cycle, "close_laptop_lid": first_lid_close}[goal["kind"]]
                terminal = scorer(goal, frames)
                require(terminal == state["action_step"]["terminal"], "Independent action terminal readback differs")
                require(
                    terminal is None or terminal["control"] == state["actions_executed"],
                    "Controls continued after the first action terminal",
                )
                physical = terminal if terminal and terminal["success"] else None
            else:
                physical = first_lift(goal, frames)
        require(physical == state["action_step"]["success"], "Independent action readback differs")
        require(
            physical is None or physical["control"] == state["actions_executed"],
            "Controls continued after the action ended",
        )
        gate = closed_record.get("action_third_reply_gate") or {}
        validation = closed.get("isolated_validation")
        diagnostic = validation and validation["kind"] == "execution_opportunity_v1"
        if diagnostic and closed_record["rounds"] == 3:
            prefix = read(branch / "continuation/round_03/diagnostic_prefix_verified.json")
            require(prefix["original"] == validation["original"]["continuation"]
                    and verify(prefix["new_response"]) == verify(closed_record["responses"][2])
                    and verify(prefix["round_two_state"]), "Unverified diagnostic opportunity")
        require(
            closed_record["rounds"] <= 2 or gate.get("granted")
            or (diagnostic and gate.get("diagnostic_execution_opportunity")),
            "Unauthorized third reply",
        )
        scored_action = dict(
            passed=True,
            success=physical is not None,
            readback=physical,
            goal=closed["action_goal"],
            a0=closed["action_a0"],
            A0_label=a0["label"],
            old_native_window_success=scoring["local_success"],
        )
        if action_trace is not None:
            scored_action["physics_trace"] = action_trace
        if action_attempt_revision is not None:
            scored_action["action_attempt_revision"] = action_attempt_revision
        if reviewed or reviewed_rejections:
            scored_action["policy_tool_exception_review"] = file_ref(review_path)
        write(stage / "independent_action_score.json", scored_action)
    local_success = scored_action["success"] if scored_action else scoring["local_success"]
    cfg = read(item["config"]["path"])
    comparison_eligible, qualification_gaps = True, []
    if (stage / "fresh_config.json").exists():
        fresh = read(stage / "fresh_config.json")
        native_ref = fresh.get("cached_panels", {}).get("native_result")
        if native_ref:
            verify(native_ref)
            native = read(native_ref["path"])
            comparison_eligible = native.get("comparison_eligible", True)
            qualification_gaps = native.get("qualification_gaps", [])
    verdict = {
        **context,
        "status": "executed_scored",
        "execution_protocol": closed["execution_protocol"] if closed else "first_action_window_v1",
        "local_closed_loop_protocol": file_ref(closed_path) if closed else None,
        "scientific_repeat": 1 if closed else context["repeat"],
        "collection_code": code_identity(),
        "passed": True,
        "execution_completed": True,
        "proposal_only": False,
        "comparison_eligible": comparison_eligible and not (closed or {}).get("isolated_validation"),
        "isolated_validation": (closed or {}).get("isolated_validation", {}).get("kind"),
        "qualification_gaps": qualification_gaps,
        "policy_failure": not local_success,
        "engineering_gap": False,
        "route": item["route"],
        "model": item["requested_model"],
        "A0_label": scored_action["A0_label"] if scored_action else prep["A0_label"],
        "prepared_qualification": file_ref(Path(prep["path"])),
        "visibility_protocol": prep.get("visibility_protocol"),
        "outcome_protocol": prep["outcome_protocol"],
        "request": item["request"],
        "response": item["response"],
        "prediction_frames": file_ref(cfg["condition_frames"]),
        "request_binding": file_ref(stage / "request_binding.json"),
        "branch_result": file_ref(branch / "branch_result.json"),
        "restoration": file_ref(branch / "restore_full_readback.json"),
        "render_invariance": file_ref(branch / "render_t0_invariance.json"),
        "tools": file_ref(tools_path) if tools_path.exists() else None,
        "zero_control_outcome": no_control,
        "actions": file_ref(branch / "native_call_ledger.json"),
        "physics": file_ref(branch / "offline_diagnostics/scene_states.jsonl")
        if read(prep["outcome_protocol"]["path"]).get("family") == "legacy_native_progress_v1"
        else file_ref(branch / "new7_branch_evidence/physics_evidence.jsonl.gz"),
        "independent_score": file_ref(stage / "independent_score.json"),
        "executed_controls": state["actions_executed"],
        "scoring_tail_controls": accounting["tail_controls"],
        "model_controls": accounting["model_controls"],
        "control_accounting": accounting,
        "local_success": local_success,
        "independent_action_score": file_ref(stage / "independent_action_score.json") if scored_action else None,
        "full_episode_success": scoring["native_report"]["success"],
        "native_videos": [file_ref(p) for p in sorted((branch / "bench/eval_result").rglob("*.mp4"))],
        "execution_reused": not (stage / "submission.json").exists(),
        "new_model_requests": (
            max(0, closed_record["rounds"] - 1)
            if closed
            else read(branch / "continuation_record.json")["rounds"]
            if (branch / "continuation_record.json").exists()
            else int((stage / "fresh_config.json").exists())
        ),
        "continuation": file_ref(branch / "continuation_record.json")
        if (branch / "continuation_record.json").exists()
        else None,
        "effect_scope": (
            "bounded local closed loop with actual post-action feedback and frozen native criterion"
            if closed
            else "bounded no-control decision; independent native criterion at unchanged anchor"
            if no_control
            else "first action-bearing response plus frozen local scoring window; not full episode continuation"
        ),
    }
    from .control_accounting import apply_source_preservation_gap

    verdict = apply_source_preservation_gap(stage, verdict)
    write(stage / "result.json", verdict)
    return verdict


def run_case(release, case_id, run, condition, repeat, preparation, reuse_pilot, reuse_condition, reexecute=False):
    require(condition in ADAPTERS, "Unknown condition")
    case, stage, context = make_stage(release, case_id, run, condition, repeat)
    require(
        case.get("source_integrity", {}).get("source_integrity_passed", False),
        "Source integrity not qualified by published validation",
    )
    prep = read(preparation)
    require(
        prep["case_id"] == case_id and prep["case_release"] == context["case_release"],
        "Preparation release/case differs",
    )
    require(
        prep["passed"] and prep["A0_label_frozen"] and prep["GT_verified"],
        "A0/GT must qualify before VLM/condition execution",
    )
    require(case_id == BUTTON, "Current physical execution profile is qualified only for the exact button anchor")
    require(ADAPTERS[condition]["panels"], "Adapter has no executed common-camera protocol; keep as engineering gap")
    prep = dict(prep, path=str(preparation))
    verify_preparation_inputs(prep, stage)
    evidence = read(Path(reuse_pilot) / "reports/pilot_evidence_v4.json")
    item = next((x for x in evidence["conditions"] if x["condition"] == reuse_condition), None)
    require(
        item is not None and item["condition"].startswith(condition + "_"), "Reused evidence does not match condition"
    )
    verify_reused_request(case, item, stage)
    cfg = read(item["config"]["path"])
    verify(item["independent_score"])
    old_case = read(cfg["case"])
    require(
        old_case["case_id"] == case_id and old_case["snapshot"] == case["source_call"]["snapshot"],
        "Executed snapshot differs",
    )
    require(old_case["files"]["plan.npz"] == case["source_call"]["files"]["plan.npz"], "Executed A0 differs")
    write(
        stage / "execution_inputs.json",
        {
            "item": item,
            "preparation": file_ref(preparation),
            "condition_frames": file_ref(cfg["condition_frames"]),
            "outcome_protocol": prep["outcome_protocol"],
            "source_branch": str(Path(reuse_pilot) / "pilot" / cfg["name"]),
        },
    )
    if reexecute:
        job = backend.submit(
            run,
            stage,
            stage / "source_case.json",
            "agent",
            response=item["response"]["path"],
            frames=cfg["condition_frames"],
            outcome=prep["outcome_protocol"]["path"],
        )
        return {**context, "status": "submitted", "job": job, "new_model_requests": 0}
    return finish_execution(stage, Path(reuse_pilot) / "pilot" / cfg["name"], item, prep)


def collect_case(stage):
    stage = Path(stage)
    if (stage / "cold_inputs.json").exists():
        from .campaign_cold import collect

        return collect(stage)
    if (stage / "qualification_inputs.json").exists():
        return collect_preparation(stage)
    if (stage / "fresh_config.json").exists():
        return advance_fresh(stage)
    status = backend.collect_status(stage)
    if not status["terminal"]:
        return status
    if (stage / "result.json").exists():
        return read_execution_result(stage / "result.json")
    inputs = read(stage / "execution_inputs.json")
    for ref in references(inputs):
        verify(ref)
    prep = dict(read(inputs["preparation"]["path"]), path=inputs["preparation"]["path"])
    require(status["status"] == "Succeeded", "Platform execution failed; retain attempt and diagnose before new repeat")
    return finish_execution(stage, stage / "execution", inputs["item"], prep)


def collect_preparation(stage):
    stage = Path(stage)
    status = backend.collect_status(stage)
    if not status["terminal"]:
        return {**status, "phase": "qualification"}
    if (stage / "prepared.json").exists():
        return read(stage / "prepared.json")
    require(status["status"] == "Succeeded", "Physical qualification execution failed")
    config = read(stage / "qualification_inputs.json")
    prior = read(stage / "reused_qualification.json")
    branch = stage / "execution"
    import numpy as np

    expected = int(read(stage / "source_case.json")["plan_coverage"]["covered_controls"])
    for name, n in (("source_replay_1", 1), ("A0_repeat1", expected), ("A0_repeat2", expected)):
        child = branch / name
        outcome = read(child / "branch_result.json")
        require(
            outcome["status"] == "completed" and outcome["actions_executed"] == n, "Incomplete physical control span"
        )
        restore = read(child / "restore_full_readback.json")
        require(not restore["capture_failures"] and restore["settle_ticks_added"] == 0, "Incomplete anchor recovery")
        require(
            restore["native_before"]["task_tick"] == 240 and restore["clock"]["native_client_actions"] == [24],
            "Anchor clock differs",
        )
        require(
            all(
                v["shape_match"] and v["maximum_abs_error"] <= config["anchor_abs_tolerance"]
                for v in restore["all_fields"].values()
            ),
            "Anchor readback drift",
        )
        require(read(child / "render_t0_invariance.json")["changed_keys"] == [], "Render modified physics")
        clocks = read(child / "branch_frame_clocks.json")
        require(
            len(clocks) == n + 1 and np.all(np.diff([x["native_client_actions"][0] for x in clocks]) == 1),
            "Control clock discontinuity",
        )
        require(np.all(np.diff([x["raw_sim_tick"] for x in clocks]) == 10), "Physics clock discontinuity")
        frames = np.load(child / "branch_frames.npz", allow_pickle=False)
        require(
            set(frames.files) == {"cam_head", "cam_left_wrist", "cam_right_wrist"}
            and all(len(frames[k]) == n + 1 for k in frames.files),
            "Missing true GT frame",
        )

    def compare(pa, pb):
        a, b = np.load(pa, allow_pickle=False), np.load(pb, allow_pickle=False)
        require(set(a.files) == set(b.files), "Physics field set differs")
        diffs = {}
        for key in a.files:
            require(a[key].shape == b[key].shape, "Physics shape differs")
            diffs[key] = float(np.max(np.abs(a[key] - b[key])))
            require(
                diffs[key] <= config["trajectory_abs_tolerance"], "Repeated or source short-window trajectory drift"
            )
        return diffs

    source_errors = compare(
        branch / "source_replay_1/branch_physics.npz",
        Path(config["original_branch"]) / "source_replay_1/branch_physics.npz",
    )
    repeated = compare(branch / "A0_repeat1/branch_physics.npz", branch / "A0_repeat2/branch_physics.npz")
    scores = []
    for name in ("A0_repeat1", "A0_repeat2"):
        path = stage / f"fresh_{name}_score.json"
        scores.append(score(stage / "source_case.json", branch / name, config["outcome_protocol"]["path"], path))
    require(scores[0]["local_success"] == scores[1]["local_success"], "A0 outcomes do not repeat")
    backend.cpu_script(
        "replay_panels_v1.py",
        ["--case", stage / "source_case.json", "--gt", branch / "A0_repeat1", "--out", stage / "fresh_panels"],
        stage / "fresh_panels_adapter.json",
    )
    qual = {
        "case_id": prior["case_id"],
        "passed": True,
        "A0_label_frozen": True,
        "GT_verified": True,
        "A0_label": "feasible" if scores[0]["local_success"] else "infeasible",
        "created_unix": time.time(),
        "source_short_window_errors": source_errors,
        "repeat_errors": repeated,
        "outcome_protocol": config["outcome_protocol"],
        "predeclared_checks": file_ref(stage / "qualification_inputs.json"),
        "new_model_outputs_used_for_admission": False,
        "scope": "exact button physics requalification",
    }
    write(stage / "fresh_qualification.json", qual)
    result = {
        **prior,
        "qualification": file_ref(stage / "fresh_qualification.json"),
        "A0_label": qual["A0_label"],
        "source_short_window": file_ref(branch / "source_replay_1/branch_result.json"),
        "GT_frames": file_ref(branch / "A0_repeat1/branch_frames.npz"),
        "panels": str(stage / "fresh_panels"),
        "panels_provenance": file_ref(stage / "fresh_panels/panel_provenance.json"),
        "A0_independent_scores": [
            file_ref(stage / f"fresh_{name}_score.json") for name in ("A0_repeat1", "A0_repeat2")
        ],
        "A0_trajectory_repeat_exact": all(v == 0 for v in repeated.values()),
        "new_gpu_jobs": 1,
        "scope": "new source short-window + repeated real A0/GT execution and independent scoring",
    }
    write(stage / "prepared.json", result)
    return result


def fresh_case(
    release, case_id, run, condition, repeat, preparation, send=False, execute=False, generation_config=None
):
    case, stage, context = make_stage(release, case_id, run, condition, repeat)
    require(
        case.get("source_integrity", {}).get("source_integrity_passed", False),
        "Source integrity not qualified by published validation",
    )
    require(case_id == BUTTON, "First physical execution profile supports only the qualified button anchor")
    prep = read(preparation)
    require(
        prep["case_id"] == case_id and prep["case_release"] == context["case_release"], "Preparation binding mismatch"
    )
    require(prep["passed"] and prep["A0_label_frozen"] and prep["GT_verified"], "Unqualified A0/GT")
    verify_preparation_inputs(prep, stage)
    require(condition in ("blank", "gt", "lingbot_va", "motus"), "This adapter does not yet support fresh execution")
    require(not execute or send, "Fresh execution requires --send; use explicit reuse for an archived response")
    config = {
        "release": str(release),
        "run": str(run),
        "case_id": case_id,
        "condition": condition,
        "preparation": file_ref(preparation),
        "send": send,
        "execute": execute,
        "generation_config": file_ref(generation_config) if generation_config else None,
    }
    if condition in ("lingbot_va", "motus"):
        require(generation_config, "A frozen native generation config is required")
        require(read(generation_config)["model"] == condition, "Generation config model differs")
        backend.cpu_script(
            "prepare_baseline_v2.py",
            ["--case", stage / "source_case.json", "--out", stage / "baseline_inputs", "--config", generation_config],
            stage / "baseline_inputs_adapter.json",
        )
        generated = read(stage / "baseline_inputs/generation_config.json")
        require(
            generated["fixture_id"] == case_id and generated["model"] == condition, "Baseline t0/A0 binding differs"
        )
        prediction = stage / "prediction_job"
        prediction.mkdir()
        write(stage / "fresh_config.json", config)
        job = backend.submit(
            run,
            prediction,
            stage / "source_case.json",
            "baseline",
            generation=stage / "baseline_inputs/generation_config.json",
        )
        return {**context, "status": "prediction_submitted", "job": job}
    write(stage / "fresh_config.json", config)
    return advance_fresh(stage)


def advance_fresh(stage, *, dispatch=True):
    stage = Path(stage)
    config = read(stage / "fresh_config.json")
    verify(config["preparation"])
    prep = dict(read(config["preparation"]["path"]), path=config["preparation"]["path"])
    case, _, _ = load_case(config["release"], config["case_id"])
    condition = config["condition"]
    if (stage / "result.json").exists():
        return read_execution_result(stage / "result.json")
    if config.get("cached_panels"):
        for ref in references(config["cached_panels"]):
            verify(ref)
        panels = Path(config["cached_panels"]["directory"])
    elif condition in ("lingbot_va", "motus"):
        status = backend.collect_status(stage / "prediction_job")
        if not status["terminal"]:
            return {**status, "phase": "prediction"}
        require(status["status"] == "Succeeded", "Native prediction failed; preserve attempt before repair")
        native_cfg = read(stage / "baseline_inputs/generation_config.json")
        native = Path(native_cfg["output_root"]) / condition / "cases" / case["case_id"]
        require((native / "result.json").is_file(), "Native generation has no completed result")
        panels = stage / "panels"
        if not panels.exists():
            backend.cpu_script(
                "native_prediction_panels_v1.py",
                ["--case", stage / "source_case.json", "--native", native, "--out", panels],
                stage / "prediction_panels_adapter.json",
            )
    else:
        panels = Path(prep["panels"]) / condition
    if not (stage / "request/prepared_request.json").exists():
        prepare_request(case, panels, condition, stage / "request", model="deepseek-flash")
    if not config["send"]:
        return {"status": "request_prepared", "proposal_only": True, "stage": str(stage), "new_model_requests": 0}
    if not (stage / "request/send_summary.json").exists():
        from .transport import send as send_request

        send_request(config["run"], stage)
    sent = read(stage / "request/send_summary.json")
    from .transport import validate_response

    validate_response(read(sent["response_path"]))
    if not (stage / "execution_inputs.json").exists():
        proof = read(stage / "request/preparation.json")
        item = {
            "condition": condition,
            "route": "deepseek_official",
            "requested_model": "deepseek-flash",
            "request": file_ref(stage / "request/prepared_request.json"),
            "preparation": file_ref(stage / "request/preparation.json"),
            "response": file_ref(sent["response_path"]),
        }
        write(stage / "response_config.json", {"condition_frames": str(panels / "condition_frames.npz")})
        item["config"] = file_ref(stage / "response_config.json")
        write(
            stage / "request_binding.json",
            {
                "preparation": item["preparation"],
                "response": item["response"],
                "history_and_other_forecasts_exact": proof["unchanged_history_and_other_forecasts_exact"],
                "new_http_requests": 1,
            },
        )
        write(
            stage / "execution_inputs.json",
            {
                "item": item,
                "preparation": config["preparation"],
                "condition_frames": file_ref(panels / "condition_frames.npz"),
                "outcome_protocol": prep["outcome_protocol"],
            },
        )
    inputs = read(stage / "execution_inputs.json")
    for ref in references(inputs):
        verify(ref)
    if not config["execute"]:
        return {"status": "proposal_received", "proposal_only": True, "stage": str(stage), "new_model_requests": 1}
    if (stage / "resident_queue_receipt.json").exists():
        from .campaign_continuation import service

        require(not (stage / "submission.json").exists(), "Resident stage also has an independent allocation")
        state = stage / "resident_execution.json"
        if not state.exists():
            if (stage / "resident_running.json").exists():
                service(stage)
                return {"status": "resident_running", "stage": str(stage)}
            return {"status": "resident_queued", "stage": str(stage)}
        observed = read(state)
        require(observed["status"] == "Succeeded", "Resident action failed; preserve attempt")
        allocation_path = Path(observed["allocation_receipt"]).resolve()
        allocation_path.relative_to(Path(config["run"]).resolve() / "gpu_jobs")
        allocation = read(allocation_path)
        name = read(stage / "job_config.json")["name"]
        actual = read(Path(config["run"]) / "resources" / name / "platform_binding.json")
        require(
            allocation["job_id"] == observed["allocation_job_id"] == actual["platform_job_id"]
            and allocation["name"] == actual["resident_allocation_name"]
            and allocation["gpus"] == 1
            and observed["gpu_uuid"] == actual["uuid"],
            "Resident execution is not bound to the allocated GPU",
        )
        return finish_execution(stage, stage / "execution", inputs["item"], prep)
    if not dispatch and not (stage / "submission.json").exists():
        return {"status": "response_ready_for_execution", "stage": str(stage), "response": inputs["item"]["response"]}
    if not (stage / "submission.json").exists():
        followup = config.get("followup_service")
        if followup:
            verify(followup)
        job = backend.submit(
            config["run"],
            stage,
            stage / "source_case.json",
            "agent",
            response=inputs["item"]["response"]["path"],
            frames=inputs["condition_frames"]["path"],
            outcome=prep["outcome_protocol"]["path"],
            continuation=(Path(config["run"]) / "campaign.json").exists(),
            followup_service=followup["path"] if followup else None,
        )
        return {"status": "action_submitted", "job": job}
    from .campaign_continuation import execution_stage, service

    job_stage = execution_stage(stage)
    if read(job_stage / "job_config.json").get("observation_continuation"):
        service(stage)
    status = backend.collect_status(job_stage)
    if not status["terminal"]:
        return {**status, "phase": "action_execution"}
    require(status["status"] == "Succeeded", "Action execution failed; preserve attempt before repair")
    return finish_execution(stage, job_stage / "execution", inputs["item"], prep)


def summarize(run, out):
    run = Path(run)
    results = [read_execution_result(p) for p in sorted(run.glob("cases/*/*/*/result.json"))]
    identities = set()
    for result in results:
        for key in ("independent_score", "branch_result", "request_binding", "prepared_qualification", "response"):
            verify(result[key])
        stage = stage_path(run, result["case_id"], result["condition"], result["repeat"])
        trial, binding = comparison_trials.resolve(stage, result)
        result["comparison_trial"] = trial
        result["comparison_trial_binding"] = binding
        identity = (result["case_id"], result["condition"], trial)
        require(identity not in identities, "Duplicate scored condition for a scientific trial")
        identities.add(identity)
    proposal_changes = []
    for result in results:
        stage = stage_path(run, result["case_id"], result["condition"], result["repeat"])
        source = read(stage / "source_case.json")["successful_consumer"]["response"]
        verify(source)

        def proposal(path):
            message = read(path)["response"]["choices"][0]["message"]
            return [x["function"] for x in message.get("tool_calls") or []]

        original, actual = proposal(source["path"]), proposal(result["response"]["path"])
        proposal_changes.append(
            {
                "case_id": result["case_id"],
                "condition": result["condition"],
                "repeat": result["repeat"],
                "source_tool_arguments_sha256": object_sha(original),
                "new_tool_arguments_sha256": object_sha(actual),
                "tool_arguments_changed": original != actual,
                "semantic_effect_inferred_from_text": False,
                "actual_execution": result["branch_result"],
                "independent_score": result["independent_score"],
            }
        )

    def case_mean(items):
        grouped = {}
        for item in items:
            grouped.setdefault(item["case_id"], []).append(int(item["local_success"]))
        return sum(sum(v) / len(v) for v in grouped.values()) / len(grouped) if grouped else None

    strata = {}
    for stratum in ("ID", "OOD", "REC"):
        subset = [x for x in results if x["stratum"] == stratum and x.get("comparison_eligible", True)]
        groups = {}
        for x in subset:
            key = (x["route"], x["model"], x["condition"], x["outcome_protocol"]["sha256"])
            groups.setdefault(key, []).append(x)
        reports = []
        for (route, model, condition, protocol), items in groups.items():
            feasible = [x for x in items if x["A0_label"] == "feasible"]
            infeasible = [x for x in items if x["A0_label"] == "infeasible"]
            pairs = []
            for x in items:
                blank = [
                    b
                    for b in subset
                    if b["condition"] == ("blank_head" if condition.endswith("_head") else "blank")
                    and b["case_id"] == x["case_id"]
                    and b["comparison_trial"] == x["comparison_trial"]
                    and b["route"] == route
                    and b["model"] == model
                    and b["outcome_protocol"]["sha256"] == protocol
                    and b["prepared_qualification"]["sha256"] == x["prepared_qualification"]["sha256"]
                ]
                if len(blank) == 1:
                    pairs.append(
                        {
                            "case_id": x["case_id"],
                            "episode_identity": x["episode_identity"],
                            "decision_group_id": x["decision_group_id"],
                            "repeat": x["repeat"],
                            "comparison_trial": x["comparison_trial"],
                            "comparison_trial_binding": x["comparison_trial_binding"],
                            "blank_execution_repeat": blank[0]["repeat"],
                            "local_success_delta_vs_blank": int(x["local_success"]) - int(blank[0]["local_success"]),
                        }
                    )
            reports.append(
                {
                    "route": route,
                    "model": model,
                    "condition": condition,
                    "protocol_sha256": protocol,
                    "matched_blank_condition": "blank_head" if condition.endswith("_head") else "blank",
                    "visible_future_views": "head_only" if condition.endswith("_head") else "three_camera",
                    "executed_repeats": len(items),
                    "unique_cases": len({x["case_id"] for x in items}),
                    "episode_clusters": sorted({x["episode_identity"] for x in items}),
                    "decision_groups": sorted({x["decision_group_id"] for x in items}),
                    "feasible_repeats": len(feasible),
                    "feasible_unique_cases": len({x["case_id"] for x in feasible}),
                    "retention_rate_case_mean": case_mean(feasible),
                    "harm_rate_case_mean": 1 - case_mean(feasible) if feasible else None,
                    "retained": sum(x["local_success"] for x in feasible),
                    "harmed": sum(not x["local_success"] for x in feasible),
                    "infeasible_repeats": len(infeasible),
                    "infeasible_unique_cases": len({x["case_id"] for x in infeasible}),
                    "corrected": sum(x["local_success"] for x in infeasible),
                    "correction_rate": case_mean(infeasible),
                    "paired_local_effects": pairs,
                    "confidence_interval": None,
                }
            )
        strata[stratum] = reports
    diagnostics = [
        {"path": str(p), "case_id": read(p)["case_id"], "stratum": read(p)["stratum"], "gaps": read(p)["gaps"]}
        for p in run.glob("cases/*/prepare/*/prepared.json")
        if not read(p)["passed"]
    ]
    output = {
        "run": file_ref(run / "run.json"),
        "strata": strata,
        "diagnostic_cases": diagnostics,
        "proposal_changes": proposal_changes,
        "historical_engineering_failures": [file_ref(p) for p in sorted(run.glob("cases/*/*/*/failure_*.json"))],
        "actual_scored_results": len(results),
        "excluded_engineering_only_results": [x for x in results if not x.get("comparison_eligible", True)],
        "formal_effect_comparison_passed": False,
        "interpretation": (
            "One forecast per question. Other forecasts fixed; related questions remain "
            "clustered by episode. Repeats do not increase unique-case N."
        ),
        "route_equivalence_verified": False,
        "normalized_GT_Blank_ratio": None,
        "limitations": [
            "Counts describe actual scored branches only; generated predictions are a separate phase",
            "Head-only and three-camera protocols have different matched Blank controls",
            "Small qualified case set; no population effect or confidence interval inferred",
            "Bounded observation continuation ends at first action-bearing response; no new forecast service",
            "No full-episode continuation or completed full-matrix campaign",
        ],
        "created_unix": time.time(),
    }
    write(out, output)
    return output
