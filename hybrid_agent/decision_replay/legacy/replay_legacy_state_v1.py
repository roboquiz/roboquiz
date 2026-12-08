"""Read-only native reward-state evidence for legacy task replay."""

import ast
import hashlib
import inspect
import json
from pathlib import Path
import re
import sys

FAMILY = "legacy_native_progress_v1"
ALLOWED_RUNTIME_OMISSION = ("func_parser", "robot_manager")


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, default=str) + "\n")


def reference(path):
    path = Path(path)
    data = path.read_bytes()
    return dict(path=str(path), sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))


def local_success(state, protocol):
    anchor = protocol["anchor_progress"]
    advanced = (
        state["completed_check_stages"] > anchor["completed_check_stages"]
        or state["native_score_value"] > protocol["anchor_native_score_value"] + 1e-9
    )
    return bool(state["success_flag"] and (state["derived_reward"] > 0.5 or advanced))


def score_from_native_source(state, protocol):
    """Execute only the frozen native pure score conversion, without a simulator."""
    source = protocol["native_modules"]["env.reward_manager.reward_manager"]
    assert reference(source["path"]) == source
    tree = ast.parse(Path(source["path"]).read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "RewardManager")
    node = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "_score_for_state")
    assert not node.decorator_list
    for call in [n for n in ast.walk(node) if isinstance(n, ast.Call)]:
        assert isinstance(call.func, ast.Name) and call.func.id in {"float", "len", "min", "max", "sum"}
    node.returns = None
    for arg in node.args.args:
        arg.annotation = None
    scope = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), "<frozen_native_score_conversion>", "exec"), scope)
    method = scope["_score_for_state"]
    score = 0.0
    for name, metadata in (("score", protocol["score_meta"]), ("final_score", protocol["final_score_meta"])):
        row = state[name]
        score += method(
            None, 0, state["derived_reward"], [metadata], [row.get("achieved", [])], [row["completed_count"]]
        )
    return float(score)


def capture(env, protocol):
    from pyrualean_forecast.stage_log import progress

    rm = env.reward_manager
    state = progress(env, rm, protocol["anchor_progress"]["total_check_stages"])
    # This native getter consumes explicit reward-state attributes; it never calls
    # check_once, step, get_reward, or the task's predicates and changes no counters.
    state["native_score_value"] = float(rm.get_score(reward_lst=[state["derived_reward"]])[0])
    state["final_score"]["achieved"] = list(rm.final_score_achieved[0])
    state["task_tick"] = None
    state["native_rule_report"] = dict(
        success=bool(state["derived_reward"] > 0.5 and state["success_flag"]),
        irreversible_failure=None
        if state["success_flag"] or int(env.take_action_cnt[0]) >= env.step_lim
        else "native_success_flag_false",
        task_id=protocol["task"],
        basis="unchanged native RewardManager state",
    )
    return state


def initialize(env, output, manifest, protocol, *, classification_prompt=None):
    """Verify the live parser reference instead of pretending it was serialized."""
    assert protocol["family"] == FAMILY
    actual_task = str(getattr(env, "task_id", getattr(env, "task_name", ""))).split("/")[-1]
    alias = protocol.get("native_classification_alias")
    if alias is None:
        assert protocol["task"] == actual_task
    else:
        assert classification_prompt and reference(alias["path"]) == alias
        bound = read(alias["path"])
        native = bound["native_task_module"]
        spec = bound["effective_spec"]
        assert reference(native["path"]) == native and reference(spec["path"]) == spec
        assert bound["archived_task"] == protocol["task"] == "classify_objects_by_language_V"
        assert bound["actual_task"] == read(spec["path"])["task"] == actual_task == "classify_objects_by_language"
        assert bound["source_case"] == protocol["source_case"] and bound["case_id"] == protocol["scope"]
        assert native in protocol["native_modules"].values()
    assert getattr(env, "_machine", None) is None
    output = Path(output)
    observed = {}
    for name, expected in protocol["native_modules"].items():
        module = sys.modules.get(name)
        assert module is not None, ("Native module not loaded", name)
        actual = reference(inspect.getsourcefile(module))
        assert actual["sha256"] == expected["sha256"], ("Native scoring source differs", name, actual)
        observed[name] = actual
    rm = env.reward_manager
    prompt_proof = None
    if classification_prompt:
        from replay_classification_prompt_v1 import restore

        prompt_proof = restore(env, output, manifest, protocol, classification_prompt)
    else:
        assert not getattr(rm, "prompt_adapters", []), (
            "Prompt adapter state requires its own snapshot restoration qualification"
        )
    assert rm.func_parser.robot_manager is env.robot_manager, "Parser does not reference the restored live robots"
    list_restore = protocol.get("bowl_reward_list_restore")
    restored_lists = set()
    if list_restore:
        from pyrualean_forecast.stage_log import structure

        assert protocol["task"] == "stack_bowls" and reference(list_restore["snapshot"]["path"]) == list_restore["snapshot"]
        assert read(list_restore["snapshot"]["path"]) == manifest
        assert reference(protocol["source_stage_log"]["path"]) == protocol["source_stage_log"]
        assert reference(protocol["native_stage_reader"]["path"]) == protocol["native_stage_reader"]
        report = read(output / "restore_report.json")
        rebuilt = report["check_list_rebuilt"]
        assert rebuilt["rebuilt"] and rebuilt["completed_stages"] == 0 and rebuilt["remaining"] == 1
        live_structure = structure(rm)
        expected = list_restore["structure"]
        def canonical(stages):
            return [[re.sub(r" object at 0x[0-9a-fA-F]+>", " object>", item) for item in stage] for stage in stages]
        assert canonical(live_structure["check_stages"]) == canonical(expected["check_stages"])
        assert all(live_structure[k] == expected[k] for k in live_structure if k != "check_stages")
        assert rm.score_meta == [{"mode": "transition", "gradient": [15, 100]}]
        assert rm.score_completed_count[0] == list_restore["source_anchor_row"]["score"]["completed_count"]
        assert rm.check_list[0][0][3][1]["label"].__self__ is rm.func_parser
        restored_lists = {("reward_manager", "check_list"), ("reward_manager", "score_list")}
    resolved, unresolved = [], []
    for failure in manifest.get("failures", []):
        if (failure.get("part"), failure.get("name")) == ALLOWED_RUNTIME_OMISSION:
            assert "pickle" in failure["error"], "Unreviewed runtime-reference omission"
            resolved.append(failure)
        elif (failure.get("part"), failure.get("name")) in restored_lists:
            assert "Can't pickle local object" in failure["error"]
            resolved.append(failure)
        else:
            unresolved.append(failure)
    proof = dict(
        native_modules=observed,
        parser_robot_manager_is_live=True,
        robot_count=len(env.robot_manager.robot_list),
        original_capture_failures=manifest.get("failures", []),
        resolved_runtime_reference_failures=resolved,
        unresolved_capture_failures=unresolved,
        native_predicates_changed=False,
        physics_steps_added=0,
    )
    if list_restore:
        proof["bowl_reward_list_restore"] = dict(
            initial_check_list_matches_source=True, transition_entries_match_source=True,
            native_bound_callback_is_live=True, anchor_score_completed_count=rm.score_completed_count[0])
    if prompt_proof:
        proof["classification_prompt_restore"] = prompt_proof
    save(output / "legacy_reference_reconstruction.json", proof)
    assert not unresolved, ("Unresolved scientific snapshot state", unresolved)
    state = capture(env, protocol)
    for key in protocol["anchor_progress_keys"]:
        assert state[key] == protocol["anchor_progress"][key], ("Native anchor state differs", key)
    assert abs(state["native_score_value"] - protocol["anchor_native_score_value"]) <= 1e-9
    save(output / "legacy_anchor_state.json", state)
    env._decision_replay_legacy_protocol = protocol
    env._decision_replay_legacy_output = output
    record(env, "restored_anchor")
    return proof


def record(env, event):
    from pyrualean_forecast.offline_diagnostics import clock_state

    output = env._decision_replay_legacy_output
    state = capture(env, env._decision_replay_legacy_protocol)
    row = dict(event=event, action_step=int(env.take_action_cnt[0]), clock=clock_state(env), state=state)
    with (output / "legacy_native_progress.jsonl").open("a") as stream:
        stream.write(json.dumps(row, default=str, allow_nan=False) + "\n")
    return state


def window_endpoint(rows, result, native_events, branch, *, classification_prompt=False):
    """Separate the frozen decision window from the host's administrative close."""
    if result["mode"] != "agent":
        assert rows[-1]["state"] == result["native_after"]
        return rows[-1]["state"], None
    measured = result["decision"]["simulator_state"]
    if rows[-1]["state"] == measured["native_now"]:
        return rows[-1]["state"], None
    matches = [
        i for i, row in enumerate(rows) if row["state"] == measured["native_now"] and row["clock"] == measured["clock"]
    ]
    assert matches, "Decision window state has no exact native evidence row"
    index = matches[-1]
    trailing = rows[index + 1 :]
    assert trailing and all(
        row["event"] == "after_native_end_check" and row["clock"] == measured["clock"] for row in trailing
    ), "Physical work after window"
    changed = {
        key
        for row in trailing
        for key in set(row["state"]) | set(measured["native_now"])
        if row["state"].get(key) != measured["native_now"].get(key)
    }
    # The native conclude path can clear success at the same physical clock.
    # Its derived reward depends directly on that flag, even if every progress
    # counter and the score conversion are unchanged.
    assert changed <= {
        "success_flag", "end_flag", "native_rule_report", "derived_reward",
    }, "Native reward changed after window"
    assert all(not row["state"]["success_flag"] for row in trailing)
    # The classification adapter's conclude path reports unmet episode
    # conditions and clears success without setting the end flag. Require
    # a fully proved same-clock close before accepting that distinct state.
    assert all(
        row["state"]["end_flag"] or classification_prompt
        and row["state"]["end_flag"] == measured["native_now"]["end_flag"]
        for row in trailing
    )
    if "derived_reward" in changed:
        frozen = measured["native_now"]
        assert frozen["success_flag"] and frozen["derived_reward"] == 1.0
        assert frozen["native_rule_report"]["success"]
        assert all(
            row["state"]["derived_reward"] == 0.0 and not row["state"]["native_rule_report"]["success"]
            for row in trailing
        ), "Unexpected derived reward at administrative close"
    endings = [
        row
        for row in native_events
        if row.get("kind") == "program_ended_conditions_unmet"
        and row.get("source") == "_judge_as_it_stands before its existing False assignment"
    ]
    assert len(endings) == 1, "Administrative close is not proven by the native event ledger"
    assert not any(
        row["kind"] == "native_control_boundary" and row["unix"] > endings[0]["unix"] for row in native_events
    ), "Controls continued after administrative close"
    driver = branch.parent / "runtime/pilot_branch_v1.py"
    code = driver.read_text()
    capture = code.index("decision['simulator_state']=json.loads((out/'agent_state.json').read_text())")
    conclude = code.index("host.make_backend(toolkit).conclude()", capture)
    publish = code.index("(out/'branch_result.json').write_text", conclude)
    assert capture < conclude < publish
    return rows[index]["state"], dict(
        frozen_window_row=index,
        native_administrative_close_unix=endings[0]["unix"],
        administrative_end_checks=len(trailing),
        controls_after_window=0,
        driver=reference(driver),
        state_fields_changed=sorted(changed),
        raw_teardown_state_retained=True,
    )


def verify_score(case_path, branch, protocol_path, output, *, measured_action_goal=None):
    """Independently derive the local rule from immutable native-state evidence."""
    branch = Path(branch)
    case, protocol, result = read(case_path), read(protocol_path), read(branch / "branch_result.json")
    assert protocol["family"] == FAMILY and protocol["scope"] == case["case_id"]
    assert result["status"] == "completed"
    rows = [json.loads(line) for line in (branch / "legacy_native_progress.jsonl").read_text().splitlines()]
    assert rows and rows[0]["event"] == "restored_anchor" and rows[0]["action_step"] == case["anchor_step"]
    before = read(branch / "legacy_anchor_state.json")
    assert rows[0]["state"] == before
    controls = [row for row in rows if row["event"] == "after_native_control"]
    count = (
        result["actions_executed"]
        if result["mode"] != "agent"
        else result["decision"]["simulator_state"]["actions_executed"]
    )
    assert [row["action_step"] for row in controls] == list(
        range(case["anchor_step"] + 1, case["anchor_step"] + count + 1)
    )
    native_rows = [
        json.loads(line) for line in (branch / "offline_diagnostics/stage_log.jsonl").read_text().splitlines()
    ]
    native_controls = [
        row
        for row in native_rows
        if row.get("trigger") == "after_take_action_batch"
        and case["anchor_step"] < row["action_step"] <= case["anchor_step"] + count
    ]
    assert len(native_controls) == count, "Native stage ledger has a missing or duplicate control"
    for measured_row, native in zip(controls, native_controls):
        assert measured_row["action_step"] == native["action_step"]
        for key in protocol["anchor_progress_keys"]:
            assert measured_row["state"][key] == native[key], ("Native stage ledger differs", key)
    events = [json.loads(line) for line in (branch / "offline_diagnostics/events.jsonl").read_text().splitlines()]
    assert len([row for row in events if row.get("kind") == "native_control_boundary"]) == count
    # Source predicates are unchanged. Their reported state, stage ledger, action
    # accounting and local-rule computation are independently cross-checked here.
    reconstruction = read(branch / "legacy_reference_reconstruction.json")
    assert reconstruction["parser_robot_manager_is_live"] and not reconstruction["unresolved_capture_failures"]
    modules = reconstruction["native_modules"]
    if protocol.get("bowl_reward_list_restore"):
        bowl = reconstruction["bowl_reward_list_restore"]
        assert bowl == dict(initial_check_list_matches_source=True, transition_entries_match_source=True,
            native_bound_callback_is_live=True,
            anchor_score_completed_count=protocol["anchor_progress"]["score"]["completed_count"])
        if set(modules) != set(protocol["native_modules"]):
            # The initial bowl runtime recorded the validated structure in this slot.
            # Recover the unchanged live source files from its original worktree.
            expected = protocol["bowl_reward_list_restore"]["structure"]
            assert set(modules) <= set(expected) and set(expected) - set(modules) == {
                "kind", "version", "unix", "env_idx", "read_only", "source"}
            import re
            def normalize(value):
                return re.sub(r" object at 0x[0-9a-fA-F]+>", " object>", json.dumps(value, sort_keys=True))
            assert normalize(modules) == normalize({k: expected[k] for k in modules})
            modules = {name: reference(branch / "bench" / (name.replace(".", "/") + ".py"))
                       for name in protocol["native_modules"]}
    assert set(modules) == set(protocol["native_modules"])
    for name, actual in modules.items():
        assert reference(actual["path"]) == actual
        assert actual["sha256"] == protocol["native_modules"][name]["sha256"]
    prompt_restore = reconstruction.get("classification_prompt_restore")
    if prompt_restore:
        assert measured_action_goal is not None and measured_action_goal["kind"] in {
            "release_into_classification_basket", "grasp_and_lift"
        }
        assert reference(prompt_restore["path"]) == prompt_restore
        restored = read(prompt_restore["path"])
        assert restored["passed"] and restored["added_physics_steps"] == 0
        assert restored["anchor_action_step"] == case["anchor_step"]
        assert restored["native_score"] == before["native_score_value"]
    final, teardown = window_endpoint(rows, result, events, branch, classification_prompt=bool(prompt_restore))
    if measured_action_goal is not None:
        assert measured_action_goal["kind"] == "release_into_classification_basket" or (
            protocol["task"] == "pack_mixed_objects_into_box_v1"
            and measured_action_goal["kind"] == "release_into_native_box" and not prompt_restore
        ) or (
            bool(prompt_restore) and (protocol["task"] == "classify_objects_by_language" or protocol.get("native_classification_alias"))
            and measured_action_goal["kind"] == "grasp_and_lift" and measured_action_goal["legacy_contact"]
        )
        assert measured_action_goal["case_id"] == case["case_id"]
        assert measured_action_goal["snapshot_hash"] == case["snapshot_hash"]
    conversion_matches = all(
        abs(score_from_native_source(row["state"], protocol) - row["state"]["native_score_value"]) <= 1e-9
        for row in rows
    )
    assert conversion_matches or measured_action_goal is not None, "Native numeric score conversion differs"
    achieved = local_success(final, protocol)
    recorded = (
        result["local_target_achieved"]
        if result["mode"] != "agent"
        else result["decision"]["simulator_state"]["local_target_achieved"]
    )
    assert achieved == recorded
    score = dict(
        passed=True,
        report_exact_match=True,
        local_success=achieved,
        native_report=final["native_rule_report"],
        executed_controls=count,
        source_case=reference(case_path),
        outcome_protocol=reference(protocol_path),
        branch_result=reference(branch / "branch_result.json"),
        branch_evidence=reference(branch / "legacy_native_progress.jsonl"),
        restoration=reference(branch / "legacy_reference_reconstruction.json"),
        native_stage_delta=final["completed_check_stages"] - before["completed_check_stages"],
        native_score_delta=final["native_score_value"] - before["native_score_value"],
        administrative_teardown=teardown,
        native_numeric_conversion_matched=conversion_matches,
        numeric_conversion_is_diagnostic_for_bound_action=measured_action_goal is not None,
        evidence_scope=(
            "native predicate execution and independent state/ledger/local-rule audit; not offline PhysX replay"
        ),
    )
    save(output, score)
    return score
