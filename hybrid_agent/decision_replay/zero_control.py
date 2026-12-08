"""Validate a measured, bounded no-control decision without inventing motion."""

from pathlib import Path

from .common import file_ref, read, require, verify


def validate(branch, result, anchor, tools, *, reviewed_policy_exceptions=None, reviewed_policy_rejections=None):
    branch = Path(branch)
    decision = result["decision"]
    state = decision["simulator_state"]
    require(result["status"] == "completed" and result["mode"] == "agent", "Incomplete policy branch")
    require(state["actions_executed"] == 0, "No-control classification cannot contain motion")
    require(state["native_before"] == state["native_now"], "Native task changed without accounted controls")
    require(state["clock"]["native_client_actions"] == anchor["native_client_actions"], "No-control clock drift")
    require(state["native_now"]["task_tick"] == anchor["task_tick"], "No-control task tick drift")
    require(tools == decision["tools"], "Recorded tools differ from the completed branch")
    reviewed = reviewed_policy_exceptions or {}
    rejected = reviewed_policy_rejections or {}
    require(
        not any((x["result"].get("error") and rejected.get(x["call_id"]) != x["result"]["error"]) or
                (x["result"].get("exception") and reviewed.get(x["call_id"]) != x["result"]["exception"])
                for x in tools),
        "Tool failure needs separate policy/engineering diagnosis",
    )
    require(read(branch / "scoring_observation_tail.json") == [], "A no-control decision cannot have a scoring tail")
    ledger = read(branch / "native_call_ledger.json")
    require(not any((x.get("env_steps") or 0) != 0 for x in ledger), "Ledger contains unaccounted motion")
    record = read(branch / "continuation_record.json")
    closed = record.get("execution_protocol") in {
        "local_closed_loop_v1",
        "local_closed_loop_v2_five_replies",
        "local_closed_loop_v3_three_replies",
        "action_step_v1_two_plus_one",
    }
    if closed:
        verify(record["protocol"])
        protocol = read(record["protocol"]["path"])
        maximum = protocol["response_round_budget"]
    else:
        maximum = 4
    require(record["enabled"] and (0 if closed else 1) <= record["rounds"] <= maximum, "No frozen continuation budget")
    require(record["rounds"] == decision["response_rounds"] == len(record["responses"]), "Response count differs")
    require(record["stop_reason"] == decision["stop_reason"], "Stop reason differs")
    calls, finishes = [], []
    for ref in record["responses"]:
        verify(ref)
        response = read(ref["path"])
        require(response["status"] == 200, "No actual model response")
        choice = response["response"]["choices"][0]
        finishes.append(choice["finish_reason"])
        calls.extend(x["id"] for x in choice["message"].get("tool_calls") or [])
    require(calls == [x["call_id"] for x in tools], "Not all returned tools were executed")
    stop = record["stop_reason"]
    allowed = {"model_finish", "no_tool_calls", "round_budget_exhausted"}
    if closed:
        allowed |= {
            "local_goal_achieved",
            "irreversible_failure",
            "python_cell_budget_exhausted",
            "action_reply_budget_exhausted",
        }
    require(stop in allowed, "Unreviewed stop reason")
    if stop == "action_reply_budget_exhausted":
        require(closed and protocol.get("action_goal") and record["rounds"] == 2, "Wrong two-reply terminal")
    if stop == "round_budget_exhausted":
        require(record["rounds"] == maximum, "Observation budget stopped early")
    if not finishes:
        require(
            closed and not tools and stop in {"local_goal_achieved", "irreversible_failure"}, "Missing model response"
        )
        require(
            state.get("local_target_achieved") is True
            or state["native_now"].get("native_rule_report", {}).get("irreversible_failure") is not None,
            "Unproven terminal anchor",
        )
        category = "already_terminal_at_frozen_anchor"
    elif finishes[-1] == "length":
        category = "output_token_budget_exhausted_without_control"
    elif stop == "round_budget_exhausted":
        category = "observation_round_budget_exhausted_without_control"
    else:
        require(finishes[-1] in {"stop", "tool_calls"}, "Unreviewed model finish")
        category = "model_stopped_without_control"
    return dict(
        category=category,
        response_rounds=record["rounds"],
        stop_reason=stop,
        finish_reasons=finishes,
        actual_controls=0,
        actual_tool_calls=len(tools),
        native_task_unchanged=True,
        additional_budget_or_model_requests=False,
        continuation=file_ref(branch / "continuation_record.json"),
    )
