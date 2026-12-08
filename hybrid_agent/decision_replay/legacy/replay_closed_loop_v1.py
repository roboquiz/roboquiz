"""Opt-in, hash-bound local closed loop using the native tools and transcript."""

import hashlib
import json
import os
from pathlib import Path
import time


def reference(path):
    path = Path(path)
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def terminal_reason(state, toolkit, protocol):
    report = state.get("native_now", {}).get("native_rule_report", {})
    if report.get("irreversible_failure") is not None:
        return "irreversible_failure"
    if protocol.get("action_goal") and state.get("action_step", {}).get("success"):
        return "measured_action_success"
    if protocol.get("action_goal") and state.get("action_step", {}).get("terminal"):
        return "completed_attempt_failed"
    if not protocol.get("action_goal") and state.get("local_target_achieved") is True:
        return "local_goal_achieved"
    if toolkit.finish is not None:
        return "model_finish"
    if state["actions_executed"] >= protocol["real_control_budget"]:
        return "control_budget_exhausted"
    if toolkit.turn_budget_exhausted:
        return "python_cell_budget_exhausted"
    return None


def execute_rounds(toolkit, proof, response_path, out, image_max_side, protocol_path):
    from pyrualean.openai_runtime import IMAGE_NOTE, NUDGE_TEXT, _parse_arguments, _resize_png, _tool_result_text, _Transcript
    from replay_continuation_v1 import atomic, unresolved_globals

    out, protocol_path = Path(out), Path(protocol_path)
    protocol = json.loads(protocol_path.read_text())
    assert protocol["execution_protocol"] in {
        "local_closed_loop_v1",
        "local_closed_loop_v2_five_replies",
        "local_closed_loop_v3_three_replies",
        "action_step_v1_two_plus_one",
    }
    if protocol["execution_protocol"] == "local_closed_loop_v2_five_replies":
        assert protocol["response_round_budget"] == 5
    if protocol["execution_protocol"] == "local_closed_loop_v3_three_replies":
        assert protocol["response_round_budget"] == 3
    assert proof["source_cells"] == protocol["source_python_cells"]
    assert toolkit.max_turns == protocol["effective_absolute_python_cell_ceiling"]
    transcript = _Transcript(out / "continuation_transcript")
    records, responses, round_states = [], [], []
    response_path = Path(response_path)
    waiting_deadline = time.monotonic() + protocol["wall_time_budget_s"]
    nudges_left = protocol["remaining_native_nudges"]
    state = json.loads((out / "agent_state.json").read_text())
    action_goal = None
    third_gate = None
    if protocol.get("action_goal"):
        from replay_action_step_v1 import (
            FRAMES_PER_CONTROL,
            failed_lift_completion,
            lift_attempted,
            real_call_prefix,
            third_reply_allowed,
            valid_prediction_in_reply,
        )

        goal_ref = protocol["action_goal"]
        goal_path = Path(goal_ref["path"])
        assert reference(goal_path)["sha256"] == goal_ref["sha256"]
        action_goal = json.loads(goal_path.read_text())
        assert action_goal["case_id"] == protocol["case_id"] and protocol["response_round_budget"] == 3
        anchor_step = state["clock"]["native_client_actions"][0]

        def live_inputs(current):
            samples = current["action_step"]
            observed = [
                {"derived": {"held_by": held}, "poses": {action_goal["target"]: pose}}
                for held, pose in zip(samples["held_by_control"], samples["target_pose_by_control"], strict=True)
                for _ in range(FRAMES_PER_CONTROL)
            ]
            ledger = [r.to_dict() for r in toolkit.robo._ledger.records]
            return observed, real_call_prefix(ledger, current["actions_executed"])

        def failed_attempt(current):
            if action_goal["kind"] != "grasp_and_lift":
                terminal = current["action_step"].get("terminal")
                return terminal is not None and not terminal["success"]
            if current["action_step"]["success"]:
                return False
            observed, calls = live_inputs(current)
            return failed_lift_completion(action_goal, observed, calls) is not None

        step = toolkit.env.step
        stateful = toolkit.robo._stateful
        forecast = toolkit._forecast

        def forbid_extra_control():
            current = json.loads((out / "agent_state.json").read_text())
            if current["action_step"]["success"]:
                raise RuntimeError("replay_action_step_success_stop")
            if current["action_step"].get("terminal"):
                raise RuntimeError("replay_action_step_completed_attempt_stop")

        def guarded_step(*args, **kwargs):
            forbid_extra_control()
            return step(*args, **kwargs)

        def forbid_after_attempt():
            forbid_extra_control()
            current = json.loads((out / "agent_state.json").read_text())
            if failed_attempt(current):
                raise RuntimeError("replay_action_step_completed_attempt_stop")

        def guarded_stateful(*args, **kwargs):
            if views and views.used and round_index == 1:
                raise ValueError("No real motion in the optional prediction-view response.")
            forbid_after_attempt()
            return stateful(*args, **kwargs)

        def guarded_forecast(*args, **kwargs):
            if views and views.used and round_index == 1:
                raise ValueError("No new forecast in the optional prediction-view response.")
            if final_validation_round:
                raise ValueError("No forecast is available in the final execution response.")
            forbid_after_attempt()
            try:
                return forecast(*args, **kwargs)
            except Exception as error:
                from replay_branch_forecast_v1 import BranchForecastUnavailable

                if isinstance(error, BranchForecastUnavailable):
                    atomic(out / "branch_forecast_engineering_gap.json",dict(round=round_index,error=str(error)))
                raise

        toolkit.env.step = guarded_step
        toolkit.robo._stateful = guarded_stateful
        toolkit._forecast = guarded_forecast
    if __package__:
        from .replay_action_validations_v1 import DIAGNOSTIC, PILOT, FINAL_PROMPT, PairedViews
    else:
        from replay_action_validations_v1 import DIAGNOSTIC, PILOT, FINAL_PROMPT, PairedViews
    validation = protocol.get("isolated_validation", {}).get("kind")
    views = None
    retained = None
    if validation == DIAGNOSTIC and protocol["isolated_validation"].get("retained_observations"):
        from replay_retained_observations_v1 import RetainedObservations

        retained = RetainedObservations(toolkit, out, protocol)
    first_forecast_requested = False
    if validation == PILOT:
        from pyrualean_forecast.native_forecast import ForecastRequest
        views = PairedViews(toolkit, ForecastRequest, out / "agent_state.json")
        views.install()
    reason = terminal_reason(state, toolkit, protocol)
    for round_index in range(1, protocol["response_round_budget"] + 1):
        if reason is not None:
            break
        if retained and round_index == 3:
            retained.close()
        before = state["actions_executed"]
        final_validation_round = (
            validation == DIAGNOSTIC and round_index == 3
            or validation == PILOT and (round_index == 3 or round_index == 2 and first_forecast_requested)
        )
        if views:
            views.round = round_index
        forecasts_before = toolkit.calls_used
        response = json.loads(response_path.read_text())
        assert response["status"] == 200
        responses.append(reference(response_path))
        message = response["response"]["choices"][0]["message"]
        calls = message.get("tool_calls") or []
        assistant = {"role": "assistant", "content": message.get("content") or ""}
        if calls:
            assistant["tool_calls"] = calls
        transcript.add(assistant)
        pending_images, image_sources = [], []
        for call_index, call in enumerate(calls):
            func = call["function"]
            args, argument_error = _parse_arguments(func["arguments"])
            if reason is not None:
                skipped = dict(not_executed=True, stop_reason=reason)
                records.append(
                    dict(
                        round=round_index,
                        call_id=call["id"],
                        name=func["name"],
                        arguments=args,
                        result=skipped,
                        skipped_after_terminal=True,
                    )
                )
                transcript.add({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(skipped)})
                continue
            if argument_error:
                error = {"error": argument_error}
                records.append(dict(round=round_index, call_id=call["id"], name=func["name"],
                                    arguments=func["arguments"], result=error, native_arguments_rejected=True))
                transcript.add({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(error)})
                continue
            if final_validation_round and (call_index or func["name"] not in {"python", "finish"}):
                skipped = dict(not_executed=True, validation_rule="one final execution or abandonment cell")
                records.append(dict(round=round_index, call_id=call["id"], name=func["name"], arguments=args,
                                    result=skipped))
                transcript.add({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(skipped)})
                continue
            if views:
                views.view_allowed = round_index == 1 and len(calls) == 1 and func["name"] == "python"
            if func["name"] == "python":
                missing = unresolved_globals(str(args.get("code", "")), proof["unresolved_bindings"], toolkit._globals)
                if missing:
                    raise ValueError("unresolved original Python bindings: " + repr(sorted(missing)))
            result = toolkit.execute_tool(func["name"], args)
            if (out / "branch_forecast_engineering_gap.json").exists():
                raise RuntimeError("Unqualified branch forecast, preserve the policy prefix")
            records.append(
                dict(round=round_index, call_id=call["id"], name=func["name"], arguments=args, result=result.result)
            )
            if action_goal and "the evaluation client did not answer in 600 s" in result.result.get("exception", ""):
                client = out / "robodojo_eval_client.log"
                if client.is_file():
                    with client.open("rb") as stream:
                        stream.seek(max(0, client.stat().st_size - 300000))
                        lines = stream.read().decode("utf-8", "replace").splitlines()
                    crashes = [line for line in lines if str(out) in line
                               and "Segmentation fault (core dumped)" in " ".join(line.split())]
                    if crashes:
                        atomic(out / "client_crash_tools.json", records)
                        atomic(out / "client_crash_before_continuation.json", dict(
                            round=round_index, call_id=call["id"], client=reference(client),
                            response=responses[-1], crash_line=crashes[-1]))
                        raise RuntimeError("Native evaluation client crashed during tool execution")
            transcript.add({"role": "tool", "tool_call_id": call["id"], "content": _tool_result_text(result)})
            names, images = result.result.get("images") or [], []
            for position, data in enumerate(result.images):
                label = names[position] if position < len(names) else f"image_{position}"
                png, _ = _resize_png(data, image_max_side)
                images.append((label if label.endswith(".png") else label + ".png", png))
            if images:
                image_sources.append(f"{call['id']} ({', '.join(name for name, _ in images)})")
                pending_images.extend(images)
            state = json.loads((out / "agent_state.json").read_text())
            reason = terminal_reason(state, toolkit, protocol)
            if action_goal and reason is None and failed_attempt(state):
                reason = "completed_attempt_failed"
        (out / "executed_tools.json").write_text(json.dumps(records, indent=2, default=str))
        if pending_images:
            transcript.add(
                {"role": "user", "content": IMAGE_NOTE.format(sources="; ".join(image_sources))}, pending_images
            )
        state = json.loads((out / "agent_state.json").read_text())
        state_path = out / "closed_loop_states" / f"round_{round_index:02d}.json"
        state_path.parent.mkdir(exist_ok=True)
        atomic(state_path, state)
        round_states.append(
            dict(
                round=round_index,
                real_controls_before=before,
                real_controls_after=state["actions_executed"],
                state=reference(state_path),
                python_cell_index=toolkit._cell_index,
                forecast_calls_used=toolkit.calls_used,
                forecast_windows_used=toolkit.windows_used,
            )
        )
        reason = reason or terminal_reason(state, toolkit, protocol)
        if views and round_index == 1:
            first_forecast_requested = toolkit.calls_used > forecasts_before
        if action_goal and round_index == 2:
            prediction = None
            attempted = None
            if reason is None:
                prediction = valid_prediction_in_reply(
                    out,
                    forecasts_before,
                    toolkit.calls_used,
                    anchor_step + state["actions_executed"],
                    pending_images,
                )
                if prediction:
                    if action_goal["kind"] != "grasp_and_lift":
                        attempted = state["action_step"]["attempted"]
                    else:
                        observed, calls = live_inputs(state)
                        attempted = lift_attempted(observed, calls, action_goal)
                    if attempted is None:
                        raise ValueError("Cannot determine if the action was attempted before a third reply")
            grant = not final_validation_round and third_reply_allowed(
                round_index,
                valid_new_prediction=prediction is not None,
                attempted=attempted,
                terminal=reason is not None,
            )
            third_gate = dict(
                granted=grant,
                forecast=prediction,
                action_attempted=attempted,
                controls=state["actions_executed"],
                round=round_index,
            )
            if validation == DIAGNOSTIC and not grant and reason is None:
                third_gate["diagnostic_execution_opportunity"] = True
            elif not grant and reason is None:
                reason = "action_reply_budget_exhausted"
        if reason is None and round_index == protocol["response_round_budget"]:
            reason = "round_budget_exhausted"
        diagnostic_opened_after_empty_second = (
            validation == DIAGNOSTIC and round_index == 2 and third_gate.get("diagnostic_execution_opportunity")
        )
        if reason is None and not calls and not diagnostic_opened_after_empty_second:
            if nudges_left == 0:
                reason = "no_tool_calls"
            else:
                nudges_left -= 1
                transcript.add({"role": "user", "content": NUDGE_TEXT})
        if reason is not None:
            break
        if os.environ.get("PYRUALEAN_REPLAY_GROUPED_NO_NEW_REQUEST") == "1":
            raise RuntimeError("Same-scene probe needs a continuation beyond its retained replies")
        if validation == PILOT and (round_index == 2 or round_index == 1 and first_forecast_requested):
            transcript.add({"role": "user", "content": FINAL_PROMPT})
        mailbox = out / "continuation" / f"round_{round_index + 1:02d}"
        mailbox.mkdir(parents=True, exist_ok=False)
        atomic(
            mailbox / "outbox.json",
            dict(
                next_round=round_index + 1,
                messages=transcript.recorded,
                responses=responses,
                actions_executed=state["actions_executed"],
                python_cell_index=toolkit._cell_index,
                persistent_native_toolkit=True,
                execution_protocol=protocol["execution_protocol"],
                protocol=reference(protocol_path),
                state_after_round=reference(state_path),
                round_states=round_states,
                action_third_reply_gate=third_gate,
            ),
        )
        while not (mailbox / "inbox.json").exists():
            if (mailbox / "parity_gap.json").is_file():
                raise RuntimeError("Grouped continuation differs from the retained cold request")
            if time.monotonic() > waiting_deadline:
                raise TimeoutError("Bounded local closed-loop controller did not reply")
            time.sleep(1)
        inbox = json.loads((mailbox / "inbox.json").read_text())
        response_path = Path(inbox["response"]["path"])
        assert reference(response_path)["sha256"] == inbox["response"]["sha256"]
    if views:
        views.close()
        atomic(out / "prediction_view_audit.json", dict(views=views.records,
               first_round_forecast=first_forecast_requested, stop_reason=reason))
    atomic(
        out / "continuation_record.json",
        dict(
            enabled=True,
            execution_protocol=protocol["execution_protocol"],
            protocol=reference(protocol_path),
            rounds=len(responses),
            responses=responses,
            stop_reason=reason,
            messages=transcript.recorded,
            round_states=round_states,
            image_max_side=image_max_side,
            native_message_serializer=True,
            forced_scoring_tail_controls=0,
            action_third_reply_gate=third_gate,
            remaining_native_nudges=nudges_left,
        ),
    )
    return records, reason, len(responses)
