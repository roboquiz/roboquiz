"""Bind the common tracking interface to a provider-independent policy."""

import copy
import hashlib
import json

from .storage import fingerprint, write_new


def configure_tracking_policy(policy, config):
    """Replace the action contract, preserving provider and context machinery."""
    from .motion_tools import motion_prompt, motion_tool_spec

    spec = motion_tool_spec(config, host_managed_output_dir=True)
    replacement = dict(
        type="function",
        function=dict(
            name=spec["name"],
            description=spec["description"],
            parameters=spec["inputSchema"],
        ),
    )
    policy.specs = [
        replacement if row["function"]["name"] == "robodojo_act" else row
        for row in policy.specs
    ]
    # The pinned prefix describes the old five-step action contract. Retain the
    # provider/context boundary but replace that prefix rather than presenting
    # contradictory action instructions to the candidate.
    markers = (
        "# Gateway backend and tool boundary",
        "# MiniMax backend and tool boundary",
    )
    marker = next((m for m in markers if m in policy.prompt), None)
    if marker is None:
        raise ValueError("Pinned policy prompt boundary is unavailable")
    provider_context = policy.prompt[policy.prompt.index(marker) :]
    provider_context = provider_context.replace(
        "using reasoning_effort=high", "using the declared provider generation settings"
    )
    embodiment = (
        "You operate dual ARX X5 arms from the original instruction, RGB, measured "
        "robot joints/EEF and this episode's public history. Positions are meters "
        "in shared environment-origin coordinates; orientations are unit wxyz "
        "quaternions of link6. Native gripper opening 0=closed,1=open is the last "
        "command, not a finger-gap/contact/grasp measurement. Both arms must be "
        "specified; hold an unused arm at its measured pose. You choose the "
        "object, coordinates, route, gripper timing, operation order and corrections. "
        "There is no automatic object localization, task planning, grasp skill, "
        "collision avoidance, private truth/reward access or learned action policy. "
        "Use task_context from the initial observation for public completion rules; "
        "where arm return is required, reserve controls to release, retract and "
        "return to the episode-start EEF poses. Native termination ends the episode. "
        "Each acknowledged native control lasts 0.04s in this configuration. "
        "Use new images and measured states to verify the effect of your commands."
    )
    policy.prompt = "\n\n".join((embodiment, motion_prompt(config), provider_context))
    # These are per-episode candidate workspace copies, not the pinned source.
    # A candidate opening its manual must see the same schema as the system prompt.
    copied_manuals = {}
    for name, content in (
        ("SKILL.md", embodiment + "\n\n" + motion_prompt(config)),
        ("context/eef_control.md", embodiment + "\n\n" + motion_prompt(config)),
    ):
        path = policy.agent / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content + "\n")
        copied_manuals[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    policy.messages[0]["content"] = policy.prompt
    policy.prompt_sha256 = hashlib.sha256(policy.prompt.encode()).hexdigest()
    (policy.audit / "PROMPT.md").write_text(policy.prompt)
    (policy.audit / "tools.json").write_text(json.dumps(policy.specs, indent=2) + "\n")
    receipt = dict(
        schema="agentbench.control-protocol.v1",
        revision="bounded-target-tracking-waypoints-v1",
        motion_config=copy.deepcopy(config),
        motion_config_sha256=fingerprint(config),
        task_planning_owner="candidate_model",
        executor_inputs="candidate_targets_and_robot_proprioception_only",
        private_object_truth_access=False,
        model_feedback="command_return_or_native_terminal; per-control evidence retained",
        current_candidate_manual_sha256=copied_manuals,
    )
    write_new(policy.output / "harness_protocol.json", receipt)
    worker_path = policy.audit / "worker.json"
    worker = json.loads(worker_path.read_text())
    worker.update(
        control_protocol=receipt,
        host_managed_output_dir=True,
        prompt_sha256=policy.prompt_sha256,
    )
    worker_path.write_text(json.dumps(worker, indent=2) + "\n")
    if policy.context_window is not None:
        original_state = policy.context_window._state

        def tracking_state(rollout):
            state = original_state(rollout)
            actions = []
            for record in getattr(rollout, "history", [])[-8:]:
                response = record.get("response") or {}
                command = {
                    key: copy.deepcopy(response[key])
                    for key in ("mode", "steps", "target", "waypoints")
                    if key in response
                }
                item = {
                    key: record[key]
                    for key in ("decision", "start_tick", "end_tick", "executed_steps")
                    if type(record.get(key)) is int
                }
                item["command"] = command
                tracking = record.get("motion_tracking") or {}
                item["motion_result"] = {
                    key: copy.deepcopy(tracking[key])
                    for key in ("stop_reason", "executed_steps", "terminal")
                    if key in tracking
                }
                actions.append(item)
            state.update(
                recent_public_actions=actions,
                motion_protocol=receipt["revision"],
                motion_config=copy.deepcopy(config),
            )
            budget = getattr(getattr(policy, "transport", None), "budget", None)
            if budget is not None:
                summary = budget.summary()
                state["episode_resources"] = {
                    key: summary[key]
                    for key in (
                        "requests_dispatched",
                        "responses_received",
                        "elapsed_seconds",
                        "remaining_seconds",
                        "accounted_input_tokens",
                        "accounted_output_tokens",
                        "cost_status",
                    )
                }
                state["episode_resources"]["remaining_requests"] = max(
                    0, budget.config["max_requests"] - summary["requests_dispatched"]
                )
            return state

        policy.context_window._state = tracking_state


def budget_prompt(config, *, motion_config=None, goal_config=None):
    """Describe resources without advising an action absent from the interface."""
    strategy = (
        "Use compact complete tool calls. The selected legacy interface accepts "
        "eef only: one explicit dual-arm target and 1..5 control steps per call. "
        "Choose each short command from the latest observation and inspect its "
        "returned images and measured robot state before deciding the next command. "
        if motion_config is None
        else "Use compact complete tool calls. Prefer a useful short waypoint plan for "
        "known free-space motion; request fresh observations for fine alignment "
        "and after gripper changes. "
    )
    if goal_config is not None:
        strategy = (
            "Use the declared goal-execution tools. Each command's steps is an "
            "upper ceiling shared by trajectory execution, settling and correction. "
            "All commands share the episode's acknowledged-control and planner quotas. "
        )
    return (
        "\nThis episode has a shared resource budget covering initial answers, "
        "all control reasoning and auxiliary/correction requests: "
        f"max_requests={config['max_requests']}, "
        f"max_elapsed_seconds={config['max_elapsed_seconds']}. "
        + strategy
        + "Resource exhaustion is recorded separately "
        "from native task success. Do not invent object locations or grasp success."
    )
