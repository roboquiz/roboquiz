"""Bind shared goal execution and pure geometry to the existing policy worker.

The worker's serial dispatch, context archive, image handling, and model history
remain authoritative.  This adapter changes the declared interface, not a
candidate's targets, task order, or manipulation decisions.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math

from .compat import load
from .geometry import vector
from .public_geometry import (
    PUBLIC_GEOMETRY_VERSION,
    dispatch_geometry,
    geometry_tool_specs,
)
from .storage import fingerprint, write_new
from .tool_contract import TOOL_CONTRACT_REVISION


GOAL_PROTOCOL_REVISION = "shared-goal-execution-public-geometry-v1"
_RETAINED_TOOLS = frozenset(
    (
        "robodojo_start",
        "robodojo_act",
        "robodojo_stop",
        "view_image",
        "read_file",
        "list_files",
        "write_file",
        "calculate",
    )
)
_BOUNDARIES = (
    "# Gateway backend and tool boundary",
    "# MiniMax backend and tool boundary",
)

_INTERFACE_NOTE = (
    "You operate the robot through this episode's shared goal-execution interface, "
    "using the task instruction, original RGB observations, measured robot self-state "
    "and your own same-episode history. The current observation's public capabilities "
    "and embodiment card define the accepted pose frame, coordinate frame, units, "
    "quaternion order, gripper command semantics, and planner collision coverage. "
    "Read those declared fields rather than assuming a TCP/flange offset or an axis "
    "convention from another robot. A commanded gripper value is a drive command; "
    "it is not a measured finger gap, contact signal, or grasp verdict. "
    "The finite goal-execution procedure reports the commanded target, planning and "
    "execution facts, physical steps and measured boundary poses. Completed planning "
    "or transport does not establish object grasp or task completion. A failed call "
    "can already have caused partial motion; use its execution record and current "
    "measurement, and never replay uncertain physical IO. The native episode "
    "termination remains authoritative. The initial task_context supplies the "
    "episode's public completion requirements. "
    "Geometry tools perform only the explicitly supplied deterministic calculation. "
    "They neither identify objects nor choose targets, grasps, paths or task order. "
    "Bind every image calculation to its observation_id and camera: calibration from "
    "a newer wrist image must not replace the named image's calibration. A pixel ray "
    "has no depth; a caller-plane or public-table intersection is not an object "
    "surface estimate. Two-view triangulation uses only caller-selected pixel "
    "correspondences and does not verify a match or report physical accuracy. "
    "goal_preview_pose renders the origin and local XYZ axes of your explicit pose "
    "on the named archived RGB; it is not a gripper CAD silhouette, grasp-quality "
    "test, collision check or reachability query. Runtime capability fields state what planning checks cover; "
    "a trajectory is not a guarantee of scene collision avoidance. "
    "goal_check_reachability performs a non-executing planner query for your supplied "
    "pose; it consumes the shared planner-query budget and does not execute, select "
    "an alternative target or reserve a plan for later motion. "
    "Use the declared tools directly. This interface exposes no free Python, code "
    "execution, shell, learned policy, object-state oracle or task-score query. "
    "One tool call is accepted per response, except two or three view_image calls "
    "may be submitted together and execute serially in their original order. "
    "Include complete declared arguments and wait for the result before the next "
    "decision. The harness records original model arguments and any explicitly "
    "declared numerical representation adjustment."
)


def _openai_spec(spec):
    return dict(
        type="function",
        function=dict(
            name=spec["name"],
            description=spec["description"],
            parameters=copy.deepcopy(spec["inputSchema"]),
        ),
    )


def _reachability_spec():
    def array(length):
        return dict(
            type="array", items=dict(type="number"), minItems=length, maxItems=length
        )

    return dict(
        type="function",
        name="goal_check_reachability",
        description=(
            "Run one non-executing planner query for one caller-selected arm pose. "
            "position is metres in the current public coordinate/pose frame. "
            "quaternion_wxyz omitted holds that arm's measured current orientation. "
            "Uses the episode's declared collision coverage and shared planner-query "
            "budget. Returns factual planner status and diagnostics, not object "
            "collision-free, grasp, or task-success proof. Executes no trajectory, "
            "does not try alternative targets, and is not automatically reused for "
            "a later motion command."
        ),
        inputSchema=dict(
            type="object",
            additionalProperties=False,
            properties=dict(
                arm=dict(type="string", enum=["left", "right"]),
                position=array(3),
                quaternion_wxyz=array(4),
            ),
            required=["arm", "position"],
        ),
    )


def _preview_spec():
    def array(length):
        return dict(
            type="array", items=dict(type="number"), minItems=length, maxItems=length
        )

    return dict(
        type="function",
        name="goal_preview_pose",
        description=(
            "Render an unexecuted, caller-supplied pose's coordinate origin and "
            "local XYZ axes onto the selected archived RGB observation using its "
            "capture-bound camera calibration. position is the pose origin in the "
            "public environment frame, quaternion_wxyz rotates local axes into "
            "that frame and is REQUIRED; no arm or orientation is guessed. Returns "
            "an overlay path for the existing view_image tool. This drawing is "
            "not gripper CAD, object detection, visibility/occlusion proof, grasp "
            "quality, collision checking, reachability, candidate ranking, or an "
            "executed robot command."
        ),
        inputSchema=dict(
            type="object",
            additionalProperties=False,
            properties=dict(
                observation_id=dict(type="string", minLength=1),
                camera=dict(
                    type="string",
                    enum=["cam_head", "cam_left_wrist", "cam_right_wrist"],
                ),
                position=array(3),
                quaternion_wxyz=array(4),
            ),
            required=["observation_id", "camera", "position", "quaternion_wxyz"],
        ),
    )


def _provider_tail(prompt):
    from .legacy_input_feedback import LEGACY_INPUT_FEEDBACK_PROMPT
    from .legacy_quaternion import LEGACY_QUATERNION_PROMPT

    marker = next((m for m in _BOUNDARIES if m in prompt), None)
    if marker is None:
        raise ValueError("Pinned policy prompt boundary is unavailable")
    tail = prompt[prompt.index(marker) :]
    tail = tail.replace(
        "using reasoning_effort=high", "using the declared provider generation settings"
    )
    for legacy_supplement in (LEGACY_INPUT_FEEDBACK_PROMPT, LEGACY_QUATERNION_PROMPT):
        tail = tail.replace(legacy_supplement, "")
    # The provider/history boundary stays; the removed analysis capability must
    # not remain advertised merely because it appeared in the pinned prefix.
    tail = "\n".join(
        line
        for line in tail.splitlines()
        if not line.startswith("Python analysis sandbox:")
    )
    return tail


def _install_handlers(policy, declared_names, geometry_names):
    original_handlers = policy._handlers
    input_error = load("hybrid_rollout.robodojo.io").InputError

    def geometry_handler(name, rollout):
        def handler(**arguments):
            try:
                return dispatch_geometry(
                    name,
                    arguments,
                    getattr(rollout, "public_observations", {}),
                    getattr(rollout, "embodiment", {}),
                )
            except ValueError as error:
                raise input_error(str(error)) from error

        return handler

    def handlers(rollout):
        # Filter implementations as well as schemas: an undeclared execute_python
        # name must not remain callable through the pinned dispatcher.
        result = {
            name: handler
            for name, handler in original_handlers(rollout).items()
            if name in declared_names
        }
        for name in geometry_names:
            result[name] = geometry_handler(name, rollout)

        def check_reachability(arm, position, quaternion_wxyz=None):
            try:
                if arm not in ("left", "right"):
                    raise ValueError("arm must be left or right")
                position = vector(position, 3)
                if quaternion_wxyz is not None:
                    quaternion_wxyz = vector(quaternion_wxyz, 4)
                    norm = math.hypot(*quaternion_wxyz)
                    if norm < 1e-12 or not math.isfinite(norm) or abs(norm - 1) > 1e-3:
                        raise ValueError("Expected finite near-unit wxyz quaternion")
                return rollout.check_reachability(
                    arm, position, quaternion_wxyz=quaternion_wxyz
                )
            except ValueError as error:
                raise input_error(str(error)) from error

        result["goal_check_reachability"] = check_reachability

        def pose_preview(observation_id, camera, position, quaternion_wxyz):
            from .goal_preview import preview_pose

            try:
                return preview_pose(
                    rollout,
                    observation_id=observation_id,
                    camera=camera,
                    position=position,
                    quaternion_wxyz=quaternion_wxyz,
                )
            except ValueError as error:
                raise input_error(str(error)) from error

        result["goal_preview_pose"] = pose_preview
        return result

    policy._handlers = handlers


def _install_state(policy, receipt, config):
    if getattr(policy, "context_window", None) is None:
        return
    original_state = policy.context_window._state

    def state(rollout):
        result = original_state(rollout)
        packet = getattr(rollout, "observation_packet", {}) or {}
        result.update(
            motion_protocol=receipt["revision"],
            goal_config=copy.deepcopy(config),
            geometry_protocol=PUBLIC_GEOMETRY_VERSION,
            embodiment=copy.deepcopy(getattr(rollout, "embodiment", {})),
            goal_capabilities=copy.deepcopy(
                getattr(rollout, "goal_capabilities", None) or {}
            ),
            public_observation_ids=list(
                getattr(rollout, "public_observations", {}).keys()
            ),
        )
        for key in (
            "observation_id",
            "public_measurements",
            "planner_calls_used",
            "planner_calls_remaining",
            "remaining_goal_native_steps",
        ):
            if key in packet:
                result[key] = copy.deepcopy(packet[key])
        # Keep only public command/execution fields. The complete raw history is
        # retained by the existing transaction archive and scoped read tools.
        recent = []
        for record in getattr(rollout, "history", [])[-8:]:
            item = {
                key: record[key]
                for key in ("decision", "start_tick", "end_tick", "executed_steps")
                if type(record.get(key)) is int
            }
            response = record.get("response") or {}
            item["command"] = {
                key: copy.deepcopy(response[key])
                for key in (
                    "mode",
                    "arm",
                    "position",
                    "quaternion_wxyz",
                    "gripper_closed",
                    "steps",
                    "target",
                    "left",
                    "right",
                )
                if key in response
            }
            goal = record.get("goal_motion") or {}
            item["goal_execution"] = {
                key: copy.deepcopy(goal[key])
                for key in (
                    "status",
                    "stop_reason",
                    "executed_steps",
                    "terminal",
                    "planning",
                    "execution",
                    "commanded",
                    "observed_before",
                    "observed_after",
                    "correction_attempts",
                    "planner_calls",
                    "resolved_target",
                    "corrections",
                    "fallback_segments",
                    "planner_calls_used",
                    "state_uncertain",
                )
                if key in goal
            }
            recent.append(item)
        result["recent_public_actions"] = recent
        budget = getattr(getattr(policy, "transport", None), "budget", None)
        if budget is not None:
            summary = budget.summary()
            result["episode_resources"] = {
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
                if key in summary
            }
            result["episode_resources"]["remaining_requests"] = max(
                0, budget.config["max_requests"] - summary["requests_dispatched"]
            )
        return result

    policy.context_window._state = state


def configure_goal_policy(policy, config):
    """Install shared schemas/handlers, preserving the pinned policy lifecycle."""
    from .goal_tools import GOAL_VERSION, goal_config, goal_prompt, goal_tool_spec

    config = goal_config(config)
    goal = goal_tool_spec(config, host_managed_output_dir=True)
    if goal["name"] != "robodojo_act":
        raise ValueError("Goal action must replace robodojo_act")
    tail = _provider_tail(policy.prompt)
    geometry = geometry_tool_specs()
    reachability = _reachability_spec()
    preview = _preview_spec()
    old_names = [row["function"]["name"] for row in policy.specs]
    if old_names.count("robodojo_act") != 1:
        raise ValueError("Expected exactly one pinned robodojo_act schema")
    specs = [
        (
            _openai_spec(goal)
            if row["function"]["name"] == "robodojo_act"
            else copy.deepcopy(row)
        )
        for row in policy.specs
        if row["function"]["name"] in _RETAINED_TOOLS
    ]
    specs.extend(_openai_spec(spec) for spec in [*geometry, reachability, preview])
    names = [row["function"]["name"] for row in specs]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate goal-interface tool names")
    prompt = "\n\n".join((_INTERFACE_NOTE, goal_prompt(config), tail))
    # Require the inherited system message rather than replacing the conversation
    # or manufacturing a fresh policy context during an episode.
    if not policy.messages or policy.messages[0].get("role") != "system":
        raise ValueError("Pinned policy system message is unavailable")
    policy.specs = specs
    policy.prompt = prompt
    policy.messages[0]["content"] = prompt
    policy.prompt_sha256 = hashlib.sha256(prompt.encode()).hexdigest()
    manuals = {}
    manual = _INTERFACE_NOTE + "\n\n" + goal_prompt(config) + "\n"
    for name in ("SKILL.md", "context/eef_control.md", "context/teacher_context.md"):
        path = policy.agent / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(manual)
        manuals[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (policy.audit / "PROMPT.md").write_text(prompt)
    (policy.audit / "tools.json").write_text(json.dumps(specs, indent=2) + "\n")
    receipt = dict(
        schema="agentbench.control-protocol.v1",
        revision=GOAL_PROTOCOL_REVISION,
        motion_version=GOAL_VERSION,
        geometry_version=PUBLIC_GEOMETRY_VERSION,
        goal_config=copy.deepcopy(config),
        goal_config_sha256=fingerprint(config),
        tools_sha256=fingerprint(specs),
        tool_contract_revision=TOOL_CONTRACT_REVISION,
        public_geometry_names=[spec["name"] for spec in geometry],
        reachability_tool="goal_check_reachability",
        pose_preview_tool="goal_preview_pose",
        task_planning_owner="candidate_model",
        executor_inputs="candidate_goal_and_robot_proprioception_with_declared_planner_coverage",
        private_object_truth_access=False,
        arbitrary_code_execution=False,
        model_feedback="command_return_or_native_terminal; per-physics-step evidence retained",
        current_candidate_manual_sha256=manuals,
    )
    write_new(policy.output / "harness_protocol.json", receipt)
    worker_path = policy.audit / "worker.json"
    worker = json.loads(worker_path.read_text())
    worker.update(
        control_protocol=receipt,
        host_managed_output_dir=True,
        prompt_sha256=policy.prompt_sha256,
        tools_sha256=receipt["tools_sha256"],
        tool_contract_revision=TOOL_CONTRACT_REVISION,
        analysis_tools=[
            name
            for name in names
            if name not in ("robodojo_start", "robodojo_act", "robodojo_stop")
        ],
        arbitrary_code_execution=False,
        analysis_sandbox=dict(
            enabled=False,
            status="not_exposed_in_goal_interface",
            host_analysis_available=bool(
                (worker.get("analysis_sandbox") or {}).get("enabled", False)
            ),
        ),
        upstream_native_tools_replaced_by="scoped file/image/notes/arithmetic; shared goal execution and deterministic public geometry",
    )
    worker_path.write_text(json.dumps(worker, indent=2) + "\n")
    _install_handlers(policy, frozenset(names), [spec["name"] for spec in geometry])
    _install_state(policy, receipt, config)
