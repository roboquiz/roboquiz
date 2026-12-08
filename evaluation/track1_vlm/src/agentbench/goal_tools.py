"""Bounded execution of model-authored goals through a shared robot planner.

The model chooses its arm, target, task order and gripper timing.  The executor
only plans to that pose, optionally subdivides that same line, and measures the
effect of acknowledged controls.  A lost acknowledgement is never replayed.
"""

from __future__ import annotations

import copy
import json
import math
import time

import numpy as np

from .compat import load
from .motion_tools import ARMS, _errors, _measured, _rotation_error
from .resources import BudgetExceeded
from .runtime.goal_frames import matrix_pose, pose_matrix


GOAL_VERSION = "agentbench.goal-motion.v1"
DEFAULT_GOAL_CONFIG = dict(
    max_command_steps=200,
    native_control_step_limit=500,
    max_fallback_segments=8,
    fallback_segment_m=0.10,
    max_corrections=2,
    position_tolerance_m=0.003,
    rotation_tolerance_rad=0.03,
    settle_steps=2,
    max_planner_calls_per_command=12,
    max_planner_calls_per_episode=64,
    stall_steps=12,
    stall_min_progress_m=0.0001,
    max_fine_steps=5,
    max_gripper_steps=5,
    fine_translation_limit_m=0.05,
    fine_rotation_limit_rad=0.35,
    quaternion_norm_tolerance=0.001,
)


class GoalPlannerFailure(RuntimeError):
    """A planner/backend failure, never a model task failure or retry request."""

    def __init__(self, category):
        self.category = f"goal_{category}"
        super().__init__(self.category)


def goal_config(config=None):
    """Validate and freeze executor limits independently of planner settings."""
    config = {} if config is None else dict(config)
    if set(config) - set(DEFAULT_GOAL_CONFIG):
        raise ValueError("Unknown goal configuration field")
    result = dict(DEFAULT_GOAL_CONFIG, **config)
    integer_fields = {
        "max_command_steps",
        "native_control_step_limit",
        "max_fallback_segments",
        "max_corrections",
        "settle_steps",
        "max_planner_calls_per_command",
        "max_planner_calls_per_episode",
        "stall_steps",
        "max_fine_steps",
        "max_gripper_steps",
    }
    for name, value in result.items():
        if name in integer_fields:
            minimum = 0 if name == "max_corrections" else 1
            if type(value) is not int or value < minimum:
                raise ValueError(f"Invalid goal limit: {name}")
        elif type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid goal limit: {name}")
    if result["max_corrections"] > 2:
        raise ValueError("At most two same-target corrections are supported")
    if result["max_command_steps"] > result["native_control_step_limit"]:
        raise ValueError("Command limit exceeds episode native control limit")
    if result["settle_steps"] > result["max_command_steps"]:
        raise ValueError("Settle count exceeds command limit")
    if result["max_fine_steps"] > 5 or result["max_gripper_steps"] > 5:
        raise ValueError("Fine and gripper commands preserve the five-step limit")
    if (
        result["max_planner_calls_per_command"]
        > result["max_planner_calls_per_episode"]
    ):
        raise ValueError("Command planner limit exceeds episode planner limit")
    return result


def _object(properties, required=None):
    return dict(
        type="object",
        additionalProperties=False,
        properties=properties,
        required=list(properties) if required is None else list(required),
    )


def goal_tool_spec(config=None, host_managed_output_dir=True):
    """Use the existing action envelope with explicit single-arm goal modes."""
    cfg = goal_config(config)
    vector = lambda size: dict(
        type="array", items=dict(type="number"), minItems=size, maxItems=size
    )
    response = _object(
        dict(
            request_id=dict(type="string"),
            reason=dict(type="string", minLength=1),
            mode=dict(type="string", enum=["reach", "fine", "gripper", "hold"]),
            arm=dict(type="string", enum=list(ARMS)),
            steps=dict(type="integer", minimum=1, maximum=cfg["max_command_steps"]),
            position=dict(
                vector(3),
                description="Required only for reach/fine; metres in environment_origin.",
            ),
            quaternion_wxyz=dict(
                vector(4),
                description="Optional only for reach/fine. Omit to preserve command-start orientation; norm error <=0.001 is normalized.",
            ),
            gripper_closed=dict(
                type="boolean",
                description="Required only for gripper; omit in all other modes.",
            ),
        ),
        required=["request_id", "reason", "mode", "arm", "steps"],
    )
    properties = dict(observation_path=dict(type="string"), response=response)
    if not host_managed_output_dir:
        properties["output_dir"] = dict(type="string")
    return dict(
        type="function",
        name="robodojo_act",
        inputSchema=_object(properties),
        description="Execute a model-selected arm/pose with reach, bounded fine motion, gripper, or hold. All internal planning, segmentation, settling and corrections share one steps ceiling; no object selection or task planning is performed.",
    )


def goal_prompt(config=None):
    cfg = goal_config(config)
    return (
        f"# Shared goal execution {GOAL_VERSION}\n"
        "Use robodojo_act with the latest observation_path and request_id, a brief English reason, "
        "one explicit arm (left/right), mode and steps. You choose every object, target, "
        "approach orientation, gripper change and task order. Coordinates are metres in "
        "environment_origin; the public goal_capabilities.pose_frame names the controlled "
        "robot point (link6 unless a different calibrated frame is explicitly declared). "
        "reach/fine require position and may include quaternion_wxyz. Omitted orientation "
        "preserves the command-start measured orientation. Finite nonzero quaternions with "
        f"abs(norm-1)<={cfg['quaternion_norm_tolerance']} are normalized without changing their direction. "
        "reach runs one complete robot motion plan; only planning rejection enables fixed "
        f"straight-line subdivision into at most {cfg['max_fallback_segments']} segments of "
        f"at most {cfg['fallback_segment_m']} m. The executor never raises or substitutes your goal. "
        f"After a completed trajectory, at most {cfg['max_corrections']} new plans may correct "
        "the SAME final pose. Planning rejection, stall, execution error, budget or native "
        "termination returns feedback; uncertain controls are never replayed. "
        f"steps is one TOTAL ceiling (1..{cfg['max_command_steps']}) covering all executed "
        "primary/fallback/correction/settling controls. Every planned trajectory is executed "
        "in its complete order before endpoint settling; passing near a goal mid-trajectory "
        "does not skip later planned knots. Arrival requires measured position "
        f"within {cfg['position_tolerance_m']} m and rotation within {cfg['rotation_tolerance_rad']} rad "
        f"for {cfg['settle_steps']} acknowledged controls. Another arm and both gripper commands "
        "remain fixed during reach/fine. fine uses the original robot-only local DLS with "
        f"1..{cfg['max_fine_steps']} controls and a target within {cfg['fine_translation_limit_m']} m "
        f"and {cfg['fine_rotation_limit_rad']} rad. gripper accepts only gripper_closed and "
        f"1..{cfg['max_gripper_steps']} controls while holding measured arm joints. hold accepts "
        "neither position, orientation nor gripper_closed and holds measured arm joints with the last acknowledged gripper commands "
        "for its requested controls. Grippers preserve the last acknowledged drive commands, "
        "not intermediate native rate-limited observations. current_eef.gripper_opening_command "
        "is the drive/ACK command; normalized_gripper_opening_measurement and raw finger joints "
        "are separate physical measurements, neither an exact finger gap nor proof of grasp. "
        "The legacy current_state gripper columns are normalized rate-limited native controls, "
        "not the last model commands or physical opening measurements. Pose arrival does not "
        "imply grasp or task success. Inspect returned RGB "
        "and actual robot feedback before choosing the next action. "
        f"The episode has {cfg['native_control_step_limit']} acknowledged native controls and "
        f"{cfg['max_planner_calls_per_episode']} planner calls, including read-only reachability checks; "
        f"one command permits at most {cfg['max_planner_calls_per_command']} planner calls.\n"
    )


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def _public(value):
    """Keep native evaluation predicates out of model-facing execution feedback."""
    if isinstance(value, dict):
        return {
            k: _public(v)
            for k, v in value.items()
            if k
            not in {
                "success",
                "native_success",
                "native_score",
                "reward",
                "score",
                "actions",
            }
        }
    if isinstance(value, list):
        return [_public(v) for v in value]
    return value


def _vector(value, size):
    if (
        not isinstance(value, (list, tuple))
        or len(value) != size
        or any(type(v) not in (int, float) or not math.isfinite(v) for v in value)
    ):
        raise ValueError(f"Expected {size} finite numbers")
    return np.asarray(value, float)


def _slerp(first, second, fraction):
    a, b = np.asarray(first, float), np.asarray(second, float)
    dot = float(np.dot(a, b))
    if dot < 0:
        b, dot = -b, -dot
    dot = min(1.0, max(-1.0, dot))
    if dot > 0.9995:
        q = a + fraction * (b - a)
    else:
        angle = math.acos(dot)
        q = (
            math.sin((1 - fraction) * angle) * a + math.sin(fraction * angle) * b
        ) / math.sin(angle)
    return (q / np.linalg.norm(q)).tolist()


def goal_tools_class(base_class, config=None, *, resource_guard=None):
    """Wrap GPTOnlyTools without changing its single-owner simulator lifecycle."""
    cfg = goal_config(config)
    io = load("hybrid_rollout.robodojo.io")
    validation = load("hybrid_rollout.robodojo.robodojo_server.validation")
    decisions = load("hybrid_rollout.robodojo.robodojo_server.decision_log")

    class GoalTools(base_class):
        goal_protocol = GOAL_VERSION
        goal_configuration = copy.deepcopy(cfg)

        def __init__(self, *args, **kwargs):
            self.public_observations = {}
            self.public_observation_images = {}
            self.embodiment = {}
            self.goal_capabilities = None
            self.goal_pose_frame = "link6"
            self.goal_planner_calls = 0
            self.last_gripper_opening_commands = None
            self.last_gripper_command_sources = {}
            self._goal_uncertain = False
            super().__init__(*args, **kwargs)

        def next_call(self):
            packet = super().next_call()
            if packet is not None and packet.get("tool") == "robodojo_act":
                packet = dict(
                    packet,
                    response="Choose one arm and reach, fine, gripper, or hold from current observations",
                )
            return packet

        def _guard(self):
            if resource_guard is not None:
                resource_guard.check_execution()

        def _sync_gripper_commands(self, capabilities):
            commands = capabilities.get("last_gripper_opening_commands")
            if (
                not isinstance(commands, dict)
                or set(commands) != set(ARMS)
                or any(
                    type(value) not in (int, float)
                    or not math.isfinite(value)
                    or not 0 <= value <= 1
                    for value in commands.values()
                )
            ):
                raise RuntimeError(
                    "The native acknowledged gripper-command ledger is missing or invalid"
                )
            sources = capabilities.get("last_gripper_command_sources")
            if (
                not isinstance(sources, dict)
                or set(sources) != set(ARMS)
                or any(
                    not isinstance(sources[arm], dict)
                    or not isinstance(sources[arm].get("source"), str)
                    or type(sources[arm].get("step_id")) is not int
                    or sources[arm]["step_id"] < 0
                    for arm in ARMS
                )
            ):
                raise RuntimeError(
                    "Native gripper-command initialization/ACK provenance is missing"
                )
            if self.last_gripper_opening_commands is None:
                self.last_gripper_opening_commands = {
                    arm: float(commands[arm]) for arm in ARMS
                }
            elif any(
                not math.isclose(
                    commands[arm],
                    self.last_gripper_opening_commands[arm],
                    rel_tol=0,
                    abs_tol=1e-6,
                )
                for arm in ARMS
            ):
                self._goal_uncertain = True
                raise RuntimeError(
                    "Client/server acknowledged gripper-command ledgers disagree"
                )
            if self.tick > 0 and any(
                sources[arm].get("step_id") != self.tick
                or sources[arm].get("source") != "ack_executed_action"
                for arm in ARMS
            ):
                self._goal_uncertain = True
                raise RuntimeError(
                    "Native gripper-command provenance does not match the latest physical ACK"
                )
            self.last_gripper_command_sources = copy.deepcopy(sources)

        def current_eef(self):
            poses = super().current_eef()
            arms = (self.goal_capabilities or {}).get("arms", {})
            for arm in ARMS:
                legacy = poses[arm].pop("gripper_opening_command", None)
                poses[arm].update(
                    gripper_opening_command=(
                        self.last_gripper_opening_commands or {}
                    ).get(arm),
                    legacy_native_control_opening_normalized=legacy,
                    normalized_gripper_opening_measurement=arms.get(arm, {}).get(
                        "measured_gripper_opening_normalized"
                    ),
                    actual_finger_joints_m=copy.deepcopy(
                        arms.get(arm, {}).get("actual_finger_joints_m")
                    ),
                    gripper_measurement_semantics="normalized measured finger joint; not a measured gap or grasp verdict",
                )
            return poses

        def _robot_state(self, observation):
            measured = _measured(observation)
            if self.last_gripper_opening_commands is None:
                raise RuntimeError(
                    "A native gripper-command ledger is required before physical execution"
                )
            for arm in ARMS:
                command = self.last_gripper_opening_commands[arm]
                measured[arm].update(
                    gripper_closed=bool(command < 0.5), gripper_opening_command=command
                )
            return measured

        def _observation(self, directory, *, result=None):
            packet = super()._observation(directory, result=_public(result))
            self.goal_capabilities = _jsonable(self._rpc("goal_capabilities"))
            self._sync_gripper_commands(self.goal_capabilities)
            self.goal_pose_frame = self.goal_capabilities.get("pose_frame")
            if self.goal_pose_frame not in ("link6", "tcp"):
                raise RuntimeError("The public controlled robot frame is missing")
            if self.goal_pose_frame == "tcp":
                for arm in ARMS:
                    self._frame_pose(_measured(self.obs)[arm], arm)
            geometry = _jsonable(self._rpc("goal_public_observation"))
            measurements = geometry.get(
                "public_measurements", geometry.get("measurements")
            )
            if measurements is None:
                measurements = {
                    key: value
                    for key, value in geometry.items()
                    if key
                    in {
                        "coordinate_frame",
                        "position_unit",
                        "quaternion_order",
                        "axis_convention",
                        "cameras",
                        "robot_measured_state",
                        "table_plane",
                        "camera_convention",
                    }
                }
            if not isinstance(measurements, dict):
                raise RuntimeError("Public goal measurements are missing")
            observation_id = geometry.get(
                "observation_id", f"{self.episode}:{self.tick}"
            )
            if not isinstance(observation_id, str) or not observation_id:
                raise RuntimeError("Public goal observation identity is missing")
            self.public_observations[observation_id] = copy.deepcopy(measurements)
            self.public_observation_images[observation_id] = copy.deepcopy(
                packet.get("images", [])
            )
            self.embodiment = copy.deepcopy(geometry.get("embodiment", {}))
            packet = _public(packet)
            packet.update(
                current_eef=self.current_eef(),
                last_gripper_opening_commands=copy.deepcopy(
                    self.last_gripper_opening_commands
                ),
                last_gripper_command_sources=copy.deepcopy(
                    self.last_gripper_command_sources
                ),
                gripper_command_ledger=dict(
                    commands=copy.deepcopy(self.last_gripper_opening_commands),
                    sources=copy.deepcopy(self.last_gripper_command_sources),
                ),
                current_state_gripper_semantics="columns 6/13 are normalized rate-limited native control observations; neither last model commands nor physical measurements",
                observation_id=observation_id,
                public_measurements=measurements,
                embodiment=self.embodiment,
                goal_protocol=GOAL_VERSION,
                goal_configuration=copy.deepcopy(cfg),
                goal_capabilities=_public(self.goal_capabilities),
                planner_calls_used=self.goal_planner_calls,
                planner_calls_remaining=max(
                    0, cfg["max_planner_calls_per_episode"] - self.goal_planner_calls
                ),
                remaining_goal_native_steps=max(
                    0, cfg["native_control_step_limit"] - self.tick
                ),
            )
            if self.phase != "done":
                self.request.update(copy.deepcopy(packet))
                io.write_json(
                    self.output / f"request_{len(self.history):03d}.json", self.request
                )
            self.observation_packet = packet
            io.write_json(self.observation_path, packet)
            return packet

        def _frame_pose(self, pose, arm, *, inverse=False):
            """Apply only a public fixed robot transform, never scene geometry."""
            if self.goal_pose_frame == "link6":
                return copy.deepcopy(pose)
            calibration = self.goal_capabilities["arms"][arm]["calibration"]
            if not calibration.get("available"):
                raise RuntimeError("Nominal TCP calibration is unavailable")
            offset = pose_matrix(
                calibration["position_in_link6"],
                calibration["quaternion_wxyz_in_link6"],
            )
            transform = pose_matrix(pose["position"], pose["quaternion_wxyz"])
            converted = matrix_pose(
                transform @ (np.linalg.inv(offset) if inverse else offset)
            )
            return dict(
                copy.deepcopy(pose),
                position=converted[:3],
                quaternion_wxyz=converted[3:],
            )

        def start(self, **arguments):
            packet = super().start(**arguments)
            self.run.update(
                goal_protocol=GOAL_VERSION,
                goal_configuration=copy.deepcopy(cfg),
                action_horizon=cfg["max_command_steps"],
                action_space="model_selected_arm_goal_pose",
                task_planning_owner="candidate_model",
                gripper_command_source="explicit_native_initialization_provenance_then_acknowledged_executed_action",
                initial_gripper_command_sources=copy.deepcopy(
                    self.last_gripper_command_sources
                ),
            )
            io.write_json(self.output / "run.json", self.run)
            return packet

        def _validate(self, response, measured):
            if (
                not isinstance(response, dict)
                or response.get("request_id") != self.request["request_id"]
            ):
                raise io.InputError(
                    "Response must match the current observation request_id"
                )
            if (
                not isinstance(response.get("reason"), str)
                or not response["reason"].strip()
            ):
                raise io.InputError("A brief English action purpose is required")
            try:
                validation.validate_public_language(response)
            except ValueError as error:
                raise io.InputError(str(error)) from error
            mode, arm, steps = (
                response.get("mode"),
                response.get("arm"),
                response.get("steps"),
            )
            if mode not in ("reach", "fine", "gripper", "hold") or arm not in ARMS:
                raise io.InputError("Choose reach/fine/gripper/hold and left/right arm")
            required = {"request_id", "reason", "mode", "arm", "steps"}
            optional = set()
            if mode in ("reach", "fine"):
                required.add("position")
                optional.add("quaternion_wxyz")
            elif mode == "gripper":
                required.add("gripper_closed")
            if set(response) - required - optional or required - set(response):
                raise io.InputError("Unexpected or missing goal command fields")
            if type(steps) is not int or not 1 <= steps <= cfg["max_command_steps"]:
                raise io.PhysicalActionInputError(
                    "steps exceeds the shared command limit"
                )
            if mode == "fine" and steps > cfg["max_fine_steps"]:
                raise io.PhysicalActionInputError(
                    "fine preserves the 1..5 control-step interface"
                )
            if mode == "gripper" and steps > cfg["max_gripper_steps"]:
                raise io.PhysicalActionInputError(
                    "gripper permits at most five control steps"
                )
            target = copy.deepcopy(measured)
            try:
                if mode in ("reach", "fine"):
                    authored = self._frame_pose(measured[arm], arm)
                    authored["position"] = _vector(response["position"], 3).tolist()
                    if "quaternion_wxyz" in response:
                        q = _vector(response["quaternion_wxyz"], 4)
                        norm = math.hypot(*q)
                        if (
                            norm == 0
                            or abs(norm - 1) > cfg["quaternion_norm_tolerance"]
                        ):
                            raise ValueError(
                                "Expected finite nonzero near-unit wxyz quaternion"
                            )
                        authored["quaternion_wxyz"] = (q / norm).tolist()
                    target[arm] = self._frame_pose(authored, arm, inverse=True)
                if mode == "gripper":
                    if type(response["gripper_closed"]) is not bool:
                        raise ValueError("gripper_closed must be boolean")
                    target[arm]["gripper_closed"] = response["gripper_closed"]
                    target[arm]["gripper_opening_command"] = float(
                        not response["gripper_closed"]
                    )
            except (ValueError, TypeError) as error:
                raise io.InputError(str(error)) from error
            if mode == "fine":
                errors = _errors(
                    {a: self._frame_pose(target[a], a) for a in ARMS},
                    {a: self._frame_pose(measured[a], a) for a in ARMS},
                )[arm]
                if (
                    errors["position_error_m"] > cfg["fine_translation_limit_m"] + 1e-6
                    or errors["rotation_error_rad"]
                    > cfg["fine_rotation_limit_rad"] + 1e-9
                ):
                    raise io.PhysicalActionInputError(
                        "fine target exceeds 5cm/0.35rad from measured pose"
                    )
            return target

        def _plan(self, arm, position, quaternion, *, stage, command_id, tracking=None):
            self._guard()
            if self.goal_planner_calls >= cfg["max_planner_calls_per_episode"]:
                raise BudgetExceeded("goal_planner_calls_per_episode")
            if (
                tracking is not None
                and len(tracking["plans"]) >= cfg["max_planner_calls_per_command"]
            ):
                raise BudgetExceeded("goal_planner_calls_per_command")
            self.goal_planner_calls += 1
            index = self.goal_planner_calls - 1
            directory = self.output / "goal_plans"
            directory.mkdir(exist_ok=True)
            authored = self._frame_pose(
                dict(position=position, quaternion_wxyz=quaternion), arm
            )
            request = dict(
                arm=arm,
                target_position=authored["position"],
                quaternion_wxyz=authored["quaternion_wxyz"],
                pose_frame=self.goal_pose_frame,
            )
            evidence = dict(
                schema=GOAL_VERSION,
                index=index,
                command_id=command_id,
                stage=stage,
                start_step_id=self.tick,
                request=request,
                status="dispatched",
                planner_calls_used=self.goal_planner_calls,
            )
            if tracking is not None:
                tracking["plans"].append(evidence)
            path = directory / f"{index:04d}.json"
            io.write_json(path, evidence)
            started = time.monotonic()
            try:
                result = _jsonable(self._rpc("goal_plan", **request))
                # Preserve the received plan before any subsequent guard can expire.
                evidence.update(
                    status="received",
                    response=result,
                    elapsed_seconds=time.monotonic() - started,
                )
                io.write_json(path, evidence)
                if not isinstance(result, dict) or result.get("status") not in (
                    "planned",
                    "rejected",
                ):
                    raise RuntimeError("Malformed planner response")
                if result.get("physical_steps", 0) != 0:
                    raise RuntimeError(
                        "Planner unexpectedly reported physical execution"
                    )
                if result.get("start_step_id", self.tick) != self.tick:
                    raise RuntimeError("Planner response belongs to a stale robot step")
                json.dumps(result, allow_nan=False)
                if result["status"] == "rejected":
                    category = result.get("failure_category", "planner_refused")
                    if category in (
                        "planner_call_budget",
                        "remaining_native_step_budget",
                    ):
                        raise BudgetExceeded(f"goal_{category}")
                    if category != "planner_refused":
                        raise GoalPlannerFailure(category)
                self._guard()
                return result
            except Exception as error:
                evidence.update(
                    status="error",
                    error_type=type(error).__name__,
                    elapsed_seconds=time.monotonic() - started,
                )
                io.write_json(path, evidence)
                raise

        def check_reachability(self, arm, position, quaternion_wxyz=None):
            """A paid-in-planner-budget preview; never execute or cache for execution."""
            if self.phase != "act" or self._goal_uncertain:
                raise io.InputError("Reachability requires a live, certain observation")
            measured = self._robot_state(self._rpc("teacher_observation"))
            response = dict(
                request_id=self.request["request_id"],
                reason="Check the caller-supplied pose without physical execution.",
                mode="reach",
                arm=arm,
                steps=1,
                position=position,
            )
            if quaternion_wxyz is not None:
                response["quaternion_wxyz"] = quaternion_wxyz
            target = self._validate(response, measured)[arm]
            result = self._plan(
                arm,
                target["position"],
                target["quaternion_wxyz"],
                stage="preview",
                command_id=None,
            )
            return _public(
                {
                    key: copy.deepcopy(value)
                    for key, value in result.items()
                    if key != "actions"
                }
            ) | dict(
                physical_steps=0,
                preview_only=True,
                planner_calls_used=self.goal_planner_calls,
            )

        def _ack(
            self, action, context, *, plan_id=None, stage="hold", diagnostics=None
        ):
            if len(context["trace"]) >= context["response"]["steps"]:
                return "command_budget"
            if self.tick >= cfg["native_control_step_limit"]:
                return "native_control_budget"
            self._guard()
            before = self.tick
            context["tracking"]["pending_control"] = dict(
                step_id=before,
                action=np.asarray(action, float).tolist(),
                plan_id=plan_id,
                stage=stage,
            )
            self._goal_uncertain = True
            result = self._rpc(
                "chunk_step",
                actions=np.asarray([action], np.float32),
                teacher_request_id=self.request["request_id"],
                goal_command_id=context["command_id"],
                goal_plan_id=plan_id,
                goal_stage=stage,
            )
            rows = result.get("steps", [])
            if (
                len(rows) != 1
                or not rows[0].get("valid")
                or result.get("step_id") != before + 1
                or rows[0].get("step_id") != before + 1
            ):
                raise RuntimeError("Expected exactly one valid physical control ACK")
            executed = np.asarray(rows[0].get("executed_action"), float)
            if (
                executed.shape != (14,)
                or not np.isfinite(executed).all()
                or np.any(executed[[6, 13]] < 0)
                or np.any(executed[[6, 13]] > 1)
            ):
                raise RuntimeError(
                    "Physical ACK is missing a finite bounded executed gripper command"
                )
            self.tick = result["step_id"]
            self.last_gripper_opening_commands = {
                arm: float(executed[index * 7 + 6]) for index, arm in enumerate(ARMS)
            }
            self.last_gripper_command_sources = {
                arm: dict(source="ack_executed_action", step_id=self.tick)
                for arm in ARMS
            }
            row = copy.deepcopy(rows[0])
            row.update(
                last_gripper_opening_commands=copy.deepcopy(
                    self.last_gripper_opening_commands
                ),
                edited_target=copy.deepcopy(context["target"]),
                ik_diagnostics=copy.deepcopy(diagnostics or {}),
                goal_command_id=context["command_id"],
                goal_plan_id=plan_id,
                goal_stage=stage,
            )
            context["trace"].append(row)
            self._goal_uncertain = False
            context["tracking"].pop("pending_control", None)
            observation = self._rpc("teacher_observation")
            current = self._robot_state(observation)
            context["current"] = current
            context["last_states"] = np.asarray(observation["states"], float)
            row["measured_eef"] = copy.deepcopy(current)
            if row["terminated"] or row["truncated"]:
                return "native_terminal"
            self._guard()
            return None

        def _plan_actions(self, plan, context):
            actions = np.asarray(plan.get("actions"), float)
            if (
                actions.ndim != 2
                or actions.shape[1:] != (14,)
                or not len(actions)
                or not np.isfinite(actions).all()
            ):
                raise RuntimeError(
                    "Planner must return a finite nonempty Nx14 trajectory"
                )
            if not isinstance(plan.get("plan_id"), str) or not plan["plan_id"]:
                raise RuntimeError("A planned trajectory requires plan_id")
            offset = 7 if context["response"]["arm"] == "left" else 0
            held = context["last_states"]
            if not np.allclose(
                actions[:, offset : offset + 6],
                held[offset : offset + 6],
                atol=1e-6,
                rtol=0,
            ) or not np.allclose(
                actions[:, [6, 13]],
                [self.last_gripper_opening_commands[a] for a in ARMS],
                atol=1e-6,
                rtol=0,
            ):
                raise RuntimeError(
                    "Planner changed the unselected arm or gripper commands"
                )
            for key in ("control_dt", "source_dt"):
                value = plan.get(key)
                if (
                    type(value) not in (int, float)
                    or not math.isfinite(value)
                    or value <= 0
                ):
                    raise RuntimeError("Planner trajectory timebase is missing")
            if not math.isclose(
                plan["control_dt"], self.meta["control_dt"], rel_tol=0, abs_tol=1e-9
            ):
                raise RuntimeError(
                    "Planner trajectory uses a different native control timebase"
                )
            return actions

        def _execute_plan(self, plan, target, context, stage):
            actions = self._plan_actions(plan, context)
            arm = context["response"]["arm"]
            settled = stationary = 0
            within = False
            previous = self._frame_pose(context["current"][arm], arm)
            target_in_frame = self._frame_pose(target, arm)
            for index in range(len(actions) + cfg["settle_steps"]):
                # Repeat only a known final joint command to confirm arrival, not
                # an uncertain I/O operation or a failed physical trajectory.
                if index >= len(actions):
                    if not within:
                        return "plan_exhausted"
                    action = actions[-1]
                else:
                    action = actions[index]
                stop = self._ack(
                    action,
                    context,
                    plan_id=plan["plan_id"],
                    stage=stage,
                    diagnostics=plan.get("diagnostics"),
                )
                if stop is not None:
                    return stop
                current = self._frame_pose(context["current"][arm], arm)
                error = dict(
                    position_error_m=float(
                        np.linalg.norm(
                            np.asarray(target_in_frame["position"])
                            - current["position"]
                        )
                    ),
                    rotation_error_rad=_rotation_error(
                        target_in_frame["quaternion_wxyz"], current["quaternion_wxyz"]
                    ),
                )
                context["tracking"]["last_errors"] = error
                within = (
                    error["position_error_m"] <= cfg["position_tolerance_m"]
                    and error["rotation_error_rad"] <= cfg["rotation_tolerance_rad"]
                )
                settled = settled + 1 if within and index >= len(actions) else 0
                context["tracking"]["settled_controls"] = settled
                if settled >= cfg["settle_steps"]:
                    return "reached"
                displacement = float(
                    np.linalg.norm(
                        np.asarray(current["position"]) - previous["position"]
                    )
                )
                angle = _rotation_error(
                    current["quaternion_wxyz"], previous["quaternion_wxyz"]
                )
                stationary = (
                    stationary + 1
                    if not within
                    and displacement < cfg["stall_min_progress_m"]
                    and angle < cfg["rotation_tolerance_rad"] * 1e-3
                    else 0
                )
                context["tracking"]["stationary_controls"] = stationary
                if stationary >= cfg["stall_steps"]:
                    return "stall"
                previous = copy.deepcopy(current)
            return "plan_exhausted"

        def _reach(self, context):
            response, tracking = context["response"], context["tracking"]
            arm = response["arm"]
            goal = context["target"][arm]
            plan = self._plan(
                arm,
                goal["position"],
                goal["quaternion_wxyz"],
                stage="primary",
                command_id=context["command_id"],
                tracking=tracking,
            )
            if plan["status"] == "planned":
                stop = self._execute_plan(plan, goal, context, "primary")
            else:
                first = self._frame_pose(context["current"][arm], arm)
                goal_in_frame = self._frame_pose(goal, arm)
                distance = float(
                    np.linalg.norm(
                        np.asarray(goal_in_frame["position"]) - first["position"]
                    )
                )
                segments = max(1, math.ceil(distance / cfg["fallback_segment_m"]))
                if segments > cfg["max_fallback_segments"]:
                    return "fallback_segment_limit"
                tracking["fallback_segments"] = segments
                stop = "plan_rejected"
                for index in range(1, segments + 1):
                    if len(context["trace"]) >= response["steps"]:
                        return "command_budget"
                    if self.tick >= cfg["native_control_step_limit"]:
                        return "native_control_budget"
                    fraction = index / segments
                    target = dict(
                        position=(
                            np.asarray(first["position"])
                            + fraction
                            * (
                                np.asarray(goal_in_frame["position"])
                                - first["position"]
                            )
                        ).tolist(),
                        quaternion_wxyz=_slerp(
                            first["quaternion_wxyz"],
                            goal_in_frame["quaternion_wxyz"],
                            fraction,
                        ),
                    )
                    target = self._frame_pose(target, arm, inverse=True)
                    plan = self._plan(
                        arm,
                        target["position"],
                        target["quaternion_wxyz"],
                        stage="fallback",
                        command_id=context["command_id"],
                        tracking=tracking,
                    )
                    if plan["status"] != "planned":
                        return "plan_rejected"
                    stop = self._execute_plan(plan, target, context, "fallback")
                    if stop != "reached" and index != segments:
                        return (
                            "fallback_not_reached" if stop == "plan_exhausted" else stop
                        )
                    if stop not in ("reached", "plan_exhausted"):
                        return stop
            if stop not in ("reached", "plan_exhausted"):
                return stop
            for correction in range(cfg["max_corrections"]):
                if stop == "reached":
                    return stop
                if len(context["trace"]) >= response["steps"]:
                    return "command_budget"
                if self.tick >= cfg["native_control_step_limit"]:
                    return "native_control_budget"
                tracking["corrections"] = correction + 1
                plan = self._plan(
                    arm,
                    goal["position"],
                    goal["quaternion_wxyz"],
                    stage="correction",
                    command_id=context["command_id"],
                    tracking=tracking,
                )
                if plan["status"] != "planned":
                    return "plan_rejected"
                stop = self._execute_plan(plan, goal, context, "correction")
                if stop not in ("reached", "plan_exhausted"):
                    return stop
            return "not_reached" if stop == "plan_exhausted" else stop

        def _local(self, context):
            response = context["response"]
            mode, arm = response["mode"], response["arm"]
            held = context["initial_states"].copy()
            held[[6, 13]] = [context["initial_gripper_commands"][arm] for arm in ARMS]
            index = ARMS.index(arm)
            if mode == "gripper":
                held[index * 7 + 6] = float(not response["gripper_closed"])
            for _ in range(response["steps"]):
                diagnostics = {}
                if mode == "fine":
                    proposal_target = copy.deepcopy(context["target"])
                    for side in ARMS:
                        proposal_target[side]["gripper_opening"] = context[
                            "initial_gripper_commands"
                        ][side]
                    proposal = self.target_proposal(proposal_target)
                    action = np.asarray(proposal["action"], float)
                    unused = 7 if index == 0 else 0
                    action[unused : unused + 6] = held[unused : unused + 6]
                    action[[6, 13]] = held[[6, 13]]
                    diagnostics = proposal["diagnostics"]
                else:
                    action = held
                stop = self._ack(action, context, stage=mode, diagnostics=diagnostics)
                if stop is not None:
                    return stop
            return {
                "fine": "fine_complete",
                "gripper": "gripper_complete",
                "hold": "hold_complete",
            }[mode]

        def _save(self, context, stop):
            trace, tracking = context["trace"], context["tracking"]
            decision = context["decision"]
            terminal = bool(
                trace and (trace[-1]["terminated"] or trace[-1]["truncated"])
            )
            tracking.update(
                stop_reason=stop,
                end_tick=self.tick,
                executed_steps=len(trace),
                terminal=terminal,
                state_uncertain=self._goal_uncertain,
                planner_calls_used=self.goal_planner_calls,
                requested_steps=context["response"]["steps"],
                actual_eef=copy.deepcopy(context["current"]),
                last_gripper_opening_commands=copy.deepcopy(
                    self.last_gripper_opening_commands
                ),
                last_gripper_command_sources=copy.deepcopy(
                    self.last_gripper_command_sources
                ),
                pose_frame=self.goal_pose_frame,
                actual_goal_pose={
                    a: self._frame_pose(context["current"][a], a) for a in ARMS
                },
            )
            io.write_json(
                self.output / f"goal_{decision:03d}.json", _jsonable(tracking)
            )
            io.write_json(
                self.output / f"goal_trace_{decision:03d}.json",
                _jsonable(_public(trace)),
            )
            io.write_json(
                self.output / f"edit_{decision:03d}.json",
                _jsonable(
                    [
                        dict(
                            target=row["edited_target"],
                            diagnostics=row["ik_diagnostics"],
                            valid=row["valid"],
                            executed_action=row["executed_action"],
                            goal_plan_id=row["goal_plan_id"],
                            goal_stage=row["goal_stage"],
                        )
                        for row in trace
                    ]
                ),
            )
            actions = np.asarray(
                [row["executed_action"] for row in trace], np.float32
            ).reshape(-1, 14)
            np.savez_compressed(
                self.output / f"execution_{decision:03d}.npz",
                actions=actions,
                states=np.asarray(
                    [row["obs"]["states"] for row in trace], np.float32
                ).reshape(-1, 14),
            )
            self.counters["gpt_eef_steps"] += len(trace)
            feedback = {
                key: copy.deepcopy(tracking[key])
                for key in (
                    "schema",
                    "mode",
                    "arm",
                    "pose_frame",
                    "stop_reason",
                    "start_tick",
                    "end_tick",
                    "requested_steps",
                    "executed_steps",
                    "terminal",
                    "state_uncertain",
                    "planner_calls_used",
                    "corrections",
                    "fallback_segments",
                    "last_errors",
                    "settled_controls",
                    "stationary_controls",
                    "actual_eef",
                    "actual_goal_pose",
                    "last_gripper_opening_commands",
                    "last_gripper_command_sources",
                    "error_type",
                    "physical_action_replay_permitted",
                )
                if key in tracking
            }
            feedback["plans"] = [
                dict(
                    stage=plan["stage"],
                    start_step_id=plan["start_step_id"],
                    elapsed_seconds=plan.get("elapsed_seconds"),
                    **{
                        key: copy.deepcopy(plan.get("response", {}).get(key))
                        for key in (
                            "status",
                            "plan_id",
                            "failure_category",
                            "failure_stage",
                            "diagnostics",
                            "collision_coverage",
                        )
                    },
                )
                for plan in tracking["plans"]
            ]
            self.history.append(
                dict(
                    decision=decision,
                    start_tick=context["start_tick"],
                    end_tick=self.tick,
                    response=context["response"],
                    evaluation_method="gpt_only",
                    source=self.source,
                    source_detail=context["response"]["mode"],
                    prediction_id=None,
                    simulator_decision_receipt=context["receipt"],
                    executed_steps=len(trace),
                    executed_gripper_closed=self.gripper_history(actions),
                    terminal=terminal,
                    goal_motion=_public(feedback),
                )
            )
            io.write_json(self.output / "history.json", _jsonable(self.history))
            io.write_json(
                self.output / "progress.json",
                dict(
                    episode_id=self.episode,
                    step_id=self.tick,
                    evaluation_method="gpt_only",
                    planner_calls_used=self.goal_planner_calls,
                    **self.counters,
                ),
            )
            return terminal

        def act(self, **arguments):
            if self._goal_uncertain:
                raise RuntimeError(
                    "Uncertain physical state: no further controls or replay permitted"
                )
            directory = self._check("robodojo_act", arguments)
            observation = self._rpc("teacher_observation")
            measured = self._robot_state(observation)
            target = self._validate(arguments.get("response"), measured)
            response = copy.deepcopy(arguments["response"])
            decision = len(self.history)
            context = dict(
                response=response,
                target=target,
                current=measured,
                initial_states=np.asarray(observation["states"], float),
                initial_gripper_commands=copy.deepcopy(
                    self.last_gripper_opening_commands
                ),
                last_states=np.asarray(observation["states"], float),
                decision=decision,
                start_tick=self.tick,
                command_id=f"{self.episode}:{decision}",
                trace=[],
                receipt=None,
                tracking=dict(
                    schema=GOAL_VERSION,
                    configuration=copy.deepcopy(cfg),
                    mode=response["mode"],
                    arm=response["arm"],
                    start_tick=self.tick,
                    original_response=copy.deepcopy(response),
                    resolved_target=copy.deepcopy(target),
                    pose_frame=self.goal_pose_frame,
                    public_robot_calibration=copy.deepcopy(
                        self.goal_capabilities.get("arms", {})
                    ),
                    plans=[],
                    corrections=0,
                    fallback_segments=0,
                    task_planning_owner="candidate_model",
                    task_success_inferred=False,
                    grasp_success_inferred=False,
                ),
            )
            io.write_json(self.output / f"response_{decision:03d}.json", response)
            envelope = dict(
                response,
                mode="eef",
                target=target,
                goal_mode=response["mode"],
                goal_response=response,
                goal_command_id=context["command_id"],
            )
            context["receipt"] = self._rpc(
                "record_codex_decision",
                decision=decision,
                prediction_id=None,
                response=envelope,
            )
            decisions.emit(
                dict(
                    decisions.decision_event(
                        episode_id=self.episode,
                        step_id=self.tick,
                        decision=decision,
                        prediction_id=None,
                        response=dict(response, evaluation_method="gpt_only"),
                    ),
                    simulator_receipt=context["receipt"],
                )
            )
            failure = None
            try:
                if self.tick >= cfg["native_control_step_limit"]:
                    stop = "native_control_budget"
                else:
                    stop = (
                        self._reach(context)
                        if response["mode"] == "reach"
                        else self._local(context)
                    )
            except Exception as error:
                failure = error
                stop = (
                    "resource_budget"
                    if isinstance(error, BudgetExceeded)
                    else "execution_error"
                )
                context["tracking"].update(
                    error_type=type(error).__name__,
                    physical_action_replay_permitted=False,
                )
            terminal = self._save(context, stop)
            self.phase = "act"
            if failure is not None:
                if not self._goal_uncertain:
                    try:
                        self._observation(directory)
                    except Exception as observation_error:
                        io.write_json(
                            self.output / f"goal_observation_error_{decision:03d}.json",
                            dict(error_type=type(observation_error).__name__),
                        )
                raise failure
            exhausted = (
                self.max_decisions > 0 and len(self.history) >= self.max_decisions
            )
            budget = self.tick >= cfg["native_control_step_limit"] and not terminal
            if budget:
                io.write_json(
                    self.output / "goal_native_budget.json",
                    dict(
                        schema=GOAL_VERSION,
                        reason="native_control_budget",
                        acknowledged_native_control_steps=self.tick,
                        native_control_step_limit=cfg["native_control_step_limit"],
                        natural_terminal=False,
                        counts_as_native_task_failure=False,
                    ),
                )
            result = (
                self.finish("terminal" if terminal else "decision_budget")
                if terminal or exhausted or budget
                else None
            )
            return self._observation(directory, result=result)

    GoalTools.__name__ = "GoalExecutionTools"
    return GoalTools
