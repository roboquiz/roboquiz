"""Bounded, robot-only tracking of model-authored targets and short paths.

This module changes decision granularity, never object selection or task planning.
The pinned native DLS solver and one-control-at-a-time RPC remain authoritative.
"""

from __future__ import annotations

import copy
import math

import numpy as np

from .compat import load


MOTION_VERSION = "agentbench.motion-tracking.v1"
QUATERNION_ADAPTER_VERSION = "agentbench.near-unit-quaternion.v1"
QUATERNION_NORM_TOLERANCE = 1e-3
SEGMENT_ROUNDING_VERSION = "agentbench.segment-bound-rounding.v1"
SEGMENT_TRANSLATION_ROUNDING_M = 1e-6
SEGMENT_ROTATION_ROUNDING_RAD = 1e-9
ARMS = ("left", "right")
DEFAULT_MOTION_CONFIG = dict(
    max_command_steps=50,
    max_waypoints=4,
    max_segment_translation_m=0.05,
    max_segment_rotation_rad=0.35,
    position_tolerance_m=0.003,
    rotation_tolerance_rad=0.03,
    settle_steps=2,
    max_gripper_command_steps=5,
)


def motion_config(config=None):
    """Freeze validated limits, rejecting accidental extra configuration keys."""
    config = {} if config is None else dict(config)
    if set(config) - set(DEFAULT_MOTION_CONFIG):
        raise ValueError("Unknown motion configuration field")
    result = dict(DEFAULT_MOTION_CONFIG, **config)
    for key, value in result.items():
        if key in (
            "max_command_steps",
            "max_waypoints",
            "settle_steps",
            "max_gripper_command_steps",
        ):
            if type(value) is not int or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        elif type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{key} must be finite and positive")
    if result["settle_steps"] > result["max_command_steps"]:
        raise ValueError("settle_steps exceeds the command budget")
    if result["position_tolerance_m"] >= result["max_segment_translation_m"]:
        raise ValueError("Position tolerance must be smaller than segment bound")
    if result["rotation_tolerance_rad"] >= result["max_segment_rotation_rad"]:
        raise ValueError("Rotation tolerance must be smaller than segment bound")
    return result


validate_motion_config = motion_config


def _object(properties, *, required=None):
    return dict(
        type="object",
        additionalProperties=False,
        properties=properties,
        required=list(properties) if required is None else required,
    )


def _quaternion_rule():
    return dict(
        version=QUATERNION_ADAPTER_VERSION,
        max_norm_deviation=QUATERNION_NORM_TOLERANCE,
        operation="divide_finite_nonzero_quaternion_by_its_norm",
        position_route_gripper_changed=False,
    )


def _segment_rule():
    return dict(
        version=SEGMENT_ROUNDING_VERSION,
        translation_tolerance_m=SEGMENT_TRANSLATION_ROUNDING_M,
        rotation_tolerance_rad=SEGMENT_ROTATION_ROUNDING_RAD,
        operation="compare_only_decimal_coordinate_rounding_allowance",
        targets_changed=False,
    )


def motion_tool_spec(config, host_managed_output_dir=True):
    """Return the pinned tool-spec shape for replacing robodojo_act only."""
    cfg = motion_config(config)
    vector = lambda size: dict(
        type="array", items=dict(type="number"), minItems=size, maxItems=size
    )
    arm = _object(
        dict(
            position=vector(3),
            quaternion_wxyz=dict(
                vector(4),
                description=(
                    "Unit wxyz quaternion; finite nonzero values within0.001 of unit norm "
                    "are normalized by the same fixed numerical adapter for every model."
                ),
            ),
            gripper_closed=dict(type="boolean"),
        )
    )
    target = _object({side: copy.deepcopy(arm) for side in ARMS})
    response = _object(
        dict(
            request_id=dict(type="string"),
            mode=dict(type="string", enum=["eef", "waypoints", "hold"]),
            steps=dict(type="integer", minimum=1, maximum=cfg["max_command_steps"]),
            reason=dict(type="string", minLength=1),
            target=dict(
                target,
                description="Required only for eef/hold; omit for waypoints.",
            ),
            waypoints=dict(
                type="array",
                items=target,
                minItems=1,
                maxItems=cfg["max_waypoints"],
                description="Required only for waypoints; omit target in that mode.",
            ),
        ),
        required=["request_id", "mode", "steps", "reason"],
    )
    properties = dict(observation_path=dict(type="string"), response=response)
    if not host_managed_output_dir:
        properties["output_dir"] = dict(type="string")
    return dict(
        type="function",
        name="robodojo_act",
        description=(
            "Track explicit model-authored dual-arm EEF targets or a short path; "
            f"at most {cfg['max_command_steps']} total controls and "
            f"{cfg['max_waypoints']} waypoints. Return at measured pose arrival, "
            "gripper feedback boundary, command limit, resource limit or native end. "
            "Hold preserves its requested dwell. No object planning or grasp success inference."
        ),
        inputSchema=_object(properties),
    )


def motion_prompt(config):
    cfg = motion_config(config)
    return (
        f"# Shared motion interface {MOTION_VERSION}\n"
        "This action protocol replaces the legacy eef-only 1-5-control-step limit. "
        "Use robodojo_act with the current observation_path and request_id and a brief "
        "English reason. Choose eef (one target), waypoints (an ordered list), or hold "
        "(one target and exact dwell). Each target must explicitly specify BOTH arms: "
        "position, unit quaternion_wxyz and boolean gripper_closed. "
        f"The shared numerical adapter {QUATERNION_ADAPTER_VERSION} normalizes only "
        f"finite nonzero quaternions with abs(norm-1)<={QUATERNION_NORM_TOLERANCE}; "
        "larger norm errors are rejected. Original values and normalized execution "
        "targets are recorded. Positions, route and grippers are never repaired. "
        "eef/hold require target and omit waypoints; waypoints requires waypoints and omits target. "
        f"steps is one TOTAL budget, 1..{cfg['max_command_steps']} controls, shared "
        f"by all of the at most {cfg['max_waypoints']} waypoints. Each arm's segment "
        f"must be <= {cfg['max_segment_translation_m']} m and "
        f"<= {cfg['max_segment_rotation_rad']} rad from the previous declared pose "
        "(first from the measured current pose); actual pose is checked again when "
        "each segment starts. "
        f"The shared boundary policy {SEGMENT_ROUNDING_VERSION} allows only "
        f"{SEGMENT_TRANSLATION_ROUNDING_M} m (one micrometer) of translation "
        "rounding beyond that limit; this is a comparison allowance and never "
        "clips, moves or replans a target. Rotation comparison keeps its "
        f"{SEGMENT_ROTATION_ROUNDING_RAD} rad numerical allowance. "
        "Invalid declared routes are rejected before execution. "
        "If measured arrival tolerance or drift makes the next segment exceed its "
        "bound, execution returns segment_boundary with fresh observations; "
        "it never repairs your route. "
        f"eef/path tracking returns after BOTH arms remain within "
        f"{cfg['position_tolerance_m']} m and {cfg['rotation_tolerance_rad']} rad "
        f"for {cfg['settle_steps']} acknowledged controls. At least one control is "
        "executed; a short budget can end before arrival. Any gripper change must "
        "be on the FINAL waypoint and forces feedback within "
        f"{cfg['max_gripper_command_steps']} controls of that segment. A hold that "
        "changes gripper cannot request a longer dwell; change the gripper first, "
        "then hold with the unchanged command. Use short commands near contacts "
        "and during uncertain alignment; long commands provide no intermediate "
        "model observation. Hold executes its duration even if already at pose, "
        "unless native termination or resources stop it. Native robot-only DLS "
        "tracks your coordinates without choosing objects, routes or task order. "
        "Pose arrival and gripper closure do not prove grasp or task success. "
        "Inspect returned images to judge the scene and decide the next action. "
        "Every executed control consumes the unchanged native task-step budget.\n"
    )


def _rotation_error(first, second):
    a, b = np.asarray(first, float), np.asarray(second, float)
    cosine = abs(float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))))
    return 2 * math.acos(min(1.0, max(0.0, cosine)))


def _measured(observation):
    """Validate actual robot state; malformed measurements are infrastructure errors."""
    positions = np.asarray(observation["eef_positions"], float)
    quaternions = np.asarray(observation["eef_quaternions_wxyz"], float)
    states = np.asarray(observation["states"], float)
    if (
        positions.shape != (2, 3)
        or quaternions.shape != (2, 4)
        or states.shape != (14,)
        or not np.isfinite(positions).all()
        or not np.isfinite(quaternions).all()
        or not np.isfinite(states).all()
        or np.any(abs(np.linalg.norm(quaternions, axis=1) - 1) > 1e-4)
    ):
        raise RuntimeError("Malformed measured dual-arm EEF/proprioception")
    return {
        arm: dict(
            position=positions[index].tolist(),
            quaternion_wxyz=quaternions[index].tolist(),
            gripper_closed=bool(states[index * 7 + 6] < 0.5),
        )
        for index, arm in enumerate(ARMS)
    }


def _errors(target, current):
    return {
        arm: dict(
            position_error_m=float(
                np.linalg.norm(
                    np.asarray(target[arm]["position"])
                    - np.asarray(current[arm]["position"])
                )
            ),
            rotation_error_rad=_rotation_error(
                target[arm]["quaternion_wxyz"], current[arm]["quaternion_wxyz"]
            ),
        )
        for arm in ARMS
    }


def _within(errors, config):
    return all(
        item["position_error_m"] <= config["position_tolerance_m"]
        and item["rotation_error_rad"] <= config["rotation_tolerance_rad"]
        for item in errors.values()
    )


def motion_tools_class(base_class, config, *, resource_guard=None):
    """Bind one protocol to existing GPTOnlyTools without changing pinned source."""
    cfg = motion_config(config)
    io = load("hybrid_rollout.robodojo.io")
    validation = load("hybrid_rollout.robodojo.robodojo_server.validation")
    decisions = load("hybrid_rollout.robodojo.robodojo_server.decision_log")

    class MotionTools(base_class):
        motion_protocol = MOTION_VERSION
        motion_configuration = copy.deepcopy(cfg)

        def next_call(self):
            result = super().next_call()
            if result is not None and result.get("tool") == "robodojo_act":
                result = dict(
                    result, response="Choose bounded dual-arm eef, waypoints or hold"
                )
            return result

        def _observation(self, directory, *, result=None):
            packet = super()._observation(directory, result=result)
            packet["motion_protocol"] = MOTION_VERSION
            packet["motion_configuration"] = copy.deepcopy(cfg)
            packet["quaternion_adapter"] = _quaternion_rule()
            packet["segment_bound_rounding"] = _segment_rule()
            public_resources = None
            if resource_guard is not None and hasattr(resource_guard, "summary"):
                summary = resource_guard.summary()
                public_resources = {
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
                limit = resource_guard.config["max_requests"]
                public_resources.update(
                    max_requests=limit,
                    remaining_requests=max(0, limit - summary["requests_dispatched"]),
                )
                packet["episode_resources"] = public_resources
            if self.phase != "done":
                self.request.update(
                    motion_protocol=MOTION_VERSION,
                    motion_configuration=copy.deepcopy(cfg),
                    quaternion_adapter=_quaternion_rule(),
                    segment_bound_rounding=_segment_rule(),
                )
                if public_resources is not None:
                    self.request["episode_resources"] = copy.deepcopy(public_resources)
                io.write_json(
                    self.output / f"request_{len(self.history):03d}.json", self.request
                )
            io.write_json(self.observation_path, packet)
            return packet

        def start(self, **arguments):
            packet = super().start(**arguments)
            self.run.update(
                motion_protocol=MOTION_VERSION,
                motion_configuration=copy.deepcopy(cfg),
                action_horizon=cfg["max_command_steps"],
                action_space="model_authored_eef_path",
                quaternion_adapter=_quaternion_rule(),
                segment_bound_rounding=_segment_rule(),
            )
            io.write_json(self.output / "run.json", self.run)
            return packet

        def _route(self, response, measured):
            """Validate the whole declared route before any decision/physics mutation."""
            if not isinstance(response, dict):
                raise io.InputError("Response must be an object")
            if response.get("request_id") != self.request["request_id"]:
                raise io.InputError(
                    "Response must match the current observation request_id"
                )
            if (
                not isinstance(response.get("reason"), str)
                or not response["reason"].strip()
            ):
                raise io.InputError(
                    "Brief visible evidence and action purpose are required"
                )
            validation.validate_public_language(response)
            mode = response.get("mode")
            field = "waypoints" if mode == "waypoints" else "target"
            if mode not in ("eef", "waypoints", "hold") or set(response) != {
                "request_id",
                "mode",
                "steps",
                "reason",
                field,
            }:
                raise io.InputError(
                    "Use exact eef/hold target or waypoints response fields"
                )
            steps = response["steps"]
            if type(steps) is not int:
                raise io.InputError("steps must be an integer")
            if not 1 <= steps <= cfg["max_command_steps"]:
                raise io.PhysicalActionInputError(
                    "steps exceeds the command control budget"
                )
            route = response[field] if mode == "waypoints" else [response[field]]
            if (
                not isinstance(route, list)
                or not 1 <= len(route) <= cfg["max_waypoints"]
            ):
                raise io.InputError("Expected a bounded nonempty waypoint list")
            route = copy.deepcopy(route)
            # Structure all targets first so no malformed route is classed as a physical bound.
            for target in route:
                if not isinstance(target, dict) or set(target) != set(ARMS):
                    raise io.InputError(
                        "Every waypoint requires explicit left and right targets"
                    )
                for arm in ARMS:
                    value = target[arm]
                    if not isinstance(value, dict) or set(value) != {
                        "position",
                        "quaternion_wxyz",
                        "gripper_closed",
                    }:
                        raise io.InputError(
                            "Each arm needs position, quaternion_wxyz and gripper_closed"
                        )
                    p = np.asarray(value["position"], float)
                    q = np.asarray(value["quaternion_wxyz"], float)
                    if (
                        p.shape != (3,)
                        or q.shape != (4,)
                        or not np.isfinite(p).all()
                        or not np.isfinite(q).all()
                        or np.linalg.norm(q) == 0
                        or abs(np.linalg.norm(q) - 1) > QUATERNION_NORM_TOLERANCE
                        or type(value["gripper_closed"]) is not bool
                    ):
                        raise io.InputError(
                            "Finite position, nonzero near-unit wxyz (norm error<=0.001) and boolean gripper required"
                        )
                    # Numeric representation repair only. Preserve model-authored
                    # position, waypoint order, gripper and quaternion direction.
                    value["quaternion_wxyz"] = (q / np.linalg.norm(q)).tolist()
            previous = measured
            for index, target in enumerate(route):
                self._segment_bounds(target, previous, input_error=True)
                changed = any(
                    target[arm]["gripper_closed"] != previous[arm]["gripper_closed"]
                    for arm in ARMS
                )
                if changed and index != len(route) - 1:
                    raise io.PhysicalActionInputError(
                        "Gripper changes must be on the final waypoint"
                    )
                if (
                    changed
                    and mode == "hold"
                    and steps > cfg["max_gripper_command_steps"]
                ):
                    raise io.PhysicalActionInputError(
                        "Change gripper in a short command before a longer hold"
                    )
                previous = target
            return copy.deepcopy(route)

        def _segment_bounds(self, target, current, *, input_error=False):
            errors = _errors(target, current)
            if any(
                item["position_error_m"]
                > cfg["max_segment_translation_m"] + SEGMENT_TRANSLATION_ROUNDING_M
                or item["rotation_error_rad"]
                > cfg["max_segment_rotation_rad"] + SEGMENT_ROTATION_ROUNDING_RAD
                for item in errors.values()
            ):
                error = io.PhysicalActionInputError if input_error else RuntimeError
                raise error(
                    "EEF segment exceeds translation/rotation bound against actual activation pose"
                )
            return errors

        def _save_motion(self, decision, start, response, receipt, trace, tracking):
            io.write_json(
                self.output / f"edit_{decision:03d}.json",
                [
                    dict(
                        target=row["edited_target"],
                        diagnostics=row["ik_diagnostics"],
                        valid=row["valid"],
                        executed_action=np.asarray(row["executed_action"]).tolist(),
                    )
                    for row in trace
                ],
            )
            valid = [row for row in trace if row["valid"]]
            self.counters["gpt_eef_steps"] += len(valid)
            executed = np.asarray(
                [row["executed_action"] for row in valid], np.float32
            ).reshape(-1, 14)
            np.savez_compressed(
                self.output / f"execution_{decision:03d}.npz",
                actions=executed,
                states=np.asarray(
                    [row["obs"]["states"] for row in valid], np.float32
                ).reshape(-1, 14),
            )
            done = bool(valid and (valid[-1]["terminated"] or valid[-1]["truncated"]))
            tracking.update(
                start_tick=start,
                end_tick=self.tick,
                executed_steps=len(valid),
                terminal=done,
            )
            io.write_json(self.output / f"tracking_{decision:03d}.json", tracking)
            self.history.append(
                dict(
                    decision=decision,
                    start_tick=start,
                    end_tick=self.tick,
                    response=response,
                    evaluation_method="gpt_only",
                    simulator_decision_receipt=receipt,
                    executed_steps=len(valid),
                    source=self.source,
                    source_detail=response["mode"],
                    prediction_id=None,
                    executed_gripper_closed=self.gripper_history(executed),
                    terminal=done,
                    native_success=bool(valid and valid[-1]["success"]),
                    motion_tracking=tracking,
                )
            )
            io.write_json(self.output / "history.json", self.history)
            io.write_json(
                self.output / "progress.json",
                dict(
                    episode_id=self.episode,
                    step_id=self.tick,
                    evaluation_method="gpt_only",
                    **self.counters,
                ),
            )
            return done

        def act(self, **arguments):
            directory = self._check("robodojo_act", arguments)
            measured = _measured(self._rpc("teacher_observation"))
            try:
                route = self._route(arguments.get("response"), measured)
            except io.InputError:
                raise
            except (ValueError, TypeError, KeyError, AttributeError) as error:
                raise io.InputError(str(error)) from error
            response = dict(
                copy.deepcopy(arguments["response"]), evaluation_method="gpt_only"
            )
            decision, start, trace = len(self.history), self.tick, []
            io.write_json(self.output / f"response_{decision:03d}.json", response)
            # The immutable server's decision recorder accepts eef only; preserve the
            # complete new command in its compatibility envelope, without extra actions.
            envelope = dict(
                response,
                mode="eef",
                target=route[0],
                motion_mode=response["mode"],
                motion_response=response,
                motion_executed_targets=route,
                quaternion_adapter_version=QUATERNION_ADAPTER_VERSION,
                segment_bound_rounding=_segment_rule(),
            )
            receipt = self._rpc(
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
                        response=response,
                    ),
                    simulator_receipt=receipt,
                )
            )
            tracking = dict(
                schema=MOTION_VERSION,
                mode=response["mode"],
                configuration=copy.deepcopy(cfg),
                requested_steps=response["steps"],
                requested_waypoints=len(route),
                segments=[],
                stop_reason="command_budget",
                grasp_success_inferred=False,
                task_success_inferred=False,
                segment_bound_rounding=_segment_rule(),
                quaternion_adapter=dict(
                    _quaternion_rule(),
                    original_response_path=f"response_{decision:03d}.json",
                    targets=[
                        dict(
                            waypoint=index,
                            arm=arm,
                            original_quaternion_wxyz=raw[arm]["quaternion_wxyz"],
                            original_norm=float(
                                np.linalg.norm(raw[arm]["quaternion_wxyz"])
                            ),
                            executed_quaternion_wxyz=target[arm]["quaternion_wxyz"],
                        )
                        for index, (raw, target) in enumerate(
                            zip(
                                (
                                    response["waypoints"]
                                    if response["mode"] == "waypoints"
                                    else [response["target"]]
                                ),
                                route,
                            )
                        )
                        for arm in ARMS
                    ],
                ),
            )
            failure = None
            try:
                if self.source != "gpt_eef":
                    self._rpc(
                        "switch_control_source",
                        source="gpt_eef",
                        reason=response["reason"],
                    )
                    self.source = "gpt_eef"
                for index, target in enumerate(route):
                    if len(trace) >= response["steps"]:
                        break
                    current = _measured(self._rpc("teacher_observation"))
                    activation = _errors(target, current)
                    changed = any(
                        target[arm]["gripper_closed"] != current[arm]["gripper_closed"]
                        for arm in ARMS
                    )
                    segment = dict(
                        index=index,
                        target=target,
                        start_tick=self.tick,
                        executed_steps=0,
                        reached=False,
                        gripper_change=changed,
                        activation_errors=activation,
                        stop_reason="command_budget",
                    )
                    tracking["segments"].append(segment)
                    try:
                        self._segment_bounds(target, current)
                    except RuntimeError:
                        segment["end_tick"] = self.tick
                        segment["boundary_reason"] = "measured_segment_bound"
                        tracking["stop_reason"] = segment["stop_reason"] = (
                            "segment_boundary"
                        )
                        break
                    if changed and index != len(route) - 1:
                        segment["end_tick"] = self.tick
                        segment["boundary_reason"] = "measured_gripper_feedback"
                        tracking["stop_reason"] = segment["stop_reason"] = (
                            "segment_boundary"
                        )
                        break
                    settled = 0
                    while len(trace) < response["steps"]:
                        if resource_guard is not None:
                            resource_guard.check_execution()
                        proposal = self.target_proposal(target)
                        result = self._rpc(
                            "chunk_step",
                            actions=np.asarray([proposal["action"]], np.float32),
                            teacher_request_id=self.request["request_id"],
                        )
                        rows = result["steps"]
                        for row in rows:
                            row["edited_target"] = target
                            row["ik_diagnostics"] = proposal["diagnostics"]
                        trace.extend(rows)
                        self.tick = result["step_id"]
                        segment["executed_steps"] += len(rows)
                        segment["end_tick"] = self.tick
                        if len(rows) != 1 or not rows[0]["valid"]:
                            raise RuntimeError(
                                "Expected exactly one valid physical control ACK"
                            )
                        # Confirmed native terminal takes precedence over a deadline.
                        if rows[0]["terminated"] or rows[0]["truncated"]:
                            tracking["stop_reason"] = segment["stop_reason"] = (
                                "native_terminal"
                            )
                            break
                        if resource_guard is not None:
                            resource_guard.check_execution()
                        current = _measured(self._rpc("teacher_observation"))
                        errors = _errors(target, current)
                        segment["last_errors"] = errors
                        settled = settled + 1 if _within(errors, cfg) else 0
                        segment["settled_controls"] = settled
                        segment["reached"] = settled >= cfg["settle_steps"]
                        if (
                            changed
                            and segment["executed_steps"]
                            >= cfg["max_gripper_command_steps"]
                        ):
                            tracking["stop_reason"] = segment["stop_reason"] = (
                                "gripper_boundary"
                            )
                            break
                        if (
                            response["mode"] != "hold"
                            and not changed
                            and segment["reached"]
                        ):
                            segment["stop_reason"] = "reached"
                            if index == len(route) - 1:
                                tracking["stop_reason"] = "reached"
                            break
                    if tracking["stop_reason"] in (
                        "native_terminal",
                        "gripper_boundary",
                    ):
                        break
                if (
                    response["mode"] == "hold"
                    and len(trace) == response["steps"]
                    and tracking["stop_reason"] != "native_terminal"
                ):
                    tracking["stop_reason"] = "hold_complete"
                    tracking["segments"][-1]["stop_reason"] = "hold_complete"
            except Exception as error:
                failure = error
                from .resources import BudgetExceeded

                tracking["stop_reason"] = (
                    "resource_budget"
                    if isinstance(error, BudgetExceeded)
                    else "execution_error"
                )
                tracking["error_type"] = type(error).__name__
                if tracking["segments"]:
                    tracking["segments"][-1]["stop_reason"] = tracking["stop_reason"]
            done = self._save_motion(
                decision, start, response, receipt, trace, tracking
            )
            if failure is not None:
                # Preserve partial ACKs/history before the adapter closes the episode.
                # Cached teacher_observation adds no render, step, retry or physics.
                self.phase = "act"
                try:
                    self._observation(directory)
                except Exception as observation_error:
                    tracking["observation_error_type"] = type(
                        observation_error
                    ).__name__
                    io.write_json(
                        self.output / f"tracking_{decision:03d}.json", tracking
                    )
                raise failure
            exhausted = (
                self.max_decisions > 0 and len(self.history) >= self.max_decisions
            )
            self.phase = "act"
            final = (
                self.finish("terminal" if done else "decision_budget")
                if done or exhausted
                else None
            )
            return self._observation(directory, result=final)

    MotionTools.__name__ = "MotionTrackingTools"
    return MotionTools
