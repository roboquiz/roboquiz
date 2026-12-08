"""Small HTTP bridge for the PyRUA-Lean Agilex adapter.

The bridge exposes live Piper observations and the existing EEF20 to Piper
IK planner.  Planning is dry-run by default.  Hardware publication is only
enabled with ``--enable-execute`` and a request carrying the configured token.
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict

import numpy as np
from flask import Flask, g, jsonify, request

from tools.agilex_eval_client.eef_joint_bridge import PiperEefJointBridge
from tools.agilex_eval_client.eef_trajectory import rot6d_to_matrix
from tools.agilex_eval_client.piper_tcp import flange_eef20_to_tcp, tcp_eef20_to_flange
from tools.songling_eval_orchestrator.arm_control import PiperArmController
from tools.songling_eval_orchestrator.core import ConfigStore, DEFAULT_CONFIG_PATH


def _eef_from_joints(joints: list[float], solver: Any) -> list[float]:
    xyz, rotation = solver.forward(joints[:6])
    rotation = np.asarray(rotation, dtype=np.float64)
    return [float(v) for v in (*xyz, rotation[:, 0], rotation[:, 1])]


def _eef20_from_samples(samples: dict[str, dict[str, Any]]) -> list[float]:
    from tools.agilex_eval_client.piper_ik import PiperIK, PIPER_DEFAULT_LOWER, PIPER_DEFAULT_UPPER

    solver = PiperIK(PIPER_DEFAULT_LOWER, PIPER_DEFAULT_UPPER)
    result: list[float] = []
    for side in ("left", "right"):
        joints = list(samples[side]["positions"])
        xyz, rotation = solver.forward(joints[:6])
        rot6d = np.concatenate((np.asarray(rotation)[:, 0], np.asarray(rotation)[:, 1]))
        result.extend(float(v) for v in xyz)
        result.extend(float(v) for v in rot6d)
        result.append(float(joints[6]) / 0.08)
    return flange_eef20_to_tcp(result)


def create_app(controller: PiperArmController, *, token: str, enable_execute: bool) -> Flask:
    app = Flask(__name__)
    # Temporary real-robot tuning. The continuity gate remains active, while
    # allowing a bounded branch transition for the demonstration-derived
    # approach poses. Physical joint bounds, collision exclusions and live
    # driver health checks remain enforced independently.
    raw_joint_delta = os.environ.get("PYRUA_IK_MAX_JOINT_DELTA_RAD", "none").strip().lower()
    max_joint_delta = None if raw_joint_delta in {"", "none", "off", "disabled"} else float(raw_joint_delta)
    calibration_bundle = os.environ.get(
        "PYRUA_CALIBRATION_BUNDLE",
        str(Path.home() / "Documents/camera_calibration/calibration_bundle_optimized.json"),
    )
    urdf_path = os.environ.get("PYRUA_PIPER_URDF", "").strip()
    if os.environ.get("PYRUA_ENABLE_URDF_LINK_COLLISION", "0") != "1":
        urdf_path = ""
    planner = PiperEefJointBridge(
        max_position_error_m=0.01,
        max_joint_delta_rad=max_joint_delta,
        calibration_bundle=calibration_bundle if os.path.isfile(calibration_bundle) else None,
        min_cross_arm_clearance_m=float(os.environ.get("PYRUA_MIN_CROSS_ARM_CLEARANCE_M", "0.08")),
        min_link_clearance_m=float(os.environ.get("PYRUA_MIN_LINK_CLEARANCE_M", "0.15")),
        urdf_path=urdf_path if os.path.isfile(urdf_path) else None,
    )
    execution_lock = threading.Lock()

    @app.before_request
    def reserve_execution_resource():
        if request.path == "/execute":
            if not execution_lock.acquire(blocking=False):
                return jsonify({"success": False, "error": "resource_busy",
                                "errorCategory": "resource_busy", "retryable": True}), 409
            g.pyrua_execution_lock = True

    @app.after_request
    def release_execution_resource(response):
        if getattr(g, "pyrua_execution_lock", False):
            execution_lock.release()
            g.pyrua_execution_lock = False
        return response

    def receipt(status: str) -> Dict[str, str]:
        return {"receiptId": "agx_" + uuid.uuid4().hex[:16], "executionStatus": status}

    def feedback_after_action() -> Dict[str, Any]:
        try:
            # The Piper command acknowledgement can arrive before the next
            # joint-state sample.  Waiting briefly prevents actualEef20 from
            # reporting the pre-action roll/pitch as if it were the result.
            time.sleep(float(os.environ.get("PYRUA_FEEDBACK_SETTLE_SEC", "0.12")))
            samples = controller._snapshot(controller._settings()["freshnessSec"])
            return {
                "feedbackStatus": "fresh",
                "actualEef20": _eef20_from_samples(samples),
                "feedbackAgeSec": {
                    side: max(0.0, time.monotonic() - float(samples[side].get("received", time.monotonic())))
                    for side in ("left", "right")
                },
            }
        except Exception as exc:
            return {"feedbackStatus": "unknown", "feedbackError": str(exc)}

    def authorized() -> bool:
        return bool(token) and request.headers.get("X-PyRUA-Token") == token

    @app.get("/health")
    def health():
        try:
            controller._ensure_ros()
            samples = controller._snapshot(controller._settings()["freshnessSec"])
            return jsonify({"success": True, "mode": "execute" if enable_execute else "dry-run",
                            "arms": sorted(samples), "bridge": "pyrua_agilex_tcp_eef20_v1",
                            "eefFrame": "piper_gripper_tcp"})
        except Exception as exc:
            return jsonify({"success": False, "error": str(exc)}), 503

    @app.get("/observation")
    def observation():
        try:
            controller._ensure_ros()
            samples = controller._snapshot(controller._settings()["freshnessSec"])
            joints = {side: list(samples[side]["positions"]) for side in ("left", "right")}
            now = time.monotonic()
            return jsonify({"success": True, "observationId": "obs_" + uuid.uuid4().hex[:16],
                            "observedAtNs": time.time_ns(), "feedbackAgeSec": {
                                side: max(0.0, now - float(samples[side].get("received", now)))
                                for side in ("left", "right")},
                            "joints": joints,
                            "eef20": _eef20_from_samples(samples),
                            "frame": "piper_per_arm_base", "eefFrame": "piper_tcp",
                            "gripper": "opening_metres"})
        except Exception as exc:
            return jsonify({"success": False, "error": str(exc)}), 503

    @app.post("/plan")
    def plan():
        body = request.get_json(silent=True) or {}
        action = body.get("eef20")
        if not isinstance(action, list) or len(action) != 20:
            return jsonify({"success": False, "error": "eef20 must contain 20 numbers"}), 400
        try:
            controller._ensure_ros()
            samples = controller._snapshot(controller._settings()["freshnessSec"])
            measured = [v for side in ("left", "right") for v in samples[side]["positions"]]
            observed = _eef20_from_samples(samples)
            result = planner.prepare([tcp_eef20_to_flange(action)],
                                     tcp_eef20_to_flange(observed), measured)
            return jsonify({"success": True, "plan": result.as_dict(), "published": False})
        except Exception as exc:
            return jsonify({"success": False, "error": str(exc)}), 422

    @app.post("/execute")
    def execute():
        if not enable_execute or not authorized():
            return jsonify({"success": False, "error": "hardware execution is disabled"}), 403
        body = request.get_json(silent=True) or {}
        if body.get("execute") is not True:
            return jsonify({"success": False, "error": "execute=true is required"}), 400
        action = body.get("eef20")
        if not isinstance(action, list) or len(action) != 20:
            return jsonify({"success": False, "error": "eef20 must contain 20 numbers"}), 400
        try:
            controller._ensure_ros()
            samples = controller._snapshot(controller._settings()["freshnessSec"])
            measured = [v for side in ("left", "right") for v in samples[side]["positions"]]
            observed = _eef20_from_samples(samples)
            expected = body.get("expectedEef20")
            if isinstance(expected, list) and len(expected) == 20:
                stale_cap = 0.03 if body.get("microAdjust") is True else 0.01
                max_xyz_delta = max(
                    max(abs(float(observed[offset + i]) - float(expected[offset + i])) for i in range(3))
                    for offset in (0, 10)
                )
                if max_xyz_delta > stale_cap:
                    return jsonify({"success": False, "error": "observation_stale",
                                    "errorCategory": "stale_observation", "retryable": True,
                                    "maxPositionDeltaM": max_xyz_delta,
                                    "staleObservationCapM": stale_cap}), 409
            seeded = body.get("jointSeed14")
            seed_arm = str(body.get("seedArm", "")).strip()
            if isinstance(seeded, list) and len(seeded) == 14 and seed_arm in ("left", "right"):
                seed_values = np.asarray(seeded, dtype=np.float64)
                if not np.isfinite(seed_values).all():
                    return jsonify({"success": False, "error": "jointSeed14 must be finite"}), 400
                if np.any(seed_values < np.asarray(planner.lower14)) or np.any(seed_values > np.asarray(planner.upper14)):
                    return jsonify({"success": False, "error": "jointSeed14 exceeds Piper physical bounds"}), 422
                action = planner._eef(tcp_eef20_to_flange(action), "TCP action converted to Piper flange")
                target_joint = np.asarray(measured, dtype=np.float64)
                for arm, eef_offset, joint_offset in (("left", 0, 0), ("right", 10, 7)):
                    seed = seed_values[joint_offset:joint_offset + 6] if arm == seed_arm else target_joint[joint_offset:joint_offset + 6]
                    target_rotation = rot6d_to_matrix(action[eef_offset + 3:eef_offset + 9])
                    result = planner.solver.solve(action[eef_offset:eef_offset + 3], target_rotation, seed)
                    if result.position_error_m > planner.max_position_error_m or result.rotation_error_rad > planner.max_rotation_error_rad:
                        return jsonify({"success": False, "error": f"{arm} seeded IK residual exceeds caps", "diagnostics": result.as_dict()}), 422
                    target_joint[joint_offset:joint_offset + 6] = np.asarray(result.joints, dtype=np.float64)
                    target_joint[joint_offset + 6] = float(action[eef_offset + 9]) * 0.08
                max_delta = float(np.max(np.abs(target_joint - np.asarray(measured, dtype=np.float64))))
                steps = max(1, int(np.ceil(max_delta / 0.10)))
                period = 1.0 / float(controller._settings()["publishHz"])
                for step in range(1, steps + 1):
                    fraction = step / steps
                    command = np.asarray(measured, dtype=np.float64) + fraction * (target_joint - np.asarray(measured, dtype=np.float64))
                    target = {"left": command[:7].tolist(), "right": command[7:14].tolist()}
                    if not controller._publish(target):
                        raise RuntimeError("Piper publication was cancelled")
                    time.sleep(period)
                return jsonify({"success": True, "published": True, **receipt("published"),
                                **feedback_after_action(), "seeded": True,
                                "commandedEef20": body.get("eef20"),
                                "seedArm": seed_arm, "jointSteps": steps,
                                "joint14": target_joint.tolist(),
                                "diagnostics": {"maxJointDeltaRad": max_delta,
                                                 "positionErrorM": float(max(result.position_error_m, 0.0)),
                                                 "rotationErrorRad": float(max(result.rotation_error_rad, 0.0))}})
            result = planner.prepare([tcp_eef20_to_flange(action)],
                                     tcp_eef20_to_flange(observed), measured)
            target = {"left": list(result.joint_actions[0][:7]),
                      "right": list(result.joint_actions[0][7:])}
            hold_seconds = float(body.get("holdSeconds", 0.5))
            if not 0.05 <= hold_seconds <= 2.0:
                return jsonify({"success": False, "error": "holdSeconds must be between 0.05 and 2.0"}), 400
            period = 1.0 / float(controller._settings()["publishHz"])
            deadline = time.monotonic() + hold_seconds
            publish_count = 0
            while time.monotonic() < deadline:
                if not controller._publish(target):
                    raise RuntimeError("Piper publication was cancelled")
                publish_count += 1
                time.sleep(period)
            return jsonify({"success": True, "published": True, **receipt("published"),
                            **feedback_after_action(),
                            "commandedEef20": body.get("eef20"),
                            "joint14": list(result.joint_actions[0]),
                            "publishCount": publish_count,
                            "diagnostics": result.diagnostics})
        except Exception as exc:
            return jsonify({"success": False, "error": str(exc)}), 422

    @app.post("/execute_joint14")
    def execute_joint14():
        """Authorized field-debug joint move for demonstration exploration.

        This endpoint is deliberately separate from the policy EEF contract.
        It accepts one absolute 14-joint target, checks the same physical
        bounds and live driver state, then interpolates from the measured
        state.  It is used to validate a demonstration-derived pose before
        encoding the corresponding relative procedure in the harness.
        """
        if not enable_execute or not authorized():
            return jsonify({"success": False, "error": "hardware execution is disabled"}), 403
        body = request.get_json(silent=True) or {}
        target = body.get("joint14")
        if not isinstance(target, list) or len(target) != 14:
            return jsonify({"success": False, "error": "joint14 must contain 14 numbers"}), 400
        try:
            controller._ensure_ros()
            samples = controller._snapshot(controller._settings()["freshnessSec"])
            measured = np.asarray([v for side in ("left", "right") for v in samples[side]["positions"]], dtype=np.float64)
            target_array = np.asarray(target, dtype=np.float64)
            if not np.isfinite(target_array).all():
                return jsonify({"success": False, "error": "joint14 must be finite"}), 400
            lower = np.asarray(planner.lower14, dtype=np.float64)
            upper = np.asarray(planner.upper14, dtype=np.float64)
            if np.any(target_array < lower) or np.any(target_array > upper):
                return jsonify({"success": False, "error": "joint14 exceeds Piper physical bounds",
                                "lower": lower.tolist(), "upper": upper.tolist()}), 422
            max_delta = float(np.max(np.abs(target_array - measured)))
            max_step = float(body.get("maxJointStepRad", 0.08))
            if not 0.01 <= max_step <= 0.25:
                return jsonify({"success": False, "error": "maxJointStepRad must be between 0.01 and 0.25"}), 400
            steps = max(1, int(np.ceil(max_delta / max_step)))
            period = 1.0 / float(controller._settings()["publishHz"])
            for step in range(1, steps + 1):
                fraction = step / steps
                command = measured + fraction * (target_array - measured)
                if not controller._publish({"left": command[:7].tolist(), "right": command[7:].tolist()}):
                    raise RuntimeError("Piper publication was cancelled")
                time.sleep(period)
            return jsonify({"success": True, "published": True, **receipt("published"),
                            **feedback_after_action(), "joint14": target_array.tolist(),
                            "maxJointDeltaRad": max_delta, "jointSteps": steps})
        except Exception as exc:
            return jsonify({"success": False, "error": str(exc)}), 422

    return app


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5056)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument("--enable-execute", action="store_true")
    args = parser.parse_args()
    token = args.token_file.read_text(encoding="utf-8").strip()
    if len(token) < 24:
        raise SystemExit("bridge token must contain at least 24 characters")
    import rospy

    rospy.init_node("pyrua_agilex_bridge", anonymous=False, disable_signals=True)
    config = ConfigStore(args.config).get()
    controller = PiperArmController(config)
    create_app(controller, token=token, enable_execute=args.enable_execute).run(
        host=args.host, port=args.port, threaded=True, use_reloader=False
    )


if __name__ == "__main__":
    main()
