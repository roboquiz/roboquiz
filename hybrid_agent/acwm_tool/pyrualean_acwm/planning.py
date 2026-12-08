"""Pure, observation-bound Joint14 plans and explicit nominal EE20 conditions.

EE20 below is FK of prescribed joint targets at t+40ms, NOT an assertion that
future measured SDK poses are already known. Qualification compares it with
actual SDK observations after execution before enabling outcome-based choices.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from pyrualean.hosts import robodojo_kinematics as kin
from pyrualean.hosts import robodojo_tools as motion

HZ = 25
HORIZON = 32
CAMS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
ACTION_SEMANTICS = "nominal_link6_EE20_from_frozen_joint_targets; measured_next_EE_training_proxy"


class StalePlanError(RuntimeError):
    """The caller must obtain a fresh observation and compile new plans."""


def plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value


def digest(value):
    return hashlib.sha256(json.dumps(plain(value), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def joint14(state, grips):
    values = []
    for arm in kin.ARMS:
        if arm not in grips or not 0 <= float(grips[arm]) <= 1:
            raise ValueError("Explicit previous commanded gripper01 required; KEEP is not a numeric closure")
        q = np.asarray(state[f"{arm}_arm_joint_state"], dtype=float)
        if q.shape != (6,) or not np.isfinite(q).all():
            raise ValueError("Expected finite measured six-joint arm state")
        values.extend(q)
        values.append(float(grips[arm]))
    return np.asarray(values, dtype=np.float64)


def native_action(row):
    return dict(left_arm_joint_state=row[:6].tolist(), left_ee_joint_state=[float(row[6])],
                right_arm_joint_state=row[7:13].tolist(), right_ee_joint_state=[float(row[13])])


def nominal_ee20(row):
    out = []
    for arm, offset in [("left", 0), ("right", 7)]:
        pose = kin.fk(arm, row[offset:offset + 6])
        out.extend(pose[:3, 3])  # SDK ee_link is link6, not the grasp-point TCP.
        out.extend(pose[:3, 0])
        out.extend(pose[:3, 1])
        out.append(row[offset + 6])
    return np.asarray(out, dtype=np.float32)


def measured_ee20(state, commanded_grips):
    out = []
    for arm in kin.ARMS:
        pose = np.asarray(state[f"{arm}_ee_pose"], dtype=float)
        if pose.shape != (7,) or not np.isfinite(pose).all():
            raise ValueError("Finite SDK link6 xyz+wxyz required")
        r = Rotation.from_quat(pose[[4, 5, 6, 3]]).as_matrix()
        out.extend(pose[:3]); out.extend(r[:, 0]); out.extend(r[:, 1])
        out.append(float(commanded_grips[arm]))
    return np.asarray(out, dtype=np.float32)


@dataclass(frozen=True)
class Snapshot:
    state: dict
    status: dict
    grips: dict
    instruction: str
    images: dict
    fingerprint: str

    @classmethod
    def capture(cls, env, grips):
        obs, status = env.get_obs(), dict(env.get_status())
        images = {c: np.array(obs["vision"][c]["color"], dtype=np.uint8, copy=True) for c in CAMS}
        state = plain(obs["state"])
        instruction = str(obs.get("instruction") or obs.get("instructions") or "")
        image_hashes = {c: hashlib.sha256(p.tobytes()).hexdigest() for c, p in images.items()}
        payload = dict(state=state, step=status.get("step"), instruction=instruction, grips=grips, images=image_hashes)
        for pixels in images.values():pixels.setflags(write=False)
        return cls(state, status, dict(grips), instruction, images, digest(payload))


@dataclass(frozen=True)
class FrozenPlan:
    plan_id: str
    snapshot_hash: str
    spec: dict
    joint_targets: np.ndarray
    ee20: np.ndarray
    active_steps: int

    def verify(self):
        if digest(dict(snapshot=self.snapshot_hash, spec=self.spec, joints=self.joint_targets,
                       ee20=self.ee20, hz=HZ, semantics=ACTION_SEMANTICS)) != self.plan_id:
            raise ValueError("Frozen plan content changed")

    def save(self, root):
        self.verify()
        root = Path(root); root.mkdir(parents=True, exist_ok=False)
        np.savez(root / "actions.npz", joint14=self.joint_targets, nominal_ee20=self.ee20,
                 action_timestamps=np.arange(1, HORIZON + 1) / HZ)
        (root / "plan.json").write_text(json.dumps(dict(plan_id=self.plan_id, snapshot_hash=self.snapshot_hash,
             spec=self.spec, active_steps=self.active_steps, physical_hz=HZ, horizon=HORIZON,
             model_condition_semantics=ACTION_SEMANTICS,
             tail="explicit real hold commands to complete window; not terminal dataset padding"), indent=2) + "\n")


def compile_move(snapshot: Snapshot, spec: dict[str, Any], *, max_joint_step=0.02):
    """No environment calls; the only dependencies are a frozen observation and IK."""
    if not set(spec) <= {"label", "arm", "xyz", "pitch", "yaw", "roll", "path", "gripper"}:
        raise ValueError("Unknown candidate field")
    arm = spec["arm"]
    if arm not in kin.ARMS or spec.get("path", "auto") not in ("auto", "line", "joint"):
        raise ValueError("Invalid arm/path")
    xyz = np.asarray(spec["xyz"], dtype=float)
    if xyz.shape != (3,) or not np.isfinite(xyz).all():raise ValueError("Invalid TCP target")
    if not (-0.65 <= xyz[0] <= 0.65 and -0.58 <= xyz[1] <= 0.48 and 0.78 <= xyz[2] <= 1.35):
        raise ValueError("Target outside the registered tabletop workspace")
    start = {a: np.asarray(snapshot.state[f"{a}_arm_joint_state"], dtype=float) for a in kin.ARMS}
    target, _ = motion._target(arm, start[arm], xyz, spec.get("pitch"), spec.get("yaw"), spec.get("roll"))
    ways, taken, error, note = motion._plan(arm, start[arm], target, spec.get("path", "auto"), start)
    if error or not ways:raise ValueError("Kinematic refusal: " + str(error))
    expanded, previous = [], start[arm]
    for waypoint in ways:
        waypoint = np.asarray(waypoint, dtype=float)
        n = max(1, int(np.ceil(np.max(np.abs(waypoint - previous)) / max_joint_step)))
        expanded.extend(previous + (waypoint - previous) * (i / n) for i in range(1, n + 1))
        previous = waypoint
    row = joint14(snapshot.state, snapshot.grips)
    offset = 0 if arm == "left" else 7
    if "gripper" in spec:
        value = spec["gripper"]
        if not 0 <= float(value) <= 1:raise ValueError("gripper is physical 0=closed 1=open, no KEEP sentinel")
        row[offset + 6] = float(value)
    targets = []
    for waypoint in expanded[:HORIZON]:
        candidate = row.copy();candidate[offset:offset + 6] = waypoint
        targets.append(candidate)
    active = len(targets)
    while len(targets) < HORIZON:targets.append(targets[-1].copy())
    targets = np.asarray(targets, dtype=np.float64)
    ee20 = np.asarray([nominal_ee20(q) for q in targets], dtype=np.float32)
    resolved = dict(spec, resolved_path=taken, planning_note=note)
    plan_id = digest(dict(snapshot=snapshot.fingerprint, spec=resolved, joints=targets,
                          ee20=ee20, hz=HZ, semantics=ACTION_SEMANTICS))
    targets.setflags(write=False);ee20.setflags(write=False)
    return FrozenPlan(plan_id, snapshot.fingerprint, resolved, targets, ee20, active)


def pose_errors(nominal, measured):
    position, angle = [], []
    for offset in (0, 10):
        position.append(float(np.linalg.norm(nominal[offset:offset + 3] - measured[offset:offset + 3])))
        rs = []
        for value in (nominal, measured):
            x, y = value[offset + 3:offset + 6], value[offset + 6:offset + 9]
            rs.append(np.stack((x, y, np.cross(x, y)), axis=1))
        angle.append(float(np.degrees(Rotation.from_matrix(rs[0].T @ rs[1]).magnitude())))
    return position, angle


def execute_prefix(env, snapshot, plan, *, steps=8, tracking_stop_m=0.03, rotation_stop_deg=3.0, record=None):
    plan.verify()
    if not 1 <= steps <= HORIZON:raise ValueError("Invalid execution prefix")
    if Snapshot.capture(env, snapshot.grips).fingerprint != plan.snapshot_hash:
        raise StalePlanError("Stale plan: actual observation changed after preview")
    trace = []
    for i, row in enumerate(plan.joint_targets[:steps]):
        before = dict(env.get_status())
        obs, _, done, info = env.step(native_action(row))
        after = dict(env.get_status())
        if int(after["step"]) - int(before["step"]) != 1:raise RuntimeError("Native step count did not advance exactly once")
        grips = {"left": float(row[6]), "right": float(row[13])}
        actual = measured_ee20(obs["state"], grips)
        position, angle = pose_errors(plan.ee20[i], actual)
        event = dict(plan_id=plan.plan_id, index=i, native_action=plain(row), nominal_ee20=plain(plan.ee20[i]),
                     actual_measured_next_ee20=plain(actual), measured_opening={a:plain(obs["state"][f"{a}_ee_joint_state"]) for a in kin.ARMS},
                     position_error_m=position, rotation_error_deg=angle, status=after, done=bool(done))
        if before.get("simulation_time_s") is not None and after.get("simulation_time_s") is not None:
            event["actual_dt_s"] = after["simulation_time_s"] - before["simulation_time_s"]
            if abs(event["actual_dt_s"] - 1 / HZ) > 1e-6:raise RuntimeError("Simulator action clock does not match 25Hz")
        trace.append(event)
        if record is not None:record(i, obs, event)
        if done or max(position) > tracking_stop_m or max(angle)>rotation_stop_deg:break
    return trace, grips
