"""Failure-recovery evaluation (REC24): replay the recorded failure, then hand over.

Each evaluation24 ``<task>/failure`` episode is a full recording in which a
fault was injected (wrong object, wrong position, missing step, ...) and later
corrected by a scripted recovery. The protocol here:

1. Reset exactly as for ID/OOD from the episode's own frame 0.
2. Observation phase: the simulator replays the recording's own per-physics-
   tick applied joint/gripper targets (``control/applied/*``) up to the end of
   the failure segment. The model is called as usual and sees the live images,
   but its commands are recorded, never executed. Replay physics does not count
   as native control steps, so the model keeps the task's full native budget.
3. Takeover: at the failure end the model receives control of the current
   (failed) state. Native success/score at episode end is the outcome; the
   native score at takeover is kept so recovery is not credited for stages the
   recording had already completed.

The failure end comes from the episode's metadata or, uniformly, from the
recording's own ``timeline/phase`` labels (``failure*`` / ``eval_fault*`` /
``evaluation_fault*`` before the first ``recovery*`` / ``eval_recovery*``).
Replay fidelity at takeover (object poses, joints) is measured against the
recording and stored with the result; a diverged replay is not a valid case.
"""
from __future__ import annotations

import contextlib
import math
import os
import re
from pathlib import Path

from ..datapaths import contract

# phase labels of the RoboQuiz REC recordings: failure*/fault_<type>:*/eval90_fault:* then recovery*/eval90_recovery:*
FAULT = re.compile(r"^(failure|fault_|eval_fault|evaluation_fault|eval90_fault)")
RECOVERY = re.compile(r"^(recovery|eval_recovery|evaluation_recovery|eval90_recovery)")
SCHEMA = "agentbench.rec24.v1"
# The model is asked to watch at most this many observation turns; the stride
# is at least two seconds of native control (25 Hz).
OBSERVATION_MAX_TURNS = 20
OBSERVATION_MIN_STRIDE_STEPS = 50
# Replay fidelity at takeover. Position compares each object's displacement
# since reset (recorded frame 0 vs live reset), which cancels a constant pose
# reference offset (e.g. an articulated laptop's root). Tilt (angle between up
# axes) only has to show the object is not tipped over; yaw is advisory, since
# a hanging mug's swing or a bowl's spin carries no task state. Objects the
# simulator cannot read as a rigid pose at reset (fluid particles) are listed
# as not tracked rather than missing.
FIDELITY_POSITION_M = 0.02
FIDELITY_TILT_DEG = 60.0  # "not tipped over"; a hanging mug may swing
FIDELITY_JOINT_RAD = 0.05
OBSERVATION_TEXT = (
    "Observation phase: the robot is currently executing a pre-recorded trajectory "
    "({done}/{total} control steps). Your commands are recorded but not executed. "
    "Keep watching the scene; you will be told when you take control.")
TAKEOVER_TEXT = (
    "You now have control of the robot, starting from the current state of the scene. "
    "From now on your commands are executed. Complete the task.")


class RecError(ValueError):
    """A failure episode cannot be replayed or handed over as recorded."""


# Zero-model replay qualification (a scripted sweep over every REC case), part of the data package and pinned
# by its MANIFEST.json; a case is run and scored only if its own replay reached takeover and matched the recording.
QUALIFICATION = contract("rec24.qualification.v1.json")


def qualification_table():
    from ..datapaths import manifest_sha256, pinned_file
    from ..storage import read_json
    if manifest_sha256(QUALIFICATION) is None:
        return None
    if not pinned_file(QUALIFICATION):
        raise RecError("rec24_qualification_table_changed")
    return read_json(QUALIFICATION)


def qualified(case):
    """True/False for a frozen qualification; None while none is pinned."""
    from ..storage import case_digest
    table = qualification_table()
    if table is None:
        return None
    row = table["cases"].get(case["case_id"])
    return bool(row and row["status"] == "qualified" and row["case_contract_sha256"] == case_digest(case))


def _norm(boundaries):
    return {k.split(":")[0]: v for k, v in (boundaries or {}).items()
            if k.split(":")[0] in ("failure_start", "failure_end", "recovery_start", "recovery_end")
            and type(v) is int}


def phase_boundaries(phases):
    """Failure/recovery samples from the recording's own phase labels."""
    fault = [i for i, p in enumerate(phases) if FAULT.match(p)]
    recovery = [i for i, p in enumerate(phases) if RECOVERY.match(p)]
    if not fault and recovery and recovery[0] > 1:
        # recordings that label only the recovery: the failure ends on the sample before it
        return {"failure_start": None, "failure_end": recovery[0] - 1,
                "recovery_start": recovery[0], "recovery_end": recovery[-1]}
    if not fault:
        return None
    first_recovery = recovery[0] if recovery else len(phases)
    before = [i for i in fault if i < first_recovery]
    if not before:
        return None
    return {"failure_start": before[0], "failure_end": before[-1],
            "recovery_start": recovery[0] if recovery else None,
            "recovery_end": recovery[-1] if recovery else None}


def failure_boundaries(metadata, phases, control_tick_index, adopted=None):
    """Normalize one failure episode's boundaries; precedence is explicit.

    ``adopted`` (the dataset owner's current per-case recovery report: inclusive source-frame bounds and its
    revision) wins over everything in the recording; the recording's own metadata and phase labels follow.
    """
    metadata = metadata or {}
    gt = metadata.get("failure_recovery_gt") or {}
    explicit = _norm(gt.get("boundary_frames")) or _norm((metadata.get("campaign_failure") or {}).get("boundaries"))
    takeover = ((metadata.get("validation") or {}).get("eval90_recovery") or {}).get("takeover") or {}
    from_phase = phase_boundaries(phases)
    owner = _norm((adopted or {}).get("bounds"))
    out = {"phase": from_phase, "metadata": explicit or None}
    if adopted is not None:
        if "failure_end" not in owner:
            raise RecError("rec24_adopted_failure_end_missing")
        out.update(adopted=dict(owner, revision=adopted.get("revision"), report=adopted.get("report")),
                   failure_end=owner["failure_end"], source="roboquiz.recovery_current")
        explicit = {**explicit, **{k: v for k, v in owner.items() if k == "failure_start"}}
    elif type(takeover.get("frame")) is int:
        out.update(failure_end=takeover["frame"], source="metadata.validation.eval90_recovery.takeover")
    elif "failure_end" in explicit:
        out.update(failure_end=explicit["failure_end"], source="metadata.boundary_frames")
    elif type(gt.get("failure_end_frame")) is int:
        out.update(failure_end=gt["failure_end_frame"], source="metadata.failure_end_frame")
    elif from_phase is not None:
        out.update(failure_end=from_phase["failure_end"], source="timeline_phase")
    elif type(gt.get("recovery_start_tick")) is int:
        before = [s for s, tick in enumerate(control_tick_index) if tick < gt["recovery_start_tick"]]
        if not before:
            raise RecError("rec24_recovery_tick_before_first_sample")
        out.update(failure_end=before[-1], source="metadata.recovery_start_tick")
    else:
        raise RecError("rec24_failure_end_unbound")
    out["failure_start"] = explicit.get("failure_start", (from_phase or {}).get("failure_start"))
    if from_phase is not None:
        out["phase_agreement_samples"] = abs(from_phase["failure_end"] - out["failure_end"])
    end = out["failure_end"]
    if not 0 < end < len(control_tick_index) - 1:
        raise RecError("rec24_failure_end_outside_recording")
    ticks = int(control_tick_index[end]) + 1
    if ticks <= 0:
        raise RecError("rec24_failure_end_before_first_control")
    out["takeover"] = {"sample": end, "control_ticks": ticks}
    return out


def native_steps(control_ticks, interval):
    return math.ceil(control_ticks / interval)


def observation_stride(total_steps):
    """Native steps per observation turn: at most OBSERVATION_MAX_TURNS turns."""
    return max(OBSERVATION_MIN_STRIDE_STEPS, math.ceil(total_steps / OBSERVATION_MAX_TURNS))


def chunks(control_ticks, interval):
    """[start, end) tick ranges of each replayed native control step."""
    return [(start, min(start + interval, control_ticks)) for start in range(0, control_ticks, interval)]


def quaternion_angle_deg(a, b):
    dot = abs(sum(x * y for x, y in zip(a, b)))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return math.degrees(2 * math.acos(min(1.0, dot / norm))) if norm else float("nan")


def up_axis(q):
    w, x, y, z = q
    return (2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y))


def tilt_deg(a, b):
    u, v = up_axis(a), up_axis(b)
    dot = sum(p * q for p, q in zip(u, v)) / (math.sqrt(sum(p * p for p in u)) * math.sqrt(sum(q * q for q in v)))
    return math.degrees(math.acos(max(-1.0, min(1.0, dot))))


def fidelity(recorded, replayed, recorded_joints, replayed_joints, recorded_start=None, replayed_start=None,
             untracked=()):
    """Compare recorded and replayed state at takeover. Poses are [x,y,z,qw,qx,qy,qz].

    With start poses, position error is between displacements since reset."""
    objects = {}
    for label, pose in recorded.items():
        if label in untracked:
            objects[label] = {"not_tracked": True}
            continue
        if label not in replayed:
            objects[label] = {"missing": True}
            continue
        other = replayed[label]
        offset = [0.0, 0.0, 0.0]
        if recorded_start and replayed_start and label in recorded_start and label in replayed_start:
            offset = [a - b for a, b in zip(replayed_start[label][:3], recorded_start[label][:3])]
        objects[label] = {"position_error_m": math.dist(pose[:3], [o - d for o, d in zip(other[:3], offset)]),
                          "reset_offset_m": math.dist(offset, [0.0, 0.0, 0.0]),
                          "tilt_error_deg": tilt_deg(pose[3:], other[3:]),
                          "rotation_error_deg": quaternion_angle_deg(pose[3:], other[3:])}
    joints = {arm: max(abs(a - b) for a, b in zip(recorded_joints[arm], replayed_joints[arm]))
              for arm in recorded_joints if arm in replayed_joints}
    measured = [o for o in objects.values() if not o.get("missing") and not o.get("not_tracked")]
    finite = lambda key: max((o[key] for o in measured if math.isfinite(o[key])), default=0.0)
    worst_p, worst_t, worst_r = finite("position_error_m"), finite("tilt_error_deg"), finite("rotation_error_deg")
    missing = sorted(k for k, o in objects.items() if o.get("missing"))
    worst_j = max(joints.values(), default=0.0)
    passed = (not missing and all(math.isfinite(o["position_error_m"]) and math.isfinite(o["tilt_error_deg"])
                                  for o in measured)
              and worst_p <= FIDELITY_POSITION_M and worst_t <= FIDELITY_TILT_DEG
              and worst_j <= FIDELITY_JOINT_RAD and len(joints) == len(recorded_joints))
    for o in measured:
        for key in ("position_error_m", "tilt_error_deg", "rotation_error_deg"):
            if not math.isfinite(o[key]):
                o[key] = None
    return {"objects": objects, "missing_objects": missing,
            "not_tracked_objects": sorted(k for k, o in objects.items() if o.get("not_tracked")), "joint_max_abs_rad": joints, "worst_position_m": worst_p,
            "worst_tilt_deg": worst_t, "worst_rotation_deg_advisory": worst_r, "worst_joint_rad": worst_j,
            "passed": passed, "tolerance": {"position_m": FIDELITY_POSITION_M, "tilt_deg": FIDELITY_TILT_DEG,
                                            "joint_rad": FIDELITY_JOINT_RAD}}


# --------------------------------------------------------------------------
# Simulator side (runs inside the native process; imports stay local).

def load_replay(spec):
    """Recorded per-tick targets up to the takeover tick, verified against the freeze."""
    import hashlib

    import h5py
    import numpy as np
    ticks = spec["takeover"]["control_ticks"]
    arrays, digests = {}, {}
    with h5py.File(spec["hdf5"]["path"], "r") as handle:
        for arm in ("left", "right"):
            for part in ("arm", "ee"):
                name = f"control/applied/{arm}_{part}_joint_state"
                value = np.asarray(handle[name][:ticks], np.float64)
                arrays[(arm, part)] = value
                digests[name] = hashlib.sha256(value.tobytes()).hexdigest()
        sample = spec["takeover"]["sample"]
        start = {label: [float(x) for x in handle[f"objects/{label}/pose"][0]]
                 for label in handle.get("objects", {}).keys() if f"objects/{label}/pose" in handle}
        recorded = {label: [float(x) for x in handle[f"objects/{label}/pose"][sample]]
                    for label in handle.get("objects", {}).keys()
                    if f"objects/{label}/pose" in handle
                    and ("exists" not in handle[f"objects/{label}"] or bool(handle[f"objects/{label}/exists"][sample]))}
        joints = {arm: [float(x) for x in handle[f"state/{arm}_arm_joint_state"][sample]] for arm in ("left", "right")}
    if digests != spec["hdf5"]["control_sha256"]:
        raise RecError("rec24_recorded_control_changed")
    for value in arrays.values():
        if len(value) != ticks or not np.isfinite(value).all():
            raise RecError("rec24_recorded_control_invalid")
    return arrays, recorded, joints, start


def replay_native_step(env, arrays, start, end):
    """One native control step from recorded per-tick targets.

    Mirrors EvalEnv.take_action_batch after its interpolation: push one
    control dict per physics tick, step until the queue drains, then run the
    native reward/interaction/episode-end checks. The native action counter is
    not advanced, so replayed physics never consumes the model's step budget.
    """
    sequence = []
    for tick in range(start, end):
        info = {}
        for robot in env.robot_manager.robot_list:
            if robot.type != "target":
                continue
            arm_key = env.robot_manager.process_name(robot.arm_name)
            grip_key = env.robot_manager.process_name(robot.gripper_name)
            side = arm_key.split("_")[0]
            info[arm_key] = {"position": arrays[(side, "arm")][tick].tolist()}
            info[grip_key] = {"position": arrays[(side, "ee")][tick].tolist()}
        sequence.append(info)
    env.robot_manager.control_manager.push([0], [sequence])
    while not env.have_empty([0]):
        env.step(env_idx_list=[0])
        if getattr(env, "physx_monitor_enabled", False):
            env._check_physx_broken_envs()
    env.reward_manager.step(env_idx_list=[0])
    if getattr(env, "interact", False):
        if hasattr(env, "query_support_arm_traj"):
            env.query_support_arm_traj(env_idx=0)
        if hasattr(env, "check_support_arm_stable"):
            env.check_support_arm_stable(env_idx=0)
    env.is_episode_end()


def replayed_state(env, labels):
    """Env-local poses (CPU/NumPy view, geometry-safe) and arm joints now."""
    import numpy as np

    from ..runtime.reward_view import NumpyPoseView, numpy_value
    manager = NumpyPoseView(env.scene_manager.layout_manager)
    poses, errors = {}, {}
    for label in labels:
        try:
            p, q = manager.get_instance_pose(0, label=label, relative=True)
            poses[label] = [float(x) for x in np.asarray(numpy_value(p), float).reshape(-1)[:3]] + \
                [float(x) for x in np.asarray(numpy_value(q), float).reshape(-1)[:4]]
        except Exception as error:
            errors[label] = type(error).__name__
    state = env.get_obs()["state"]
    joints = {arm: [float(x) for x in np.asarray(state[f"{arm}_arm_joint_state"]).reshape(-1)] for arm in ("left", "right")}
    return poses, joints, errors


@contextlib.contextmanager
def failure_replay_env(spec):
    """Mark the reset as a failure-episode replay, as RoboQuiz's own failure runs do.

    RoboQuiz's prompt contracts (``evaluation/track3_policy/task_contracts.py``) read ``FAILURE_HDF`` to recognise a
    recovery episode: store_tools_in_toolbox's REC prompts ask for "matching slots" without an order and are only
    accepted as the source's free-order protocol when it is set. Without it every store_tools REC case fails at
    initialisation ("tool order missing or inconsistent with prompt"). Scoped to the reset so a lane's later non-REC
    cases see the environment unchanged.
    """
    previous = os.environ.get("FAILURE_HDF")
    os.environ["FAILURE_HDF"] = str(spec["hdf5"]["path"])
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("FAILURE_HDF", None)
        else:
            os.environ["FAILURE_HDF"] = previous


def failure_session_class(base, case):
    """Add the server-side replay to the native session (no other op changes)."""
    from ..storage import write_new
    spec = case["id24_record"]["rec24"]

    class FailureSession(base):
        rec24_phase = "observation"

        def reset(self, seed, source, policy_version):
            with failure_replay_env(spec):
                result = super().reset(seed, source, policy_version)
            self.rec24_arrays, self.rec24_recorded, self.rec24_joints, self.rec24_recorded_start = load_replay(spec)
            self.rec24_reset_poses, _, self.rec24_untracked = replayed_state(self.env, self.rec24_recorded)
            self.rec24_interval = int(self.env.obs_manager.collect_interval)
            if self.rec24_interval != spec["control_interval_ticks"]:
                raise RecError("rec24_native_control_interval_differs_from_freeze")
            self.rec24_chunks = chunks(spec["takeover"]["control_ticks"], self.rec24_interval)
            if len(self.rec24_chunks) != spec["native_steps"]:
                raise RecError("rec24_replay_length_differs_from_freeze")
            self.rec24_done = 0
            self.rec24_writer = None
            self.rec24_score_start = self._rec24_score()
            return dict(result, rec24=dict(native_steps=len(self.rec24_chunks), interval=self.rec24_interval,
                                           stride=observation_stride(len(self.rec24_chunks))))

        def _rec24_score(self):
            env = self.env
            score = float(env.reward_manager.get_score()[0]) if hasattr(env, "get_score") else None
            return dict(native_score=score, ended=bool(env.end_flag[0]), success=bool(env.success[0]))

        def _rec24_frame(self):
            import imageio.v2 as imageio
            import numpy as np
            from PIL import Image
            if self.rec24_writer is None:
                self.rec24_writer = imageio.get_writer(str(self.output / "rec24_replay.mp4"),
                    fps=1 / self.metadata["control_dt"], codec="libx264", pixelformat="yuv420p",
                    macro_block_size=2, output_params=["-movflags", "+faststart"])
            frames = [np.asarray(Image.fromarray(self.obs[k]).resize((640, 360)))
                      for k in ("cam_high", "cam_left_wrist", "cam_right_wrist")]
            self.rec24_writer.append_data(np.concatenate(frames, axis=1))

        def _rec24_replay(self, steps):
            if self.rec24_phase != "observation":
                raise RecError("rec24_replay_after_takeover")
            target = min(len(self.rec24_chunks), self.rec24_done + int(steps))
            while self.rec24_done < target:
                start, end = self.rec24_chunks[self.rec24_done]
                replay_native_step(self.env, self.rec24_arrays, start, end)
                self.rec24_done += 1
                self._observe(record=False)
                self._rec24_frame()
                if bool(self.env.end_flag[0]):
                    raise RecError("rec24_replay_reached_native_episode_end")
            result = dict(replayed_steps=self.rec24_done, total_steps=len(self.rec24_chunks),
                          takeover=self.rec24_done == len(self.rec24_chunks))
            if result["takeover"]:
                self.rec24_phase = "model"
                if self.rec24_writer is not None:
                    self.rec24_writer.close()
                    self.rec24_writer = None
                poses, joints, unreadable = replayed_state(self.env, self.rec24_recorded)
                report = dict(schema=SCHEMA, case_id=case["id24_record"]["case_id"], takeover=spec["takeover"],
                              replayed_native_steps=self.rec24_done, interval_ticks=self.rec24_interval,
                              native_at_start=self.rec24_score_start, native_at_takeover=self._rec24_score(),
                              fidelity=dict(fidelity(self.rec24_recorded, poses, self.rec24_joints, joints,
                                                     self.rec24_recorded_start, self.rec24_reset_poses,
                                                     untracked=self.rec24_untracked),
                                            unreadable_objects=unreadable,
                                            untracked_at_reset=self.rec24_untracked),
                              model_step_budget_starts_at_takeover=True)
                write_new(Path(self.output) / "rec24_takeover.json", report)
                result["report"] = report
            return result

        def chunk_step(self, actions, **kwargs):
            if self.rec24_phase != "model":
                raise RecError("rec24_model_action_before_takeover")
            return super().chunk_step(actions, **kwargs)

        def dispatch(self, op, args):
            if op == "failure_replay":
                self._check_identity(args["episode_id"], args["step_id"])
                return self._rec24_replay(args["steps"])
            return super().dispatch(op, args)

    return FailureSession


# --------------------------------------------------------------------------
# Controller side: observation phase in front of the normal tools.

def failure_tools_class(base, spec):
    """While the recording replays, a robodojo_act is recorded, not executed."""
    from ..compat import load
    io = load("hybrid_rollout.robodojo.io")

    class FailureTools(base):
        def start(self, **arguments):
            self.rec24 = dict(phase="observation", replayed=0, total=spec["native_steps"],
                              stride=observation_stride(spec["native_steps"]), shadow=0, report=None)
            return super().start(**arguments)

        def _rec24_status(self):
            state = getattr(self, "rec24", None)
            if not state:
                return None
            if state["phase"] == "observation":
                return dict(phase="observation", commands_executed=False,
                            text=OBSERVATION_TEXT.format(done=state["replayed"], total=state["total"]))
            if state["phase"] == "takeover":
                state["phase"] = "model"
                return dict(phase="takeover", commands_executed=True, text=TAKEOVER_TEXT)
            return None

        def _observation(self, directory, *, result=None):
            packet = super()._observation(directory, result=result)
            status = self._rec24_status()
            if status is not None:
                packet["control_status"] = status
                io.write_json(self.observation_path, packet)
            return packet

        def act(self, **arguments):
            state = getattr(self, "rec24", None)
            if not state or state["phase"] != "observation":
                return super().act(**arguments)
            directory = self._check("robodojo_act", arguments)
            decision = len(self.history)
            io.write_json(self.output / f"rec24_observation_{state['shadow']:03d}.json",
                          dict(decision=decision, step_id=self.tick, replayed_steps=state["replayed"],
                               response=arguments.get("response"), executed=False))
            # Keep the server's decision ledger aligned with history: the
            # observation-phase response is recorded as a non-executed stop.
            self._rpc("record_codex_decision", decision=decision, prediction_id=None,
                      response=dict(mode="stop", request_id=(getattr(self, "request", None) or {}).get("request_id"),
                                    steps=0, evaluation_method="gpt_only",
                                    reason="rec24 observation phase: recorded, not executed",
                                    rec24_observation=True, model_response=arguments.get("response")))
            result = self._rpc("failure_replay", steps=state["stride"])
            state["replayed"], state["shadow"] = result["replayed_steps"], state["shadow"] + 1
            self.history.append(dict(decision=decision, start_tick=self.tick, end_tick=self.tick,
                                     response=arguments.get("response"), evaluation_method="gpt_only",
                                     rec24_observation=True, executed_steps=0, source="recording_replay",
                                     terminal=False, native_success=False))
            io.write_json(self.output / "history.json", self.history)
            if result["takeover"]:
                state.update(phase="takeover", report=result["report"])
                io.write_json(self.output / "rec24_takeover.json", result["report"])
            self.phase = "act"
            return self._observation(directory)

    FailureTools.__name__ = "FailureRecoveryTools"
    return FailureTools


def rec_sim_session_class():
    """SimSession for REC cases; the reviewed SimSession source stays unchanged.

    Only ``run_control`` differs: for its duration the goal-tools factory it
    imports is wrapped with the observation phase, and the takeover report is
    added to the control result. Every other lifecycle step is the base one.
    """
    from .. import goal_tools
    from ..sim import SimSession
    from ..storage import read_json

    class RecSimSession(SimSession):
        def run_control(self, snapshot, root, make_agent):
            spec = (getattr(self.case, "id24_record", None) or {}).get("rec24")
            if spec is None:
                return super().run_control(snapshot, root, make_agent)
            original = goal_tools.goal_tools_class

            def wrapped(base_class, config=None, **kwargs):
                return failure_tools_class(original(base_class, config, **kwargs), spec)

            goal_tools.goal_tools_class = wrapped
            try:
                control = super().run_control(snapshot, root, make_agent)
            finally:
                goal_tools.goal_tools_class = original
            report = Path(root) / "controller/rec24_takeover.json"
            control["rec24"] = dict(takeover_reached=report.is_file(),
                                    report=read_json(report) if report.is_file() else None)
            return control

    return RecSimSession
