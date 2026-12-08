"""Simulator-side truth capture. Nothing here is a policy tool."""

from __future__ import annotations

import io
import hashlib
import math
from functools import wraps
from pathlib import Path
import numpy as np
from PIL import Image
from ..geometry import rotate
from ..storage import file_sha, read_json, write_bytes_new, write_new
from .capture_raw import RawObservationTap
from .initial_visual_capture import InitialVisualCapture


class ScopedInstructionNormalization:
    """Pass the registered model-facing instruction to initial VQA and the controller.

    The instruction table (``data/task_instructions.v2.json``) holds the Feishu
    wording for the 17 RoboDojo tasks. This wrapper changes the returned
    packet's instruction only; the native getter, reward registration and
    physical state are unchanged, and tasks outside the table pass through.
    """

    def __init__(
        self, env, root, task, episode_id, step_id, *, layout=None, registry_path=None
    ):
        from ..instructions import TABLE_PATH, load_table

        self.env, self.root, self.task = env, Path(root), task
        self.episode_id, self.step_id = episode_id, step_id
        self.layout = layout
        self.registry_path = Path(registry_path or TABLE_PATH)
        self.table = load_table(self.registry_path)
        self.active = task in self.table["tasks"]

    def __enter__(self):
        if not self.active:
            return self
        from ..instructions import (
            InstructionError,
            check_native,
            layout_objects,
            model_instruction,
        )

        spec = self.table["tasks"][self.task]
        source_name = f"task/RoboDojo/tasks/{self.task}.py"
        receipt = read_json(self.root / "private/native_sources.json")
        source = receipt.get("source_archive", {}).get(source_name, {})
        relative = source.get("path")
        if (
            not isinstance(relative, str)
            or Path(relative).is_absolute()
            or ".." in Path(relative).parts
            or file_sha(self.root / relative) != spec["source_sha256"]
            or source.get("sha256") != spec["source_sha256"]
            or receipt.get("python_source_sha256", {}).get(source_name)
            != spec["source_sha256"]
        ):
            raise ValueError("instruction_normalization_native_source_changed")
        if not isinstance(self.layout, dict):
            raise ValueError("instruction_normalization_layout_missing")
        try:
            objects = layout_objects(self.layout)
            model = model_instruction(self.task, objects, self.table)
        except InstructionError as error:
            raise ValueError(_normalization_reason(error)) from None
        text = model["text"]
        self.original = self.env.get_obs
        self.override = vars(self.env).get("get_obs", _NO_OVERRIDE)

        @wraps(self.original)
        def observed(*args, **kwargs):
            raw = self.original(*args, **kwargs)
            original = raw.get("instruction")
            try:
                check_native(self.task, original, objects, self.table)
            except InstructionError as error:
                raise ValueError(_normalization_reason(error)) from None
            binding = dict(
                schema="agentbench.instruction-normalization.v2",
                episode_id=self.episode_id,
                task_name=self.task,
                first_native_step_id=0,
                table_version=self.table["version"],
                table_sha256=file_sha(self.registry_path),
                implementation_sha256=file_sha(Path(__file__)),
                native_source_sha256=spec["source_sha256"],
                rule=spec["rule"],
                original_instruction=original,
                original_instruction_sha256=hashlib.sha256(
                    original.encode()
                ).hexdigest(),
                model_instruction=text,
                model_instruction_sha256=hashlib.sha256(text.encode()).hexdigest(),
                parameters=model["parameters"],
                changed=text != original,
                scope="Only the instruction text passed to the model changes; scenes, layouts, native rewards and physics are unchanged.",
                original_observation_calls_added=0,
                native_reward_or_physics_modified=False,
            )
            path = self.root / "private/instruction_normalization.json"
            if path.exists():
                if read_json(path) != binding:
                    raise ValueError("instruction_normalization_binding_changed")
            elif self.step_id != 0:
                raise ValueError("instruction_normalization_initial_receipt_missing")
            else:
                write_new(path, binding)
            return {**raw, "instruction": text}

        self.env.get_obs = observed
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if self.active:
            if self.override is _NO_OVERRIDE:
                del self.env.get_obs
            else:
                self.env.get_obs = self.override
        return False


def _normalization_reason(error) -> str:
    return "instruction_normalization_" + str(error).removeprefix("instruction_")


_NO_OVERRIDE = object()


class ScopedID24Instruction:
    """Expose only the reviewed case instruction, with a private source receipt."""

    def __init__(self, env, root, case, episode_id, step_id):
        from ..id24.instructions import model_instruction

        self.env, self.root = env, Path(root)
        self.receipt = dict(model_instruction(case["id24_record"]),
                            episode_id=episode_id, first_native_step_id=0)
        self.step_id = step_id

    def __enter__(self):
        path = self.root / "private/instruction_normalization.json"
        if path.exists():
            if read_json(path) != self.receipt:
                raise ValueError("id24_instruction_receipt_changed")
        elif self.step_id == 0:
            write_new(path, self.receipt)
        else:
            raise ValueError("id24_initial_instruction_receipt_missing")
        self.original = self.env.get_obs
        self.override = vars(self.env).get("get_obs", _NO_OVERRIDE)

        @wraps(self.original)
        def observed(*args, **kwargs):
            raw = self.original(*args, **kwargs)
            return {**raw, "instruction": self.receipt["text"]}

        self.env.get_obs = observed
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if self.override is _NO_OVERRIDE:
            del self.env.get_obs
        else:
            self.env.get_obs = self.override
        return False


def array(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def measured_scene(env, layout, *, instances_out=None):
    manager = env.scene_manager
    instances = {}
    for obj in manager.get_objects(env_ids=[0]).values():
        config = getattr(obj, "instance_config", {})
        label = config.get("label")
        if label:
            instances[label] = obj
    if instances_out is not None:
        instances_out.update(instances)
    objects, extra = {}, {}
    labels = {
        obj["label"]: kind
        for kind in ("Rigid", "Geometry", "Articulation", "Garment", "Fluid", "Dynamic")
        for group in layout.get(kind, {}).values()
        for obj in group
    }
    origins = []
    for label, kind in labels.items():
        obj = instances.get(label)
        if obj is None:
            if kind == "Rigid":
                raise ValueError(f"Actual rigid instance missing: {label}")
            continue
        if not hasattr(obj, "get_world_pose"):
            extra[label] = dict(kind=kind, pose_available=False)
            continue
        p, q = obj.get_world_pose()
        p, q = array(p).reshape(3), array(q).reshape(4)
        origin = array(getattr(obj, "env_origin", [0, 0, 0])).reshape(3)
        origins.append(origin)
        row = dict(
            exists=True,
            pose=np.r_[p - origin, q].tolist(),
            pose_world=np.r_[p, q].tolist(),
        )
        for method, key in [
            ("get_linear_velocity", "linear_velocity"),
            ("get_angular_velocity", "angular_velocity"),
            ("get_joint_positions", "joint_positions"),
        ]:
            if hasattr(obj, method):
                value = array(getattr(obj, method)())
                if np.isfinite(value).all():
                    row[key] = value.tolist()
        if kind in ("Rigid", "Geometry"):
            objects[label] = row
        else:
            extra[label] = dict(kind=kind, **row)
    origin = origins[0] if origins else np.zeros(3)
    if any(not np.allclose(origin, x, rtol=0, atol=1e-6) for x in origins):
        raise ValueError("Objects disagree about the shared environment origin")
    return dict(
        objects=objects, other_objects=extra, environment_origin_world=origin.tolist()
    )


def calibration(env, obs, layout, origin):
    manager = (
        env.camera_manager
        if hasattr(env, "camera_manager")
        else env.obs_manager.camera_manager
    )
    names = manager.camera_names[0]
    aliases = dict(
        cam_head=("cam_head", "cam_high", "head_camera", "top_camera"),
        cam_left_wrist=("cam_left_wrist", "left_camera"),
        cam_right_wrist=("cam_right_wrist", "right_camera"),
    )
    cameras = {}
    usd_to_opencv = np.diag([1.0, -1.0, -1.0, 1.0])
    for output, choices in aliases.items():
        source = next(name for name in choices if name in names)
        index = names.index(source)
        matrix = array(manager.get_camera_extrinsics(index, 0)).astype(float)
        matrix[:3, 3] -= np.asarray(origin)
        matrix = matrix @ usd_to_opencv
        k = array(manager.get_camera_intrinsics(index, 0))
        if k.shape != (3, 3) or not np.isfinite(k).all() or np.allclose(k, np.eye(3)):
            raise ValueError("Camera calibration is absent or a placeholder")
        image = obs["cam_high" if output == "cam_head" else output]
        cameras[output] = dict(
            intrinsic_matrix=k.tolist(),
            T_environment_camera_opencv=matrix.tolist(),
            image_shape_hwc=list(image.shape),
            distortion_coefficients=[0.0, 0.0, 0.0, 0.0, 0.0],
        )
    table = layout.get("Table")
    plane = None
    if table:
        normal = np.asarray(rotate(table["default_ori"], [0.0, 0.0, 1.0]))
        point = np.asarray(table["default_pos"]) + normal * table["scale"][2] / 2
        plane = dict(
            normal_environment=normal.tolist(),
            offset_m=float(-normal @ point),
            point_environment_m=point.tolist(),
            equation="normal dot [x,y,z] + offset_m = 0",
        )
    robot = {}
    for index, arm in enumerate(("left", "right")):
        robot[f"{arm}_arm_joint_state"] = obs["states"][
            index * 7 : index * 7 + 6
        ].tolist()
        robot[f"{arm}_ee_joint_state"] = obs["states"][
            index * 7 + 6 : index * 7 + 7
        ].tolist()
        robot[f"{arm}_arm_ee_pose"] = np.r_[
            obs["eef_positions"][index], obs["eef_quaternions_wxyz"][index]
        ].tolist()
    return dict(
        coordinate_frame="environment_origin",
        position_unit="m",
        quaternion_order="wxyz",
        axis_convention="Shared environment_origin right-handed XYZ; Z up. Camera transforms map OpenCV rays into this same frame.",
        cameras=cameras,
        robot_measured_state=robot,
        table_plane=plane,
        camera_convention="OpenCV +x right, +y down, +z forward; T_environment_camera",
    )


def initial_payload(session, case, episode_root):
    root = Path(episode_root)
    layout = session.agentbench_layout
    truth = measured_scene(session.env, layout)
    public_images = []
    for native in ("cam_high", "cam_left_wrist", "cam_right_wrist"):
        camera = "cam_head" if native == "cam_high" else native
        data = io.BytesIO()
        Image.fromarray(session.obs[native]).save(data, format="PNG")
        path = f"images/{camera}.png"
        digest = write_bytes_new(root / "public" / path, data.getvalue())
        public_images.append(dict(view=camera, path=path, sha256=digest))
    measured = calibration(
        session.env, session.obs, layout, truth["environment_origin_world"]
    )
    if getattr(session, "agentbench_goal_interface", False):
        from .goal_observation import (
            bind_actual_robot_measurements,
            capture_actual_robot_measurements,
        )

        measured = capture_actual_robot_measurements(session, measured)
        capabilities = session.dispatch(
            "goal_capabilities",
            dict(episode_id=session.episode_id, step_id=session.step_id),
        )
        measured = bind_actual_robot_measurements(measured, capabilities)
    for descriptor in public_images:
        measured["cameras"][descriptor["view"]]["image_sha256"] = descriptor["sha256"]
    public = dict(
        instruction=session.obs["instruction"],
        images=public_images,
        measurements=measured,
    )
    private = dict(
        layout=layout,
        **truth,
        robot_state=measured["robot_measured_state"],
        camera_metadata=measured["cameras"],
    )
    visual_path = root / "private/initial_visual_evidence.json"
    if visual_path.exists():
        from ..storage import file_sha

        private["initial_visual_evidence"] = dict(
            path=visual_path.relative_to(root).as_posix(), sha256=file_sha(visual_path)
        )
    normalization_path = root / "private/instruction_normalization.json"
    if normalization_path.exists():
        private["instruction_normalization"] = dict(
            path=normalization_path.relative_to(root).as_posix(),
            sha256=file_sha(normalization_path),
        )
    provenance = dict(
        layout_sha256=case["layout_sha256"],
        source_manifest_sha256=case["manifest_sha256"],
        source_episode_id=case["source_episode_id"],
        scene_seed=case["scene_seed"],
        native_step_id=0,
        mode="live_simulator",
        simulator_initialized=True,
        bitwise_source_first_frame_reproduction_claimed=False,
    )
    if case.get("source") == "unibench_id24":
        from ..storage import fingerprint

        provenance.update(
            source="unibench_id24",
            id24_case_contract_sha256=fingerprint(case["id24_record"]),
            id24_case_id=case["id24_record"]["case_id"],
            source_layout_sha256=case["source_layout_sha256"],
            id24_binding_sha256=case["id24_runtime"]["binding"]["binding_sha256"],
        )
    return dict(
        episode_id=session.episode_id,
        public=public,
        private=private,
        provenance=provenance,
    )


def session_class(base_class):
    class AgentBenchSession(base_class):
        def __init__(self, env, output, task, *, case, episode_root, layout):
            from .process_capture import ProcessRecorder

            self.agentbench_case = case
            self.agentbench_task = task
            self.agentbench_root = Path(episode_root)
            self.agentbench_layout = layout
            recorder = ProcessRecorder
            if case.get("source") == "unibench_id24" and case["id24_runtime"]["binding"]["family"] == "new7":
                from .id24_new7_backend import New7ProcessRecorder

                recorder = New7ProcessRecorder
            elif case.get("source") == "unibench_id24" and case["id24_runtime"]["binding"]["family"] == "pack_small":
                from .id24_pack_backend import PackProcessRecorder

                recorder = PackProcessRecorder
            self.agentbench_recorder = recorder(env, layout, episode_root, task)
            super().__init__(
                env,
                output,
                task,
                evaluation_identity=dict(
                    # The native reset seed: RoboDojo's eval index for its own
                    # scenes, our layout ID for curated ones.
                    layout_id=(
                        case["layout_id"]
                        if case.get("native_seed") is None
                        else case["native_seed"]
                    ),
                    layout_sha256=case["layout_sha256"],
                    task_name=task,
                    source_episode_id=case["source_episode_id"],
                ),
            )

        def _observe(self, record=False):
            try:
                normalization = ScopedID24Instruction(
                    self.env, self.agentbench_root, self.agentbench_case,
                    self.episode_id, self.step_id,
                ) if self.agentbench_case.get("source") == "unibench_id24" else ScopedInstructionNormalization(
                    self.env,
                    self.agentbench_root,
                    self.agentbench_task,
                    self.episode_id,
                    self.step_id,
                    layout=self.agentbench_layout,
                )
                with normalization:
                    if not record:
                        return super()._observe(record=False)
                    return self._observe_with_process_capture()
            except Exception as error:
                self._capture_fault(error, "observation")
                raise

        def _capture_fault(self, error, phase):
            # The pinned RPC transports native exceptions as text. Preserve a
            # trusted structured category before crossing that boundary; the
            # host never needs to classify arbitrary provider/log strings.
            path = self.agentbench_root / "private/process_capture_fault.json"
            if not path.exists():
                write_new(
                    path,
                    dict(
                        schema="agentbench.process-capture-fault.v1",
                        category="process_capture_incomplete",
                        phase=phase,
                        exception_type=type(error).__name__,
                        physical_action_replay_permitted=False,
                    ),
                )

        def _observe_with_process_capture(self):
            if self.step_id == 0:
                with InitialVisualCapture(self.env) as visual:
                    with RawObservationTap(self.env) as sensors:
                        value = super()._observe(record=True)
            else:
                visual = None
                with RawObservationTap(self.env) as sensors:
                    value = super()._observe(record=True)
            visual_instances = {} if visual is not None else None
            truth = measured_scene(
                self.env, self.agentbench_layout, instances_out=visual_instances
            )
            score = None
            partial_available = (
                self.agentbench_case.get("source") != "unibench_id24"
                or self.agentbench_case["id24_record"]["scoring"]["kind"] == "native_partial"
            )
            if partial_available and hasattr(self.env, "get_score"):
                value_score = (
                    float(array(self.env.reward_manager.get_score()).reshape(-1)[0])
                    / 100
                )
                if math.isfinite(value_score) and 0 <= value_score <= 1:
                    score = value_score
            trace_path = (
                self.agentbench_root
                / "private/sim_trace"
                / f"step-{self.step_id:06d}.json"
            )
            digest = write_new(
                trace_path,
                dict(
                    episode_id=self.episode_id,
                    native_step_id=self.step_id,
                    **truth,
                    native_progress_score=score,
                    native_success=bool(self.success),
                ),
            )
            measured = calibration(
                self.env,
                self.obs,
                self.agentbench_layout,
                truth["environment_origin_world"],
            )
            if getattr(self, "agentbench_goal_interface", False):
                from .goal_observation import capture_actual_robot_measurements

                measured = capture_actual_robot_measurements(self, measured)
            # Public robot/camera calibration is captured at this exact RGB ACK.
            # Goal tools read this cache; they never re-render, step, or read the
            # private scene/reward record to answer a geometry request.
            self.agentbench_public_measurements = measured
            self.agentbench_public_measurements_tick = self.step_id
            self.agentbench_recorder.record(
                self,
                truth_ref=dict(
                    path=trace_path.relative_to(self.agentbench_root).as_posix(),
                    sha256=digest,
                ),
                measurements=measured,
                sensor_refs=sensors.save(
                    self.agentbench_root, self.episode_id, self.step_id
                ),
            )
            if visual is not None:
                visual.save(
                    self.agentbench_root,
                    self.episode_id,
                    self.obs,
                    measured,
                    instances=visual_instances,
                )
            return value

        def reset(self, seed, source, policy_version):
            from .initialization_trace import ScopedInitializationTrace

            try:
                self.agentbench_recorder.install()
            except Exception as error:
                self._capture_fault(error, "installation")
                raise
            with ScopedInitializationTrace(
                self.agentbench_root / "private/initialization_reset.ndjson",
                self.agentbench_root / "private/initialization_reset.stacks.log",
            ) as trace:
                trace.install_native(self.env)
                with trace.stage("env_reset_and_native_registration"):
                    result = super().reset(seed, source, policy_version)
                with trace.stage("initial_rgb_calibration_and_truth_capture"):
                    if self.agentbench_case.get("source") == "unibench_id24":
                        from .id24_backend import record_initial_check

                        record_initial_check(self)
                    payload = initial_payload(
                        self, self.agentbench_case, self.agentbench_root
                    )
                    write_new(
                        self.agentbench_root / "private/runtime_initial_capture.json",
                        payload,
                    )
            return result

    return AgentBenchSession
