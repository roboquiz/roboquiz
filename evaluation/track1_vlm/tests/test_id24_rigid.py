"""Executable native-API doubles for ID24's once-only rigid reset bridge."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from agentbench.id24.manifest import _array_digest as array_digest
from agentbench.id24.runtime import ID24RuntimeError
from agentbench.runtime.id24_rigid import (
    install_rigid_native_score_observer, install_rigid_reset_bridge,
    materialize_rigid_layout, read_rigid_initial_state, restore_measured_robot_state, rigid_launch_description,
)


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data if isinstance(data, str) else json.dumps(data))
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def fixture(tmp_path):
    task = "arrange_largest_number"
    source = put(tmp_path / "native/task/RoboDojo/tasks" / f"{task}.py", "# original task\n")
    pose = [.1, .2, .8, 1., 0., 0., 0.]
    instruction = "Arrange the digits."
    files = [
        put(tmp_path / "case/layout.json", {"Rigid": {"digit": [dict(label="digit_0", default_pos=[0, 0, 0], default_ori=[1, 0, 0, 0])]}}),
        put(tmp_path / "case/runtime_resolved_config.json", {"robot": {}, "sim": {"dt": .004}}),
        put(tmp_path / "case/episode_manifest.json", dict(task_name=task, scene_seed=17, instruction=instruction,
                                                        initial_object_poses={"digit_0": pose})),
    ]
    path, datasets = tmp_path / "case/episode.hdf5", []
    with h5py.File(path, "w") as h:
        rows = {}
        for side in ("left", "right"):
            for component, size in (("arm", 6), ("ee", 2)):
                rows[f"state/{side}_{component}_joint_state"] = np.arange(size, dtype=np.float32) / 10
                rows[f"state/{side}_{component}_joint_velocity"] = np.zeros(size, np.float32)
                # Future expert command frames are not bound as measured state.
                h.create_dataset(f"control/applied/{side}_{component}_joint_state", data=np.full((3, size), 99))
        rows.update({"objects/digit_0/pose": np.asarray(pose, np.float32),
                     "objects/digit_0/linear_velocity": np.zeros(3, np.float32),
                     "objects/digit_0/angular_velocity": np.zeros(3, np.float32)})
        for name, first in rows.items():
            value = np.stack([first, np.full_like(first, np.nan)])
            h.create_dataset(name, data=value)
            datasets.append(dict(dataset=name, selection="0:1", source_shape=list(value.shape),
                                 dtype=str(value.dtype), sha256=array_digest(value[0:1])))
    return dict(task_name=task, case_id="unibench-id24-v1/arrange_largest_number/ID1", layout_id=0,
                payload_directory=str(tmp_path / "case"), files=files,
                instruction=dict(text=instruction, source_path=str(tmp_path / "case/episode_manifest.json")),
                runtime=dict(task_source=source, source_files=[source]), scoring=dict(kind="native_partial"),
                initial_state_slices=[dict(path=str(path), method="hdf5_initial_slice_v1", datasets=datasets)])


class Body:
    def __init__(self):
        self.data = SimpleNamespace(joint_pos=np.zeros((1, 8)), joint_vel=np.zeros((1, 8)))
        self.writes = 0

    def write_joint_state_to_sim(self, q, v):
        self.writes += 1
        self.data.joint_pos, self.data.joint_vel = q.copy(), v.copy()

    def set_joint_position_target(self, q):
        self.target = q.copy()

    def set_joint_velocity_target(self, v):
        self.velocity_target = v.copy()


class Reward:
    def __init__(self):
        self.resets, self.initializations, self.steps, self.score = 0, 0, 0, 0
        self.score_meta = [{"mode": "transition", "gradient": [5, 15, 30, 100]}]

    def reset(self):
        self.resets += 1

    def init_state(self):
        self.initializations += 1

    def step(self):
        self.steps += 1

    def get_score(self):
        return [self.score]

    def get_reward(self):
        raise AssertionError("observer must not run a second native success check")


class Env:
    num_envs = 1

    def __init__(self):
        self.reset_calls, self.initialize_ticks = 0, 0
        self.take_action_cnt, self.success, self.end_flag = [0], [True], [False]
        self.reward_manager = Reward()
        self.object = SimpleNamespace(default_pos=np.zeros(3), default_ori=np.array([1., 0, 0, 0]),
                                      _default_linear_velocity=None, _default_angular_velocity=None)
        lm = SimpleNamespace(get_instance_name=lambda index, label: label,
                             get_scene_object=lambda index, name: self.object,
                             get_instance_pose=lambda index, label, relative, inst_name=None: (self.object.default_pos, self.object.default_ori))
        self.scene_manager = SimpleNamespace(layout_manager=lm, apply_saved_poses=self.apply_saved_poses)
        self.wrappers = [SimpleNamespace(arm_name=side + "_arm", gripper_name=side + "_gripper",
                                        arm_joint_indices=list(range(6)), gripper_joint_indices=[6, 7])
                         for side in ("left", "right")]
        self.robot_manager = SimpleNamespace(
            robot_list=self.wrappers, robot_key=[Body(), Body()],
            get_robot_by_arm_name=lambda name: next(x for x in self.wrappers if x.arm_name == name),
            process_name=lambda name: name,
            control_manager=SimpleNamespace(update_prev_control=self.previous_control),
            set_origin_endpose=lambda: None,
        )

    def previous_control(self, index, value):
        self.previous = deepcopy(value)

    def apply_saved_poses(self, indices):
        assert indices == [0]
        self.initialize_ticks += 40

    def reset(self, seed=None, options=None):
        self.reset_calls += 1
        self.take_action_cnt = [0]
        return "original-reset-return"

    def take_action(self, action):
        self.take_action_cnt[0] += 1
        self.reward_manager.step()
        self.reward_manager.score = action["score"]
        self.end_flag = [action.get("terminal", False)]
        self.success = [action.get("success", False)]
        return "native-action-result"


def test_loads_frozen_tree_and_materializes_without_changing_source(tmp_path):
    row = fixture(tmp_path)
    spec = rigid_launch_description(row)
    assert spec["native_root"] == str(tmp_path / "native")
    original = Path(row["files"][0]["path"]).read_bytes()
    receipt = materialize_rigid_layout(row, tmp_path / "private-layout.json")
    assert receipt["case_id"] == row["case_id"]
    assert Path(row["files"][0]["path"]).read_bytes() == original
    with pytest.raises(FileExistsError):
        materialize_rigid_layout(row, tmp_path / "private-layout.json")


def test_reads_measured_frame_zero_not_applied_or_future_commands(tmp_path):
    record = fixture(tmp_path)
    record["initial_state_slices"][0]["datasets"].append(dict(
        dataset="control/applied/left_arm_joint_state", selection="0:1",
        source_shape=[3, 6], dtype="int64", sha256="0" * 64,
    ))
    state = read_rigid_initial_state(record)
    assert state["robot"]["left"]["arm_position"][-1] == .5
    assert state["read_scope"] == "measured_frame_0_only"


def support_fixture(tmp_path, *, velocity_count=7, arm_shape=(7,)):
    row = fixture(tmp_path)
    selected = row["initial_state_slices"][0]
    with h5py.File(selected["path"], "a") as handle:
        for actor, shape in (("support_arm0", arm_shape), ("support_ee0", (2,))):
            for suffix in ("state", "velocity"):
                current_shape = (velocity_count,) if actor == "support_arm0" and suffix == "velocity" else shape
                first = np.arange(np.prod(current_shape), dtype=np.float32).reshape(current_shape) / 10
                data = np.stack([first, np.full_like(first, np.nan)])
                name = f"state/{actor}_joint_{suffix}"
                handle.create_dataset(name, data=data)
                selected["datasets"].append(dict(dataset=name, selection="0:1", source_shape=list(data.shape),
                                                dtype=str(data.dtype), sha256=array_digest(data[0:1])))
    return row


def test_source_bound_seven_joint_support_arm_is_restored_exactly(tmp_path):
    initial = read_rigid_initial_state(support_fixture(tmp_path))
    support = initial["robot"]["support_arm0"]
    assert len(support["arm_position"]) == len(support["arm_velocity"]) == 7
    assert support["joint_count_contract"]["arm"]["count"] == 7
    env = Env()
    wrapper = SimpleNamespace(arm_name="support_arm0", gripper_name="support_ee0",
                              arm_joint_indices=list(range(7)), gripper_joint_indices=[7, 8])
    env.wrappers.append(wrapper)
    body = Body(); body.data = SimpleNamespace(joint_pos=np.zeros((1, 9)), joint_vel=np.zeros((1, 9)))
    env.robot_manager.robot_key.append(body)
    receipt = restore_measured_robot_state(env, initial, control_factory=lambda x: x)
    np.testing.assert_allclose(body.data.joint_pos[0, :7], support["arm_position"])
    np.testing.assert_allclose(body.data.joint_vel[0, :7], support["arm_velocity"])
    np.testing.assert_allclose(body.data.joint_pos[0, 7:], support["ee_position"])
    assert body.writes == 1
    assert receipt["robot_state"]["support_arm0"]["joint_count_contract"] == support["joint_count_contract"]
    wrapper.arm_joint_indices = list(range(6))
    with pytest.raises(ID24RuntimeError, match="joint_mapping_changed"):
        restore_measured_robot_state(env, initial, control_factory=lambda x: x)
    assert body.writes == 1


@pytest.mark.parametrize("options", [{"velocity_count": 6}, {"arm_shape": (1, 7)}])
def test_support_joint_contract_rejects_mismatched_or_nonvector_state(tmp_path, options):
    with pytest.raises(ID24RuntimeError, match="support_joint_shape"):
        read_rigid_initial_state(support_fixture(tmp_path, **options))


def test_native_reset_restores_real_states_once_and_leaves_registration_to_session(tmp_path):
    env, row, receipts = Env(), fixture(tmp_path), []
    state = install_rigid_reset_bridge(env, row, receipt_sink=receipts.append, control_factory=lambda x: x)
    assert env.reset(seed=[17]) == "original-reset-return"
    assert env.reset_calls == 1 and env.initialize_ticks == 40
    assert env.reward_manager.resets == env.reward_manager.initializations == 1
    assert env.reward_manager.steps == 0
    assert env.robot_manager.robot_key[0].writes == 1
    assert env.robot_manager.robot_key[0].data.joint_pos[0, 5] == .5
    assert env.gen_instruction(0) == [row["instruction"]["text"]]
    assert state["ready"] and receipts[0]["future_trajectory_read"] is False
    with pytest.raises(ID24RuntimeError, match="second_reset_forbidden"):
        env.reset(seed=[17])


def test_observer_leaves_native_rules_single_evaluated(tmp_path):
    env, row, output = Env(), fixture(tmp_path), []
    install_rigid_reset_bridge(env, row, control_factory=lambda x: x)
    counts = install_rigid_native_score_observer(env, row, output.append)
    with pytest.raises(ID24RuntimeError, match="before_qualified_reset"):
        env.take_action({"score": 5})
    env.reset(seed=[17])
    assert env.take_action({"score": 15}) == "native-action-result"
    assert counts["reward_steps"] == env.reward_manager.steps == 1
    assert output[-1]["native_process_score"] == 15
    assert output[-1]["native_success"] is False
    env.take_action({"score": 100, "terminal": True, "success": True})
    assert output[-1]["execution_score"] == 100
    assert output[-1]["native_success"] is True


@pytest.mark.parametrize("drift", [None, "position", "rotation"])
def test_geometry_reset_readback_converts_devices_and_keeps_pose_checks(tmp_path, drift):
    class DeviceArray:
        def __init__(self, value, device):
            self.value, self.device = np.asarray(value, dtype=np.float32), device

        def detach(self):
            return self

        def cpu(self):
            return DeviceArray(self.value, "cpu")

        def numpy(self):
            assert self.device == "cpu", "Device transfer must precede NumPy read"
            return self.value.copy()

    env, row, receipts = Env(), fixture(tmp_path), []
    manager = env.scene_manager.layout_manager
    origin = DeviceArray([10, 20, 30], "cuda:0")
    env.scene_manager.env_origins = [origin]
    manager.scene_manager = env.scene_manager
    manager.instance_type_by_env = [{"digit_0": "geometry"}]
    reads = []

    def state(is_relative=False):
        assert is_relative is False, "Native mixed-device branch must remain unused"
        reads.append(is_relative)
        value = np.r_[env.object.default_pos + origin.value, env.object.default_ori]
        if drift == "position":
            value[0] += .01
        elif drift == "rotation":
            value[3:] = [np.cos(np.deg2rad(5)), 0, 0, np.sin(np.deg2rad(5))]
        return {"root_pose": DeviceArray(value, "cpu")}

    env.object.get_state = state
    manager.get_instance_pose = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("cuda:0 and cpu"))
    result = install_rigid_reset_bridge(env, row, receipt_sink=receipts.append, control_factory=lambda x: x)
    if drift:
        with pytest.raises(ID24RuntimeError, match="outside_source_tolerance"):
            env.reset(seed=[17])
        assert result["poisoned"] and not result["ready"] and not receipts
    else:
        env.reset(seed=[17])
        pose = receipts[0]["objects"]["actual_object_states"]["digit_0"]["pose"]
        np.testing.assert_allclose(pose, [.1, .2, .8, 1, 0, 0, 0], atol=2e-6)
        assert result["ready"] and env.reward_manager.steps == 0
    assert reads == [False]
    assert env.initialize_ticks == 40 and env.reset_calls == 1
    assert origin.device == "cuda:0"
    np.testing.assert_array_equal(origin.value, [10, 20, 30])


def test_binary_task_does_not_invent_native_progress(tmp_path):
    row, env, output = fixture(tmp_path), Env(), []
    row["scoring"]["kind"] = "terminal_success_only"
    install_rigid_reset_bridge(env, row, control_factory=lambda x: x)
    install_rigid_native_score_observer(env, row, output.append)
    env.reset(seed=[17])
    env.take_action({"score": 100})
    assert output[-1]["native_process_score"] is None
    assert output[-1]["execution_score"] == 0
    env.take_action({"score": 100, "terminal": True, "success": True})
    assert output[-1]["execution_score"] == 100


def test_source_and_frame_changes_fail_before_native_reset(tmp_path):
    row = fixture(tmp_path)
    Path(row["runtime"]["task_source"]["path"]).write_text("different scoring")
    env = Env()
    with pytest.raises(ID24RuntimeError, match="native_task_source_mismatch"):
        install_rigid_reset_bridge(env, row)
    assert env.reset_calls == 0


def test_wrong_seed_or_duplicate_native_score_step_is_not_retried(tmp_path):
    row, env = fixture(tmp_path), Env()
    install_rigid_reset_bridge(env, row, control_factory=lambda x: x)
    with pytest.raises(ID24RuntimeError, match="layout_identity_mismatch"):
        env.reset(seed=[1])
    assert env.reset_calls == 0
    original = env.take_action

    def duplicate(action):
        answer = original(action)
        env.reward_manager.step()
        return answer

    env.take_action = duplicate
    install_rigid_native_score_observer(env, row, lambda x: None)
    env.reset(seed=[17])
    with pytest.raises(ID24RuntimeError, match="not_exactly_once"):
        env.take_action({"score": 5})
    assert env._agentbench_id24_rigid["poisoned"] is True
