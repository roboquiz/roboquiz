"""Exercise the legacy EvalEnv/New7 reset boundary without a simulator."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from agentbench.id24.runtime import ID24RuntimeError
from agentbench.runtime.id24_new7_backend import install_new7_setup_bridge
from agentbench.storage import file_sha, read_json


class UnStableError(RuntimeError):
    pass


class Layout:
    def __init__(self, unstable=False, valid=True):
        self.unstable, self.layout_valid = unstable, [valid]
        self.check_calls, self.actor_checks = 0, 0

    def check_layout_stability(self, env):
        # The source method treats success as eligibility, skips false entries,
        # and finally counts an unchanged false flag as an unstable environment.
        self.check_calls += 1
        unstable_envs = []
        for _ in range(300):
            env.sim_step()
            if not env.success[0]:
                continue
            self.actor_checks += 1
            if self.unstable:
                env.success[0], env.end_flag[0] = False, True
                unstable_envs.append(0)
        return env.success[0] is not False, unstable_envs


class New7Base:
    def reset(self, seed=None):
        self.physical_resets += 1
        self.success, self.end_flag = [False], [False]
        self._new7_tick = 0


class EvalEnv(New7Base):
    """The native EvalEnv's relevant reset/setup order and failure contract."""
    num_envs = 1

    def __init__(self, unstable=False, valid=True):
        self._trial_active, self._new7_tick = False, 0
        self.success, self.end_flag = [False], [False]
        self.physical_resets, self.steps, self.renders = 0, 0, 0
        self.unstable_nums, self.episode_nums = 0, 1
        self.layout = Layout(unstable, valid)
        self.scene_manager = SimpleNamespace(layout_manager=self.layout, apply_saved_poses=self.apply_saved_poses)
        self.obs_manager = SimpleNamespace(get_obs=lambda: None)
        self.physx_monitor_enabled = False
        self.events = []

    def reset(self, seed=None):
        self.success, self.end_flag = [True], [False]
        self.episode_nums, self.unstable_nums = 1, 0
        super().reset(seed=seed)
        self.setup_scene()

    def setup_scene(self):
        # Actual native EvalEnv.setup_scene, with the trailing optional PhysX
        # monitor omitted because this fixture has no physical monitor.
        self.scene_manager.apply_saved_poses(env_idx_list=list(range(self.num_envs)))
        self._align_layout_success()
        success, unstable_envs = self.scene_manager.layout_manager.check_layout_stability(self)
        unstable_envs = [idx for idx in set(unstable_envs) if idx < self.num_envs]
        self.unstable_nums += len(unstable_envs)
        self.episode_nums -= len(unstable_envs)
        if not success or self.episode_nums <= 0:
            raise UnStableError("All scene Unstable Error!")
        for _ in range(10):
            self.render()
        for idx in range(200):
            self.sim_step()
            if idx % 5 == 0:
                self.render()
                self.obs_manager.get_obs()

    def _align_layout_success(self):
        for env_idx in range(self.num_envs):
            if self.end_flag[env_idx]:
                continue
            if not self.scene_manager.layout_manager.layout_valid[env_idx]:
                self.success[env_idx], self.end_flag[env_idx] = False, True
                self.episode_nums -= 1

    def configure_initial_joints(self, initial):
        self.events.append(("configure", deepcopy(initial)))
        return {"laptop": {"joint": "hinge", "requested": 1.4}}

    def restore_new7_scene(self, initial):
        self.events.append(("restore", deepcopy(initial)))
        return {"laptop": 0.0}

    def apply_saved_poses(self, env_idx_list):
        self.events.append(("native_apply_saved_poses", env_idx_list))

    def sim_step(self):
        assert not self._trial_active
        self.steps += 1

    def render(self):
        self.renders += 1


def install(env, tmp_path, *, refs=None):
    initial = {"task_id": "clear_keyboard_then_close_laptop", "open_angle_deg": 80.0}
    path = Path(__file__).resolve()
    case = {"id24_runtime": {"binding": {"execution_lock": {"source_files": refs if refs is not None else [
        {"path": str(path), "sha256": file_sha(path)}]}}}}
    state = {"reset_count": 1}
    install_new7_setup_bridge(env, initial, case, state, tmp_path)
    return state, initial


def test_unadapted_native_new7_success_flag_reproduces_false_unstable():
    env = EvalEnv()
    with pytest.raises(UnStableError, match="All scene Unstable Error"):
        env.reset(seed=[123])
    assert env.physical_resets == 1 and env.layout.actor_checks == 0
    assert env.steps == 300


def test_bridge_runs_unchanged_native_stability_and_restores_task_boolean(tmp_path):
    env = EvalEnv()
    original = env.setup_scene.__func__
    state, initial = install(env, tmp_path)
    env.reset(seed=[123])
    assert env.physical_resets == 1 and env.layout.check_calls == 1
    assert env.layout.actor_checks == 300 and env.steps == 500
    assert env.success == [False] and env.end_flag == [False]
    assert env._new7_tick == 0 and not env._trial_active
    assert env.events == [("configure", initial), ("restore", initial), ("native_apply_saved_poses", [0])]
    assert state["native_setup_count"] == 1 and state["initial_joint_readbacks"]["laptop"]["requested"] == 1.4
    receipt = read_json(tmp_path/"native_setup_bridge.json")
    assert receipt["native_success_after"] == [True] and receipt["task_success_restored"] == [False]
    assert receipt["native_stability_check_unchanged"] and not receipt["native_stability_thresholds_changed"]
    assert receipt["sources"]["setup_scene"]["sha256"] == file_sha(Path(__file__))
    assert EvalEnv.setup_scene is original
    with pytest.raises(ID24RuntimeError, match="outside_single_construction"):
        env.setup_scene()


@pytest.mark.parametrize("unstable,valid", [(True, True), (False, False)])
def test_real_native_stability_or_invalid_layout_failure_is_not_suppressed(tmp_path, unstable, valid):
    env = EvalEnv(unstable=unstable, valid=valid)
    install(env, tmp_path)
    with pytest.raises(UnStableError, match="All scene Unstable Error"):
        env.reset(seed=[123])
    assert env.physical_resets == 1 and env.layout.check_calls == 1 and env.steps == 300
    assert env.success == [False] and env.end_flag == [True]
    receipt = read_json(tmp_path/"native_setup_bridge.json")
    assert not receipt["native_setup_completed"] and receipt["native_end_after"] == [True]
    assert receipt["task_success_restored"] == [False]


def test_native_setup_exception_restores_mask_without_faking_success(tmp_path):
    env = EvalEnv()
    install(env, tmp_path)
    def fail(**kwargs):
        raise LookupError("native body missing")
    env.scene_manager.apply_saved_poses = fail
    with pytest.raises(LookupError, match="native body missing"):
        env.reset(seed=[123])
    assert env.success == [False]
    assert not read_json(tmp_path/"native_setup_bridge.json")["native_setup_completed"]


def test_setup_source_must_match_execution_lock(tmp_path):
    with pytest.raises(ID24RuntimeError, match="native_setup_source_not_locked"):
        install(EvalEnv(), tmp_path, refs=[{"path": str(Path(__file__).resolve()), "sha256": "0"*64}])
