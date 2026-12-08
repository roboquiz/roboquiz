from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from agentbench.id24.runtime import ID24RuntimeError
from agentbench.runtime.id24_pack_backend import install_pack_environment, pack_session_class
from agentbench.runtime.id24_rigid import install_rigid_native_score_observer
from test_id24_special_backend import special_record
from test_id24_rigid import Env, Reward


class SmallReward(Reward):
    def __init__(self):
        super().__init__()
        self.tick = 0
        self.order = SimpleNamespace(events=[], verdict=lambda: {"passed": False})
        self.program = "ABCD"
        self.native_calls = 0

    def step(self, env_idx_list=None):
        self.native_calls += 1
        self.tick += 1
        return "native-readback"


class PackEnv(Env):
    dt = .004
    def __init__(self):
        super().__init__()
        self.reward_manager = SmallReward()
        self.physics = 0

    def sim_step(self, render=False):
        self.physics += 1

    def take_action(self, action):
        self.take_action_cnt[0] += 1
        for _ in range(action["physics_steps"]):
            self.sim_step(render=False)
        self.reward_manager.step(env_idx_list=[0])
        return "native-policy-ack"


def prepared(tmp_path, monkeypatch):
    row = special_record(tmp_path, "pack_mixed_objects_into_box_v1")
    native = ModuleType("task.RoboDojo.tasks.pack_mixed_objects_into_box_v1")
    native.__file__ = row["runtime"]["task_source"]["path"]
    native.SmallReward = SmallReward
    import importlib
    old = importlib.import_module
    monkeypatch.setattr(importlib, "import_module", lambda name, *a, **k: native if name == native.__name__ else old(name, *a, **k))
    def geometry(env, executor, module, record, **kwargs):
        assert executor.env is env and not hasattr(executor, "take_action")
        assert kwargs["preparation"]["physical_reset_count"] == 1
        return dict(native_score_kind="native_partial", native_score_levels=[0,25,50,75,100])
    monkeypatch.setattr("agentbench.runtime.id24_pack_backend.prepare_pack_trial", geometry)
    case = dict(id24_record=row, id24_runtime=dict(binding={"task_name": row["task_name"]},
                                               receipt={}, purpose="zero_model_qualification"))
    env = PackEnv()
    state = install_pack_environment(env, case, tmp_path, control_factory=dict)
    return env, row, state


def test_pack_updates_native_order_once_each_physics_tick_not_again_at_ack(tmp_path, monkeypatch):
    env, record, state = prepared(tmp_path, monkeypatch)
    env.sim_step()  # Construction/init is outside the native task clock.
    assert env.reward_manager.tick == 0
    env.reset(seed=[17])
    assert state["ready"] and env.reward_manager.tick == 0
    events = []
    install_rigid_native_score_observer(env, record, events.append,
                                        state_attribute="_agentbench_id24_policy_state")
    assert env.take_action({"physics_steps": 10}) == "native-policy-ack"
    assert env.reward_manager.tick == env.reward_manager.native_calls == 10
    assert state["physics_ticks"] == 10 and state["ack_calls"] == 1
    assert len(events) == 1 and events[0]["native_control_step"] == 1
    with pytest.raises(ID24RuntimeError, match="second_physical_reset"):
        env.reset(seed=[17])


def test_pack_registration_uses_checked_sdk_binding_and_native_order_not_fake_conditions(tmp_path, monkeypatch):
    env, _, state = prepared(tmp_path, monkeypatch)
    base = type("Base", (), {})
    session = pack_session_class(base)()
    session.env = env
    with pytest.raises(ID24RuntimeError, match="not_initialized"):
        session._register_native_evaluation()
    env.reset(seed=[17])
    registration = session._register_native_evaluation()
    assert registration["partial_score_is_success"] is False
    assert registration["rule_clock"] == "every_native_sim_step"
    assert "condition_group_counts" not in registration
    assert env.reward_manager.native_calls == 0


def test_pack_clock_mismatch_fails_before_starting_trial(tmp_path, monkeypatch):
    env, _, state = prepared(tmp_path, monkeypatch)
    env.dt = .01
    with pytest.raises(ID24RuntimeError, match="physics_clock_mismatch"):
        env.reset(seed=[17])
    assert state["poisoned"] and not state["ready"]
