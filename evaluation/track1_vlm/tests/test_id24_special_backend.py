from copy import deepcopy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from agentbench.id24.runtime import ID24RuntimeError
from agentbench.runtime.id24_special_backend import (
    install_special_reset_bridge, special_launch_description, special_object_restore_plan,
)
from test_id24_rigid import Env, fixture, put


def special_record(tmp_path, task):
    row = fixture(tmp_path)
    row.update(task_name=task, case_id=f"unibench-id24-v1/{task}/ID1", scene_seed=17)
    source = put(tmp_path / "native/task/RoboDojo/tasks" / (task + ".py"), "# source native\n")
    row["runtime"].update(task_source=source, source_files=[source])
    for ref in row["files"]:
        if Path(ref["path"]).name == "layout.json":
            value = json.loads(Path(ref["path"]).read_text())
            if task == "fold_clothes":
                value["Garment"] = {"Top_Long": [dict(label="target", physics={"type": "garment"})]}
            elif task == "pour_liquid_into_cup":
                value["Fluid"] = {"wuliangye": [dict(label="wine", physics={"type": "fluid"})]}
            ref.update(put(Path(ref["path"]), value))
        if Path(ref["path"]).name == "episode_manifest.json":
            value = json.loads(Path(ref["path"]).read_text())
            value["task_name"] = task
            if task == "fold_clothes":
                value["initial_object_poses"]["target"] = [0., 0., .8, 1., 0., 0., 0.]
            ref.update(put(Path(ref["path"]), value))
    return row


def test_fold_bridge_uses_single_native_reset_restores_then_starts_adapter(tmp_path, monkeypatch):
    row = special_record(tmp_path, "fold_clothes")
    env, events = Env(), []
    env._agentbench_id24_cloth_adapter = SimpleNamespace(start=lambda: events.append("adapter_start"))

    def prepare(actual, record, **kwargs):
        assert actual is env and env.reset_calls == 1
        assert kwargs["preparation"]["policy_action_count"] == 0
        assert env.wrappers and env.robot_manager.robot_key[0].writes == 1
        events.append("prepare")
        return {"restore": "source-bound native"}

    monkeypatch.setattr("agentbench.runtime.id24_special.prepare_fold_trial", prepare)
    case = dict(id24_record=row, id24_runtime=dict(binding={}, receipt={}, purpose="zero_model_qualification"))
    receipts = []
    state = install_special_reset_bridge(env, case, receipt_sink=receipts.append, control_factory=dict)
    env.reset(seed=[17])
    assert events == ["prepare", "adapter_start"]
    assert env.reward_manager.resets == env.reward_manager.initializations == 1
    assert state["ready"] and env.take_action_cnt == [0]
    assert receipts[0]["physical_reset_count"] == 1 and receipts[0]["expert_action_count"] == 0
    assert set(receipts[0]["objects"]["actual_object_states"]) == {"digit_0"}
    assert receipts[0]["object_restore_plan"]["particle_actors"] == {"target": "Garment"}
    with pytest.raises(ID24RuntimeError, match="second_reset"):
        env.reset(seed=[17])


def test_pour_initialization_contract_is_passed_explicitly(tmp_path, monkeypatch):
    row = special_record(tmp_path, "pour_liquid_into_cup")
    env, observed = Env(), []
    contract = "owner_canonical_seed_zero_velocity_one_commit"
    monkeypatch.setattr("agentbench.runtime.id24_special.prepare_pour_trial",
                        lambda *args, **kwargs: observed.append(kwargs) or {"recorded_frame_zero_dynamics_restored": False})
    case = dict(id24_record=row, id24_runtime=dict(binding={"initialization_contract": contract},
                                               receipt={}, purpose="zero_model_qualification"))
    state = install_special_reset_bridge(env, case, control_factory=dict)
    env.reset(seed=[17])
    assert observed[0]["initialization_contract"] == contract
    assert state["receipt"]["special"]["recorded_frame_zero_dynamics_restored"] is False
    assert set(state["receipt"]["objects"]["actual_object_states"]) == {"digit_0"}
    assert state["receipt"]["object_restore_plan"]["particle_actors"] == {"wine": "Fluid"}


def test_special_failure_poisoned_and_cannot_reset_again(tmp_path, monkeypatch):
    row = special_record(tmp_path, "fold_clothes")
    env = Env()
    def fail(*args, **kwargs):
        raise ID24RuntimeError("source restore rejected")
    monkeypatch.setattr("agentbench.runtime.id24_special.prepare_fold_trial", fail)
    state = install_special_reset_bridge(env, dict(id24_record=row, id24_runtime=dict(
        binding={}, receipt={}, purpose="zero_model_qualification")), control_factory=dict)
    with pytest.raises(ID24RuntimeError, match="source restore rejected"):
        env.reset(seed=[17])
    assert state["poisoned"] and not state["ready"]
    with pytest.raises(ID24RuntimeError, match="second_reset"):
        env.reset(seed=[17])


def test_garment_only_reset_never_calls_rigid_restore_or_adds_rigid_settling(tmp_path, monkeypatch):
    row = special_record(tmp_path, "fold_clothes")
    for ref in row["files"]:
        path = Path(ref["path"])
        if path.name == "layout.json":
            data = json.loads(path.read_text()); data.pop("Rigid"); ref.update(put(path, data))
        elif path.name == "episode_manifest.json":
            data = json.loads(path.read_text()); data["initial_object_poses"].pop("digit_0"); ref.update(put(path, data))
    env, prepared = Env(), []
    env.object = SimpleNamespace(_cloth_prim_view=object())  # Actual garment has no default_pos/default_ori.
    env._agentbench_id24_cloth_adapter = SimpleNamespace(start=lambda: prepared.append("start"))
    monkeypatch.setattr("agentbench.runtime.id24_special_backend.restore_rigid_object_state",
                        lambda *args: pytest.fail("Garment must use the source particle adapter"))
    monkeypatch.setattr("agentbench.runtime.id24_special.prepare_fold_trial",
                        lambda *args, **kwargs: prepared.append("particles_restored") or {"restore": "native particle readback"})
    state = install_special_reset_bridge(env, dict(id24_record=row, id24_runtime=dict(
        binding={}, receipt={}, purpose="zero_model_qualification")), control_factory=dict)
    env.reset(seed=[17])
    assert prepared == ["particles_restored", "start"]
    assert env.reset_calls == 1 and env.initialize_ticks == 0
    assert state["receipt"]["objects"]["native_restore"] is None


@pytest.mark.parametrize("task,kind,label", [
    ("fold_clothes", "Garment", "target"), ("pour_liquid_into_cup", "Fluid", "wine"),
])
def test_source_bound_particle_pose_is_deferred_and_other_objects_preserved(task, kind, label):
    layout = {kind: {"asset": [{"label": label, "physics": {"type": kind.lower()}}]},
              "Rigid": {"asset": [{"label": "bottle"}]},
              "Geometry": {"asset": [{"label": "fixture"}]}}
    poses = {name: [0, 0, .8, 1, 0, 0, 0] for name in (label, "bottle", "fixture")}
    original = deepcopy(poses)
    plan = special_object_restore_plan(task, layout, poses)
    assert plan["rigid_initial_poses"] == {name: poses[name] for name in ("bottle", "fixture")}
    assert plan["particle_actors"] == {label: kind} and poses == original


@pytest.mark.parametrize("mutation,error", [
    ("unknown_actor", "unclassified"), ("duplicate_label", "duplicate"),
    ("wrong_physics", "physics_type_mismatch"), ("unexpected_particle", "particle_actor_contract"),
])
def test_unclassified_or_inconsistent_special_actor_is_not_silently_ignored(mutation, error):
    layout = {"Garment": {"shirt": [{"label": "target", "physics": {"type": "garment"}}]}}
    poses = {"target": [0, 0, .8, 1, 0, 0, 0]}
    if mutation == "unknown_actor": poses["unknown"] = poses["target"]
    elif mutation == "duplicate_label": layout["Rigid"] = {"shirt": [{"label": "target"}]}
    elif mutation == "wrong_physics": layout["Garment"]["shirt"][0]["physics"]["type"] = "rigid"
    else: layout["Fluid"] = {"water": [{"label": "wine"}]}
    with pytest.raises(ID24RuntimeError, match=error):
        special_object_restore_plan("fold_clothes", layout, poses)


def test_imitation_keeps_all_recorded_rigid_actors():
    layout = {"Rigid": {"toy": [{"label": "t0"}, {"label": "aim0"}]}}
    poses = {label: [0, 0, .8, 1, 0, 0, 0] for label in ("t0", "aim0")}
    plan = special_object_restore_plan("imitate_sorting_sequence", layout, poses)
    assert plan["rigid_initial_poses"] == poses and plan["particle_actors"] == {}
