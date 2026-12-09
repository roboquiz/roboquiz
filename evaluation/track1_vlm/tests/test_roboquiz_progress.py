"""The public simulator's native observations feed the existing offline graders."""
import json
from types import SimpleNamespace as NS

import pytest

from agentbench.e2rua import process, progress
from agentbench.runtime.roboquiz_progress import capture_progress


def test_native_frames_reach_checkpoint_grader(tmp_path):
    start = .16
    initial = {"objects": {"cup": {"pose": [0, 0, .8]}}}
    machine = NS(initial=initial, events=[], history=[])

    def step(frame):
        machine.history.append(frame)
        return "native"

    machine.step = step
    adapter = NS(judge=NS(machine=machine))
    manager = NS(prompt_adapters=[adapter], _subtask_time=lambda: start)
    env = NS(task_name="hold_water_mug", reward_manager=manager)
    frame = dict(time=start, poses={"cup": [0, 0, .8]}, held_by={"cup": None})
    step(frame)  # goal binding observed tick zero
    finish = capture_progress(env, tmp_path)
    for tick in range(1, 251):
        assert machine.step(dict(time=start + .004 * tick, poses={"cup": [0, 0, .9]}, held_by={"cup": "left"},
                                 cup_tilt_deg=2, liquid={"passed": True})) == "native"
    machine.events.append(dict(time=start + .9, event="irreversible_failure", reason="spill"))
    finish()
    assert len(machine.history) == 251 and machine.history[0] == frame
    initial_read, frames, report = progress._new7(tmp_path)
    assert initial_read == initial and len(frames) == 251 and frames[0]["time"] == 0
    assert report["events"][0]["time"] == pytest.approx(.9)
    assert machine.events[0]["time"] == start + .9

    (tmp_path / "sim").mkdir()
    (tmp_path / "sim/evaluation_outcome.json").write_text('{"native_success":false}')
    for side in ("requests", "responses"):
        path = tmp_path / "private/controller_context" / side / "001.json"
        path.parent.mkdir(parents=True)
        path.write_text('{"anchor":{"phase":"act","native_tick":15}}')
    episode, refs = process.build_episode("mug", env.task_name, tmp_path)
    assert episode["progress_subtask"] == .85
    assert [q["type"] for q in refs] == ["C2", "C3"]
    assert len(refs[0]["reference"]) == 4
    assert "HOLD_MUG_STEADY_AND_UPRIGHT" in refs[1]["legal_actions"]
    answers = [{"completed": refs[0]["reference"]}, {"action": refs[1]["reference"][0]}]
    for q, ref, answer in zip(episode["questions"], refs, answers):
        assert process.grade(q, ref, json.dumps(answer))["score"] == 1
        assert process.grade(q, ref, "{}")["score"] == 0


def test_button_capture_chains_physics_hook(tmp_path):
    joint = {"lower": 1, "upper": 3, "position": 3}
    left = NS(get_all_joints_info=lambda: {"joint": joint})
    right = NS(get_all_joints_info=lambda: {"joint": dict(joint, position=3)})
    layout = NS(get_instance_name=lambda i, name: name,
                get_scene_object=lambda i, name: left if name == "left_button" else right)
    adapter = NS(index=0, initial={"start_colors": [0, 0], "target_colors": [1, 0]})
    clock = [0]
    manager = NS(prompt_adapters=[adapter], _subtask_time=lambda: clock[-1] * .004)
    env = NS(task_name="set_button_colors", scene_manager=NS(layout_manager=layout), reward_manager=manager,
             sim=NS(physical_observation_hook=lambda: clock.append(len(clock))))
    finish = capture_progress(env, tmp_path)
    for joint["position"] in (1, 3):
        env.sim.physical_observation_hook()
    finish()
    initial, frames, report = progress._new7(tmp_path)
    assert [f["time"] for f in frames] == [0, .004, .008]
    assert process._button_colors(initial, frames)(1) == [1, 0]


def test_unreached_milestone_without_action_menu(monkeypatch, tmp_path):
    milestone = {"id": "lift", "text": "Bottle lifted", "reached_native_step": None}
    monkeypatch.setattr(progress, "evaluate", lambda *args: {"milestones": [milestone], "subtask": 0})
    episode, _ = process.build_episode("pour", "pour_liquid_into_cup", tmp_path)
    assert process.episode_scores(episode["slots"], []) == {"C2": 0, "C3": None}
