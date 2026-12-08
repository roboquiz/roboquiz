"""Offline native execution parity, feedback boundaries and literal image delivery.

The fake environment/model are explicitly fixtures, never episode or capability results.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from pyrualean.arms import ArmToolkit
from pyrualean.hosts import robodojo_kinematics as kin
from pyrualean.hosts import robodojo_tools as motion
from pyrualean.hosts.robodojo_native import NativeBackend, NativeToolkit
from pyrualean.robodojo_xpl_rgb import RobodojoOfficialColourRobot
from pyrualean.openai_runtime import run_openai_agent
from pyrualean_forecast.compiler import compile_prefix, normalize_plan
from pyrualean_forecast.contracts import CAMS, Snapshot
from pyrualean_forecast.protocol import RealHistory, capability
from pyrualean_forecast.tool import ForecastToolkit, PredictionLimits


class Env:
    def __init__(self):
        self.q = {a: [0.]*6 for a in kin.ARMS}; self.g = {a: 1. for a in kin.ARMS}
        self.step_count = 0; self.actions = []; self.slow = False; self.block = 0.

    def get_obs(self):
        state = {}
        for arm in kin.ARMS:
            p = kin.fk(arm, self.q[arm])
            state[arm+"_arm_joint_state"] = self.q[arm].copy()
            state[arm+"_ee_joint_state"] = [self.g[arm]]
            state[arm+"_ee_pose"] = [*p[:3, 3], *kin.quat_wxyz(p[:3, :3])]
        return dict(state=state, instruction="fixture only",
                    vision={c: dict(color=np.full((32, 40, 3), self.step_count % 255, np.uint8)) for c in CAMS})

    def get_status(self):
        return dict(step=self.step_count, step_limit=500)

    def step(self, action):
        self.actions.append(copy.deepcopy(action)); self.step_count += 1
        for arm in kin.ARMS:
            goal = np.asarray(action[arm+"_arm_joint_state"])
            now = np.asarray(self.q[arm]); rate = .005 if self.slow else .2
            self.q[arm] = (now+np.clip(goal-now, -rate, rate)).tolist()
            goal = action[arm+"_ee_joint_state"][0]
            self.g[arm] += float(np.clip(goal-self.g[arm], -.3, .3))
            self.g[arm] = max(self.block, self.g[arm])
        return self.get_obs(), 0., False, dict(status=self.get_status())


class FixtureClient:
    calls = 0
    def __init__(self, config):
        self.cap = capability("OFFLINE_FIXTURE", 7, list(range(1, 33)), {})

    def predict(self, snapshot, plan, history, out,*,reuse_from=None):
        type(self).calls += 1
        history.at(int(snapshot.status["step"]), 7)
        out.mkdir()
        offsets = list(range(plan.covered_controls+1))
        meta = dict(display_offsets=offsets)
        (out/"metadata.json").write_text(json.dumps(meta))
        return {c: np.stack([np.full((256, 320, 3) if c == CAMS[0] else (128, 160, 3),
                                     i % 255, np.uint8) for i in offsets]) for c in CAMS}, []


def make(tmp, *, extended, enabled=False, **kwargs):
    env = Env(); native = NativeToolkit(env, None, tmp/"native", colour_only=True)
    robo = RobodojoOfficialColourRobot(NativeBackend(native), primitives="no-vla")
    kw = dict(arm="cells", workspace=tmp/"ws", max_turns=100, images="on-demand", feedback="pure")
    if extended:
        tool = ForecastToolkit(robo, **kw, prediction_enabled=enabled,
                               acwm_config={}, client_factory=FixtureClient, **kwargs)
    else:
        tool = ArmToolkit(robo, **kw)
    return env, tool


MOVE = dict(method="move_to", kwargs=dict(xyz=[.2, -.15, .95], arm="right", pitch=90, gripper=-1))


@pytest.mark.parametrize("enabled", [False, True])
def test_unqueried_extension_has_exact_native_motion_feedback_and_finish(tmp_path, enabled):
    left, raw = make(tmp_path/"raw", extended=False)
    right, ext = make(tmp_path/"ext", extended=True, enabled=enabled)
    code = "a=robo.move_to([.2,-.15,.95], arm='right',pitch=90,gripper=-1)\nprint(a.reached)\nb=robo.set_gripper('right',1)\nprint(b.holding)\nrobo.home()"
    a = raw.execute_tool("python", dict(code=code)); b = ext.execute_tool("python", dict(code=code))
    # Runtime duration is diagnostic and varies with filesystem/cache warmup.
    assert {k:v for k,v in a.result.items() if k != 'elapsed_s'} == {k:v for k,v in b.result.items() if k != 'elapsed_s'}
    assert left.actions == right.actions
    assert raw.execute_tool("finish", dict(status="failure", summary="fixture")).result == ext.execute_tool("finish", dict(status="failure", summary="fixture")).result
    assert ext.calls_used == ext.windows_used == 0
    assert [x["name"] for x in ext.get_tools_spec()] == (["python", "finish", "predict_video",'extend_prediction'] if enabled else ["python", "finish"])


def test_compile_matches_native_body_without_duplicate_interpolation(tmp_path):
    env, tool = make(tmp_path, extended=False)
    snap = Snapshot.capture(env, {})
    home = tool.robo._backend.toolkit._tools["move_pose"].args[1]
    plan = compile_prefix(snap, [MOVE,dict(method='hold_last_target',kwargs=dict(until_s=7.68))], 7.68, home)
    tool.execute_tool("python", dict(code="robo.move_to([.2,-.15,.95], arm='right',pitch=90,gripper=-1)"))
    assert len(env.actions) >= plan.deterministic_controls
    assert plan.covered_controls == 192
    for row, actual in zip(plan.joint_targets[:plan.deterministic_controls], env.actions):
        assert row[:6].tolist() == actual["left_arm_joint_state"]
        assert row[7:13].tolist() == actual["right_arm_joint_state"]
    assert plan.metadata['condition_segments'][0]['kind']=='native_deterministic_prefix'
    assert plan.metadata['condition_segments'][1]['kind']=='explicit_hold_hypothesis'
    assert plan.metadata["covered_horizon_s"] == 7.68
    plan.verify()


def test_no_future_settling_grip_or_following_operation_fabricated(tmp_path):
    env, tool = make(tmp_path, extended=False)
    snap = Snapshot.capture(env, {})
    grip = dict(method="set_gripper", kwargs=dict(arm="right", gripper=1))
    with pytest.raises(ValueError,match='future_feedback_branch'):
        compile_prefix(snap, [grip, MOVE], 5., {a:[0.]*6 for a in kin.ARMS})
    with pytest.raises(ValueError,match='insufficient_plan'):
        compile_prefix(snap, [grip], 5., {a:[0.]*6 for a in kin.ARMS})
    assert env.step_count == 0


@pytest.mark.parametrize("bad", [float("nan"), -1, 0, 10.25, True])
def test_invalid_horizon_refused_without_actions(tmp_path, bad):
    env, _ = make(tmp_path, extended=False)
    with pytest.raises(ValueError):
        compile_prefix(Snapshot.capture(env, {}), [MOVE], bad, {a:[0.]*6 for a in kin.ARMS})
    assert not env.actions


@pytest.mark.parametrize("plan", [[dict(method="home", kwargs={})],
                                  [dict(method="move_to", kwargs=MOVE["kwargs"], until="grasped")],
                                  [dict(method="set_gripper", kwargs=dict(arm="right", gripper=0))]])
def test_unknown_feedback_or_method_refused(plan):
    with pytest.raises(ValueError):
        normalize_plan(plan)


def test_missing_real_history_rejected_not_repeated_current(tmp_path):
    env, _ = make(tmp_path, extended=False)
    h = RealHistory(env)
    h.at(0, 7)
    env.step_count = 31
    h.capture(env.get_obs(), 31)
    with pytest.raises(ValueError, match="Missing real causal"):
        h.at(31, 7)


def test_prediction_pixels_modify_next_native_request_without_execution(tmp_path, monkeypatch):
    from pyrualean_forecast import tool as module
    monkeypatch.setattr(module, "export_video", lambda path, *args, **kwargs: path.write_bytes(b"FIXTURE"))
    env, toolkit = make(tmp_path, extended=True, enabled=True)
    requests = []
    def reply(name, arguments, id):
        return 200, dict(model="OFFLINE_FIXTURE", choices=[dict(finish_reason="tool_calls", message=dict(
            role="assistant", content=None, tool_calls=[dict(id=id,type="function", function=dict(name=name, arguments=json.dumps(arguments)))]))])
    def transport(url, body, timeout):
        requests.append(copy.deepcopy(body))
        if len(requests) == 1:
            assert env.step_count == 0
            return reply("predict_video", dict(action_plan=[MOVE,dict(method='hold_last_target',kwargs=dict(until_s=3.))], horizon_s=3., reason="fixture"), "p1")
        if len(requests) == 2:
            assert env.step_count == 0
            urls = [x["image_url"]["url"] for m in body["messages"] if isinstance(m.get("content"),list)
                    for x in m["content"] if x.get("type") == "image_url"]
            assert len(urls) == 3 and all(x.startswith("data:image/png;base64,") for x in urls)
            # Scripted changed plan proves routing mechanics only, NOT real model capability.
            return reply("python", dict(code="robo.move_to([.22,-.15,.95],arm='right',pitch=90,gripper=-1)"), "a1")
        return reply("finish", dict(status="failure", summary="fixture"), "f1")
    result = run_openai_agent("fixture", [], toolkit, model="fixture", base_url="http://fixture",
                             api_key=None, max_turns=100, budget_s=60, out_dir=tmp_path/"runtime",
                             max_tokens=8192, nudges=20, transport=transport)
    assert toolkit.calls_used == 1 and env.step_count > 0
    events = [json.loads(x) for x in toolkit.events.read_text().splitlines()]
    execution = next(x for x in events if x["type"] == "native_tool" and x["tool"] == "python")
    assert execution["prediction_execution_binding"]["plan_changed_or_stale"]
    assert toolkit.active_prediction is None
    assert len(requests) == 3


def test_native_text_nudge_loop_preserved(tmp_path):
    env, toolkit = make(tmp_path, extended=True, enabled=True)
    requests = []
    def transport(url, body, timeout):
        requests.append(copy.deepcopy(body))
        if len(requests) == 1:
            return 200, dict(choices=[dict(message=dict(content="Residual error; need calculation"), finish_reason="stop")])
        return 200, dict(choices=[dict(message=dict(content=None, tool_calls=[dict(id="x", type="function",
                function=dict(name="finish", arguments=json.dumps(dict(status="stuck", summary="fixture"))))]), finish_reason="tool_calls")])
    run_openai_agent("fixture", [], toolkit, model="fixture", base_url="http://fixture", api_key=None,
                     max_turns=100, budget_s=30, out_dir=tmp_path/"runtime", nudges=20, transport=transport)
    assert len(requests) == 2
    assert "episode is not over" in requests[1]["messages"][-1]["content"]
    assert env.step_count == 0
