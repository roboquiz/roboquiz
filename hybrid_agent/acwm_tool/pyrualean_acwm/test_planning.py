import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from pyrualean.hosts import robodojo_kinematics as kin

from .planning import Snapshot,compile_move,nominal_ee20,measured_ee20,joint14,execute_prefix,native_action


class Env:
    def __init__(self):
        self.state={};self.steps=0
        for arm in kin.ARMS:
            t=kin.fk(arm,[0]*6);q=Rotation.from_matrix(t[:3,:3]).as_quat()[[3,0,1,2]]
            self.state[arm+"_arm_joint_state"]=[0.]*6
            self.state[arm+"_ee_joint_state"]=[1.]
            self.state[arm+"_ee_pose"]=np.r_[t[:3,3],q].tolist()
    def get_obs(self):
        return dict(state=self.state,instruction="test",vision={c:dict(color=np.zeros((48,64,3),np.uint8)) for c in ["cam_head","cam_left_wrist","cam_right_wrist"]})
    def get_status(self):return dict(step=self.steps,step_limit=1000,simulation_time_s=self.steps*.04)
    def step(self,action):
        self.steps+=1
        for arm in kin.ARMS:
            q=action[arm+"_arm_joint_state"];self.state[arm+"_arm_joint_state"]=q
            t=kin.fk(arm,q);rotation=Rotation.from_matrix(t[:3,:3]).as_quat()[[3,0,1,2]]
            self.state[arm+"_ee_pose"]=np.r_[t[:3,3],rotation].tolist()
            self.state[arm+"_ee_joint_state"]=action[arm+"_ee_joint_state"]
        return self.get_obs(),0,False,{}


def make_plan():
    env=Env();snap=Snapshot.capture(env,{"left":1.,"right":0.})
    xyz=kin.tcp(kin.fk("right",[0]*6))+[0,.02,.03]
    plan=compile_move(snap,dict(label="approach",arm="right",xyz=xyz.tolist(),path="auto"))
    return env,snap,plan


def test_planning_does_not_step_and_keeps_last_gripper_command():
    env,snapshot,plan=make_plan()
    assert env.steps==0
    assert plan.joint_targets.shape==(32,14) and plan.ee20.shape==(32,20)
    assert np.all(plan.joint_targets[:,13]==0)  # measured opening was 1, previous CLOSE stays 0.
    assert np.all(plan.joint_targets[:,6]==1)
    assert not plan.joint_targets.flags.writeable
    plan.verify()


def test_fk_contract_matches_sdk_link_frame_not_tcp():
    env=Env();grips={"left":1.,"right":1.}
    a=nominal_ee20(joint14(env.state,grips));b=measured_ee20(env.state,grips)
    np.testing.assert_allclose(a,b,atol=1e-6)
    assert np.linalg.norm(a[:3]-kin.tcp(kin.fk("left",[0]*6)))>.14


def test_stale_plan_is_rejected_before_any_action():
    env,snapshot,plan=make_plan();env.steps=1
    with pytest.raises(RuntimeError,match="Stale"):execute_prefix(env,snapshot,plan)
    assert env.steps==1


def test_execute_exact_frozen_prefix_and_clock():
    env,snapshot,plan=make_plan()
    trace,grips=execute_prefix(env,snapshot,plan,steps=8)
    assert len(trace)==8 and env.steps==8
    for i,event in enumerate(trace):
        np.testing.assert_array_equal(event["native_action"],plan.joint_targets[i])
        assert event["actual_dt_s"]==pytest.approx(.04)
        assert max(event["position_error_m"])<1e-6


def test_bad_gripper_or_workspace_is_rejected():
    env=Env();snapshot=Snapshot.capture(env,{"left":1.,"right":1.})
    with pytest.raises(ValueError):compile_move(snapshot,dict(label="bad",arm="right",xyz=[0,0,0]))
    with pytest.raises(ValueError):joint14(env.state,{"left":1.})


def test_full_shadow_window_executes_all_32_frozen_rows():
    env,snapshot,plan=make_plan()
    trace,_=execute_prefix(env,snapshot,plan,steps=32)
    assert len(trace)==32 and env.steps==32
    np.testing.assert_array_equal(np.asarray([e["native_action"] for e in trace]),plan.joint_targets)
    assert sum(e["actual_dt_s"] for e in trace)==pytest.approx(1.28)


def test_rotation_tracking_fault_stops_further_native_commands():
    env,snapshot,plan=make_plan();original=env.step
    def rotated(action):
        obs,reward,done,info=original(action)
        pose=obs["state"]["right_ee_pose"]
        rotation=Rotation.from_euler("z",10,degrees=True)*Rotation.from_quat(np.asarray(pose)[[4,5,6,3]])
        pose[3:]=rotation.as_quat()[[3,0,1,2]].tolist()
        return obs,reward,done,info
    env.step=rotated
    trace,_=execute_prefix(env,snapshot,plan,steps=8)
    assert env.steps==len(trace)==1 and max(trace[0]["rotation_error_deg"])>9
