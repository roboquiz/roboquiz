"""Differential tests against upstream control laws, not another copy of ours."""
import copy
from types import SimpleNamespace
import numpy as np
import pytest
from pyrualean.hosts import robodojo_tools as native
from pyrualean.hosts import robodojo_kinematics as kin
from pyrualean_acwm.planning import Snapshot,digest
from pyrualean_full.native_semantics import NativeContinuation,forecast_plan

class Env:
    def __init__(self,alpha=1.,opening=1.):
        self.alpha=alpha;self.step_n=0;self.actions=[]
        self.state={}
        for a in kin.ARMS:
            self.state[a+'_arm_joint_state']=[0.]*6
            self.state[a+'_ee_joint_state']=[opening]
    def get_obs(self):return dict(state=copy.deepcopy(self.state))
    def get_status(self):return dict(step=self.step_n,step_limit=10000,simulation_time_s=self.step_n*.04)
    def episode_over(self):return False
    def step(self,action):
        self.actions.append(copy.deepcopy(action));self.step_n+=1
        for a in kin.ARMS:
            q=np.asarray(self.state[a+'_arm_joint_state']);target=np.asarray(action[a+'_arm_joint_state'])
            self.state[a+'_arm_joint_state']=(q+np.clip((target-q)*self.alpha,-.2,.2)).tolist()
            p=self.state[a+'_ee_joint_state'][0];g=action[a+'_ee_joint_state'][0]
            self.state[a+'_ee_joint_state']=[g+(p-g)*.2]
        return self.get_obs(),0.,False,dict(status=self.get_status())

class Primitives:
    def __init__(self,env):self.env=env;self._grip_commands={};self._last_obs=None
    def _check_cancelled(self):pass

HOME={a:[0.]*6 for a in kin.ARMS}
def snapshot(p):
    s=p.env.get_obs()['state'];status=p.env.get_status();grips={a:native._keep(p,s,a) for a in kin.ARMS}
    return Snapshot(s,status,grips,'test',{},digest(dict(state=s,status=status,grips=grips)))

def spec_for(q):
    pose=kin.fk('right',q);angles=kin.angles(pose[:3,:3]);return dict(op='move',arm='right',xyz=list(kin.tcp(pose)),pitch=angles[0],yaw=angles[1],roll=angles[2],path='joint')

def run_new(p,spec,max_actions=32):
    c=NativeContinuation(snapshot(p),spec,HOME);reports=[]
    while not c.finished:
        r=c.advance(p,max_actions);reports.append(r)
        if not c.finished:c.reanchor(snapshot(p))
    return c,reports

@pytest.mark.parametrize('alpha',[1.,.4,.05])
def test_actual_native_motion_commands_and_feedback_stop_match(alpha):
    step=spec_for([.4,-.1,.15,.1,.05,0.]);a=Primitives(Env(alpha));b=Primitives(Env(alpha))
    r=native.move_pose(a,HOME,step['xyz'],arm='right',pitch=step['pitch'],yaw=step['yaw'],roll=step['roll'],path='joint')
    _,reports=run_new(b,dict(steps=[step]),max_actions=2)
    assert len(a.env.actions)==len(b.env.actions)==r['steps_used']
    for x,y in zip(a.env.actions,b.env.actions):
        for k in x:np.testing.assert_allclose(x[k],y[k],atol=1e-12,rtol=0)
    assert reports[-1]['native_operation_result']['reached']==r['reached']

@pytest.mark.parametrize('opening',[0.,.3,1.])
@pytest.mark.parametrize('command',['open','close'])
def test_gripper_uses_native_feedback_and_command_memory(opening,command):
    a=Primitives(Env(opening=opening));b=Primitives(Env(opening=opening))
    r=native.grip(a,arm='right',gripper=-1 if command=='open' else 1)
    _,reports=run_new(b,dict(steps=[dict(op='grip',arm='right',command=command)]),max_actions=1)
    assert len(a.env.actions)==len(b.env.actions)==r['steps_used']
    assert a._grip_commands==b._grip_commands
    for x,y in zip(a.env.actions,b.env.actions):
        for k in x:np.testing.assert_allclose(x[k],y[k],atol=0,rtol=0)
    if opening==(1. if command=='open' else 0.):assert len(b.env.actions)==2


def test_frozen_native_core_survives_chunk_reanchor_without_resampling(monkeypatch):
    ways=[tuple([.01*i,0.,0.,0.,0.,0.]) for i in range(1,41)]
    monkeypatch.setattr(native,'_plan',lambda *a,**k:(ways,'joint',None,None))
    step=spec_for(ways[-1]);a=Primitives(Env());b=Primitives(Env())
    native.move_pose(a,HOME,step['xyz'],arm='right',pitch=step['pitch'],yaw=step['yaw'],roll=step['roll'],path='joint')
    c=NativeContinuation(snapshot(b),dict(steps=[step]),HOME);first_id=c.forecast.plan_id
    r=c.advance(b,32);assert r['issued_controls']==32 and not c.finished and c.forecast is None
    before=len(b.env.actions)
    with pytest.raises(ValueError,match='reanchor'):c.advance(b)
    assert len(b.env.actions)==before
    c.reanchor(snapshot(b));assert c.forecast.plan_id!=first_id
    c.advance(b,32);assert c.finished
    assert len(a.env.actions)==len(b.env.actions)==40
    for x,y in zip(a.env.actions,b.env.actions):
        for k in x:np.testing.assert_allclose(x[k],y[k],atol=1e-12,rtol=0)


def test_feedback_stopping_retires_old_timeline_and_preserves_full_candidate():
    p=Primitives(Env(opening=0.));step=spec_for([.2,-.1,.15,.1,.05,0.])
    c=NativeContinuation(snapshot(p),dict(steps=[dict(op='grip',arm='right',command='close'),step]),HOME)
    old=c.forecast;assert old.feedback_assumptions[0]['assumed_extra']==10
    r=c.advance(p);assert r['issued_controls']==2 and r['operation_complete'] and not c.finished
    assert c.forecast is None
    c.reanchor(snapshot(p));assert c.forecast.plan_id!=old.plan_id and len(c.remaining_spec()['steps'])==1
    assert c.forecast.meaningful_controls==len(c.current.operation.body)+native.SETTLE_ACTIONS


def test_complete_forecast_is_not_silently_cut_at_96(monkeypatch):
    ways=[tuple([.003*i,0.,0.,0.,0.,0.]) for i in range(1,121)]
    monkeypatch.setattr(native,'_plan',lambda *a,**k:(ways,'joint',None,None))
    p=Primitives(Env());step=spec_for(ways[-1]);f=forecast_plan(snapshot(p),dict(steps=[step]),HOME)
    f.verify();assert f.meaningful_controls==128 and f.deterministic_body_controls==120
    assert len(f.joint_targets)==128


@pytest.mark.parametrize('alpha',[1.,.4])
def test_complete_candidate_matches_native_multi_primitive_sequence(alpha):
    a=Primitives(Env(alpha));b=Primitives(Env(alpha))
    steps=[dict(op='grip',arm='right',command='close'),spec_for([.35,-.1,.15,.1,.05,0.]),
           dict(op='grip',arm='right',command='open'),spec_for([.6,-.15,.2,.15,.1,0.])]
    native_results=[]
    for step in steps:
        if step['op']=='grip':native_results.append(native.grip(a,arm=step['arm'],gripper=-1 if step['command']=='open' else 1))
        else:native_results.append(native.move_pose(a,HOME,step['xyz'],arm=step['arm'],pitch=step['pitch'],yaw=step['yaw'],roll=step['roll'],path=step['path']))
    c=NativeContinuation(snapshot(b),dict(steps=steps),HOME);r=c.execute_complete(b)
    assert r['candidate_complete'] and len(r['operations'])==4 and r['policy_decisions_inside_candidate']==0
    assert len(a.env.actions)==len(b.env.actions)==r['issued_controls']
    assert a._grip_commands==b._grip_commands
    for x,y in zip(a.env.actions,b.env.actions):
        for k in x:np.testing.assert_allclose(x[k],y[k],atol=1e-12,rtol=0)


def test_complete_execution_does_not_return_at_32_or_execute_padding(monkeypatch):
    ways=[tuple([.01*i,0.,0.,0.,0.,0.]) for i in range(1,41)]
    monkeypatch.setattr(native,'_plan',lambda *a,**k:(ways,'joint',None,None))
    p=Primitives(Env());steps=[spec_for(ways[-1]),dict(op='wait',steps=16)]
    c=NativeContinuation(snapshot(p),dict(steps=steps),HOME);padded=len(c.forecast.ee20)
    report=c.execute_complete(p)
    assert report['candidate_complete'] and report['issued_controls']==56
    assert len(p.env.actions)<padded and report['padding_executed'] is False


def test_complete_execution_stops_on_real_native_failure():
    p=Primitives(Env(alpha=.001));steps=[spec_for([.4,-.1,.15,.1,.05,0.]),dict(op='grip',arm='right',command='close')]
    c=NativeContinuation(snapshot(p),dict(steps=steps),HOME);r=c.execute_complete(p)
    assert not r['candidate_complete'] and r['stop_reason']=='native_move_not_reached'
    assert len(r['operations'])==1 and r['operations'][0]['native_operation_result']['reached'] is False
    assert p._grip_commands['right']==1. and all(x['right_ee_joint_state']==[1.] for x in p.env.actions)


def test_complete_execution_stops_when_environment_terminates():
    class TerminalEnv(Env):
        def episode_over(self):return self.step_n>=2
    p=Primitives(TerminalEnv());c=NativeContinuation(snapshot(p),dict(steps=[spec_for([.4,-.1,.15,.1,.05,0.])]),HOME)
    r=c.execute_complete(p)
    assert r['stop_reason']=='environment_terminated' and r['issued_controls']==2 and not r['candidate_complete']
