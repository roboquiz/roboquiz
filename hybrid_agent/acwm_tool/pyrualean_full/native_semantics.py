"""Native RoboDojo motion cores and explicit feedback-dependent continuations.

Forecast schedules include the *maximum* native settle/grip tail as a labelled
hypothesis. Execution never repeats that maximum blindly: it uses the upstream
feedback tests. A controller/forecast cursor is reanchored after every chunk or
operation boundary in the legacy chunk API. Complete-candidate execution handles
feedback internally and returns to policy only at completion or an explicit stop.
"""
from __future__ import annotations
from dataclasses import dataclass,field
from types import SimpleNamespace
import copy,hashlib,json,math
import numpy as np
from pyrualean.hosts import robodojo_tools as motion
from pyrualean.hosts import robodojo_kinematics as kin
from pyrualean_acwm.planning import digest,plain,nominal_ee20

CONTRACT='pyrualean.native_complete_candidate.v2'
MAX_INTENT_STEPS=12
MAX_FORECAST_CONTROLS=1024


def keep_commands(state,memory=None):
    p=SimpleNamespace(_grip_commands=dict(memory or {}))
    return {a:motion._keep(p,state,a) for a in kin.ARMS}


def row14(state,targets=None,grips=None,memory=None):
    targets=targets or {};grips=grips or {};out=[]
    keep=keep_commands(state,memory)
    for a in kin.ARMS:
        out.extend(targets.get(a,motion._joints(state,a)))
        out.append(keep[a] if grips.get(a) is None else float(grips[a]))
    return np.asarray(out,dtype=np.float64)


def nominal_state(state,row):
    state=copy.deepcopy(state)
    for a,o in [('left',0),('right',7)]:
        state[a+'_arm_joint_state']=row[o:o+6].tolist()
        state[a+'_ee_joint_state']=[float(row[o+6])]
    return state


@dataclass
class NativeOperation:
    spec:dict
    body:tuple=()
    arm:str|None=None
    target_xyz:tuple|None=None
    goal:np.ndarray|None=None
    want:tuple|None=None
    path:str|None=None
    note:str|None=None
    grip:float|None=None
    hold:dict=field(default_factory=dict)

    def description(self):
        kind=self.spec['op']
        return dict(kind=kind,body_controls=len(self.body),
            feedback=('joint error < 0.01 rad, at most 8 settle actions' if kind=='move' else
                      'at least 2 actions, opening delta < 0.004, at most 10' if kind=='grip' else None),
            maximum_feedback_controls=motion.SETTLE_ACTIONS if kind=='move' else motion.GRIP_MAX_ACTIONS if kind=='grip' else 0,
            path=self.path,note=self.note)


def compile_operation(state,spec,home):
    """Match upstream move_pose option selection; _plan is already followable."""
    spec=copy.deepcopy(spec);kind=spec.get('op')
    if kind=='move':
        if not set(spec)<={'op','arm','xyz','pitch','yaw','roll','path'}:raise ValueError('Unknown move field')
        arm=spec['arm'];xyz=np.asarray(spec['xyz'],dtype=float);path=spec.get('path','auto')
        if arm not in kin.ARMS or xyz.shape!=(3,) or not np.isfinite(xyz).all() or path not in ('auto','line','joint'):
            raise ValueError('Native move requires arm, finite xyz and a valid path')
        q=motion._joints(state,arm)
        target,want=motion._target(arm,q,xyz,spec.get('pitch'),spec.get('yaw'),spec.get('roll'))
        flipped,_=motion._target(arm,q,xyz,want[0],want[1],want[2]+180.)
        # The candidate schema's move keeps the gripper, exactly like native gripper=0.
        empty=motion._opening(state,arm)>=motion.OPEN_FOR_HALF_TURN and motion._command(0)!=0.0
        choices=[];why=None
        for goal in (target,flipped) if empty else (target,):
            ways,taken,error,note=motion._plan(arm,q,goal,path,home)
            if error is None:
                choices.append((note is not None,float(np.abs(np.asarray(ways[-1])-q).sum()),ways,taken,goal,note))
            elif why is None or why.startswith('out of reach'):why=error
        if not choices:
            alts=motion._alternatives(arm,q,xyz,want,home)
            raise ValueError('Native kinematic refusal: '+str(why)+'; alternatives: '+str(alts))
        _,_,ways,taken,goal,note=min(choices,key=lambda x:(x[0],x[1]))
        # No second interpolation and no fixed settling commands in the body.
        return NativeOperation(spec,tuple(tuple(float(v) for v in q) for q in ways),arm,
            tuple(xyz),goal.copy(),tuple(want),taken,note)
    if kind=='grip':
        if set(spec)!={'op','arm','command'} or spec['arm'] not in kin.ARMS or spec['command'] not in ('open','close'):
            raise ValueError('grip requires arm and open/close')
        return NativeOperation(spec,arm=spec['arm'],grip=1. if spec['command']=='open' else 0.,
                               hold={a:motion._joints(state,a) for a in kin.ARMS})
    if kind=='wait':
        if set(spec)!={'op','steps'} or type(spec['steps']) is not int or not 1<=spec['steps']<=16:
            raise ValueError('wait requires 1..16 controls')
        return NativeOperation(spec,tuple(range(spec['steps'])),hold={a:motion._joints(state,a) for a in kin.ARMS})
    raise ValueError('Unknown native operation')


@dataclass
class OperationCursor:
    operation:NativeOperation
    body_index:int=0
    settle_used:int=0
    grip_steps:int=0
    grip_last:float|None=None
    done:bool=False
    report:dict=field(default_factory=dict)

    def next_command(self,state,status):
        """Returns native partial targets/grips or None after its feedback stop."""
        op=self.operation;kind=op.spec['op']
        if self.done:return None
        if kind=='move':
            if self.body_index<len(op.body):
                return {op.arm:op.body[self.body_index]},{}
            err=max(abs(a-b) for a,b in zip(motion._joints(state,op.arm),op.body[-1],strict=True))
            if motion._spent(status) or self.settle_used>=motion.SETTLE_ACTIONS or err<.01:
                self.done=True;self._move_report(state,status);return None
            return {op.arm:op.body[-1]},{}
        if kind=='grip':
            if self.grip_last is None:self.grip_last=motion._opening(state,op.arm)
            if self.grip_steps>=motion.GRIP_MAX_ACTIONS or motion._spent(status):
                self.done=True;return None
            return op.hold,{op.arm:op.grip}
        if self.body_index>=len(op.body) or motion._spent(status):
            self.done=True;return None
        return op.hold,{}

    def observed(self,state,status):
        op=self.operation;kind=op.spec['op']
        if kind=='move':
            if self.body_index<len(op.body):self.body_index+=1
            else:self.settle_used+=1
            # Evaluate the native stop without spending a control; called again by caller.
        elif kind=='grip':
            self.grip_steps+=1;now=motion._opening(state,op.arm)
            if self.grip_steps>=2 and abs(now-self.grip_last)<motion.GRIP_STILL:
                self.done=True
            self.grip_last=now
            if motion._spent(status) or self.grip_steps>=motion.GRIP_MAX_ACTIONS:self.done=True
            self.report=dict(arm=op.arm,opening=now,steps_used=self.grip_steps,
                feedback_stop=self.done,gripper='closed' if op.grip==0 else 'open')
        else:self.body_index+=1

    def _move_report(self,state,status):
        op=self.operation;q=motion._joints(state,op.arm);pose=kin.fk(op.arm,q)
        dist=float(np.linalg.norm(np.asarray(kin.tcp(pose))-op.target_xyz))
        turn=float(kin.rotation_error(pose[:3,:3],op.goal[:3,:3]))
        self.report=dict(arm=op.arm,target_xyz=op.target_xyz,reached=dist<=motion.ARRIVE_M and turn<=motion.ARRIVE_DEG,
            dist_to_target_m=dist,orientation_error_deg=turn,path=op.path,note=op.note,
            steps_used=self.body_index+self.settle_used,settle_actions=self.settle_used,
            blocked=(not motion._spent(status) and float(np.linalg.norm(np.asarray(kin.tcp(pose))-kin.tcp(kin.fk(op.arm,op.body[-1]))))>.005),
            feedback_stop=True,truncated=motion._spent(status))


@dataclass(frozen=True)
class ForecastPlan:
    snapshot_hash:str
    spec:dict
    joint_targets:np.ndarray
    ee20:np.ndarray
    meaningful_controls:int
    boundaries:tuple
    feedback_assumptions:tuple
    deterministic_body_controls:int
    plan_id:str

    def verify(self):
        assert self.joint_targets.shape==(len(self.ee20),14)
        assert self.ee20.shape[1]==20 and len(self.ee20)%32==0
        payload=dict(contract=CONTRACT,snapshot=self.snapshot_hash,spec=self.spec,
            joints=self.joint_targets,meaningful_controls=self.meaningful_controls,
            boundaries=self.boundaries,feedback=self.feedback_assumptions)
        assert self.plan_id==digest(payload),'Forecast schedule changed'

    def save(self,path):
        path.mkdir(parents=True,exist_ok=False);self.verify()
        np.savez(path/'actions.npz',joint14=self.joint_targets,nominal_ee20=self.ee20,
            timestamps_s=np.arange(1,len(self.ee20)+1)/25)
        (path/'plan.json').write_text(json.dumps(dict(contract=CONTRACT,plan_id=self.plan_id,
            snapshot_hash=self.snapshot_hash,spec=self.spec,meaningful_controls=self.meaningful_controls,
            padded_controls=len(self.ee20),prediction_seconds=len(self.ee20)/25,
            deterministic_body_controls=self.deterministic_body_controls,boundaries=self.boundaries,
            feedback_assumptions=self.feedback_assumptions,
            padding='hold after entire candidate only; not an executed action claim'),indent=2)+'\n')


def forecast_plan(snapshot,spec,home,current=None):
    if set(spec)!={'steps'} or not 1<=len(spec['steps'])<=MAX_INTENT_STEPS:raise ValueError('Candidate needs 1..12 native steps')
    state=copy.deepcopy(snapshot.state);memory=dict(snapshot.grips);rows=[];boundaries=[];assumptions=[];body_count=0
    for index,step in enumerate(spec['steps']):
        cursor=copy.deepcopy(current) if index==0 and current is not None else OperationCursor(compile_operation(state,step,home))
        op=cursor.operation;start=len(rows);kind=op.spec['op']
        def add(targets,grips):
            nonlocal state,memory
            row=row14(state,targets,grips,memory);rows.append(row);state=nominal_state(state,row)
            memory={a:float(row[6 if a=='left' else 13]) for a in kin.ARMS}
        if kind=='move':
            for q in op.body[cursor.body_index:]:add({op.arm:q},{});body_count+=1
            body_end=len(rows)
            for _ in range(motion.SETTLE_ACTIONS-cursor.settle_used):add({op.arm:op.body[-1]},{})
            assumptions.append(dict(operation=index,kind='settle',body_end=body_end,
                assumed_extra=motion.SETTLE_ACTIONS-cursor.settle_used,actual_rule='stop when max joint error < .01 rad; up to native limit 8',
                deterministic=False))
        elif kind=='grip':
            body_end=len(rows)
            for _ in range(motion.GRIP_MAX_ACTIONS-cursor.grip_steps):add(op.hold,{op.arm:op.grip})
            assumptions.append(dict(operation=index,kind='grip_stop',body_end=body_end,
                assumed_extra=motion.GRIP_MAX_ACTIONS-cursor.grip_steps,actual_rule='minimum2; opening delta < .004; maximum10',deterministic=False))
        else:
            for _ in op.body[cursor.body_index:]:add(op.hold,{});body_count+=1
            body_end=len(rows)
        boundaries.append(dict(operation=index,start=start,body_end=body_end,end=len(rows),kind=kind))
    if not rows:raise ValueError('No remaining candidate controls')
    if len(rows)>MAX_FORECAST_CONTROLS:raise ValueError('Complete candidate exceeds forecast bound; shorten the intent, no silent truncation')
    meaningful=len(rows);padded=int(math.ceil(meaningful/32)*32)
    while len(rows)<padded:rows.append(rows[-1].copy())
    joints=np.asarray(rows,dtype=np.float64);ee20=np.asarray([nominal_ee20(r) for r in joints],dtype=np.float32)
    payload=dict(contract=CONTRACT,snapshot=snapshot.fingerprint,spec=spec,joints=joints,
        meaningful_controls=meaningful,boundaries=tuple(boundaries),feedback=tuple(assumptions))
    joints.setflags(write=False);ee20.setflags(write=False)
    return ForecastPlan(snapshot.fingerprint,copy.deepcopy(spec),joints,ee20,meaningful,
        tuple(boundaries),tuple(assumptions),body_count,digest(payload))


class NativeContinuation:
    """One selected intent; current primitive core is never replanned mid-core."""
    def __init__(self,snapshot,spec,home):
        self.steps=copy.deepcopy(spec['steps']);self.home=copy.deepcopy(home);self.operation_index=0
        self.current=None;self.forecast=None;self.anchor_step=None;self.finished=False
        self.reanchor(snapshot)

    def remaining_spec(self):return dict(steps=copy.deepcopy(self.steps[self.operation_index:]))

    def reanchor(self,snapshot,*,external=False):
        if self.operation_index>=len(self.steps):self.finished=True;self.forecast=None;return None
        if external:self.current=None  # A real external action requires a new native plan.
        if self.current is None:self.current=OperationCursor(compile_operation(snapshot.state,self.steps[self.operation_index],self.home))
        self.forecast=forecast_plan(snapshot,self.remaining_spec(),self.home,self.current)
        self.anchor_step=int(snapshot.status['step']);return self.forecast

    def advance(self,primitives,max_actions=32,record=None):
        if self.finished:raise ValueError('Selected candidate is complete')
        if self.forecast is None:raise ValueError('Real reanchor and new prediction required before continuation')
        before=dict(primitives.env.get_status())
        if int(before['step'])!=self.anchor_step:raise ValueError('Stale continuation: external action requires real reanchor')
        state=motion._obs(primitives)['state'];status=before;events=[];start_operation=self.operation_index
        while len(events)<max_actions:
            command=self.current.next_command(state,status)
            if command is None:break
            targets,grips=command;phase='body' if self.current.body_index<len(self.current.operation.body) else 'feedback'
            planned=row14(state,targets,grips,getattr(primitives,'_grip_commands',{}));primitives._check_cancelled()
            state,status=motion._act(primitives,state,targets,grips)
            event=dict(operation=self.operation_index,phase=phase,command_joint14=planned.tolist(),
                native_status=dict(primitives.env.get_status()),contract=CONTRACT)
            events.append(event)
            self.current.observed(state,status)
            if record:record(event,state)
            if getattr(primitives.env,'episode_over',lambda:False)() or motion._spent(status):break
            if self.current.done:break
        # Check the native stop condition once after the last action too.
        if not self.current.done and not motion._spent(status):self.current.next_command(state,status)
        if self.current.operation.spec['op']=='move' and motion._spent(status):self.current._move_report(state,status)
        report=copy.deepcopy(self.current.report)
        completed=self.current.done
        if completed:self.operation_index+=1;self.current=None
        self.finished=self.operation_index>=len(self.steps)
        self.forecast=None  # All decisions after this point require a new real anchor/movie.
        return dict(events=events,issued_controls=len(events),operation=start_operation,
            operation_complete=completed,native_operation_result=report,candidate_complete=self.finished,
            previous_prediction_retired=True,reanchor_required=not self.finished)


    def execute_complete(self,primitives,record=None,lifecycle=None):
        """Execute one chosen intent as a native Python cell would.

        Each future primitive is compiled from actual feedback, without predicting
        again or requesting remote permission. The frozen movie is a conditional
        proposal, not a controller or a source of future observations.
        """
        if self.finished:raise ValueError('Selected candidate is complete')
        if int(primitives.env.get_status()['step'])!=self.anchor_step:
            raise ValueError('Stale candidate: obtain a new real anchor before selection')
        original=self.forecast;reports=[];issued=0;stop=None
        while not self.finished:
            if primitives.env.episode_over() or motion._spent(primitives.env.get_status()):
                stop='environment_terminated';break
            state=motion._obs(primitives)['state']
            try:
                # Always start the next primitive from the actual state. No full
                # future rollout is compiled internally and mistaken for evidence.
                self.current=OperationCursor(compile_operation(state,self.steps[self.operation_index],self.home))
            except (ValueError,KeyError,TypeError) as exc:
                stop='native_compile_refusal';reports.append(dict(operation=self.operation_index,error=str(exc)));break
            op=self.current.operation;op_start=int(primitives.env.get_status()['step'])
            if lifecycle:lifecycle('operation_start',dict(operation=self.operation_index,spec=op.spec,cursor=self.current,client_step=op_start,compile_state=copy.deepcopy(state),grip_commands=dict(getattr(primitives,'_grip_commands',{}))))
            status=dict(primitives.env.get_status());count=0
            while not primitives.env.episode_over() and not motion._spent(status):
                command=self.current.next_command(state,status)
                if command is None:break
                targets,grips=command
                phase='body' if self.current.body_index<len(op.body) else 'feedback'
                planned=row14(state,targets,grips,getattr(primitives,'_grip_commands',{}))
                primitives._check_cancelled()
                state,status=motion._act(primitives,state,targets,grips)
                count+=1;issued+=1;self.current.observed(state,status)
                if record:record(dict(operation=self.operation_index,phase=phase,command_joint14=planned.tolist(),
                    native_status=dict(primitives.env.get_status()),contract=CONTRACT),state)
                if self.current.done:break
            if not self.current.done and not motion._spent(status) and not primitives.env.episode_over():
                self.current.next_command(state,status)
            if op.spec['op']=='move' and not self.current.report:self.current._move_report(state,status)
            result=copy.deepcopy(self.current.report)
            item=dict(operation=self.operation_index,spec=op.spec,client_start=op_start,
                client_end=int(primitives.env.get_status()['step']),issued_controls=count,
                operation_complete=self.current.done,native_operation_result=result)
            reports.append(item)
            if lifecycle:lifecycle('operation_end',item)
            if primitives.env.episode_over() or motion._spent(status):stop='environment_terminated';break
            if not self.current.done:stop='native_operation_incomplete';break
            if op.spec['op']=='move' and not result.get('reached',False):stop='native_move_not_reached';break
            self.operation_index+=1;self.current=None
            self.finished=self.operation_index>=len(self.steps)
        self.forecast=None
        return dict(issued_controls=issued,operations=reports,candidate_complete=self.finished,
            stop_reason=stop or 'candidate_complete',previous_prediction_retired=True,
            policy_decisions_inside_candidate=0,padding_executed=False,original_plan_id=original.plan_id)
