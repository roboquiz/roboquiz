"""Compile a native action prefix, stopping BEFORE unknown feedback.

The native executor is never replaced. Only the original move body, or the first
two gripper commands before its first stopping test, can be forecast. No assumed
8-step settle/10-step grip tails or following operations are called deterministic.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from .contracts import digest, nominal_ee20


@dataclass(frozen=True)
class PredictionPlan:
    snapshot_hash: str
    spec: dict
    joint_targets: np.ndarray
    ee20: np.ndarray
    covered_controls: int
    deterministic_controls: int
    metadata: dict
    plan_id: str
    content_hash: str

    def verify(self):
        if self.content_hash != digest(dict(snapshot=self.snapshot_hash, spec=self.spec,
                                       joints=self.joint_targets, ee20=self.ee20,
                                       metadata=self.metadata)):
            raise ValueError("Prediction plan content changed")


def _normalize_native_plan(action_plan):
    if not isinstance(action_plan, list) or not 1 <= len(action_plan) <= 12:
        raise ValueError("action_plan must contain 1..12 literal native method calls")
    output = []
    for call in action_plan:
        if not isinstance(call, dict) or not {"method", "kwargs"} <= set(call) or not set(call) <= {"method", "kwargs", "id", "intent"}:
            raise ValueError("Each call needs only method and kwargs; future feedback branches unsupported")
        method, kw = call["method"], call["kwargs"]
        if method not in ("move_to", "set_gripper") or not isinstance(kw, dict):
            raise ValueError("Prediction supports move_to/set_gripper only; ordinary Python remains unrestricted")
        fields = ({"xyz", "arm", "gripper", "pitch", "yaw", "roll", "path"}
                  if method == "move_to" else {"arm", "gripper", "opening"})
        if not set(kw) <= fields or (method == "move_to" and "xyz" not in kw):
            raise ValueError("Unsupported native method arguments")
        if method == "set_gripper" and not {"arm", "gripper"} <= set(kw):
            raise ValueError("set_gripper requires arm and gripper")
        kw = copy.deepcopy(kw)
        kw.setdefault("arm", "right")
        if kw["arm"] not in ("left", "right"):
            raise ValueError("arm must be left/right")
        kw.setdefault("gripper", 0)
        if type(kw["gripper"]) not in (int, float) or kw["gripper"] not in (-1, 0, 1):
            raise ValueError("Use native OPEN=-1, KEEP=0, CLOSE=1")
        if method == "move_to":
            kw.setdefault("path", "auto")
            if kw["path"] not in ("auto", "line", "joint"):
                raise ValueError("Invalid native path")
            xyz = np.asarray(kw["xyz"], dtype=float)
            if xyz.shape != (3,) or not np.isfinite(xyz).all():
                raise ValueError("xyz must be three finite numbers")
            kw["xyz"] = xyz.tolist()
            for field in ("pitch", "yaw", "roll"):
                if kw.get(field) is not None and not math.isfinite(float(kw[field])):
                    raise ValueError("Angles must be finite")
                if kw.get(field) is None:
                    kw.pop(field, None)
        else:
            if kw["gripper"] == 0:
                raise ValueError("set_gripper does not accept KEEP")
            if "opening" in kw:
                if kw["gripper"] != -1 or not 0 < float(kw["opening"]) <= 1:
                    raise ValueError("opening requires OPEN and (0,1]")
        item = dict(method=method, kwargs=kw, id=call.get('id',f'instruction_{len(output)+1}'))
        if not isinstance(item['id'],str) or not item['id'] or item['id'] in {x['id'] for x in output}:
            raise ValueError('Source instruction IDs must be unique nonempty strings')
        if 'intent' in call:
            if not isinstance(call['intent'],str):raise ValueError('intent is an uninterpreted planner string')
            item['intent']=call['intent']
        output.append(item)
    return output


def _compile_native_prefix(snapshot, action_plan, horizon_s, home, *, max_horizon_s=7.68,ignore_remaining=False):
    from pyrualean.hosts import robodojo_tools as motion
    spec = normalize_plan(action_plan)
    if type(horizon_s) not in (int, float) or not math.isfinite(horizon_s) or not 0 < horizon_s <= max_horizon_s:
        raise ValueError(f"horizon_s must be in (0,{max_horizon_s}]; no silent resource cap")
    state = snapshot.state; call = spec[0]; kw = call["kwargs"]; arm = kw["arm"]
    if call["method"] == "move_to":
        q = motion._joints(state, arm)
        target, want = motion._target(arm, q, kw["xyz"], kw.get("pitch"), kw.get("yaw"), kw.get("roll"))
        flipped, _ = motion._target(arm, q, kw["xyz"], want[0], want[1], want[2]+180.)
        command = motion._command(kw["gripper"])
        empty = motion._opening(state, arm) >= motion.OPEN_FOR_HALF_TURN and command != 0.0
        options = []
        for goal in (target, flipped) if empty else (target,):
            ways, taken, error, note = motion._plan(arm, q, goal, kw["path"], home)
            if error is None and ways:
                options.append((note is not None, float(np.abs(np.asarray(ways[-1])-q).sum()), ways, taken, note))
        if not options:
            raise ValueError("Native kinematic refusal; no prediction and no real action issued")
        _, _, body, path, note = min(options, key=lambda x: (x[0], x[1]))
        boundary = "native move joint-error settling test; later commands require real feedback"
    else:
        command = motion._command(kw["gripper"])
        if "opening" in kw:
            command = float(kw["opening"])
        body = [motion._joints(state, arm)] * 2
        path = None; note = None
        boundary = "native gripper first opening-delta stopping test after command 2"
    memory = SimpleNamespace(_grip_commands=dict(snapshot.grips))
    base = []
    for name in motion.ARMS:
        base.extend(motion._joints(state, name)); base.append(motion._keep(memory, state, name))
    rows = []
    for q in body:
        row = np.array(base, dtype=float)
        offset = 0 if arm == "left" else 7
        row[offset:offset+6] = q
        if command is not None:
            row[offset+6] = command
        rows.append(row)
    requested = math.ceil(horizon_s*25 - 1e-9)
    covered = min(len(rows), requested)
    remaining = int(snapshot.status.get("step_limit", 2**31))-int(snapshot.status["step"])
    if ignore_remaining:remaining=2**31  # Public wrapper separately rejects requested coverage beyond real allowance.
    covered = min(covered, remaining)
    if covered < 1:
        raise ValueError("No remaining deterministic controls")
    chosen = rows[:covered]
    # Fixed-window denoisers need all 32 commands. Beyond-prefix holds are an
    # explicit model-conditioning hypothesis, never covered evidence/execution.
    count = math.ceil(covered/32)*32
    joints = np.stack(chosen + [chosen[-1].copy()]*(count-covered))
    ee = np.stack([nominal_ee20(row) for row in joints])
    metadata = dict(requested_horizon_s=horizon_s, requested_controls=requested,
                    covered_controls=covered, covered_horizon_s=covered/25,
                    deterministic_prefix_controls=len(rows), feedback_boundary=boundary,
                    truncated=covered < requested or len(spec) > 1,
                    truncated_at_operation=0, unforecast_operations=list(range(1, len(spec))),
                    cutoff_reasons=(["feedback_boundary"] if covered == len(rows) else []) +
                                   (["requested_horizon"] if covered == requested else []) +
                                   (["native_action_budget"] if covered == remaining else []),
                    model_computed_controls=count, hidden_tail_hold_controls=count-covered,
                    tail_semantics="hypothetical nominal hold only; not executed, not shown as covered forecast",
                    condition_semantics="nominal link6 FK targets, stationary passive arm and KEEP-command proxy; not measured future EE",
                    selected_native_path=path, native_note=note, active_arm=arm,
                    timebase='precompiled plan controls, not measured execution duration',
                    at_requested_limit=covered==requested, at_resource_horizon_limit=requested>=round(max_horizon_s*25),
                    at_precompiled_prefix_tail=covered==len(rows), at_plan_tail=False,
                    source_instruction_coverage=[dict(source_instruction=x,
                        control_start=0 if i==0 else None, control_end_exclusive=len(rows) if i==0 else None,
                        predicted_controls=covered if i==0 else 0,
                        coverage='partially_covered' if i==0 else 'not_covered',
                        deterministic_body_coverage=('complete' if covered==len(rows) else 'partial') if i==0 else 'not_compiled',
                        limitation=boundary if i==0 else 'start state and time depend on earlier real feedback',
                        intent_is_planner_label_not_observed_outcome=True) for i,x in enumerate(spec)])
    identity = digest(dict(snapshot=snapshot.fingerprint, spec=dict(calls=spec), deterministic_joints=np.stack(rows),
                           contract='native_deterministic_prefix_v2'))
    content_hash = digest(dict(snapshot=snapshot.fingerprint, spec=dict(calls=spec), joints=joints, ee20=ee, metadata=metadata))
    joints.setflags(write=False); ee.setflags(write=False)
    return PredictionPlan(snapshot.fingerprint, dict(calls=spec), joints, ee, covered, len(rows), metadata, identity, content_hash)


HOLDS={'hold_current_pose','hold_current_targets','hold_last_target'}


class InsufficientPlan(ValueError):
    def __init__(self,requested,available,reason):
        self.details=dict(error_code='insufficient_plan',forecast_available=False,
            requested_controls=requested,available_controls=available,
            requested_horizon_s=requested/25,available_horizon_s=available/25,
            reason=reason,remedy='Add an explicit hold_current_pose/hold_current_targets(duration_s) or a hold_last_target(until_s) after one native call, or request a shorter horizon.')
        super().__init__(f'insufficient_plan: requested {requested/25:.2f}s, available {available/25:.2f}s; {reason}')


def normalize_plan(action_plan):
    if not isinstance(action_plan,list) or not 1<=len(action_plan)<=12:
        raise ValueError('action_plan requires 1..12 literal conditions')
    output=[]
    for i,call in enumerate(action_plan):
        if not isinstance(call,dict) or not {'method','kwargs'}<=set(call) or not set(call)<={'method','kwargs','id','intent'}:
            raise ValueError('Literal conditions only; future feedback branches are unsupported')
        item=copy.deepcopy(call);item.setdefault('id',f'instruction_{i+1}')
        if call['method'] not in HOLDS:item=_normalize_native_plan([item])[0]
        else:
            field='until_s' if call['method']=='hold_last_target' else 'duration_s'
            kw=call['kwargs']
            if not isinstance(kw,dict) or set(kw)!={field}:
                raise ValueError(f'{call["method"]} requires only {field}; target/gripper source is explicitly bound by its method')
            value=kw[field]
            if type(value) not in (int,float) or not math.isfinite(value) or value<=0:
                raise ValueError('Hold duration must be finite and positive')
        if not isinstance(item['id'],str) or not item['id'] or item['id'] in {x['id'] for x in output}:
            raise ValueError('Unique nonempty source instruction IDs required')
        if 'intent' in item and not isinstance(item['intent'],str):raise ValueError('intent must be an uninterpreted string')
        output.append(item)
    return output


def compile_prefix(snapshot,action_plan,horizon_s,home,*,max_horizon_s=7.68):
    from pyrualean.hosts import robodojo_tools as motion
    if type(horizon_s) not in (int,float) or not math.isfinite(horizon_s) or not 0<horizon_s<=max_horizon_s:
        raise ValueError(f'horizon_s must be in (0,{max_horizon_s}]; no silent cap')
    spec=normalize_plan(action_plan);first=spec[0];native=None;segments=[];native_count=0
    if first['method'] in HOLDS:
        if len(spec)!=1 or first['method']=='hold_last_target':
            raise ValueError('Initial hold requires one explicit hold_current_pose/hold_current_targets condition')
        duration=first['kwargs']['duration_s']
        if duration>max_horizon_s:raise ValueError('Explicit hold exceeds configured model horizon; shorten the declared condition')
        count=math.ceil(duration*25-1e-9)
        if first['method']=='hold_current_targets':
            targets=snapshot.command_targets
            if targets is None:raise ValueError('unverifiable_current_targets: no observed command at this real state; use hold_current_pose for a measured-state hypothesis')
            row=np.asarray(targets,dtype=float)
            if row.shape!=(14,) or not np.isfinite(row).all():raise ValueError('Invalid verified current targets')
            source='exact last SDK joint14 command observed at this real anchor'
        else:
            row=np.asarray([v for arm in motion.ARMS for v in [*motion._joints(snapshot.state,arm),motion._opening(snapshot.state,arm)]],dtype=float)
            source='measured current joint pose and measured gripper opening, explicitly commanded constant; not an assertion about unknown prior targets'
        rows=np.repeat(row[None,:],count,axis=0)
        segments=[dict(kind='explicit_hold_hypothesis',source_instruction_id=first['id'],control_start=0,
            control_end_exclusive=count,target_source=source,future_feedback_used=False)]
    else:
        if len(spec)>2 or (len(spec)==2 and spec[1]['method']!='hold_last_target'):
            raise ValueError('future_feedback_branch: only one native deterministic prefix followed by an explicit hold_last_target is supported; later native calls require real feedback')
        native=_compile_native_prefix(snapshot,[first],max_horizon_s,home,max_horizon_s=max_horizon_s,ignore_remaining=True)
        native_count=native.deterministic_controls
        rows=np.array(native.joint_targets[:min(native_count,round(max_horizon_s*25))],copy=True)
        segments=[dict(kind='native_deterministic_prefix',source_instruction_id=first['id'],control_start=0,
            control_end_exclusive=native_count,feedback_boundary=native.metadata['feedback_boundary'],future_feedback_used=False)]
        if len(spec)==2:
            until=spec[1]['kwargs']['until_s']
            if not native_count/25<until<=max_horizon_s:
                raise ValueError('hold_last_target until_s must follow the native prefix and fit the model horizon')
            end=math.ceil(until*25-1e-9)
            rows=np.concatenate([rows,np.repeat(rows[-1:,:],end-native_count,axis=0)])
            segments.append(dict(kind='explicit_hold_hypothesis',source_instruction_id=spec[1]['id'],
                control_start=native_count,control_end_exclusive=end,target_source='last explicitly compiled joint14 target including gripper condition',
                native_feedback_completion_claimed=False,future_feedback_used=False))
    requested=math.ceil(horizon_s*25-1e-9);available=len(rows)
    remaining=max(0,int(snapshot.status.get('step_limit',2**31))-int(snapshot.status['step']))
    if requested>min(available,remaining):
        raise InsufficientPlan(requested,min(available,remaining),
            'native action allowance' if remaining<requested else 'condition ends before requested horizon; unknown feedback is not an implicit hold')
    computed=math.ceil(requested/32)*32
    joints=np.concatenate([rows[:requested],np.repeat(rows[requested-1:requested],computed-requested,axis=0)])
    ee=np.stack([nominal_ee20(row) for row in joints]);coverage=[]
    for i,call in enumerate(spec):
        seg=segments[i];start=seg['control_start'];end=seg['control_end_exclusive'];n=max(0,min(requested,end)-start)
        coverage.append(dict(source_instruction=call,control_start=start,control_end_exclusive=end,predicted_controls=n,
            coverage='complete' if n==end-start else 'partially_covered' if n else 'not_covered',
            condition_kind=seg['kind'],future_feedback_used=False,intent_is_planner_label_not_observed_outcome=True))
    metadata=dict(requested_horizon_s=horizon_s,requested_controls=requested,covered_controls=requested,
        covered_horizon_s=requested/25,available_condition_controls=available,
        requested_coverage_complete=True,full_condition_plan_covered=requested==available,
        full_condition_plan_horizon_s=available/25,
        deterministic_prefix_controls=native_count,explicit_hypothesis_controls=available-min(native_count,available),
        feedback_boundary=native.metadata['feedback_boundary'] if native else None,
        feedback_boundary_not_simulated=True,truncated=False,truncated_at_operation=None,
        unforecast_operations=[i for i,c in enumerate(coverage) if c['predicted_controls']==0],cutoff_reasons=['requested_horizon'],
        condition_segments=segments,source_instruction_coverage=coverage,
        model_computed_controls=computed,hidden_tail_hold_controls=computed-requested,
        tail_semantics='padding beyond requested horizon only; not displayed or executed',
        condition_semantics='explicit commanded joint14/FK EE20 hypothesis; not measured future EE or a claim native feedback succeeded',
        selected_native_path=native.metadata['selected_native_path'] if native else None,
        native_note=native.metadata['native_note'] if native else None,active_arm=first['kwargs'].get('arm'),
        timebase='explicit precompiled control condition at25Hz; actual native program duration may differ',
        at_requested_limit=True,at_resource_horizon_limit=requested>=round(max_horizon_s*25),
        at_precompiled_prefix_tail=requested==native_count,at_plan_tail=requested==available,
        tool_contract='explicit_control_hypotheses_v2')
    fullspec=dict(calls=spec);identity=digest(dict(snapshot=snapshot.fingerprint,spec=fullspec,condition_joints=rows,
        native_prefix_plan=native.plan_id if native else None,contract='explicit_control_hypotheses_v2'))
    content=digest(dict(snapshot=snapshot.fingerprint,spec=fullspec,joints=joints,ee20=ee,metadata=metadata))
    joints.setflags(write=False);ee.setflags(write=False)
    return PredictionPlan(snapshot.fingerprint,fullspec,joints,ee,requested,native_count,metadata,identity,content)
