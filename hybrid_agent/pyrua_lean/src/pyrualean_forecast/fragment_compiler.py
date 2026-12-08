"""Finite native action fragments, with explicit reference feedback conditions.

This compiles a reference control sequence, never future observed robot state.
The native executor, its interpolation and feedback stopping are untouched.
"""
from __future__ import annotations

import copy
from dataclasses import replace

import numpy as np

from .adaptive_duration import controls, UnavailableForecast
from .compiler import PredictionPlan, _compile_native_prefix, normalize_plan
from .contracts import digest, nominal_ee20

VERSION = 'complete_native_reference_fragment_v12'


def normalize_fragment(plan):
    if not isinstance(plan, list) or not 1 <= len(plan) <= 12:
        raise ValueError('Supply 1..12 literal calls; branches/loops/future observations are not action conditions')
    calls, references = [], []
    for item in plan:
        if not isinstance(item, dict):
            raise ValueError('A fragment contains literal native calls')
        call = copy.deepcopy(item)
        reference = call.pop('reference', {})
        if not isinstance(reference, dict):
            raise ValueError('reference is an explicit prediction-only control assumption')
        calls.append(call); references.append(reference)
    calls = normalize_plan(calls)
    for i, (call, reference) in enumerate(zip(calls, references)):
        method = call['method']
        if method not in ('move_to', 'set_gripper', 'hold_last_target'):
            raise ValueError('Submit a native action fragment; a forecast-only tail can follow its last action')
        if method == 'hold_last_target':
            if i == 0 or i != len(calls)-1 or reference:
                raise ValueError('An optional explicit observation tail belongs only after the final native action')
        else:
            field = 'settle_steps' if method == 'move_to' else 'gripper_steps'
            maximum = 8 if method == 'move_to' else 10
            minimum = 0 if method == 'move_to' else 2
            if set(reference) - {field}:
                raise ValueError('Unknown reference condition; no future feedback branch can be compiled')
            if field in reference and (type(reference[field]) is not int or not minimum <= reference[field] <= maximum):
                raise ValueError(f'{field} must be an integer in [{minimum},{maximum}]; native feedback bounds are unchanged')
            if reference:
                call['reference'] = reference
    return calls


def command_digest(rows):
    """Numeric command identity, not a measured EE tracking threshold."""
    return digest(np.round(np.asarray(rows, dtype=float), 8))


def _nominal_after(snapshot, row, sequence):
    from pyrualean.hosts import robodojo_kinematics as kin
    state = copy.deepcopy(snapshot.state)
    grips = dict(snapshot.grips)
    for arm, offset in [('left', 0), ('right', 7)]:
        q, opening = row[offset:offset+6], float(row[offset+6])
        pose = kin.fk(arm, q)
        state[arm+'_arm_joint_state'] = q.tolist()
        state[arm+'_ee_joint_state'] = [opening]
        state[arm+'_ee_pose'] = [*pose[:3, 3], *kin.quat_wxyz(pose[:3, :3])]
        grips[arm] = opening
    # The images remain the original real anchor. This state is only used by
    # pure kinematics, never sent to the model as a future observation.
    return replace(snapshot, state=state, grips=grips, command_targets=row.tolist(),
                   fingerprint=digest(dict(real_anchor=snapshot.fingerprint, nominal_after=sequence)))


def compile_fragment(snapshot, action_plan, home, *, horizon_s=None,
                     preview_mode='full_condition', max_horizon_s=7.68, window_budget=6):
    from pyrualean.hosts import robodojo_tools as motion
    spec = normalize_fragment(action_plan)
    if preview_mode not in ('full_condition', 'partial'):
        raise ValueError('Unknown preview_mode')
    if horizon_s is not None and preview_mode != 'partial':
        raise ValueError('Duration is derived from the entire fragment; use preview_mode=partial for a deliberate local horizon_s')
    if preview_mode == 'partial' and horizon_s is None:
        raise ValueError('A partial preview requires its horizon_s')
    if type(window_budget) is not int or window_budget < 0:
        raise ValueError('Invalid remaining window allowance')
    maximum = controls(max_horizon_s)
    remaining = max(0, int(snapshot.status.get('step_limit', 2**31))-int(snapshot.status['step']))
    resource = min(maximum, window_budget*32, remaining)
    # Materialize only the resource-bounded visible prefix. Later native paths
    # are still compiled to derive their lengths/identities; long explicit tails
    # are represented as ranges, never allocated in full.
    kept, segments, coverage = [], [], []
    nominal, available, deterministic = snapshot, 0, 0
    unknown = []
    for i, call in enumerate(spec):
        start = available
        if call['method'] == 'hold_last_target':
            end = controls(call['kwargs']['until_s'])
            if end <= start:
                raise ValueError('An explicit observation tail must end after the complete reference action fragment')
            count = end-start
            rows = np.asarray(nominal.command_targets, dtype=float)[None, :]
            command_hash = None
            boundary = 'Explicit observation condition, not native execution'
            body_count = 0
            reference = dict(source='model_explicit_tail', future_feedback_observed=False)
        else:
            native_call = {k:v for k,v in call.items() if k != 'reference'}
            try:
                body = _compile_native_prefix(nominal, [native_call], max_horizon_s, home,
                    max_horizon_s=max_horizon_s, ignore_remaining=True)
                body_count = body.deterministic_controls
                if body_count > len(body.joint_targets):
                    body = _compile_native_prefix(nominal, [native_call], body_count/25, home,
                        max_horizon_s=body_count/25, ignore_remaining=True)
            except ValueError as error:
                unknown = [dict(source_instruction_id=x['id'], reason=str(error) if j == i else
                    'Earlier reference action could not be compiled; its successor state is undefined',
                    control_range=None) for j,x in enumerate(spec) if j >= i]
                break
            rows = np.array(body.joint_targets[:body_count], copy=True)
            explicit = call.get('reference', {})
            if call['method'] == 'move_to':
                extra = explicit.get('settle_steps', motion.SETTLE_ACTIONS)
                reference_steps = extra
            else:
                reference_steps = explicit.get('gripper_steps', motion.GRIP_MAX_ACTIONS)
                extra = reference_steps-body_count
            if extra:
                rows = np.concatenate([rows, np.repeat(rows[-1:], extra, axis=0)])
            count = len(rows); end = start+count
            boundary = body.metadata['feedback_boundary']
            reference = dict(source='model_explicit_reference' if explicit else 'native_feedback_upper_bound_reference',
                native_constant='SETTLE_ACTIONS' if call['method']=='move_to' else 'GRIP_MAX_ACTIONS',
                reference_steps=reference_steps, future_feedback_observed=False,
                nominal_endpoint_assumed=True, grasp_or_reached_success_assumed=False,
                real_execution_uses_native_stopping=True)
            command_hash = command_digest(rows)
            if i == 0:
                deterministic = body_count
            nominal = _nominal_after(nominal, rows[-1], i)
        n = max(0, min(resource, end)-start)
        if n:
            kept.append(np.repeat(rows, n, axis=0) if call['method']=='hold_last_target' else rows[:n])
        segments.append(dict(source_instruction_id=call['id'], kind='explicit_observation_tail' if
            call['method']=='hold_last_target' else 'native_reference_action',
            control_start=start, control_end_exclusive=end,
            known_body_controls=body_count, feedback_boundary=boundary, reference=reference,
            command_sha256=command_hash, future_feedback_used=False))
        coverage.append(dict(source_instruction=call, control_start=start, control_end_exclusive=end,
            condition_kind=segments[-1]['kind'], future_feedback_used=False))
        available = end
    if available == 0:
        raise UnavailableForecast('No reference action could be compiled', duration_policy=VERSION,
            uncovered_instructions=unknown, required_full_horizon_s=None, actual_valid_horizon_s=0.)
    desired = min(available, controls(horizon_s)) if preview_mode=='partial' else available
    actual = min(desired, resource)
    reasons = []
    for bound, reason in [(maximum, 'model_horizon_limit'), (window_budget*32, 'remaining_window_allowance'),
                          (remaining, 'native_action_allowance')]:
        if actual < desired and actual == bound: reasons.append(reason)
    if desired < available: reasons.append('explicit_partial_preview')
    if unknown: reasons.append('reference_compilation_boundary')
    if actual < 1:
        raise UnavailableForecast('No reference controls fit the current allowance', duration_policy=VERSION,
            required_full_horizon_s=None if unknown else available/25, actual_valid_horizon_s=0.,
            uncovered_instructions=unknown, limiting_reasons=reasons)
    rows = np.concatenate(kept)[:actual]
    computed = ((actual+31)//32)*32
    joints = np.concatenate([rows, np.repeat(rows[-1:], computed-actual, axis=0)])
    ee = np.stack([nominal_ee20(row) for row in joints])
    for item in coverage:
        start, end = item['control_start'], item['control_end_exclusive']
        n = max(0, min(actual, end)-start)
        item.update(predicted_controls=n, coverage='complete_reference_condition' if n==end-start else
                    'partially_covered' if n else 'not_covered', native_feedback_execution_covered=False)
    missing = [dict(source_instruction_id=x['source_instruction']['id'],
        control_start=max(actual, x['control_start']), control_end_exclusive=x['control_end_exclusive'],
        reason='coverage_limit') for x in coverage if x['predicted_controls']<x['control_end_exclusive']-x['control_start']]
    native_segments = [x for x in segments if x['kind']=='native_reference_action']
    last_native = native_segments[-1]['control_end_exclusive']
    complete = actual == available and not unknown
    meta = dict(duration_policy=VERSION, tool_contract=VERSION, preview_mode=preview_mode,
        requested_horizon_s=desired/25, requested_controls=desired,
        required_full_horizon_s=None if unknown else available/25,
        available_condition_controls=available, available_condition_horizon_s=available/25,
        actual_valid_horizon_s=actual/25, covered_horizon_s=actual/25, covered_controls=actual,
        full_condition_plan_covered=complete, full_condition_plan_horizon_s=None if unknown else available/25,
        requested_coverage_complete=actual==desired and not unknown,
        deterministic_prefix_controls=deterministic, explicit_hypothesis_controls=available-deterministic,
        full_native_feedback_execution_predicted=False, native_completion_time_known=False,
        condition_segments=segments, source_instruction_coverage=coverage,
        uncovered_instructions=missing+unknown, uncovered_declared_control_ranges=[[actual,available]] if actual<available else [],
        uncovered_declared_time_ranges_s=[[actual/25,available/25]] if actual<available else [],
        split_after_instruction_id=next((x['source_instruction_id'] for x in reversed(native_segments)
            if x['control_end_exclusive']<=actual), None),
        cutoff_control=actual, limiting_reasons=reasons, truncated=not complete,
        truncated_at_operation=next((i for i,x in enumerate(coverage) if x['coverage']!='complete_reference_condition'),
                                   len(coverage) if unknown else None),
        unforecast_operations=[i for i,x in enumerate(coverage) if not x['predicted_controls']],
        feedback_boundary=native_segments[0]['feedback_boundary'],
        feedback_boundary_not_simulated=True, future_state_provenance='nominal FK/command endpoint hypothesis, never future GT',
        model_computed_controls=computed, hidden_tail_hold_controls=computed-actual,
        model_horizon_limit_s=max_horizon_s, remaining_window_allowance=window_budget,
        tail_semantics='internal fixed-window padding, never visible future evidence or execution',
        condition_semantics='full literal reference action sequence; bounded native-feedback timing is an explicit hypothesis',
        post_action_observation=dict(declared=available>last_native, start_s=last_native/25,
            declared_end_s=available/25, covered_after_actions_s=max(0,actual-last_native)/25,
            consequence_coverage_not_guaranteed=True,
            limitation='Full action coverage alone does not establish later support, falling or task success; an intended later observation needs a declared control condition'),
        timebase='reference controls at 25 Hz, not measured native execution wall/simulation duration',
        at_plan_tail=complete, at_requested_limit=actual==desired, at_resource_horizon_limit=actual==maximum,
        at_precompiled_prefix_tail=actual==deterministic)
    identity = digest(dict(snapshot=snapshot.fingerprint, spec=spec, segments=segments, contract=VERSION))
    fullspec = dict(calls=spec)
    content = digest(dict(snapshot=snapshot.fingerprint, spec=fullspec, joints=joints, ee20=ee, metadata=meta))
    joints.setflags(write=False); ee.setflags(write=False)
    return PredictionPlan(snapshot.fingerprint, fullspec, joints, ee, actual, deterministic, meta, identity, content)
