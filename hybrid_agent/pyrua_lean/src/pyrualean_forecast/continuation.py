"""v13: native fragment continuation is independent of forecast matching."""
from __future__ import annotations

import copy
from dataclasses import asdict, is_dataclass
import json
import math

from .contracts import digest, plain
from .fragment import FragmentToolkit, NOTE as V12_NOTE
from .fragment_compiler import command_digest, compile_fragment, normalize_fragment
from .tool import ForecastToolkit

VERSION = 'native_fragment_continuation_v13'
OLD_STOP = ('If real controls/feedback change the remaining reference or timing, execution returns '
            'fresh feedback before that suffix; any new prediction must reanchor.')
NEW_STOP = (
    'Reference timing/trajectory mismatches retire precise video correspondence, NOT your confirmed '
    'action sequence. Each native call replans from real state and may normally finish early. '
    'Unchanged confirmed calls continue without another model turn unless native execution fails/ends, '
    'a declared requires condition is unmet, or review_after=true explicitly requests an intermediate '
    'model check. Native Move.reached=false, blocked, ik_error or truncated returns stop the suffix; '
    'Gripper.holding=false alone does NOT stop an unconditional plan. No waiting or replay is added. '
    'A paused suffix is never queued: submit a newly grounded fragment after fresh real feedback; '
    'whether to predict it remains your choice. Never time-shift old video to claim exact correspondence.')
NOTE = V12_NOTE.replace(OLD_STOP, NEW_STOP)


def split_rules(plan):
    if not isinstance(plan, list):
        raise ValueError('action_plan must be a literal list')
    clean, rules = [], []
    for item in plan:
        if not isinstance(item, dict):
            raise ValueError('Expected a literal action')
        action = copy.deepcopy(item)
        review = action.pop('review_after', False)
        needs = action.pop('requires', [])
        if type(review) is not bool or not isinstance(needs, list) or len(needs)>12:
            raise ValueError('review_after is boolean; requires is at most12 explicit earlier-feedback predicates')
        clean.append(action); rules.append(dict(review_after=review, requires=needs))
    clean = normalize_fragment(clean)
    if len({x['id'] for x in clean})!=len(clean):
        raise ValueError('Instruction IDs must be unique')
    known = {}
    out = {}
    for action, rule in zip(clean, rules):
        if action['method']=='hold_last_target' and (rule['review_after'] or rule['requires']):
            raise ValueError('Forecast-only tails cannot declare real feedback checks')
        for need in rule['requires']:
            if (not isinstance(need, dict) or set(need)!={'instruction_id','field','equals'} or
                    type(need['equals']) is not bool):
                raise ValueError('requires entries need instruction_id, native boolean field and boolean equals')
            previous = known.get(need['instruction_id'])
            allowed = {'holding'} if previous=='set_gripper' else {'reached','blocked'} if previous=='move_to' else set()
            if need['field'] not in allowed:
                raise ValueError('requires must reference an earlier native feedback field from this fragment')
        out[action['id']] = rule
        known[action['id']] = action['method']
    return clean, out


def feedback_dict(value):
    data=plain(asdict(value) if is_dataclass(value) else value if isinstance(value, dict) else vars(value))
    def finite(v):
        if isinstance(v,dict):return {k:finite(x) for k,x in v.items()}
        if isinstance(v,list):return [finite(x) for x in v]
        if isinstance(v,float) and not math.isfinite(v):return repr(v)
        return v
    return finite(data)


def native_failure(method, feedback):
    """Use native outcome flags, never task-specific geometric/holding heuristics."""
    for name in ('error','ik_error','truncated','blocked'):
        if feedback.get(name):
            return 'native_'+name
    if method=='move_to' and feedback.get('reached') is not True:
        return 'native_move_not_reached'
    return None


class ContinuationToolkit(FragmentToolkit):
    review_gate_profile = VERSION

    def get_tools_spec(self):
        tools = super().get_tools_spec()
        submit = next(t for t in tools if t['name']=='submit_stage')
        submit['description'] = NOTE
        props = submit['input_schema']['properties']['action_plan']['items']['properties']
        props['review_after'] = dict(type='boolean', default=False,
            description='Explicitly pause AFTER this native call for real-feedback model review; unexecuted suffix is not queued')
        props['requires'] = dict(type='array', maxItems=12,
            description='Optional prerequisites checked before THIS call against earlier real native feedback. Not future GT used in prediction',
            items=dict(type='object', additionalProperties=False,
                properties=dict(instruction_id=dict(type='string'),
                    field=dict(type='string',enum=['holding','reached','blocked']), equals=dict(type='boolean')),
                required=['instruction_id','field','equals']))
        execute = next(t for t in tools if t['name']=='execute_plan')
        execute['description'] = execute['description'].replace(
            'after each native return, changed timing/control conditions stop the unexecuted suffix for fresh model feedback;',
            'normal early completion/changed reference paths do not cancel confirmed remaining calls; native failure, explicit prerequisites/checkpoints or changed high-level plan pause the suffix;')
        return tools

    def _register(self, args):
        if set(args)!={'action_plan'}:
            raise ValueError('register_plan requires only action_plan')
        clean, rules = split_rules(args['action_plan'])
        result = super()._register(dict(action_plan=clean))
        record = self._registered_plans.pop(result.result['plan_id'])
        record['bound_content'].update(schema=VERSION, continuation_rules=rules)
        record['content_sha256'] = digest(record['bound_content'])
        pid = digest(dict(bound=record['bound_content'], registration=self._registration_count))[:32]
        record['plan_id'] = pid
        self._registered_plans[pid] = record
        result.result.update(plan_id=pid, schema=VERSION, continuation_rules=copy.deepcopy(rules),
            execution_scope='Confirmed native sequence; only native outcome or explicit checks govern continuation, not forecast matching')
        return result

    def _submit(self, args):
        result = super()._submit(args)
        record = self._registered_plans[result.result['plan_id']]
        result.result.update(continuation_policy=VERSION,
            continuation_rules=copy.deepcopy(record['bound_content']['continuation_rules']),
            next='Inspect images then explicitly confirm/revise/abandon. Normal native early completion and replanned paths do not cancel confirmed calls. Prediction mismatch is recorded separately.')
        self._event(type='continuation_model_output',plan_id=record['plan_id'],output=result.result)
        return result

    def _execute_registered(self, record):
        plan = record['reference_plan']
        bound = copy.deepcopy(record['bound_content']); bound_hash = digest(bound)
        calls = bound['executable_native_calls']; rules = bound['continuation_rules']
        segments = {x['source_instruction_id']:x for x in plan.metadata['condition_segments'] if x['kind']=='native_reference_action'}
        anchor = int(self.env.get_status()['step'])
        evidence = dict(version=VERSION, plan_id=record['plan_id'], confirmed_calls=copy.deepcopy(calls),
            continuation_rules=copy.deepcopy(rules), reference_plan_id=plan.plan_id,
            reference_timebase='25Hz hypothetical reference; never shifted to actual timing',
            calls=[], pending_calls=copy.deepcopy(calls), actual_client_actions=0,
            forecast_only_holds_executed=False, prediction_suffix_valid=True,
            forecast_available=bool(record.get('forecast')), strict_reference_match=True,
            disposition='executing', execution='Original native APIs; no added waits, replay, interpolation or slowdown')
        outcomes = {}

        def pause(reason, detail=None):
            evidence.update(disposition='paused',stop_reason=reason,stop_detail=detail,
                next='Use fresh real feedback and register/confirm a new fragment; no suffix is queued. Prediction remains optional.')

        def invalidate(reason, row):
            evidence['strict_reference_match']=False; evidence['prediction_suffix_valid']=False
            if 'first_reference_mismatch' not in evidence:
                evidence['first_reference_mismatch']=dict(instruction_id=row['instruction_id'],
                    client_step=row['client_after'],reason=reason)
                self._event(type='fragment_reference_mismatch',plan_id=record['plan_id'],
                    reason=reason,continuation_authorization_unchanged=True,old_video_exact_after_boundary=False,
                    time_shift_applied=False,client_step=row['client_after'])

        def run_fragment():
            for index, call in enumerate(calls):
                if digest(record['bound_content'])!=bound_hash:
                    pause('confirmed_plan_content_changed');break
                # Native guard is the same guard used by the next native API.
                try:
                    self.robo._guard()
                except BaseException as error:
                    pause('native_episode_end',str(error));raise
                checks=[]
                for need in rules[call['id']]['requires']:
                    value=outcomes.get(need['instruction_id'],{}).get(need['field'])
                    checks.append(dict(**need,observed=value,passed=type(value) is bool and value==need['equals']))
                if any(not x['passed'] for x in checks):
                    pause('declared_precondition_unmet',checks);break
                before = self._real_snapshot()
                begin=int(before.status['step']); first=len(self._tool_controls)
                row=dict(instruction_id=call['id'],client_before=begin,
                    actual_start_state=before.state,declared_preconditions=checks,arguments=copy.deepcopy(call['kwargs']))
                evidence['calls'].append(row)
                try:
                    native=getattr(self.robo,call['method'])(**copy.deepcopy(call['kwargs']))
                except BaseException as error:
                    row.update(client_after=int(self.env.get_status()['step']),native_exception=type(error).__name__+': '+str(error))
                    pause('native_exception',row['native_exception']);raise
                after=int(self.env.get_status()['step'])
                feedback=feedback_dict(native);outcomes[call['id']]=feedback
                issued=[[v for arm in ('left','right') for key in (arm+'_arm_joint_state',arm+'_ee_joint_state')
                         for v in a[key]] for a in self._tool_controls[first:]]
                expected=segments.get(call['id'])
                actual_hash=command_digest(issued) if issued else None
                match=bool(expected and actual_hash==expected['command_sha256'] and
                    begin-anchor==expected['control_start'] and after-anchor==expected['control_end_exclusive'])
                row.update(client_after=after,actual_control_steps=after-begin,
                    actual_relative_range_s=[(begin-anchor)/25,(after-anchor)/25],
                    reference_relative_range_s=([expected['control_start']/25,expected['control_end_exclusive']/25] if expected else None),
                    reference_command_hash=expected['command_sha256'] if expected else None,
                    actual_command_hash=actual_hash,native_feedback=feedback,
                    commands_and_timing_match_reference=match,real_stopping_preserved=True)
                evidence['pending_calls']=copy.deepcopy(calls[index+1:])
                if not match:invalidate('Native command sequence/timing differs from reference',row)
                fresh=self._real_snapshot()
                row['actual_after_state']=fresh.state
                if index+1<len(calls):
                    # Diagnostic only. Native API replans again from real state;
                    # forecast IK/reference failures are not execution abort rules.
                    try:
                        rebuilt=compile_fragment(fresh,calls[index+1:],self.native._tools['move_pose'].args[1],
                            max_horizon_s=self.limits.max_horizon_s)
                        expected_hashes=[segments[x['id']]['command_sha256'] if x['id'] in segments else None for x in calls[index+1:]]
                        new_hashes=[x['command_sha256'] for x in rebuilt.metadata['condition_segments']]
                        row.update(recompiled_remaining_reference_id=rebuilt.plan_id,
                            remaining_reference_commands_unchanged=expected_hashes==new_hashes,
                            recompiled_reference_segments=rebuilt.metadata['condition_segments'],
                            recompiled_uncovered=rebuilt.metadata['uncovered_instructions'])
                        if expected_hashes!=new_hashes:invalidate('Remaining reference differs after real-state replanning',row)
                    except ValueError as error:
                        row['remaining_reference_recompile_error']=str(error)
                        invalidate('Reference recompilation unavailable; native execution still owns feasibility',row)
                failure=native_failure(call['method'],feedback)
                if failure:
                    row['continuation_reason']=failure;pause(failure,feedback);break
                try:
                    self.robo._guard()
                except BaseException as error:
                    row['continuation_reason']='native_episode_end';pause('native_episode_end',str(error));raise
                if digest(record['bound_content'])!=bound_hash:
                    row['continuation_reason']='confirmed_plan_content_changed';pause('confirmed_plan_content_changed');break
                if rules[call['id']]['review_after'] and index+1<len(calls):
                    row['continuation_reason']='declared_intermediate_review';pause('declared_intermediate_review');break
                row['continuation_reason']='confirmed_native_sequence_continues' if index+1<len(calls) else 'confirmed_fragment_completed'
            else:
                evidence.update(disposition='completed',stop_reason=None,
                    next='Fragment completed with real feedback; future predictions must use a new real anchor')
            return dict(disposition=evidence['disposition'],stop_reason=evidence.get('stop_reason'),
                        completed_calls=len(evidence['calls']),pending_calls=len(evidence['pending_calls']))

        record['status']='consumed'
        name='_run_confirmed_fragment_v13'; previous=self._globals.get(name);self._globals[name]=run_fragment
        try:
            result=ForecastToolkit.execute_tool(self,'python',dict(code=name+'()'))
        finally:
            if previous is None:self._globals.pop(name,None)
            else:self._globals[name]=previous
        evidence['actual_client_actions']=int(self.env.get_status()['step'])-anchor
        if result.result.get('exception') or result.result.get('episode_finished'):
            if evidence['disposition']=='executing':pause('native_exception_or_episode_end',result.result.get('exception') or result.result.get('episode_finished'))
        if evidence['disposition']=='executing':pause('native_python_call_not_executed',result.result.get('error'))
        # Preserve the full trace off-wire; concise per-call native feedback stays in the tool result.
        directory=self.forecast_out/'continuation_details';directory.mkdir(exist_ok=True)
        (directory/(record['plan_id']+'.json')).write_text(json.dumps(plain(evidence),indent=2)+'\n')
        concise=copy.deepcopy(evidence)
        for row in concise['calls']:
            for key in ['actual_start_state','actual_after_state','recompiled_reference_segments']:
                row.pop(key,None)
        concise['full_trace']=str(directory/(record['plan_id']+'.json'))
        result.result['registered_fragment_execution']=concise
        self._event(type='registered_fragment_execution',**evidence)
        return result
