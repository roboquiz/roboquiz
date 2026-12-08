"""v9: full declared condition by default, explicit partial previews and limits.

No new real commands, invented feedback or implicit holding are introduced.
The strict compiler remains available for historical v7/v8 reproduction.
"""
from __future__ import annotations

import copy
import math

from .compiler import HOLDS, PredictionPlan, _compile_native_prefix, compile_prefix, normalize_plan
from .contracts import digest
from .registered_plan import RegisteredPlanToolkit
from .tool import ForecastToolkit, tool_spec, PLAN_EXAMPLES

VERSION='full_declared_adaptive_duration_v9'


class UnavailableForecast(ValueError):
    def __init__(self,reason,**details):
        self.details=dict(forecast_available=False,valid_future_frame_count=0,
                          no_actions_issued=True,reason=reason,**details)
        super().__init__(reason)


def controls(seconds):
    if type(seconds) not in (int,float) or not math.isfinite(seconds) or seconds<=0:
        raise ValueError('A finite positive duration is required')
    return math.ceil(seconds*25-1e-9)


def compile_adaptive(snapshot,action_plan,home,*,horizon_s=None,preview_mode='full_condition',
                     reference_horizon_s=5.12,max_horizon_s=7.68,window_budget=6):
    """Bound the existing compiler; never materialize a long declared hold.

    horizon_s is a reference in full_condition mode. Only an explicitly selected
    partial mode uses it to shorten the preview. All actual computation remains
    within the existing model/window/native-action limits.
    """
    spec=normalize_plan(action_plan)
    reference=reference_horizon_s if horizon_s is None else horizon_s
    requested=controls(reference)
    if preview_mode not in ('full_condition','partial'):raise ValueError('Unknown preview_mode')
    if type(window_budget) is not int or window_budget<0:raise ValueError('Invalid window allowance')
    maximum=controls(max_horizon_s)
    first=spec[0];native=None
    if first['method'] in HOLDS:
        if len(spec)!=1 or first['method']=='hold_last_target':
            raise ValueError('An initial hold must be one explicit current-pose/current-target condition')
        available=controls(first['kwargs']['duration_s'])
        native_count=0
    else:
        if len(spec)>2 or (len(spec)==2 and spec[1]['method']!='hold_last_target'):
            raise ValueError('future_feedback_branch: later native calls need real feedback; declare one native prefix and optional explicit hold')
        native=_compile_native_prefix(snapshot,[first],max_horizon_s,home,
                                      max_horizon_s=max_horizon_s,ignore_remaining=True)
        native_count=native.deterministic_controls
        available=native_count
        if len(spec)==2:
            available=controls(spec[1]['kwargs']['until_s'])
            if available<=native_count:raise ValueError('Declared hold must begin after the native deterministic prefix')
    remaining=max(0,int(snapshot.status.get('step_limit',2**31))-int(snapshot.status['step']))
    resource=min(maximum,window_budget*32,remaining)
    desired=min(available,requested) if preview_mode=='partial' else available
    actual=min(desired,resource)
    limits=[]
    if actual<desired:
        if actual==maximum:limits.append('model_horizon_limit')
        if actual==window_budget*32:limits.append('remaining_window_allowance')
        if actual==remaining:limits.append('native_action_allowance')
    if preview_mode=='partial' and desired<available:limits.append('explicit_partial_preview')
    if actual<1:
        raise UnavailableForecast('No valid condition controls fit the current allowance',
            duration_policy=VERSION,requested_horizon_s=reference,available_condition_horizon_s=available/25,
            actual_valid_horizon_s=0.,limiting_reasons=limits)
    effective=copy.deepcopy(spec)
    if first['method'] in HOLDS:
        effective[0]['kwargs']['duration_s']=min(available,maximum)/25
    elif len(spec)==2:
        if actual<=native_count:effective=effective[:1]
        else:effective[1]['kwargs']['until_s']=min(available,maximum)/25
    base=compile_prefix(snapshot,effective,actual/25,home,max_horizon_s=max_horizon_s)
    segments=[];coverage=[]
    for i,call in enumerate(spec):
        start=0 if i==0 else native_count
        end=native_count if i==0 and native is not None else available
        kind='native_deterministic_prefix' if i==0 and native is not None else 'explicit_hold_hypothesis'
        covered=max(0,min(actual,end)-start)
        segment=dict(kind=kind,source_instruction_id=call['id'],control_start=start,
                     control_end_exclusive=end,future_feedback_used=False)
        if kind=='native_deterministic_prefix':segment['feedback_boundary']=native.metadata['feedback_boundary']
        else:segment.update(native_feedback_completion_claimed=False,target_source='explicit declared constant-target hypothesis')
        segments.append(segment)
        coverage.append(dict(source_instruction=call,control_start=start,control_end_exclusive=end,
            predicted_controls=covered,coverage='complete' if covered==end-start else 'partially_covered' if covered else 'not_covered',
            condition_kind=kind,future_feedback_used=False,intent_is_planner_label_not_observed_outcome=True))
    fullspec=dict(calls=spec)
    identity=digest(dict(snapshot=snapshot.fingerprint,spec=fullspec,
        native_prefix_plan=native.plan_id if native else None,contract=VERSION))
    reasons=list(limits)
    if available<requested:reasons.append('declared_condition_ends_before_reference')
    meta=dict(base.metadata)
    meta.update(duration_policy=VERSION,preview_mode=preview_mode,
        horizon_argument_supplied=horizon_s is not None,horizon_argument_role='explicit_partial_limit' if preview_mode=='partial' else 'reference_not_minimum_or_cutoff',
        requested_horizon_s=reference,reference_horizon_s=reference_horizon_s,requested_controls=requested,
        available_condition_controls=available,available_condition_horizon_s=available/25,
        actual_valid_horizon_s=actual/25,covered_horizon_s=actual/25,covered_controls=actual,
        requested_coverage_complete=actual>=requested,requested_reference_shortfall_controls=max(0,requested-actual),
        full_condition_plan_covered=actual==available,full_condition_plan_horizon_s=available/25,
        partial=actual<available,request_shortened=actual<requested,expanded_beyond_reference=actual>requested,
        coverage_reasons=reasons,limiting_reasons=limits,
        uncovered_declared_control_ranges=([[actual,available]] if actual<available else []),
        uncovered_declared_time_ranges_s=([[actual/25,available/25]] if actual<available else []),
        declared_uncovered_parts=[dict(source_instruction_id=c['source_instruction']['id'],
            control_start=max(actual,c['control_start']),control_end_exclusive=c['control_end_exclusive'])
            for c in coverage if c['predicted_controls']<c['control_end_exclusive']-c['control_start']],
        deterministic_prefix_controls=native_count,explicit_hypothesis_controls=available-native_count,
        condition_segments=segments,source_instruction_coverage=coverage,
        model_horizon_limit_s=max_horizon_s,remaining_window_allowance=window_budget,
        truncated=actual<available,truncated_at_operation=None,
        unforecast_operations=[i for i,c in enumerate(coverage) if not c['predicted_controls']],
        cutoff_reasons=limits or ['full_declared_condition'],
        at_requested_limit=actual==requested,at_plan_tail=actual==available,
        at_resource_horizon_limit=actual==maximum,at_precompiled_prefix_tail=actual==native_count,
        hidden_tail_hold_controls=len(base.ee20)-actual,
        tail_semantics='internal fixed-window padding only; excluded from valid condition, display and foresight counts',
        tool_contract=VERSION)
    content=digest(dict(snapshot=snapshot.fingerprint,spec=fullspec,joints=base.joint_targets,ee20=base.ee20,metadata=meta))
    return PredictionPlan(snapshot.fingerprint,fullspec,base.joint_targets,base.ee20,actual,native_count,meta,identity,content)


def adaptive_spec(limits):
    spec=copy.deepcopy(tool_spec(limits))
    spec['description']=(
        'Optional physical foresight, v9. Default: preview the FULL valid, explicitly declared condition, '
        f'within existing {limits.max_horizon_s}s model and remaining-window/native-action bounds. '
        f'{limits.default_horizon_s}s is a reference, NOT a minimum and NOT an automatic cutoff. '
        'A declared 1s condition yields only its valid 1s; a declared 6.4s condition is covered fully when allowance permits. '
        'Use preview_mode=partial with horizon_s only when deliberately requesting a shorter preview. '
        'Any cap/uncovered segment, fixed-window padding and actual displayed future timestamps are returned. '
        'No invented continuation/feedback or real execution. A real anchor alone is not a successful forecast. '
        + PLAN_EXAMPLES +
        'A short explicit hold can be valid; its frame timestamps must remain within the declared condition. '
        'A plan ending before the first native future sample returns no usable forecast. '
        'A changed plan needs its own prediction. Synthetic pixels never establish task success.')
    props=spec['input_schema']['properties']
    props['preview_mode']=dict(type='string',enum=['full_condition','partial'],default='full_condition')
    props['horizon_s']=dict(type='number',exclusiveMinimum=0,description='Reference in full_condition mode; explicit preview limit only in partial mode. Actual coverage is bounded and returned.')
    props['action_plan']['items']['properties']['kwargs']['description']=(
        'Literal native move_to/set_gripper arguments as documented. One native deterministic prefix plus optional '
        'hold_last_target(until_s), or one hold_current_pose/hold_current_targets(duration_s). Holds declare a '
        'control hypothesis; durations may exceed the model cap but uncovered parts are explicit. '
        'No arbitrary Python, future-feedback branch, implicit hold or assumed grasp success.')
    return spec


class AdaptiveForecastToolkit(ForecastToolkit):
    duration_policy=VERSION

    def prediction_argument_names(self):
        return super().prediction_argument_names()|{'preview_mode'}

    def get_tools_spec(self):
        result=super().get_tools_spec()
        return [adaptive_spec(self.limits) if s['name']=='predict_video' else s for s in result]

    def _compile_prediction(self,snapshot,args,home,*,previous_controls=0,reuse_from=None):
        budget=self.limits.max_windows-self.windows_used+(previous_controls//32 if reuse_from else 0)
        return compile_adaptive(snapshot,args['action_plan'],home,horizon_s=args.get('horizon_s'),
            preview_mode=args.get('preview_mode','full_condition'),reference_horizon_s=self.limits.default_horizon_s,
            max_horizon_s=self.limits.max_horizon_s,window_budget=budget)

    def _prepare_prediction_client(self,plan):
        client=self.client_factory(self.acwm_config)
        cap=client.cap or client.health()
        offsets=[32*w+offset for w in range(len(plan.ee20)//32) for offset in cap['output_offsets']
                 if 32*w+offset<=plan.covered_controls]
        if not offsets:
            raise UnavailableForecast('Condition has no future sample at this model native resolution',
                duration_policy=VERSION,actual_valid_horizon_s=plan.covered_controls/25,
                available_condition_horizon_s=plan.metadata['available_condition_horizon_s'],
                native_future_offsets=cap['output_offsets'],first_usable_future_s=cap['output_offsets'][0]/25,
                internal_padding_is_not_foresight=True)
        return client


class AdaptiveRegisteredPlanToolkit(RegisteredPlanToolkit,AdaptiveForecastToolkit):
    def _compile_registration(self,snapshot,calls,home):
        return compile_adaptive(snapshot,calls,home,horizon_s=.04,preview_mode='partial',
            max_horizon_s=self.limits.max_horizon_s)

    def get_tools_spec(self):
        result=super().get_tools_spec()
        for spec in result:
            if spec['name']=='register_plan':
                spec['input_schema']['properties']['action_plan']=copy.deepcopy(adaptive_spec(self.limits)['input_schema']['properties']['action_plan'])
            if spec['name']=='predict_plan':
                spec['description']='Optional v9 preview of the registered plan. '+adaptive_spec(self.limits)['description']
                props=spec['input_schema']['properties']
                for name in ['horizon_s','preview_mode']:
                    props[name]=copy.deepcopy(adaptive_spec(self.limits)['input_schema']['properties'][name])
        return result

    def execute_tool(self,name,input_dict):
        # The v8 public predict_plan argument validator is preserved unchanged;
        # v9 maps its additional preview mode into the ordinary prediction path.
        if name=='predict_plan' and 'preview_mode' in input_dict:
            from pyrualean.arms import ArmResult
            try:
                if not set(input_dict)<={'plan_id','horizon_s','reason','preview_mode'}:raise ValueError('Unknown prediction arguments')
                record=self._registered(input_dict['plan_id'])
                args=dict(action_plan=copy.deepcopy(record['bound_content']['action_plan']),
                          **{k:v for k,v in input_dict.items() if k!='plan_id'})
                result=AdaptiveForecastToolkit.execute_tool(self,'predict_video',args)
                if result.images and 'error' not in result.result:
                    record['forecast']=copy.deepcopy(self.active_prediction);record['visual_receipt']=None
                    result.result['registered_plan_id']=record['plan_id']
                return result
            except (ValueError,KeyError,TypeError) as error:
                return ArmResult(dict(error=f'{type(error).__name__}: {error}',not_executed=True))
        return super().execute_tool(name,input_dict)
