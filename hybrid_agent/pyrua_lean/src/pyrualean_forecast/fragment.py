"""v12 fragment registration beside the unchanged native Python route."""
from __future__ import annotations

import copy
import json

from pyrualean.arms import ArmResult
from .adaptive_duration import UnavailableForecast
from .contracts import digest
from .fragment_compiler import VERSION, command_digest, compile_fragment, normalize_fragment
from .stage_gate import SelectedStageToolkit
from .tool import ForecastToolkit

NOTE = (
    'Submit the complete, still-unexecuted candidate fragment needed for observable_check: '
    'for example close -> lift, descend -> open -> retreat, or align -> insert -> release. '
    'Use 1..12 literal native move_to/set_gripper calls with grounded arguments; no Python, '
    'unknown branches or conditions on future observations. These are unconditional candidate '
    'actions, not a claim that a grasp or contact succeeds. Duration is the full compiled '
    'reference control count /25 Hz, not a default number of seconds or one short prefix. '
    'Each move uses the native path plus an explicitly hypothetical maximum native settling '
    'period (8 steps); each grip uses a hypothetical full native stroke bound (10 steps). '
    'Later paths start from nominal commanded endpoints. These are public reference assumptions, '
    'not measured future feedback. Optional per-call reference={settle_steps:0..8} or '
    '{gripper_steps:2..10} declares a different bounded condition. No arbitrary post-action '
    'wait is added. If checking later support/falling requires time beyond the actions, '
    'that missing observation condition must be stated; full actions alone do not prove it. '
    'The existing model/resource cap is 7.68s; actual coverage, missing suffix and split '
    'location are returned. For an intentional local query use preview_mode=partial and '
    'horizon_s; short queries are legal. Inspect timestamped REAL and SYNTHETIC views in '
    'the next request, then explicitly execute/modify/abandon. No action occurs during '
    'submission or prediction. Execution uses the native methods and real stopping. If '
    'real controls/feedback change the remaining reference or timing, execution returns '
    'fresh feedback before that suffix; any new prediction must reanchor. Unknown branch '
    'results are never invented. Synthetic evidence cannot establish task success.')


class FragmentToolkit(SelectedStageToolkit):
    review_gate_profile = VERSION

    def get_tools_spec(self):
        tools = super().get_tools_spec()
        submit = next(x for x in tools if x['name']=='submit_stage')
        submit['description'] = NOTE
        props = submit['input_schema']['properties']
        action = props['action_plan']
        action['maxItems'] = 12
        item = action['items']['properties']
        item['kwargs']['description'] = 'Exact literal native API arguments. Final hold_last_target(until_s) is an optional explicitly requested observation condition only.'
        item['reference'] = dict(type='object', properties=dict(
            settle_steps=dict(type='integer', minimum=0, maximum=8),
            gripper_steps=dict(type='integer', minimum=2, maximum=10)), additionalProperties=False,
            description='Optional bounded prediction-only feedback timing; never changes the real native API')
        props['horizon_s'] = dict(type='number', exclusiveMinimum=0,
            description='Only for explicit preview_mode=partial; default coverage is calculated from the complete fragment')
        execute = next(x for x in tools if x['name']=='execute_plan')
        execute['description'] = execute['description'].replace(
            'Execution invokes one original native Python method with real feedback and normal call budget;',
            'Execution invokes the confirmed literal native fragment in one ordinary Python cell; after each native return, changed timing/control conditions stop the unexecuted suffix for fresh model feedback;')
        execute['description'] += (' Allowed arguments ONLY: plan_id, decision, basis (at most400 characters), '
            'accept_evidence_limits. Do NOT repeat stage_selection here; that belongs to python/submit_stage.')
        return tools

    def _decide(self, args):
        allowed={'plan_id','decision','basis','accept_evidence_limits'}
        if isinstance(args,dict) and set(args)-allowed:
            raise ValueError('execute_plan accepts ONLY plan_id, decision, basis (<=400 characters), '
                'accept_evidence_limits. Remove extra fields: '+', '.join(sorted(set(args)-allowed))+
                '. stage_selection belongs to python/submit_stage, not this decision. '
                'No action executed; the same current reviewed plan may be retried with valid arguments.')
        if isinstance(args,dict) and isinstance(args.get('basis'),str) and len(args['basis'])>400:
            raise ValueError('execute_plan basis exceeds400 characters; give a short observable basis. '
                'No action executed; retry the same current reviewed plan with only the four documented arguments.')
        return super()._decide(args)

    def _register(self, args):
        if set(args) != {'action_plan'}: raise ValueError('register_plan requires only action_plan')
        calls = normalize_fragment(args['action_plan'])
        snapshot = self._real_snapshot()
        home = self.native._tools['move_pose'].args[1]
        reference = compile_fragment(snapshot, calls, home, max_horizon_s=self.limits.max_horizon_s)
        native = [x for x in calls if x['method'] in ('move_to','set_gripper')]
        bound = dict(schema=VERSION, snapshot_hash=snapshot.fingerprint,
            anchor_client_step=snapshot.status['step'], action_plan=calls,
            executable_native_call=copy.deepcopy(native[0]), executable_native_calls=copy.deepcopy(native),
            reference_plan_id=reference.plan_id)
        self._registration_count += 1
        pid = digest(dict(bound=bound, registration=self._registration_count))[:32]
        self._registered_plans[pid] = dict(plan_id=pid, status='registered', bound_content=bound,
            content_sha256=digest(bound), forecast=None, visual_receipt=None, reference_plan=reference)
        return ArmResult(dict(plan_id=pid, **copy.deepcopy(bound), no_actions_issued=True,
            no_prediction_issued=True, compiled_plan_hash=reference.plan_id,
            native_deterministic_prefix_controls=reference.deterministic_controls,
            feedback_boundary=reference.metadata['feedback_boundary'],
            condition_segments=reference.metadata['condition_segments'],
            execution_scope='Confirmed literal native fragment; original feedback stopping; changed suffix returns to model',
            native_execution_duration_known=False))

    def _compile_prediction(self, snapshot, args, home, *, previous_controls=0, reuse_from=None):
        return compile_fragment(snapshot, args['action_plan'], home,
            horizon_s=args.get('horizon_s'), preview_mode=args.get('preview_mode','full_condition'),
            max_horizon_s=self.limits.max_horizon_s,
            window_budget=self.limits.max_windows-self.windows_used+(previous_controls//32 if reuse_from else 0))

    def _prepare_prediction_client(self, plan):
        try: return super()._prepare_prediction_client(plan)
        except UnavailableForecast as error:
            error.details.update(required_full_horizon_s=plan.metadata['required_full_horizon_s'],
                uncovered_instructions=plan.metadata['uncovered_instructions'],
                full_native_feedback_execution_predicted=False)
            raise

    def _panel_title(self, offset, plan):
        label = 'REAL anchor' if offset==0 else 'SYNTH reference'
        return label+f'\n+{offset/25:.2f}s'

    def _prediction_feedback(self, plan, offsets):
        return dict(reference_is_not_native_feedback_rollout=True,
            observation_tail_sample_times_s=[x/25 for x in offsets
                if x/25 > plan.metadata['post_action_observation']['start_s']],
            no_default_post_action_wait=True)

    def _submit(self, args):
        raw = super()._submit(args)
        record = self._registered_plans[raw.result['plan_id']]
        reference = record['reference_plan']
        raw.result.update(bound_native_calls=record['bound_content']['executable_native_calls'],
            required_full_horizon_s=reference.metadata['required_full_horizon_s'],
            full_native_feedback_execution_predicted=False)
        detail = self.forecast_out/'fragment_details'; detail.mkdir(exist_ok=True)
        (detail/(record['plan_id']+'.json')).write_text(json.dumps(raw.result, indent=2)+'\n')
        forecast = raw.result.get('forecast') or {}
        info = forecast if 'condition_segments' in forecast else reference.metadata
        value = {k:raw.result[k] for k in ['plan_id','stage_selection','review_type','forecast_available',
            'valid_future_frame_count','images','no_actions_issued','backend_prediction_enabled']}
        value.update(fragment=record['bound_content']['action_plan'],
            required_full_horizon_s=info.get('required_full_horizon_s'),
            actual_forecast_s=forecast.get('actual_valid_horizon_s') if raw.result['forecast_available'] else None,
            last_future_sample_s=forecast.get('last_visual_horizon_s') if raw.result['forecast_available'] else None,
            complete_reference_covered=bool(raw.result['forecast_available'] and info.get('full_condition_plan_covered')),
            cutoff_control=info['cutoff_control'],
            native_temporal_resolution_s=forecast.get('model_native_temporal_resolution_s'),
            valid_frame_timestamps_s=[x/25 for x in forecast.get('valid_display_offsets',[])],
            autoregressive_windows=forecast.get('autoregressive_windows',0),
            generated_condition_time_ranges_s=([[1.28,forecast['actual_valid_horizon_s']]] if raw.result['forecast_available'] and forecast.get('autoregressive_windows',0)>1 else []),
            reanchor=forecast.get('reanchor','No forecast; current REAL images only'),
            native_feedback_execution_known=False,
            reference_conditions=[dict(instruction=x['source_instruction_id'],start_s=x['control_start']/25,
                end_s=x['control_end_exclusive']/25,reference=x['reference']) for x in info['condition_segments']],
            uncovered_instructions=info['uncovered_instructions'],limiting_reasons=info['limiting_reasons'],
            split_after_instruction_id=info['split_after_instruction_id'],
            post_action_observation=info['post_action_observation'],
            next='Read the returned images, then explicitly execute this fragment, revise or abandon. Changed real feedback retires its predicted suffix.')
        if raw.result.get('error'): value['error'] = raw.result['error']
        self._event(type='fragment_model_output', plan_id=record['plan_id'], output=value)
        return ArmResult(value, raw.images)

    def _execute_registered(self, record):
        """One original Python-call budget; never replay forecast joint targets."""
        plan = record['reference_plan']
        calls = record['bound_content']['executable_native_calls']
        segments = [x for x in plan.metadata['condition_segments'] if x['kind']=='native_reference_action']
        evidence = dict(plan_id=record['plan_id'], confirmed_calls=copy.deepcopy(calls), calls=[],
            pending_calls=copy.deepcopy(calls), forecast_only_holds_executed=False,
            prediction_suffix_valid=True, actual_client_actions=0,
            execution='Original native API; no extra interpolation, wait, grip repetition or slowdown')
        anchor = int(self.env.get_status()['step'])

        def run_fragment():
            for index, call in enumerate(calls):
                if index >= len(segments):
                    evidence.update(prediction_suffix_valid=False, stop_reason='Uncompiled reference suffix; new grounding required')
                    break
                begin = int(self.env.get_status()['step']); first = len(self._tool_controls)
                native = getattr(self.robo, call['method'])(**copy.deepcopy(call['kwargs']))
                after = int(self.env.get_status()['step'])
                issued = [[v for arm in ('left','right') for key in (arm+'_arm_joint_state',arm+'_ee_joint_state')
                           for v in x[key]] for x in self._tool_controls[first:]]
                expected = segments[index]
                match = bool(issued and command_digest(issued)==expected['command_sha256'] and
                    after-begin==expected['control_end_exclusive']-expected['control_start'])
                row = dict(instruction_id=call['id'], client_before=begin, client_after=after,
                    native_feedback=repr(native), commands_and_timing_match_reference=match,
                    real_stopping_preserved=True)
                evidence['calls'].append(row); evidence['pending_calls']=copy.deepcopy(calls[index+1:])
                if index+1 < len(calls):
                    fresh = self._real_snapshot()
                    pending = calls[index+1:]
                    try:
                        rebuilt = compile_fragment(fresh,pending,self.native._tools['move_pose'].args[1],
                            max_horizon_s=self.limits.max_horizon_s)
                        expected_suffix = [x['command_sha256'] for x in segments[index+1:]]
                        actual_suffix = [x['command_sha256'] for x in rebuilt.metadata['condition_segments']]
                        same_suffix = expected_suffix==actual_suffix
                        row['recompiled_remaining_reference_id'] = rebuilt.plan_id
                        row['remaining_reference_commands_unchanged'] = same_suffix
                    except ValueError as error:
                        same_suffix=False;row['remaining_recompile_error']=str(error)
                    if not match or not same_suffix:
                        evidence.update(prediction_suffix_valid=False,
                            stop_reason='Real native feedback changed reference commands or timing; remaining actions were not executed',
                            next='Use fresh REAL feedback; revise/confirm a newly anchored fragment and query again if useful')
                        break
                elif not match:
                    evidence.update(prediction_suffix_valid=False,
                        stop_reason='Native action finished with different reference controls/timing; no unexecuted action remains')
            return evidence

        record['status']='consumed'
        name='_run_confirmed_fragment_v12'
        previous=self._globals.get(name)
        self._globals[name]=run_fragment
        try:
            result=ForecastToolkit.execute_tool(self,'python',dict(code=name+'()'))
        finally:
            if previous is None:self._globals.pop(name,None)
            else:self._globals[name]=previous
        evidence['actual_client_actions']=int(self.env.get_status()['step'])-anchor
        if result.result.get('exception') or result.result.get('episode_finished'):
            evidence.update(prediction_suffix_valid=False,stop_reason='Native exception/episode end; no automatic continuation')
        result.result['registered_fragment_execution']=evidence
        self._event(type='registered_fragment_execution',**evidence)
        return result
