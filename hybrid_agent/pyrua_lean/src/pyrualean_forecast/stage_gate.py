"""v10 model-selected, registered-route review gating; not pure optional C.

Ordinary Python is still native after a required brief stage declaration.
The declaration is not a semantic Python verifier; direct native motion outside
the registered route is audited, not claimed covered by prediction gating.
The real-only control uses the same registration and next-decision protocol.
"""
from __future__ import annotations

import base64
import copy
import hashlib
from io import BytesIO
import time

from PIL import Image
from pyrualean.arms import ArmResult, ArmToolkit
from .adaptive_duration import AdaptiveRegisteredPlanToolkit, adaptive_spec
from .contracts import CAMS, digest

VERSION='self_marked_registered_review_gate_v10'
PHYSICAL={'grasp_follow','carry','release','push_rotate','articulated_motion','passive_evolution','other_physical'}
NONPHYSICAL={'localization','computation','reading','observation'}


def selection_schema():
    return dict(type='object',properties=dict(
        key_physical_node=dict(type='boolean'),prediction_applicable=dict(type='boolean'),
        request_prediction=dict(type='boolean'),
        effect_kind=dict(type='string',enum=sorted(PHYSICAL|NONPHYSICAL)),
        observable_check=dict(type='string',maxLength=400),
        selection_basis=dict(type='string',minLength=1,maxLength=400),
        execute_until=dict(type='string',minLength=1,maxLength=240,
            description='End of THIS executable segment, using real feedback. submit_stage itself never executes.'),
        stop_before=dict(type='string',maxLength=240,
            description='Next still-unexecuted action to consider AFTER fresh real feedback; empty if none. Not part of the current forecast or queued execution.')),
        required=['key_physical_node','prediction_applicable','request_prediction','effect_kind','observable_check','selection_basis','execute_until','stop_before'],
        additionalProperties=False)


def normalize_selection(value):
    fields=set(selection_schema()['required'])
    if not isinstance(value,dict) or set(value)!=fields:raise ValueError('Supply the structured stage_selection fields; code comments do not count')
    for key in ['key_physical_node','prediction_applicable','request_prediction']:
        if type(value[key]) is not bool:raise ValueError(key+' must be a boolean')
    if value['effect_kind'] not in PHYSICAL|NONPHYSICAL:raise ValueError('Unknown physical/nonphysical effect kind')
    for key in ['observable_check','selection_basis','execute_until','stop_before']:
        if not isinstance(value[key],str) or len(value[key])>(240 if key in ('execute_until','stop_before') else 400):raise ValueError('Use brief checks, choices and execution boundaries, not detailed private reasoning')
    if not value['selection_basis'].strip():raise ValueError('Brief selection_basis is required even when declining prediction')
    if not value['execute_until'].strip():raise ValueError('Declare where THIS executable segment ends; future pending actions are separate')
    if value['request_prediction'] and (not value['prediction_applicable'] or value['effect_kind'] not in PHYSICAL or not value['observable_check'].strip()):
        raise ValueError('Prediction needs an applicable physical effect and visible check; task importance alone, localization, computation and reading do not qualify')
    return copy.deepcopy(value)


class SelectedStageToolkit(AdaptiveRegisteredPlanToolkit):
    review_producing_tools={'submit_stage'}
    review_gate_profile=VERSION

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self._current_stage_id=None
        self._last_model_request_index=0
        self._stage_submissions=0
        self.max_stage_submissions=256
        self._stage_tool_attempts=0
        self.max_stage_tool_attempts=512
        self._python_declaration_error=None

    def get_tools_spec(self):
        # Both conditions get exactly the same schemas and review opportunity.
        tools=copy.deepcopy(ArmToolkit.get_tools_spec(self))
        python=next(t for t in tools if t['name']=='python')
        python['input_schema']['properties']['stage_selection']=selection_schema()
        python['input_schema']['required']=list(dict.fromkeys(python['input_schema'].get('required',[])+['code','stage_selection']))
        python['description']+=(
            ' REQUIRED: briefly mark the current executable segment in stage_selection, including when no prediction is needed. '
            'Ordinary Python remains native. If request_prediction=true, use submit_stage with a grounded '
            'literal native plan instead of executing this code. Missing/invalid declarations refuse ALL code '
            'and consume one normal Python attempt. Comments do not count. execute_until declares this '
            'segment end; stop_before names a future unexecuted action, not part of this segment. '
            'A safe prefix may choose false, end before a lift/release/push, and use fresh real feedback '
            'to ground a later submit_stage. No automatic splitting, continuation or semantic risk check.')
        action_schema=copy.deepcopy(adaptive_spec(self.limits)['input_schema']['properties']['action_plan'])
        action_schema['maxItems']=2
        action_schema['items']['properties']['method']['enum']=['move_to','set_gripper','hold_last_target']
        props=adaptive_spec(self.limits)['input_schema']['properties']
        submit=dict(name='submit_stage',description=(
            'Register one grounded, UNEXECUTED native move_to or set_gripper, optionally followed by an '
            'explicit forecast-only hold_last_target. Declare whether this is a key physical node, whether '
            'prediction applies, whether you choose it, and the visible result to inspect. '
            'Only your request_prediction=true selection triggers ACWM when the backend is enabled. '
            'Some experimental conditions supply real-only control review; that is explicitly NOT a forecast. '
            'This tool NEVER executes and always returns a review opportunity. Read the real/synthetic labels '
            'in the NEXT request, then explicitly keep/execute, revise or abandon. '
            'No Python/finish/execute_plan in the same reply; nothing is queued. '
            'Routine clear actions may use native Python with request_prediction=false. '
            'Default preview covers the full known declared condition; 5.12s is a reference, not a minimum/cutoff. '
            'Use preview_mode=partial for a deliberate short preview; actual model bound remains7.68s. '
            'No future-feedback branches, arbitrary Python compilation or implicit holds. '
            'Only the current registered stage can execute. New submissions retire older authorization. '
            'execute_until describes the registered native action end; stop_before remains unexecuted. '
            'There are at most256 valid submissions and512 submit/decision attempts per episode, including refusals. '
            'Forecast failure is recoverable: correct the plan, observe reality, or explicitly make a new '
            'no-prediction choice; failed prediction never automatically executes the old plan.'),
            input_schema=dict(type='object',properties=dict(action_plan=action_schema,
                stage_selection=selection_schema(),horizon_s=copy.deepcopy(props['horizon_s']),
                preview_mode=copy.deepcopy(props['preview_mode']),
                parent_plan_id=dict(type='string',description='Optional lineage only; an old forecast never authorizes a modified plan')),
                required=['action_plan','stage_selection'],additionalProperties=False))
        execute=dict(name='execute_plan',description=(
            'The next explicit decision about the CURRENT registered plan. decision=execute requires '
            'its review images in a successful later model request and a brief basis. Selected forecasts '
            'must have at least one valid future frame; a failed forecast or anchor-only image does not pass. '
            'accept_evidence_limits=true acknowledges exactly the returned full/partial/real-only limits. '
            'Execution invokes one original native Python method with real feedback and normal call budget; '
            'forecast-only holds are NOT replayed. revise/abandon issue no real action and retire this plan. '
            'A changed plan needs a new submit_stage, its own selection and its own review.'),
            input_schema=dict(type='object',properties=dict(plan_id=dict(type='string'),
                decision=dict(type='string',enum=['execute','revise','abandon']),
                basis=dict(type='string',minLength=1,maxLength=400),accept_evidence_limits=dict(type='boolean')),
                required=['plan_id','decision','basis'],additionalProperties=False))
        return tools+[submit,execute]

    def _real_images(self,snapshot,plan_id):
        images=[];labels=[]
        for camera in CAMS:
            out=BytesIO();Image.fromarray(snapshot.images[camera]).save(out,format='PNG')
            images.append(out.getvalue());labels.append(f'{camera}_REAL_step{snapshot.status["step"]}_stage{plan_id[:8]}')
        return images,labels

    def _retire_stages(self,reason):
        for record in self._registered_plans.values():
            if record['status']=='registered':
                record['status']='retired'
                self._event(type='selected_stage_retired',plan_id=record['plan_id'],reason=reason)
        self._current_stage_id=None
        if self.active_prediction:
            self._event(type='forecast_retired',prediction=self.active_prediction,reason=reason)
        self.active_prediction=None;self._active_plan=None

    def _submit(self,args):
        if not {'action_plan','stage_selection'}<=set(args) or not set(args)<={'action_plan','stage_selection','horizon_s','preview_mode','parent_plan_id'}:
            raise ValueError('submit_stage requires a literal plan and structured stage_selection')
        choice=normalize_selection(args['stage_selection'])
        if self._stage_submissions>=self.max_stage_submissions:raise ValueError('Registered-stage allowance exhausted; no old action is automatically executed')
        parent=args.get('parent_plan_id')
        if parent is not None and parent not in self._registered_plans:raise ValueError('Unknown parent_plan_id; lineage is not authorization')
        registered=self._register(dict(action_plan=args['action_plan']))
        old_id=registered.result['plan_id'];record=self._registered_plans.pop(old_id)
        self._retire_stages('new stage submission; changed/older plan is not authorized by these images')
        record['bound_content'].update(stage_selection=choice,stage_gate_profile=self.review_gate_profile,parent_plan_id=parent)
        record['content_sha256']=digest(record['bound_content'])
        plan_id=digest(dict(native_registration=old_id,selection=choice,profile=self.review_gate_profile))[:32]
        record.update(plan_id=plan_id,parent_plan_id=parent,review=None)
        self._registered_plans[plan_id]=record;self._current_stage_id=plan_id;self._stage_submissions+=1
        snapshot=self._real_snapshot();real_images,real_labels=self._real_images(snapshot,plan_id)
        forecast=None;error=None
        if choice['request_prediction'] and self.prediction_enabled:
            pred=dict(plan_id=plan_id,reason=choice['observable_check']+'; '+choice['selection_basis'])
            pred.update({k:args[k] for k in ['horizon_s','preview_mode'] if k in args})
            forecast=super().execute_tool('predict_plan',pred)
            if 'error' in forecast.result or not forecast.result.get('valid_future_frame_count',0):
                error=forecast.result.get('error','No valid future sample; anchors/padding are not foresight')
        selected_forecast=choice['request_prediction'] and self.prediction_enabled
        images=list(real_images);labels=list(real_labels)
        if forecast and not error:
            images+=forecast.images;labels+=forecast.result['images']
        record['review']=dict(created_after_model_request=self._last_model_request_index,
            required_image_hashes=[hashlib.sha256(x).hexdigest() for x in images],
            delivery_receipt=None,gate_requirement='valid_forecast_then_review' if selected_forecast else 'real_only_review',
            real_only_control=not self.prediction_enabled,
            valid_future_frame_count=forecast.result.get('valid_future_frame_count',0) if forecast and not error else 0,
            forecast_error=error,forecast_result=copy.deepcopy(forecast.result) if forecast else None)
        value=dict(plan_id=plan_id,parent_plan_id=parent,stage_selection=choice,
            bound_native_call=record['bound_content']['executable_native_call'],
            declared_condition=record['bound_content']['action_plan'],
            declared_condition_horizon_s=registered.result['condition_segments'][-1]['control_end_exclusive']/25,
            anchor_client_step=snapshot.status['step'],no_actions_issued=True,
            review_gate_profile=self.review_gate_profile,review_required=True,
            stage_submissions_remaining=self.max_stage_submissions-self._stage_submissions,
            review_type='forecast_and_real' if selected_forecast and not error else 'real_only_control' if not self.prediction_enabled else 'real_only_no_prediction_selected' if not selected_forecast else 'forecast_failed',
            backend_prediction_enabled=self.prediction_enabled,
            forecast_available=bool(selected_forecast and not error),forecast=forecast.result if forecast else None,
            valid_future_frame_count=record['review']['valid_future_frame_count'],
            old_forecast_authorizes_modified_plan=False,images=labels,
            next='Inspect the actual returned evidence in the next model request; explicitly execute the same plan, revise or abandon. Ordinary direct Python is separately audited, not claimed covered by this gate.')
        value['execution_boundary']=dict(execute_until=choice['execute_until'],stop_before=choice['stop_before'],
            pending_action_not_compiled_or_queued=True,boundary_semantics_chosen_by_model=True)
        if error:value.update(error=error,not_executed=True,recovery='Correct the declared condition or explicitly choose a new no-prediction plan; never automatically execute this old plan.')
        self._event(type='selected_stage_submitted',plan_id=plan_id,selection=choice,review=record['review'],output=value)
        return ArmResult(value,images)

    def acknowledge_visual_request(self,body,request_index):
        super().acknowledge_visual_request(body,request_index)
        self._last_model_request_index=request_index
        hashes=set()
        for message in body.get('messages',[]):
            if not isinstance(message.get('content'),list):continue
            for part in message['content']:
                url=part.get('image_url',{}).get('url','') if part.get('type')=='image_url' else ''
                if url.startswith('data:image/png;base64,'):
                    try:hashes.add(hashlib.sha256(base64.b64decode(url.split(',',1)[1],validate=True)).hexdigest())
                    except ValueError:pass
        for record in self._registered_plans.values():
            review=record.get('review')
            if record['status']!='registered' or not review or review['delivery_receipt']:continue
            if request_index>review['created_after_model_request'] and set(review['required_image_hashes'])<=hashes:
                review['delivery_receipt']=dict(request_index=request_index,image_hashes=review['required_image_hashes'],model_request_accepted=True)
                self._event(type='selected_stage_review_delivered',plan_id=record['plan_id'],receipt=review['delivery_receipt'],
                            note='Pixel delivery is verified, not comprehension or causal improvement')

    def _decide(self,args):
        if not {'plan_id','decision','basis'}<=set(args) or not set(args)<={'plan_id','decision','basis','accept_evidence_limits'}:
            raise ValueError('Explicit plan_id, decision and brief basis are required')
        if not isinstance(args['basis'],str) or not args['basis'].strip() or len(args['basis'])>400:
            raise ValueError('A brief observable decision basis is required, not detailed private reasoning')
        if args['plan_id']!=self._current_stage_id:raise ValueError('Not the current stage; old images do not authorize a changed plan')
        record=self._registered(args['plan_id']);decision=args['decision']
        if decision in ('revise','abandon'):
            self._retire_stages('model explicit '+decision)
            self.active_prediction=None;self._active_plan=None
            self._event(type='selected_stage_decision',plan_id=record['plan_id'],decision=decision,basis=args['basis'],no_actions_issued=True)
            return ArmResult(dict(plan_id=record['plan_id'],decision=decision,no_actions_issued=True,new_registration_required=True))
        if decision!='execute':raise ValueError('Unknown stage decision')
        review=record['review']
        if not review or not review['delivery_receipt']:raise ValueError('Review images have not entered a successful later model request')
        if args.get('accept_evidence_limits') is not True:raise ValueError('Explicitly acknowledge the returned synthetic/partial/real-only evidence limits')
        if review['gate_requirement']=='valid_forecast_then_review' and (review['forecast_error'] or review['valid_future_frame_count']<1):
            raise ValueError('The selected forecast failed or had no valid future pixels; correct/revise the plan, no automatic execution')
        self._event(type='selected_stage_decision',plan_id=record['plan_id'],decision='execute',basis=args['basis'],
            review_receipt=review['delivery_receipt'],gate_requirement=review['gate_requirement'],
            accept_evidence_limits=True,executable_native_call=record['bound_content']['executable_native_call'])
        result=super().execute_tool('execute_plan',dict(plan_id=record['plan_id']))
        result.result['selected_stage_decision']=dict(plan_id=record['plan_id'],decision='execute',basis=args['basis'],
            gate_requirement=review['gate_requirement'],review_receipt=review['delivery_receipt'],
            original_native_execution=True,forecast_only_holds_executed=False)
        return result

    def execute_tool(self,name,input_dict):
        if name=='python':
            selection=None
            try:
                if not isinstance(input_dict,dict) or set(input_dict)!={'code','stage_selection'} or not isinstance(input_dict['code'],str):
                    raise ValueError('python requires code and structured stage_selection, including execute_until and stop_before; comments do not count')
                selection=normalize_selection(input_dict['stage_selection'])
                if selection and selection['request_prediction']:
                    raise ValueError('You selected prediction: submit a supported typed plan via submit_stage before execution; arbitrary Python is not paused/compiled')
            except (ValueError,TypeError) as error:
                self._event(type='selected_stage_python_refused',selection=selection,reason=str(error),no_actions_issued=True)
                self._python_declaration_error=str(error)
                try:
                    return super().execute_tool('python',dict(code=input_dict.get('code','') if isinstance(input_dict,dict) else ''))
                finally:self._python_declaration_error=None
            before=int(self.env.get_status()['step']);ledger=len(self.robo._ledger)
            self._event(type='direct_python_stage_declaration',selection=selection,
                declaration_status='required_valid_no_prediction',
                pending_stage=self._current_stage_id,client_step=before)
            result=super().execute_tool('python',dict(code=input_dict.get('code','')))
            after=int(self.env.get_status()['step'])
            motion=[c.to_dict() for c in self.robo._ledger.records[ledger:] if c.stateful]
            self._event(type='direct_native_path_completed',selection=selection,
                unannotated=selection is None,registered_gate_covered=False,native_motion_calls=motion,
                client_before=before,client_after=after,
                advanced_outside_registered_gate=after>before,pending_stage=self._current_stage_id,
                interpretation='Direct native Python is allowed; this is not evidence of universal selected-node gate coverage')
            if after!=before:self._retire_stages('direct native action changed real anchor; path outside registered gate')
            return result
        if name in ('register_plan','predict_plan','predict_video','extend_prediction'):
            return ArmResult(dict(error='This v10 profile uses submit_stage and explicit execute_plan; legacy prediction/registration entry points are not exposed',not_executed=True))
        if name not in ('submit_stage','execute_plan'):return super().execute_tool(name,input_dict)
        started=time.perf_counter();before=int(self.env.get_status()['step'])
        self._stage_tool_attempts+=1
        try:
            if self._stage_tool_attempts>self.max_stage_tool_attempts:raise ValueError('Stage tool attempt allowance exhausted, including refusals; no action issued')
            if self.finish is not None or self.turn_budget_exhausted:raise ValueError('Episode finished or native Python budget exhausted')
            result=self._submit(input_dict) if name=='submit_stage' else self._decide(input_dict)
        except (ValueError,KeyError,TypeError) as error:
            result=ArmResult(dict(error=f'{type(error).__name__}: {error}',not_executed=True))
        after=int(self.env.get_status()['step'])
        if name=='submit_stage' and after!=before:raise RuntimeError('Stage review unexpectedly advanced reality')
        self._event(type=name,arguments=input_dict,output=result.result,client_before=before,client_after=after,
                    review_gate_profile=self.review_gate_profile,stage_tool_attempt=self._stage_tool_attempts,elapsed_s=time.perf_counter()-started)
        return result

    def _python(self,code):
        if self._python_declaration_error is None:return super()._python(code)
        # Same attempt budget as a native invalid Python cell; retain source but
        # do not parse, rewrite or execute it. ArmToolkit still records the turn,
        # real feedback and actual zero client-action count.
        if not self._budget_left(self._cell_index):
            return ArmResult(dict(error='call budget exhausted: the episode is over, call finish',
                                 cell=self._cell_index,not_executed=True))
        self._cell_index+=1
        (self.workspace/f'cell_{self._cell_index:03d}.py').write_text(code,encoding='utf-8')
        before=self._snapshot()
        return self._feedback(before,dict(cell=self._cell_index,error=self._python_declaration_error,
            not_executed=True,declaration_refused=True,python_attempt_consumed=True))
