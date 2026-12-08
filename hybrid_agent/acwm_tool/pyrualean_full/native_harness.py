"""Score-only harness using the pinned upstream motion feedback laws."""
import hashlib,json,random,time
from pathlib import Path
from pyrualean.arms import ArmResult
from pyrualean_acwm.planning import Snapshot,CAMS,plain
from .toolkit import HorizonToolkit,ReviewBackend,tool_specs
from .context import ContextToolkit
from .native_semantics import forecast_plan,NativeContinuation,keep_commands,CONTRACT
from .adaptive_foresight import evidence,panels
from .selection import resolve_scores,TIE_RULE

NOTES="""
Task-motion interface for this experiment:
- Keep using python and the documented robo perception/state/image API. Its variables persist. Use locate, segment and back_project to measure and calculate corrections when useful.
- Arm motion uses preview_candidates, then score_candidates in a LATER model response. These are function TOOLS, not Python functions. robo.set_gripper and robo.home remain native Python operations; direct robo.move_to is disabled.
- Propose exactly three feasible, meaningfully different candidate sequences for ONE subgoal. Steps are move (arm,xyz,optional pitch/yaw/roll/path), grip (arm,command open/close), wait (steps). Coordinates/angles follow the native API.
- Preserve a default and alternatives for contact point, orientation, approach or distance. Include the contact/push or grasp/lift consequence, not just approach. Lower beside an object with clearance for the complete gripper, then push laterally. Partial occlusion can make locate underestimate dimensions.
- The harness compiles the COMPLETE candidate at original native joint speed, with no extra interpolation or global speed cap. Preview metadata reports its full duration and any final padding. Each displayed timeline has eight keyframes; full videos are retained. Read the full head, wrists and workspace crop.
- Deterministic body waypoints are distinguished from conditional feedback tails. Forecasts assume maximum native settling (up to 8) and gripper duration (up to 10). Real execution uses native feedback and can stop those tails earlier. Later predicted contact times are hypotheses. Synthetic futures are not real observations; current-real-only panels contain no future evidence.
- score_candidates accepts ONLY bundle_id and three assessments (candidate_id,score,evidence), one per A/B/C. Ground scores in visible OBJECT outcomes, uncertainty and risk. Equal scores are allowed. Do not provide a selected ID. The harness deterministically takes the highest score; exact ties use A then B then C. The mapping is neutral and shuffled.
- A selected COMPLETE candidate executes continuously through all its primitives, with original native joint/gripper/settling feedback. There is no continue_selected call and no policy approval at a 32-control or operation boundary. Return occurs on completion, an explicit native failure, or environment termination. Express an observation-then-new-decision boundary by ending the candidate there; do not include unknown future decisions inside it.
- Predictions cover the complete proposed intent, under the stated feedback assumptions. Early feedback stops or changed real-state planning invalidate the old timeline; the executor records this and continues native feedback internally without generating unseen replacement movies. The NEXT policy decision starts from the latest real cameras and fresh candidates. Padding is never executed.
- Visual memory preserves all text and tool history, initial real task references, the two most recent real execution checkpoints, the latest on-demand real evidence batch and unresolved real error evidence. Only the current scoring round's A/B/C review images remain valid; old prediction images are retired. Raw history and media remain archived.
- native_control_status.step is the actual CLIENT action count; State.step is only an observation index. Manage the task's native action limit and 100 Python-call / 5400-second policy budget, leaving room for correction, checking and return-home. Measured EE tracking errors are diagnostics, not a speed restriction.
- A candidate ending is not task completion. Verify the real object goal, correct residual error, and include the task's required return-home. finish requests completion; only the native environment gives the final verdict after termination. Do not declare success from a predicted image.
"""

class NativeHorizonToolkit(HorizonToolkit):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        # Verify serialization against actual SDK types before any paid call.
        # This records real observations only, issuing no controls or previews.
        d=self.out/'native_input_qualification';d.mkdir(exist_ok=False)
        self._save_snapshot(Snapshot.capture(self.env,self._grips()),d,'SDK input serialization qualification; not a policy decision')

    def _grips(self):
        return keep_commands(self.env.get_obs()['state'],getattr(self.native._primitives,'_grip_commands',{}))

    def get_tools_spec(self):
        specs=ContextToolkit.get_tools_spec(self)+[x for x in tool_specs() if x['name']!='continue_selected']
        for item in specs:
            if item['name']=='score_candidates':
                item['description']='Score all A/B/C image evidence. Harness takes deterministic argmax with A>B>C ties and continuously executes the complete selected candidate using native feedback.'
        return specs

    def execute_tool(self,name,args):
        before=int(self.env.get_status()['step'])
        if name=='continue_selected':
            return ArmResult(dict(error='continue_selected is retired; propose and score a new complete candidate from current real observations. No action issued.'))
        result=super().execute_tool(name,args)
        after=int(self.env.get_status()['step'])
        image_roles=None
        if after!=before and name not in ('preview_candidates','score_candidates'):
            # Native on-demand Python may return only a head crop after home or
            # grip. Capture the complete real checkpoint without another VLM call;
            # preserve requested crops as a separate real-evidence role.
            self.native.state.record(self.env.get_obs(),self.env.get_status())
            result.result['state']=self.robo._summary_dict()
            image_roles=['real_exception' if ('error' in result.result or 'exception' in result.result) else 'real_evidence']*len(result.images)
            for image in [self.robo.artifact(x) for x in type(self.robo).ON_MOTION_IMAGES]:
                sha=hashlib.sha256(image).hexdigest()
                index=next((i for i,x in enumerate(result.images) if hashlib.sha256(x).hexdigest()==sha),None)
                if index is None:result.images.append(image);image_roles.append('real_checkpoint')
                else:image_roles[index]='real_checkpoint'
        if name!='preview_candidates' and after!=before:
            self._retire_review();self.selected=None
        kind='candidate_review' if name=='preview_candidates' and 'error' not in result.result else 'real_checkpoint' if after!=before else 'real_evidence'
        if 'error' in result.result or 'exception' in result.result:kind='real_exception'
        result.result['visual_batch']=dict(kind=kind,client_step=after,bundle_id=result.result.get('bundle_id'),
            hashes=[hashlib.sha256(x).hexdigest() for x in result.images],image_roles=image_roles or [kind]*len(result.images))
        result.result['native_control_status']=dict(self.env.get_status())
        return result

    def _retire_review(self):
        self.current_review_hashes=set();self.active_review_summary=None;self.review_policy()

    def _save_snapshot(self,snapshot,d,subgoal):
        from PIL import Image
        for c in CAMS:Image.fromarray(snapshot.images[c]).save(d/(c+'_real.png'))
        (d/'snapshot.json').write_text(json.dumps(dict(fingerprint=snapshot.fingerprint,state=snapshot.state,
            status=snapshot.status,grips=snapshot.grips,instruction=snapshot.instruction,subgoal=subgoal,native_home=plain(self.home)),indent=2)+'\n')

    def _render(self,snapshot,plans,mapping,bundle_id,d,subgoal,requires_score):
        images=[];descriptions=[];synthetic=self.condition=='adaptive'
        for label,index in mapping.items():
            plan=plans[index];plan.save(d/f'plan_{index}')
            part=d/f'preview_{index}';part.mkdir()
            # A failed ACWM request remains an engineering failure, never silently becomes a no-ACWM observation.
            frames,records=evidence(snapshot,plan,part,synthetic)
            images+=panels(frames,label,bundle_id,d,plan,synthetic=synthetic)
            descriptions.append(dict(candidate_id=label,steps=plan.spec['steps'],deterministic_controls=plan.deterministic_body_controls,
                forecast_meaningful_controls=plan.meaningful_controls,padded_controls=len(plan.ee20),
                prediction_seconds=len(plan.ee20)/25,feedback_assumptions=plan.feedback_assumptions))
        hashes=[hashlib.sha256(b).hexdigest() for b in images]
        self.preview_images.update(hashes);self.current_review_hashes=set(hashes)
        summary=dict(bundle_id=bundle_id,requires_score=requires_score,subgoal=subgoal,candidates=descriptions,
            evidence_kind='synthetic' if synthetic else 'current_real_only',anchor_client_step=int(snapshot.status['step']),
            GT_reanchor='all three current real cameras at this client step; autoregression only within this forecast',contract=CONTRACT)
        self.active_review_summary=summary;self.review_policy()
        (d/'bundle.json').write_text(json.dumps(dict(**summary,mapping=mapping,image_hashes=hashes,
            snapshot_hash=snapshot.fingerprint,plan_ids=[p.plan_id for p in plans]),indent=2)+'\n')
        self._event(dict(type='preview' if requires_score else 'continuation_preview',**summary,image_hashes=hashes))
        return images,hashes,summary

    def _preview_candidates(self,args):
        if set(args)!={'subgoal','candidates'} or len(args['candidates'])!=3:raise ValueError('Exactly three candidates and one subgoal required')
        snapshot=Snapshot.capture(self.env,self._grips());plans=[];errors=[]
        for i,spec in enumerate(args['candidates']):
            try:
                plan=forecast_plan(snapshot,spec,self.home)
                remaining=int(snapshot.status['step_limit'])-int(snapshot.status['step']) if 'step_limit' in snapshot.status else None
                minimum=plan.deterministic_body_controls+sum(2 for s in spec['steps'] if s['op']=='grip')
                if remaining is not None and minimum>remaining:raise ValueError(f'Complete candidate needs at least {minimum} controls; client has {remaining} remaining. Shorten intent, retain room for correction/home.')
                plans.append(plan)
            except (ValueError,KeyError,TypeError) as exc:errors.append(dict(candidate_index=i,error=str(exc)))
        if errors:raise ValueError(json.dumps(dict(candidate_errors=errors,no_movement_occurred=True)))
        if len({p.joint_targets.tobytes() for p in plans})!=3:raise ValueError('Candidates prescribe identical controls')
        self.preview_index+=1;bid=hashlib.sha256((snapshot.fingerprint+str(self.preview_index)).encode()).hexdigest()
        d=self.out/'decisions'/f'{self.preview_index:03d}_{bid[:10]}';d.mkdir(parents=True)
        self._save_snapshot(snapshot,d,args['subgoal']);order=list(range(3));random.Random(bid).shuffle(order)
        mapping={label:order[i] for i,label in enumerate('ABC')}
        images,hashes,summary=self._render(snapshot,plans,mapping,bid,d,args['subgoal'],True)
        bundle=dict(id=bid,snapshot=snapshot,plans=plans,mapping=mapping,directory=d,images=hashes,subgoal=args['subgoal'])
        self.bundles[bid]=bundle;self.selected=None
        return ArmResult(dict(**summary,instruction='Assess all A/B/C using returned image content. Report scores/evidence; harness chooses.',state=self.robo._summary_dict()),images)

    def _verify_review_was_sent(self,bundle):
        needed=set(bundle['images'])
        for path in (self.out/'requests').glob('request_*.json'):
            req=json.loads(path.read_text())
            if req.get('kind')!='generation' or not needed.issubset({x['sha256'] for x in req.get('images',[])}):continue
            response=path.with_name(path.name.replace('request_','response_'))
            if not response.exists():continue
            value=json.loads(response.read_text())
            if value.get('status')!=200:continue
            for choice in value.get('compatible_response',{}).get('choices',[]):
                for call in choice.get('message',{}).get('tool_calls',[]):
                    fn=call.get('function',{})
                    try:args=json.loads(fn.get('arguments','{}'))
                    except ValueError:continue
                    if fn.get('name')=='score_candidates' and args.get('bundle_id')==bundle['id']:return
        raise RuntimeError('Review images have not yet been sent to the model in a successful scoring generation')

    def _score_candidates(self,args):
        if set(args)!={'bundle_id','assessments'}:raise ValueError('Only bundle_id and assessments are accepted')
        choice=resolve_scores(args['assessments']);bundle=self.bundles[args['bundle_id']]
        if not self.active_review_summary or not self.active_review_summary['requires_score'] or self.active_review_summary['bundle_id']!=bundle['id']:
            raise ValueError('Retired review; obtain a current candidate review')
        self._verify_review_was_sent(bundle)
        if Snapshot.capture(self.env,self._grips()).fingerprint!=bundle['snapshot'].fingerprint:raise ValueError('Stale review; obtain fresh previews')
        label=choice['candidate_id'];index=bundle['mapping'][label];plan=bundle['plans'][index]
        controller=NativeContinuation(bundle['snapshot'],plan.spec,self.home)
        assert controller.forecast.plan_id==plan.plan_id
        selection=dict(type='selection',schema='score_only_complete_candidate_v2',bundle_id=bundle['id'],candidate_index=index,plan_id=plan.plan_id,
            review_images_sent=True,review_image_hashes=bundle['images'],selected_is_max_score=True,**choice)
        (bundle['directory']/'selection.json').write_text(json.dumps(selection,indent=2)+'\n');self._event(selection)
        self.selected=dict(bundle=bundle,controller=controller,review=bundle,serial=0,selected_label=label)
        result=self._advance();result.result.update(harness_selected_id=label,harness_scores=choice['scores'],tie_rule=TIE_RULE)
        return result

    def _advance(self):
        selected=self.selected;controller=selected['controller'];bundle=selected['bundle'];old=controller.forecast
        self.native._full_active_tool='native_complete_execute_'+self.condition
        self.native._full_forecast=dict(plan_id=old.plan_id,anchor_step=controller.anchor_step,
            ee20=old.ee20,joint14=old.joint_targets)
        retired=False;before=int(self.env.get_status()['step'])
        def retire(reason,operation):
            nonlocal retired
            if not retired:
                retired=True;self.native._full_forecast=None
                self._event(dict(type='forecast_timeline_retired',plan_id=old.plan_id,operation=operation,
                    client_step=int(self.env.get_status()['step']),reason=reason,
                    execution_continues_with_native_feedback=True,replacement_generated=False))
        def lifecycle(kind,item):
            i=item['operation'];boundary=old.boundaries[i]
            if kind=='operation_start':
                self.native._full_operation=item['spec'];op=item['cursor'].operation
                with (bundle['directory']/'operation_compiles.jsonl').open('a') as f:
                    f.write(json.dumps(dict(operation=i,client_step=item['client_step'],state=plain(item['compile_state']),grip_commands=item['grip_commands'],home=plain(self.home)))+'\n')
                if item['client_step']-before!=boundary['start']:retire('feedback changed operation start time',i)
                if not retired and op.spec['op']=='move':
                    import numpy as np
                    active=slice(0,6) if op.arm=='left' else slice(7,13)
                    expected=old.joint_targets[boundary['start']:boundary['body_end'],active]
                    actual=np.asarray(op.body)
                    if expected.shape!=actual.shape or not np.allclose(expected,actual,rtol=0,atol=1e-12):
                        retire('next primitive recompiled from actual state differs from nominal body',i)
            else:
                if item['client_end']-before!=boundary['end']:retire('native feedback changed stopping time',i)
        def record(event,state):
            event['forecast_timeline_valid']=not retired
            event['native_observed_state']=plain(state)
            with (bundle['directory']/'execution.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
        try:report=controller.execute_complete(self.native._primitives,record,lifecycle)
        finally:self.native._full_active_tool=None;self.native._full_forecast=None;self.native._full_operation=None
        after=int(self.env.get_status()['step']);self.native.state.record(self.env.get_obs(),self.env.get_status())
        self._retire_review();self.selected=None
        images=[self.robo.artifact(name) for name in type(self.robo).ON_MOTION_IMAGES]
        result=dict(bundle_id=bundle['id'],retired_prediction_id=old.plan_id,native_actions=after-before,
            attempted_controls=report['issued_controls'],operations=report['operations'],
            candidate_complete=report['candidate_complete'],plan_prefix_complete=report['candidate_complete'],
            stop_reason=report['stop_reason'],policy_decisions_inside_candidate=0,padding_executed=False,
            previous_prediction_retired=True,forecast_timing_changed=retired,
            native_control_status=dict(self.env.get_status()),state=self.robo._summary_dict(),
            subgoal_completion_not_asserted=True,feedback_kind='REAL observations after complete execution unit',
            instruction='Use current real observations to verify the subgoal and propose the next complete candidates as needed. Candidate completion does not assert task success.')
        self._event(dict(type='execution',**result))
        return ArmResult(result,images)
