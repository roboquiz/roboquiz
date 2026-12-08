"""VLM-gated ACWM tool, independent of the resident prediction model."""
import hashlib,json,time
from pathlib import Path
from pyrualean.arms import ArmResult
from pyrualean_acwm.planning import Snapshot,CAMS
from .native_harness import NativeHorizonToolkit,NOTES as NATIVE_NOTES
from .adaptive_foresight import panels
from .acwm_api import ACWMClient,RealHistory

NOTES=NATIVE_NOTES+"""
OPTIONAL FORESIGHT MODE (overrides any expectation of automatic prediction):
- preview_candidates ONLY compiles three complete alternatives and shows CURRENT REAL images. It does NOT invoke ACWM and does not execute motion.
- Decide whether this subgoal warrants predicting consequences. Use predict_candidates(bundle_id,reason) for uncertain grasp/lift, contact, placement, moving-object timing or irreversible outcomes when seeing a hypothetical future may change your ranking. Routine clear-space motion may not need it. You decide; there is no mandatory prediction frequency or privileged scene rule.
- predict_candidates is an OPTIONAL function tool. It predicts ALL THREE complete candidates from real causal RGB/EE history, returns synthetic future panels, and performs zero actions. Call it before score_candidates when useful; skip it otherwise.
- score_candidates additionally requires prediction_decision={use_acwm:boolean,reason:string}. true means you actually obtained predictions for this bundle; false records why you chose current-real-only scoring. It still accepts only scores/evidence for choosing actions: the harness takes argmax with A>B>C ties.
- Score in a LATER response after receiving the current review images. Prediction requests can fail; an explicit failure is not a prediction, and partial movies are never scored. You may explicitly proceed without prediction and explain the failed/unavailable tool, or obtain a new feasible bundle. Do not repeatedly request the same failed bundle.
- Predictions are fallible hypotheses, never proof of a registered grasp, contact, button transition or task success. Prefer current REAL evidence when they disagree. Following actual execution, verify the object result; correct it with fresh candidates if needed.
- Tool choice remains open after both compilation and prediction: you may inspect more real evidence or compile a new bundle if all predicted alternatives are poor. Score only when ready to commit; a retired bundle cannot execute.
- End a candidate at the point where new real feedback is needed. There is no VLM or world-model reselection inside a committed candidate. Forecast timing assumes maximum feedback tails and can differ from actual execution.
"""

class OptionalForesightToolkit(NativeHorizonToolkit):
    def __init__(self,*args,acwm_config,**kwargs):
        super().__init__(*args,**kwargs)
        self.acwm_config=acwm_config;self.real_history=RealHistory(self.env)

    def get_tools_spec(self):
        specs=super().get_tools_spec()
        for item in specs:
            if item['name']=='preview_candidates':item['description']='Compile three alternatives and show current REAL images; no world-model call or movement. Optionally request predict_candidates, then score.'
            if item['name']=='score_candidates':
                p=item['input_schema'];p['properties']['prediction_decision']=dict(type='object',properties=dict(use_acwm=dict(type='boolean'),reason=dict(type='string',minLength=1)),required=['use_acwm','reason'],additionalProperties=False)
                p['required'].append('prediction_decision')
        specs.append(dict(name='predict_candidates',description='OPTIONAL: obtain ACWM future images for all three already compiled candidates. Use when uncertain object consequences could affect ranking. Zero simulator actions; later score_candidates uses the returned images.',
            input_schema=dict(type='object',properties=dict(bundle_id=dict(type='string'),reason=dict(type='string',minLength=1)),required=['bundle_id','reason'],additionalProperties=False)))
        return specs

    def _preview_candidates(self,args):
        result=super()._preview_candidates(args);b=self.bundles[result.result['bundle_id']]
        b['foresight_status']='not_requested';b['prediction_attempts']=0
        self.active_review_summary=dict(self.active_review_summary,optional_foresight_mode=True,optional_foresight_pending=True)
        self.review_policy()
        serial=json.loads((b['directory']/'bundle.json').read_text());serial.update(optional_foresight_mode=True,optional_foresight_pending=True)
        (b['directory']/'bundle.json').write_text(json.dumps(serial,indent=2)+'\n')
        (b['directory']/'compiled_bundle.json').write_bytes((b['directory']/'bundle.json').read_bytes())
        result.result.update(foresight_status='not_requested',ACWM_called=False,
            instruction='Decide whether uncertain consequences warrant optional predict_candidates. Otherwise score with prediction_decision.use_acwm=false and explain why. Real-only panels contain no future.')
        return result

    def execute_tool(self,name,args):
        if name!='predict_candidates':return super().execute_tool(name,args)
        started=time.time();before=int(self.env.get_status()['step'])
        with self._lock:
            try:result=self._predict_candidates(args)
            except Exception as exc:
                self._event(dict(type='tool_error',tool=name,error=type(exc).__name__+': '+str(exc)))
                result=ArmResult(dict(error=type(exc).__name__+': '+str(exc),no_actions_issued=True,state=self.robo._summary_dict()))
            after=int(self.env.get_status()['step'])
            if before!=after:raise RuntimeError('Prediction tool unexpectedly moved simulator')
            kind='real_exception' if 'error' in result.result else 'candidate_review'
            result.result['visual_batch']=dict(kind=kind,client_step=after,bundle_id=result.result.get('bundle_id'),hashes=[hashlib.sha256(x).hexdigest() for x in result.images],image_roles=[kind]*len(result.images))
            result.result['native_control_status']=dict(self.env.get_status())
            self.turns.append(dict(index=len(self.turns),tool=name,elapsed_s=time.time()-started,ok='error' not in result.result,moved=False,env_steps=0,sandbox_flags=[]))
            self.publish_context(result,name);return result

    def _predict_candidates(self,args):
        if set(args)!={'bundle_id','reason'} or not isinstance(args['reason'],str) or not args['reason'].strip():raise ValueError('bundle_id and nonempty reason required')
        b=self.bundles[args['bundle_id']]
        if not self.active_review_summary or self.active_review_summary['bundle_id']!=b['id']:raise ValueError('Retired bundle; compile fresh candidates')
        if Snapshot.capture(self.env,self._grips()).fingerprint!=b['snapshot'].fingerprint:raise ValueError('Stale bundle; recompile from current real observations')
        if b['prediction_attempts']:raise ValueError('One prediction attempt per bundle; partial/failing requests are not retried silently')
        b['prediction_attempts']+=1;d=b['directory']/'foresight_01';d.mkdir()
        request=dict(bundle_id=b['id'],reason=args['reason'],anchor_client_step=int(b['snapshot'].status['step']),status='requested')
        (d/'request.json').write_text(json.dumps(request,indent=2)+'\n');self._event(dict(type='foresight_request',**request))
        try:
            client=ACWMClient(self.acwm_config);images=[];model_ids=set();records=[]
            import imageio.v2 as iio
            for label,index in b['mapping'].items():
                plan=b['plans'][index];part=d/f'preview_{index}'
                frames,meta=client.predict(b['snapshot'],plan,self.real_history,part)
                model_ids.update(x['model_id'] for x in meta);records+=meta
                for c in CAMS:iio.mimwrite(part/(c+'_prediction.mp4'),frames[c],fps=6.25,macro_block_size=None)
                images+=panels(frames,label,b['id'],d,plan,synthetic=True)
            if len(model_ids)!=1:raise ValueError('Model identity changed within bundle')
        except Exception as exc:
            b['foresight_status']='failed'
            failure=dict(error=type(exc).__name__+': '+str(exc),partial_predictions_discarded=True,kept_evidence='current_real_only',no_actions_issued=True)
            (d/'failure.json').write_text(json.dumps(failure,indent=2)+'\n');self._event(dict(type='foresight_failure',bundle_id=b['id'],**failure))
            raise RuntimeError('ACWM failed; current-real-only review remains. Explicitly skip with reason or compile a fresh bundle. '+str(exc)) from exc
        hashes=[hashlib.sha256(x).hexdigest() for x in images]
        b.update(images=hashes,foresight_status='predicted',model_id=next(iter(model_ids)))
        self.preview_images.update(hashes);self.current_review_hashes=set(hashes)
        summary=dict(self.active_review_summary,evidence_kind='synthetic',foresight_status='predicted',optional_foresight_pending=False,ACWM_called=True,model_id=b['model_id'],prediction_reason=args['reason'])
        self.active_review_summary=summary;self.review_policy()
        serial=dict(**summary,mapping=b['mapping'],image_hashes=hashes,snapshot_hash=b['snapshot'].fingerprint,plan_ids=[p.plan_id for p in b['plans']],service_windows=len(records))
        (d/'bundle.json').write_text(json.dumps(serial,indent=2)+'\n');(b['directory']/'bundle.json').write_text(json.dumps(serial,indent=2)+'\n')
        self._event(dict(type='optional_prediction_review',**serial))
        return ArmResult(dict(**summary,no_actions_issued=True,instruction='Read returned synthetic images and compare with real anchor. In a later response score all candidates with prediction_decision.use_acwm=true; the harness selects.'),images)

    def _score_candidates(self,args):
        if set(args)!={'bundle_id','assessments','prediction_decision'}:raise ValueError('Scores and explicit prediction_decision required')
        decision=args['prediction_decision'];b=self.bundles[args['bundle_id']]
        if not isinstance(decision,dict) or set(decision)!={'use_acwm','reason'} or type(decision['use_acwm']) is not bool or not isinstance(decision['reason'],str) or not decision['reason'].strip():raise ValueError('Invalid prediction decision')
        if decision['use_acwm']!=(b['foresight_status']=='predicted'):raise ValueError('Prediction decision does not match evidence actually obtained')
        audit=dict(bundle_id=b['id'],foresight_status=b['foresight_status'],model_id=b.get('model_id'),**decision)
        # This log records intent; successful execution remains selection.json/execution.jsonl.
        (b['directory']/'foresight_decision.json').write_text(json.dumps(audit,indent=2)+'\n')
        result=super()._score_candidates({k:args[k] for k in ('bundle_id','assessments')})
        self._event(dict(type='foresight_decision',**audit));result.result['foresight_decision']=audit
        return result
