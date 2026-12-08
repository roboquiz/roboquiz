"""Two-stage visual rehearsal tools inside the native PyRUA code-cell runtime."""
import hashlib,json,random,time,traceback
from pathlib import Path
import numpy as np
from pyrualean.arms import ArmToolkit,ArmResult
from pyrualean.hosts.robodojo_native import NativeBackend
from pyrualean.hosts import robodojo_tools as motion
from pyrualean_acwm.planning import Snapshot,CAMS
from .plans import compile_plan,execute_slice
from .foresight import predict,current_frames,panels
from .config import WINDOWS,EXEC_PREFIX
from .context import ContextToolkit
from .selection import resolve_scores,TIE_RULE


class ReviewBackend(NativeBackend):
    def execute_tool(self,name,input_dict):
        if name=="move_pose":
            raise RuntimeError("This experiment requires preview_candidates then score_candidates for arm motion. Use python for perception, set_gripper and home.")
        return super().execute_tool(name,input_dict)


NOTES="""
Task-motion interface for this experiment:
- Continue using the python tool and the documented robo perception/state/image API. Its variables and task reasoning persist normally.
- Arm moves must use preview_candidates, followed on a LATER model response by score_candidates. Direct robo.move_to is disabled. robo.set_gripper and robo.home remain available for deterministic gripper commands and return-home.
- preview_candidates, score_candidates and continue_selected are function TOOLS, not Python functions or robo methods. Call these tools directly outside python cells.
- Propose exactly three feasible, meaningfully different candidate sequences for ONE current subgoal. Each sequence has steps: move (arm,xyz, optional pitch/yaw/roll/path), grip (arm,command open/close), wait (steps). Use world metres and the normal robot angle conventions.
- Before a push, find a clear side for descent in the current views. When an object is partly occluded, locate dimensions may describe only its visible portion. Obtain a clear view or leave clearance for the full gripper geometry. Lower beside the object before the lateral push; do not lower the tool onto it.
- Preserve a default candidate and include alternatives for contact point, grasp pose/orientation, approach path or motion distance. Grasp candidates should include closing and lifting AFTER the approach, so their predicted consequences can be assessed. Each candidate is compiled to a 96-control future plan at native speed; the condition exposes only its specified horizon.
- Preview images are returned as actual image content after the tool. Read their labels: synthetic futures are hypotheses, real-only panels contain no future evidence. Compare object outcomes, not just robot motion. Use all cameras; full head, wrists and a workspace crop are provided.
- score_candidates accepts ONLY bundle_id and three assessments (candidate_id, score, evidence), one for each displayed A/B/C. Report visible OBJECT consequences, including whether it follows the hand or reaches its target. Equal scores and uncertainty are allowed. Do not submit a selected ID or a choice reason.
- The HARNESS deterministically executes the highest-scored candidate. Exact ties use displayed IDs A, then B, then C. Candidate IDs are neutral and their plan mapping is shuffled. You only assess the images; the harness chooses the action.
- Execution commits at most 32 native actions and stops at the next operation boundary. Read its actual state/images. continue_selected advances the already chosen plan by another such slice, without reusing a stale observation; generate new previews when the real result disagrees or another approach is needed.
- Feedback native_control_status reports the actual task step and limit. The State.step field is a recorded-observation index, not the number of native controls. Budget using native_control_status and executed native_actions.
- If a real slice fails the nominal-EE tracking qualification, its old forecast cannot authorize further continuation. Obtain a fresh preview from the measured state; the shared recovery policy may explicitly use current-real-only evidence until tracking qualifies again.
- A plan prefix ending is not task completion. Keep observing, operating, verifying and recovering until the whole instruction is done. Include required return-home before finish. The benchmark verdict is hidden until the episode ends.
"""


def tool_specs():
    move=dict(type="object",properties=dict(op=dict(type="string",enum=["move"]),arm=dict(type="string",enum=["left","right"]),
        xyz=dict(type="array",items=dict(type="number"),minItems=3,maxItems=3),pitch=dict(type="number"),yaw=dict(type="number"),
        roll=dict(type="number"),path=dict(type="string",enum=["auto","line","joint"])),required=["op","arm","xyz"],additionalProperties=False)
    grip=dict(type="object",properties=dict(op=dict(type="string",enum=["grip"]),arm=dict(type="string",enum=["left","right"]),
        command=dict(type="string",enum=["open","close"])),required=["op","arm","command"],additionalProperties=False)
    wait=dict(type="object",properties=dict(op=dict(type="string",enum=["wait"]),steps=dict(type="integer",minimum=1,maximum=16)),required=["op","steps"],additionalProperties=False)
    candidate=dict(type="object",properties=dict(steps=dict(type="array",items=dict(anyOf=[move,grip,wait]),minItems=1,maxItems=12)),required=["steps"],additionalProperties=False)
    return [dict(name="preview_candidates",description="Compile three alternatives without moving and show their outcome evidence. Then assess all three with score_candidates; the harness chooses.",input_schema=dict(type="object",properties=dict(
        subgoal=dict(type="string"),candidates=dict(type="array",items=candidate,minItems=3,maxItems=3)),required=["subgoal","candidates"],additionalProperties=False)),
        dict(name="score_candidates",description="Report three image-grounded candidate assessments. Harness selects the highest score, breaking exact ties A then B then C, and executes its next bounded slice.",input_schema=dict(type="object",properties=dict(
            bundle_id=dict(type="string"),assessments=dict(type="array",minItems=3,maxItems=3,items=dict(type="object",properties=dict(
                candidate_id=dict(type="string",enum=["A","B","C"]),score=dict(type="number",minimum=0,maximum=5),evidence=dict(type="string")),
                required=["candidate_id","score","evidence"],additionalProperties=False))),required=["bundle_id","assessments"],additionalProperties=False)),
        dict(name="continue_selected",description="Advance the already selected compound plan after checking the latest real feedback; at most 32 actions or next operation boundary.",input_schema=dict(type="object",properties=dict(bundle_id=dict(type="string"),reason=dict(type="string")),required=["bundle_id","reason"],additionalProperties=False))]


class HorizonToolkit(ContextToolkit):
    def __init__(self,*args,native_toolkit,condition,out,**kwargs):
        super().__init__(*args,**kwargs)
        self.native=native_toolkit;self.condition=condition;self.out=Path(out)
        self.env=native_toolkit._primitives.env
        state=self.env.get_obs()["state"]
        self.home={a:state[a+"_arm_joint_state"] for a in ("left","right")}
        self.bundles={};self.preview_index=0;self.selected=None
        self.preview_images=set();self.model_reviewed=set();self.current_review_hashes=set()
        self.events=self.out/"decision_events.jsonl"
        self.proxy_trusted=True
        self.active_review_summary=None

    def get_tools_spec(self):return super().get_tools_spec()+tool_specs()

    def _grips(self):
        # The reset is known-open; subsequent commands are recorded explicitly.
        remembered=getattr(self.native._primitives,"_grip_commands",{})
        return {a:float(remembered.get(a,1.)) for a in ("left","right")}

    def _event(self,data):
        with self.events.open("a") as stream:stream.write(json.dumps(dict(at_unix=time.time(),**data),ensure_ascii=False)+"\n")

    def review_policy(self):
        (self.out/"review_images.json").write_text(json.dumps(dict(all_hashes=sorted(self.preview_images),
            active_hashes=sorted(self.current_review_hashes),review_summary=self.active_review_summary),indent=2)+"\n")

    def execute_tool(self,name,input_dict):
        if name not in ("preview_candidates","score_candidates","continue_selected"):
            return super().execute_tool(name,input_dict)
        started=time.time();before=self.env.get_status().get("step")
        with self._lock:
            try:result=getattr(self,"_"+name)(input_dict)
            except Exception as exc:
                self._event(dict(type="tool_error",tool=name,error=type(exc).__name__+": "+str(exc)))
                result=ArmResult(dict(error=type(exc).__name__+": "+str(exc),state=self.robo._summary_dict()))
            after=self.env.get_status().get("step")
            self.turns.append(dict(index=len(self.turns),tool=name,elapsed_s=time.time()-started,ok="error" not in result.result,
                moved=after!=before,env_steps=after-before if before is not None and after is not None else None,sandbox_flags=[]))
            self.publish_context(result,name)
            return result

    def _preview_candidates(self,args):
        if set(args)!={"subgoal","candidates"} or len(args["candidates"])!=3:raise ValueError("Exactly three candidates and one subgoal required")
        snapshot=Snapshot.capture(self.env,self._grips());plans=[];errors=[]
        for index,spec in enumerate(args["candidates"]):
            try:plans.append(compile_plan(snapshot,spec,self.home))
            except (ValueError,KeyError,TypeError) as exc:errors.append(dict(candidate_index=index,error=str(exc)))
        if errors:raise ValueError(json.dumps(dict(candidate_errors=errors,instruction="Keep feasible candidates; repair only invalid ones using the reachable alternatives. No movement occurred.")))
        from pyrualean_acwm.planning import nominal_ee20,measured_ee20,pose_errors,joint14
        position,rotation=pose_errors(nominal_ee20(joint14(snapshot.state,snapshot.grips)),measured_ee20(snapshot.state,snapshot.grips))
        if max(position)>.001 or max(rotation)>.5:raise RuntimeError("Current SDK/link6 FK frame qualification failed")
        if len({p.joint_targets.tobytes() for p in plans})!=3:raise ValueError("Candidates have identical prescribed control futures")
        self.preview_index+=1;bundle_id=hashlib.sha256((snapshot.fingerprint+str(self.preview_index)).encode()).hexdigest()
        d=self.out/"decisions"/f"{self.preview_index:03d}_{bundle_id[:10]}";d.mkdir(parents=True)
        from PIL import Image
        for c in CAMS:Image.fromarray(snapshot.images[c]).save(d/(c+"_real.png"))
        (d/"snapshot.json").write_text(json.dumps(dict(fingerprint=snapshot.fingerprint,state=snapshot.state,status=snapshot.status,
            grips=snapshot.grips,instruction=snapshot.instruction,subgoal=args["subgoal"]),indent=2)+"\n")
        for i,p in enumerate(plans):p.save(d/f"plan_{i}")
        windows=WINDOWS[self.condition];fallback=None
        try:
            if windows and not self.proxy_trusted:raise RuntimeError("Previous real segment exceeded the nominal-EE proxy qualification bound")
            previews=[predict(snapshot,p,windows,d/f"preview_{i}")[0] for i,p in enumerate(plans)] if windows else [current_frames(snapshot) for p in plans]
        except Exception as exc:
            fallback=type(exc).__name__+": "+str(exc)
            (d/"prediction_failure.json").write_text(json.dumps(dict(error=fallback,all_partial_previews_discarded=True,mode="current_real_only"),indent=2)+"\n")
            previews=[current_frames(snapshot) for p in plans]
        order=list(range(3));random.Random(bundle_id).shuffle(order)
        labels=["A","B","C"];mapping={label:order[i] for i,label in enumerate(labels)}
        images=[];descriptions=[]
        for label in labels:
            index=mapping[label]
            images+=panels(previews[index],label,bundle_id,d,synthetic=bool(windows and not fallback))
            descriptions.append(dict(candidate_id=label,steps=plans[index].spec["steps"],active_actions=plans[index].active_steps))
        hashes=[hashlib.sha256(b).hexdigest() for b in images]
        self.preview_images.update(hashes);self.current_review_hashes=set(hashes)
        self.active_review_summary=dict(bundle_id=bundle_id,subgoal=args["subgoal"],candidates=descriptions,
            evidence_kind="synthetic" if windows and not fallback else "current_real_only",prediction_seconds=windows*1.28 if windows and not fallback else None)
        self.review_policy()
        bundle=dict(id=bundle_id,snapshot=snapshot,plans=plans,mapping=mapping,directory=d,images=hashes,subgoal=args["subgoal"],fallback=fallback)
        self.bundles[bundle_id]=bundle;self.selected=None
        serial=dict(bundle_id=bundle_id,snapshot_hash=snapshot.fingerprint,condition=self.condition,windows=windows,
            effective_mode="synthetic" if windows and not fallback else "current_real_only",mapping=mapping,image_hashes=hashes,
            plan_ids=[p.plan_id for p in plans],subgoal=args["subgoal"])
        (d/"bundle.json").write_text(json.dumps(serial,indent=2)+"\n");self._event(dict(type="preview",**serial))
        return ArmResult(dict(bundle_id=bundle_id,subgoal=args["subgoal"],candidates=descriptions,
            evidence_kind=serial["effective_mode"],prediction_seconds=windows*1.28 if windows and not fallback else None,
            images_order=[f"candidate {x}: head timeline, wrists timeline, workspace crop" for x in labels],
            instruction="Read returned IMAGE CONTENT, compare visible object consequences, then score_candidates with an assessment (ID, score, evidence) for each of A,B,C. The harness performs deterministic argmax; do not select a candidate yourself.",
            state=self.robo._summary_dict()),images)

    def _verify_review_was_sent(self,bundle):
        # Audit the literal outgoing request, not just a returned file path.
        requests=list((self.out/"requests").glob("request_*.json"))
        needed=set(bundle["images"])
        if not any(needed.issubset({i["sha256"] for i in json.loads(p.read_text()).get("images",[])}) for p in requests):
            raise RuntimeError("Review images have not yet been sent to the model in a later request")

    def _score_candidates(self,args):
        if set(args)!={"bundle_id","assessments"}:raise ValueError("Submit bundle_id and assessments only; the harness selects the action")
        assessment=resolve_scores(args["assessments"])
        bundle=self.bundles[args["bundle_id"]];self._verify_review_was_sent(bundle)
        if Snapshot.capture(self.env,self._grips()).fingerprint!=bundle["snapshot"].fingerprint:raise RuntimeError("Stale review: obtain fresh previews before scoring")
        label=assessment["candidate_id"];index=bundle["mapping"][label];plan=bundle["plans"][index]
        selection=dict(type="selection",schema="score_only_argmax_v2",bundle_id=bundle["id"],candidate_index=index,
            plan_id=plan.plan_id,all_equal=len(set(assessment["scores"]))==1,selected_is_max_score=True,
            review_images_sent=True,review_image_hashes=bundle["images"],**assessment)
        (bundle["directory"]/"selection.json").write_text(json.dumps(selection,indent=2)+"\n");self._event(selection)
        self.selected=dict(bundle=bundle,plan=plan,cursor=0,current_hash=bundle["snapshot"].fingerprint)
        result=self._advance();result.result.update(harness_selected_id=label,harness_scores=assessment["scores"],tie_rule=TIE_RULE)
        return result

    def _continue_selected(self,args):
        if set(args)!={"bundle_id","reason"} or not self.selected or self.selected["bundle"]["id"]!=args["bundle_id"]:
            raise ValueError("No matching selected continuation")
        if not self.proxy_trusted:
            raise RuntimeError("Measured tracking exceeded the nominal-EE qualification bound. This forecast is stale for continuation: obtain a fresh preview anchored to the current real state before moving again.")
        return self._advance()

    def _advance(self):
        selected=self.selected;bundle=selected["bundle"];plan=selected["plan"]
        if Snapshot.capture(self.env,self._grips()).fingerprint!=selected["current_hash"]:
            raise RuntimeError("Actual observation changed outside this selected trajectory; replan")
        def record(i,obs,event):
            with (bundle["directory"]/"execution.jsonl").open("a") as stream:stream.write(json.dumps(event)+"\n")
        self.native._full_active_tool="review_execute_"+self.condition
        try:trace,grips=execute_slice(self.env,plan,selected["cursor"],max_steps=EXEC_PREFIX,record=record)
        finally:self.native._full_active_tool=None
        advanced=sum(bool(e.get('post_observation_available')) for e in trace)
        selected["cursor"]+=advanced
        for arm,command in (grips or {}).items():motion._remember(self.native._primitives,arm,command)
        self.native.state.record(self.env.get_obs(),self.env.get_status());state=self.robo.state()
        selected["current_hash"]=Snapshot.capture(self.env,self._grips()).fingerprint
        self.current_review_hashes=set();self.active_review_summary=None;self.review_policy()
        images=[self.robo.artifact(name) for name in type(self.robo).ON_MOTION_IMAGES]
        completed=sum(b<=selected["cursor"] for b in plan.boundaries)
        result=dict(bundle_id=bundle["id"],plan_id=plan.plan_id,subgoal=bundle["subgoal"],native_actions=advanced,
            attempted_controls=len(trace),native_control_status=dict(self.env.get_status()),cursor=selected["cursor"],
            plan_prefix_complete=selected["cursor"]>=plan.active_steps,subgoal_completion_not_asserted=True,
            completed_operations=completed,next_operation=plan.spec["steps"][completed] if completed<len(plan.spec["steps"]) else None,
            state=self.robo._summary_dict(),feedback_kind="REAL executed observations",images="current real head/left wrist/right wrist")
        known=[e for e in trace if e.get("post_observation_available")]
        if known:result.update(max_position_tracking_error_m=max(max(e["position_error_m"]) for e in known),
            max_rotation_tracking_error_deg=max(max(e["rotation_error_deg"]) for e in known),
            nominal_EE_proxy_qualified=all(e["tracking_proxy_within_5mm_half_degree"] for e in known))
        if known:
            self.proxy_trusted=result["nominal_EE_proxy_qualified"]
            result["continuation_requires_real_reanchor"]=not self.proxy_trusted
        self._event(dict(type="execution",**result))
        return ArmResult(result,images)
