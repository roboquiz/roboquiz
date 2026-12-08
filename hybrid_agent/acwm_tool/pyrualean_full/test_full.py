import base64,hashlib,json
from io import BytesIO
from pathlib import Path
import numpy as np
import pytest
from PIL import Image

from pyrualean_acwm.test_planning import Env
from pyrualean_acwm.planning import Snapshot,CAMS
from pyrualean.hosts import robodojo_kinematics as kin
from .plans import compile_plan,execute_slice


def fixture():
    env=Env();env.episode_over=lambda:False
    snapshot=Snapshot.capture(env,dict(left=1.,right=0.))
    xyz=kin.tcp(kin.fk("right",[0]*6))
    spec=dict(steps=[dict(op="move",arm="right",xyz=(xyz+[0,.02,.02]).tolist()),
        dict(op="grip",arm="right",command="close"),
        dict(op="move",arm="right",xyz=(xyz+[0,.02,.05]).tolist())])
    plan=compile_plan(snapshot,spec,{a:[0.]*6 for a in kin.ARMS})
    return env,snapshot,plan


def test_compound_planning_is_pure_keeps_commands_and_defines_shared_horizon_prefixes():
    env,snapshot,plan=fixture()
    assert env.steps==0 and plan.joint_targets.shape==(96,14) and plan.ee20.shape==(96,20)
    assert np.all(plan.joint_targets[:,13]==0)  # measured open does not replace previous close.
    assert not plan.joint_targets.flags.writeable
    plan.verify()
    for n in [1,2,3]:assert plan.ee20[:n*32].shape==(n*32,20)
    assert len(plan.boundaries)==3 and plan.boundaries[-1]==plan.active_steps


def test_compound_execution_stops_for_real_feedback_at_operation_boundary():
    env,snapshot,plan=fixture()
    trace,_=execute_slice(env,plan,0,max_steps=16)
    assert len(trace)==min(16,plan.boundaries[0]) and env.steps==len(trace)
    for i,event in enumerate(trace):
        np.testing.assert_array_equal(event["native_action"],plan.joint_targets[i])
        assert event["actual_dt_s"]==pytest.approx(.04)


def test_compound_hash_detects_semantic_mutation():
    _,_,plan=fixture();plan.spec["steps"][0]["xyz"][0]+=.01
    with pytest.raises(AssertionError,match="changed"):plan.verify()


def test_multwindow_uses_previous_predicted_rgb_and_disjoint_action_windows(tmp_path,monkeypatch):
    from . import foresight
    _,snapshot,plan=fixture();seen=[]
    token=tmp_path/"acwm.token";token.write_text("test-token")
    monkeypatch.setattr(foresight,"JOB",tmp_path)
    class Opener:
        def open(self,request,timeout):
            with np.load(BytesIO(request.data),allow_pickle=False) as archive:
                meta=json.loads(str(archive["metadata"].item()));rgb={c:archive[c].copy() for c in CAMS};actions=archive["actions"].copy()
            w=meta["window_index"];seen.append((rgb,actions))
            if w:
                for c in CAMS:assert np.all(rgb[c]==w*10)
            frames={c:np.repeat(np.full_like(rgb[c],(w+1)*10)[None],9,axis=0) for c in CAMS}
            info=dict(plan_id=meta["plan_id"],base_plan_id=plan.plan_id,snapshot_hash=snapshot.fingerprint,
                action_sha256=hashlib.sha256(actions.tobytes()).hexdigest(),steps=25,seed=w,window_index=w,checkpoint_step=50000,
                input_image_sha256={c:hashlib.sha256(v.tobytes()).hexdigest() for c,v in rgb.items()})
            buf=BytesIO();np.savez_compressed(buf,metadata=json.dumps(info),**frames)
            return BytesIO(buf.getvalue())
    monkeypatch.setattr(foresight.urllib.request,"build_opener",lambda *args:Opener())
    frames,records=foresight.predict(snapshot,plan,3,tmp_path/"prediction")
    assert len(records)==3 and all(len(x)==25 for x in frames.values())
    for i,(_,actions) in enumerate(seen):np.testing.assert_array_equal(actions,plan.ee20[i*32:(i+1)*32])


def test_literal_review_images_must_have_been_sent_before_commit(tmp_path):
    from .toolkit import HorizonToolkit
    obj=object.__new__(HorizonToolkit);obj.out=tmp_path
    (tmp_path/"requests").mkdir();bundle=dict(images=["sha1","sha2"])
    with pytest.raises(RuntimeError,match="not yet been sent"):obj._verify_review_was_sent(bundle)
    (tmp_path/"requests/request_1.json").write_text(json.dumps(dict(images=[dict(sha256="sha1"),dict(sha256="sha2")])))
    obj._verify_review_was_sent(bundle)


def test_score_argmax_and_ties_are_independent_of_submission_order():
    from .selection import resolve_scores,assessment_from_call
    rows=[dict(candidate_id=k,score=v,evidence='visible '+k) for k,v in [('C',4),('B',5),('A',5)]]
    assert resolve_scores(rows)['candidate_id']=='A'
    rows[2]['score']=3
    assert resolve_scores(rows)['candidate_id']=='B'
    call=dict(name='score_candidates',arguments=json.dumps(dict(bundle_id='r',assessments=rows)))
    assert assessment_from_call(call,'r')['candidate_id']=='B'
    rows[0]['score']=float('nan')
    with pytest.raises(ValueError,match='never replaced'):resolve_scores(rows)


def test_score_interface_has_no_model_winner_and_binds_argmax_to_execution(tmp_path):
    from types import SimpleNamespace
    from .toolkit import HorizonToolkit,tool_specs
    from pyrualean.arms import ArmResult
    spec=next(x for x in tool_specs() if x['name']=='score_candidates')
    assert set(spec['input_schema']['properties'])=={'bundle_id','assessments'}
    assert not any(x['name']=='execute_selected' for x in tool_specs())
    env,snapshot,plan=fixture();obj=object.__new__(HorizonToolkit);obj.env=env
    # Highest-scored displayed B deliberately maps to source plan 0.
    bundle=dict(id='review',mapping={'A':2,'B':0,'C':1},plans=[plan,SimpleNamespace(plan_id='wrong1'),SimpleNamespace(plan_id='wrong2')],snapshot=snapshot,directory=tmp_path,images=['image'])
    obj.bundles={'review':bundle};obj._verify_review_was_sent=lambda b:None;obj._grips=lambda:snapshot.grips
    events=[];obj._event=events.append
    def execute():
        trace,_=execute_slice(env,obj.selected['plan'],0,max_steps=32)
        return ArmResult(dict(native_actions=len(trace)))
    obj._advance=execute
    args=dict(bundle_id='review',assessments=[dict(candidate_id=k,score=v,evidence='visible '+k) for k,v in [('C',1),('A',2),('B',5)]])
    result=obj._score_candidates(args)
    assert result.result['harness_selected_id']=='B' and env.steps>0
    assert obj.selected['plan'].plan_id==plan.plan_id
    assert events[0]['harness_selection'] and events[0]['candidate_index']==0
    assert json.loads((tmp_path/'selection.json').read_text())['scores']==[2,5,1]


def test_model_winner_is_rejected_before_movement():
    from .toolkit import HorizonToolkit
    env=Env();obj=object.__new__(HorizonToolkit);obj.env=env
    with pytest.raises(ValueError,match='harness selects'):
        obj._score_candidates(dict(bundle_id='review',assessments=[],candidate_id='B'))
    assert env.steps==0


def test_tracking_failure_cannot_continue_an_old_forecast():
    from .toolkit import HorizonToolkit
    env=Env();obj=object.__new__(HorizonToolkit);obj.env=env
    obj.proxy_trusted=False;obj.selected=dict(bundle=dict(id='review'))
    with pytest.raises(RuntimeError,match='current real state'):
        obj._continue_selected(dict(bundle_id='review',reason='Continue the lift'))
    assert env.steps==0


def test_transport_roundtrips_thinking_metadata_and_prunes_old_images(tmp_path,monkeypatch):
    from . import transport as module
    run=tmp_path/"run";job=tmp_path/"job";run.mkdir();job.mkdir();(job/"gateway.key").write_text("fake-test-credential")
    monkeypatch.setattr(module,"RUN",run);monkeypatch.setattr(module,"JOB",job)
    out=run/"episode/requests";client=module.AuditedTransport(out)
    previous=dict(role="assistant",content=None,tool_calls=[dict(id="call1",type="function",function=dict(name="python",arguments="{}"))],reasoning_content="required-provider-field")
    client.remember(dict(choices=[dict(message=previous)]))
    images=[]
    for i in range(12):
        b=BytesIO();Image.new("RGB",(8,8),(i,0,0)).save(b,format="PNG");raw=b.getvalue()
        images.append(dict(type="image_url",image_url=dict(url="data:image/png;base64,"+base64.b64encode(raw).decode())))
    captured={}
    class Response(BytesIO):
        status=200
    class Opener:
        def open(self,request,timeout):
            captured.update(json.loads(request.data))
            return Response(json.dumps(dict(model="test-return",usage=dict(prompt_tokens=10,completion_tokens=2),choices=[dict(message=dict(role="assistant",content="ok"))])).encode())
    monkeypatch.setattr(module.urllib.request,"build_opener",lambda *args:Opener())
    body=dict(model=module.MODEL,messages=[dict(role="user",content=images),{k:v for k,v in previous.items() if k!="reasoning_content"}],max_tokens=128)
    status,_=client(module.ENDPOINT,body,90)
    assert status==200 and captured["messages"][1]["reasoning_content"]=="required-provider-field"
    assert sum(x.get("type")=="image_url" for x in captured["messages"][0]["content"])==9
    request=json.loads(next(out.glob("request_*.json")).read_text())
    assert len(request["images"])==9 and request["context_policy"]["historical_images_omitted"]==3
    assert "fake-test-credential" not in next(out.glob("request_*.json")).read_text()


def test_diagnostic_model_cannot_replace_the_primary_agent_or_enter_test(tmp_path):
    from .transport import AuditedTransport
    from .config import DIAGNOSTIC_MODELS
    with pytest.raises(ValueError,match='development capability diagnostics'):
        AuditedTransport(tmp_path/'primary',model=DIAGNOSTIC_MODELS[0])
    with pytest.raises(ValueError,match='development capability diagnostics'):
        AuditedTransport(tmp_path/'test',split='test',purpose='capability_diagnostic',model=DIAGNOSTIC_MODELS[0])
