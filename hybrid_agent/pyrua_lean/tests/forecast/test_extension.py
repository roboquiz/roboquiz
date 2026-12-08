"""Extension contracts, including cached native-window continuation and overlap recomputation."""
from io import BytesIO
import hashlib
import json

import numpy as np
import pytest

from pyrualean.hosts import robodojo_tools as motion
from pyrualean_forecast.compiler import compile_prefix
from pyrualean_forecast.contracts import CAMS, Snapshot
from pyrualean_forecast.protocol import ACWMClient, RealHistory, capability
from .test_native_optional import make, MOVE


def long_body(monkeypatch):
    rows=[(np.ones(6)*i/1000).tolist() for i in range(1,201)]
    monkeypatch.setattr(motion,'_plan',lambda *args:(rows,'line',None,None))


def test_defaults_mapping_single_extension_and_retirement(tmp_path,monkeypatch):
    from pyrualean_forecast import tool as module
    monkeypatch.setattr(module,'export_video',lambda path,*args,**kwargs:path.write_bytes(b'FIXTURE'))
    long_body(monkeypatch)
    env,tool=make(tmp_path,extended=True,enabled=True)
    plan=[dict(MOVE,id='contact',intent='planner intent only')]
    result=tool.execute_tool('predict_video',dict(action_plan=plan))
    assert 'error' not in result.result
    first=result.result;pid=first['prediction_id']
    assert first['requested_horizon_s']==5.12 and first['actual_predicted_controls']==128
    assert [x['coverage'] for x in first['source_instruction_coverage']]==['partially_covered']
    assert first['source_instruction_coverage'][0]['source_instruction']['id']=='contact'
    assert not env.actions
    result=tool.execute_tool('extend_prediction',dict(prediction_id=pid));extended=result.result
    assert 'error' not in extended
    assert extended['prediction_id']==pid and extended['plan_hash']==first['plan_hash']
    assert extended['actual_predicted_controls']==192 and extended['cumulative_prediction_seconds']==7.68
    assert extended['new_time_range_s']==[5.12,7.68]
    assert min(extended['panel_timestamps_s'])==5.12
    assert not env.actions
    assert 'error' in tool.execute_tool('extend_prediction',dict(prediction_id=pid)).result
    tool.execute_tool('python',dict(code="robo.set_gripper('right',1)"))
    assert env.step_count>0 and tool.active_prediction is None
    assert 'error' in tool.execute_tool('extend_prediction',dict(prediction_id=pid)).result


def test_feedback_boundary_refuses_fake_long_extension(tmp_path,monkeypatch):
    from pyrualean_forecast import tool as module
    monkeypatch.setattr(module,'export_video',lambda path,*args,**kwargs:path.write_bytes(b'FIXTURE'))
    env,tool=make(tmp_path,extended=True,enabled=True)
    result=tool.execute_tool('predict_video',dict(action_plan=[dict(method='set_gripper',kwargs=dict(arm='right',gripper=1))],horizon_s=.08))
    assert result.result['actual_predicted_controls']==2
    before=tool.windows_used
    result=tool.execute_tool('extend_prediction',dict(prediction_id=result.result['prediction_id']))
    assert 'No additional explicit condition' in result.result['error']
    assert tool.windows_used==before and not env.actions


@pytest.mark.parametrize('initial_horizon,expected_new,expected_reused',[(5.12,[128,160],[0,1,2,3]),(3.0,[64,96,128,160],[0,1])])
def test_real_protocol_reuses_prefix_then_only_predicts_new_or_recomputed_windows(tmp_path,monkeypatch,initial_horizon,expected_new,expected_reused):
    long_body(monkeypatch)
    env,tool=make(tmp_path/'env',extended=False)
    snap=Snapshot.capture(env,{})
    home=tool.robo._backend.toolkit._tools['move_pose'].args[1]
    p1=compile_prefix(snap,[MOVE],initial_horizon,home);p2=compile_prefix(snap,[MOVE],7.68,home)
    assert p1.plan_id==p2.plan_id
    history=RealHistory(env);cap=capability('OFFLINE_FIXTURE',7,list(range(1,33)),{})
    token=tmp_path/'token';token.write_text('fixture-token')
    config=dict(url='http://fixture',token_file=str(token));posts=[]
    class Opener:
        def open(self,request,timeout):
            if request.get_method()=='GET':return BytesIO(json.dumps(cap).encode())
            raw=request.data
            with np.load(BytesIO(raw),allow_pickle=False) as z:m=json.loads(str(z['metadata'].item()))
            posts.append(m['current_frame'])
            info=dict(schema=cap['schema'],model_id=cap['model_id'],request_sha256=hashlib.sha256(raw).hexdigest(),
                      plan_id=m['plan_id'],base_plan_id=m['base_plan_id'],snapshot_hash=m['snapshot_hash'],
                      window_index=m['window_index'],seed=m['seed'],steps=25,output_offsets=cap['output_offsets'])
            parts={c:np.stack([np.full((256,320,3) if c==CAMS[0] else (128,160,3),
                                      (m['current_frame']+off)%255,np.uint8) for off in range(1,33)]) for c in CAMS}
            b=BytesIO();np.savez_compressed(b,metadata=np.array(json.dumps(info)),**parts);return BytesIO(b.getvalue())
    client=ACWMClient(config);client.opener=Opener();out1=tmp_path/'first'
    frames1,_=client.predict(snap,p1,history,out1)
    posts.clear();client=ACWMClient(config);client.opener=Opener();out2=tmp_path/'extended'
    frames2,_=client.predict(snap,p2,history,out2,reuse_from=out1)
    assert posts==expected_new
    metadata=json.loads((out2/'metadata.json').read_text())
    assert metadata['reused_window_indices']==expected_reused
    assert len(frames2[CAMS[0]])==193
    assert env.step_count==0
    if initial_horizon==5.12:
        assert all(np.array_equal(frames1[c],frames2[c][:129]) for c in CAMS)


def test_post_episode_source_record_independent_of_native_scratch_cwd(tmp_path,monkeypatch):
    from pyrualean_forecast.episode import source_revision
    monkeypatch.chdir(tmp_path)
    assert len(source_revision())==40
