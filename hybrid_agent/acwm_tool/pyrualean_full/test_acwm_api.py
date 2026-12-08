"""Wire/time/history regression tests with a real local HTTP transport."""
from http.server import HTTPServer
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
import json,threading,urllib.error
import numpy as np
import pytest
from .acwm_api import ACWMClient,CAMS,SCHEMA,capability,rows_at,validate_input,ACTION_CONTRACT
from .acwm_server import handler_for

def ee(n):
    x=np.zeros((n,20),np.float32)
    for o in (0,10):x[:,o+3]=1;x[:,o+7]=1;x[:,o+9]=1
    return x

class Backend:
    def __init__(self,k=7):
        self.capabilities=capability('test-model',k,range(1,33) if k==7 else range(4,33,4),{})
        self.seen=[]
    def predict(self,p,m):
        self.seen.append((m.copy(),p['history_state'].copy(),{c:p[c].copy() for c in CAMS}))
        parts={c:np.stack([np.full((*hw,3),(m['current_frame']+i)%256,np.uint8) for i in self.capabilities['output_offsets']]) for c,hw in zip(CAMS,[(256,320),(128,160),(128,160)])}
        return parts,{}

@pytest.fixture
def server(tmp_path):
    backend=Backend();token=tmp_path/'token';token.write_text('x'*32);token.chmod(0o600)
    http=HTTPServer(('127.0.0.1',0),handler_for(backend,'x'*32,tmp_path))
    thread=threading.Thread(target=http.serve_forever,daemon=True);thread.start()
    client=ACWMClient(dict(url=f'http://127.0.0.1:{http.server_port}',token_file=str(token),expected_model_id='test-model'))
    yield backend,client
    http.shutdown();http.server_close();thread.join()

def fixture(t=30,windows=2):
    images={c:np.full((12,16,3),t,np.uint8) for c in CAMS}
    snapshot=SimpleNamespace(fingerprint='snap',status=dict(step=t),instruction='Keep original instruction.',images=images)
    actions=ee(windows*32);actions[:,0]=np.arange(len(actions),dtype=np.float32)/100
    plan=SimpleNamespace(verify=lambda:None,snapshot_hash='snap',plan_id='plan',ee20=actions)
    class History:
        def at(self,now,count):
            assert now==t
            return {i:(ee(1)[0],{c:np.full((12,16,3),i,np.uint8) for c in CAMS}) for i in set(rows_at(t,count))}
    return snapshot,plan,History()

def test_dense_future_continuation_uses_predicted_causal_history_not_GT(server,tmp_path):
    backend,client=server;s,p,h=fixture()
    frames,records=client.predict(s,p,h,tmp_path/'pred')
    assert len(records)==2 and len(frames[CAMS[0]])==17
    assert frames[CAMS[0]][1,0,0,0]==34 and frames[CAMS[0]][-1,0,0,0]==94
    assert backend.seen[0][0]['history_kind']=='real_GT'
    assert backend.seen[1][0]['history_kind']=='prior_predictions_and_planned_EE_proxy'
    # At t=62, history indices32,37,...62 correspond to actions1,6,...31.
    np.testing.assert_array_equal(backend.seen[1][1],p.ee20[[1,6,11,16,21,26,31]])
    assert backend.seen[1][2][CAMS[0]][:,0,0,0].tolist()==[32,37,42,47,52,57,62]

def test_current_only_backend_has_no_fabricated_seven_frame_history(server,tmp_path):
    backend,client=server;backend.capabilities=capability('test-model',1,range(4,33,4),{})
    # Handler reads capabilities at construction, so mutate that object in place.
    # Use a second server with the correct immutable advertised capabilities.
    http=HTTPServer(('127.0.0.1',0),handler_for(backend,'x'*32,tmp_path));thread=threading.Thread(target=http.serve_forever,daemon=True);thread.start()
    client.url=f'http://127.0.0.1:{http.server_port}'
    try:
        frames,_=client.predict(*fixture(),tmp_path/'sparse')
        assert len(frames[CAMS[0]])==17 and all(x[1].shape==(1,20) for x in backend.seen)
    finally:http.shutdown();http.server_close();thread.join()

def test_expected_identity_fails_before_prediction(server,tmp_path):
    backend,client=server;client.config['expected_model_id']='different'
    with pytest.raises(ValueError,match='identity'):client.predict(*fixture(),tmp_path/'wrong')
    assert not backend.seen

def test_backend_rejects_invalid_mask_and_future_history_before_inference():
    cap=Backend().capabilities
    p=dict(metadata=np.array(json.dumps(dict(schema=SCHEMA,action_contract=ACTION_CONTRACT,model_id='test-model',current_frame=0,window_index=0,seed=0,denoise_steps=25,instruction='task'))),
        history_frame_indices=np.array([0]*7),history_state=ee(7),actions=ee(32),action_valid=np.ones(32,bool),action_mask=np.ones((32,20),bool),terminal_padding=np.zeros(32,bool),**{c:np.zeros((7,8,8,3),np.uint8) for c in CAMS})
    validate_input(p,cap);p['action_mask'][0,0]=False
    with pytest.raises(ValueError,match='commands'):validate_input(p,cap)
    p['action_mask'][0,0]=True;p['history_frame_indices'][-1]=1
    with pytest.raises(ValueError,match='history'):validate_input(p,cap)

def test_history_gap_is_not_current_frame_repetition():
    from .acwm_api import RealHistory
    h=RealHistory.__new__(RealHistory);h.frames={30:('state','image')}
    with pytest.raises(ValueError,match='Missing real'):h.at(30,7)
    assert rows_at(0)==[0]*7 and rows_at(5)==[0,0,0,0,0,0,5]

def test_real_history_keeps_observed_gripper_and_does_not_add_terminal_cached_frame():
    from .acwm_api import RealHistory
    class Env:
        t=0
        def get_status(self):return dict(step=self.t)
        def get_obs(self):return dict(state={k:v for a in ('left','right') for k,v in [(a+'_ee_pose',[0,0,0,1,0,0,0]),(a+'_ee_joint_state',[.37])]},vision={c:dict(color=np.full((8,8,3),self.t,np.uint8)) for c in CAMS})
        def step(self,action):
            if action:self.t+=1
            return self.get_obs(),0.,False,{}
    env=Env();h=RealHistory(env)
    for _ in range(35):env.step(True)
    assert min(h.frames)==5 and max(h.frames)==35
    states=h.at(35,7);assert [states[i][1][CAMS[0]][0,0,0] for i in rows_at(35)]==rows_at(35)
    assert states[35][0][9]==np.float32(.37)
    env.step(False);assert len(h.frames)==31 and max(h.frames)==35

def test_response_snapshot_binding_is_verified(server,tmp_path):
    backend,client=server;original=backend.predict
    def bad(p,m):
        parts,info=original(p,m);m['snapshot_hash']='wrong';return parts,info
    backend.predict=bad
    with pytest.raises(ValueError,match='binding'):client.predict(*fixture(),tmp_path/'bad')

def test_stale_current_RGB_is_rejected_without_gpu_call(server,tmp_path):
    backend,client=server;s,p,h=fixture();s.images[CAMS[0]][0]=0
    with pytest.raises(ValueError,match='mismatch'):client.predict(s,p,h,tmp_path/'stale')
    assert not backend.seen

def test_lingbot_adapter_owns_writable_encoder_RGB_and_preserves_native_future_offsets():
    from .acwm_backends import LingbotBackend
    class Legacy:
        def predict(self,p):
            for c,hw in zip(CAMS,[(256,320),(128,160),(128,160)]):
                assert p[c].flags.writeable and p[c].flags.c_contiguous and p[c].shape==(*hw,3)
            b=BytesIO();np.savez(b,metadata=np.array(json.dumps(dict(seconds=0))),**{c:np.stack([np.full((*hw,3),i,np.uint8) for i in range(9)]) for c,hw in zip(CAMS,[(256,320),(128,160),(128,160)])});return b.getvalue()
    backend=LingbotBackend.__new__(LingbotBackend);backend.backend=Legacy()
    m=dict(plan_id='plan:window0',base_plan_id='plan',snapshot_hash='snap',instruction='task',window_index=0,history_kind='real_GT',model_condition_semantics='nominal EE')
    parts,info=backend.predict(dict(actions=ee(32),**{c:np.zeros((1,16,16,3),np.uint8) for c in CAMS}),m)
    assert info['native_frames']==8
    for c in CAMS:assert parts[c].shape[0]==8 and np.all(parts[c][0]==1) and np.all(parts[c][-1]==8)
